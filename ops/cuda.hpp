#ifndef __TAPE_OPS_CUDA_H__
#define __TAPE_OPS_CUDA_H__
// ============================================================================
// ops/cuda.hpp — native CUDA execution backend.
//
// Design notes
// ------------
// * Header-only and toolchain-agnostic: the host code never includes CUDA
//   headers and never needs nvcc.  The driver API (nvcuda), NVRTC (runtime
//   kernel compilation) and cuBLAS are loaded dynamically, so the same binary
//   still runs on machines without a GPU (Tape simply stays on the CPU path).
// * Tensors remain host-resident (TensorN); the backend keeps lazily
//   synchronised device mirrors keyed by (tape, namespace, tensor name).
//   Kernels are launched asynchronously on one non-blocking stream; host reads
//   (`Tape::tensor`, CPU fallback operators) pull the mirror back on demand.
// * BF16 compute follows the CPU autocast contract exactly: effective inputs
//   are rounded to bf16 values (versioned cache for parameters), GEMMs run in
//   FP32, and BF16-tagged outputs are rounded again.  Master weights and
//   gradients stay FP32.
// * OpenMP cooperation: the backend only launches work; CPU operators in the
//   hybrid dataflow policy keep their intra-op OpenMP regions.  Transfers and
//   launches are serialised by a mutex (the GPU stream still overlaps them
//   with CPU work).
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#else
#include <dlfcn.h>
#endif

namespace Tape
{
    namespace cuda_be
    {
        using tensor_f = TensorN::Tensor<float>;

        // ------------------------------------------------------------------
        // Opaque CUDA/driver handle types (ABI-stable across releases).
        // ------------------------------------------------------------------
        using CUdevice = int;
        using CUdeviceptr = unsigned long long;
        struct CUctx_st;
        struct CUmod_st;
        struct CUfunc_st;
        struct CUstream_st;
        struct CUevent_st;
        struct cublasContext;
        struct nvrtcProgramOpaque;

        inline const char *kernel_source() noexcept
        {
            return R"CUDA(
extern "C" __global__ void tape_fill(float* p, float v, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

// round-to-nearest-even, bit-identical to TensorN bfloat16
extern "C" __global__ void tape_round_bf16(float* p, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        unsigned u = __float_as_uint(p[i]);
        u += ((u >> 16) & 1u) + 0x7FFFu;
        p[i] = __uint_as_float(u & 0xFFFF0000u);
    }
}

extern "C" __global__ void tape_round_copy(const float* x, float* y, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        unsigned u = __float_as_uint(x[i]);
        u += ((u >> 16) & 1u) + 0x7FFFu;
        y[i] = __uint_as_float(u & 0xFFFF0000u);
    }
}

extern "C" __global__ void tape_add(float* dst, const float* src, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

extern "C" __global__ void tape_add_fw(const float* a, const float* b, float* y, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

extern "C" __global__ void tape_add_bw(const float* g, float* da, float* db, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (da) da[i] += g[i];
        if (db) db[i] += g[i];
    }
}

extern "C" __global__ void tape_gelu_fw(const float* x, float* y, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float v = x[i];
        float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.f + tanhf(u));
    }
}

extern "C" __global__ void tape_gelu_bw(const float* x, const float* g, float* dx, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float v = x[i];
        float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        float t = tanhf(u);
        float du = 0.7978845608028654f * (1.f + 3.f * 0.044715f * v * v);
        dx[i] += g[i] * (0.5f * (1.f + t) + 0.5f * v * (1.f - t * t) * du);
    }
}

extern "C" __global__ void tape_emb_fw(const float* w, const long long* ids, float* y, int D, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        long long id = ids[r];
        y[i] = id >= 0 ? w[id * D + c] : 0.f;
    }
}

extern "C" __global__ void tape_emb_bw(const float* dy, const long long* ids, float* dw, int D, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        long long id = ids[r];
        if (id >= 0) atomicAdd(dw + id * D + c, dy[i]);
    }
}

extern "C" __global__ void tape_gather_fw(const float* x, const long long* ids, float* y, int D, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        y[i] = x[ids[r] * D + c];
    }
}

extern "C" __global__ void tape_gather_bw(const float* dy, const long long* ids, float* dx, int D, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        atomicAdd(dx + ids[r] * D + c, dy[i]);
    }
}

// one block per row; D is the feature dimension.
extern "C" __global__ void tape_rms_fw(const float* x, const float* w, float* y,
                                       int D, float eps, int one_plus)
{
    __shared__ float red[128];
    int r = blockIdx.x, d = threadIdx.x;
    float s = 0.f;
    for (int j = d; j < D; j += blockDim.x) s += x[(long long)r * D + j] * x[(long long)r * D + j];
    red[d] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (d < st) red[d] += red[d + st];
        __syncthreads();
    }
    float rstd = rsqrtf(red[0] / (float)D + eps);
    for (int j = d; j < D; j += blockDim.x)
    {
        float wi = w[j] + (one_plus ? 1.f : 0.f);
        y[(long long)r * D + j] = x[(long long)r * D + j] * rstd * wi;
    }
}

extern "C" __global__ void tape_rms_bw(const float* x, const float* w, const float* dy,
                                       float* dx, float* dw, int D, float eps, int one_plus)
{
    __shared__ float red[128];
    int r = blockIdx.x, d = threadIdx.x;
    float s = 0.f;
    for (int j = d; j < D; j += blockDim.x) s += x[(long long)r * D + j] * x[(long long)r * D + j];
    red[d] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (d < st) red[d] += red[d + st];
        __syncthreads();
    }
    float rstd = rsqrtf(red[0] / (float)D + eps);
    float dot = 0.f;
    for (int j = d; j < D; j += blockDim.x)
    {
        float wi = w[j] + (one_plus ? 1.f : 0.f);
        dot += dy[(long long)r * D + j] * wi * x[(long long)r * D + j];
    }
    red[d] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (d < st) red[d] += red[d + st];
        __syncthreads();
    }
    dot = red[0];
    float c2 = rstd * rstd * rstd / (float)D;
    for (int j = d; j < D; j += blockDim.x)
    {
        float wi = w[j] + (one_plus ? 1.f : 0.f);
        float xv = x[(long long)r * D + j];
        float dv = dy[(long long)r * D + j];
        if (dx) dx[(long long)r * D + j] += dv * rstd * wi - c2 * xv * dot;
        if (dw) atomicAdd(dw + j, dv * xv * rstd);
    }
}

extern "C" __global__ void tape_silu_fw(const float* x, float* y, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] / (1.f + __expf(-x[i]));
}

extern "C" __global__ void tape_silu_bw(const float* x, const float* g, float* dx, long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float s = 1.f / (1.f + __expf(-x[i]));
        dx[i] += g[i] * s * (1.f + x[i] - x[i] * s);
    }
}

extern "C" __global__ void tape_bias_add(const float* x, const float* b, float* y, long long n, int D)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + b[(int)(i % D)];
}

extern "C" __global__ void tape_bias_db(const float* g, float* db, int M, int D)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < D)
    {
        float s = 0.f;
        for (int m = 0; m < M; ++m) s += g[(long long)m * D + c];
        db[c] += s;
    }
}

// row-wise log-sum-exp + mean NLL; loss is atomically accumulated.
extern "C" __global__ void tape_ce_rows(const float* logits, const long long* tgt,
                                        float* lse, float* loss, int N, int V)
{
    __shared__ float red[256];
    int r = blockIdx.x;
    const float* row = logits + (long long)r * V;
    float mx = -1e38f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, row[v]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) sum += __expf(row[v] - mx);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        float l = mx + __logf(red[0]);
        lse[r] = l;
        atomicAdd(loss, (l - row[tgt[r]]) / (float)N);
    }
}

extern "C" __global__ void tape_dlogits(const float* logits, const float* lse,
                                        const long long* tgt, const float* gout,
                                        float* p, float scale, int N, int V)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * V;
    if (i < total)
    {
        int r = (int)(i / V);
        int v = (int)(i - (long long)r * V);
        float pv = __expf(logits[i] - lse[r]);
        if (v == (int)tgt[r]) pv -= 1.f;
        p[i] = pv * scale * gout[0];
    }
}

extern "C" __global__ void tape_adamw(float* w, const float* g, float* m, float* v,
                                      long long n, float lr, float b1, float b2,
                                      float eps, float wd, float bc1, float bc2, float gs)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float gi = g[i] * gs;
        m[i] = b1 * m[i] + (1.f - b1) * gi;
        v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        w[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * w[i]);
    }
}
)CUDA";
        }

        // ------------------------------------------------------------------
        // Dynamic library helpers
        // ------------------------------------------------------------------
#ifdef _WIN32
        using lib_t = HMODULE;
        inline lib_t lib_open(const char *name) { return ::LoadLibraryA(name); }
        inline void *lib_sym(lib_t h, const char *n) { return h ? (void *)::GetProcAddress(h, n) : nullptr; }
        inline void lib_close(lib_t h) { if (h) ::FreeLibrary(h); }
#else
        using lib_t = void *;
        inline lib_t lib_open(const char *name) { return ::dlopen(name, RTLD_NOW | RTLD_GLOBAL); }
        inline void *lib_sym(lib_t h, const char *n) { return h ? ::dlsym(h, n) : nullptr; }
        inline void lib_close(lib_t h) { if (h) ::dlclose(h); }
#endif

        inline std::vector<std::string> cuda_roots()
        {
            std::vector<std::string> v;
            if (const char *e = std::getenv("TAPE_CUDA_DIR")) v.emplace_back(e);
            if (const char *e = std::getenv("CUDA_PATH")) v.emplace_back(e);
            if (const char *e = std::getenv("CUDA_HOME")) v.emplace_back(e);
            v.emplace_back("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA");
            v.emplace_back("D:/x64/CUDA Kit");
            return v;
        }

        inline std::vector<std::string> dll_dirs()
        {
            namespace fs = std::filesystem;
            std::vector<std::string> out;
            std::error_code ec;
            for (auto &r : cuda_roots())
            {
                std::vector<fs::path> bases;
                bases.emplace_back(r);
                if (fs::is_directory(r, ec))
                    for (auto &e : fs::directory_iterator(r, ec))
                        if (e.is_directory()) bases.push_back(e.path());
                for (auto &b : bases)
                {
                    out.push_back((b / "bin" / "x64").string());
                    out.push_back((b / "bin").string());
                }
            }
            return out;
        }

        inline lib_t open_named(const std::vector<std::string> &names,
                                const std::vector<std::string> &prefixes)
        {
            namespace fs = std::filesystem;
            for (auto &n : names)
                if (lib_t h = lib_open(n.c_str())) return h;
#ifdef _WIN32
            std::error_code ec;
            for (auto &d : dll_dirs())
            {
                if (!fs::is_directory(d, ec)) continue;
                for (auto &e : fs::directory_iterator(d, ec))
                {
                    const std::string f = e.path().filename().string();
                    bool hit = false;
                    for (auto &p : prefixes)
                        if (f.rfind(p, 0) == 0) hit = true;
                    if (!hit) continue;
                    if (f.size() < 4 || f.substr(f.size() - 4) != ".dll") continue;
                    if (lib_t h = lib_open(e.path().string().c_str())) return h;
                }
            }
#else
            (void)prefixes;
#endif
            return nullptr;
        }

        // ------------------------------------------------------------------
        // Driver API
        // ------------------------------------------------------------------
        struct Driver
        {
            using PFN_cuInit = int (*)(unsigned);
            using PFN_cuDeviceGet = int (*)(CUdevice *, int);
            using PFN_cuDeviceGetAttribute = int (*)(int *, int, CUdevice);
            using PFN_cuCtxCreate = int (*)(CUctx_st **, unsigned, CUdevice);
            using PFN_cuCtxDestroy = int (*)(CUctx_st *);
            using PFN_cuCtxSetCurrent = int (*)(CUctx_st *);
            using PFN_cuModuleLoadData = int (*)(CUmod_st **, const void *);
            using PFN_cuModuleGetFunction = int (*)(CUfunc_st **, CUmod_st *, const char *);
            using PFN_cuMemAlloc = int (*)(CUdeviceptr *, size_t);
            using PFN_cuMemFree = int (*)(CUdeviceptr);
            using PFN_cuMemcpyH2D = int (*)(CUdeviceptr, const void *, size_t);
            using PFN_cuMemcpyD2H = int (*)(void *, CUdeviceptr, size_t);
            using PFN_cuMemcpyH2DAsync = int (*)(CUdeviceptr, const void *, size_t, CUstream_st *);
            using PFN_cuMemcpyD2HAsync = int (*)(void *, CUdeviceptr, size_t, CUstream_st *);
            using PFN_cuMemsetD32 = int (*)(CUdeviceptr, unsigned int, size_t);
            using PFN_cuMemsetD32Async = int (*)(CUdeviceptr, unsigned int, size_t, CUstream_st *);
            using PFN_cuStreamCreate = int (*)(CUstream_st **, unsigned);
            using PFN_cuStreamDestroy = int (*)(CUstream_st *);
            using PFN_cuStreamSynchronize = int (*)(CUstream_st *);
            using PFN_cuCtxSynchronize = int (*)();
            using PFN_cuLaunchKernel = int (*)(CUfunc_st *, unsigned, unsigned, unsigned,
                                               unsigned, unsigned, unsigned, unsigned,
                                               CUstream_st *, void **, void **);

            lib_t lib = nullptr;
            int major = 0, minor = 0;
            std::string name;

            PFN_cuInit Init = nullptr;
            PFN_cuDeviceGet DeviceGet = nullptr;
            PFN_cuDeviceGetAttribute DeviceGetAttribute = nullptr;
            PFN_cuCtxCreate CtxCreate = nullptr;
            PFN_cuCtxDestroy CtxDestroy = nullptr;
            PFN_cuCtxSetCurrent CtxSetCurrent = nullptr;
            PFN_cuModuleLoadData ModuleLoadData = nullptr;
            PFN_cuModuleGetFunction ModuleGetFunction = nullptr;
            PFN_cuMemAlloc MemAlloc = nullptr;
            PFN_cuMemFree MemFree = nullptr;
            PFN_cuMemcpyH2D MemcpyH2D = nullptr;
            PFN_cuMemcpyD2H MemcpyD2H = nullptr;
            PFN_cuMemcpyH2DAsync MemcpyH2DAsync = nullptr;
            PFN_cuMemcpyD2HAsync MemcpyD2HAsync = nullptr;
            PFN_cuMemsetD32 MemsetD32 = nullptr;
            PFN_cuMemsetD32Async MemsetD32Async = nullptr;
            PFN_cuStreamCreate StreamCreate = nullptr;
            PFN_cuStreamDestroy StreamDestroy = nullptr;
            PFN_cuStreamSynchronize StreamSynchronize = nullptr;
            PFN_cuCtxSynchronize CtxSynchronize = nullptr;
            PFN_cuLaunchKernel LaunchKernel = nullptr;

            template <typename F>
            bool bind(F &f, const char *a, const char *b = nullptr)
            {
                f = reinterpret_cast<F>(lib_sym(lib, a));
                if (!f && b) f = reinterpret_cast<F>(lib_sym(lib, b));
                return f != nullptr;
            }

            bool load(std::string &err);
        };

        inline bool Driver::load(std::string &err)
        {
#ifdef _WIN32
            lib = lib_open("nvcuda.dll");
#else
            lib = lib_open("libcuda.so.1");
            if (!lib) lib = lib_open("libcuda.so");
#endif
            if (!lib)
            {
                err = "CUDA driver library (nvcuda.dll / libcuda.so) not found";
                return false;
            }
            bind(Init, "cuInit");
            bind(DeviceGet, "cuDeviceGet");
            bind(DeviceGetAttribute, "cuDeviceGetAttribute");
            bind(CtxCreate, "cuCtxCreate_v2", "cuCtxCreate");
            bind(CtxDestroy, "cuCtxDestroy_v2", "cuCtxDestroy");
            bind(CtxSetCurrent, "cuCtxSetCurrent");
            bind(ModuleLoadData, "cuModuleLoadData");
            bind(ModuleGetFunction, "cuModuleGetFunction");
            bind(MemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
            bind(MemFree, "cuMemFree_v2", "cuMemFree");
            bind(MemcpyH2D, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
            bind(MemcpyD2H, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
            bind(MemcpyH2DAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
            bind(MemcpyD2HAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
            bind(MemsetD32, "cuMemsetD32_v2", "cuMemsetD32");
            bind(MemsetD32Async, "cuMemsetD32Async_v2", "cuMemsetD32Async");
            bind(StreamCreate, "cuStreamCreate");
            bind(StreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
            bind(StreamSynchronize, "cuStreamSynchronize");
            bind(CtxSynchronize, "cuCtxSynchronize");
            bind(LaunchKernel, "cuLaunchKernel");
            if (!Init || !DeviceGet || !CtxCreate || !MemAlloc || !LaunchKernel ||
                !StreamCreate || !StreamSynchronize)
            {
                err = "CUDA driver exports incomplete";
                return false;
            }
            return true;
        }

        // ------------------------------------------------------------------
        // NVRTC
        // ------------------------------------------------------------------
        struct Nvrtc
        {
            using PFN_create = int (*)(void **, const char *, const char *, int,
                                       const char *const *, const char *const *);
            using PFN_compile = int (*)(void *, int, const char *const *);
            using PFN_size = int (*)(void *, size_t *);
            using PFN_get = int (*)(void *, char *);
            using PFN_destroy = int (*)(void **);

            lib_t lib = nullptr;
            PFN_create Create = nullptr;
            PFN_compile Compile = nullptr;
            PFN_size GetPTXSize = nullptr;
            PFN_size GetLogSize = nullptr;
            PFN_get GetPTX = nullptr;
            PFN_get GetLog = nullptr;
            PFN_destroy Destroy = nullptr;

            bool load(std::string &err)
            {
                lib = open_named({"nvrtc64_134_0.dll", "nvrtc64_133_0.dll", "nvrtc64_130_0.dll",
                                  "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll",
                                  "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"},
                                 {"nvrtc", "libnvrtc"});
                if (!lib)
                {
                    err = "NVRTC library not found (set TAPE_CUDA_DIR to the CUDA toolkit)";
                    return false;
                }
                Create = reinterpret_cast<PFN_create>(lib_sym(lib, "nvrtcCreateProgram"));
                Compile = reinterpret_cast<PFN_compile>(lib_sym(lib, "nvrtcCompileProgram"));
                GetPTXSize = reinterpret_cast<PFN_size>(lib_sym(lib, "nvrtcGetPTXSize"));
                GetLogSize = reinterpret_cast<PFN_size>(lib_sym(lib, "nvrtcGetProgramLogSize"));
                GetPTX = reinterpret_cast<PFN_get>(lib_sym(lib, "nvrtcGetPTX"));
                GetLog = reinterpret_cast<PFN_get>(lib_sym(lib, "nvrtcGetProgramLog"));
                Destroy = reinterpret_cast<PFN_destroy>(lib_sym(lib, "nvrtcDestroyProgram"));
                if (!Create || !Compile || !GetPTXSize || !GetPTX)
                {
                    err = "NVRTC exports incomplete";
                    return false;
                }
                return true;
            }
        };

        // ------------------------------------------------------------------
        // cuBLAS
        // ------------------------------------------------------------------
        struct Cublas
        {
            using PFN_create = int (*)(cublasContext **);
            using PFN_destroy = int (*)(cublasContext *);
            using PFN_setstream = int (*)(cublasContext *, CUstream_st *);
            using PFN_sgemm = int (*)(cublasContext *, int, int, int, int, int,
                                      const float *, const float *, int,
                                      const float *, int, const float *, float *, int);

            lib_t lib = nullptr;
            PFN_create Create = nullptr;
            PFN_destroy Destroy = nullptr;
            PFN_setstream SetStream = nullptr;
            PFN_sgemm Sgemm = nullptr;

            bool load(std::string &err)
            {
                lib = open_named({"cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll",
                                  "libcublas.so", "libcublas.so.13", "libcublas.so.12"},
                                 {"cublas", "libcublas"});
                if (!lib)
                {
                    err = "cuBLAS library not found";
                    return false;
                }
                Create = reinterpret_cast<PFN_create>(lib_sym(lib, "cublasCreate_v2"));
                if (!Create) Create = reinterpret_cast<PFN_create>(lib_sym(lib, "cublasCreate"));
                Destroy = reinterpret_cast<PFN_destroy>(lib_sym(lib, "cublasDestroy_v2"));
                if (!Destroy) Destroy = reinterpret_cast<PFN_destroy>(lib_sym(lib, "cublasDestroy"));
                SetStream = reinterpret_cast<PFN_setstream>(lib_sym(lib, "cublasSetStream_v2"));
                if (!SetStream) SetStream = reinterpret_cast<PFN_setstream>(lib_sym(lib, "cublasSetStream"));
                Sgemm = reinterpret_cast<PFN_sgemm>(lib_sym(lib, "cublasSgemm_v2"));
                if (!Sgemm) Sgemm = reinterpret_cast<PFN_sgemm>(lib_sym(lib, "cublasSgemm"));
                if (!Create || !SetStream || !Sgemm)
                {
                    err = "cuBLAS exports incomplete";
                    return false;
                }
                return true;
            }
        };

        // ------------------------------------------------------------------
        // Backend
        // ------------------------------------------------------------------
        class Backend
        {
            struct AuxI64
            {
                CUdeviceptr d = 0;
                size_t n = 0;
                std::vector<int64_t> host;
            };

        public:
            struct DevEntry
            {
                CUdeviceptr d = 0;
                size_t bytes = 0;
                bool dev = false;    // device mirror current
                bool host = true;    // host mirror current
                bool rounded = false; // values are bf16-rounded
            };

            bool ok() const { return ok_; }
            const std::string &error() const { return err_; }
            int sm_major() const { return drv_.major; }
            int sm_minor() const { return drv_.minor; }
            size_t peak_bytes() const { return peak_; }
            size_t current_bytes() const { return cur_; }

            bool init()
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (tried_) return ok_;
                tried_ = true;
                auto fail = [&](const std::string &e) { err_ = e; ok_ = false; return false; };
                if (!drv_.load(err_)) return false;
                nvrtc_.load(err_); // optional log; compile below reports the real error
                if (!blas_.load(err_)) return fail(err_);
                if (drv_.Init(0) != 0) return fail("cuInit failed");
                CUdevice dev = 0;
                if (drv_.DeviceGet(&dev, 0) != 0) return fail("no CUDA device");
                drv_.DeviceGetAttribute(&drv_.major, 75, dev); // compute capability major
                drv_.DeviceGetAttribute(&drv_.minor, 76, dev);
                if (drv_.CtxCreate(&ctx_, 0, dev) != 0) return fail("cuCtxCreate failed");
                drv_.CtxSetCurrent(ctx_);
                if (drv_.StreamCreate(&stream_, 1 /*non-blocking*/) != 0) return fail("cuStreamCreate failed");
                if (blas_.Create(&blas_handle_) != 0) return fail("cublasCreate failed");
                blas_.SetStream(blas_handle_, stream_);
                if (!compile_module()) return false;
                int threads = 0;
                drv_.DeviceGetAttribute(&threads, 0, dev);
                ok_ = true;
                return true;
            }

            void sync()
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ok_) { drv_.CtxSetCurrent(ctx_); drv_.StreamSynchronize(stream_); }
            }

            void release(const void *owner)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                drv_.CtxSetCurrent(ctx_);
                drv_.StreamSynchronize(stream_);
                const std::string pre = prefix(owner);
                for (auto it = devs_.begin(); it != devs_.end();)
                    if (it->first.rfind(pre, 0) == 0)
                    {
                        if (it->second.d) { drv_.MemFree(it->second.d); cur_ -= it->second.bytes; }
                        it = devs_.erase(it);
                    }
                    else ++it;
                for (auto it = ce_.begin(); it != ce_.end();)
                    it->first.rfind(pre, 0) == 0 ? it = ce_.erase(it) : ++it;
                for (auto it = idxs_.begin(); it != idxs_.end();)
                    if (it->first.rfind(pre, 0) == 0)
                    {
                        if (it->second.d)
                        {
                            drv_.MemFree(it->second.d);
                            cur_ -= it->second.n * sizeof(int64_t);
                        }
                        it = idxs_.erase(it);
                    }
                    else ++it;
            }

            bool supports(const op<float> &o) const
            {
                return ok_ && (o.kind == "linear" || o.kind == "matmul" ||
                               o.kind == "bias_add" || o.kind == "silu" ||
                               o.kind == "ce_head" || o.kind == "add" ||
                               o.kind == "gelu_tanh" || o.kind == "embedding" ||
                               o.kind == "gather" || o.kind == "rmsnorm");
            }

            // ---- device memory / mirror management -----------------------
            DevEntry &slot(const std::string &key, size_t bytes)
            {
                auto it = devs_.find(key);
                if (it == devs_.end()) it = devs_.emplace(key, DevEntry{}).first;
                DevEntry &e = it->second;
                if (e.bytes != bytes || !e.d)
                {
                    if (e.d) { drv_.MemFree(e.d); cur_ -= e.bytes; }
                    e.d = 0;
                    if (bytes)
                    {
                        if (drv_.MemAlloc(&e.d, bytes) != 0)
                            tape_fail("CUDA: out of device memory allocating " + std::to_string(bytes) + " bytes");
                        e.bytes = bytes;
                        cur_ += bytes;
                        if (cur_ > peak_) peak_ = cur_;
                    }
                    else e.bytes = 0;
                    e.dev = e.host = false;
                    e.rounded = false;
                }
                return e;
            }

            CUdeviceptr upload(const std::string &key, tensor_f &host)
            {
                DevEntry &e = slot(key, host.size() * sizeof(float));
                if (!e.dev)
                {
                    if (e.bytes)
                        drv_.MemcpyH2DAsync(e.d, host.raw_data(), e.bytes, stream_);
                    e.dev = true;
                    e.host = true;
                    e.rounded = false;
                }
                return e.d;
            }

            void download(const std::string &key, tensor_f &host)
            {
                auto it = devs_.find(key);
                if (it == devs_.end()) return;
                DevEntry &e = it->second;
                if (!e.dev || e.host) return;
                if (e.bytes == host.size() * sizeof(float))
                {
                    drv_.MemcpyD2HAsync(host.raw_data(), e.d, e.bytes, stream_);
                    drv_.StreamSynchronize(stream_);
                    e.host = true;
                }
            }

            void wrote(const std::string &key, bool rounded)
            {
                auto it = devs_.find(key);
                if (it == devs_.end())
                {
                    DevEntry e;
                    e.dev = true;
                    e.host = false;
                    e.rounded = rounded;
                    devs_.emplace(key, e);
                    return;
                }
                it->second.dev = true;
                it->second.host = false;
                it->second.rounded = rounded;
            }

            // Device copy of an index/target vector, re-uploaded when it changes.
            CUdeviceptr idx_dev(const std::string &key, const std::vector<int64_t> &ids)
            {
                AuxI64 &a = idxs_[key];
                const size_t bytes = ids.size() * sizeof(int64_t);
                if (a.n != ids.size() || (!a.d && bytes))
                {
                    if (a.d)
                    {
                        drv_.MemFree(a.d);
                        cur_ -= a.n * sizeof(int64_t);
                    }
                    a.d = 0;
                    a.n = ids.size();
                    if (bytes)
                    {
                        if (drv_.MemAlloc(&a.d, bytes) != 0)
                            tape_fail("CUDA: out of device memory for an index buffer");
                        cur_ += bytes;
                        if (cur_ > peak_) peak_ = cur_;
                    }
                    a.host.clear();
                }
                if (a.host != ids)
                {
                    if (bytes)
                        drv_.MemcpyH2DAsync(a.d, ids.data(), bytes, stream_);
                    a.host = ids;
                }
                return a.d;
            }

            void invalidate(const std::string &key)
            {
                auto it = devs_.find(key);
                if (it == devs_.end()) return;
                it->second.dev = false;
                it->second.host = true;
                it->second.rounded = false;
            }

            void bump_weights() { ++weight_epoch_; }

            static std::string prefix(const void *owner)
            {
                char b[40];
                std::snprintf(b, sizeof b, "%p:", owner);
                return b;
            }
            static std::string key(const void *owner, const char *ns, const std::string &n)
            {
                return prefix(owner) + ns + n;
            }

            // ---- launches -------------------------------------------------
            void gemm(int ta, int tb, int m, int n, int k,
                      CUdeviceptr A, int lda, CUdeviceptr B, int ldb,
                      float beta, CUdeviceptr C, int ldc)
            {
                const float alpha = 1.f;
                blas_.Sgemm(blas_handle_, ta, tb, m, n, k, &alpha,
                            reinterpret_cast<const float *>(A), lda,
                            reinterpret_cast<const float *>(B), ldb,
                            &beta, reinterpret_cast<float *>(C), ldc);
            }

            void launch(void *fn, unsigned gx, unsigned bx, void **args)
            {
                drv_.LaunchKernel(reinterpret_cast<CUfunc_st *>(fn), gx, 1, 1, bx, 1, 1,
                                  0, stream_, args, nullptr);
            }

            void round_bf16(CUdeviceptr p, size_t n)
            {
                long long nn = (long long)n;
                void *args[] = {&p, &nn};
                launch(fn_round_, (unsigned)((n + 255) / 256), 256, args);
            }

            CUfunc_st *fn(const char *n) { return fns_[n]; }

            // ---- file-scope helpers (templates live below) ----------------
            template <typename TapeT>
            CUdeviceptr eff(TapeT &tp, op<float> &o, size_t i, bool bf16)
            {
                const std::string &nm = o.in_names[i];
                tensor_f &host = *o.in[i];
                const std::string kside = key(&tp, "t/", nm);
                CUdeviceptr raw = 0;
                {
                    auto it = devs_.find(kside);
                    if (it != devs_.end() && it->second.dev && it->second.host == false && it->second.rounded)
                        raw = it->second.d; // already an effective rounded activation
                }
                if (!raw) raw = upload(kside, host);
                if (!bf16) return raw;
                if (tp.is_param(nm))
                {
                    const std::string wk = key(&tp, "w/", nm);
                    DevEntry &e = slot(wk, host.size() * sizeof(float));
                    auto vit = wver_.find(wk);
                    if (!e.dev || vit == wver_.end() || vit->second != tp.weight_version())
                    {
                        long long nn = (long long)host.size();
                        CUdeviceptr src = raw, dst = e.d;
                        void *args[] = {&src, &dst, &nn};
                        launch(fn_round_copy_, (unsigned)((host.size() + 255) / 256), 256, args);
                        e.dev = true;
                        e.host = false;
                        e.rounded = true;
                        wver_[wk] = tp.weight_version();
                    }
                    return e.d;
                }
                auto it = devs_.find(kside);
                if (it != devs_.end() && it->second.dev && it->second.rounded) return it->second.d;
                const std::string rk = key(&tp, "r/", nm);
                DevEntry &e = slot(rk, host.size() * sizeof(float));
                long long nn = (long long)host.size();
                CUdeviceptr src = raw, dst = e.d;
                void *args[] = {&src, &dst, &nn};
                launch(fn_round_copy_, (unsigned)((host.size() + 255) / 256), 256, args);
                e.dev = true;
                e.host = false;
                e.rounded = true;
                return e.d;
            }

            template <typename TapeT>
            CUdeviceptr grad_ptr(TapeT &tp, const std::string &name)
            {
                auto it = tp.grads.find(name);
                if (it == tp.grads.end()) tape_fail("CUDA: gradient buffer missing: " + name);
                return upload(key(&tp, "g/", name), it->second);
            }

            template <typename TapeT>
            void download_grad(TapeT &tp, const std::string &name)
            {
                auto it = tp.grads.find(name);
                if (it == tp.grads.end()) return;
                download(key(&tp, "g/", name), it->second);
            }

            template <typename TapeT>
            void materialize_inputs(TapeT &tp, op<float> &o)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                drv_.CtxSetCurrent(ctx_);
                for (auto &n : o.in_names) download(key(&tp, "t/", n), tp.tensors.at(n));
            }

            template <typename TapeT>
            void materialize_grads(TapeT &tp, op<float> &o)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                drv_.CtxSetCurrent(ctx_);
                for (auto &n : o.in_names) download(key(&tp, "g/", n), tp.grads.at(n));
                for (auto &n : o.out_names) download(key(&tp, "g/", n), tp.grads.at(n));
            }

            template <typename TapeT>
            void begin_backward(TapeT &tp, std::string_view seed, const BackwardConfig &bc)
            {
                std::lock_guard<std::mutex> lk(mu_);
                drv_.CtxSetCurrent(ctx_);
                for (auto &kv : tp.grads)
                {
                    const std::string &nm = kv.first;
                    tensor_f &host = kv.second;
                    const std::string gk = key(&tp, "g/", nm);
                    DevEntry &e = slot(gk, host.size() * sizeof(float));
                    if (bc.accumulate && tp.is_param(nm))
                    {
                        if (!e.dev)
                        {
                            drv_.MemsetD32Async(e.d, 0, host.size(), stream_);
                            e.dev = true;
                        }
                    }
                    else
                    {
                        drv_.MemsetD32Async(e.d, 0, host.size(), stream_);
                        e.dev = true;
                    }
                    e.host = false;
                    e.rounded = false;
                }
                const std::string sname(seed);
                auto it = tp.grads.find(sname);
                if (it != tp.grads.end())
                {
                    const std::string gk = key(&tp, "g/", sname);
                    DevEntry &e = slot(gk, it->second.size() * sizeof(float));
                    unsigned bits;
                    const float v = bc.accum_scale;
                    std::memcpy(&bits, &v, sizeof bits);
                    drv_.MemsetD32Async(e.d, bits, it->second.size(), stream_);
                    e.dev = true;
                    e.host = false;
                }
            }

            template <typename TapeT>
            void zero_grads(TapeT &tp)
            {
                std::lock_guard<std::mutex> lk(mu_);
                drv_.CtxSetCurrent(ctx_);
                for (auto &kv : tp.grads)
                {
                    const std::string gk = key(&tp, "g/", kv.first);
                    DevEntry &e = slot(gk, kv.second.size() * sizeof(float));
                    drv_.MemsetD32Async(e.d, 0, kv.second.size(), stream_);
                    e.dev = true;
                    e.host = false;
                    e.rounded = false;
                }
            }

            template <typename TapeT>
            void forward(TapeT &tp, op<float> &o);
            template <typename TapeT>
            void backward(TapeT &tp, op<float> &o, const BackwardConfig *bc);
            template <typename TapeT>
            void adamw(TapeT &tp, const std::string &pname,
                       tensor_f &w, tensor_f &g, tensor_f &m, tensor_f &v,
                       float lr, float b1, float b2, float eps, float wd,
                       float bc1, float bc2, float gs);

        private:
            bool compile_module()
            {
                if (!nvrtc_.lib)
                {
                    err_ = "NVRTC unavailable (set TAPE_CUDA_DIR to the CUDA toolkit bin dir)";
                    return false;
                }
                const char *src = kernel_source();
                void *prog = nullptr;
                if (nvrtc_.Create(&prog, src, "tape.cu", 0, nullptr, nullptr) != 0)
                {
                    err_ = "nvrtcCreateProgram failed";
                    return false;
                }
                char arch[64];
                std::snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", drv_.major, drv_.minor);
                const char *opts[] = {"--std=c++17", arch, "--fmad=true"};
                int rc = nvrtc_.Compile(prog, 3, opts);
                if (rc != 0)
                {
                    size_t n = 0;
                    if (nvrtc_.GetLogSize) nvrtc_.GetLogSize(prog, &n);
                    std::string log(n + 1, '\0');
                    if (n && nvrtc_.GetLog) nvrtc_.GetLog(prog, log.data());
                    err_ = "NVRTC compile failed: " + log;
                    return false;
                }
                size_t n = 0;
                nvrtc_.GetPTXSize(prog, &n);
                std::string ptx(n + 1, '\0');
                nvrtc_.GetPTX(prog, ptx.data());
                if (drv_.ModuleLoadData(&module_, ptx.c_str()) != 0)
                {
                    err_ = "cuModuleLoadData failed";
                    return false;
                }
                const char *names[] = {"tape_fill", "tape_round_bf16", "tape_round_copy",
                                       "tape_silu_fw", "tape_silu_bw", "tape_bias_add",
                                       "tape_bias_db", "tape_ce_rows", "tape_dlogits",
                                       "tape_adamw", "tape_add",
                                       "tape_add_fw", "tape_add_bw", "tape_gelu_fw", "tape_gelu_bw",
                                       "tape_emb_fw", "tape_emb_bw", "tape_gather_fw", "tape_gather_bw",
                                       "tape_rms_fw", "tape_rms_bw"};
                (void)names;
                auto get = [&](const char *n) -> CUfunc_st * {
                    CUfunc_st *f = nullptr;
                    if (drv_.ModuleGetFunction(&f, module_, n) != 0)
                        tape_fail(std::string("CUDA: missing kernel ") + n);
                    fns_[n] = f;
                    return f;
                };
                fn_fill_ = get("tape_fill");
                fn_round_ = get("tape_round_bf16");
                fn_round_copy_ = get("tape_round_copy");
                fn_silu_fw_ = get("tape_silu_fw");
                fn_silu_bw_ = get("tape_silu_bw");
                fn_bias_add_ = get("tape_bias_add");
                fn_bias_db_ = get("tape_bias_db");
                fn_ce_rows_ = get("tape_ce_rows");
                fn_dlogits_ = get("tape_dlogits");
                fn_adamw_ = get("tape_adamw");
                fn_add_ = get("tape_add");
                fn_add_fw_ = get("tape_add_fw");
                fn_add_bw_ = get("tape_add_bw");
                fn_gelu_fw_ = get("tape_gelu_fw");
                fn_gelu_bw_ = get("tape_gelu_bw");
                fn_emb_fw_ = get("tape_emb_fw");
                fn_emb_bw_ = get("tape_emb_bw");
                fn_gather_fw_ = get("tape_gather_fw");
                fn_gather_bw_ = get("tape_gather_bw");
                fn_rms_fw_ = get("tape_rms_fw");
                fn_rms_bw_ = get("tape_rms_bw");
                return true;
            }

            bool tried_ = false, ok_ = false;
            std::string err_;
            Driver drv_;
            Nvrtc nvrtc_;
            Cublas blas_;
            CUctx_st *ctx_ = nullptr;
            CUstream_st *stream_ = nullptr;
            CUmod_st *module_ = nullptr;
            cublasContext *blas_handle_ = nullptr;
            std::unordered_map<std::string, DevEntry> devs_;
            std::unordered_map<std::string, AuxI64> idxs_;
            std::unordered_map<std::string, uint64_t> wver_;
            std::unordered_map<std::string, CUfunc_st *> fns_;
            std::mutex mu_;
            size_t cur_ = 0, peak_ = 0;
            uint64_t weight_epoch_ = 0;

            CUfunc_st *fn_fill_ = nullptr, *fn_round_ = nullptr, *fn_round_copy_ = nullptr;
            CUfunc_st *fn_silu_fw_ = nullptr, *fn_silu_bw_ = nullptr;
            CUfunc_st *fn_bias_add_ = nullptr, *fn_bias_db_ = nullptr;
            CUfunc_st *fn_ce_rows_ = nullptr, *fn_dlogits_ = nullptr, *fn_adamw_ = nullptr;
            CUfunc_st *fn_add_ = nullptr;
            CUfunc_st *fn_add_fw_ = nullptr, *fn_add_bw_ = nullptr;
            CUfunc_st *fn_gelu_fw_ = nullptr, *fn_gelu_bw_ = nullptr;
            CUfunc_st *fn_emb_fw_ = nullptr, *fn_emb_bw_ = nullptr;
            CUfunc_st *fn_gather_fw_ = nullptr, *fn_gather_bw_ = nullptr;
            CUfunc_st *fn_rms_fw_ = nullptr, *fn_rms_bw_ = nullptr;

            struct CeAux
            {
                CUdeviceptr logits = 0, lse = 0, work = 0, tgt = 0;
                size_t n = 0, v = 0, tgt_n = 0;
                std::vector<int64_t> tgt_host;
            };
            std::unordered_map<std::string, CeAux> ce_;
        };

        inline Backend &backend()
        {
            static Backend b;
            return b;
        }

        // ------------------------------------------------------------------
        // Operator launchers (T=float; the CPU autocast semantics are mirrored)
        // ------------------------------------------------------------------
        inline bool is_bf16_op(const op<float> &o) noexcept
        {
            return dtype_rank(o.compute_dtype) <= dtype_rank(dtype_t::BFloat16);
        }

        inline void shape_out(tensor_f &t, std::vector<size_t> sh)
        {
            if (t.shape() != sh) t = tensor_f(sh);
        }

        template <typename TapeT>
        inline void Backend::forward(TapeT &tp, op<float> &o)
        {
            std::lock_guard<std::mutex> lk(mu_);
            drv_.CtxSetCurrent(ctx_);
            const bool bf16 = tp.bf16_autocast() && is_bf16_op(o);
            const std::string &okey = o.out_names[0];

            if (o.kind == "silu")
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                long long nn = (long long)n;
                void *args[] = {&x, &y.d, &nn};
                launch(fn_silu_fw_, (unsigned)((n + 255) / 256), 256, args);
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "add")
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                long long nn = (long long)n;
                void *args[] = {&a, &b, &y.d, &nn};
                launch(fn_add_fw_, (unsigned)((n + 255) / 256), 256, args);
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "gelu_tanh")
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                long long nn = (long long)n;
                void *args[] = {&x, &y.d, &nn};
                launch(fn_gelu_fw_, (unsigned)((n + 255) / 256), 256, args);
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "embedding")
            {
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape()[1];
                const long long n = (long long)ids.size();
                shape_out(*o.out[0], {(size_t)n, (size_t)D});
                CUdeviceptr w = eff(tp, o, 0, bf16);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)n * D * sizeof(float));
                long long nn = n;
                int D32 = D;
                void *args[] = {&w, &idp, &y.d, &D32, &nn};
                launch(fn_emb_fw_, (unsigned)((n * D + 255) / 256), 256, args);
                if (bf16) round_bf16(y.d, (size_t)n * D);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "gather")
            {
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long n = (long long)ids.size();
                shape_out(*o.out[0], {(size_t)n, (size_t)D});
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)n * D * sizeof(float));
                long long nn = n;
                int D32 = D;
                void *args[] = {&x, &idp, &y.d, &D32, &nn};
                launch(fn_gather_fw_, (unsigned)((n * D + 255) / 256), 256, args);
                if (bf16) round_bf16(y.d, (size_t)n * D);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "rmsnorm")
            {
                auto cfg = std::any_cast<std::pair<float, bool>>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const size_t rows = o.in[0]->size() / (size_t)D;
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                int D32 = D, one_plus = cfg.second ? 1 : 0;
                float eps = cfg.first;
                void *args[] = {&x, &w, &y.d, &D32, &eps, &one_plus};
                drv_.LaunchKernel(fn_rms_fw_, (unsigned)rows, 1, 1, 128, 1, 1, 0, stream_, args, nullptr);
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (o.kind == "bias_add")
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                const size_t D = o.in[0]->shape().back();
                CUdeviceptr x = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                long long nn = (long long)n;
                int D32 = (int)D;
                void *args[] = {&x, &b, &y.d, &nn, &D32};
                launch(fn_bias_add_, (unsigned)((n + 255) / 256), 256, args);
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "linear")
            {
                const auto &xs = o.in[0]->shape();
                const auto &ws = o.in[1]->shape();
                const size_t M = xs[0], K = xs[1], N = ws[0];
                shape_out(*o.out[0], {M, N});
                CUdeviceptr x = eff(tp, o, 0, bf16), w = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), M * N * sizeof(float));
                gemm(1 /*T*/, 0, (int)N, (int)M, (int)K, w, (int)K, x, (int)K, 0.f, y.d, (int)N);
                const bool has_bias = o.in.size() > 2 && o.in[2] && o.in[2]->size() == N;
                if (has_bias)
                {
                    CUdeviceptr b = eff(tp, o, 2, bf16);
                    long long nn = (long long)(M * N);
                    int D32 = (int)N;
                    void *args[] = {&y.d, &b, &y.d, &nn, &D32};
                    launch(fn_bias_add_, (unsigned)((nn + 255) / 256), 256, args);
                }
                if (bf16) round_bf16(y.d, M * N);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "matmul")
            {
                const auto &as = o.in[0]->shape();
                const auto &bs = o.in[1]->shape();
                const size_t M = as[0], K = as[1], N = bs[1];
                shape_out(*o.out[0], {M, N});
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), M * N * sizeof(float));
                gemm(0, 0, (int)N, (int)M, (int)K, b, (int)N, a, (int)K, 0.f, y.d, (int)N);
                if (bf16) round_bf16(y.d, M * N);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (o.kind == "ce_head")
            {
                auto st = std::any_cast<std::shared_ptr<loss::ce_head_state<float>>>(o.cache);
                const auto &hs = o.in[0]->shape();
                const auto &ws = o.in[1]->shape();
                const int N = (int)hs[0], D = (int)hs[1], V = (int)ws[0];
                shape_out(*o.out[0], {1});
                const std::string akey = key(&tp, "ce/", o.name);
                CeAux &a = ce_[akey];
                a.n = (size_t)N;
                a.v = (size_t)V;
                if (a.logits) { /* sized below */ }
                DevEntry &lg = slot(akey + "/logits", (size_t)N * V * sizeof(float));
                DevEntry &ls = slot(akey + "/lse", (size_t)N * sizeof(float));
                DevEntry &wk = slot(akey + "/work", (size_t)N * V * sizeof(float));
                a.logits = lg.d;
                a.lse = ls.d;
                a.work = wk.d;
                DevEntry &tg = slot(akey + "/tgt", (size_t)N * sizeof(int64_t));
                if (a.tgt_host != st->cfg.tgt)
                {
                    a.tgt_host = st->cfg.tgt;
                    drv_.MemcpyH2DAsync(tg.d, a.tgt_host.data(), a.tgt_host.size() * sizeof(int64_t), stream_);
                }
                a.tgt = tg.d;
                CUdeviceptr h = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                const std::string lk = key(&tp, "t/", okey);
                DevEntry &loss = slot(lk, sizeof(float));
                drv_.MemsetD32Async(loss.d, 0, 1, stream_);
                gemm(1, 0, V, N, D, w, D, h, D, 0.f, lg.d, V);
                int N32 = N, V32 = V;
                void *args[] = {&lg.d, &tg.d, &ls.d, &loss.d, &N32, &V32};
                drv_.LaunchKernel(fn_ce_rows_, (unsigned)N, 1, 1, 256, 1, 1, 0, stream_, args, nullptr);
                wrote(lk, false);
                return;
            }
            tape_fail("CUDA backend: unsupported forward op '" + o.kind + "'");
        }

        template <typename TapeT>
        inline void Backend::backward(TapeT &tp, op<float> &o, const BackwardConfig *bc)
        {
            std::lock_guard<std::mutex> lk(mu_);
            drv_.CtxSetCurrent(ctx_);
            const bool bf16 = tp.bf16_autocast() && is_bf16_op(o);

            if (o.kind == "silu")
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                long long nn = (long long)n;
                void *args[] = {&x, &g, &dx, &nn};
                launch(fn_silu_bw_, (unsigned)((n + 255) / 256), 256, args);
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (o.kind == "add")
            {
                const size_t n = o.in[0]->size();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr da = 0, db = 0;
                if (!o.gin.empty() && o.gin[0]) da = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                if (o.gin.size() > 1 && o.gin[1]) db = slot(key(&tp, "g/", o.in_names[1]), n * sizeof(float)).d;
                long long nn = (long long)n;
                void *args[] = {&g, &da, &db, &nn};
                launch(fn_add_bw_, (unsigned)((n + 255) / 256), 256, args);
                if (da) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (db) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (o.kind == "gelu_tanh")
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                long long nn = (long long)n;
                void *args[] = {&x, &g, &dx, &nn};
                launch(fn_gelu_bw_, (unsigned)((n + 255) / 256), 256, args);
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (o.kind == "embedding")
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape()[1];
                const long long n = (long long)ids.size();
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids);
                CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[0]), (size_t)o.in[0]->size() * sizeof(float)).d;
                long long nn = n;
                int D32 = D;
                void *args[] = {&dy, &idp, &dw, &D32, &nn};
                launch(fn_emb_bw_, (unsigned)((n * D + 255) / 256), 256, args);
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (o.kind == "gather")
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long n = (long long)ids.size();
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), (size_t)o.in[0]->size() * sizeof(float)).d;
                long long nn = n;
                int D32 = D;
                void *args[] = {&dy, &idp, &dx, &D32, &nn};
                launch(fn_gather_bw_, (unsigned)((n * D + 255) / 256), 256, args);
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (o.kind == "rmsnorm")
            {
                auto cfg = std::any_cast<std::pair<float, bool>>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const size_t rows = o.in[0]->size() / (size_t)D;
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]), o.in[0]->size() * sizeof(float)).d
                                     : 0;
                CUdeviceptr dw = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]), o.in[1]->size() * sizeof(float)).d
                                     : 0;
                int D32 = D, one_plus = cfg.second ? 1 : 0;
                float eps = cfg.first;
                void *args[] = {&x, &w, &dy, &dx, &dw, &D32, &eps, &one_plus};
                drv_.LaunchKernel(fn_rms_bw_, (unsigned)rows, 1, 1, 128, 1, 1, 0, stream_, args, nullptr);
                if (dx) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dw) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (o.kind == "bias_add")
            {
                const size_t n = o.in[0]->size();
                const size_t D = o.in[0]->shape().back();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                    long long nn = (long long)n;
                    void *args[] = {&dx, &g, &nn};
                    launch(fn_add_, (unsigned)((n + 255) / 256), 256, args);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    int M32 = (int)(n / D);
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[1]), D * sizeof(float)).d;
                    int D32 = (int)D;
                    void *args[] = {&g, &db, &M32, &D32};
                    launch(fn_bias_db_, (unsigned)((D + 255) / 256), 256, args);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                return;
            }
            if (o.kind == "linear")
            {
                const size_t M = o.in[0]->shape()[0], K = o.in[0]->shape()[1], N = o.in[1]->shape()[0];
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr w = eff(tp, o, 1, bf16);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), M * K * sizeof(float)).d;
                    gemm(0, 0, (int)K, (int)M, (int)N, w, (int)K, g, (int)N, 1.f, dx, (int)K);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[1]), N * K * sizeof(float)).d;
                    gemm(0, 1, (int)K, (int)N, (int)M, x, (int)K, g, (int)N, 1.f, dw, (int)K);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                if (o.in.size() > 2 && o.in[2] && !o.gin.empty() && o.gin.size() > 2 && o.gin[2])
                {
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[2]), N * sizeof(float)).d;
                    int M32 = (int)M, D32 = (int)N;
                    void *args[] = {&g, &db, &M32, &D32};
                    launch(fn_bias_db_, (unsigned)((N + 255) / 256), 256, args);
                    wrote(key(&tp, "g/", o.in_names[2]), false);
                }
                return;
            }
            if (o.kind == "matmul")
            {
                const size_t M = o.in[0]->shape()[0], K = o.in[0]->shape()[1], N = o.in[1]->shape()[1];
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr da = slot(key(&tp, "g/", o.in_names[0]), M * K * sizeof(float)).d;
                    gemm(1, 0, (int)K, (int)M, (int)N, b, (int)N, g, (int)N, 1.f, da, (int)K);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[1]), K * N * sizeof(float)).d;
                    gemm(0, 1, (int)K, (int)N, (int)M, a, (int)K, g, (int)N, 1.f, db, (int)N);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                return;
            }
            if (o.kind == "ce_head")
            {
                auto st = std::any_cast<std::shared_ptr<loss::ce_head_state<float>>>(o.cache);
                const int N = (int)o.in[0]->shape()[0], D = (int)o.in[0]->shape()[1], V = (int)o.in[1]->shape()[0];
                const std::string akey = key(&tp, "ce/", o.name);
                CeAux &a = ce_[akey];
                if (!a.logits) tape_fail("CUDA ce_head backward before forward");
                CUdeviceptr h = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr gout = grad_ptr(tp, o.out_names[0]);
                float scale = (bc ? bc->ce_scale : 1.f) / (float)N;
                int N32 = N, V32 = V;
                void *args[] = {&a.logits, &a.lse, &a.tgt, &gout, &a.work, &scale, &N32, &V32};
                long long total = (long long)N * V;
                drv_.LaunchKernel(fn_dlogits_, (unsigned)((total + 255) / 256), 1, 1, 256, 1, 1,
                                  0, stream_, args, nullptr);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr dh = slot(key(&tp, "g/", o.in_names[0]), (size_t)N * D * sizeof(float)).d;
                    gemm(0, 0, D, N, V, w, D, a.work, V, 1.f, dh, D);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[1]), (size_t)V * D * sizeof(float)).d;
                    gemm(0, 1, D, V, N, h, D, a.work, V, 1.f, dw, D);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                return;
            }
            tape_fail("CUDA backend: unsupported backward op '" + o.kind + "'");
        }

        template <typename TapeT>
        inline void Backend::adamw(TapeT &tp, const std::string &pname,
                                   tensor_f &w, tensor_f &g, tensor_f &m, tensor_f &v,
                                   float lr, float b1, float b2, float eps, float wd,
                                   float bc1, float bc2, float gs)
        {
            std::lock_guard<std::mutex> lk(mu_);
            drv_.CtxSetCurrent(ctx_);
            const size_t n = w.size();
            if (g.size() != n) return;
            CUdeviceptr dw = upload(key(&tp, "t/", pname), w);
            CUdeviceptr dg = upload(key(&tp, "g/", pname), g);
            DevEntry &em = slot(key(&tp, "m/", pname), n * sizeof(float));
            DevEntry &ev = slot(key(&tp, "v/", pname), n * sizeof(float));
            if (!em.dev) { drv_.MemsetD32Async(em.d, 0, n, stream_); em.dev = true; }
            if (!ev.dev) { drv_.MemsetD32Async(ev.d, 0, n, stream_); ev.dev = true; }
            long long nn = (long long)n;
            void *args[] = {&dw, &dg, &em.d, &ev.d, &nn, &lr, &b1, &b2, &eps, &wd, &bc1, &bc2, &gs};
            launch(fn_adamw_, (unsigned)((n + 255) / 256), 256, args);
            DevEntry &ew = slot(key(&tp, "t/", pname), n * sizeof(float));
            ew.dev = true;
            ew.host = false;
            em.host = false;
            ev.host = false;
            wver_.erase(key(&tp, "w/", pname));
        }

        inline void release_all_for(const void *owner) { backend().release(owner); }

    } // namespace cuda_be
} // namespace Tape

#endif // __TAPE_OPS_CUDA_H__
