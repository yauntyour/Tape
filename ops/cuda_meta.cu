// ============================================================================
// ops/cuda_meta.cu — device kernels for the fused operator families
// (ew_chain / ew_reduce / gemm_epi, see ops/meta.hpp).
//
// The stage math deliberately duplicates the *existing* unfused kernels
// (tape_silu_fw uses __expf, tape_sigmoid_fw_k uses expf, tape_gelu_fw uses
// tanhf, the bf16 rounding is the same bit trick), so a fused graph is
// bit-identical to the unfused one on the device — the same invariant the CPU
// side has.
//
// Unlike the CPU kernels -- which walk a tile through a scratch buffer -- these
// keep the whole chain in registers: a stage's output is written once to its own
// tensor (the transparency contract) and the value continues in a register.
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>
#include "cuda_pdl.cuh"
#include "cuda_meta_launch.hpp"

#define TAPE_META_BLOCKS(n) (unsigned)(((long long)(n) + 255) / 256)
#define TAPE_META_END() return (int)cudaGetLastError()

// Tape::meta::EW ids (ops/meta.hpp)
enum
{
    TEW_SCALE = 1, TEW_CLAMP, TEW_ADD, TEW_SUB, TEW_MUL, TEW_DIV, TEW_ADDSCALE,
    TEW_RELU, TEW_SILU, TEW_SIGMOID, TEW_TANH, TEW_GELU_TANH
};

__device__ __forceinline__ float tape_bf16r(float v)
{
    unsigned u = __float_as_uint(v);
    u += ((u >> 16) & 1u) + 0x7FFFu;
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ int tape_stage_binary(int op)
{
    return op == TEW_ADD || op == TEW_SUB || op == TEW_MUL || op == TEW_DIV || op == TEW_ADDSCALE;
}

__device__ __forceinline__ float tape_stage_f(const tape_stage_desc &s, float x, float z)
{
    switch (s.op)
    {
    case TEW_SCALE:    return x * s.k;
    case TEW_ADD:      return x + z;
    case TEW_SUB:      return x - z;
    case TEW_MUL:      return x * z;
    case TEW_DIV:      return x / z;
    case TEW_ADDSCALE: return x + s.k * z;
    case TEW_CLAMP:    return x < s.lo ? s.lo : (x > s.hi ? s.hi : x);
    case TEW_RELU:     return x > 0.f ? x : 0.f;
    case TEW_SILU:     return x / (1.f + __expf(-x));
    case TEW_SIGMOID:  return 1.f / (1.f + expf(-x));
    case TEW_TANH:     return tanhf(x);
    case TEW_GELU_TANH:
    {
        float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.f + tanhf(u));
    }
    default: return x;
    }
}

// Apply one stage's adjoint to `g` (dL/d stage output) in place, producing
// dL/d stage input, and return the second operand's contribution in `gz`.
// Every expression keeps the *same association* as the unfused kernel it
// replaces (silu_bw computes (g*s)*(1+x-x*s), not g*(s*(...))): a different
// grouping costs 1 ULP and would break the bit-parity of the rewrite.
// Which operands a stage's adjoint actually reads: bit0 = the stage input x,
// bit1 = the stage output y.  Loading both unconditionally costs two extra
// streaming reads per stage — on a 3-stage chain that is 40% more read traffic
// than the unfused operators, which is enough to make the fused kernel a net
// loss.  The switch is uniform across a warp, so the skipped loads are simply
// predicated off.
__device__ __forceinline__ int tape_stage_needs(int op)
{
    switch (op)
    {
    case TEW_SCALE: case TEW_ADD: case TEW_SUB: case TEW_ADDSCALE: return 0;
    case TEW_MUL: case TEW_DIV: case TEW_CLAMP: case TEW_RELU: return 1;
    case TEW_SILU: case TEW_GELU_TANH: return 1;
    case TEW_SIGMOID: case TEW_TANH: return 2;
    default: return 3;
    }
}

__device__ __forceinline__ void tape_stage_back(const tape_stage_desc &s, float x, float y,
                                                float z, float &g, float &gz)
{
    gz = 0.f;
    switch (s.op)
    {
    case TEW_SCALE:    g = s.k * g; break;
    case TEW_ADD:      gz = g; break;
    case TEW_SUB:      gz = -1.f * g; break;
    case TEW_MUL:      gz = x * g; g = z * g; break;
    case TEW_DIV:      gz = (-x / (z * z)) * g; g = (1.f / z) * g; break;
    case TEW_ADDSCALE: gz = s.k * g; break;
    case TEW_CLAMP:    if (!(x >= s.lo && x <= s.hi)) g = 0.f; break;
    case TEW_RELU:     if (!(x > 0.f)) g = 0.f; break;
    case TEW_SILU:
    {
        float sg = 1.f / (1.f + __expf(-x));
        g = (g * sg) * (1.f + x - x * sg);
        break;
    }
    case TEW_SIGMOID:  g = (g * y) * (1.f - y); break;
    case TEW_TANH:     g = g * (1.f - y * y); break;
    case TEW_GELU_TANH:
    {
        float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float t = tanhf(u);
        float du = 0.7978845608028654f * (1.f + 3.f * 0.044715f * x * x);
        g = g * (0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * du);
        break;
    }
    default: break;
    }
}

// A BF16-tagged op rounds its input, computes, then rounds its output.
__device__ __forceinline__ float tape_stage_apply(const tape_stage_desc &s, float x, float z,
                                                  int bf16)
{
    if (s.round && bf16) x = tape_bf16r(x);
    float y = tape_stage_f(s, x, z);
    if (s.round && bf16) y = tape_bf16r(y);
    return y;
}

// ---------------------------------------------------------------------------
// elementwise chain
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_ew_chain_fw_k(const float *x, const float *z, float *d0,
                                              float *d1, float *d2, tape_stage_desc s0,
                                              tape_stage_desc s1, tape_stage_desc s2, int k,
                                              int bf16, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const float zi = z ? z[i] : 0.f;
        float v = x[i];
        v = tape_stage_apply(s0, v, zi, bf16);
        if (k == 1) { d0[i] = v; }
        else
        {
            d0[i] = v;
            v = tape_stage_apply(s1, v, zi, bf16);
            if (k == 2) { d1[i] = v; }
            else
            {
                d1[i] = v;
                v = tape_stage_apply(s2, v, zi, bf16);
                d2[i] = v;
            }
        }
    }
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_ew_chain_fw(const float *x, const float *z, float *d0, float *d1,
                                       float *d2, tape_stage_desc s0, tape_stage_desc s1,
                                       tape_stage_desc s2, int k, int bf16, long long n,
                                       cudaStream_t s)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_ew_chain_fw_k, TAPE_META_BLOCKS(n), 256, 0, s, x, z, d0, d1, d2, s0,
                        s1, s2, k, bf16, n);
    TAPE_META_END();
}

// The backward reads the stage outputs (they are real tensors), walks the chain
// backwards in registers, and accumulates into the input gradients.
extern "C" __global__ void tape_ew_chain_bw_k(const float *x, const float *z, const float *o0,
                                              const float *o1, const float *o2, const float *gy,
                                              float *gm0, float *gm1, float *dx, float *dz,
                                              tape_stage_desc s0, tape_stage_desc s1,
                                              tape_stage_desc s2, int k, int bf16, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const float zi = z ? z[i] : 0.f;
        float g = gy[i];
        // Unrolled over k: a runtime-indexed `o[j]` / `S[j]` local array would be
        // placed in local memory on the device and dominate the kernel.
#define TAPE_BACK_STEP(S, XP, YP)                                              \
    do {                                                                       \
        const int nd_ = tape_stage_needs((S).op);                              \
        const float xj_ = (nd_ & 1) ? (XP)[i] : 0.f;                           \
        const float yj_ = (nd_ & 2) ? (YP)[i] : 0.f;                           \
        const float xe_ = ((S).round && bf16) ? tape_bf16r(xj_) : xj_;         \
        float gz_ = 0.f;                                                       \
        tape_stage_back((S), xe_, yj_, zi, g, gz_);                            \
        if (dz && tape_stage_binary((S).op)) dz[i] += gz_;                     \
    } while (0)
        if (k == 3)
        {
            TAPE_BACK_STEP(s2, o1, o2);
            if (gm1) gm1[i] += g;
            TAPE_BACK_STEP(s1, o0, o1);
            if (gm0) gm0[i] += g;
            TAPE_BACK_STEP(s0, x, o0);
        }
        else if (k == 2)
        {
            TAPE_BACK_STEP(s1, o0, o1);
            if (gm0) gm0[i] += g;
            TAPE_BACK_STEP(s0, x, o0);
        }
        else
        {
            TAPE_BACK_STEP(s0, x, o0);
        }
#undef TAPE_BACK_STEP
        if (dx) dx[i] += g;
    }
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_ew_chain_bw(const float *x, const float *z, const float *o0,
                                       const float *o1, const float *o2, const float *gy,
                                       float *gm0, float *gm1, float *dx, float *dz,
                                       tape_stage_desc s0, tape_stage_desc s1,
                                       tape_stage_desc s2, int k, int bf16, long long n,
                                       cudaStream_t s)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_ew_chain_bw_k, TAPE_META_BLOCKS(n), 256, 0, s, x, z, o0, o1, o2, gy,
                        gm0, gm1, dx, dz, s0, s1, s2, k, bf16, n);
    TAPE_META_END();
}

// ---------------------------------------------------------------------------
// ew_reduce forward: the elementwise chain AND the reduction partials in one
// kernel.  The decomposition and the accumulation order are exactly the ones
// tape_sum_all_part_k uses (one contiguous chunk per block, strided per-thread
// double accumulation, same tree), so the value is bit-identical to the unfused
// `chain -> sum_all` pair while the last stage's output is read once instead of
// twice.
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_ew_reduce_fw_k(const float *x, const float *z, float *d0,
                                               float *d1, float *d2, double *part,
                                               tape_stage_desc s0, tape_stage_desc s1,
                                               tape_stage_desc s2, int k, int bf16, long long n,
                                               long long chunk)
{
    TAPE_PDL_SYNC();
    __shared__ double red[256];
    const long long s = (long long)blockIdx.x * chunk;
    const long long e = (s + chunk < n) ? (s + chunk) : n;
    const int t = threadIdx.x;
    double acc = 0.0;
    for (long long i = s + t; i < e; i += blockDim.x)
    {
        const float zi = z ? z[i] : 0.f;
        float v = x[i];
        v = tape_stage_apply(s0, v, zi, bf16);
        if (k == 1) { d0[i] = v; }
        else
        {
            d0[i] = v;
            v = tape_stage_apply(s1, v, zi, bf16);
            if (k == 2) { d1[i] = v; }
            else
            {
                d1[i] = v;
                v = tape_stage_apply(s2, v, zi, bf16);
                d2[i] = v;
            }
        }
        acc += (double)v;
    }
    red[t] = acc;
    __syncthreads();
    for (int st = (int)blockDim.x / 2; st > 0; st >>= 1)
    {
        if (t < st) red[t] += red[t + st];
        __syncthreads();
    }
    if (t == 0) part[blockIdx.x] = red[0];
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_ew_reduce_fw(const float *x, const float *z, float *d0, float *d1,
                                        float *d2, double *part, int nblocks, tape_stage_desc s0,
                                        tape_stage_desc s1, tape_stage_desc s2, int k, int bf16,
                                        long long n, cudaStream_t s)
{
    if (n <= 0) return 0;
    if (nblocks < 1) nblocks = 1;
    const long long chunk = (n + nblocks - 1) / nblocks;
    TAPE_PDL_LAUNCH(tape_ew_reduce_fw_k, (unsigned)nblocks, 256, 0, s, x, z, d0, d1, d2, part, s0,
                    s1, s2, k, bf16, n, chunk);
    TAPE_META_END();
}

// ---------------------------------------------------------------------------
// gemm_epi epilogue: +bias, the producer's bf16 rounding (in place on mid), then
// the epilogue stages.
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_gemm_epi_epi_k(float *mid, const float *bias, int cols,
                                               const float *z, float *d0, float *d1, float *d2,
                                               tape_stage_desc s0, tape_stage_desc s1,
                                               tape_stage_desc s2, int k, int gemm_round,
                                               int bf16, long long n)
{
    TAPE_PDL_SYNC();
    // 2-D grid: (ceil(cols/256), rows) so the bias index is blockIdx-free of any
    // integer division — a 64-bit `i % cols` per element costs more than the pass
    // it sits in on this side.
    const long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= (long long)cols) return;
    const long long i = (long long)blockIdx.y * (long long)cols + col;
    if (i < n)
    {
        float v = mid[i];
        if (bias) v += bias[col];
        if (gemm_round && bf16) v = tape_bf16r(v);
        mid[i] = v; // mid0 keeps the producer's (biased, rounded) output
        const float zi = z ? z[i] : 0.f;
        v = tape_stage_apply(s0, v, zi, bf16);
        if (k == 1) { d0[i] = v; }
        else
        {
            d0[i] = v;
            v = tape_stage_apply(s1, v, zi, bf16);
            if (k == 2) { d1[i] = v; }
            else
            {
                d1[i] = v;
                v = tape_stage_apply(s2, v, zi, bf16);
                d2[i] = v;
            }
        }
    }
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_gemm_epi_epilogue(float *mid, const float *bias, int cols,
                                             const float *z, float *d0, float *d1, float *d2,
                                             tape_stage_desc s0, tape_stage_desc s1,
                                             tape_stage_desc s2, int k, int gemm_round, int bf16,
                                             long long n, cudaStream_t s)
{
    if (n > 0 && cols > 0)
    {
        const unsigned gx = (unsigned)(((long long)cols + 255) / 256);
        const unsigned gy = (unsigned)(n / (long long)cols);
        dim3 grid(gx, gy > 0 ? gy : 1);
        TAPE_PDL_LAUNCH(tape_gemm_epi_epi_k, grid, 256, 0, s, mid, bias, cols, z, d0, d1, d2, s0,
                        s1, s2, k, gemm_round, bf16, n);
    }
    TAPE_META_END();
}

// ---------------------------------------------------------------------------
// deterministic sum_all: one double partial per block, then an ordered reduce
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_sum_all_part_k(const float *x, double *part, long long n,
                                               long long chunk)
{
    TAPE_PDL_SYNC();
    __shared__ double red[256];
    const long long s = (long long)blockIdx.x * chunk;
    const long long e = (s + chunk < n) ? (s + chunk) : n;
    const int t = threadIdx.x;
    double acc = 0.0;
    for (long long i = s + t; i < e; i += blockDim.x) acc += (double)x[i];
    red[t] = acc;
    __syncthreads();
    for (int st = (int)blockDim.x / 2; st > 0; st >>= 1)
    {
        if (t < st) red[t] += red[t + st];
        __syncthreads();
    }
    if (t == 0) part[blockIdx.x] = red[0];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_sum_all_final_k(const double *part, int nb, float *y)
{
    double acc = 0.0;
    for (int i = 0; i < nb; ++i) acc += part[i];
    y[0] = (float)acc;
}

extern "C" int tape_launch_sum_all_final(const double *part, int nblocks, float *y,
                                         cudaStream_t s)
{
    tape_sum_all_final_k<<<1, 1, 0, s>>>(part, nblocks, y);
    TAPE_META_END();
}

extern "C" int tape_launch_sum_all_fw(const float *x, double *part, int nblocks, float *y,
                                      long long n, cudaStream_t s)
{
    if (n <= 0)
    {
        cudaMemsetAsync(y, 0, sizeof(float), s);
        return (int)cudaGetLastError();
    }
    if (nblocks < 1) nblocks = 1;
    const long long chunk = (n + nblocks - 1) / nblocks;
    TAPE_PDL_LAUNCH(tape_sum_all_part_k, (unsigned)nblocks, 256, 0, s, x, part, n, chunk);
    tape_sum_all_final_k<<<1, 1, 0, s>>>(part, nblocks, y);
    TAPE_META_END();
}

extern "C" __global__ void tape_sum_all_bw_k(float *dx, const float *g, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += g[0];
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_sum_all_bw(float *dx, const float *g, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_sum_all_bw_k, TAPE_META_BLOCKS(n), 256, 0, s, dx, g, n);
    TAPE_META_END();
}
