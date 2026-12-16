#ifndef __TAPE_TEST_EMU_CUDA_RUNTIME_H__
#define __TAPE_TEST_EMU_CUDA_RUNTIME_H__
// ============================================================================
// tests/emu/cuda_runtime.h — host-side emulation of the CUDA subset used by
// ops/cuda_vision.cu, so that the kernels can be compiled as plain C++ and
// numerically compared against the CPU operators on a machine without nvcc
// (nvcc needs cl.exe on Windows, which is often unavailable).
//
// What is emulated:
//   * thread index space (blockIdx / threadIdx / blockDim) — one block runs at
//     a time and its threads are real std::threads, so __syncthreads() is a
//     real barrier (the block reductions in the kernels need it);
//   * `__shared__` — because only one block is live at a time, a function-local
//     `static` array is block-shared storage, exactly what the kernels expect;
//   * atomicAdd on float (std::atomic_ref), the math intrinsics and a couple of
//     dim3 / cudaStream_t / cudaError_t declarations.
//
// Not emulated: warp-level intrinsics (the kernels deliberately avoid them so
// this harness stays possible), shared-memory size limits, coalescing and
// anything performance related.  This is a correctness harness, not a
// simulator.
// ============================================================================

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __constant__

struct emu_dim3
{
    unsigned x = 1, y = 1, z = 1;
};
using dim3 = emu_dim3;

using cudaStream_t = void *;
using cudaError_t = int;
inline cudaError_t cudaGetLastError() { return 0; }

extern thread_local emu_dim3 emu_thread_idx_;
extern thread_local emu_dim3 emu_block_idx_;
extern thread_local emu_dim3 emu_block_dim_;

#define threadIdx (emu_thread_idx_)
#define blockIdx (emu_block_idx_)
#define blockDim (emu_block_dim_)

// ---- block barrier ---------------------------------------------------------
struct emu_barrier
{
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int generation = 0;
    int total = 1;

    void wait()
    {
        std::unique_lock<std::mutex> lk(mu);
        const int gen = generation;
        if (++arrived == total)
        {
            arrived = 0;
            ++generation;
            cv.notify_all();
            return;
        }
        cv.wait(lk, [&] { return generation != gen; });
    }
};

extern thread_local emu_barrier *emu_barrier_;

inline void __syncthreads()
{
    if (emu_barrier_) emu_barrier_->wait();
}

inline void atomicAdd(float *addr, float v)
{
    std::atomic_ref<float> ref(*addr);
    float expect = ref.load();
    while (!ref.compare_exchange_weak(expect, expect + v)) {}
}

// CUDA math intrinsics (used unqualified by the kernels).
//
// MSVC ships erff/expf/logf/sinf/... as *intrinsic* functions (declared in
// <cmath> and marked #pragma intrinsic), so redefining them is a hard error
// (C2169).  There the global-namespace declarations from <cmath> are already
// what the kernels call; only the CUDA-specific rsqrtf has to be supplied.
#if !defined(_MSC_VER)
inline float erff(float x) { return std::erf(x); }
inline float expf(float x) { return std::exp(x); }
inline float logf(float x) { return std::log(x); }
inline float cosf(float x) { return std::cos(x); }
inline float sinf(float x) { return std::sin(x); }
inline float tanhf(float x) { return std::tanh(x); }
inline float fmaxf(float a, float b) { return a > b ? a : b; }
inline float fminf(float a, float b) { return a < b ? a : b; }
#endif
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }

// ---- launch ----------------------------------------------------------------
template <typename Kernel, typename... Args>
int emu_launch(Kernel kernel, emu_dim3 grid, unsigned block, Args... args)
{
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx)
            {
                emu_barrier bar;
                bar.total = (int)block;
                std::vector<std::thread> pool;
                pool.reserve(block);
                for (unsigned t = 0; t < block; ++t)
                    pool.emplace_back([=, &bar] {
                        emu_thread_idx_ = {t, 0, 0};
                        emu_block_idx_ = {bx, by, bz};
                        emu_block_dim_ = {block, 1, 1};
                        emu_barrier_ = &bar;
                        kernel(args...);
                    });
                for (auto &th : pool) th.join();
            }
    return 0;
}

// Kernel launches go through this macro (ops/cuda_pdl.cuh defines the real one
// only for nvcc; for the host build this emulated version is used).  Launchers
// pass either a dim3 or a plain 1-D block count.
inline emu_dim3 emu_make_dim3(unsigned g) { return emu_dim3{g, 1, 1}; }
inline emu_dim3 emu_make_dim3(emu_dim3 g) { return g; }

#define TAPE_PDL_LAUNCH(kernel, _grid, _block, _smem, _stream, ...)                       \
    do                                                                                    \
    {                                                                                     \
        const int _rc =                                                                   \
            emu_launch(kernel, emu_make_dim3(_grid), (unsigned)(_block), __VA_ARGS__);     \
        if (_rc != 0) return _rc;                                                         \
    } while (0)

#endif // __TAPE_TEST_EMU_CUDA_RUNTIME_H__
