#ifndef __TAPE_CUDA_PDL_CUH__
#define __TAPE_CUDA_PDL_CUH__
// ============================================================================
// cuda_pdl.cuh — Programmatic Dependent Launch helpers.
// ============================================================================
#include <cuda_runtime.h>

extern "C"
{
    extern int tape_pdl_enabled;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TAPE_PDL_SYNC() ::cudaGridDependencySynchronize()
#define TAPE_PDL_TRIGGER() do { __threadfence(); ::cudaTriggerProgrammaticLaunchCompletion(); } while (0)
#else
#define TAPE_PDL_SYNC() ((void)0)
#define TAPE_PDL_TRIGGER() ((void)0)
#endif

#if defined(__CUDACC__)
#define TAPE_PDL_LAUNCH(kernel, _grid, _block, _smem, _stream, ...)                     \
    do {                                                                               \
        if (tape_pdl_enabled)                                                          \
        {                                                                              \
            cudaLaunchConfig_t _cfg = {};                                              \
            _cfg.gridDim = dim3(_grid);                                                \
            _cfg.blockDim = dim3(_block);                                              \
            _cfg.dynamicSmemBytes = (size_t)(_smem);                                   \
            _cfg.stream = (_stream);                                                   \
            cudaLaunchAttribute _attr[1];                                              \
            _attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;          \
            _attr[0].val.programmaticStreamSerializationAllowed = 1;                   \
            _cfg.attrs = _attr;                                                        \
            _cfg.numAttrs = 1;                                                         \
            const cudaError_t _e = cudaLaunchKernelEx(&_cfg, kernel, __VA_ARGS__);     \
            if (_e != cudaSuccess) return (int)_e;                                     \
        }                                                                              \
        else                                                                           \
        {                                                                              \
            kernel<<<_grid, _block, _smem, _stream>>>(__VA_ARGS__);                    \
        }                                                                              \
    } while (0)
#endif

#endif // __TAPE_CUDA_PDL_CUH__
