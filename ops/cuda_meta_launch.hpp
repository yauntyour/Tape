#ifndef __TAPE_CUDA_META_LAUNCH_HPP__
#define __TAPE_CUDA_META_LAUNCH_HPP__
// ============================================================================
// ops/cuda_meta_launch.hpp — declarations for the fused-operator kernels
// (ops/cuda_meta.cu): ew_chain / ew_reduce epilogue chains and the gemm_epi
// epilogue pass.
//
// `tape_stage_desc::op` carries a Tape::meta::EW id (ops/meta.hpp); the device
// switch in cuda_meta.cu mirrors those ids.
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>

extern "C"
{
    struct tape_stage_desc
    {
        int op;      // Tape::meta::EW
        float k;     // Scale / AddScale factor
        float lo;    // Clamp bounds
        float hi;
        int round;   // this op was BF16-tagged: round input and output
    };

    // y/x/z staged elementwise chain.  d0..d2 are the per-stage destinations
    // (d[j] = output of stage j); unused ones are null.
    int tape_launch_ew_chain_fw(const float *x, const float *z, float *d0, float *d1, float *d2,
                                tape_stage_desc s0, tape_stage_desc s1, tape_stage_desc s2,
                                int k, int bf16, long long n, cudaStream_t s);

    // Reverse walk.  o0..o2 are the stage outputs (device values), gy is dL/d(last
    // stage output), gm0/gm1 the grad buffers of the intermediate outputs, dx/dz
    // the input gradients (accumulated, null when not needed).
    int tape_launch_ew_chain_bw(const float *x, const float *z, const float *o0, const float *o1,
                                const float *o2, const float *gy, float *gm0, float *gm1,
                                float *dx, float *dz, tape_stage_desc s0, tape_stage_desc s1,
                                tape_stage_desc s2, int k, int bf16, long long n, cudaStream_t s);

    // mid (in/out) gets +bias, the producer's bf16 rounding, then the stages.
    int tape_launch_gemm_epi_epilogue(float *mid, const float *bias, int cols, const float *z,
                                      float *d0, float *d1, float *d2, tape_stage_desc s0,
                                      tape_stage_desc s1, tape_stage_desc s2, int k,
                                      int gemm_round, int bf16, long long n, cudaStream_t s);

    // Deterministic two-phase sum_all (block partials in double, then one thread
    // reduces them in order) so fused and unfused graphs agree bit for bit.
    int tape_launch_sum_all_fw(const float *x, double *part, int nblocks, float *y, long long n,
                               cudaStream_t s);
    int tape_launch_sum_all_bw(float *dx, const float *g, long long n, cudaStream_t s);
    // Second phase of sum_all on its own, for the ew_reduce kernel which already
    // produced the partials while applying the chain.
    int tape_launch_sum_all_final(const double *part, int nblocks, float *y, cudaStream_t s);
    // ew_reduce forward: chain + reduction partials in a single kernel (same
    // decomposition and accumulation order as tape_sum_all_part_k).
    int tape_launch_ew_reduce_fw(const float *x, const float *z, float *d0, float *d1, float *d2,
                                 double *part, int nblocks, tape_stage_desc s0,
                                 tape_stage_desc s1, tape_stage_desc s2, int k, int bf16,
                                 long long n, cudaStream_t s);
}

#endif // __TAPE_CUDA_META_LAUNCH_HPP__
