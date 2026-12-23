#ifndef __TAPE_OPS_CUDA_LAUNCH_H__
#define __TAPE_OPS_CUDA_LAUNCH_H__
// ============================================================================
// ops/cuda_launch.hpp — C entry points implemented in cuda_kernels.cu.
//
// The kernels are compiled by nvcc at build time and statically linked against
// the CUDA runtime (no NVRTC, no runtime LoadLibrary/dlopen).  Every launcher
// returns a cudaError_t cast to int (0 = success) so the host backend can turn
// a failed launch into a loud Tape error.
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>

extern "C"
{
    int tape_launch_fill(float *p, float v, long long n, cudaStream_t s);
    int tape_launch_round_bf16(float *p, long long n, cudaStream_t s);
    int tape_launch_round_copy(const float *x, float *y, long long n, cudaStream_t s);

    int tape_launch_add_inplace(float *dst, const float *src, long long n, cudaStream_t s);
    int tape_launch_add_fw(const float *a, const float *b, float *y, long long n, cudaStream_t s);
    int tape_launch_add_bw(const float *g, float *da, float *db, long long n, cudaStream_t s);

    int tape_launch_silu_fw(const float *x, float *y, long long n, cudaStream_t s);
    int tape_launch_silu_bw(const float *x, const float *g, float *dx, long long n, cudaStream_t s);
    int tape_launch_gelu_fw(const float *x, float *y, long long n, cudaStream_t s);
    int tape_launch_gelu_bw(const float *x, const float *g, float *dx, long long n, cudaStream_t s);

    int tape_launch_emb_fw(const float *w, const int64_t *ids, float *y, int D, long long n,
                           cudaStream_t s);
    int tape_launch_emb_bw(const float *dy, const int64_t *ids, float *dw, int D, long long n,
                           cudaStream_t s);
    int tape_launch_gather_fw(const float *x, const int64_t *ids, float *y, int D, long long n,
                              cudaStream_t s);
    int tape_launch_gather_bw(const float *dy, const int64_t *ids, float *dx, int D, long long n,
                              cudaStream_t s);

    int tape_launch_rms_fw(const float *x, const float *w, float *y, int D, float eps, int one_plus,
                           unsigned rows, cudaStream_t s);
    int tape_launch_rms_bw(const float *x, const float *w, const float *dy, float *dx, float *dw,
                           int D, float eps, int one_plus, unsigned rows, cudaStream_t s);

    int tape_launch_bias_add(const float *x, const float *b, float *y, long long n, int D,
                             cudaStream_t s);
    int tape_launch_bias_db(const float *g, float *db, int M, int D, cudaStream_t s);

    int tape_launch_ce_rows(const float *logits, const int64_t *tgt, float *lse, float *loss,
                            int N, int V, cudaStream_t s);
    int tape_launch_dlogits(const float *logits, const float *lse, const int64_t *tgt,
                            const float *gout, float *p, float scale, int N, int V,
                            cudaStream_t s);

    int tape_launch_sum_sq(const float *x, long long n, double *out, cudaStream_t s);

    int tape_launch_adamw(float *w, const float *g, float *m, float *v, long long n, float lr,
                          float b1, float b2, float eps, float wd, float bc1, float bc2,
                          float gs, cudaStream_t s);

    int tape_launch_muon_buf(float *buf, const float *g, long long n, float mu, cudaStream_t s);
    int tape_launch_muon_nesterov(const float *buf, const float *g, float *X, long long R,
                                  long long C, int transposed, float mu, int nesterov,
                                  cudaStream_t s);
    int tape_launch_muon_scale(float *x, long long n, float s, cudaStream_t st);
    int tape_launch_muon_bcomb(float *B, const float *A, long long n, float b, float c,
                               cudaStream_t s);
    int tape_launch_muon_axpby(float *X, const float *Y, long long n, float a, cudaStream_t s);
    int tape_launch_muon_apply(float *w, const float *X, long long R, long long C,
                               int transposed, float decay, float lr_adj, cudaStream_t s);

    int tape_launch_lce_reduce(const float *tile, const int64_t *tgt, float *mx, float *sum,
                               float *tl, int N, int C, int v0, cudaStream_t s);
    int tape_launch_lce_prob(float *tile, const float *lse, const int64_t *tgt,
                             const float *gout, const float *rowscale, const float *repdot,
                             float lam, int C, int v0, float scale, unsigned N, cudaStream_t s);
    int tape_launch_lce_loss(const float *mx, const float *sum, const float *tl, float *lse,
                             float *loss, float *tok, int N, cudaStream_t s);
    // docs/TokenTrace.md / docs/Backward.md: sparse n-gram repeat penalty
    int tape_launch_lce_rep_dot(const float *h, const float *w, const float *lse,
                                const int32_t *rows, const int32_t *cols, const float *vals,
                                int nrep, int D, float *dot, cudaStream_t s);
    int tape_launch_lce_rep_add(float *tile, const float *h, const float *w, const float *lse,
                                const int32_t *rows, const int32_t *cols, const float *vals,
                                int nrep, int D, int C, int v0, float coef, cudaStream_t s);
    int tape_launch_lce_rep_loss(const float *dot, float *loss, int N, float lam,
                                 cudaStream_t s);
}

#endif // __TAPE_OPS_CUDA_LAUNCH_H__
