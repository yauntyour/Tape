#ifndef __TAPE_OPS_CUDA_HIPPO_REPLAY_LAUNCH_H__
#define __TAPE_OPS_CUDA_HIPPO_REPLAY_LAUNCH_H__
// Launchers implemented in ops/cuda_hippo_replay.cu (HippoReplay memory).
#include <cuda_runtime.h>

extern "C"
{
    // Content-addressed read of the stored FCDA rank-1 factors (math.tex §2-3):
    // inputs q, Z, K, U, B, A, C, rho, hit -> outputs mu (write factor term) and
    // mb (forget factor term); the backward differentiates w.r.t. q only.
    int tape_launch_hippo_replay_read_fw(const float *q, const float *Z, const float *K,
                                         const float *U, const float *B, const float *A,
                                         const float *C, const float *rho, const float *hit,
                                         float *mu, float *mb, int N, int M, int r, int P,
                                         int d, float tau, float k0, float k1, float k2,
                                         cudaStream_t st);
    int tape_launch_hippo_replay_read_bw(const float *q, const float *Z, const float *K,
                                         const float *U, const float *B, const float *A,
                                         const float *C, const float *rho, const float *hit,
                                         const float *gmu, const float *gmb, float *dq, int N,
                                         int M, int r, int P, int d, float tau, float k0,
                                         float k1, float k2, cudaStream_t st);

    // FCDA chunk with carried state (streaming pretraining), ops/cuda_ops2.cu.
    int tape_launch_fcda_chunk_fw(const float *q, const float *k, const float *v, const float *b,
                                  const float *w, const float *alpha, const float *sv,
                                  const float *gamma, const float *Sinit, float *o, float *states,
                                  float *Sout, float *s_work, int R, int L, int Dk, int Dv,
                                  int G, float *uo, cudaStream_t st);
    int tape_launch_fcda_chunk_bw(const float *q, const float *k, const float *v, const float *b,
                                  const float *w, const float *alpha, const float *sv,
                                  const float *gamma, const float *dop, const float *states,
                                  float *dq, float *dk, float *dv, float *db, float *dw,
                                  float *dal, float *ds, float *dga, float *dSinit, float *adj,
                                  int R, int L, int Dk, int Dv, int G, cudaStream_t st);
}
#endif
