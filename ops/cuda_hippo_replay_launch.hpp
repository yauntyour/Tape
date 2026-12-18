#ifndef __TAPE_OPS_CUDA_HIPPO_REPLAY_LAUNCH_H__
#define __TAPE_OPS_CUDA_HIPPO_REPLAY_LAUNCH_H__
// Launchers implemented in ops/cuda_hippo_replay.cu (HippoReplay memory).
#include <cuda_runtime.h>

extern "C"
{
    int tape_launch_hippo_replay_read_fw(const float *q, const float *K, const float *V,
                                         const float *C, const float *rho, const float *hit,
                                         float *out, int N, int M, int r, int P, int dq,
                                         int dm, float k0, float k1, float k2,
                                         cudaStream_t st);
    int tape_launch_hippo_replay_read_bw(const float *q, const float *K, const float *V,
                                         const float *C, const float *rho, const float *hit,
                                         const float *dout, float *dq_out, int N, int M, int r,
                                         int P, int dq, int dm, float k0, float k1, float k2,
                                         cudaStream_t st);
    int tape_launch_hippo_replay_retr_fw(const float *q, const float *K, const float *V,
                                         const float *C, const float *rho, float *out, int N,
                                         int M, int r, int dq, int dm, float tau,
                                         cudaStream_t st);
    int tape_launch_hippo_replay_retr_bw(const float *q, const float *K, const float *V,
                                         const float *C, const float *rho, const float *gout,
                                         float *dq_out, int N, int M, int r, int dq, int dm,
                                         float tau, float ls, cudaStream_t st);
    int tape_launch_hippo_replay_quant_fw(const float *vtilde, const float *q, const float *K,
                                          const float *V, const float *C, const float *rho,
                                          float *out, int N, int M, int r, int dq, int dm,
                                          cudaStream_t st);
    int tape_launch_hippo_replay_quant_bw(const float *vtilde, const float *q, const float *K,
                                          const float *V, const float *C, const float *rho,
                                          const float *gout, float *dv_out, int N, int M, int r,
                                          int dq, int dm, float ls, cudaStream_t st);

    // FCDA chunk with carried state (streaming pretraining), ops/cuda_ops2.cu.
    int tape_launch_fcda_chunk_fw(const float *q, const float *k, const float *v, const float *b,
                                  const float *w, const float *alpha, const float *sv,
                                  const float *gamma, const float *Sinit, float *o, float *states,
                                  float *Sout, float *s_work, int R, int L, int Dk, int Dv,
                                  int G, cudaStream_t st);
    int tape_launch_fcda_chunk_bw(const float *q, const float *k, const float *v, const float *b,
                                  const float *w, const float *alpha, const float *sv,
                                  const float *gamma, const float *dop, const float *states,
                                  float *dq, float *dk, float *dv, float *db, float *dw,
                                  float *dal, float *ds, float *dga, float *dSinit, float *adj,
                                  int R, int L, int Dk, int Dv, int G, cudaStream_t st);
}
#endif
