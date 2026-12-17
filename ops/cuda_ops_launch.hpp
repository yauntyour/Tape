#ifndef __TAPE_OPS_CUDA_OPS_LAUNCH_H__
#define __TAPE_OPS_CUDA_OPS_LAUNCH_H__
// ============================================================================
// ops/cuda_ops_launch.hpp — C entry points for the MetaModel operator kernels
// compiled in ops/cuda_ops.cu (elementwise, layout, routing, softmax, scatter,
// fcda_erase, fcda, moa).
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>

extern "C"
{
    // ---- elementwise -------------------------------------------------------
    int tape_launch_tanh_fw(const float *x, float *y, long long n, cudaStream_t s);
    int tape_launch_tanh_bw(const float *y, const float *g, float *dx, long long n, cudaStream_t s);
    int tape_launch_sigmoid_fw(const float *x, float *y, long long n, cudaStream_t s);
    int tape_launch_sigmoid_bw(const float *y, const float *g, float *dx, long long n,
                               cudaStream_t s);
    int tape_launch_mul_fw(const float *a, const float *b, float *y, long long n, cudaStream_t s);
    int tape_launch_mul_bw(const float *a, const float *b, const float *g, float *da, float *db,
                           long long n, cudaStream_t s);
    int tape_launch_scale_fw(const float *x, float *y, float alpha, long long n, cudaStream_t s);
    int tape_launch_scale_bw(const float *g, float *dx, float alpha, long long n, cudaStream_t s);
    int tape_launch_swiglu_fw(const float *gu, float *y, int H, long long rows, cudaStream_t s);
    int tape_launch_swiglu_bw(const float *gu, const float *g, float *dgu, int H, long long rows,
                              cudaStream_t s);
    int tape_launch_softmax_fw(const float *x, float *y, long long rows, int cols, int causal_off,
                               cudaStream_t s);
    int tape_launch_softmax_bw(const float *y, const float *dy, float *dx, long long rows, int cols,
                               cudaStream_t s);

    // ---- layout ------------------------------------------------------------
    int tape_launch_split_qkv_fw(const float *x, float *q, float *k, float *v, long long rows, int D,
                                 cudaStream_t s);
    int tape_launch_split_qkv_bw(const float *gq, const float *gk, const float *gv, float *dx,
                                 long long rows, int D, cudaStream_t s);
    int tape_launch_heads_split_fw(const float *x, float *y, int B, int L, int H, int D,
                                   cudaStream_t s);
    int tape_launch_heads_split_bw(const float *g, float *dx, int B, int L, int H, int D,
                                   cudaStream_t s);
    int tape_launch_heads_merge_fw(const float *x, float *y, int B, int L, int H, int D,
                                   cudaStream_t s);
    int tape_launch_heads_merge_bw(const float *g, float *dx, int B, int L, int H, int D,
                                   cudaStream_t s);
    int tape_launch_unit_norm_fw(const float *x, float *y, int D, long long rows, float eps,
                                 cudaStream_t s);
    int tape_launch_unit_norm_bw(const float *x, const float *g, float *dx, int D, long long rows,
                                 float eps, cudaStream_t s);
    int tape_launch_expand_heads_fw(const float *x, float *y, int H, long long rows,
                                    cudaStream_t s);
    int tape_launch_expand_heads_bw(const float *g, float *dx, int H, long long rows,
                                    cudaStream_t s);

    // ---- inter-layer routing ----------------------------------------------
    int tape_launch_row_scale_fw(const float *x, const float *g, float *y, long long rows, int D,
                                 cudaStream_t s);
    int tape_launch_row_scale_bw(const float *x, const float *g, const float *dy, float *dx,
                                 float *dg, long long rows, int D, cudaStream_t s);
    int tape_launch_scalar_scale_fw(const float *x, const float *scale, float *y, long long n,
                                    cudaStream_t s);
    int tape_launch_scalar_scale_bw(const float *x, const float *scale, const float *dy, float *dx,
                                    float *ds, long long n, cudaStream_t s);
    int tape_launch_take_col_fw(const float *x, const int64_t *idx, float *y, long long rows,
                                int C, cudaStream_t s);
    int tape_launch_take_col_bw(const float *g, const int64_t *idx, float *dx, long long rows,
                                int C, cudaStream_t s);
    int tape_launch_summary_fw(const float *x, float *y, int B, int L, int D, int mean,
                               cudaStream_t s);
    int tape_launch_summary_bw(const float *g, float *dx, int B, int L, int D, int mean,
                               cudaStream_t s);
    int tape_launch_router_balance_fw(const float *scores, const float *target, const float *hw,
                                      float *y, int B, int G, float scale, cudaStream_t s);
    int tape_launch_router_balance_bw(const float *scores, const float *target, const float *hw,
                                      const float *gout, float *ds, int B, int G, float aux_scale,
                                      float scale, cudaStream_t s);

    // ---- scatter (plain) ---------------------------------------------------
    int tape_launch_scatter_fw(const float *delta, const int64_t *idx, float *y, long long n,
                               int D, cudaStream_t s);
    int tape_launch_scatter_bw(const float *g, const int64_t *idx, float *dd, long long n, int D,
                               cudaStream_t s);

    // ---- FCDA erase --------------------------------------------------------
    int tape_launch_fcda_erase_fw(const float *bt, const float *kp, const float *ga, const float *sp,
                                  float *bo, int R, int H, int Dk, int G, float eps,
                                  cudaStream_t s);
    int tape_launch_fcda_erase_bw(const float *bt, const float *kp, const float *ga, const float *sp,
                                  const float *g, float *dbt, float *dkp, float *dga, float *dsp,
                                  int R, int H, int Dk, int G, float eps, cudaStream_t s);

    // ---- FCDA recurrence ---------------------------------------------------
    int tape_launch_fcda_fw(const float *q, const float *k, const float *v, const float *b,
                            const float *w, const float *alpha, const float *sv, const float *gamma,
                            float *o, float *states, float *Sfin, float *s_work, int R, int L,
                            int Dk, int Dv, int G, cudaStream_t st);
    int tape_launch_fcda_step_fw(const float *q, const float *k, const float *v, const float *b,
                                 const float *w, const float *alpha, const float *sv,
                                 const float *gamma, const float *Sin, float *o, float *Sout,
                                 int H, int Dk, int Dv, int G, cudaStream_t st);
    int tape_launch_fcda_bw(const float *q, const float *k, const float *v, const float *b,
                            const float *w, const float *alpha, const float *sv,
                            const float *gamma, const float *dop, const float *states,
                            float *dq, float *dk, float *dv, float *db, float *dw, float *dal,
                            float *ds, float *dga, float *adj, int R, int L, int Dk, int Dv,
                            int G, cudaStream_t st, float *scratch);

    // ---- MoA ---------------------------------------------------------------
    int tape_launch_moa_logits_add(const float *logits, const float *bias, const float *residual,
                                   float *out, int N, int E, cudaStream_t s);
    int tape_launch_moa_router(const float *logits, float *scores, int *idx, float *a, float *w,
                               float *wmat, float *cnt, int N, int E, int K, float eps,
                               cudaStream_t s);
    int tape_launch_moa_zero_f32(float *p, long long n, cudaStream_t s);
    int tape_launch_moa_swiglu_acc(const float *gu, const float *wmat, int stride, int col,
                                   float *h, int N, int H, cudaStream_t s);
    int tape_launch_moa_swiglu_bw(const float *gu, const float *dh, const float *wmat, int stride,
                                  int col, float *dgu, float *dwraw, int N, int H,
                                  cudaStream_t s);
    int tape_launch_moa_accum_rowscale(const float *src, const float *wmat, int stride, int col,
                                       float *dst, int N, int D, cudaStream_t s);
    int tape_launch_moa_gs(const float *g, const float *wmat, int stride, int col, float *gs,
                           int N, int D, cudaStream_t s);
    int tape_launch_moa_dot_rows(const float *a, const float *b, float *out, int stride, int col,
                                 int N, int D, cudaStream_t s);
    int tape_launch_moa_aux_grad(const float *gaux, const float *up_cnt, const float *down_cnt,
                                 float *ds_up, float *ds_down, int N, int E, int K, float coef,
                                 float aux_scale, cudaStream_t s);
    int tape_launch_moa_topk_adj(float *ds, const float *a, const float *dwraw, const int *idx,
                                 int N, int E, int K, float eps, cudaStream_t s);
    int tape_launch_moa_softmax_bwd(const float *scores, const float *ds, float *dl, int N, int E,
                                    int accum, cudaStream_t s);
    int tape_launch_moa_aux_fw(const float *up_scores, const float *down_scores,
                               const float *up_cnt, const float *down_cnt, float *y, int N, int E,
                               int K, float coef, cudaStream_t s);
    int tape_launch_moa_bias_db(const float *g, float *db, int N, int E, cudaStream_t s);
    int tape_launch_moa_gather_rows(const float *x, const int *rows, float *out, int M, int D,
                                    cudaStream_t s);
    int tape_launch_moa_gather_rows_scale(const float *x, const int *rows, const float *wts,
                                          float *out, int M, int D, cudaStream_t s);
    int tape_launch_moa_sparse_swiglu_acc(const float *gu, const int *rows, const float *wts,
                                          float *h, int M, int H, cudaStream_t s);
    int tape_launch_moa_sparse_acc(const float *src, const int *rows, const float *wts,
                                   float *dst, int M, int D, cudaStream_t s);
    int tape_launch_moa_scatter_add(const float *src, const int *rows, float *dst, int M, int D,
                                    cudaStream_t s);
    int tape_launch_moa_sparse_dot(const float *g, const float *y, const int *rows, float *dwr,
                                   int stride, int col, int M, int D, cudaStream_t s);
    int tape_launch_moa_sparse_swiglu_bw(const float *gu, const float *dh, const int *rows,
                                         const float *wts, float *dgu, float *dwr, int stride,
                                         int col, int M, int H, cudaStream_t s);
    int tape_launch_moa_scatter_add_dot(const float *src, const int *rows, const float *hrows,
                                        const float *wts, float *dst, float *dwr, int stride,
                                        int col, int M, int H, cudaStream_t s);
    // Padded fixed-shape (device-side grouped, host-sync-free) MoA helpers.
    int tape_launch_moa_build_groups_pad(const int *idx, const float *w, int *rows, float *wts,
                                         int *cursor, int N, int E, int K, cudaStream_t s);
    int tape_launch_moa_gather_rows_pad(const float *x, const int *rows, const float *cnt_e,
                                        float *out, int N, int D, cudaStream_t s);
    int tape_launch_moa_gather_rows_scale_pad(const float *x, const int *rows, const float *wts,
                                              const float *cnt_e, float *out, int N, int D,
                                              cudaStream_t s);
    int tape_launch_moa_sparse_swiglu_acc_pad(const float *gu, const int *rows, const float *wts,
                                              const float *cnt_e, float *h, int N, int H,
                                              cudaStream_t s);
    int tape_launch_moa_sparse_acc_pad(const float *src, const int *rows, const float *wts,
                                       const float *cnt_e, float *dst, int N, int D,
                                       cudaStream_t s);
    int tape_launch_moa_scatter_add_pad(const float *src, const int *rows, const float *cnt_e,
                                        float *dst, int N, int D, cudaStream_t s);
    int tape_launch_moa_sparse_swiglu_bw_pad(const float *gu, const float *dh, const int *rows,
                                             const float *wts, const float *cnt_e, float *dgu,
                                             float *dwr, int stride, int col, int N, int H,
                                             cudaStream_t s);
    int tape_launch_moa_scatter_add_dot_pad(const float *src, const int *rows,
                                            const float *hrows, const float *wts,
                                            const float *cnt_e, float *dst, float *dwr,
                                            int stride, int col, int N, int H, cudaStream_t s);

    // ---- vision / multimodal + exact GELU / LayerNorm / dense MHA ----------
    // Implemented in ops/cuda_vision.cu.
    int tape_launch_gelu_exact_fw(const float *x, float *y, long long n, cudaStream_t s);
    int tape_launch_gelu_exact_bw(const float *x, const float *g, float *dx, long long n,
                                  cudaStream_t s);
    int tape_launch_copy_f32(const float *x, float *y, long long n, cudaStream_t s);
    int tape_launch_layernorm_fw(const float *x, const float *g, const float *b, float *y,
                                 long long rows, int D, float eps, cudaStream_t s);
    int tape_launch_layernorm_bw(const float *x, const float *g, const float *dy, float *dx,
                                 float *dg, float *db, long long rows, int D, float eps,
                                 cudaStream_t s);
    // lse/dsum are [B*H*S] scratch buffers owned by the backend (see the MHA
    // dispatch in ops/cuda.hpp); bwd_dq must run before bwd_dkv.
    int tape_launch_mha_fw(const float *q, const float *k, const float *v, float *o, float *lse,
                           int B, int S, int H, int Dh, int causal, float scale, cudaStream_t s);
    int tape_launch_mha_bwd_dq(const float *q, const float *k, const float *v, const float *dy,
                               const float *lse, float *dq, float *dsum, int B, int S, int H,
                               int Dh, int causal, float scale, cudaStream_t s);
    int tape_launch_mha_bwd_dkv(const float *q, const float *k, const float *v, const float *dy,
                                const float *lse, const float *dsum, float *dk, float *dv, int B,
                                int S, int H, int Dh, int causal, float scale, cudaStream_t s);
    // order[p]: block-major row of raster patch p; inv[row]: raster patch of a row.
    int tape_launch_vision_patch_gather(const float *img, const int64_t *order,
                                        float *patchbuf, int P, int C, int T, int H, int W,
                                        int ph, int pw, cudaStream_t s);
    int tape_launch_vision_patch_scatter(const float *patchgrad, const int64_t *inv,
                                         float *dimg, int P, int C, int T, int H, int W, int ph,
                                         int pw, cudaStream_t s);
    int tape_launch_vision_pos_embed_fw(const float *table, float *y, const int64_t *idx,
                                        const float *wgt, int P, int D, long long npos,
                                        cudaStream_t s);
    int tape_launch_vision_pos_embed_bw(const float *dy, float *dtable, const int64_t *idx,
                                        const float *wgt, int P, int D, long long npos,
                                        cudaStream_t s);
    int tape_launch_vision_rope_fw(const float *x, float *y, const int64_t *pos,
                                   const float *inv_freq, int P, int H, int Dh, cudaStream_t s);
    int tape_launch_vision_rope_bw(const float *dy, float *dx, const int64_t *pos,
                                   const float *inv_freq, int P, int H, int Dh, cudaStream_t s);


}

#endif // __TAPE_OPS_CUDA_OPS_LAUNCH_H__
