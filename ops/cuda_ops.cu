// ============================================================================
// ops/cuda_ops.cu — compiled CUDA kernels for the MetaModel operators (part 1:
// elementwise, layout, routing, softmax, scatter, fcda_erase).
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>
#include "cuda_pdl.cuh"

#define TAPE_OPS_BLOCKS(n) (unsigned)(((long long)(n) + 255) / 256)
#define TAPE_OPS_END() return (int)cudaGetLastError()

// ===========================================================================
// Elementwise
// ===========================================================================
extern "C" __global__ void tape_tanh_fw_k(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(x[i]);
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_tanh_fw(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_tanh_fw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_tanh_bw_k(const float *y, const float *g, float *dx, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += g[i] * (1.f - y[i] * y[i]);
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_tanh_bw(const float *y, const float *g, float *dx, long long n,
                                   cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_tanh_bw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, y, g, dx, n);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_sigmoid_fw_k(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.f / (1.f + expf(-x[i]));
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_sigmoid_fw(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_sigmoid_fw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_sigmoid_bw_k(const float *y, const float *g, float *dx,
                                             long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += g[i] * y[i] * (1.f - y[i]);
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_sigmoid_bw(const float *y, const float *g, float *dx, long long n,
                                      cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_sigmoid_bw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, y, g, dx, n);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_mul_fw_k(const float *a, const float *b, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] * b[i];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_mul_fw(const float *a, const float *b, float *y, long long n,
                                  cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_mul_fw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, a, b, y, n);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_mul_bw_k(const float *a, const float *b, const float *g,
                                         float *da, float *db, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (da) da[i] += b[i] * g[i];
        if (db) db[i] += a[i] * g[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_mul_bw(const float *a, const float *b, const float *g, float *da,
                                  float *db, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_mul_bw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, a, b, g, da, db, n);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_scale_fw_k(const float *x, float *y, float alpha, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = alpha * x[i];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_scale_fw(const float *x, float *y, float alpha, long long n,
                                    cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_scale_fw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, x, y, alpha, n);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_scale_bw_k(const float *g, float *dx, float alpha, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += alpha * g[i];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_scale_bw(const float *g, float *dx, float alpha, long long n,
                                    cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_scale_bw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, g, dx, alpha, n);
    TAPE_OPS_END();
}

// SwiGLU: gu:[rows, 2H] = [gate | up] -> y:[rows, H] = silu(gate)*up
extern "C" __global__ void tape_swiglu_fw_k(const float *gu, float *y, int H, long long rows)
{
    TAPE_PDL_SYNC();
    long long r = blockIdx.x;
    if (r >= rows) return;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
    {
        float gv = gu[r * 2 * H + i];
        float uv = gu[r * 2 * H + H + i];
        float s = 1.f / (1.f + expf(-gv));
        y[r * H + i] = gv * s * uv;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_swiglu_fw(const float *gu, float *y, int H, long long rows,
                                     cudaStream_t s)
{
    if (rows > 0) TAPE_PDL_LAUNCH(tape_swiglu_fw_k, (unsigned)rows, 128, 0, s, gu, y, H, rows);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_swiglu_bw_k(const float *gu, const float *g, float *dgu, int H,
                                            long long rows)
{
    TAPE_PDL_SYNC();
    long long r = blockIdx.x;
    if (r >= rows) return;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
    {
        float gv = gu[r * 2 * H + i];
        float uv = gu[r * 2 * H + H + i];
        float s = 1.f / (1.f + expf(-gv));
        float dv = g[r * H + i];
        dgu[r * 2 * H + i] += dv * uv * s * (1.f + gv - gv * s);
        dgu[r * 2 * H + H + i] += dv * gv * s;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_swiglu_bw(const float *gu, const float *g, float *dgu, int H,
                                     long long rows, cudaStream_t s)
{
    if (rows > 0) TAPE_PDL_LAUNCH(tape_swiglu_bw_k, (unsigned)rows, 128, 0, s, gu, g, dgu, H, rows);
    TAPE_OPS_END();
}

// Softmax over the last axis; one thread per row (router logits are tiny).
extern "C" __global__ void tape_softmax_fw_k(const float *x, float *y, long long rows, int cols,
                                             int causal_off)
{
    TAPE_PDL_SYNC();
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *p = x + r * cols;
    float *o = y + r * cols;
    long long limit = cols;
    if (causal_off >= 0)
    {
        long long keep = r + causal_off;
        if (keep + 1 < limit) limit = keep + 1;
    }
    float mx = -3.402823466e+38f;
    for (long long i = 0; i < limit; ++i) mx = fmaxf(mx, p[i]);
    if (limit <= 0) mx = 0.f;
    float sum = 0.f;
    for (long long i = 0; i < limit; ++i)
    {
        float e = expf(p[i] - mx);
        o[i] = e;
        sum += e;
    }
    float inv = sum > 0.f ? 1.f / sum : 0.f;
    for (long long i = 0; i < limit; ++i) o[i] *= inv;
    for (long long i = limit; i < cols; ++i) o[i] = 0.f;
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_softmax_fw(const float *x, float *y, long long rows, int cols,
                                      int causal_off, cudaStream_t s)
{
    if (rows > 0)
        TAPE_PDL_LAUNCH(tape_softmax_fw_k, (unsigned)((rows + 127) / 128), 128, 0, s, x, y, rows, cols, causal_off);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_softmax_bw_k(const float *y, const float *dy, float *dx,
                                             long long rows, int cols)
{
    TAPE_PDL_SYNC();
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *p = y + r * cols;
    const float *d = dy + r * cols;
    float *g = dx + r * cols;
    float dot = 0.f;
    for (int i = 0; i < cols; ++i) dot += p[i] * d[i];
    for (int i = 0; i < cols; ++i) g[i] += p[i] * (d[i] - dot);
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_softmax_bw(const float *y, const float *dy, float *dx, long long rows,
                                      int cols, cudaStream_t s)
{
    if (rows > 0)
        TAPE_PDL_LAUNCH(tape_softmax_bw_k, (unsigned)((rows + 127) / 128), 128, 0, s, y, dy, dx, rows, cols);
    TAPE_OPS_END();
}

// ===========================================================================
// Layout helpers
// ===========================================================================
extern "C" __global__ void tape_split_qkv_fw_k(const float *x, float *q, float *k, float *v,
                                               long long rows, int D)
{
    TAPE_PDL_SYNC();
    long long total = rows * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        long long r = i / D;
        int d = (int)(i - r * D);
        long long base = r * 3 * D;
        q[i] = x[base + d];
        k[i] = x[base + D + d];
        v[i] = x[base + 2 * D + d];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_split_qkv_fw(const float *x, float *q, float *k, float *v, long long rows,
                                        int D, cudaStream_t s)
{
    long long total = rows * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_split_qkv_fw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, x, q, k, v, rows, D);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_split_qkv_bw_k(const float *gq, const float *gk, const float *gv,
                                               float *dx, long long rows, int D)
{
    TAPE_PDL_SYNC();
    long long total = rows * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        long long r = i / D;
        int d = (int)(i - r * D);
        long long base = r * 3 * D;
        if (gq) dx[base + d] += gq[i];
        if (gk) dx[base + D + d] += gk[i];
        if (gv) dx[base + 2 * D + d] += gv[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_split_qkv_bw(const float *gq, const float *gk, const float *gv,
                                        float *dx, long long rows, int D, cudaStream_t s)
{
    long long total = rows * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_split_qkv_bw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, gq, gk, gv, dx, rows, D);
    TAPE_OPS_END();
}

// heads_split: [B*L, H*D] -> [B*H, L, D]
extern "C" __global__ void tape_heads_split_fw_k(const float *x, float *y, int B, int L, int H,
                                                 int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)B * L * H * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        int d = (int)(i % D);
        long long t1 = i / D;
        int h = (int)(t1 % H);
        t1 /= H;
        int t = (int)(t1 % L);
        int b = (int)(t1 / L);
        long long src = (((long long)b * L + t) * H + h) * D + d;
        long long dst = (((long long)b * H + h) * L + t) * D + d;
        y[dst] = x[src];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_heads_split_fw(const float *x, float *y, int B, int L, int H, int D,
                                          cudaStream_t s)
{
    long long total = (long long)B * L * H * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_heads_split_fw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, x, y, B, L, H, D);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_heads_split_bw_k(const float *g, float *dx, int B, int L, int H,
                                                 int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)B * L * H * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        int d = (int)(i % D);
        long long t1 = i / D;
        int h = (int)(t1 % H);
        t1 /= H;
        int t = (int)(t1 % L);
        int b = (int)(t1 / L);
        long long src = (((long long)b * L + t) * H + h) * D + d;
        long long dst = (((long long)b * H + h) * L + t) * D + d;
        dx[src] += g[dst];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_heads_split_bw(const float *g, float *dx, int B, int L, int H, int D,
                                          cudaStream_t s)
{
    long long total = (long long)B * L * H * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_heads_split_bw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, g, dx, B, L, H, D);
    TAPE_OPS_END();
}

// heads_merge: [B*H, L, D] -> [B*L, H*D]
extern "C" __global__ void tape_heads_merge_fw_k(const float *x, float *y, int B, int L, int H,
                                                 int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)B * L * H * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        int d = (int)(i % D);
        long long t1 = i / D;
        int h = (int)(t1 % H);
        t1 /= H;
        int t = (int)(t1 % L);
        int b = (int)(t1 / L);
        long long pos = (((long long)b * L + t) * H + h) * D + d;
        long long hm = (((long long)b * H + h) * L + t) * D + d;
        y[pos] = x[hm];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_heads_merge_fw(const float *x, float *y, int B, int L, int H, int D,
                                          cudaStream_t s)
{
    long long total = (long long)B * L * H * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_heads_merge_fw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, x, y, B, L, H, D);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_heads_merge_bw_k(const float *g, float *dx, int B, int L, int H,
                                                 int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)B * L * H * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        int d = (int)(i % D);
        long long t1 = i / D;
        int h = (int)(t1 % H);
        t1 /= H;
        int t = (int)(t1 % L);
        int b = (int)(t1 / L);
        long long pos = (((long long)b * L + t) * H + h) * D + d;
        long long hm = (((long long)b * H + h) * L + t) * D + d;
        dx[hm] += g[pos];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_heads_merge_bw(const float *g, float *dx, int B, int L, int H, int D,
                                          cudaStream_t s)
{
    long long total = (long long)B * L * H * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_heads_merge_bw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, g, dx, B, L, H, D);
    TAPE_OPS_END();
}

// unit_norm_heads: per-row (head slice) L2 normalisation
extern "C" __global__ void tape_unit_norm_fw_k(const float *x, float *y, int D, long long rows,
                                               float eps)
{
    TAPE_PDL_SYNC();
    long long r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float red[256];
    const float *src = x + r * D;
    float *dst = y + r * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += src[d] * src[d];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = 1.f / (sqrtf(red[0]) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d] * inv;
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_unit_norm_fw(const float *x, float *y, int D, long long rows, float eps,
                                        cudaStream_t s)
{
    if (rows > 0) TAPE_PDL_LAUNCH(tape_unit_norm_fw_k, (unsigned)rows, 128, 0, s, x, y, D, rows, eps);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_unit_norm_bw_k(const float *x, const float *g, float *dx, int D,
                                               long long rows, float eps)
{
    TAPE_PDL_SYNC();
    long long r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float red[256];
    const float *src = x + r * D;
    const float *gr = g + r * D;
    float *dst = dx + r * D;
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += src[d] * src[d];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float n = sqrtf(red[0]);
    const float inv = 1.f / (n + eps);
    __syncthreads();
    float dot = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dot += src[d] * gr[d];
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float dotv = red[0];
    const float c2 = n > 0.f ? dotv / ((n + eps) * (n + eps) * n) : 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        dst[d] += gr[d] * inv - c2 * src[d];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_unit_norm_bw(const float *x, const float *g, float *dx, int D,
                                        long long rows, float eps, cudaStream_t s)
{
    if (rows > 0) TAPE_PDL_LAUNCH(tape_unit_norm_bw_k, (unsigned)rows, 128, 0, s, x, g, dx, D, rows, eps);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_expand_heads_fw_k(const float *x, float *y, int H, long long rows)
{
    TAPE_PDL_SYNC();
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows)
        for (int h = 0; h < H; ++h) y[r * H + h] = x[r];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_expand_heads_fw(const float *x, float *y, int H, long long rows,
                                           cudaStream_t s)
{
    if (rows > 0)
        TAPE_PDL_LAUNCH(tape_expand_heads_fw_k, (unsigned)((rows + 255) / 256), 256, 0, s, x, y, H, rows);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_expand_heads_bw_k(const float *g, float *dx, int H, long long rows)
{
    TAPE_PDL_SYNC();
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows)
    {
        float acc = 0.f;
        for (int h = 0; h < H; ++h) acc += g[r * H + h];
        dx[r] += acc;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_expand_heads_bw(const float *g, float *dx, int H, long long rows,
                                           cudaStream_t s)
{
    if (rows > 0)
        TAPE_PDL_LAUNCH(tape_expand_heads_bw_k, (unsigned)((rows + 255) / 256), 256, 0, s, g, dx, H, rows);
    TAPE_OPS_END();
}

// ===========================================================================
// Routing ops
// ===========================================================================
extern "C" __global__ void tape_row_scale_fw_k(const float *x, const float *g, float *y,
                                               long long rows, int D)
{
    TAPE_PDL_SYNC();
    long long total = rows * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        long long r = i / D;
        y[i] = g[r] * x[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_row_scale_fw(const float *x, const float *g, float *y, long long rows,
                                        int D, cudaStream_t s)
{
    long long total = rows * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_row_scale_fw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, x, g, y, rows, D);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_row_scale_bw_dx_k(const float *g, const float *dy, float *dx,
                                                  long long rows, int D)
{
    TAPE_PDL_SYNC();
    long long total = rows * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        long long r = i / D;
        dx[i] += g[r] * dy[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" __global__ void tape_row_scale_bw_dg_k(const float *x, const float *dy, float *dg,
                                                  long long rows, int D)
{
    TAPE_PDL_SYNC();
    long long r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float red[256];
    float acc = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += dy[r * D + d] * x[r * D + d];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dg[r] += red[0];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_row_scale_bw(const float *x, const float *g, const float *dy,
                                        float *dx, float *dg, long long rows, int D,
                                        cudaStream_t s)
{
    if (rows > 0)
    {
        if (dx)
        {
            long long total = rows * D;
            TAPE_PDL_LAUNCH(tape_row_scale_bw_dx_k, TAPE_OPS_BLOCKS(total), 256, 0, s, g, dy, dx, rows, D);
        }
        if (dg) TAPE_PDL_LAUNCH(tape_row_scale_bw_dg_k, (unsigned)rows, 128, 0, s, x, dy, dg, rows, D);
    }
    TAPE_OPS_END();
}

extern "C" __global__ void tape_scalar_scale_fw_k(const float *x, const float *sc, float *y,
                                                  long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = sc[0] * x[i];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_scalar_scale_fw(const float *x, const float *sc, float *y, long long n,
                                           cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_scalar_scale_fw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, x, sc, y, n);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_scalar_scale_bw_k(const float *x, const float *sc,
                                                  const float *dy, float *dx, float *ds,
                                                  long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (dx) dx[i] += sc[0] * dy[i];
        if (ds) atomicAdd(ds, dy[i] * x[i]);
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_scalar_scale_bw(const float *x, const float *sc, const float *dy,
                                           float *dx, float *ds, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_scalar_scale_bw_k, TAPE_OPS_BLOCKS(n), 256, 0, s, x, sc, dy, dx, ds, n);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_take_col_fw_k(const float *x, const int64_t *idx, float *y,
                                              long long rows, int C)
{
    TAPE_PDL_SYNC();
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) y[r] = x[r * C + idx[r]];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_take_col_fw(const float *x, const int64_t *idx, float *y,
                                       long long rows, int C, cudaStream_t s)
{
    if (rows > 0)
        TAPE_PDL_LAUNCH(tape_take_col_fw_k, (unsigned)((rows + 255) / 256), 256, 0, s, x, idx, y, rows, C);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_take_col_bw_k(const float *g, const int64_t *idx, float *dx,
                                              long long rows, int C)
{
    TAPE_PDL_SYNC();
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) dx[r * C + idx[r]] += g[r];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_take_col_bw(const float *g, const int64_t *idx, float *dx,
                                       long long rows, int C, cudaStream_t s)
{
    if (rows > 0)
        TAPE_PDL_LAUNCH(tape_take_col_bw_k, (unsigned)((rows + 255) / 256), 256, 0, s, g, idx, dx, rows, C);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_summary_fw_k(const float *x, float *y, int B, int L, int D,
                                             int mean)
{
    TAPE_PDL_SYNC();
    int b = blockIdx.x;
    if (b >= B) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
    {
        if (!mean)
        {
            y[b * D + d] = x[((long long)b * L + L - 1) * D + d];
        }
        else
        {
            float acc = 0.f;
            for (int l = 0; l < L; ++l) acc += x[((long long)b * L + l) * D + d];
            y[b * D + d] = acc / (float)L;
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_summary_fw(const float *x, float *y, int B, int L, int D, int mean,
                                      cudaStream_t s)
{
    if (B > 0) TAPE_PDL_LAUNCH(tape_summary_fw_k, (unsigned)B, 128, 0, s, x, y, B, L, D, mean);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_summary_bw_k(const float *g, float *dx, int B, int L, int D,
                                             int mean)
{
    TAPE_PDL_SYNC();
    int b = blockIdx.x;
    if (b >= B) return;
    if (!mean)
    {
        for (int d = threadIdx.x; d < D; d += blockDim.x)
            dx[((long long)b * L + L - 1) * D + d] += g[b * D + d];
    }
    else
    {
        for (int d = threadIdx.x; d < D; d += blockDim.x)
        {
            float v = g[b * D + d] / (float)L;
            for (int l = 0; l < L; ++l) dx[((long long)b * L + l) * D + d] += v;
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_summary_bw(const float *g, float *dx, int B, int L, int D, int mean,
                                      cudaStream_t s)
{
    if (B > 0) TAPE_PDL_LAUNCH(tape_summary_bw_k, (unsigned)B, 128, 0, s, g, dx, B, L, D, mean);
    TAPE_OPS_END();
}

extern "C" __global__ void tape_router_balance_fw_k(const float *scores, const float *target,
                                                    const float *hw, float *y, int B, int G,
                                                    float scale)
{
    TAPE_PDL_SYNC();
    double acc = 0.0;
    for (int j = 0; j < G; ++j)
    {
        double colsum = 0.0;
        for (int b = 0; b < B; ++b) colsum += (double)scores[b * G + j];
        const double mean = colsum / (double)B;
        const double d = mean - (double)target[j];
        acc += (double)hw[j] * d * d;
    }
    y[0] = (float)((double)scale * acc);
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_router_balance_fw(const float *scores, const float *target,
                                             const float *hw, float *y, int B, int G, float scale,
                                             cudaStream_t s)
{
    TAPE_PDL_LAUNCH(tape_router_balance_fw_k, 1, 1, 0, s, scores, target, hw, y, B, G, scale);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_router_balance_bw_k(const float *scores, const float *target,
                                                    const float *hw, const float *gout, float *ds,
                                                    int B, int G, float aux_scale, float scale)
{
    TAPE_PDL_SYNC();
    const int j = threadIdx.x;
    if (j >= G) return;
    const float g = gout[0] * aux_scale * scale;
    double colsum = 0.0;
    for (int b = 0; b < B; ++b) colsum += (double)scores[b * G + j];
    const double mean = colsum / (double)B;
    const float k = g * hw[j] * 2.f * (float)(mean - (double)target[j]) / (float)B;
    for (int b = 0; b < B; ++b) ds[b * G + j] += k;
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_router_balance_bw(const float *scores, const float *target,
                                             const float *hw, const float *gout, float *ds, int B,
                                             int G, float aux_scale, float scale, cudaStream_t s)
{
    if (G > 0) TAPE_PDL_LAUNCH(tape_router_balance_bw_k, 1, G <= 256 ? G : 256, 0, s, scores, target, hw, gout, ds, B, G, aux_scale, scale);
    TAPE_OPS_END();
}

// ===========================================================================
// Plain scatter
// ===========================================================================
extern "C" __global__ void tape_scatter_fw_k(const float *delta, const int64_t *idx, float *y,
                                             long long n, int D)
{
    TAPE_PDL_SYNC();
    long long total = n * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        long long r = i / D;
        int d = (int)(i - r * D);
        atomicAdd(y + idx[r] * D + d, delta[i]);
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_scatter_fw(const float *delta, const int64_t *idx, float *y,
                                      long long n, int D, cudaStream_t s)
{
    long long total = n * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_scatter_fw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, delta, idx, y, n, D);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_scatter_bw_k(const float *g, const int64_t *idx, float *dd,
                                             long long n, int D)
{
    TAPE_PDL_SYNC();
    long long total = n * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        long long r = i / D;
        int d = (int)(i - r * D);
        dd[i] += g[idx[r] * D + d];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_scatter_bw(const float *g, const int64_t *idx, float *dd,
                                      long long n, int D, cudaStream_t s)
{
    long long total = n * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_scatter_bw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, g, idx, dd, n, D);
    TAPE_OPS_END();
}

// ===========================================================================
// FCDA erase (beta budget)
// ===========================================================================
extern "C" __global__ void tape_fcda_erase_fw_k(const float *bt, const float *kp, const float *ga,
                                                const float *sp, float *bo, int R, int H, int Dk,
                                                int G, float eps)
{
    TAPE_PDL_SYNC();
    long long rh = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (rh >= (long long)R * H) return;
    const size_t kb = (size_t)rh * Dk;
    float n2 = 0.f;
    for (int d = 0; d < Dk; ++d) n2 += kp[kb + d] * kp[kb + d];
    float smax = sp[(size_t)rh * G];
    for (int g = 1; g < G; ++g) smax = fmaxf(smax, sp[(size_t)rh * G + g]);
    const float gain = ga[rh] * smax * n2;
    const float cap = fmaxf(1.96f - gain, 0.f);
    const float beta = fminf(bt[rh], cap);
    const float inv = 1.f / (sqrtf(n2) + eps);
    for (int d = 0; d < Dk; ++d) bo[kb + d] = beta * kp[kb + d] * inv;
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_fcda_erase_fw(const float *bt, const float *kp, const float *ga,
                                         const float *sp, float *bo, int R, int H, int Dk, int G,
                                         float eps, cudaStream_t s)
{
    long long total = (long long)R * H;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_fcda_erase_fw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, bt, kp, ga, sp, bo, R, H, Dk, G, eps);
    TAPE_OPS_END();
}
extern "C" __global__ void tape_fcda_erase_bw_k(const float *bt, const float *kp, const float *ga,
                                                const float *sp, const float *g, float *dbt,
                                                float *dkp, float *dga, float *dsp, int R, int H,
                                                int Dk, int G, float eps)
{
    TAPE_PDL_SYNC();
    long long rh = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (rh >= (long long)R * H) return;
    const size_t kb = (size_t)rh * Dk;
    float n2 = 0.f;
    for (int d = 0; d < Dk; ++d) n2 += kp[kb + d] * kp[kb + d];
    const float n = sqrtf(n2);
    int amax = 0;
    float smax = sp[(size_t)rh * G];
    for (int gg = 1; gg < G; ++gg)
        if (sp[(size_t)rh * G + gg] > smax)
        {
            smax = sp[(size_t)rh * G + gg];
            amax = gg;
        }
    const float gain = ga[rh] * smax * n2;
    const float cap = fmaxf(1.96f - gain, 0.f);
    const bool capped = bt[rh] > cap;
    const bool cap_live = capped && (1.96f - gain) > 0.f;
    const float beta = capped ? cap : bt[rh];
    const float inv = 1.f / (n + eps);
    float kdotg = 0.f;
    for (int d = 0; d < Dk; ++d) kdotg += g[kb + d] * kp[kb + d];
    const float dbeta = kdotg * inv;
    if (cap_live)
    {
        if (dga) dga[rh] -= dbeta * smax * n2;
        if (dsp) dsp[(size_t)rh * G + amax] -= dbeta * ga[rh] * n2;
    }
    if (dbt) dbt[rh] += capped ? 0.f : dbeta;
    if (dkp)
    {
        const float c2 = n > 0.f ? kdotg / ((n + eps) * (n + eps) * n) : 0.f;
        const float viagain = cap_live ? -dbeta * ga[rh] * smax * 2.f : 0.f;
        for (int d = 0; d < Dk; ++d)
        {
            const float direct = beta * (g[kb + d] * inv - c2 * kp[kb + d]);
            dkp[kb + d] += direct + viagain * kp[kb + d];
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_fcda_erase_bw(const float *bt, const float *kp, const float *ga,
                                         const float *sp, const float *g, float *dbt, float *dkp,
                                         float *dga, float *dsp, int R, int H, int Dk, int G,
                                         float eps, cudaStream_t s)
{
    long long total = (long long)R * H;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_fcda_erase_bw_k, TAPE_OPS_BLOCKS(total), 256, 0, s, bt, kp, ga, sp, g, dbt, dkp,
                                                                    dga, dsp, R, H, Dk, G, eps);
    TAPE_OPS_END();
}
