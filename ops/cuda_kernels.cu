// ============================================================================
// ops/cuda_kernels.cu — compiled CUDA kernels + C launch shims for Tape.
//
// Built by nvcc at compile time (CUDA language in CMake) and linked directly
// against CUDA::cudart / CUDA::cublas.  No runtime NVRTC compilation and no
// LoadLibrary/dlopen of the CUDA runtime.
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>
#include "cuda_pdl.cuh"

extern "C" { int tape_pdl_enabled = 1; }

#define TAPE_BLOCKS(n) (unsigned)(((long long)(n) + 255) / 256)

extern "C" __global__ void tape_fill(float *p, float v, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
    TAPE_PDL_TRIGGER();
}

// round-to-nearest-even, bit-identical to TensorN bfloat16
extern "C" __global__ void tape_round_bf16(float *p, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        unsigned u = __float_as_uint(p[i]);
        u += ((u >> 16) & 1u) + 0x7FFFu;
        p[i] = __uint_as_float(u & 0xFFFF0000u);
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_round_copy(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        unsigned u = __float_as_uint(x[i]);
        u += ((u >> 16) & 1u) + 0x7FFFu;
        y[i] = __uint_as_float(u & 0xFFFF0000u);
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_add(float *dst, const float *src, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_add_fw(const float *a, const float *b, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_add_bw(const float *g, float *da, float *db, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (da) da[i] += g[i];
        if (db) db[i] += g[i];
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_gelu_fw(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float v = x[i];
        float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.f + tanhf(u));
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_gelu_bw(const float *x, const float *g, float *dx, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float v = x[i];
        float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        float t = tanhf(u);
        float du = 0.7978845608028654f * (1.f + 3.f * 0.044715f * v * v);
        dx[i] += g[i] * (0.5f * (1.f + t) + 0.5f * v * (1.f - t * t) * du);
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_emb_fw(const float *w, const int64_t *ids, float *y, int D,
                                       long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        long long id = ids[r];
        y[i] = id >= 0 ? w[id * D + c] : 0.f;
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_emb_bw(const float *dy, const int64_t *ids, float *dw, int D,
                                       long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        long long id = ids[r];
        if (id >= 0) atomicAdd(dw + id * D + c, dy[i]);
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_gather_fw(const float *x, const int64_t *ids, float *y, int D,
                                          long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        y[i] = x[ids[r] * D + c];
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_gather_bw(const float *dy, const int64_t *ids, float *dx, int D,
                                          long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * D;
    if (i < total)
    {
        long long r = i / D;
        int c = (int)(i - r * D);
        atomicAdd(dx + ids[r] * D + c, dy[i]);
    }
    TAPE_PDL_TRIGGER();
}

// one block per row; D is the feature dimension.
extern "C" __global__ void tape_rms_fw(const float *x, const float *w, float *y, int D, float eps,
                                       int one_plus)
{
    TAPE_PDL_SYNC();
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
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_rms_bw(const float *x, const float *w, const float *dy, float *dx,
                                       float *dw, int D, float eps, int one_plus)
{
    TAPE_PDL_SYNC();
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
    __syncthreads();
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
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_silu_fw(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] / (1.f + __expf(-x[i]));
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_silu_bw(const float *x, const float *g, float *dx, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float s = 1.f / (1.f + __expf(-x[i]));
        dx[i] += g[i] * s * (1.f + x[i] - x[i] * s);
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_bias_add(const float *x, const float *b, float *y, long long n,
                                         int D)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + b[(int)(i % D)];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_bias_db(const float *g, float *db, int M, int D)
{
    TAPE_PDL_SYNC();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < D)
    {
        float s = 0.f;
        for (int m = 0; m < M; ++m) s += g[(long long)m * D + c];
        db[c] += s;
    }
    TAPE_PDL_TRIGGER();
}

// row-wise log-sum-exp + mean NLL; loss is atomically accumulated.
extern "C" __global__ void tape_ce_rows(const float *logits, const int64_t *tgt, float *lse,
                                        float *loss, int N, int V)
{
    TAPE_PDL_SYNC();
    __shared__ float red[256];
    int r = blockIdx.x;
    const float *row = logits + (long long)r * V;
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
    __syncthreads();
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
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_dlogits(const float *logits, const float *lse,
                                        const int64_t *tgt, const float *gout, float *p,
                                        float scale, int N, int V)
{
    TAPE_PDL_SYNC();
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
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_adamw(float *w, const float *g, float *m, float *v, long long n,
                                      float lr, float b1, float b2, float eps, float wd,
                                      float bc1, float bc2, float gs)
{
    TAPE_PDL_SYNC();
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
    TAPE_PDL_TRIGGER();
}

// ---- Muon (momentum + Newton-Schulz orthogonalization) -------------------
extern "C" __global__ void tape_muon_buf(float *buf, const float *g, long long n, float mu)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = mu * buf[i] + g[i];
    TAPE_PDL_TRIGGER();
}

// Nesterov momentum into the work matrix X (row-major [M,N]).  When the
// original matrix is transposed (rows > cols) the value is stored transposed
// so that the Newton-Schulz iterations operate on the smaller square edge.
extern "C" __global__ void tape_muon_nesterov(const float *buf, const float *g, float *X,
                                              long long R, long long C, int transposed,
                                              float mu, int nesterov)
{
    TAPE_PDL_SYNC();
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = R * C;
    if (idx < n)
    {
        float v = nesterov ? (g[idx] + mu * buf[idx]) : buf[idx];
        long long pos = idx;
        if (transposed)
        {
            long long r = idx / C;
            long long c = idx - r * C;
            pos = c * R + r;
        }
        X[pos] = v;
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_muon_scale(float *x, long long n, float s)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
    TAPE_PDL_TRIGGER();
}

// B = b*A + c*B  (B initially holds A@A in the NS step).
extern "C" __global__ void tape_muon_bcomb(float *B, const float *A, long long n, float b,
                                           float c)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) B[i] = b * A[i] + c * B[i];
    TAPE_PDL_TRIGGER();
}

// X = a*X + Y
extern "C" __global__ void tape_muon_axpby(float *X, const float *Y, long long n, float a)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = a * X[i] + Y[i];
    TAPE_PDL_TRIGGER();
}

// w = w*(decay) - lr_adj * U, where U is stored in the (possibly transposed)
// work matrix X.
extern "C" __global__ void tape_muon_apply(float *w, const float *X, long long R, long long C,
                                           int transposed, float decay, float lr_adj)
{
    TAPE_PDL_SYNC();
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = R * C;
    if (idx < n)
    {
        long long pos = idx;
        if (transposed)
        {
            long long r = idx / C;
            long long c = idx - r * C;
            pos = c * R + r;
        }
        w[idx] = w[idx] * decay - lr_adj * X[pos];
    }
    TAPE_PDL_TRIGGER();
}

// ---- linear (streaming) cross-entropy -------------------------------------
// One block per row: fold a vocabulary tile into the running (max, sumexp) and
// remember the target logit when it lands in this tile.  Seeding max=0 / sum=0
// is neutral, so no -inf has to be uploaded.
extern "C" __global__ void tape_lce_reduce(const float *tile, const int64_t *tgt, float *mx,
                                           float *sum, float *tl, int N, int C, int v0)
{
    TAPE_PDL_SYNC();
    __shared__ float red[256];
    const int r = blockIdx.x;
    if (r >= N) return;
    const float *row = tile + (long long)r * C;
    float m = -1e38f;
    for (int j = threadIdx.x; j < C; j += blockDim.x) m = fmaxf(m, row[j]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float acc = 0.f;
    for (int j = threadIdx.x; j < C; j += blockDim.x) acc += __expf(row[j] - m);
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        const float pm = mx[r];
        const float nm = fmaxf(pm, m);
        sum[r] = sum[r] * __expf(pm - nm) + red[0] * __expf(m - nm);
        mx[r] = nm;
        const long long t = tgt[r];
        if (t >= (long long)v0 && t < (long long)(v0 + C)) tl[r] = row[t - v0];
    }
    TAPE_PDL_TRIGGER();
}

// tile -> P = (softmax - onehot) * scale * dL/dloss [* rowscale[r]]
//            - scale * dL/dloss * lam * p * repdot[r]
// The row scale is the TokenTrace gate (docs/TokenTrace.md); the second term is
// the dense half of the docs/Backward.md repeat penalty, whose sparse half is
// added by tape_lce_rep_add.
extern "C" __global__ void tape_lce_prob(float *tile, const float *lse, const int64_t *tgt,
                                         const float *gout, const float *rowscale,
                                         const float *repdot, float lam, int C, int v0,
                                         float scale)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= C) return;
    const long long t = tgt[r];
    const float g0 = scale * gout[0];
    const float p = __expf(tile[(long long)r * C + j] - lse[r]);
    const float g = g0 * (rowscale ? rowscale[r] : 1.f);
    float v = (p - (t == (long long)(v0 + j) ? 1.f : 0.f)) * g;
    if (repdot) v -= g0 * lam * p * repdot[r];
    tile[(long long)r * C + j] = v;
    TAPE_PDL_TRIGGER();
}

// <W^rep_{t,.}>_{p_t} = sum over the row's sparse entries of w * p_{t,v};
// p is rebuilt from z = <h_t, W_v> so no logits tile has to be kept around.
extern "C" __global__ void tape_lce_rep_dot(const float *h, const float *w, const float *lse,
                                            const int32_t *rows, const int32_t *cols,
                                            const float *vals, int nrep, int D, float *dot)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrep) return;
    const int r = rows[i];
    const float *hr = h + (long long)r * D;
    const float *wr = w + (long long)cols[i] * D;
    float z = 0.f;
    for (int d = 0; d < D; ++d) z += hr[d] * wr[d];
    const float p = __expf(z - lse[r]);
    atomicAdd(&dot[r], vals[i] * p);
}

// Sparse half of the penalty gradient: tile[r, v-v0] += coef * p_{r,v} * W^rep.
extern "C" __global__ void tape_lce_rep_add(float *tile, const float *h, const float *w,
                                            const float *lse, const int32_t *rows,
                                            const int32_t *cols, const float *vals, int nrep,
                                            int D, int C, int v0, float coef)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrep) return;
    const int v = cols[i];
    if (v < v0 || v >= v0 + C) return;
    const int r = rows[i];
    const float *hr = h + (long long)r * D;
    const float *wr = w + (long long)v * D;
    float z = 0.f;
    for (int d = 0; d < D; ++d) z += hr[d] * wr[d];
    const float p = __expf(z - lse[r]);
    tile[(long long)r * C + (v - v0)] += coef * p * vals[i];
    TAPE_PDL_TRIGGER();
}

// loss += lam / N * sum_r dot[r]
extern "C" __global__ void tape_lce_rep_loss(const float *dot, float *loss, int N, float lam)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    if (dot[r] != 0.f) atomicAdd(loss, lam * dot[r] / (float)N);
}

// loss = mean(lse - logit_tgt); also materialises lse and the per-token CE.
extern "C" __global__ void tape_lce_loss(const float *mx, const float *sum, const float *tl,
                                         float *lse, float *loss, float *tok, int N)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const float l = mx[r] + __logf(sum[r]);
    lse[r] = l;
    const float ce = l - tl[r];
    if (tok) tok[r] = ce;
    atomicAdd(loss, ce / (float)N);
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// C launch shims
// ---------------------------------------------------------------------------
#define TAPE_LAUNCH_END() return (int)cudaGetLastError()

extern "C" int tape_launch_fill(float *p, float v, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_fill, TAPE_BLOCKS(n), 256, 0, s, p, v, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_round_bf16(float *p, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_round_bf16, TAPE_BLOCKS(n), 256, 0, s, p, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_round_copy(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_round_copy, TAPE_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_add_inplace(float *dst, const float *src, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_add, TAPE_BLOCKS(n), 256, 0, s, dst, src, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_add_fw(const float *a, const float *b, float *y, long long n,
                                  cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_add_fw, TAPE_BLOCKS(n), 256, 0, s, a, b, y, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_add_bw(const float *g, float *da, float *db, long long n,
                                  cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_add_bw, TAPE_BLOCKS(n), 256, 0, s, g, da, db, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_silu_fw(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_silu_fw, TAPE_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_silu_bw(const float *x, const float *g, float *dx, long long n,
                                   cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_silu_bw, TAPE_BLOCKS(n), 256, 0, s, x, g, dx, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_gelu_fw(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_gelu_fw, TAPE_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_gelu_bw(const float *x, const float *g, float *dx, long long n,
                                   cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_gelu_bw, TAPE_BLOCKS(n), 256, 0, s, x, g, dx, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_emb_fw(const float *w, const int64_t *ids, float *y, int D,
                                  long long n, cudaStream_t s)
{
    long long total = n * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_emb_fw, TAPE_BLOCKS(total), 256, 0, s, w, ids, y, D, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_emb_bw(const float *dy, const int64_t *ids, float *dw, int D,
                                  long long n, cudaStream_t s)
{
    long long total = n * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_emb_bw, TAPE_BLOCKS(total), 256, 0, s, dy, ids, dw, D, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_gather_fw(const float *x, const int64_t *ids, float *y, int D,
                                     long long n, cudaStream_t s)
{
    long long total = n * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_gather_fw, TAPE_BLOCKS(total), 256, 0, s, x, ids, y, D, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_gather_bw(const float *dy, const int64_t *ids, float *dx, int D,
                                     long long n, cudaStream_t s)
{
    long long total = n * D;
    if (total > 0) TAPE_PDL_LAUNCH(tape_gather_bw, TAPE_BLOCKS(total), 256, 0, s, dy, ids, dx, D, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_rms_fw(const float *x, const float *w, float *y, int D, float eps,
                                  int one_plus, unsigned rows, cudaStream_t s)
{
    if (rows > 0) TAPE_PDL_LAUNCH(tape_rms_fw, rows, 128, 0, s, x, w, y, D, eps, one_plus);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_rms_bw(const float *x, const float *w, const float *dy, float *dx,
                                  float *dw, int D, float eps, int one_plus, unsigned rows,
                                  cudaStream_t s)
{
    if (rows > 0) TAPE_PDL_LAUNCH(tape_rms_bw, rows, 128, 0, s, x, w, dy, dx, dw, D, eps, one_plus);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_bias_add(const float *x, const float *b, float *y, long long n, int D,
                                    cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_bias_add, TAPE_BLOCKS(n), 256, 0, s, x, b, y, n, D);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_bias_db(const float *g, float *db, int M, int D, cudaStream_t s)
{
    if (D > 0) TAPE_PDL_LAUNCH(tape_bias_db, TAPE_BLOCKS(D), 256, 0, s, g, db, M, D);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_ce_rows(const float *logits, const int64_t *tgt, float *lse,
                                   float *loss, int N, int V, cudaStream_t s)
{
    if (N > 0) TAPE_PDL_LAUNCH(tape_ce_rows, (unsigned)N, 256, 0, s, logits, tgt, lse, loss, N, V);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_dlogits(const float *logits, const float *lse, const int64_t *tgt,
                                   const float *gout, float *p, float scale, int N, int V,
                                   cudaStream_t s)
{
    long long total = (long long)N * V;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_dlogits, TAPE_BLOCKS(total), 256, 0, s, logits, lse, tgt, gout, p, scale, N, V);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_adamw(float *w, const float *g, float *m, float *v, long long n,
                                 float lr, float b1, float b2, float eps, float wd, float bc1,
                                 float bc2, float gs, cudaStream_t s)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_adamw, TAPE_BLOCKS(n), 256, 0, s, w, g, m, v, n, lr, b1, b2, eps, wd, bc1, bc2, gs);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_muon_buf(float *buf, const float *g, long long n, float mu,
                                    cudaStream_t s)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_muon_buf, TAPE_BLOCKS(n), 256, 0, s, buf, g, n, mu);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_muon_nesterov(const float *buf, const float *g, float *X,
                                         long long R, long long C, int transposed, float mu,
                                         int nesterov, cudaStream_t s)
{
    long long n = R * C;
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_muon_nesterov, TAPE_BLOCKS(n), 256, 0, s, buf, g, X, R, C,
                        transposed, mu, nesterov);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_muon_scale(float *x, long long n, float s, cudaStream_t st)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_muon_scale, TAPE_BLOCKS(n), 256, 0, st, x, n, s);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_muon_bcomb(float *B, const float *A, long long n, float b, float c,
                                      cudaStream_t s)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_muon_bcomb, TAPE_BLOCKS(n), 256, 0, s, B, A, n, b, c);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_muon_axpby(float *X, const float *Y, long long n, float a,
                                      cudaStream_t s)
{
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_muon_axpby, TAPE_BLOCKS(n), 256, 0, s, X, Y, n, a);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_muon_apply(float *w, const float *X, long long R, long long C,
                                      int transposed, float decay, float lr_adj, cudaStream_t s)
{
    long long n = R * C;
    if (n > 0)
        TAPE_PDL_LAUNCH(tape_muon_apply, TAPE_BLOCKS(n), 256, 0, s, w, X, R, C, transposed,
                        decay, lr_adj);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_lce_reduce(const float *tile, const int64_t *tgt, float *mx,
                                      float *sum, float *tl, int N, int C, int v0,
                                      cudaStream_t s)
{
    if (N > 0) TAPE_PDL_LAUNCH(tape_lce_reduce, (unsigned)N, 256, 0, s, tile, tgt, mx, sum, tl, N, C, v0);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_lce_prob(float *tile, const float *lse, const int64_t *tgt,
                                    const float *gout, const float *rowscale,
                                    const float *repdot, float lam, int C, int v0, float scale,
                                    unsigned N, cudaStream_t s)
{
    if (N > 0 && C > 0)
        TAPE_PDL_LAUNCH(tape_lce_prob, dim3(N, (unsigned)((C + 255) / 256)), 256, 0, s, tile, lse,
                        tgt, gout, rowscale, repdot, lam, C, v0, scale);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_lce_loss(const float *mx, const float *sum, const float *tl,
                                    float *lse, float *loss, float *tok, int N, cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_lce_loss, (unsigned)((N + 255) / 256), 256, 0, s, mx, sum, tl, lse,
                        loss, tok, N);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_lce_rep_dot(const float *h, const float *w, const float *lse,
                                       const int32_t *rows, const int32_t *cols,
                                       const float *vals, int nrep, int D, float *dot,
                                       cudaStream_t s)
{
    if (nrep > 0)
        TAPE_PDL_LAUNCH(tape_lce_rep_dot, (unsigned)((nrep + 127) / 128), 128, 0, s, h, w, lse,
                        rows, cols, vals, nrep, D, dot);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_lce_rep_add(float *tile, const float *h, const float *w,
                                       const float *lse, const int32_t *rows, const int32_t *cols,
                                       const float *vals, int nrep, int D, int C, int v0,
                                       float coef, cudaStream_t s)
{
    if (nrep > 0)
        TAPE_PDL_LAUNCH(tape_lce_rep_add, (unsigned)((nrep + 127) / 128), 128, 0, s, tile, h, w,
                        lse, rows, cols, vals, nrep, D, C, v0, coef);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_lce_rep_loss(const float *dot, float *loss, int N, float lam,
                                        cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_lce_rep_loss, (unsigned)((N + 255) / 256), 256, 0, s, dot, loss, N,
                        lam);
    TAPE_LAUNCH_END();
}

// ---------------------------------------------------------------------------
// Device-side sum of squares (global gradient L2 norm without D2H copies).
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_sum_sq_k(const float *x, long long n, double *out)
{
    __shared__ double red[256];
    double acc = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
    {
        const double v = (double)x[i];
        acc += v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, red[0]);
}
extern "C" int tape_launch_sum_sq(const float *x, long long n, double *out, cudaStream_t s)
{
    if (n > 0)
    {
        unsigned blocks = (unsigned)((n + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        tape_sum_sq_k<<<blocks, 256, 0, s>>>(x, n, out);
    }
    return (int)cudaGetLastError();
}
