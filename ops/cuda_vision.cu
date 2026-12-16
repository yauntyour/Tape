// ============================================================================
// ops/cuda_vision.cu — CUDA kernels for the multimodal / text-side operators:
//
//   tape_launch_gelu_exact_*      : exact (erf) GELU, fwd + bwd
//   tape_launch_layernorm_*       : LayerNorm (gamma/beta), fwd + bwd
//   tape_launch_mha_*             : dense multi-head attention (causal or
//                                   bidirectional), fwd + bwd
//   tape_launch_vision_patch_*    : Conv3d patch gather/scatter in the
//                                   spatial-merge (block-major) row order
//   tape_launch_vision_pos_embed_*: bilinear interpolation of the learned
//                                   pos_embed table (4 taps per patch)
//   tape_launch_vision_rope_*     : 2D rotary embedding (H/W sections)
//   tape_launch_copy_f32          : plain f32 copy (reshape)
//
// Declared in ops/cuda_ops_launch.hpp and dispatched from ops/cuda.hpp.  The
// math mirrors the CPU operators in ops/elementwise.hpp (gelu_erf_f),
// ops/norm.hpp (layernorm_*) and ops/attention.hpp (mha_*), so CPU/CUDA
// parity holds to float rounding.
// ============================================================================
#include <cuda_runtime.h>
#include "cuda_pdl.cuh"

#define TAPE_BLOCKS(n) (unsigned)(((long long)(n) + 255) / 256)
#define TAPE_LAUNCH_END() return (int)cudaGetLastError()

// Block-wide sum / max over `red` (blockDim.x must be a power of two).  The
// caller owns the shared array and must __syncthreads() before reusing it.
__device__ __forceinline__ float tape_blk_sum(float v, float *red, int tid, int nt)
{
    red[tid] = v;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1)
    {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    return red[0];
}

__device__ __forceinline__ float tape_blk_max(float v, float *red, int tid, int nt)
{
    red[tid] = v;
    __syncthreads();
    for (int st = nt >> 1; st > 0; st >>= 1)
    {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    return red[0];
}

// ---------------------------------------------------------------------------
// exact GELU (erf form)
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_gelu_exact_fw_k(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const float v = x[i];
        y[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_gelu_exact_bw_k(const float *x, const float *g, float *dx,
                                                long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const float v = x[i];
        const float e = expf(-0.5f * v * v) * 0.3989422804014327f;
        const float df = 0.5f * (1.f + erff(v * 0.70710678118654752f)) + v * e;
        dx[i] += g[i] * df;
    }
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// plain f32 copy (reshape: identity gradient needs a straight copy)
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_copy_f32_k(const float *x, float *y, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// LayerNorm: one block per row, 128 threads, biased variance (matches CPU).
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_layernorm_fw_k(const float *x, const float *g, const float *b,
                                               float *y, int D, float eps)
{
    TAPE_PDL_SYNC();
    __shared__ float red[128];
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long r = blockIdx.x;
    const float *row = x + (long long)r * D;
    float *out = y + (long long)r * D;

    float s = 0.f;
    for (int j = tid; j < D; j += nt) s += row[j];
    const float mean = tape_blk_sum(s, red, tid, nt) / (float)D;
    __syncthreads();

    float v = 0.f;
    for (int j = tid; j < D; j += nt)
    {
        const float t = row[j] - mean;
        v += t * t;
    }
    const float var = tape_blk_sum(v, red, tid, nt) / (float)D;
    const float rstd = rsqrtf(var + eps);
    __syncthreads();

    for (int j = tid; j < D; j += nt)
    {
        const float xhat = (row[j] - mean) * rstd;
        float val = xhat * g[j];
        if (b) val += b[j];
        out[j] = val;
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_layernorm_bw_k(const float *x, const float *g, const float *dy,
                                               float *dx, float *dg, float *db, int D, float eps)
{
    TAPE_PDL_SYNC();
    __shared__ float red[128];
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long r = blockIdx.x;
    const float *row = x + (long long)r * D;
    const float *d = dy + (long long)r * D;

    float s = 0.f;
    for (int j = tid; j < D; j += nt) s += row[j];
    const float mean = tape_blk_sum(s, red, tid, nt) / (float)D;
    __syncthreads();

    float v = 0.f;
    for (int j = tid; j < D; j += nt)
    {
        const float t = row[j] - mean;
        v += t * t;
    }
    const float var = tape_blk_sum(v, red, tid, nt) / (float)D;
    const float rstd = rsqrtf(var + eps);
    __syncthreads();

    // a1 = sum(dy*gamma), a2 = sum(dy*gamma*xhat); gamma/beta grads accumulate.
    float a1p = 0.f, a2p = 0.f;
    for (int j = tid; j < D; j += nt)
    {
        const float xhat = (row[j] - mean) * rstd;
        const float dxhat = d[j] * g[j];
        a1p += dxhat;
        a2p += dxhat * xhat;
        if (dg) atomicAdd(dg + j, d[j] * xhat);
        if (db) atomicAdd(db + j, d[j]);
    }
    const float a1 = tape_blk_sum(a1p, red, tid, nt);
    __syncthreads();
    const float a2 = tape_blk_sum(a2p, red, tid, nt);
    __syncthreads();

    if (dx)
    {
        float *gx = dx + (long long)r * D;
        for (int j = tid; j < D; j += nt)
        {
            const float xhat = (row[j] - mean) * rstd;
            const float dxhat = d[j] * g[j];
            gx[j] += rstd * (dxhat - (a2 * xhat + a1) / (float)D);
        }
    }
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// dense multi-head attention
//
// Layout (matches ops/attention.hpp): q/k/v/dy are [B*S, H*Dh]; the row for
// (b, s) and head h starts at ((b*S+s)*H + h)*Dh.
//
// Strategy: one block per (b*head, query row) for fwd/dQ and one block per
// (b*head, key row) for dK/dV.  Within a block the *key* (resp. *query*)
// axis is parallel over the 128 threads (one row per thread, tiles of 128),
// while the head dimensions are owned by threads `tid + rep*128`.  Every
// score is a serial dot product over Dh, so no cross-thread reduction is
// needed per score; only the tile max/sum use a block reduction.  The log-sum
// -exp and the softmax normaliser are kept in `lse` / `dsum` buffers so the
// backward pass never has to store the S x S probability matrix.
// ---------------------------------------------------------------------------
#define TAPE_MHA_NREP 8 // covers head_dim up to 8 * 128 = 1024

extern "C" __global__ void tape_mha_fw_k(const float *q, const float *k, const float *v,
                                         float *o, float *lse, int B, int S, int H, int Dh,
                                         int causal, float scale)
{
    TAPE_PDL_SYNC();
    __shared__ float sc[128];
    __shared__ float red[128];
    const int bh = blockIdx.x, b = bh / H, h = bh - b * H;
    const int s = blockIdx.y;
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long stride = (long long)H * Dh;
    const float *qs = q + ((long long)b * S + s) * stride + (long long)h * Dh;
    const int tmax = causal ? s : S - 1;

    float acc[TAPE_MHA_NREP];
    for (int r = 0; r < TAPE_MHA_NREP; ++r) acc[r] = 0.f;
    float m = -3.402823466e+38f;
    float l = 0.f;

    for (int base = 0; base <= tmax; base += nt)
    {
        const int t = base + tid;
        float dot = 0.f;
        if (t <= tmax)
        {
            const float *kt = k + ((long long)b * S + t) * stride + (long long)h * Dh;
            for (int d = 0; d < Dh; ++d) dot += qs[d] * kt[d];
            dot *= scale;
        }
        const float tile_max = tape_blk_max((t <= tmax) ? dot : -3.402823466e+38f, red, tid, nt);
        const float new_m = fmaxf(m, tile_max);
        const float w = (t <= tmax) ? expf(dot - new_m) : 0.f;
        sc[tid] = w;
        __syncthreads();
        const float tile_sum = tape_blk_sum(w, red, tid, nt);
        const float corr = expf(m - new_m);
        for (int r = 0; r < TAPE_MHA_NREP; ++r)
        {
            const int d = tid + r * nt;
            if (d < Dh) acc[r] *= corr;
        }
        for (int i = 0; i < nt; ++i)
        {
            const int ti = base + i;
            if (ti > tmax) break;
            const float p = sc[i];
            if (p == 0.f) continue;
            const float *vt = v + ((long long)b * S + ti) * stride + (long long)h * Dh;
            for (int r = 0; r < TAPE_MHA_NREP; ++r)
            {
                const int d = tid + r * nt;
                if (d < Dh) acc[r] += p * vt[d];
            }
        }
        m = new_m;
        l = l * corr + tile_sum;
        __syncthreads();
    }

    const float inv = (l > 0.f) ? 1.f / l : 0.f;
    float *os = o + ((long long)b * S + s) * stride + (long long)h * Dh;
    for (int r = 0; r < TAPE_MHA_NREP; ++r)
    {
        const int d = tid + r * nt;
        if (d < Dh) os[d] = acc[r] * inv;
    }
    if (tid == 0) lse[bh * S + s] = m + logf(l);
    TAPE_PDL_TRIGGER();
}

// dQ + D (D = sum_t P * dP, the softmax backward normaliser).  One block per
// (b*head, query row).
extern "C" __global__ void tape_mha_bwd_dq_k(const float *q, const float *k, const float *v,
                                             const float *dy, const float *lse, float *dq,
                                             float *dsum, int B, int S, int H, int Dh,
                                             int causal, float scale)
{
    TAPE_PDL_SYNC();
    __shared__ float pc[128];
    __shared__ float dpc[128];
    __shared__ float red[128];
    const int bh = blockIdx.x, b = bh / H, h = bh - b * H;
    const int s = blockIdx.y;
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long stride = (long long)H * Dh;
    const float *qs = q + ((long long)b * S + s) * stride + (long long)h * Dh;
    const float *dos = dy + ((long long)b * S + s) * stride + (long long)h * Dh;
    const float lsev = lse[bh * S + s];
    const int tmax = causal ? s : S - 1;

    // accA = sum_t P*dP*K_t, accB = sum_t P*K_t  =>  dQ = scale*(accA - D*accB)
    float accA[TAPE_MHA_NREP], accB[TAPE_MHA_NREP];
    for (int r = 0; r < TAPE_MHA_NREP; ++r)
    {
        accA[r] = 0.f;
        accB[r] = 0.f;
    }
    float Dtot = 0.f;

    for (int base = 0; base <= tmax; base += nt)
    {
        const int t = base + tid;
        float p = 0.f, dp = 0.f;
        if (t <= tmax)
        {
            const float *kt = k + ((long long)b * S + t) * stride + (long long)h * Dh;
            const float *vt = v + ((long long)b * S + t) * stride + (long long)h * Dh;
            float sc = 0.f;
            for (int d = 0; d < Dh; ++d) sc += qs[d] * kt[d];
            sc *= scale;
            p = expf(sc - lsev);
            for (int d = 0; d < Dh; ++d) dp += dos[d] * vt[d];
        }
        pc[tid] = p;
        dpc[tid] = dp;
        Dtot += tape_blk_sum(p * dp, red, tid, nt);
        __syncthreads();
        for (int i = 0; i < nt; ++i)
        {
            const int ti = base + i;
            if (ti > tmax) break;
            const float pi = pc[i];
            if (pi == 0.f) continue;
            const float *kt = k + ((long long)b * S + ti) * stride + (long long)h * Dh;
            const float coef = pi * dpc[i];
            for (int r = 0; r < TAPE_MHA_NREP; ++r)
            {
                const int d = tid + r * nt;
                if (d < Dh)
                {
                    accA[r] += coef * kt[d];
                    accB[r] += pi * kt[d];
                }
            }
        }
        __syncthreads();
    }

    float *dqs = dq ? (dq + ((long long)b * S + s) * stride + (long long)h * Dh) : nullptr;
    if (dqs)
        for (int r = 0; r < TAPE_MHA_NREP; ++r)
        {
            const int d = tid + r * nt;
            if (d < Dh) dqs[d] += scale * (accA[r] - Dtot * accB[r]);
        }
    if (tid == 0) dsum[bh * S + s] = Dtot;
    TAPE_PDL_TRIGGER();
}

// dK + dV.  One block per (b*head, key row); the query axis is parallel.
extern "C" __global__ void tape_mha_bwd_dkv_k(const float *q, const float *k, const float *v,
                                              const float *dy, const float *lse,
                                              const float *dsum, float *dk, float *dv, int B,
                                              int S, int H, int Dh, int causal, float scale)
{
    TAPE_PDL_SYNC();
    __shared__ float pc[128];
    __shared__ float dsc[128];
    const int bh = blockIdx.x, b = bh / H, h = bh - b * H;
    const int t = blockIdx.y;
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long stride = (long long)H * Dh;
    const float *kt = k + ((long long)b * S + t) * stride + (long long)h * Dh;
    const float *vt = v + ((long long)b * S + t) * stride + (long long)h * Dh;

    float dkacc[TAPE_MHA_NREP], dvacc[TAPE_MHA_NREP];
    for (int r = 0; r < TAPE_MHA_NREP; ++r)
    {
        dkacc[r] = 0.f;
        dvacc[r] = 0.f;
    }

    for (int base = 0; base < S; base += nt)
    {
        const int s = base + tid;
        float p = 0.f, ds = 0.f;
        if (s < S && (causal == 0 || t <= s))
        {
            const float *qs = q + ((long long)b * S + s) * stride + (long long)h * Dh;
            const float *dos = dy + ((long long)b * S + s) * stride + (long long)h * Dh;
            float sc = 0.f;
            for (int d = 0; d < Dh; ++d) sc += qs[d] * kt[d];
            sc *= scale;
            p = expf(sc - lse[bh * S + s]);
            float dp = 0.f;
            for (int d = 0; d < Dh; ++d) dp += dos[d] * vt[d];
            ds = p * (dp - dsum[bh * S + s]);
        }
        pc[tid] = p;
        dsc[tid] = ds;
        __syncthreads();
        for (int i = 0; i < nt; ++i)
        {
            const int si = base + i;
            if (si >= S) break;
            const float pi = pc[i], dsi = dsc[i];
            if (pi == 0.f && dsi == 0.f) continue;
            const float *qs = q + ((long long)b * S + si) * stride + (long long)h * Dh;
            const float *dos = dy + ((long long)b * S + si) * stride + (long long)h * Dh;
            for (int r = 0; r < TAPE_MHA_NREP; ++r)
            {
                const int d = tid + r * nt;
                if (d < Dh)
                {
                    dkacc[r] += scale * dsi * qs[d];
                    dvacc[r] += pi * dos[d];
                }
            }
        }
        __syncthreads();
    }

    float *dks = dk + ((long long)b * S + t) * stride + (long long)h * Dh;
    float *dvs = dv + ((long long)b * S + t) * stride + (long long)h * Dh;
    for (int r = 0; r < TAPE_MHA_NREP; ++r)
    {
        const int d = tid + r * nt;
        if (d < Dh)
        {
            dks[d] += dkacc[r];
            dvs[d] += dvacc[r];
        }
    }
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// vision patch gather / scatter (Conv3d patch projection preprocessing)
//
// img      : [C, T, H, W] fp32 (H = grid_h*ph, W = grid_w*pw)
// order[p] : block-major row for raster patch p      (gather)
// inv[r]   : raster patch for block-major row r      (scatter)
// patchbuf : [P, win] with win = C*T*ph*pw, element order (c, t, pr, pc)
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_vision_patch_gather_k(const float *img, const long long *order,
                                                      float *patchbuf, int C, int T, int H,
                                                      int W, int ph, int pw)
{
    TAPE_PDL_SYNC();
    const int p = blockIdx.x;
    const int gw = W / pw;
    const int ph_idx = p / gw, pw_idx = p - ph_idx * gw;
    const long long r = order[p];
    const int win = C * T * ph * pw;
    float *dst = patchbuf + r * (long long)win;
    for (int i = threadIdx.x; i < win; i += blockDim.x)
    {
        int pc = i % pw;
        int tmp = i / pw;
        int pr = tmp % ph;
        tmp /= ph;
        int tt = tmp % T;
        int cc = tmp / T;
        const long long src = ((long long)((cc * T + tt) * H + (ph_idx * ph + pr)) * (long long)W) +
                              (long long)(pw_idx * pw + pc);
        dst[i] = img[src];
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_vision_patch_scatter_k(const float *patchgrad,
                                                       const long long *inv, float *dimg, int C,
                                                       int T, int H, int W, int ph, int pw)
{
    TAPE_PDL_SYNC();
    const int row = blockIdx.x;
    const int gw = W / pw;
    const int p = (int)inv[row];
    const int ph_idx = p / gw, pw_idx = p - ph_idx * gw;
    const int win = C * T * ph * pw;
    const float *src = patchgrad + (long long)row * (long long)win;
    for (int i = threadIdx.x; i < win; i += blockDim.x)
    {
        int pc = i % pw;
        int tmp = i / pw;
        int pr = tmp % ph;
        tmp /= ph;
        int tt = tmp % T;
        int cc = tmp / T;
        const long long dst = ((long long)((cc * T + tt) * H + (ph_idx * ph + pr)) * (long long)W) +
                              (long long)(pw_idx * pw + pc);
        dimg[dst] += src[i];
    }
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// vision pos_embed: bilinear interpolation with four taps per patch
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_vision_pos_embed_fw_k(const float *table, float *y,
                                                      const long long *idx, const float *wgt,
                                                      long long npos, int D)
{
    TAPE_PDL_SYNC();
    const int p = blockIdx.x;
    float *out = y + (long long)p * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x)
    {
        float acc = 0.f;
        for (int tap = 0; tap < 4; ++tap)
        {
            const long long id = idx[(long long)p * 4 + tap];
            if (id < 0 || id >= npos) continue;
            acc += wgt[(long long)p * 4 + tap] * table[id * (long long)D + j];
        }
        out[j] = acc;
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_vision_pos_embed_bw_k(const float *dy, float *dtable,
                                                      const long long *idx, const float *wgt,
                                                      long long npos, int D)
{
    TAPE_PDL_SYNC();
    const int p = blockIdx.x;
    const float *d = dy + (long long)p * D;
    for (int tap = 0; tap < 4; ++tap)
    {
        const long long id = idx[(long long)p * 4 + tap];
        if (id < 0 || id >= npos) continue;
        const float w = wgt[(long long)p * 4 + tap];
        if (w == 0.f) continue;
        float *dst = dtable + id * (long long)D;
        for (int j = threadIdx.x; j < D; j += blockDim.x) atomicAdd(dst + j, w * d[j]);
    }
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------------------
// 2D vision RoPE: half-split pairs (j, j+half); j < half/2 rotates with the
// h position, the rest with w; frequencies 1/base^(k/(Dh/4)) precomputed.
// `accum` = 1 accumulates into y (backward), 0 overwrites (forward).
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_vision_rope_k(const float *x, float *y, const long long *pos,
                                              const float *inv_freq, int H, int Dh, float sign,
                                              int accum)
{
    TAPE_PDL_SYNC();
    const int p = blockIdx.x;
    const int half = Dh / 2, nf = Dh / 4;
    const int total = H * half;
    for (int e = threadIdx.x; e < total; e += blockDim.x)
    {
        const int h = e / half, j = e - h * half;
        const int c = j / nf, k = j - c * nf;
        const float theta = (float)pos[(long long)p * 2 + c] * inv_freq[k];
        const float cs = cosf(theta), sn = sign * sinf(theta);
        const float *src = x + ((long long)p * H + h) * (long long)Dh;
        float *dst = y + ((long long)p * H + h) * (long long)Dh;
        const float a = src[j], b = src[j + half];
        const float r0 = a * cs - b * sn;
        const float r1 = a * sn + b * cs;
        if (accum)
        {
            dst[j] += r0;
            dst[j + half] += r1;
        }
        else
        {
            dst[j] = r0;
            dst[j + half] = r1;
        }
    }
    TAPE_PDL_TRIGGER();
}

// ===========================================================================
// C launch shims (see ops/cuda_ops_launch.hpp)
// ===========================================================================
extern "C" int tape_launch_gelu_exact_fw(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_gelu_exact_fw_k, TAPE_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_gelu_exact_bw(const float *x, const float *g, float *dx, long long n,
                                         cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_gelu_exact_bw_k, TAPE_BLOCKS(n), 256, 0, s, x, g, dx, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_copy_f32(const float *x, float *y, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_copy_f32_k, TAPE_BLOCKS(n), 256, 0, s, x, y, n);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_layernorm_fw(const float *x, const float *g, const float *b, float *y,
                                        long long rows, int D, float eps, cudaStream_t s)
{
    if (rows > 0 && D > 0)
        TAPE_PDL_LAUNCH(tape_layernorm_fw_k, (unsigned)rows, 128, 0, s, x, g, b, y, D, eps);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_layernorm_bw(const float *x, const float *g, const float *dy,
                                        float *dx, float *dg, float *db, long long rows, int D,
                                        float eps, cudaStream_t s)
{
    if (rows > 0 && D > 0)
        TAPE_PDL_LAUNCH(tape_layernorm_bw_k, (unsigned)rows, 128, 0, s, x, g, dy, dx, dg, db, D,
                        eps);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_mha_fw(const float *q, const float *k, const float *v, float *o,
                                  float *lse, int B, int S, int H, int Dh, int causal,
                                  float scale, cudaStream_t s)
{
    if (B > 0 && S > 0 && H > 0 && Dh > 0 && Dh <= 128 * 8)
    {
        dim3 grid((unsigned)(B * H), (unsigned)S);
        TAPE_PDL_LAUNCH(tape_mha_fw_k, grid, 128, 0, s, q, k, v, o, lse, B, S, H, Dh, causal,
                        scale);
    }
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_mha_bwd_dq(const float *q, const float *k, const float *v,
                                      const float *dy, const float *lse, float *dq, float *dsum,
                                      int B, int S, int H, int Dh, int causal, float scale,
                                      cudaStream_t s)
{
    if (B > 0 && S > 0 && H > 0 && Dh > 0 && Dh <= 128 * 8)
    {
        dim3 grid((unsigned)(B * H), (unsigned)S);
        TAPE_PDL_LAUNCH(tape_mha_bwd_dq_k, grid, 128, 0, s, q, k, v, dy, lse, dq, dsum, B, S, H,
                        Dh, causal, scale);
    }
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_mha_bwd_dkv(const float *q, const float *k, const float *v,
                                       const float *dy, const float *lse, const float *dsum,
                                       float *dk, float *dv, int B, int S, int H, int Dh,
                                       int causal, float scale, cudaStream_t s)
{
    if (B > 0 && S > 0 && H > 0 && Dh > 0 && Dh <= 128 * 8)
    {
        dim3 grid((unsigned)(B * H), (unsigned)S);
        TAPE_PDL_LAUNCH(tape_mha_bwd_dkv_k, grid, 128, 0, s, q, k, v, dy, lse, dsum, dk, dv, B,
                        S, H, Dh, causal, scale);
    }
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_vision_patch_gather(const float *img, const long long *order,
                                               float *patchbuf, int P, int C, int T, int H,
                                               int W, int ph, int pw, cudaStream_t s)
{
    if (P > 0)
        TAPE_PDL_LAUNCH(tape_vision_patch_gather_k, (unsigned)P, 128, 0, s, img, order, patchbuf,
                        C, T, H, W, ph, pw);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_vision_patch_scatter(const float *patchgrad, const long long *inv,
                                                float *dimg, int P, int C, int T, int H, int W,
                                                int ph, int pw, cudaStream_t s)
{
    if (P > 0)
        TAPE_PDL_LAUNCH(tape_vision_patch_scatter_k, (unsigned)P, 128, 0, s, patchgrad, inv, dimg,
                        C, T, H, W, ph, pw);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_vision_pos_embed_fw(const float *table, float *y, const long long *idx,
                                               const float *wgt, int P, int D, long long npos,
                                               cudaStream_t s)
{
    if (P > 0 && D > 0)
        TAPE_PDL_LAUNCH(tape_vision_pos_embed_fw_k, (unsigned)P, 128, 0, s, table, y, idx, wgt,
                        npos, D);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_vision_pos_embed_bw(const float *dy, float *dtable,
                                               const long long *idx, const float *wgt, int P,
                                               int D, long long npos, cudaStream_t s)
{
    if (P > 0 && D > 0)
        TAPE_PDL_LAUNCH(tape_vision_pos_embed_bw_k, (unsigned)P, 128, 0, s, dy, dtable, idx, wgt,
                        npos, D);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_vision_rope_fw(const float *x, float *y, const long long *pos,
                                          const float *inv_freq, int P, int H, int Dh,
                                          cudaStream_t s)
{
    if (P > 0 && H > 0 && Dh > 0 && Dh % 4 == 0)
        TAPE_PDL_LAUNCH(tape_vision_rope_k, (unsigned)P, 128, 0, s, x, y, pos, inv_freq, H, Dh,
                        1.0f, 0);
    TAPE_LAUNCH_END();
}

extern "C" int tape_launch_vision_rope_bw(const float *dy, float *dx, const long long *pos,
                                          const float *inv_freq, int P, int H, int Dh,
                                          cudaStream_t s)
{
    if (P > 0 && H > 0 && Dh > 0 && Dh % 4 == 0)
        TAPE_PDL_LAUNCH(tape_vision_rope_k, (unsigned)P, 128, 0, s, dy, dx, pos, inv_freq, H, Dh,
                        -1.0f, 1);
    TAPE_LAUNCH_END();
}
