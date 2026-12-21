// ============================================================================
// ops/cuda_hippo_replay.cu — CUDA kernels for the HippoReplay memory (math.tex
// §2-3): the content-addressed read of the stored FCDA rank-1 factors.
//
// One warp per row (= one token of one head).  Per row the kernel
//
//   1. normalises the query q_t and ranks the M bucket centroids by cosine,
//   2. computes for every probed slot the retrieval similarity a_s = cos(q, Z_s)
//      and the association factor d_s = cos(q, K_s),
//   3. turns them into  w_s = softmax_s(a_s/tau) * omega_b * rho_s * mean|A_s|
//      and accumulates the two compensation terms
//         mu_t = sum_s w_s d_s U_s      (write factor term)
//         mb_t = sum_s w_s d_s B_s      (forget factor term)
//
// The table (Z, K, U, B, A, C, rho, hit) is stop-gradient: the backward kernel
// differentiates the retrieval softmax and both dot products w.r.t. the query
// only and accumulates into dq.
// ============================================================================
#include <cuda_runtime.h>
#include "cuda_pdl.cuh"

// ---------------------------------------------------------------- warp helpers
__device__ __forceinline__ float hr_warp_sum(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Per-warp shared slice: qn[d], retr[S], asoc[S], wt[S], pr[S], bom[S],
// top[P], cs[M] (+ gacc[d], aa[S] for the backward).  `S = P * r`.
#define HR_SLICE(d, S, P, M) ((d) + 5 * (S) + (P) + (M) + 2)
#define HR_SLICE_BW(d, S, P, M) (2 * (d) + 6 * (S) + (P) + (M) + 2)

// Survival factor of every slot (mean |alpha| of the stored entry) shared by
// the whole block: the table is state, so this is one pass per launch.
__device__ __forceinline__ void hr_survival(const float *A, float *surv, int M, int r, int d)
{
    for (int s = (int)threadIdx.x; s < M * r; s += (int)blockDim.x)
    {
        const float *ap = A + (size_t)s * (size_t)d;
        float acc = 0.f;
        for (int e = 0; e < d; ++e) acc += fabsf(ap[e]);
        surv[s] = acc / (float)d;
    }
}

// Prepare one row: unit query, Top-P buckets, both cosines and the weights.
// Returns the number of valid (rho > 0) probed slots; `wt` holds the final
// stop-gradient weight w_s, `pr` the retrieval softmax probability.
__device__ __forceinline__ int hr_prepare(const float *qp, const float *Z, const float *K,
                                          const float *C, const float *rho, const float *hit,
                                          const float *surv, float *qn, float *retr,
                                          float *asoc, float *wt, float *pr, float *bom,
                                          int *top, float *cs, float &qnrm, int M, int r, int P,
                                          int d, float tau, float k0, float k1, float k2,
                                          int lane)
{
    float q2 = 0.f;
    for (int e = lane; e < d; e += 32)
    {
        const float v = qp[e];
        qn[e] = v;
        q2 += v * v;
    }
    qnrm = sqrtf(hr_warp_sum(q2)) + 1e-8f;
    for (int e = lane; e < d; e += 32) qn[e] /= qnrm;
    __syncwarp();

    // ---- bucket ranking: one lane per centroid -----------------------------
    for (int j = lane; j < M; j += 32)
    {
        const float *cj = C + (size_t)j * (size_t)d;
        float s = 0.f;
        for (int e = 0; e < d; ++e) s += qn[e] * cj[e];
        cs[j] = s;
    }
    __syncwarp();
    for (int k = 0; k < P; ++k)
    {
        float best = -1e30f;
        int bj = -1;
        for (int j = lane; j < M; j += 32)
        {
            bool skip = false;
            for (int t = 0; t < k; ++t)
                if (top[t] == j)
                {
                    skip = true;
                    break;
                }
            if (skip) continue;
            const float s = cs[j];
            if (s > best || (s == best && bj < 0))
            {
                best = s;
                bj = j;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float ob = __shfl_down_sync(0xffffffffu, best, off);
            const int oj = __shfl_down_sync(0xffffffffu, bj, off);
            if (ob > best || (ob == best && bj < 0 && oj >= 0))
            {
                best = ob;
                bj = oj;
            }
        }
        bj = __shfl_sync(0xffffffffu, bj, 0);
        if (lane == 0) top[k] = bj;
        __syncwarp();
    }

    // ---- per-slot similarities --------------------------------------------
    float smax = -1e30f;
    int valid = 0;
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        for (int i = 0; i < r; ++i)
        {
            const int s = k * r + i;
            const int slot = b * r + i;
            if (b < 0 || rho[slot] <= 0.f)
            {
                if (lane == 0)
                {
                    retr[s] = 0.f;
                    asoc[s] = 0.f;
                    wt[s] = 0.f;
                    pr[s] = 0.f;
                    bom[s] = 0.f;
                }
                continue;
            }
            const float *zp = Z + (size_t)slot * (size_t)d;
            const float *kp = K + (size_t)slot * (size_t)d;
            float dz = 0.f, nz = 0.f, dk = 0.f, nk = 0.f;
            for (int e = lane; e < d; e += 32)
            {
                const float zv = zp[e], kv = kp[e];
                dz += qn[e] * zv;
                nz += zv * zv;
                dk += qn[e] * kv;
                nk += kv * kv;
            }
            const float a = hr_warp_sum(dz) / (sqrtf(hr_warp_sum(nz)) + 1e-8f);
            const float as = hr_warp_sum(dk) / (sqrtf(hr_warp_sum(nk)) + 1e-8f);
            if (lane == 0)
            {
                retr[s] = a;
                asoc[s] = as;
            }
            const float sc = a / tau;
            if (sc > smax) smax = sc;
            ++valid;
        }
    }
    if (valid == 0) return 0;

    // ---- softmax * bucket gate * survival ---------------------------------
    float denom = 0.f;
    if (lane == 0)
    {
        for (int k = 0; k < P; ++k)
        {
            const int b = top[k];
            if (b < 0) continue;
            float hitmax = 0.f;
            bool any = false;
            for (int i = 0; i < r; ++i)
            {
                const int slot = b * r + i;
                const int s = k * r + i;
                if (rho[slot] <= 0.f) continue;
                if (!any || asoc[s] > hitmax) hitmax = asoc[s];
                any = true;
            }
            const float om =
                1.f / (1.f + expf(-(k0 + k1 * (any ? hitmax : 0.f) + k2 * log1pf(hit[b]))));
            for (int i = 0; i < r; ++i)
            {
                const int s = k * r + i;
                const int slot = b * r + i;
                bom[s] = om;
                if (rho[slot] <= 0.f) continue;
                const float e = expf(retr[s] / tau - smax);
                wt[s] = e;
                denom += e;
            }
        }
        if (denom > 0.f)
        {
            const float inv = 1.f / denom;
            for (int k = 0; k < P; ++k)
            {
                const int b = top[k];
                if (b < 0) continue;
                for (int i = 0; i < r; ++i)
                {
                    const int s = k * r + i;
                    const int slot = b * r + i;
                    if (rho[slot] <= 0.f) continue;
                    const float ps = wt[s] * inv;
                    pr[s] = ps;
                    wt[s] = ps * bom[s] * rho[slot] * surv[slot];
                }
            }
        }
    }
    denom = __shfl_sync(0xffffffffu, denom, 0);
    __syncwarp();
    return denom > 0.f ? valid : 0;
}

// ------------------------------------------------------------------- forward
extern "C" __global__ void tape_hippo_replay_read_fw_k(
    const float *q, const float *Z, const float *K, const float *U, const float *B,
    const float *A, const float *C, const float *rho, const float *hit, float *mu, float *mb,
    int N, int M, int r, int P, int d, float tau, float k0, float k1, float k2)
{
    TAPE_PDL_SYNC();
    const int lane = (int)(threadIdx.x & 31);
    const int wid = (int)(threadIdx.x >> 5);
    const int warps = (int)(blockDim.x >> 5);
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int S = P * r;
    extern __shared__ float sh[];
    const int slice = HR_SLICE(d, S, P, M);
    float *surv = sh + (size_t)warps * (size_t)slice;
    hr_survival(A, surv, M, r, d);
    __syncthreads();
    if (gw >= N) return;

    float *base = sh + (size_t)wid * (size_t)slice;
    float *qn = base;
    float *retr = qn + d;
    float *asoc = retr + S;
    float *wt = asoc + S;
    float *pr = wt + S;
    float *bom = pr + S;
    int *top = (int *)(bom + S);
    float *cs = (float *)(top + P);

    float qnrm = 1.f;
    const int valid =
        hr_prepare(q + (size_t)gw * (size_t)d, Z, K, C, rho, hit, surv, qn, retr, asoc, wt, pr,
                   bom, top, cs, qnrm, M, r, P, d, tau, k0, k1, k2, lane);
    if (valid == 0) return;

    float *outu = mu + (size_t)gw * (size_t)d;
    float *outb = mb + (size_t)gw * (size_t)d;
    for (int e = lane; e < d; e += 32)
    {
        outu[e] = 0.f;
        outb[e] = 0.f;
    }
    __syncwarp();
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        if (b < 0) continue;
        for (int i = 0; i < r; ++i)
        {
            const int s = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f) continue;
            const float c = wt[s] * asoc[s];
            if (c == 0.f) continue;
            const float *up = U + (size_t)slot * (size_t)d;
            const float *bp = B + (size_t)slot * (size_t)d;
            for (int e = lane; e < d; e += 32)
            {
                outu[e] += c * up[e];
                outb[e] += c * bp[e];
            }
        }
    }
    TAPE_PDL_TRIGGER();
}

// ------------------------------------------------------------------ backward
extern "C" __global__ void tape_hippo_replay_read_bw_k(
    const float *q, const float *Z, const float *K, const float *U, const float *B,
    const float *A, const float *C, const float *rho, const float *hit, const float *gmu,
    const float *gmb, float *dq, int N, int M, int r, int P, int d, float tau, float k0,
    float k1, float k2)
{
    TAPE_PDL_SYNC();
    const int lane = (int)(threadIdx.x & 31);
    const int wid = (int)(threadIdx.x >> 5);
    const int warps = (int)(blockDim.x >> 5);
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int S = P * r;
    extern __shared__ float sh[];
    const int slice = HR_SLICE_BW(d, S, P, M);
    float *surv = sh + (size_t)warps * (size_t)slice;
    hr_survival(A, surv, M, r, d);
    __syncthreads();
    if (gw >= N) return;

    float *base = sh + (size_t)wid * (size_t)slice;
    float *qn = base;
    float *retr = qn + d;
    float *asoc = retr + S;
    float *wt = asoc + S;
    float *pr = wt + S;
    float *bom = pr + S;
    int *top = (int *)(bom + S);
    float *cs = (float *)(top + P);
    float *gacc = cs + M; // [d] query gradient accumulator
    float *aa = gacc + d; // [S] A_s = <gmu, U_s> + <gmb, B_s>

    float qnrm = 1.f;
    const int valid =
        hr_prepare(q + (size_t)gw * (size_t)d, Z, K, C, rho, hit, surv, qn, retr, asoc, wt, pr,
                   bom, top, cs, qnrm, M, r, P, d, tau, k0, k1, k2, lane);
    if (valid == 0) return;

    const float *gup = gmu + (size_t)gw * (size_t)d;
    const float *gbp = gmb + (size_t)gw * (size_t)d;
    // A_s per probed slot, then the softmax moment  sum_s N_s ,  N_s = w_s d_s A_s.
    float sumN = 0.f;
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        if (b < 0) continue;
        for (int i = 0; i < r; ++i)
        {
            const int s = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f) continue;
            const float *up = U + (size_t)slot * (size_t)d;
            const float *bp = B + (size_t)slot * (size_t)d;
            float ag = 0.f, ab = 0.f;
            for (int e = lane; e < d; e += 32)
            {
                ag += gup[e] * up[e];
                ab += gbp[e] * bp[e];
            }
            const float A = hr_warp_sum(ag) + hr_warp_sum(ab);
            if (lane == 0) aa[s] = A;
            sumN += wt[s] * asoc[s] * A;
        }
    }
    for (int e = lane; e < d; e += 32) gacc[e] = 0.f;
    __syncwarp();

    const float inv_tau = 1.f / fmaxf(tau, 1e-6f);
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        if (b < 0) continue;
        for (int i = 0; i < r; ++i)
        {
            const int s = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f) continue;
            const float a_s = aa[s];
            const float dl_dd = wt[s] * a_s; // dL / d d_s
            const float dl_da = inv_tau * (wt[s] * asoc[s] * a_s - pr[s] * sumN);
            if (dl_dd == 0.f && dl_da == 0.f) continue;
            const float *kp = K + (size_t)slot * (size_t)d;
            const float *zp = Z + (size_t)slot * (size_t)d;
            float nk = 0.f, nz = 0.f;
            for (int e = lane; e < d; e += 32)
            {
                nk += kp[e] * kp[e];
                nz += zp[e] * zp[e];
            }
            const float ik = 1.f / (sqrtf(hr_warp_sum(nk)) + 1e-8f);
            const float iz = 1.f / (sqrtf(hr_warp_sum(nz)) + 1e-8f);
            for (int e = lane; e < d; e += 32)
                gacc[e] += dl_dd * (kp[e] * ik - asoc[s] * qn[e]) +
                           dl_da * (zp[e] * iz - retr[s] * qn[e]);
        }
    }
    float *dqn = dq + (size_t)gw * (size_t)d;
    const float inv_n = 1.f / qnrm;
    for (int e = lane; e < d; e += 32) dqn[e] += gacc[e] * inv_n;
    TAPE_PDL_TRIGGER();
}

// ---------------------------------------------------------------- launchers
namespace
{
    inline int hr_warps_for(size_t slice_floats, size_t surv_floats)
    {
        const size_t budget = 40 * 1024 / sizeof(float);
        if (slice_floats + surv_floats + 8 >= budget) return 1;
        size_t warps = (budget - surv_floats) / (slice_floats + 1);
        if (warps < 1) warps = 1;
        if (warps > 8) warps = 8;
        return (int)warps;
    }
} // namespace

extern "C" int tape_launch_hippo_replay_read_fw(const float *q, const float *Z, const float *K,
                                                const float *U, const float *B, const float *A,
                                                const float *C, const float *rho, const float *hit,
                                                float *mu, float *mb, int N, int M, int r, int P,
                                                int d, float tau, float k0, float k1, float k2,
                                                cudaStream_t st)
{
    if (N > 0)
    {
        const int S = P * r;
        const size_t slice = (size_t)(HR_SLICE(d, S, P, M));
        const size_t surv = (size_t)M * (size_t)r;
        const int warps = hr_warps_for(slice, surv);
        const size_t smem = ((size_t)warps * slice + surv) * sizeof(float);
        const int th = warps * 32;
        const int blocks = (N + warps - 1) / warps;
        tape_hippo_replay_read_fw_k<<<blocks, th, smem, st>>>(
            q, Z, K, U, B, A, C, rho, hit, mu, mb, N, M, r, P, d, tau, k0, k1, k2);
    }
    return (int)cudaGetLastError();
}

extern "C" int tape_launch_hippo_replay_read_bw(const float *q, const float *Z, const float *K,
                                                const float *U, const float *B, const float *A,
                                                const float *C, const float *rho, const float *hit,
                                                const float *gmu, const float *gmb, float *dq,
                                                int N, int M, int r, int P, int d, float tau,
                                                float k0, float k1, float k2, cudaStream_t st)
{
    if (N > 0)
    {
        const int S = P * r;
        const size_t slice = (size_t)(HR_SLICE_BW(d, S, P, M));
        const size_t surv = (size_t)M * (size_t)r;
        const int warps = hr_warps_for(slice, surv);
        const size_t smem = ((size_t)warps * slice + surv) * sizeof(float);
        const int th = warps * 32;
        const int blocks = (N + warps - 1) / warps;
        tape_hippo_replay_read_bw_k<<<blocks, th, smem, st>>>(q, Z, K, U, B, A, C, rho, hit, gmu,
                                                              gmb, dq, N, M, r, P, d, tau, k0,
                                                              k1, k2);
    }
    return (int)cudaGetLastError();
}

#undef HR_SLICE
#undef HR_SLICE_BW
