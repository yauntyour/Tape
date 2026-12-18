// ============================================================================
// ops/cuda_hippo_replay.cu — CUDA kernels for the HippoReplay memory (math.tex
// §3-5).
//
// Warp-cooperative layout: one warp (32 lanes) per token.  Feature dimensions
// are lane-strided (coalesced) and reduced through warp shuffles, so the
// O(M*r*d) table scans run at memory bandwidth instead of one thread's strided
// scalar loop.  Per-token probe weights live in shared memory (dynamic, sized
// by the launcher from P*r).  Backward recomputes the tiny per-token selection
// deterministically instead of staging a [N, P*r] tensor.
// ============================================================================
#include <cuda_runtime.h>
#include <cmath>

#define VG_END() return (int)cudaGetLastError()

__device__ __forceinline__ float vg_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float vg_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float vg_bcast(float v) { return __shfl_sync(0xffffffffu, v, 0); }
__device__ __forceinline__ float vg_dot(const float *a, const float *b, int D, int lane)
{
    float s = 0.f;
    for (int d = lane; d < D; d += 32) s += a[d] * b[d];
    return vg_bcast(vg_warp_sum(s));
}

// Top-P bucket probe list (P <= 64), replicated across the warp's lanes.
__device__ void vg_probe_top(const float *qp, float qn, const float *C, int M, int P, int dq,
                             int lane, int *top)
{
    float ts[64];
    for (int k = 0; k < P; ++k)
    {
        top[k] = -1;
        ts[k] = -1e30f;
    }
    for (int j = 0; j < M; ++j)
    {
        const float *cj = C + (size_t)j * (size_t)dq;
        const float dot = vg_dot(qp, cj, dq, lane);
        const float cn2 = vg_dot(cj, cj, dq, lane);
        const float sc = dot / (qn * (sqrtf(cn2) + 1e-8f));
        if (sc <= ts[P - 1]) continue;
        int pos = P - 1;
        while (pos > 0 && sc > ts[pos - 1])
        {
            ts[pos] = ts[pos - 1];
            top[pos] = top[pos - 1];
            --pos;
        }
        ts[pos] = sc;
        top[pos] = j;
    }
}

// Per-bucket omega gate + max softmax score over probed valid slots.
__device__ int vg_probe_scores(const float *qp, float qn, const float *K, const float *rho,
                               const float *hit, int r, int P, int dq, int lane,
                               const int *top, float inv_sqrt_dq, float k0, float k1, float k2,
                               float *om_arr, float *smax_out)
{
    float smax = -1e30f;
    int valid = 0;
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        float hitmax = 0.f;
        bool any = false;
        for (int i = 0; i < r; ++i)
        {
            const int slot = b * r + i;
            if (rho[slot] <= 0.f) continue;
            const float *kp = K + (size_t)slot * (size_t)dq;
            const float dot = vg_dot(qp, kp, dq, lane);
            const float kn2 = vg_dot(kp, kp, dq, lane);
            const float cs = dot / (qn * (sqrtf(kn2) + 1e-8f));
            if (!any || cs > hitmax) hitmax = cs;
            any = true;
            const float s = dot * inv_sqrt_dq;
            if (s > smax) smax = s;
            ++valid;
        }
        om_arr[k] = vg_sigmoid(k0 + k1 * (any ? hitmax : 0.f) + k2 * log1pf(hit[b]));
    }
    *smax_out = smax;
    return valid;
}

// ---------------------------------------------------------------- hippo_replay read
extern "C" __global__ void tape_hippo_replay_read_fw_k(const float *q, const float *K,
                                                       const float *V, const float *C,
                                                       const float *rho, const float *hit,
                                                       float *out, int N, int M, int r, int P,
                                                       int dq, int dm, float k0, float k1,
                                                       float k2)
{
    extern __shared__ float sh[];
    const int lane = (int)(threadIdx.x & 31);
    const int wid = (int)(threadIdx.x >> 5);
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (gw >= N || P > 64) return;
    const int S = P * r;
    float *wbuf = sh + (size_t)wid * (size_t)S;

    const float *qp = q + (size_t)gw * (size_t)dq;
    float *op = out + (size_t)gw * (size_t)dm;
    const float q2 = vg_dot(qp, qp, dq, lane);
    const float qn = sqrtf(q2) + 1e-8f;
    const float inv_sqrt_dq = rsqrtf((float)dq);
    int top[64];
    float om_arr[64], smax = 0.f;
    vg_probe_top(qp, qn, C, M, P, dq, lane, top);
    if (!vg_probe_scores(qp, qn, K, rho, hit, r, P, dq, lane, top, inv_sqrt_dq, k0, k1, k2,
                         om_arr, &smax))
        return;

    float denom = 0.f;
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        for (int i = 0; i < r; ++i)
        {
            const int idx = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f)
            {
                if (lane == 0) wbuf[idx] = 0.f;
                continue;
            }
            const float *kp = K + (size_t)slot * (size_t)dq;
            const float dot = vg_dot(qp, kp, dq, lane);
            const float e = expf(dot * inv_sqrt_dq - smax);
            denom += e;
            if (lane == 0) wbuf[idx] = e;
        }
    }
    if (denom <= 0.f) return;
    const float inv = 1.f / denom;
    if (lane == 0)
    {
        for (int k = 0; k < P; ++k)
        {
            const float om = om_arr[k] * inv;
            for (int i = 0; i < r; ++i) wbuf[k * r + i] *= om;
        }
    }
    __syncwarp();
    for (int e0 = 0; e0 < dm; e0 += 32)
    {
        const int e = e0 + lane;
        if (e >= dm) continue;
        float acc = 0.f;
        for (int k = 0; k < P; ++k)
        {
            const int b = top[k];
            for (int i = 0; i < r; ++i)
            {
                const int slot = b * r + i;
                if (rho[slot] <= 0.f) continue;
                acc += wbuf[k * r + i] * V[(size_t)slot * (size_t)dm + e];
            }
        }
        op[e] = acc;
    }
}

extern "C" __global__ void tape_hippo_replay_read_bw_k(const float *q, const float *K,
                                                       const float *V, const float *C,
                                                       const float *rho, const float *hit,
                                                       const float *dout, float *dq_out, int N,
                                                       int M, int r, int P, int dq, int dm,
                                                       float k0, float k1, float k2)
{
    extern __shared__ float sh[];
    const int lane = (int)(threadIdx.x & 31);
    const int wid = (int)(threadIdx.x >> 5);
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (gw >= N || P > 64) return;
    const int S = P * r;
    float *pbuf = sh + (size_t)wid * (size_t)(3 * S);
    float *wbuf = pbuf + S; // p * omega
    float *gbuf = wbuf + S; // <dout, V_slot>

    const float *qp = q + (size_t)gw * (size_t)dq;
    const float *dop = dout + (size_t)gw * (size_t)dm;
    float *dqp = dq_out + (size_t)gw * (size_t)dq;
    const float q2 = vg_dot(qp, qp, dq, lane);
    const float qn = sqrtf(q2) + 1e-8f;
    const float inv_sqrt_dq = rsqrtf((float)dq);
    int top[64];
    float om_arr[64], smax = 0.f;
    vg_probe_top(qp, qn, C, M, P, dq, lane, top);
    if (!vg_probe_scores(qp, qn, K, rho, hit, r, P, dq, lane, top, inv_sqrt_dq, k0, k1, k2,
                         om_arr, &smax))
        return;

    float denom = 0.f;
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        for (int i = 0; i < r; ++i)
        {
            const int idx = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f)
            {
                if (lane == 0)
                {
                    pbuf[idx] = 0.f;
                    wbuf[idx] = 0.f;
                    gbuf[idx] = 0.f;
                }
                continue;
            }
            const float *kp = K + (size_t)slot * (size_t)dq;
            const float *vp = V + (size_t)slot * (size_t)dm;
            const float dot = vg_dot(qp, kp, dq, lane);
            const float e = expf(dot * inv_sqrt_dq - smax);
            denom += e;
            if (lane == 0) pbuf[idx] = e;
            const float gv = vg_dot(dop, vp, dm, lane);
            if (lane == 0) gbuf[idx] = gv;
        }
    }
    if (denom <= 0.f) return;
    const float inv = 1.f / denom;
    if (lane == 0)
    {
        for (int k = 0; k < P; ++k)
        {
            const float om = om_arr[k];
            for (int i = 0; i < r; ++i)
            {
                const int idx = k * r + i;
                const float p = pbuf[idx] * inv;
                pbuf[idx] = p;
                wbuf[idx] = p * om;
            }
        }
    }
    __syncwarp();
    float spg = 0.f;
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        for (int i = 0; i < r; ++i)
        {
            const int idx = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f) continue;
            spg += wbuf[idx] * gbuf[idx];
        }
    }
    for (int k = 0; k < P; ++k)
    {
        const int b = top[k];
        for (int i = 0; i < r; ++i)
        {
            const int idx = k * r + i;
            const int slot = b * r + i;
            if (rho[slot] <= 0.f) continue;
            const float ds = (wbuf[idx] * gbuf[idx] - pbuf[idx] * spg) * inv_sqrt_dq;
            const float *kp = K + (size_t)slot * (size_t)dq;
            for (int d = lane; d < dq; d += 32) dqp[d] += ds * kp[d];
        }
    }
}

// ----------------------------------------- target slot / losses (warp-coop)
__device__ int vg_target_slot_warp(const float *qp, float qn, const float *K, const float *C,
                                   const float *rho, int M, int r, int dq, int lane, int *top)
{
    vg_probe_top(qp, qn, C, M, 1, dq, lane, top);
    const int b = top[0];
    int tgt = -1;
    float bc = -1e30f;
    for (int i = 0; i < r; ++i)
    {
        const int slot = b * r + i;
        if (rho[slot] <= 0.f) continue;
        const float *kp = K + (size_t)slot * (size_t)dq;
        const float dot = vg_dot(qp, kp, dq, lane);
        const float kn2 = vg_dot(kp, kp, dq, lane);
        const float cs = dot / (qn * (sqrtf(kn2) + 1e-8f));
        if (cs > bc)
        {
            bc = cs;
            tgt = slot;
        }
    }
    return tgt;
}

extern "C" __global__ void tape_hippo_replay_retr_fw_k(const float *q, const float *K,
                                                       const float *V, const float *C,
                                                       const float *rho, float *out, int N,
                                                       int M, int r, int dq, int dm, float tau)
{
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (gw >= N) return;
    const float *qp = q + (size_t)gw * (size_t)dq;
    const float q2 = vg_dot(qp, qp, dq, lane);
    const float qn = sqrtf(q2) + 1e-8f;
    int top[1];
    const int tgt = vg_target_slot_warp(qp, qn, K, C, rho, M, r, dq, lane, top);
    if (tgt < 0) return;
    const int nslots = M * r;
    float mx = -1e30f, se = 0.f, tlogit = 0.f;
    for (int slot = 0; slot < nslots; ++slot)
    {
        if (rho[slot] <= 0.f) continue;
        const float *vp = V + (size_t)slot * (size_t)dm;
        const float dot = vg_dot(qp, vp, dm, lane);
        const float v2 = vg_dot(vp, vp, dm, lane);
        const float lg = dot / (qn * (sqrtf(v2) + 1e-8f)) / tau;
        if (lg > mx)
        {
            se = se * expf(mx - lg) + 1.f;
            mx = lg;
        }
        else
            se += expf(lg - mx);
        if (slot == tgt) tlogit = lg;
    }
    if (lane == 0 && se > 0.f) atomicAdd(out, (mx + logf(se) - tlogit) / (float)N);
}

extern "C" __global__ void tape_hippo_replay_retr_bw_k(const float *q, const float *K,
                                                       const float *V, const float *C,
                                                       const float *rho, const float *gout,
                                                       float *dq_out, int N, int M, int r,
                                                       int dq, int dm, float tau, float ls)
{
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (gw >= N) return;
    const float *qp = q + (size_t)gw * (size_t)dq;
    float *dqp = dq_out + (size_t)gw * (size_t)dq;
    const float q2 = vg_dot(qp, qp, dq, lane);
    const float qn = sqrtf(q2) + 1e-8f;
    int top[1];
    const int tgt = vg_target_slot_warp(qp, qn, K, C, rho, M, r, dq, lane, top);
    if (tgt < 0) return;
    const int nslots = M * r;
    float mx = -1e30f, se = 0.f;
    for (int slot = 0; slot < nslots; ++slot)
    {
        if (rho[slot] <= 0.f) continue;
        const float *vp = V + (size_t)slot * (size_t)dm;
        const float dot = vg_dot(qp, vp, dm, lane);
        const float v2 = vg_dot(vp, vp, dm, lane);
        const float lg = dot / (qn * (sqrtf(v2) + 1e-8f)) / tau;
        if (lg > mx)
        {
            se = se * expf(mx - lg) + 1.f;
            mx = lg;
        }
        else
            se += expf(lg - mx);
    }
    if (se <= 0.f) return;
    const float scale = ls * (*gout) / ((float)N * tau * qn);
    const float q2inv = 1.f / (qn * qn);
    const float inv_se = 1.f / se;
    for (int slot = 0; slot < nslots; ++slot)
    {
        if (rho[slot] <= 0.f) continue;
        const float *vp = V + (size_t)slot * (size_t)dm;
        const float dot = vg_dot(qp, vp, dm, lane);
        const float v2 = vg_dot(vp, vp, dm, lane);
        const float vn = sqrtf(v2) + 1e-8f;
        const float sim = dot / (qn * vn);
        const float prob = expf(sim / tau - mx) * inv_se;
        const float dl = prob - (slot == tgt ? 1.f : 0.f);
        const float c = dl * scale;
        for (int d = lane; d < dq; d += 32)
            dqp[d] += c * (vp[d] / (qn * vn) - sim * qp[d] * q2inv);
    }
}

extern "C" __global__ void tape_hippo_replay_quant_fw_k(const float *vtilde, const float *q,
                                                        const float *K, const float *V,
                                                        const float *C, const float *rho,
                                                        float *out, int N, int M, int r, int dq,
                                                        int dm)
{
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (gw >= N) return;
    const float *qp = q + (size_t)gw * (size_t)dq;
    const float q2 = vg_dot(qp, qp, dq, lane);
    const float qn = sqrtf(q2) + 1e-8f;
    int top[1];
    const int tgt = vg_target_slot_warp(qp, qn, K, C, rho, M, r, dq, lane, top);
    if (tgt < 0) return;
    const float *vp = vtilde + (size_t)gw * (size_t)dm;
    const float *Vt = V + (size_t)tgt * (size_t)dm;
    float acc = 0.f;
    for (int e = lane; e < dm; e += 32)
    {
        const float d = vp[e] - Vt[e];
        acc += d * d;
    }
    acc = vg_warp_sum(acc);
    if (lane == 0) atomicAdd(out, acc / (float)dm / (float)N);
}

extern "C" __global__ void tape_hippo_replay_quant_bw_k(const float *vtilde, const float *q,
                                                        const float *K, const float *V,
                                                        const float *C, const float *rho,
                                                        const float *gout, float *dv_out, int N,
                                                        int M, int r, int dq, int dm, float ls)
{
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (gw >= N) return;
    const float *qp = q + (size_t)gw * (size_t)dq;
    const float q2 = vg_dot(qp, qp, dq, lane);
    const float qn = sqrtf(q2) + 1e-8f;
    int top[1];
    const int tgt = vg_target_slot_warp(qp, qn, K, C, rho, M, r, dq, lane, top);
    if (tgt < 0) return;
    const float *vp = vtilde + (size_t)gw * (size_t)dm;
    const float *Vt = V + (size_t)tgt * (size_t)dm;
    float *dv = dv_out + (size_t)gw * (size_t)dm;
    const float scale = ls * (*gout) * 2.f / ((float)N * (float)dm);
    for (int e = lane; e < dm; e += 32) dv[e] += scale * (vp[e] - Vt[e]);
}

// ------------------------------------------------------ launchers
extern "C" int tape_launch_hippo_replay_read_fw(const float *q, const float *K,
                                               const float *V, const float *C,
                                               const float *rho, const float *hit, float *out,
                                               int N, int M, int r, int P, int dq, int dm,
                                               float k0, float k1, float k2, cudaStream_t st)
{
    if (N > 0)
    {
        const int S = P * r;
        int warps = 4;
        while (warps > 1 && (size_t)warps * (size_t)S * sizeof(float) > 40 * 1024) warps >>= 1;
        const int th = warps * 32;
        const size_t smem = (size_t)warps * (size_t)S * sizeof(float);
        tape_hippo_replay_read_fw_k<<<(N + warps - 1) / warps, th, smem, st>>>(
            q, K, V, C, rho, hit, out, N, M, r, P, dq, dm, k0, k1, k2);
    }
    VG_END();
}
extern "C" int tape_launch_hippo_replay_read_bw(const float *q, const float *K,
                                               const float *V, const float *C,
                                               const float *rho, const float *hit,
                                               const float *dout, float *dq_out, int N, int M,
                                               int r, int P, int dq, int dm, float k0, float k1,
                                               float k2, cudaStream_t st)
{
    if (N > 0)
    {
        const int S = P * r;
        int warps = 4;
        while (warps > 1 && (size_t)warps * (size_t)(3 * S) * sizeof(float) > 40 * 1024)
            warps >>= 1;
        const int th = warps * 32;
        const size_t smem = (size_t)warps * (size_t)(3 * S) * sizeof(float);
        tape_hippo_replay_read_bw_k<<<(N + warps - 1) / warps, th, smem, st>>>(
            q, K, V, C, rho, hit, dout, dq_out, N, M, r, P, dq, dm, k0, k1, k2);
    }
    VG_END();
}
extern "C" int tape_launch_hippo_replay_retr_fw(const float *q, const float *K,
                                               const float *V, const float *C,
                                               const float *rho, float *out, int N, int M,
                                               int r, int dq, int dm, float tau, cudaStream_t st)
{
    if (N > 0)
        tape_hippo_replay_retr_fw_k<<<(N + 7) / 8, 256, 0, st>>>(
            q, K, V, C, rho, out, N, M, r, dq, dm, tau);
    VG_END();
}
extern "C" int tape_launch_hippo_replay_retr_bw(const float *q, const float *K,
                                               const float *V, const float *C,
                                               const float *rho, const float *gout,
                                               float *dq_out, int N, int M, int r, int dq,
                                               int dm, float tau, float ls, cudaStream_t st)
{
    if (N > 0)
        tape_hippo_replay_retr_bw_k<<<(N + 7) / 8, 256, 0, st>>>(
            q, K, V, C, rho, gout, dq_out, N, M, r, dq, dm, tau, ls);
    VG_END();
}
extern "C" int tape_launch_hippo_replay_quant_fw(const float *vtilde, const float *q,
                                                const float *K, const float *V,
                                                const float *C, const float *rho, float *out,
                                                int N, int M, int r, int dq, int dm,
                                                cudaStream_t st)
{
    if (N > 0)
        tape_hippo_replay_quant_fw_k<<<(N + 7) / 8, 256, 0, st>>>(
            vtilde, q, K, V, C, rho, out, N, M, r, dq, dm);
    VG_END();
}
extern "C" int tape_launch_hippo_replay_quant_bw(const float *vtilde, const float *q,
                                                const float *K, const float *V,
                                                const float *C, const float *rho,
                                                const float *gout, float *dv_out, int N, int M,
                                                int r, int dq, int dm, float ls, cudaStream_t st)
{
    if (N > 0)
        tape_hippo_replay_quant_bw_k<<<(N + 7) / 8, 256, 0, st>>>(
            vtilde, q, K, V, C, rho, gout, dv_out, N, M, r, dq, dm, ls);
    VG_END();
}
