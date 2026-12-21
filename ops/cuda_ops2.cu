// ============================================================================
// ops/cuda_ops2.cu — compiled CUDA kernels for MetaModel operators (part 2:
// FCDA recurrence and two-stage MoA).
// ============================================================================
#include <cuda_runtime.h>
#include "cuda_pdl.cuh"

#define TAPE_OPS2_BLOCKS(n) (unsigned)(((long long)(n) + 255) / 256)
#define TAPE_OPS2_END() return (int)cudaGetLastError()

extern "C" __global__ void tape_fcda_fw_split_k(const float *q, const float *k, const float *v,
                                                const float *b, const float *w, const float *alpha,
                                                const float *s, const float *gamma, float *o,
                                                float *states, float *Sfin, int R, int L, int Dk,
                                                int Dv, int G, int C, float *uo);
extern "C" __global__ void tape_fcda_bw_split_k(const float *q, const float *k, const float *v,
                                                const float *b, const float *w, const float *alpha,
                                                const float *s, const float *gamma,
                                                const float *dop, const float *states, float *dq,
                                                float *dk, float *dv, float *db, float *dw,
                                                float *dal, float *ds, float *dga, float *adj,
                                                int R, int L, int Dk, int Dv, int G, int C,
                                                float *scratch);
extern "C" __global__ void tape_fcda_bw_split_reduce_k(const float *scratch, float *dq, float *dk,
                                                       float *db, float *dal, float *dga, int R,
                                                       int L, int Dk, int C);

// ===========================================================================
// FCDA recurrence (sequential per (batch, head); one block per r)
// ===========================================================================
inline __device__ int fcda_group_of(int e, int Dv, int G) { return (int)(((long long)e * G) / Dv); }

extern "C" __global__ void tape_fcda_fw_k(const float *q, const float *k, const float *v,
                                          const float *b, const float *w, const float *alpha,
                                          const float *s, const float *gamma, float *o,
                                          float *states, float *Sfin, float *s_work, int R, int L,
                                          int Dk, int Dv, int G, float *uo)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    float *k_s = sm;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z = er + Dv;
    const int DD = Dk * Dv;
    float *S = s_work + (long long)r * DD;
    for (int t = 0; t < L; ++t)
    {
        const long long rt = (long long)r * L + t;
        for (int i = threadIdx.x; i < DD; i += blockDim.x) states[rt * DD + i] = S[i];
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * S[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float uc = w[rt * Dv + e] + gam * sv * (v[rt * Dv + e] - pred[e]);
            if (uo) uo[rt * Dv + e] = uc;
            z[e] = uc - er[e];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            S[i] = al_s[d] * S[i] + k_s[d] * z[e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += q_s[d] * S[d * Dv + e];
            o[rt * Dv + e] = acc;
        }
        __syncthreads();
    }
    if (Sfin)
        for (int i = threadIdx.x; i < DD; i += blockDim.x) Sfin[(long long)r * DD + i] = S[i];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_fw_smem_k(const float *q, const float *k, const float *v,
                                              const float *b, const float *w, const float *alpha,
                                              const float *s, const float *gamma, float *o,
                                              float *states, float *Sfin, int R, int L, int Dk,
                                              int Dv, int G, float *uo)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    const int DD = Dk * Dv;
    float *S = sm;                       // on-chip state matrix (SM shared cache)
    float *k_s = S + DD;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z = er + Dv;
    for (int i = threadIdx.x; i < DD; i += blockDim.x) S[i] = 0.f;
    __syncthreads();
    for (int t = 0; t < L; ++t)
    {
        const long long rt = (long long)r * L + t;
        // snapshot S_{t-1} for the backward pass only; the state itself stays in SMEM
        for (int i = threadIdx.x; i < DD; i += blockDim.x) states[rt * DD + i] = S[i];
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * S[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float uc = w[rt * Dv + e] + gam * sv * (v[rt * Dv + e] - pred[e]);
            if (uo) uo[rt * Dv + e] = uc;
            z[e] = uc - er[e];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            S[i] = al_s[d] * S[i] + k_s[d] * z[e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += q_s[d] * S[d * Dv + e];
            o[rt * Dv + e] = acc;
        }
        __syncthreads();
    }
    if (Sfin)
        for (int i = threadIdx.x; i < DD; i += blockDim.x) Sfin[(long long)r * DD + i] = S[i];
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_fcda_fw(const float *q, const float *k, const float *v, const float *b,
                                   const float *w, const float *alpha, const float *s,
                                   const float *gamma, float *o, float *states, float *Sfin,
                                   float *s_work, int R, int L, int Dk, int Dv, int G,
                                   float *uo, cudaStream_t st)
{
    if (R > 0)
    {
        const int C = 8;
        if (Dv % C == 0)
        {
            const int Ec = Dv / C;
            const size_t smem_split =
                ((size_t)Dk * Ec + (size_t)4 * Dk + (size_t)3 * Ec) * sizeof(float);
            if (smem_split <= 44 * 1024)
            {
                TAPE_PDL_LAUNCH(tape_fcda_fw_split_k, (unsigned)(R * C), 128, smem_split, st,
                                q, k, v, b, w, alpha, s, gamma, o, states, Sfin, R, L, Dk, Dv, G,
                                C, uo);
                TAPE_OPS2_END();
            }
        }
        const size_t dd = (size_t)Dk * (size_t)Dv;
        const size_t smem_bytes = (dd + (size_t)4 * Dk + (size_t)3 * Dv) * sizeof(float);
        if (smem_bytes <= 44 * 1024)
        {
            TAPE_PDL_LAUNCH(tape_fcda_fw_smem_k, R, 256, smem_bytes, st, q, k, v, b, w, alpha, s, gamma, o,
                                                            states, Sfin, R, L, Dk, Dv, G, uo);
        }
        else
        {
            cudaMemsetAsync(s_work, 0, (size_t)R * Dk * Dv * sizeof(float), st);
            const size_t sh = (size_t)(4 * Dk + 3 * Dv) * sizeof(float);
            TAPE_PDL_LAUNCH(tape_fcda_fw_k, R, 256, sh, st, q, k, v, b, w, alpha, s, gamma, o, states, Sfin, s_work, R,
                                                L, Dk, Dv, G, uo);
        }
    }
    TAPE_OPS2_END();
}

// ---------------------------------------------------------------------------
// FCDA incremental step: one token, state carried across launches.
//   P = diag(alpha) S ; z = w + gamma*s*(v - k^T P) - b^T P
//   S = P + k z^T     ; o = q^T S
// One block per head; the state lives in shared memory for the step.
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_fcda_step_fw_k(const float *q, const float *k, const float *v,
                                               const float *b, const float *w, const float *al,
                                               const float *s, const float *ga, const float *Sin,
                                               float *o, float *Sout, int H, int Dk, int Dv,
                                               int G, float *uo)
{
    const int h = (int)blockIdx.x;
    if (h >= H) return;
    extern __shared__ float smem[];
    float *S = smem;                 // [Dk, Dv]
    float *pred = S + (size_t)Dk * Dv; // [Dv]
    float *er = pred + Dv;             // [Dv]
    float *z = er + Dv;                // [Dv]
    const float *Sh = Sin + (size_t)h * Dk * Dv;
    float *So = Sout + (size_t)h * Dk * Dv;
    const float *kp = k + (size_t)h * Dk, *bp = b + (size_t)h * Dk;
    const float *ap = al + (size_t)h * Dk, *qp = q + (size_t)h * Dk;
    const float *vp = v + (size_t)h * Dv, *wp = w + (size_t)h * Dv;
    const float *sg = s + (size_t)h * G;
    const float gamma = ga[h];

    for (int i = (int)threadIdx.x; i < Dk * Dv; i += (int)blockDim.x)
    {
        const int d = i / Dv;
        S[i] = ap[d] * Sh[i];
        So[i] = S[i];
    }
    __syncthreads();
    for (int e = (int)threadIdx.x; e < Dv; e += (int)blockDim.x)
    {
        float p = 0.f, r = 0.f;
        for (int d = 0; d < Dk; ++d)
        {
            const float vv = S[(size_t)d * Dv + e];
            p += kp[d] * vv;
            r += bp[d] * vv;
        }
        const float se = sg[(int)(((long long)e * G) / Dv)];
        const float u = wp[e] + gamma * se * (vp[e] - p);
        if (uo) uo[(size_t)h * Dv + e] = u;
        z[e] = u - r;
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < Dk * Dv; i += (int)blockDim.x)
    {
        const int d = i / Dv, e = i % Dv;
        So[i] = S[i] + kp[d] * z[e];
    }
    __syncthreads();
    for (int e = (int)threadIdx.x; e < Dv; e += (int)blockDim.x)
    {
        float acc = 0.f;
        for (int d = 0; d < Dk; ++d) acc += qp[d] * So[(size_t)d * Dv + e];
        o[(size_t)h * Dv + e] = acc;
    }
}

extern "C" int tape_launch_fcda_step_fw(const float *q, const float *k, const float *v,
                                        const float *b, const float *w, const float *al,
                                        const float *s, const float *ga, const float *Sin,
                                        float *o, float *Sout, int H, int Dk, int Dv, int G,
                                        float *uo, cudaStream_t st)
{
    if (H > 0)
    {
        const size_t smem = ((size_t)Dk * Dv + (size_t)3 * Dv) * sizeof(float);
        const int threads = 256;
        TAPE_PDL_LAUNCH(tape_fcda_step_fw_k, H, threads, smem, st, q, k, v, b, w, al, s, ga, Sin,
                        o, Sout, H, Dk, Dv, G, uo);
    }
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_fcda_bw_k(const float *q, const float *k, const float *v,
                                          const float *b, const float *w, const float *alpha,
                                          const float *s, const float *gamma, const float *dop,
                                          const float *states, float *dq, float *dk, float *dv,
                                          float *db, float *dw, float *dal, float *ds, float *dga,
                                          float *adj, int R, int L, int Dk, int Dv, int G)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    float *k_s = sm;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z_s = er + Dv;
    float *dop_s = z_s + Dv;
    float *dz_s = dop_s + Dv;
    float *djs_s = dz_s + Dv;
    float *v_s = djs_s + Dv;
    float *w_s = v_s + Dv;
    float *red = w_s + Dv;
    const int DD = Dk * Dv;
    float *Adj = adj + (long long)r * DD;

    for (int t = L - 1; t >= 0; --t)
    {
        const long long rt = (long long)r * L + t;
        const float *stp = states + rt * DD;
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            dop_s[e] = dop[rt * Dv + e];
            v_s[e] = v[rt * Dv + e];
            w_s[e] = w[rt * Dv + e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * stp[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            z_s[e] = w_s[e] + gam * sv * (v_s[e] - pred[e]) - er[e];
        }
        __syncthreads();
        // dq: o = q^T S_t, S_t = P + k z
        if (dq)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                {
                    const float P = al_s[d] * stp[d * Dv + e];
                    acc += (P + k_s[d] * z_s[e]) * dop_s[e];
                }
                dq[rt * Dk + d] += acc;
            }
        }
        // Adj += q * dop
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += q_s[d] * dop_s[e];
        }
        __syncthreads();
        // dz = k^T Adj
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += k_s[d] * Adj[d * Dv + e];
            dz_s[e] = acc;
        }
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * z_s[e];
                dk[rt * Dk + d] += acc;
            }
        }
        if (db)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-dz_s[e]);
                db[rt * Dk + d] += acc;
            }
        }
        __syncthreads();
        // dP += b * (-dz)
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += b_s[d] * (-dz_s[e]);
        }
        // dw / djs / dv / dga / ds
        float local_dga = 0.f;
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const float du = dz_s[e];
            if (dw) dw[rt * Dv + e] += du;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float djs = gam * sv * du;
            djs_s[e] = djs;
            if (dv) dv[rt * Dv + e] += djs;
            const float vp = v_s[e] - pred[e];
            if (ds) atomicAdd(ds + rt * G + g, gam * vp * du);
            local_dga += sv * vp * du;
        }
        red[threadIdx.x] = local_dga;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1)
        {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (dga && threadIdx.x == 0) dga[rt] += red[0];
        __syncthreads();
        // pred = k^T P backprop with -djs
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-djs_s[e]);
                dk[rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += k_s[d] * (-djs_s[e]);
        }
        __syncthreads();
        // P = alpha * S_{t-1}: dal and Adj = alpha * dP
        for (int d = threadIdx.x; d < Dk; d += blockDim.x)
        {
            if (dal)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * stp[d * Dv + e];
                dal[rt * Dk + d] += acc;
            }
            for (int e = 0; e < Dv; ++e) Adj[d * Dv + e] = al_s[d] * Adj[d * Dv + e];
        }
        __syncthreads();
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_bw_smem_k(const float *q, const float *k, const float *v,
                                               const float *b, const float *w, const float *alpha,
                                               const float *s, const float *gamma,
                                               const float *dop, const float *states, float *dq,
                                               float *dk, float *dv, float *db, float *dw,
                                               float *dal, float *ds, float *dga, int R, int L,
                                               int Dk, int Dv, int G)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    const int DD = Dk * Dv;
    float *Adj = sm;                     // on-chip adjoint state (SM shared cache)
    float *k_s = Adj + DD;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z_s = er + Dv;
    float *dop_s = z_s + Dv;
    float *dz_s = dop_s + Dv;
    float *djs_s = dz_s + Dv;
    float *v_s = djs_s + Dv;
    float *w_s = v_s + Dv;
    float *red = w_s + Dv;
    for (int i = threadIdx.x; i < DD; i += blockDim.x) Adj[i] = 0.f;
    __syncthreads();

    for (int t = L - 1; t >= 0; --t)
    {
        const long long rt = (long long)r * L + t;
        const float *stp = states + rt * DD;
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            dop_s[e] = dop[rt * Dv + e];
            v_s[e] = v[rt * Dv + e];
            w_s[e] = w[rt * Dv + e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * stp[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            z_s[e] = w_s[e] + gam * sv * (v_s[e] - pred[e]) - er[e];
        }
        __syncthreads();
        if (dq)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                {
                    const float P = al_s[d] * stp[d * Dv + e];
                    acc += (P + k_s[d] * z_s[e]) * dop_s[e];
                }
                dq[rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += q_s[d] * dop_s[e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += k_s[d] * Adj[d * Dv + e];
            dz_s[e] = acc;
        }
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * z_s[e];
                dk[rt * Dk + d] += acc;
            }
        }
        if (db)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-dz_s[e]);
                db[rt * Dk + d] += acc;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += b_s[d] * (-dz_s[e]);
        }
        float local_dga = 0.f;
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const float du = dz_s[e];
            if (dw) dw[rt * Dv + e] += du;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float djs = gam * sv * du;
            djs_s[e] = djs;
            if (dv) dv[rt * Dv + e] += djs;
            const float vp = v_s[e] - pred[e];
            if (ds) atomicAdd(ds + rt * G + g, gam * vp * du);
            local_dga += sv * vp * du;
        }
        red[threadIdx.x] = local_dga;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1)
        {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (dga && threadIdx.x == 0) dga[rt] += red[0];
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-djs_s[e]);
                dk[rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += k_s[d] * (-djs_s[e]);
        }
        __syncthreads();
        for (int d = threadIdx.x; d < Dk; d += blockDim.x)
        {
            if (dal)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * stp[d * Dv + e];
                dal[rt * Dk + d] += acc;
            }
            for (int e = 0; e < Dv; ++e) Adj[d * Dv + e] = al_s[d] * Adj[d * Dv + e];
        }
        __syncthreads();
    }
    TAPE_PDL_TRIGGER();
}

extern "C" int tape_launch_fcda_bw(const float *q, const float *k, const float *v, const float *b,
                                   const float *w, const float *alpha, const float *s,
                                   const float *gamma, const float *dop, const float *states,
                                   float *dq, float *dk, float *dv, float *db, float *dw,
                                   float *dal, float *ds, float *dga, float *adj, int R, int L,
                                   int Dk, int Dv, int G, cudaStream_t st, float *scratch)
{
    if (R > 0)
    {
        const int C = 8;
        if (scratch && Dv % C == 0 && G % C == 0)
        {
            const int Ec = Dv / C;
            const size_t smem_split =
                ((size_t)Dk * Ec + (size_t)4 * Dk + (size_t)8 * Ec) * sizeof(float);
            if (smem_split <= 44 * 1024)
            {
                TAPE_PDL_LAUNCH(tape_fcda_bw_split_k, (unsigned)(R * C), 128, smem_split, st,
                                q, k, v, b, w, alpha, s, gamma, dop, states, dq, dk, dv, db,
                                dw, dal, ds, dga, adj, R, L, Dk, Dv, G, C, scratch);
                const long long total = (long long)R * L * Dk;
                const unsigned blocks = (unsigned)((total + 255) / 256);
                if (blocks > 0)
                    TAPE_PDL_LAUNCH(tape_fcda_bw_split_reduce_k, blocks, 256, 0, st, scratch,
                                    dq, dk, db, dal, dga, R, L, Dk, C);
                TAPE_OPS2_END();
            }
        }
        const size_t dd = (size_t)Dk * (size_t)Dv;
        const size_t smem_bytes = (dd + (size_t)4 * Dk + (size_t)8 * Dv + 256) * sizeof(float);
        if (smem_bytes <= 44 * 1024)
        {
            TAPE_PDL_LAUNCH(tape_fcda_bw_smem_k, R, 256, smem_bytes, st, q, k, v, b, w, alpha, s, gamma, dop,
                                                            states, dq, dk, dv, db, dw, dal, ds,
                                                            dga, R, L, Dk, Dv, G);
        }
        else
        {
            cudaMemsetAsync(adj, 0, (size_t)R * Dk * Dv * sizeof(float), st);
            const size_t sh = (size_t)(4 * Dk + 9 * Dv + 256) * sizeof(float);
            TAPE_PDL_LAUNCH(tape_fcda_bw_k, R, 256, sh, st, q, k, v, b, w, alpha, s, gamma, dop, states, dq, dk,
                                                dv, db, dw, dal, ds, dga, adj, R, L, Dk, Dv, G);
        }
    }
    TAPE_OPS2_END();
}


// ===========================================================================
// FCDA column-split kernels (value-dimension parallel, higher SM occupancy).
// The FCDA state columns Dv are independent given the per-row decay/erase and
// per-column z/output; splitting Dv across C blocks per (batch,head) turns
// R=16 blocks into R*C=64 blocks.  Cross-column gradient reductions go through
// per-chunk partial buffers + one reduce kernel (no per-token atomics).
// ===========================================================================
extern "C" __global__ void tape_fcda_fw_split_k(const float *q, const float *k, const float *v,
                                                const float *b, const float *w, const float *alpha,
                                                const float *s, const float *gamma, float *o,
                                                float *states, float *Sfin, int R, int L, int Dk,
                                                int Dv, int G, int C, float *uo)
{
    TAPE_PDL_SYNC();
    const int rc = blockIdx.x;
    const int r = rc / C;
    const int c = rc - r * C;
    if (r >= R) return;
    const int Ec = Dv / C;
    const int e0 = c * Ec;
    extern __shared__ float sm[];
    const int DDc = Dk * Ec;
    float *S = sm;
    float *k_s = S + DDc;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Ec;
    float *z = er + Ec;
    for (int i = threadIdx.x; i < DDc; i += blockDim.x) S[i] = 0.f;
    __syncthreads();
    const long long DD = (long long)Dk * Dv;
    for (int t = 0; t < L; ++t)
    {
        const long long rt = (long long)r * L + t;
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            const int ee = i - d * Ec;
            states[rt * DD + (long long)d * Dv + (e0 + ee)] = S[i];
        }
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        __syncthreads();
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * S[d * Ec + ee];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[ee] = pr;
            er[ee] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            const int e = e0 + ee;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float uc = w[rt * Dv + e] + gam * sv * (v[rt * Dv + e] - pred[ee]);
            if (uo) uo[rt * Dv + e] = uc;
            z[ee] = uc - er[ee];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            const int ee = i - d * Ec;
            S[i] = al_s[d] * S[i] + k_s[d] * z[ee];
        }
        __syncthreads();
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += q_s[d] * S[d * Ec + ee];
            o[rt * Dv + (e0 + ee)] = acc;
        }
        __syncthreads();
    }
    if (Sfin)
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            const int ee = i - d * Ec;
            Sfin[(long long)r * DD + (long long)d * Dv + (e0 + ee)] = S[i];
        }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_bw_split_k(const float *q, const float *k, const float *v,
                                                const float *b, const float *w, const float *alpha,
                                                const float *s, const float *gamma,
                                                const float *dop, const float *states, float *dq,
                                                float *dk, float *dv, float *db, float *dw,
                                                float *dal, float *ds, float *dga, float *adj,
                                                int R, int L, int Dk, int Dv, int G, int C,
                                                float *scratch)
{
    (void)adj;
    TAPE_PDL_SYNC();
    const int rc = blockIdx.x;
    const int r = rc / C;
    const int c = rc - r * C;
    if (r >= R) return;
    const int Ec = Dv / C;
    const int e0 = c * Ec;
    extern __shared__ float sm[];
    const int DDc = Dk * Ec;
    float *Adj = sm;
    float *k_s = Adj + DDc;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Ec;
    float *z_s = er + Ec;
    float *dop_s = z_s + Ec;
    float *dz_s = dop_s + Ec;
    float *djs_s = dz_s + Ec;
    float *v_s = djs_s + Ec;
    float *w_s = v_s + Ec;
    __shared__ float red[128];
    for (int i = threadIdx.x; i < DDc; i += blockDim.x) Adj[i] = 0.f;
    __syncthreads();
    const long long DD = (long long)Dk * Dv;
    const long long RLDk = (long long)R * L * Dk;
    const long long RL = (long long)R * L;
    float *pdq = scratch + (long long)c * RLDk;
    float *pdk = scratch + (long long)C * RLDk + (long long)c * RLDk;
    float *pdb = scratch + 2 * (long long)C * RLDk + (long long)c * RLDk;
    float *pdal = scratch + 3 * (long long)C * RLDk + (long long)c * RLDk;
    float *pdga = scratch + 4 * (long long)C * RLDk + (long long)c * RL;
    for (int t = L - 1; t >= 0; --t)
    {
        const long long rt = (long long)r * L + t;
        const float *stp = states + rt * DD;
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            const int e = e0 + ee;
            dop_s[ee] = dop[rt * Dv + e];
            v_s[ee] = v[rt * Dv + e];
            w_s[ee] = w[rt * Dv + e];
        }
        __syncthreads();
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            const int e = e0 + ee;
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * stp[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[ee] = pr;
            er[ee] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            const int e = e0 + ee;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            z_s[ee] = w_s[ee] + gam * sv * (v_s[ee] - pred[ee]) - er[ee];
        }
        __syncthreads();
        if (dq)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                const float ad = al_s[d];
                const float kd = k_s[d];
                for (int ee = 0; ee < Ec; ++ee)
                {
                    const int e = e0 + ee;
                    const float P = ad * stp[d * Dv + e];
                    acc += (P + kd * z_s[ee]) * dop_s[ee];
                }
                pdq[(long long)rt * Dk + d] = acc;
            }
        }
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            const int ee = i - d * Ec;
            Adj[i] += q_s[d] * dop_s[ee];
        }
        __syncthreads();
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += k_s[d] * Adj[d * Ec + ee];
            dz_s[ee] = acc;
        }
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int ee = 0; ee < Ec; ++ee) acc += Adj[d * Ec + ee] * z_s[ee];
                pdk[(long long)rt * Dk + d] = acc;
            }
        }
        if (db)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                const float ad = al_s[d];
                for (int ee = 0; ee < Ec; ++ee)
                {
                    const int e = e0 + ee;
                    acc += (ad * stp[d * Dv + e]) * (-dz_s[ee]);
                }
                pdb[(long long)rt * Dk + d] = acc;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            const int ee = i - d * Ec;
            Adj[i] += b_s[d] * (-dz_s[ee]);
        }
        float local_dga = 0.f;
        for (int ee = threadIdx.x; ee < Ec; ee += blockDim.x)
        {
            const int e = e0 + ee;
            const float du = dz_s[ee];
            if (dw) dw[rt * Dv + e] += du;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float djs = gam * sv * du;
            djs_s[ee] = djs;
            if (dv) dv[rt * Dv + e] += djs;
            const float vp = v_s[ee] - pred[ee];
            if (ds) atomicAdd(ds + rt * G + g, gam * vp * du);
            local_dga += sv * vp * du;
        }
        red[threadIdx.x] = local_dga;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1)
        {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (dga && threadIdx.x == 0) pdga[rt] = red[0];
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                const float ad = al_s[d];
                for (int ee = 0; ee < Ec; ++ee)
                {
                    const int e = e0 + ee;
                    acc += (ad * stp[d * Dv + e]) * (-djs_s[ee]);
                }
                pdk[(long long)rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            const int ee = i - d * Ec;
            Adj[i] += k_s[d] * (-djs_s[ee]);
        }
        __syncthreads();
        for (int d = threadIdx.x; d < Dk; d += blockDim.x)
        {
            if (dal)
            {
                float acc = 0.f;
                for (int ee = 0; ee < Ec; ++ee)
                {
                    const int e = e0 + ee;
                    acc += Adj[d * Ec + ee] * stp[d * Dv + e];
                }
                pdal[(long long)rt * Dk + d] = acc;
            }
        }
        for (int i = threadIdx.x; i < DDc; i += blockDim.x)
        {
            const int d = i / Ec;
            Adj[i] *= al_s[d];
        }
        __syncthreads();
    }
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_bw_split_reduce_k(const float *scratch, float *dq, float *dk,
                                                       float *db, float *dal, float *dga, int R,
                                                       int L, int Dk, int C)
{
    TAPE_PDL_SYNC();
    const long long n = (long long)R * L * Dk;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float sq = 0.f, sk = 0.f, sb = 0.f, sal = 0.f;
        for (int c = 0; c < C; ++c)
        {
            const long long base = (long long)c * n + idx;
            if (dq) sq += scratch[base];
            if (dk) sk += scratch[(long long)C * n + base];
            if (db) sb += scratch[2 * (long long)C * n + base];
            if (dal) sal += scratch[3 * (long long)C * n + base];
        }
        if (dq) dq[idx] += sq;
        if (dk) dk[idx] += sk;
        if (db) db[idx] += sb;
        if (dal) dal[idx] += sal;
    }
    const long long rl = (long long)R * L;
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (dga && j < rl)
    {
        const float *pg = scratch + 4 * (long long)C * n;
        float sg = 0.f;
        for (int c = 0; c < C; ++c) sg += pg[(long long)c * rl + j];
        dga[j] += sg;
    }
    TAPE_PDL_TRIGGER();
}

// ===========================================================================
// MoA
// ===========================================================================
extern "C" __global__ void tape_moa_logits_add_k(const float *logits, const float *bias,
                                                 const float *residual, float *out, int N, int E)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * E;
    if (i < total)
    {
        const int e = (int)(i % E);
        float v = logits[i] + bias[e];
        if (residual) v += residual[i];
        out[i] = v;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_logits_add(const float *logits, const float *bias,
                                          const float *residual, float *out, int N, int E,
                                          cudaStream_t s)
{
    long long total = (long long)N * E;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_logits_add_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, logits, bias, residual, out, N, E);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_zero_k(float *p, long long n)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.f;
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_zero_f32(float *p, long long n, cudaStream_t s)
{
    if (n > 0) TAPE_PDL_LAUNCH(tape_moa_zero_k, TAPE_OPS2_BLOCKS(n), 256, 0, s, p, n);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_router_k(const float *logits, float *scores, int *idx,
                                             float *a, float *w, float *wmat, float *cnt, int N,
                                             int E, int K, float eps)
{
    TAPE_PDL_SYNC();
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    const float *lr = logits + (long long)n * E;
    float *sr = scores + (long long)n * E;
    float mx = -3.402823466e+38f;
    for (int e = 0; e < E; ++e) mx = fmaxf(mx, lr[e]);
    float sum = 0.f;
    for (int e = 0; e < E; ++e)
    {
        sr[e] = expf(lr[e] - mx);
        sum += sr[e];
    }
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    for (int e = 0; e < E; ++e) sr[e] *= inv;
    int *irow = idx + (long long)n * K;
    float *arow = a + (long long)n * K;
    for (int k = 0; k < K; ++k)
    {
        int best = -1;
        float bv = -3.402823466e+38f;
        for (int e = 0; e < E; ++e)
        {
            bool used = false;
            for (int j = 0; j < k; ++j)
                if (irow[j] == e)
                {
                    used = true;
                    break;
                }
            if (used) continue;
            if (best < 0 || sr[e] > bv)
            {
                bv = sr[e];
                best = e;
            }
        }
        irow[k] = best;
        arow[k] = bv;
    }
    float S = eps;
    for (int k = 0; k < K; ++k) S += arow[k];
    float *wr = wmat + (long long)n * E;
    for (int e = 0; e < E; ++e) wr[e] = 0.f;
    float *wrow = w + (long long)n * K;
    for (int k = 0; k < K; ++k)
    {
        const float wk = arow[k] / S;
        wrow[k] = wk;
        wr[irow[k]] = wk;
        atomicAdd(cnt + irow[k], 1.f);
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_router(const float *logits, float *scores, int *idx, float *a,
                                      float *w, float *wmat, float *cnt, int N, int E, int K,
                                      float eps, cudaStream_t s)
{
    cudaMemsetAsync(cnt, 0, (size_t)E * sizeof(float), s);
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_router_k, (unsigned)((N + 127) / 128), 128, 0, s, logits, scores, idx, a, w,
                                                                      wmat, cnt, N, E, K, eps);
    TAPE_OPS2_END();
}

// h[n,hh] += wmat[n*stride + col] * silu(gu[n,hh]) * gu[n,H+hh]
extern "C" __global__ void tape_moa_swiglu_acc_k(const float *gu, const float *wmat, int stride,
                                                 int col, float *h, int N, int H)
{
    TAPE_PDL_SYNC();
    const int n = blockIdx.x;
    if (n >= N) return;
    const float w = wmat[(long long)n * stride + col];
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float gv = gu[(long long)n * 2 * H + hh];
        const float uv = gu[(long long)n * 2 * H + H + hh];
        const float s = 1.f / (1.f + expf(-gv));
        h[(long long)n * H + hh] += w * gv * s * uv;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_swiglu_acc(const float *gu, const float *wmat, int stride, int col,
                                          float *h, int N, int H, cudaStream_t s)
{
    if (N > 0) TAPE_PDL_LAUNCH(tape_moa_swiglu_acc_k, N, 128, 0, s, gu, wmat, stride, col, h, N, H);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_swiglu_bw_k(const float *gu, const float *dh,
                                                const float *wmat, int stride, int col,
                                                float *dgu, float *dwraw, int N, int H)
{
    TAPE_PDL_SYNC();
    const int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float red[128];
    const float w = wmat[(long long)n * stride + col];
    float dot = 0.f;
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float gv = gu[(long long)n * 2 * H + hh];
        const float uv = gu[(long long)n * 2 * H + H + hh];
        const float s = 1.f / (1.f + expf(-gv));
        const float hn = dh[(long long)n * H + hh];
        dot += hn * (gv * s * uv);
        const float du = w * hn;
        dgu[(long long)n * 2 * H + hh] = du * uv * s * (1.f + gv - gv * s);
        dgu[(long long)n * 2 * H + H + hh] = du * gv * s;
    }
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dwraw[(long long)n * stride + col] = red[0];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_swiglu_bw(const float *gu, const float *dh, const float *wmat,
                                         int stride, int col, float *dgu, float *dwraw, int N,
                                         int H, cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_swiglu_bw_k, N, 128, 0, s, gu, dh, wmat, stride, col, dgu, dwraw, N, H);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_accum_rowscale_k(const float *src, const float *wmat,
                                                     int stride, int col, float *dst, int N, int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)N * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const long long n = i / D;
        dst[i] += wmat[n * stride + col] * src[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_accum_rowscale(const float *src, const float *wmat, int stride,
                                              int col, float *dst, int N, int D, cudaStream_t s)
{
    long long total = (long long)N * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_accum_rowscale_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, src, wmat, stride, col,
                                                                          dst, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_gs_k(const float *g, const float *wmat, int stride, int col,
                                         float *gs, int N, int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)N * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const long long n = i / D;
        gs[i] = g[i] * wmat[n * stride + col];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_gs(const float *g, const float *wmat, int stride, int col,
                                  float *gs, int N, int D, cudaStream_t s)
{
    long long total = (long long)N * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_gs_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, g, wmat, stride, col, gs, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_dot_rows_k(const float *a, const float *b, float *out,
                                               int stride, int col, int N, int D)
{
    TAPE_PDL_SYNC();
    const int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float red[128];
    float acc = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += a[(long long)n * D + d] * b[(long long)n * D + d];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[(long long)n * stride + col] = red[0];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_dot_rows(const float *a, const float *b, float *out, int stride,
                                        int col, int N, int D, cudaStream_t s)
{
    if (N > 0) TAPE_PDL_LAUNCH(tape_moa_dot_rows_k, N, 128, 0, s, a, b, out, stride, col, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_aux_fw_k(const float *up_scores, const float *down_scores,
                                             const float *up_cnt, const float *down_cnt, float *y,
                                             int N, int E, int K, float coef)
{
    TAPE_PDL_SYNC();
    const double nk = (double)N * (double)K;
    double bal = 0.0;
    for (int pass = 0; pass < 2; ++pass)
    {
        const float *sc = pass == 0 ? up_scores : down_scores;
        const float *cnt = pass == 0 ? up_cnt : down_cnt;
        for (int e = 0; e < E; ++e)
        {
            if (cnt[e] == 0.f) continue;
            double colsum = 0.0;
            for (int n = 0; n < N; ++n) colsum += (double)sc[(long long)n * E + e];
            bal += (double)coef * (double)cnt[e] / nk * (colsum / (double)N);
        }
    }
    y[0] = (float)((double)E * bal);
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_aux_fw(const float *up_scores, const float *down_scores,
                                      const float *up_cnt, const float *down_cnt, float *y, int N,
                                      int E, int K, float coef, cudaStream_t s)
{
    TAPE_PDL_LAUNCH(tape_moa_aux_fw_k, 1, 1, 0, s, up_scores, down_scores, up_cnt, down_cnt, y, N, E, K, coef);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_aux_grad_k(const float *gaux, const float *up_cnt,
                                               const float *down_cnt, float *ds_up,
                                               float *ds_down, int N, int E, int K, float coef,
                                               float aux_scale)
{
    TAPE_PDL_SYNC();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * E;
    if (i < total)
    {
        const int e = (int)(i % E);
        const float ag = gaux[0] * aux_scale;
        const float k_up = ag * coef * (float)E / (float)N;
        const float nk = (float)N * (float)K;
        ds_up[i] = k_up * (up_cnt[e] / nk);
        ds_down[i] = k_up * (down_cnt[e] / nk);
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_aux_grad(const float *gaux, const float *up_cnt,
                                        const float *down_cnt, float *ds_up, float *ds_down,
                                        int N, int E, int K, float coef, float aux_scale,
                                        cudaStream_t s)
{
    long long total = (long long)N * E;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_aux_grad_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, gaux, up_cnt, down_cnt, ds_up,
                                                                    ds_down, N, E, K, coef,
                                                                    aux_scale);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_topk_adj_k(float *ds, const float *a, const float *dwraw,
                                               const int *idx, int N, int E, int K, float eps)
{
    TAPE_PDL_SYNC();
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    const float *arow = a + (long long)n * K;
    const int *irow = idx + (long long)n * K;
    float *dsrow = ds + (long long)n * E;
    const float *dwrow = dwraw + (long long)n * E;
    float S = eps, sad = 0.f;
    for (int k = 0; k < K; ++k)
    {
        S += arow[k];
        sad += arow[k] * dwrow[irow[k]];
    }
    const float inv = 1.f / S;
    const float c2 = sad * inv * inv;
    for (int k = 0; k < K; ++k)
    {
        const int e = irow[k];
        dsrow[e] += dwrow[e] * inv - c2;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_topk_adj(float *ds, const float *a, const float *dwraw,
                                        const int *idx, int N, int E, int K, float eps,
                                        cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_topk_adj_k, (unsigned)((N + 127) / 128), 128, 0, s, ds, a, dwraw, idx, N, E, K, eps);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_softmax_bwd_k(const float *scores, const float *ds, float *dl,
                                                  int N, int E, int accum)
{
    TAPE_PDL_SYNC();
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    const float *s = scores + (long long)n * E;
    const float *d = ds + (long long)n * E;
    float *o = dl + (long long)n * E;
    float dot = 0.f;
    for (int e = 0; e < E; ++e) dot += s[e] * d[e];
    for (int e = 0; e < E; ++e)
    {
        const float v = s[e] * (d[e] - dot);
        if (accum) o[e] += v;
        else o[e] = v;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_softmax_bwd(const float *scores, const float *ds, float *dl, int N,
                                           int E, int accum, cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_softmax_bwd_k, (unsigned)((N + 127) / 128), 128, 0, s, scores, ds, dl, N, E, accum);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_bias_db_k(const float *g, float *db, int N, int E)
{
    TAPE_PDL_SYNC();
    const int e = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= E) return;
    float s = 0.f;
    for (int n = 0; n < N; ++n) s += g[(long long)n * E + e];
    db[e] += s;
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_bias_db(const float *g, float *db, int N, int E, cudaStream_t s)
{
    if (E > 0) TAPE_PDL_LAUNCH(tape_moa_bias_db_k, (unsigned)((E + 255) / 256), 256, 0, s, g, db, N, E);
    TAPE_OPS2_END();
}

// ---- sparse MoA helpers (grouped active-expert execution) ----------------
extern "C" __global__ void tape_moa_gather_rows_k(const float *x, const int *rows, float *out,
                                                  int M, int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)M * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const long long r = i / D;
        const int d = (int)(i - r * D);
        out[i] = x[(long long)rows[r] * D + d];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_gather_rows(const float *x, const int *rows, float *out, int M,
                                           int D, cudaStream_t s)
{
    long long total = (long long)M * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_gather_rows_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, x, rows, out, M, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_gather_rows_scale_k(const float *x, const int *rows,
                                                        const float *wts, float *out, int M, int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)M * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const long long r = i / D;
        const int d = (int)(i - r * D);
        out[i] = x[(long long)rows[r] * D + d] * wts[r];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_gather_rows_scale(const float *x, const int *rows,
                                                 const float *wts, float *out, int M, int D,
                                                 cudaStream_t s)
{
    long long total = (long long)M * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_gather_rows_scale_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, x, rows, wts, out, M, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_swiglu_acc_k(const float *gu, const int *rows,
                                                        const float *wts, float *h, int M, int H)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= M) return;
    const int n = rows[i];
    const float w = wts[i];
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float gv = gu[(long long)i * 2 * H + hh];
        const float uv = gu[(long long)i * 2 * H + H + hh];
        const float s = 1.f / (1.f + expf(-gv));
        h[(long long)n * H + hh] += w * gv * s * uv;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_swiglu_acc(const float *gu, const int *rows,
                                                 const float *wts, float *h, int M, int H,
                                                 cudaStream_t s)
{
    if (M > 0) TAPE_PDL_LAUNCH(tape_moa_sparse_swiglu_acc_k, M, 128, 0, s, gu, rows, wts, h, M, H);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_acc_k(const float *src, const int *rows,
                                                 const float *wts, float *dst, int M, int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)M * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const long long r = i / D;
        const int d = (int)(i - r * D);
        dst[(long long)rows[r] * D + d] += wts[r] * src[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_acc(const float *src, const int *rows, const float *wts,
                                          float *dst, int M, int D, cudaStream_t s)
{
    long long total = (long long)M * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_sparse_acc_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, src, rows, wts, dst, M, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_scatter_add_k(const float *src, const int *rows, float *dst,
                                                  int M, int D)
{
    TAPE_PDL_SYNC();
    long long total = (long long)M * D;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const long long r = i / D;
        const int d = (int)(i - r * D);
        dst[(long long)rows[r] * D + d] += src[i];
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_scatter_add(const float *src, const int *rows, float *dst, int M,
                                           int D, cudaStream_t s)
{
    long long total = (long long)M * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_scatter_add_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, src, rows, dst, M, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_dot_k(const float *g, const float *y, const int *rows,
                                                 float *dwr, int stride, int col, int M, int D)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= M) return;
    __shared__ float red[128];
    const int n = rows[i];
    float acc = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        acc += g[(long long)n * D + d] * y[(long long)i * D + d];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dwr[(long long)n * stride + col] = red[0];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_dot(const float *g, const float *y, const int *rows,
                                          float *dwr, int stride, int col, int M, int D,
                                          cudaStream_t s)
{
    if (M > 0)
        TAPE_PDL_LAUNCH(tape_moa_sparse_dot_k, M, 128, 0, s, g, y, rows, dwr, stride, col, M, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_swiglu_bw_k(const float *gu, const float *dh,
                                                       const int *rows, const float *wts,
                                                       float *dgu, float *dwr, int stride, int col,
                                                       int M, int H)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= M) return;
    __shared__ float red[128];
    const int n = rows[i];
    const float w = wts[i];
    float dot = 0.f;
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float gv = gu[(long long)i * 2 * H + hh];
        const float uv = gu[(long long)i * 2 * H + H + hh];
        const float s = 1.f / (1.f + expf(-gv));
        const float hn = dh[(long long)n * H + hh];
        dot += hn * (gv * s * uv);
        const float du = w * hn;
        dgu[(long long)i * 2 * H + hh] = du * uv * s * (1.f + gv - gv * s);
        dgu[(long long)i * 2 * H + H + hh] = du * gv * s;
    }
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dwr[(long long)n * stride + col] = red[0];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_swiglu_bw(const float *gu, const float *dh,
                                                const int *rows, const float *wts, float *dgu,
                                                float *dwr, int stride, int col, int M, int H,
                                                cudaStream_t s)
{
    if (M > 0)
        TAPE_PDL_LAUNCH(tape_moa_sparse_swiglu_bw_k, M, 128, 0, s, gu, dh, rows, wts, dgu, dwr,
                        stride, col, M, H);
    TAPE_OPS2_END();
}

// Fused down-expert epilogue: adds the weighted dH contribution to the
// full dh buffer and writes the router weight gradient
//   dwr[token, e] = dot(h[token], dH_weighted) / w
// (dH_weighted = w * G @ W_down, so dividing by w recovers dot(G, y_e)).
extern "C" __global__ void tape_moa_scatter_add_dot_k(const float *src, const int *rows,
                                                      const float *hrows, const float *wts,
                                                      float *dst, float *dwr, int stride, int col,
                                                      int M, int H)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= M) return;
    __shared__ float red[128];
    const int n = rows[i];
    const float *sr = src + (long long)i * H;
    const float *hr = hrows + (long long)i * H;
    float acc = 0.f;
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float v = sr[hh];
        acc += hr[hh] * v;
        dst[(long long)n * H + hh] += v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dwr[(long long)n * stride + col] = red[0] / wts[i];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_scatter_add_dot(const float *src, const int *rows,
                                               const float *hrows, const float *wts, float *dst,
                                               float *dwr, int stride, int col, int M, int H,
                                               cudaStream_t s)
{
    if (M > 0)
        TAPE_PDL_LAUNCH(tape_moa_scatter_add_dot_k, M, 128, 0, s, src, rows, hrows, wts, dst, dwr,
                        stride, col, M, H);
    TAPE_OPS2_END();
}

// ---------------------------------------------------------------------------
// Padded fixed-shape MoA helpers (host-sync-free path).
//
// Each expert owns a fixed slice of N row/wts slots (an expert can receive at
// most N token assignments).  Grouping runs on the GPU; padded kernels check
// i < cnt[e] (device count) and ignore the tail.  This lets the host launch
// every expert GEMM with the fixed shape M=N, so forward and backward contain
// no D2H (except the final loss scalars) and no cudaStreamSynchronize.
// ---------------------------------------------------------------------------
extern "C" __global__ void tape_moa_build_groups_pad_k(const int *idx, const float *w, int *rows,
                                                       float *wts, int *cursor, int N, int E,
                                                       int K)
{
    TAPE_PDL_SYNC();
    const long long nk = (long long)N * K;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nk)
    {
        const int n = (int)(i / K);
        const int e = idx[i];
        if (e >= 0 && e < E)
        {
            const int pos = atomicAdd(cursor + e, 1);
            if (pos < N)
            {
                rows[(long long)e * N + pos] = n;
                wts[(long long)e * N + pos] = w[i];
            }
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_build_groups_pad(const int *idx, const float *w, int *rows,
                                                float *wts, int *cursor, int N, int E, int K,
                                                cudaStream_t s)
{
    cudaMemsetAsync(cursor, 0, (size_t)E * sizeof(int), s);
    const long long nk = (long long)N * K;
    if (nk > 0)
        TAPE_PDL_LAUNCH(tape_moa_build_groups_pad_k, (unsigned)((nk + 127) / 128), 128, 0, s,
                        idx, w, rows, wts, cursor, N, E, K);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_gather_rows_pad_k(const float *x, const int *rows,
                                                      const float *cnt_e, float *out, int N,
                                                      int D)
{
    TAPE_PDL_SYNC();
    const long long total = (long long)N * D;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const int r = (int)(i / D);
        const int d = (int)(i - (long long)r * D);
        if (r < (int)(*cnt_e))
        {
            const int n = rows[r];
            out[i] = x[(long long)n * D + d];
        }
        else
        {
            out[i] = 0.f;
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_gather_rows_pad(const float *x, const int *rows,
                                               const float *cnt_e, float *out, int N, int D,
                                               cudaStream_t s)
{
    const long long total = (long long)N * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_gather_rows_pad_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, x, rows,
                        cnt_e, out, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_gather_rows_scale_pad_k(const float *x, const int *rows,
                                                            const float *wts, const float *cnt_e,
                                                            float *out, int N, int D)
{
    TAPE_PDL_SYNC();
    const long long total = (long long)N * D;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const int r = (int)(i / D);
        const int d = (int)(i - (long long)r * D);
        if (r < (int)(*cnt_e))
            out[i] = wts[r] * x[(long long)rows[r] * D + d];
        else
            out[i] = 0.f;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_gather_rows_scale_pad(const float *x, const int *rows,
                                                     const float *wts, const float *cnt_e,
                                                     float *out, int N, int D, cudaStream_t s)
{
    const long long total = (long long)N * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_gather_rows_scale_pad_k, TAPE_OPS2_BLOCKS(total), 256, 0, s,
                        x, rows, wts, cnt_e, out, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_swiglu_acc_pad_k(const float *gu, const int *rows,
                                                            const float *wts, const float *cnt_e,
                                                            float *h, int N, int H)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= N || i >= (int)(*cnt_e)) return;
    const int n = rows[i];
    const float w = wts[i];
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float gv = gu[(long long)i * 2 * H + hh];
        const float uv = gu[(long long)i * 2 * H + H + hh];
        const float s = 1.f / (1.f + expf(-gv));
        h[(long long)n * H + hh] += w * gv * s * uv;
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_swiglu_acc_pad(const float *gu, const int *rows,
                                                     const float *wts, const float *cnt_e,
                                                     float *h, int N, int H, cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_sparse_swiglu_acc_pad_k, N, 128, 0, s, gu, rows, wts, cnt_e, h,
                        N, H);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_acc_pad_k(const float *src, const int *rows,
                                                     const float *wts, const float *cnt_e,
                                                     float *dst, int N, int D)
{
    TAPE_PDL_SYNC();
    const long long total = (long long)N * D;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const int r = (int)(i / D);
        if (r < (int)(*cnt_e))
        {
            const int d = (int)(i - (long long)r * D);
            dst[(long long)rows[r] * D + d] += wts[r] * src[i];
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_acc_pad(const float *src, const int *rows,
                                              const float *wts, const float *cnt_e, float *dst,
                                              int N, int D, cudaStream_t s)
{
    const long long total = (long long)N * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_sparse_acc_pad_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, src, rows,
                        wts, cnt_e, dst, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_scatter_add_pad_k(const float *src, const int *rows,
                                                      const float *cnt_e, float *dst, int N,
                                                      int D)
{
    TAPE_PDL_SYNC();
    const long long total = (long long)N * D;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
    {
        const int r = (int)(i / D);
        if (r < (int)(*cnt_e))
        {
            const int d = (int)(i - (long long)r * D);
            dst[(long long)rows[r] * D + d] += src[i];
        }
    }
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_scatter_add_pad(const float *src, const int *rows,
                                               const float *cnt_e, float *dst, int N, int D,
                                               cudaStream_t s)
{
    const long long total = (long long)N * D;
    if (total > 0)
        TAPE_PDL_LAUNCH(tape_moa_scatter_add_pad_k, TAPE_OPS2_BLOCKS(total), 256, 0, s, src, rows,
                        cnt_e, dst, N, D);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_sparse_swiglu_bw_pad_k(const float *gu, const float *dh,
                                                           const int *rows, const float *wts,
                                                           const float *cnt_e, float *dgu,
                                                           float *dwr, int stride, int col,
                                                           int N, int H)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= N) return;
    if (i >= (int)(*cnt_e))
    {
        for (int hh = threadIdx.x; hh < 2 * H; hh += blockDim.x)
            dgu[(long long)i * 2 * H + hh] = 0.f;
        return;
    }
    __shared__ float red[128];
    const int n = rows[i];
    const float w = wts[i];
    float dot = 0.f;
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float gv = gu[(long long)i * 2 * H + hh];
        const float uv = gu[(long long)i * 2 * H + H + hh];
        const float s = 1.f / (1.f + expf(-gv));
        const float hn = dh[(long long)n * H + hh];
        dot += hn * (gv * s * uv);
        const float du = w * hn;
        dgu[(long long)i * 2 * H + hh] = du * uv * s * (1.f + gv - gv * s);
        dgu[(long long)i * 2 * H + H + hh] = du * gv * s;
    }
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dwr[(long long)n * stride + col] = red[0];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_sparse_swiglu_bw_pad(const float *gu, const float *dh,
                                                    const int *rows, const float *wts,
                                                    const float *cnt_e, float *dgu, float *dwr,
                                                    int stride, int col, int N, int H,
                                                    cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_sparse_swiglu_bw_pad_k, N, 128, 0, s, gu, dh, rows, wts, cnt_e,
                        dgu, dwr, stride, col, N, H);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_moa_scatter_add_dot_pad_k(const float *src, const int *rows,
                                                          const float *hrows, const float *wts,
                                                          const float *cnt_e, float *dst,
                                                          float *dwr, int stride, int col, int N,
                                                          int H)
{
    TAPE_PDL_SYNC();
    const int i = blockIdx.x;
    if (i >= N || i >= (int)(*cnt_e)) return;
    __shared__ float red[128];
    const int n = rows[i];
    const float *sr = src + (long long)i * H;
    const float *hr = hrows + (long long)i * H;
    float acc = 0.f;
    for (int hh = threadIdx.x; hh < H; hh += blockDim.x)
    {
        const float v = sr[hh];
        acc += hr[hh] * v;
        dst[(long long)n * H + hh] += v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) dwr[(long long)n * stride + col] = red[0] / wts[i];
    TAPE_PDL_TRIGGER();
}
extern "C" int tape_launch_moa_scatter_add_dot_pad(const float *src, const int *rows,
                                                   const float *hrows, const float *wts,
                                                   const float *cnt_e, float *dst, float *dwr,
                                                   int stride, int col, int N, int H,
                                                   cudaStream_t s)
{
    if (N > 0)
        TAPE_PDL_LAUNCH(tape_moa_scatter_add_dot_pad_k, N, 128, 0, s, src, rows, hrows, wts,
                        cnt_e, dst, dwr, stride, col, N, H);
    TAPE_OPS2_END();
}

extern "C" __global__ void tape_fcda_chunk_fw_k(const float *q, const float *k, const float *v,
                                          const float *b, const float *w, const float *alpha,
                                          const float *s, const float *gamma, float *o,
                                          float *states, float *Sfin, const float *Sinit, float *s_work, int R, int L,
                                          int Dk, int Dv, int G, float *uo)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    float *k_s = sm;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z = er + Dv;
    const int DD = Dk * Dv;
    float *S = s_work + (long long)r * DD;
    for (int i = threadIdx.x; i < DD; i += blockDim.x)
        S[i] = Sinit ? Sinit[(long long)r * DD + i] : 0.f;
    __syncthreads();
    for (int t = 0; t < L; ++t)
    {
        const long long rt = (long long)r * L + t;
        for (int i = threadIdx.x; i < DD; i += blockDim.x) states[rt * DD + i] = S[i];
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * S[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float uc = w[rt * Dv + e] + gam * sv * (v[rt * Dv + e] - pred[e]);
            if (uo) uo[rt * Dv + e] = uc;
            z[e] = uc - er[e];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            S[i] = al_s[d] * S[i] + k_s[d] * z[e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += q_s[d] * S[d * Dv + e];
            o[rt * Dv + e] = acc;
        }
        __syncthreads();
    }
    if (Sfin)
        for (int i = threadIdx.x; i < DD; i += blockDim.x) Sfin[(long long)r * DD + i] = S[i];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_chunk_fw_smem_k(const float *q, const float *k, const float *v,
                                              const float *b, const float *w, const float *alpha,
                                              const float *s, const float *gamma, float *o,
                                              float *states, float *Sfin, const float *Sinit, int R, int L, int Dk,
                                              int Dv, int G, float *uo)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    const int DD = Dk * Dv;
    float *S = sm;                       // on-chip state matrix (SM shared cache)
    float *k_s = S + DD;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z = er + Dv;
    for (int i = threadIdx.x; i < DD; i += blockDim.x)
        S[i] = Sinit ? Sinit[(long long)r * DD + i] : 0.f;
    __syncthreads();
    for (int t = 0; t < L; ++t)
    {
        const long long rt = (long long)r * L + t;
        // snapshot S_{t-1} for the backward pass only; the state itself stays in SMEM
        for (int i = threadIdx.x; i < DD; i += blockDim.x) states[rt * DD + i] = S[i];
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * S[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float uc = w[rt * Dv + e] + gam * sv * (v[rt * Dv + e] - pred[e]);
            if (uo) uo[rt * Dv + e] = uc;
            z[e] = uc - er[e];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            S[i] = al_s[d] * S[i] + k_s[d] * z[e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += q_s[d] * S[d * Dv + e];
            o[rt * Dv + e] = acc;
        }
        __syncthreads();
    }
    if (Sfin)
        for (int i = threadIdx.x; i < DD; i += blockDim.x) Sfin[(long long)r * DD + i] = S[i];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_chunk_bw_k(const float *q, const float *k, const float *v,
                                          const float *b, const float *w, const float *alpha,
                                          const float *s, const float *gamma, const float *dop,
                                          const float *states, float *dq, float *dk, float *dv,
                                          float *db, float *dw, float *dal, float *ds, float *dga,
                                          float *dSinit, float *adj, int R, int L, int Dk, int Dv, int G)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    float *k_s = sm;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z_s = er + Dv;
    float *dop_s = z_s + Dv;
    float *dz_s = dop_s + Dv;
    float *djs_s = dz_s + Dv;
    float *v_s = djs_s + Dv;
    float *w_s = v_s + Dv;
    float *red = w_s + Dv;
    const int DD = Dk * Dv;
    float *Adj = adj + (long long)r * DD;

    for (int t = L - 1; t >= 0; --t)
    {
        const long long rt = (long long)r * L + t;
        const float *stp = states + rt * DD;
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            dop_s[e] = dop[rt * Dv + e];
            v_s[e] = v[rt * Dv + e];
            w_s[e] = w[rt * Dv + e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * stp[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            z_s[e] = w_s[e] + gam * sv * (v_s[e] - pred[e]) - er[e];
        }
        __syncthreads();
        // dq: o = q^T S_t, S_t = P + k z
        if (dq)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                {
                    const float P = al_s[d] * stp[d * Dv + e];
                    acc += (P + k_s[d] * z_s[e]) * dop_s[e];
                }
                dq[rt * Dk + d] += acc;
            }
        }
        // Adj += q * dop
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += q_s[d] * dop_s[e];
        }
        __syncthreads();
        // dz = k^T Adj
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += k_s[d] * Adj[d * Dv + e];
            dz_s[e] = acc;
        }
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * z_s[e];
                dk[rt * Dk + d] += acc;
            }
        }
        if (db)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-dz_s[e]);
                db[rt * Dk + d] += acc;
            }
        }
        __syncthreads();
        // dP += b * (-dz)
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += b_s[d] * (-dz_s[e]);
        }
        // dw / djs / dv / dga / ds
        float local_dga = 0.f;
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const float du = dz_s[e];
            if (dw) dw[rt * Dv + e] += du;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float djs = gam * sv * du;
            djs_s[e] = djs;
            if (dv) dv[rt * Dv + e] += djs;
            const float vp = v_s[e] - pred[e];
            if (ds) atomicAdd(ds + rt * G + g, gam * vp * du);
            local_dga += sv * vp * du;
        }
        red[threadIdx.x] = local_dga;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1)
        {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (dga && threadIdx.x == 0) dga[rt] += red[0];
        __syncthreads();
        // pred = k^T P backprop with -djs
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-djs_s[e]);
                dk[rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += k_s[d] * (-djs_s[e]);
        }
        __syncthreads();
        // P = alpha * S_{t-1}: dal and Adj = alpha * dP
        for (int d = threadIdx.x; d < Dk; d += blockDim.x)
        {
            if (dal)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * stp[d * Dv + e];
                dal[rt * Dk + d] += acc;
            }
            for (int e = 0; e < Dv; ++e) Adj[d * Dv + e] = al_s[d] * Adj[d * Dv + e];
        }
        __syncthreads();
    }
    if (dSinit)
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
            dSinit[(long long)r * DD + i] += Adj[i];
    TAPE_PDL_TRIGGER();
}

extern "C" __global__ void tape_fcda_chunk_bw_smem_k(const float *q, const float *k, const float *v,
                                               const float *b, const float *w, const float *alpha,
                                               const float *s, const float *gamma,
                                               const float *dop, const float *states, float *dq,
                                               float *dk, float *dv, float *db, float *dw,
                                               float *dal, float *ds, float *dga, float *dSinit, int R, int L,
                                               int Dk, int Dv, int G)
{
    TAPE_PDL_SYNC();
    const int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float sm[];
    const int DD = Dk * Dv;
    float *Adj = sm;                     // on-chip adjoint state (SM shared cache)
    float *k_s = Adj + DD;
    float *al_s = k_s + Dk;
    float *q_s = al_s + Dk;
    float *b_s = q_s + Dk;
    float *pred = b_s + Dk;
    float *er = pred + Dv;
    float *z_s = er + Dv;
    float *dop_s = z_s + Dv;
    float *dz_s = dop_s + Dv;
    float *djs_s = dz_s + Dv;
    float *v_s = djs_s + Dv;
    float *w_s = v_s + Dv;
    float *red = w_s + Dv;
    for (int i = threadIdx.x; i < DD; i += blockDim.x) Adj[i] = 0.f;
    __syncthreads();

    for (int t = L - 1; t >= 0; --t)
    {
        const long long rt = (long long)r * L + t;
        const float *stp = states + rt * DD;
        if (threadIdx.x < Dk)
        {
            const int d = threadIdx.x;
            k_s[d] = k[rt * Dk + d];
            al_s[d] = alpha[rt * Dk + d];
            q_s[d] = q[rt * Dk + d];
            b_s[d] = b[rt * Dk + d];
        }
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            dop_s[e] = dop[rt * Dv + e];
            v_s[e] = v[rt * Dv + e];
            w_s[e] = w[rt * Dv + e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float pr = 0.f, er_v = 0.f;
            for (int d = 0; d < Dk; ++d)
            {
                const float P = al_s[d] * stp[d * Dv + e];
                pr += k_s[d] * P;
                er_v += b_s[d] * P;
            }
            pred[e] = pr;
            er[e] = er_v;
        }
        __syncthreads();
        const float gam = gamma[rt];
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            z_s[e] = w_s[e] + gam * sv * (v_s[e] - pred[e]) - er[e];
        }
        __syncthreads();
        if (dq)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                {
                    const float P = al_s[d] * stp[d * Dv + e];
                    acc += (P + k_s[d] * z_s[e]) * dop_s[e];
                }
                dq[rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += q_s[d] * dop_s[e];
        }
        __syncthreads();
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            float acc = 0.f;
            for (int d = 0; d < Dk; ++d) acc += k_s[d] * Adj[d * Dv + e];
            dz_s[e] = acc;
        }
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * z_s[e];
                dk[rt * Dk + d] += acc;
            }
        }
        if (db)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-dz_s[e]);
                db[rt * Dk + d] += acc;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += b_s[d] * (-dz_s[e]);
        }
        float local_dga = 0.f;
        for (int e = threadIdx.x; e < Dv; e += blockDim.x)
        {
            const float du = dz_s[e];
            if (dw) dw[rt * Dv + e] += du;
            const int g = fcda_group_of(e, Dv, G);
            const float sv = s[rt * G + g];
            const float djs = gam * sv * du;
            djs_s[e] = djs;
            if (dv) dv[rt * Dv + e] += djs;
            const float vp = v_s[e] - pred[e];
            if (ds) atomicAdd(ds + rt * G + g, gam * vp * du);
            local_dga += sv * vp * du;
        }
        red[threadIdx.x] = local_dga;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1)
        {
            if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
            __syncthreads();
        }
        if (dga && threadIdx.x == 0) dga[rt] += red[0];
        __syncthreads();
        if (dk)
        {
            for (int d = threadIdx.x; d < Dk; d += blockDim.x)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e)
                    acc += (al_s[d] * stp[d * Dv + e]) * (-djs_s[e]);
                dk[rt * Dk + d] += acc;
            }
        }
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
        {
            const int d = i / Dv;
            const int e = i - d * Dv;
            Adj[i] += k_s[d] * (-djs_s[e]);
        }
        __syncthreads();
        for (int d = threadIdx.x; d < Dk; d += blockDim.x)
        {
            if (dal)
            {
                float acc = 0.f;
                for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * stp[d * Dv + e];
                dal[rt * Dk + d] += acc;
            }
            for (int e = 0; e < Dv; ++e) Adj[d * Dv + e] = al_s[d] * Adj[d * Dv + e];
        }
        __syncthreads();
    }
    if (dSinit)
        for (int i = threadIdx.x; i < DD; i += blockDim.x)
            dSinit[(long long)r * DD + i] += Adj[i];
    TAPE_PDL_TRIGGER();
}


extern "C" int tape_launch_fcda_chunk_fw(const float *q, const float *k, const float *v,
                                         const float *b, const float *w, const float *alpha,
                                         const float *s, const float *gamma, const float *Sinit,
                                         float *o, float *states, float *Sout, float *s_work,
                                         int R, int L, int Dk, int Dv, int G, float *uo,
                                         cudaStream_t st)
{
    if (R > 0)
    {
        const size_t dd = (size_t)Dk * (size_t)Dv;
        const size_t smem_bytes = (dd + (size_t)4 * Dk + (size_t)3 * Dv) * sizeof(float);
        if (smem_bytes <= 44 * 1024)
        {
            TAPE_PDL_LAUNCH(tape_fcda_chunk_fw_smem_k, R, 256, smem_bytes, st, q, k, v, b, w,
                            alpha, s, gamma, o, states, Sout, Sinit, R, L, Dk, Dv, G, uo);
        }
        else
        {
            const size_t sh = (size_t)(4 * Dk + 3 * Dv) * sizeof(float);
            TAPE_PDL_LAUNCH(tape_fcda_chunk_fw_k, R, 256, sh, st, q, k, v, b, w, alpha, s, gamma,
                            o, states, Sout, Sinit, s_work, R, L, Dk, Dv, G, uo);
        }
    }
    TAPE_OPS2_END();
}

extern "C" int tape_launch_fcda_chunk_bw(const float *q, const float *k, const float *v,
                                         const float *b, const float *w, const float *alpha,
                                         const float *s, const float *gamma, const float *dop,
                                         const float *states, float *dq, float *dk, float *dv,
                                         float *db, float *dw, float *dal, float *ds, float *dga,
                                         float *dSinit, float *adj, int R, int L, int Dk, int Dv,
                                         int G, cudaStream_t st)
{
    if (R > 0)
    {
        const size_t dd = (size_t)Dk * (size_t)Dv;
        const size_t smem_bytes = (dd + (size_t)4 * Dk + (size_t)8 * Dv + 256) * sizeof(float);
        if (smem_bytes <= 44 * 1024)
        {
            TAPE_PDL_LAUNCH(tape_fcda_chunk_bw_smem_k, R, 256, smem_bytes, st, q, k, v, b, w,
                            alpha, s, gamma, dop, states, dq, dk, dv, db, dw, dal, ds, dga,
                            dSinit, R, L, Dk, Dv, G);
        }
        else
        {
            cudaMemsetAsync(adj, 0, (size_t)R * Dk * Dv * sizeof(float), st);
            const size_t sh = (size_t)(4 * Dk + 9 * Dv + 256) * sizeof(float);
            TAPE_PDL_LAUNCH(tape_fcda_chunk_bw_k, R, 256, sh, st, q, k, v, b, w, alpha, s, gamma,
                            dop, states, dq, dk, dv, db, dw, dal, ds, dga, dSinit, adj, R, L, Dk,
                            Dv, G);
        }
    }
    TAPE_OPS2_END();
}
