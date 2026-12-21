#ifndef __TAPE_OPS_HIPPO_REPLAY_H__
#define __TAPE_OPS_HIPPO_REPLAY_H__
// HippoReplay memory operator (MetaModel).
//
// FCDA writes rank-1 factors into its recurrent state every token
//
//   S_t = (I - kappa_t b_t^T) diag(alpha_t) S_{t-1} + kappa_t u_t^T
//   W_t = kappa_t u_t^T        (write state matrix)
//   F_t = kappa_t b_t^T        (forget / erase state matrix)
//
// HippoReplay stores those *factors* (2d floats instead of a d x d matrix) in a
// fixed-budget content-addressed hash table shared by every layer:
//
//   H = { Z_{b,i}, K_{b,i}, U_{b,i}, B_{b,i}, A_{b,i}, rho_{b,i} }
//       b = 1..M buckets, i = 1..r slots,  |H| <= M*r <= C_H
//
//   Z    context key      (the FCDA query direction at write time)
//   K    kappa            (left factor of W_t and F_t)
//   U    u                (write value factor)
//   B    b                (erase / forget direction)
//   A    alpha            (per-channel decay at write time)
//   rho  importance       in [0,1], decays with the natural forgetting
//
// The read rebuilds the compensation matrix of math.tex §2.2
//
//   M_t = sum_s w_s (gamma^w_s kappa_s u_s^T + gamma^f_s kappa_s b_s^T)
//
// in its vector form, i.e. the projection that the FCDA output needs:
//
//   M_t^T q_t = sum_s w_s (kappa_s^T q_t) (gamma^w_s u_s + gamma^f_s b_s)
//
// so the d x d matrix is never materialised.  Per row (one token, one head):
//
//   a_s   = cos(q_t, Z_s)                 retrieval similarity (context match)
//   d_s   = cos(q_t, K_s)                 association factor kappa_s^T q_t
//   p_s   = softmax_s(a_s / tau)          over the P probed buckets
//   omega = sigmoid(k0 + k1 max_s d_s + k2 log(1 + hit_b))    bucket gate
//   w_s   = p_s * omega_{b(s)} * rho_s * mean|A_s|
//   mu_t  = sum_s w_s d_s U_s             write-factor term   -> gamma^w
//   mb_t  = sum_s w_s d_s B_s             forget-factor term  -> gamma^f
//
// `mean|A_s|` is the stored decay as a survival factor (how much of that
// historical write has already been attenuated).  The caller mixes the two
// terms with learned per-layer coefficients and fuses them into the FCDA read:
//
//   o_t = S_t^T q_t + gate_t * (gamma^w mu_t + gamma^f mb_t)
//
// Backward: the retrieval softmax and both dot products are differentiated
// exactly w.r.t. the query; the bucket gate omega, the survival rho/alpha and
// the whole table are stop-gradient (math §6-7), so only gin[0] (dq) is filled.
#include "ops.hpp"

namespace Tape
{
    namespace hippo_replay
    {
        struct cfg
        {
            int M = 1;   // buckets
            int r = 1;   // slots per bucket
            int P = 1;   // probed buckets (TopK)
            int dq = 1;  // per-head factor length (= FCDA head_dim)
            float tau = 0.1f;
            float k0 = 0.f, k1 = 1.f, k2 = 0.5f;
        };

        inline float sigmoid_f(float x) { return 1.f / (1.f + std::exp(-x)); }
        inline float log1pf_f(float x) { return std::log(1.f + x); }

        // cos(x, y) with the eps convention shared by the CUDA kernels.
        template <typename T>
        inline float cos_f(const float *x, const T *y, int d)
        {
            float dot = 0.f, ny = 0.f;
            for (int i = 0; i < d; ++i)
            {
                const float v = num(y[i]);
                dot += x[i] * v;
                ny += v * v;
            }
            return dot / (std::sqrt(ny) + 1e-8f);
        }

        // Top-P bucket ids by descending cosine with the unit query; returns P.
        inline int top_buckets(const float *qn, const float *C, int M, int dq, int P, int *out)
        {
            P = std::min(P, M);
            for (int k = 0; k < P; ++k)
            {
                int best = -1;
                float bv = -1e30f;
                for (int j = 0; j < M; ++j)
                {
                    bool used = false;
                    for (int t = 0; t < k; ++t)
                        if (out[t] == j) { used = true; break; }
                    if (used) continue;
                    const float s = cos_f(qn, C + (size_t)j * (size_t)dq, dq);
                    if (s > bv) { bv = s; best = j; }
                }
                out[k] = best;
            }
            return P;
        }

        // Cache for the read op: per-row selected slots + the stop-gradient
        // weights, plus the two cosines the backward needs.
        struct read_state
        {
            cfg cf;
            int N = 0, S = 0;
            std::vector<int> slot;    // [N*S] flat slot id or -1
            std::vector<float> p;     // [N*S] retrieval softmax probability
            std::vector<float> w;     // [N*S] p * omega * rho * survival
            std::vector<float> asoc;  // [N*S] d_s = cos(q, K_s)
            std::vector<float> retr;  // [N*S] a_s = cos(q, Z_s)
            std::vector<float> qn;    // [N*dq] unit query
            std::vector<float> qnorm; // [N] ||q||
        };

        template <typename T>
        void read_fw_impl(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<read_state>>(*c.cache);
            const cfg &cf = st->cf;
            const int d = cf.dq, M = cf.M, r = cf.r, P = std::min(cf.P, cf.M);
            const int N = (int)(c.in[0]->size() / (size_t)d);
            const int S = std::max(1, P * r);
            const T *tq = c.in[0]->raw_data();
            const T *tZ = c.in[1]->raw_data();
            const T *tK = c.in[2]->raw_data();
            const T *tU = c.in[3]->raw_data();
            const T *tB = c.in[4]->raw_data();
            const T *tA = c.in[5]->raw_data();
            const T *tC = c.in[6]->raw_data();
            const T *tRho = c.in[7]->raw_data();
            const T *tHit = c.in[8]->raw_data();
            auto &omu = *c.out[0];
            out_like(omu, {(size_t)N, (size_t)d});
            auto &omb = *c.out[1];
            out_like(omb, {(size_t)N, (size_t)d});
            T *pmu = omu.raw_data();
            T *pmb = omb.raw_data();

            st->N = N;
            st->S = S;
            st->slot.assign((size_t)N * (size_t)S, -1);
            st->p.assign((size_t)N * (size_t)S, 0.f);
            st->w.assign((size_t)N * (size_t)S, 0.f);
            st->asoc.assign((size_t)N * (size_t)S, 0.f);
            st->retr.assign((size_t)N * (size_t)S, 0.f);
            st->qn.assign((size_t)N * (size_t)d, 0.f);
            st->qnorm.assign((size_t)N, 1.f);

            // Centroids are read through the T input; copy once to float.
            std::vector<float> Cf((size_t)M * (size_t)d);
            for (int j = 0; j < M; ++j)
                for (int e = 0; e < d; ++e)
                    Cf[(size_t)j * (size_t)d + (size_t)e] =
                        num(tC[(size_t)j * (size_t)d + (size_t)e]);
            // Survival factor of every slot: mean |alpha| of the stored entry.
            std::vector<float> surv((size_t)M * (size_t)r, 0.f);
            for (int s = 0; s < M * r; ++s)
            {
                const T *ap = tA + (size_t)s * (size_t)d;
                float acc = 0.f;
                for (int e = 0; e < d; ++e) acc += std::fabs(num(ap[e]));
                surv[(size_t)s] = acc / (float)d;
            }

            const float inv_tau = 1.f / std::max(cf.tau, 1e-6f);
            const int Pc = std::min(P, 64);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long n = 0; n < N; ++n)
            {
                const T *qp = tq + (size_t)n * (size_t)d;
                float *qnp = &st->qn[(size_t)n * (size_t)d];
                float q2 = 0.f;
                for (int e = 0; e < d; ++e)
                {
                    const float v = num(qp[e]);
                    qnp[e] = v;
                    q2 += v * v;
                }
                const float qnrm = std::sqrt(q2) + 1e-8f;
                st->qnorm[(size_t)n] = qnrm;
                for (int e = 0; e < d; ++e) qnp[e] /= qnrm;

                int *sel = &st->slot[(size_t)n * S];
                float *pp = &st->p[(size_t)n * S];
                float *ww = &st->w[(size_t)n * S];
                float *dd = &st->asoc[(size_t)n * S];
                float *rr = &st->retr[(size_t)n * S];
                T *outu = pmu + (size_t)n * (size_t)d;
                T *outb = pmb + (size_t)n * (size_t)d;
                for (int e = 0; e < d; ++e)
                {
                    outu[e] = from_num<T>(0.f);
                    outb[e] = from_num<T>(0.f);
                }
                for (int s = 0; s < S; ++s)
                {
                    sel[s] = -1;
                    pp[s] = 0.f;
                    ww[s] = 0.f;
                }
                int top[64];
                top_buckets(qnp, Cf.data(), M, d, Pc, top);

                // Pass 1: retrieval similarity a_s / association factor d_s.
                float smax = -1e30f;
                int valid = 0;
                for (int k = 0; k < Pc; ++k)
                {
                    const int b = top[k];
                    if (b < 0) continue;
                    for (int i = 0; i < r; ++i)
                    {
                        const int s = k * r + i;
                        const int slot = b * r + i;
                        if (num(tRho[(size_t)slot]) <= 0.f) continue;
                        const float a = cos_f(qnp, tZ + (size_t)slot * (size_t)d, d);
                        const float as = cos_f(qnp, tK + (size_t)slot * (size_t)d, d);
                        rr[s] = a;
                        dd[s] = as;
                        sel[s] = slot;
                        const float sc = a * inv_tau;
                        if (sc > smax) smax = sc;
                        ++valid;
                    }
                }
                if (!valid) continue;

                // Pass 2: bucket gate omega_b + retrieval softmax mass.
                float bucket_om[64];
                float denom = 0.f;
                for (int k = 0; k < Pc; ++k)
                {
                    const int b = top[k];
                    float hitmax = 0.f;
                    bool any = false;
                    for (int i = 0; i < r; ++i)
                    {
                        const int s = k * r + i;
                        if (sel[s] < 0) continue;
                        if (!any || dd[s] > hitmax) hitmax = dd[s];
                        any = true;
                    }
                    bucket_om[k] = sigmoid_f(cf.k0 + cf.k1 * (any ? hitmax : 0.f) +
                                             cf.k2 * log1pf_f(num(tHit[(size_t)b])));
                    for (int i = 0; i < r; ++i)
                    {
                        const int s = k * r + i;
                        if (sel[s] < 0) continue;
                        const float e = std::exp(rr[s] * inv_tau - smax);
                        ww[s] = e; // unnormalised mass, normalised below
                        denom += e;
                    }
                }
                if (denom <= 0.f) continue;
                const float inv = 1.f / denom;

                // Pass 3: weights + the two compensation aggregates.
                for (int k = 0; k < Pc; ++k)
                {
                    const float omk = bucket_om[k];
                    for (int i = 0; i < r; ++i)
                    {
                        const int s = k * r + i;
                        if (sel[s] < 0) continue;
                        const int slot = sel[s];
                        const float ps = ww[s] * inv;
                        pp[s] = ps;
                        const float ws =
                            ps * omk * num(tRho[(size_t)slot]) * surv[(size_t)slot];
                        ww[s] = ws;
                        const float c = ws * dd[s];
                        const T *up = tU + (size_t)slot * (size_t)d;
                        const T *bp = tB + (size_t)slot * (size_t)d;
                        for (int e = 0; e < d; ++e)
                        {
                            outu[e] = from_num<T>(num(outu[e]) + c * num(up[e]));
                            outb[e] = from_num<T>(num(outb[e]) + c * num(bp[e]));
                        }
                    }
                }
            }
        }

        template <typename T>
        void read_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto st = std::any_cast<std::shared_ptr<read_state>>(*c.cache);
            const cfg &cf = st->cf;
            const int d = cf.dq, N = st->N, S = st->S;
            const T *tZ = c.in[1]->raw_data();
            const T *tK = c.in[2]->raw_data();
            const T *tU = c.in[3]->raw_data();
            const T *tB = c.in[4]->raw_data();
            const T *gmu = (c.gout.size() > 0 && c.gout[0]) ? c.gout[0]->raw_data() : nullptr;
            const T *gmb = (c.gout.size() > 1 && c.gout[1]) ? c.gout[1]->raw_data() : nullptr;
            if (!gmu && !gmb) return;
            T *dqo = c.gin[0]->raw_data();
            const float inv_tau = 1.f / std::max(cf.tau, 1e-6f);
#pragma omp parallel if (omp_ok())
            {
                std::vector<float> ns((size_t)S), g((size_t)d), aa((size_t)S);
#pragma omp for schedule(static)
                for (long long n = 0; n < N; ++n)
                {
                    const int *sel = &st->slot[(size_t)n * S];
                    const float *pp = &st->p[(size_t)n * S];
                    const float *ww = &st->w[(size_t)n * S];
                    const float *dd = &st->asoc[(size_t)n * S];
                    const float *rr = &st->retr[(size_t)n * S];
                    const float *qnp = &st->qn[(size_t)n * (size_t)d];
                    const T *gup = gmu ? gmu + (size_t)n * (size_t)d : nullptr;
                    const T *gbp = gmb ? gmb + (size_t)n * (size_t)d : nullptr;
                    // N_s = w_s d_s A_s with A_s = <gmu, U_s> + <gmb, B_s>
                    float sumN = 0.f;
                    bool any = false;
                    for (int s = 0; s < S; ++s)
                    {
                        aa[s] = 0.f;
                        if (sel[s] < 0) continue;
                        const int slot = sel[s];
                        const T *up = tU + (size_t)slot * (size_t)d;
                        const T *bp = tB + (size_t)slot * (size_t)d;
                        float A = 0.f;
                        if (gup)
                            for (int e = 0; e < d; ++e) A += num(gup[e]) * num(up[e]);
                        if (gbp)
                            for (int e = 0; e < d; ++e) A += num(gbp[e]) * num(bp[e]);
                        ns[s] = ww[s] * dd[s] * A;
                        aa[s] = A;
                        sumN += ns[s];
                        any = true;
                    }
                    if (!any) continue;
                    for (int e = 0; e < d; ++e) g[(size_t)e] = 0.f;
                    for (int s = 0; s < S; ++s)
                    {
                        if (sel[s] < 0) continue;
                        const int slot = sel[s];
                        const float dl_dd = ww[s] * aa[s];
                        const float dl_da = inv_tau * (ns[s] - pp[s] * sumN);
                        if (dl_dd == 0.f && dl_da == 0.f) continue;
                        const T *kp = tK + (size_t)slot * (size_t)d;
                        const T *zp = tZ + (size_t)slot * (size_t)d;
                        float kn = 0.f, zn = 0.f;
                        for (int e = 0; e < d; ++e)
                        {
                            const float kv = num(kp[e]), zv = num(zp[e]);
                            kn += kv * kv;
                            zn += zv * zv;
                        }
                        const float ikn = 1.f / (std::sqrt(kn) + 1e-8f);
                        const float izn = 1.f / (std::sqrt(zn) + 1e-8f);
                        for (int e = 0; e < d; ++e)
                        {
                            const float kh = num(kp[e]) * ikn;
                            const float zh = num(zp[e]) * izn;
                            g[(size_t)e] += dl_dd * (kh - dd[s] * qnp[e]) +
                                            dl_da * (zh - rr[s] * qnp[e]);
                        }
                    }
                    T *dn = dqo + (size_t)n * (size_t)d;
                    const float inv_n = 1.f / st->qnorm[(size_t)n];
                    for (int e = 0; e < d; ++e)
                        dn[e] = from_num<T>(num(dn[e]) + g[(size_t)e] * inv_n);
                }
            }
        }

        // ---------------- factory ----------------
        // inputs: q, Z, K, U, B, A, C, rho, hit  ->  outputs: mu, mb
        template <typename T>
        op<T> make_read(std::string n, std::string q, std::string Z, std::string K,
                        std::string U, std::string B, std::string A, std::string C,
                        std::string rho, std::string hit, std::string mu, std::string mb,
                        const cfg &cf)
        {
            auto st = std::make_shared<read_state>();
            st->cf = cf;
            auto o = make_op<T>(std::move(n),
                                {std::move(q), std::move(Z), std::move(K), std::move(U),
                                 std::move(B), std::move(A), std::move(C), std::move(rho),
                                 std::move(hit)},
                                {std::move(mu), std::move(mb)}, &read_fw_impl<T>, &read_bw<T>,
                                dtype_t::Float32);
            o.cache = st;
            o.kind = "hippo_replay_read";
            return o;
        }
    } // namespace hippo_replay
} // namespace Tape
#endif // __TAPE_OPS_HIPPO_REPLAY_H__
