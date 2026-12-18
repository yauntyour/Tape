#ifndef __TAPE_OPS_HIPPO_REPLAY_H__
#define __TAPE_OPS_HIPPO_REPLAY_H__
// HippoReplay memory operators (MetaModel).
//
// These implement the fixed-budget hippocampal hash table of math.tex §3-5:
//
//   H_t = { K_{b,i} in R^{d_q}, V_{b,i} in R^{d_m}, rho_{b,i} in [0,1] }
//         b = 1..M (buckets), i = 1..r (slots per bucket)
//   h(z) = argmin_j || z - c_j ||^2              (bucket = centroid argmax)
//   P(z) = TopK_j < z, c_j >                     (probed buckets)
//   m_t^H = sum_{b in P(q)} sum_i softmax_i(q K_{b,i}^T / sqrt(d_q)) V_{b,i} * omega_b
//   omega_b = sigmoid(k0 + k1 * max_i cos(q, K_{b,i}) + k2 * log(1 + hitCount_b))
//   ell^retr = -log softmax_{(b,i)}( cos(q, V_{b,i}) / tau )[b*, i*]
//   ell^vq   = || vtilde_t - sg(V_{b*,i*}) ||^2 / d_m
//
// The hash lookup, write and replacement are host-side / stop-gradient (math
// §6-7); only the read is differentiated through q, the retrieval loss through
// q, and the HippoReplay commitment loss through vtilde.  The kernels are plain
// CPU kernels; on CUDA the engine runs them through its CPU-fallback path, so
// no CUDA kernel changes are needed.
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
            int dq = 1;  // query / key dim
            int dm = 1;  // value / memory dim
            float tau = 0.1f;
            float coef = 1.f;
            float k0 = 0.f, k1 = 1.f, k2 = 0.5f;
        };

        inline float sigmoid_f(float x) { return 1.f / (1.f + std::exp(-x)); }
        inline float log1pf_f(float x) { return std::log(1.f + x); }

        // Normalise C_j on the fly (centroids are kept unit-norm host-side, the
        // division makes the kernel robust to a stale/zero row).
        inline float centroid_dot(const float *qn, const float *C, int M, int dq, int j)
        {
            const float *c = C + (size_t)j * (size_t)dq;
            float d = 0.f, n2 = 0.f;
            for (int i = 0; i < dq; ++i)
            {
                d += qn[i] * c[i];
                n2 += c[i] * c[i];
            }
            return d / (std::sqrt(n2) + 1e-8f);
        }

        // Top-P bucket ids (descending centroid score); returns count.
        inline int top_buckets(const float *qn, const float *C, int M, int dq, int P,
                               int *out)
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
                        if (out[t] == j)
                        {
                            used = true;
                            break;
                        }
                    if (used) continue;
                    const float s = centroid_dot(qn, C, M, dq, j);
                    if (s > bv)
                    {
                        bv = s;
                        best = j;
                    }
                }
                out[k] = best;
            }
            return P;
        }

        // Cache for the read op: per-token selected slot / softmax / omega.
        struct read_state
        {
            cfg cf;
            int N = 0, S = 0;
            std::vector<int> sel;   // [N*S] flat slot id or -1
            std::vector<float> p;   // [N*S] softmax weight
            std::vector<float> om;  // [N*S] bucket gate omega
        };

        // Host-side helper shared by the read forward/backward: fill the
        // per-token state for one token.  Used by read_fw_impl below.
        template <typename T>
        void read_one_token(const cfg &cf, const T *tp_q, const T *tp_K, const T *tp_V,
                            const T *tp_C, const T *tp_rho, const T *tp_hit,
                            const std::vector<float> &Cf, long long n,
                            int *sel, float *p, float *om, float *out, float *scratch)
        {
            const int dq = cf.dq, dm = cf.dm, r = cf.r, P = std::min(cf.P, cf.M);
            const int S = P * r;
            const float inv_sqrt_dq = 1.f / std::sqrt((float)dq);
            float *qf = scratch;                 // dq
            float *qn = qf + dq;                 // dq
            float *scores = qn + dq;             // S
            const T *qp = tp_q + (size_t)n * (size_t)dq;
            float q2 = 0.f;
            for (int d = 0; d < dq; ++d)
            {
                qf[d] = num(qp[d]);
                q2 += qf[d] * qf[d];
            }
            const float qnorm = std::sqrt(q2) + 1e-8f;
            for (int d = 0; d < dq; ++d) qn[d] = qf[d] / qnorm;
            for (int e = 0; e < dm; ++e) out[e] = 0.f;
            for (int s = 0; s < S; ++s)
            {
                sel[s] = -1;
                p[s] = 0.f;
                om[s] = 0.f;
            }
            int top[64];
            if (P > 64) return; // bounded by config validation
            top_buckets(qn, Cf.data(), cf.M, dq, P, top);
            // scores over selected slots; valid iff rho > 0
            float smax = -1e30f;
            int valid = 0;
            int idx = 0;
            for (int t = 0; t < P; ++t)
            {
                const int b = top[t];
                if (b < 0) continue;
                for (int i = 0; i < r; ++i, ++idx)
                {
                    const int slot = b * r + i;
                    if (num(tp_rho[slot]) <= 0.f) continue;
                    const T *kp = tp_K + (size_t)slot * (size_t)dq;
                    float dot = 0.f;
                    for (int d = 0; d < dq; ++d) dot += qf[d] * num(kp[d]);
                    const float sc = dot * inv_sqrt_dq;
                    scores[idx] = sc;
                    if (sc > smax) smax = sc;
                    sel[idx] = slot;
                    ++valid;
                    (void)S;
                }
            }
            if (!valid) return;
            float psum = 0.f;
            idx = 0;
            for (int t = 0; t < P; ++t)
            {
                const int b = top[t];
                // omega_b: max cosine over valid slots in this bucket
                float hitmax = 0.f;
                bool any = false;
                for (int i = 0; i < r; ++i)
                {
                    const int slot = b * r + i;
                    if (num(tp_rho[slot]) <= 0.f) continue;
                    const T *kp = tp_K + (size_t)slot * (size_t)dq;
                    float d = 0.f, k2 = 0.f;
                    for (int q = 0; q < dq; ++q)
                    {
                        const float kv = num(kp[q]);
                        d += qn[q] * kv;
                        k2 += kv * kv;
                    }
                    const float cs = d / (std::sqrt(k2) + 1e-8f);
                    if (!any || cs > hitmax) hitmax = cs;
                    any = true;
                }
                const float omega = sigmoid_f(cf.k0 + cf.k1 * hitmax +
                                              cf.k2 * log1pf_f(num(tp_hit[b])));
                for (int i = 0; i < r; ++i, ++idx)
                {
                    if (sel[idx] < 0) continue;
                    const float e = std::exp(scores[idx] - smax);
                    p[idx] = e;
                    om[idx] = omega;
                    psum += e;
                    (void)any;
                }
            }
            if (psum <= 0.f) return;
            const float inv = 1.f / psum;
            for (int s = 0; s < S; ++s)
            {
                if (sel[s] < 0) continue;
                p[s] *= inv;
                const float w = p[s] * om[s];
                const T *vp = tp_V + (size_t)sel[s] * (size_t)dm;
                for (int e = 0; e < dm; ++e) out[e] += w * num(vp[e]);
            }
        }

        template <typename T>
        void read_fw_impl(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<read_state>>(*c.cache);
            const cfg &cf = st->cf;
            const int dq = cf.dq, dm = cf.dm, M = cf.M, P = std::min(cf.P, cf.M);
            const int N = (int)(c.in[0]->size() / (size_t)dq);
            auto &o = *c.out[0];
            out_like(o, {(size_t)N, (size_t)dm});
            T *po = o.raw_data();
            const int S = std::max(1, P * cf.r);
            st->N = N;
            st->S = S;
            st->sel.assign((size_t)N * (size_t)S, -1);
            st->p.assign((size_t)N * (size_t)S, 0.f);
            st->om.assign((size_t)N * (size_t)S, 0.f);
            // Centroids are read through the T input; copy once to float.
            std::vector<float> Cf((size_t)M * (size_t)dq);
            for (int j = 0; j < M; ++j)
                for (int d = 0; d < dq; ++d)
                    Cf[(size_t)j * (size_t)dq + (size_t)d] =
                        num(c.in[3]->raw_data()[(size_t)j * (size_t)dq + (size_t)d]);

            const T *tp_q = c.in[0]->raw_data();
            const T *tp_K = c.in[1]->raw_data();
            const T *tp_V = c.in[2]->raw_data();
            const T *tp_rho = c.in[4]->raw_data();
            const T *tp_hit = c.in[5]->raw_data();
            std::vector<float> outbuf((size_t)dm);
            std::vector<float> scratch((size_t)2 * dq + (size_t)S);
#pragma omp parallel if (omp_ok())
            {
                std::vector<float> ob((size_t)dm), sc((size_t)2 * dq + (size_t)S);
#pragma omp for schedule(static)
                for (long long n = 0; n < N; ++n)
                {
                    read_one_token<T>(cf, tp_q, tp_K, tp_V, c.in[3]->raw_data(), tp_rho,
                                      tp_hit, Cf, n, &st->sel[(size_t)n * S],
                                      &st->p[(size_t)n * S], &st->om[(size_t)n * S], ob.data(),
                                      sc.data());
                    T *on = po + (size_t)n * (size_t)dm;
                    for (int e = 0; e < dm; ++e) on[e] = from_num<T>(ob[(size_t)e]);
                }
            }
            (void)outbuf;
            (void)scratch;
        }

        template <typename T>
        void read_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto st = std::any_cast<std::shared_ptr<read_state>>(*c.cache);
            const cfg &cf = st->cf;
            const int dq = cf.dq, dm = cf.dm, S = st->S, N = st->N;
            const T *tp_K = c.in[1]->raw_data();
            const T *tp_V = c.in[2]->raw_data();
            const T *dout = c.gout[0]->raw_data();
            T *dq_out = c.gin[0]->raw_data();
            const float inv_sqrt_dq = 1.f / std::sqrt((float)dq);
#pragma omp parallel if (omp_ok())
            {
                std::vector<float> g((size_t)S);
#pragma omp for schedule(static)
                for (long long n = 0; n < N; ++n)
                {
                    const int *sel = &st->sel[(size_t)n * S];
                    const float *p = &st->p[(size_t)n * S];
                    const float *om = &st->om[(size_t)n * S];
                    const T *do_n = dout + (size_t)n * (size_t)dm;
                    float spg = 0.f;
                    bool any = false;
                    for (int s = 0; s < S; ++s)
                    {
                        g[s] = 0.f;
                        if (sel[s] < 0) continue;
                        const T *vp = tp_V + (size_t)sel[s] * (size_t)dm;
                        float d = 0.f;
                        for (int e = 0; e < dm; ++e) d += num(do_n[e]) * num(vp[e]);
                        g[s] = om[s] * d;
                        spg += p[s] * g[s];
                        any = true;
                    }
                    if (!any) continue;
                    T *dq_n = dq_out + (size_t)n * (size_t)dq;
                    for (int s = 0; s < S; ++s)
                    {
                        if (sel[s] < 0 || p[s] == 0.f) continue;
                        const float ds = p[s] * (g[s] - spg) * inv_sqrt_dq;
                        const T *kp = tp_K + (size_t)sel[s] * (size_t)dq;
                        for (int d = 0; d < dq; ++d)
                            dq_n[d] = from_num<T>(num(dq_n[d]) + ds * num(kp[d]));
                    }
                }
            }
        }

        // Common target-slot rule for the two losses: bucket = centroid argmax
        // h(q), slot i* = argmax cos(q, K_{b*,i}) over valid slots.  Returns
        // -1 when the table has no valid slot.
        inline int target_slot(const float *q, const float *K, const float *Cf,
                               const float *rho, int M, int r, int dq, int dm)
        {
            (void)dm;
            float q2 = 0.f;
            for (int d = 0; d < dq; ++d) q2 += q[d] * q[d];
            const float qn2 = std::sqrt(q2) + 1e-8f;
            std::vector<float> qn((size_t)dq);
            for (int d = 0; d < dq; ++d) qn[(size_t)d] = q[(size_t)d] / qn2;
            int b = 0;
            float bs = -1e30f;
            for (int j = 0; j < M; ++j)
            {
                const float s = centroid_dot(qn.data(), Cf, M, dq, j);
                if (s > bs)
                {
                    bs = s;
                    b = j;
                }
            }
            int best = -1;
            float bc = -1e30f;
            for (int i = 0; i < r; ++i)
            {
                const int slot = b * r + i;
                if (rho[slot] <= 0.f) continue;
                const float *kp = K + (size_t)slot * (size_t)dq;
                float d = 0.f, k2 = 0.f;
                for (int e = 0; e < dq; ++e)
                {
                    d += qn[(size_t)e] * kp[e];
                    k2 += kp[e] * kp[e];
                }
                (void)k2;
                const float c = d; // qn is unit, K normalized inside cosine below
                const float kn = std::sqrt(k2) + 1e-8f;
                const float cs = c / kn;
                if (cs > bc)
                {
                    bc = cs;
                    best = slot;
                }
            }
            return best;
        }

        template <typename T>
        void retr_fw(ExecContext<T> &c)
        {
            const cfg &cf = std::any_cast<cfg>(*c.cache);
            const int M = cf.M, r = cf.r, dq = cf.dq, dm = cf.dm;
            const int N = (int)(c.in[0]->size() / (size_t)dq);
            const T *tp_q = c.in[0]->raw_data();
            const T *tp_K = c.in[1]->raw_data();
            const T *tp_V = c.in[2]->raw_data();
            const T *tp_C = c.in[3]->raw_data();
            const T *tp_rho = c.in[4]->raw_data();
            std::vector<float> Cf((size_t)M * (size_t)dq);
            for (size_t i = 0; i < Cf.size(); ++i) Cf[i] = num(tp_C[i]);
            std::vector<float> rho((size_t)M * (size_t)r);
            for (size_t i = 0; i < rho.size(); ++i) rho[i] = num(tp_rho[i]);
            std::vector<float> qf((size_t)dq);
            std::vector<float> sims((size_t)M * (size_t)r);
            double total = 0.0;
            int counted = 0;
            for (int n = 0; n < N; ++n)
            {
                for (int d = 0; d < dq; ++d) qf[(size_t)d] = num(tp_q[(size_t)n * dq + d]);
                float q2 = 0.f;
                for (float v : qf) q2 += v * v;
                const float qn = std::sqrt(q2) + 1e-8f;
                int b = 0;
                float bs = -1e30f;
                for (int j = 0; j < M; ++j)
                {
                    float dot = 0.f, c2 = 0.f;
                    for (int d = 0; d < dq; ++d)
                    {
                        const float cv = Cf[(size_t)j * dq + d];
                        dot += qf[(size_t)d] * cv;
                        c2 += cv * cv;
                    }
                    const float s = dot / (std::sqrt(c2) + 1e-8f) / qn;
                    if (s > bs)
                    {
                        bs = s;
                        b = j;
                    }
                }
                int tgt = -1;
                float bc = -1e30f;
                for (int i = 0; i < r; ++i)
                {
                    const int slot = b * r + i;
                    if (rho[(size_t)slot] <= 0.f) continue;
                    float d = 0.f, k2 = 0.f;
                    for (int e = 0; e < dq; ++e)
                    {
                        const float kv = num(tp_K[(size_t)slot * dq + e]);
                        d += qf[(size_t)e] * kv;
                        k2 += kv * kv;
                    }
                    const float cs = d / (qn * (std::sqrt(k2) + 1e-8f));
                    if (cs > bc)
                    {
                        bc = cs;
                        tgt = slot;
                    }
                }
                if (tgt < 0) continue;
                // logits over all valid slots: cosine(q, V_slot) / tau
                float mx = -1e30f;
                int valid = 0;
                for (int slot = 0; slot < M * r; ++slot)
                {
                    sims[(size_t)slot] = -1e30f;
                    if (rho[(size_t)slot] <= 0.f) continue;
                    float d = 0.f, v2 = 0.f;
                    for (int e = 0; e < dm; ++e)
                    {
                        const float vv = num(tp_V[(size_t)slot * dm + e]);
                        d += qf[(size_t)e] * vv;
                        v2 += vv * vv;
                    }
                    const float sim = d / (qn * (std::sqrt(v2) + 1e-8f));
                    const float lg = sim / cf.tau;
                    sims[(size_t)slot] = lg;
                    if (lg > mx) mx = lg;
                    ++valid;
                }
                if (!valid) continue;
                double se = 0.0;
                for (int slot = 0; slot < M * r; ++slot)
                    if (sims[(size_t)slot] > -1e29f)
                        se += std::exp((double)(sims[(size_t)slot] - mx));
                const double lse = (double)mx + std::log(se);
                total += lse - (double)sims[(size_t)tgt];
                ++counted;
            }
            auto &o = *c.out[0];
            out_like(o, {1});
            o.raw_data()[0] = from_num<T>(N > 0 ? (float)(total / (double)N) : 0.f);
            (void)counted;
        }

        template <typename T>
        void retr_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const cfg &cf = std::any_cast<cfg>(*c.cache);
            const int M = cf.M, r = cf.r, dq = cf.dq, dm = cf.dm;
            const int N = (int)(c.in[0]->size() / (size_t)dq);
            const T *tp_q = c.in[0]->raw_data();
            const T *tp_K = c.in[1]->raw_data();
            const T *tp_V = c.in[2]->raw_data();
            const T *tp_C = c.in[3]->raw_data();
            const T *tp_rho = c.in[4]->raw_data();
            T *dq_out = c.gin[0]->raw_data();
            const float aux = c.bcfg ? c.bcfg->aux_scale : 1.f;
            const float ls = aux * cf.coef * num(c.gout[0]->raw_data()[0]);
            if (N <= 0) return;
            std::vector<float> Cf((size_t)M * (size_t)dq);
            for (size_t i = 0; i < Cf.size(); ++i) Cf[i] = num(tp_C[i]);
            std::vector<float> rho((size_t)M * (size_t)r);
            for (size_t i = 0; i < rho.size(); ++i) rho[i] = num(tp_rho[i]);
            std::vector<float> Vf((size_t)M * (size_t)r * (size_t)dm);
            for (size_t i = 0; i < Vf.size(); ++i) Vf[i] = num(tp_V[i]);
            std::vector<float> qf((size_t)dq);
            std::vector<float> logits((size_t)M * (size_t)r), prob((size_t)M * (size_t)r);
            for (int n = 0; n < N; ++n)
            {
                for (int d = 0; d < dq; ++d) qf[(size_t)d] = num(tp_q[(size_t)n * dq + d]);
                float q2 = 0.f;
                for (float v : qf) q2 += v * v;
                const float qn = std::sqrt(q2) + 1e-8f;
                int b = 0;
                float bs = -1e30f;
                for (int j = 0; j < M; ++j)
                {
                    float dot = 0.f, c2 = 0.f;
                    for (int d = 0; d < dq; ++d)
                    {
                        const float cv = Cf[(size_t)j * dq + d];
                        dot += qf[(size_t)d] * cv;
                        c2 += cv * cv;
                    }
                    const float s = dot / (std::sqrt(c2) + 1e-8f) / qn;
                    if (s > bs)
                    {
                        bs = s;
                        b = j;
                    }
                }
                int tgt = -1;
                float bc = -1e30f;
                for (int i = 0; i < r; ++i)
                {
                    const int slot = b * r + i;
                    if (rho[(size_t)slot] <= 0.f) continue;
                    float d = 0.f, k2 = 0.f;
                    for (int e = 0; e < dq; ++e)
                    {
                        const float kv = num(tp_K[(size_t)slot * dq + e]);
                        d += qf[(size_t)e] * kv;
                        k2 += kv * kv;
                    }
                    const float cs = d / (qn * (std::sqrt(k2) + 1e-8f));
                    if (cs > bc)
                    {
                        bc = cs;
                        tgt = slot;
                    }
                }
                if (tgt < 0) continue;
                float mx = -1e30f;
                std::vector<float> sim((size_t)M * (size_t)r, 0.f);
                for (int slot = 0; slot < M * r; ++slot)
                {
                    logits[(size_t)slot] = -1e30f;
                    if (rho[(size_t)slot] <= 0.f) continue;
                    float d = 0.f, v2 = 0.f;
                    for (int e = 0; e < dm; ++e)
                    {
                        const float vv = Vf[(size_t)slot * dm + e];
                        d += qf[(size_t)e] * vv;
                        v2 += vv * vv;
                    }
                    const float sm = d / (qn * (std::sqrt(v2) + 1e-8f));
                    sim[(size_t)slot] = sm;
                    const float lg = sm / cf.tau;
                    logits[(size_t)slot] = lg;
                    if (lg > mx) mx = lg;
                }
                double se = 0.0;
                for (int slot = 0; slot < M * r; ++slot)
                    if (logits[(size_t)slot] > -1e29f)
                        se += std::exp((double)(logits[(size_t)slot] - mx));
                for (int slot = 0; slot < M * r; ++slot)
                    if (logits[(size_t)slot] > -1e29f)
                        prob[(size_t)slot] = (float)(std::exp((double)(logits[(size_t)slot] - mx)) / se);
                    else
                        prob[(size_t)slot] = 0.f;
                T *dq_n = dq_out + (size_t)n * (size_t)dq;
                const float sc = ls / ((float)N * cf.tau * qn);
                const float q2inv = 1.f / (qn * qn);
                for (int slot = 0; slot < M * r; ++slot)
                {
                    if (logits[(size_t)slot] <= -1e29f) continue;
                    const float dl = prob[(size_t)slot] - (slot == tgt ? 1.f : 0.f);
                    const float c = dl * sc;
                    const float sm = sim[(size_t)slot];
                    const float *vp = &Vf[(size_t)slot * dm];
                    float v2 = 0.f;
                    for (int e = 0; e < dm; ++e) v2 += vp[e] * vp[e];
                    const float vn = std::sqrt(v2) + 1e-8f;
                    for (int d = 0; d < dq; ++d)
                    {
                        const float ds = vp[d] / (qn * vn) - sm * qf[(size_t)d] * q2inv;
                        dq_n[d] = from_num<T>(num(dq_n[d]) + c * ds);
                    }
                }
            }
        }

        template <typename T>
        void quant_fw(ExecContext<T> &c)
        {
            const cfg &cf = std::any_cast<cfg>(*c.cache);
            const int M = cf.M, r = cf.r, dq = cf.dq, dm = cf.dm;
            const int N = (int)(c.in[0]->size() / (size_t)dm);
            const T *tp_v = c.in[0]->raw_data();
            const T *tp_q = c.in[1]->raw_data();
            const T *tp_K = c.in[2]->raw_data();
            const T *tp_V = c.in[3]->raw_data();
            const T *tp_C = c.in[4]->raw_data();
            const T *tp_rho = c.in[5]->raw_data();
            std::vector<float> Cf((size_t)M * (size_t)dq);
            for (size_t i = 0; i < Cf.size(); ++i) Cf[i] = num(tp_C[i]);
            std::vector<float> rho((size_t)M * (size_t)r);
            for (size_t i = 0; i < rho.size(); ++i) rho[i] = num(tp_rho[i]);
            std::vector<float> Kf((size_t)M * (size_t)r * (size_t)dq);
            for (size_t i = 0; i < Kf.size(); ++i) Kf[i] = num(tp_K[i]);
            std::vector<float> qf((size_t)dq);
            double total = 0.0;
            for (int n = 0; n < N; ++n)
            {
                for (int d = 0; d < dq; ++d) qf[(size_t)d] = num(tp_q[(size_t)n * dq + d]);
                const int tgt = target_slot(qf.data(), Kf.data(), Cf.data(), rho.data(), M, r,
                                            dq, dm);
                if (tgt < 0) continue;
                double acc = 0.0;
                for (int e = 0; e < dm; ++e)
                {
                    const double dlt = (double)num(tp_v[(size_t)n * dm + e]) -
                                       (double)num(tp_V[(size_t)tgt * dm + e]);
                    acc += dlt * dlt;
                }
                total += acc / (double)dm;
            }
            auto &o = *c.out[0];
            out_like(o, {1});
            o.raw_data()[0] = from_num<T>(N > 0 ? (float)(total / (double)N) : 0.f);
        }

        template <typename T>
        void quant_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const cfg &cf = std::any_cast<cfg>(*c.cache);
            const int M = cf.M, r = cf.r, dq = cf.dq, dm = cf.dm;
            const int N = (int)(c.in[0]->size() / (size_t)dm);
            if (N <= 0) return;
            const T *tp_v = c.in[0]->raw_data();
            const T *tp_q = c.in[1]->raw_data();
            const T *tp_K = c.in[2]->raw_data();
            const T *tp_V = c.in[3]->raw_data();
            const T *tp_C = c.in[4]->raw_data();
            const T *tp_rho = c.in[5]->raw_data();
            T *dv = c.gin[0]->raw_data();
            const float aux = c.bcfg ? c.bcfg->aux_scale : 1.f;
            const float ls = aux * cf.coef * num(c.gout[0]->raw_data()[0]);
            std::vector<float> Cf((size_t)M * (size_t)dq);
            for (size_t i = 0; i < Cf.size(); ++i) Cf[i] = num(tp_C[i]);
            std::vector<float> rho((size_t)M * (size_t)r);
            for (size_t i = 0; i < rho.size(); ++i) rho[i] = num(tp_rho[i]);
            std::vector<float> Kf((size_t)M * (size_t)r * (size_t)dq);
            for (size_t i = 0; i < Kf.size(); ++i) Kf[i] = num(tp_K[i]);
            std::vector<float> qf((size_t)dq);
            const float scale = ls * 2.f / ((float)N * (float)dm);
            for (int n = 0; n < N; ++n)
            {
                for (int d = 0; d < dq; ++d) qf[(size_t)d] = num(tp_q[(size_t)n * dq + d]);
                const int tgt = target_slot(qf.data(), Kf.data(), Cf.data(), rho.data(), M, r,
                                            dq, dm);
                if (tgt < 0) continue;
                for (int e = 0; e < dm; ++e)
                {
                    const float dlt = num(tp_v[(size_t)n * dm + e]) -
                                      num(tp_V[(size_t)tgt * dm + e]);
                    dv[(size_t)n * dm + e] =
                        from_num<T>(num(dv[(size_t)n * dm + e]) + scale * dlt);
                }
            }
        }

        // ---------------- factories ----------------
        template <typename T>
        op<T> make_read(std::string n, std::string q, std::string K, std::string V,
                        std::string C, std::string rho, std::string hit, std::string out,
                        const cfg &cf)
        {
            auto st = std::make_shared<read_state>();
            st->cf = cf;
            auto o = make_op<T>(std::move(n),
                                {std::move(q), std::move(K), std::move(V), std::move(C),
                                 std::move(rho), std::move(hit)},
                                {std::move(out)}, &read_fw_impl<T>, &read_bw<T>,
                                dtype_t::Float32);
            o.cache = st;
            o.kind = "hippo_replay_read";
            return o;
        }

        template <typename T>
        op<T> make_retr(std::string n, std::string q, std::string K, std::string V,
                        std::string C, std::string rho, std::string out, const cfg &cf)
        {
            auto o = make_op<T>(std::move(n),
                                {std::move(q), std::move(K), std::move(V), std::move(C),
                                 std::move(rho)},
                                {std::move(out)}, &retr_fw<T>, &retr_bw<T>,
                                dtype_t::Float32);
            o.cache = cf;
            o.kind = "hippo_replay_retr";
            return o;
        }

        template <typename T>
        op<T> make_quant(std::string n, std::string v, std::string q, std::string K,
                         std::string V, std::string C, std::string rho, std::string out,
                         const cfg &cf)
        {
            auto o = make_op<T>(std::move(n),
                                {std::move(v), std::move(q), std::move(K), std::move(V),
                                 std::move(C), std::move(rho)},
                                {std::move(out)}, &quant_fw<T>, &quant_bw<T>,
                                dtype_t::Float32);
            o.cache = cf;
            o.kind = "hippo_replay_quant";
            return o;
        }
    } // namespace hippo_replay
} // namespace Tape
#endif // __TAPE_OPS_HIPPO_REPLAY_H__
