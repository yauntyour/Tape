#ifndef __TAPE_OPS_ATTENTION_H__
#define __TAPE_OPS_ATTENTION_H__
// Attention operators, forward + backward:
//   dense_mha            : causal softmax multi-head attention (Q,K,V:[B*S, H*Dh])
//   linear_attn          : causal ELU+1 kernel attention (Q,K:[B,L,D], V:[B,L,E])
//   linear_attn_heads    : per-head, chunked-prefix ELU+1 causal linear attention
//                          (Q,K:[B*L, H*Dk], V:[B*L, H*Dv]) — the layout of MHA
//
// dense_mha follows CXX-GPT Block attention (scores·scale, causal mask,
// softmax_bwd, dQ/dK/dV). linear_attn implements the same prefix-sum ELU+1
// ("phi") kernel attention as CXX-GPT linear attention / MetaModel kernel_attn,
// expressed as an explicit O(L^2) contraction so the analytic gradient is exact.
// linear_attn_heads keeps the head axis separate and evaluates the running
// prefix chunk by chunk, which is the layout/arithmetic of MetaModel's
// `LinearAttention` (see linh_fw for the exact denominator it reproduces).
#include "ops.hpp"

namespace Tape
{
    namespace attn
    {
        template <typename T>
        using tensor_t = TensorN::Tensor<T>;

        template <typename T>
        struct mha_state
        {
            int B = 1, S = 1, H = 1, Dh = 1;
            bool causal = true;
            float scale = 1.f;
            // Non-null (empty) tensor: TensorN's copy ctor dereferences data, so a
            // default-constructed (null) Tensor must never be copied.
            TensorN::Tensor<T> P = TensorN::Tensor<T>(std::vector<size_t>{0});
            std::vector<float> scratch;   // per-thread dS scratch (backward)
            void adopt(const mha_state &fresh)
            {
                B = fresh.B; S = fresh.S; H = fresh.H; Dh = fresh.Dh;
                causal = fresh.causal; scale = fresh.scale;
            }
        };

        template <typename T>
        void mha_fw(ExecContext<T> &c)
        {
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            auto sh = Q.shape();
            if (sh.size() != 2) tape_fail("dense_mha: expected [B*S, H*Dh]");
            auto &st = state_ref<mha_state<T>>(*c.cache);
            const int B = st.B, S = st.S, H = st.H, Dh = st.Dh;
            const long long rows = (long long)B * S;
            if ((long long)sh[0] != rows || (long long)sh[1] != (long long)H * Dh)
                tape_fail("dense_mha: shape does not match config");

            auto &O = *c.out[0];
            out_like(O, sh);
            out_like(st.P, {(size_t)B * H, (size_t)S, (size_t)S});

            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            T *o = O.raw_data();
            T *P = st.P.raw_data();
            const float scale = st.scale;

#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bh = 0; bh < (long long)B * H; ++bh)
            {
                int b = (int)(bh / H), h = (int)(bh % H);
                T *Pb = P + bh * S * S;
                for (int s = 0; s < S; ++s)
                {
                    const T *qs = q + ((long long)b * S + s) * H * Dh + (long long)h * Dh;
                    float mx = -std::numeric_limits<float>::infinity();
                    int tmax = st.causal ? s : S - 1;
                    for (int t = 0; t <= tmax; ++t)
                    {
                        const T *kt = k + ((long long)b * S + t) * H * Dh + (long long)h * Dh;
                        float acc = 0.f;
                        for (int d = 0; d < Dh; ++d) acc += num(qs[d]) * num(kt[d]);
                        acc *= scale;
                        Pb[s * S + t] = from_num<T>(acc);
                        mx = std::max(mx, acc);
                    }
                    for (int t = tmax + 1; t < S; ++t) Pb[s * S + t] = T(0);
                    float sum = 0.f;
                    for (int t = 0; t <= tmax; ++t)
                    {
                        float e = std::exp(num(Pb[s * S + t]) - mx);
                        Pb[s * S + t] = from_num<T>(e);
                        sum += e;
                    }
                    float inv = sum > 0.f ? 1.f / sum : 0.f;
                    for (int t = 0; t <= tmax; ++t)
                        Pb[s * S + t] = from_num<T>(num(Pb[s * S + t]) * inv);
                    T *os = o + ((long long)b * S + s) * H * Dh + (long long)h * Dh;
                    for (int d = 0; d < Dh; ++d) os[d] = T(0);
                    for (int t = 0; t <= tmax; ++t)
                    {
                        float p = num(Pb[s * S + t]);
                        const T *vt = v + ((long long)b * S + t) * H * Dh + (long long)h * Dh;
                        for (int d = 0; d < Dh; ++d)
                            os[d] = from_num<T>(num(os[d]) + p * num(vt[d]));
                    }
                }
            }
        }

        template <typename T>
        void mha_bw(ExecContext<T> &c)
        {
            auto &st = state_ref<mha_state<T>>(*c.cache);
            const int B = st.B, S = st.S, H = st.H, Dh = st.Dh;
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            auto &dO = *c.gout[0];
            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            const T *do_ = dO.raw_data();
            const T *P = st.P.raw_data();
            T *dQ = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dK = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dV = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            const float scale = st.scale;

            // Per-thread dS scratch (one S-float row per thread).
            float *dS_scr = scratch_of(st.scratch, (size_t)omp_team_size() * (size_t)S);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bh = 0; bh < (long long)B * H; ++bh)
            {
                int b = (int)(bh / H), h = (int)(bh % H);
                const T *Pb = P + bh * S * S;
                float *dS = dS_scr + (size_t)omp_tid() * (size_t)S;
                for (int s = 0; s < S; ++s)
                {
                    int tmax = st.causal ? s : S - 1;
                    const T *dos = do_ + ((long long)b * S + s) * H * Dh + (long long)h * Dh;
                    float dot = 0.f;
                    for (int t = 0; t <= tmax; ++t)
                    {
                        const T *vt = v + ((long long)b * S + t) * H * Dh + (long long)h * Dh;
                        float dp = 0.f;
                        for (int d = 0; d < Dh; ++d) dp += num(dos[d]) * num(vt[d]);
                        dS[t] = dp;
                        dot += num(Pb[s * S + t]) * dp;
                    }
                    T *dqs = dQ ? dQ + ((long long)b * S + s) * H * Dh + (long long)h * Dh : nullptr;
                    for (int t = 0; t <= tmax; ++t)
                    {
                        dS[t] = num(Pb[s * S + t]) * (dS[t] - dot);
                        const T *kt = k + ((long long)b * S + t) * H * Dh + (long long)h * Dh;
                        if (dqs)
                            for (int d = 0; d < Dh; ++d)
                                dqs[d] = from_num<T>(num(dqs[d]) + scale * dS[t] * num(kt[d]));
                        if (dK)
                        {
                            T *dkt = dK + ((long long)b * S + t) * H * Dh + (long long)h * Dh;
                            const T *qs = q + ((long long)b * S + s) * H * Dh + (long long)h * Dh;
                            for (int d = 0; d < Dh; ++d)
                                dkt[d] = from_num<T>(num(dkt[d]) + scale * dS[t] * num(qs[d]));
                        }
                        if (dV)
                        {
                            T *dvt = dV + ((long long)b * S + t) * H * Dh + (long long)h * Dh;
                            float p = num(Pb[s * S + t]);
                            for (int d = 0; d < Dh; ++d)
                                dvt[d] = from_num<T>(num(dvt[d]) + p * num(dos[d]));
                        }
                    }
                }
            }
        }

        // ---------------- linear (ELU+1) causal attention -------------------
        struct lin_cfg
        {
            int B = 1, L = 1, D = 1, E = 1;
            float eps = 1e-8f;
        };
        // shared_ptr state carrying the per-thread scratch (see lin_bw): the
        // backward needs L*D + L*E + L + D floats per thread and used to
        // allocate them on every call.
        template <typename T>
        struct lin_state
        {
            lin_cfg cfg;
            std::vector<float> scratch;
            void adopt(const lin_state &fresh) { cfg = fresh.cfg; }
        };

        inline float phi(float x) { return x > 0.f ? x + 1.f : std::exp(x); }
        inline float dphi(float x) { return x > 0.f ? 1.f : std::exp(x); }

        template <typename T>
        void lin_fw(ExecContext<T> &c)
        {
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            auto &st = state_ref<lin_state<T>>(*c.cache);
            const lin_cfg &cfg = st.cfg;
            const int B = cfg.B, L = cfg.L, D = cfg.D, E = cfg.E;
            auto &O = *c.out[0];
            out_like(O, {(size_t)B * L, (size_t)E});
            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            T *o = O.raw_data();
            float *scr = scratch_of(st.scratch, (size_t)omp_team_size() * (size_t)E);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long b = 0; b < B; ++b)
            {
                float *acc = scr + (size_t)omp_tid() * (size_t)E;
                std::fill(acc, acc + E, 0.f);
                for (int s = 0; s < L; ++s)
                {
                    const T *qs = q + ((long long)b * L + s) * D;
                    float denom = 0.f;
                    std::fill(acc, acc + E, 0.f);
                    for (int t = 0; t <= s; ++t)
                    {
                        const T *kt = k + ((long long)b * L + t) * D;
                        float a = 0.f;
                        for (int d = 0; d < D; ++d) a += phi(num(qs[d])) * phi(num(kt[d]));
                        const T *vt = v + ((long long)b * L + t) * E;
                        for (int e = 0; e < E; ++e) acc[e] += a * num(vt[e]);
                        denom += a;
                    }
                    float inv = 1.f / (denom + cfg.eps);
                    T *os = o + ((long long)b * L + s) * E;
                    for (int e = 0; e < E; ++e) os[e] = from_num<T>(acc[e] * inv);
                }
            }
        }

        template <typename T>
        void lin_bw(ExecContext<T> &c)
        {
            auto &st = state_ref<lin_state<T>>(*c.cache);
            const lin_cfg &cfg = st.cfg;
            const int B = cfg.B, L = cfg.L, D = cfg.D, E = cfg.E;
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            auto &O = *c.out[0];
            auto &dO = *c.gout[0];
            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            const T *o = O.raw_data();
            const T *do_ = dO.raw_data();
            T *dQ = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dK = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dV = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;

            // Per-thread scratch: dnum(L*E), dden(L), dphik(L*D), dphiq(D).
            const size_t per = (size_t)L * E + (size_t)L + (size_t)L * D + (size_t)D;
            float *scr = scratch_of(st.scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bb = 0; bb < B; ++bb)
            {
                const long long b = bb;
                float *base = scr + (size_t)omp_tid() * per;
                float *dnum = base, *dden = dnum + L * E, *dphik = dden + L,
                      *dphiq = dphik + L * D;
                std::fill(dphik, dphik + (size_t)L * D, 0.f);
                for (int s = 0; s < L; ++s)
                {
                    const T *qs = q + (b * L + s) * D;
                    float denom = 0.f;
                    for (int t = 0; t <= s; ++t)
                    {
                        const T *kt = k + (b * L + t) * D;
                        float a = 0.f;
                        for (int d = 0; d < D; ++d) a += phi(num(qs[d])) * phi(num(kt[d]));
                        denom += a;
                    }
                    float inv = 1.f / (denom + cfg.eps);
                    const T *dos = do_ + (b * L + s) * E;
                    const T *os = o + (b * L + s) * E;
                    float dd = 0.f;
                    for (int e = 0; e < E; ++e)
                    {
                        dnum[s * E + e] = num(dos[e]) * inv;
                        dd -= num(dos[e]) * num(os[e]) * inv;
                    }
                    dden[s] = dd;
                }
                for (int s = 0; s < L; ++s)
                {
                    const T *qs = q + (b * L + s) * D;
                    std::fill(dphiq, dphiq + D, 0.f);
                    for (int t = 0; t <= s; ++t)
                    {
                        const T *kt = k + (b * L + t) * D;
                        float a = 0.f;
                        for (int d = 0; d < D; ++d) a += phi(num(qs[d])) * phi(num(kt[d]));
                        float da = dden[s];
                        const T *vt = v + (b * L + t) * E;
                        for (int e = 0; e < E; ++e) da += dnum[s * E + e] * num(vt[e]);
                        for (int d = 0; d < D; ++d) dphiq[d] += da * phi(num(kt[d]));
                        for (int d = 0; d < D; ++d) dphik[t * D + d] += da * phi(num(qs[d]));
                        if (dV)
                        {
                            T *dvt = dV + (b * L + t) * E;
                            for (int e = 0; e < E; ++e)
                                dvt[e] = from_num<T>(num(dvt[e]) + a * dnum[s * E + e]);
                        }
                    }
                    if (dQ)
                    {
                        T *dqs = dQ + (b * L + s) * D;
                        for (int d = 0; d < D; ++d)
                            dqs[d] = from_num<T>(num(dqs[d]) + dphiq[d] * dphi(num(qs[d])));
                    }
                }
                if (dK)
                {
                    for (int t = 0; t < L; ++t)
                    {
                        T *dkt = dK + (b * L + t) * D;
                        const T *kt = k + (b * L + t) * D;
                        for (int d = 0; d < D; ++d)
                            dkt[d] = from_num<T>(num(dkt[d]) + dphik[t * D + d] * dphi(num(kt[d])));
                    }
                }
            }
        }
        // ---------------- chunked per-head ELU+1 linear attention ----------
        // Same kernel feature map as lin_fw/lin_bw above, but with the head
        // dimension kept separate and the reference implementation's chunked
        // running-prefix evaluation (see linh_fw for the exact denominator).
        struct linh_cfg
        {
            int B = 1, L = 1, H = 1, Dk = 1, Dv = 1;
            float clamp_min = 1e-6f;
            int chunk = 512;
        };
        template <typename T>
        struct linh_state
        {
            linh_cfg cfg;
            std::vector<float> scratch;   // per-thread working set
            void adopt(const linh_state &fresh) { cfg = fresh.cfg; }
        };

        inline float phi_f(float x) { return x > 0.f ? x + 1.f : std::exp(x); }
        inline float dphi_f(float x) { return x > 0.f ? 1.f : std::exp(x); }

        // Chunked ELU+1 causal linear attention.  The numerator is the exact
        // prefix contraction sum_{t<=s} (phi(q_s)·phi(k_t)) phi(v_t); the
        // denominator follows the reference implementation:
        //     den_s = phi(q_s)·(sum_{t<chunk_start} phi(k_t))
        //             + (sum_j phi(q_s)_j) * (sum_{t in [start,s]} sum_j phi(k_t)_j)
        // i.e. the carried-over part uses the true dot product while the
        // intra-chunk part uses the (sum q)·(sum k) form.  That is exactly what
        // model.py's `LinearAttention` computes, so a port that reproduces its
        // logits has to keep it (hence `linear_attention_chunk_size`).
        template <typename T>
        void linh_fw(ExecContext<T> &c)
        {
            auto &st = state_ref<linh_state<T>>(*c.cache);
            const linh_cfg &cfg = st.cfg;
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            const int B = cfg.B, L = cfg.L, H = cfg.H, Dk = cfg.Dk, Dv = cfg.Dv;
            const int C = std::max(1, cfg.chunk);
            const size_t qs = (size_t)H * (size_t)Dk;
            const size_t vs = (size_t)H * (size_t)Dv;
            auto &O = *c.out[0];
            out_like(O, {(size_t)B * L, vs});
            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            T *o = O.raw_data();
            const float cmin = cfg.clamp_min;

            // Per-thread scratch: S(Dk*Dv), phiq(Dk), phik(Dk), numv(Dv), nvec(Dk).
            const size_t per = (size_t)Dk * Dv + 3 * (size_t)Dk + (size_t)Dv;
            float *scr = scratch_of(st.scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bh = 0; bh < (long long)B * H; ++bh)
            {
                const int b = (int)(bh / H), h = (int)(bh % H);
                float *base = scr + (size_t)omp_tid() * per;
                float *S = base, *phiq = S + (size_t)Dk * Dv, *phik = phiq + Dk,
                      *numv = phik + Dk, *nvec = numv + Dv;
                std::fill(S, S + (size_t)Dk * Dv, 0.f); // sum_{t<=s} k_t v_t^T
                std::fill(nvec, nvec + Dk, 0.f);        // sum over earlier chunks
                for (int start = 0; start < L; start += C)
                {
                    const int end = std::min(start + C, L);
                    float csum = 0.f;
                    for (int s = start; s < end; ++s)
                    {
                        const T *qr = q + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                        const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                        const T *vr = v + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                        for (int d = 0; d < Dk; ++d)
                        {
                            phiq[(size_t)d] = phi_f(num(qr[d]));
                            phik[(size_t)d] = phi_f(num(kr[d]));
                            csum += phik[(size_t)d];
                        }
                        for (int d = 0; d < Dk; ++d)
                            for (int e = 0; e < Dv; ++e)
                                S[(size_t)d * Dv + e] += phik[(size_t)d] * num(vr[e]);
                        float qsum = 0.f, carry = 0.f;
                        for (int d = 0; d < Dk; ++d)
                        {
                            qsum += phiq[(size_t)d];
                            carry += phiq[(size_t)d] * nvec[(size_t)d];
                        }
                        for (int e = 0; e < Dv; ++e)
                        {
                            float acc = 0.f;
                            for (int d = 0; d < Dk; ++d)
                                acc += phiq[(size_t)d] * S[(size_t)d * Dv + e];
                            numv[(size_t)e] = acc;
                        }
                        const float den = carry + qsum * csum;
                        const float inv = 1.f / std::max(den, cmin);
                        T *orow = o + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                        for (int e = 0; e < Dv; ++e) orow[e] = from_num<T>(numv[(size_t)e] * inv);
                    }
                    for (int s = start; s < end; ++s)
                    {
                        const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                        for (int d = 0; d < Dk; ++d) nvec[(size_t)d] += phi_f(num(kr[d]));
                    }
                }
            }
        }

        template <typename T>
        void linh_bw(ExecContext<T> &c)
        {
            auto &st = state_ref<linh_state<T>>(*c.cache);
            const linh_cfg &cfg = st.cfg;
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            const int B = cfg.B, L = cfg.L, H = cfg.H, Dk = cfg.Dk, Dv = cfg.Dv;
            const int C = std::max(1, cfg.chunk);
            const size_t qs = (size_t)H * (size_t)Dk;
            const size_t vs = (size_t)H * (size_t)Dv;
            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            const T *dO = c.gout[0]->raw_data();
            T *dQ = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dK = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dV = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            const float cmin = cfg.clamp_min;

            // Per-thread scratch: dnum(L*Dv), dden(L), qsumv(L), phiq(Dk),
            // phik(Dk), S(Dk*Dv), nvec(Dk), numv(Dv), R(Dk*Dv), rqx(Dk).
            const size_t per = (size_t)L * Dv + 2 * (size_t)L + 4 * (size_t)Dk +
                               2 * (size_t)Dk * Dv + (size_t)Dv;
            float *scr = scratch_of(st.scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bh = 0; bh < (long long)B * H; ++bh)
            {
                const int b = (int)(bh / H), h = (int)(bh % H);
                float *base = scr + (size_t)omp_tid() * per;
                float *dnum = base, *dden = dnum + (size_t)L * Dv, *qsumv = dden + L;
                float *phiq = qsumv + L, *phik = phiq + Dk;
                float *S = phik + Dk, *nvec = S + (size_t)Dk * Dv, *numv = nvec + Dk;
                float *R = numv + Dv, *rqx = R + (size_t)Dk * Dv;
                std::fill(dnum, dnum + (size_t)L * Dv, 0.f);
                std::fill(dden, dden + L, 0.f);
                std::fill(qsumv, qsumv + L, 0.f);
                std::fill(S, S + (size_t)Dk * Dv, 0.f);
                std::fill(nvec, nvec + Dk, 0.f);

                // ---- pass 1: recompute o, split d/dnum and d/dden -----------
                {
                    for (int start = 0; start < L; start += C)
                    {
                        const int end = std::min(start + C, L);
                        float csum = 0.f;
                        for (int s = start; s < end; ++s)
                        {
                            const T *qr = q + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            const T *vr = v + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                            for (int d = 0; d < Dk; ++d)
                            {
                                phiq[(size_t)d] = phi_f(num(qr[d]));
                                phik[(size_t)d] = phi_f(num(kr[d]));
                                csum += phik[(size_t)d];
                            }
                            for (int d = 0; d < Dk; ++d)
                                for (int e = 0; e < Dv; ++e)
                                    S[(size_t)d * Dv + e] += phik[(size_t)d] * num(vr[e]);
                            float qsum = 0.f, carry = 0.f;
                            for (int d = 0; d < Dk; ++d)
                            {
                                qsum += phiq[(size_t)d];
                                carry += phiq[(size_t)d] * nvec[(size_t)d];
                            }
                            for (int e = 0; e < Dv; ++e)
                            {
                                float acc = 0.f;
                                for (int d = 0; d < Dk; ++d)
                                    acc += phiq[(size_t)d] * S[(size_t)d * Dv + e];
                                numv[(size_t)e] = acc;
                            }
                            const float den = carry + qsum * csum;
                            const bool clamped = den < cmin;
                            const float inv = 1.f / std::max(den, cmin);
                            const T *drow = dO + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                            float dd = 0.f;
                            for (int e = 0; e < Dv; ++e)
                            {
                                dnum[(size_t)s * Dv + e] = num(drow[e]) * inv;
                                dd -= num(drow[e]) * numv[(size_t)e] * inv * inv;
                            }
                            dden[(size_t)s] = clamped ? 0.f : dd;
                            qsumv[(size_t)s] = qsum;
                        }
                        for (int s = start; s < end; ++s)
                        {
                            const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            for (int d = 0; d < Dk; ++d) nvec[(size_t)d] += phi_f(num(kr[d]));
                        }
                    }
                }

                // ---- pass 2 (forward): dphi(q) ------------------------------
                if (dQ)
                {
                    std::fill(S, S + (size_t)Dk * Dv, 0.f);
                    std::fill(nvec, nvec + Dk, 0.f);
                    for (int start = 0; start < L; start += C)
                    {
                        const int end = std::min(start + C, L);
                        float csum = 0.f;
                        for (int s = start; s < end; ++s)
                        {
                            const T *qr = q + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            const T *vr = v + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                            for (int d = 0; d < Dk; ++d)
                            {
                                phiq[(size_t)d] = phi_f(num(qr[d]));
                                phik[(size_t)d] = phi_f(num(kr[d]));
                                csum += phik[(size_t)d];
                            }
                            for (int d = 0; d < Dk; ++d)
                                for (int e = 0; e < Dv; ++e)
                                    S[(size_t)d * Dv + e] += phik[(size_t)d] * num(vr[e]);
                            T *dqr = dQ + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            const float *dn = &dnum[(size_t)s * Dv];
                            const float dsp = dden[(size_t)s];
                            for (int d = 0; d < Dk; ++d)
                            {
                                float acc = dsp * (nvec[(size_t)d] + csum);
                                for (int e = 0; e < Dv; ++e) acc += dn[e] * S[(size_t)d * Dv + e];
                                dqr[d] = from_num<T>(num(dqr[d]) + acc * dphi_f(num(qr[d])));
                            }
                        }
                        for (int s = start; s < end; ++s)
                        {
                            const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            for (int d = 0; d < Dk; ++d) nvec[(size_t)d] += phi_f(num(kr[d]));
                        }
                    }
                }

                // ---- pass 3 (reverse, per chunk): dphi(k), dphi(v) ----------
                std::fill(R, R + (size_t)Dk * Dv, 0.f);
                std::fill(rqx, rqx + Dk, 0.f);
                const int nchunks = (L + C - 1) / C;
                for (int ci = nchunks - 1; ci >= 0; --ci)
                {
                    const int start = ci * C, end = std::min(start + C, L);
                    float rz = 0.f;   // within-chunk sum of dden_s * Q_s
                    for (int s = end - 1; s >= start; --s)
                    {
                        const T *qr = q + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                        const T *kr = k + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                        const T *vr = v + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                        for (int d = 0; d < Dk; ++d)
                        {
                            phiq[(size_t)d] = phi_f(num(qr[d]));
                            phik[(size_t)d] = phi_f(num(kr[d]));
                        }
                        const float *dn = &dnum[(size_t)s * Dv];
                        for (int d = 0; d < Dk; ++d)
                            for (int e = 0; e < Dv; ++e)
                                R[(size_t)d * Dv + e] += phiq[(size_t)d] * dn[e];
                        rz += dden[(size_t)s] * qsumv[(size_t)s];
                        if (dK)
                        {
                            T *dkr = dK + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                            for (int d = 0; d < Dk; ++d)
                            {
                                float acc = rqx[(size_t)d] + rz;
                                for (int e = 0; e < Dv; ++e)
                                    acc += R[(size_t)d * Dv + e] * num(vr[e]);
                                dkr[d] = from_num<T>(num(dkr[d]) + acc * dphi_f(num(kr[d])));
                            }
                        }
                        if (dV)
                        {
                            T *dvr = dV + ((size_t)b * L + (size_t)s) * vs + (size_t)h * Dv;
                            for (int e = 0; e < Dv; ++e)
                            {
                                float acc = 0.f;
                                for (int d = 0; d < Dk; ++d)
                                    acc += phik[(size_t)d] * R[(size_t)d * Dv + e];
                                dvr[e] = from_num<T>(num(dvr[e]) + acc);
                            }
                        }
                    }
                    for (int s = start; s < end; ++s)
                    {
                        const T *qr = q + ((size_t)b * L + (size_t)s) * qs + (size_t)h * Dk;
                        for (int d = 0; d < Dk; ++d)
                            rqx[(size_t)d] += dden[(size_t)s] * phi_f(num(qr[d]));
                    }
                }
            }
        }

        // ---------------- head-major layout helpers --------------------------
        // Every delta-rule / linear-attention kernel in the engine runs in
        // [B*H, L, D] (head-major) order, while the rest of the graph is
        // position-major [B*L, H*D].  These two ops are the exact inverse of
        // each other and carry the gradient through the same permutation.
        struct heads_cfg
        {
            int B = 1, L = 1, H = 1, D = 1;
        };

        template <typename T>
        void heads_split_fw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<heads_cfg>(*c.cache);
            const auto &x = *c.in[0];
            auto &y = *c.out[0];
            const size_t D = (size_t)cf.D;
            out_like(y, {(size_t)cf.B * cf.H, (size_t)cf.L, D});
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (int b = 0; b < cf.B; ++b)
                for (int h = 0; h < cf.H; ++h)
                    for (int t = 0; t < cf.L; ++t)
                        std::copy(px + (((size_t)b * cf.L + t) * cf.H + h) * D,
                                  px + (((size_t)b * cf.L + t) * cf.H + h) * D + D,
                                  py + (((size_t)b * cf.H + h) * cf.L + t) * D);
        }
        template <typename T>
        void heads_split_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto cf = std::any_cast<heads_cfg>(*c.cache);
            const size_t D = (size_t)cf.D;
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (int b = 0; b < cf.B; ++b)
                for (int h = 0; h < cf.H; ++h)
                    for (int t = 0; t < cf.L; ++t)
                        for (size_t d = 0; d < D; ++d)
                        {
                            T *dst = dx + (((size_t)b * cf.L + t) * cf.H + h) * D + d;
                            *dst = from_num<T>(num(*dst) +
                                               num(g[(((size_t)b * cf.H + h) * cf.L + t) * D + d]));
                        }
        }

        template <typename T>
        void heads_merge_fw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<heads_cfg>(*c.cache);
            auto &y = *c.out[0];
            const size_t D = (size_t)cf.D;
            out_like(y, {(size_t)cf.B * cf.L, (size_t)cf.H * D});
            const T *px = c.in[0]->raw_data();
            T *py = y.raw_data();
            for (int b = 0; b < cf.B; ++b)
                for (int h = 0; h < cf.H; ++h)
                    for (int t = 0; t < cf.L; ++t)
                        std::copy(px + (((size_t)b * cf.H + h) * cf.L + t) * D,
                                  px + (((size_t)b * cf.H + h) * cf.L + t) * D + D,
                                  py + (((size_t)b * cf.L + t) * cf.H + h) * D);
        }
        template <typename T>
        void heads_merge_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto cf = std::any_cast<heads_cfg>(*c.cache);
            const size_t D = (size_t)cf.D;
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (int b = 0; b < cf.B; ++b)
                for (int h = 0; h < cf.H; ++h)
                    for (int t = 0; t < cf.L; ++t)
                        for (size_t d = 0; d < D; ++d)
                        {
                            T *dst = dx + (((size_t)b * cf.H + h) * cf.L + t) * D + d;
                            *dst = from_num<T>(num(*dst) +
                                               num(g[(((size_t)b * cf.L + t) * cf.H + h) * D + d]));
                        }
        }

        // ---------------- per-head unit-norm (delta-rule keys) ---------------
        struct unit_cfg
        {
            int H = 1, D = 1;
            float eps = 1e-6f;
        };

        template <typename T>
        void unit_norm_fw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<unit_cfg>(*c.cache);
            const auto &x = *c.in[0];
            const int D = cf.D;
            const size_t rows = x.size() / (size_t)D;
            auto &y = *c.out[0];
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *src = px + r * D;
                T *dst = py + r * D;
                float s = 0.f;
                for (int d = 0; d < D; ++d) s += num(src[d]) * num(src[d]);
                const float inv = 1.f / (std::sqrt(s) + cf.eps);
                for (int d = 0; d < D; ++d) dst[d] = from_num<T>(num(src[d]) * inv);
            }
        }
        template <typename T>
        void unit_norm_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto cf = std::any_cast<unit_cfg>(*c.cache);
            const auto &x = *c.in[0];
            const int D = cf.D;
            const size_t rows = x.size() / (size_t)D;
            const T *px = x.raw_data();
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *src = px + r * D;
                const T *gr = g + r * D;
                T *dst = dx + r * D;
                float s = 0.f, dot = 0.f;
                for (int d = 0; d < D; ++d) s += num(src[d]) * num(src[d]);
                const float n = std::sqrt(s);
                const float inv = 1.f / (n + cf.eps);
                for (int d = 0; d < D; ++d) dot += num(src[d]) * num(gr[d]);
                const float c2 = n > 0.f ? dot / ((n + cf.eps) * (n + cf.eps) * n) : 0.f;
                for (int d = 0; d < D; ++d)
                    dst[d] = from_num<T>(num(dst[d]) + num(gr[d]) * inv - c2 * num(src[d]));
            }
        }

        // ---------------- per-token scalar -> per-head vector ---------------
        // The FCDA gates beta/gamma are per token while the recurrence wants one
        // value per (token, head); this is the broadcast, its backward sums over
        // the copies.  Reuses heads_cfg with D == 1.
        template <typename T>
        void expand_heads_fw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<heads_cfg>(*c.cache);
            const auto &x = *c.in[0];
            auto &y = *c.out[0];
            const size_t rows = x.size();
            out_like(y, {rows, (size_t)cf.H});
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (size_t r = 0; r < rows; ++r)
                for (int h = 0; h < cf.H; ++h) py[r * (size_t)cf.H + h] = px[r];
        }
        template <typename T>
        void expand_heads_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto cf = std::any_cast<heads_cfg>(*c.cache);
            const size_t rows = c.in[0]->size();
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t r = 0; r < rows; ++r)
            {
                float acc = 0.f;
                for (int h = 0; h < cf.H; ++h) acc += num(g[r * (size_t)cf.H + h]);
                dx[r] = from_num<T>(num(dx[r]) + acc);
            }
        }

    } // namespace attn

    template <typename T>
    op<T> make_dense_mha(std::string n, std::string q, std::string k, std::string v, std::string o,
                         int B, int S, int H, int Dh, bool causal = true, float scale = 0.f)
    {
        // shared_ptr state: the forward publishes the S^2*H attention matrix
        // for the backward; a by-value cache deep-copied it twice per call.
        auto st = std::make_shared<attn::mha_state<T>>();
        st->B = B; st->S = S; st->H = H; st->Dh = Dh; st->causal = causal;
        st->scale = scale != 0.f ? scale : 1.f / std::sqrt((float)Dh);
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v)}, {std::move(o)},
                              &attn::mha_fw<T>, &attn::mha_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<attn::mha_state<T>>;
        op_.kind = "mha";
        return op_;
    }

    template <typename T>
    op<T> make_linear_attn(std::string n, std::string q, std::string k, std::string v, std::string o,
                           int B, int L, int D, int E, float eps = 1e-8f)
    {
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v)}, {std::move(o)},
                              &attn::lin_fw<T>, &attn::lin_bw<T>, dtype_t::Float32);
        auto st = std::make_shared<attn::lin_state<T>>();
        st->cfg = attn::lin_cfg{B, L, D, E, eps};
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<attn::lin_state<T>>;
        op_.kind = "linear_attn";
        return op_;
    }

    // Chunked per-head ELU+1 causal linear attention (the gated linear attention
    // family with a fixed phi(x) = elu(x) + 1 feature map).  `chunk` controls the
    // running-prefix block size; q/k/v are [B*L, H*Dk] / [B*L, H*Dv] with the head
    // dimension contiguous, i.e. the same layout as make_dense_mha.
    template <typename T>
    op<T> make_linear_attn_heads(std::string n, std::string q, std::string k, std::string v,
                                 std::string o, int B, int L, int H, int Dk, int Dv,
                                 int chunk = 512, float clamp_min = 1e-6f)
    {
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v)},
                              {std::move(o)}, &attn::linh_fw<T>, &attn::linh_bw<T>,
                              dtype_t::Float32);
        auto st = std::make_shared<attn::linh_state<T>>();
        st->cfg = attn::linh_cfg{B, L, H, Dk, Dv, clamp_min, chunk};
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<attn::linh_state<T>>;
        op_.kind = "linear_attn_heads";
        return op_;
    }
    // Position-major [B*L, H*D] <-> head-major [B*H, L, D] (what the delta-rule
    // and linear-attention kernels consume).  Exact inverses of each other.
    template <typename T>
    op<T> make_heads_split(std::string n, std::string x, std::string y, int B, int L, int H, int D)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &attn::heads_split_fw<T>, &attn::heads_split_bw<T>, dtype_t::Float32);
        o.cache = attn::heads_cfg{B, L, H, D};
        o.kind = "heads_split";
        return o;
    }
    template <typename T>
    op<T> make_heads_merge(std::string n, std::string x, std::string y, int B, int L, int H, int D)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &attn::heads_merge_fw<T>, &attn::heads_merge_bw<T>, dtype_t::Float32);
        o.cache = attn::heads_cfg{B, L, H, D};
        o.kind = "heads_merge";
        return o;
    }
    // y = x / (||x_head||_2 + eps) per head slice: delta-rule keys must be
    // unit-norm so that ||kappa|| <= 1 and the write gain stays bounded.
    template <typename T>
    op<T> make_unit_norm_heads(std::string n, std::string x, std::string y, int H, int D,
                               float eps = 1e-6f)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &attn::unit_norm_fw<T>, &attn::unit_norm_bw<T>, dtype_t::Float32);
        o.cache = attn::unit_cfg{H, D, eps};
        o.kind = "unit_norm_heads";
        return o;
    }
    // [rows, 1] -> [rows, H]: broadcast a per-token gate to every head.
    template <typename T>
    op<T> make_expand_heads(std::string n, std::string x, std::string y, int H)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &attn::expand_heads_fw<T>, &attn::expand_heads_bw<T>, dtype_t::Float32);
        o.cache = attn::heads_cfg{1, 1, H, 1};
        o.kind = "expand_heads";
        return o;
    }
} // namespace Tape
#endif // __TAPE_OPS_ATTENTION_H__
