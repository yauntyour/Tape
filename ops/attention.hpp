#ifndef __TAPE_OPS_ATTENTION_H__
#define __TAPE_OPS_ATTENTION_H__
// Attention operators, forward + backward:
//   dense_mha   : causal softmax multi-head attention (Q,K,V:[B*S, H*Dh])
//   linear_attn : causal ELU+1 kernel attention (Q,K:[B,L,D], V:[B,L,E])
//
// dense_mha follows CXX-GPT Block attention (scores·scale, causal mask,
// softmax_bwd, dQ/dK/dV). linear_attn implements the same prefix-sum ELU+1
// ("phi") kernel attention as CXX-GPT linear attention / MetaModel kernel_attn,
// expressed as an explicit O(L^2) contraction so the analytic gradient is exact.
#include "ops.hpp"

namespace Tape
{
    namespace attn
    {
        template <typename T>
        struct mha_state
        {
            int B = 1, S = 1, H = 1, Dh = 1;
            bool causal = true;
            float scale = 1.f;
            // Non-null (empty) tensor: TensorN's copy ctor dereferences data, so a
            // default-constructed (null) Tensor must never be copied.
            TensorN::Tensor<T> P = TensorN::Tensor<T>(std::vector<size_t>{0});
        };

        template <typename T>
        void mha_fw(ExecContext<T> &c)
        {
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            auto sh = Q.shape();
            if (sh.size() != 2) tape_fail("dense_mha: expected [B*S, H*Dh]");
            auto st = std::any_cast<mha_state<T>>(*c.cache);
            const int B = st.B, S = st.S, H = st.H, Dh = st.Dh;
            const long long rows = (long long)B * S;
            if ((long long)sh[0] != rows || (long long)sh[1] != (long long)H * Dh)
                tape_fail("dense_mha: shape does not match config");

            auto &O = *c.out[0];
            O = TensorN::Tensor<T>(sh);
            st.P = TensorN::Tensor<T>({(size_t)B * H, (size_t)S, (size_t)S});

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
            *c.cache = st; // publish filled P for backward
        }

        template <typename T>
        void mha_bw(ExecContext<T> &c)
        {
            auto st = std::any_cast<mha_state<T>>(*c.cache);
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

#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bh = 0; bh < (long long)B * H; ++bh)
            {
                int b = (int)(bh / H), h = (int)(bh % H);
                const T *Pb = P + bh * S * S;
                std::vector<float> dS(S);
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

        inline float phi(float x) { return x > 0.f ? x + 1.f : std::exp(x); }
        inline float dphi(float x) { return x > 0.f ? 1.f : std::exp(x); }

        template <typename T>
        void lin_fw(ExecContext<T> &c)
        {
            auto &Q = *c.in[0];
            auto &K = *c.in[1];
            auto &V = *c.in[2];
            auto cfg = std::any_cast<lin_cfg>(*c.cache);
            const int B = cfg.B, L = cfg.L, D = cfg.D, E = cfg.E;
            auto &O = *c.out[0];
            O = TensorN::Tensor<T>({(size_t)B * L, (size_t)E});
            const T *q = Q.raw_data();
            const T *k = K.raw_data();
            const T *v = V.raw_data();
            T *o = O.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long b = 0; b < B; ++b)
            {
                std::vector<float> acc(E);
                for (int s = 0; s < L; ++s)
                {
                    const T *qs = q + ((long long)b * L + s) * D;
                    float denom = 0.f;
                    std::fill(acc.begin(), acc.end(), 0.f);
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
            auto cfg = std::any_cast<lin_cfg>(*c.cache);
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

#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long bb = 0; bb < B; ++bb)
            {
                const long long b = bb;
                std::vector<float> dnum(L * E), dden(L), dphik(L * D, 0.f);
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
                    std::vector<float> dphiq(D, 0.f);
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
    } // namespace attn

    template <typename T>
    op<T> make_dense_mha(std::string n, std::string q, std::string k, std::string v, std::string o,
                         int B, int S, int H, int Dh, bool causal = true, float scale = 0.f)
    {
        attn::mha_state<T> st;
        st.B = B; st.S = S; st.H = H; st.Dh = Dh; st.causal = causal;
        st.scale = scale != 0.f ? scale : 1.f / std::sqrt((float)Dh);
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v)}, {std::move(o)},
                              &attn::mha_fw<T>, &attn::mha_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.kind = "mha";
        return op_;
    }

    template <typename T>
    op<T> make_linear_attn(std::string n, std::string q, std::string k, std::string v, std::string o,
                           int B, int L, int D, int E, float eps = 1e-8f)
    {
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v)}, {std::move(o)},
                              &attn::lin_fw<T>, &attn::lin_bw<T>, dtype_t::Float32);
        op_.cache = attn::lin_cfg{B, L, D, E, eps};
        op_.kind = "linear_attn";
        return op_;
    }

} // namespace Tape
#endif // __TAPE_OPS_ATTENTION_H__
