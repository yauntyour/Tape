#ifndef __TAPE_OPS_MOA_H__
#define __TAPE_OPS_MOA_H__
// ============================================================================
// ops/moa.hpp — two-stage token-wise mixture of active experts (MoA).
//
//   up_logits   = x Wg^T + bg                            [N, E]
//   up_scores   = softmax(up_logits)
//   (a, up_i)   = topk(up_scores, K);   up_w = a / (sum a + eps)
//   h           = sum_k up_w[k] * swiglu(x; up_i[k])      [N, H]
//   down_logits = h Wd^T + bd + up_logits                 [N, E]   (residual)
//   down_scores = softmax(down_logits)
//   (b, down_i) = topk(down_scores, K); down_w = b / (sum b + eps)
//   delta       = sum_k down_w[k] * (h W_e^T)             [N, D]
//   aux         = coef * [bal(up_scores, up_i) + bal(down_scores, down_i)]
//
// Stage 1 routes each token into `top_k` SwiGLU *up* projections and mixes
// their activations with the router weights; stage 2 routes that mixed
// activation into `top_k` *down* projections with an independent router whose
// logits carry the stage-1 logits as a residual.  Both routers emit a
// load-balance term (the `aux` output, scaled by bcfg->aux_scale at backward
// time like every other auxiliary loss).
//
// Inputs : x, Wg, bg, Wd, bd, then per expert (gate_up[2H, D], down[D, H]).
// Outputs: delta[N, D], aux[1].  Gradients are analytic (no autograd).
//
//   auto cfg = Tape::moa::moa_cfg{N, D, E, K, H, 0.5f * moe_coef};
//   auto [delta, aux] = Tape::flow::moa(x, {Wg, bg, Wd, bd, gu0, dn0, ...}, cfg);
// ============================================================================
#include "ops.hpp"

namespace Tape
{
    namespace moa
    {
        template <typename T>
        using tensor_t = TensorN::Tensor<T>;

        inline float aux_scale_of(const BackwardConfig *b) { return b ? b->aux_scale : 1.f; }

        struct moa_cfg
        {
            int N = 0, D = 0, E = 0, K = 0, H = 0;
            float coef = 0.f;   // 0.5 * moe_coef (per balance term)
            float eps = 1e-8f;  // top-k weight renormalisation epsilon
        };

        template <typename T>
        struct moa_state
        {
            moa_cfg cfg;
            std::vector<int32_t> up_i, down_i;      // [N*K] selected experts
            std::vector<float> up_a, down_a;        // [N*K] raw top-k values
            std::vector<float> up_w, down_w;        // [N*K] normalised weights
            std::vector<float> up_scores, down_scores; // [N*E]
            std::vector<int32_t> up_cnt, down_cnt;  // [E] assignment counts
            tensor_t<T> h;                          // [N, H] mixed up-activation
            // Sparse CUDA execution metadata (host side, built after the
            // routers run): token groups per expert for up/down stages.
            std::vector<int> up_off, up_rows, dn_off, dn_rows;
            std::vector<float> up_wts, dn_wts;
            // Scratch buffers, sized on first use and reused from then on: the
            // router logits (N*E), one token's gate/value vectors and the
            // backward's gradient accumulators.  They used to be allocated on
            // every forward/backward call.
            std::vector<float> up_logits, down_logits, u, gate, val, y;
            std::vector<float> ds_up, ds_down, dl_up, dl_down, dh, dw_down, dw_up;
            std::vector<std::pair<float, int>> topk_buf;
            void adopt(const moa_state &fresh) { cfg = fresh.cfg; }
        };

        // Stable descending top-k (ties -> lower expert id first).
        inline void moa_topk(const float *row, int E, int K, int *idx, float *val,
                             std::vector<std::pair<float, int>> &buf)
        {
            // top-k scratch rides in the state: this used to allocate an E-entry
            // vector per token per router stage.
            buf.resize((size_t)E);
            for (int e = 0; e < E; ++e) buf[(size_t)e] = {row[e], e};
            std::partial_sort(buf.begin(), buf.begin() + K, buf.end(),
                              [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            for (int k = 0; k < K; ++k)
            {
                val[k] = buf[(size_t)k].first;
                idx[k] = buf[(size_t)k].second;
            }
        }

        inline void moa_softmax_row(const float *x, float *y, int E)
        {
            float mx = -std::numeric_limits<float>::infinity();
            for (int e = 0; e < E; ++e) mx = std::max(mx, x[e]);
            float s = 0.f;
            for (int e = 0; e < E; ++e)
            {
                y[e] = std::exp(x[e] - mx);
                s += y[e];
            }
            const float inv = s > 0.f ? 1.f / s : 0.f;
            for (int e = 0; e < E; ++e) y[e] *= inv;
        }

        // ---- TokenTrace: which experts did each token use (docs/TokenTrace.md) ----
        // The CPU path keeps the raw top-k ids ([N, K] per stage); the CUDA path
        // keeps the expert-major grouping its sparse GEMMs need (off/rows/wts).
        // Both describe the same selection, so one accessor normalises them into
        // (row, expert) pairs in the op's own [N, D] row space.
        template <typename T>
        inline void moa_selection(const moa_state<T> &st, bool down,
                                  std::vector<int32_t> &rows, std::vector<int32_t> &experts)
        {
            rows.clear();
            experts.clear();
            const int N = st.cfg.N, K = st.cfg.K, E = st.cfg.E;
            const std::vector<int32_t> &ids = down ? st.down_i : st.up_i;
            if ((int)ids.size() == N * K && N > 0 && K > 0)
            {
                rows.reserve((size_t)ids.size());
                experts.reserve((size_t)ids.size());
                for (int r = 0; r < N; ++r)
                    for (int k = 0; k < K; ++k)
                    {
                        rows.push_back(r);
                        experts.push_back(ids[(size_t)r * K + (size_t)k]);
                    }
                return;
            }
            const std::vector<int> &off = down ? st.dn_off : st.up_off;
            const std::vector<int> &rws = down ? st.dn_rows : st.up_rows;
            if ((int)off.size() != E + 1) return;
            for (int e = 0; e < E; ++e)
                for (int i = off[(size_t)e]; i < off[(size_t)e + 1]; ++i)
                {
                    if (i < 0 || (size_t)i >= rws.size()) continue;
                    rows.push_back((int32_t)rws[(size_t)i]);
                    experts.push_back((int32_t)e);
                }
        }

        template <typename T>
        void moa_fw(ExecContext<T> &c)
        {
            auto st_p = std::any_cast<std::shared_ptr<moa_state<T>>>(*c.cache);
            moa_state<T> &st = *st_p;
            const moa_cfg cfg = st.cfg;
            const int N = cfg.N, D = cfg.D, E = cfg.E, K = cfg.K, H = cfg.H;
            const T *x = c.in[0]->raw_data();
            const T *gw = c.in[1]->raw_data();
            const T *gb = c.in[2]->raw_data();
            const T *dgw = c.in[3]->raw_data();
            const T *dgb = c.in[4]->raw_data();
            std::vector<const T *> guw((size_t)E), dnw((size_t)E);
            for (int e = 0; e < E; ++e)
            {
                guw[(size_t)e] = c.in[(size_t)(5 + 2 * e)]->raw_data();
                dnw[(size_t)e] = c.in[(size_t)(6 + 2 * e)]->raw_data();
            }
            auto &delta = *c.out[0];
            auto &aux = *c.out[1];
            out_like(delta, {(size_t)N, (size_t)D});
            out_like(aux, {1});

            st.up_i.assign((size_t)N * K, 0);
            st.down_i.assign((size_t)N * K, 0);
            st.up_a.assign((size_t)N * K, 0.f);
            st.down_a.assign((size_t)N * K, 0.f);
            st.up_w.assign((size_t)N * K, 0.f);
            st.down_w.assign((size_t)N * K, 0.f);
            st.up_scores.assign((size_t)N * E, 0.f);
            st.down_scores.assign((size_t)N * E, 0.f);
            st.up_cnt.assign((size_t)E, 0);
            st.down_cnt.assign((size_t)E, 0);
            out_like(st.h, {(size_t)N, (size_t)H});
            // The stages below accumulate into h (up experts add their
            // contributions), so the reused buffer has to start at zero --
            // a fresh Tensor used to come zero-initialised.
            zero_(st.h);

            st.up_logits.resize((size_t)N * E);
            st.down_logits.resize((size_t)N * E);
            st.u.resize((size_t)H);
            std::vector<float> &up_logits = st.up_logits, &down_logits = st.down_logits;
            std::vector<float> &u = st.u;
            T *h = st.h.raw_data();

            // ---- stage 1: up router -> mix of SwiGLU activations -----------
            for (int n = 0; n < N; ++n)
            {
                const T *xn = x + (size_t)n * D;
                for (int e = 0; e < E; ++e)
                {
                    const T *wn = gw + (size_t)e * D;
                    float acc = 0.f;
                    for (int d = 0; d < D; ++d) acc += num(xn[d]) * num(wn[d]);
                    up_logits[(size_t)n * E + e] = acc + num(gb[e]);
                }
                moa_softmax_row(&up_logits[(size_t)n * E], &st.up_scores[(size_t)n * E], E);
                moa_topk(&st.up_scores[(size_t)n * E], E, K, &st.up_i[(size_t)n * K],
                         &st.up_a[(size_t)n * K], st.topk_buf);
                float S = cfg.eps;
                for (int k = 0; k < K; ++k) S += st.up_a[(size_t)n * K + k];
                for (int k = 0; k < K; ++k)
                {
                    const float w = st.up_a[(size_t)n * K + k] / S;
                    st.up_w[(size_t)n * K + k] = w;
                    const int e = st.up_i[(size_t)n * K + k];
                    st.up_cnt[(size_t)e]++;
                    const T *we = guw[(size_t)e];
                    for (int hh = 0; hh < H; ++hh)
                    {
                        float gate = 0.f, val = 0.f;
                        const T *w0 = we + (size_t)hh * D;
                        const T *w1 = we + (size_t)(H + hh) * D;
                        for (int d = 0; d < D; ++d)
                        {
                            gate += num(xn[d]) * num(w0[d]);
                            val += num(xn[d]) * num(w1[d]);
                        }
                        const float sig = 1.f / (1.f + std::exp(-gate));
                        u[(size_t)hh] = gate * sig * val;
                    }
                    for (int hh = 0; hh < H; ++hh)
                        h[(size_t)n * H + hh] = from_num<T>(num(h[(size_t)n * H + hh]) +
                                                            w * u[(size_t)hh]);
                }
            }

            // ---- stage 2: down router (residual on the up logits) ----------
            for (int n = 0; n < N; ++n)
            {
                const T *hn = h + (size_t)n * H;
                for (int e = 0; e < E; ++e)
                {
                    const T *wn = dgw + (size_t)e * H;
                    float acc = 0.f;
                    for (int hh = 0; hh < H; ++hh) acc += num(hn[hh]) * num(wn[hh]);
                    down_logits[(size_t)n * E + e] =
                        acc + num(dgb[e]) + up_logits[(size_t)n * E + e];
                }
                moa_softmax_row(&down_logits[(size_t)n * E], &st.down_scores[(size_t)n * E], E);
                moa_topk(&st.down_scores[(size_t)n * E], E, K, &st.down_i[(size_t)n * K],
                         &st.down_a[(size_t)n * K], st.topk_buf);
                float S = cfg.eps;
                for (int k = 0; k < K; ++k) S += st.down_a[(size_t)n * K + k];
                T *dn_out = delta.raw_data() + (size_t)n * D;
                for (int d = 0; d < D; ++d) dn_out[d] = T(0);
                for (int k = 0; k < K; ++k)
                {
                    const float w = st.down_a[(size_t)n * K + k] / S;
                    st.down_w[(size_t)n * K + k] = w;
                    const int e = st.down_i[(size_t)n * K + k];
                    st.down_cnt[(size_t)e]++;
                    const T *we = dnw[(size_t)e];
                    for (int d = 0; d < D; ++d)
                    {
                        const T *wr = we + (size_t)d * H;
                        float acc = 0.f;
                        for (int hh = 0; hh < H; ++hh) acc += num(hn[hh]) * num(wr[hh]);
                        dn_out[d] = from_num<T>(num(dn_out[d]) + w * acc);
                    }
                }
            }

            // ---- auxiliary balance loss over both routers -------------------
            const float nk = (float)N * (float)K;
            double bal = 0.0;
            for (int pass = 0; pass < 2; ++pass)
            {
                const std::vector<float> &sc = pass == 0 ? st.up_scores : st.down_scores;
                const std::vector<int32_t> &cnt = pass == 0 ? st.up_cnt : st.down_cnt;
                for (int e = 0; e < E; ++e)
                {
                    if (cnt[(size_t)e] == 0) continue;
                    double colsum = 0.0;
                    for (int n = 0; n < N; ++n) colsum += sc[(size_t)n * E + e];
                    bal += (double)cfg.coef * (double)cnt[(size_t)e] / (double)nk *
                           (colsum / (double)N);
                }
            }
            aux[0] = from_num<T>((float)((double)E * bal));
        }

        template <typename T>
        void moa_bw(ExecContext<T> &c)
        {
            auto st_p = std::any_cast<std::shared_ptr<moa_state<T>>>(*c.cache);
            moa_state<T> &st = *st_p;
            const moa_cfg cfg = st.cfg;
            const int N = cfg.N, D = cfg.D, E = cfg.E, K = cfg.K, H = cfg.H;
            const T *x = c.in[0]->raw_data();
            const T *gw = c.in[1]->raw_data();
            const T *dgw = c.in[3]->raw_data();
            const T *h = st.h.raw_data();
            const T *G = c.gout[0]->raw_data();
            const float ag = num(c.gout[1]->raw_data()[0]) * aux_scale_of(c.bcfg);

            T *dx = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *d_gw = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *d_gb = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            T *d_dgw = (c.gin.size() > 3 && c.gin[3]) ? c.gin[3]->raw_data() : nullptr;
            T *d_dgb = (c.gin.size() > 4 && c.gin[4]) ? c.gin[4]->raw_data() : nullptr;
            std::vector<T *> d_guw((size_t)E, nullptr), d_dnw((size_t)E, nullptr);
            std::vector<const T *> guw((size_t)E), dnw((size_t)E);
            for (int e = 0; e < E; ++e)
            {
                guw[(size_t)e] = c.in[(size_t)(5 + 2 * e)]->raw_data();
                dnw[(size_t)e] = c.in[(size_t)(6 + 2 * e)]->raw_data();
                d_guw[(size_t)e] = c.gin[(size_t)(5 + 2 * e)]->raw_data();
                d_dnw[(size_t)e] = c.gin[(size_t)(6 + 2 * e)]->raw_data();
            }

            std::vector<float> &ds_up = st.ds_up, &ds_down = st.ds_down;
            std::vector<float> &dl_up = st.dl_up, &dl_down = st.dl_down;
            std::vector<float> &dh = st.dh, &dw_down = st.dw_down, &dw_up = st.dw_up;
            std::vector<float> &y = st.y, &u = st.u, &gate = st.gate, &val = st.val;
            ds_up.assign((size_t)N * E, 0.f);
            ds_down.assign((size_t)N * E, 0.f);
            dl_up.assign((size_t)N * E, 0.f);
            dl_down.assign((size_t)N * E, 0.f);
            dh.assign((size_t)N * H, 0.f);
            dw_down.assign((size_t)N * K, 0.f);
            dw_up.assign((size_t)N * K, 0.f);
            y.resize((size_t)D);
            u.resize((size_t)H);
            gate.resize((size_t)H);
            val.resize((size_t)H);

            // ---- (1) auxiliary balance loss into both routers' scores -------
            if (ag != 0.f)
            {
                const float nk = (float)N * (float)K;
                const float k_up = ag * cfg.coef * (float)E / (float)N;
                for (int e = 0; e < E; ++e)
                {
                    const float fu = (float)st.up_cnt[(size_t)e] / nk;
                    const float fd = (float)st.down_cnt[(size_t)e] / nk;
                    if (fu == 0.f && fd == 0.f) continue;
                    for (int n = 0; n < N; ++n)
                    {
                        ds_up[(size_t)n * E + e] += k_up * fu;
                        ds_down[(size_t)n * E + e] += k_up * fd;
                    }
                }
            }

            // ---- (2) delta path: down experts, dh, d(down weights) ----------
            for (int n = 0; n < N; ++n)
            {
                const T *hn = h + (size_t)n * H;
                const T *gn = G + (size_t)n * D;
                for (int k = 0; k < K; ++k)
                {
                    const int e = st.down_i[(size_t)n * K + k];
                    const float w = st.down_w[(size_t)n * K + k];
                    const T *we = dnw[(size_t)e];
                    for (int d = 0; d < D; ++d)
                    {
                        const T *wr = we + (size_t)d * H;
                        float acc = 0.f;
                        for (int hh = 0; hh < H; ++hh) acc += num(hn[hh]) * num(wr[hh]);
                        y[(size_t)d] = acc;
                    }
                    float gdot = 0.f;
                    for (int d = 0; d < D; ++d) gdot += num(gn[d]) * y[(size_t)d];
                    dw_down[(size_t)n * K + k] = gdot;
                    T *dwe = d_dnw[(size_t)e];
                    for (int d = 0; d < D; ++d)
                    {
                        const float gd = num(gn[d]);
                        T *dwr = dwe + (size_t)d * H;
                        for (int hh = 0; hh < H; ++hh)
                            dwr[hh] = from_num<T>(num(dwr[hh]) + w * gd * num(hn[hh]));
                    }
                    for (int hh = 0; hh < H; ++hh)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < D; ++d) acc += num(gn[d]) * num(we[(size_t)d * H + hh]);
                        dh[(size_t)n * H + hh] += w * acc;
                    }
                }
            }

            // ---- (3) top-k renormalisation adjoint of the down router ------
            for (int n = 0; n < N; ++n)
            {
                float S = cfg.eps, sad = 0.f;
                for (int k = 0; k < K; ++k)
                {
                    S += st.down_a[(size_t)n * K + k];
                    sad += st.down_a[(size_t)n * K + k] * dw_down[(size_t)n * K + k];
                }
                const float inv = 1.f / S, c2 = sad * inv * inv;
                for (int k = 0; k < K; ++k)
                {
                    const int e = st.down_i[(size_t)n * K + k];
                    ds_down[(size_t)n * E + e] += dw_down[(size_t)n * K + k] * inv - c2;
                }
            }

            // ---- (4) softmax adjoint of the down router --------------------
            for (int n = 0; n < N; ++n)
            {
                const float *s = &st.down_scores[(size_t)n * E];
                const float *ds = &ds_down[(size_t)n * E];
                float dot = 0.f;
                for (int e = 0; e < E; ++e) dot += s[e] * ds[e];
                for (int e = 0; e < E; ++e) dl_down[(size_t)n * E + e] = s[e] * (ds[e] - dot);
            }

            // ---- (5) down gate weights / bias and the residual to up logits -
            for (int e = 0; e < E; ++e)
            {
                float bias = 0.f;
                for (int n = 0; n < N; ++n)
                {
                    const float g = dl_down[(size_t)n * E + e];
                    if (g == 0.f) continue;
                    bias += g;
                    const T *hn = h + (size_t)n * H;
                    if (d_dgw)
                    {
                        T *dwr = d_dgw + (size_t)e * H;
                        for (int hh = 0; hh < H; ++hh)
                            dwr[hh] = from_num<T>(num(dwr[hh]) + g * num(hn[hh]));
                    }
                    for (int hh = 0; hh < H; ++hh)
                        dh[(size_t)n * H + hh] += g * num(dgw[(size_t)e * H + hh]);
                    dl_up[(size_t)n * E + e] += g;
                }
                if (d_dgb) d_dgb[(size_t)e] = from_num<T>(num(d_dgb[(size_t)e]) + bias);
            }

            // ---- (6) up path: expert gate/up weights and dx -----------------
            for (int n = 0; n < N; ++n)
            {
                const T *xn = x + (size_t)n * D;
                const float *dhn = &dh[(size_t)n * H];
                for (int k = 0; k < K; ++k)
                {
                    const int e = st.up_i[(size_t)n * K + k];
                    const float w = st.up_w[(size_t)n * K + k];
                    const T *we = guw[(size_t)e];
                    for (int hh = 0; hh < H; ++hh)
                    {
                        const T *w0 = we + (size_t)hh * D;
                        const T *w1 = we + (size_t)(H + hh) * D;
                        float gt = 0.f, vl = 0.f;
                        for (int d = 0; d < D; ++d)
                        {
                            gt += num(xn[d]) * num(w0[d]);
                            vl += num(xn[d]) * num(w1[d]);
                        }
                        gate[(size_t)hh] = gt;
                        val[(size_t)hh] = vl;
                        const float sig = 1.f / (1.f + std::exp(-gt));
                        u[(size_t)hh] = gt * sig * vl;
                    }
                    float dacc = 0.f;
                    for (int hh = 0; hh < H; ++hh) dacc += dhn[hh] * u[(size_t)hh];
                    dw_up[(size_t)n * K + k] = dacc;
                    T *dwe = d_guw[(size_t)e];
                    for (int hh = 0; hh < H; ++hh)
                    {
                        const float du = w * dhn[hh];
                        if (du == 0.f) continue;
                        const float gt = gate[(size_t)hh];
                        const float sig = 1.f / (1.f + std::exp(-gt));
                        const float dsig = sig * (1.f + gt - gt * sig);
                        const float a0 = du * val[(size_t)hh] * dsig;
                        const float a1 = du * gt * sig;
                        T *dw0 = dwe + (size_t)hh * D;
                        T *dw1 = dwe + (size_t)(H + hh) * D;
                        const T *w0 = we + (size_t)hh * D;
                        const T *w1 = we + (size_t)(H + hh) * D;
                        T *dxn = dx ? dx + (size_t)n * D : nullptr;
                        for (int d = 0; d < D; ++d)
                        {
                            dw0[d] = from_num<T>(num(dw0[d]) + a0 * num(xn[d]));
                            dw1[d] = from_num<T>(num(dw1[d]) + a1 * num(xn[d]));
                            if (dxn)
                                dxn[d] = from_num<T>(num(dxn[d]) + a0 * num(w0[d]) + a1 * num(w1[d]));
                        }
                    }
                }
            }

            // ---- (7) top-k renormalisation adjoint of the up router --------
            for (int n = 0; n < N; ++n)
            {
                float S = cfg.eps, sad = 0.f;
                for (int k = 0; k < K; ++k)
                {
                    S += st.up_a[(size_t)n * K + k];
                    sad += st.up_a[(size_t)n * K + k] * dw_up[(size_t)n * K + k];
                }
                const float inv = 1.f / S, c2 = sad * inv * inv;
                for (int k = 0; k < K; ++k)
                {
                    const int e = st.up_i[(size_t)n * K + k];
                    ds_up[(size_t)n * E + e] += dw_up[(size_t)n * K + k] * inv - c2;
                }
            }

            // ---- (8) softmax adjoint of the up router ----------------------
            for (int n = 0; n < N; ++n)
            {
                const float *s = &st.up_scores[(size_t)n * E];
                const float *ds = &ds_up[(size_t)n * E];
                float dot = 0.f;
                for (int e = 0; e < E; ++e) dot += s[e] * ds[e];
                for (int e = 0; e < E; ++e) dl_up[(size_t)n * E + e] += s[e] * (ds[e] - dot);
            }

            // ---- (9) up gate weights / bias and dx -------------------------
            for (int e = 0; e < E; ++e)
            {
                float bias = 0.f;
                for (int n = 0; n < N; ++n)
                {
                    const float g = dl_up[(size_t)n * E + e];
                    if (g == 0.f) continue;
                    bias += g;
                    const T *xn = x + (size_t)n * D;
                    if (d_gw)
                    {
                        T *dwr = d_gw + (size_t)e * D;
                        for (int d = 0; d < D; ++d)
                            dwr[d] = from_num<T>(num(dwr[d]) + g * num(xn[d]));
                    }
                    if (dx)
                    {
                        T *dxn = dx + (size_t)n * D;
                        for (int d = 0; d < D; ++d)
                            dxn[d] = from_num<T>(num(dxn[d]) + g * num(gw[(size_t)e * D + d]));
                    }
                }
                if (d_gb) d_gb[(size_t)e] = from_num<T>(num(d_gb[(size_t)e]) + bias);
            }
        }

        template <typename T>
        op<T> make_moa(std::string n, std::string x, const std::vector<std::string> &params,
                       std::string delta, std::string aux, const moa_cfg &cfg)
        {
            std::vector<std::string> ins;
            ins.reserve(1 + params.size());
            ins.push_back(std::move(x));
            for (auto &p : params) ins.push_back(p);
            auto st = std::make_shared<moa_state<T>>();
            st->cfg = cfg;
            auto o = make_op<T>(std::move(n), std::move(ins), {std::move(delta), std::move(aux)},
                                &moa_fw<T>, &moa_bw<T>, dtype_t::Float32);
            o.cache = std::move(st);
            o.adopt = &adopt_ptr_state<moa::moa_state<T>>;
            o.kind = "moa";
            return o;
        }
    } // namespace moa

    using moa::make_moa;

} // namespace Tape
#endif // __TAPE_OPS_MOA_H__
