#ifndef __TAPE_OPS_MOE_H__
#define __TAPE_OPS_MOE_H__
// MoE building blocks:
//   stack          : E experts' weights -> [E, ...] (bwd scatters into each)
//   grouped_linear : padded batched GEMM over experts
//                    xg:[E*nmax, D], W:[E, N, D] -> y:[E*nmax, N]
//   moe::dispatch  : host-side top-k routing -> sorted order / src rows /
//                    per-expert offsets & counts / padded nmax
// Combined with flow::gather/scatter this expresses the MoE forward used by the
// MetaModel prototype without fusing everything into one kernel.
#include "ops.hpp"

namespace Tape
{
    namespace mop
    {
        template <typename T>
        void stack_fw(ExecContext<T> &c)
        {
            const size_t E = c.in.size();
            if (E == 0) tape_fail("stack: no inputs");
            const auto sh = c.in[0]->shape();
            std::vector<size_t> osh;
            osh.reserve(sh.size() + 1);
            osh.push_back(E);
            osh.insert(osh.end(), sh.begin(), sh.end());
            const size_t per = c.in[0]->size();
            auto &y = *c.out[0];
            out_like(y, osh);
            T *d = y.raw_data();
            for (size_t e = 0; e < E; ++e)
            {
                if (c.in[e]->size() != per || c.in[e]->shape() != sh)
                    tape_fail("stack: all inputs must share one shape");
                std::copy(c.in[e]->raw_data(), c.in[e]->raw_data() + per, d + e * per);
            }
        }
        template <typename T>
        void stack_bw(ExecContext<T> &c)
        {
            const size_t E = c.in.size();
            const size_t per = c.in[0]->size();
            const T *g = c.gout[0]->raw_data();
            for (size_t e = 0; e < E; ++e)
                if (c.gin.size() > e && c.gin[e])
                {
                    T *d = c.gin[e]->raw_data();
                    for (size_t i = 0; i < per; ++i)
                        d[i] = from_num<T>(num(d[i]) + num(g[e * per + i]));
                }
        }

        struct grouped_cfg
        {
            int E = 1, nmax = 1;
        };

        // y[e*nmax+r, n] = sum_k xg[e*nmax+r, k] * W[e, n, k]
        template <typename T>
        void grouped_linear_fw(ExecContext<T> &c)
        {
            auto cfg = std::any_cast<grouped_cfg>(*c.cache);
            auto &x = *c.in[0];
            auto &W = *c.in[1];
            if (x.shape().size() != 2 || W.shape().size() != 3)
                tape_fail("grouped_linear: expected xg[E*nmax,D] and W[E,N,D]");
            const size_t D = x.shape()[1];
            const size_t Nn = W.shape()[1];
            if ((int)W.shape()[0] != cfg.E || (int)x.shape()[0] != cfg.E * cfg.nmax || W.shape()[2] != D)
                tape_fail("grouped_linear: shape/config mismatch");
            auto &y = *c.out[0];
            out_like(y, {x.shape()[0], Nn});
            const T *px = x.raw_data();
            const T *pw = W.raw_data();
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long er = 0; er < (long long)cfg.E * cfg.nmax; ++er)
            {
                const int e = (int)(er / cfg.nmax);
                const T *xr = px + (size_t)er * D;
                const T *we = pw + (size_t)e * Nn * D;
                T *yr = py + (size_t)er * Nn;
                for (size_t n = 0; n < Nn; ++n)
                {
                    const T *wn = we + n * D;
                    float acc = 0.f;
                    for (size_t d = 0; d < D; ++d) acc += num(xr[d]) * num(wn[d]);
                    yr[n] = from_num<T>(acc);
                }
            }
        }
        template <typename T>
        void grouped_linear_bw(ExecContext<T> &c)
        {
            auto cfg = std::any_cast<grouped_cfg>(*c.cache);
            auto &W = *c.in[1];
            const size_t D = c.in[0]->shape()[1];
            const size_t Nn = W.shape()[1];
            const T *px = c.in[0]->raw_data();
            const T *pw = W.raw_data();
            const T *pg = c.gout[0]->raw_data();
            T *dx = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dw = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            if (dx)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long er = 0; er < (long long)cfg.E * cfg.nmax; ++er)
                {
                    const int e = (int)(er / cfg.nmax);
                    const T *xr = px + (size_t)er * D;
                    const T *we = pw + (size_t)e * Nn * D;
                    const T *gr = pg + (size_t)er * Nn;
                    T *dr = dx + (size_t)er * D;
                    for (size_t d = 0; d < D; ++d)
                    {
                        float acc = 0.f;
                        for (size_t n = 0; n < Nn; ++n)
                            acc += num(gr[n]) * num(we[n * D + d]);
                        dr[d] = from_num<T>(num(dr[d]) + acc);
                    }
                }
            }
            if (dw)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long e = 0; e < (long long)cfg.E; ++e)
                    for (size_t n = 0; n < Nn; ++n)
                        for (size_t d = 0; d < D; ++d)
                        {
                            float a = 0.f;
                            for (int r = 0; r < cfg.nmax; ++r)
                            {
                                const size_t er = (size_t)e * cfg.nmax + (size_t)r;
                                a += num(pg[er * Nn + n]) * num(px[er * D + d]);
                            }
                            dw[((size_t)e * Nn + n) * D + d] =
                                from_num<T>(num(dw[((size_t)e * Nn + n) * D + d]) + a);
                        }
            }
        }
    } // namespace mop

    // ---- host-side MoE routing --------------------------------------------
    namespace moe
    {
        struct DispEnt
        {
            int e;
            float w;
            int64_t code;
            int64_t tok;
        };
        struct Dispatch
        {
            int N = 0, E = 0, K = 0, nmax = 0;
            std::vector<int64_t> order;     // NK entry (token*K + k) sorted by expert
            std::vector<int64_t> tok;       // token row per sorted entry
            std::vector<float> w;           // top-k weight per sorted entry
            std::vector<int32_t> src_row;   // E*nmax padded token rows
            std::vector<int32_t> eoff, ecnt;
            // Scratch (kept in the object so a persistent Dispatch can be refilled
            // without allocating): the unsorted entries and one row's top-k.
            std::vector<DispEnt> ents;
            std::vector<std::pair<float, int>> row;
        };

        // Fill `d` in place: every vector keeps its capacity, so a Dispatch that
        // lives across steps (see Tape::flow::dispatch) allocates only once.
        inline void dispatch_into(const float *probs, int N, int E, int K, Dispatch &d,
                                  int bucket = 64)
        {
            if (K <= 0 || K > E || N <= 0 || E <= 0)
                tape_fail("dispatch: invalid N/E/K");
            d.N = N; d.E = E; d.K = K;
            std::vector<DispEnt> &ents = d.ents;
            std::vector<std::pair<float, int>> &row = d.row;
            ents.clear();
            ents.reserve((size_t)N * K);
            row.resize((size_t)E);
            for (int r = 0; r < N; ++r)
            {
                for (int e = 0; e < E; ++e) row[(size_t)e] = {probs[(size_t)r * E + e], e};
                std::partial_sort(row.begin(), row.begin() + K, row.end(),
                                  [](const auto &a, const auto &b) { return a.first > b.first; });
                for (int k = 0; k < K; ++k)
                    ents.push_back(DispEnt{row[(size_t)k].second, row[(size_t)k].first,
                                           (int64_t)r * K + k, r});
            }
            std::stable_sort(ents.begin(), ents.end(),
                             [](const DispEnt &a, const DispEnt &b) { return a.e < b.e; });
            const int64_t NK = (int64_t)N * K;
            d.order.resize((size_t)NK);
            d.tok.resize((size_t)NK);
            d.w.resize((size_t)NK);
            d.ecnt.assign((size_t)E, 0);
            for (int64_t i = 0; i < NK; ++i)
            {
                d.order[(size_t)i] = ents[(size_t)i].code;
                d.tok[(size_t)i] = ents[(size_t)i].tok;
                d.w[(size_t)i] = ents[(size_t)i].w;
                d.ecnt[(size_t)ents[(size_t)i].e]++;
            }
            d.eoff.assign((size_t)E, 0);
            for (int e = 1; e < E; ++e) d.eoff[(size_t)e] = d.eoff[(size_t)e - 1] + d.ecnt[(size_t)e - 1];
            int nm = 0;
            for (int e = 0; e < E; ++e) nm = std::max(nm, d.ecnt[(size_t)e]);
            if (nm > 0)
            {
                const int q = std::max(bucket, nm / 16);
                nm = ((nm + q - 1) / q) * q;
            }
            d.nmax = std::max(1, nm);
            d.src_row.assign((size_t)E * d.nmax, 0);
            for (int e = 0; e < E; ++e)
                for (int i = 0; i < d.ecnt[(size_t)e]; ++i)
                    d.src_row[(size_t)e * d.nmax + i] = (int32_t)d.tok[(size_t)(d.eoff[(size_t)e] + i)];
        }

        inline Dispatch make_dispatch(const float *probs, int N, int E, int K, int bucket = 64)
        {
            Dispatch d;
            dispatch_into(probs, N, E, K, d, bucket);
            return d;
        }
    } // namespace moe

    // ---- factories --------------------------------------------------------
    template <typename T>
    op<T> make_stack(std::string n, std::vector<std::string> ins, std::string out)
    {
        auto o = make_op<T>(std::move(n), std::move(ins), {std::move(out)},
                            &mop::stack_fw<T>, &mop::stack_bw<T>, dtype_t::Float16);
        o.kind = "stack";
        return o;
    }
    template <typename T>
    op<T> make_grouped_linear(std::string n, std::string xg, std::string W, std::string out,
                              int E, int nmax)
    {
        auto o = make_op<T>(std::move(n), {std::move(xg), std::move(W)}, {std::move(out)},
                            &mop::grouped_linear_fw<T>, &mop::grouped_linear_bw<T>, dtype_t::Float16);
        o.cache = mop::grouped_cfg{E, nmax};
        o.kind = "grouped_linear";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_MOE_H__
