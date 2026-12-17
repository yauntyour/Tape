#ifndef __TAPE_OPS_ROUTE_H__
#define __TAPE_OPS_ROUTE_H__
// ============================================================================
// ops/route.hpp — inter-layer routing / gating primitives.
//
// A layer router needs a handful of tiny shapes that the rest of the operator
// set does not cover: it scores *sequences* from a full-sequence latent
// summary, gates the chosen layer per sequence, and keeps a load-balance term
// over the layers that are still available.  All F32-compute.
//
//   split_qkv       [rows, 3D]  -> q,k,v [rows, D]     fused qkv projection
//   row_scale       [rows, D] * g[rows] -> y           per-sequence gate
//   scalar_scale    x * s[1] -> y                      learnable branch scale
//   take_col        [rows, C] + idx -> [rows, 1]       router's picked weight
//   summary         [B*L, D] -> [B, D]                 mean or last position
//   router_balance  scores[B, N] -> [1]                history-weighted balance
//                                                      loss (aux_scale aware)
// ============================================================================
#include "ops.hpp"

namespace Tape
{
    namespace rt
    {
        template <typename T>
        using tensor_t = TensorN::Tensor<T>;

        inline float aux_scale_of(const BackwardConfig *b) { return b ? b->aux_scale : 1.f; }

        // ====================================================================
        // split_qkv : [rows, 3*D] -> three [rows, D] views of the fused qkv
        // projection.  PyTorch stores q/k/v as one (3, D) view; the graph needs
        // them separately (rope / attention do not accept the fused layout).
        // ====================================================================
        template <typename T>
        void split3_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const size_t rows = x.shape()[0], D3 = x.shape()[1], D = D3 / 3;
            const T *px = x.raw_data();
            for (int p = 0; p < 3; ++p)
            {
                auto &y = *c.out[(size_t)p];
                out_like(y, {rows, D});
                T *py = y.raw_data();
                for (size_t r = 0; r < rows; ++r)
                    std::copy(px + r * D3 + (size_t)p * D, px + r * D3 + (size_t)p * D + D,
                              py + r * D);
            }
        }
        template <typename T>
        void split3_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &x = *c.in[0];
            const size_t rows = x.shape()[0], D3 = x.shape()[1], D = D3 / 3;
            T *dx = c.gin[0]->raw_data();
            for (int p = 0; p < 3; ++p)
            {
                if ((size_t)p >= c.gout.size() || !c.gout[(size_t)p]) continue;
                const T *g = c.gout[(size_t)p]->raw_data();
                for (size_t r = 0; r < rows; ++r)
                    for (size_t d = 0; d < D; ++d)
                    {
                        T *dst = dx + r * D3 + (size_t)p * D + d;
                        *dst = from_num<T>(num(*dst) + num(g[r * D + d]));
                    }
            }
        }
        template <typename T>
        op<T> make_split_qkv(std::string n, std::string x, std::string q, std::string k,
                             std::string v)
        {
            auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(q), std::move(k), std::move(v)},
                                &split3_fw<T>, &split3_bw<T>, dtype_t::Float16);
            o.kind = "split_qkv";
            return o;
        }

        // ====================================================================
        // row_scale : y[r, d] = g[r] * x[r, d]   (inter-layer router gate)
        //   dg[r] = sum_d gout[r,d] * x[r,d]
        // ====================================================================
        template <typename T>
        void row_scale_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &g = *c.in[1];
            const size_t D = x.shape().back();
            const size_t rows = x.size() / D;
            auto &y = *c.out[0];
            out_like(y, x.shape());
            const T *px = x.raw_data();
            const T *pg = g.raw_data();
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
                for (size_t d = 0; d < D; ++d)
                    py[r * D + d] = from_num<T>(num(pg[r]) * num(px[r * D + d]));
        }
        template <typename T>
        void row_scale_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const size_t D = x.shape().back();
            const size_t rows = x.size() / D;
            const T *px = x.raw_data();
            const T *pg = c.in[1]->raw_data();
            const T *g = c.gout[0]->raw_data();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dx = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long r = 0; r < (long long)rows; ++r)
                    for (size_t d = 0; d < D; ++d)
                        dx[r * D + d] = from_num<T>(num(dx[r * D + d]) + num(pg[r]) * num(g[r * D + d]));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *dg = c.gin[1]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long r = 0; r < (long long)rows; ++r)
                {
                    float acc = 0.f;
                    for (size_t d = 0; d < D; ++d) acc += num(g[r * D + d]) * num(px[r * D + d]);
                    dg[r] = from_num<T>(num(dg[r]) + acc);
                }
            }
        }
        template <typename T>
        op<T> make_row_scale(std::string n, std::string x, std::string g, std::string y)
        {
            auto o = make_op<T>(std::move(n), {std::move(x), std::move(g)}, {std::move(y)},
                                &row_scale_fw<T>, &row_scale_bw<T>, dtype_t::Float32);
            o.kind = "row_scale";
            return o;
        }

        // ====================================================================
        // scalar_scale : y = s[0] * x   (learnable final-FFN scale parameter)
        // ====================================================================
        template <typename T>
        void scalar_scale_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const float s = num(c.in[1]->raw_data()[0]);
            auto &y = *c.out[0];
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i) py[i] = from_num<T>(s * num(px[i]));
        }
        template <typename T>
        void scalar_scale_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const float s = num(c.in[1]->raw_data()[0]);
            const T *g = c.gout[0]->raw_data();
            const long long n = (long long)x.size();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dx = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i)
                    dx[i] = from_num<T>(num(dx[i]) + s * num(g[i]));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                const T *px = x.raw_data();
                float acc = 0.f;
#pragma omp parallel for if (omp_ok()) reduction(+ : acc) schedule(static)
                for (long long i = 0; i < n; ++i) acc += num(g[i]) * num(px[i]);
                T *ds = c.gin[1]->raw_data();
                ds[0] = from_num<T>(num(ds[0]) + acc);
            }
        }
        template <typename T>
        op<T> make_scalar_scale(std::string n, std::string x, std::string s, std::string y)
        {
            auto o = make_op<T>(std::move(n), {std::move(x), std::move(s)}, {std::move(y)},
                                &scalar_scale_fw<T>, &scalar_scale_bw<T>, dtype_t::Float32);
            o.kind = "scalar_scale";
            return o;
        }

        // ====================================================================
        // take_col : y[r] = x[r, idx[r]]   (router's selected probability, the
        // MetaModel gate `selected_weight`).  Backward scatters into that column.
        // ====================================================================
        template <typename T>
        void take_col_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const auto &idx = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t C = x.shape().back();
            const size_t rows = idx.size();
            auto &y = *c.out[0];
            out_like(y, {rows, (size_t)1});
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (size_t r = 0; r < rows; ++r) py[r] = px[r * C + (size_t)idx[r]];
        }
        template <typename T>
        void take_col_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const auto &idx = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t C = c.in[0]->shape().back();
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t r = 0; r < idx.size(); ++r)
            {
                T *dst = dx + r * C + (size_t)idx[r];
                *dst = from_num<T>(num(*dst) + num(g[r]));
            }
        }
        template <typename T>
        op<T> make_take_col(std::string n, std::string x, std::string y, std::vector<int64_t> idx)
        {
            auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                                &take_col_fw<T>, &take_col_bw<T>, dtype_t::Float32);
            o.cache = std::move(idx);
            o.kind = "take_col";
            return o;
        }

        // ====================================================================
        // summary : [B*L, D] -> [B, D], mean over the sequence (or its last
        // position when `mean` is false).  This is the layer router's latent
        // input: MoL picks the layers of an R block once per sequence, so the
        // decision has to summarise the whole sequence -- a single position (the
        // last one) cannot stand in for it.
        // ====================================================================
        struct summary_cfg
        {
            int B = 1, L = 1;
            bool mean = true; // false: take the last position instead of averaging
        };
        template <typename T>
        void summary_fw(ExecContext<T> &c)
        {
            auto cfg = std::any_cast<summary_cfg>(*c.cache);
            auto &x = *c.in[0];
            const size_t D = x.shape().back();
            auto &y = *c.out[0];
            out_like(y, {(size_t)cfg.B, D});
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (int b = 0; b < cfg.B; ++b)
            {
                T *o = py + (size_t)b * D;
                if (!cfg.mean)
                {
                    const T *src = px + ((size_t)b * cfg.L + (size_t)(cfg.L - 1)) * D;
                    for (size_t d = 0; d < D; ++d) o[d] = src[d];
                    continue;
                }
                for (size_t d = 0; d < D; ++d) o[d] = T(0);
                for (int l = 0; l < cfg.L; ++l)
                {
                    const T *src = px + ((size_t)b * cfg.L + (size_t)l) * D;
                    for (size_t d = 0; d < D; ++d) o[d] = from_num<T>(num(o[d]) + num(src[d]));
                }
                for (size_t d = 0; d < D; ++d) o[d] = from_num<T>(num(o[d]) / (float)cfg.L);
            }
        }
        template <typename T>
        void summary_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto cfg = std::any_cast<summary_cfg>(*c.cache);
            const size_t D = c.in[0]->shape().back();
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (int b = 0; b < cfg.B; ++b)
            {
                const T *gb = g + (size_t)b * D;
                for (int l = 0; l < cfg.L; ++l)
                {
                    if (!cfg.mean && l != cfg.L - 1) continue;
                    T *dst = dx + ((size_t)b * cfg.L + (size_t)l) * D;
                    for (size_t d = 0; d < D; ++d)
                        dst[d] = from_num<T>(
                            num(dst[d]) + (cfg.mean ? num(gb[d]) / (float)cfg.L : num(gb[d])));
                }
            }
        }
        template <typename T>
        op<T> make_summary(std::string n, std::string x, std::string y, int B, int L,
                           bool mean = true)
        {
            auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                                &summary_fw<T>, &summary_bw<T>, dtype_t::Float32);
            o.cache = summary_cfg{B, L, mean};
            o.kind = "summary";
            return o;
        }

        // ====================================================================
        // router_balance : inter-layer load-balance term of MetaModel
        //   loss = scale * sum_j hw[j] * (mean_b scores[b, j] - target[j])^2
        // `target` is the uniform distribution over the layers still available at
        // this position, `hw` the history-derived weight, `scale` = |block|^2.
        // The final 1/terms and layer_balance_coef are applied by a scale op.
        // ====================================================================
        struct router_balance_cfg
        {
            std::vector<float> target, hw;
            float scale = 1.f;
        };
        template <typename T>
        void router_balance_fw(ExecContext<T> &c)
        {
            const auto &cfg = std::any_cast<const router_balance_cfg &>(*c.cache);
            auto &s = *c.in[0];
            const size_t B = s.shape()[0], G = s.shape()[1];
            auto &y = *c.out[0];
            out_like(y, {1});
            const T *p = s.raw_data();
            double acc = 0.0;
            for (size_t j = 0; j < G; ++j)
            {
                double colsum = 0.0;
                for (size_t b = 0; b < B; ++b) colsum += num(p[b * G + j]);
                const double mean = colsum / (double)B;
                const double d = mean - (double)cfg.target[j];
                acc += (double)cfg.hw[j] * d * d;
            }
            y[0] = from_num<T>((float)((double)cfg.scale * acc));
        }
        template <typename T>
        void router_balance_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const auto &cfg = std::any_cast<const router_balance_cfg &>(*c.cache);
            auto &s = *c.in[0];
            const size_t B = s.shape()[0], G = s.shape()[1];
            const float g = num(c.gout[0]->raw_data()[0]) * aux_scale_of(c.bcfg) * cfg.scale;
            const T *p = s.raw_data();
            T *ds = c.gin[0]->raw_data();
            for (size_t j = 0; j < G; ++j)
            {
                if (cfg.hw[j] == 0.f) continue;
                double colsum = 0.0;
                for (size_t b = 0; b < B; ++b) colsum += num(p[b * G + j]);
                const double mean = colsum / (double)B;
                const float k = g * cfg.hw[j] * 2.f * (float)(mean - (double)cfg.target[j]) / (float)B;
                for (size_t b = 0; b < B; ++b)
                {
                    T *dst = ds + b * G + j;
                    *dst = from_num<T>(num(*dst) + k);
                }
            }
        }
        template <typename T>
        op<T> make_router_balance(std::string n, std::string scores, std::string y,
                                  std::vector<float> target, std::vector<float> hw, float scale)
        {
            auto o = make_op<T>(std::move(n), {std::move(scores)}, {std::move(y)},
                                &router_balance_fw<T>, &router_balance_bw<T>, dtype_t::Float32);
            o.cache = router_balance_cfg{std::move(target), std::move(hw), scale};
            o.kind = "router_balance";
            return o;
        }
    } // namespace rt

    // Engine-facing operator names, following the make_linear / make_gather
    // convention (kernels live in Tape::rt).
    using rt::make_row_scale;
    using rt::make_router_balance;
    using rt::make_scalar_scale;
    using rt::make_split_qkv;
    using rt::make_summary;
    using rt::make_take_col;

} // namespace Tape
#endif // __TAPE_OPS_ROUTE_H__
