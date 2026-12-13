#ifndef __TAPE_OPS_NORM_H__
#define __TAPE_OPS_NORM_H__
// Normalization: LayerNorm (gamma,beta) and RMSNorm (w or 1+w).
// Source math: CXX-GPT LayerNorm fwd/bwd (biased variance), MetaModel
// op_rmsnorm (xhat saved, dot = mean(dy·w·xhat)), CXX-Model-Inference
// rms_norm_1pw / rms_norm.
#include "ops.hpp"

namespace Tape
{
    namespace nrm
    {
        template <typename T>
        void layernorm_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &g = *c.in[1];
            const bool has_b = c.in.size() > 2 && c.in[2];
            float eps = std::any_cast<float>(*c.cache);
            auto sh = x.shape();
            const size_t D = sh.back();
            size_t rows = 1;
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>(sh);
            const T *px = x.raw_data();
            const T *pg = g.raw_data();
            const T *pb = has_b ? c.in[2]->raw_data() : nullptr;
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *p = px + r * D;
                T *o = py + r * D;
                float mean = 0.f;
                for (size_t i = 0; i < D; ++i) mean += num(p[i]);
                mean /= (float)D;
                float var = 0.f;
                for (size_t i = 0; i < D; ++i)
                {
                    float d = num(p[i]) - mean;
                    var += d * d;
                }
                var /= (float)D;
                float rstd = 1.f / std::sqrt(var + eps);
                for (size_t i = 0; i < D; ++i)
                {
                    float xhat = (num(p[i]) - mean) * rstd;
                    float v = xhat * num(pg[i]);
                    if (has_b) v += num(pb[i]);
                    o[i] = from_num<T>(v);
                }
            }
        }

        template <typename T>
        void layernorm_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &g = *c.in[1];
            float eps = std::any_cast<float>(*c.cache);
            auto sh = x.shape();
            const size_t D = sh.back();
            size_t rows = 1;
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            const T *px = x.raw_data();
            const T *pg = g.raw_data();
            const T *pd = c.gout[0]->raw_data();
            T *dx = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dg = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *db = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            for (size_t r = 0; r < rows; ++r)
            {
                const T *p = px + r * D;
                const T *d = pd + r * D;
                float mean = 0.f;
                for (size_t i = 0; i < D; ++i) mean += num(p[i]);
                mean /= (float)D;
                float var = 0.f;
                for (size_t i = 0; i < D; ++i)
                {
                    float t = num(p[i]) - mean;
                    var += t * t;
                }
                var /= (float)D;
                float rstd = 1.f / std::sqrt(var + eps);
                float a1 = 0.f, a2 = 0.f;
                for (size_t i = 0; i < D; ++i)
                {
                    float xhat = (num(p[i]) - mean) * rstd;
                    float dxhat = num(d[i]) * num(pg[i]);
                    a1 += dxhat;
                    a2 += dxhat * xhat;
                    if (dg) dg[i] = from_num<T>(num(dg[i]) + num(d[i]) * xhat);
                    if (db) db[i] = from_num<T>(num(db[i]) + num(d[i]));
                }
                if (dx)
                {
                    T *gx = dx + r * D;
                    for (size_t i = 0; i < D; ++i)
                    {
                        float xhat = (num(p[i]) - mean) * rstd;
                        float dxhat = num(d[i]) * num(pg[i]);
                        float v = rstd * (dxhat - (a2 * xhat + a1) / (float)D);
                        gx[i] = from_num<T>(num(gx[i]) + v);
                    }
                }
            }
        }

        // y = x * rstd * w   (w or 1+w)
        template <typename T>
        void rmsnorm_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &w = *c.in[1];
            auto cfg = std::any_cast<std::pair<float, bool>>(*c.cache);
            float eps = cfg.first;
            bool one_plus = cfg.second;
            auto sh = x.shape();
            const size_t D = sh.back();
            size_t rows = 1;
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>(sh);
            const T *px = x.raw_data();
            const T *pw = w.raw_data();
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *p = px + r * D;
                T *o = py + r * D;
                float s = 0.f;
                for (size_t i = 0; i < D; ++i) s += num(p[i]) * num(p[i]);
                s /= (float)D;
                float rstd = 1.f / std::sqrt(s + eps);
                for (size_t i = 0; i < D; ++i)
                {
                    float wi = num(pw[i]) + (one_plus ? 1.f : 0.f);
                    o[i] = from_num<T>(num(p[i]) * rstd * wi);
                }
            }
        }

        template <typename T>
        void rmsnorm_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &w = *c.in[1];
            auto cfg = std::any_cast<std::pair<float, bool>>(*c.cache);
            float eps = cfg.first;
            bool one_plus = cfg.second;
            auto sh = x.shape();
            const size_t D = sh.back();
            size_t rows = 1;
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            const T *px = x.raw_data();
            const T *pw = w.raw_data();
            const T *pd = c.gout[0]->raw_data();
            T *dx = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dw = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            for (size_t r = 0; r < rows; ++r)
            {
                const T *p = px + r * D;
                const T *d = pd + r * D;
                float s = 0.f;
                for (size_t i = 0; i < D; ++i) s += num(p[i]) * num(p[i]);
                s /= (float)D;
                float rstd = 1.f / std::sqrt(s + eps);
                float dot = 0.f;
                for (size_t i = 0; i < D; ++i)
                {
                    float wi = num(pw[i]) + (one_plus ? 1.f : 0.f);
                    dot += num(d[i]) * wi * num(p[i]);
                }
                if (dw)
                {
                    for (size_t i = 0; i < D; ++i)
                        dw[i] = from_num<T>(num(dw[i]) + num(d[i]) * num(p[i]) * rstd);
                }
                if (dx)
                {
                    T *gx = dx + r * D;
                    float c2 = rstd * rstd * rstd / (float)D;
                    for (size_t i = 0; i < D; ++i)
                    {
                        float wi = num(pw[i]) + (one_plus ? 1.f : 0.f);
                        float v = num(d[i]) * rstd * wi - c2 * num(p[i]) * dot;
                        gx[i] = from_num<T>(num(gx[i]) + v);
                    }
                }
            }
        }
    } // namespace nrm

    template <typename T>
    op<T> make_layernorm(std::string n, std::string x, std::string g, std::string b,
                         std::string y, float eps = 1e-5f)
    {
        auto o = make_op<T>(std::move(n), {std::move(x), std::move(g), std::move(b)}, {std::move(y)},
                            &nrm::layernorm_fw<T>, &nrm::layernorm_bw<T>, dtype_t::Float32);
        o.cache = eps;
        o.kind = "layernorm";
        return o;
    }
    template <typename T>
    op<T> make_layernorm_nobeta(std::string n, std::string x, std::string g, std::string y, float eps = 1e-5f)
    {
        auto o = make_op<T>(std::move(n), {std::move(x), std::move(g)}, {std::move(y)},
                            &nrm::layernorm_fw<T>, &nrm::layernorm_bw<T>, dtype_t::Float32);
        o.cache = eps;
        o.kind = "layernorm";
        return o;
    }
    template <typename T>
    op<T> make_rmsnorm(std::string n, std::string x, std::string w, std::string y,
                       float eps = 1e-6f, bool one_plus_w = false)
    {
        auto o = make_op<T>(std::move(n), {std::move(x), std::move(w)}, {std::move(y)},
                            &nrm::rmsnorm_fw<T>, &nrm::rmsnorm_bw<T>, dtype_t::Float32);
        o.cache = std::pair<float, bool>{eps, one_plus_w};
        o.kind = "rmsnorm";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_NORM_H__
