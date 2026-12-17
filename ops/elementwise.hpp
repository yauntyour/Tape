#ifndef __TAPE_OPS_ELEMENTWISE_H__
#define __TAPE_OPS_ELEMENTWISE_H__
// Element-wise operators: binary (add/sub/mul/div), scalar (scale/add_scale),
// clamp, fuse-free activations (relu, leaky_relu, elu, elu+1 "phi", sigmoid,
// tanh, gelu-tanh, gelu-erf, silu), fused SwiGLU and row-wise L2 norm.
//
// Sources unified from CXX-GPT (gelu_deriv, softmax_bwd, silu), CXX-Model-
// Inference (silu/gelu_tanh/gelu_exact, sigmoid_mul, swiglu) and MetaModel
// (op_add/sub/mul/scale/clamp/silu/sigmoid/tanh, mm_elu, mm_l2norm_rows).
#include "ops.hpp"

namespace Tape
{
    namespace ew
    {
        // ---- binary functors -------------------------------------------------
        template <typename T>
        struct add_f
        {
            static float f(float a, float b) { return a + b; }
            static float da(float, float) { return 1.f; }
            static float db(float, float) { return 1.f; }
        };
        template <typename T>
        struct sub_f
        {
            static float f(float a, float b) { return a - b; }
            static float da(float, float) { return 1.f; }
            static float db(float, float) { return -1.f; }
        };
        template <typename T>
        struct mul_f
        {
            static float f(float a, float b) { return a * b; }
            static float da(float, float b) { return b; }
            static float db(float a, float) { return a; }
        };
        template <typename T>
        struct div_f
        {
            static float f(float a, float b) { return a / b; }
            static float da(float, float b) { return 1.f / b; }
            static float db(float a, float b) { return -a / (b * b); }
        };

        // ---- unary functors: f(x), df(x, y) --------------------------------
        template <typename T>
        struct relu_f
        {
            static float f(float x) { return x > 0.f ? x : 0.f; }
            static float df(float x, float) { return x > 0.f ? 1.f : 0.f; }
        };
        template <typename T>
        struct lrelu_f
        {
            static constexpr float a = 0.01f;
            static float f(float x) { return x > 0.f ? x : a * x; }
            static float df(float x, float) { return x > 0.f ? 1.f : a; }
        };
        template <typename T>
        struct elu_f
        {
            static float f(float x) { return x > 0.f ? x : std::exp(x) - 1.f; }
            static float df(float x, float) { return x > 0.f ? 1.f : std::exp(x); }
        };
        template <typename T>
        struct phi_f // elu + 1 (linear-attention feature map)
        {
            static float f(float x) { return x > 0.f ? x + 1.f : std::exp(x); }
            static float df(float x, float) { return x > 0.f ? 1.f : std::exp(x); }
        };
        template <typename T>
        struct sigmoid_f
        {
            static float f(float x) { return 1.f / (1.f + std::exp(-x)); }
            static float df(float, float y) { return y * (1.f - y); }
        };
        template <typename T>
        struct tanh_f
        {
            static float f(float x) { return std::tanh(x); }
            static float df(float, float y) { return 1.f - y * y; }
        };
        template <typename T>
        struct gelu_tanh_f
        {
            static constexpr float c = 0.7978845608028654f;
            static float f(float x)
            {
                float u = c * (x + 0.044715f * x * x * x);
                return 0.5f * x * (1.f + std::tanh(u));
            }
            static float df(float x, float)
            {
                float u = c * (x + 0.044715f * x * x * x);
                float t = std::tanh(u);
                float du = c * (1.f + 3.f * 0.044715f * x * x);
                return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * du;
            }
        };
        template <typename T>
        struct gelu_erf_f
        {
            static float f(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)); }
            static float df(float x, float)
            {
                constexpr float inv_sqrt_2pi = 0.3989422804014327f;
                float e = std::exp(-0.5f * x * x) * inv_sqrt_2pi;
                return 0.5f * (1.f + std::erf(x * 0.70710678118654752f)) + x * e;
            }
        };
        template <typename T>
        struct silu_f
        {
            static float f(float x) { return x / (1.f + std::exp(-x)); }
            static float df(float x, float)
            {
                float s = 1.f / (1.f + std::exp(-x));
                return s * (1.f + x - x * s);
            }
        };

        // ---- generic kernels -------------------------------------------------
        template <typename T, typename F>
        void binary_fw(ExecContext<T> &c)
        {
            auto &a = *c.in[0];
            auto &b = *c.in[1];
            auto &y = *c.out[0];
            if (a.size() != b.size())
                tape_fail("binary op: operand size mismatch");
            out_like(y, a.shape());
            const T *pa = a.raw_data();
            const T *pb = b.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)a.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                py[i] = from_num<T>(F::f(num(pa[i]), num(pb[i])));
        }

        template <typename T, typename F>
        void binary_bw(ExecContext<T> &c)
        {
            auto &a = *c.in[0];
            auto &b = *c.in[1];
            auto &dy = *c.gout[0];
            const T *pa = a.raw_data();
            const T *pb = b.raw_data();
            const T *pd = dy.raw_data();
            const long long n = (long long)a.size();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *da = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i)
                    da[i] = from_num<T>(num(da[i]) + F::da(num(pa[i]), num(pb[i])) * num(pd[i]));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *db = c.gin[1]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i)
                    db[i] = from_num<T>(num(db[i]) + F::db(num(pa[i]), num(pb[i])) * num(pd[i]));
            }
        }

        template <typename T, typename F>
        void unary_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &y = *c.out[0];
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                py[i] = from_num<T>(F::f(num(px[i])));
        }

        template <typename T, typename F>
        void unary_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &y = *c.out[0];
            auto &dy = *c.gout[0];
            if (c.gin.empty() || !c.gin[0])
                return;
            T *dx = c.gin[0]->raw_data();
            const T *px = x.raw_data();
            const T *py = y.raw_data();
            const T *pd = dy.raw_data();
            const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                dx[i] = from_num<T>(num(dx[i]) + F::df(num(px[i]), num(py[i])) * num(pd[i]));
        }

        // y = alpha * x
        template <typename T>
        void scale_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &y = *c.out[0];
            float a = std::any_cast<float>(*c.cache);
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                py[i] = from_num<T>(a * num(px[i]));
        }
        template <typename T>
        void scale_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0])
                return;
            float a = std::any_cast<float>(*c.cache);
            T *dx = c.gin[0]->raw_data();
            const T *pd = c.gout[0]->raw_data();
            const long long n = (long long)c.gout[0]->size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                dx[i] = from_num<T>(num(dx[i]) + a * num(pd[i]));
        }

        // y = a + c * b   (MetaModel op_add_scale)
        template <typename T>
        void add_scale_fw(ExecContext<T> &c)
        {
            auto &a = *c.in[0];
            auto &b = *c.in[1];
            auto &y = *c.out[0];
            float k = std::any_cast<float>(*c.cache);
            out_like(y, a.shape());
            const T *pa = a.raw_data();
            const T *pb = b.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)a.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                py[i] = from_num<T>(num(pa[i]) + k * num(pb[i]));
        }
        template <typename T>
        void add_scale_bw(ExecContext<T> &c)
        {
            float k = std::any_cast<float>(*c.cache);
            const T *pd = c.gout[0]->raw_data();
            const long long n = (long long)c.gout[0]->size();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *da = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i) da[i] = from_num<T>(num(da[i]) + num(pd[i]));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *db = c.gin[1]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i) db[i] = from_num<T>(num(db[i]) + k * num(pd[i]));
            }
        }

        // clamp(x, lo, hi)
        template <typename T>
        void clamp_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &y = *c.out[0];
            auto pr = std::any_cast<std::pair<float, float>>(*c.cache);
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
            {
                float v = num(px[i]);
                py[i] = from_num<T>(v < pr.first ? pr.first : (v > pr.second ? pr.second : v));
            }
        }
        template <typename T>
        void clamp_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto pr = std::any_cast<std::pair<float, float>>(*c.cache);
            const T *px = c.in[0]->raw_data();
            const T *pd = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            const long long n = (long long)c.in[0]->size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
            {
                float v = num(px[i]);
                if (v >= pr.first && v <= pr.second)
                    dx[i] = from_num<T>(num(dx[i]) + num(pd[i]));
            }
        }

        // SwiGLU: gu:[rows, 2H] = [gate | up]  ->  hid:[rows, H] = silu(gate)*up
        template <typename T>
        void swiglu_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            int H = std::any_cast<int>(*c.cache);
            size_t rows = x.shape()[0];
            auto &y = *c.out[0];
            out_like(y, {rows, (size_t)H});
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (size_t r = 0; r < rows; ++r)
            {
                const T *g = px + r * 2 * H;
                const T *u = g + H;
                T *o = py + r * H;
                for (int i = 0; i < H; ++i)
                {
                    float gv = num(g[i]);
                    float s = 1.f / (1.f + std::exp(-gv));
                    o[i] = from_num<T>(gv * s * num(u[i]));
                }
            }
        }
        template <typename T>
        void swiglu_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &x = *c.in[0];
            int H = std::any_cast<int>(*c.cache);
            size_t rows = x.shape()[0];
            const T *px = x.raw_data();
            const T *pd = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t r = 0; r < rows; ++r)
            {
                const T *g = px + r * 2 * H;
                const T *u = g + H;
                T *dg = dx + r * 2 * H;
                T *du = dg + H;
                const T *d = pd + r * H;
                for (int i = 0; i < H; ++i)
                {
                    float gv = num(g[i]);
                    float uv = num(u[i]);
                    float s = 1.f / (1.f + std::exp(-gv));
                    float dv = num(d[i]);
                    // d/dg [g*s*u] = s*u*(1 + g - g*s)
                    dg[i] = from_num<T>(num(dg[i]) + dv * uv * s * (1.f + gv - gv * s));
                    du[i] = from_num<T>(num(du[i]) + dv * gv * s);
                }
            }
        }

        // row L2 norm: y = x / (||x|| + eps)
        template <typename T>
        void l2norm_rows_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            float eps = std::any_cast<float>(*c.cache);
            auto sh = x.shape();
            size_t rows = 1, D = sh.back();
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            auto &y = *c.out[0];
            out_like(y, sh);
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (size_t r = 0; r < rows; ++r)
            {
                const T *p = px + r * D;
                T *o = py + r * D;
                float s = 0.f;
                for (size_t i = 0; i < D; ++i) s += num(p[i]) * num(p[i]);
                s = std::sqrt(s);
                float inv = 1.f / (s + eps);
                for (size_t i = 0; i < D; ++i) o[i] = from_num<T>(num(p[i]) * inv);
            }
        }
        template <typename T>
        void l2norm_rows_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &x = *c.in[0];
            float eps = std::any_cast<float>(*c.cache);
            auto sh = x.shape();
            size_t rows = 1, D = sh.back();
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            const T *px = x.raw_data();
            const T *py = c.out[0]->raw_data();
            const T *pd = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t r = 0; r < rows; ++r)
            {
                const T *p = px + r * D;
                const T *o = py + r * D;
                const T *d = pd + r * D;
                T *g = dx + r * D;
                float s = 0.f, dot = 0.f;
                for (size_t i = 0; i < D; ++i) s += num(p[i]) * num(p[i]);
                s = std::sqrt(s);
                float n = s + eps;
                float inv = 1.f / n;
                for (size_t i = 0; i < D; ++i) dot += num(o[i]) * num(d[i]);
                float c2 = dot / std::max(s, 1e-12f);
                // y = x/(s+eps):  dx = dy/(s+eps) - y * (Σ y·dy)/s
                for (size_t i = 0; i < D; ++i)
                    g[i] = from_num<T>(num(g[i]) + inv * num(d[i]) - c2 * num(o[i]));
            }
        }
    } // namespace ew

    // ---- factories ----------------------------------------------------------
    // `kind` is the semantic tag the CUDA backend dispatches on; a factory that
    // leaves it empty produces an operator the backend cannot recognise, which
    // silently falls back to the host kernel.  Every factory whose kind exists in
    // TAPE_OP_KIND_LIST must therefore set it, or the same graph would run
    // element-wise ops on different devices depending on which builder made it.
    template <typename T, typename F>
    op<T> make_binary(std::string name, std::string a, std::string b, std::string y,
                      const char *kind = "")
    {
        auto o = make_op<T>(std::move(name), {std::move(a), std::move(b)}, {std::move(y)},
                            &ew::binary_fw<T, F>, &ew::binary_bw<T, F>, dtype_t::Float16);
        o.kind = kind;
        return o;
    }
    template <typename T>
    op<T> make_add(std::string n, std::string a, std::string b, std::string y)
    { return make_binary<T, ew::add_f<T>>(std::move(n), std::move(a), std::move(b), std::move(y), "add"); }
    template <typename T>
    op<T> make_sub(std::string n, std::string a, std::string b, std::string y)
    { return make_binary<T, ew::sub_f<T>>(std::move(n), std::move(a), std::move(b), std::move(y), "sub"); }
    template <typename T>
    op<T> make_mul(std::string n, std::string a, std::string b, std::string y)
    { return make_binary<T, ew::mul_f<T>>(std::move(n), std::move(a), std::move(b), std::move(y), "mul"); }
    template <typename T>
    op<T> make_div(std::string n, std::string a, std::string b, std::string y)
    { return make_binary<T, ew::div_f<T>>(std::move(n), std::move(a), std::move(b), std::move(y), "div"); }

    template <typename T, typename F>
    op<T> make_unary(std::string name, std::string x, std::string y, dtype_t min_dt = dtype_t::Float16,
                     const char *kind = "")
    {
        auto o = make_op<T>(std::move(name), {std::move(x)}, {std::move(y)},
                            &ew::unary_fw<T, F>, &ew::unary_bw<T, F>, min_dt);
        o.kind = kind;
        return o;
    }
    template <typename T>
    op<T> make_relu(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::relu_f<T>>(std::move(n), std::move(x), std::move(y)); }
    template <typename T>
    op<T> make_leaky_relu(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::lrelu_f<T>>(std::move(n), std::move(x), std::move(y)); }
    template <typename T>
    op<T> make_elu(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::elu_f<T>>(std::move(n), std::move(x), std::move(y), dtype_t::Float32); }
    template <typename T>
    op<T> make_phi(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::phi_f<T>>(std::move(n), std::move(x), std::move(y), dtype_t::Float32); }
    template <typename T>
    op<T> make_sigmoid(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::sigmoid_f<T>>(std::move(n), std::move(x), std::move(y),
                                             dtype_t::Float32, "sigmoid"); }
    template <typename T>
    op<T> make_tanh(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::tanh_f<T>>(std::move(n), std::move(x), std::move(y),
                                          dtype_t::Float32, "tanh"); }
    template <typename T>
    op<T> make_gelu_tanh(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::gelu_tanh_f<T>>(std::move(n), std::move(x), std::move(y),
                                               dtype_t::Float16, "gelu_tanh"); }
    template <typename T>
    op<T> make_gelu(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::gelu_erf_f<T>>(std::move(n), std::move(x), std::move(y),
                                              dtype_t::Float16, "gelu"); }
    template <typename T>
    op<T> make_silu(std::string n, std::string x, std::string y)
    { return make_unary<T, ew::silu_f<T>>(std::move(n), std::move(x), std::move(y),
                                          dtype_t::Float32, "silu"); }

    template <typename T>
    op<T> make_scale(std::string n, std::string x, std::string y, float alpha)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &ew::scale_fw<T>, &ew::scale_bw<T>, dtype_t::Float16);
        o.cache = alpha;
        o.kind = "scale";
        return o;
    }
    template <typename T>
    op<T> make_add_scale(std::string n, std::string a, std::string b, std::string y, float k)
    {
        auto o = make_op<T>(std::move(n), {std::move(a), std::move(b)}, {std::move(y)},
                            &ew::add_scale_fw<T>, &ew::add_scale_bw<T>, dtype_t::Float16);
        o.cache = k;
        o.kind = "add_scale";
        return o;
    }
    template <typename T>
    op<T> make_clamp(std::string n, std::string x, std::string y, float lo, float hi)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &ew::clamp_fw<T>, &ew::clamp_bw<T>, dtype_t::Float16);
        o.cache = std::pair<float, float>{lo, hi};
        o.kind = "clamp";
        return o;
    }
    template <typename T>
    op<T> make_swiglu(std::string n, std::string gu, std::string hid, int H)
    {
        auto o = make_op<T>(std::move(n), {std::move(gu)}, {std::move(hid)},
                            &ew::swiglu_fw<T>, &ew::swiglu_bw<T>, dtype_t::Float32);
        o.cache = H;
        o.kind = "swiglu";
        return o;
    }
    template <typename T>
    op<T> make_l2norm_rows(std::string n, std::string x, std::string y, float eps = 1e-6f)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &ew::l2norm_rows_fw<T>, &ew::l2norm_rows_bw<T>, dtype_t::Float32);
        o.cache = eps;
        o.kind = "l2norm";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_ELEMENTWISE_H__
