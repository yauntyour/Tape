#ifndef __TAPE_OPS_REDUCTION_H__
#define __TAPE_OPS_REDUCTION_H__
// Reductions: sum_all, sum_axis, mean_rows, mean_seq, argmax (forward only).
// Backward of sums is a broadcast of the upstream scalar/row gradient.
#include "ops.hpp"

namespace Tape
{
    namespace rd
    {
        template <typename T>
        void sum_all_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>({1});
            const T *p = x.raw_data();
            double acc = 0.0;
            for (size_t i = 0; i < x.size(); ++i) acc += num(p[i]);
            y[0] = from_num<T>((float)acc);
        }
        template <typename T>
        void sum_all_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            float g = num(c.gout[0]->raw_data()[0]);
            T *dx = c.gin[0]->raw_data();
            for (size_t i = 0; i < c.gin[0]->size(); ++i)
                dx[i] = from_num<T>(num(dx[i]) + g);
        }

        template <typename T>
        void sum_axis_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            int axis = std::any_cast<int>(*c.cache);
            auto sh = x.shape();
            size_t outer = 1, red = sh[axis], inner = 1;
            for (int i = 0; i < axis; ++i) outer *= sh[i];
            for (size_t i = axis + 1; i < sh.size(); ++i) inner *= sh[i];
            std::vector<size_t> osh;
            for (size_t i = 0; i < sh.size(); ++i) if ((int)i != axis) osh.push_back(sh[i]);
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>(osh);
            const T *p = x.raw_data();
            T *o = y.raw_data();
            for (size_t a = 0; a < outer; ++a)
                for (size_t i = 0; i < inner; ++i)
                {
                    float acc = 0.f;
                    for (size_t r = 0; r < red; ++r) acc += num(p[(a * red + r) * inner + i]);
                    o[a * inner + i] = from_num<T>(acc);
                }
        }
        template <typename T>
        void sum_axis_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &x = *c.in[0];
            int axis = std::any_cast<int>(*c.cache);
            auto sh = x.shape();
            size_t outer = 1, red = sh[axis], inner = 1;
            for (int i = 0; i < axis; ++i) outer *= sh[i];
            for (size_t i = axis + 1; i < sh.size(); ++i) inner *= sh[i];
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t a = 0; a < outer; ++a)
                for (size_t i = 0; i < inner; ++i)
                {
                    float gv = num(g[a * inner + i]);
                    for (size_t r = 0; r < red; ++r)
                    {
                        size_t idx = (a * red + r) * inner + i;
                        dx[idx] = from_num<T>(num(dx[idx]) + gv);
                    }
                }
        }

        template <typename T>
        void mean_rows_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto sh = x.shape();
            const size_t B = sh[0], C = sh[1];
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>({C});
            const T *p = x.raw_data();
            T *o = y.raw_data();
            for (size_t j = 0; j < C; ++j)
            {
                float acc = 0.f;
                for (size_t b = 0; b < B; ++b) acc += num(p[b * C + j]);
                o[j] = from_num<T>(acc / (float)B);
            }
        }
        template <typename T>
        void mean_rows_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto sh = c.in[0]->shape();
            const size_t B = sh[0], C = sh[1];
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t b = 0; b < B; ++b)
                for (size_t j = 0; j < C; ++j)
                    dx[b * C + j] = from_num<T>(num(dx[b * C + j]) + num(g[j]) / (float)B);
        }

        template <typename T>
        void mean_seq_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto sh = x.shape();
            const size_t B = sh[0], L = sh[1], D = sh[2];
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>({B, D});
            const T *p = x.raw_data();
            T *o = y.raw_data();
            for (size_t b = 0; b < B; ++b)
                for (size_t d = 0; d < D; ++d)
                {
                    float acc = 0.f;
                    for (size_t l = 0; l < L; ++l) acc += num(p[(b * L + l) * D + d]);
                    o[b * D + d] = from_num<T>(acc / (float)L);
                }
        }
        template <typename T>
        void mean_seq_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto sh = c.in[0]->shape();
            const size_t B = sh[0], L = sh[1], D = sh[2];
            const T *g = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t b = 0; b < B; ++b)
                for (size_t l = 0; l < L; ++l)
                    for (size_t d = 0; d < D; ++d)
                        dx[(b * L + l) * D + d] = from_num<T>(num(dx[(b * L + l) * D + d]) + num(g[b * D + d]) / (float)L);
        }

        // argmax over the last axis; result stored as T (index). forward only.
        template <typename T>
        void argmax_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto sh = x.shape();
            size_t cols = sh.back();
            size_t rows = 1;
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            std::vector<size_t> osh;
            for (size_t i = 0; i + 1 < sh.size(); ++i) osh.push_back(sh[i]);
            auto &y = *c.out[0];
            y = TensorN::Tensor<T>(osh);
            const T *p = x.raw_data();
            T *o = y.raw_data();
            for (size_t r = 0; r < rows; ++r)
            {
                const T *row = p + r * cols;
                int64_t best = 0;
                float bv = num(row[0]);
                for (size_t i = 1; i < cols; ++i)
                    if (num(row[i]) > bv) { bv = num(row[i]); best = (int64_t)i; }
                o[r] = from_num<T>((float)best);
            }
        }
        template <typename T>
        void argmax_bw(ExecContext<T> &) {} // non-differentiable
    } // namespace rd

    template <typename T>
    op<T> make_sum_all(std::string n, std::string x, std::string y)
    {
        return make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                          &rd::sum_all_fw<T>, &rd::sum_all_bw<T>, dtype_t::Float32);
    }
    template <typename T>
    op<T> make_sum_axis(std::string n, std::string x, std::string y, int axis)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &rd::sum_axis_fw<T>, &rd::sum_axis_bw<T>, dtype_t::Float32);
        o.cache = axis;
        return o;
    }
    template <typename T>
    op<T> make_mean_rows(std::string n, std::string x, std::string y)
    {
        return make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                          &rd::mean_rows_fw<T>, &rd::mean_rows_bw<T>, dtype_t::Float32);
    }
    template <typename T>
    op<T> make_mean_seq(std::string n, std::string x, std::string y)
    {
        return make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                          &rd::mean_seq_fw<T>, &rd::mean_seq_bw<T>, dtype_t::Float32);
    }
    template <typename T>
    op<T> make_argmax(std::string n, std::string x, std::string y)
    {
        return make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                          &rd::argmax_fw<T>, &rd::argmax_bw<T>, dtype_t::Float32);
    }

} // namespace Tape
#endif // __TAPE_OPS_REDUCTION_H__
