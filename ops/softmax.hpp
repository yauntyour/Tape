#ifndef __TAPE_OPS_SOFTMAX_H__
#define __TAPE_OPS_SOFTMAX_H__
// Softmax / log-softmax (over the last axis) and top-k renormalization.
// Causal masking (row r keeps columns <= r+off) matches MetaModel op_softmax.
// Backward matches softmax_rows_bwd: dx = y ⊙ (dy − Σ y·dy).
#include "ops.hpp"

namespace Tape
{
    namespace sm
    {
        inline std::pair<size_t, size_t> rows_cols(const std::vector<size_t> &sh)
        {
            size_t cols = sh.empty() ? 1 : sh.back();
            size_t rows = 1;
            for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= sh[i];
            return {rows, cols};
        }

        template <typename T>
        void softmax_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            int causal_off = std::any_cast<int>(*c.cache);
            auto [rows, cols] = rows_cols(x.shape());
            auto &y = *c.out[0];
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *p = px + r * cols;
                T *o = py + r * cols;
                long long limit = (long long)cols;
                if (causal_off >= 0)
                {
                    long long keep = (long long)r + causal_off;
                    if (keep + 1 < limit) limit = keep + 1;
                }
                float mx = -std::numeric_limits<float>::infinity();
                for (long long i = 0; i < limit; ++i) mx = std::max(mx, num(p[i]));
                if (limit <= 0) mx = 0.f;
                float sum = 0.f;
                for (long long i = 0; i < limit; ++i)
                {
                    float e = std::exp(num(p[i]) - mx);
                    o[i] = from_num<T>(e);
                    sum += e;
                }
                float inv = sum > 0.f ? 1.f / sum : 0.f;
                for (long long i = 0; i < limit; ++i)
                    o[i] = from_num<T>(num(o[i]) * inv);
                for (long long i = limit; i < (long long)cols; ++i) o[i] = T(0);
            }
        }

        template <typename T>
        void softmax_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &y = *c.out[0];
            auto &dy = *c.gout[0];
            auto [rows, cols] = rows_cols(y.shape());
            T *dx = c.gin[0]->raw_data();
            const T *py = y.raw_data();
            const T *pd = dy.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *p = py + r * cols;
                const T *d = pd + r * cols;
                T *g = dx + r * cols;
                float dot = 0.f;
                for (size_t i = 0; i < cols; ++i) dot += num(p[i]) * num(d[i]);
                for (size_t i = 0; i < cols; ++i)
                    g[i] = from_num<T>(num(g[i]) + num(p[i]) * (num(d[i]) - dot));
            }
        }

        template <typename T>
        void logsoftmax_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto [rows, cols] = rows_cols(x.shape());
            auto &y = *c.out[0];
            out_like(y, x.shape());
            const T *px = x.raw_data();
            T *py = y.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *p = px + r * cols;
                T *o = py + r * cols;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < cols; ++i) mx = std::max(mx, num(p[i]));
                float sum = 0.f;
                for (size_t i = 0; i < cols; ++i) sum += std::exp(num(p[i]) - mx);
                float lse = mx + std::log(sum);
                for (size_t i = 0; i < cols; ++i) o[i] = from_num<T>(num(p[i]) - lse);
            }
        }
        template <typename T>
        void logsoftmax_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &y = *c.out[0];
            auto &dy = *c.gout[0];
            auto [rows, cols] = rows_cols(y.shape());
            T *dx = c.gin[0]->raw_data();
            const T *py = y.raw_data();
            const T *pd = dy.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)rows; ++r)
            {
                const T *p = py + r * cols;
                const T *d = pd + r * cols;
                T *g = dx + r * cols;
                float s = 0.f;
                for (size_t i = 0; i < cols; ++i) s += num(d[i]);
                for (size_t i = 0; i < cols; ++i)
                    g[i] = from_num<T>(num(g[i]) + num(d[i]) - std::exp(num(p[i])) * s);
            }
        }

        struct topk_state
        {
            int K = 0;
            long long rows = 0;
            std::vector<int64_t> idx; // rows*K
            std::vector<std::pair<float, int64_t>> buf; // scratch, sized to cols
            void adopt(const topk_state &fresh) { K = fresh.K; }
        };

        template <typename T>
        void topk_norm_fw(ExecContext<T> &c)
        {
            auto &gs = *c.in[0];
            auto st = std::any_cast<std::shared_ptr<topk_state>>(*c.cache);
            const int K = st->K;
            auto [rows, cols] = rows_cols(gs.shape());
            if ((size_t)K > cols) tape_fail("topk_norm: K > columns");
            auto &w = *c.out[0];
            out_like(w, {rows, (size_t)K});
            const T *p = gs.raw_data();
            T *o = w.raw_data();
            st->rows = (long long)rows;
            st->idx.resize(rows * K);
            std::vector<std::pair<float, int64_t>> &buf = st->buf;
            buf.resize(cols);
            for (size_t r = 0; r < rows; ++r)
            {
                for (size_t i = 0; i < cols; ++i) buf[i] = {num(p[r * cols + i]), (int64_t)i};
                std::partial_sort(buf.begin(), buf.begin() + K, buf.end(),
                                  [](const auto &a, const auto &b) { return a.first > b.first; });
                float s = 0.f;
                for (int j = 0; j < K; ++j) s += buf[j].first;
                float inv = s > 0.f ? 1.f / s : 0.f;
                for (int j = 0; j < K; ++j)
                {
                    o[r * K + j] = from_num<T>(buf[j].first * inv);
                    st->idx[r * K + j] = buf[j].second;
                }
            }
        }

        template <typename T>
        void topk_norm_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto st = std::any_cast<std::shared_ptr<topk_state>>(*c.cache);
            auto &gs = *c.in[0];
            const T *p = gs.raw_data();
            const int cols = (int)gs.shape().back();
            const T *dw = c.gout[0]->raw_data();
            T *dgs = c.gin[0]->raw_data();
            for (long long r = 0; r < st->rows; ++r)
            {
                float s = 0.f, dot = 0.f;
                for (int j = 0; j < st->K; ++j)
                {
                    float v = num(p[r * cols + st->idx[r * st->K + j]]);
                    s += v;
                    dot += num(dw[r * st->K + j]) * v;
                }
                float inv = s > 0.f ? 1.f / s : 0.f;
                for (int j = 0; j < st->K; ++j)
                {
                    int64_t id = st->idx[r * st->K + j];
                    float g = num(dw[r * st->K + j]) * inv - dot * inv * inv;
                    dgs[r * cols + id] = from_num<T>(num(dgs[r * cols + id]) + g);
                }
            }
        }
    } // namespace sm

    template <typename T>
    op<T> make_softmax(std::string n, std::string x, std::string y, int causal_off = -1)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &sm::softmax_fw<T>, &sm::softmax_bw<T>, dtype_t::Float32);
        o.cache = causal_off;
        o.kind = "softmax";
        return o;
    }
    template <typename T>
    op<T> make_log_softmax(std::string n, std::string x, std::string y)
    {
        return make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                          &sm::logsoftmax_fw<T>, &sm::logsoftmax_bw<T>, dtype_t::Float32);
    }
    template <typename T>
    op<T> make_topk_norm(std::string n, std::string gs, std::string w, int K)
    {
        // shared_ptr payload: the forward publishes the per-row top-k indices
        // for the backward.  By value, each pass deep-copied the rows*K vector.
        auto st = std::make_shared<sm::topk_state>();
        st->K = K;
        auto o = make_op<T>(std::move(n), {std::move(gs)}, {std::move(w)},
                            &sm::topk_norm_fw<T>, &sm::topk_norm_bw<T>, dtype_t::Float32);
        o.cache = st;
        o.adopt = &adopt_ptr_state<sm::topk_state>;
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_SOFTMAX_H__
