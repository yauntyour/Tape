#ifndef __TAPE_OPS_EMBEDDING_H__
#define __TAPE_OPS_EMBEDDING_H__
// Row gather / scatter:
//   embedding : W[V,D] + ids  -> Y[n,D];  dW[id] += dy
//   gather    : X[N,D] + idx  -> Y[n,D];  dX[idx] += dy
//   scatter   : delta[n,D] (+ gate) -> out[rows,D], out[idx]+=delta*gate
// Covers CXX-GPT Embedding, MetaModel op_embedding/op_gather/mm_scatter
// (the MoE "combine" write-back).
#include "ops.hpp"

namespace Tape
{
    namespace emb
    {
        struct scatter_cfg
        {
            std::vector<int64_t> idx;
            size_t rows = 0;
        };

        template <typename T>
        void embedding_fw(ExecContext<T> &c)
        {
            auto &w = *c.in[0];
            const auto &ids = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t D = w.shape()[1];
            const int64_t V = (int64_t)w.shape()[0];
            auto &y = *c.out[0];
            out_like(y, {(size_t)ids.size(), D});
            const T *pw = w.raw_data();
            T *py = y.raw_data();
            for (size_t i = 0; i < ids.size(); ++i)
            {
                // Row copy and id range check in one loop: this is the only
                // place the token ids are walked, so the check costs one
                // compare per row instead of a separate pre-scan of the whole
                // id buffer by the caller.  An id outside the table is an
                // out-of-bounds read (-1 used to be skipped silently and left
                // the output row uninitialised, which is just as wrong).
                const int64_t id = ids[i];
                if (id < 0 || id >= V)
                    tape_fail("embedding: token id " + std::to_string(id) + " outside [0," +
                              std::to_string(V) + ")");
                const T *src = pw + (size_t)id * D;
                T *dst = py + i * D;
                std::copy(src, src + D, dst);
            }
        }
        template <typename T>
        void embedding_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const auto &ids = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t D = c.in[0]->shape()[1];
            const int64_t V = (int64_t)c.in[0]->shape()[0];
            const T *pd = c.gout[0]->raw_data();
            T *dw = c.gin[0]->raw_data();
            for (size_t i = 0; i < ids.size(); ++i)
            {
                const int64_t id = ids[i];
                if (id < 0 || id >= V)
                    tape_fail("embedding: token id " + std::to_string(id) + " outside [0," +
                              std::to_string(V) + ")");
                T *dst = dw + (size_t)id * D;
                const T *src = pd + i * D;
                for (size_t d = 0; d < D; ++d)
                    dst[d] = from_num<T>(num(dst[d]) + num(src[d]));
            }
        }

        template <typename T>
        void gather_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const auto &idx = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t D = x.shape().back();
            const int64_t rows = (int64_t)x.size() / (int64_t)D;
            auto &y = *c.out[0];
            out_like(y, {(size_t)idx.size(), D});
            const T *px = x.raw_data();
            T *py = y.raw_data();
            for (size_t i = 0; i < idx.size(); ++i)
            {
                const int64_t r = idx[i];
                if (r < 0 || r >= rows)
                    tape_fail("gather: row index " + std::to_string(r) + " outside [0," +
                              std::to_string(rows) + ")");
                const T *src = px + (size_t)r * D;
                std::copy(src, src + D, py + i * D);
            }
        }
        template <typename T>
        void gather_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const auto &idx = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t D = c.in[0]->shape().back();
            const int64_t rows = (int64_t)c.in[0]->size() / (int64_t)D;
            const T *pd = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            for (size_t i = 0; i < idx.size(); ++i)
            {
                const int64_t r = idx[i];
                if (r < 0 || r >= rows)
                    tape_fail("gather: row index " + std::to_string(r) + " outside [0," +
                              std::to_string(rows) + ")");
                T *dst = dx + (size_t)r * D;
                const T *src = pd + i * D;
                for (size_t d = 0; d < D; ++d)
                    dst[d] = from_num<T>(num(dst[d]) + num(src[d]));
            }
        }

        // out[rows,D] (zeroed); out[idx[i]] += delta[i] * gate[i?]
        template <typename T>
        void scatter_fw(ExecContext<T> &c)
        {
            auto &delta = *c.in[0];
            const auto &cfg = std::any_cast<const scatter_cfg &>(*c.cache);
            const size_t D = delta.shape().back();
            auto &out = *c.out[0];
            out_like(out, {cfg.rows, D});
            zero_(out);
            const T *pd = delta.raw_data();
            T *po = out.raw_data();
            const bool has_gate = c.in.size() > 1 && c.in[1];
            const bool gate_row = has_gate && c.in[1]->size() == cfg.idx.size();
            const T *pg = has_gate ? c.in[1]->raw_data() : nullptr;
            for (size_t i = 0; i < cfg.idx.size(); ++i)
            {
                T *dst = po + (size_t)cfg.idx[i] * D;
                const T *src = pd + i * D;
                for (size_t d = 0; d < D; ++d)
                {
                    float g = has_gate ? (gate_row ? num(pg[i]) : num(pg[i * D + d])) : 1.f;
                    dst[d] = from_num<T>(num(dst[d]) + num(src[d]) * g);
                }
            }
        }
        template <typename T>
        void scatter_bw(ExecContext<T> &c)
        {
            const auto &cfg = std::any_cast<const scatter_cfg &>(*c.cache);
            const size_t D = c.in[0]->shape().back();
            const T *pdy = c.gout[0]->raw_data();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dd = c.gin[0]->raw_data();
                const bool has_gate = c.in.size() > 1 && c.in[1];
                const bool gate_row = has_gate && c.in[1]->size() == cfg.idx.size();
                const T *pg = has_gate ? c.in[1]->raw_data() : nullptr;
                for (size_t i = 0; i < cfg.idx.size(); ++i)
                {
                    const T *src = pdy + (size_t)cfg.idx[i] * D;
                    T *dst = dd + i * D;
                    for (size_t d = 0; d < D; ++d)
                    {
                        float g = has_gate ? (gate_row ? num(pg[i]) : num(pg[i * D + d])) : 1.f;
                        dst[d] = from_num<T>(num(dst[d]) + num(src[d]) * g);
                    }
                }
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                const T *delta = c.in[0]->raw_data();
                T *dg = c.gin[1]->raw_data();
                const bool gate_row = c.in[1]->size() == cfg.idx.size();
                for (size_t i = 0; i < cfg.idx.size(); ++i)
                {
                    const T *src = pdy + (size_t)cfg.idx[i] * D;
                    const T *del = delta + i * D;
                    if (gate_row)
                    {
                        float acc = 0.f;
                        for (size_t d = 0; d < D; ++d) acc += num(src[d]) * num(del[d]);
                        dg[i] = from_num<T>(num(dg[i]) + acc);
                    }
                    else
                    {
                        for (size_t d = 0; d < D; ++d)
                            dg[i * D + d] = from_num<T>(num(dg[i * D + d]) + num(src[d]) * num(del[d]));
                    }
                }
            }
        }
    } // namespace emb

    // min_dtype is Float32 on purpose: a row gather needs no precision at all,
    // and declaring FP32 makes this a non-autocast operator, so Tape never keeps
    // a BF16 shadow of the (now 248k x 1024) embedding table.  The gathered rows
    // are then exact and the first downstream op rounds them, which is the same
    // rounding point the shadow used to produce -- for one gigabyte less VRAM.
    template <typename T>
    op<T> make_embedding(std::string n, std::string weight, std::string y, std::vector<int64_t> ids)
    {
        auto o = make_op<T>(std::move(n), {std::move(weight)}, {std::move(y)},
                            &emb::embedding_fw<T>, &emb::embedding_bw<T>, dtype_t::Float32);
        o.cache = std::move(ids);
        o.kind = "embedding";
        return o;
    }
    template <typename T>
    op<T> make_gather(std::string n, std::string x, std::string y, std::vector<int64_t> idx)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &emb::gather_fw<T>, &emb::gather_bw<T>, dtype_t::Float16);
        o.cache = std::move(idx);
        o.kind = "gather";
        return o;
    }
    template <typename T>
    op<T> make_scatter(std::string n, std::string delta, std::string out, std::string y,
                       std::vector<int64_t> idx, size_t rows)
    {
        auto o = make_op<T>(std::move(n), {std::move(delta), std::move(out)}, {std::move(y)},
                            &emb::scatter_fw<T>, &emb::scatter_bw<T>, dtype_t::Float32);
        o.cache = emb::scatter_cfg{std::move(idx), rows};
        o.kind = "scatter";
        return o;
    }
    template <typename T>
    op<T> make_scatter_plain(std::string n, std::string delta, std::string y,
                             std::vector<int64_t> idx, size_t rows)
    {
        auto o = make_op<T>(std::move(n), {std::move(delta)}, {std::move(y)},
                            &emb::scatter_fw<T>, &emb::scatter_bw<T>, dtype_t::Float32);
        o.cache = emb::scatter_cfg{std::move(idx), rows};
        o.kind = "scatter";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_EMBEDDING_H__
