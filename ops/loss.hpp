#ifndef __TAPE_OPS_LOSS_H__
#define __TAPE_OPS_LOSS_H__
// Losses with analytically fused gradients:
//   cross_entropy : out {loss(1), dlogits(N,V)}; dlogits = (softmax − onehot)/N
//   mse           : mean((p−t)²)
//   kl            : beta·Σ(1 + lv − mu² − e^{lv})
//   balance       : MoE/MoA load-balancing auxiliary loss (MetaModel op_balance)
#include "ops.hpp"
#ifndef TAPE_HAS_OPENBLAS
#if __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#define TAPE_HAS_OPENBLAS 1
#elif __has_include(<cblas.h>)
#include <cblas.h>
#define TAPE_HAS_OPENBLAS 1
#else
#define TAPE_HAS_OPENBLAS 0
#endif
#endif

namespace Tape
{
    namespace loss
    {
        // ---- target range validation --------------------------------------
        // A target id indexes the vocabulary axis of the logits, so a value
        // outside [0,V) is an out-of-bounds read.  The kernels below validate
        // inside the per-row loop that already reads the target, so a caller
        // does not have to pre-scan its target buffer: the check is one compare
        // per row and the message is only built on the failure path.  Where
        // that loop is an OpenMP parallel region the flag is reduced and the
        // throw happens after the region (an exception must not leave a worker
        // thread).
        inline bool bad_target(int64_t t, size_t V) { return t < 0 || (size_t)t >= V; }
        inline void fail_target(const char *op, int64_t t, size_t V)
        {
            tape_fail(std::string(op) + ": target id " + std::to_string(t) + " outside [0," +
                      std::to_string(V) + ")");
        }
        inline void fail_bad_target(const char *op, const std::vector<int64_t> &tgt, size_t V)
        {
            for (int64_t t : tgt)
                if (bad_target(t, V)) fail_target(op, t, V);
        }
        template <typename T>
        void ce_fw(ExecContext<T> &c)
        {
            auto &logits = *c.in[0];
            const auto &tgt = std::any_cast<const std::vector<int64_t> &>(*c.cache);
            const size_t N = logits.shape()[0], V = logits.shape()[1];
            if (tgt.size() != N) tape_fail("cross_entropy: target count mismatch");
            auto &L = *c.out[0];
            auto &d = *c.out[1];
            out_like(L, {1});
            out_like(d, {N, V});
            const T *p = logits.raw_data();
            T *dp = d.raw_data();
            float total = 0.f;
            for (size_t r = 0; r < N; ++r)
            {
                const T *row = p + r * V;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < V; ++i) mx = std::max(mx, num(row[i]));
                float sum = 0.f;
                for (size_t i = 0; i < V; ++i) sum += std::exp(num(row[i]) - mx);
                float lse = mx + std::log(sum);
                const int64_t t = tgt[r];
                if (bad_target(t, V)) fail_target("cross_entropy", t, V);
                total += lse - num(row[t]);
                float inv = 1.f / (float)sum;
                for (size_t i = 0; i < V; ++i)
                {
                    float prob = std::exp(num(row[i]) - lse);
                    float g = prob;
                    if ((int64_t)i == t) g -= 1.f;
                    dp[r * V + i] = from_num<T>(g / (float)N);
                }
                (void)inv;
            }
            L[0] = from_num<T>(total / (float)N);
        }
        template <typename T>
        void ce_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const float ls = c.bcfg ? c.bcfg->ce_scale : 1.f;
            float g = num(c.gout[0]->raw_data()[0]) * ls;
            auto &d = *c.out[1];
            T *dx = c.gin[0]->raw_data();
            const T *dp = d.raw_data();
            const long long n = (long long)d.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                dx[i] = from_num<T>(num(dx[i]) + g * num(dp[i]));
        }

        template <typename T>
        void mse_fw(ExecContext<T> &c)
        {
            auto &p = *c.in[0];
            auto &t = *c.in[1];
            auto &L = *c.out[0];
            out_like(L, {1});
            const T *pp = p.raw_data();
            const T *pt = t.raw_data();
            const size_t n = p.size();
            float acc = 0.f;
            for (size_t i = 0; i < n; ++i)
            {
                float d = num(pp[i]) - num(pt[i]);
                acc += d * d;
            }
            L[0] = from_num<T>(acc / (float)n);
        }
        template <typename T>
        void mse_bw(ExecContext<T> &c)
        {
            float g = num(c.gout[0]->raw_data()[0]);
            auto &p = *c.in[0];
            auto &t = *c.in[1];
            const T *pp = p.raw_data();
            const T *pt = t.raw_data();
            const size_t n = p.size();
            float k = 2.f * g / (float)n;
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dp = c.gin[0]->raw_data();
                for (size_t i = 0; i < n; ++i)
                    dp[i] = from_num<T>(num(dp[i]) + k * (num(pp[i]) - num(pt[i])));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *dt = c.gin[1]->raw_data();
                for (size_t i = 0; i < n; ++i)
                    dt[i] = from_num<T>(num(dt[i]) - k * (num(pp[i]) - num(pt[i])));
            }
        }

        template <typename T>
        void kl_fw(ExecContext<T> &c)
        {
            auto &mu = *c.in[0];
            auto &lv = *c.in[1];
            float beta = std::any_cast<float>(*c.cache);
            auto &L = *c.out[0];
            out_like(L, {1});
            const T *pm = mu.raw_data();
            const T *pl = lv.raw_data();
            double acc = 0.0;
            const size_t n = mu.size();
            for (size_t i = 0; i < n; ++i)
                acc += 1.0 + num(pl[i]) - num(pm[i]) * num(pm[i]) - std::exp(num(pl[i]));
            L[0] = from_num<T>((float)(beta * acc));
        }
        template <typename T>
        void kl_bw(ExecContext<T> &c)
        {
            float g = num(c.gout[0]->raw_data()[0]);
            float beta = std::any_cast<float>(*c.cache);
            auto &mu = *c.in[0];
            auto &lv = *c.in[1];
            const T *pm = mu.raw_data();
            const T *pl = lv.raw_data();
            const size_t n = mu.size();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dm = c.gin[0]->raw_data();
                for (size_t i = 0; i < n; ++i)
                    dm[i] = from_num<T>(num(dm[i]) - 2.f * beta * g * num(pm[i]));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *dl = c.gin[1]->raw_data();
                for (size_t i = 0; i < n; ++i)
                    dl[i] = from_num<T>(num(dl[i]) + beta * g * (1.f - std::exp(num(pl[i]))));
            }
        }

        struct balance_cfg
        {
            std::vector<float> f;
            float coef = 1.f;
        };

        template <typename T>
        void balance_fw(ExecContext<T> &c)
        {
            auto &s = *c.in[0];
            const auto &cfg = std::any_cast<const balance_cfg &>(*c.cache);
            const size_t N = s.shape()[0], G = s.shape()[1];
            auto &L = *c.out[0];
            out_like(L, {1});
            const T *p = s.raw_data();
            double acc = 0.0;
            for (size_t g = 0; g < G; ++g)
            {
                double colsum = 0.0;
                for (size_t n = 0; n < N; ++n) colsum += num(p[n * G + g]);
                acc += (double)cfg.f[g] * colsum;
            }
            L[0] = from_num<T>((float)(cfg.coef * (double)G / (double)N * acc));
        }
        template <typename T>
        void balance_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const auto &cfg = std::any_cast<const balance_cfg &>(*c.cache);
            float g = num(c.gout[0]->raw_data()[0]) * (c.bcfg ? c.bcfg->aux_scale : 1.f);
            auto &s = *c.in[0];
            const size_t N = s.shape()[0], G = s.shape()[1];
            T *ds = c.gin[0]->raw_data();
            float k = g * cfg.coef * (float)G / (float)N;
            for (size_t n = 0; n < N; ++n)
                for (size_t j = 0; j < G; ++j)
                    ds[n * G + j] = from_num<T>(num(ds[n * G + j]) + k * cfg.f[j]);
        }
        // ---------------- chunked cross-entropy head ----------------------
        // V-tiled CE: logits are never materialised; the forward keeps only
        // per-row (max, sum) and the target logit, the backward recomputes each
        // tile and accumulates dHidden / dWeight directly.
        struct ce_head_cfg
        {
            std::vector<int64_t> tgt;
            int chunk = 4096;
        };
        template <typename T>
        struct ce_head_state
        {
            ce_head_cfg cfg;
            std::vector<float> lse;
            // Materialised logits for the BLAS path (V*N <= 8M entries).
            std::vector<float> logits, work;
            // Streaming path scratch (per-row running max/sumexp, target logit
            // and the N x chunk tile) -- kept here so a forward never allocates.
            std::vector<float> mx, sum, tl, tile, p;
            // Keep this state across graph rebuilds: only the targets/chunk are
            // per-step (the vector copy reuses its capacity), the buffers stay.
            void adopt(const ce_head_state &fresh) { cfg = fresh.cfg; }
        };

        template <typename T>
        void ce_head_fw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<ce_head_state<T>>>(*c.cache);
            auto &hid = *c.in[0];
            auto &W = *c.in[1];
            if (hid.shape().size() != 2 || W.shape().size() != 2 ||
                hid.shape()[1] != W.shape()[1])
                tape_fail("ce_head: expected hidden[N,D] and W[V,D]");
            const size_t N = hid.shape()[0], D = hid.shape()[1], V = W.shape()[0];
            auto &L = *c.out[0];
            out_like(L, {1});
            if (st->cfg.tgt.size() != N)
                tape_fail("ce_head: target count mismatch");
            const T *h = hid.raw_data();
            const T *w = W.raw_data();

            // Fast path: materialise the V tile (small enough at typical
            // vocabularies) so the whole logits matrix is one BLAS call.
            if constexpr (std::is_same_v<T, float>)
            {
#if TAPE_HAS_OPENBLAS
                if (blas_ok((long long)N * V * D) && N * V <= (size_t)8 * 1024 * 1024)
                {
                    st->logits.resize(N * V);
                    ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasTrans,
                                (int)N, (int)V, (int)D, 1.f, h, (int)D, w, (int)D,
                                0.f, st->logits.data(), (int)V);
                    st->lse.resize(N);
                    double total = 0.0;
                    int bad_tgt = 0;
                    const float *lg = st->logits.data();
#pragma omp parallel for if (omp_ok()) schedule(static) reduction(+ : total) reduction(| : bad_tgt)
                    for (long long r = 0; r < (long long)N; ++r)
                    {
                        const float *row = lg + (size_t)r * V;
                        float mx = -1e38f;
                        for (size_t v = 0; v < V; ++v) mx = std::max(mx, row[v]);
                        float s = 0.f;
                        for (size_t v = 0; v < V; ++v) s += std::exp(row[v] - mx);
                        const float lse = mx + std::log(s);
                        st->lse[(size_t)r] = lse;
                        const int64_t t = st->cfg.tgt[(size_t)r];
                        if (bad_target(t, V))
                        {
                            bad_tgt = 1;
                            continue; // don't index row[t] before the report
                        }
                        total += (double)lse - (double)row[(size_t)t];
                    }
                    if (bad_tgt) fail_bad_target("ce_head", st->cfg.tgt, V);
                    L[0] = from_num<T>((float)(total / (double)N));
                    return;
                }
#endif
            }

            const size_t chunk = (size_t)std::max(1, std::min((int)V, st->cfg.chunk));
            // Streaming scratch lives in the op state: N*chunk floats per call
            // (64 MB at chunk=4096) must not be re-allocated every forward.
            std::vector<float> &mx = st->mx, &sum = st->sum, &tl = st->tl;
            mx.assign(N, -1e38f);
            sum.assign(N, 0.f);
            tl.assign(N, 0.f);
            if (st->tile.size() < N * chunk) st->tile.resize(N * chunk);
            std::vector<float> &tile = st->tile;
            for (size_t v0 = 0; v0 < V; v0 += chunk)
            {
                const size_t vs = std::min(chunk, V - v0);
                int bad_tgt = 0;
#pragma omp parallel for if (omp_ok()) schedule(static) reduction(| : bad_tgt)
                for (long long r = 0; r < (long long)N; ++r)
                {
                    const T *hr = h + (size_t)r * D;
                    float *tr = tile.data() + (size_t)r * chunk;
                    float rmax = -1e38f;
                    for (size_t j = 0; j < vs; ++j)
                    {
                        const T *wr = w + (v0 + j) * D;
                        float acc = 0.f;
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : acc)
#endif
                        for (size_t d = 0; d < D; ++d) acc += num(hr[d]) * num(wr[d]);
                        tr[j] = acc;
                        if (acc > rmax) rmax = acc;
                    }
                    const float nm = std::max(mx[(size_t)r], rmax);
                    float s = sum[(size_t)r] * std::exp(mx[(size_t)r] - nm);
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
                    for (size_t j = 0; j < vs; ++j) s += std::exp(tr[j] - nm);
                    mx[(size_t)r] = nm;
                    sum[(size_t)r] = s;
                    const int64_t t = st->cfg.tgt[(size_t)r];
                    if (v0 == 0 && bad_target(t, V)) bad_tgt = 1;
                    if (t >= (int64_t)v0 && t < (int64_t)(v0 + vs))
                        tl[(size_t)r] = tr[(size_t)(t - (int64_t)v0)];
                }
                if (bad_tgt) fail_bad_target("ce_head", st->cfg.tgt, V);
            }
            double total = 0.0;
            st->lse.resize(N);
            for (size_t r = 0; r < N; ++r)
            {
                st->lse[r] = mx[r] + std::log(sum[r]);
                total += (double)st->lse[r] - tl[r];
            }
            L[0] = from_num<T>((float)(total / (double)N));
        }

        template <typename T>
        void ce_head_bw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<ce_head_state<T>>>(*c.cache);
            auto &hid = *c.in[0];
            auto &W = *c.in[1];
            if (hid.shape().size() != 2 || W.shape().size() != 2 ||
                hid.shape()[1] != W.shape()[1])
                tape_fail("ce_head: expected hidden[N,D] and W[V,D]");
            const size_t N = hid.shape()[0], D = hid.shape()[1], V = W.shape()[0];
            const float scale = num(c.gout[0]->raw_data()[0]) *
                                (c.bcfg ? c.bcfg->ce_scale : 1.f) / (float)N;
            T *dH = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dW = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            const T *h = hid.raw_data();
            const T *w = W.raw_data();

            if constexpr (std::is_same_v<T, float>)
            {
#if TAPE_HAS_OPENBLAS
                if (blas_ok((long long)N * V * D) && N * V <= (size_t)8 * 1024 * 1024 &&
                    st->logits.size() == N * V)
                {
                    st->work.resize(N * V);
                    float *p = st->work.data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long r = 0; r < (long long)N; ++r)
                    {
                        const float *row = st->logits.data() + (size_t)r * V;
                        float *pr = p + (size_t)r * V;
                        const float lse = st->lse[(size_t)r];
                        const int64_t t = st->cfg.tgt[(size_t)r];
                        for (size_t v = 0; v < V; ++v)
                            pr[v] = std::exp(row[v] - lse) * scale;
                        pr[t] -= scale;
                    }
                    if (dH)
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)N, (int)D, (int)V, 1.f, p, (int)V, w, (int)D,
                                    1.f, dH, (int)D);
                    if (dW)
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    (int)V, (int)D, (int)N, 1.f, p, (int)V, h, (int)D,
                                    1.f, dW, (int)D);
                    return;
                }
#endif
            }

            const size_t chunk = (size_t)std::max(1, std::min((int)V, st->cfg.chunk));
            if (st->tile.size() < N * chunk) st->tile.resize(N * chunk);
            if (st->p.size() < N * chunk) st->p.resize(N * chunk);
            std::vector<float> &tile = st->tile, &p = st->p;
            for (size_t v0 = 0; v0 < V; v0 += chunk)
            {
                const size_t vs = std::min(chunk, V - v0);
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long r = 0; r < (long long)N; ++r)
                {
                    const T *hr = h + (size_t)r * D;
                    float *tr = tile.data() + (size_t)r * chunk;
                    for (size_t j = 0; j < vs; ++j)
                    {
                        const T *wr = w + (v0 + j) * D;
                        float acc = 0.f;
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : acc)
#endif
                        for (size_t d = 0; d < D; ++d) acc += num(hr[d]) * num(wr[d]);
                        tr[j] = acc;
                    }
                    const float lse = st->lse[(size_t)r];
                    const int64_t t = st->cfg.tgt[(size_t)r];
                    float *pr = p.data() + (size_t)r * chunk;
                    for (size_t j = 0; j < vs; ++j)
                    {
                        float pv = std::exp(tr[j] - lse);
                        if (t == (int64_t)(v0 + j)) pv -= 1.f;
                        pr[j] = pv * scale;
                    }
                }
                if (dH)
                {
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long r = 0; r < (long long)N; ++r)
                    {
                        T *dhr = dH + (size_t)r * D;
                        const float *pr = p.data() + (size_t)r * chunk;
                        for (size_t j = 0; j < vs; ++j)
                        {
                            const float pv = pr[j];
                            if (pv == 0.f) continue;
                            const T *wr = w + (v0 + j) * D;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                            for (size_t d = 0; d < D; ++d)
                                dhr[d] = from_num<T>(num(dhr[d]) + pv * num(wr[d]));
                        }
                    }
                }
                if (dW)
                {
                    // Each vocabulary row owns a disjoint dW slice: parallel
                    // over the row, accumulate the batch in the inner loop.
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long j = 0; j < (long long)vs; ++j)
                    {
                        T *dwr = dW + (v0 + (size_t)j) * D;
                        for (size_t r = 0; r < N; ++r)
                        {
                            const float pv = p[r * chunk + (size_t)j];
                            if (pv == 0.f) continue;
                            const T *hr = h + r * D;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                            for (size_t d = 0; d < D; ++d)
                                dwr[d] = from_num<T>(num(dwr[d]) + pv * num(hr[d]));
                        }
                    }
                }
            }
        }
        // ---------------- linear (streaming) cross-entropy head -------------
        // Same loss as `ce_head`, but the logits matrix is never materialised:
        // the forward walks vocabulary tiles and keeps only the running
        // (max, sumexp) and the target logit per row; the backward replays the
        // tiles, turns each into P = softmax - onehot and folds it straight into
        // dHidden / dWeight.  Memory is O(N*D + V*D + N*chunk) instead of
        // O(N*V) — the difference between fitting a 64k/128k vocabulary and
        // not.  Arithmetic is the same softmax-CE, so values match `ce_head`.
        struct linear_ce_cfg
        {
            std::vector<int64_t> tgt;
            int chunk = 4096;
        };
        template <typename T>
        struct linear_ce_state
        {
            linear_ce_cfg cfg;
            std::vector<float> lse, mx, sum, tl; // N each
            std::vector<float> tile;             // N x chunk
            void adopt(const linear_ce_state &fresh) { cfg = fresh.cfg; }
        };

        template <typename T>
        void linear_ce_fw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<linear_ce_state<T>>>(*c.cache);
            auto &hid = *c.in[0];
            auto &W = *c.in[1];
            if (hid.shape().size() != 2 || W.shape().size() != 2 ||
                hid.shape()[1] != W.shape()[1])
                tape_fail("linear_ce: expected hidden[N,D] and W[V,D]");
            const size_t N = hid.shape()[0], D = hid.shape()[1], V = W.shape()[0];
            auto &L = *c.out[0];
            out_like(L, {1});
            if (st->cfg.tgt.size() != N)
                tape_fail("linear_ce: target count mismatch");
            const T *h = hid.raw_data();
            const T *w = W.raw_data();
            const size_t chunk = (size_t)std::max(1, std::min((int)V, st->cfg.chunk));

            // 0 is a neutral seed for the online update: sum stays 0 until the
            // first tile lands (no -inf/-inf in the exponent).
            st->mx.assign(N, 0.f);
            st->sum.assign(N, 0.f);
            st->tl.assign(N, 0.f);
            st->tile.assign(N * chunk, 0.f);
            bool blas = false;
#if TAPE_HAS_OPENBLAS
            if constexpr (std::is_same_v<T, float>) blas = blas_ok((long long)N * V * D);
#endif

            // logits tile [N, vs] = h * W[v0:v0+vs]^T, leading dim `chunk`
            auto tile_product = [&](size_t v0, size_t vs) {
                float *tr = st->tile.data();
                if constexpr (std::is_same_v<T, float>)
                {
#if TAPE_HAS_OPENBLAS
                    if (blas)
                    {
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)vs,
                                    (int)D, 1.f, h, (int)D, w + v0 * D, (int)D, 0.f, tr,
                                    (int)chunk);
                        return;
                    }
#endif
                }
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long r = 0; r < (long long)N; ++r)
                {
                    const T *hr = h + (size_t)r * D;
                    float *row = tr + (size_t)r * chunk;
                    for (size_t j = 0; j < vs; ++j)
                    {
                        const T *wr = w + (v0 + j) * D;
                        float acc = 0.f;
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : acc)
#endif
                        for (size_t d = 0; d < D; ++d) acc += num(hr[d]) * num(wr[d]);
                        row[j] = acc;
                    }
                }
            };

            for (size_t v0 = 0; v0 < V; v0 += chunk)
            {
                const size_t vs = std::min(chunk, V - v0);
                tile_product(v0, vs);
                int bad_tgt = 0;
#pragma omp parallel for if (omp_ok()) schedule(static) reduction(| : bad_tgt)
                for (long long r = 0; r < (long long)N; ++r)
                {
                    const float *row = st->tile.data() + (size_t)r * chunk;
                    float rmax = -1e38f;
                    for (size_t j = 0; j < vs; ++j) rmax = std::max(rmax, row[j]);
                    const float nm = std::max(st->mx[(size_t)r], rmax);
                    float s = st->sum[(size_t)r] * std::exp(st->mx[(size_t)r] - nm);
                    for (size_t j = 0; j < vs; ++j) s += std::exp(row[j] - nm);
                    st->mx[(size_t)r] = nm;
                    st->sum[(size_t)r] = s;
                    const int64_t t = st->cfg.tgt[(size_t)r];
                    if (v0 == 0 && bad_target(t, V)) bad_tgt = 1;
                    if (t >= (int64_t)v0 && t < (int64_t)(v0 + vs))
                        st->tl[(size_t)r] = row[(size_t)(t - (int64_t)v0)];
                }
                if (bad_tgt) fail_bad_target("linear_ce", st->cfg.tgt, V);
            }
            st->lse.assign(N, 0.f);
            double total = 0.0;
            for (size_t r = 0; r < N; ++r)
            {
                st->lse[r] = st->mx[r] + std::log(st->sum[r]);
                total += (double)st->lse[r] - (double)st->tl[r];
            }
            L[0] = from_num<T>((float)(total / (double)N));
        }

        template <typename T>
        void linear_ce_bw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<linear_ce_state<T>>>(*c.cache);
            auto &hid = *c.in[0];
            auto &W = *c.in[1];
            if (hid.shape().size() != 2 || W.shape().size() != 2 ||
                hid.shape()[1] != W.shape()[1])
                tape_fail("linear_ce: expected hidden[N,D] and W[V,D]");
            const size_t N = hid.shape()[0], D = hid.shape()[1], V = W.shape()[0];
            const float scale = num(c.gout[0]->raw_data()[0]) *
                                (c.bcfg ? c.bcfg->ce_scale : 1.f) / (float)N;
            T *dH = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dW = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            const T *h = hid.raw_data();
            const T *w = W.raw_data();
            const size_t chunk = (size_t)std::max(1, std::min((int)V, st->cfg.chunk));
            if (st->lse.size() != N)
                tape_fail("linear_ce: backward without a forward pass");
            st->tile.assign(N * chunk, 0.f);
            bool blas = false;
#if TAPE_HAS_OPENBLAS
            if constexpr (std::is_same_v<T, float>) blas = blas_ok((long long)N * V * D);
#endif

            for (size_t v0 = 0; v0 < V; v0 += chunk)
            {
                const size_t vs = std::min(chunk, V - v0);
                float *p = st->tile.data();
                if constexpr (std::is_same_v<T, float>)
                {
#if TAPE_HAS_OPENBLAS
                    if (blas)
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)vs,
                                    (int)D, 1.f, h, (int)D, w + v0 * D, (int)D, 0.f, p,
                                    (int)chunk);
#endif
                }
                if (!blas)
                {
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long r = 0; r < (long long)N; ++r)
                    {
                        const T *hr = h + (size_t)r * D;
                        float *row = p + (size_t)r * chunk;
                        for (size_t j = 0; j < vs; ++j)
                        {
                            const T *wr = w + (v0 + j) * D;
                            float acc = 0.f;
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : acc)
#endif
                            for (size_t d = 0; d < D; ++d) acc += num(hr[d]) * num(wr[d]);
                            row[j] = acc;
                        }
                    }
                }
                // tile -> P = (softmax - onehot) * scale
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long r = 0; r < (long long)N; ++r)
                {
                    float *row = p + (size_t)r * chunk;
                    const float lse = st->lse[(size_t)r];
                    const int64_t t = st->cfg.tgt[(size_t)r];
                    for (size_t j = 0; j < vs; ++j)
                    {
                        float pv = std::exp(row[j] - lse);
                        if (t == (int64_t)(v0 + j)) pv -= 1.f;
                        row[j] = pv * scale;
                    }
                }
                if (dH)
                {
                    if constexpr (std::is_same_v<T, float>)
                    {
#if TAPE_HAS_OPENBLAS
                        if (blas)
                            ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N,
                                        (int)D, (int)vs, 1.f, p, (int)chunk, w + v0 * D,
                                        (int)D, 1.f, (float *)dH, (int)D);
                        else
#endif
                        {
#pragma omp parallel for if (omp_ok()) schedule(static)
                            for (long long r = 0; r < (long long)N; ++r)
                            {
                                T *dhr = dH + (size_t)r * D;
                                const float *row = p + (size_t)r * chunk;
                                for (size_t j = 0; j < vs; ++j)
                                {
                                    const float pv = row[j];
                                    if (pv == 0.f) continue;
                                    const T *wr = w + (v0 + j) * D;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                                    for (size_t d = 0; d < D; ++d)
                                        dhr[d] = from_num<T>(num(dhr[d]) + pv * num(wr[d]));
                                }
                            }
                        }
                    }
                    else
                    {
#pragma omp parallel for if (omp_ok()) schedule(static)
                        for (long long r = 0; r < (long long)N; ++r)
                        {
                            T *dhr = dH + (size_t)r * D;
                            const float *row = p + (size_t)r * chunk;
                            for (size_t j = 0; j < vs; ++j)
                            {
                                const float pv = row[j];
                                if (pv == 0.f) continue;
                                const T *wr = w + (v0 + j) * D;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                                for (size_t d = 0; d < D; ++d)
                                    dhr[d] = from_num<T>(num(dhr[d]) + pv * num(wr[d]));
                            }
                        }
                    }
                }
                if (dW)
                {
                    // Each vocabulary row owns a disjoint dW slice: parallel
                    // over the row, accumulate the batch in the inner loop.
                    if constexpr (std::is_same_v<T, float>)
                    {
#if TAPE_HAS_OPENBLAS
                        if (blas)
                            ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasTrans, CblasNoTrans, (int)vs, (int)D,
                                        (int)N, 1.f, p, (int)chunk, h, (int)D, 1.f,
                                        (float *)dW + v0 * D, (int)D);
                        else
#endif
                        {
#pragma omp parallel for if (omp_ok()) schedule(static)
                            for (long long j = 0; j < (long long)vs; ++j)
                            {
                                T *dwr = dW + (v0 + (size_t)j) * D;
                                for (size_t r = 0; r < N; ++r)
                                {
                                    const float pv = p[r * chunk + (size_t)j];
                                    if (pv == 0.f) continue;
                                    const T *hr = h + r * D;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                                    for (size_t d = 0; d < D; ++d)
                                        dwr[d] = from_num<T>(num(dwr[d]) + pv * num(hr[d]));
                                }
                            }
                        }
                    }
                    else
                    {
#pragma omp parallel for if (omp_ok()) schedule(static)
                        for (long long j = 0; j < (long long)vs; ++j)
                        {
                            T *dwr = dW + (v0 + (size_t)j) * D;
                            for (size_t r = 0; r < N; ++r)
                            {
                                const float pv = p[r * chunk + (size_t)j];
                                if (pv == 0.f) continue;
                                const T *hr = h + r * D;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                                for (size_t d = 0; d < D; ++d)
                                    dwr[d] = from_num<T>(num(dwr[d]) + pv * num(hr[d]));
                            }
                        }
                    }
                }
            }
        }
    } // namespace loss

    template <typename T>
    op<T> make_linear_ce(std::string n, std::string hidden, std::string w, std::string lossy,
                         std::vector<int64_t> targets, int chunk = 4096)
    {
        auto st = std::make_shared<loss::linear_ce_state<T>>();
        st->cfg.tgt = std::move(targets);
        st->cfg.chunk = chunk;
        auto o = make_op<T>(std::move(n), {std::move(hidden), std::move(w)}, {std::move(lossy)},
                            &loss::linear_ce_fw<T>, &loss::linear_ce_bw<T>, dtype_t::Float32);
        o.kind = "linear_ce";
        o.cache = std::move(st);
        o.adopt = &adopt_ptr_state<loss::linear_ce_state<T>>;
        return o;
    }

    template <typename T>
    op<T> make_cross_entropy(std::string n, std::string logits, std::string lossy,
                             std::string dlogits, std::vector<int64_t> targets)
    {
        auto o = make_op<T>(std::move(n), {std::move(logits)}, {std::move(lossy), std::move(dlogits)},
                            &loss::ce_fw<T>, &loss::ce_bw<T>, dtype_t::Float32);
        o.cache = std::move(targets);
        o.kind = "cross_entropy";
        return o;
    }
    template <typename T>
    op<T> make_ce_head(std::string n, std::string hidden, std::string w, std::string lossy,
                       std::vector<int64_t> targets, int chunk = 4096)
    {
        auto st = std::make_shared<loss::ce_head_state<T>>();
        st->cfg.tgt = std::move(targets);
        st->cfg.chunk = chunk;
        auto o = make_op<T>(std::move(n), {std::move(hidden), std::move(w)}, {std::move(lossy)},
                            &loss::ce_head_fw<T>, &loss::ce_head_bw<T>, dtype_t::Float32);
        o.kind = "ce_head";
        o.cache = std::move(st);
        o.adopt = &adopt_ptr_state<loss::ce_head_state<T>>;
        return o;
    }
    template <typename T>
    op<T> make_mse(std::string n, std::string pred, std::string target, std::string lossy)
    {
        return make_op<T>(std::move(n), {std::move(pred), std::move(target)}, {std::move(lossy)},
                          &loss::mse_fw<T>, &loss::mse_bw<T>, dtype_t::Float32);
    }
    template <typename T>
    op<T> make_kl(std::string n, std::string mu, std::string lv, std::string lossy, float beta = 1.f)
    {
        auto o = make_op<T>(std::move(n), {std::move(mu), std::move(lv)}, {std::move(lossy)},
                            &loss::kl_fw<T>, &loss::kl_bw<T>, dtype_t::Float32);
        o.cache = beta;
        return o;
    }
    template <typename T>
    op<T> make_balance(std::string n, std::string scores, std::string lossy,
                       std::vector<float> f, float coef)
    {
        auto o = make_op<T>(std::move(n), {std::move(scores)}, {std::move(lossy)},
                            &loss::balance_fw<T>, &loss::balance_bw<T>, dtype_t::Float32);
        o.cache = loss::balance_cfg{std::move(f), coef};
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_LOSS_H__
