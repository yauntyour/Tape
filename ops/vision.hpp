#ifndef __TAPE_OPS_VISION_HPP__
#define __TAPE_OPS_VISION_HPP__
// ============================================================================
// ops/vision.hpp — multimodal vision-tower primitives, forward + backward.
//
//   vision_patch_embed  : pixels [C,T,H,W] + patch weight [O,C,T,ph,pw] + bias
//                         -> [P, O] in spatial-merge (block-major) row order
//                         (Conv3d patch projection of Qwen3.5-VL, source:
//                          CXX-Model-Inference kernels.cu patch_embed_kernel)
//   vision_pos_embed    : pos_embed [Npos, D] + bilinear idx/wgt [P,4]
//                         -> [P, D] (interpolated learned position embedding)
//   vision_rope         : 2D rotary on x [P, H*Dh] with (h,w) positions:
//                         half-split pairs (j, j+half); j < half/2 uses h,
//                         the rest uses w, frequencies 1/base^(k/(Dh/4))
//   reshape             : shape-only view, data-preserving, identity gradient
//
// The patch-embed / rope / pos-embed math mirrors the reference Qwen3.5
// vision encoder exactly (block-major patch order, bilinear pos_embed with
// align_corners, vision RoPE sections H/W).  Attention itself is the existing
// dense_mha with causal=false; LayerNorm/GELU/linear use the existing ops.
// ============================================================================
#include "ops.hpp"

namespace Tape
{
    namespace vis
    {
        template <typename T>
        using tensor_t = TensorN::Tensor<T>;

        inline size_t product(const std::vector<size_t> &sh)
        {
            size_t n = 1;
            for (size_t d : sh) n *= d;
            return n;
        }

        // ----------------------------------------------------------------
        // vision_patch_embed
        // ----------------------------------------------------------------
        struct patch_embed_cfg
        {
            int C = 3, T = 2, H = 0, W = 0, ph = 16, pw = 16, O = 0;
            std::vector<int64_t> order; // [P] raster patch -> block-major row
        };
        // shared_ptr state + scratch: the forward and the backward both rebuild
        // the float copy of the image and the gathered [P, win] patch matrix,
        // and the backward also needs a [P, win] gradient tile.  They used to be
        // allocated (and freed) on every call.
        template <typename T>
        struct patch_embed_state
        {
            patch_embed_cfg cfg;
            std::vector<float> imgf, patchbuf, pg;
            std::vector<int64_t> inv;
            void adopt(const patch_embed_state &fresh) { cfg = fresh.cfg; }
        };

        // Gather image patches into [P, win] rows laid out in block-major order
        // (row order[p]) so that a plain GEMM yields the reordered output.
        inline void gather_patches(const float *img, const patch_embed_cfg &cfg,
                                   std::vector<float> &patchbuf)
        {
            const int C = cfg.C, T = cfg.T, H = cfg.H, W = cfg.W, ph = cfg.ph, pw = cfg.pw;
            const int gw = W / pw;
            const int P = (int)cfg.order.size();
            const size_t win = (size_t)C * (size_t)T * (size_t)ph * (size_t)pw;
            patchbuf.assign((size_t)P * win, 0.0f);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long p = 0; p < (long long)P; ++p)
            {
                const int ph_idx = (int)p / gw;
                const int pw_idx = (int)p % gw;
                const size_t r = (size_t)cfg.order[(size_t)p];
                float *dst = patchbuf.data() + r * win;
                size_t i = 0;
                for (int cc = 0; cc < C; ++cc)
                    for (int tt = 0; tt < T; ++tt)
                        for (int pr = 0; pr < ph; ++pr)
                        {
                            const float *src = img + ((size_t)(cc * T + tt) * (size_t)H +
                                                      (size_t)(ph_idx * ph + pr)) * (size_t)W +
                                               (size_t)(pw_idx * pw);
                            for (int pc = 0; pc < pw; ++pc) dst[i++] = src[pc];
                        }
            }
        }

        template <typename T>
        void patch_embed_fw(ExecContext<T> &c)
        {
            auto &img = *c.in[0];
            auto &w = *c.in[1];
            auto &bias = *c.in[2];
            auto &st = state_ref<patch_embed_state<T>>(*c.cache);
            const patch_embed_cfg &cfg = st.cfg;
            const int P = (int)cfg.order.size();
            const size_t win = (size_t)cfg.C * (size_t)cfg.T * (size_t)cfg.ph * (size_t)cfg.pw;
            const int O = cfg.O;
            if (img.size() != (size_t)cfg.C * (size_t)cfg.T * (size_t)cfg.H * (size_t)cfg.W)
                tape_fail("vision_patch_embed: image shape does not match config");
            if (w.size() != (size_t)O * win)
                tape_fail("vision_patch_embed: weight shape does not match config");
            if (bias.size() != (size_t)O)
                tape_fail("vision_patch_embed: bias shape does not match config");

            auto &y = *c.out[0];
            out_like(y, {(size_t)P, (size_t)O});

            {
                st.imgf.resize(img.size());
                const T *pi = img.raw_data();
                for (size_t i = 0; i < img.size(); ++i) st.imgf[i] = num(pi[i]);
                gather_patches(st.imgf.data(), cfg, st.patchbuf);
            }
            std::vector<float> &patchbuf = st.patchbuf;

            T *py = y.raw_data();
            const T *pw = w.raw_data();
            const T *pb = bias.raw_data();
#if defined(TAPE_HAS_OPENBLAS) && TAPE_HAS_OPENBLAS
            if constexpr (std::is_same_v<T, float>)
            {
                if (blas_ok((long long)P * O * (long long)win))
                {
                    ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasTrans, P, O, (int)win, 1.f,
                                patchbuf.data(), (int)win, pw, (int)win, 0.f, py, O);
                    const size_t n = (size_t)P * (size_t)O;
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long i = 0; i < (long long)n; ++i)
                        py[i] += pb[i % (size_t)O];
                    return;
                }
            }
#endif
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < (long long)P; ++r)
            {
                const float *xr = patchbuf.data() + (size_t)r * win;
                T *yr = py + (size_t)r * (size_t)O;
                for (int o = 0; o < O; ++o)
                {
                    const T *wr = pw + (size_t)o * win;
                    float acc = num(pb[o]);
                    for (size_t i = 0; i < win; ++i) acc += num(wr[i]) * xr[i];
                    yr[o] = from_num<T>(acc);
                }
            }
        }

        template <typename T>
        void patch_embed_bw(ExecContext<T> &c)
        {
            auto &st = state_ref<patch_embed_state<T>>(*c.cache);
            const patch_embed_cfg &cfg = st.cfg;
            auto &img = *c.in[0];
            auto &w = *c.in[1];
            auto &dy = *c.gout[0];
            const int P = (int)cfg.order.size();
            const size_t win = (size_t)cfg.C * (size_t)cfg.T * (size_t)cfg.ph * (size_t)cfg.pw;
            const int O = cfg.O;
            const T *pd = dy.raw_data();
            const T *pw = w.raw_data();

            // Rebuild the block-major patch matrix for dW / dImg (scratch in
            // the op state, reused across calls).
            {
                st.imgf.resize(img.size());
                const T *pi = img.raw_data();
                for (size_t i = 0; i < img.size(); ++i) st.imgf[i] = num(pi[i]);
                gather_patches(st.imgf.data(), cfg, st.patchbuf);
            }
            std::vector<float> &patchbuf = st.patchbuf;

            if (c.gin.size() > 0 && c.gin[0])
            {
                // dImg = dy * W, then scatter block-major rows back to raster patches.
                st.pg.assign((size_t)P * win, 0.0f);
                std::vector<float> &pg = st.pg;
                bool pg_done = false;
#if defined(TAPE_HAS_OPENBLAS) && TAPE_HAS_OPENBLAS
                if constexpr (std::is_same_v<T, float>)
                {
                    if (blas_ok((long long)P * O * (long long)win))
                    {
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasNoTrans, P, (int)win, O,
                                    1.f, pd, O, pw, (int)win, 0.f, pg.data(), (int)win);
                        pg_done = true;
                    }
                }
#endif
                if (!pg_done)
                {
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long r = 0; r < (long long)P; ++r)
                    {
                        for (int o = 0; o < O; ++o)
                        {
                            const float g = num(pd[(size_t)r * (size_t)O + (size_t)o]);
                            const T *wr = pw + (size_t)o * win;
                            float *dst = pg.data() + (size_t)r * win;
                            for (size_t i = 0; i < win; ++i) dst[i] += g * num(wr[i]);
                        }
                    }
                }
                const int C = cfg.C, Tt = cfg.T, H = cfg.H, W = cfg.W, ph = cfg.ph, pw_ = cfg.pw;
                const int gw = W / pw_;
                // inv[row] = raster patch held by block-major row `row`.  The
                // forward pass wrote raster patch p into row order[p], so the
                // scatter must walk rows (not rasters) and map each row back to
                // its raster position — order is the spatial-merge permutation
                // and is not the identity.
                st.inv.assign((size_t)P, 0);
                std::vector<int64_t> &inv = st.inv;
                for (int p = 0; p < P; ++p) inv[(size_t)cfg.order[(size_t)p]] = p;
                T *dimg = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long row = 0; row < (long long)P; ++row)
                {
                    const int raster = (int)inv[(size_t)row];
                    const int ph_idx = raster / gw;
                    const int pw_idx = raster % gw;
                    const float *src = pg.data() + (size_t)row * win;
                    size_t i = 0;
                    for (int cc = 0; cc < C; ++cc)
                        for (int tt = 0; tt < Tt; ++tt)
                            for (int pr = 0; pr < ph; ++pr)
                            {
                                T *dst = dimg + ((size_t)(cc * Tt + tt) * (size_t)H +
                                                 (size_t)(ph_idx * ph + pr)) * (size_t)W +
                                         (size_t)(pw_idx * pw_);
                                for (int pc = 0; pc < pw_; ++pc)
                                    dst[pc] = from_num<T>(num(dst[pc]) + src[i++]);
                            }
                }
            }

            if (c.gin.size() > 1 && c.gin[1])
            {
                T *dw = c.gin[1]->raw_data();
                bool dw_done = false;
#if defined(TAPE_HAS_OPENBLAS) && TAPE_HAS_OPENBLAS
                if constexpr (std::is_same_v<T, float>)
                {
                    if (blas_ok((long long)P * O * (long long)win))
                    {
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasTrans, CblasNoTrans, O, (int)win, P,
                                    1.f, pd, O, patchbuf.data(), (int)win, 1.f, dw, (int)win);
                        dw_done = true;
                    }
                }
#endif
                if (!dw_done)
                {
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long o = 0; o < (long long)O; ++o)
                    {
                        T *dwr = dw + (size_t)o * win;
                        for (long long r = 0; r < (long long)P; ++r)
                        {
                            const float g = num(pd[(size_t)r * (size_t)O + (size_t)o]);
                            const float *xr = patchbuf.data() + (size_t)r * win;
                            for (size_t i = 0; i < win; ++i)
                                dwr[i] = from_num<T>(num(dwr[i]) + g * xr[i]);
                        }
                    }
                }
            }

            if (c.gin.size() > 2 && c.gin[2])
            {
                T *db = c.gin[2]->raw_data();
                for (int o = 0; o < O; ++o)
                {
                    float acc = 0.f;
                    for (int r = 0; r < P; ++r)
                        acc += num(pd[(size_t)r * (size_t)O + (size_t)o]);
                    db[o] = from_num<T>(num(db[o]) + acc);
                }
            }
        }

        // ----------------------------------------------------------------
        // vision_pos_embed (bilinear interpolation of the pos_embed table)
        // ----------------------------------------------------------------
        struct pos_embed_cfg
        {
            std::vector<int64_t> idx; // [P, 4]
            std::vector<float> wgt;   // [P, 4]
        };
        // shared_ptr state so the idx/wgt vectors (the same patch grid every
        // frame) are refreshed in place instead of re-allocated per graph build.
        template <typename T>
        struct pos_embed_state
        {
            pos_embed_cfg cfg;
            void adopt(const pos_embed_state &fresh) { cfg = fresh.cfg; }
        };

        template <typename T>
        void pos_embed_fw(ExecContext<T> &c)
        {
            auto &table = *c.in[0];
            const auto &st = state_cref<pos_embed_state<T>>(*c.cache);
            const pos_embed_cfg &cfg = st.cfg;
            if (table.shape().empty()) tape_fail("vision_pos_embed: table must have rank >= 1");
            const size_t D = table.shape().back();
            const size_t P = cfg.idx.size() / 4;
            if (table.size() % D != 0) tape_fail("vision_pos_embed: bad table shape");
            auto &y = *c.out[0];
            out_like(y, {P, D});
            const T *pt = table.raw_data();
            T *py = y.raw_data();
            const size_t npos = table.size() / D;
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long p = 0; p < (long long)P; ++p)
            {
                for (size_t j = 0; j < D; ++j)
                {
                    float acc = 0.f;
                    for (int tap = 0; tap < 4; ++tap)
                    {
                        const int64_t id = cfg.idx[(size_t)p * 4 + (size_t)tap];
                        if (id < 0 || (size_t)id >= npos)
                            tape_fail("vision_pos_embed: index out of range");
                        acc += cfg.wgt[(size_t)p * 4 + (size_t)tap] *
                               num(pt[(size_t)id * D + j]);
                    }
                    py[(size_t)p * D + j] = from_num<T>(acc);
                }
            }
        }

        template <typename T>
        void pos_embed_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const auto &st = state_cref<pos_embed_state<T>>(*c.cache);
            const pos_embed_cfg &cfg = st.cfg;
            auto &table = *c.in[0];
            const size_t D = table.shape().back();
            const size_t P = cfg.idx.size() / 4;
            const T *pd = c.gout[0]->raw_data();
            T *dt = c.gin[0]->raw_data();
            for (size_t p = 0; p < P; ++p)
                for (int tap = 0; tap < 4; ++tap)
                {
                    const int64_t id = cfg.idx[p * 4 + (size_t)tap];
                    const float w = cfg.wgt[p * 4 + (size_t)tap];
                    T *dst = dt + (size_t)id * D;
                    const T *dy = pd + p * D;
                    for (size_t j = 0; j < D; ++j)
                        dst[j] = from_num<T>(num(dst[j]) + w * num(dy[j]));
                }
        }

        // ----------------------------------------------------------------
        // vision_rope (2D RoPE with H/W sections, half-split rotations)
        // ----------------------------------------------------------------
        struct vision_rope_cfg
        {
            int P = 0, H = 1, Dh = 1;
            float base = 10000.f;
            std::vector<int64_t> pos;    // [P, 2] (h, w)
            std::vector<float> inv_freq; // [Dh/4]
        };
        // shared_ptr state: the backward needs a scratch tile the size of the
        // activation (the inverse rotation) and must not allocate it per call.
        template <typename T>
        struct vision_rope_state
        {
            vision_rope_cfg cfg;
            TensorN::Tensor<T> tmp;
            vision_rope_state() : tmp(std::vector<size_t>{0}) {}
            void adopt(const vision_rope_state &fresh) { cfg = fresh.cfg; }
        };

        inline vision_rope_cfg make_rope_cfg(int P, int H, int Dh, std::vector<int64_t> pos,
                                             float base)
        {
            if (Dh <= 0 || Dh % 4 != 0)
                tape_fail("vision_rope: head_dim must be a positive multiple of 4");
            if ((int)pos.size() != P * 2)
                tape_fail("vision_rope: pos must be [P, 2]");
            vision_rope_cfg cfg;
            cfg.P = P;
            cfg.H = H;
            cfg.Dh = Dh;
            cfg.base = base;
            cfg.pos = std::move(pos);
            const int nf = Dh / 4;
            cfg.inv_freq.resize((size_t)nf);
            for (int k = 0; k < nf; ++k)
                cfg.inv_freq[(size_t)k] = 1.0f / std::pow(base, (float)k / (float)nf);
            return cfg;
        }

        template <typename T>
        void vision_rope_apply(const T *px, T *py, const vision_rope_cfg &cfg, float sign)
        {
            const int H = cfg.H, Dh = cfg.Dh, half = Dh / 2, nf = Dh / 4;
            for (int p = 0; p < cfg.P; ++p)
                for (int h = 0; h < H; ++h)
                {
                    const T *src = px + ((size_t)p * (size_t)H + (size_t)h) * (size_t)Dh;
                    T *dst = py + ((size_t)p * (size_t)H + (size_t)h) * (size_t)Dh;
                    for (int j = 0; j < half; ++j)
                    {
                        const int c = j / nf; // 0 = h, 1 = w
                        const int k = j % nf;
                        const float theta = (float)cfg.pos[(size_t)p * 2 + (size_t)c] *
                                            cfg.inv_freq[(size_t)k];
                        const float cs = std::cos(theta), sn = sign * std::sin(theta);
                        const float a = num(src[j]);
                        const float b = num(src[j + half]);
                        dst[j] = from_num<T>(a * cs - b * sn);
                        dst[j + half] = from_num<T>(a * sn + b * cs);
                    }
                }
        }

        template <typename T>
        void vision_rope_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const auto &st = state_cref<vision_rope_state<T>>(*c.cache);
            const vision_rope_cfg &cfg = st.cfg;
            if (x.size() != (size_t)cfg.P * (size_t)cfg.H * (size_t)cfg.Dh)
                tape_fail("vision_rope: input [P, H*Dh] does not match config");
            auto &y = *c.out[0];
            out_like(y, x.shape());
            vision_rope_apply<T>(x.raw_data(), y.raw_data(), cfg, +1.f);
        }

        template <typename T>
        void vision_rope_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &st = state_ref<vision_rope_state<T>>(*c.cache);
            const vision_rope_cfg &cfg = st.cfg;
            const T *pd = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            const long long n = (long long)c.gin[0]->size();
            out_like(st.tmp, c.gin[0]->shape());
            vision_rope_apply<T>(pd, st.tmp.raw_data(), cfg, -1.f);
            const T *tmp = st.tmp.raw_data();
            for (long long i = 0; i < n; ++i)
                dx[i] = from_num<T>(num(dx[i]) + num(tmp[(size_t)i]));
        }

        // ----------------------------------------------------------------
        // reshape (shape-only, data copy + identity gradient)
        // ----------------------------------------------------------------
        template <typename T>
        void reshape_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const auto &shape = std::any_cast<const std::vector<size_t> &>(*c.cache);
            if (product(shape) != x.size()) tape_fail("reshape: element count mismatch");
            auto &y = *c.out[0];
            out_like(y, shape);
            const T *px = x.raw_data();
            T *py = y.raw_data();
            std::copy(px, px + x.size(), py);
        }

        template <typename T>
        void reshape_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            const T *pd = c.gout[0]->raw_data();
            T *dx = c.gin[0]->raw_data();
            const size_t n = c.gin[0]->size();
            if (c.gout[0]->size() != n) tape_fail("reshape: gradient size mismatch");
            for (size_t i = 0; i < n; ++i)
                dx[i] = from_num<T>(num(dx[i]) + num(pd[i]));
        }
    } // namespace vis

    // ------------------------------------------------------------------
    // Factories (engine-facing, Tape::make_* convention)
    // ------------------------------------------------------------------
    template <typename T>
    op<T> make_vision_patch_embed(std::string n, std::string img, std::string w, std::string b,
                                  std::string y, int C, int Tt, int H, int W, int ph, int pw,
                                  int O, std::vector<int64_t> order)
    {
        auto o = make_op<T>(std::move(n), {std::move(img), std::move(w), std::move(b)},
                            {std::move(y)}, &vis::patch_embed_fw<T>, &vis::patch_embed_bw<T>,
                            dtype_t::Float16);
        vis::patch_embed_cfg cfg;
        cfg.C = C;
        cfg.T = Tt;
        cfg.H = H;
        cfg.W = W;
        cfg.ph = ph;
        cfg.pw = pw;
        cfg.O = O;
        cfg.order = std::move(order);
        auto st = std::make_shared<vis::patch_embed_state<T>>();
        st->cfg = std::move(cfg);
        o.cache = st;
        o.adopt = &adopt_ptr_state<vis::patch_embed_state<T>>;
        o.kind = "vision_patch_embed";
        return o;
    }

    template <typename T>
    op<T> make_vision_pos_embed(std::string n, std::string table, std::string y,
                                std::vector<int64_t> idx, std::vector<float> wgt)
    {
        if (idx.size() != wgt.size() || idx.size() % 4 != 0)
            tape_fail("make_vision_pos_embed: idx/wgt must both be [P, 4]");
        auto o = make_op<T>(std::move(n), {std::move(table)}, {std::move(y)},
                            &vis::pos_embed_fw<T>, &vis::pos_embed_bw<T>, dtype_t::Float16);
        auto st = std::make_shared<vis::pos_embed_state<T>>();
        st->cfg.idx = std::move(idx);
        st->cfg.wgt = std::move(wgt);
        o.cache = st;
        o.adopt = &adopt_ptr_state<vis::pos_embed_state<T>>;
        o.kind = "vision_pos_embed";
        return o;
    }

    template <typename T>
    op<T> make_vision_rope(std::string n, std::string x, std::string y, int P, int H, int Dh,
                           std::vector<int64_t> pos, float base = 10000.f)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &vis::vision_rope_fw<T>, &vis::vision_rope_bw<T>,
                            dtype_t::Float32);
        auto st = std::make_shared<vis::vision_rope_state<T>>();
        st->cfg = vis::make_rope_cfg(P, H, Dh, std::move(pos), base);
        o.cache = st;
        o.adopt = &adopt_ptr_state<vis::vision_rope_state<T>>;
        o.kind = "vision_rope";
        return o;
    }

    template <typename T>
    op<T> make_reshape(std::string n, std::string x, std::string y, std::vector<size_t> shape)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &vis::reshape_fw<T>, &vis::reshape_bw<T>, dtype_t::Float32);
        o.cache = std::move(shape);
        o.kind = "reshape";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_VISION_HPP__
