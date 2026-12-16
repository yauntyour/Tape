#ifndef __TAPE_OPS_ROPE_H__
#define __TAPE_OPS_ROPE_H__
// Rotary position embedding (out-of-place). x:[B*S, H*Dh].
//   mode 0: interleaved adjacent pairs (2j, 2j+1)   — GPT-NeoX / CXX-GPT
//   mode 1: half-split pairs (j, j+rot/2)           — LLaMA / Qwen rotate_half
// Backward = inverse rotation (orthonormal).
#include "ops.hpp"

namespace Tape
{
    namespace rope
    {
        struct rope_cfg
        {
            int S = 1, H = 1, Dh = 1, rot_dim = 1, mode = 0;
            float base = 10000.f;
        };

        template <typename T>
        void apply_rope(const T *px, T *py, const rope_cfg &cfg, float sign)
        {
            const int D = cfg.Dh, H = cfg.H, S = cfg.S, R = cfg.rot_dim;
            const int half = R / 2;
            const long long rows = S * 1; // per batch-row handled by caller loop
            (void)rows;
            float lnb = std::log(cfg.base);
            // one row r corresponds to position p = r % S
            // implemented in the driver below
            (void)px; (void)py; (void)D; (void)H; (void)half; (void)lnb; (void)sign;
        }

        template <typename T>
        void rope_drive(const T *px, T *py, long long nrows, const rope_cfg &cfg, float sign)
        {
            const int D = cfg.Dh, H = cfg.H, S = cfg.S, R = cfg.rot_dim;
            const int half = R / 2;
            const float lnb = std::log(cfg.base);
            for (long long r = 0; r < nrows; ++r)
            {
                int p = (int)(r % S);
                for (int h = 0; h < H; ++h)
                {
                    const T *src = px + (r * H + h) * D;
                    T *dst = py + (r * H + h) * D;
                    for (int j = 0; j < half; ++j)
                    {
                        float theta = (float)p * std::exp(-2.f * (float)j / (float)R * lnb);
                        float c = std::cos(theta), s = sign * std::sin(theta);
                        int i0, i1;
                        if (cfg.mode == 0)
                        {
                            i0 = 2 * j;
                            i1 = 2 * j + 1;
                        }
                        else
                        {
                            i0 = j;
                            i1 = j + half;
                        }
                        float a = num(src[i0]), b = num(src[i1]);
                        dst[i0] = from_num<T>(a * c - b * s);
                        dst[i1] = from_num<T>(a * s + b * c);
                    }
                    for (int i = R; i < D; ++i) dst[i] = src[i];
                }
            }
        }

        // shared_ptr state: the backward needs a scratch buffer the size of the
        // activation (the inverse rotation) and must not allocate it per call.
        template <typename T>
        struct rope_state
        {
            rope_cfg cfg;
            TensorN::Tensor<T> rot;
            rope_state() : rot(std::vector<size_t>{0}) {}
            void adopt(const rope_state &fresh) { cfg = fresh.cfg; }
        };

        template <typename T>
        void rope_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const auto &st = state_cref<rope_state<T>>(*c.cache);
            auto sh = x.shape();
            if (sh.size() != 2) tape_fail("rope: expected [B*S, H*Dh]");
            auto &y = *c.out[0];
            out_like(y, sh);
            rope_drive<T>(x.raw_data(), y.raw_data(), (long long)sh[0], st.cfg, +1.f);
        }
        template <typename T>
        void rope_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto &st = state_ref<rope_state<T>>(*c.cache);
            auto sh = c.in[0]->shape();
            T *dx = c.gin[0]->raw_data();
            const T *pd = c.gout[0]->raw_data();
            out_like(st.rot, sh);
            rope_drive<T>(pd, st.rot.raw_data(), (long long)sh[0], st.cfg, -1.f);
            const T *pr = st.rot.raw_data();
            for (long long i = 0; i < (long long)c.gin[0]->size(); ++i)
                dx[i] = from_num<T>(num(dx[i]) + num(pr[i]));
        }
    } // namespace rope

    template <typename T>
    op<T> make_rope(std::string n, std::string x, std::string y,
                    int B, int S, int H, int Dh, int rot_dim, int mode = 0, float base = 10000.f)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &rope::rope_fw<T>, &rope::rope_bw<T>, dtype_t::Float32);
        (void)B;
        auto st = std::make_shared<rope::rope_state<T>>();
        st->cfg = rope::rope_cfg{S, H, Dh, rot_dim, mode, base};
        o.cache = st;
        o.adopt = &adopt_ptr_state<rope::rope_state<T>>;
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_ROPE_H__
