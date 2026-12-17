#ifndef __TAPE_OPS_META_H__
#define __TAPE_OPS_META_H__
// ============================================================================
// ops/meta.hpp — meta-operations: the *differences* between operators, factored
// out so that fused kernels can be generated from them instead of hand-written.
//
// Every operator in the graph whose semantic difference is "a per-element
// scalar transform" becomes a meta-op (EW).  A meta-op carries three things:
//
//   trait<E>::f (x, z, s)   the value      (s = its runtime scalars)
//   trait<E>::gx(x, y, z, s)  d y / d x    (y = the stage output, for sigmoid/tanh)
//   trait<E>::gz(x, y, z, s)  d y / d z    (binary stages only)
//
// The implementations delegate to the *existing* element-wise functors
// (ew::silu_f, ew::add_f, ...) so the numerics are shared by construction: a
// fused kernel is bit-identical to the unfused chain it replaces.
//
// Three family generators consume the same vocabulary:
//
//   ew_chain   : elementwise stages over a tile          (no matrix, no reduce)
//   ew_reduce  : elementwise stages -> row/all reduction
//   gemm_epi   : GEMM (+bias) -> elementwise epilogue stages
//
// Each is a *tile* kernel: the tile (a few KB) stays in L1 between stages, so a
// k-stage chain reads its input once and writes its outputs once instead of
// making k full passes over memory.  Stage math is compile-time (fully inlined
// and vectorisable); the stage *sequence* is runtime-configured, because the
// dynamic Tape discovers it from the graph.
//
// Transparency contract (unchanged from the first fused op): every intermediate
// stage output is a real output tensor of the fused operator, and its gradient
// buffer receives dL/d(that intermediate).  t.tensor(mid) / t.grad(mid) keep
// their unfused meaning, which is what makes the rewrite safe to apply blindly.
// ============================================================================
#include "ops.hpp"

namespace Tape
{
    namespace meta
    {
        // ---- meta-op vocabulary -------------------------------------------
        enum class EW : uint8_t
        {
            Scale = 1, Clamp, Add, Sub, Mul, Div, AddScale,
            Relu, Silu, Sigmoid, Tanh, GeluTanh
        };

        inline float bf16_round(float v) { return float(TensorN::bfloat16(v)); }

        // A stage that consumes a second operand (the chain value is operand a).
        inline bool is_binary(EW e)
        {
            return e == EW::Add || e == EW::Sub || e == EW::Mul || e == EW::Div ||
                   e == EW::AddScale;
        }

        // Meta-ops the CUDA kernels in ops/cuda_meta.cu implement.  The set is the
        // same one the unfused CUDA backend covers, so a fused device graph stays
        // bit-identical to the unfused one (device intrinsics, not host libm).
        inline bool cuda_stage(EW e)
        {
            return e == EW::Scale || e == EW::Add || e == EW::Mul || e == EW::Silu ||
                   e == EW::Sigmoid || e == EW::Tanh || e == EW::GeluTanh;
        }

        // Tape's BF16-autocast policy for the kernel that is currently running.
        // A stage's `round` bit says "this op was BF16-tagged"; whether that
        // rounding is in effect is a runtime policy decision, so the two are ANDed
        // where the tile loop reads them.
        inline bool &bf16_flag() noexcept
        {
            static thread_local bool f = false;
            return f;
        }

        // One meta-op instance: which op + the scalars it was configured with.
        struct stage
        {
            EW op = EW::Scale;
            float k = 0.f;        // Scale / AddScale factor
            float lo = 0.f, hi = 0.f; // Clamp bounds
            bool round = false;   // this op was BF16-tagged -> round its output here
            bool round_z = false; // ... and its second operand (binary stages)
        };

        template <EW E> struct trait
        {
            static constexpr bool binary = false;
        };

        // ---- unary meta-ops -----------------------------------------------
        template <> struct trait<EW::Scale>
        {
            static constexpr bool binary = false;
            static inline float f(float x, float, const stage &s) { return x * s.k; }
            static inline float gx(float, float, float, const stage &s) { return s.k; }
            static inline float gz(float, float, float, const stage &) { return 0.f; }
        };
        template <> struct trait<EW::Clamp>
        {
            static constexpr bool binary = false;
            static inline float f(float x, float, const stage &s)
            {
                return x < s.lo ? s.lo : (x > s.hi ? s.hi : x);
            }
            static inline float gx(float x, float, float, const stage &s)
            {
                return (x >= s.lo && x <= s.hi) ? 1.f : 0.f;
            }
            static inline float gz(float, float, float, const stage &) { return 0.f; }
        };
        // Activation stages delegate to the element-wise functors in
        // ops/elementwise.hpp: same f, same df, same bits.
#define TAPE_META_ACT(NAME, ENUM, FUNCTOR)                                                  \
    template <> struct trait<EW::ENUM>                                                      \
    {                                                                                       \
        static constexpr bool binary = false;                                               \
        static inline float f(float x, float, const stage &)                                 \
        {                                                                                   \
            return ew::FUNCTOR<float>::f(x);                                                \
        }                                                                                   \
        static inline float gx(float x, float y, float, const stage &)                       \
        {                                                                                   \
            return ew::FUNCTOR<float>::df(x, y);                                            \
        }                                                                                   \
        static inline float gz(float, float, float, const stage &) { return 0.f; }           \
    };
        TAPE_META_ACT(relu, Relu, relu_f)
        TAPE_META_ACT(silu, Silu, silu_f)
        TAPE_META_ACT(sigmoid, Sigmoid, sigmoid_f)
        TAPE_META_ACT(tanh, Tanh, tanh_f)
        TAPE_META_ACT(gelu_tanh, GeluTanh, gelu_tanh_f)
#undef TAPE_META_ACT

        // ---- binary meta-ops (the chain value is operand a, `z` is operand b) ----
        template <> struct trait<EW::Add>
        {
            static constexpr bool binary = true;
            static inline float f(float x, float z, const stage &) { return x + z; }
            static inline float gx(float, float, float, const stage &) { return 1.f; }
            static inline float gz(float, float, float, const stage &) { return 1.f; }
        };
        template <> struct trait<EW::Sub>
        {
            static constexpr bool binary = true;
            static inline float f(float x, float z, const stage &) { return x - z; }
            static inline float gx(float, float, float, const stage &) { return 1.f; }
            static inline float gz(float, float, float, const stage &) { return -1.f; }
        };
        template <> struct trait<EW::Mul>
        {
            static constexpr bool binary = true;
            static inline float f(float x, float z, const stage &) { return x * z; }
            static inline float gx(float, float, float z, const stage &) { return z; }
            static inline float gz(float x, float, float, const stage &) { return x; }
        };
        template <> struct trait<EW::Div>
        {
            static constexpr bool binary = true;
            static inline float f(float x, float z, const stage &) { return x / z; }
            static inline float gx(float, float, float z, const stage &) { return 1.f / z; }
            static inline float gz(float x, float, float z, const stage &)
            {
                return -x / (z * z);
            }
        };
        template <> struct trait<EW::AddScale>
        {
            static constexpr bool binary = true;
            static inline float f(float x, float z, const stage &s) { return x + s.k * z; }
            static inline float gx(float, float, float, const stage &) { return 1.f; }
            static inline float gz(float, float, float, const stage &s) { return s.k; }
        };

        // ---- tile kernels ---------------------------------------------------
        // A tile is a few KB of floats: it stays in L1 between stages, so a
        // k-stage chain reads its input once instead of once per stage.
        constexpr long long kTile = 512; // floats (2 KB per buffer)
        constexpr int kMaxStages = 3;    // admission enforces this bound

#if !defined(_MSC_VER)
#define TAPE_SIMD _Pragma("omp simd")
#else
#define TAPE_SIMD
#endif

        // dst = f(src[, z]) over one tile.  A BF16-tagged op rounds *its inputs* (the
        // engine's prepare_inputs) and *its output* (the engine's round-after-fw), so
        // a stage does both around its own computation: that is exactly what the
        // unfused operator pair does, and it keeps the value written to the
        // intermediate tensor bit-identical to the unfused one.
        template <EW E>
        inline void apply_stage(const stage &s, const float *z, const float *src, float *dst,
                                long long n)
        {
            const bool rb = s.round && bf16_flag();
            if constexpr (trait<E>::binary)
            {
                if (rb)
                    for (long long i = 0; i < n; ++i)
                        dst[i] = bf16_round(trait<E>::f(bf16_round(src[i]), z[i], s));
                else
                    for (long long i = 0; i < n; ++i) dst[i] = trait<E>::f(src[i], z[i], s);
            }
            else
            {
                (void)z;
                if (rb)
                    for (long long i = 0; i < n; ++i)
                        dst[i] = bf16_round(trait<E>::f(bf16_round(src[i]), 0.f, s));
                else
                    for (long long i = 0; i < n; ++i) dst[i] = trait<E>::f(src[i], 0.f, s);
            }
        }

        // Reverse-mode step over one tile: g holds dL/d(stage output) and is
        // replaced by dL/d(stage input); gz accumulates dL/dz for binary stages.
        // The product order matches the unfused kernels (d * g, commutative).
        template <EW E>
        inline void adjoint_stage(const stage &s, const float *x, const float *y, const float *z,
                                  float *g, float *gz, long long n)
        {
            const bool rb = s.round && bf16_flag();
            if constexpr (trait<E>::binary)
            {
                for (long long i = 0; i < n; ++i)
                {
                    const float gi = g[i];
                    const float xi = rb ? bf16_round(x[i]) : x[i];
                    if (gz) gz[i] += gi * trait<E>::gz(xi, y[i], z[i], s);
                    g[i] = gi * trait<E>::gx(xi, y[i], z[i], s);
                }
            }
            else
            {
                (void)z;
                (void)gz;
                for (long long i = 0; i < n; ++i)
                {
                    const float xi = rb ? bf16_round(x[i]) : x[i];
                    g[i] = g[i] * trait<E>::gx(xi, y[i], 0.f, s);
                }
            }
        }

        // Runtime stage -> compile-time trait.  Dispatched once per tile, not per
        // element, so the switch is amortised over kTile values.
        inline void apply_dispatch(const stage &s, const float *z, const float *src, float *dst,
                                   long long n)
        {
            switch (s.op)
            {
            case EW::Scale:     apply_stage<EW::Scale>(s, z, src, dst, n); break;
            case EW::Clamp:     apply_stage<EW::Clamp>(s, z, src, dst, n); break;
            case EW::Add:       apply_stage<EW::Add>(s, z, src, dst, n); break;
            case EW::Sub:       apply_stage<EW::Sub>(s, z, src, dst, n); break;
            case EW::Mul:       apply_stage<EW::Mul>(s, z, src, dst, n); break;
            case EW::Div:       apply_stage<EW::Div>(s, z, src, dst, n); break;
            case EW::AddScale:  apply_stage<EW::AddScale>(s, z, src, dst, n); break;
            case EW::Relu:      apply_stage<EW::Relu>(s, z, src, dst, n); break;
            case EW::Silu:      apply_stage<EW::Silu>(s, z, src, dst, n); break;
            case EW::Sigmoid:   apply_stage<EW::Sigmoid>(s, z, src, dst, n); break;
            case EW::Tanh:      apply_stage<EW::Tanh>(s, z, src, dst, n); break;
            default:            apply_stage<EW::GeluTanh>(s, z, src, dst, n); break;
            }
        }
        inline void adjoint_dispatch(const stage &s, const float *x, const float *y,
                                     const float *z, float *g, float *gz, long long n)
        {
            switch (s.op)
            {
            case EW::Scale:     adjoint_stage<EW::Scale>(s, x, y, z, g, gz, n); break;
            case EW::Clamp:     adjoint_stage<EW::Clamp>(s, x, y, z, g, gz, n); break;
            case EW::Add:       adjoint_stage<EW::Add>(s, x, y, z, g, gz, n); break;
            case EW::Sub:       adjoint_stage<EW::Sub>(s, x, y, z, g, gz, n); break;
            case EW::Mul:       adjoint_stage<EW::Mul>(s, x, y, z, g, gz, n); break;
            case EW::Div:       adjoint_stage<EW::Div>(s, x, y, z, g, gz, n); break;
            case EW::AddScale:  adjoint_stage<EW::AddScale>(s, x, y, z, g, gz, n); break;
            case EW::Relu:      adjoint_stage<EW::Relu>(s, x, y, z, g, gz, n); break;
            case EW::Silu:      adjoint_stage<EW::Silu>(s, x, y, z, g, gz, n); break;
            case EW::Sigmoid:   adjoint_stage<EW::Sigmoid>(s, x, y, z, g, gz, n); break;
            case EW::Tanh:      adjoint_stage<EW::Tanh>(s, x, y, z, g, gz, n); break;
            default:            adjoint_stage<EW::GeluTanh>(s, x, y, z, g, gz, n); break;
            }
        }

        // ---- per-op state, shared by the three families ---------------------
        template <typename T>
        struct ew_state
        {
            std::vector<stage> stages;      // the meta-op sequence
            int red = 0;                    // 0 = sum_all, 1 = sum over the last axis
            int producer = 0;               // 0 = linear, 1 = matmul
            int bias_slot = -1, z_slot = -1;
            bool gemm_round = false;        // the producer was BF16-tagged
            void adopt(const ew_state &f)
            {
                stages = f.stages;
                red = f.red;
                producer = f.producer;
                bias_slot = f.bias_slot;
                z_slot = f.z_slot;
                gemm_round = f.gemm_round;
            }
        };

        // ---- factories ------------------------------------------------------
        // ====================================================================
        // Family 1: ew_chain — k elementwise stages over one tensor
        //   in : {x} or {x, z}
        //   out: {y, mid_0 .. mid_{k-2}}   (mid_j = output of stage j, y = last)
        //
        // Every stage reads the tensor the previous one wrote and writes its own
        // output tensor; the tile loop keeps that hand-off inside L1 without ever
        // copying through a scratch buffer.  The backward reads the same tensors
        // instead of recomputing them (they are outputs of the op, so they already
        // hold what the unfused operators would have read).
        // ====================================================================
        template <typename T>
        void ew_chain_fw(ExecContext<T> &c)
        {
            using tensor_t = TensorN::Tensor<T>;
            auto &st = state_ref<ew_state<T>>(*c.cache);
            const std::vector<stage> &S = st.stages;
            const int k = (int)S.size();
            bf16_flag() = c.bf16;
            if constexpr (!std::is_same_v<T, float>)
            {
                tape_fail("ew_chain: float tapes only");
            }
            else
            {
                auto &x = *c.in[0];
                const tensor_t *zt = c.in.size() > 1 ? c.in[1] : nullptr;
                for (auto *o : c.out) out_like(*o, x.shape());
                const float *px = x.raw_data();
                const float *pz = zt ? zt->raw_data() : nullptr;
                const long long n = (long long)x.size();
                auto out_of = [&](int j) -> float * {
                    return ((j == k - 1) ? c.out[0] : c.out[1 + j])->raw_data();
                };
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long t0 = 0; t0 < n; t0 += kTile)
                {
                    const long long m = std::min(kTile, n - t0);
                    for (int j = 0; j < k; ++j)
                    {
                        const float *src = (j == 0) ? px + t0 : out_of(j - 1) + t0;
                        apply_dispatch(S[j], pz ? pz + t0 : nullptr, src, out_of(j) + t0, m);
                    }
                }
            }
        }

        template <typename T>
        void ew_chain_bw(ExecContext<T> &c)
        {
            using tensor_t = TensorN::Tensor<T>;
            auto &st = state_ref<ew_state<T>>(*c.cache);
            const std::vector<stage> &S = st.stages;
            const int k = (int)S.size();
            bf16_flag() = c.bf16;
            if (c.gout.empty() || !c.gout[0]) return;
            if constexpr (!std::is_same_v<T, float>) return;
            else
            {
                auto &x = *c.in[0];
                const tensor_t *zt = c.in.size() > 1 ? c.in[1] : nullptr;
                const float *px = x.raw_data();
                const float *pz = zt ? zt->raw_data() : nullptr;
                const float *py = c.gout[0]->raw_data();
                float *gx_out = (c.gin.size() > 0 && c.gin[0] && c.gin[0]->size() == x.size())
                                    ? c.gin[0]->raw_data() : nullptr;
                float *gz_out = (c.gin.size() > 1 && c.gin[1] && c.gin[1]->size() == x.size())
                                    ? c.gin[1]->raw_data() : nullptr;
                const long long n = (long long)x.size();
                auto out_of = [&](int j) -> const float * {
                    return ((j == k - 1) ? c.out[0] : c.out[1 + j])->raw_data();
                };
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long t0 = 0; t0 < n; t0 += kTile)
                {
                    const long long m = std::min(kTile, n - t0);
                    float g[kTile]; // dL/d(current stage output), starts at dL/dy
                    std::memcpy(g, py + t0, (size_t)m * sizeof(float));
                    for (int j = k - 1; j >= 0; --j)
                    {
                        if (j < k - 1 && c.gout.size() > (size_t)(1 + j) && c.gout[1 + j])
                        {
                            float *gp = c.gout[1 + j]->raw_data() + t0;
                            for (long long i = 0; i < m; ++i) gp[i] += g[i];
                        }
                        const float *xj = (j == 0) ? px + t0 : out_of(j - 1) + t0;
                        adjoint_dispatch(S[j], xj, out_of(j) + t0, pz ? pz + t0 : nullptr, g,
                                         gz_out ? gz_out + t0 : nullptr, m);
                    }
                    if (gx_out)
                    {
                        float *gx = gx_out + t0;
                        for (long long i = 0; i < m; ++i) gx[i] += g[i];
                    }
                }
            }
        }

        // ====================================================================
        // Family 2: ew_reduce — elementwise stages then a reduction
        //   in : {x} or {x, z}
        //   out: {y, mid_0 .. mid_{k-1}}   (every stage output is kept)
        //   red: 0 = sum_all (double accumulator, storage order)
        //        1 = sum over the last axis (per-row float accumulator; reserved:
        //            the rewrite cannot know the axis is last at graph-build time)
        // ====================================================================
        template <typename T>
        void ew_reduce_fw(ExecContext<T> &c)
        {
            using tensor_t = TensorN::Tensor<T>;
            auto &st = state_ref<ew_state<T>>(*c.cache);
            const std::vector<stage> &S = st.stages;
            const int k = (int)S.size();
            bf16_flag() = c.bf16;
            if constexpr (!std::is_same_v<T, float>)
            {
                tape_fail("ew_reduce: float tapes only");
            }
            else
            {
                auto &x = *c.in[0];
                const tensor_t *zt = c.in.size() > 1 ? c.in[1] : nullptr;
                for (size_t i = 1; i < c.out.size(); ++i) out_like(*c.out[i], x.shape());
                const float *px = x.raw_data();
                const float *pz = zt ? zt->raw_data() : nullptr;
                auto &y = *c.out[0];
                auto mid_of = [&](int j) -> float * { return c.out[1 + j]->raw_data(); };
                if (st.red == 0)
                {
                    out_like(y, {1});
                    const long long n = (long long)x.size();
                    // the elementwise stages are embarrassingly parallel ...
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long t0 = 0; t0 < n; t0 += kTile)
                    {
                        const long long m = std::min(kTile, n - t0);
                        for (int j = 0; j < k; ++j)
                        {
                            const float *src = (j == 0) ? px + t0 : mid_of(j - 1) + t0;
                            apply_dispatch(S[j], pz ? pz + t0 : nullptr, src, mid_of(j) + t0, m);
                        }
                    }
                    // ... and only the accumulation stays sequential, because the
                    // unfused sum_all sums in storage order into a double.
                    double acc = 0.0;
                    const float *v = mid_of(k - 1);
                    for (long long i = 0; i < n; ++i) acc += (double)v[i];
                    y.raw_data()[0] = from_num<T>((float)acc);
                }
                else
                {
                    const long long N = (long long)x.shape().back();
                    const long long M = (long long)x.size() / N;
                    std::vector<size_t> osh(x.shape().begin(), x.shape().end() - 1);
                    out_like(y, osh);
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long r = 0; r < M; ++r)
                    {
                        const long long base = r * N;
                        float acc = 0.f; // per-row float accumulator, column order kept
                        for (long long c0 = 0; c0 < N; c0 += kTile)
                        {
                            const long long m = std::min(kTile, N - c0);
                            const long long off = base + c0;
                            for (int j = 0; j < k; ++j)
                            {
                                const float *src = (j == 0) ? px + off : mid_of(j - 1) + off;
                                apply_dispatch(S[j], pz ? pz + off : nullptr, src,
                                               mid_of(j) + off, m);
                            }
                            const float *v = mid_of(k - 1) + off;
                            for (long long i = 0; i < m; ++i) acc += v[i];
                        }
                        y.raw_data()[r] = from_num<T>(acc);
                    }
                }
            }
        }

        template <typename T>
        void ew_reduce_bw(ExecContext<T> &c)
        {
            using tensor_t = TensorN::Tensor<T>;
            auto &st = state_ref<ew_state<T>>(*c.cache);
            const std::vector<stage> &S = st.stages;
            const int k = (int)S.size();
            bf16_flag() = c.bf16;
            if (c.gout.empty() || !c.gout[0]) return;
            if constexpr (!std::is_same_v<T, float>) return;
            else
            {
                auto &x = *c.in[0];
                const tensor_t *zt = c.in.size() > 1 ? c.in[1] : nullptr;
                const float *px = x.raw_data();
                const float *pz = zt ? zt->raw_data() : nullptr;
                float *gx_out = (c.gin.size() > 0 && c.gin[0] && c.gin[0]->size() == x.size())
                                    ? c.gin[0]->raw_data() : nullptr;
                float *gz_out = (c.gin.size() > 1 && c.gin[1] && c.gin[1]->size() == x.size())
                                    ? c.gin[1]->raw_data() : nullptr;
                const float *pg = c.gout[0]->raw_data();
                auto mid_of = [&](int j) -> const float * { return c.out[1 + j]->raw_data(); };
                const long long n = (long long)x.size();
                if (st.red == 0)
                {
                    // sum_all: every element sees the same scalar seed, so the tiles
                    // are independent and parallelise.
                    const float gseed = pg[0];
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long t0 = 0; t0 < n; t0 += kTile)
                    {
                        const long long m = std::min(kTile, n - t0);
                        float g[kTile];
                        for (long long i = 0; i < m; ++i) g[i] = gseed;
                        for (int j = k - 1; j >= 0; --j)
                        {
                            if (c.gout.size() > (size_t)(1 + j) && c.gout[1 + j])
                            {
                                float *gp = c.gout[1 + j]->raw_data() + t0;
                                for (long long i = 0; i < m; ++i) gp[i] += g[i];
                            }
                            const float *xj = (j == 0) ? px + t0 : mid_of(j - 1) + t0;
                            adjoint_dispatch(S[j], xj, mid_of(j) + t0,
                                             pz ? pz + t0 : nullptr, g,
                                             gz_out ? gz_out + t0 : nullptr, m);
                        }
                        if (gx_out)
                        {
                            float *gx = gx_out + t0;
                            for (long long i = 0; i < m; ++i) gx[i] += g[i];
                        }
                    }
                    return;
                }
                const long long N = (long long)x.shape().back();
                const long long M = n / N;
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long r = 0; r < M; ++r)
                {
                    const float gseed = pg[r];
                    const long long base = r * N;
                    for (long long c0 = 0; c0 < N; c0 += kTile)
                    {
                        const long long m = std::min(kTile, N - c0);
                        const long long off = base + c0;
                        float g[kTile];
                        for (long long i = 0; i < m; ++i) g[i] = gseed; // dL/d(reduce input)
                        for (int j = k - 1; j >= 0; --j)
                        {
                            if (c.gout.size() > (size_t)(1 + j) && c.gout[1 + j])
                            {
                                float *gp = c.gout[1 + j]->raw_data() + off;
                                for (long long i = 0; i < m; ++i) gp[i] += g[i];
                            }
                            const float *xj = (j == 0) ? px + off : mid_of(j - 1) + off;
                            adjoint_dispatch(S[j], xj, mid_of(j) + off,
                                             pz ? pz + off : nullptr, g,
                                             gz_out ? gz_out + off : nullptr, m);
                        }
                        if (gx_out)
                        {
                            float *gx = gx_out + off;
                            for (long long i = 0; i < m; ++i) gx[i] += g[i];
                        }
                    }
                }
            }
        }

        // ====================================================================
        // Family 3: gemm_epi — GEMM (+bias) then elementwise epilogue stages
        //   in : linear  {x, W, b?, z?}      (bias at slot 2 when present)
        //        matmul  {A, B, z?}
        //   out: {y, mid0, epi_mid_0 .. epi_mid_{k-2}}
        //        mid0  = the producer's output (GEMM, +bias, rounded like the producer)
        //        mid_j = output of epilogue stage j
        // ====================================================================
        template <typename T>
        void gemm_epi_fw(ExecContext<T> &c)
        {
            using tensor_t = TensorN::Tensor<T>;
            auto &st = state_ref<ew_state<T>>(*c.cache);
            const std::vector<stage> &S = st.stages;
            const int k = (int)S.size();
            bf16_flag() = c.bf16;
            if constexpr (!std::is_same_v<T, float>)
            {
                tape_fail("gemm_epi: float tapes only");
            }
            else
            {
                if (c.out.size() < 2 || !c.out[1]) tape_fail("gemm_epi: missing GEMM output");
                tensor_t *mid0 = c.out[1];
                const bool has_bias = st.bias_slot >= 0;
                // Does the GEMM kernel add the bias itself?  The unfused `linear`
                // does on the in-house path (the bias is the initial accumulator)
                // and does not on the OpenBLAS path (bias is a later pass).  We
                // follow whichever the unfused op would have taken so the bits
                // match; on the OpenBLAS path the bias is folded into the epilogue
                // pass, which is where the saved pass comes from.
                bool bias_in_gemm = has_bias;
#if TAPE_HAS_OPENBLAS
                if (st.producer == 0 && has_bias)
                {
                    auto &x = *c.in[0];
                    auto &w = *c.in[1];
                    if (x.shape().size() == 2 && w.shape().size() == 2)
                        bias_in_gemm =
                            !blas_ok((long long)x.shape()[0] * w.shape()[0] * x.shape()[1]);
                }
#endif
                ExecContext<T> g{};
                tensor_t *mp = mid0;
                g.in = std::span<tensor_t *>(c.in.data(), bias_in_gemm ? (size_t)3 : (size_t)2);
                g.out = std::span<tensor_t *>(&mp, 1);
                if (st.producer == 0) mm::linear_fw<T>(g);
                else mm::matmul_fw<T>(g);

                const auto &sh = mid0->shape();
                if (sh.size() != 2) tape_fail("gemm_epi: GEMM output must be 2-D");
                const long long M = (long long)sh[0], N = (long long)sh[1];
                // every output has the GEMM's shape (mid0 was resized by the GEMM kernel)
                for (auto *o : c.out) out_like(*o, sh);
                const float *pb = (has_bias && !bias_in_gemm) ? c.in[st.bias_slot]->raw_data()
                                                             : nullptr;
                const float *pz = st.z_slot >= 0 ? c.in[st.z_slot]->raw_data() : nullptr;
                float *pm = mid0->raw_data();
                auto out_of = [&](int j) -> float * {
                    return ((j == k - 1) ? c.out[0] : c.out[2 + j])->raw_data();
                };
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long m = 0; m < M; ++m)
                    for (long long c0 = 0; c0 < N; c0 += kTile)
                    {
                        const long long len = std::min(kTile, N - c0);
                        const long long off = m * N + c0;
                        // mid0: +bias (OpenBLAS path) and the producer's rounding, in
                        // place — mid0 is the producer's output and must stay exact.
                        if (pb)
                            for (long long i = 0; i < len; ++i) pm[off + i] += pb[c0 + i];
                        if (st.gemm_round && c.bf16)
                            for (long long i = 0; i < len; ++i)
                                pm[off + i] = bf16_round(pm[off + i]);
                        for (int j = 0; j < k; ++j)
                        {
                            const float *src = (j == 0) ? pm + off : out_of(j - 1) + off;
                            apply_dispatch(S[j], pz ? pz + off : nullptr, src, out_of(j) + off,
                                           len);
                        }
                    }
            }
        }

        template <typename T>
        void gemm_epi_bw(ExecContext<T> &c)
        {
            using tensor_t = TensorN::Tensor<T>;
            auto &st = state_ref<ew_state<T>>(*c.cache);
            const std::vector<stage> &S = st.stages;
            const int k = (int)S.size();
            bf16_flag() = c.bf16;
            if (c.gout.empty() || !c.gout[0]) return;
            if constexpr (!std::is_same_v<T, float>) return;
            else
            {
                if (c.out.size() < 2 || !c.out[1]) return;
                if (c.gout.size() < 2 || !c.gout[1]) return;
                tensor_t *mid0 = c.out[1];
                tensor_t *dmid = c.gout[1]; // dL/dmid0 lands in the producer's grad buffer
                const auto &sh = mid0->shape();
                const long long M = (long long)sh[0], N = (long long)sh[1];
                const float *pm = mid0->raw_data();
                const float *py = c.gout[0]->raw_data();
                const float *pz = st.z_slot >= 0 ? c.in[st.z_slot]->raw_data() : nullptr;
                float *gz_out = (st.z_slot >= 0 && c.gin.size() > (size_t)st.z_slot &&
                                 c.gin[st.z_slot])
                                    ? c.gin[st.z_slot]->raw_data() : nullptr;
                auto out_of = [&](int j) -> const float * {
                    return ((j == k - 1) ? c.out[0] : c.out[2 + j])->raw_data();
                };
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long m = 0; m < M; ++m)
                    for (long long c0 = 0; c0 < N; c0 += kTile)
                    {
                        const long long len = std::min(kTile, N - c0);
                        const long long off = m * N + c0;
                        if (k == 0)
                        {
                            float *gp = dmid->raw_data() + off;
                            for (long long i = 0; i < len; ++i) gp[i] += py[off + i];
                            continue;
                        }
                        float g[kTile];
                        std::memcpy(g, py + off, (size_t)len * sizeof(float));
                        for (int j = k - 1; j >= 0; --j)
                        {
                            if (j < k - 1 && c.gout.size() > (size_t)(2 + j) && c.gout[2 + j])
                            {
                                float *gp = c.gout[2 + j]->raw_data() + off;
                                for (long long i = 0; i < len; ++i) gp[i] += g[i];
                            }
                            const float *xj = (j == 0) ? pm + off : out_of(j - 1) + off;
                            adjoint_dispatch(S[j], xj, out_of(j) + off, pz ? pz + off : nullptr,
                                             g, gz_out ? gz_out + off : nullptr, len);
                        }
                        float *gp = dmid->raw_data() + off;
                        for (long long i = 0; i < len; ++i) gp[i] += g[i];
                    }

                // the producer's backward, with dL/dmid0 substituted for its gout
                const int nb = (st.bias_slot >= 0) ? 3 : 2;
                ExecContext<T> g2{};
                g2.in = std::span<tensor_t *>(c.in.data(), (size_t)nb);
                g2.gin = std::span<tensor_t *>(c.gin.data(), std::min((size_t)nb, c.gin.size()));
                g2.gout = std::span<tensor_t *>(&dmid, 1);
                g2.cache = c.cache;
                g2.bcfg = c.bcfg;
                g2.bf16 = c.bf16;
                if (st.producer == 0) mm::linear_bw<T>(g2);
                else mm::matmul_bw<T>(g2);
            }
        }


        template <typename T>
        op<T> make_ew_chain(std::string n, std::vector<std::string> ins,
                            std::vector<std::string> outs, std::vector<stage> stages,
                            bool round_in, bool round_out)
        {
            auto stt = std::make_shared<ew_state<T>>();
            stt->stages = std::move(stages);
            auto o = make_op<T>(std::move(n), std::move(ins), std::move(outs), &ew_chain_fw<T>,
                                &ew_chain_bw<T>, dtype_t::Float16);
            o.kind = "ew_chain";
            o.round_inputs = round_in;
            o.round_outputs = round_out;
            o.cache = stt;
            o.adopt = &adopt_ptr_state<ew_state<T>>;
            return o;
        }

        template <typename T>
        op<T> make_ew_reduce(std::string n, std::vector<std::string> ins,
                             std::vector<std::string> outs, std::vector<stage> stages, int red,
                             bool round_in, bool round_out)
        {
            auto stt = std::make_shared<ew_state<T>>();
            stt->stages = std::move(stages);
            stt->red = red;
            auto o = make_op<T>(std::move(n), std::move(ins), std::move(outs), &ew_reduce_fw<T>,
                                &ew_reduce_bw<T>, dtype_t::Float16);
            o.kind = "ew_reduce";
            o.round_inputs = round_in;
            o.round_outputs = round_out;
            o.cache = stt;
            o.adopt = &adopt_ptr_state<ew_state<T>>;
            return o;
        }

        template <typename T>
        op<T> make_gemm_epi(std::string n, std::vector<std::string> ins,
                            std::vector<std::string> outs, std::vector<stage> stages,
                            int producer, int bias_slot, int z_slot, bool gemm_round,
                            bool round_in, bool round_out)
        {
            auto stt = std::make_shared<ew_state<T>>();
            stt->stages = std::move(stages);
            stt->producer = producer;
            stt->bias_slot = bias_slot;
            stt->z_slot = z_slot;
            stt->gemm_round = gemm_round;
            auto o = make_op<T>(std::move(n), std::move(ins), std::move(outs), &gemm_epi_fw<T>,
                                &gemm_epi_bw<T>, dtype_t::Float16);
            o.kind = "gemm_epi";
            o.round_inputs = round_in;
            o.round_outputs = round_out;
            o.cache = stt;
            o.adopt = &adopt_ptr_state<ew_state<T>>;
            return o;
        }

    } // namespace meta
} // namespace Tape

#endif // __TAPE_OPS_META_H__
