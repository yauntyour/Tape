#ifndef __TAPE_OPS_H__
#define __TAPE_OPS_H__
// ============================================================================
// ops/ops.hpp — operator base for the Tape engine.
//
// An operator is a *descriptor*: a unique name, a zero-copy list of input and
// output tensor pointers (resolved into the Tape's tensor store), two plain
// function pointers (fw / bw) and a precision contract (min_dtype = the lowest
// compute precision the operator tolerates, compute_dtype = the precision it is
// designed for).  Nothing here allocates or copies tensor data: inputs/outputs
// are views into the engine's hash table.
//
// Every operator implements both directions:
//   fw(ExecContext&) : out  <- op(in)                 (allocation happens here)
//   bw(ExecContext&) : gin += d(op)/d(in) * gout      (accumulating)
//
// The kernels are true function pointers, so both execution strategies dispatch
// without virtual calls:
//   * dynamic graph  : Tape<T> schedules op<T> objects across a thread pool;
//   * static  graph  : graph<node<...>...> unrolls the same kernel pointers at
//                      compile time (see Tape.hpp).
// ============================================================================

#include "../TensorN/core/operations.hpp"   // Tensor, math, softmax, ...
#include "../TensorN/core/BLAS/blas_tensor.hpp"
#include "../TensorN/core/dtypes.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace Tape
{
    using TensorN::dtype_t;
    using TensorN::dtype_of;

    // ------------------------------------------------------------------
    // Errors
    // ------------------------------------------------------------------
    class TapeError : public std::runtime_error
    {
    public:
        explicit TapeError(const std::string &msg)
            : std::runtime_error("[Tape] " + msg) {}
    };

    [[noreturn]] inline void tape_fail(const std::string &msg) { throw TapeError(msg); }

    // Memory exhaustion.  Deliberately a TapeError subclass so a driver can tell
    // "the job does not fit" apart from any other engine failure and exit
    // cleanly instead of crashing: the budget is checked once at startup
    // (without allocating), everything after that is whatever the allocator
    // reports at the moment it fails.
    class TapeOomError : public TapeError
    {
    public:
        explicit TapeOomError(const std::string &msg) : TapeError(msg) {}
    };

    [[noreturn]] inline void tape_oom(const std::string &msg) { throw TapeOomError(msg); }

    // ------------------------------------------------------------------
    // Precision ordering: rank(dtype) is a total order on "compute width".
    // The engine refuses to run an operator on a dtype narrower than the
    // operator's declared min_dtype.
    // ------------------------------------------------------------------
    constexpr int dtype_rank(dtype_t d) noexcept
    {
        switch (d)
        {
        case dtype_t::UInt8:
        case dtype_t::Int8:      return 1;
        case dtype_t::Float16:   return 2;
        case dtype_t::BFloat16:  return 3;
        case dtype_t::Int16:     return 3;
        case dtype_t::TF32:      return 4;
        case dtype_t::Float32:   return 5;
        case dtype_t::Int32:     return 5;
        case dtype_t::Float64:   return 6;
        case dtype_t::Int64:     return 6;
        default:                 return 0;
        }
    }

    inline bool dtype_ok(dtype_t min_required, dtype_t actual)
    {
        return dtype_rank(actual) >= dtype_rank(min_required);
    }

    // ------------------------------------------------------------------
    // Backward-time loss context (owned by Tape::Optimizer).
    // Scalar losses read their scale from here instead of relying on how the
    // caller wired op_add/op_scale around them.
    // ------------------------------------------------------------------
    struct BackwardConfig
    {
        float ce_scale = 1.f;    // cross-entropy / head loss
        float aux_scale = 1.f;   // auxiliary (balance/MoE) losses
        float accum_scale = 1.f; // gradient-accumulation mean (1/grad_accum)
        bool accumulate = false; // keep existing grads (micro-batch loop)
    };

    // ------------------------------------------------------------------
    // Execution context: a *zero-copy* view over an operator's operands.
    //   in   : immutable input tensors
    //   out  : output tensors (a kernel may assign a fresh buffer)
    //   gin  : accumulated gradient w.r.t. each input   (forward-mode index)
    //   gout : incoming gradient w.r.t. each output
    //   cache: op-private state saved by fw for bw (std::any)
    //   bcfg : loss-scale context, read by CE/aux losses at backward time
    // The spans point directly into the owning op<tensor>; no data is copied.
    // ------------------------------------------------------------------
    template <typename T>
    struct ExecContext
    {
        using tensor_t = TensorN::Tensor<T>;
        std::span<tensor_t *> in;
        std::span<tensor_t *> out;
        std::span<tensor_t *> gin;
        std::span<tensor_t *> gout;
        std::any *cache = nullptr;
        const BackwardConfig *bcfg = nullptr;
        // Tape's BF16-autocast policy at call time.  The engine rounds BF16-tagged
        // op outputs after the kernel returns, so a fused op that has to reproduce
        // an *intermediate* rounding point inside its own kernel (see ops/fused.hpp)
        // needs to know whether that rounding is in effect.
        bool bf16 = false;
    };

    template <typename T>
    using kernel_fn = void (*)(ExecContext<T> &);

    // ------------------------------------------------------------------
    // OpenMP coordination. libgomp can deadlock when several *foreign*
    // threads (the Tape worker pool) enter parallel regions concurrently, so
    // kernels consult omp_ok(): worker threads run the (serial) fallback while
    // the calling thread keeps intra-op OpenMP. The dynamic engine already
    // provides operator-level parallelism.
    //
    // Second half of the rule: a team launch costs ~10-30 us on a many-core
    // box, so a kernel whose operands are small is faster serially. The tape's
    // dispatcher gives every kernel the size of the op it is about to run
    // (omp_work_scope) and omp_ok() closes the region below a floor. Outside a
    // dispatch (optimizer, app code) the hint is "unbounded", which keeps the
    // original meaning of omp_ok() there. TAPE_OMP_MIN tunes the floor.
    // ------------------------------------------------------------------
    inline bool &worker_flag() noexcept
    {
        static thread_local bool f = false;
        return f;
    }
    inline long long &omp_work() noexcept
    {
        static thread_local long long w = (long long)1 << 60; // unbounded
        return w;
    }
    inline long long omp_min_elems() noexcept
    {
        static const long long v = [] {
            const char *e = std::getenv("TAPE_OMP_MIN");
            return e ? std::atoll(e) : (long long)262144;
        }();
        return v;
    }
    // Sets the work hint for the current op (nested scopes keep the smaller).
    struct omp_work_scope
    {
        long long prev;
        explicit omp_work_scope(long long n) : prev(omp_work())
        {
            if (n > 0 && n < prev) omp_work() = n;
        }
        ~omp_work_scope() { omp_work() = prev; }
        omp_work_scope(const omp_work_scope &) = delete;
        omp_work_scope &operator=(const omp_work_scope &) = delete;
    };
    inline bool omp_ok() noexcept
    {
        return !worker_flag() && omp_work() >= omp_min_elems();
    }
    // "May this thread enter a foreign threaded library (OpenBLAS) right now,
    // and is the GEMM big enough to be worth it?"  Two independent reasons to
    // say no: pool workers must not enter concurrently (worker_flag), and below
    // ~1M MACs the library call plus its thread team costs more than the
    // in-house SIMD path it replaces.  TAPE_BLAS_MIN=<macs> tunes the floor
    // (0 = always prefer BLAS).
    inline long long blas_min_macs() noexcept
    {
        static const long long v = [] {
            const char *e = std::getenv("TAPE_BLAS_MIN");
            return e ? std::atoll(e) : (long long)(1 << 20);
        }();
        return v;
    }
    inline bool blas_ok(long long macs) noexcept
    {
        return !worker_flag() && macs >= blas_min_macs();
    }
    // The worker-flag half alone, for callers that only need the concurrency
    // question (e.g. a batched BLAS path that is already size-checked).
    inline bool blas_safe() noexcept { return !worker_flag(); }

    // Team position / size for kernels that keep a per-thread scratch buffer:
    // the buffer is sized omp_team_size() * per_thread and indexed with
    // omp_tid(), so the kernel never allocates on the hot path (0 / 1 outside a
    // parallel region or without OpenMP).
    inline int omp_tid() noexcept
    {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
    }
    inline int omp_team_size() noexcept
    {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }
    // Ensure `buf` holds at least `n` floats; no-op once it does.
    inline float *scratch_of(std::vector<float> &buf, size_t n)
    {
        if (buf.size() < n) buf.resize(n);
        return buf.data();
    }

    // Forward declaration of the executor handle used by op factories.
    template <typename T>
    class Tape;


    // Semantic operator kinds generated from one X-macro table: the enum,
    // string -> id resolver, id -> name and dispatch validators stay in sync
    // without reflection (MSVC 19.52 has no P2996 <meta> yet).
#define TAPE_OP_KIND_LIST(X)     X(add) X(bias_add) X(ce_head) X(embedding) X(ew_chain) X(ew_reduce) X(expand_heads) X(fcda) X(fcda_chunk) X(fcda_erase)     X(fcda_step) X(gather) X(gelu) X(gelu_tanh) X(gemm_epi) X(heads_merge) X(heads_split) X(layernorm) X(linear)     X(linear_ce) X(matmul) X(mha) X(moa) X(mul) X(rmsnorm) X(router_balance) X(row_scale)     X(scalar_scale) X(scale) X(scatter) X(sigmoid) X(silu) X(softmax) X(split_qkv) X(summary)     X(sum_all) X(swiglu) X(take_col) X(tanh) X(unit_norm_heads) X(reshape) X(hippo_replay_quant) X(hippo_replay_read) X(hippo_replay_retr) X(vision_patch_embed)     X(vision_pos_embed) X(vision_rope)

    enum class OK : uint16_t
    {
        Unknown = 0,
#define TAPE_OP_ENUM_ITEM(n) n,
        TAPE_OP_KIND_LIST(TAPE_OP_ENUM_ITEM)
#undef TAPE_OP_ENUM_ITEM
    };

    inline constexpr size_t kOpKindCount = 0
#define TAPE_OP_COUNT_ITEM(n) + 1
    TAPE_OP_KIND_LIST(TAPE_OP_COUNT_ITEM)
#undef TAPE_OP_COUNT_ITEM
        ;

    struct OpKindEntry
    {
        std::string_view name;
        uint16_t id;
    };
    inline constexpr OpKindEntry kOpKindTable[] = {
#define TAPE_OP_TABLE_ITEM(n) {std::string_view(#n), (uint16_t)OK::n},
        TAPE_OP_KIND_LIST(TAPE_OP_TABLE_ITEM)
#undef TAPE_OP_TABLE_ITEM
    };

    inline uint16_t op_kind_of(std::string_view k) noexcept
    {
        for (const auto &e : kOpKindTable)
            if (e.name == k) return e.id;
        return (uint16_t)OK::Unknown;
    }
    inline const char *op_kind_name(uint16_t id) noexcept
    {
        for (const auto &e : kOpKindTable)
            if (e.id == id) return e.name.data();
        return "";
    }

    // ------------------------------------------------------------------
    // The operator descriptor.
    // ------------------------------------------------------------------
    template <typename T>
    struct op
    {
        using tensor_t = TensorN::Tensor<T>;

        std::string name;                       // unique within a Tape
        std::string kind;                       // semantic tag ("linear", "silu", ...)
        mutable uint16_t kind_id = 0;           // cached enum resolved from kind
        std::vector<std::string> in_names;      // symbolic operands
        std::vector<std::string> out_names;

        std::vector<tensor_t *> in;             // resolved, zero-copy
        std::vector<tensor_t *> out;
        std::vector<tensor_t *> gin;            // resolved gradient buffers
        std::vector<tensor_t *> gout;

        // Effective inputs actually consumed by fw/bw. Under BF16 compute policy
        // these point at bf16-rounded copies (scratch_in / versioned param cache).
        std::vector<tensor_t *> in_eff;
        std::vector<tensor_t> scratch_in;       // backing store for rounded inputs

        kernel_fn<T> fw = nullptr;
        kernel_fn<T> bw = nullptr;

        dtype_t min_dtype = dtype_t::Float32;   // lowest tolerated precision
        dtype_t compute_dtype = dtype_of<T>();  // designed compute precision

        // Whether the engine rounds this op's outputs under BF16 autocast.  Every
        // BF16-tagged op is rounded; a fused op whose *last* stage is an
        // FP32-compute element-wise op (linear->silu) inherits the BF16 input
        // rounding of its GEMM stage but must leave the epilogue output in FP32,
        // exactly like the unfused pair does.
        bool round_outputs = true;
        // ... and whether it rounds its inputs.  A fused op whose *first* stage is
        // an FP32-compute op must not, and does the intermediate rounding itself
        // (see ops/meta.hpp).
        bool round_inputs = true;

        std::any cache;                         // fw -> bw state

        // Optional hook that lets the engine keep an op's state across graph
        // rebuilds (Tape::add looks the name up in its state pool).  Stateful
        // ops keep their large scratch buffers inside `cache`; without this a
        // rebuild would re-allocate them on every microbatch.
        void (*adopt)(std::any &keep, std::any &&fresh) = nullptr;

        ExecContext<T> make_ctx(const BackwardConfig *bcfg = nullptr,
                                bool bf16 = false) noexcept
        {
            tensor_t **inp = in_eff.empty() ? in.data() : in_eff.data();
            return ExecContext<T>{
                std::span<tensor_t *>(inp, in.size()),
                std::span<tensor_t *>(out.data(), out.size()),
                std::span<tensor_t *>(gin.data(), gin.size()),
                std::span<tensor_t *>(gout.data(), gout.size()),
                &cache,
                bcfg,
                bf16};
        }
    };

    // ------------------------------------------------------------------
    // Factory helpers.
    // ------------------------------------------------------------------
    template <typename T>
    inline uint16_t op_kind_id(const op<T> &o) noexcept
    {
        if (!o.kind_id) o.kind_id = op_kind_of(o.kind);
        return o.kind_id;
    }

    template <typename T>
    op<T> make_op(std::string name,
                  std::vector<std::string> ins,
                  std::vector<std::string> outs,
                  kernel_fn<T> fw,
                  kernel_fn<T> bw,
                  dtype_t min_dtype = dtype_t::Float32)
    {
        op<T> o;
        o.name = std::move(name);
        o.in_names = std::move(ins);
        o.out_names = std::move(outs);
        o.fw = fw;
        o.bw = bw;
        o.min_dtype = min_dtype;
        // The declared precision tag *is* the compute precision:
        //   min_dtype <= BF16  -> compute in BF16 (weights/activations rounded)
        //   min_dtype >= F32   -> compute in FP32 (softmax/norm/loss/reductions)
        o.compute_dtype = dtype_rank(min_dtype) <= dtype_rank(dtype_t::BFloat16)
                              ? dtype_t::BFloat16
                              : dtype_t::Float32;
        return o;
    }

    // ------------------------------------------------------------------
    // Small numerical helpers shared by kernels.
    // ------------------------------------------------------------------
    template <typename T>
    [[nodiscard]] constexpr float num(T v) noexcept { return static_cast<float>(v); }

    template <typename T>
    [[nodiscard]] constexpr T from_num(float v) noexcept { return T(v); }

    // Zero-init (vector value-initialises, but be explicit for pooled memory).
    template <typename T>
    inline void zero_(TensorN::Tensor<T> &t)
    {
        if (t.raw_data())
            std::fill(t.raw_data(), t.raw_data() + t.size(), T(0));
    }

    // Adopt a persistent per-op state across graph rebuilds.
    //
    // Every step rebuilds the op table (clear_ops + add) with the same names, so
    // a stateful op's cache -- which now carries the scratch buffers -- would be
    // re-allocated and freed on every microbatch.  Tape keeps one `std::any` per
    // op name; the freshly built state only contributes its per-step fields
    // through S::adopt(const S&), the buffers stay where they are.
    template <typename S>
    inline void adopt_ptr_state(std::any &keep, std::any &&fresh)
    {
        if (keep.type() != fresh.type())
        {
            keep = std::move(fresh); // different op kind at this name
            return;
        }
        auto &k = std::any_cast<std::shared_ptr<S> &>(keep);
        const std::shared_ptr<S> f = std::any_cast<std::shared_ptr<S>>(fresh);
        if (!k)
        {
            k = f;
            return;
        }
        if (f && f != k) k->adopt(*f);
    }

    // Mutable per-op state lives behind a shared_ptr so a kernel can read and
    // update it in place.  `std::any_cast<S>(*c.cache)` returns a *copy*, which
    // for a payload that carries vectors or tensors (dense_mha's P is S^2*H
    // floats) means a deep copy on every forward and every backward call;
    // going through the shared_ptr costs one refcount.
    template <typename S>
    inline S &state_ref(std::any &cache)
    {
        return *std::any_cast<std::shared_ptr<S> &>(cache);
    }
    template <typename S>
    inline const S &state_cref(const std::any &cache)
    {
        return *std::any_cast<const std::shared_ptr<S> &>(cache);
    }

    // Reshape an operator output / state buffer in place.
    //
    // The op tables are rebuilt every step with the *same* names (clear_ops()
    // resets the name counter), so the tensor already holds a buffer of the
    // right shape and the kernel only has to overwrite it.  `y = Tensor(sh)`
    // instead allocates and zero-fills a fresh buffer on every forward and
    // frees the old one -- for a 4096x1024 activation that is 16 MB of
    // malloc + memset + free per operator per microbatch for nothing.
    //
    // Storage is kept only when the shape matches exactly; a different shape
    // (new seq_len, new batch) still reallocates, which is what makes the
    // reuse safe for dynamic graphs.
    template <typename T>
    inline TensorN::Tensor<T> &out_like(TensorN::Tensor<T> &t, const std::vector<size_t> &shape)
    {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        if (t.shape() == shape && t.size() == n) return t;
        t = TensorN::Tensor<T>(shape);
        return t;
    }
    template <typename T>
    inline TensorN::Tensor<T> &out_like(TensorN::Tensor<T> &t, std::initializer_list<size_t> shape)
    {
        return out_like<T>(t, std::vector<size_t>(shape));
    }

    // dst += src, with mandatory matching size. The Tape serialises writers of
    // the same gradient buffer, so a plain loop is safe.
    template <typename T>
    inline void accum_(TensorN::Tensor<T> &dst, const TensorN::Tensor<T> &src)
    {
        if (dst.size() != src.size())
            tape_fail("gradient accumulation size mismatch");
        T *d = dst.raw_data();
        const T *s = src.raw_data();
        const size_t n = dst.size();
        for (size_t i = 0; i < n; ++i)
            d[i] = d[i] + s[i];
    }

    // Element-wise dst += scale * src.
    template <typename T>
    inline void accum_scaled_(TensorN::Tensor<T> &dst, const TensorN::Tensor<T> &src, T scale)
    {
        T *d = dst.raw_data();
        const T *s = src.raw_data();
        const size_t n = dst.size();
        for (size_t i = 0; i < n; ++i)
            d[i] = d[i] + scale * s[i];
    }

    // ------------------------------------------------------------------
    // Compile-time string usable as a template / node parameter.
    // ------------------------------------------------------------------
    template <std::size_t N>
    struct cstr
    {
        char v[N]{};
        consteval cstr(const char (&s)[N]) noexcept
        {
            for (std::size_t i = 0; i < N; ++i)
                v[i] = s[i];
        }
        constexpr std::string_view sv() const noexcept { return {v, N - 1}; }
        constexpr operator std::string_view() const noexcept { return sv(); }
        friend constexpr bool operator==(const cstr &, const cstr &) = default;
    };
    template <std::size_t N>
    cstr(const char (&)[N]) -> cstr<N>;

} // namespace Tape

// ============================================================================
// Operator implementations. Ordered by category; each header is self-contained
// but is normally consumed through this header (and hence through Tape.hpp).
// ============================================================================
#include "elementwise.hpp"
#include "matmul.hpp"
#include "meta.hpp"
#include "norm.hpp"
#include "softmax.hpp"
#include "loss.hpp"
#include "embedding.hpp"
#include "rope.hpp"
#include "attention.hpp"
#include "delta.hpp"
#include "moe.hpp"
#include "moa.hpp"
#include "reduction.hpp"
#include "route.hpp"
#include "hippo_replay.hpp"
#include "vision.hpp"

// Native CUDA backend.  ops/cuda.hpp is the real backend: it links
// cuda_runtime.h + cuBLAS and the kernels compiled from ops/*.cu.  When the
// CUDA headers are unavailable (or TAPE_NO_CUDA is defined) the inert
// ops/cuda_stub.hpp takes its place so that Tape stays buildable as a plain
// CPU-only header library: `cuda_be::backend().ok()` is then false and every
// operator runs on the CPU path.
#if defined(TAPE_NO_CUDA)
#include "cuda_stub.hpp"
#elif defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#define TAPE_HAS_CUDA 1
#include "cuda.hpp"
#else
#include "cuda_stub.hpp"
#endif
#else
#include "cuda_stub.hpp"
#endif

#endif // __TAPE_OPS_H__
