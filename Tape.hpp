#ifndef __TAPE__H__
#define __TAPE__H__
// ============================================================================
// Tape.hpp — the Tape engine.
//
//   * a single hash table owns every tensor of the model  (tensors)
//   * a second hash table owns every operator             (ops)
//   * operators are zero-copy descriptors (see ops/ops.hpp) holding resolved
//     pointers into the tensor table and plain fw/bw function pointers
//
// Two execution strategies are provided over the same op descriptors:
//
//   Tape<T>::forward()/backward()          dynamic dataflow graph
//       The DAG is discovered from producer/consumer tensor names, then a
//       persistent worker pool runs every operator whose inputs are ready.
//       Independent operators execute concurrently; gradient accumulation is
//       serialised per gradient buffer with a lock-all (address-sorted) guard.
//       This is the "true async concurrent parallel allocation + compute" path:
//       forward kernels allocate their own outputs, backward kernels run on the
//       reverse DAG, all dispatched with plain function pointers.
//
//   static_graph<T, node<...>...>          compile-time dispatched graph
//       Graph nodes are template parameters; input/output names are compile-time
//       string constants, the execution order is unrolled by the compiler and
//       validated at compile time (no runtime op lookup, no virtual dispatch).
// ============================================================================

#include "ops/ops.hpp"
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "TensorN/core/HF/safetensors.hpp"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#if defined(_MSC_VER)
#include <immintrin.h>   // _mm_pause(): tape_cpu_relax 在 MSVC 下的实现
#endif
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// windows.h (MinGW's windef.h) defines `near` / `far` as empty macros.  They
// swallow ordinary identifiers in any translation unit that includes Tape.hpp
// (a `near()` helper in a test or model file stops compiling), so drop them
// again right here — windows.h itself has already been parsed.
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#else
#include <unistd.h>
#endif
#include <random>
#include <ranges>
#include <sstream>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace Tape
{

    // ----------------------------------------------------------------------
    // 无锁池的底层原语。
    //   * 空闲等待走 std::atomic::wait/notify (futex 语义, 不占 CPU);
    //     libstdc++ 11+ / MSVC 19.28+ 提供, 老标准库退化为自旋。
    //   * cpu_relax 在 x86 上发 pause 指令, 自旋时让出执行资源给同核超线程。
    // ----------------------------------------------------------------------
    inline void tape_cpu_relax() noexcept
    {
#if defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
        __asm__ __volatile__("yield");
#endif
    }

#if defined(__cpp_lib_atomic_wait) && __cpp_lib_atomic_wait >= 201907L
    inline void tape_atomic_wait(std::atomic<uint64_t> &a, uint64_t old) noexcept
    {
        a.wait(old, std::memory_order_acquire);
    }
    inline void tape_atomic_notify_all(std::atomic<uint64_t> &a) noexcept { a.notify_all(); }
#else
    inline void tape_atomic_wait(std::atomic<uint64_t> &a, uint64_t old) noexcept
    {
        while (a.load(std::memory_order_acquire) == old) tape_cpu_relax();
    }
    inline void tape_atomic_notify_all(std::atomic<uint64_t> &) noexcept {}
#endif
    // ======================================================================
    // Persistent dataflow worker pool.
    // One Batch is installed at a time; every worker participates in popping
    // ready operator indices and decrementing dependents until pending == 0.
    // ======================================================================
    class DataflowPool
    {
    public:
        struct Batch
        {
            // 无锁就绪队列 (Vyukov 有界 MPMC)。容量取 >= 算子数的 2 的幂:
            // 一整批里 push 的总次数恰好等于算子数(每个算子只就绪一次),
            // 所以绝不会 push 失败, 不需要"满了怎么办"的回退路径。
            struct Cell
            {
                std::atomic<uint64_t> seq{0};
                int data = -1;
            };
            std::unique_ptr<Cell[]> cells;
            size_t mask = 0;
            std::atomic<uint64_t> enq{0};
            std::atomic<uint64_t> deq{0};

            std::unique_ptr<std::atomic<int>[]> rem;
            std::vector<std::vector<int>> deps;
            std::function<void(int)> body;
            std::atomic<int> pending{0};
            std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
            std::exception_ptr err;
        };

        explicit DataflowPool(unsigned n = std::thread::hardware_concurrency())
        {
            if (n == 0) n = 1;
            nthreads_ = n;
            if (n == 1)
            {
                inline_ = true;
                return;
            }
            hazard_.reset(new std::atomic<Batch *>[n]);
            for (unsigned i = 0; i < n; ++i)
                hazard_[i].store(nullptr, std::memory_order_relaxed);
            workers_.reserve(n);
            for (unsigned i = 0; i < n; ++i)
                workers_.emplace_back([this, i] { loop(i); });
            // 等所有 worker 就绪(各自已采样过 signal_), 避免漏掉第一个任务
            while (ready_.load(std::memory_order_acquire) < n) tape_cpu_relax();
        }
        ~DataflowPool()
        {
            stop_.store(true, std::memory_order_release);
            bump();
            for (auto &t : workers_)
                if (t.joinable()) t.join();
        }

        void run(int n,
                 std::vector<int> rem,
                 std::vector<std::vector<int>> deps,
                 std::function<void(int)> body)
        {
            if (n == 0) return;
            // 单线程配置: 在调用线程跑, 让算子保留自己的 intra-op OpenMP 并行区。
            // 从池 worker 内部再次进入 run() 也走这条路 —— 走并行路径会与其余
            // worker 争抢同一批任务而自锁(老实现靠条件变量, 那里是直接死锁)。
            if (inline_ || worker_flag())
            {
                run_serial(n, std::move(rem), std::move(deps), std::move(body));
                return;
            }

            // 并发 run() 串行化: 一个池同一时刻只承载一个 batch
            while (run_flag_.test_and_set(std::memory_order_acquire))
                while (run_flag_.test(std::memory_order_relaxed)) tape_cpu_relax();
            struct RunGuard
            {
                std::atomic_flag &f;
                ~RunGuard() { f.clear(std::memory_order_release); }
            } run_guard{run_flag_};

            auto b = std::make_unique<Batch>();
            size_t cap = 2;
            while (cap < (size_t)n) cap <<= 1;
            b->cells.reset(new Batch::Cell[cap]);
            for (size_t i = 0; i < cap; ++i)
                b->cells[i].seq.store(i, std::memory_order_relaxed);
            b->mask = cap - 1;
            b->rem.reset(new std::atomic<int>[n]);
            for (int i = 0; i < n; ++i)
                b->rem[i].store(rem[i], std::memory_order_relaxed);
            b->deps = std::move(deps);
            b->body = std::move(body);
            b->pending.store(n, std::memory_order_relaxed);
            for (int i = 0; i < n; ++i)
                if (b->rem[i].load(std::memory_order_relaxed) == 0) push(*b, i);
            if (b->enq.load(std::memory_order_relaxed) == 0)
                tape_fail("dataflow: dependency cycle (no ready operator)");

            current_.store(b.get(), std::memory_order_seq_cst);
            bump();

            // 调用者也参与执行: 省掉每次"worker -> worker"的 futex 交接,
            // 链式图上实测比让调用者空等快 3 倍以上。执行期间与 worker 同权
            // (worker_flag = true), 保持"op 只在 worker_flag 为真的线程上跑"
            // 这个既有不变式, Hybrid 策略的 hybrid_mu_ 串行化语义不变。
            const bool prev = worker_flag();
            worker_flag() = true;
            participate(*b);
            worker_flag() = prev;

            // 撤离协议: 先摘掉发布指针, 再等所有 worker 放掉占用槽, 最后才析构
            // batch。store/load 都是 seq_cst, 与 worker 侧"先登记 hazard 再复查
            // current_" 构成 Dekker 互斥 —— 要么 worker 看见 current_ 已空而退出,
            // 要么调用者看见 hazard 非空而等待。
            current_.store(nullptr, std::memory_order_seq_cst);
            for (unsigned i = 0; i < nthreads_; ++i)
                while (hazard_[i].load(std::memory_order_seq_cst) != nullptr) tape_cpu_relax();

            if (b->err) std::rethrow_exception(b->err);
        }

    private:
        // ---- 无锁就绪队列: Vyukov 有界 MPMC ----
        static bool push(Batch &b, int v) noexcept
        {
            for (;;)
            {
                uint64_t pos = b.enq.load(std::memory_order_relaxed);
                Batch::Cell &c = b.cells[pos & b.mask];
                const uint64_t seq = c.seq.load(std::memory_order_acquire);
                const int64_t dif = (int64_t)seq - (int64_t)pos;
                if (dif == 0)
                {
                    if (b.enq.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed))
                    {
                        c.data = v;
                        c.seq.store(pos + 1, std::memory_order_release);
                        return true;
                    }
                }
                else if (dif < 0)
                    return false; // 满: 按容量分析不会发生
            }
        }

        static bool pop(Batch &b, int &out) noexcept
        {
            for (;;)
            {
                uint64_t pos = b.deq.load(std::memory_order_relaxed);
                Batch::Cell &c = b.cells[pos & b.mask];
                const uint64_t seq = c.seq.load(std::memory_order_acquire);
                const int64_t dif = (int64_t)seq - (int64_t)(pos + 1);
                if (dif == 0)
                {
                    if (b.deq.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed))
                    {
                        out = c.data;
                        c.seq.store(pos + b.mask + 1, std::memory_order_release);
                        return true;
                    }
                }
                else if (dif < 0)
                    return false; // 空
            }
        }

        // 发出工作信号。只有确实有人在等时才 notify, 省掉一次系统调用。
        void bump() noexcept
        {
            signal_.fetch_add(1, std::memory_order_release);
            if (waiters_.load(std::memory_order_acquire) != 0)
                tape_atomic_notify_all(signal_);
        }

        void execute(Batch &b, int i)
        {
            try
            {
                b.body(i);
            }
            catch (...)
            {
                // 只保留第一个异常, 并把 pending 清零让全体退出
                if (!b.err_flag.test_and_set(std::memory_order_acq_rel))
                    b.err = std::current_exception();
                b.pending.store(0, std::memory_order_release);
                bump();
                return;
            }
            bool pushed = false;
            for (int d : b.deps[i])
                if (b.rem[d].fetch_sub(1, std::memory_order_acq_rel) == 1)
                {
                    push(b, d);
                    pushed = true;
                }
            if (b.pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
                bump(); // 整批完成: 唤醒所有等待者
            else if (pushed)
                bump();
        }

        void participate(Batch &b)
        {
            for (;;)
            {
                int i;
                if (pop(b, i))
                {
                    execute(b, i);
                    continue;
                }
                if (b.pending.load(std::memory_order_acquire) <= 0) return;
                const uint64_t seen = signal_.load(std::memory_order_acquire);
                waiters_.fetch_add(1, std::memory_order_acq_rel);
                // 复查: 队列空且 pending > 0 时, 仍可能有任务刚入队
                if (!pop(b, i))
                {
                    if (b.pending.load(std::memory_order_acquire) <= 0)
                    {
                        waiters_.fetch_sub(1, std::memory_order_release);
                        return;
                    }
                    tape_atomic_wait(signal_, seen);
                    waiters_.fetch_sub(1, std::memory_order_release);
                    continue;
                }
                waiters_.fetch_sub(1, std::memory_order_release);
                execute(b, i);
            }
        }

        void loop(unsigned idx)
        {
            const bool prev = worker_flag();
            worker_flag() = true; // kernels take the serial fallback here
            ready_.fetch_add(1, std::memory_order_release);
            for (;;)
            {
                Batch *b = current_.load(std::memory_order_acquire);
                if (b != nullptr)
                {
                    // 先登记占用槽再复查发布指针 (两侧 seq_cst 即 Dekker 互斥):
                    // 要么我看见 current_ 已空而退出, 要么调用者看见我的槽非空。
                    hazard_[idx].store(b, std::memory_order_seq_cst);
                    if (current_.load(std::memory_order_seq_cst) == b)
                    {
                        participate(*b);
                        hazard_[idx].store(nullptr, std::memory_order_release);
                        continue;
                    }
                    hazard_[idx].store(nullptr, std::memory_order_release);
                    continue;
                }
                if (stop_.load(std::memory_order_acquire))
                {
                    worker_flag() = prev;
                    return;
                }
                const uint64_t seen = signal_.load(std::memory_order_acquire);
                waiters_.fetch_add(1, std::memory_order_acq_rel);
                if (current_.load(std::memory_order_acquire) == nullptr &&
                    !stop_.load(std::memory_order_acquire))
                    tape_atomic_wait(signal_, seen);
                waiters_.fetch_sub(1, std::memory_order_release);
            }
        }

        // 单线程配置与嵌套调用的串行路径
        static void run_serial(int n,
                               std::vector<int> rem,
                               std::vector<std::vector<int>> deps,
                               std::function<void(int)> body)
        {
            std::vector<int> ready;
            ready.reserve((size_t)n);
            for (int i = 0; i < n; ++i)
                if (rem[i] == 0) ready.push_back(i);
            if (ready.empty())
                tape_fail("dataflow: dependency cycle (no ready operator)");
            int done = 0;
            while (!ready.empty())
            {
                const int i = ready.back();
                ready.pop_back();
                body(i);
                ++done;
                for (int d : deps[i])
                    if (--rem[d] == 0) ready.push_back(d);
            }
            if (done != n)
                tape_fail("dataflow: unreachable operators (cycle)");
        }

        std::vector<std::thread> workers_;
        std::unique_ptr<std::atomic<Batch *>[]> hazard_; // 每 worker 一个占用槽
        std::atomic<Batch *> current_{nullptr};          // 当前发布的 batch
        std::atomic<uint64_t> signal_{0};                // 工作信号 (兼作 futex 字)
        std::atomic<unsigned> waiters_{0};
        std::atomic<unsigned> ready_{0};                 // 已就绪 worker 数 (启动屏障)
        std::atomic<bool> stop_{false};
        std::atomic_flag run_flag_ = ATOMIC_FLAG_INIT;
        unsigned nthreads_ = 1;
        bool inline_ = false;
    };

    // ======================================================================
    // Var<T> — a typed handle to one tensor inside a Tape.
    //
    // A Var models an (element) range over its tensor, so std::views::* work
    // directly on it, and it pipes into flow adaptors:
    //
    //     auto y = x | flow::linear(W, b) | flow::silu() | flow::sum_all();
    //
    // Compile-time fixed chains and runtime-built loops both produce exactly the
    // same Tape operators — Var only names a node of *the same* graph.
    // ======================================================================
    template <typename T>
    class Var
    {
    public:
        using tensor_t = TensorN::Tensor<T>;

        Var() = default;
        Var(Tape<T> *tape, tensor_t *t, std::string key)
            : tape_(tape), t_(t), key_(std::move(key)) {}

        Tape<T> &tape() const { return *tape_; }

        // A Var *is* its key: every place that takes a tensor name (an adaptor
        // RHS, an op's input list, Tape::tensor/grad/backward, ...) accepts the
        // Var itself, so no `.key()` noise at call sites.
        //
        //   std::string   by value — safe for temporaries (`t.backward(x | fl::sum_all())`)
        //   std::string_view      — the Tape entry points take views; the view is
        //                           valid while the Var lives, so never store it.
        const std::string &key() const { return key_; }
        operator std::string() const { return key_; } // pass weights as Var directly
        operator std::string_view() const { return key_; }

        // A default-constructed Var names nothing: `valid()` is the "no tensor"
        // test (an optional graph value without a separate flag).
        bool valid() const { return t_ != nullptr; }
        explicit operator bool() const { return valid(); }

        tensor_t &tensor() const { return *t_; }
        const std::vector<size_t> &shape() const { return t_->shape(); }
        size_t size() const { return t_->size(); }

        // Range interface (enables std::views::filter/transform/take/...).
        auto begin() const { return t_->begin(); }
        auto end() const { return t_->end(); }
        std::span<const T> span() const { return {t_->raw_data(), t_->size()}; }
        std::span<T> mutable_span() const { return {t_->raw_data(), t_->size()}; }

    private:
        Tape<T> *tape_ = nullptr;
        tensor_t *t_ = nullptr;
        std::string key_;
    };

    // Pipe a Var into a flow adaptor. Constrained to flow adaptors so that
    // std::views::* closures keep working through the range interface.
    template <typename T, typename A>
        requires requires { typename std::decay_t<A>::is_flow_adaptor; }
    Var<T> operator|(Var<T> v, A &&a)
    {
        return std::forward<A>(a)(std::move(v));
    }

    template <typename T, typename... Nodes>
    class static_graph;

    // ======================================================================
    // Tape<T> — the engine over a compile-time compute dtype T.
    // ======================================================================
    template <typename T>
    class Tape
    {
    public:
        using tensor_t = TensorN::Tensor<T>;

        // Execution policy:
        //   Eager — every piped operator runs immediately on the calling thread
        //           (no DAG discovery, no pool); backward is a flat reverse loop.
        //           Scheduling cost is that of hand-written C++.
        //   Async — the same recorded operators are replayed by the dataflow pool
        //           at forward() (operator-level parallelism).
        // The graph (ops + tensors) is identical under both policies.
        enum class Policy
        {
            Eager,
            Async,
            Hybrid // recorded DAG + operator-level parallelism; CUDA ops are
                   // launched asynchronously, one CPU op at a time keeps its
                   // intra-op OpenMP/BLAS parallelism (see execute_fw)
        };

        // Execution device for operators that have a native CUDA kernel.
        // Tensors stay host-resident; the backend keeps lazily synchronised
        // device mirrors (see ops/cuda.hpp).
        enum class Device
        {
            CPU,
            CUDA
        };

        // Compute precision policy (BF16 autocast / FP32).
        enum class Precision
        {
            F32,
            BFloat16
        };

        // ------------------------------------------------------------------
        // Graph — the single store shared by a root Tape and all of its scopes.
        //
        // A "module Tape" is a Tape that points at the same Graph but mints its
        // intermediate tensor names under its own prefix (see scope()).  Every
        // operator a module records therefore lands in the *same* op list, in
        // build order, so a composition of module Tapes is one graph at
        // execution time: one forward(), one backward(), one optimizer.
        // ------------------------------------------------------------------
        struct Graph
        {
            explicit Graph(unsigned threads = 1) : pool(threads), fusion(fusion_default()) {}

            std::unordered_map<std::string, tensor_t> tensors;
            std::unordered_map<std::string, tensor_t> grads;
            std::unordered_map<std::string, op<T>> ops;
            std::vector<std::string> order; // operator insertion order
            // Per-op state that survives a graph rebuild (see Tape::add): the
            // op table is cleared every step, but a stateful op's cache holds
            // its scratch buffers, which must not be re-allocated each time.
            std::unordered_map<std::string, std::any> state_pool;

            std::unordered_set<std::string> param_names; // names marked as parameters
            // Parameters whose own gradient is never consumed (frozen weights of
            // a HippoReplay-only post-training, see Tape::set_no_grad).  The
            // backward pass allocates no gradient buffer for them, so the kernels
            // get a null `gin` entry -- "gradient not wanted" -- and neither the
            // host buffer nor the device slot for their dW exists.
            std::unordered_set<std::string> nograd_params;
            // Tensor names touched through the public tensor accessors.  A name in
            // here is visible to the application, so the fusion pass refuses to
            // swallow it (see Tape::fuse_pass).
            std::unordered_set<std::string> observed_names;
            // Opt-in operator fusion (TAPE_FUSE=1 or Tape::set_fusion(true)).
            bool fusion = false;
            // ---- BF16 参数副本缓存 (无锁) ------------------------------------
            //   * 名字 -> 槽位 的映射只在构图期 (mark_param) 写, 前向期只读,
            //     所以查表本身不需要任何同步;
            //   * 槽位内的 (tensor, version) 用原子发布, 热路径只是一次 acquire load;
            //   * 每槽自带 owned 列表, 只在该槽的 filling 自旋下追加; 换版本时由
            //     bump_weight_version 在没有 worker 运行的情况下统一作废回收,
            //     所以并发读者不会踩到已释放的副本。
            struct Bf16Slot
            {
                std::atomic<const tensor_t *> tensor{nullptr};
                std::atomic<uint64_t> version{0};
                std::atomic_flag filling = ATOMIC_FLAG_INIT;
                std::vector<std::unique_ptr<tensor_t>> owned; // 仅 filling 持有期间改
            };
            std::unordered_map<std::string, size_t> bf16_slot_of;
            std::vector<std::unique_ptr<Bf16Slot>> bf16_slots;
            std::atomic<uint64_t> weight_version{0};
            size_t name_counter = 0;   // shared, so fresh names never collide

            Precision precision = Precision::F32;
            BackwardConfig bcfg{};
            DataflowPool pool;
            std::mutex hybrid_mu;
            Device device = Device::CPU;

            // Naming scopes: a module Tape pushes a prefix while it builds, so the
            // intermediate tensors it mints are readable in logs/dumps and cannot
            // collide even when the same module is instantiated twice.
            std::vector<std::string> scopes;
            std::string scope_prefix() const
            {
                std::string out;
                for (auto &sc : scopes)
                {
                    out += sc;
                    out += '/';
                }
                return out;
            }
            void push_scope(const std::string &p) { scopes.push_back(p); }
            void pop_scope()
            {
                if (!scopes.empty()) scopes.pop_back();
            }
        };

        Tape() : Tape(std::make_shared<Graph>(1), Policy::Eager) { init_threads(); }
        explicit Tape(unsigned threads)
            : Tape(std::make_shared<Graph>(threads > 1 ? threads : 1),
                   threads > 1 ? Policy::Async : Policy::Eager)
        {
            init_threads();
        }
        Tape(Policy p, unsigned threads = std::thread::hardware_concurrency())
            : Tape(std::make_shared<Graph>(p == Policy::Async || p == Policy::Hybrid ? threads : 1), p)
        {
            init_threads();
        }
        // Build a Tape on an existing graph: this is how a module (sub-)Tape is
        // created — same tensors/ops/order/optimizer, its own handle.
        Tape(std::shared_ptr<Graph> g, Policy p = Policy::Eager)
            : tensors(g->tensors), grads(g->grads), ops(g->ops), order(g->order),
              param_names_(g->param_names), nograd_(g->nograd_params),
              bf16_slot_of_(g->bf16_slot_of),
              bf16_slots_(g->bf16_slots),
              weight_version_(g->weight_version), name_counter_(g->name_counter),
              precision_(g->precision), bcfg_(g->bcfg), pool_(g->pool),
              hybrid_mu_(g->hybrid_mu), device_(g->device), g_(std::move(g)), policy_(p)
        {
        }

        // Shared graph handle (module Tapes created from it see the same store).
        std::shared_ptr<Graph> graph() const { return g_; }

        // ---- graph tables (public API, shared with every scope) -----------
        std::unordered_map<std::string, tensor_t> &tensors;
        std::unordered_map<std::string, tensor_t> &grads;
        std::unordered_map<std::string, op<T>> &ops;
        std::vector<std::string> &order; // operator insertion order
        ~Tape()
        {
            if (device_ == Device::CUDA)
            {
                cleanup_cuda();
            }
        }

        Policy policy() const { return policy_; }
        void set_policy(Policy p) { policy_ = p; }
        bool eager() const { return policy_ == Policy::Eager; }

        // ---------------- execution device --------------------------------
        Device device() const { return device_; }
        bool cuda_ready() const { return device_ == Device::CUDA && cuda_be::backend().ok(); }

        // ---- device-coverage assertions --------------------------------
        // Kinds the CUDA backend cannot run itself (would silently fall back
        // to a host kernel and force a device->host round trip).  `allowed_cpu`
        // lists operator kinds that are intentionally CPU-native (host-side
        // routing, control flow, etc.).
        std::vector<std::string> cuda_fallback_ops(
            const std::vector<std::string> &allowed_cpu = {}) const
        {
            std::vector<std::string> bad;
            if constexpr (!std::is_same_v<T, float>) return bad;
            std::unordered_set<std::string> seen;
            auto &b = cuda_be::backend();
            for (auto &name : order)
            {
                auto it = ops.find(name);
                if (it == ops.end()) continue;
                const auto &o = it->second;
                bool allowed = false;
                for (auto &k : allowed_cpu)
                    if (o.kind == k) { allowed = true; break; }
                if (allowed) continue;
                if (seen.count(o.kind)) continue;
                if (!b.ok() || !b.supports(o))
                {
                    seen.insert(o.kind);
                    bad.push_back(o.kind);
                }
            }
            return bad;
        }
        bool cuda_covers_all_ops(const std::vector<std::string> &allowed_cpu = {}) const
        {
            if constexpr (!std::is_same_v<T, float>) return true;
            if (device_ != Device::CUDA || !cuda_ready()) return false;
            return cuda_fallback_ops(allowed_cpu).empty();
        }
        // Assert that the current graph runs entirely on the CUDA backend
        // (minus explicitly CPU-native kinds).  Throws TapeError otherwise.
        void assert_cuda_covers_all_ops(const std::vector<std::string> &allowed_cpu = {}) const
        {
            if constexpr (!std::is_same_v<T, float>) return;
            if (device_ != Device::CUDA || !cuda_ready())
                tape_fail("assert_cuda_covers_all_ops: Tape is not running on CUDA");
            auto bad = cuda_fallback_ops(allowed_cpu);
            if (!bad.empty())
            {
                std::string msg = "assert_cuda_covers_all_ops: " +
                                  std::to_string(bad.size()) +
                                  " operator kind(s) would fall back to CPU:";
                for (auto &k : bad) msg += " " + k;
                tape_fail(msg);
            }
        }

        // ---- memory accounting ----------------------------------------
        // MemoryEstimate is the shared report type.  Two estimators fill it:
        //   * estimate_param_memory / assert_startup_budget (the budget gate):
        //     parameters + grads + optimizer state only, called once at startup
        //     and allocates nothing;
        //   * estimate_memory (diagnostic): folds the *currently built* graph in
        //     as well (activations, op workspaces, BF16 caches) — it can only
        //     run after a forward and is never used as a gate, because the
        //     allocator is the authority on what actually fits at runtime.
        struct MemoryEstimate
        {
            size_t host_tensors = 0;      // host tensor storage
            size_t host_grads = 0;        // host gradient buffers
            size_t host_optimizer = 0;    // FP32 master + Adam m/v
            size_t device_tensors = 0;    // device mirrors of activations/params
            size_t device_grads = 0;      // device gradient mirrors
            size_t device_optimizer = 0;  // device Adam m/v mirrors
            size_t device_workspaces = 0; // op-internal slots (FCDA/MoA/CE/...)
            size_t device_bf16 = 0;       // BF16 rounding caches
            size_t gpu_free = 0, gpu_total = 0;
            size_t host_available = 0, host_total_ram = 0;
            size_t device_used_by_tape = 0;
            size_t device_additional_needed = 0;
            size_t host_additional_needed = 0;
            bool fits = true;

            size_t host_total() const
            {
                return host_tensors + host_grads + host_optimizer;
            }
            size_t device_total() const
            {
                return device_tensors + device_grads + device_optimizer +
                       device_workspaces + device_bf16;
            }
            std::string report() const
            {
                auto mb = [](size_t b) {
                    char t[32];
                    std::snprintf(t, sizeof t, "%.1f MB", (double)b / 1048576.0);
                    return std::string(t);
                };
                std::string o = "memory estimate:";
                o += "\n  host total " + mb(host_total()) + " (tensors " +
                     mb(host_tensors) + ", grads " + mb(host_grads) + ", optimizer " +
                     mb(host_optimizer) + "), need " + mb(host_additional_needed) +
                     " / available " + mb(host_available);
                o += "\n  device total " + mb(device_total()) + " (tensors " +
                     mb(device_tensors) + ", grads " + mb(device_grads) + ", opt " +
                     mb(device_optimizer) + ", workspaces " + mb(device_workspaces) +
                     ", bf16 " + mb(device_bf16) + "), tape holds " +
                     mb(device_used_by_tape) + ", need " + mb(device_additional_needed) +
                     " / free " + mb(gpu_free) + " of " + mb(gpu_total);
                if (gpu_total)
                    o += "\n  vram note: keep the compute graph inside dedicated GPU memory; "
                         "WDDM spills into shared memory above ~85-90% and throttles throughput";
                o += fits ? "\n  status: OK" : "\n  status: DOES NOT FIT";
                return o;
            }
        };

        static void query_host_memory(size_t &available, size_t &total)
        {
            available = 0;
            total = 0;
#ifdef _WIN32
            MEMORYSTATUSEX st{};
            st.dwLength = sizeof(st);
            if (GlobalMemoryStatusEx(&st))
            {
                available = (size_t)st.ullAvailPhys;
                total = (size_t)st.ullTotalPhys;
            }
#elif defined(__linux__)
            long pages = sysconf(_SC_AVPHYS_PAGES);
            long ppages = sysconf(_SC_PHYS_PAGES);
            long psize = sysconf(_SC_PAGESIZE);
            if (pages > 0 && psize > 0) available = (size_t)pages * (size_t)psize;
            if (ppages > 0 && psize > 0) total = (size_t)ppages * (size_t)psize;
#else
            (void)available;
            (void)total;
#endif
        }

        // Global L2 norm of parameter gradients.  On CUDA this reduces on the
        // device and only transfers one scalar back to the host.
        double param_grad_norm(const std::vector<std::string> &names) const
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ == Device::CUDA && cuda_ready())
                    return std::sqrt(cuda_be::backend().grad_norm_sq(
                        *const_cast<Tape *>(this), names));
            }
            double ss = 0.0;
            for (auto &name : names)
            {
                auto it = grads.find(name);
                if (it == grads.end() || !it->second.data) continue;
                const auto &g = it->second;
                const T *p = g.raw_data();
                for (size_t i = 0; i < g.size(); ++i)
                {
                    const double v = (double)p[i];
                    ss += v * v;
                }
            }
            return std::sqrt(ss);
        }

        // Drop non-parameter activations/gradients and return their device
        // slots to the reusable pool.  Used when switching train/eval topology
        // so the old and new activation graphs never coexist in VRAM (which
        // would nearly double the peak and spill into shared GPU memory).
        void release_activations()
        {
            clear_ops(/*keep_activations=*/false);
            for (auto it = grads.begin(); it != grads.end();)
                it = is_param(it->first) ? std::next(it) : grads.erase(it);
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ == Device::CUDA && cuda_ready())
                {
                    std::unordered_set<std::string> live(param_names_.begin(),
                                                         param_names_.end());
                    std::unordered_set<std::string> no_ops;
                    cuda_be::backend().trim(*this, live, no_ops);
                    cuda_be::backend().shrink_pool((size_t)256 * 1024 * 1024);
                    last_trim_sig_.clear();
                }
            }
        }

        // Release host tensors, device slots, graph entries and stale
        // intermediate gradients from earlier graph topologies so long runs
        // stay bounded in memory.
        void trim_device_cache()
        {
            // Skip the scan entirely when the graph topology is unchanged.
            std::string tsig;
            tsig.reserve(order.size() * 32 + 16);
            sig_add_u64(tsig, (uint64_t)order.size());
            for (auto &oname : order)
            {
                auto it = ops.find(oname);
                if (it == ops.end()) continue;
                sig_add_str(tsig, oname);
                sig_add_str(tsig, it->second.kind);
                for (auto &x : it->second.in_names) sig_add_str(tsig, x);
                for (auto &x : it->second.out_names) sig_add_str(tsig, x);
                for (auto *t : it->second.in)
                    if (t) sig_add_u64(tsig, (uint64_t)t->size());
                for (auto *t : it->second.out)
                    if (t) sig_add_u64(tsig, (uint64_t)t->size());
            }
            if (tsig == last_trim_sig_) return;
            last_trim_sig_ = std::move(tsig);
            std::unordered_set<std::string> live;
            live.reserve(order.size() * 4 + 16);
            for (auto &pn : param_names_) live.insert(pn);
            for (auto &oname : order)
            {
                auto it = ops.find(oname);
                if (it == ops.end()) continue;
                for (auto &n : it->second.in_names) live.insert(n);
                for (auto &n : it->second.out_names) live.insert(n);
            }
            for (auto it = tensors.begin(); it != tensors.end();)
                if (!is_param(it->first) && !live.count(it->first))
                    it = tensors.erase(it);
                else
                    ++it;
            for (auto it = grads.begin(); it != grads.end();)
                if (!is_param(it->first) && !live.count(it->first))
                    it = grads.erase(it);
                else
                    ++it;
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ == Device::CUDA && cuda_ready())
                {
                    std::unordered_set<std::string> on(order.begin(), order.end());
                    cuda_be::backend().trim(*this, live, on);
                }
            }
        }

        MemoryEstimate estimate_memory(bool include_grads = true,
                                       bool include_optimizer = true,
                                       bool include_bf16 = true) const
        {
            MemoryEstimate e;
            const size_t elem = sizeof(T);
            // Host / device tensor mirrors (the shared Graph covers all scopes).
            for (auto &kv : tensors)
            {
                const size_t bytes = kv.second.size() * elem;
                if (device_ != Device::CUDA || kv.second.data) e.host_tensors += bytes;
                if (device_ == Device::CUDA) e.device_tensors += bytes;
            }
            // Every tensor name reachable from the op graph needs a gradient.
            std::unordered_set<std::string> names;
            names.reserve(tensors.size() * 2 + 8);
            for (auto &kv : tensors) names.insert(kv.first);
            for (auto &oname : order)
            {
                auto it = ops.find(oname);
                if (it == ops.end()) continue;
                for (auto &n : it->second.in_names) names.insert(n);
                for (auto &n : it->second.out_names) names.insert(n);
            }
            for (auto &n : names)
            {
                auto tit = tensors.find(n);
                if (tit == tensors.end()) continue;
                auto git = grads.find(n);
                if (git != grads.end())
                {
                    const size_t gb = git->second.size() * elem;
                    if (device_ != Device::CUDA || git->second.data) e.host_grads += gb;
                    if (device_ == Device::CUDA) e.device_grads += gb;
                }
                else if (include_grads)
                {
                    const size_t gb = tit->second.size() * elem;
                    // On CUDA gradients live in device storage (host tiles are
                    // metadata-only unless explicitly materialized).
                    if (device_ != Device::CUDA) e.host_grads += gb;
                    else e.device_grads += gb;
                }
            }
            // Optimizer: FP32 master + two Adam moments on host, m/v on device.
            if (include_optimizer)
            {
                size_t param_bytes = 0;
                for (auto &n : param_names_)
                {
                    auto it = tensors.find(n);
                    if (it != tensors.end()) param_bytes += it->second.size() * elem;
                }
                // FP32 masters share storage with the parameter tensors counted
                // above; only host-side Adam moments add host bytes.  On CUDA
                // m/v live in persistent device slots, so host optimizer is 0.
                e.host_optimizer = (device_ == Device::CUDA) ? 0 : param_bytes * 2;
                if (device_ == Device::CUDA) e.device_optimizer = param_bytes * 2;
            }
            if (include_bf16 && device_ == Device::CUDA && bf16_autocast())
            {
                // Versioned parameter rounding cache + per-tensor scratch.
                for (auto &kv : tensors) e.device_bf16 += kv.second.size() * elem;
            }
            // Op-internal device workspaces (mirrors cuda.hpp slot layouts).
            for (auto &oname : order)
            {
                auto it = ops.find(oname);
                if (it == ops.end()) continue;
                const auto &o = it->second;
                auto in_size = [&](size_t i) -> size_t {
                    return (i < o.in.size() && o.in[i]) ? o.in[i]->size() : 0;
                };
                if (o.kind == "linear_ce")
                {
                    if (auto sp = std::any_cast<std::shared_ptr<loss::linear_ce_state<float>>>(&o.cache))
                    {
                        const size_t N = (o.in.size() > 0 && o.in[0] && o.in[0]->shape().size() > 0)
                                             ? o.in[0]->shape()[0] : 0;
                        const size_t V = (o.in.size() > 1 && o.in[1] && o.in[1]->shape().size() > 0)
                                             ? o.in[1]->shape()[0] : 0;
                        const size_t C = std::min<size_t>(V ? V : 1, (size_t)(*sp)->cfg.chunk);
                        e.device_workspaces += N * (4 * sizeof(float) * 4 + 8 + C * sizeof(float));
                    }
                }
                else if (o.kind == "ce_head")
                {
                    const size_t N = (o.in.size() > 0 && o.in[0] && o.in[0]->shape().size() > 0)
                                         ? o.in[0]->shape()[0] : 0;
                    const size_t V = (o.in.size() > 1 && o.in[1] && o.in[1]->shape().size() > 0)
                                         ? o.in[1]->shape()[0] : 0;
                    e.device_workspaces += N * V * 2 * sizeof(float) + N * sizeof(float) * 2 +
                                           N * sizeof(int64_t);
                }
                else if (o.kind == "fcda")
                {
                    if (auto sp = std::any_cast<std::shared_ptr<gd::fcda_state<float>>>(&o.cache))
                    {
                        const auto &cf = (*sp)->cfg;
                        const size_t R = (size_t)cf.B * cf.H;
                        const size_t dd = (size_t)cf.Dk * cf.Dv;
                        e.device_workspaces += R * cf.L * dd * sizeof(float);
                        const bool fw_smem =
                            (dd + (size_t)4 * cf.Dk + (size_t)3 * cf.Dv) * sizeof(float) <= 44 * 1024;
                        const bool bw_smem =
                            (dd + (size_t)4 * cf.Dk + (size_t)8 * cf.Dv + 256) * sizeof(float) <= 44 * 1024;
                        if (!fw_smem) e.device_workspaces += R * dd * sizeof(float);
                        if (!bw_smem) e.device_workspaces += R * dd * sizeof(float);
                    }
                }
                else if (o.kind == "moa")
                {
                    if (auto sp = std::any_cast<std::shared_ptr<moa::moa_state<float>>>(&o.cache))
                    {
                        const auto &cf = (*sp)->cfg;
                        const size_t N = (size_t)cf.N, D = (size_t)cf.D, E = (size_t)cf.E,
                                     K = (size_t)cf.K, H = (size_t)cf.H;
                        size_t fl = 0;
                        fl += N * E * 8;   // up/dn logits, scores, wmat_up/dn, dl/ds/dwr...
                        fl += N * E * 16;  // remaining N*E buffers (dl_up/dn, ds_up/dn, dwr_up/dn, wmat)
                        fl += N * K * 8;
                        fl += E * 2;
                        fl += N * H * 2 + N * 2 * H * 4 + N * D * 4;
                        e.device_workspaces += fl * sizeof(float) + N * K * sizeof(int) * 2 +
                                               E * sizeof(float) * 2;
                    }
                }
                else if (o.kind == "router_balance")
                {
                    if (auto cf = std::any_cast<rt::router_balance_cfg>(&o.cache))
                        e.device_workspaces += (size_t)cf->target.size() * 2 * sizeof(float);
                }
                else if (o.kind == "embedding" || o.kind == "gather" || o.kind == "take_col")
                {
                    if (auto ids = std::any_cast<std::vector<int64_t>>(&o.cache))
                        e.device_workspaces += ids->size() * sizeof(int64_t);
                }
                else if (o.kind == "scatter")
                {
                    if (auto cf = std::any_cast<emb::scatter_cfg>(&o.cache))
                        e.device_workspaces += cf->idx.size() * sizeof(int64_t);
                }
                (void)in_size;
            }
            // Available memory.
            if (device_ == Device::CUDA)
            {
                auto &b = cuda_be::backend();
                if (!b.memory_info(e.gpu_free, e.gpu_total))
                {
                    e.gpu_free = e.gpu_total = 0;
                }
                e.device_used_by_tape = b.device_bytes_of(this);
            }
            query_host_memory(e.host_available, e.host_total_ram);
            e.device_additional_needed =
                e.device_total() > e.device_used_by_tape
                    ? e.device_total() - e.device_used_by_tape
                    : 0;
            // Tensor storage already exists; only grads/optimizer are future.
            e.host_additional_needed = e.host_grads + e.host_optimizer;
            e.fits = true;
            if (device_ == Device::CUDA && e.gpu_total > 0 &&
                e.device_additional_needed > e.gpu_free)
                e.fits = false;
            if (e.host_available > 0 && e.host_additional_needed > e.host_available)
                e.fits = false;
            return e;
        }

        // ------------------------------------------------------------------
        // Startup budget check — the one and only place memory is budgeted.
        //
        // It only looks at what is already known before any graph exists: the
        // registered parameter manifest (shapes, no data touched) plus the
        // optimizer state those parameters will need.  Nothing is allocated by
        // this call: it is arithmetic over sizes plus cudaMemGetInfo /
        // GlobalMemoryStatusEx, so it is safe to call the moment the model's
        // parameters are registered.
        //
        // Activations and op-internal workspaces are deliberately NOT predicted
        // here — they exist only once a graph is built, and a wrong guess would
        // either block a run that fits or wave through one that does not.  That
        // part is left to the allocator: a failing cudaMalloc raises
        // TapeOomError (see tape_oom), which the driver catches to stop cleanly.
        // ------------------------------------------------------------------
        MemoryEstimate estimate_param_memory(bool include_grads = true,
                                             bool include_optimizer = true,
                                             bool include_bf16 = true,
                                             int optimizer_moments = 2) const
        {
            MemoryEstimate e;
            const size_t elem = sizeof(T);
            size_t param_bytes = 0, host_param_bytes = 0, grad_bytes = 0;
            for (auto &n : param_names_)
            {
                auto it = tensors.find(n);
                if (it == tensors.end()) continue;
                const size_t b = it->second.size() * elem;
                param_bytes += b; // one copy: FP32 master == the parameter itself
                // A frozen parameter (set_no_grad) keeps its weights but has no
                // gradient buffer and no optimizer state: it is budgeted as
                // weights only, which is what a scheme-1 run actually allocates.
                if (nograd_.count(n) == 0) grad_bytes += b;
                if (device_ != Device::CUDA || it->second.data) host_param_bytes += b;
            }
            // Weights: device mirror on CUDA, host storage otherwise.
            if (device_ == Device::CUDA) e.device_tensors = param_bytes;
            e.host_tensors = host_param_bytes;
            // Gradients for the parameters (activation gradients are not known
            // until the graph is built).
            if (include_grads)
            {
                if (device_ == Device::CUDA) e.device_grads = grad_bytes;
                else e.host_grads = grad_bytes;
            }
            // AdamW keeps two moments per parameter; Muon keeps one recursive
            // momentum buffer for matrix parameters (optimizer_moments = 1);
            // SGD keeps none.  FP32 masters share the parameter storage.
            if (include_optimizer)
            {
                const size_t m = (size_t)std::max(optimizer_moments, 0);
                if (device_ == Device::CUDA) e.device_optimizer = grad_bytes * m;
                else e.host_optimizer = grad_bytes * m;
            }
            if (include_bf16 && device_ == Device::CUDA && bf16_autocast())
            {
                // Only the params that actually enter an autocast op get a
                // versioned BF16 rounding copy, and those copies are created
                // lazily on first use.  A frozen table (set_no_grad) is read by
                // FP32-compute operators only -- the row gather of `embedding`
                // and the streaming `linear_ce` of lm_head are both declared
                // Float32 -- so it never materialises a shadow: count just the
                // trainable ones, which is what a --train_scope core run
                // allocates.  (Over-counting here would fail the budget gate on
                // a run that fits.)
                size_t bf16_bytes = 0;
                for (auto &n : param_names_)
                {
                    if (nograd_.count(n)) continue;
                    auto it = tensors.find(n);
                    if (it != tensors.end()) bf16_bytes += it->second.size() * elem;
                }
                e.device_bf16 = bf16_bytes;
            }
            // Available memory, minus what this Tape already holds.
            if (device_ == Device::CUDA)
            {
                auto &b = cuda_be::backend();
                if (!b.memory_info(e.gpu_free, e.gpu_total)) e.gpu_free = e.gpu_total = 0;
                e.device_used_by_tape = b.device_bytes_of(this);
            }
            query_host_memory(e.host_available, e.host_total_ram);
            e.device_additional_needed = e.device_total() > e.device_used_by_tape
                                             ? e.device_total() - e.device_used_by_tape
                                             : 0;
            e.host_additional_needed = e.host_grads + e.host_optimizer;
            e.fits = true;
            if (device_ == Device::CUDA && e.gpu_total > 0 &&
                e.device_additional_needed > e.gpu_free)
                e.fits = false;
            if (e.host_available > 0 && e.host_additional_needed > e.host_available)
                e.fits = false;
            return e;
        }

        // Throws TapeError when weights + grads + optimizer state cannot fit in
        // the memory available right now (max_utilization leaves headroom, e.g.
        // 0.9 = use at most 90% of what is free).  Allocates nothing.
        MemoryEstimate assert_startup_budget(double max_utilization = 0.9,
                                             bool include_grads = true,
                                             bool include_optimizer = true,
                                             bool include_bf16 = true,
                                             int optimizer_moments = 2) const
        {
            MemoryEstimate e = estimate_param_memory(include_grads, include_optimizer,
                                                     include_bf16, optimizer_moments);
            const double util = max_utilization <= 0.0 ? 1.0 : max_utilization;
            bool ok = true;
            if (device_ == Device::CUDA && e.gpu_total > 0 &&
                (double)e.device_additional_needed > (double)e.gpu_free * util)
                ok = false;
            if (e.host_available > 0 &&
                (double)e.host_additional_needed > (double)e.host_available * util)
                ok = false;
            if (device_ == Device::CUDA && e.gpu_total > 0)
            {
                const double share =
                    (double)(e.device_total() > e.device_used_by_tape ? e.device_total()
                                                                     : e.device_used_by_tape) *
                    100.0 / (double)e.gpu_total;
                if (share > 85.0)
                    std::fprintf(stderr,
                                 "[Tape][VRAM WARNING] startup budget (weights + grads + "
                                 "optimizer) is %.0f%% of dedicated GPU memory %.1f MB - "
                                 "little room is left for activations\n",
                                 share, (double)e.gpu_total / 1048576.0);
            }
            e.fits = ok;
            if (!ok)
                tape_fail("memory budget exceeded at startup:\n" + e.report() +
                          "\n  note: activations and op workspaces are not part of this "
                          "check; a runtime allocation failure stops the run with an OOM "
                          "error instead");
            return e;
        }

        // Runtime VRAM pressure warning (85% / 95% of dedicated memory, with
        // throttling).  Reporting only: the budget gate is the startup check.
        void warn_vram_pressure(const char *tag = nullptr) const
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA && cuda_ready())
                    cuda_be::backend().warn_vram_pressure(tag);
        }

        size_t shrink_cuda_pool(size_t keep_bytes = (size_t)256 * 1024 * 1024)
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA && cuda_ready())
                    return cuda_be::backend().shrink_pool(keep_bytes);
            return 0;
        }

        // Graph-based diagnostic only: what the *currently built* graph +
        // optimizer footprint would take (see estimate_param_memory /
        // assert_startup_budget for the budget gate, which runs at startup and
        // allocates nothing).
        MemoryEstimate estimate_memory_now() const
        {
            return estimate_memory(true, true, true);
        }

        void set_device(Device d)
        {
            if (d == Device::CUDA)
            {
                auto &b = cuda_be::backend();
                if (!b.init())
                    tape_fail("CUDA backend unavailable: " + b.error());
                device_ = Device::CUDA;
                return;
            }
            if (device_ == Device::CUDA) sync();
            device_ = Device::CPU;
        }
        // Wait for all queued device work (forward/backward/optimizer).
        void sync()
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA) cuda_be::backend().sync();
        }
        size_t cuda_peak_bytes() const
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA) return cuda_be::backend().peak_bytes();
            return 0;
        }
        // Device-mirror keys are prefixed with the *Tape* address by the backend
        // (`Backend::key(&tape, ...)`), so every host<->device bridge here must
        // use `this` too.  Using the Graph pointer instead silently mismatches
        // the key, `download()` finds nothing and every host read (losses,
        // gradients, checkpoint weights) returns stale zeros.
        // Pull one tensor's device mirror back into the host table.
        void sync_tensor(std::string_view name)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ != Device::CUDA) return;
                auto it = tensors.find(std::string(name));
                if (it != tensors.end())
                    cuda_be::backend().download(
                        cuda_be::Backend::key(this, "t/", it->first), it->second);
            }
        }

        // CPU thread policy shared by OpenMP kernels and the BLAS dispatcher.
        static void set_cpu_threads(int n)
        {
#ifdef _OPENMP
            omp_set_num_threads(n);
#endif
            mm::blas_threads(n);
        }
        static int cpu_threads()
        {
#ifdef _OPENMP
            return omp_get_max_threads();
#else
            return 1;
#endif
        }

        // ---------------- precision policy --------------------------------
        // Compute precision is a tape-level policy; each op's declared tag
        // (compute_dtype, derived from its min_dtype) says whether it runs in
        // BF16 or FP32. Under Precision::BFloat16 every BF16-tagged op sees
        // bf16-rounded inputs/weights (versioned copies for parameters) and
        // stores bf16-rounded outputs; FP32-tagged ops (norm/softmax/loss/
        // reductions) are untouched. Gradients and master weights stay FP32.
        Precision precision() const { return precision_; }
        void set_precision(Precision p) { precision_ = p; }
        bool bf16_autocast() const { return precision_ == Precision::BFloat16 && std::is_same_v<T, float>; }

        // ---------------- operator fusion ---------------------------------
        // Off by default: the graph is executed exactly as written.  When on,
        // forward() first rewrites fusable pairs (see fuse_pass) into a single
        // fused op and then executes that.  TAPE_FUSE=1 turns it on process-wide.
        static bool fusion_default()
        {
            static const bool on = [] {
                const char *e = std::getenv("TAPE_FUSE");
                return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
            }();
            return on;
        }
        void set_fusion(bool on) { g_->fusion = on; }
        bool fusion() const { return g_->fusion; }

        // 构图期调用 (单线程): 登记参数名并分配一个稳定的 bf16 缓存槽。
        // 前向期只读这张表, 所以查表是无锁的。
        void mark_param(std::string_view name)
        {
            std::string s(name);
            param_names_.emplace(s);
            g_->observed_names.insert(s);
            if (bf16_slot_of_.find(s) == bf16_slot_of_.end())
            {
                bf16_slot_of_.emplace(s, bf16_slots_.size());
                bf16_slots_.push_back(std::make_unique<typename Graph::Bf16Slot>());
            }
        }
        bool is_param(std::string_view name) const { return param_names_.count(std::string(name)) != 0; }

        // Freeze a parameter against gradient computation (docs/Backward.md 方案一:
        // the frozen base of a HippoReplay-only post-training).
        //
        // Unlike `Optimizer::Param::trainable == false` -- which only stops the
        // *update* -- this removes the gradient itself: `prepare_backward` skips
        // the buffer, the op's `gin` slot becomes null and the kernels take their
        // "gradient not wanted" branch, so the dW GEMM/scatter of a frozen weight
        // is never launched and no host/device gradient memory exists for it.
        //
        // The gradient still flows *through* the ops that read the weight: dX is
        // a different `gin` slot and is unaffected, so trainable tensors behind a
        // frozen weight (the HippoReplay reader head) keep receiving exactly the
        // gradient they received before.
        void set_no_grad(std::string_view name)
        {
            const std::string s(name);
            nograd_.emplace(s);
            grads.erase(s); // drop any buffer from an earlier full-grad step
        }
        void clear_no_grad(std::string_view name) { nograd_.erase(std::string(name)); }
        bool is_no_grad(std::string_view name) const
        {
            return nograd_.count(std::string(name)) != 0;
        }
        size_t num_no_grad() const { return nograd_.size(); }
        // Call after weights change (Optimizer::step does this): drops cached
        // bf16 weight copies so the next forward reloads them.
        void bump_weight_version()
        {
            // 版本号一抬, 所有槽位立即失效 (读者只需一次 acquire load 就能看出)。
            weight_version_.fetch_add(1, std::memory_order_release);
            // 旧副本此时没有 worker 在跑 (step 之间), 可以安全作废并回收。
            for (auto &s : bf16_slots_)
            {
                s->tensor.store(nullptr, std::memory_order_release);
                s->version.store(0, std::memory_order_relaxed);
                s->owned.clear();
            }
        }
        uint64_t weight_version() const { return weight_version_.load(std::memory_order_acquire); }

        void set_backward_config(const BackwardConfig &b) { bcfg_ = b; }
        const BackwardConfig &backward_config() const { return bcfg_; }

        // ---------------- module Tapes and naming scopes --------------------
        // A module (attention, MoA, FFN, router, ...) is written as its own
        // builder over the *same* graph: `sub()` hands out another Tape handle on
        // this graph, and `Scope` pushes a naming prefix for the duration of the
        // module.  The operators a module records are appended to the shared op
        // list in build order, so composing module Tapes yields one Tape at run
        // time — one forward(), one backward(), one optimizer — while the
        // intermediates of each module keep a readable name
        // ("layers.0.moa/lin#42") and cannot collide with another instance.
        //
        //   TVar attn(Tape<T> &t, TVar x) {
        //       Tape<T>::Scope sc(t, "attn");
        //       auto h = x | flow::rmsnorm(...) | ...;   // names prefixed
        //       return h;                                // scope pops here
        //   }
        Tape sub() const { return Tape(g_, policy_); }
        struct Scope
        {
            Scope(const Tape &t, std::string prefix) : g_(t.graph())
            {
                g_->push_scope(prefix);
            }
            ~Scope() { g_->pop_scope(); }
            Scope(const Scope &) = delete;
            Scope &operator=(const Scope &) = delete;

        private:
            std::shared_ptr<Graph> g_;
        };
        // Concatenation of the active scopes ("" at the root).
        std::string scope_name() const { return g_->scope_prefix(); }

        // ---------------- merging independent Tapes ------------------------
        // Absorb the graph of a Tape built on its own Graph (a module developed
        // and unit-tested standalone) into this one:
        //
        //   * operators are replayed in insertion order under `prefix`;
        //   * parameters keep their values and their parameter status;
        //   * activations are re-allocated and recomputed by the kernels;
        //   * `bind` maps source tensor names onto existing names here (that is
        //     how the module's inputs are wired);
        //   * the returned map translates every source name to its new name.
        //
        // With an Eager target the replayed operators run immediately, so the
        // tensors named in `bind` must already be computed.
        std::unordered_map<std::string, std::string>
        merge(const Tape &other, std::string prefix = {},
              const std::unordered_map<std::string, std::string> &bind = {})
        {
            if (other.g_ == g_) tape_fail("merge: source and target share one graph");
            std::unordered_map<std::string, std::string> name_map;
            if (other.g_->order.empty()) return name_map;
            auto mapped = [&](const std::string &n) -> const std::string & {
                auto it = name_map.find(n);
                if (it == name_map.end()) tape_fail("merge: unmapped tensor '" + n + "'");
                return it->second;
            };
            for (auto &kv : other.g_->tensors)
            {
                auto b = bind.find(kv.first);
                if (b != bind.end())
                {
                    name_map.emplace(kv.first, b->second);
                    ensure(b->second);
                    continue;
                }
                const std::string dst =
                    prefix.empty() ? kv.first : prefix + "/" + kv.first;
                name_map.emplace(kv.first, dst);
                if (other.is_param(kv.first))
                {
                    ensure(dst) = kv.second.shallow_copy();
                    param_names_.insert(dst);
                }
                else if (!tensors.count(dst))
                {
                    ensure(dst) = tensor_t(kv.second.shape());
                }
            }
            for (auto &oname : other.g_->order)
            {
                op<T> src = other.g_->ops.at(oname);
                op<T> dst;
                dst.name = prefix.empty() ? oname : prefix + "/" + oname;
                dst.kind = src.kind;
                dst.kind_id = src.kind_id ? src.kind_id : op_kind_of(src.kind);
                for (auto &n : src.in_names) dst.in_names.push_back(mapped(n));
                for (auto &n : src.out_names) dst.out_names.push_back(mapped(n));
                dst.fw = src.fw;
                dst.bw = src.bw;
                dst.min_dtype = src.min_dtype;
                dst.compute_dtype = src.compute_dtype;
                dst.cache = std::move(src.cache);
                add(std::move(dst));
                if (policy_ == Policy::Eager) run_op((int)order.size() - 1);
            }
            bump_weight_version();
            return name_map;
        }

        // ---------------- tensor table ------------------------------------
        tensor_t &ensure(std::string_view name)
        {
            return tensors.try_emplace(std::string(name)).first->second;
        }
        tensor_t &tensor(std::string_view name)
        {
            auto it = tensors.find(std::string(name));
            if (it == tensors.end()) tape_fail("tensor not found: " + std::string(name));
            g_->observed_names.emplace(it->first);
            maybe_download(it->first, it->second);
            return it->second;
        }
        const tensor_t &tensor(std::string_view name) const
        {
            auto it = tensors.find(std::string(name));
            if (it == tensors.end()) tape_fail("tensor not found: " + std::string(name));
            const_cast<Tape *>(this)->maybe_download(it->first, it->second);
            return it->second;
        }
        // Host value of several scalar tensors, in ONE device round trip: on
        // CUDA every mirror copy is queued on the backend stream and synced
        // once, so reading ce and aux after a forward costs one sync, not two.
        // An invalid Var yields 0, so an absent loss term needs no special case.
        // Batch host mirror download: queue every named tensor on the stream and
        // synchronise once (a table/memory update that reads several GPU tensors
        // on the host then costs one sync instead of one per tensor).
        void download_tensors(const std::vector<std::string> &names)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ == Device::CUDA && cuda_ready())
                {
                    std::vector<std::pair<std::string, tensor_t *>> items;
                    items.reserve(names.size());
                    for (const auto &nm : names)
                    {
                        auto it = tensors.find(nm);
                        if (it == tensors.end()) continue;
                        items.emplace_back(cuda_be::Backend::key(this, "t/", nm), &it->second);
                    }
                    if (!items.empty()) cuda_be::backend().download_many(items);
                }
            }
        }

        void scalars(std::initializer_list<Var<T>> vs, double *out)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ == Device::CUDA && cuda_ready())
                {
                    std::vector<std::pair<std::string, tensor_t *>> items;
                    items.reserve(vs.size());
                    for (const Var<T> &v : vs)
                    {
                        if (!v.valid()) continue;
                        auto it = tensors.find(v.key());
                        if (it == tensors.end()) continue;
                        items.emplace_back(cuda_be::Backend::key(this, "t/", it->first),
                                           &it->second);
                    }
                    cuda_be::backend().download_many(items);
                }
            }
            size_t i = 0;
            for (const Var<T> &v : vs)
            {
                if (v.valid() && v.tensor().size()) out[i] = (double)v.tensor().raw_data()[0];
                ++i;
            }
        }
        // ---- TokenTrace (docs/TokenTrace.md) --------------------------------
        // The CE head is a `linear_ce` op whose second output `loss + ".tok"`
        // carries the per-token CE of the block it was built for, and whose
        // state holds the two knobs the driver turns between that forward and
        // its backward:
        //
        //   ce_per_token(loss)          the [N] per-token CE of the block
        //   ce_set_row_weights(loss, w) per-token CE gradient weight (stop-grad)
        //   ce_set_repeat(loss, e, lam) W^rep entries of docs/Backward.md
        //
        // All three must be used inside one block (the ops and their state are
        // rebuilt by every forward_stream/reset): the CE forward runs eagerly,
        // so the gate is decided from the values this very forward produced and
        // only the backward is gated.
        std::vector<float> ce_per_token(std::string_view loss_key)
        {
            const std::string tok = std::string(loss_key) + ".tok";
            if (device_ == Device::CUDA && cuda_ready()) download_tensors({tok});
            auto it = tensors.find(tok);
            std::vector<float> out;
            if (it == tensors.end() || it->second.size() == 0) return out;
            const tensor_t &src = it->second;
            out.resize(src.size());
            for (size_t i = 0; i < src.size(); ++i) out[i] = (float)src.raw_data()[i];
            return out;
        }
        // State of a linear_ce op (null when the op is not in the graph).
        std::shared_ptr<loss::linear_ce_state<float>> ce_state_of(std::string_view loss_key)
        {
            auto it = ops.find(std::string(loss_key) + "/op");
            if (it == ops.end()) return nullptr;
            if (auto sp =
                    std::any_cast<std::shared_ptr<loss::linear_ce_state<float>>>(&it->second.cache))
                return *sp;
            return nullptr;
        }
        void ce_set_row_weights(std::string_view loss_key, std::vector<float> w)
        {
            if (auto sp = ce_state_of(loss_key)) sp->cfg.row_w = std::move(w);
        }
        void ce_set_repeat(std::string_view loss_key, std::vector<loss::linear_ce_rep> entries,
                           float lambda)
        {
            if (auto sp = ce_state_of(loss_key))
            {
                sp->cfg.rep = std::move(entries);
                sp->cfg.rep_lambda = lambda;
            }
        }
        void set(std::string_view name, tensor_t t)
        {
            const std::string k(name);
            g_->observed_names.insert(k);
            ensure(name) = std::move(t);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    cuda_be::backend().invalidate(cuda_be::Backend::key(this, "t/", k));
        }
        // Update a host tensor in place (reusing its storage across steps)
        // instead of replacing the Tensor object; invalidates the device mirror
        // so the next CUDA use uploads the new values.
        void assign_host(std::string_view name, const std::vector<size_t> &shape,
                         const std::vector<float> &values)
        {
            g_->observed_names.emplace(name);
            tensor_t &t = ensure(name);
            if (t.shape() != shape) t = tensor_t(shape);
            T *p = t.raw_data();
            const size_t n = t.size();
            for (size_t i = 0; i < n && i < values.size(); ++i)
                p[i] = from_num<T>(values[i]);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    cuda_be::backend().invalidate(
                        cuda_be::Backend::key(this, "t/", std::string(name)));
        }
        bool has(std::string_view name) const { return tensors.count(std::string(name)) != 0; }

        // ---------------- raw tensor <-> Var bridge -----------------------
        std::string fresh_name(std::string_view hint = "v")
        {
            std::string n = g_->scope_prefix();
            n += hint;
            n += '#';
            n += std::to_string(name_counter_++);
            return n;
        }
        Var<T> var(std::string_view name)
        {
            g_->observed_names.emplace(name);
            auto &t = ensure(name);
            return Var<T>(this, &t, std::string(name));
        }
        Var<T> input(std::string name, tensor_t t)
        {
            set(name, std::move(t));
            return var(name);
        }
        Var<T> param(std::string name, tensor_t t) { return input(std::move(name), std::move(t)); }

        // Append one operator and (in eager mode) execute it immediately.
        Var<T> run(op<T> o)
        {
            if (o.out_names.empty())
                tape_fail("run: operator must have an output");
            std::string out = o.out_names.front();
            if (forward_replay_)
            {
                if (forward_cursor_ < order.size())
                {
                    auto it = ops.find(order[forward_cursor_]);
                    if (it != ops.end())
                    {
                        op<T> &cop = it->second;
                        if (cop.name == o.name && cop.kind == o.kind &&
                            cop.in_names == o.in_names && cop.out_names == o.out_names)
                        {
                            // Static forward plan hit: reuse the cached op node
                            // (no map insertion / name re-registration), refresh
                            // only per-step dynamic config/kernels and execute.
                            if (!cop.kind_id) cop.kind_id = op_kind_of(cop.kind);
                            cop.fw = std::move(o.fw);
                            cop.bw = std::move(o.bw);
                            cop.min_dtype = o.min_dtype;
                            cop.compute_dtype = o.compute_dtype;
                            cop.cache = std::move(o.cache);
                            ++forward_cursor_;
                            if (policy_ == Policy::Eager) execute_fw_op(cop);
                            return Var<T>(this, &ensure(out), out);
                        }
                    }
                    // Plan diverged (e.g. routing changed the op sequence):
                    // drop the stale suffix and append freshly built ops.
                    for (size_t k = forward_cursor_; k < order.size(); ++k)
                        ops.erase(order[k]);
                    order.resize(forward_cursor_);
                }
                forward_replay_ = false;
            }
            o.kind_id = op_kind_of(o.kind);
            add(std::move(o));
            if (policy_ == Policy::Eager)
                run_op((int)order.size() - 1);
            return Var<T>(this, &ensure(out), out);
        }

        void run_op(int i) { execute_fw(i); }

        // Diagnostic: which operator kinds the CUDA backend cannot run itself
        // (they fall back to the CPU and pay a device->host round trip each).
        // Filled only when MM_OPSTATS is set; see print_cuda_op_stats().
        struct CudaOpStats
        {
            std::map<std::string, size_t> device, host;
            size_t host_bytes = 0;
        };
        static CudaOpStats &cuda_op_stats()
        {
            static CudaOpStats s;
            return s;
        }
        static bool cuda_op_stats_on()
        {
            static const bool on = std::getenv("MM_OPSTATS") != nullptr;
            return on;
        }
        static std::string cuda_op_stats_report()
        {
            auto &s = cuda_op_stats();
            std::vector<std::pair<size_t, std::string>> rows;
            size_t dev = 0, host = 0;
            for (auto &kv : s.device) dev += kv.second;
            for (auto &kv : s.host)
            {
                host += kv.second;
                rows.emplace_back(kv.second, kv.first);
            }
            std::sort(rows.begin(), rows.end(), std::greater<>());
            std::string o = "cuda ops   : " + std::to_string(dev) + " on device, " +
                            std::to_string(host) + " on the CPU fallback (" +
                            std::to_string((double)s.host_bytes / 1048576.0) +
                            " MB pulled back)\n";
            for (size_t i = 0; i < rows.size() && i < 20; ++i)
                o += "  " + std::to_string(rows[i].first) + "  " + rows[i].second + "\n";
            return o;
        }

        // Run one operator's forward under the current precision policy:
        //   1. materialise bf16-rounded effective inputs (FP32 ops untouched);
        //   2. call the kernel;
        //   3. round bf16-compute outputs to bf16 values.
        void execute_fw(int i)
        {
            execute_fw_op(ops.at(order[(size_t)i]));
        }

        void execute_fw_op(op<T> &o)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (cuda_ready() && cuda_be::backend().supports(o))
                {
                    if (cuda_op_stats_on()) cuda_op_stats().device[o.kind]++;
                    cuda_be::backend().forward(*this, o);
                    return;
                }
                if (cuda_ready())
                {
                    if (cuda_op_stats_on())
                    {
                        cuda_op_stats().host[o.kind]++;
                        for (auto *p : o.in)
                            if (p) cuda_op_stats().host_bytes += p->size() * sizeof(float);
                    }
                    cuda_be::backend().materialize_inputs(*this, o);
                }
            }
            if (policy_ == Policy::Hybrid && worker_flag())
            {
                // Exactly one pool worker may enter a foreign OpenMP/BLAS
                // region at a time; GPU work keeps running on its stream.
                std::lock_guard<std::mutex> lk(hybrid_mu_);
                const bool prev = worker_flag();
                worker_flag() = false;
                forward_cpu(o);
                worker_flag() = prev;
            }
            else
            {
                forward_cpu(o);
            }
        }

        // Run one operator's backward step through the same dispatch used by
        // the dynamic graph (CUDA backend if supported, otherwise CPU kernel
        // with mirror materialisation).  Shared with static_graph so static and
        // dynamic graphs have identical execution semantics.
        void backward_one(op<T> &o, const BackwardConfig *bc)
        {
            if (!o.bw) return;
            if constexpr (std::is_same_v<T, float>)
            {
                if (cuda_ready() && cuda_be::backend().supports(o))
                {
                    cuda_be::backend().backward(*this, o, bc);
                    return;
                }
                if (cuda_ready()) cuda_be::backend().materialize_grads(*this, o);
            }
            auto ctx = o.make_ctx(bc, bf16_autocast());
            {
                const omp_work_scope omp_n(op_elems(o));
                o.bw(ctx);
            }
            mark_cpu_grads(o);
        }

        // ---------------- operator table ----------------------------------
        // Resolve an operator's zero-copy operand pointers into the tensor store.
        // References stay valid across rehash because unordered_map is node-based.
        void resolve_op(op<T> &o)
        {
            o.in.clear();
            o.out.clear();
            o.in_eff.clear();
            o.scratch_in.clear();
            o.gin.clear();
            o.gout.clear();
            for (auto &s : o.in_names) o.in.push_back(&ensure(s));
            for (auto &s : o.out_names) o.out.push_back(&ensure(s));
        }

        void add(op<T> o)
        {
            // The tape dtype must be able to represent the operator's declared
            // compute precision (storage of its outputs and its f32 compute).
            if (!dtype_ok(o.compute_dtype, dtype_of<T>()))
                tape_fail("op '" + o.name + "': tape dtype below the operator's compute precision");
            if (o.fw == nullptr)
                tape_fail("op '" + o.name + "': null forward kernel");
            if (ops.count(o.name))
                tape_fail("duplicate op name: " + o.name);
            if (!o.kind_id) o.kind_id = op_kind_of(o.kind);
            // Reuse the persistent state registered under this op name: the
            // graph is rebuilt every step with the same names, and a stateful
            // op's cache carries its scratch buffers (ce_head's N*chunk tile,
            // fcda's per-thread workspace, ...).  The freshly built state only
            // contributes its per-step fields -- see adopt_ptr_state in ops.hpp.
            if (o.adopt && o.cache.has_value())
            {
                std::any &slot = g_->state_pool[o.name];
                if (!slot.has_value())
                    slot = o.cache;
                else
                    o.adopt(slot, std::any(std::move(o.cache)));
                o.cache = slot;
            }
            // Resolve zero-copy operand pointers (references into the store
            // stay valid across rehash because unordered_map is node-based).
            resolve_op(o);
            order.push_back(o.name);
            ops.emplace(o.name, std::move(o));
        }

        size_t num_ops() const { return order.size(); }

        // ---------------- operator fusion ---------------------------------
        // Rewrite runs of meta-operators into single fused operators (ops/meta.hpp).
        // Three families share one meta-op vocabulary, so every difference between
        // the operators involved (an activation, a scale, a clamp, a residual add,
        // a reduction) is expressed as a meta-op and the fused kernel is generated
        // from it rather than hand-written:
        //
        //   gemm_epi  : linear/matmul (+bias) + elementwise epilogue stages
        //   ew_chain  : 2..3 consecutive elementwise stages
        //   ew_reduce : elementwise stages + sum_all
        //
        // Admission stays conservative: an intermediate is folded only when it has
        // exactly one consumer, is not a parameter and was never touched through
        // the public accessors; every stage also keeps its own BF16 rounding point,
        // so the fused graph is bit-identical to the unfused one.
        //
        // Runs at forward() while fusion is enabled (TAPE_FUSE=1 or
        // set_fusion(true)); idempotent, because a fused op is neither a producer
        // nor a meta-op.
        static int meta_of(const op<T> &o, meta::stage &s, bool &bf)
        {
            auto same = [&](kernel_fn<T> f, kernel_fn<T> b) { return o.fw == f && o.bw == b; };
            s = meta::stage{};
            bf = dtype_rank(o.compute_dtype) <= dtype_rank(dtype_t::BFloat16);
            if (same(&ew::scale_fw<T>, &ew::scale_bw<T>) && o.cache.type() == typeid(float))
            {
                s.op = meta::EW::Scale;
                s.k = std::any_cast<float>(o.cache);
                return 1;
            }
            if (same(&ew::clamp_fw<T>, &ew::clamp_bw<T>) &&
                o.cache.type() == typeid(std::pair<float, float>))
            {
                auto pr = std::any_cast<std::pair<float, float>>(o.cache);
                s.op = meta::EW::Clamp;
                s.lo = pr.first;
                s.hi = pr.second;
                return 1;
            }
            if (same(&ew::add_scale_fw<T>, &ew::add_scale_bw<T>) &&
                o.cache.type() == typeid(float))
            {
                s.op = meta::EW::AddScale;
                s.k = std::any_cast<float>(o.cache);
                return 1; // binary, reported below
            }
            if (same(&ew::unary_fw<T, ew::relu_f<T>>, &ew::unary_bw<T, ew::relu_f<T>>))
            {
                s.op = meta::EW::Relu;
                return 1;
            }
            if (same(&ew::unary_fw<T, ew::silu_f<T>>, &ew::unary_bw<T, ew::silu_f<T>>))
            {
                s.op = meta::EW::Silu;
                return 1;
            }
            if (same(&ew::unary_fw<T, ew::sigmoid_f<T>>, &ew::unary_bw<T, ew::sigmoid_f<T>>))
            {
                s.op = meta::EW::Sigmoid;
                return 1;
            }
            if (same(&ew::unary_fw<T, ew::tanh_f<T>>, &ew::unary_bw<T, ew::tanh_f<T>>))
            {
                s.op = meta::EW::Tanh;
                return 1;
            }
            if (same(&ew::unary_fw<T, ew::gelu_tanh_f<T>>, &ew::unary_bw<T, ew::gelu_tanh_f<T>>))
            {
                s.op = meta::EW::GeluTanh;
                return 1;
            }
            if (same(&ew::binary_fw<T, ew::add_f<T>>, &ew::binary_bw<T, ew::add_f<T>>))
            {
                s.op = meta::EW::Add;
                return 1;
            }
            if (same(&ew::binary_fw<T, ew::sub_f<T>>, &ew::binary_bw<T, ew::sub_f<T>>))
            {
                s.op = meta::EW::Sub;
                return 1;
            }
            if (same(&ew::binary_fw<T, ew::mul_f<T>>, &ew::binary_bw<T, ew::mul_f<T>>))
            {
                s.op = meta::EW::Mul;
                return 1;
            }
            if (same(&ew::binary_fw<T, ew::div_f<T>>, &ew::binary_bw<T, ew::div_f<T>>))
            {
                s.op = meta::EW::Div;
                return 1;
            }
            return 0;
        }

        size_t fuse_pass()
        {
            if constexpr (!std::is_same_v<T, float>) return 0;
            if (!g_->fusion) return 0;
            if (forward_replay_) return 0; // replaying a recorded plan
            // On the CUDA device only the meta-ops with a device kernel may be
            // fused: a host-fallback stage inside a device kernel would change the
            // numerics (host libm vs device intrinsics) and lose the parity that
            // makes the rewrite safe.
            const bool dev_cuda = device_ == Device::CUDA && cuda_be::backend().ok();
            const int n = (int)order.size();
            if (n < 2) return 0;

            std::unordered_map<std::string, int> uses; // consumers per tensor name
            uses.reserve((size_t)n * 2);
            for (int i = 0; i < n; ++i)
                for (const auto &nm : ops.at(order[(size_t)i]).in_names) uses[nm]++;
            auto uses_of = [&](const std::string &s) {
                auto it = uses.find(s);
                return it == uses.end() ? 0 : it->second;
            };
            // May this intermediate be folded away?
            auto foldable = [&](const std::string &nm) {
                return uses_of(nm) == 1 && !param_names_.count(nm) &&
                       !g_->observed_names.count(nm);
            };

            struct stage_info
            {
                int idx;
                meta::stage s;
                bool bf;
                std::string out;
            };
            struct run
            {
                std::vector<stage_info> st;
                std::string chain_in, zin;
            };

            // Extend a run of elementwise meta-ops.  `expect_in` is the tensor the
            // first stage must consume (empty: take the first op's own operand).
            auto extend = [&](run &r, int idx, const std::string &expect_in, int room) {
                std::string cur = expect_in;
                while (idx < n && (int)r.st.size() < room)
                {
                    const op<T> &o = ops.at(order[(size_t)idx]);
                    meta::stage s;
                    bool bf = false;
                    if (meta_of(o, s, bf) == 0) break;
                    if (dev_cuda && !meta::cuda_stage(s.op)) break;
                    if (o.out_names.size() != 1) break;
                    const bool bin = meta::is_binary(s.op);
                    if (o.in_names.size() != (bin ? (size_t)2 : (size_t)1)) break;
                    if (cur.empty())
                    {
                        cur = o.in_names[0];
                        r.chain_in = cur;
                    }
                    else if (o.in_names[0] != cur) break;
                    if (bin)
                    {
                        const std::string &z = o.in_names[1];
                        if (z == cur) break; // self-referential
                        if (r.zin.empty()) r.zin = z;
                        else if (r.zin != z) break; // two different second operands
                    }
                    r.st.push_back({idx, s, bf, o.out_names[0]});
                    cur = o.out_names[0];
                    ++idx;
                    if (!foldable(cur)) break; // chain end, or a second consumer: stop
                }
            };

            struct group
            {
                int first = 0, last = 0; // inclusive range of `order` replaced
                op<T> fused;
            };
            std::vector<group> groups;

            for (int i = 0; i < n;)
            {
                const op<T> &o0 = ops.at(order[(size_t)i]);

                // ---- family 3: GEMM producer + epilogue stages ----------------
                int producer = -1, bias_slot = -1;
                std::vector<std::string> pins;
                if (o0.fw == &mm::linear_fw<T> && o0.bw == &mm::linear_bw<T> &&
                    o0.in_names.size() >= 2 && o0.in_names.size() <= 3 &&
                    o0.out_names.size() == 1)
                {
                    producer = 0;
                    pins = o0.in_names;
                    if (pins.size() == 3) bias_slot = 2;
                }
                else if (o0.fw == &mm::matmul_fw<T> && o0.bw == &mm::matmul_bw<T> &&
                         o0.in_names.size() == 2 && o0.out_names.size() == 1)
                {
                    producer = 1;
                    pins = o0.in_names;
                }
                if (producer >= 0 && foldable(o0.out_names[0]))
                {
                    run r;
                    extend(r, i + 1, o0.out_names[0], 2);
                    const bool rin = dtype_rank(o0.compute_dtype) <= dtype_rank(dtype_t::BFloat16);
                    bool ok = !r.st.empty();
                    // A binary epilogue stage reads its second operand from the
                    // fused op's inputs, which prepare_inputs rounds according to
                    // `rin`; the unfused op rounded it according to its own tag.
                    for (const auto &si : r.st)
                        if (meta::is_binary(si.s.op) && si.bf != rin) ok = false;
                    std::vector<std::string> ins = pins;
                    int z_slot = -1;
                    if (ok && !r.zin.empty())
                    {
                        for (const auto &p : pins)
                            if (p == r.zin) ok = false;
                        if (r.zin == o0.out_names[0]) ok = false;
                        if (ok)
                        {
                            z_slot = (int)ins.size();
                            ins.push_back(r.zin);
                        }
                    }
                    if (ok)
                    {
                        std::vector<meta::stage> stages;
                        for (size_t k = 0; k < r.st.size(); ++k)
                        {
                            meta::stage s = r.st[k].s;
                            s.round = r.st[k].bf; // the stage does its own input+output rounding
                            stages.push_back(s);
                        }
                        std::vector<std::string> outs;
                        outs.push_back(r.st.back().out);     // y
                        outs.push_back(o0.out_names[0]);     // mid0 (the GEMM output)
                        for (size_t k = 0; k + 1 < r.st.size(); ++k)
                            outs.push_back(r.st[k].out);     // epilogue intermediates
                        op<T> f = meta::make_gemm_epi<T>(order[(size_t)i], ins, outs, stages,
                                                         producer, bias_slot, z_slot, rin, rin,
                                                         false);
                        groups.push_back({i, r.st.back().idx, std::move(f)});
                        i = r.st.back().idx + 1;
                        continue;
                    }
                }

                // ---- families 1/2: elementwise run (+ optional sum_all) -------
                {
                    run r;
                    extend(r, i, std::string(), meta::kMaxStages);
                    if (r.st.empty())
                    {
                        ++i;
                        continue;
                    }
                    const int rlast = r.st.back().idx;
                    const std::string ry = r.st.back().out;
                    // Is the run followed by a sum_all?
                    bool with_reduce = false;
                    if (rlast + 1 < n && foldable(ry))
                    {
                        const op<T> &ro = ops.at(order[(size_t)rlast + 1]);
                        if (ro.fw == &rd::sum_all_fw<T> && ro.bw == &rd::sum_all_bw<T> &&
                            ro.in_names.size() == 1 && ro.in_names[0] == ry &&
                            ro.out_names.size() == 1)
                            with_reduce = true;
                    }
                    if (!with_reduce && r.st.size() < 2)
                    {
                        ++i; // a single elementwise op has nothing to fuse with
                        continue;
                    }
                    const bool rin = r.st.front().bf;
                    bool ok = true;
                    for (const auto &si : r.st)
                        if (meta::is_binary(si.s.op) && si.bf != rin) ok = false;
                    if (!r.zin.empty())
                        for (const auto &si : r.st)
                            if (si.out == r.zin) ok = false;
                    if (!ok)
                    {
                        ++i;
                        continue;
                    }
                    std::vector<meta::stage> stages;
                    for (size_t k = 0; k < r.st.size(); ++k)
                    {
                        meta::stage s = r.st[k].s;
                        s.round = r.st[k].bf;
                        stages.push_back(s);
                    }
                    std::vector<std::string> ins{r.chain_in};
                    if (!r.zin.empty()) ins.push_back(r.zin);
                    std::vector<std::string> outs;
                    op<T> f;
                    int last = rlast;
                    if (with_reduce)
                    {
                        const op<T> &ro = ops.at(order[(size_t)rlast + 1]);
                        outs.push_back(ro.out_names[0]); // the reduced scalar
                        for (const auto &si : r.st) outs.push_back(si.out);
                        f = meta::make_ew_reduce<T>(order[(size_t)i], ins, outs, stages, 0, rin,
                                                    false);
                        last = rlast + 1;
                    }
                    else
                    {
                        outs.push_back(r.st.back().out);
                        for (size_t k = 0; k + 1 < r.st.size(); ++k)
                            outs.push_back(r.st[k].out);
                        f = meta::make_ew_chain<T>(order[(size_t)i], ins, outs, stages, rin,
                                                   false);
                    }
                    groups.push_back({i, last, std::move(f)});
                    i = last + 1;
                    continue;
                }
            }
            if (groups.empty()) return 0;

            size_t done = 0;
            for (size_t k = groups.size(); k-- > 0;) // back to front: indices stay valid
            {
                group &gp = groups[k];
                op<T> f = std::move(gp.fused);
                f.kind_id = op_kind_of(f.kind);
                if (f.adopt && f.cache.has_value())
                {
                    std::any &slot = g_->state_pool[f.name];
                    if (!slot.has_value())
                        slot = f.cache;
                    else
                        f.adopt(slot, std::any(std::move(f.cache)));
                    f.cache = slot;
                }
                resolve_op(f);
                ops[order[(size_t)gp.first]] = std::move(f); // same key: node reused
                for (int j = gp.first + 1; j <= gp.last; ++j) ops.erase(order[(size_t)j]);
                order.erase(order.begin() + gp.first + 1, order.begin() + gp.last + 1);
                ++done;
            }
            return done;
        }



        // ---------------- dependency discovery ----------------------------
        struct plan
        {
            std::vector<std::vector<int>> dependents; // j runs after i
            std::vector<int> rem;                     // pending producers
            std::vector<std::vector<int>> producers;  // op -> producing ops (reverse)
        };

        plan build_plan() const
        {
            const int n = (int)order.size();
            std::unordered_map<std::string, int> producer; // tensor -> op idx
            for (int i = 0; i < n; ++i)
                for (auto &outn : ops.at(order[i]).out_names)
                {
                    auto [it, ok] = producer.emplace(outn, i);
                    if (!ok && it->second != i)
                        tape_fail("tensor '" + outn + "' has multiple producers");
                }

            plan p;
            p.dependents.resize(n);
            p.producers.resize(n);
            p.rem.assign(n, 0);
            for (int i = 0; i < n; ++i)
            {
                std::vector<int> deps;
                for (auto &inn : ops.at(order[i]).in_names)
                {
                    auto it = producer.find(inn);
                    if (it != producer.end() && it->second != i) deps.push_back(it->second);
                }
                std::sort(deps.begin(), deps.end());
                deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
                p.rem[i] = (int)deps.size();
                for (int d : deps)
                {
                    p.dependents[d].push_back(i);
                    p.producers[i].push_back(d);
                }
            }
            return p;
        }

        // ---------------- forward -----------------------------------------
        void forward()
        {
            if (g_->fusion) fuse_pass();
            if (policy_ == Policy::Eager)
            {
                // Straight-line replay: exactly a hand-written op sequence.
                const int n = (int)order.size();
                for (int i = 0; i < n; ++i) execute_fw(i);
                return;
            }
            auto p = build_plan();
            const int n = (int)order.size();
            pool_.run(n, p.rem, p.dependents, [this](int i) { execute_fw(i); });
        }

        // ---------------- backward ----------------------------------------
        // Creates/zeros a gradient buffer for every tensor that participates,
        // seeds `seed`, then runs the reverse DAG (consumers before producers).
        void backward(std::string_view seed = {})
        {
            const int n = (int)order.size();
            if (n == 0) return;
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ == Device::CUDA && cuda_ready() && policy_ == Policy::Eager &&
                    cuda_all_ops_supported())
                {
                    auto &cb = cuda_be::backend();
                    const bool use_graph = cb.graphs_enabled();
                    std::string gsig;
                    if (use_graph)
                    {
                        const auto bt0 = std::chrono::steady_clock::now();
                        gsig = cuda_backward_signature();
                        const auto bt1 = std::chrono::steady_clock::now();
                        for (auto &name : order)
                        {
                            auto it = ops.find(name);
                            if (it == ops.end()) continue;
                            const std::string &k = it->second.kind;
                            const uint16_t kid = op_kind_id(it->second);
                            if (kid == (uint16_t)OK::embedding || kid == (uint16_t)OK::gather ||
                                kid == (uint16_t)OK::take_col || kid == (uint16_t)OK::scatter ||
                                kid == (uint16_t)OK::router_balance)
                                cb.preupload_dynamic(*this, it->second);
                        }
                        const auto bt2 = std::chrono::steady_clock::now();
                        if (cb.graph_can_replay(gsig))
                        {
                            // Fully static compiled path: no host graph/plan
                            // preparation, just replay the pre-allocated graph.
                            const auto bt3 = std::chrono::steady_clock::now();
                            cb.graph_launch(gsig);
                            const auto bt4 = std::chrono::steady_clock::now();
                            static const bool bprof = std::getenv("MM_PROFILE_BWD") != nullptr;
                            if (bprof)
                                std::fprintf(stderr,
                                             "[bwd] sig %.2f ms, preupload %.2f ms, launch %.2f ms\n",
                                             std::chrono::duration<double>(bt1 - bt0).count() * 1e3,
                                             std::chrono::duration<double>(bt2 - bt1).count() * 1e3,
                                             std::chrono::duration<double>(bt4 - bt3).count() * 1e3);
                            return;
                        }
                    }
                    const bool capture = use_graph && cb.graph_was_seen(gsig);
                    if (capture && cb.graph_begin_capture())
                    {
                        bool cap_ok = false;
                        try
                        {
                            prepare_backward(seed, /*run_device_begin=*/true,
                                             /*zero_host_grads=*/false);
                            for (int i = n - 1; i >= 0; --i)
                            {
                                auto &o = ops.at(order[(size_t)i]);
                                if (!o.bw) continue;
                                cb.backward(*this, o, &bcfg_);
                            }
                            cap_ok = cb.graph_end_capture(gsig);
                        }
                        catch (...)
                        {
                            cb.graph_abort_capture();
                            cap_ok = false;
                        }
                        if (cap_ok)
                        {
                            cb.graph_launch(gsig);
                            return;
                        }
                        // Stream capture did not succeed (e.g. a new slot had to
                        // be allocated mid-capture): replay the step eagerly.  A
                        // second failure for the same topology disables capture.
                        cb.graph_note_capture_error(gsig);
                        prepare_backward(seed, true, false);
                        for (int i = n - 1; i >= 0; --i)
                        {
                            auto &o = ops.at(order[(size_t)i]);
                            if (!o.bw) continue;
                            cb.backward(*this, o, &bcfg_);
                        }
                        return;
                    }
                    prepare_backward(seed, /*run_device_begin=*/true,
                                     /*zero_host_grads=*/false);
                    for (int i = n - 1; i >= 0; --i)
                    {
                        auto &o = ops.at(order[(size_t)i]);
                        if (!o.bw) continue;
                        cb.backward(*this, o, &bcfg_);
                    }
                    if (use_graph) cb.graph_mark_seen(gsig);
                    return;
                }
            }
            prepare_backward(seed);
            if (policy_ == Policy::Eager)
            {
                // Reverse insertion order == reverse topological order for a
                // sequentially constructed graph: a plain reverse loop, exactly
                // like hand-written backprop (no scheduler, no locks).
                for (int i = n - 1; i >= 0; --i)
                {
                    auto &o = ops.at(order[(size_t)i]);
                    backward_one(o, &bcfg_);
                }
                return;
            }

            // Reverse plan: an op waits for all of its consumers.
            auto p = build_plan();
            std::vector<int> back_rem(n, 0);
            std::vector<std::vector<int>> back_deps(n); // run producers of i after i
            for (int i = 0; i < n; ++i)
            {
                back_rem[i] = (int)p.dependents[i].size();
                back_deps[i] = p.producers[i];
            }

            // Per-gradient-buffer mutexes (address-sorted lock-all below).
            std::unordered_map<std::string, std::unique_ptr<std::mutex>> mutexes;
            for (auto &kv : grads) mutexes.emplace(kv.first, std::make_unique<std::mutex>());

            pool_.run(n, back_rem, back_deps, [this, &mutexes](int i) {
                auto &o = ops.at(order[i]);
                if (o.bw == nullptr) return;

                // Lock every input-gradient buffer this op accumulates into.
                std::vector<std::mutex *> locks;
                locks.reserve(o.in_names.size());
                for (auto &s : o.in_names) locks.push_back(mutexes.at(s).get());
                std::sort(locks.begin(), locks.end());
                locks.erase(std::unique(locks.begin(), locks.end()), locks.end());
                for (auto *m : locks) m->lock();

                auto ctx = o.make_ctx(&bcfg_, bf16_autocast());
                try
                {
                    if constexpr (std::is_same_v<T, float>)
                    {
                        if (cuda_ready() && cuda_be::backend().supports(o))
                        {
                            cuda_be::backend().backward(*this, o, &bcfg_);
                            for (auto it = locks.rbegin(); it != locks.rend(); ++it) (*it)->unlock();
                            return;
                        }
                        if (cuda_ready())
                            cuda_be::backend().materialize_grads(*this, o);
                    }
                    if (policy_ == Policy::Hybrid && worker_flag())
                    {
                        std::lock_guard<std::mutex> hl(hybrid_mu_);
                        const bool prev = worker_flag();
                        worker_flag() = false;
                        o.bw(ctx);
                        worker_flag() = prev;
                        mark_cpu_grads(o);
                    }
                    else
                    {
                        o.bw(ctx);
                        mark_cpu_grads(o);
                    }
                }
                catch (...)
                {
                    for (auto it = locks.rbegin(); it != locks.rend(); ++it) (*it)->unlock();
                    throw;
                }
                for (auto it = locks.rbegin(); it != locks.rend(); ++it) (*it)->unlock();
            });
        }

        tensor_t &grad(std::string_view name)
        {
            g_->observed_names.emplace(name);
            auto &g = make_grad(name);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    cuda_be::backend().download(
                        cuda_be::Backend::key(this, "g/", std::string(name)), g);
            return g;
        }

        // Ensure a gradient entry (shape metadata) exists without allocating
        // or syncing a host buffer — used by the device-direct DDP path.
        tensor_t &grad_meta(std::string_view name)
        {
            return make_grad(name, /*meta_only=*/true);
        }

        // Convenience overload: choose micro-batch accumulation explicitly.
        void backward(std::string_view seed, bool accumulate)
        {
            bcfg_.accumulate = accumulate;
            backward(seed);
        }

        // ---------------- housekeeping ------------------------------------
        void zero_grads()
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                {
                    cuda_be::backend().zero_grads(*this);
                    return;
                }
            for (auto &kv : grads) zero_(kv.second);
        }
        void clear_grads() { grads.clear(); }
        // Drop the recorded graph but keep parameters and the reusable gradient
        // buffers. The name counter is reset so an identical rebuild produces
        // the same tensor names => the same gradient storage is reused.
        // Bounded-memory streaming: drop every non-parameter tensor and
        // gradient buffer except the few persistent state slots in `keep`
        // (FCDA S_t slots, HippoReplay table buffers).  Each chunk's activations and
        // intermediate CE gradients are released after its backward, so memory
        // is O(block) instead of growing with the streamed sequence.
        void retain_tensors(const std::unordered_set<std::string> &keep)
        {
            forward_replay_ = false;
            forward_cursor_ = 0;
            ops.clear();
            order.clear();
            name_counter_ = 0;
            for (auto it = tensors.begin(); it != tensors.end();)
            {
                if (!is_param(it->first) && keep.count(it->first) == 0)
                    it = tensors.erase(it);
                else
                    ++it;
            }
            for (auto it = grads.begin(); it != grads.end();)
            {
                if (!is_param(it->first) && keep.count(it->first) == 0)
                    it = grads.erase(it);
                else
                    ++it;
            }
        }

        void clear_ops(bool keep_activations = false)
        {
            if (keep_activations && policy_ == Policy::Eager && device_ == Device::CUDA)
            {
                // Keep the previous op table as a static forward plan; run()
                // replays matching ops in place and patches dynamic caches.
                name_counter_ = 0;
                forward_replay_ = true;
                forward_cursor_ = 0;
                return;
            }
            forward_replay_ = false;
            forward_cursor_ = 0;
            ops.clear();
            order.clear();
            name_counter_ = 0;
            if (!keep_activations)
            {
                // Drop activations/stale inputs; keep parameters.
                for (auto it = tensors.begin(); it != tensors.end();)
                    it = is_param(it->first) ? std::next(it) : tensors.erase(it);
            }
        }
        // Finish a forward build: drop any tail of the previous plan that the
        // rebuilt graph no longer visited.
        void finish_forward_plan()
        {
            if (!forward_replay_) return;
            if (forward_cursor_ < order.size())
            {
                for (size_t k = forward_cursor_; k < order.size(); ++k)
                    ops.erase(order[k]);
                order.resize(forward_cursor_);
            }
            forward_replay_ = false;
        }
        // ---- forward-plan position (see clear_ops / run) -------------------
        // A forward that replays the previous plan (clear_ops(keep_activations)
        // on the Eager CUDA path) walks `forward_cursor_` instead of appending
        // to `order`, so `order.size()` stalls while the forward runs.  This is
        // the one position both cases report, so a caller that wants to know
        // which operators a sub-range of the forward executed (per-layer
        // attribution) reads it before and after that range and walks
        // `order[before .. after)` -- identical for a rebuild and a replay.
        size_t plan_position() const { return forward_replay_ ? forward_cursor_ : order.size(); }
        // The operator key of plan entry `i` (empty when out of range).
        const std::string &plan_entry(size_t i) const
        {
            static const std::string none;
            return i < order.size() ? order[i] : none;
        }
        // Drop everything, including tensors.
        void clear()
        {
            if (device_ == Device::CUDA) cleanup_cuda();
            forward_replay_ = false;
            forward_cursor_ = 0;
            ops.clear();
            order.clear();
            tensors.clear();
            grads.clear();
            name_counter_ = 0;
            param_names_.clear();
            bf16_slot_of_.clear();
            bf16_slots_.clear();
            g_->state_pool.clear();   // persistent op states die with the graph
        }

        // ==================================================================
        // Optimizer — owns FP32 master weights, FP32 gradients, optimizer
        // state and the backward/loss policy.
        //
        //   Tape::Optimizer opt(tape);                  // BF16 compute default
        //   opt.add("W", W_fp32);
        //   opt.zero_grad();
        //   opt.backward(loss, {.ce_scale=1.f, .accum_scale=1.f/ga,
        //                       .accumulate = mb>0});
        //   opt.step(lr);
        //
        // Hyperparameters and hooks live in the public `cfg` hash table, so a
        // user optimizer can be plugged in either as a registered StepFn
        // (`register_algo`) or through `cfg["step"]`.
        // ==================================================================
        class Optimizer
        {
            static_assert(std::is_same_v<T, float>,
                          "Tape::Optimizer keeps FP32 masters and gradients; use Tape<float>");

        public:
            struct Param
            {
                tensor_t master;                                 // FP32 master weights
                tensor_t m, v;                                   // Adam moments
                std::unordered_map<std::string, tensor_t> state; // custom optimizer state
                bool trainable = true;
            };
            using StepFn = std::function<void(Optimizer &, float)>;

            explicit Optimizer(Tape &t, bool bf16_compute = true) : tape_(t)
            {
                if (bf16_compute)
                    tape_.set_precision(Tape::Precision::BFloat16);
                cfg["algo"] = std::string("adamw");
                cfg["beta1"] = 0.9f;
                cfg["beta2"] = 0.999f;
                cfg["eps"] = 1e-8f;
                cfg["wd"] = 0.0f;
                cfg["clip"] = 0.0f;
            }

            Tape &tape() { return tape_; }

            Param &add(const std::string &name, tensor_t master)
            {
                Param p;
                p.master = std::move(master);
                auto [it, ok] = params_.emplace(name, std::move(p));
                if (!ok) tape_fail("Optimizer: duplicate parameter '" + name + "'");
                // The tape-side parameter is a zero-copy FP32 view of the master.
                tape_.set(name, it->second.master.shallow_copy());
                tape_.mark_param(name);
                tape_.bump_weight_version();
                return it->second;
            }
            bool has(const std::string &n) const { return params_.count(n) != 0; }
            Param *find(const std::string &n)
            {
                auto it = params_.find(n);
                return it == params_.end() ? nullptr : &it->second;
            }
            tensor_t &master(const std::string &n)
            {
                auto *p = find(n);
                if (!p) tape_fail("Optimizer: unknown parameter '" + n + "'");
                return p->master;
            }
            std::unordered_map<std::string, Param> &params() { return params_; }

            void zero_grad() { tape_.zero_grads(); }

            // Pre-allocate persistent device storage for FP32 weights, their
            // gradients and Adam moments once; every training step reuses these
            // buffers instead of re-allocating/freeing device memory.
            //
            // A frozen parameter (`trainable == false`, e.g. the frozen base of a
            // HippoReplay-only post-training) keeps its weight slot -- the forward
            // pass still reads it -- but gets no moment slots: step_adamw /
            // step_muon / step_sgd all skip it, so a reserved m/v would be a
            // permanent allocation nothing ever touches.
            //
            // When the tape has also been told the parameter needs no gradient
            // (`Tape::set_no_grad`), the gradient slot goes too: the backward
            // kernels are handed a null `gin` entry and never write a dW, so the
            // `g/` slot would be just as dead as the moments.  Without that flag
            // the gradient slot stays reserved, because a backward that still
            // computes an (ignored) dW does need it.
            void reserve_cuda_memory()
            {
                if constexpr (std::is_same_v<T, float>)
                {
                    if (!tape_.cuda_ready()) return;
                    auto &cb = cuda_be::backend();
                    for (auto &[name, p] : params_)
                    {
                        const size_t n = p.master.size();
                        if (!n) continue;
                        const size_t bytes = n * sizeof(T);
                        const bool muon_param = uses_muon(name, p.master.shape());
                        cb.upload_persistent(cuda_be::Backend::key(&tape_, "t/", name), p.master);
                        if (!p.trainable && tape_.is_no_grad(name)) continue; // weights only
                        cb.reserve_persistent(cuda_be::Backend::key(&tape_, "g/", name), bytes);
                        if (!p.trainable) continue;
                        cb.reserve_persistent(cuda_be::Backend::key(&tape_, "m/", name), bytes);
                        if (!muon_param)
                            cb.reserve_persistent(cuda_be::Backend::key(&tape_, "v/", name), bytes);
                    }
                }
            }

            // ce/aux/accum scales are read by the loss operators at backward
            // time; accumulate keeps the running gradient sum.
            void backward(std::string_view loss, BackwardConfig bc = {})
            {
                tape_.set_backward_config(bc);
                tape_.backward(loss);
            }

            // Refresh tape-side parameter views and invalidate BF16 caches.
            void sync()
            {
                if constexpr (std::is_same_v<T, float>)
                {
                    if (tape_.cuda_ready())
                    {
                        auto &cb = cuda_be::backend();
                        cb.sync();
                        for (auto &[n, p] : params_)
                        {
                            cb.download(cuda_be::Backend::key(&tape_, "t/", n), p.master);
                            if (p.m.size()) cb.download(cuda_be::Backend::key(&tape_, "m/", n), p.m);
                            if (p.v.size()) cb.download(cuda_be::Backend::key(&tape_, "v/", n), p.v);
                        }
                    }
                }
                for (auto &[n, p] : params_)
                    tape_.set(n, p.master.shallow_copy());
                tape_.bump_weight_version();
            }

            template <typename V>
            void set(std::string key, V v) { cfg[std::move(key)] = std::move(v); }
            template <typename V>
            V get(const std::string &key, V def = {}) const
            {
                auto it = cfg.find(key);
                if (it == cfg.end()) return def;
                if (auto p = std::any_cast<V>(&it->second)) return *p;
                return def;
            }
            void register_algo(std::string name, StepFn fn) { algos_[std::move(name)] = std::move(fn); }

            void step(float lr)
            {
                if (auto p = std::any_cast<StepFn>(&cfg["step"])) // user hook wins
                {
                    (*p)(*this, lr);
                }
                else
                {
                    const std::string algo = get<std::string>("algo", std::string("adamw"));
                    if (auto it = algos_.find(algo); it != algos_.end())
                        it->second(*this, lr);
                    else if (algo == "adamw")
                        step_adamw(lr);
                    else if (algo == "muon")
                        step_muon(lr);
                    else if (algo == "sgd")
                        step_sgd(lr);
                    else
                        tape_fail("Optimizer: unknown algorithm '" + algo + "'");
                }
                ++t_;
                tape_.bump_weight_version();
            }

            uint64_t steps() const { return t_; }
            void set_steps(uint64_t s) { t_ = s; }
            // Streaming cache diagnostics: how many times the drift detector
            // refreshed (reset) the recursive Muon momentum cache.
            uint64_t cache_resets() const { return cache_resets_; }
            double drift_ratio() const { return drift_ratio_; }

            // Muon applies to matrix-shaped parameters (>=2D by default; the
            // optional "hidden" scope mirrors Moonlight's exclusion of
            // embedding/lm_head, "all" also folds 1D vectors into 1xN matrices).
            bool uses_muon(const std::string &name, const std::vector<size_t> &shape) const
            {
                if (get<std::string>("algo", std::string("adamw")) != "muon") return false;
                const std::string scope = get<std::string>("muon_scope", std::string("all2d"));
                if (scope == "all") return !shape.empty();
                if (scope == "hidden")
                {
                    if (shape.size() < 2) return false;
                    if (name == "embedding.weight" || name == "lm_head.weight") return false;
                    return true;
                }
                return shape.size() >= 2;
            }

            size_t num_params() const
            {
                size_t n = 0;
                for (auto &[name, p] : params_) n += p.master.size();
                return n;
            }

            // Global gradient-norm clipping coefficient (config key "clip").
            float clip_scale() const
            {
                const float clip = get<float>("clip", 0.f);
                if (clip <= 0.f) return 1.f;
                double ss = 0.0;
                for (auto &[n, p] : params_)
                {
                    if (!p.trainable) continue;
                    auto git = tape_.grads.find(n);
                    if (git == tape_.grads.end()) continue;
                    const T *g = git->second.raw_data();
                    for (size_t i = 0; i < git->second.size(); ++i)
                        ss += (double)num(g[i]) * num(g[i]);
                }
                const double norm = std::sqrt(ss);
                return (norm > (double)clip) ? (float)((double)clip / norm) : 1.f;
            }

            std::unordered_map<std::string, std::any> cfg;

        private:
            // Adam moments are allocated on first use so a run that never steps
            // (eval / inference) never pays for them.
            void ensure_moments(Param &p)
            {
                if (p.m.size() != 0) return;
                p.m = tensor_t(p.master.shape());
                p.v = tensor_t(p.master.shape());
                zero_(p.m);
                zero_(p.v);
            }

            // One host AdamW update on one parameter.  The `nn > 16384` clause
            // keeps the many tiny tensors (biases, norm gains) serial: a
            // parallel region per 256-element vector costs more than the loop.
            void adamw_tensor(Param &p, const tensor_t &g, float lr, float b1, float b2,
                              float eps, float wd, float bc1, float bc2, float gscale)
            {
                T *w = p.master.raw_data();
                T *m = p.m.raw_data();
                T *v = p.v.raw_data();
                const T *gp = g.raw_data();
                const size_t nn = g.size();
#pragma omp parallel for if (omp_ok() && nn > 16384) schedule(static)
                for (long long i = 0; i < (long long)nn; ++i)
                {
                    const float gi = num(gp[i]) * gscale;
                    m[i] = from_num<T>(b1 * num(m[i]) + (1.f - b1) * gi);
                    v[i] = from_num<T>(b2 * num(v[i]) + (1.f - b2) * gi * gi);
                    const float mh = num(m[i]) / bc1;
                    const float vh = num(v[i]) / bc2;
                    w[i] = from_num<T>(num(w[i]) -
                                       lr * (mh / (sqrtf(vh) + eps) + wd * num(w[i])));
                }
            }

            void step_adamw(float lr)
            {
                const float b1 = get<float>("beta1", 0.9f);
                const float b2 = get<float>("beta2", 0.999f);
                const float eps = get<float>("eps", 1e-8f);
                const float wd = get<float>("wd", 0.f);
                float gscale = 1.f;
                if (get<float>("clip", 0.f) > 0.f)
                {
                    if constexpr (std::is_same_v<T, float>)
                    {
                        if (tape_.cuda_ready())
                            for (auto &[name, p] : params_)
                                if (p.trainable)
                                    cuda_be::backend().download_grad(tape_, name);
                    }
                    gscale = clip_scale();
                }
                const float bc1 = 1.f - std::pow(b1, (float)(t_ + 1));
                const float bc2 = 1.f - std::pow(b2, (float)(t_ + 1));
                if constexpr (std::is_same_v<T, float>)
                {
                    if (tape_.cuda_ready())
                    {
                        auto &cb = cuda_be::backend();
                        for (auto &[name, p] : params_)
                        {
                            if (!p.trainable) continue;
                            auto git = tape_.grads.find(name);
                            if (git == tape_.grads.end()) continue;
                            if (git->second.size() != p.master.size()) continue;
                            // CUDA AdamW keeps moments in persistent device slots;
                            // no host m/v tensors are allocated.
                            cb.adamw(tape_, name, p.master, git->second, p.m, p.v,
                                     lr, b1, b2, eps, wd, bc1, bc2, gscale);
                        }
                        // Device mirrors are authoritative during training; host
                        // masters are refreshed on demand (Tape::tensor / sync()).
                        return;
                    }
                }
                for (auto &[name, p] : params_)
                {
                    if (!p.trainable) continue;
                    auto git = tape_.grads.find(name);
                    if (git == tape_.grads.end()) continue;
                    if (git->second.size() != p.master.size()) continue;
                    ensure_moments(p);
                    adamw_tensor(p, git->second, lr, b1, b2, eps, wd, bc1, bc2, gscale);
                }
            }
            // Muon: MomentUm Orthogonalized by Newton-Schulz (Moonlight/Kimi
            // toy_train.py).  Matrix parameters use Nesterov momentum followed
            // by a quintic Newton-Schulz iteration; the update has unit spectral
            // norm and is scaled by `lr * lr_scale * sqrt(max(rows, cols))` so
            // the per-element RMS matches across shapes.  Non-matrix parameters
            // (and embedding/lm_head when muon_scope="hidden") use AdamW.
            void step_muon(float lr)
            {
                const float b1 = get<float>("beta1", 0.9f);
                const float b2 = get<float>("beta2", 0.999f);
                const float eps = get<float>("eps", 1e-8f);
                const float wd = get<float>("wd", 0.f);
                const float momentum = get<float>("momentum", 0.95f);
                const bool nesterov = get<bool>("nesterov", true);
                const int ns_steps = std::max(1, get<int>("ns_steps", 5));
                const float lr_scale = get<float>("lr_scale", 0.2f);
                // ---- streaming-cache refresh (math.tex §7) --------------------
                // Muon's momentum is the only gradient-history state and is
                // recursive (M_k = momentum * M_{k-1} + G_k), i.e. O(params)
                // regardless of how many tokens/chunks have been streamed.  A
                // drift detector compares the current gradient L2 norm with its
                // recursive EMA; when the ratio exceeds drift_tau the stale
                // momentum cache is flushed (M <- 0) so no per-chunk gradient
                // history ever has to be retained.
                const float drift_tau = get<float>("drift_tau", 0.f);
                if (drift_tau > 0.f)
                {
                    double ss = 0.0;
                    for (auto &[n, p] : params_)
                    {
                        if (!p.trainable) continue;
                        auto git = tape_.grads.find(n);
                        if (git == tape_.grads.end()) continue;
                        if (git->second.size() != p.master.size()) continue;
                        const T *gp = git->second.raw_data();
                        for (size_t i = 0; i < git->second.size(); ++i)
                        {
                            const double v = (double)num(gp[i]);
                            ss += v * v;
                        }
                    }
                    const double gn = std::sqrt(ss);
                    const float drift_decay = get<float>("drift_decay", 0.95f);
                    if (mom_ref_norm_ <= 0.0)
                    {
                        mom_ref_norm_ = gn > 0.0 ? gn : 1.0;
                        drift_ratio_ = 1.0;
                    }
                    else
                    {
                        drift_ratio_ = gn / std::max(mom_ref_norm_, 1e-12);
                        if (drift_ratio_ > (double)drift_tau)
                        {
                            for (auto &[n, p] : params_)
                            {
                                if (!p.trainable) continue;
                                if (p.m.size())
                                {
                                    std::fill(p.m.raw_data(),
                                              p.m.raw_data() + p.m.size(), from_num<T>(0.f));
                                }
                                if constexpr (std::is_same_v<T, float>)
                                    if (tape_.cuda_ready())
                                        cuda_be::backend().zero_momentum(
                                            cuda_be::Backend::key(&tape_, "m/", n));
                            }
                            mom_ref_norm_ = gn > 0.0 ? gn : 1.0;
                            ++cache_resets_;
                        }
                        else
                        {
                            mom_ref_norm_ =
                                (double)drift_decay * mom_ref_norm_ +
                                (1.0 - (double)drift_decay) * gn;
                        }
                    }
                }
                float gscale = 1.f;
                if (get<float>("clip", 0.f) > 0.f)
                {
                    if constexpr (std::is_same_v<T, float>)
                    {
                        if (tape_.cuda_ready())
                            for (auto &[name, p] : params_)
                                if (p.trainable) cuda_be::backend().download_grad(tape_, name);
                    }
                    gscale = clip_scale();
                }
                const float bc1 = 1.f - std::pow(b1, (float)(t_ + 1));
                const float bc2 = 1.f - std::pow(b2, (float)(t_ + 1));

                auto dims_of = [](const Param &p, int &rows, int &cols) {
                    const auto &sh = p.master.shape();
                    const size_t numel = p.master.size();
                    if (sh.empty() || numel == 0) return false;
                    rows = (int)sh[0];
                    if (rows <= 0) return false;
                    cols = (int)(numel / (size_t)rows);
                    return cols > 0;
                };

                if constexpr (std::is_same_v<T, float>)
                {
                    if (tape_.cuda_ready())
                    {
                        auto &cb = cuda_be::backend();
                        for (auto &[name, p] : params_)
                        {
                            if (!p.trainable) continue;
                            auto git = tape_.grads.find(name);
                            if (git == tape_.grads.end()) continue;
                            if (git->second.size() != p.master.size()) continue;
                            int rows = 0, cols = 0;
                            if (uses_muon(name, p.master.shape()) && dims_of(p, rows, cols))
                                cb.muon(tape_, name, p.master, git->second, p.m, rows, cols,
                                        lr, wd, momentum, nesterov ? 1 : 0, ns_steps, lr_scale);
                            else
                                cb.adamw(tape_, name, p.master, git->second, p.m, p.v,
                                         lr, b1, b2, eps, wd, bc1, bc2, gscale);
                        }
                        return;
                    }
                }

                for (auto &[name, p] : params_)
                {
                    if (!p.trainable) continue;
                    auto git = tape_.grads.find(name);
                    if (git == tape_.grads.end()) continue;
                    tensor_t &g = git->second;
                    if (g.size() != p.master.size()) continue;
                    int rows = 0, cols = 0;
                    const bool muon_param = uses_muon(name, p.master.shape()) &&
                                            dims_of(p, rows, cols);
                    if (!muon_param)
                    {
                        ensure_moments(p);
                        adamw_tensor(p, g, lr, b1, b2, eps, wd, bc1, bc2, gscale);
                        continue;
                    }

                    // ---- CPU Muon update ----
                    const size_t nn = g.size();
                    if (p.m.size() != nn)
                    {
                        p.m = tensor_t(p.master.shape());
                        zero_(p.m);
                    }
                    float *w = p.master.raw_data();
                    float *buf = p.m.raw_data();
                    const float *gp = g.raw_data();
                    const long long R = rows, C = cols;
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long i = 0; i < (long long)nn; ++i)
                        buf[i] = momentum * buf[i] + gp[i];

                    const bool tr = rows > cols;
                    const int M = tr ? cols : rows;
                    const int N = tr ? rows : cols;
                    const size_t mn = (size_t)M * (size_t)N;
                    const size_t mm = (size_t)M * (size_t)M;
                    std::vector<float> X(mn), Y(mn), A(mm), B(mm);
                    for (long long i = 0; i < (long long)nn; ++i)
                    {
                        const float u = nesterov ? gp[i] + momentum * buf[i] : buf[i];
                        long long pos = i;
                        if (tr)
                        {
                            const long long r = i / C, c = i - r * C;
                            pos = c * R + r;
                        }
                        X[(size_t)pos] = u;
                    }
                    double ss = 0.0;
                    for (size_t i = 0; i < mn; ++i) ss += (double)X[i] * (double)X[i];
                    const float inv = 1.f / (std::sqrt((float)ss) + 1e-7f);
                    for (size_t i = 0; i < mn; ++i) X[i] *= inv;

                    const float na = 3.4445f, nb = -4.7750f, nc = 2.0315f;
                    for (int it = 0; it < ns_steps; ++it)
                    {
                        // A = X @ X^T  [M, M]
#pragma omp parallel for if (omp_ok()) schedule(static)
                        for (int i = 0; i < M; ++i)
                        {
                            const float *xi = X.data() + (size_t)i * N;
                            for (int j = 0; j < M; ++j)
                            {
                                const float *xj = X.data() + (size_t)j * N;
                                double s = 0.0;
                                for (int t = 0; t < N; ++t) s += (double)xi[t] * xj[t];
                                A[(size_t)i * M + j] = (float)s;
                            }
                        }
                        // B = A @ A  [M, M]
#pragma omp parallel for if (omp_ok()) schedule(static)
                        for (int i = 0; i < M; ++i)
                        {
                            const float *ai = A.data() + (size_t)i * M;
                            for (int j = 0; j < M; ++j)
                            {
                                double s = 0.0;
                                for (int t = 0; t < M; ++t)
                                    s += (double)ai[t] * A[(size_t)t * M + j];
                                B[(size_t)i * M + j] =
                                    nb * A[(size_t)i * M + j] + nc * (float)s;
                            }
                        }
                        // Y = B @ X  [M, N]
#pragma omp parallel for if (omp_ok()) schedule(static)
                        for (int i = 0; i < M; ++i)
                        {
                            const float *bi = B.data() + (size_t)i * M;
                            for (int j = 0; j < N; ++j)
                            {
                                double s = 0.0;
                                for (int t = 0; t < M; ++t)
                                    s += (double)bi[t] * X[(size_t)t * N + j];
                                Y[(size_t)i * N + j] = (float)s;
                            }
                        }
                        for (size_t i = 0; i < mn; ++i) X[i] = na * X[i] + Y[i];
                    }
                    const float decay = 1.f - lr * wd;
                    const float adj_lr =
                        lr * lr_scale * std::sqrt((float)std::max(rows, cols));
                    for (long long i = 0; i < (long long)nn; ++i)
                    {
                        long long pos = i;
                        if (tr)
                        {
                            const long long r = i / C, c = i - r * C;
                            pos = c * R + r;
                        }
                        w[i] = w[i] * decay - adj_lr * X[(size_t)pos];
                    }
                }
            }

            void step_sgd(float lr)
            {
                const float gscale = clip_scale();
                for (auto &[name, p] : params_)
                {
                    if (!p.trainable) continue;
                    auto git = tape_.grads.find(name);
                    if (git == tape_.grads.end()) continue;
                    tensor_t &g = git->second;
                    if (g.size() != p.master.size()) continue;
                    T *w = p.master.raw_data();
                    const T *gp = g.raw_data();
                    for (size_t i = 0; i < p.master.size(); ++i)
                        w[i] = from_num<T>(num(w[i]) - lr * gscale * num(gp[i]));
                    if constexpr (std::is_same_v<T, float>)
                        if (tape_.cuda_ready())
                            cuda_be::backend().invalidate(
                                cuda_be::Backend::key(&tape_, "t/", name));
                }
            }

            Tape &tape_;
            std::unordered_map<std::string, Param> params_;
            std::unordered_map<std::string, StepFn> algos_;
            uint64_t t_ = 0;
            double mom_ref_norm_ = 0.0;
            double drift_ratio_ = 1.0;
            uint64_t cache_resets_ = 0;
        };

    private:
        template <typename U, typename... Ns>
        friend class static_graph;
        void init_threads() { set_cpu_threads(cpu_threads()); }

        bool cuda_all_ops_supported() const
        {
            if constexpr (!std::is_same_v<T, float>) return false;
            auto &b = cuda_be::backend();
            if (!b.ok()) return false;
            for (auto &name : order)
            {
                auto it = ops.find(name);
                if (it == ops.end()) continue;
                if (!b.supports(it->second)) return false;
            }
            return true;
        }

        static void sig_add_bytes(std::string &sig, const void *p, size_t n)
        {
            sig.append(reinterpret_cast<const char *>(p), n);
        }
        static void sig_add_u64(std::string &sig, uint64_t v) { sig_add_bytes(sig, &v, sizeof v); }
        static void sig_add_str(std::string &sig, const std::string &s)
        {
            sig_add_u64(sig, (uint64_t)s.size());
            sig.append(s);
        }

        std::string cuda_backward_signature() const
        {
            // Compact binary signature (no std::to_string allocation storm).
            std::string sig;
            sig.reserve(order.size() * 96 + 64);
            sig_add_u64(sig, (uint64_t)(uintptr_t)this);
            for (auto &name : order)
            {
                auto it = ops.find(name);
                if (it == ops.end()) continue;
                const auto &o = it->second;
                sig_add_str(sig, o.name);
                sig_add_str(sig, o.kind);
                for (auto &x : o.in_names) sig_add_str(sig, x);
                for (auto &x : o.out_names) sig_add_str(sig, x);
                for (auto *t : o.in)
                    if (t)
                    {
                        sig_add_u64(sig, (uint64_t)t->size());
                        const auto &sh = t->shape();
                        sig_add_u64(sig, (uint64_t)sh.size());
                        for (auto d : sh) sig_add_u64(sig, (uint64_t)d);
                    }
                for (auto *t : o.out)
                    if (t)
                    {
                        sig_add_u64(sig, (uint64_t)t->size());
                        const auto &sh = t->shape();
                        sig_add_u64(sig, (uint64_t)sh.size());
                        for (auto d : sh) sig_add_u64(sig, (uint64_t)d);
                    }
                const uint16_t okid = o.kind_id ? o.kind_id : op_kind_of(o.kind);
                if (okid == (uint16_t)OK::embedding || okid == (uint16_t)OK::gather ||
                    okid == (uint16_t)OK::take_col)
                {
                    if (auto *ids = std::any_cast<const std::vector<int64_t>>(&o.cache))
                        sig_add_u64(sig, (uint64_t)ids->size());
                }
                else if (okid == (uint16_t)OK::scatter)
                {
                    if (auto *cf = std::any_cast<const emb::scatter_cfg>(&o.cache))
                        sig_add_u64(sig, (uint64_t)cf->idx.size());
                }
                else if (okid == (uint16_t)OK::router_balance)
                {
                    if (auto *cf = std::any_cast<const rt::router_balance_cfg>(&o.cache))
                        sig_add_u64(sig, (uint64_t)cf->target.size());
                }
            }
            float f[3] = {bcfg_.ce_scale, bcfg_.aux_scale, bcfg_.accum_scale};
            sig_add_bytes(sig, f, sizeof f);
            uint8_t flags[2] = {(uint8_t)(bcfg_.accumulate ? 1 : 0),
                                (uint8_t)(bf16_autocast() ? 1 : 0)};
            sig_add_bytes(sig, flags, sizeof flags);
            return sig;
        }

        std::string prepare_backward(std::string_view seed, bool run_device_begin = true,
                                     bool zero_host_grads = true)
        {
            // Reuse gradient buffers across backward passes: same name/shape =>
            // same storage. Only shapes that changed are reallocated.
            // Frozen parameters (set_no_grad) get no buffer at all: their `gin`
            // slot resolves to nullptr below and the kernels skip the dW work.
            const bool meta_grads = !zero_host_grads && device_ == Device::CUDA;
            const bool have_nograd = !nograd_.empty();
            for (auto &name : order)
            {
                auto &o = ops.at(name);
                for (auto &s : o.in_names)
                    if (!have_nograd || !is_no_grad(s)) make_grad(s, meta_grads);
                for (auto &s : o.out_names)
                    if (!have_nograd || !is_no_grad(s)) make_grad(s, meta_grads);
            }
            // Micro-batch accumulation keeps parameter gradients across backward
            // calls; every non-parameter (intermediate) buffer is still zeroed so
            // a replayed backward does not double-count upstream activations.
            if (zero_host_grads)
            {
                if (!bcfg_.accumulate)
                {
                    for (auto &kv : grads) zero_(kv.second);
                }
                else
                {
                    for (auto &kv : grads)
                        if (!is_param(kv.first)) zero_(kv.second);
                }
            }
            // Resolve gin/gout pointers (after any reallocation above).  A frozen
            // parameter has no entry in `grads`, so its slot stays null: that is
            // the backends' "gradient not wanted" signal (see cuda.hpp bwd).
            for (auto &name : order)
            {
                auto &o = ops.at(name);
                o.gin.clear();
                o.gout.clear();
                for (auto &s : o.in_names)
                {
                    auto git = grads.find(s);
                    o.gin.push_back(git == grads.end() ? nullptr : &git->second);
                }
                for (auto &s : o.out_names)
                {
                    auto git = grads.find(s);
                    o.gout.push_back(git == grads.end() ? nullptr : &git->second);
                }
            }
            // Seed the upstream gradient. accum_scale is the single global loss
            // multiplier; CE/aux losses apply ce_scale/aux_scale lazily via bcfg.
            std::string seed_s = seed.empty() ? ops.at(order.back()).out_names.front() : std::string(seed);
            auto it = grads.find(seed_s);
            if (it == grads.end()) tape_fail("backward seed not found: " + seed_s);
            if (zero_host_grads)
            {
                const T s = from_num<T>(bcfg_.accum_scale);
                std::fill(it->second.raw_data(), it->second.raw_data() + it->second.size(), s);
            }
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA && run_device_begin)
                    cuda_be::backend().begin_backward(*this, seed_s, bcfg_);
            return seed_s;
        }

        tensor_t &make_grad(std::string_view name, bool meta_only = false)
        {
            std::string key(name);
            auto tit = tensors.find(key);
            if (tit == tensors.end()) tape_fail("gradient references unknown tensor: " + key);
            auto git = grads.find(key);
            if (git != grads.end())
            {
                if (git->second.shape() == tit->second.shape()) return git->second;
                if (meta_only) git->second = tensor_t::meta(tit->second.shape());
                else
                {
                    git->second = tensor_t(tit->second.shape());
                    zero_(git->second);
                }
                return git->second;
            }
            if (meta_only)
            {
                tensor_t g = tensor_t::meta(tit->second.shape());
                return grads.emplace(key, std::move(g)).first->second;
            }
            tensor_t g(tit->second.shape());
            zero_(g);
            return grads.emplace(key, std::move(g)).first->second;
        }

        // ---- BF16 compute helpers ----------------------------------------
        static T round_bf16(T v) { return T(float(TensorN::bfloat16(float(v)))); }
        static tensor_t make_rounded(const tensor_t &src)
        {
            tensor_t r(src.shape());
            const T *s = src.raw_data();
            T *d = r.raw_data();
            for (size_t i = 0; i < src.size(); ++i) d[i] = round_bf16(s[i]);
            return r;
        }
        static void round_inplace(tensor_t &t)
        {
            T *d = t.raw_data();
            if (!d) return;
            for (size_t i = 0; i < t.size(); ++i) d[i] = round_bf16(d[i]);
        }
        void prepare_inputs(op<T> &o)
        {
            o.in_eff.clear();
            o.scratch_in.clear();
            if (!bf16_autocast())
                return;
            if (dtype_rank(o.compute_dtype) > dtype_rank(dtype_t::BFloat16))
                return; // FP32-compute operator: use the tensors as-is
            if (!o.round_inputs)
                return; // fused op that reproduces its own rounding inside the kernel
            const size_t n = o.in.size();
            o.in_eff.resize(n);
            o.scratch_in.resize(n);
            for (size_t j = 0; j < n; ++j)
            {
                const std::string &nm = o.in_names[j];
                auto sit = bf16_slot_of_.find(nm);
                if (sit != bf16_slot_of_.end())
                {
                    // 版本化的 bf16 参数副本 (跨算子共享)。热路径只有两次原子读:
                    // 版本没变且形状对得上就直接用已发布的指针, 全程无锁。
                    typename Graph::Bf16Slot &slot = *bf16_slots_[sit->second];
                    const uint64_t want = weight_version_.load(std::memory_order_acquire);
                    const tensor_t *ent = slot.tensor.load(std::memory_order_acquire);
                    if (ent == nullptr ||
                        slot.version.load(std::memory_order_acquire) != want ||
                        ent->shape() != o.in[j]->shape() || ent->size() != o.in[j]->size())
                    {
                        // 冷路径: 每个参数每一步只有最先进入的线程干这份活,
                        // 其余线程在这个槽上自旋一小会儿。
                        while (slot.filling.test_and_set(std::memory_order_acquire))
                            tape_cpu_relax();
                        ent = slot.tensor.load(std::memory_order_acquire);
                        if (ent == nullptr ||
                            slot.version.load(std::memory_order_relaxed) != want ||
                            ent->shape() != o.in[j]->shape() || ent->size() != o.in[j]->size())
                        {
                            slot.owned.push_back(std::make_unique<tensor_t>(make_rounded(*o.in[j])));
                            ent = slot.owned.back().get();
                            slot.tensor.store(ent, std::memory_order_release);
                            slot.version.store(want, std::memory_order_release);
                        }
                        slot.filling.clear(std::memory_order_release);
                    }
                    o.in_eff[j] = const_cast<tensor_t *>(ent);
                }
                else
                {
                    o.scratch_in[j] = make_rounded(*o.in[j]);
                    o.in_eff[j] = &o.scratch_in[j];
                }
            }
        }

        // Element count of the op about to run: the gate for intra-op OpenMP
        // (see omp_work_scope in ops/ops.hpp).  The largest operand is a good
        // proxy for the work the kernels will do.
        static long long op_elems(const op<T> &o)
        {
            long long n = 0;
            for (const auto *p : o.in)
                if (p) n = std::max(n, (long long)p->size());
            for (const auto *p : o.out)
                if (p) n = std::max(n, (long long)p->size());
            return n;
        }

        void forward_cpu(op<T> &o)
        {
            const omp_work_scope omp_n(op_elems(o));
            prepare_inputs(o);
            auto ctx = o.make_ctx(&bcfg_, bf16_autocast());
            o.fw(ctx);
            // `round_outputs` is false only for fused ops whose last stage is an
            // FP32-compute element-wise op (see ops/fused.hpp): they reproduce the
            // intermediate rounding themselves.
            if (bf16_autocast() && o.round_outputs &&
                dtype_rank(o.compute_dtype) <= dtype_rank(dtype_t::BFloat16))
                for (auto *out : o.out) round_inplace(*out);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    for (auto &n : o.out_names)
                        cuda_be::backend().invalidate(cuda_be::Backend::key(this, "t/", n));
        }

        // A CPU kernel accumulated into host gradients; the device mirror (if
        // any) is now stale and must be re-uploaded when a GPU op needs it.
        void mark_cpu_grads(op<T> &o)
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    for (auto &n : o.in_names)
                        cuda_be::backend().invalidate(cuda_be::Backend::key(this, "g/", n));
        }

        void maybe_download(const std::string &name, tensor_t &t)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ != Device::CUDA) return;
                cuda_be::backend().download(cuda_be::Backend::key(this, "t/", name), t);
            }
        }

        void cleanup_cuda()
        {
            if constexpr (std::is_same_v<T, float>)
            {
                try
                {
                    auto &b = cuda_be::backend();
                    if (b.ok()) { b.sync(); b.release(this); }
                }
                catch (...)
                {
                }
            }
        }

        // ---- graph state: aliases into the shared block -------------------
        // (tensors/grads/ops/order are public API and declared above; the rest
        //  stay private.)  Reference members keep every use site (`t.grads`,
        // `pool_`, ...) valid while the storage is shared with the scopes.
        std::unordered_set<std::string> &param_names_;
        std::unordered_set<std::string> &nograd_;
        std::unordered_map<std::string, size_t> &bf16_slot_of_;
        std::vector<std::unique_ptr<typename Graph::Bf16Slot>> &bf16_slots_;
        std::atomic<uint64_t> &weight_version_;
        size_t &name_counter_;
        Precision &precision_;
        BackwardConfig &bcfg_;
        DataflowPool &pool_;
        std::mutex &hybrid_mu_;
        Device &device_;

        std::shared_ptr<Graph> g_;
        Policy policy_ = Policy::Eager;
        bool forward_replay_ = false;
        size_t forward_cursor_ = 0;
        std::string last_trim_sig_;
    };

    // ======================================================================
    // Compile-time graph:  static_graph<T, node<"out", tag, "in0", "in1">...>
    //
    //   using net = static_graph<float,
    //       node<"h",  tags::linear, "x", "W", "b">,
    //       node<"y",  tags::silu,   "h">>;
    //   net::forward(tape);   // unrolled; tag::fw<T> selected at compile time
    // ======================================================================
    namespace static_detail
    {
        // Compile-time node configuration: attributes and extra outputs are
        // carried as structural option types inside a configured tag, keeping
        // the existing node<Name, Tag, inputs...> syntax intact.
        template <cstr Key, auto Value>
        struct attr
        {
            inline static constexpr auto key = Key.sv();
            inline static constexpr auto value = Value;
        };
        template <cstr OutName>
        struct extra_out
        {
            inline static constexpr auto name = OutName.sv();
        };
        template <typename Base, typename... Opts>
        struct tag_cfg : Base
        {
            using base_tag = Base;
            using options = std::tuple<Opts...>;
        };
        template <typename T>
        struct is_tag_cfg : std::false_type
        {
        };
        template <typename B, typename... O>
        struct is_tag_cfg<tag_cfg<B, O...>> : std::true_type
        {
        };
        template <typename Tag, bool = is_tag_cfg<Tag>::value>
        struct tag_base
        {
            using type = Tag;
        };
        template <typename Tag>
        struct tag_base<Tag, true>
        {
            using type = typename Tag::base_tag;
        };
        template <typename Tag>
        using tag_base_t = typename tag_base<Tag>::type;

        template <typename T>
        struct is_extra_out : std::false_type
        {
        };
        template <cstr N>
        struct is_extra_out<extra_out<N>> : std::true_type
        {
            inline static constexpr std::string_view name = N.sv();
        };
        template <typename... O>
        constexpr std::size_t extra_out_count(const std::tuple<O...> *) noexcept
        {
            return (std::size_t(0) + ... + (is_extra_out<O>::value ? std::size_t(1) : std::size_t(0)));
        }
        template <typename Opt>
        constexpr std::string_view extra_name_of() noexcept
        {
            if constexpr (is_extra_out<Opt>::value)
                return is_extra_out<Opt>::name;
            else
                return {};
        }
        template <typename... O>
        constexpr auto extra_out_names(const std::tuple<O...> *) noexcept
        {
            constexpr std::size_t n = (std::size_t(0) + ... +
                                       (is_extra_out<O>::value ? std::size_t(1) : std::size_t(0)));
            std::array<std::string_view, n> a{};
            std::size_t i = 0;
            ((void)(is_extra_out<O>::value ? (a[i++] = extra_name_of<O>(), 0) : 0), ...);
            return a;
        }
        template <typename Tag>
        constexpr auto tag_extra_outputs() noexcept
        {
            if constexpr (is_tag_cfg<Tag>::value)
                return extra_out_names((const typename Tag::options *)nullptr);
            else
                return std::array<std::string_view, 0>{};
        }

        template <cstr Key, typename Opt>
        struct attr_match
        {
            static constexpr bool found = false;
        };
        template <cstr Key, cstr K, auto V>
        struct attr_match<Key, attr<K, V>>
        {
            static constexpr bool found = (Key.sv() == K.sv());
            static constexpr auto value = V;
        };
        template <cstr Key, typename Default, typename Opt>
        constexpr Default attr_one_or(Default def) noexcept
        {
            using M = attr_match<Key, Opt>;
            if constexpr (M::found)
                return static_cast<Default>(M::value);
            else
                return def;
        }
        template <cstr Key, typename Default, typename... O>
        constexpr Default attr_tuple_or(Default def, const std::tuple<O...> *) noexcept
        {
            Default r = def;
            ((r = attr_one_or<Key, Default, O>(r)), ...);
            return r;
        }
        template <cstr Key, typename Tag, typename Default>
        constexpr Default tag_attr(Default def) noexcept
        {
            if constexpr (is_tag_cfg<Tag>::value)
                return attr_tuple_or<Key>(def, (const typename Tag::options *)nullptr);
            else
                return def;
        }
    } // namespace static_detail
    using static_detail::attr;
    using static_detail::extra_out;
    using static_detail::tag_cfg;

    template <cstr Name, typename Tag, cstr... Ins>
    struct node
    {
        static constexpr auto name = Name;
        static constexpr std::size_t n_inputs = sizeof...(Ins);
        static constexpr std::array<std::string_view, sizeof...(Ins)> inputs{ Ins.sv()... };
        using tag = Tag;

        // Multi-output support: the primary output is always Name; configured
        // tags may append extra outputs via extra_out<"..."> options.
        inline static constexpr auto extra_outputs =
            static_detail::tag_extra_outputs<Tag>();
        static constexpr std::size_t n_outputs = 1 + extra_outputs.size();
        static constexpr auto make_outputs() noexcept
        {
            std::array<std::string_view, n_outputs> a{};
            a[0] = Name.sv();
            for (std::size_t i = 1; i < n_outputs; ++i) a[i] = extra_outputs[i - 1];
            return a;
        }
        inline static constexpr auto outputs = make_outputs();
    };

    namespace tags
    {
        struct add
        {
            static constexpr std::string_view name = "add";
            template <typename T> static void fw(ExecContext<T> &c) { ew::binary_fw<T, ew::add_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::binary_bw<T, ew::add_f<T>>(c); }
        };
        struct sub
        {
            static constexpr std::string_view name = "sub";
            template <typename T> static void fw(ExecContext<T> &c) { ew::binary_fw<T, ew::sub_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::binary_bw<T, ew::sub_f<T>>(c); }
        };
        struct mul
        {
            static constexpr std::string_view name = "mul";
            template <typename T> static void fw(ExecContext<T> &c) { ew::binary_fw<T, ew::mul_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::binary_bw<T, ew::mul_f<T>>(c); }
        };
        struct div
        {
            static constexpr std::string_view name = "div";
            template <typename T> static void fw(ExecContext<T> &c) { ew::binary_fw<T, ew::div_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::binary_bw<T, ew::div_f<T>>(c); }
        };
        struct relu
        {
            static constexpr std::string_view name = "relu";
            template <typename T> static void fw(ExecContext<T> &c) { ew::unary_fw<T, ew::relu_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::unary_bw<T, ew::relu_f<T>>(c); }
        };
        struct silu
        {
            static constexpr std::string_view name = "silu";
            template <typename T> static void fw(ExecContext<T> &c) { ew::unary_fw<T, ew::silu_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::unary_bw<T, ew::silu_f<T>>(c); }
        };
        struct gelu
        {
            static constexpr std::string_view name = "gelu";
            template <typename T> static void fw(ExecContext<T> &c) { ew::unary_fw<T, ew::gelu_erf_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::unary_bw<T, ew::gelu_erf_f<T>>(c); }
        };
        struct gelu_tanh
        {
            static constexpr std::string_view name = "gelu_tanh";
            template <typename T> static void fw(ExecContext<T> &c) { ew::unary_fw<T, ew::gelu_tanh_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::unary_bw<T, ew::gelu_tanh_f<T>>(c); }
        };
        struct sigmoid
        {
            static constexpr std::string_view name = "sigmoid";
            template <typename T> static void fw(ExecContext<T> &c) { ew::unary_fw<T, ew::sigmoid_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::unary_bw<T, ew::sigmoid_f<T>>(c); }
        };
        struct tanh
        {
            static constexpr std::string_view name = "tanh";
            template <typename T> static void fw(ExecContext<T> &c) { ew::unary_fw<T, ew::tanh_f<T>>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::unary_bw<T, ew::tanh_f<T>>(c); }
        };
        struct matmul
        {
            static constexpr std::string_view name = "matmul";
            template <typename T> static void fw(ExecContext<T> &c) { mm::matmul_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { mm::matmul_bw<T>(c); }
        };
        struct linear
        {
            static constexpr std::string_view name = "linear";
            template <typename T> static void fw(ExecContext<T> &c) { mm::linear_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { mm::linear_bw<T>(c); }
        };
        struct bias_add
        {
            static constexpr std::string_view name = "bias_add";
            template <typename T> static void fw(ExecContext<T> &c) { mm::bias_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { mm::bias_bw<T>(c); }
        };
        struct transpose
        {
            static constexpr std::string_view name = "transpose";
            template <typename T> static void fw(ExecContext<T> &c) { mm::permute_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { mm::permute_bw<T>(c); }
        };
        struct rmsnorm
        {
            static constexpr std::string_view name = "rmsnorm";
            template <typename T> static void fw(ExecContext<T> &c)
            {
                if (!c.cache->has_value()) *c.cache = std::pair<float, bool>{1e-6f, false};
                nrm::rmsnorm_fw<T>(c);
            }
            template <typename T> static void bw(ExecContext<T> &c) { nrm::rmsnorm_bw<T>(c); }
        };
        struct layernorm
        {
            static constexpr std::string_view name = "layernorm";
            template <typename T> static void fw(ExecContext<T> &c)
            {
                if (!c.cache->has_value()) *c.cache = 1e-5f;
                nrm::layernorm_fw<T>(c);
            }
            template <typename T> static void bw(ExecContext<T> &c) { nrm::layernorm_bw<T>(c); }
        };
        struct softmax
        {
            static constexpr std::string_view name = "softmax";
            template <typename T> static void fw(ExecContext<T> &c)
            {
                if (!c.cache->has_value()) *c.cache = -1;
                sm::softmax_fw<T>(c);
            }
            template <typename T> static void bw(ExecContext<T> &c) { sm::softmax_bw<T>(c); }
        };
        struct mean_rows
        {
            static constexpr std::string_view name = "mean_rows";
            template <typename T> static void fw(ExecContext<T> &c) { rd::mean_rows_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { rd::mean_rows_bw<T>(c); }
        };
        struct sum_all
        {
            static constexpr std::string_view name = "sum_all";
            template <typename T> static void fw(ExecContext<T> &c) { rd::sum_all_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { rd::sum_all_bw<T>(c); }
        };
        struct scale
        {
            static constexpr std::string_view name = "scale";
            template <typename T> static void fw(ExecContext<T> &c) { ew::scale_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::scale_bw<T>(c); }
        };
        struct swiglu
        {
            static constexpr std::string_view name = "swiglu";
            template <typename T> static void fw(ExecContext<T> &c) { ew::swiglu_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { ew::swiglu_bw<T>(c); }
        };
        struct split_qkv
        {
            static constexpr std::string_view name = "split_qkv";
            template <typename T> static void fw(ExecContext<T> &c) { rt::split3_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { rt::split3_bw<T>(c); }
        };
        struct row_scale
        {
            static constexpr std::string_view name = "row_scale";
            template <typename T> static void fw(ExecContext<T> &c) { rt::row_scale_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { rt::row_scale_bw<T>(c); }
        };
        struct scalar_scale
        {
            static constexpr std::string_view name = "scalar_scale";
            template <typename T> static void fw(ExecContext<T> &c) { rt::scalar_scale_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { rt::scalar_scale_bw<T>(c); }
        };
        struct heads_split
        {
            static constexpr std::string_view name = "heads_split";
            template <typename T> static void fw(ExecContext<T> &c) { attn::heads_split_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { attn::heads_split_bw<T>(c); }
        };
        struct heads_merge
        {
            static constexpr std::string_view name = "heads_merge";
            template <typename T> static void fw(ExecContext<T> &c) { attn::heads_merge_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { attn::heads_merge_bw<T>(c); }
        };
        struct unit_norm_heads
        {
            static constexpr std::string_view name = "unit_norm_heads";
            template <typename T> static void fw(ExecContext<T> &c) { attn::unit_norm_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { attn::unit_norm_bw<T>(c); }
        };
        struct expand_heads
        {
            static constexpr std::string_view name = "expand_heads";
            template <typename T> static void fw(ExecContext<T> &c) { attn::expand_heads_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { attn::expand_heads_bw<T>(c); }
        };
        struct summary
        {
            static constexpr std::string_view name = "summary";
            template <typename T> static void fw(ExecContext<T> &c) { rt::summary_fw<T>(c); }
            template <typename T> static void bw(ExecContext<T> &c) { rt::summary_bw<T>(c); }
        };
    } // namespace tags

    template <typename T, typename... Nodes>
    class static_graph
    {
        static_assert(sizeof...(Nodes) > 0, "static_graph needs at least one node");

        // ---- compile-time graph validation ----------------------------
        //
        // Allocation-free on purpose: this runs inside a static_assert, and
        // std::vector cannot be used there on GCC 11 (no constexpr destructor
        // -> not a literal type) or GCC 12 ("refers to a result of
        // 'operator new'").  Fixed-size std::array + template recursion works
        // from GCC 11 on, which is what Ubuntu 22.04 ships.
        template <std::size_t I>
        using node_t = std::tuple_element_t<I, std::tuple<Nodes...>>;

        template <std::size_t I>
        static consteval std::size_t total_outputs()
        {
            if constexpr (I == sizeof...(Nodes))
                return std::size_t{0};
            else
                return node_t<I>::n_outputs + total_outputs<I + 1>();
        }

        // no two nodes may declare the same output name
        template <std::size_t I, std::size_t O>
        static consteval bool no_dup_outputs(std::array<std::string_view, O> &seen,
                                             std::size_t &n)
        {
            if constexpr (I == sizeof...(Nodes))
            {
                return true;
            }
            else
            {
                using Nd = node_t<I>;
                for (std::size_t k = 0; k < Nd::n_outputs; ++k)
                {
                    const std::string_view o = Nd::outputs[k];
                    for (std::size_t s = 0; s < n; ++s)
                        if (seen[s] == o) return false; // duplicate producer
                    if (n < O) seen[n++] = o;
                }
                return no_dup_outputs<I + 1>(seen, n);
            }
        }

        // node I's input k must not be produced by a later node
        template <std::size_t I, std::size_t J>
        static consteval bool produced_later(std::size_t k)
        {
            if constexpr (J == sizeof...(Nodes))
            {
                (void)k;
                return false;
            }
            else
            {
                using Nd = node_t<J>;
                const std::string_view in = node_t<I>::inputs[k];
                for (std::size_t m = 0; m < Nd::n_outputs; ++m)
                    if (Nd::outputs[m] == in) return true; // consumed before produced
                return produced_later<I, J + 1>(k);
            }
        }

        template <std::size_t I>
        static consteval bool inputs_ok()
        {
            if constexpr (I == sizeof...(Nodes))
            {
                return true;
            }
            else
            {
                using Nd = node_t<I>;
                for (std::size_t k = 0; k < Nd::n_inputs; ++k)
                    if (produced_later<I, I + 1>(k)) return false;
                return inputs_ok<I + 1>();
            }
        }

        static consteval bool valid_order()
        {
            constexpr std::size_t O = total_outputs<0>();
            std::array<std::string_view, O> seen{};
            std::size_t n = 0;
            return no_dup_outputs<0>(seen, n) && inputs_ok<0>();
        }

        template <typename Node>
        std::shared_ptr<op<T>> make_static_op()
        {
            using Tag = typename Node::tag;
            using Base = static_detail::tag_base_t<Tag>;
            auto o = std::make_shared<op<T>>();
            o->name = std::string(Node::name.sv()) + "/op";
            o->kind = std::string(Base::name);
            o->kind_id = op_kind_of(o->kind);
            o->out_names.reserve(Node::n_outputs);
            for (std::size_t k = 0; k < Node::n_outputs; ++k)
                o->out_names.emplace_back(Node::outputs[k]);
            o->in_names.reserve(Node::n_inputs);
            for (std::size_t k = 0; k < Node::n_inputs; ++k)
                o->in_names.emplace_back(Node::inputs[k]);
            o->in.reserve(Node::n_inputs);
            o->out.reserve(Node::n_outputs);
            o->fw = &Tag::template fw<T>;
            o->bw = &Tag::template bw<T>;
            o->min_dtype = dtype_t::Float32;
            o->compute_dtype = dtype_t::Float32;
            if constexpr (std::is_same_v<Base, tags::rmsnorm>)
                o->cache = std::pair<float, bool>{
                    static_detail::tag_attr<"eps", Tag>(1e-6f),
                    static_detail::tag_attr<"one_plus", Tag>(false)};
            else if constexpr (std::is_same_v<Base, tags::layernorm>)
                o->cache = static_detail::tag_attr<"eps", Tag>(1e-5f);
            else if constexpr (std::is_same_v<Base, tags::softmax>)
                o->cache = static_detail::tag_attr<"causal", Tag>(-1);
            else if constexpr (std::is_same_v<Base, tags::scale>)
                o->cache = static_detail::tag_attr<"alpha", Tag>(1.f);
            else if constexpr (std::is_same_v<Base, tags::swiglu>)
                o->cache = static_detail::tag_attr<"H", Tag>(0);
            else if constexpr (std::is_same_v<Base, tags::expand_heads>)
                o->cache = attn::heads_cfg{1, 1, static_detail::tag_attr<"H", Tag>(1), 1};
            else if constexpr (std::is_same_v<Base, tags::heads_split> ||
                               std::is_same_v<Base, tags::heads_merge>)
                o->cache = attn::heads_cfg{static_detail::tag_attr<"B", Tag>(1),
                                           static_detail::tag_attr<"L", Tag>(1),
                                           static_detail::tag_attr<"H", Tag>(1),
                                           static_detail::tag_attr<"D", Tag>(1)};
            else if constexpr (std::is_same_v<Base, tags::unit_norm_heads>)
                o->cache = attn::unit_cfg{static_detail::tag_attr<"H", Tag>(1),
                                          static_detail::tag_attr<"D", Tag>(1),
                                          static_detail::tag_attr<"eps", Tag>(1e-6f)};
            else if constexpr (std::is_same_v<Base, tags::summary>)
                o->cache = rt::summary_cfg{static_detail::tag_attr<"B", Tag>(1),
                                           static_detail::tag_attr<"L", Tag>(1)};
            return o;
        }

        template <std::size_t I>
        void build_ops_rec()
        {
            if constexpr (I < sizeof...(Nodes))
            {
                using Node = std::tuple_element_t<I, std::tuple<Nodes...>>;
                ops_[I] = make_static_op<Node>();
                build_ops_rec<I + 1>();
            }
        }

        template <std::size_t I>
        void layout_fw(Tape<T> &t)
        {
            using Node = std::tuple_element_t<I, std::tuple<Nodes...>>;
            op<T> &o = *ops_[I];
            o.in.clear();
            o.out.clear();
            for (std::size_t k = 0; k < Node::n_inputs; ++k)
                o.in.push_back(&t.ensure(Node::inputs[k]));
            for (std::size_t k = 0; k < Node::n_outputs; ++k)
                o.out.push_back(&t.ensure(Node::outputs[k]));
            o.in_eff.clear();
            o.scratch_in.clear();
            o.gin.clear();
            o.gout.clear();
        }

        template <std::size_t I>
        void layout_bw(Tape<T> &t)
        {
            using Node = std::tuple_element_t<I, std::tuple<Nodes...>>;
            op<T> &o = *ops_[I];
            layout_fw<I>(t);
            o.gin.assign(o.in_names.size(), nullptr);
            for (std::size_t k = 0; k < o.in_names.size(); ++k)
            {
                auto it = t.grads.find(o.in_names[k]);
                if (it != t.grads.end()) o.gin[k] = &it->second;
            }
            o.gout.assign(o.out_names.size(), nullptr);
            for (std::size_t k = 0; k < o.out_names.size(); ++k)
            {
                auto it = t.grads.find(o.out_names[k]);
                if (it != t.grads.end()) o.gout[k] = &it->second;
            }
        }

        template <std::size_t I = 0>
        void run_fw_rec(Tape<T> &t)
        {
            if constexpr (I < sizeof...(Nodes))
            {
                layout_fw<I>(t);
                t.execute_fw_op(*ops_[I]);
                run_fw_rec<I + 1>(t);
            }
        }

        template <int I>
        void run_bw_rec(Tape<T> &t, const BackwardConfig &bc)
        {
            if constexpr (I >= 0)
            {
                layout_bw<(std::size_t)I>(t);
                t.backward_one(*ops_[(std::size_t)I], &bc);
                run_bw_rec<I - 1>(t, bc);
            }
        }

        void prepare_ops()
        {
            if (ops_prepared_) return;
            build_ops_rec<0>();
            ops_prepared_ = true;
        }

    public:
        static_assert(valid_order(), "static_graph: an input is consumed before it is produced, "
                                     "or two nodes share a name");

        std::array<std::shared_ptr<op<T>>, sizeof...(Nodes)> ops_{};
        std::array<std::any, sizeof...(Nodes)> caches; // kept for source compatibility
        bool ops_prepared_ = false;

        void forward(Tape<T> &t)
        {
            prepare_ops();
            run_fw_rec<0>(t);
        }

        // Seeds the last node's output gradient with 1 and runs the reverse
        // unrolled graph through the same per-op dispatch and backend as the
        // dynamic Tape graph.
        void backward(Tape<T> &t, std::string_view seed = {})
        {
            prepare_ops();
            auto names = all_names();
            std::sort(names.begin(), names.end());
            names.erase(std::unique(names.begin(), names.end()), names.end());
            std::string s = seed.empty()
                                ? std::string(std::tuple_element_t<sizeof...(Nodes) - 1,
                                               std::tuple<Nodes...>>::outputs[0])
                                : std::string(seed);
            BackwardConfig bc{};
            if constexpr (std::is_same_v<T, float>)
            {
                if (t.cuda_ready())
                {
                    for (auto &n : names)
                    {
                        auto &ten = t.ensure(n);
                        auto it = t.grads.find(n);
                        if (it == t.grads.end())
                            t.grads.emplace(n, TensorN::Tensor<T>::meta(ten.shape()));
                        else if (it->second.shape() != ten.shape())
                            it->second = TensorN::Tensor<T>::meta(ten.shape());
                    }
                    cuda_be::backend().begin_backward(t, s, bc);
                    run_bw_rec<(int)sizeof...(Nodes) - 1>(t, bc);
                    for (auto &n : names) cuda_be::backend().download_grad(t, n);
                    return;
                }
            }
            for (auto &n : names)
                t.grads[n] = TensorN::Tensor<T>(t.ensure(n).shape());
            auto &g = t.grads.at(s);
            std::fill(g.raw_data(), g.raw_data() + g.size(), T(1));
            run_bw_rec<(int)sizeof...(Nodes) - 1>(t, bc);
        }

        static std::vector<std::string> all_names()
        {
            std::vector<std::string> v;
            (add_node_names<Nodes>(v), ...);
            return v;
        }

    private:
        template <typename Node>
        static void add_node_names(std::vector<std::string> &v)
        {
            for (std::size_t k = 0; k < Node::n_outputs; ++k)
                v.emplace_back(Node::outputs[k]);
            for (std::size_t k = 0; k < Node::n_inputs; ++k)
                v.emplace_back(Node::inputs[k]);
        }
    };

    // ======================================================================
    // flow — the tensor-flow definition language.
    //
    //     auto h = x | flow::linear(W, b) | flow::silu()
    //                | flow::rmsnorm(g)  | flow::softmax();
    //     auto y = h | flow::map([](float v){ return std::tanh(v); },
    //                            [](float v, float y){ return 1 - y*y; });
    //
    // Adaptors are stateless/cheap callables composed with operator| directly
    // analogous to std::views. They append the *same* op<T> descriptors the
    // low-level API uses, so a compile-time-fixed pipeline and a runtime-built
    // loop produce one identical Tape graph; only the execution policy (Eager
    // vs Async) differs.
    //
    // Lambda adaptors bake the lambda *type* into the kernel (no std::function
    // per element): the closure instance is stored once in the op cache and the
    // per-element call is inlined by the compiler.
    // ======================================================================
    namespace flow
    {
        namespace detail
        {
            template <typename F, typename DF>
            struct unary_lambda
            {
                F f;
                DF df;
            };
            template <typename F, typename DFa, typename DFb>
            struct binary_lambda
            {
                F f;
                DFa dfa;
                DFb dfb;
            };
            struct no_grad
            {
                template <typename... A>
                float operator()(A &&...) const { return 0.f; }
            };

            template <typename T, typename S>
            void lambda1_fw(ExecContext<T> &c)
            {
                auto &st = std::any_cast<S &>(*c.cache);
                auto &x = *c.in[0];
                auto &y = *c.out[0];
                y = TensorN::Tensor<T>(x.shape());
                const T *px = x.raw_data();
                T *py = y.raw_data();
                const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i)
                    py[i] = from_num<T>(static_cast<float>(st.f(px[i])));
            }
            template <typename T, typename S>
            void lambda1_bw(ExecContext<T> &c)
            {
                if (c.gin.empty() || !c.gin[0]) return;
                auto &st = std::any_cast<S &>(*c.cache);
                const T *px = c.in[0]->raw_data();
                const T *py = c.out[0]->raw_data();
                const T *pd = c.gout[0]->raw_data();
                T *dx = c.gin[0]->raw_data();
                const long long n = (long long)c.in[0]->size();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i)
                    dx[i] = from_num<T>(num(dx[i]) + static_cast<float>(st.df(px[i], py[i])) * num(pd[i]));
            }
            template <typename T, typename S>
            void lambda2_fw(ExecContext<T> &c)
            {
                auto &st = std::any_cast<S &>(*c.cache);
                auto &a = *c.in[0];
                auto &b = *c.in[1];
                auto &y = *c.out[0];
                y = TensorN::Tensor<T>(a.shape());
                const T *pa = a.raw_data();
                const T *pb = b.raw_data();
                T *py = y.raw_data();
                const long long n = (long long)a.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i)
                    py[i] = from_num<T>(static_cast<float>(st.f(pa[i], pb[i])));
            }
            template <typename T, typename S>
            void lambda2_bw(ExecContext<T> &c)
            {
                auto &st = std::any_cast<S &>(*c.cache);
                const T *pa = c.in[0]->raw_data();
                const T *pb = c.in[1]->raw_data();
                const T *pd = c.gout[0]->raw_data();
                const long long n = (long long)c.in[0]->size();
                if (c.gin.size() > 0 && c.gin[0])
                {
                    T *da = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long i = 0; i < n; ++i)
                        da[i] = from_num<T>(num(da[i]) + static_cast<float>(st.dfa(pa[i], pb[i])) * num(pd[i]));
                }
                if (c.gin.size() > 1 && c.gin[1])
                {
                    T *db = c.gin[1]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                    for (long long i = 0; i < n; ++i)
                        db[i] = from_num<T>(num(db[i]) + static_cast<float>(st.dfb(pa[i], pb[i])) * num(pd[i]));
                }
            }
        } // namespace detail

        template <typename T>
        Var<T> run1(Var<T> x, const char *hint, kernel_fn<T> fw, kernel_fn<T> bw,
                    dtype_t md = dtype_t::Float32)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name(hint);
            auto o = make_op<T>(out + "/op", {x.key()}, {out}, fw, bw, md);
            o.kind = hint;
            return tp.run(std::move(o));
        }
        template <typename T>
        Var<T> run2(Var<T> a, std::string rhs, const char *hint,
                    kernel_fn<T> fw, kernel_fn<T> bw, dtype_t md = dtype_t::Float16)
        {
            auto &tp = a.tape();
            auto out = tp.fresh_name(hint);
            auto o = make_op<T>(out + "/op", {a.key(), std::move(rhs)}, {out}, fw, bw, md);
            o.kind = hint;
            return tp.run(std::move(o));
        }

        // ---- element-wise unary / binary ---------------------------------
        template <template <typename> class F, dtype_t MD = dtype_t::Float32>
        struct unary_a
        {
            using is_flow_adaptor = void;
            const char *nm;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                return run1<T>(std::move(x), nm, &ew::unary_fw<T, F<T>>, &ew::unary_bw<T, F<T>>, MD);
            }
            unary_a operator()() const { return *this; } // allow flow::silu()
        };
        template <template <typename> class F, dtype_t MD = dtype_t::Float16>
        struct binary_a
        {
            using is_flow_adaptor = void;
            const char *nm;
            std::string rhs;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                return run2<T>(std::move(x), rhs, nm, &ew::binary_fw<T, F<T>>, &ew::binary_bw<T, F<T>>, MD);
            }
        };

        inline constexpr unary_a<ew::relu_f, dtype_t::Float16> relu{"relu"};
        inline constexpr unary_a<ew::lrelu_f, dtype_t::Float16> leaky_relu{"leaky"};
        inline constexpr unary_a<ew::elu_f> elu{"elu"};
        inline constexpr unary_a<ew::phi_f> phi{"phi"};
        inline constexpr unary_a<ew::sigmoid_f> sigmoid{"sigmoid"};
        inline constexpr unary_a<ew::tanh_f> tanh{"tanh"};
        inline constexpr unary_a<ew::gelu_tanh_f, dtype_t::Float16> gelu_tanh{"gelu_tanh"};
        inline constexpr unary_a<ew::gelu_erf_f, dtype_t::Float16> gelu{"gelu"};
        inline constexpr unary_a<ew::silu_f> silu{"silu"};

        inline binary_a<ew::add_f> add(std::string y) { return {"add", std::move(y)}; }
        inline binary_a<ew::sub_f> sub(std::string y) { return {"sub", std::move(y)}; }
        inline binary_a<ew::mul_f> mul(std::string y) { return {"mul", std::move(y)}; }
        inline binary_a<ew::div_f> div(std::string y) { return {"div", std::move(y)}; }

        struct scale_a
        {
            using is_flow_adaptor = void;
            float a;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("scale");
                return tp.run(make_scale<T>(out + "/op", x.key(), out, a));
            }
        };
        inline scale_a scale(float a) { return {a}; }

        struct clamp_a
        {
            using is_flow_adaptor = void;
            float lo, hi;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("clamp");
                return tp.run(make_clamp<T>(out + "/op", x.key(), out, lo, hi));
            }
        };
        inline clamp_a clamp(float lo, float hi) { return {lo, hi}; }

        struct l2norm_a
        {
            using is_flow_adaptor = void;
            float eps;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("l2");
                return tp.run(make_l2norm_rows<T>(out + "/op", x.key(), out, eps));
            }
        };
        inline l2norm_a l2norm(float eps = 1e-6f) { return {eps}; }

        struct swiglu_a
        {
            using is_flow_adaptor = void;
            int H;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("swiglu");
                return tp.run(make_swiglu<T>(out + "/op", x.key(), out, H));
            }
        };
        inline swiglu_a swiglu(int H) { return {H}; }

        // ---- algebra ------------------------------------------------------
        struct linear_a
        {
            using is_flow_adaptor = void;
            std::string w, b;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("lin");
                if (b.empty())
                    return tp.run(make_linear_nobias<T>(out + "/op", x.key(), w, out));
                return tp.run(make_linear<T>(out + "/op", x.key(), w, b, out));
            }
        };
        inline linear_a linear(std::string w, std::string b = {}) { return {std::move(w), std::move(b)}; }

        struct matmul_a
        {
            using is_flow_adaptor = void;
            std::string rhs;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                return run2<T>(std::move(x), rhs, "mm", &mm::matmul_fw<T>, &mm::matmul_bw<T>, dtype_t::Float16);
            }
        };
        inline matmul_a matmul(std::string rhs) { return {std::move(rhs)}; }

        struct bias_add_a
        {
            using is_flow_adaptor = void;
            std::string rhs;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                return run2<T>(std::move(x), rhs, "bias", &mm::bias_fw<T>, &mm::bias_bw<T>, dtype_t::Float16);
            }
        };
        inline bias_add_a bias_add(std::string b) { return {std::move(b)}; }

        struct transpose_a
        {
            using is_flow_adaptor = void;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("tr");
                return tp.run(make_transpose<T>(out + "/op", x.key(), out));
            }
            transpose_a operator()() const { return *this; }
        };
        inline constexpr transpose_a transpose{};

        struct permute_a
        {
            using is_flow_adaptor = void;
            std::vector<size_t> axes;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("perm");
                return tp.run(make_permute<T>(out + "/op", x.key(), out, axes));
            }
        };
        inline permute_a permute(std::vector<size_t> axes) { return {std::move(axes)}; }

        struct reshape_a
        {
            using is_flow_adaptor = void;
            std::vector<size_t> shape;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("reshape");
                return tp.run(make_reshape<T>(out + "/op", x.key(), out, shape));
            }
        };
        inline reshape_a reshape(std::vector<size_t> shape) { return {std::move(shape)}; }

        struct vision_rope_a
        {
            using is_flow_adaptor = void;
            int P, H, Dh;
            std::vector<int64_t> pos;
            float base;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("vrope");
                return tp.run(make_vision_rope<T>(out + "/op", x.key(), out, P, H, Dh, pos, base));
            }
        };
        inline vision_rope_a vision_rope(int P, int H, int Dh, std::vector<int64_t> pos,
                                         float base = 10000.f)
        {
            return {P, H, Dh, std::move(pos), base};
        }

        // ---- normalization / softmax -------------------------------------
        struct rmsnorm_a
        {
            using is_flow_adaptor = void;
            std::string w;
            float eps;
            bool one_plus;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("rms");
                return tp.run(make_rmsnorm<T>(out + "/op", x.key(), w, out, eps, one_plus));
            }
        };
        inline rmsnorm_a rmsnorm(std::string w, float eps = 1e-6f, bool one_plus = false)
        {
            return {std::move(w), eps, one_plus};
        }

        struct layernorm_a
        {
            using is_flow_adaptor = void;
            std::string g, b;
            float eps;
            bool has_beta;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("ln");
                if (has_beta)
                    return tp.run(make_layernorm<T>(out + "/op", x.key(), g, b, out, eps));
                return tp.run(make_layernorm_nobeta<T>(out + "/op", x.key(), g, out, eps));
            }
        };
        inline layernorm_a layernorm(std::string g, std::string b, float eps = 1e-5f)
        {
            return {std::move(g), std::move(b), eps, true};
        }
        inline layernorm_a layernorm_nobeta(std::string g, float eps = 1e-5f)
        {
            return {std::move(g), {}, eps, false};
        }

        struct softmax_a
        {
            using is_flow_adaptor = void;
            int causal;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("sm");
                return tp.run(make_softmax<T>(out + "/op", x.key(), out, causal));
            }
        };
        inline softmax_a softmax(int causal_off = -1) { return {causal_off}; }

        struct log_softmax_a
        {
            using is_flow_adaptor = void;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                return run1<T>(std::move(x), "lsm", &sm::logsoftmax_fw<T>, &sm::logsoftmax_bw<T>);
            }
            log_softmax_a operator()() const { return *this; }
        };
        inline constexpr log_softmax_a log_softmax{};

        // ---- reductions ---------------------------------------------------
        struct sum_all_a
        {
            using is_flow_adaptor = void;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("sum");
                return tp.run(make_sum_all<T>(out + "/op", x.key(), out));
            }
            sum_all_a operator()() const { return *this; }
        };
        inline constexpr sum_all_a sum_all{};

        struct sum_axis_a
        {
            using is_flow_adaptor = void;
            int axis;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("suma");
                return tp.run(make_sum_axis<T>(out + "/op", x.key(), out, axis));
            }
        };
        inline sum_axis_a sum_axis(int axis) { return {axis}; }

        struct mean_rows_a
        {
            using is_flow_adaptor = void;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("mean");
                return tp.run(make_mean_rows<T>(out + "/op", x.key(), out));
            }
            mean_rows_a operator()() const { return *this; }
        };
        inline constexpr mean_rows_a mean_rows{};

        struct argmax_a
        {
            using is_flow_adaptor = void;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                auto &tp = x.tape();
                auto out = tp.fresh_name("argmax");
                return tp.run(make_argmax<T>(out + "/op", x.key(), out));
            }
            argmax_a operator()() const { return *this; }
        };
        inline constexpr argmax_a argmax{};

        // ---- lambda adaptors (ranges::transform / zip_with analogues) -----
        template <typename F, typename DF>
        struct map_a
        {
            using is_flow_adaptor = void;
            F f;
            DF df;
            bool differentiable;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                using S = detail::unary_lambda<F, DF>;
                auto &tp = x.tape();
                auto out = tp.fresh_name("map");
                kernel_fn<T> bw = differentiable ? &detail::lambda1_bw<T, S> : nullptr;
                auto o = make_op<T>(out + "/op", {x.key()}, {out},
                                    &detail::lambda1_fw<T, S>, bw, dtype_t::Float32);
                o.cache = S{f, df};
                return tp.run(std::move(o));
            }
        };
        template <typename F, typename DF>
        map_a<F, DF> map(F f, DF df) { return {std::move(f), std::move(df), true}; }
        template <typename F>
        map_a<F, detail::no_grad> map(F f) { return {std::move(f), {}, false}; }

        template <typename F, typename DFa, typename DFb>
        struct zip_a
        {
            using is_flow_adaptor = void;
            std::string rhs;
            F f;
            DFa dfa;
            DFb dfb;
            bool differentiable;
            template <typename T>
            Var<T> operator()(Var<T> x) const
            {
                using S = detail::binary_lambda<F, DFa, DFb>;
                auto &tp = x.tape();
                auto out = tp.fresh_name("zip");
                kernel_fn<T> bw = differentiable ? &detail::lambda2_bw<T, S> : nullptr;
                auto o = make_op<T>(out + "/op", {x.key(), rhs}, {out},
                                    &detail::lambda2_fw<T, S>, bw, dtype_t::Float32);
                o.cache = S{f, dfa, dfb};
                return tp.run(std::move(o));
            }
        };
        template <typename F, typename DFa, typename DFb>
        zip_a<F, DFa, DFb> zip_with(std::string rhs, F f, DFa dfa, DFb dfb)
        {
            return {std::move(rhs), std::move(f), std::move(dfa), std::move(dfb), true};
        }
        template <typename F>
        zip_a<F, detail::no_grad, detail::no_grad> zip_with(std::string rhs, F f)
        {
            return {std::move(rhs), std::move(f), {}, {}, false};
        }

        // ---- multi-input operators as plain functions ---------------------
        template <typename T>
        Var<T> cross_entropy(Var<T> logits, std::vector<int64_t> targets)
        {
            auto &tp = logits.tape();
            auto loss = tp.fresh_name("ce");
            auto dlog = loss + ".dlogits";
            return tp.run(make_cross_entropy<T>(loss + "/op", logits.key(), loss, dlog, std::move(targets)));
        }
        // Chunked V-tiled head: logits are never materialised (see ops/loss.hpp).
        template <typename T>
        Var<T> ce_head(Var<T> hidden, Var<T> W, std::vector<int64_t> targets, int chunk = 4096)
        {
            auto &tp = hidden.tape();
            auto loss = tp.fresh_name("ceh");
            return tp.run(make_ce_head<T>(loss + "/op", hidden.key(), W.key(), loss,
                                          std::move(targets), chunk));
        }
        // Streaming (linear-memory) head: same loss as `ce_head` with
        // O(N*D + V*D) state instead of O(N*V) logits.  `rep`/`rep_lambda` are
        // the window n-gram repeat penalty of docs/Backward.md (sparse W^rep,
        // built by the caller from the teacher-forcing targets; empty = off).
        template <typename T>
        Var<T> linear_ce(Var<T> hidden, Var<T> W, std::vector<int64_t> targets, int chunk = 4096,
                         std::vector<loss::linear_ce_rep> rep = {}, float rep_lambda = 0.f)
        {
            auto &tp = hidden.tape();
            auto loss = tp.fresh_name("lce");
            return tp.run(make_linear_ce<T>(loss + "/op", hidden.key(), W.key(), loss,
                                            std::move(targets), chunk, std::move(rep),
                                            rep_lambda));
        }
        template <typename T>
        Var<T> mse(Var<T> pred, Var<T> target)
        {
            auto &tp = pred.tape();
            auto loss = tp.fresh_name("mse");
            return tp.run(make_mse<T>(loss + "/op", pred.key(), target.key(), loss));
        }
        template <typename T>
        Var<T> kl(Var<T> mu, Var<T> lv, float beta = 1.f)
        {
            auto &tp = mu.tape();
            auto loss = tp.fresh_name("kl");
            return tp.run(make_kl<T>(loss + "/op", mu.key(), lv.key(), loss, beta));
        }
        template <typename T>
        Var<T> embedding(Var<T> w, std::vector<int64_t> ids)
        {
            auto &tp = w.tape();
            auto out = tp.fresh_name("emb");
            return tp.run(make_embedding<T>(out + "/op", w.key(), out, std::move(ids)));
        }
        template <typename T>
        Var<T> gather(Var<T> x, std::vector<int64_t> idx)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("gather");
            return tp.run(make_gather<T>(out + "/op", x.key(), out, std::move(idx)));
        }
        // out[rows,D] (zeroed); out[idx[i]] += delta[i] * gate[i]
        template <typename T>
        Var<T> scatter(Var<T> delta, Var<T> gate, std::vector<int64_t> idx, size_t rows)
        {
            auto &tp = delta.tape();
            auto out = tp.fresh_name("scat");
            return tp.run(make_scatter<T>(out + "/op", delta.key(), gate.key(), out,
                                          std::move(idx), rows));
        }
        template <typename T>
        Var<T> scatter_plain(Var<T> delta, std::vector<int64_t> idx, size_t rows)
        {
            auto &tp = delta.tape();
            auto out = tp.fresh_name("scat");
            return tp.run(make_scatter_plain<T>(out + "/op", delta.key(), out, std::move(idx), rows));
        }
        template <typename T>
        Var<T> rope(Var<T> x, int B, int S, int H, int Dh, int rot_dim, int mode = 0, float base = 10000.f)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("rope");
            return tp.run(make_rope<T>(out + "/op", x.key(), out, B, S, H, Dh, rot_dim, mode, base));
        }
        template <typename T>
        Var<T> mha(Var<T> q, Var<T> k, Var<T> v, int B, int S, int H, int Dh, bool causal = true)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("mha");
            return tp.run(make_dense_mha<T>(out + "/op", q.key(), k.key(), v.key(), out,
                                            B, S, H, Dh, causal));
        }
        template <typename T>
        Var<T> gla(Var<T> q, Var<T> k, Var<T> v, Var<T> alpha,
                   int B, int H, int L, int Dk, int Dv)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("gla");
            return tp.run(make_gla<T>(out + "/op", q.key(), k.key(), v.key(), alpha.key(), out,
                                      B, H, L, Dk, Dv));
        }
        template <typename T>
        Var<T> gdn(Var<T> q, Var<T> k, Var<T> v, Var<T> alpha, Var<T> beta,
                   int B, int H, int L, int Dk, int Dv)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("gdn");
            return tp.run(make_gdn<T>(out + "/op", q.key(), k.key(), v.key(),
                                      alpha.key(), beta.key(), out, B, H, L, Dk, Dv));
        }
        template <typename T>
        Var<T> kda(Var<T> q, Var<T> k, Var<T> v, Var<T> alpha, Var<T> beta,
                   int B, int H, int L, int Dk, int Dv)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("kda");
            return tp.run(make_kda<T>(out + "/op", q.key(), k.key(), v.key(),
                                      alpha.key(), beta.key(), out, B, H, L, Dk, Dv));
        }
        template <typename T>
        Var<T> retention(Var<T> q, Var<T> k, Var<T> v, int B, int H, int L, int Dk, int Dv,
                         float gamma = 0.9f)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("ret");
            return tp.run(make_retention<T>(out + "/op", q.key(), k.key(), v.key(), out,
                                            B, H, L, Dk, Dv, gamma));
        }
        template <typename T>
        Var<T> deltanet(Var<T> q, Var<T> k, Var<T> v, Var<T> beta,
                        int B, int H, int L, int Dk, int Dv)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("delta");
            return tp.run(make_deltanet<T>(out + "/op", q.key(), k.key(), v.key(), beta.key(), out,
                                           B, H, L, Dk, Dv));
        }
        // `u_out` (optional) receives the per-token write value u_t that the
        // HippoReplay table stores as the rank-1 factor of W_t = kappa_t u_t^T.
        template <typename T>
        Var<T> fcda(Var<T> q, Var<T> k, Var<T> v, Var<T> b, Var<T> w, Var<T> alpha,
                    Var<T> s, Var<T> gamma, int B, int H, int L, int Dk, int Dv, int G = 1,
                    Var<T> *u_out = nullptr)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("fcda");
            std::string u;
            if (u_out) u = tp.fresh_name("fcda_u");
            Var<T> r = tp.run(make_fcda<T>(out + "/op", q.key(), k.key(), v.key(), b.key(),
                                           w.key(), alpha.key(), s.key(), gamma.key(), out, B, H,
                                           L, Dk, Dv, G, u));
            if (u_out) *u_out = tp.var(u);
            return r;
        }

        // The same recurrence with the state after the last token exported as a
        // second output [B*H, Dk, Dv] — the prefill pass hands it to the
        // incremental decoder: {o, S_last}.
        template <typename T>
        std::pair<Var<T>, Var<T>> fcda_state(Var<T> q, Var<T> k, Var<T> v, Var<T> b, Var<T> w,
                                            Var<T> alpha, Var<T> s, Var<T> gamma, int B, int H,
                                            int L, int Dk, int Dv, int G = 1,
                                            Var<T> *u_out = nullptr)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("fcda"), sn = tp.fresh_name("fcda_state");
            std::string u;
            if (u_out) u = tp.fresh_name("fcda_u");
            tp.run(make_fcda_state<T>(out + "/op", q.key(), k.key(), v.key(), b.key(), w.key(),
                                      alpha.key(), s.key(), gamma.key(), out, sn, B, H, L, Dk,
                                      Dv, G, u));
            if (u_out) *u_out = tp.var(u);
            return {tp.var(out), tp.var(sn)};
        }

        // One token of the same recurrence with the carried state: S_in -> (o,
        // S_out).  Both state names belong to the caller — the decode cache
        // ping-pongs two fixed slots per layer, so no tensor is created per token.
        template <typename T>
        Var<T> fcda_step(Var<T> q, Var<T> k, Var<T> v, Var<T> b, Var<T> w, Var<T> alpha,
                         Var<T> s, Var<T> gamma, const std::string &S_in,
                         const std::string &S_out, int H, int Dk, int Dv, int G = 1,
                         Var<T> *u_out = nullptr)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("fcda");
            std::string u;
            if (u_out) u = tp.fresh_name("fcda_u");
            Var<T> r = tp.run(make_fcda_step<T>(out + "/op", q.key(), k.key(), v.key(), b.key(),
                                                w.key(), alpha.key(), s.key(), gamma.key(), S_in,
                                                out, S_out, H, Dk, Dv, G, u));
            if (u_out) *u_out = tp.var(u);
            return r;
        }

        // FCDA block with carried recurrent state (streaming pretraining):
        // S_in / S_out are persistent state slot names, [B*H, Dk, Dv].
        template <typename T>
        Var<T> fcda_chunk(Var<T> q, Var<T> k, Var<T> v, Var<T> b, Var<T> w, Var<T> alpha,
                          Var<T> s, Var<T> gamma, const std::string &S_in,
                          const std::string &S_out, int B, int H, int L, int Dk, int Dv,
                          int G = 1, Var<T> *u_out = nullptr)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("fcda_chunk");
            std::string u;
            if (u_out) u = tp.fresh_name("fcda_u");
            Var<T> r = tp.run(make_fcda_chunk<T>(out + "/op", q.key(), k.key(), v.key(),
                                                 b.key(), w.key(), alpha.key(), s.key(),
                                                 gamma.key(), S_in, out, S_out, B, H, L, Dk, Dv,
                                                 G, u));
            if (u_out) *u_out = tp.var(u);
            return r;
        }

        // ---- HippoReplay memory operator (ops/hippo_replay.hpp) ----------------
        // Content-addressed read of the stored FCDA rank-1 factors:
        //   inputs  q, Z, K, U, B, A, C, rho, hit
        //   outputs mu (write-factor term) and mb (forget-factor term)
        // The table is stop-gradient; only `q` receives a gradient.
        template <typename T>
        std::pair<Var<T>, Var<T>> hippo_replay_read(Var<T> q, Var<T> Z, Var<T> K, Var<T> U,
                                                   Var<T> B, Var<T> A, Var<T> C, Var<T> rho,
                                                   Var<T> hit, const hippo_replay::cfg &cf)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("hippo_replay_read");
            auto mu = tp.fresh_name("hippo_replay_mu");
            auto mb = tp.fresh_name("hippo_replay_mb");
            tp.run(hippo_replay::make_read<T>(out + "/op", q.key(), Z.key(), K.key(), U.key(),
                                              B.key(), A.key(), C.key(), rho.key(), hit.key(),
                                              mu, mb, cf));
            return {tp.var(mu), tp.var(mb)};
        }

        // ---- qkv split (one input -> three outputs) -------------------------
        // An aggregate, so `auto [q, k, v] = fl::split_qkv<T>(qkv);` binds them.
        template <typename T>
        struct qkv_split
        {
            Var<T> q, k, v;
        };
        template <typename T>
        qkv_split<T> split_qkv(Var<T> x)
        {
            auto &tp = x.tape();
            auto qn = tp.fresh_name("q"), kn = tp.fresh_name("k"), vn = tp.fresh_name("v");
            tp.run(make_split_qkv<T>(qn + "/op", x.key(), qn, kn, vn));
            return {tp.var(qn), tp.var(kn), tp.var(vn)};
        }

        // ---- MoE plumbing -------------------------------------------------
        template <typename T>
        Var<T> stack(std::vector<Var<T>> vs)
        {
            if (vs.empty()) tape_fail("stack: at least one input required");
            auto &tp = vs.front().tape();
            std::vector<std::string> ins;
            ins.reserve(vs.size());
            for (auto &v : vs) ins.push_back(v.key());
            auto out = tp.fresh_name("stack");
            return tp.run(make_stack<T>(out + "/op", std::move(ins), out));
        }
        template <typename T>
        Var<T> grouped_linear(Var<T> xg, Var<T> W, int E, int nmax)
        {
            auto &tp = xg.tape();
            auto out = tp.fresh_name("glin");
            return tp.run(make_grouped_linear<T>(out + "/op", xg.key(), W.key(), out, E, nmax));
        }
        // Host-side routing table from a (computed) probability tensor.
        template <typename T>
        moe::Dispatch dispatch(Var<T> scores, int N, int E, int K, int bucket = 64)
        {
            auto sp = scores.span();
            if (sp.size() != (size_t)N * (size_t)E)
                tape_fail("dispatch: scores must be [N,E]");
            return moe::make_dispatch(sp.data(), N, E, K, bucket);
        }
        // Same, into a Dispatch that lives across steps: every vector keeps its
        // capacity (see moe::dispatch_into), so a training loop allocates once.
        template <typename T>
        void dispatch_into(Var<T> scores, int N, int E, int K, moe::Dispatch &d,
                           int bucket = 64)
        {
            auto sp = scores.span();
            if (sp.size() != (size_t)N * (size_t)E)
                tape_fail("dispatch: scores must be [N,E]");
            moe::dispatch_into(sp.data(), N, E, K, d, bucket);
        }
        // Two-stage mixture of active experts: (delta, aux) as graph tensors.
        template <typename T>
        std::pair<Var<T>, Var<T>> moa(Var<T> x, std::vector<Var<T>> params,
                                      const moa::moa_cfg &cfg)
        {
            auto &tp = x.tape();
            std::vector<std::string> pn;
            pn.reserve(params.size());
            for (auto &p : params) pn.push_back(p.key());
            auto delta = tp.fresh_name("moa");
            auto aux = tp.fresh_name("moa_aux");
            return {tp.run(make_moa<T>(delta + "/op", x.key(), pn, delta, aux, cfg)),
                    tp.var(aux)};
        }

        // ---- chunked per-head ELU+1 causal linear attention ----------------
        template <typename T>
        Var<T> linear_attn_heads(Var<T> q, Var<T> k, Var<T> v, int B, int L, int H, int Dk,
                                 int Dv, int chunk = 512, float clamp_min = 1e-6f)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("linh");
            return tp.run(make_linear_attn_heads<T>(out + "/op", q.key(), k.key(), v.key(), out,
                                                    B, L, H, Dk, Dv, chunk, clamp_min));
        }

        // ---- head layout helpers (attention kernels run head-major) --------
        template <typename T>
        Var<T> heads_split(Var<T> x, int B, int L, int H, int D)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("hsplit");
            return tp.run(make_heads_split<T>(out + "/op", x.key(), out, B, L, H, D));
        }
        template <typename T>
        Var<T> heads_merge(Var<T> y, int B, int L, int H, int D)
        {
            auto &tp = y.tape();
            auto out = tp.fresh_name("hmerge");
            return tp.run(make_heads_merge<T>(out + "/op", y.key(), out, B, L, H, D));
        }
        // y = x / (||x_head|| + eps): the unit-norm keys a delta rule needs.
        template <typename T>
        Var<T> unit_norm_heads(Var<T> x, int H, int D, float eps = 1e-6f)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("unorm");
            return tp.run(make_unit_norm_heads<T>(out + "/op", x.key(), out, H, D, eps));
        }
        // broadcast a per-token gate to every head
        template <typename T>
        Var<T> expand_heads(Var<T> x, int H)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("expand");
            return tp.run(make_expand_heads<T>(out + "/op", x.key(), out, H));
        }
        // FCDA erase direction b = beta * kappa / ||kappa||, beta capped by the
        // write gain (see ops/delta.hpp).
        template <typename T>
        Var<T> fcda_erase(Var<T> beta, Var<T> kappa, Var<T> gamma, Var<T> s, int R, int H,
                          int Dk, int G = 1, float eps = 1e-6f)
        {
            auto &tp = beta.tape();
            auto out = tp.fresh_name("erase");
            return tp.run(make_fcda_erase<T>(out + "/op", beta.key(), kappa.key(), gamma.key(),
                                             s.key(), out, R, H, Dk, G, eps));
        }

        // ---- inter-layer router plumbing (ops/route.hpp) -------------------
        template <typename T>
        Var<T> summary(Var<T> x, int B, int L, bool mean = true)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("rsum");
            return tp.run(make_summary<T>(out + "/op", x.key(), out, B, L, mean));
        }
        template <typename T>
        Var<T> take_col(Var<T> x, std::vector<int64_t> idx)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("take");
            return tp.run(make_take_col<T>(out + "/op", x.key(), out, std::move(idx)));
        }
        template <typename T>
        Var<T> row_scale(Var<T> x, Var<T> g)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("rscale");
            return tp.run(make_row_scale<T>(out + "/op", x.key(), g.key(), out));
        }
        template <typename T>
        Var<T> scalar_scale(Var<T> x, Var<T> s)
        {
            auto &tp = x.tape();
            auto out = tp.fresh_name("sscale");
            return tp.run(make_scalar_scale<T>(out + "/op", x.key(), s.key(), out));
        }
        template <typename T>
        Var<T> router_balance(Var<T> scores, std::vector<float> target, std::vector<float> hw,
                              float scale)
        {
            auto &tp = scores.tape();
            auto out = tp.fresh_name("rbal");
            return tp.run(make_router_balance<T>(out + "/op", scores.key(), out,
                                                 std::move(target), std::move(hw), scale));
        }

        // ---- std::ranges interop -----------------------------------------
        // Var already models a range; these convert between range pipelines and
        // graph tensors (host-side; no gradient).
        template <typename T, std::ranges::input_range R>
        Var<T> from_range(Tape<T> &tp, std::string name, std::vector<size_t> shape, R &&r)
        {
            TensorN::Tensor<T> t(shape);
            std::ranges::copy(r, t.begin());
            tp.set(name, std::move(t));
            return tp.var(name);
        }
        template <typename R>
        auto to_vector(R &&r)
        {
            using V = std::ranges::range_value_t<R>;
            return std::vector<V>(std::ranges::begin(r), std::ranges::end(r));
        }

        // ---- adaptor composition: (a | b)(x) == b(a(x)) --------------------
        template <typename A, typename B>
            requires(requires { typename std::decay_t<A>::is_flow_adaptor; } &&
                     requires { typename std::decay_t<B>::is_flow_adaptor; })
        struct compose_a
        {
            using is_flow_adaptor = void;
            A a;
            B b;
            template <typename T>
            Var<T> operator()(Var<T> v) const
            {
                return b(a(std::move(v)));
            }
        };
        template <typename A, typename B>
            requires(requires { typename std::decay_t<A>::is_flow_adaptor; } &&
                     requires { typename std::decay_t<B>::is_flow_adaptor; })
        compose_a<std::decay_t<A>, std::decay_t<B>> operator|(A &&a, B &&b)
        {
            return {std::forward<A>(a), std::forward<B>(b)};
        }
    } // namespace flow

    // ==================================================================
    // Engine utilities: tensor factories, device selection, CLI, safetensors.
    // ==================================================================
    namespace util
    {
        enum class DevicePreference
        {
            Auto,
            CPU,
            CUDA
        };

        template <typename T>
        TensorN::Tensor<T> randn(std::vector<size_t> shape, float stddev, std::mt19937 &g)
        {
            TensorN::Tensor<T> t(shape);
            std::normal_distribution<float> d(0.f, stddev);
            for (size_t i = 0; i < t.size(); ++i) t.raw_data()[i] = T(d(g));
            return t;
        }
        template <typename T>
        TensorN::Tensor<T> urand(std::vector<size_t> shape, float lo, float hi, std::mt19937 &g)
        {
            TensorN::Tensor<T> t(shape);
            std::uniform_real_distribution<float> d(lo, hi);
            for (size_t i = 0; i < t.size(); ++i) t.raw_data()[i] = T(d(g));
            return t;
        }
        template <typename T>
        TensorN::Tensor<T> filled(std::vector<size_t> shape, float v)
        {
            TensorN::Tensor<T> t(shape);
            t.fill_(T(v)); // reuse TensorN's fill_
            return t;
        }
        template <typename T>
        double max_abs_diff(const TensorN::Tensor<T> &a, const TensorN::Tensor<T> &b)
        {
            if (a.size() != b.size())
                tape_fail("max_abs_diff: size mismatch");
            double m = 0;
            for (size_t i = 0; i < a.size(); ++i)
            {
                const double d = std::fabs((double)a.raw_data()[i] - (double)b.raw_data()[i]);
                if (d > m) m = d;
            }
            return m;
        }
        template <typename T>
        double norm(const TensorN::Tensor<T> &t)
        {
            double s = 0;
            for (size_t i = 0; i < t.size(); ++i)
            {
                const double v = (double)t.raw_data()[i];
                s += v * v;
            }
            return std::sqrt(s);
        }

        // Try to switch a Tape to CUDA. Auto falls back to CPU; CUDA rethrows.
        template <typename T>
        bool select_device(Tape<T> &t, DevicePreference pref, std::string *why = nullptr)
        {
            if (pref == DevicePreference::CPU) return false;
            using Dev = typename Tape<T>::Device;
            try
            {
                t.set_device(Dev::CUDA);
                return true;
            }
            catch (const std::exception &e)
            {
                if (pref == DevicePreference::CUDA) throw;
                if (why) *why = e.what();
                return false;
            }
        }
        inline void host_memory_info(size_t &available, size_t &total)
        {
            available = 0;
            total = 0;
#ifdef _WIN32
            MEMORYSTATUSEX st{};
            st.dwLength = sizeof(st);
            if (GlobalMemoryStatusEx(&st))
            {
                available = (size_t)st.ullAvailPhys;
                total = (size_t)st.ullTotalPhys;
            }
#elif defined(__linux__)
            long pages = sysconf(_SC_AVPHYS_PAGES);
            long ppages = sysconf(_SC_PHYS_PAGES);
            long psize = sysconf(_SC_PAGESIZE);
            if (pages > 0 && psize > 0) available = (size_t)pages * (size_t)psize;
            if (ppages > 0 && psize > 0) total = (size_t)ppages * (size_t)psize;
#else
            (void)available;
            (void)total;
#endif
        }

        inline std::string device_string(bool cuda)
        {
            if (cuda)
            {
                auto &b = cuda_be::backend();
                return "CUDA (sm " + std::to_string(b.sm_major()) + "." +
                       std::to_string(b.sm_minor()) + ")";
            }
            return "CPU (" + std::to_string(Tape<float>::cpu_threads()) + " threads)";
        }

        inline bool has_flag(int argc, char **argv, const char *f)
        {
            for (int i = 1; i < argc; ++i)
                if (std::string(argv[i]) == f) return true;
            return false;
        }
        inline std::string str_arg(int argc, char **argv, const char *f, std::string def)
        {
            for (int i = 1; i + 1 < argc; ++i)
                if (std::string(argv[i]) == f) return argv[i + 1];
            return def;
        }
        inline int int_arg(int argc, char **argv, const char *f, int def)
        {
            for (int i = 1; i + 1 < argc; ++i)
                if (std::string(argv[i]) == f) return std::atoi(argv[i + 1]);
            return def;
        }
    } // namespace util

    // safetensors I/O — backed by the TensorN/core/HF implementation
    // (multi-dtype, metadata, sharding).  These are thin Tape-facing wrappers.
    namespace io
    {
        using TensorList = std::vector<std::pair<std::string, TensorN::Tensor<float>>>;

        inline void save_safetensors(const std::string &path, const TensorList &tensors,
                                     std::unordered_map<std::string, std::string> meta = {})
        {
            TensorN::save_safetensors_multi(tensors, path, meta);
        }
        template <typename T = float>
        std::unordered_map<std::string, TensorN::Tensor<T>> load_safetensors(const std::string &path)
        {
            return TensorN::load_safetensors_multi<T>(path);
        }

        class SafeTensorsWriter
        {
        public:
            void add(const std::string &name, const TensorN::Tensor<float> &t)
            {
                entries_.emplace_back(name, t.shallow_copy());
            }
            void add_f32(const std::string &name, const float *data, std::vector<uint64_t> shape)
            {
                std::vector<size_t> sh;
                sh.reserve(shape.size());
                for (auto d : shape) sh.push_back((size_t)d);
                TensorN::Tensor<float> t(sh);
                if (t.size()) std::memcpy(t.raw_data(), data, t.size() * sizeof(float));
                entries_.emplace_back(name, std::move(t));
            }
            // Free-form metadata stored in the safetensors header next to the
            // tensors.  A self-describing checkpoint keeps its architecture
            // JSON here (e.g. "metamodel_config"), so the file alone is enough
            // to rebuild the model — no sidecar config, no CLI flags.
            void meta(const std::string &key, const std::string &value) { meta_[key] = value; }
            void save(const std::string &path)
            {
                TensorN::save_safetensors_multi(entries_, path, meta_);
            }

        private:
            TensorList entries_;
            std::unordered_map<std::string, std::string> meta_{{"format", "pt"}};
        };
    } // namespace io

    // ==================================================================
    // Self-describing model packages (engine automation).
    //   capture() exports the recorded graph + parameters; save() writes
    //   the package; load() rebuilds the graph and allocates every
    //   parameter from the manifest.  This is part of the engine, not an
    //   optional add-on.
    // ==================================================================
    namespace model
    {

    // ------------------------------------------------------------------
    // In-memory description
    // ------------------------------------------------------------------
    struct TensorDesc
    {
        std::string name;
        uint8_t flags = 0;              // bit0: parameter
        std::vector<uint64_t> shape;
        std::vector<float> data;
        bool is_param() const { return (flags & 1u) != 0; }
    };

    struct LayerDesc
    {
        std::string type;               // op<T>::kind
        std::string name;
        std::vector<std::string> in, out;
        std::vector<std::pair<std::string, std::string>> attrs;
        std::vector<int64_t> targets;   // CE targets / index vectors
        bool has_targets = false;

        const std::string *attr(std::string_view key) const
        {
            for (auto &[k, v] : attrs)
                if (k == key) return &v;
            return nullptr;
        }
    };

    struct Spec
    {
        std::vector<std::pair<std::string, std::string>> meta;
        std::vector<TensorDesc> tensors;
        std::vector<LayerDesc> layers;

        const std::string *meta_value(std::string_view key) const
        {
            for (auto &[k, v] : meta)
                if (k == key) return &v;
            return nullptr;
        }
    };

    // ------------------------------------------------------------------
    // Binary I/O (little-endian; x86/ARM64 hosts)
    // ------------------------------------------------------------------
    namespace detail
    {
        inline void put_u8(std::ostream &o, uint8_t v) { o.write((const char *)&v, 1); }
        inline void put_u32(std::ostream &o, uint32_t v) { o.write((const char *)&v, 4); }
        inline void put_u64(std::ostream &o, uint64_t v) { o.write((const char *)&v, 8); }
        inline void put_i64(std::ostream &o, int64_t v) { o.write((const char *)&v, 8); }
        inline void put_str(std::ostream &o, std::string_view s)
        {
            if (s.size() > 0xFFFFFFFFull) tape_fail("model: string too long");
            put_u32(o, (uint32_t)s.size());
            o.write(s.data(), (std::streamsize)s.size());
        }
        inline uint8_t get_u8(std::istream &i)
        {
            uint8_t v;
            i.read((char *)&v, 1);
            if (!i) tape_fail("model: truncated file (u8)");
            return v;
        }
        inline uint32_t get_u32(std::istream &i)
        {
            uint32_t v;
            i.read((char *)&v, 4);
            if (!i) tape_fail("model: truncated file (u32)");
            return v;
        }
        inline uint64_t get_u64(std::istream &i)
        {
            uint64_t v;
            i.read((char *)&v, 8);
            if (!i) tape_fail("model: truncated file (u64)");
            return v;
        }
        inline int64_t get_i64(std::istream &i)
        {
            int64_t v;
            i.read((char *)&v, 8);
            if (!i) tape_fail("model: truncated file (i64)");
            return v;
        }
        inline std::string get_str(std::istream &i)
        {
            const uint32_t n = get_u32(i);
            if (n > (1u << 20)) tape_fail("model: string length unreasonable");
            std::string s(n, '\0');
            if (n) i.read(s.data(), n);
            if (!i) tape_fail("model: truncated file (string)");
            return s;
        }
        inline float get_f32(std::istream &i)
        {
            float v;
            i.read((char *)&v, 4);
            if (!i) tape_fail("model: truncated file (f32)");
            return v;
        }
        inline void put_f32(std::ostream &o, float v) { o.write((const char *)&v, 4); }

        inline std::string join(const std::vector<int64_t> &v)
        {
            std::string s;
            for (size_t i = 0; i < v.size(); ++i)
            {
                if (i) s += ',';
                s += std::to_string(v[i]);
            }
            return s;
        }
        inline std::vector<int64_t> split_i64(std::string_view s)
        {
            std::vector<int64_t> v;
            size_t p = 0;
            while (p < s.size())
            {
                size_t q = s.find(',', p);
                if (q == std::string_view::npos) q = s.size();
                if (q > p) v.push_back(std::stoll(std::string(s.substr(p, q - p))));
                p = q + 1;
            }
            return v;
        }
        inline void put_attr(std::ostream &o, std::string_view k, std::string_view v)
        {
            put_str(o, k);
            put_str(o, v);
        }
        inline std::string attr_or(const LayerDesc &L, std::string_view k, std::string_view def)
        {
            if (const std::string *v = L.attr(k)) return *v;
            return std::string(def);
        }
        inline float attr_f32(const LayerDesc &L, std::string_view k, float def)
        {
            const std::string *v = L.attr(k);
            return v ? std::stof(*v) : def;
        }
        inline int attr_i32(const LayerDesc &L, std::string_view k, int def)
        {
            const std::string *v = L.attr(k);
            return v ? std::stoi(*v) : def;
        }

        // ---- serialise / deserialise the whole package -------------------
        inline void write_spec(std::ostream &o, const Spec &s)
        {
            static constexpr char magic[8] = {'T', 'A', 'P', 'E', 'M', 'D', 'L', '1'};
            o.write(magic, 8);
            put_u32(o, 1); // format version
            put_u32(o, (uint32_t)s.meta.size());
            for (auto &[k, v] : s.meta)
            {
                put_str(o, k);
                put_str(o, v);
            }
            put_u32(o, (uint32_t)s.tensors.size());
            for (auto &t : s.tensors)
            {
                put_str(o, t.name);
                put_u8(o, 0); // dtype: 0 = float32
                put_u8(o, t.flags);
                put_u32(o, (uint32_t)t.shape.size());
                uint64_t count = 1;
                for (auto d : t.shape)
                {
                    put_u64(o, d);
                    count *= d;
                }
                if (count != t.data.size())
                    tape_fail("model: tensor '" + t.name + "' data/shape mismatch");
                put_u64(o, count);
                if (count)
                    o.write((const char *)t.data.data(), (std::streamsize)(count * sizeof(float)));
            }
            put_u32(o, (uint32_t)s.layers.size());
            for (auto &L : s.layers)
            {
                put_str(o, L.type);
                put_str(o, L.name);
                put_u32(o, (uint32_t)L.in.size());
                for (auto &x : L.in) put_str(o, x);
                put_u32(o, (uint32_t)L.out.size());
                for (auto &x : L.out) put_str(o, x);
                put_u32(o, (uint32_t)L.attrs.size());
                for (auto &[k, v] : L.attrs)
                {
                    put_str(o, k);
                    put_str(o, v);
                }
                put_u8(o, L.has_targets ? 1 : 0);
                put_u32(o, (uint32_t)L.targets.size());
                for (auto v : L.targets) put_i64(o, v);
            }
            if (!o) tape_fail("model: write failed");
        }

        inline Spec read_spec(std::istream &in)
        {
            static constexpr char magic[8] = {'T', 'A', 'P', 'E', 'M', 'D', 'L', '1'};
            char got[8];
            in.read(got, 8);
            if (!in || std::memcmp(got, magic, 8) != 0)
                tape_fail("model: bad magic (expected TAPEMDL1)");
            const uint32_t version = get_u32(in);
            if (version != 1) tape_fail("model: unsupported version " + std::to_string(version));
            Spec s;
            const uint32_t nm = get_u32(in);
            for (uint32_t i = 0; i < nm; ++i)
                s.meta.emplace_back(get_str(in), get_str(in));
            const uint32_t nt = get_u32(in);
            if (nt > (1u << 24)) tape_fail("model: tensor count unreasonable");
            for (uint32_t i = 0; i < nt; ++i)
            {
                TensorDesc t;
                t.name = get_str(in);
                const uint8_t dt = get_u8(in);
                if (dt != 0) tape_fail("model: only float32 tensors are supported");
                t.flags = get_u8(in);
                const uint32_t nd = get_u32(in);
                if (nd > 8) tape_fail("model: tensor rank unreasonable");
                uint64_t count = 1;
                for (uint32_t d = 0; d < nd; ++d)
                {
                    const uint64_t v = get_u64(in);
                    t.shape.push_back(v);
                    count *= v;
                }
                const uint64_t n = get_u64(in);
                if (n != count) tape_fail("model: tensor shape/count mismatch");
                if (n > (1ull << 32)) tape_fail("model: tensor too large");
                t.data.resize((size_t)n);
                if (n) in.read((char *)t.data.data(), (std::streamsize)(n * sizeof(float)));
                if (!in) tape_fail("model: truncated tensor data");
                s.tensors.push_back(std::move(t));
            }
            const uint32_t nl = get_u32(in);
            if (nl > (1u << 24)) tape_fail("model: layer count unreasonable");
            for (uint32_t i = 0; i < nl; ++i)
            {
                LayerDesc L;
                L.type = get_str(in);
                L.name = get_str(in);
                const uint32_t ni = get_u32(in);
                for (uint32_t j = 0; j < ni; ++j) L.in.push_back(get_str(in));
                const uint32_t no = get_u32(in);
                for (uint32_t j = 0; j < no; ++j) L.out.push_back(get_str(in));
                const uint32_t na = get_u32(in);
                for (uint32_t j = 0; j < na; ++j) L.attrs.emplace_back(get_str(in), get_str(in));
                L.has_targets = get_u8(in) != 0;
                const uint32_t ntg = get_u32(in);
                for (uint32_t j = 0; j < ntg; ++j) L.targets.push_back(get_i64(in));
                s.layers.push_back(std::move(L));
            }
            return s;
        }
    } // namespace detail

    // ------------------------------------------------------------------
    // capture: export the current Tape graph + parameters
    // ------------------------------------------------------------------
    template <typename T>
    Spec capture(Tape<T> &tp, std::string loss_name = {})
    {
        static_assert(std::is_same_v<T, float>, "model packages are float32");
        tp.sync();
        if (tp.num_ops() == 0) tape_fail("model::capture: empty graph");
        Spec s;
        s.meta = {{"format", "tape-model"}, {"version", "1"}, {"dtype", "f32"}};
        if (loss_name.empty())
            loss_name = tp.ops.at(tp.order.back()).out_names.front();
        s.meta.emplace_back("loss", std::move(loss_name));

        std::vector<std::string> params;
        for (auto &[name, t] : tp.tensors)
            if (tp.is_param(name)) params.push_back(name);
        std::sort(params.begin(), params.end());
        for (auto &name : params)
        {
            auto &t = tp.tensor(name);
            TensorDesc d;
            d.name = name;
            d.flags = 1;
            d.shape = t.shape();
            d.data.assign(t.raw_data(), t.raw_data() + t.size());
            s.tensors.push_back(std::move(d));
        }

        for (auto &opn : tp.order)
        {
            auto &o = tp.ops.at(opn);
            if (o.kind.empty())
                tape_fail("model::capture: op '" + o.name + "' has no semantic kind");
            LayerDesc L;
            L.type = o.kind;
            L.name = o.name;
            L.in = o.in_names;
            L.out = o.out_names;

            if (L.type == "ce_head")
            {
                auto st = std::any_cast<std::shared_ptr<loss::ce_head_state<T>>>(o.cache);
                L.attrs.emplace_back("chunk", std::to_string(st->cfg.chunk));
                L.targets = st->cfg.tgt;
                L.has_targets = true;
            }
            else if (L.type == "linear_ce")
            {
                auto st = std::any_cast<std::shared_ptr<loss::linear_ce_state<T>>>(o.cache);
                L.attrs.emplace_back("chunk", std::to_string(st->cfg.chunk));
                L.targets = st->cfg.tgt;
                L.has_targets = true;
            }
            else if (L.type == "rmsnorm")
            {
                auto p = std::any_cast<std::pair<float, bool>>(o.cache);
                L.attrs.emplace_back("eps", std::to_string(p.first));
                L.attrs.emplace_back("one_plus", p.second ? "1" : "0");
            }
            else if (L.type == "layernorm")
            {
                L.attrs.emplace_back("eps", std::to_string(std::any_cast<float>(o.cache)));
            }
            else if (L.type == "softmax")
            {
                L.attrs.emplace_back("causal", std::to_string(std::any_cast<int>(o.cache)));
            }
            else if (L.type == "scale")
            {
                L.attrs.emplace_back("alpha", std::to_string(std::any_cast<float>(o.cache)));
            }
            else if (L.type == "clamp")
            {
                auto p = std::any_cast<std::pair<float, float>>(o.cache);
                L.attrs.emplace_back("lo", std::to_string(p.first));
                L.attrs.emplace_back("hi", std::to_string(p.second));
            }
            else if (L.type == "permute")
            {
                auto pc = std::any_cast<mm::permute_cache>(o.cache);
                std::vector<int64_t> ax(pc.axes.begin(), pc.axes.end());
                L.attrs.emplace_back("axes", detail::join(ax));
            }
            else if (L.type == "grouped_linear")
            {
                auto g = std::any_cast<mop::grouped_cfg>(o.cache);
                L.attrs.emplace_back("E", std::to_string(g.E));
                L.attrs.emplace_back("nmax", std::to_string(g.nmax));
            }
            s.layers.push_back(std::move(L));
        }
        return s;
    }

    template <typename T>
    void save(const std::string &path, Tape<T> &tp, std::string loss_name = {})
    {
        Spec s = capture(tp, std::move(loss_name));
        std::ofstream o(path, std::ios::binary);
        if (!o) tape_fail("model::save: cannot open " + path);
        detail::write_spec(o, s);
        o.flush();
        if (!o) tape_fail("model::save: write failed for " + path);
    }

    // ------------------------------------------------------------------
    // load: rebuild the graph + allocate parameters
    // ------------------------------------------------------------------
    namespace detail
    {
        template <typename T>
        op<T> build_layer(const LayerDesc &L, const std::vector<int64_t> *target_override)
        {
            const auto &in = L.in;
            const std::string &out = L.out.at(0);
            auto need = [&](size_t n) {
                if (in.size() < n || L.out.empty())
                    tape_fail("model: layer '" + L.name + "' (" + L.type + ") has wrong arity");
            };

            if (L.type == "linear")
            {
                need(2);
                if (in.size() >= 3)
                    return make_linear<T>(L.name, in[0], in[1], in[2], out);
                return make_linear_nobias<T>(L.name, in[0], in[1], out);
            }
            if (L.type == "matmul")
            {
                need(2);
                return make_matmul<T>(L.name, in[0], in[1], out);
            }
            if (L.type == "bias_add")
            {
                need(2);
                return make_bias_add<T>(L.name, in[0], in[1], out);
            }
            if (L.type == "silu") { need(1); auto o = make_silu<T>(L.name, in[0], out); o.kind = "silu"; return o; }
            if (L.type == "relu") { need(1); auto o = make_relu<T>(L.name, in[0], out); o.kind = "relu"; return o; }
            if (L.type == "leaky") { need(1); auto o = make_leaky_relu<T>(L.name, in[0], out); o.kind = "leaky"; return o; }
            if (L.type == "elu") { need(1); auto o = make_elu<T>(L.name, in[0], out); o.kind = "elu"; return o; }
            if (L.type == "phi") { need(1); auto o = make_phi<T>(L.name, in[0], out); o.kind = "phi"; return o; }
            if (L.type == "sigmoid") { need(1); auto o = make_sigmoid<T>(L.name, in[0], out); o.kind = "sigmoid"; return o; }
            if (L.type == "tanh") { need(1); auto o = make_tanh<T>(L.name, in[0], out); o.kind = "tanh"; return o; }
            if (L.type == "gelu") { need(1); auto o = make_gelu<T>(L.name, in[0], out); o.kind = "gelu"; return o; }
            if (L.type == "gelu_tanh") { need(1); auto o = make_gelu_tanh<T>(L.name, in[0], out); o.kind = "gelu_tanh"; return o; }
            if (L.type == "add") { need(2); auto o = make_add<T>(L.name, in[0], in[1], out); o.kind = "add"; return o; }
            if (L.type == "sub") { need(2); auto o = make_sub<T>(L.name, in[0], in[1], out); o.kind = "sub"; return o; }
            if (L.type == "mul") { need(2); auto o = make_mul<T>(L.name, in[0], in[1], out); o.kind = "mul"; return o; }
            if (L.type == "div") { need(2); auto o = make_div<T>(L.name, in[0], in[1], out); o.kind = "div"; return o; }
            if (L.type == "scale")
            {
                need(1);
                auto o = make_scale<T>(L.name, in[0], out, attr_f32(L, "alpha", 1.f));
                o.kind = "scale";
                return o;
            }
            if (L.type == "clamp")
            {
                need(1);
                auto o = make_clamp<T>(L.name, in[0], out, attr_f32(L, "lo", -1.f), attr_f32(L, "hi", 1.f));
                o.kind = "clamp";
                return o;
            }
            if (L.type == "rmsnorm")
            {
                need(2);
                return make_rmsnorm<T>(L.name, in[0], in[1], out,
                                       attr_f32(L, "eps", 1e-6f),
                                       attr_i32(L, "one_plus", 0) != 0);
            }
            if (L.type == "layernorm")
            {
                need(2);
                const float eps = attr_f32(L, "eps", 1e-5f);
                if (in.size() >= 3)
                    return make_layernorm<T>(L.name, in[0], in[1], in[2], out, eps);
                return make_layernorm_nobeta<T>(L.name, in[0], in[1], out, eps);
            }
            if (L.type == "softmax")
            {
                need(1);
                return make_softmax<T>(L.name, in[0], out, attr_i32(L, "causal", -1));
            }
            if (L.type == "transpose")
            {
                need(1);
                return make_transpose<T>(L.name, in[0], out);
            }
            if (L.type == "permute")
            {
                need(1);
                std::vector<size_t> axes;
                for (int64_t a : split_i64(attr_or(L, "axes", "")))
                    axes.push_back((size_t)a);
                return make_permute<T>(L.name, in[0], out, std::move(axes));
            }
            if (L.type == "stack")
            {
                if (in.empty()) tape_fail("model: stack layer has no inputs");
                return make_stack<T>(L.name, in, out);
            }
            if (L.type == "grouped_linear")
            {
                need(2);
                return make_grouped_linear<T>(L.name, in[0], in[1], out,
                                              attr_i32(L, "E", 1), attr_i32(L, "nmax", 1));
            }
            if (L.type == "ce_head")
            {
                need(2);
                const std::vector<int64_t> &tgt = (target_override && !target_override->empty())
                                                      ? *target_override
                                                      : L.targets;
                return make_ce_head<T>(L.name, in[0], in[1], out, tgt,
                                       attr_i32(L, "chunk", 1024));
            }
            if (L.type == "linear_ce")
            {
                need(2);
                const std::vector<int64_t> &tgt = (target_override && !target_override->empty())
                                                      ? *target_override
                                                      : L.targets;
                return make_linear_ce<T>(L.name, in[0], in[1], out, tgt,
                                         attr_i32(L, "chunk", 1024));
            }
            tape_fail("model::load: unsupported layer type '" + L.type + "' (" + L.name + ")");
        }
    } // namespace detail

    // ------------------------------------------------------------------
    // Model<T>: a loaded graph bound to a Tape
    // ------------------------------------------------------------------
    template <typename T>
    class Model
    {
    public:
        Model(Tape<T> &t, std::vector<std::string> params, std::string loss)
            : t_(&t), params_(std::move(params)), loss_(std::move(loss)) {}

        Tape<T> &tape() { return *t_; }
        const std::vector<std::string> &params() const { return params_; }
        const std::string &loss_name() const { return loss_; }

        void set_input(std::string_view name, TensorN::Tensor<T> value)
        {
            t_->set(name, std::move(value));
        }

        Var<T> var(std::string_view name) { return t_->var(name); }

        // Executes the recorded graph (Eager: straight line; Async/Hybrid: pool).
        Var<T> forward()
        {
            t_->forward();
            return t_->var(loss_);
        }

        // Register every loaded parameter with the optimizer; masters share the
        // package storage, so no weight copy is made.
        void attach(typename Tape<T>::Optimizer &opt)
        {
            for (auto &name : params_)
                opt.add(name, t_->tensor(name).shallow_copy());
        }

    private:
        Tape<T> *t_;
        std::vector<std::string> params_;
        std::string loss_;
    };

    template <typename T>
    Model<T> load(const std::string &path, Tape<T> &tp,
                  const std::vector<int64_t> *targets_override = nullptr)
    {
        static_assert(std::is_same_v<T, float>, "model packages are float32");
        std::ifstream in(path, std::ios::binary);
        if (!in) tape_fail("model::load: cannot open " + path);
        Spec s = detail::read_spec(in);

        tp.clear();
        std::vector<std::string> params;
        for (auto &d : s.tensors)
        {
            TensorN::Tensor<T> t(d.shape);
            if (!d.data.empty())
                std::memcpy(t.raw_data(), d.data.data(), d.data.size() * sizeof(float));
            tp.set(d.name, std::move(t));
            if (d.is_param())
            {
                tp.mark_param(d.name);
                params.push_back(d.name);
            }
        }
        for (auto &L : s.layers)
            tp.add(detail::build_layer<T>(L, targets_override));

        std::string loss = s.meta_value("loss") ? *s.meta_value("loss") : std::string{};
        if (loss.empty() && !s.layers.empty())
            loss = s.layers.back().out.front();
        return Model<T>(tp, std::move(params), std::move(loss));
    }
    } // namespace model

} // namespace Tape

// Data-parallel (multi-rank) training: Comm transport + DataParallel step
// driver.  Included after the engine (it builds on Tape<float>::Optimizer) and
// at global scope: the header opens Tape::dist itself.  See docs/data_parallel.md.
#include "parallel/data_parallel.hpp"
#include "parallel/shm_comm.hpp"
#include "parallel/p2p_device_comm.hpp"

// Text / multimodal engine services: native BPE tokenizer, chat template,
// image loading & preprocessing, vision encoder graph builder, mRoPE layout.
// Each header includes ../Tape.hpp itself, so it also works standalone.
#include "text/tokenizer.hpp"
#include "text/chat.hpp"
#include "multimodal/image.hpp"
#include "multimodal/vision.hpp"
#include "multimodal/mrope.hpp"

#endif // __TAPE__H__
