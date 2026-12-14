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
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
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
            std::mutex mu;
            std::condition_variable cv;
            std::condition_variable done_cv;
            std::deque<int> ready;
            std::vector<int> rem;
            std::vector<std::vector<int>> deps;
            std::function<void(int)> body;
            int pending = 0;
            bool done = false;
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
            workers_.reserve(n);
            for (unsigned i = 0; i < n; ++i)
                workers_.emplace_back([this] { loop(); });
        }
        ~DataflowPool()
        {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            for (auto &t : workers_)
                if (t.joinable()) t.join();
        }

        void run(int n,
                 std::vector<int> rem,
                 std::vector<std::vector<int>> deps,
                 std::function<void(int)> body)
        {
            if (n == 0) return;
            if (inline_)
            {
                // Single-thread config: run on the calling thread so kernels can
                // keep their intra-op OpenMP parallel regions.
                std::deque<int> ready;
                for (int i = 0; i < n; ++i)
                    if (rem[i] == 0) ready.push_back(i);
                if (ready.empty())
                    tape_fail("dataflow: dependency cycle (no ready operator)");
                int done = 0;
                while (!ready.empty())
                {
                    const int i = ready.front();
                    ready.pop_front();
                    body(i);
                    ++done;
                    for (int d : deps[i])
                        if (--rem[d] == 0) ready.push_back(d);
                }
                if (done != n)
                    tape_fail("dataflow: unreachable operators (cycle)");
                return;
            }
            auto b = std::make_shared<Batch>();
            b->rem = std::move(rem);
            b->deps = std::move(deps);
            b->body = std::move(body);
            b->pending = n;
            for (int i = 0; i < n; ++i)
                if (b->rem[i] == 0) b->ready.push_back(i);
            if (b->ready.empty())
                tape_fail("dataflow: dependency cycle (no ready operator)");

            {
                std::lock_guard<std::mutex> lk(mu_);
                current_ = b;
            }
            cv_.notify_all();

            {
                std::unique_lock<std::mutex> lk(b->mu);
                b->done_cv.wait(lk, [&] { return b->done; });
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                current_.reset();
            }
            if (b->err) std::rethrow_exception(b->err);
        }

    private:
        void participate(const std::shared_ptr<Batch> &b)
        {
            for (;;)
            {
                int i = -1;
                {
                    std::unique_lock<std::mutex> lk(b->mu);
                    b->cv.wait(lk, [&] { return b->done || !b->ready.empty(); });
                    if (b->done) return;
                    i = b->ready.front();
                    b->ready.pop_front();
                }
                try
                {
                    b->body(i);
                }
                catch (...)
                {
                    std::lock_guard<std::mutex> lk(b->mu);
                    if (!b->err) b->err = std::current_exception();
                    b->done = true;
                    b->cv.notify_all();
                    b->done_cv.notify_all();
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(b->mu);
                    for (int d : b->deps[i])
                        if (--b->rem[d] == 0)
                        {
                            b->ready.push_back(d);
                            b->cv.notify_one();
                        }
                    if (--b->pending == 0)
                    {
                        b->done = true;
                        b->cv.notify_all();
                        b->done_cv.notify_all();
                    }
                }
            }
        }

        void loop()
        {
            for (;;)
            {
                std::shared_ptr<Batch> b;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return stop_ || current_; });
                    if (stop_ && !current_) return;
                    b = current_;
                }
                const bool prev = worker_flag();
                worker_flag() = true; // kernels take the serial fallback here
                participate(b);
                worker_flag() = prev;
            }
        }

        std::vector<std::thread> workers_;
        std::mutex mu_;
        std::condition_variable cv_;
        std::shared_ptr<Batch> current_;
        bool stop_ = false;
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
        const std::string &key() const { return key_; }
        operator std::string() const { return key_; } // pass weights as Var directly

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
            explicit Graph(unsigned threads = 1) : pool(threads) {}

            std::unordered_map<std::string, tensor_t> tensors;
            std::unordered_map<std::string, tensor_t> grads;
            std::unordered_map<std::string, op<T>> ops;
            std::vector<std::string> order; // operator insertion order

            std::unordered_set<std::string> param_names; // names marked as parameters
            std::unordered_map<std::string, tensor_t> bf16_param_cache;
            std::unordered_map<std::string, uint64_t> bf16_param_version;
            std::mutex param_cache_mu;
            uint64_t weight_version = 0;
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
              param_names_(g->param_names), bf16_param_cache_(g->bf16_param_cache),
              bf16_param_version_(g->bf16_param_version), param_cache_mu_(g->param_cache_mu),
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
        // Pull one tensor's device mirror back into the host table.
        void sync_tensor(std::string_view name)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ != Device::CUDA) return;
                auto it = tensors.find(std::string(name));
                if (it != tensors.end())
                    cuda_be::backend().download(
                        cuda_be::Backend::key(g_.get(), "t/", it->first), it->second);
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

        void mark_param(std::string_view name) { param_names_.emplace(name); }
        bool is_param(std::string_view name) const { return param_names_.count(std::string(name)) != 0; }
        // Call after weights change (Optimizer::step does this): drops cached
        // bf16 weight copies so the next forward reloads them.
        void bump_weight_version()
        {
            ++weight_version_;
            std::lock_guard<std::mutex> lk(param_cache_mu_);
            bf16_param_cache_.clear();
            bf16_param_version_.clear();
        }
        uint64_t weight_version() const { return weight_version_; }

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
        void set(std::string_view name, tensor_t t)
        {
            const std::string k(name);
            ensure(name) = std::move(t);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    cuda_be::backend().invalidate(cuda_be::Backend::key(g_.get(), "t/", k));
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
            add(std::move(o));
            if (policy_ == Policy::Eager)
                run_op((int)order.size() - 1);
            return Var<T>(this, &ensure(out), out);
        }

        void run_op(int i) { execute_fw(i); }

        // Run one operator's forward under the current precision policy:
        //   1. materialise bf16-rounded effective inputs (FP32 ops untouched);
        //   2. call the kernel;
        //   3. round bf16-compute outputs to bf16 values.
        void execute_fw(int i)
        {
            auto &o = ops.at(order[(size_t)i]);
            if constexpr (std::is_same_v<T, float>)
            {
                if (cuda_ready() && cuda_be::backend().supports(o))
                {
                    cuda_be::backend().forward(*this, o);
                    return;
                }
                if (cuda_ready())
                    cuda_be::backend().materialize_inputs(*this, o);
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

        // ---------------- operator table ----------------------------------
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
            // Resolve zero-copy operand pointers (references into the store
            // stay valid across rehash because unordered_map is node-based).
            o.in.clear();
            o.out.clear();
            o.in_eff.clear();
            o.scratch_in.clear();
            o.gin.clear();
            o.gout.clear();
            for (auto &s : o.in_names) o.in.push_back(&ensure(s));
            for (auto &s : o.out_names) o.out.push_back(&ensure(s));
            order.push_back(o.name);
            ops.emplace(o.name, std::move(o));
        }

        size_t num_ops() const { return order.size(); }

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
            prepare_backward(seed);
            if (policy_ == Policy::Eager)
            {
                // Reverse insertion order == reverse topological order for a
                // sequentially constructed graph: a plain reverse loop, exactly
                // like hand-written backprop (no scheduler, no locks).
                for (int i = n - 1; i >= 0; --i)
                {
                    auto &o = ops.at(order[(size_t)i]);
                    if (!o.bw) continue;
                    if constexpr (std::is_same_v<T, float>)
                    {
                        if (cuda_ready() && cuda_be::backend().supports(o))
                        {
                            cuda_be::backend().backward(*this, o, &bcfg_);
                            continue;
                        }
                        if (cuda_ready())
                            cuda_be::backend().materialize_grads(*this, o);
                    }
                    auto ctx = o.make_ctx(&bcfg_);
                    o.bw(ctx);
                    mark_cpu_grads(o);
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

                auto ctx = o.make_ctx(&bcfg_);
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
            auto &g = make_grad(name);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    cuda_be::backend().download(
                        cuda_be::Backend::key(g_.get(), "g/", std::string(name)), g);
            return g;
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
        void clear_ops()
        {
            ops.clear();
            order.clear();
            name_counter_ = 0;
            // Drop activations/stale inputs; keep parameters.
            for (auto it = tensors.begin(); it != tensors.end();)
                it = is_param(it->first) ? std::next(it) : tensors.erase(it);
        }
        // Drop everything, including tensors.
        void clear()
        {
            if (device_ == Device::CUDA) cleanup_cuda();
            ops.clear();
            order.clear();
            tensors.clear();
            grads.clear();
            name_counter_ = 0;
            param_names_.clear();
            bf16_param_cache_.clear();
            bf16_param_version_.clear();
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
                    else if (algo == "sgd")
                        step_sgd(lr);
                    else
                        tape_fail("Optimizer: unknown algorithm '" + algo + "'");
                }
                ++t_;
                tape_.bump_weight_version();
            }

            uint64_t steps() const { return t_; }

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
                            if (p.m.size() == 0)
                            {
                                p.m = tensor_t(p.master.shape());
                                p.v = tensor_t(p.master.shape());
                                zero_(p.m);
                                zero_(p.v);
                            }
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
                    tensor_t &g = git->second;
                    if (g.size() != p.master.size()) continue;
                    if (p.m.size() == 0)
                    {
                        p.m = tensor_t(p.master.shape());
                        p.v = tensor_t(p.master.shape());
                        zero_(p.m);
                        zero_(p.v);
                    }
                    T *w = p.master.raw_data();
                    T *m = p.m.raw_data();
                    T *v = p.v.raw_data();
                    const T *gp = g.raw_data();
                    const size_t nn = g.size();
#pragma omp parallel for simd if (omp_ok()) schedule(static)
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
        };

    private:
        void init_threads() { set_cpu_threads(cpu_threads()); }

        std::string prepare_backward(std::string_view seed)
        {
            // Reuse gradient buffers across backward passes: same name/shape =>
            // same storage. Only shapes that changed are reallocated.
            for (auto &name : order)
            {
                auto &o = ops.at(name);
                for (auto &s : o.in_names) make_grad(s);
                for (auto &s : o.out_names) make_grad(s);
            }
            // Micro-batch accumulation keeps parameter gradients across backward
            // calls; every non-parameter (intermediate) buffer is still zeroed so
            // a replayed backward does not double-count upstream activations.
            if (!bcfg_.accumulate)
            {
                for (auto &kv : grads) zero_(kv.second);
            }
            else
            {
                for (auto &kv : grads)
                    if (!is_param(kv.first)) zero_(kv.second);
            }
            // Resolve gin/gout pointers (after any reallocation above).
            for (auto &name : order)
            {
                auto &o = ops.at(name);
                o.gin.clear();
                o.gout.clear();
                for (auto &s : o.in_names) o.gin.push_back(&grads.at(s));
                for (auto &s : o.out_names) o.gout.push_back(&grads.at(s));
            }
            // Seed the upstream gradient. accum_scale is the single global loss
            // multiplier; CE/aux losses apply ce_scale/aux_scale lazily via bcfg.
            std::string seed_s = seed.empty() ? ops.at(order.back()).out_names.front() : std::string(seed);
            auto it = grads.find(seed_s);
            if (it == grads.end()) tape_fail("backward seed not found: " + seed_s);
            const T s = from_num<T>(bcfg_.accum_scale);
            std::fill(it->second.raw_data(), it->second.raw_data() + it->second.size(), s);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    cuda_be::backend().begin_backward(*this, seed_s, bcfg_);
            return seed_s;
        }

        tensor_t &make_grad(std::string_view name)
        {
            std::string key(name);
            auto tit = tensors.find(key);
            if (tit == tensors.end()) tape_fail("gradient references unknown tensor: " + key);
            auto git = grads.find(key);
            if (git != grads.end())
            {
                if (git->second.shape() == tit->second.shape())
                    return git->second;
                git->second = tensor_t(tit->second.shape());
                zero_(git->second);
                return git->second;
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
            const size_t n = o.in.size();
            o.in_eff.resize(n);
            o.scratch_in.resize(n);
            for (size_t j = 0; j < n; ++j)
            {
                const std::string &nm = o.in_names[j];
                if (is_param(nm))
                {
                    // Versioned bf16 copy of a parameter (shared across ops).
                    std::lock_guard<std::mutex> lk(param_cache_mu_);
                    tensor_t &ent = bf16_param_cache_[nm];
                    uint64_t &ver = bf16_param_version_[nm];
                    if (ver != weight_version_ || ent.shape() != o.in[j]->shape() ||
                        ent.size() != o.in[j]->size())
                    {
                        ent = make_rounded(*o.in[j]);
                        ver = weight_version_;
                    }
                    o.in_eff[j] = &ent;
                }
                else
                {
                    o.scratch_in[j] = make_rounded(*o.in[j]);
                    o.in_eff[j] = &o.scratch_in[j];
                }
            }
        }

        void forward_cpu(op<T> &o)
        {
            prepare_inputs(o);
            auto ctx = o.make_ctx(&bcfg_);
            o.fw(ctx);
            if (bf16_autocast() && dtype_rank(o.compute_dtype) <= dtype_rank(dtype_t::BFloat16))
                for (auto *out : o.out) round_inplace(*out);
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    for (auto &n : o.out_names)
                        cuda_be::backend().invalidate(cuda_be::Backend::key(g_.get(), "t/", n));
        }

        // A CPU kernel accumulated into host gradients; the device mirror (if
        // any) is now stale and must be re-uploaded when a GPU op needs it.
        void mark_cpu_grads(op<T> &o)
        {
            if constexpr (std::is_same_v<T, float>)
                if (device_ == Device::CUDA)
                    for (auto &n : o.in_names)
                        cuda_be::backend().invalidate(cuda_be::Backend::key(g_.get(), "g/", n));
        }

        void maybe_download(const std::string &name, tensor_t &t)
        {
            if constexpr (std::is_same_v<T, float>)
            {
                if (device_ != Device::CUDA) return;
                cuda_be::backend().download(cuda_be::Backend::key(g_.get(), "t/", name), t);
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
        std::unordered_map<std::string, tensor_t> &bf16_param_cache_;
        std::unordered_map<std::string, uint64_t> &bf16_param_version_;
        std::mutex &param_cache_mu_;
        uint64_t &weight_version_;
        size_t &name_counter_;
        Precision &precision_;
        BackwardConfig &bcfg_;
        DataflowPool &pool_;
        std::mutex &hybrid_mu_;
        Device &device_;

        std::shared_ptr<Graph> g_;
        Policy policy_ = Policy::Eager;
    };

    // ======================================================================
    // Compile-time graph:  static_graph<T, node<"out", tag, "in0", "in1">...>
    //
    //   using net = static_graph<float,
    //       node<"h",  tags::linear, "x", "W", "b">,
    //       node<"y",  tags::silu,   "h">>;
    //   net::forward(tape);   // unrolled; tag::fw<T> selected at compile time
    // ======================================================================
    template <cstr Name, typename Tag, cstr... Ins>
    struct node
    {
        static constexpr auto name = Name;
        static constexpr std::size_t n_inputs = sizeof...(Ins);
        static constexpr std::array<std::string_view, sizeof...(Ins)> inputs{ Ins.sv()... };
        using tag = Tag;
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
    } // namespace tags

    template <typename T, typename... Nodes>
    class static_graph
    {
        static_assert(sizeof...(Nodes) > 0, "static_graph needs at least one node");

        template <typename Node>
        static consteval std::vector<std::string_view> collect_ins()
        {
            std::vector<std::string_view> v;
            for (std::size_t k = 0; k < Node::n_inputs; ++k)
                v.push_back(Node::inputs[k]);
            return v;
        }

        static consteval bool valid_order()
        {
            std::array<std::string_view, sizeof...(Nodes)> names{Nodes::name.sv()...};
            std::array<std::vector<std::string_view>, sizeof...(Nodes)> ins{collect_ins<Nodes>()...};
            for (std::size_t i = 0; i < names.size(); ++i)
                for (auto in : ins[i])
                    for (std::size_t j = 0; j < names.size(); ++j)
                        if (names[j] == in && j > i)
                            return false; // consumed before produced
            for (std::size_t i = 0; i < names.size(); ++i)
                for (std::size_t j = i + 1; j < names.size(); ++j)
                    if (names[i] == names[j])
                        return false; // duplicate producer
            return true;
        }

        template <std::size_t I, std::size_t... K>
        static void node_fw(Tape<T> &t, std::array<std::any, sizeof...(Nodes)> &caches,
                            std::index_sequence<K...>)
        {
            using Node = std::tuple_element_t<I, std::tuple<Nodes...>>;
            std::array<TensorN::Tensor<T> *, sizeof...(K)> in{&t.ensure(Node::inputs[K])...};
            TensorN::Tensor<T> *out = &t.ensure(Node::name);
            ExecContext<T> ctx{std::span<TensorN::Tensor<T> *>(in.data(), in.size()),
                               std::span<TensorN::Tensor<T> *>(&out, 1),
                               {},
                               {},
                               &caches[I]};
            Node::tag::template fw<T>(ctx);
        }

        template <std::size_t I = 0>
        static void run_fw(Tape<T> &t, std::array<std::any, sizeof...(Nodes)> &caches)
        {
            if constexpr (I < sizeof...(Nodes))
            {
                using Node = std::tuple_element_t<I, std::tuple<Nodes...>>;
                node_fw<I>(t, caches, std::make_index_sequence<Node::n_inputs>{});
                run_fw<I + 1>(t, caches);
            }
        }

        template <std::size_t I, std::size_t... K>
        static void node_bw(Tape<T> &t, std::array<std::any, sizeof...(Nodes)> &caches,
                            std::index_sequence<K...>)
        {
            using Node = std::tuple_element_t<I, std::tuple<Nodes...>>;
            std::array<TensorN::Tensor<T> *, sizeof...(K)> in{&t.tensor(Node::inputs[K])...};
            std::array<TensorN::Tensor<T> *, sizeof...(K)> gin{&t.grad(Node::inputs[K])...};
            TensorN::Tensor<T> *out = &t.tensor(Node::name);
            TensorN::Tensor<T> *gout = &t.grad(Node::name);
            ExecContext<T> ctx{std::span<TensorN::Tensor<T> *>(in.data(), in.size()),
                               std::span<TensorN::Tensor<T> *>(&out, 1),
                               std::span<TensorN::Tensor<T> *>(gin.data(), gin.size()),
                               std::span<TensorN::Tensor<T> *>(&gout, 1),
                               &caches[I]};
            Node::tag::template bw<T>(ctx);
        }

        template <int I>
        static void run_bw(Tape<T> &t, std::array<std::any, sizeof...(Nodes)> &caches)
        {
            if constexpr (I >= 0)
            {
                using Node = std::tuple_element_t<(std::size_t)I, std::tuple<Nodes...>>;
                node_bw<(std::size_t)I>(t, caches, std::make_index_sequence<Node::n_inputs>{});
                run_bw<I - 1>(t, caches);
            }
        }

    public:
        static_assert(valid_order(), "static_graph: an input is consumed before it is produced, "
                                     "or two nodes share a name");

        std::array<std::any, sizeof...(Nodes)> caches;

        void forward(Tape<T> &t) { run_fw(t, caches); }

        // Seeds the last node's output gradient with 1 and runs the reverse
        // unrolled graph. Cached forward state (softmax P, permute strides, ...)
        // is reused from the matching forward().
        void backward(Tape<T> &t, std::string_view seed = {})
        {
            for (auto &n : all_names())
                t.grad(n) = TensorN::Tensor<T>(t.tensor(n).shape());

            std::string s = seed.empty()
                                ? std::string(std::tuple_element_t<sizeof...(Nodes) - 1,
                                                std::tuple<Nodes...>>::name.sv())
                                : std::string(seed);
            auto &g = t.grad(s);
            std::fill(g.raw_data(), g.raw_data() + g.size(), T(1));
            run_bw<(int)sizeof...(Nodes) - 1>(t, caches);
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
            v.emplace_back(Node::name.sv());
            for (auto &s : Node::inputs) v.emplace_back(s);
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
        template <typename T>
        Var<T> fcda(Var<T> q, Var<T> k, Var<T> v, Var<T> b, Var<T> w, Var<T> alpha,
                    Var<T> s, Var<T> gamma, int B, int H, int L, int Dk, int Dv, int G = 1)
        {
            auto &tp = q.tape();
            auto out = tp.fresh_name("fcda");
            return tp.run(make_fcda<T>(out + "/op", q.key(), k.key(), v.key(), b.key(), w.key(),
                                       alpha.key(), s.key(), gamma.key(), out, B, H, L, Dk, Dv, G));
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

#endif // __TAPE__H__
