#ifndef __TAPE_OPS_CUDA_H__
#define __TAPE_OPS_CUDA_H__
// ============================================================================
// ops/cuda.hpp — native CUDA execution backend (statically linked).
//
// Design notes
// ------------
// * CUDA kernels live in ops/cuda_kernels.cu and are compiled by nvcc at build
//   time.  The host side links CUDA::cudart and CUDA::cublas directly: there is
//   no NVRTC runtime compilation and no LoadLibrary/dlopen of the CUDA runtime.
// * Tensors remain host-resident (TensorN); the backend keeps lazily
//   synchronised device mirrors keyed by (tape, namespace, tensor name).
//   Kernels are launched asynchronously on one non-blocking stream; host reads
//   (`Tape::tensor`, CPU fallback operators) pull the mirror back on demand.
// * BF16 compute follows the CPU autocast contract exactly: effective inputs
//   are rounded to bf16 values (versioned cache for parameters), GEMMs run in
//   FP32, and BF16-tagged outputs are rounded again.  Master weights and
//   gradients stay FP32.
// * OpenMP cooperation: the backend only launches work; CPU operators in the
//   hybrid dataflow policy keep their intra-op OpenMP regions.  Transfers and
//   launches are serialised by a mutex (the GPU stream still overlaps them
//   with CPU work).
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include "cuda_launch.hpp"
#include "cuda_ops_launch.hpp"
#include "cuda_hippo_replay_launch.hpp"
#include "cuda_meta_launch.hpp"
#include "cuda_pdl.cuh"

// Compile-time limit for cached CUDA Graph executables.  With a static forward
// plan / fixed routing shapes the number of distinct backward graphs is known
// from the build configuration (train/eval x precision x accumulate variants),
// so the bound is fixed at compile time instead of growing dynamically.
#ifndef TAPE_CUDA_GRAPH_CACHE_CAP
#define TAPE_CUDA_GRAPH_CACHE_CAP 16
#endif

namespace Tape
{
    namespace cuda_be
    {
        using tensor_f = TensorN::Tensor<float>;

        // Device pointers are kept as integer-typed handles internally (the
        // host code does byte-offset arithmetic on weight tiles); the runtime
        // and launcher boundary converts them back to typed pointers.
        using CUdeviceptr = unsigned long long;

        inline float *fp(CUdeviceptr p) noexcept { return reinterpret_cast<float *>(p); }
        inline const float *cfp(CUdeviceptr p) noexcept { return reinterpret_cast<const float *>(p); }
        inline void *vp(CUdeviceptr p) noexcept { return reinterpret_cast<void *>(p); }
        inline const int64_t *i64p(CUdeviceptr p) noexcept
        {
            return reinterpret_cast<const int64_t *>(p);
        }

        inline const char *i32p(CUdeviceptr p) noexcept
        {
            return reinterpret_cast<const char *>(p);
        }
        inline const int *i32v(CUdeviceptr p) noexcept
        {
            return reinterpret_cast<const int *>(p);
        }

        // Group MoA token selections by expert on the host.  The router
        // already emitted idx[N*K] (expert per top-k slot) and w[N*K]
        // (renormalised weights); packing them into expert-major order lets
        // the sparse path run only the active expert GEMMs.
        inline void build_moa_groups(const std::vector<int> &idx,
                                     const std::vector<float> &w, int N, int E, int K,
                                     std::vector<int> &off, std::vector<int> &rows,
                                     std::vector<float> &wts)
        {
            off.assign((size_t)E + 1, 0);
            const int nk = N * K;
            for (int i = 0; i < nk; ++i) off[(size_t)idx[(size_t)i] + 1]++;
            for (int e = 0; e < E; ++e) off[(size_t)e + 1] += off[(size_t)e];
            rows.resize((size_t)nk);
            wts.resize((size_t)nk);
            std::vector<int> cur = off;
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                {
                    const size_t i = (size_t)n * K + k;
                    const int e = idx[i];
                    const int pos = cur[(size_t)e]++;
                    rows[(size_t)pos] = n;
                    wts[(size_t)pos] = w[i];
                }
        }

        // ------------------------------------------------------------------
        // Backend
        // ------------------------------------------------------------------
        class Backend
        {
            struct LtEntry
            {
                cublasLtMatmulDesc_t desc = nullptr;
                cublasLtMatrixLayout_t A = nullptr, B = nullptr, C = nullptr;
                cublasLtMatmulAlgo_t algo{};
                bool ok = false;
            };
            struct AuxI64
            {
                CUdeviceptr d = 0;
                size_t n = 0, cap = 0;
                std::vector<int64_t> host;
            };
            struct AuxF32
            {
                CUdeviceptr d = 0;
                size_t n = 0, cap = 0;
                std::vector<float> host;
            };

        public:
            struct DevEntry
            {
                CUdeviceptr d = 0;
                size_t bytes = 0;    // current logical bytes used
                size_t cap = 0;      // allocated capacity (>= bytes, 256B aligned)
                bool dev = false;    // device mirror current
                bool host = true;    // host mirror current
                bool rounded = false; // values are bf16-rounded
                bool persistent = false; // Tape-owned weight/grad/optimizer storage
            };
            struct GraphEntry
            {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                uint64_t mem_gen = 0;
                std::vector<std::pair<std::string, CUdeviceptr>> ptrs;
            };

            bool ok() const { return ok_; }
            const std::string &error() const { return err_; }
            int sm_major() const { return major_; }
            int sm_minor() const { return minor_; }
            int device_index() const { return device_index_; }
            cudaStream_t stream() const { return stream_; }
            size_t peak_bytes() const { return peak_; }
            size_t current_bytes() const { return cur_; }

            bool init()
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (tried_) return ok_;
                tried_ = true;
                auto fail = [&](const std::string &e) { err_ = e; ok_ = false; return false; };
                int count = 0;
                cudaError_t ce = cudaGetDeviceCount(&count);
                if (ce != cudaSuccess) return fail(std::string("cudaGetDeviceCount: ") + cudaGetErrorString(ce));
                if (count <= 0) return fail("no CUDA device");
                int dev = 0;
                if (const char *td = std::getenv("TAPE_CUDA_DEVICE"))
                {
                    char *end = nullptr;
                    long v = std::strtol(td, &end, 10);
                    if (!end || end == td || v < 0 || v >= count)
                        return fail(std::string("TAPE_CUDA_DEVICE invalid: ") + td);
                    dev = (int)v;
                }
                device_index_ = dev;
                ce = cudaSetDevice(dev);
                if (ce != cudaSuccess) return fail(std::string("cudaSetDevice: ") + cudaGetErrorString(ce));
                cudaDeviceProp prop{};
                ce = cudaGetDeviceProperties(&prop, dev);
                if (ce != cudaSuccess) return fail(std::string("cudaGetDeviceProperties: ") + cudaGetErrorString(ce));
                major_ = prop.major;
                minor_ = prop.minor;
                ce = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
                if (ce != cudaSuccess) return fail(std::string("cudaStreamCreateWithFlags: ") + cudaGetErrorString(ce));
                cublasStatus_t bs = cublasCreate(&blas_handle_);
                if (bs != CUBLAS_STATUS_SUCCESS) return fail("cublasCreate failed");
                bs = cublasSetStream(blas_handle_, stream_);
                if (bs != CUBLAS_STATUS_SUCCESS) return fail("cublasSetStream failed");
                if (cublasLtCreate(&lt_handle_) != CUBLAS_STATUS_SUCCESS)
                {
                    lt_handle_ = nullptr;
                }
                else
                {
                    lt_ws_bytes_ = (size_t)16 << 20;
                    if (cudaMalloc(&lt_ws_, lt_ws_bytes_) != cudaSuccess)
                    {
                        lt_ws_ = nullptr;
                        lt_ws_bytes_ = 0;
                    }
                    if (cublasLtMatmulPreferenceCreate(&lt_pref_) != CUBLAS_STATUS_SUCCESS)
                        lt_pref_ = nullptr;
                    else if (lt_ws_bytes_)
                        cublasLtMatmulPreferenceSetAttribute(
                            lt_pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            &lt_ws_bytes_, sizeof(lt_ws_bytes_));
                }
                if (const char *g = std::getenv("TAPE_CUDA_GRAPH"))
                    graph_enabled_ = !(g[0] == '0' || g[0] == 'n' || g[0] == 'N');
                else
                    graph_enabled_ = true;
                // TF32 (10-bit-mantissa tensor-core math) is opt-in: it moves
                // GEMM results by ~1e-3 relative, which would silently break
                // CPU-vs-GPU parity and make results depend on cuBLAS'
                // per-architecture kernel heuristics.  TAPE_TF32=1 opts in.
                if (const char *t32 = std::getenv("TAPE_TF32"))
                    tf32_ = (t32[0] == '1' || t32[0] == 'y' || t32[0] == 'Y');
                else
                    tf32_ = false;
                ok_ = true;
                return true;
            }

            void sync()
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ok_) cudaStreamSynchronize(stream_);
            }

            // ---- CUDA Graph / preallocated backward graph ----------------
            bool graphs_enabled() const { return ok_ && graph_enabled_; }

            // Refresh host-owned index/target vectors into their device slots
            // outside of any capture/replay so a captured graph always reads
            // the current step's data through stable device pointers.
            template <typename TapeT>
            void preupload_dynamic(TapeT &tp, op<float> &o)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                if (op_kind_id(o) == (uint16_t)OK::embedding || op_kind_id(o) == (uint16_t)OK::gather || op_kind_id(o) == (uint16_t)OK::take_col)
                {
                    const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                    const bool row_table = op_kind_id(o) != (uint16_t)OK::take_col;
                    idx_dev(key(&tp, "idx/", o.name), ids,
                            row_table ? o.in[0]->shape()[0] : (size_t)0,
                            op_kind_id(o) == (uint16_t)OK::embedding ? "embedding" : "gather");
                }
                else if (op_kind_id(o) == (uint16_t)OK::scatter)
                {
                    const auto &cf = std::any_cast<const emb::scatter_cfg &>(o.cache);
                    idx_dev(key(&tp, "idx/", o.name), cf.idx);
                }
                else if (op_kind_id(o) == (uint16_t)OK::router_balance)
                {
                    const auto &cf = std::any_cast<const rt::router_balance_cfg &>(o.cache);
                    const int G = (int)cf.target.size();
                    const std::string ak = key(&tp, "rb/", o.name);
                    slot(ak + "/target", (size_t)G * sizeof(float));
                    slot(ak + "/hw", (size_t)G * sizeof(float));
                }
            }

            static uint64_t sig_hash(const std::string &s)
            {
                uint64_t h = 1469598103934665603ull;
                for (unsigned char c : s)
                {
                    h ^= c;
                    h *= 1099511628211ull;
                }
                return h;
            }
            bool graph_ptrs_valid(const GraphEntry &ge) const
            {
                for (auto &kv : ge.ptrs)
                {
                    auto iit = idxs_.find(kv.first);
                    if (iit != idxs_.end())
                    {
                        if (iit->second.d != kv.second) return false;
                        continue;
                    }
                    auto dit = devs_.find(kv.first);
                    if (dit != devs_.end())
                    {
                        if (dit->second.d != kv.second) return false;
                        continue;
                    }
                    return false;
                }
                return true;
            }
            bool graph_can_replay(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = graphs_.find(sig);
                if (it == graphs_.end()) return false;
                if (!it->second.exec || !graph_ptrs_valid(it->second))
                {
                    if (it->second.exec) cudaGraphExecDestroy(it->second.exec);
                    if (it->second.graph) cudaGraphDestroy(it->second.graph);
                    graphs_.erase(it);
                    return false;
                }
                return true;
            }
            bool graph_was_seen(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                const uint64_t h = sig_hash(sig);
                return graph_seen_.count(h) != 0 && graph_failed_.count(h) == 0;
            }
            void graph_mark_seen(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (graph_seen_.size() < 4096) graph_seen_.insert(sig_hash(sig));
            }
            void graph_mark_failed(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                graph_failed_.insert(sig_hash(sig));
                ++graph_failures_;
            }
            // Returns true when this signature should stop being retried.
            bool graph_note_capture_error(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                int &n = graph_fail_attempts_[sig_hash(sig)];
                ++n;
                ++graph_failures_;
                if (n >= 2) graph_failed_.insert(sig_hash(sig));
                return n >= 2;
            }
            std::string graph_report()
            {
                std::lock_guard<std::mutex> lk(mu_);
                char b[192];
                std::snprintf(b, sizeof b,
                              "cuda graph: %zu captured, %zu replayed, %zu failed (cached %zu)",
                              graph_captures_, graph_launches_, graph_failures_,
                              graphs_.size());
                return b;
            }

            // ---- memory accounting ----------------------------------------
            bool memory_info(size_t &free_bytes, size_t &total_bytes)
            {
                size_t f = 0, t = 0;
                cudaError_t e = cudaMemGetInfo(&f, &t);
                if (e != cudaSuccess)
                {
                    cudaGetLastError();
                    return false;
                }
                free_bytes = f;
                total_bytes = t;
                if (t) total_vram_ = t;
                return true;
            }
            // Drop device slots / index buffers / graph entries that do not
            // belong to the current graph (used when routing changes shape so
            // stale topology buffers do not accumulate across steps).
            template <typename TapeT>
            void trim(TapeT &tp, const std::unordered_set<std::string> &tensor_names,
                      const std::unordered_set<std::string> &op_names)
            {
                auto is_live_op = [&](const std::string &tail) -> bool {
                    if (op_names.count(tail)) return true;
                    for (auto &n : op_names)
                        if (tail.size() > n.size() && tail.compare(0, n.size(), n) == 0 &&
                            tail[n.size()] == '/')
                            return true;
                    return false;
                };
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                const std::string pre = prefix(&tp);
                std::vector<std::string> victims;
                for (auto &kv : devs_)
                {
                    if (kv.second.persistent) continue;
                    const std::string &k = kv.first;
                    if (k.rfind(pre, 0) != 0) continue;
                    const std::string rest = k.substr(pre.size());
                    bool keep = true;
                    if (rest.rfind("t/", 0) == 0 || rest.rfind("g/", 0) == 0 ||
                        rest.rfind("w/", 0) == 0 || rest.rfind("r/", 0) == 0)
                        keep = tensor_names.count(rest.substr(2)) != 0;
                    else if (rest.rfind("m/", 0) == 0 || rest.rfind("v/", 0) == 0)
                        keep = tensor_names.count(rest.substr(2)) != 0;
                    else if (rest.rfind("idx/", 0) == 0)
                        keep = op_names.count(rest.substr(4)) != 0;
                    else if (rest.rfind("fc/", 0) == 0 || rest.rfind("moa/", 0) == 0 ||
                             rest.rfind("lce/", 0) == 0 || rest.rfind("ce/", 0) == 0 ||
                             rest.rfind("rb/", 0) == 0)
                    {
                        const size_t slash = rest.find('/');
                        keep = slash != std::string::npos && is_live_op(rest.substr(slash + 1));
                    }
                    if (!keep) victims.push_back(k);
                }
                std::vector<std::string> idx_victims;
                for (auto &kv : idxs_)
                {
                    const std::string &k = kv.first;
                    if (k.rfind(pre, 0) != 0) continue;
                    const std::string rest = k.substr(pre.size());
                    if (rest.rfind("idx/", 0) == 0 && !op_names.count(rest.substr(4)))
                        idx_victims.push_back(k);
                }
                if (victims.empty() && idx_victims.empty()) return;
                if (std::getenv("MM_ALLOC_TRACE"))
                {
                    size_t fb = 0;
                    for (auto &k : victims) { auto it = devs_.find(k); if (it != devs_.end()) fb += it->second.bytes; }
                    std::fprintf(stderr, "[alloc] trim free %zu dev slots %.1f MB, %zu idx slots\n", victims.size(), (double)fb/1048576.0, idx_victims.size());
                }
                cudaStreamSynchronize(stream_);
                for (auto &k : victims)
                {
                    auto it = devs_.find(k);
                    if (it == devs_.end()) continue;
                    if (it->second.d)
                    {
                        free_raw(it->second.d, it->second.cap);
                        cur_ -= it->second.cap;
                    }
                    devs_.erase(it);
                }
                for (auto &k : idx_victims)
                {
                    auto it = idxs_.find(k);
                    if (it == idxs_.end()) continue;
                    if (it->second.d)
                    {
                        free_raw(it->second.d, it->second.cap * sizeof(int64_t));
                        cur_ -= it->second.cap * sizeof(int64_t);
                    }
                    idxs_.erase(it);
                }
                for (auto it = ce_.begin(); it != ce_.end();)
                    if (it->first.rfind(pre, 0) == 0)
                    {
                        const std::string rest = it->first.substr(pre.size());
                        if (rest.rfind("ce/", 0) == 0 && !is_live_op(rest.substr(3)))
                            it = ce_.erase(it);
                        else ++it;
                    }
                    else ++it;
                // Graphs whose slots were freed fail graph_ptrs_valid on replay
                // and are evicted then; unaffected routing partitions stay cached.
            }

            size_t device_bytes_of(const void *owner)
            {
                std::lock_guard<std::mutex> lk(mu_);
                const std::string pre = prefix(owner);
                size_t total = 0;
                for (auto &kv : devs_)
                    if (kv.first.rfind(pre, 0) == 0) total += kv.second.bytes;
                for (auto &kv : idxs_)
                    if (kv.first.rfind(pre, 0) == 0) total += kv.second.n * sizeof(int64_t);
                return total;
            }

            bool graph_begin_capture()
            {
                std::lock_guard<std::mutex> lk(mu_);
                capturing_ = false;
                capture_ok_ = false;
                capture_ptrs_.clear();
                if (!ok_) return false;
                cudaStreamSynchronize(stream_);
                saved_pdl_ = tape_pdl_enabled;
                tape_pdl_enabled = 0; // plain launches inside stream capture
                cudaError_t e = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
                if (e != cudaSuccess)
                {
                    tape_pdl_enabled = saved_pdl_;
                    cudaGetLastError();
                    return false;
                }
                capturing_ = true;
                capture_ok_ = true;
                ++capture_depth_;
                return true;
            }
            bool graph_end_capture(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!capturing_)
                {
                    tape_pdl_enabled = saved_pdl_;
                    return false;
                }
                capturing_ = false;
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(stream_, &g);
                tape_pdl_enabled = saved_pdl_;
                if (!capture_ok_ || e != cudaSuccess || !g)
                {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    return false;
                }
                cudaGraphExec_t exec = nullptr;
                e = cudaGraphInstantiate(&exec, g, 0);
                if (e != cudaSuccess || !exec)
                {
                    cudaGraphDestroy(g);
                    cudaGetLastError();
                    return false;
                }
                auto old = graphs_.find(sig);
                if (old != graphs_.end())
                {
                    if (old->second.exec) cudaGraphExecDestroy(old->second.exec);
                    if (old->second.graph) cudaGraphDestroy(old->second.graph);
                    graphs_.erase(old);
                }
                // Bound cached graph executables; routing partitions that recur
                // stay hot while one-off partitions are evicted.
                static constexpr size_t kGraphCacheCap = TAPE_CUDA_GRAPH_CACHE_CAP;
                while (graphs_.size() >= kGraphCacheCap)
                {
                    auto ev = graphs_.begin();
                    if (ev->second.exec) cudaGraphExecDestroy(ev->second.exec);
                    if (ev->second.graph) cudaGraphDestroy(ev->second.graph);
                    graphs_.erase(ev);
                }
                GraphEntry ge;
                ge.graph = g;
                ge.exec = exec;
                ge.mem_gen = mem_gen_;
                ge.ptrs.reserve(capture_ptrs_.size());
                for (auto &kv : capture_ptrs_) ge.ptrs.push_back(kv);
                capture_ptrs_.clear();
                graphs_[sig] = std::move(ge);
                graph_seen_.insert(sig_hash(sig));
                ++graph_captures_;
                if (capture_depth_ > 0) --capture_depth_;
                return true;
            }
            void graph_abort_capture()
            {
                std::lock_guard<std::mutex> lk(mu_);
                capture_ptrs_.clear();
                if (capturing_)
                {
                    cudaGraph_t g = nullptr;
                    cudaStreamEndCapture(stream_, &g);
                    if (g) cudaGraphDestroy(g);
                    capturing_ = false;
                }
                tape_pdl_enabled = saved_pdl_;
                capture_ok_ = false;
                if (capture_depth_ > 0) --capture_depth_;
                cudaGetLastError();
            }
            void graph_launch(const std::string &sig)
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = graphs_.find(sig);
                if (it == graphs_.end() || !it->second.exec ||
                    !graph_ptrs_valid(it->second))
                    tape_fail("CUDA graph: captured backward graph is stale");
                cudaError_t e = cudaGraphLaunch(it->second.exec, stream_);
                if (e != cudaSuccess)
                    tape_fail(std::string("CUDA graph: launch failed (") +
                              cudaGetErrorString(e) + ")");
                ++graph_launches_;
            }

            void release(const void *owner)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                cudaStreamSynchronize(stream_);
                const std::string pre = prefix(owner);
                for (auto git = graphs_.begin(); git != graphs_.end();)
                    if (git->first.rfind(pre, 0) == 0)
                    {
                        if (git->second.exec) cudaGraphExecDestroy(git->second.exec);
                        if (git->second.graph) cudaGraphDestroy(git->second.graph);
                        git = graphs_.erase(git);
                    }
                    else ++git;
                graph_seen_.clear();
                graph_failed_.clear();
                graph_fail_attempts_.clear();
                ++mem_gen_;
                for (auto it = devs_.begin(); it != devs_.end();)
                    if (it->first.rfind(pre, 0) == 0)
                    {
                        if (it->second.d)
                        {
                            free_raw(it->second.d, it->second.cap);
                            cur_ -= it->second.cap;
                        }
                        it = devs_.erase(it);
                    }
                    else ++it;
                for (auto it = ce_.begin(); it != ce_.end();)
                    it->first.rfind(pre, 0) == 0 ? it = ce_.erase(it) : ++it;
                for (auto it = idxs_.begin(); it != idxs_.end();)
                    if (it->first.rfind(pre, 0) == 0)
                    {
                        if (it->second.d)
                        {
                            free_raw(it->second.d, it->second.cap * sizeof(int64_t));
                            cur_ -= it->second.cap * sizeof(int64_t);
                        }
                        it = idxs_.erase(it);
                    }
                    else ++it;
            }

            // Streaming-cache refresh for the Muon momentum buffer: zero the
            // persistent device state under `key` (a drift detector reset in
            // the optimizer's recursive momentum cache).
            void zero_momentum(const std::string &key)
            {
                auto it = devs_.find(key);
                if (it != devs_.end() && it->second.d && it->second.bytes)
                    zero_dev(it->second.d, it->second.bytes / sizeof(float));
            }

            bool supports(const op<float> &o) const
            {
                if (!ok_) return false;
                switch ((OK)op_kind_id(o))
                {
                case OK::scatter: return o.in_names.size() == 1;
                case OK::linear: case OK::matmul: case OK::bias_add: case OK::silu:
                case OK::ce_head: case OK::linear_ce: case OK::add: case OK::gelu_tanh:
                case OK::embedding: case OK::gather: case OK::rmsnorm: case OK::tanh:
                case OK::sigmoid: case OK::mul: case OK::scale: case OK::swiglu:
                case OK::softmax: case OK::split_qkv: case OK::heads_split:
                case OK::heads_merge: case OK::unit_norm_heads: case OK::expand_heads:
                case OK::row_scale: case OK::scalar_scale: case OK::take_col:
                case OK::summary: case OK::router_balance: case OK::fcda_erase:
                case OK::fcda: case OK::fcda_chunk: case OK::fcda_step: case OK::moa:
                case OK::hippo_replay_read:
                // Fused meta-operator families (ops/cuda_meta.cu) + the reduction
                // they compose with.
                case OK::sum_all: case OK::ew_chain: case OK::ew_reduce: case OK::gemm_epi:
                // Multimodal / text-side operators (ops/cuda_vision.cu).
                case OK::gelu: case OK::layernorm: case OK::reshape:
                case OK::vision_patch_embed: case OK::vision_pos_embed: case OK::vision_rope:
                    return true;
                case OK::mha:
                    // Dense attention: head_dim is bounded by the kernel's
                    // per-thread accumulator array (8 * 128).
                    return o.in.size() >= 3 && o.in[0] && o.in[0]->shape().size() == 2 &&
                           [&] {
                               auto st = state_cref<attn::mha_state<float>>(o.cache);
                               return st.Dh > 0 && st.Dh <= 128 * 8 && st.B > 0 && st.S > 0 &&
                                      st.H > 0 &&
                                      (long long)o.in[0]->shape()[0] == (long long)st.B * st.S &&
                                      (long long)o.in[0]->shape()[1] == (long long)st.H * st.Dh;
                           }();
                default:
                    return false;
                }
            }

            // ---- device memory / mirror management -----------------------
            DevEntry &slot(const std::string &key, size_t bytes, bool persistent = false)
            {
                auto it = devs_.find(key);
                if (it == devs_.end()) it = devs_.emplace(key, DevEntry{}).first;
                DevEntry &e = it->second;
                // Shapes of routed sub-graphs change as the router history
                // evolves. Grow slots monotonically and reuse capacity when the
                // requested size shrinks, so varying routing partitions do not
                // re-allocate VRAM every step.
                if (!e.d || bytes > e.cap)
                {
                    ++mem_gen_;
                    if (e.d)
                    {
                        free_raw(e.d, e.cap);
                        cur_ -= e.cap;
                    }
                    e.d = 0;
                    e.cap = 0;
                    e.bytes = 0;
                    if (bytes)
                    {
                        const size_t want = bucket_bytes(bytes);
                        e.d = alloc_raw(want);
                        e.cap = want;
                        e.bytes = bytes;
                        cur_ += want;
                        if (cur_ > peak_) peak_ = cur_;
                    }
                    e.dev = e.host = false;
                    e.rounded = false;
                }
                else if (e.bytes != bytes)
                {
                    // Same allocation (pointer unchanged); only logical shape
                    // changed. The backward signature includes tensor shapes, so
                    // cached graphs are keyed correctly without bumping mem_gen_
                    // (which would needlessly evict every cached graph).
                    e.bytes = bytes;
                    e.dev = e.host = false;
                    e.rounded = false;
                }
                if (persistent) e.persistent = true;
                if (capturing_) capture_ptrs_[key] = e.d;
                return e;
            }

            // Persistent Tape-owned storage for weights / gradients / optimizer
            // state: allocated once, reused for the lifetime of the Tape and
            // never returned by topology trimming.
            CUdeviceptr upload_persistent(const std::string &key, tensor_f &host)
            {
                DevEntry &e = slot(key, host.size() * sizeof(float), true);
                if (!e.dev)
                {
                    if (e.bytes)
                        cudaMemcpyAsync(vp(e.d), host.raw_data(), e.bytes,
                                        cudaMemcpyHostToDevice, stream_);
                    e.dev = true;
                    e.host = true;
                    e.rounded = false;
                }
                return e.d;
            }
            CUdeviceptr reserve_persistent(const std::string &key, size_t bytes)
            {
                DevEntry &e = slot(key, bytes, true);
                return e.d;
            }
            size_t pooled_bytes()
            {
                std::lock_guard<std::mutex> lk(mu_);
                return pool_bytes_;
            }
            size_t resident_bytes()
            {
                std::lock_guard<std::mutex> lk(mu_);
                return resident_bytes_;
            }
            // Return cold pooled blocks to the driver after the stream is idle.
            // Called at safe points (end of step / topology switch) so stale
            // routing capacities do not accumulate into shared GPU memory.
            size_t shrink_pool(size_t keep_bytes)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return 0;
                if (pool_bytes_ <= keep_bytes) return 0;
                cudaStreamSynchronize(stream_);
                size_t freed = 0;
                while (pool_bytes_ > keep_bytes && !free_blocks_.empty())
                {
                    FreeBlock b = free_blocks_.back();
                    free_blocks_.pop_back();
                    pool_bytes_ -= b.bytes;
                    if (cudaFree(reinterpret_cast<void *>(b.p)) == cudaSuccess)
                    {
                        if (resident_bytes_ >= b.bytes) resident_bytes_ -= b.bytes;
                        freed += b.bytes;
                    }
                    else
                    {
                        cudaGetLastError();
                    }
                }
                return freed;
            }
            size_t resident_peak_bytes()
            {
                std::lock_guard<std::mutex> lk(mu_);
                return resident_peak_;
            }
            // Warn when device allocations approach the dedicated VRAM budget.
            // On Windows/WDDM the driver silently backs overcommitted segments
            // with shared system memory, which keeps utilisation high but cuts
            // power draw and throughput; warn early so the graph can be trimmed.
            bool warn_vram_pressure(const char *tag = nullptr)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return false;
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || !total_b)
                    return false;
                const size_t used_b = total_b > free_b ? total_b - free_b : 0;
                const size_t demand = resident_bytes_ > used_b ? resident_bytes_ : used_b;
                const double frac = (double)demand / (double)total_b;
                const int level = (frac >= 0.95 || free_b < total_b / 32)   ? 2
                                  : (frac >= 0.85 || free_b < total_b / 8) ? 1
                                                                           : 0;
                if (level == 0)
                {
                    last_warn_level_ = 0;
                    return false;
                }
                if (level <= last_warn_level_ && ++warn_skip_ < 64) return false;
                warn_skip_ = 0;
                last_warn_level_ = level;
                const char *who = tag ? tag : "cuda";
                std::fprintf(stderr,
                             "[Tape][VRAM WARNING] %s: %.0f%% of dedicated GPU memory in use "
                             "(tape resident %.1f MB, free %.1f / %.1f MB) - the compute graph "
                             "may spill into shared GPU memory over PCIe and throttle "
                             "throughput; reduce activation peak (batch/seq_len, free cached "
                             "graph buffers) to stay within dedicated VRAM\n",
                             who, frac * 100.0, (double)resident_bytes_ / 1048576.0,
                             (double)free_b / 1048576.0, (double)total_b / 1048576.0);
                return true;
            }

            template <typename TapeT>
            double grad_norm_sq(TapeT &tp, const std::vector<std::string> &names)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return 0.0;
                DevEntry &acc = slot(key(&tp, "gn/", "acc"), sizeof(double), true);
                cudaMemsetAsync(vp(acc.d), 0, sizeof(double), stream_);
                for (auto &name : names)
                {
                    auto git = tp.grads.find(name);
                    if (git == tp.grads.end()) continue;
                    auto dit = devs_.find(key(&tp, "g/", name));
                    if (dit == devs_.end() || !dit->second.dev || !dit->second.d) continue;
                    check_launch(tape_launch_sum_sq(cfp(dit->second.d),
                                                    (long long)git->second.size(),
                                                    reinterpret_cast<double *>(vp(acc.d)),
                                                    stream_),
                                 "tape_sum_sq");
                }
                double value = 0.0;
                cudaMemcpyAsync(&value, vp(acc.d), sizeof(double), cudaMemcpyDeviceToHost,
                                stream_);
                cudaStreamSynchronize(stream_);
                return value;
            }

            CUdeviceptr upload(const std::string &key, tensor_f &host)
            {
                DevEntry &e = slot(key, host.size() * sizeof(float));
                if (!e.dev)
                {
                    if (e.bytes)
                        cudaMemcpyAsync(vp(e.d), host.raw_data(), e.bytes,
                                        cudaMemcpyHostToDevice, stream_);
                    e.dev = true;
                    e.host = true;
                    e.rounded = false;
                }
                return e.d;
            }

            // Queue one device->host copy; true when something was queued.
            // Split out of download() so a batch pays one stream sync, not one
            // per tensor (see download_many).
            bool download_async(const std::string &key, tensor_f &host)
            {
                auto it = devs_.find(key);
                if (it == devs_.end()) return false;
                DevEntry &e = it->second;
                if (!e.dev || e.host) return false;
                if (e.bytes != host.size() * sizeof(float)) return false;
                cudaMemcpyAsync(host.raw_data(), vp(e.d), e.bytes, cudaMemcpyDeviceToHost,
                                stream_);
                e.host = true;
                return true;
            }

            void download(const std::string &key, tensor_f &host)
            {
                if (download_async(key, host)) cudaStreamSynchronize(stream_);
            }

            // Fetch several mirrors at once: every copy is queued on the same
            // stream, so a training step's per-microbatch scalars cost one sync.
            void download_many(const std::vector<std::pair<std::string, tensor_f *>> &items)
            {
                bool any = false;
                for (const auto &item : items)
                    any |= download_async(item.first, *item.second);
                if (any) cudaStreamSynchronize(stream_);
            }

            void wrote(const std::string &key, bool rounded)
            {
                auto it = devs_.find(key);
                if (it == devs_.end())
                {
                    DevEntry e;
                    e.dev = true;
                    e.host = false;
                    e.rounded = rounded;
                    devs_.emplace(key, e);
                    return;
                }
                it->second.dev = true;
                it->second.host = false;
                it->second.rounded = rounded;
            }

            // Device copy of an index/target vector, re-uploaded when it changes.
            // `rows` > 0 makes the upload validate the range as well (the host
            // mirror copy below walks every id anyway), so callers no longer
            // need a pre-scan of their id buffer.
            CUdeviceptr idx_dev(const std::string &key, const std::vector<int64_t> &ids,
                                size_t rows = 0, const char *what = "index")
            {
                AuxI64 &a = idxs_[key];
                const size_t bytes = ids.size() * sizeof(int64_t);
                if (!a.d || ids.size() > a.cap)
                {
                    ++mem_gen_;
                    if (a.d)
                    {
                        free_raw(a.d, a.cap * sizeof(int64_t));
                        cur_ -= a.cap * sizeof(int64_t);
                    }
                    a.d = 0;
                    a.cap = 0;
                    a.n = 0;
                    if (bytes)
                    {
                        a.d = alloc_raw(bytes);
                        a.cap = ids.size();
                        cur_ += bytes;
                        if (cur_ > peak_) peak_ = cur_;
                    }
                    a.host.clear();
                }
                if (a.n != ids.size())
                {
                    a.n = ids.size();
                }
                if (a.host != ids)
                {
                    // The host mirror copy walks the ids anyway, so the range
                    // check rides along: an id outside the table is an
                    // out-of-bounds device read, and this is the one place the
                    // host touches every id before the launch.
                    a.host.resize(ids.size());
                    for (size_t i = 0; i < ids.size(); ++i)
                    {
                        const int64_t v = ids[i];
                        if (rows && (v < 0 || (uint64_t)v >= (uint64_t)rows))
                            tape_fail(std::string(what) + ": id " + std::to_string(v) +
                                      " outside [0," + std::to_string(rows) + ")");
                        a.host[i] = v;
                    }
                    if (bytes)
                        cudaMemcpyAsync(vp(a.d), ids.data(), bytes,
                                        cudaMemcpyHostToDevice, stream_);
                }
                if (capturing_) capture_ptrs_[key] = a.d;
                return a.d;
            }

            // Device copy of a float side-table (pos_embed weights, rotary
            // frequencies): re-uploaded only when the host values change.
            CUdeviceptr f32_dev(const std::string &key, const std::vector<float> &v)
            {
                AuxF32 &a = f32s_[key];
                const size_t bytes = v.size() * sizeof(float);
                if (!a.d || v.size() > a.cap)
                {
                    ++mem_gen_;
                    if (a.d)
                    {
                        free_raw(a.d, a.cap * sizeof(float));
                        cur_ -= a.cap * sizeof(float);
                    }
                    a.d = 0;
                    a.cap = 0;
                    a.n = 0;
                    if (bytes)
                    {
                        a.d = alloc_raw(bytes);
                        a.cap = v.size();
                        cur_ += bytes;
                        if (cur_ > peak_) peak_ = cur_;
                    }
                    a.host.clear();
                }
                a.n = v.size();
                if (a.host != v)
                {
                    if (bytes)
                        cudaMemcpyAsync(vp(a.d), v.data(), bytes, cudaMemcpyHostToDevice, stream_);
                    a.host.assign(v.begin(), v.end());
                }
                if (capturing_) capture_ptrs_[key] = a.d;
                return a.d;
            }

            void invalidate(const std::string &key)
            {
                auto it = devs_.find(key);
                if (it == devs_.end()) return;
                it->second.dev = false;
                it->second.host = true;
                it->second.rounded = false;
            }

            void bump_weights() { ++weight_epoch_; }

            static std::string prefix(const void *owner)
            {
                char b[40];
                std::snprintf(b, sizeof b, "%p:", owner);
                return b;
            }
            static std::string key(const void *owner, const char *ns, const std::string &n)
            {
                return prefix(owner) + ns + n;
            }

            // ---- launches -------------------------------------------------
            // GEMMs go through cuBLASLt with a cached descriptor/algo per
            // shape and a persistent workspace: the legacy cublasSgemm entry
            // point costs ~150 us of host overhead per call on this driver,
            // which dominated the whole engine for small/medium matrices.
            void gemm(int ta, int tb, int m, int n, int k,
                      CUdeviceptr A, int lda, CUdeviceptr B, int ldb,
                      float beta, CUdeviceptr C, int ldc)
            {
                const float alpha = 1.f;
                if (lt_handle_ && lt_pref_ && m > 0 && n > 0 && k > 0)
                {
                    uint64_t key = 1469598103934665603ull;
                    auto mix = [&](uint64_t x) {
                        key ^= x + 0x9e3779b97f4a7c15ull + (key << 6) + (key >> 2);
                    };
                    mix((uint64_t)(ta ? 1 : 0));
                    mix((uint64_t)(tb ? 1 : 0));
                    mix((uint64_t)m); mix((uint64_t)n); mix((uint64_t)k);
                    mix((uint64_t)lda); mix((uint64_t)ldb); mix((uint64_t)ldc);
                    mix((uint64_t)(tf32_ ? 1 : 0));
                    auto it = lt_cache_.find(key);
                    if (it == lt_cache_.end())
                    {
                        LtEntry e;
                        const cublasComputeType_t ct =
                            tf32_ ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
                        cublasOperation_t oa = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
                        cublasOperation_t ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
                        const int ar = (ta ? k : m), ac = (ta ? m : k);
                        const int br = (tb ? n : k), bc = (tb ? k : n);
                        bool ok = cublasLtMatmulDescCreate(&e.desc, ct, CUDA_R_32F) ==
                                  CUBLAS_STATUS_SUCCESS;
                        if (ok)
                            ok = cublasLtMatmulDescSetAttribute(
                                     e.desc, CUBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa)) ==
                                 CUBLAS_STATUS_SUCCESS;
                        if (ok)
                            ok = cublasLtMatmulDescSetAttribute(
                                     e.desc, CUBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob)) ==
                                 CUBLAS_STATUS_SUCCESS;
                        if (ok)
                            ok = cublasLtMatrixLayoutCreate(&e.A, CUDA_R_32F, ar, ac, lda) ==
                                 CUBLAS_STATUS_SUCCESS;
                        if (ok)
                            ok = cublasLtMatrixLayoutCreate(&e.B, CUDA_R_32F, br, bc, ldb) ==
                                 CUBLAS_STATUS_SUCCESS;
                        if (ok)
                            ok = cublasLtMatrixLayoutCreate(&e.C, CUDA_R_32F, m, n, ldc) ==
                                 CUBLAS_STATUS_SUCCESS;
                        if (ok)
                        {
                            cublasLtMatmulHeuristicResult_t hres{};
                            int found = 0;
                            if (cublasLtMatmulAlgoGetHeuristic(
                                    lt_handle_, e.desc, e.A, e.B, e.C, e.C, lt_pref_, 1, &hres,
                                    &found) == CUBLAS_STATUS_SUCCESS &&
                                found > 0)
                            {
                                e.algo = hres.algo;
                                e.ok = true;
                            }
                        }
                        it = lt_cache_.emplace(key, e).first;
                    }
                    if (it->second.ok)
                    {
                        cublasStatus_t st = cublasLtMatmul(
                            lt_handle_, it->second.desc, &alpha, cfp(A), it->second.A, cfp(B),
                            it->second.B, &beta, fp(C), it->second.C, fp(C), it->second.C,
                            &it->second.algo, lt_ws_, lt_ws_bytes_, stream_);
                        if (st == CUBLAS_STATUS_SUCCESS) return;
                    }
                }
                cublasStatus_t st;
                if (tf32_)
                {
                    st = cublasGemmEx(blas_handle_, static_cast<cublasOperation_t>(ta),
                                      static_cast<cublasOperation_t>(tb), m, n, k, &alpha,
                                      cfp(A), CUDA_R_32F, lda, cfp(B), CUDA_R_32F, ldb, &beta,
                                      fp(C), CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                else
                {
                    st = cublasSgemm(blas_handle_, static_cast<cublasOperation_t>(ta),
                                     static_cast<cublasOperation_t>(tb), m, n, k, &alpha,
                                     cfp(A), lda, cfp(B), ldb, &beta, fp(C), ldc);
                }
                if (st != CUBLAS_STATUS_SUCCESS)
                    tape_fail("CUDA: cublasSgemm failed (status " + std::to_string((int)st) + ")");
            }

            // A kernel that cannot be launched has to fail loudly: a silent
            // no-op leaves zeroed buffers behind and the step trains on
            // nothing (that is exactly how a broken CE head looks: loss 0,
            // every gradient 0, weights frozen).
            void check_launch(int rc, const char *what)
            {
                if (rc != 0)
                    tape_fail(std::string("CUDA: launching '") + (what ? what : "kernel") +
                              "' failed (cudaError " + std::to_string(rc) + ": " +
                              cudaGetErrorString(static_cast<cudaError_t>(rc)) + ")");
            }

            void round_bf16(CUdeviceptr p, size_t n)
            {
                check_launch(tape_launch_round_bf16(fp(p), (long long)n, stream_), "tape_round_bf16");
            }

            void fill_dev(CUdeviceptr p, float v, size_t n)
            {
                check_launch(tape_launch_fill(fp(p), v, (long long)n, stream_), "tape_fill");
            }

            void zero_dev(CUdeviceptr p, size_t n)
            {
                if (n)
                {
                    cudaError_t ce = cudaMemsetAsync(vp(p), 0, n * sizeof(float), stream_);
                    if (ce != cudaSuccess) check_launch((int)ce, "cudaMemsetAsync");
                }
            }

            // ---- file-scope helpers (templates live below) ----------------
            template <typename TapeT>
            CUdeviceptr eff(TapeT &tp, op<float> &o, size_t i, bool bf16)
            {
                const std::string &nm = o.in_names[i];
                tensor_f &host = *o.in[i];
                const std::string kside = key(&tp, "t/", nm);
                CUdeviceptr raw = 0;
                {
                    auto it = devs_.find(kside);
                    if (it != devs_.end() && it->second.dev && it->second.host == false && it->second.rounded)
                        raw = it->second.d; // already an effective rounded activation
                }
                if (!raw) raw = upload(kside, host);
                if (!bf16) return raw;
                if (tp.is_param(nm))
                {
                    const std::string wk = key(&tp, "w/", nm);
                    DevEntry &e = slot(wk, host.size() * sizeof(float));
                    auto vit = wver_.find(wk);
                    if (!e.dev || vit == wver_.end() || vit->second != tp.weight_version())
                    {
                        long long nn = (long long)host.size();
                        check_launch(tape_launch_round_copy(cfp(raw), fp(e.d), nn, stream_),
                                     "tape_round_copy");
                        e.dev = true;
                        e.host = false;
                        e.rounded = true;
                        wver_[wk] = tp.weight_version();
                    }
                    return e.d;
                }
                auto it = devs_.find(kside);
                if (it != devs_.end() && it->second.dev && it->second.rounded) return it->second.d;
                const std::string rk = key(&tp, "r/", nm);
                DevEntry &e = slot(rk, host.size() * sizeof(float));
                long long nn = (long long)host.size();
                check_launch(tape_launch_round_copy(cfp(raw), fp(e.d), nn, stream_), "tape_round_copy");
                e.dev = true;
                e.host = false;
                e.rounded = true;
                return e.d;
            }

            template <typename TapeT>
            CUdeviceptr grad_ptr(TapeT &tp, const std::string &name)
            {
                auto it = tp.grads.find(name);
                if (it == tp.grads.end()) tape_fail("CUDA: gradient buffer missing: " + name);
                return upload(key(&tp, "g/", name), it->second);
            }

            template <typename TapeT>
            void download_grad(TapeT &tp, const std::string &name)
            {
                auto it = tp.grads.find(name);
                if (it == tp.grads.end()) return;
                download(key(&tp, "g/", name), it->second);
            }

            template <typename TapeT>
            void materialize_inputs(TapeT &tp, op<float> &o)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                for (auto &n : o.in_names) download(key(&tp, "t/", n), tp.tensors.at(n));
            }

            template <typename TapeT>
            void materialize_grads(TapeT &tp, op<float> &o)
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ok_) return;
                for (auto &n : o.in_names) download(key(&tp, "g/", n), tp.grads.at(n));
                for (auto &n : o.out_names) download(key(&tp, "g/", n), tp.grads.at(n));
            }

            template <typename TapeT>
            void begin_backward(TapeT &tp, std::string_view seed, const BackwardConfig &bc)
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto &kv : tp.grads)
                {
                    const std::string &nm = kv.first;
                    tensor_f &host = kv.second;
                    const std::string gk = key(&tp, "g/", nm);
                    DevEntry &e = slot(gk, host.size() * sizeof(float));
                    if (bc.accumulate && tp.is_param(nm))
                    {
                        if (!e.dev)
                        {
                            zero_dev(e.d, host.size());
                            e.dev = true;
                        }
                    }
                    else
                    {
                        zero_dev(e.d, host.size());
                        e.dev = true;
                    }
                    e.host = false;
                    e.rounded = false;
                }
                const std::string sname(seed);
                auto it = tp.grads.find(sname);
                if (it != tp.grads.end())
                {
                    const std::string gk = key(&tp, "g/", sname);
                    DevEntry &e = slot(gk, it->second.size() * sizeof(float));
                    fill_dev(e.d, bc.accum_scale, it->second.size());
                    e.dev = true;
                    e.host = false;
                }
            }

            template <typename TapeT>
            void zero_grads(TapeT &tp)
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto &kv : tp.grads)
                {
                    const std::string gk = key(&tp, "g/", kv.first);
                    DevEntry &e = slot(gk, kv.second.size() * sizeof(float));
                    zero_dev(e.d, kv.second.size());
                    e.dev = true;
                    e.host = false;
                    e.rounded = false;
                }
            }

            // Device-direct DDP support: return the device gradient slot of a
            // parameter without a host round trip (allocating/zeroing it if the
            // local graph never touched the parameter).
            template <typename TapeT>
            CUdeviceptr grad_dev_ptr(TapeT &tp, const std::string &name, size_t &n_floats)
            {
                auto git = tp.grads.find(name);
                if (git == tp.grads.end()) tape_fail("CUDA: gradient buffer missing: " + name);
                n_floats = git->second.size();
                DevEntry &e = slot(key(&tp, "g/", name), n_floats * sizeof(float));
                if (!e.dev || !e.d)
                {
                    if (n_floats) zero_dev(e.d, n_floats);
                    e.dev = true;
                    e.host = false;
                    e.rounded = false;
                }
                return e.d;
            }

            template <typename TapeT>
            void mark_grad_device(TapeT &tp, const std::string &name)
            {
                auto it = devs_.find(key(&tp, "g/", name));
                if (it == devs_.end()) return;
                it->second.dev = true;
                it->second.host = false;
                it->second.rounded = false;
            }

            template <typename TapeT>
            void forward(TapeT &tp, op<float> &o);
            template <typename TapeT>
            void backward(TapeT &tp, op<float> &o, const BackwardConfig *bc);
            template <typename TapeT>
            void adamw(TapeT &tp, const std::string &pname,
                       tensor_f &w, tensor_f &g, tensor_f &m, tensor_f &v,
                       float lr, float b1, float b2, float eps, float wd,
                       float bc1, float bc2, float gs);
            template <typename TapeT>
            void muon(TapeT &tp, const std::string &pname,
                      tensor_f &w, tensor_f &g, tensor_f &mom,
                      int rows, int cols, float lr, float wd, float momentum,
                      int nesterov, int ns_steps, float lr_scale);

        private:
            struct FreeBlock
            {
                CUdeviceptr p = 0;
                size_t bytes = 0;
            };
            static size_t align_alloc(size_t bytes)
            {
                return (bytes + 255u) & ~(size_t)255u;
            }
            // Round allocations to fine size classes (12.5% steps within each
            // power-of-two range) so whole cudaMalloc blocks are always reused
            // or released intact: no splitting (cudaFree needs base pointers)
            // and no per-row growth churn as routed shapes fluctuate.
            static size_t bucket_bytes(size_t bytes)
            {
                if (!bytes) return 0;
                bytes = align_alloc(bytes);
                size_t p = 256;
                while (p < bytes) p <<= 1;
                if (p == 256) return bytes;
                size_t step = p / 8;
                if (step < 256) step = 256;
                return ((bytes + step - 1) / step) * step;
            }
            CUdeviceptr alloc_raw(size_t bytes)
            {
                bytes = bucket_bytes(bytes);
                int best_i = -1;
                for (int i = 0; i < (int)free_blocks_.size(); ++i)
                    if (free_blocks_[(size_t)i].bytes == bytes)
                    {
                        best_i = i;
                        break;
                    }
                if (best_i >= 0)
                {
                    CUdeviceptr p = free_blocks_[(size_t)best_i].p;
                    pool_bytes_ -= bytes;
                    free_blocks_[(size_t)best_i] = free_blocks_.back();
                    free_blocks_.pop_back();
                    return p;
                }
                void *p = nullptr;
                cudaError_t ce = cudaMalloc(&p, bytes);
                if (ce != cudaSuccess)
                    tape_oom(std::string("CUDA: out of device memory allocating ") +
                             std::to_string(bytes) + " bytes (" + cudaGetErrorString(ce) +
                             "), resident " + std::to_string(resident_bytes_ / 1048576) + " MB");
                resident_bytes_ += bytes;
                if (std::getenv("MM_ALLOC_TRACE"))
                    std::fprintf(stderr, "[alloc] cudaMalloc %.2f MB (pool %.1f MB, blocks %zu)\n", (double)bytes/1048576.0, (double)pool_bytes_/1048576.0, free_blocks_.size());
                if (resident_bytes_ > resident_peak_) resident_peak_ = resident_bytes_;
                if (total_vram_)
                {
                    const int pct = (int)((double)resident_bytes_ * 100.0 /
                                          (double)total_vram_);
                    if (pct >= next_warn_pct_)
                    {
                        next_warn_pct_ = pct + 5;
                        std::fprintf(stderr,
                                     "[Tape][VRAM WARNING] tape resident %.1f MB is %d%% of "
                                     "dedicated GPU memory (%.1f MB) - the compute graph may "
                                     "spill into shared GPU memory and throttle throughput; "
                                     "reduce activation peak to stay within dedicated VRAM\n",
                                     (double)resident_bytes_ / 1048576.0, pct,
                                     (double)total_vram_ / 1048576.0);
                    }
                }
                return reinterpret_cast<CUdeviceptr>(p);
            }
            void free_raw(CUdeviceptr p, size_t bytes)
            {
                if (!p) return;
                bytes = bucket_bytes(bytes);
                free_blocks_.push_back(FreeBlock{p, bytes});
                pool_bytes_ += bytes;
            }

            bool tried_ = false, ok_ = false;
            bool graph_enabled_ = true;
            bool tf32_ = false;
            int device_index_ = 0;
            bool capturing_ = false, capture_ok_ = false;
            int saved_pdl_ = 1, capture_depth_ = 0;
            uint64_t mem_gen_ = 0;
            std::vector<FreeBlock> free_blocks_;
            size_t pool_bytes_ = 0;
            size_t pool_budget_ = (size_t)512 * 1024 * 1024;
            size_t resident_bytes_ = 0, resident_peak_ = 0;
            size_t total_vram_ = 0;
            int next_warn_pct_ = 85;
            int last_warn_level_ = 0, warn_skip_ = 0;
            size_t graph_captures_ = 0, graph_launches_ = 0, graph_failures_ = 0;
            std::unordered_map<std::string, GraphEntry> graphs_;
            std::unordered_set<uint64_t> graph_seen_;
            std::unordered_set<uint64_t> graph_failed_;
            std::unordered_map<uint64_t, int> graph_fail_attempts_;
            std::unordered_map<std::string, CUdeviceptr> capture_ptrs_;
            std::string err_;
            int major_ = 0, minor_ = 0;
            cudaStream_t stream_ = nullptr;
            cublasHandle_t blas_handle_ = nullptr;
            cublasLtHandle_t lt_handle_ = nullptr;
            cublasLtMatmulPreference_t lt_pref_ = nullptr;
            void *lt_ws_ = nullptr;
            size_t lt_ws_bytes_ = 0;
            std::unordered_map<uint64_t, LtEntry> lt_cache_;
            std::unordered_map<std::string, DevEntry> devs_;
            std::unordered_map<std::string, AuxI64> idxs_;
            std::unordered_map<std::string, AuxF32> f32s_;
            std::unordered_map<std::string, uint64_t> wver_;
            std::mutex mu_;
            size_t cur_ = 0, peak_ = 0;
            uint64_t weight_epoch_ = 0;

            struct CeAux
            {
                CUdeviceptr logits = 0, lse = 0, work = 0, tgt = 0;
                size_t n = 0, v = 0, tgt_n = 0;
                std::vector<int64_t> tgt_host;
            };
            std::unordered_map<std::string, CeAux> ce_;
        };

        inline Backend &backend()
        {
            static Backend b;
            return b;
        }

        // ------------------------------------------------------------------
        // Operator launchers (T=float; the CPU autocast semantics are mirrored)
        // ------------------------------------------------------------------
        inline bool is_bf16_op(const op<float> &o) noexcept
        {
            return dtype_rank(o.compute_dtype) <= dtype_rank(dtype_t::BFloat16);
        }

        inline void shape_out(tensor_f &t, std::vector<size_t> sh)
        {
            // GPU outputs keep only shape metadata on the host; host storage is
            // allocated lazily if something actually reads the tensor back.
            if (t.shape() != sh) t = tensor_f::meta(sh);
        }

        // meta::stage -> the POD the fused kernels take (cuda_meta_launch.hpp)
        inline void meta_desc(const std::vector<meta::stage> &st, tape_stage_desc out[3], int &k)
        {
            k = (int)st.size();
            for (int i = 0; i < 3; ++i)
            {
                out[i] = tape_stage_desc{0, 0.f, 0.f, 0.f, 0};
                if (i < k)
                    out[i] = tape_stage_desc{(int)st[i].op, st[i].k, st[i].lo, st[i].hi,
                                             st[i].round ? 1 : 0};
            }
        }
        // Block count for the deterministic two-phase sum_all.  Capped high enough
        // that a large reduction still fills the GPU (a 64-block cap left the fused
        // chain+reduce kernel at ~20% occupancy); the per-block chunk never drops
        // below 4096 elements, so small reductions stay in a handful of blocks.
        inline int sum_all_blocks(long long n)
        {
            long long b = (n + 4095) / 4096;
            if (b < 1) b = 1;
            if (b > 1024) b = 1024;
            return (int)b;
        }

        template <typename TapeT>
        inline void Backend::forward(TapeT &tp, op<float> &o)
        {
            std::lock_guard<std::mutex> lk(mu_);
            const bool bf16 = tp.bf16_autocast() && is_bf16_op(o);
            const std::string &okey = o.out_names[0];


            if (op_kind_id(o) == (uint16_t)OK::silu)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_silu_fw(cfp(x), fp(y.d), (long long)n, stream_), "tape_silu_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::add)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_add_fw(cfp(a), cfp(b), fp(y.d), (long long)n, stream_),
                             "tape_add_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gelu_tanh)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_gelu_fw(cfp(x), fp(y.d), (long long)n, stream_),
                             "tape_gelu_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gelu)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_gelu_exact_fw(cfp(x), fp(y.d), (long long)n, stream_),
                             "tape_gelu_exact_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::layernorm)
            {
                const float eps = std::any_cast<float>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long rows = (long long)(o.in[0]->size() / (size_t)D);
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr g = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                const bool has_b = o.in.size() > 2 && o.in[2];
                CUdeviceptr b = has_b ? upload(key(&tp, "t/", o.in_names[2]), *o.in[2]) : 0;
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_layernorm_fw(cfp(x), cfp(g), has_b ? cfp(b) : nullptr,
                                                      fp(y.d), rows, D, eps, stream_),
                             "tape_layernorm_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::mha)
            {
                auto st = state_cref<attn::mha_state<float>>(o.cache);
                const int B = st.B, S = st.S, H = st.H, Dh = st.Dh;
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr q = eff(tp, o, 0, bf16);
                CUdeviceptr k = eff(tp, o, 1, bf16);
                CUdeviceptr v = eff(tp, o, 2, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                DevEntry &lse = slot(key(&tp, "mhax/", o.name), (size_t)B * H * S * sizeof(float));
                check_launch(tape_launch_mha_fw(cfp(q), cfp(k), cfp(v), fp(y.d), fp(lse.d), B, S,
                                                H, Dh, st.causal ? 1 : 0, st.scale, stream_),
                             "tape_mha_fw");
                if (bf16) round_bf16(y.d, o.in[0]->size());
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::reshape)
            {
                const auto &shape = std::any_cast<const std::vector<size_t> &>(o.cache);
                shape_out(*o.out[0], shape);
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_copy_f32(cfp(x), fp(y.d), (long long)o.in[0]->size(),
                                                  stream_),
                             "tape_copy_f32");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::vision_patch_embed)
            {
                const vis::patch_embed_cfg &cfg = state_cref<vis::patch_embed_state<float>>(o.cache).cfg;
                const int P = (int)cfg.order.size();
                const size_t win = (size_t)cfg.C * (size_t)cfg.T * (size_t)cfg.ph * (size_t)cfg.pw;
                const int O = cfg.O;
                shape_out(*o.out[0], {(size_t)P, (size_t)O});
                CUdeviceptr img = eff(tp, o, 0, bf16);
                CUdeviceptr w = eff(tp, o, 1, bf16);
                CUdeviceptr b = eff(tp, o, 2, bf16);
                CUdeviceptr ord = idx_dev(key(&tp, "idx/", o.name), cfg.order);
                DevEntry &pb = slot(key(&tp, "vpb/", o.name), (size_t)P * win * sizeof(float));
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)P * (size_t)O * sizeof(float));
                check_launch(tape_launch_vision_patch_gather(cfp(img), i64p(ord), fp(pb.d), P,
                                                             cfg.C, cfg.T, cfg.H, cfg.W, cfg.ph,
                                                             cfg.pw, stream_),
                             "tape_vision_patch_gather");
                gemm(1, 0, O, P, (int)win, w, (int)win, pb.d, (int)win, 0.f, y.d, O);
                check_launch(tape_launch_bias_add(cfp(y.d), cfp(b), fp(y.d), (long long)P * O, O,
                                                  stream_),
                             "tape_bias_add");
                if (bf16) round_bf16(y.d, (size_t)P * (size_t)O);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::vision_pos_embed)
            {
                const vis::pos_embed_cfg &cfg = state_cref<vis::pos_embed_state<float>>(o.cache).cfg;
                const size_t D = o.in[0]->shape().back();
                const int P = (int)(cfg.idx.size() / 4);
                shape_out(*o.out[0], {(size_t)P, D});
                CUdeviceptr table = eff(tp, o, 0, bf16);
                CUdeviceptr idx = idx_dev(key(&tp, "idx/", o.name), cfg.idx);
                CUdeviceptr wgt = f32_dev(key(&tp, "wgt/", o.name), cfg.wgt);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)P * D * sizeof(float));
                check_launch(tape_launch_vision_pos_embed_fw(cfp(table), fp(y.d), i64p(idx),
                                                             cfp(wgt), P, (int)D,
                                                             (long long)(o.in[0]->size() / D),
                                                             stream_),
                             "tape_vision_pos_embed_fw");
                if (bf16) round_bf16(y.d, (size_t)P * D);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::vision_rope)
            {
                const vis::vision_rope_cfg &cfg = state_cref<vis::vision_rope_state<float>>(o.cache).cfg;
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr pos = idx_dev(key(&tp, "idx/", o.name), cfg.pos);
                CUdeviceptr fq = f32_dev(key(&tp, "fq/", o.name), cfg.inv_freq);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_vision_rope_fw(cfp(x), fp(y.d), i64p(pos), cfp(fq),
                                                        cfg.P, cfg.H, cfg.Dh, stream_),
                             "tape_vision_rope_fw");
                if (bf16) round_bf16(y.d, o.in[0]->size());
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::embedding)
            {
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape()[1];
                const long long n = (long long)ids.size();
                shape_out(*o.out[0], {(size_t)n, (size_t)D});
                CUdeviceptr w = eff(tp, o, 0, bf16);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids, o.in[0]->shape()[0],
                                          "embedding");
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)n * D * sizeof(float));
                check_launch(tape_launch_emb_fw(cfp(w), i64p(idp), fp(y.d), D, n, stream_),
                             "tape_emb_fw");
                if (bf16) round_bf16(y.d, (size_t)n * D);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gather)
            {
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long n = (long long)ids.size();
                shape_out(*o.out[0], {(size_t)n, (size_t)D});
                CUdeviceptr x = eff(tp, o, 0, bf16);
                // The row space is the flattened [size/D, D] view, exactly like
                // the CPU kernel, so >2D inputs (e.g. [B*H, L, Dh]) gather on
                // any of their rows.
                const size_t grow = o.in[0]->size() / (size_t)D;
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids, grow, "gather");
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)n * D * sizeof(float));
                check_launch(tape_launch_gather_fw(cfp(x), i64p(idp), fp(y.d), D, n, stream_),
                             "tape_gather_fw");
                if (bf16) round_bf16(y.d, (size_t)n * D);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::rmsnorm)
            {
                auto cfg = std::any_cast<std::pair<float, bool>>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const size_t rows = o.in[0]->size() / (size_t)D;
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                int one_plus = cfg.second ? 1 : 0;
                check_launch(tape_launch_rms_fw(cfp(x), cfp(w), fp(y.d), D, cfg.first, one_plus,
                                                (unsigned)rows, stream_),
                             "tape_rms_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::bias_add)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                const size_t D = o.in[0]->shape().back();
                CUdeviceptr x = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_bias_add(cfp(x), cfp(b), fp(y.d), (long long)n, (int)D,
                                                  stream_),
                             "tape_bias_add");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::linear)
            {
                const auto &xs = o.in[0]->shape();
                const auto &ws = o.in[1]->shape();
                const size_t M = xs[0], K = xs[1], N = ws[0];
                shape_out(*o.out[0], {M, N});
                CUdeviceptr x = eff(tp, o, 0, bf16), w = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), M * N * sizeof(float));
                gemm(1 /*T*/, 0, (int)N, (int)M, (int)K, w, (int)K, x, (int)K, 0.f, y.d, (int)N);
                const bool has_bias = o.in.size() > 2 && o.in[2] && o.in[2]->size() == N;
                if (has_bias)
                {
                    CUdeviceptr b = eff(tp, o, 2, bf16);
                    check_launch(tape_launch_bias_add(cfp(y.d), cfp(b), fp(y.d),
                                                      (long long)(M * N), (int)N, stream_),
                                 "tape_bias_add");
                }
                if (bf16) round_bf16(y.d, M * N);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::matmul)
            {
                const auto &as = o.in[0]->shape();
                const auto &bs = o.in[1]->shape();
                const size_t M = as[0], K = as[1], N = bs[1];
                shape_out(*o.out[0], {M, N});
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), M * N * sizeof(float));
                gemm(0, 0, (int)N, (int)M, (int)K, b, (int)N, a, (int)K, 0.f, y.d, (int)N);
                if (bf16) round_bf16(y.d, M * N);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::ce_head)
            {
                auto st = std::any_cast<std::shared_ptr<loss::ce_head_state<float>>>(o.cache);
                const auto &hs = o.in[0]->shape();
                const auto &ws = o.in[1]->shape();
                const int N = (int)hs[0], D = (int)hs[1], V = (int)ws[0];
                shape_out(*o.out[0], {1});
                const std::string akey = key(&tp, "ce/", o.name);
                CeAux &a = ce_[akey];
                a.n = (size_t)N;
                a.v = (size_t)V;
                DevEntry &lg = slot(akey + "/logits", (size_t)N * V * sizeof(float));
                DevEntry &ls = slot(akey + "/lse", (size_t)N * sizeof(float));
                DevEntry &wk = slot(akey + "/work", (size_t)N * V * sizeof(float));
                a.logits = lg.d;
                a.lse = ls.d;
                a.work = wk.d;
                DevEntry &tg = slot(akey + "/tgt", (size_t)N * sizeof(int64_t));
                if (a.tgt_host != st->cfg.tgt)
                {
                    // Targets index the vocabulary axis on the device too: the
                    // host mirror copy below walks them anyway, so validate while
                    // copying (no extra pass, and no out-of-bounds device read).
                    a.tgt_host.resize(st->cfg.tgt.size());
                    for (size_t i = 0; i < st->cfg.tgt.size(); ++i)
                    {
                        const int64_t t = st->cfg.tgt[i];
                        if (loss::bad_target(t, (size_t)V))
                            loss::fail_target("ce_head", t, (size_t)V);
                        a.tgt_host[i] = t;
                    }
                    cudaMemcpyAsync(vp(tg.d), a.tgt_host.data(),
                                    a.tgt_host.size() * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, stream_);
                }
                a.tgt = tg.d;
                CUdeviceptr h = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                const std::string lk = key(&tp, "t/", okey);
                DevEntry &loss = slot(lk, sizeof(float));
                zero_dev(loss.d, 1);
                gemm(1, 0, V, N, D, w, D, h, D, 0.f, lg.d, V);
                check_launch(tape_launch_ce_rows(cfp(lg.d), i64p(tg.d), fp(ls.d), fp(loss.d),
                                                 N, V, stream_),
                             "tape_ce_rows");
                wrote(lk, false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::linear_ce)
            {
                // Streaming CE: walk vocabulary tiles and keep only the running
                // (max, sumexp) — no N*V logits buffer, no N*V work buffer.
                auto st = std::any_cast<std::shared_ptr<loss::linear_ce_state<float>>>(o.cache);
                const auto &hs = o.in[0]->shape();
                const auto &ws = o.in[1]->shape();
                const int N = (int)hs[0], D = (int)hs[1], V = (int)ws[0];
                const int C = std::max(1, std::min(V, st->cfg.chunk));
                // The repeat penalty uploads its sparse W^rep triplets per block
                // (host -> device), which a captured graph could not replay.
                if (st->cfg.rep_lambda != 0.f && !st->cfg.rep.empty()) graph_enabled_ = false;
                shape_out(*o.out[0], {1});
                CUdeviceptr h = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                const std::string ak = key(&tp, "lce/", o.name);
                DevEntry &dmx = slot(ak + "/mx", (size_t)N * sizeof(float));
                DevEntry &dsum = slot(ak + "/sum", (size_t)N * sizeof(float));
                DevEntry &dtl = slot(ak + "/tl", (size_t)N * sizeof(float));
                DevEntry &dlse = slot(ak + "/lse", (size_t)N * sizeof(float));
                DevEntry &dtile = slot(ak + "/tile", (size_t)N * C * sizeof(float));
                DevEntry &dtgt = slot(ak + "/tgt", (size_t)N * sizeof(int64_t));
                zero_dev(dmx.d, (size_t)N);  // neutral seed
                zero_dev(dsum.d, (size_t)N);
                zero_dev(dtl.d, (size_t)N);
                // Same contract as the CPU kernel: a target outside the
                // vocabulary is an error, not a silently zero tl[r].
                loss::fail_bad_target("linear_ce", st->cfg.tgt, (size_t)V);
                cudaMemcpyAsync(vp(dtgt.d), st->cfg.tgt.data(), (size_t)N * sizeof(int64_t),
                                cudaMemcpyHostToDevice, stream_);
                for (int v0 = 0; v0 < V; v0 += C)
                {
                    const int c = std::min(C, V - v0);
                    gemm(1, 0, c, N, D, w + (size_t)v0 * D * sizeof(float), D, h, D, 0.f,
                         dtile.d, c);
                    check_launch(tape_launch_lce_reduce(cfp(dtile.d), i64p(dtgt.d), fp(dmx.d),
                                                        fp(dsum.d), fp(dtl.d), N, c, v0, stream_),
                                 "tape_lce_reduce");
                }
                const std::string lk = key(&tp, "t/", okey);
                DevEntry &loss = slot(lk, sizeof(float));
                zero_dev(loss.d, 1);
                // Second output: the [N] per-token CE (docs/TokenTrace.md).
                CUdeviceptr dtok = 0;
                if (o.out_names.size() > 1)
                {
                    shape_out(*o.out[1], {(size_t)N});
                    DevEntry &tk = slot(key(&tp, "t/", o.out_names[1]),
                                        (size_t)N * sizeof(float));
                    dtok = tk.d;
                    wrote(key(&tp, "t/", o.out_names[1]), false);
                }
                check_launch(tape_launch_lce_loss(cfp(dmx.d), cfp(dsum.d), cfp(dtl.d), fp(dlse.d),
                                                  fp(loss.d), dtok ? fp(dtok) : nullptr, N,
                                                  stream_),
                             "tape_lce_loss");
                wrote(lk, false);
                // docs/Backward.md, 额外的损失: <W^rep>_p per row, then lambda*mean
                // added to the reported loss.  W^rep is host-built (teacher
                // forcing), so the sparse triplets are uploaded once per block.
                if (st->cfg.rep_lambda != 0.f && !st->cfg.rep.empty())
                {
                    const size_t nrep = st->cfg.rep.size();
                    std::vector<int32_t> hr(nrep), hc(nrep);
                    std::vector<float> hv(nrep);
                    for (size_t i = 0; i < nrep; ++i)
                    {
                        hr[i] = st->cfg.rep[i].row;
                        hc[i] = st->cfg.rep[i].vocab;
                        hv[i] = st->cfg.rep[i].w;
                    }
                    DevEntry &d_rows = slot(ak + "/rep_rows", nrep * sizeof(int32_t));
                    DevEntry &d_cols = slot(ak + "/rep_cols", nrep * sizeof(int32_t));
                    DevEntry &d_vals = slot(ak + "/rep_vals", nrep * sizeof(float));
                    cudaMemcpyAsync(vp(d_rows.d), hr.data(), nrep * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(vp(d_cols.d), hc.data(), nrep * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(vp(d_vals.d), hv.data(), nrep * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_);
                    DevEntry &ddot = slot(ak + "/rep_dot", (size_t)N * sizeof(float));
                    zero_dev(ddot.d, (size_t)N);
                    check_launch(tape_launch_lce_rep_dot(cfp(h), cfp(w), cfp(dlse.d),
                                                         i32v(d_rows.d), i32v(d_cols.d),
                                                         cfp(d_vals.d), (int)nrep, D, fp(ddot.d),
                                                         stream_),
                                 "tape_lce_rep_dot");
                    check_launch(tape_launch_lce_rep_loss(cfp(ddot.d), fp(loss.d), N,
                                                         st->cfg.rep_lambda, stream_),
                                 "tape_lce_rep_loss");
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::tanh || op_kind_id(o) == (uint16_t)OK::sigmoid)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                const bool is_tanh = op_kind_id(o) == (uint16_t)OK::tanh;
                const int rc = is_tanh ? tape_launch_tanh_fw(cfp(x), fp(y.d), (long long)n, stream_)
                                       : tape_launch_sigmoid_fw(cfp(x), fp(y.d), (long long)n, stream_);
                check_launch(rc, is_tanh ? "tape_tanh_fw" : "tape_sigmoid_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::mul)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_mul_fw(cfp(a), cfp(b), fp(y.d), (long long)n, stream_),
                             "tape_mul_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::scale)
            {
                shape_out(*o.out[0], o.in[0]->shape());
                const size_t n = o.in[0]->size();
                const float alpha = std::any_cast<float>(o.cache);
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), n * sizeof(float));
                check_launch(tape_launch_scale_fw(cfp(x), fp(y.d), alpha, (long long)n, stream_),
                             "tape_scale_fw");
                if (bf16) round_bf16(y.d, n);
                wrote(key(&tp, "t/", okey), bf16);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::swiglu)
            {
                const int H = std::any_cast<int>(o.cache);
                const long long rows = (long long)o.in[0]->shape()[0];
                shape_out(*o.out[0], {(size_t)rows, (size_t)H});
                CUdeviceptr gu = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)rows * H * sizeof(float));
                check_launch(tape_launch_swiglu_fw(cfp(gu), fp(y.d), H, rows, stream_),
                             "tape_swiglu_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::softmax)
            {
                const int causal_off = std::any_cast<int>(o.cache);
                const auto &sh = o.in[0]->shape();
                const int cols = (int)(sh.empty() ? 1 : sh.back());
                long long rows = 1;
                for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= (long long)sh[i];
                shape_out(*o.out[0], sh);
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_softmax_fw(cfp(x), fp(y.d), rows, cols, causal_off,
                                                    stream_),
                             "tape_softmax_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::split_qkv)
            {
                const auto &xs = o.in[0]->shape();
                const long long rows = (long long)xs[0];
                const int D = (int)(xs[1] / 3);
                for (int p = 0; p < 3; ++p)
                    shape_out(*o.out[(size_t)p], {(size_t)rows, (size_t)D});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &q = slot(key(&tp, "t/", o.out_names[0]), (size_t)rows * D * sizeof(float));
                DevEntry &k = slot(key(&tp, "t/", o.out_names[1]), (size_t)rows * D * sizeof(float));
                DevEntry &v = slot(key(&tp, "t/", o.out_names[2]), (size_t)rows * D * sizeof(float));
                check_launch(tape_launch_split_qkv_fw(cfp(x), fp(q.d), fp(k.d), fp(v.d), rows, D,
                                                      stream_),
                             "tape_split_qkv_fw");
                wrote(key(&tp, "t/", o.out_names[0]), false);
                wrote(key(&tp, "t/", o.out_names[1]), false);
                wrote(key(&tp, "t/", o.out_names[2]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::heads_split)
            {
                const auto cf = std::any_cast<attn::heads_cfg>(o.cache);
                shape_out(*o.out[0], {(size_t)cf.B * cf.H, (size_t)cf.L, (size_t)cf.D});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_heads_split_fw(cfp(x), fp(y.d), cf.B, cf.L, cf.H, cf.D,
                                                        stream_),
                             "tape_heads_split_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::heads_merge)
            {
                const auto cf = std::any_cast<attn::heads_cfg>(o.cache);
                shape_out(*o.out[0], {(size_t)cf.B * cf.L, (size_t)cf.H * cf.D});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_heads_merge_fw(cfp(x), fp(y.d), cf.B, cf.L, cf.H, cf.D,
                                                        stream_),
                             "tape_heads_merge_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::unit_norm_heads)
            {
                const auto cf = std::any_cast<attn::unit_cfg>(o.cache);
                const long long rows = (long long)(o.in[0]->size() / (size_t)cf.D);
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_unit_norm_fw(cfp(x), fp(y.d), cf.D, rows, cf.eps, stream_),
                             "tape_unit_norm_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::expand_heads)
            {
                const auto cf = std::any_cast<attn::heads_cfg>(o.cache);
                const long long rows = (long long)o.in[0]->size();
                shape_out(*o.out[0], {(size_t)rows, (size_t)cf.H});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)rows * cf.H * sizeof(float));
                check_launch(tape_launch_expand_heads_fw(cfp(x), fp(y.d), cf.H, rows, stream_),
                             "tape_expand_heads_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::row_scale)
            {
                const int D = (int)o.in[0]->shape().back();
                const long long rows = (long long)(o.in[0]->size() / (size_t)D);
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr g = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                DevEntry &y = slot(key(&tp, "t/", okey), o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_row_scale_fw(cfp(x), cfp(g), fp(y.d), rows, D, stream_),
                             "tape_row_scale_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::scalar_scale)
            {
                const long long n = (long long)o.in[0]->size();
                shape_out(*o.out[0], o.in[0]->shape());
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr s = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)n * sizeof(float));
                check_launch(tape_launch_scalar_scale_fw(cfp(x), cfp(s), fp(y.d), n, stream_),
                             "tape_scalar_scale_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::take_col)
            {
                const auto &idx = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const long long rows = (long long)idx.size();
                const int C = (int)o.in[0]->shape().back();
                shape_out(*o.out[0], {(size_t)rows, 1});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), idx);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)rows * sizeof(float));
                check_launch(tape_launch_take_col_fw(cfp(x), i64p(idp), fp(y.d), rows, C, stream_),
                             "tape_take_col_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::summary)
            {
                const auto cf = std::any_cast<rt::summary_cfg>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                shape_out(*o.out[0], {(size_t)cf.B, (size_t)D});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)cf.B * D * sizeof(float));
                check_launch(tape_launch_summary_fw(cfp(x), fp(y.d), cf.B, cf.L, D, stream_),
                             "tape_summary_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::router_balance)
            {
                const auto cf = std::any_cast<rt::router_balance_cfg>(o.cache);
                const int B = (int)o.in[0]->shape()[0];
                const int G = (int)cf.target.size();
                shape_out(*o.out[0], {1});
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                const std::string ak = key(&tp, "rb/", o.name);
                DevEntry &tg = slot(ak + "/target", (size_t)G * sizeof(float));
                DevEntry &hw = slot(ak + "/hw", (size_t)G * sizeof(float));
                cudaMemcpyAsync(vp(tg.d), cf.target.data(), (size_t)G * sizeof(float),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(vp(hw.d), cf.hw.data(), (size_t)G * sizeof(float),
                                cudaMemcpyHostToDevice, stream_);
                DevEntry &y = slot(key(&tp, "t/", okey), sizeof(float));
                check_launch(tape_launch_router_balance_fw(cfp(x), cfp(tg.d), cfp(hw.d), fp(y.d),
                                                           B, G, cf.scale, stream_),
                             "tape_router_balance_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::scatter)
            {
                const auto cf = std::any_cast<emb::scatter_cfg>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long n = (long long)cf.idx.size();
                shape_out(*o.out[0], {cf.rows, (size_t)D});
                CUdeviceptr delta = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), cf.idx);
                DevEntry &y = slot(key(&tp, "t/", okey), cf.rows * (size_t)D * sizeof(float));
                zero_dev(y.d, cf.rows * (size_t)D);
                check_launch(tape_launch_scatter_fw(cfp(delta), i64p(idp), fp(y.d), n, D, stream_),
                             "tape_scatter_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda_erase)
            {
                const auto cf = std::any_cast<gd::fcda_erase_cfg>(o.cache);
                CUdeviceptr bt = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr kp = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr ga = upload(key(&tp, "t/", o.in_names[2]), *o.in[2]);
                CUdeviceptr sp = upload(key(&tp, "t/", o.in_names[3]), *o.in[3]);
                shape_out(*o.out[0], {(size_t)cf.R, (size_t)cf.H * cf.Dk});
                DevEntry &y = slot(key(&tp, "t/", okey),
                                   (size_t)cf.R * cf.H * cf.Dk * sizeof(float));
                check_launch(tape_launch_fcda_erase_fw(cfp(bt), cfp(kp), cfp(ga), cfp(sp), fp(y.d),
                                                       cf.R, cf.H, cf.Dk, cf.G, cf.eps, stream_),
                             "tape_fcda_erase_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda_step)
            {
                const auto cf = std::any_cast<gd::fcda_step_cfg>(o.cache);
                std::vector<CUdeviceptr> ip(9);
                for (size_t i = 0; i < 9; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                shape_out(*o.out[0], {(size_t)cf.H, 1, (size_t)cf.Dv});
                shape_out(*o.out[1], {(size_t)cf.H, (size_t)cf.Dk, (size_t)cf.Dv});
                DevEntry &y = slot(key(&tp, "t/", o.out_names[0]),
                                   (size_t)cf.H * cf.Dv * sizeof(float));
                DevEntry &ys = slot(key(&tp, "t/", o.out_names[1]),
                                    (size_t)cf.H * cf.Dk * cf.Dv * sizeof(float));
                CUdeviceptr u_ptr = 0;
                if (cf.u_idx >= 0 && (size_t)cf.u_idx < o.out.size() &&
                    o.out[(size_t)cf.u_idx])
                {
                    shape_out(*o.out[(size_t)cf.u_idx], {(size_t)cf.H, 1, (size_t)cf.Dv});
                    DevEntry &yu = slot(key(&tp, "t/", o.out_names[(size_t)cf.u_idx]),
                                        (size_t)cf.H * cf.Dv * sizeof(float));
                    u_ptr = yu.d;
                }
                check_launch(tape_launch_fcda_step_fw(cfp(ip[0]), cfp(ip[1]), cfp(ip[2]),
                                                      cfp(ip[3]), cfp(ip[4]), cfp(ip[5]),
                                                      cfp(ip[6]), cfp(ip[7]), cfp(ip[8]),
                                                      fp(y.d), fp(ys.d), cf.H, cf.Dk, cf.Dv,
                                                      cf.G, u_ptr ? fp(u_ptr) : nullptr,
                                                      stream_),
                             "tape_fcda_step_fw");
                wrote(key(&tp, "t/", o.out_names[0]), false);
                wrote(key(&tp, "t/", o.out_names[1]), false);
                if (u_ptr) wrote(key(&tp, "t/", o.out_names[(size_t)cf.u_idx]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda)
            {
                auto st = std::any_cast<std::shared_ptr<gd::fcda_state<float>>>(o.cache);
                const gd::fcda_cfg &cf = st->cfg;
                const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
                std::vector<CUdeviceptr> ip(8);
                for (size_t i = 0; i < 8; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                shape_out(*o.out[0], {(size_t)cf.B, (size_t)cf.H, (size_t)L, (size_t)Dv});
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)R * L * Dv * sizeof(float));
                const std::string pk = key(&tp, "fc/", o.name);
                DevEntry &states = slot(pk + "/states", (size_t)R * L * Dk * Dv * sizeof(float));
                const size_t dd = (size_t)Dk * (size_t)Dv;
                const bool fw_smem =
                    (dd + (size_t)4 * Dk + (size_t)3 * Dv) * sizeof(float) <= 44 * 1024;
                CUdeviceptr swork_ptr = 0;
                if (!fw_smem)
                    swork_ptr = slot(pk + "/s_work", (size_t)R * dd * sizeof(float)).d;
                // Optional second output: the state after the last token, so a
                // prefill pass can hand it to the incremental decoder.  The
                // forward kernels write it directly (Sfin may be null).
                CUdeviceptr sfin_ptr = 0;
                if (o.out.size() > 1 && o.out[1])
                {
                    shape_out(*o.out[1], {(size_t)R, (size_t)Dk, (size_t)Dv});
                    DevEntry &ys = slot(key(&tp, "t/", o.out_names[1]),
                                        (size_t)R * dd * sizeof(float));
                    sfin_ptr = ys.d;
                }
                // Optional extra output: the per-token write value u_t
                // (rank-1 factor of W_t = kappa_t u_t^T, see the HippoReplay
                // table).  Written directly by the forward kernels.
                CUdeviceptr u_ptr = 0;
                if (cf.u_idx >= 0 && (size_t)cf.u_idx < o.out.size() &&
                    o.out[(size_t)cf.u_idx])
                {
                    shape_out(*o.out[(size_t)cf.u_idx], {(size_t)R, (size_t)L, (size_t)Dv});
                    DevEntry &yu = slot(key(&tp, "t/", o.out_names[(size_t)cf.u_idx]),
                                        (size_t)R * L * Dv * sizeof(float));
                    u_ptr = yu.d;
                }
                check_launch(tape_launch_fcda_fw(cfp(ip[0]), cfp(ip[1]), cfp(ip[2]), cfp(ip[3]),
                                                 cfp(ip[4]), cfp(ip[5]), cfp(ip[6]), cfp(ip[7]),
                                                 fp(y.d), fp(states.d), fp(sfin_ptr),
                                                 swork_ptr ? fp(swork_ptr) : nullptr, R, L, Dk,
                                                 Dv, G, u_ptr ? fp(u_ptr) : nullptr, stream_),
                             "tape_fcda_fw");
                wrote(key(&tp, "t/", okey), false);
                if (sfin_ptr) wrote(key(&tp, "t/", o.out_names[1]), false);
                if (u_ptr) wrote(key(&tp, "t/", o.out_names[(size_t)cf.u_idx]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda_chunk)
            {
                auto st = std::any_cast<std::shared_ptr<gd::fcda_chunk_state<float>>>(o.cache);
                const gd::fcda_chunk_cfg &cf = st->cfg;
                const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
                std::vector<CUdeviceptr> ip(9);
                for (size_t i = 0; i < 9; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                shape_out(*o.out[0], {(size_t)cf.B, (size_t)cf.H, (size_t)L, (size_t)Dv});
                shape_out(*o.out[1], {(size_t)cf.B, (size_t)cf.H * (size_t)Dk * (size_t)Dv});
                DevEntry &y = slot(key(&tp, "t/", okey), (size_t)R * L * Dv * sizeof(float));
                DevEntry &ys = slot(key(&tp, "t/", o.out_names[1]),
                                    (size_t)cf.B * cf.H * Dk * Dv * sizeof(float));
                const std::string pk = key(&tp, "fc/", o.name);
                DevEntry &states = slot(pk + "/states", (size_t)R * L * Dk * Dv * sizeof(float));
                const size_t dd = (size_t)Dk * (size_t)Dv;
                const bool fw_smem =
                    (dd + (size_t)4 * Dk + (size_t)3 * Dv) * sizeof(float) <= 44 * 1024;
                CUdeviceptr swork_ptr = 0;
                if (!fw_smem)
                    swork_ptr = slot(pk + "/s_work", (size_t)R * dd * sizeof(float)).d;
                CUdeviceptr u_ptr = 0;
                if (cf.u_idx >= 0 && (size_t)cf.u_idx < o.out.size() &&
                    o.out[(size_t)cf.u_idx])
                {
                    shape_out(*o.out[(size_t)cf.u_idx], {(size_t)R, (size_t)L, (size_t)Dv});
                    DevEntry &yu = slot(key(&tp, "t/", o.out_names[(size_t)cf.u_idx]),
                                        (size_t)R * L * Dv * sizeof(float));
                    u_ptr = yu.d;
                }
                check_launch(tape_launch_fcda_chunk_fw(
                                 cfp(ip[0]), cfp(ip[1]), cfp(ip[2]), cfp(ip[3]), cfp(ip[4]),
                                 cfp(ip[5]), cfp(ip[6]), cfp(ip[7]), cfp(ip[8]), fp(y.d),
                                 fp(states.d), fp(ys.d), swork_ptr ? fp(swork_ptr) : nullptr, R,
                                 L, Dk, Dv, G, u_ptr ? fp(u_ptr) : nullptr, stream_),
                             "tape_fcda_chunk_fw");
                wrote(key(&tp, "t/", okey), false);
                wrote(key(&tp, "t/", o.out_names[1]), false);
                if (u_ptr) wrote(key(&tp, "t/", o.out_names[(size_t)cf.u_idx]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::hippo_replay_read)
            {
                auto st = std::any_cast<std::shared_ptr<hippo_replay::read_state>>(o.cache);
                const hippo_replay::cfg &cf = st->cf;
                const int N = (int)(o.in[0]->size() / (size_t)cf.dq);
                std::vector<CUdeviceptr> ip(9);
                for (size_t i = 0; i < 9; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                shape_out(*o.out[0], {(size_t)N, (size_t)cf.dq});
                shape_out(*o.out[1], {(size_t)N, (size_t)cf.dq});
                DevEntry &ymu = slot(key(&tp, "t/", o.out_names[0]),
                                     (size_t)N * cf.dq * sizeof(float));
                DevEntry &ymb = slot(key(&tp, "t/", o.out_names[1]),
                                     (size_t)N * cf.dq * sizeof(float));
                check_launch(tape_launch_hippo_replay_read_fw(
                                 cfp(ip[0]), cfp(ip[1]), cfp(ip[2]), cfp(ip[3]), cfp(ip[4]),
                                 cfp(ip[5]), cfp(ip[6]), cfp(ip[7]), cfp(ip[8]), fp(ymu.d),
                                 fp(ymb.d), N, cf.M, cf.r, cf.P, cf.dq, cf.tau, cf.k0, cf.k1,
                                 cf.k2, stream_),
                             "tape_hippo_replay_read_fw");
                wrote(key(&tp, "t/", o.out_names[0]), false);
                wrote(key(&tp, "t/", o.out_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::moa)
            {
                // Sparse active-expert path needs host-side grouping and
                // dynamic per-expert GEMM shapes, so disable CUDA graph
                // capture/replay for this op.
                graph_enabled_ = false;
                auto st = std::any_cast<std::shared_ptr<moa::moa_state<float>>>(o.cache);
                const moa::moa_cfg &cf = st->cfg;
                const int N = cf.N, D = cf.D, E = cf.E, K = cf.K, H = cf.H;
                std::vector<CUdeviceptr> ip(o.in.size());
                for (size_t i = 0; i < o.in.size(); ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                shape_out(*o.out[0], {(size_t)N, (size_t)D});
                shape_out(*o.out[1], {1});
                DevEntry &delta = slot(key(&tp, "t/", o.out_names[0]),
                                       (size_t)N * D * sizeof(float));
                DevEntry &aux_out = slot(key(&tp, "t/", o.out_names[1]), sizeof(float));
                const std::string pk = key(&tp, "moa/", o.name);
                // Per-layer slots that must survive until backward: routing
                // metadata, counts, softmax scores and the mixed up activation.
                DevEntry &sc_up = slot(pk + "/sc_up", (size_t)N * E * sizeof(float));
                DevEntry &sc_dn = slot(pk + "/sc_dn", (size_t)N * E * sizeof(float));
                DevEntry &idx_up = slot(pk + "/idx_up", (size_t)N * K * sizeof(int));
                DevEntry &idx_dn = slot(pk + "/idx_dn", (size_t)N * K * sizeof(int));
                DevEntry &a_up = slot(pk + "/a_up", (size_t)N * K * sizeof(float));
                DevEntry &a_dn = slot(pk + "/a_dn", (size_t)N * K * sizeof(float));
                DevEntry &cnt_up = slot(pk + "/cnt_up", (size_t)E * sizeof(float));
                DevEntry &cnt_dn = slot(pk + "/cnt_dn", (size_t)E * sizeof(float));
                DevEntry &h = slot(pk + "/h", (size_t)N * H * sizeof(float));
                // Shared scratch reused across MoA ops (all ops run
                // sequentially on the stream): cuts ~0.8 GB of per-layer slots.
                const auto sk = [&](const char *nm) {
                    return key(&tp, "moa_scratch/", nm);
                };
                DevEntry &up_logits = slot(sk("up_logits"), (size_t)N * E * sizeof(float));
                DevEntry &dn_logits = slot(sk("dn_logits"), (size_t)N * E * sizeof(float));
                DevEntry &w_up = slot(sk("w_up"), (size_t)N * K * sizeof(float));
                DevEntry &w_dn = slot(sk("w_dn"), (size_t)N * K * sizeof(float));
                DevEntry &wmat_up = slot(sk("wmat_up"), (size_t)N * E * sizeof(float));
                DevEntry &wmat_dn = slot(sk("wmat_dn"), (size_t)N * E * sizeof(float));
                DevEntry &gu = slot(sk("fwd_gu"), (size_t)N * 2 * H * sizeof(float));
                DevEntry &yv = slot(sk("fwd_y"), (size_t)N * D * sizeof(float));
                DevEntry &rows_up = slot(sk("up_rows"), (size_t)N * K * sizeof(int));
                DevEntry &wts_up = slot(sk("up_wts"), (size_t)N * K * sizeof(float));
                DevEntry &rows_dn = slot(sk("dn_rows"), (size_t)N * K * sizeof(int));
                DevEntry &wts_dn = slot(sk("dn_wts"), (size_t)N * K * sizeof(float));
                DevEntry &gather =
                    slot(sk("fwd_gather"),
                         (size_t)N * (size_t)std::max(H, D) * sizeof(float));

                std::vector<int> h_idx((size_t)N * K);
                std::vector<float> h_w((size_t)N * K);
                // stage 1: up router -> mixed SwiGLU activation (only the K
                // selected experts per token are computed)
                gemm(1, 0, E, N, D, ip[1], D, ip[0], D, 0.f, up_logits.d, E);
                check_launch(tape_launch_moa_logits_add(cfp(up_logits.d), cfp(ip[2]), nullptr,
                                                        fp(up_logits.d), N, E, stream_),
                             "tape_moa_logits_add");
                check_launch(tape_launch_moa_router(cfp(up_logits.d), fp(sc_up.d),
                                                    reinterpret_cast<int *>(fp(idx_up.d)),
                                                    fp(a_up.d), fp(w_up.d), fp(wmat_up.d),
                                                    fp(cnt_up.d), N, E, K, cf.eps, stream_),
                             "tape_moa_router(up)");
                cudaMemcpyAsync(h_idx.data(), vp(idx_up.d), (size_t)N * K * sizeof(int),
                                cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_w.data(), vp(w_up.d), (size_t)N * K * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                build_moa_groups(h_idx, h_w, N, E, K, st->up_off, st->up_rows, st->up_wts);
                if (N * K > 0)
                {
                    cudaMemcpyAsync(vp(rows_up.d), st->up_rows.data(),
                                    (size_t)N * K * sizeof(int), cudaMemcpyHostToDevice,
                                    stream_);
                    cudaMemcpyAsync(vp(wts_up.d), st->up_wts.data(),
                                    (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_);
                }
                rows_up.dev = true;
                rows_up.host = false;
                wts_up.dev = true;
                wts_up.host = false;
                zero_dev(h.d, (size_t)N * H);
                for (int e = 0; e < E; ++e)
                {
                    const int off = st->up_off[(size_t)e];
                    const int M = st->up_off[(size_t)e + 1] - off;
                    if (M <= 0) continue;
                    const CUdeviceptr d_rows = rows_up.d + (size_t)off * sizeof(int);
                    const CUdeviceptr d_wts = wts_up.d + (size_t)off * sizeof(float);
                    check_launch(tape_launch_moa_gather_rows(cfp(ip[0]), i32v(d_rows), fp(gather.d),
                                                             M, D, stream_),
                                 "tape_moa_gather_rows(up)");
                    gemm(1, 0, 2 * H, M, D, ip[(size_t)(5 + 2 * e)], D, gather.d, D, 0.f, gu.d,
                         2 * H);
                    check_launch(tape_launch_moa_sparse_swiglu_acc(cfp(gu.d), i32v(d_rows),
                                                                   cfp(d_wts), fp(h.d), M, H,
                                                                   stream_),
                                 "tape_moa_sparse_swiglu_acc");
                }

                // stage 2: down router (residual on up logits) -> delta
                gemm(1, 0, E, N, H, ip[3], H, h.d, H, 0.f, dn_logits.d, E);
                check_launch(tape_launch_moa_logits_add(cfp(dn_logits.d), cfp(ip[4]),
                                                        cfp(up_logits.d), fp(dn_logits.d), N, E,
                                                        stream_),
                             "tape_moa_logits_add(res)");
                check_launch(tape_launch_moa_router(cfp(dn_logits.d), fp(sc_dn.d),
                                                    reinterpret_cast<int *>(fp(idx_dn.d)),
                                                    fp(a_dn.d), fp(w_dn.d), fp(wmat_dn.d),
                                                    fp(cnt_dn.d), N, E, K, cf.eps, stream_),
                             "tape_moa_router(down)");
                cudaMemcpyAsync(h_idx.data(), vp(idx_dn.d), (size_t)N * K * sizeof(int),
                                cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_w.data(), vp(w_dn.d), (size_t)N * K * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                build_moa_groups(h_idx, h_w, N, E, K, st->dn_off, st->dn_rows, st->dn_wts);
                if (N * K > 0)
                {
                    cudaMemcpyAsync(vp(rows_dn.d), st->dn_rows.data(),
                                    (size_t)N * K * sizeof(int), cudaMemcpyHostToDevice,
                                    stream_);
                    cudaMemcpyAsync(vp(wts_dn.d), st->dn_wts.data(),
                                    (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_);
                }
                rows_dn.dev = true;
                rows_dn.host = false;
                wts_dn.dev = true;
                wts_dn.host = false;
                zero_dev(delta.d, (size_t)N * D);
                for (int e = 0; e < E; ++e)
                {
                    const int off = st->dn_off[(size_t)e];
                    const int M = st->dn_off[(size_t)e + 1] - off;
                    if (M <= 0) continue;
                    const CUdeviceptr d_rows = rows_dn.d + (size_t)off * sizeof(int);
                    const CUdeviceptr d_wts = wts_dn.d + (size_t)off * sizeof(float);
                    check_launch(tape_launch_moa_gather_rows(cfp(h.d), i32v(d_rows), fp(gather.d),
                                                             M, H, stream_),
                                 "tape_moa_gather_rows(down)");
                    gemm(1, 0, D, M, H, ip[(size_t)(6 + 2 * e)], H, gather.d, H, 0.f, yv.d, D);
                    check_launch(tape_launch_moa_sparse_acc(cfp(yv.d), i32v(d_rows), cfp(d_wts),
                                                            fp(delta.d), M, D, stream_),
                                 "tape_moa_sparse_acc");
                }
                check_launch(tape_launch_moa_aux_fw(cfp(sc_up.d), cfp(sc_dn.d), cfp(cnt_up.d),
                                                    cfp(cnt_dn.d), fp(aux_out.d), N, E, K, cf.coef,
                                                    stream_),
                             "tape_moa_aux_fw");
                wrote(key(&tp, "t/", o.out_names[0]), false);
                wrote(key(&tp, "t/", o.out_names[1]), false);
                return;
            }
            // ---- fused meta-operator families (ops/meta.hpp, cuda_meta.cu) ----
            if (op_kind_id(o) == (uint16_t)OK::sum_all)
            {
                shape_out(*o.out[0], {1});
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                DevEntry &y = slot(key(&tp, "t/", okey), sizeof(float));
                const int nb = sum_all_blocks((long long)n);
                DevEntry &part = slot(key(&tp, "rd/", o.name + "/p"), (size_t)nb * sizeof(double));
                check_launch(tape_launch_sum_all_fw(cfp(x), reinterpret_cast<double *>(vp(part.d)),
                                                    nb, fp(y.d), (long long)n, stream_),
                             "tape_sum_all_fw");
                wrote(key(&tp, "t/", okey), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::ew_chain ||
                op_kind_id(o) == (uint16_t)OK::ew_reduce)
            {
                const bool reduce = op_kind_id(o) == (uint16_t)OK::ew_reduce;
                auto &ms = state_cref<meta::ew_state<float>>(o.cache);
                const int k = (int)ms.stages.size();
                if (k < 1 || k > 3) tape_fail("CUDA: fused chain with a bad stage count");
                const size_t n = o.in[0]->size();
                const std::vector<size_t> sh = o.in[0]->shape();
                for (size_t i = 0; i < o.out.size(); ++i)
                    shape_out(*o.out[i], (reduce && i == 0) ? std::vector<size_t>{1} : sh);
                CUdeviceptr px = eff(tp, o, 0, bf16 && o.round_inputs);
                CUdeviceptr pz = o.in.size() > 1 ? eff(tp, o, 1, bf16 && o.round_inputs)
                                                 : (CUdeviceptr)0;
                CUdeviceptr d[3] = {0, 0, 0};
                for (int j = 0; j < k; ++j)
                {
                    // ew_chain : the last stage writes y (out[0]), the others the mids
                    // ew_reduce: every stage output is a mid, y is the reduction
                    const size_t idx = reduce ? (size_t)(1 + j)
                                              : ((j == k - 1) ? (size_t)0 : (size_t)(1 + j));
                    d[j] = slot(key(&tp, "t/", o.out_names[idx]), n * sizeof(float)).d;
                }
                tape_stage_desc sd[3];
                int kk = 0;
                meta_desc(ms.stages, sd, kk);
                if (reduce)
                {
                    // chain + reduction partials in ONE kernel (same decomposition and
                    // accumulation order as the unfused sum_all), then the ordered final
                    // reduce: the last stage's output is read once instead of twice.
                    DevEntry &y = slot(key(&tp, "t/", okey), sizeof(float));
                    const int nb = sum_all_blocks((long long)n);
                    DevEntry &part =
                        slot(key(&tp, "rd/", o.name + "/p"), (size_t)nb * sizeof(double));
                    check_launch(tape_launch_ew_reduce_fw(
                                     cfp(px), pz ? cfp(pz) : nullptr,
                                     d[0] ? fp(d[0]) : nullptr, d[1] ? fp(d[1]) : nullptr,
                                     d[2] ? fp(d[2]) : nullptr,
                                     reinterpret_cast<double *>(vp(part.d)), nb, sd[0], sd[1],
                                     sd[2], k, bf16 ? 1 : 0, (long long)n, stream_),
                                 "tape_ew_reduce_fw");
                    check_launch(tape_launch_sum_all_final(
                                     reinterpret_cast<const double *>(vp(part.d)), nb, fp(y.d),
                                     stream_),
                                 "tape_sum_all_final");
                    wrote(key(&tp, "t/", okey), false);
                }
                else
                {
                    check_launch(tape_launch_ew_chain_fw(cfp(px), pz ? cfp(pz) : nullptr,
                                                         d[0] ? fp(d[0]) : nullptr,
                                                         d[1] ? fp(d[1]) : nullptr,
                                                         d[2] ? fp(d[2]) : nullptr, sd[0], sd[1],
                                                         sd[2], k, bf16 ? 1 : 0, (long long)n,
                                                         stream_),
                                 "tape_ew_chain_fw");
                }
                for (int j = 0; j < k; ++j)
                {
                    const size_t idx = reduce ? (size_t)(1 + j)
                                              : ((j == k - 1) ? (size_t)0 : (size_t)(1 + j));
                    wrote(key(&tp, "t/", o.out_names[idx]), bf16 && ms.stages[j].round);
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gemm_epi)
            {
                auto &ms = state_cref<meta::ew_state<float>>(o.cache);
                const int k = (int)ms.stages.size();
                size_t M = 0, K = 0, N = 0;
                if (ms.producer == 0)
                {
                    const auto &xs = o.in[0]->shape();
                    const auto &ws = o.in[1]->shape();
                    M = xs[0];
                    K = xs[1];
                    N = ws[0];
                }
                else
                {
                    const auto &as = o.in[0]->shape();
                    const auto &bs = o.in[1]->shape();
                    M = as[0];
                    K = as[1];
                    N = bs[1];
                }
                const std::vector<size_t> sh{M, N};
                for (auto *po : o.out) shape_out(*po, sh);
                const size_t nel = M * N;
                CUdeviceptr mid = slot(key(&tp, "t/", o.out_names[1]), nel * sizeof(float)).d;
                // the producer GEMM, without the bias (the epilogue pass adds it)
                CUdeviceptr g0 = eff(tp, o, 0, bf16 && o.round_inputs);
                CUdeviceptr g1 = eff(tp, o, 1, bf16 && o.round_inputs);
                if (ms.producer == 0)
                    gemm(1 /*T*/, 0, (int)N, (int)M, (int)K, g1, (int)K, g0, (int)K, 0.f, mid,
                         (int)N);
                else
                    gemm(0, 0, (int)N, (int)M, (int)K, g1, (int)N, g0, (int)K, 0.f, mid, (int)N);
                CUdeviceptr pb = ms.bias_slot >= 0
                                     ? eff(tp, o, (size_t)ms.bias_slot, bf16 && o.round_inputs)
                                     : (CUdeviceptr)0;
                CUdeviceptr pz = ms.z_slot >= 0
                                     ? eff(tp, o, (size_t)ms.z_slot, bf16 && o.round_inputs)
                                     : (CUdeviceptr)0;
                CUdeviceptr d[3] = {0, 0, 0};
                for (int j = 0; j < k; ++j)
                {
                    const size_t idx = (j == k - 1) ? (size_t)0 : (size_t)(2 + j);
                    d[j] = slot(key(&tp, "t/", o.out_names[idx]), nel * sizeof(float)).d;
                }
                tape_stage_desc sd[3];
                int kk = 0;
                meta_desc(ms.stages, sd, kk);
                check_launch(tape_launch_gemm_epi_epilogue(fp(mid), pb ? cfp(pb) : nullptr,
                                                           (int)N, pz ? cfp(pz) : nullptr,
                                                           d[0] ? fp(d[0]) : nullptr,
                                                           d[1] ? fp(d[1]) : nullptr,
                                                           d[2] ? fp(d[2]) : nullptr, sd[0],
                                                           sd[1], sd[2], k,
                                                           ms.gemm_round ? 1 : 0, bf16 ? 1 : 0,
                                                           (long long)nel, stream_),
                             "tape_gemm_epi_epilogue");
                wrote(key(&tp, "t/", o.out_names[1]), bf16 && ms.gemm_round);
                for (int j = 0; j < k; ++j)
                {
                    const size_t idx = (j == k - 1) ? (size_t)0 : (size_t)(2 + j);
                    wrote(key(&tp, "t/", o.out_names[idx]), bf16 && ms.stages[j].round);
                }
                return;
            }
            tape_fail("CUDA backend: unsupported forward op '" + o.kind + "'");
        }

        template <typename TapeT>
        inline void Backend::backward(TapeT &tp, op<float> &o, const BackwardConfig *bc)
        {
            std::lock_guard<std::mutex> lk(mu_);
            const bool bf16 = tp.bf16_autocast() && is_bf16_op(o);

            if (op_kind_id(o) == (uint16_t)OK::silu)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                check_launch(tape_launch_silu_bw(cfp(x), cfp(g), fp(dx), (long long)n, stream_),
                             "tape_silu_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::add)
            {
                const size_t n = o.in[0]->size();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr da = 0, db = 0;
                if (!o.gin.empty() && o.gin[0]) da = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                if (o.gin.size() > 1 && o.gin[1]) db = slot(key(&tp, "g/", o.in_names[1]), n * sizeof(float)).d;
                check_launch(tape_launch_add_bw(cfp(g), da ? fp(da) : nullptr,
                                                db ? fp(db) : nullptr, (long long)n, stream_),
                             "tape_add_bw");
                if (da) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (db) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gelu_tanh)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                check_launch(tape_launch_gelu_bw(cfp(x), cfp(g), fp(dx), (long long)n, stream_),
                             "tape_gelu_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gelu)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                check_launch(tape_launch_gelu_exact_bw(cfp(x), cfp(g), fp(dx), (long long)n,
                                                       stream_),
                             "tape_gelu_exact_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::layernorm)
            {
                const float eps = std::any_cast<float>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long rows = (long long)(o.in[0]->size() / (size_t)D);
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr g = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]),
                                            o.in[0]->size() * sizeof(float))
                                           .d
                                     : 0;
                CUdeviceptr dg = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]),
                                            o.in[1]->size() * sizeof(float))
                                           .d
                                     : 0;
                CUdeviceptr db = (o.gin.size() > 2 && o.gin[2])
                                     ? slot(key(&tp, "g/", o.in_names[2]),
                                            o.in[2]->size() * sizeof(float))
                                           .d
                                     : 0;
                check_launch(tape_launch_layernorm_bw(cfp(x), cfp(g), cfp(dy),
                                                      dx ? fp(dx) : nullptr,
                                                      dg ? fp(dg) : nullptr,
                                                      db ? fp(db) : nullptr, rows, D, eps,
                                                      stream_),
                             "tape_layernorm_bw");
                if (dx) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dg) wrote(key(&tp, "g/", o.in_names[1]), false);
                if (db) wrote(key(&tp, "g/", o.in_names[2]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::mha)
            {
                auto st = state_cref<attn::mha_state<float>>(o.cache);
                const int B = st.B, S = st.S, H = st.H, Dh = st.Dh;
                CUdeviceptr q = eff(tp, o, 0, bf16);
                CUdeviceptr k = eff(tp, o, 1, bf16);
                CUdeviceptr v = eff(tp, o, 2, bf16);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                const std::string ak = key(&tp, "mhax/", o.name);
                DevEntry &lse = slot(ak, (size_t)B * H * S * sizeof(float));
                DevEntry &dsu = slot(ak + "/d", (size_t)B * H * S * sizeof(float));
                const size_t qsz = o.in[0]->size() * sizeof(float);
                // Shared input names share one gradient buffer, which is exactly
                // what accumulate-into behaves like (q/k/v aliasing included).
                const size_t ksz = o.in[1]->size() * sizeof(float);
                const size_t vsz = o.in[2]->size() * sizeof(float);
                CUdeviceptr dq = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]), qsz).d
                                     : 0;
                CUdeviceptr dk = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]), ksz).d
                                     : 0;
                CUdeviceptr dv = (o.gin.size() > 2 && o.gin[2])
                                     ? slot(key(&tp, "g/", o.in_names[2]), vsz).d
                                     : 0;
                const int causal = st.causal ? 1 : 0;
                check_launch(tape_launch_mha_bwd_dq(cfp(q), cfp(k), cfp(v), cfp(dy), cfp(lse.d),
                                                    dq ? fp(dq) : nullptr, fp(dsu.d), B, S, H, Dh,
                                                    causal, st.scale, stream_),
                             "tape_mha_bwd_dq");
                if (dk || dv)
                    check_launch(tape_launch_mha_bwd_dkv(cfp(q), cfp(k), cfp(v), cfp(dy),
                                                        cfp(lse.d), cfp(dsu.d),
                                                        dk ? fp(dk) : nullptr,
                                                        dv ? fp(dv) : nullptr, B, S, H, Dh,
                                                        causal, st.scale, stream_),
                                 "tape_mha_bwd_dkv");
                if (dq) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dk) wrote(key(&tp, "g/", o.in_names[1]), false);
                if (dv) wrote(key(&tp, "g/", o.in_names[2]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::reshape)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                check_launch(tape_launch_add_inplace(fp(dx), cfp(dy), (long long)n, stream_),
                             "tape_add_inplace");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::vision_patch_embed)
            {
                const vis::patch_embed_cfg &cfg = state_cref<vis::patch_embed_state<float>>(o.cache).cfg;
                const int P = (int)cfg.order.size();
                const size_t win = (size_t)cfg.C * (size_t)cfg.T * (size_t)cfg.ph * (size_t)cfg.pw;
                const int O = cfg.O;
                const bool want_img = !o.gin.empty() && o.gin[0];
                const bool want_w = o.gin.size() > 1 && o.gin[1];
                const bool want_b = o.gin.size() > 2 && o.gin[2];
                if (!want_img && !want_w && !want_b) return;
                CUdeviceptr w = eff(tp, o, 1, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr ord = idx_dev(key(&tp, "idx/", o.name), cfg.order);
                DevEntry &pb = slot(key(&tp, "vpb/", o.name), (size_t)P * win * sizeof(float));
                if (want_w)
                {
                    // dW needs the gathered patch matrix from the forward pass.
                    CUdeviceptr img = eff(tp, o, 0, bf16);
                    check_launch(tape_launch_vision_patch_gather(cfp(img), i64p(ord), fp(pb.d), P,
                                                                 cfg.C, cfg.T, cfg.H, cfg.W,
                                                                 cfg.ph, cfg.pw, stream_),
                                 "tape_vision_patch_gather");
                    CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[1]),
                                          o.in[1]->size() * sizeof(float))
                                         .d;
                    gemm(0, 1, (int)win, O, P, pb.d, (int)win, g, O, 1.f, dw, (int)win);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                if (want_img)
                {
                    DevEntry &dp = slot(key(&tp, "vpd/", o.name), (size_t)P * win * sizeof(float));
                    gemm(0, 0, (int)win, P, O, w, (int)win, g, O, 0.f, dp.d, (int)win);
                    std::vector<int64_t> inv((size_t)P, 0);
                    for (int i = 0; i < P; ++i) inv[(size_t)cfg.order[(size_t)i]] = i;
                    CUdeviceptr invd = idx_dev(key(&tp, "invidx/", o.name), inv);
                    CUdeviceptr dimg = slot(key(&tp, "g/", o.in_names[0]),
                                            o.in[0]->size() * sizeof(float))
                                           .d;
                    check_launch(tape_launch_vision_patch_scatter(cfp(dp.d), i64p(invd), fp(dimg),
                                                                 P, cfg.C, cfg.T, cfg.H, cfg.W,
                                                                 cfg.ph, cfg.pw, stream_),
                                 "tape_vision_patch_scatter");
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (want_b)
                {
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[2]),
                                          o.in[2]->size() * sizeof(float))
                                         .d;
                    check_launch(tape_launch_bias_db(cfp(g), fp(db), P, O, stream_),
                                 "tape_bias_db");
                    wrote(key(&tp, "g/", o.in_names[2]), false);
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::vision_pos_embed)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const vis::pos_embed_cfg &cfg = state_cref<vis::pos_embed_state<float>>(o.cache).cfg;
                const size_t D = o.in[0]->shape().back();
                const int P = (int)(cfg.idx.size() / 4);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr idx = idx_dev(key(&tp, "idx/", o.name), cfg.idx);
                CUdeviceptr wgt = f32_dev(key(&tp, "wgt/", o.name), cfg.wgt);
                CUdeviceptr dt = slot(key(&tp, "g/", o.in_names[0]),
                                      o.in[0]->size() * sizeof(float))
                                     .d;
                check_launch(tape_launch_vision_pos_embed_bw(cfp(dy), fp(dt), i64p(idx), cfp(wgt),
                                                             P, (int)D,
                                                             (long long)(o.in[0]->size() / D),
                                                             stream_),
                             "tape_vision_pos_embed_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::vision_rope)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const vis::vision_rope_cfg &cfg = state_cref<vis::vision_rope_state<float>>(o.cache).cfg;
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr pos = idx_dev(key(&tp, "idx/", o.name), cfg.pos);
                CUdeviceptr fq = f32_dev(key(&tp, "fq/", o.name), cfg.inv_freq);
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]),
                                      o.in[0]->size() * sizeof(float))
                                     .d;
                check_launch(tape_launch_vision_rope_bw(cfp(dy), fp(dx), i64p(pos), cfp(fq),
                                                        cfg.P, cfg.H, cfg.Dh, stream_),
                             "tape_vision_rope_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::embedding)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape()[1];
                const long long n = (long long)ids.size();
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids, o.in[0]->shape()[0],
                                          "embedding");
                CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[0]),
                                      (size_t)o.in[0]->size() * sizeof(float))
                                     .d;
                check_launch(tape_launch_emb_bw(cfp(dy), i64p(idp), fp(dw), D, n, stream_),
                             "tape_emb_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gather)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto &ids = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long n = (long long)ids.size();
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                const size_t grow = o.in[0]->size() / (size_t)D;
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), ids, grow, "gather");
                CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), (size_t)o.in[0]->size() * sizeof(float)).d;
                check_launch(tape_launch_gather_bw(cfp(dy), i64p(idp), fp(dx), D, n, stream_),
                             "tape_gather_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::rmsnorm)
            {
                auto cfg = std::any_cast<std::pair<float, bool>>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const size_t rows = o.in[0]->size() / (size_t)D;
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]), o.in[0]->size() * sizeof(float)).d
                                     : 0;
                CUdeviceptr dw = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]), o.in[1]->size() * sizeof(float)).d
                                     : 0;
                int one_plus = cfg.second ? 1 : 0;
                check_launch(tape_launch_rms_bw(cfp(x), cfp(w), cfp(dy), dx ? fp(dx) : nullptr,
                                                dw ? fp(dw) : nullptr, D, cfg.first, one_plus,
                                                (unsigned)rows, stream_),
                             "tape_rms_bw");
                if (dx) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dw) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::bias_add)
            {
                const size_t n = o.in[0]->size();
                const size_t D = o.in[0]->shape().back();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d;
                    check_launch(tape_launch_add_inplace(fp(dx), cfp(g), (long long)n, stream_),
                                 "tape_add");
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    int M32 = (int)(n / D);
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[1]), D * sizeof(float)).d;
                    check_launch(tape_launch_bias_db(cfp(g), fp(db), M32, (int)D, stream_),
                                 "tape_bias_db");
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::linear)
            {
                const size_t M = o.in[0]->shape()[0], K = o.in[0]->shape()[1], N = o.in[1]->shape()[0];
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr x = eff(tp, o, 0, bf16);
                CUdeviceptr w = eff(tp, o, 1, bf16);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr dx = slot(key(&tp, "g/", o.in_names[0]), M * K * sizeof(float)).d;
                    gemm(0, 0, (int)K, (int)M, (int)N, w, (int)K, g, (int)N, 1.f, dx, (int)K);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[1]), N * K * sizeof(float)).d;
                    gemm(0, 1, (int)K, (int)N, (int)M, x, (int)K, g, (int)N, 1.f, dw, (int)K);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                if (o.in.size() > 2 && o.in[2] && !o.gin.empty() && o.gin.size() > 2 && o.gin[2])
                {
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[2]), N * sizeof(float)).d;
                    check_launch(tape_launch_bias_db(cfp(g), fp(db), (int)M, (int)N, stream_),
                                 "tape_bias_db");
                    wrote(key(&tp, "g/", o.in_names[2]), false);
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::matmul)
            {
                const size_t M = o.in[0]->shape()[0], K = o.in[0]->shape()[1], N = o.in[1]->shape()[1];
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr da = slot(key(&tp, "g/", o.in_names[0]), M * K * sizeof(float)).d;
                    gemm(1, 0, (int)K, (int)M, (int)N, b, (int)N, g, (int)N, 1.f, da, (int)K);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    CUdeviceptr db = slot(key(&tp, "g/", o.in_names[1]), K * N * sizeof(float)).d;
                    gemm(0, 1, (int)K, (int)N, (int)M, a, (int)K, g, (int)N, 1.f, db, (int)N);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::ce_head)
            {
                auto st = std::any_cast<std::shared_ptr<loss::ce_head_state<float>>>(o.cache);
                const int N = (int)o.in[0]->shape()[0], D = (int)o.in[0]->shape()[1], V = (int)o.in[1]->shape()[0];
                const std::string akey = key(&tp, "ce/", o.name);
                CeAux &a = ce_[akey];
                if (!a.logits) tape_fail("CUDA ce_head backward before forward");
                CUdeviceptr h = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr gout = grad_ptr(tp, o.out_names[0]);
                float scale = (bc ? bc->ce_scale : 1.f) / (float)N;
                check_launch(tape_launch_dlogits(cfp(a.logits), cfp(a.lse), i64p(a.tgt), cfp(gout),
                                                 fp(a.work), scale, N, V, stream_),
                             "tape_dlogits");
                if (!o.gin.empty() && o.gin[0])
                {
                    CUdeviceptr dh = slot(key(&tp, "g/", o.in_names[0]), (size_t)N * D * sizeof(float)).d;
                    gemm(0, 0, D, N, V, w, D, a.work, V, 1.f, dh, D);
                    wrote(key(&tp, "g/", o.in_names[0]), false);
                }
                if (!o.gin.empty() && o.gin[1])
                {
                    CUdeviceptr dw = slot(key(&tp, "g/", o.in_names[1]), (size_t)V * D * sizeof(float)).d;
                    gemm(0, 1, D, V, N, h, D, a.work, V, 1.f, dw, D);
                    wrote(key(&tp, "g/", o.in_names[1]), false);
                }
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::linear_ce)
            {
                // Replay the vocabulary tiles: P = softmax - onehot per tile,
                // then fold it into dHidden / dWeight straight away.
                auto st = std::any_cast<std::shared_ptr<loss::linear_ce_state<float>>>(o.cache);
                const auto &hs = o.in[0]->shape();
                const auto &ws = o.in[1]->shape();
                const int N = (int)hs[0], D = (int)hs[1], V = (int)ws[0];
                const int C = std::max(1, std::min(V, st->cfg.chunk));
                const float scale = (bc ? bc->ce_scale : 1.f) / (float)N;
                CUdeviceptr h = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr w = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr gout = grad_ptr(tp, o.out_names[0]);
                const std::string ak = key(&tp, "lce/", o.name);
                DevEntry &dtile = slot(ak + "/tile", (size_t)N * C * sizeof(float));
                DevEntry &dlse = slot(ak + "/lse", (size_t)N * sizeof(float));
                DevEntry &dtgt = slot(ak + "/tgt", (size_t)N * sizeof(int64_t));
                // ---- TokenTrace gate + docs/Backward.md repeat penalty -------
                // row_w lives on the host (the driver sets it after the forward)
                // and is uploaded here; the penalty's <W^rep>_p comes from the
                // forward's `rep_dot` slot and its sparse triplets are re-sent
                // (they are the same host-side W^rep the forward used).
                const float *rowscale = nullptr;
                if (st->cfg.row_w.size() == (size_t)N)
                {
                    DevEntry &drw = slot(ak + "/row_w", (size_t)N * sizeof(float));
                    cudaMemcpyAsync(vp(drw.d), st->cfg.row_w.data(), (size_t)N * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_);
                    rowscale = cfp(drw.d);
                }
                const float lam = st->cfg.rep_lambda;
                const bool rep_on = lam != 0.f && !st->cfg.rep.empty();
                const float *repdot = nullptr;
                size_t nrep = 0;
                DevEntry *d_rep_rows = nullptr, *d_rep_cols = nullptr, *d_rep_vals = nullptr;
                if (rep_on)
                {
                    DevEntry &ddot = slot(ak + "/rep_dot", (size_t)N * sizeof(float));
                    repdot = cfp(ddot.d);
                    nrep = st->cfg.rep.size();
                    std::vector<int32_t> hr(nrep), hc(nrep);
                    std::vector<float> hv(nrep);
                    for (size_t i = 0; i < nrep; ++i)
                    {
                        hr[i] = st->cfg.rep[i].row;
                        hc[i] = st->cfg.rep[i].vocab;
                        hv[i] = st->cfg.rep[i].w;
                    }
                    d_rep_rows = &slot(ak + "/rep_rows", nrep * sizeof(int32_t));
                    d_rep_cols = &slot(ak + "/rep_cols", nrep * sizeof(int32_t));
                    d_rep_vals = &slot(ak + "/rep_vals", nrep * sizeof(float));
                    cudaMemcpyAsync(vp(d_rep_rows->d), hr.data(), nrep * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(vp(d_rep_cols->d), hc.data(), nrep * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(vp(d_rep_vals->d), hv.data(), nrep * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_);
                }
                const bool want_h = !o.gin.empty() && o.gin[0];
                const bool want_w = !o.gin.empty() && o.gin[1];
                CUdeviceptr dh = 0, dw = 0;
                if (want_h) dh = slot(key(&tp, "g/", o.in_names[0]), (size_t)N * D * sizeof(float)).d;
                if (want_w) dw = slot(key(&tp, "g/", o.in_names[1]), (size_t)V * D * sizeof(float)).d;
                for (int v0 = 0; v0 < V; v0 += C)
                {
                    const int c = std::min(C, V - v0);
                    gemm(1, 0, c, N, D, w + (size_t)v0 * D * sizeof(float), D, h, D, 0.f,
                         dtile.d, c);
                    check_launch(tape_launch_lce_prob(fp(dtile.d), cfp(dlse.d), i64p(dtgt.d),
                                                      cfp(gout), rowscale, repdot, lam, c, v0,
                                                      scale, (unsigned)N, stream_),
                                 "tape_lce_prob");
                    if (rep_on)
                        check_launch(tape_launch_lce_rep_add(fp(dtile.d), cfp(h), cfp(w),
                                                             cfp(dlse.d), i32v(d_rep_rows->d),
                                                             i32v(d_rep_cols->d),
                                                             cfp(d_rep_vals->d), (int)nrep, D, c,
                                                             v0, scale * lam, stream_),
                                     "tape_lce_rep_add");
                    if (want_h)
                        gemm(0, 0, D, N, c, w + (size_t)v0 * D * sizeof(float), D, dtile.d, c,
                             1.f, dh, D);
                    if (want_w)
                        gemm(0, 1, D, c, N, h, D, dtile.d, c, 1.f,
                             dw + (size_t)v0 * D * sizeof(float), D);
                }
                if (want_h) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (want_w) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::tanh || op_kind_id(o) == (uint16_t)OK::sigmoid)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr yout = upload(key(&tp, "t/", o.out_names[0]), *o.out[0]);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float));
                const bool is_tanh = op_kind_id(o) == (uint16_t)OK::tanh;
                const int rc = is_tanh ? tape_launch_tanh_bw(cfp(yout), cfp(g), fp(dx.d),
                                                             (long long)n, stream_)
                                       : tape_launch_sigmoid_bw(cfp(yout), cfp(g), fp(dx.d),
                                                                (long long)n, stream_);
                check_launch(rc, is_tanh ? "tape_tanh_bw" : "tape_sigmoid_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::mul)
            {
                const size_t n = o.in[0]->size();
                CUdeviceptr a = eff(tp, o, 0, bf16), b = eff(tp, o, 1, bf16);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr da = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d
                                     : 0;
                CUdeviceptr db = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]), n * sizeof(float)).d
                                     : 0;
                check_launch(tape_launch_mul_bw(cfp(a), cfp(b), cfp(g), da ? fp(da) : nullptr,
                                                db ? fp(db) : nullptr, (long long)n, stream_),
                             "tape_mul_bw");
                if (da) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (db) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::scale)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                const float alpha = std::any_cast<float>(o.cache);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float));
                check_launch(tape_launch_scale_bw(cfp(g), fp(dx.d), alpha, (long long)n, stream_),
                             "tape_scale_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::swiglu)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const int H = std::any_cast<int>(o.cache);
                const long long rows = (long long)o.in[0]->shape()[0];
                CUdeviceptr gu = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dgu = slot(key(&tp, "g/", o.in_names[0]),
                                     o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_swiglu_bw(cfp(gu), cfp(g), fp(dgu.d), H, rows, stream_),
                             "tape_swiglu_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::softmax)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                CUdeviceptr yout = upload(key(&tp, "t/", o.out_names[0]), *o.out[0]);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                const auto &sh = o.out[0]->shape();
                const int cols = (int)(sh.empty() ? 1 : sh.back());
                long long rows = 1;
                for (size_t i = 0; i + 1 < sh.size(); ++i) rows *= (long long)sh[i];
                check_launch(tape_launch_softmax_bw(cfp(yout), cfp(dy), fp(dx.d), rows, cols,
                                                    stream_),
                             "tape_softmax_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::split_qkv)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto &xs = o.in[0]->shape();
                const long long rows = (long long)xs[0];
                const int D = (int)(xs[1] / 3);
                CUdeviceptr gq = (o.gout.size() > 0 && o.gout[0]) ? grad_ptr(tp, o.out_names[0]) : 0;
                CUdeviceptr gk = (o.gout.size() > 1 && o.gout[1]) ? grad_ptr(tp, o.out_names[1]) : 0;
                CUdeviceptr gv = (o.gout.size() > 2 && o.gout[2]) ? grad_ptr(tp, o.out_names[2]) : 0;
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_split_qkv_bw(gq ? cfp(gq) : nullptr,
                                                      gk ? cfp(gk) : nullptr,
                                                      gv ? cfp(gv) : nullptr, fp(dx.d), rows, D,
                                                      stream_),
                             "tape_split_qkv_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::heads_split)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<attn::heads_cfg>(o.cache);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_heads_split_bw(cfp(g), fp(dx.d), cf.B, cf.L, cf.H, cf.D,
                                                        stream_),
                             "tape_heads_split_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::heads_merge)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<attn::heads_cfg>(o.cache);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_heads_merge_bw(cfp(g), fp(dx.d), cf.B, cf.L, cf.H, cf.D,
                                                        stream_),
                             "tape_heads_merge_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::unit_norm_heads)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<attn::unit_cfg>(o.cache);
                const long long rows = (long long)(o.in[0]->size() / (size_t)cf.D);
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_unit_norm_bw(cfp(x), cfp(g), fp(dx.d), cf.D, rows, cf.eps,
                                                      stream_),
                             "tape_unit_norm_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::expand_heads)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<attn::heads_cfg>(o.cache);
                const long long rows = (long long)o.in[0]->size();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_expand_heads_bw(cfp(g), fp(dx.d), cf.H, rows, stream_),
                             "tape_expand_heads_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::row_scale)
            {
                const int D = (int)o.in[0]->shape().back();
                const long long rows = (long long)(o.in[0]->size() / (size_t)D);
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr g = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]),
                                            o.in[0]->size() * sizeof(float)).d
                                     : 0;
                CUdeviceptr dg = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]),
                                            o.in[1]->size() * sizeof(float)).d
                                     : 0;
                check_launch(tape_launch_row_scale_bw(cfp(x), cfp(g), cfp(dy),
                                                      dx ? fp(dx) : nullptr,
                                                      dg ? fp(dg) : nullptr, rows, D, stream_),
                             "tape_row_scale_bw");
                if (dx) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dg) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::scalar_scale)
            {
                const long long n = (long long)o.in[0]->size();
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr s = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr dy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dx = (!o.gin.empty() && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]),
                                            (size_t)n * sizeof(float)).d
                                     : 0;
                CUdeviceptr ds = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]), sizeof(float)).d
                                     : 0;
                check_launch(tape_launch_scalar_scale_bw(cfp(x), cfp(s), cfp(dy),
                                                         dx ? fp(dx) : nullptr,
                                                         ds ? fp(ds) : nullptr, n, stream_),
                             "tape_scalar_scale_bw");
                if (dx) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (ds) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::take_col)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto &idx = std::any_cast<const std::vector<int64_t> &>(o.cache);
                const long long rows = (long long)idx.size();
                const int C = (int)o.in[0]->shape().back();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), idx);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_take_col_bw(cfp(g), i64p(idp), fp(dx.d), rows, C, stream_),
                             "tape_take_col_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::summary)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<rt::summary_cfg>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_summary_bw(cfp(g), fp(dx.d), cf.B, cf.L, D, stream_),
                             "tape_summary_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::router_balance)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<rt::router_balance_cfg>(o.cache);
                const int B = (int)o.in[0]->shape()[0];
                const int G = (int)cf.target.size();
                CUdeviceptr x = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                const std::string ak = key(&tp, "rb/", o.name);
                DevEntry &tg = slot(ak + "/target", (size_t)G * sizeof(float));
                DevEntry &hw = slot(ak + "/hw", (size_t)G * sizeof(float));
                CUdeviceptr gout = grad_ptr(tp, o.out_names[0]);
                DevEntry &ds = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                const float aux_scale = bc ? bc->aux_scale : 1.f;
                check_launch(tape_launch_router_balance_bw(cfp(x), cfp(tg.d), cfp(hw.d), cfp(gout),
                                                           fp(ds.d), B, G, aux_scale, cf.scale,
                                                           stream_),
                             "tape_router_balance_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::scatter)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const auto cf = std::any_cast<emb::scatter_cfg>(o.cache);
                const int D = (int)o.in[0]->shape().back();
                const long long n = (long long)cf.idx.size();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr idp = idx_dev(key(&tp, "idx/", o.name), cf.idx);
                DevEntry &dd = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_scatter_bw(cfp(g), i64p(idp), fp(dd.d), n, D, stream_),
                             "tape_scatter_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda_erase)
            {
                const auto cf = std::any_cast<gd::fcda_erase_cfg>(o.cache);
                CUdeviceptr bt = upload(key(&tp, "t/", o.in_names[0]), *o.in[0]);
                CUdeviceptr kp = upload(key(&tp, "t/", o.in_names[1]), *o.in[1]);
                CUdeviceptr ga = upload(key(&tp, "t/", o.in_names[2]), *o.in[2]);
                CUdeviceptr sp = upload(key(&tp, "t/", o.in_names[3]), *o.in[3]);
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dbt = (!o.gin.empty() && o.gin[0])
                                      ? slot(key(&tp, "g/", o.in_names[0]),
                                             o.in[0]->size() * sizeof(float)).d
                                      : 0;
                CUdeviceptr dkp = (o.gin.size() > 1 && o.gin[1])
                                      ? slot(key(&tp, "g/", o.in_names[1]),
                                             o.in[1]->size() * sizeof(float)).d
                                      : 0;
                CUdeviceptr dga = (o.gin.size() > 2 && o.gin[2])
                                      ? slot(key(&tp, "g/", o.in_names[2]),
                                             o.in[2]->size() * sizeof(float)).d
                                      : 0;
                CUdeviceptr dsp = (o.gin.size() > 3 && o.gin[3])
                                      ? slot(key(&tp, "g/", o.in_names[3]),
                                             o.in[3]->size() * sizeof(float)).d
                                      : 0;
                check_launch(tape_launch_fcda_erase_bw(cfp(bt), cfp(kp), cfp(ga), cfp(sp), cfp(g),
                                                       dbt ? fp(dbt) : nullptr,
                                                       dkp ? fp(dkp) : nullptr,
                                                       dga ? fp(dga) : nullptr,
                                                       dsp ? fp(dsp) : nullptr, cf.R, cf.H,
                                                       cf.Dk, cf.G, cf.eps, stream_),
                             "tape_fcda_erase_bw");
                if (dbt) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dkp) wrote(key(&tp, "g/", o.in_names[1]), false);
                if (dga) wrote(key(&tp, "g/", o.in_names[2]), false);
                if (dsp) wrote(key(&tp, "g/", o.in_names[3]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda)
            {
                auto st = std::any_cast<std::shared_ptr<gd::fcda_state<float>>>(o.cache);
                const gd::fcda_cfg &cf = st->cfg;
                const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
                std::vector<CUdeviceptr> ip(8);
                for (size_t i = 0; i < 8; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                CUdeviceptr dop = grad_ptr(tp, o.out_names[0]);
                const std::string pk = key(&tp, "fc/", o.name);
                DevEntry &states = slot(pk + "/states", (size_t)R * L * Dk * Dv * sizeof(float));
                const size_t dd = (size_t)Dk * (size_t)Dv;
                const bool bw_smem =
                    (dd + (size_t)4 * Dk + (size_t)8 * Dv + 256) * sizeof(float) <= 44 * 1024;
                CUdeviceptr adj_ptr = 0;
                if (!bw_smem)
                    adj_ptr = slot(pk + "/bwd_adj", (size_t)R * dd * sizeof(float)).d;
                auto gslot = [&](size_t i) -> CUdeviceptr {
                    if (i >= o.gin.size() || !o.gin[i]) return 0;
                    return slot(key(&tp, "g/", o.in_names[i]),
                                o.in[i]->size() * sizeof(float)).d;
                };
                CUdeviceptr dq = gslot(0), dk = gslot(1), dv = gslot(2), db = gslot(3);
                CUdeviceptr dw = gslot(4), dal = gslot(5), ds = gslot(6), dga = gslot(7);
                float *fcda_scratch = nullptr;
                const int fcda_C = 8;
                if (Dv % fcda_C == 0 && G % fcda_C == 0)
                {
                    const size_t n_scratch =
                        (size_t)4 * (size_t)fcda_C * (size_t)R * (size_t)L * (size_t)Dk +
                        (size_t)fcda_C * (size_t)R * (size_t)L;
                    DevEntry &fs = slot(key(&tp, "fcda_scratch/", std::string()), n_scratch * sizeof(float));
                    fs.dev = true;
                    fs.host = false;
                    fs.rounded = false;
                    fcda_scratch = fp(fs.d);
                }
                check_launch(tape_launch_fcda_bw(cfp(ip[0]), cfp(ip[1]), cfp(ip[2]), cfp(ip[3]),
                                                 cfp(ip[4]), cfp(ip[5]), cfp(ip[6]), cfp(ip[7]),
                                                 cfp(dop), cfp(states.d),
                                                 dq ? fp(dq) : nullptr, dk ? fp(dk) : nullptr,
                                                 dv ? fp(dv) : nullptr, db ? fp(db) : nullptr,
                                                 dw ? fp(dw) : nullptr, dal ? fp(dal) : nullptr,
                                                 ds ? fp(ds) : nullptr, dga ? fp(dga) : nullptr,
                                                 adj_ptr ? fp(adj_ptr) : nullptr, R, L, Dk, Dv,
                                                 G, stream_, fcda_scratch),
                             "tape_fcda_bw");
                if (dq) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dk) wrote(key(&tp, "g/", o.in_names[1]), false);
                if (dv) wrote(key(&tp, "g/", o.in_names[2]), false);
                if (db) wrote(key(&tp, "g/", o.in_names[3]), false);
                if (dw) wrote(key(&tp, "g/", o.in_names[4]), false);
                if (dal) wrote(key(&tp, "g/", o.in_names[5]), false);
                if (ds) wrote(key(&tp, "g/", o.in_names[6]), false);
                if (dga) wrote(key(&tp, "g/", o.in_names[7]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::fcda_chunk)
            {
                auto st = std::any_cast<std::shared_ptr<gd::fcda_chunk_state<float>>>(o.cache);
                const gd::fcda_chunk_cfg &cf = st->cfg;
                const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
                std::vector<CUdeviceptr> ip(8);
                for (size_t i = 0; i < 8; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                CUdeviceptr dop = grad_ptr(tp, o.out_names[0]);
                const std::string pk = key(&tp, "fc/", o.name);
                DevEntry &states = slot(pk + "/states", (size_t)R * L * Dk * Dv * sizeof(float));
                const size_t dd = (size_t)Dk * (size_t)Dv;
                const bool bw_smem =
                    (dd + (size_t)4 * Dk + (size_t)8 * Dv + 256) * sizeof(float) <= 44 * 1024;
                CUdeviceptr adj_ptr = 0;
                if (!bw_smem)
                    adj_ptr = slot(pk + "/bwd_adj", (size_t)R * dd * sizeof(float)).d;
                auto gslot = [&](size_t i) -> CUdeviceptr {
                    if (i >= o.gin.size() || !o.gin[i]) return 0;
                    return slot(key(&tp, "g/", o.in_names[i]),
                                o.in[i]->size() * sizeof(float)).d;
                };
                CUdeviceptr dq = gslot(0), dk = gslot(1), dv = gslot(2), db = gslot(3);
                CUdeviceptr dw = gslot(4), dal = gslot(5), ds = gslot(6), dga = gslot(7);
                CUdeviceptr dsin = gslot(8);
                check_launch(tape_launch_fcda_chunk_bw(
                                 cfp(ip[0]), cfp(ip[1]), cfp(ip[2]), cfp(ip[3]), cfp(ip[4]),
                                 cfp(ip[5]), cfp(ip[6]), cfp(ip[7]), cfp(dop), cfp(states.d),
                                 dq ? fp(dq) : nullptr, dk ? fp(dk) : nullptr,
                                 dv ? fp(dv) : nullptr, db ? fp(db) : nullptr,
                                 dw ? fp(dw) : nullptr, dal ? fp(dal) : nullptr,
                                 ds ? fp(ds) : nullptr, dga ? fp(dga) : nullptr,
                                 dsin ? fp(dsin) : nullptr, adj_ptr ? fp(adj_ptr) : nullptr, R,
                                 L, Dk, Dv, G, stream_),
                             "tape_fcda_chunk_bw");
                if (dq) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dk) wrote(key(&tp, "g/", o.in_names[1]), false);
                if (dv) wrote(key(&tp, "g/", o.in_names[2]), false);
                if (db) wrote(key(&tp, "g/", o.in_names[3]), false);
                if (dw) wrote(key(&tp, "g/", o.in_names[4]), false);
                if (dal) wrote(key(&tp, "g/", o.in_names[5]), false);
                if (ds) wrote(key(&tp, "g/", o.in_names[6]), false);
                if (dga) wrote(key(&tp, "g/", o.in_names[7]), false);
                if (dsin) wrote(key(&tp, "g/", o.in_names[8]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::hippo_replay_read)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                auto st = std::any_cast<std::shared_ptr<hippo_replay::read_state>>(o.cache);
                const hippo_replay::cfg &cf = st->cf;
                const int N = (int)(o.in[0]->size() / (size_t)cf.dq);
                std::vector<CUdeviceptr> ip(9);
                for (size_t i = 0; i < 9; ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                CUdeviceptr gmu = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr gmb = grad_ptr(tp, o.out_names[1]);
                if (!gmu && !gmb) return;
                if (!gmu) gmu = slot(key(&tp, "t/", o.out_names[0]), sizeof(float)).d;
                if (!gmb) gmb = slot(key(&tp, "t/", o.out_names[1]), sizeof(float)).d;
                DevEntry &gd = slot(key(&tp, "g/", o.in_names[0]),
                                    o.in[0]->size() * sizeof(float));
                check_launch(tape_launch_hippo_replay_read_bw(
                                 cfp(ip[0]), cfp(ip[1]), cfp(ip[2]), cfp(ip[3]), cfp(ip[4]),
                                 cfp(ip[5]), cfp(ip[6]), cfp(ip[7]), cfp(ip[8]), cfp(gmu),
                                 cfp(gmb), fp(gd.d), N, cf.M, cf.r, cf.P, cf.dq, cf.tau, cf.k0,
                                 cf.k1, cf.k2, stream_),
                             "tape_hippo_replay_read_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::moa)
            {
                auto st = std::any_cast<std::shared_ptr<moa::moa_state<float>>>(o.cache);
                const moa::moa_cfg &cf = st->cfg;
                const int N = cf.N, D = cf.D, E = cf.E, K = cf.K, H = cf.H;
                std::vector<CUdeviceptr> ip(o.in.size());
                for (size_t i = 0; i < o.in.size(); ++i)
                    ip[i] = upload(key(&tp, "t/", o.in_names[i]), *o.in[i]);
                CUdeviceptr G = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr gaux = grad_ptr(tp, o.out_names[1]);
                const std::string pk = key(&tp, "moa/", o.name);
                DevEntry &sc_up = slot(pk + "/sc_up", (size_t)N * E * sizeof(float));
                DevEntry &sc_dn = slot(pk + "/sc_dn", (size_t)N * E * sizeof(float));
                DevEntry &idx_up = slot(pk + "/idx_up", (size_t)N * K * sizeof(int));
                DevEntry &idx_dn = slot(pk + "/idx_dn", (size_t)N * K * sizeof(int));
                DevEntry &a_up = slot(pk + "/a_up", (size_t)N * K * sizeof(float));
                DevEntry &a_dn = slot(pk + "/a_dn", (size_t)N * K * sizeof(float));
                DevEntry &cnt_up = slot(pk + "/cnt_up", (size_t)E * sizeof(float));
                DevEntry &cnt_dn = slot(pk + "/cnt_dn", (size_t)E * sizeof(float));
                DevEntry &h = slot(pk + "/h", (size_t)N * H * sizeof(float));
                const auto sk = [&](const char *nm) {
                    return key(&tp, "moa_scratch/", nm);
                };
                DevEntry &rows_up = slot(sk("up_rows"), (size_t)N * K * sizeof(int));
                DevEntry &wts_up = slot(sk("up_wts"), (size_t)N * K * sizeof(float));
                DevEntry &rows_dn = slot(sk("dn_rows"), (size_t)N * K * sizeof(int));
                DevEntry &wts_dn = slot(sk("dn_wts"), (size_t)N * K * sizeof(float));
                DevEntry &dh = slot(sk("bwd_dh"), (size_t)N * H * sizeof(float));
                DevEntry &gs = slot(sk("bwd_gs"), (size_t)N * D * sizeof(float));
                DevEntry &gu = slot(sk("bwd_gu"), (size_t)N * 2 * H * sizeof(float));
                DevEntry &dgu = slot(sk("bwd_dgu"), (size_t)N * 2 * H * sizeof(float));
                DevEntry &dl_up = slot(sk("bwd_dl_up"), (size_t)N * E * sizeof(float));
                DevEntry &dl_dn = slot(sk("bwd_dl_dn"), (size_t)N * E * sizeof(float));
                DevEntry &ds_up = slot(sk("bwd_ds_up"), (size_t)N * E * sizeof(float));
                DevEntry &ds_dn = slot(sk("bwd_ds_dn"), (size_t)N * E * sizeof(float));
                DevEntry &dwr_up = slot(sk("bwd_dwr_up"), (size_t)N * E * sizeof(float));
                DevEntry &dwr_dn = slot(sk("bwd_dwr_dn"), (size_t)N * E * sizeof(float));
                DevEntry &gather = slot(sk("bwd_gather"),
                                        (size_t)N * (size_t)std::max(H, D) * sizeof(float));
                DevEntry &dhg = slot(sk("bwd_dhg"), (size_t)N * H * sizeof(float));
                DevEntry &dxg = slot(sk("bwd_dxg"), (size_t)N * D * sizeof(float));

                if (!st->up_rows.empty())
                {
                    cudaMemcpyAsync(vp(rows_up.d), st->up_rows.data(),
                                    st->up_rows.size() * sizeof(int), cudaMemcpyHostToDevice,
                                    stream_);
                    cudaMemcpyAsync(vp(wts_up.d), st->up_wts.data(),
                                    st->up_wts.size() * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_);
                }
                if (!st->dn_rows.empty())
                {
                    cudaMemcpyAsync(vp(rows_dn.d), st->dn_rows.data(),
                                    st->dn_rows.size() * sizeof(int), cudaMemcpyHostToDevice,
                                    stream_);
                    cudaMemcpyAsync(vp(wts_dn.d), st->dn_wts.data(),
                                    st->dn_wts.size() * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_);
                }
                rows_up.dev = true;
                rows_up.host = false;
                wts_up.dev = true;
                wts_up.host = false;
                rows_dn.dev = true;
                rows_dn.host = false;
                wts_dn.dev = true;
                wts_dn.host = false;

                std::vector<CUdeviceptr> gp(o.in.size(), 0);
                for (size_t i = 0; i < o.in.size(); ++i)
                    if (i < o.gin.size() && o.gin[i])
                        gp[i] = slot(key(&tp, "g/", o.in_names[i]),
                                     o.in[i]->size() * sizeof(float)).d;

                zero_dev(dh.d, (size_t)N * H);
                zero_dev(dl_up.d, (size_t)N * E);
                zero_dev(dl_dn.d, (size_t)N * E);
                zero_dev(dwr_up.d, (size_t)N * E);
                zero_dev(dwr_dn.d, (size_t)N * E);
                const float aux_scale = bc ? bc->aux_scale : 1.f;
                check_launch(tape_launch_moa_aux_grad(cfp(gaux), cfp(cnt_up.d), cfp(cnt_dn.d),
                                                      fp(ds_up.d), fp(ds_dn.d), N, E, K, cf.coef,
                                                      aux_scale, stream_),
                             "tape_moa_aux_grad");

                // delta path: sparse down experts (selected tokens only)
                for (int e = 0; e < E; ++e)
                {
                    const int off = st->dn_off[(size_t)e];
                    const int M = st->dn_off[(size_t)e + 1] - off;
                    if (M <= 0) continue;
                    const CUdeviceptr d_rows = rows_dn.d + (size_t)off * sizeof(int);
                    const CUdeviceptr d_wts = wts_dn.d + (size_t)off * sizeof(float);
                    check_launch(tape_launch_moa_gather_rows(cfp(h.d), i32v(d_rows), fp(gather.d),
                                                             M, H, stream_),
                                 "tape_moa_gather_rows(down-bwd)");
                    check_launch(tape_launch_moa_gather_rows_scale(cfp(G), i32v(d_rows),
                                                                    cfp(d_wts), fp(gs.d), M, D,
                                                                    stream_),
                                 "tape_moa_gather_rows_scale");
                    if (gp[(size_t)(6 + 2 * e)])
                        gemm(0, 1, H, D, M, gather.d, H, gs.d, D, 1.f,
                             gp[(size_t)(6 + 2 * e)], H);
                    gemm(0, 0, H, M, D, ip[(size_t)(6 + 2 * e)], H, gs.d, D, 0.f, dhg.d, H);
                    check_launch(tape_launch_moa_scatter_add_dot(
                                     cfp(dhg.d), i32v(d_rows), cfp(gather.d), cfp(d_wts),
                                     fp(dh.d), fp(dwr_dn.d), E, e, M, H, stream_),
                                 "tape_moa_scatter_add_dot");
                }
                check_launch(tape_launch_moa_topk_adj(fp(ds_dn.d), cfp(a_dn.d), cfp(dwr_dn.d),
                                                      reinterpret_cast<const int *>(fp(idx_dn.d)),
                                                      N, E, K, cf.eps, stream_),
                             "tape_moa_topk_adj(down)");
                check_launch(tape_launch_moa_softmax_bwd(cfp(sc_dn.d), cfp(ds_dn.d), fp(dl_dn.d),
                                                         N, E, 1, stream_),
                             "tape_moa_softmax_bwd(down)");
                if (gp[3]) gemm(0, 1, H, E, N, h.d, H, dl_dn.d, E, 1.f, gp[3], H);
                if (gp[4])
                    check_launch(tape_launch_moa_bias_db(cfp(dl_dn.d), fp(gp[4]), N, E, stream_),
                                 "tape_moa_bias_db");
                gemm(0, 0, H, N, E, ip[3], H, dl_dn.d, E, 1.f, dh.d, H);
                cudaMemcpyAsync(vp(dl_up.d), vp(dl_dn.d), (size_t)N * E * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_);

                // up experts + SwiGLU (selected tokens only)
                for (int e = 0; e < E; ++e)
                {
                    const int off = st->up_off[(size_t)e];
                    const int M = st->up_off[(size_t)e + 1] - off;
                    if (M <= 0) continue;
                    const CUdeviceptr d_rows = rows_up.d + (size_t)off * sizeof(int);
                    const CUdeviceptr d_wts = wts_up.d + (size_t)off * sizeof(float);
                    check_launch(tape_launch_moa_gather_rows(cfp(ip[0]), i32v(d_rows),
                                                             fp(gather.d), M, D, stream_),
                                 "tape_moa_gather_rows(up-bwd)");
                    gemm(1, 0, 2 * H, M, D, ip[(size_t)(5 + 2 * e)], D, gather.d, D, 0.f, gu.d,
                         2 * H);
                    check_launch(tape_launch_moa_sparse_swiglu_bw(
                                     cfp(gu.d), cfp(dh.d), i32v(d_rows), cfp(d_wts), fp(dgu.d),
                                     fp(dwr_up.d), E, e, M, H, stream_),
                                 "tape_moa_sparse_swiglu_bw");
                    if (gp[(size_t)(5 + 2 * e)])
                        gemm(0, 1, D, 2 * H, M, gather.d, D, dgu.d, 2 * H, 1.f,
                             gp[(size_t)(5 + 2 * e)], D);
                    if (gp[0])
                    {
                        gemm(0, 0, D, M, 2 * H, ip[(size_t)(5 + 2 * e)], D, dgu.d, 2 * H, 0.f,
                             dxg.d, D);
                        check_launch(tape_launch_moa_scatter_add(cfp(dxg.d), i32v(d_rows),
                                                                 fp(gp[0]), M, D, stream_),
                                     "tape_moa_scatter_add(dx)");
                    }
                }
                check_launch(tape_launch_moa_topk_adj(fp(ds_up.d), cfp(a_up.d), cfp(dwr_up.d),
                                                      reinterpret_cast<const int *>(fp(idx_up.d)),
                                                      N, E, K, cf.eps, stream_),
                             "tape_moa_topk_adj(up)");
                check_launch(tape_launch_moa_softmax_bwd(cfp(sc_up.d), cfp(ds_up.d), fp(dl_up.d),
                                                         N, E, 1, stream_),
                             "tape_moa_softmax_bwd(up)");
                if (gp[1]) gemm(0, 1, D, E, N, ip[0], D, dl_up.d, E, 1.f, gp[1], D);
                if (gp[2])
                    check_launch(tape_launch_moa_bias_db(cfp(dl_up.d), fp(gp[2]), N, E, stream_),
                                 "tape_moa_bias_db");
                if (gp[0]) gemm(0, 0, D, N, E, ip[1], D, dl_up.d, E, 1.f, gp[0], D);
                for (size_t i = 0; i < gp.size(); ++i)
                    if (gp[i]) wrote(key(&tp, "g/", o.in_names[i]), false);
                return;
            }
            // ---- fused meta-operator families (ops/meta.hpp, cuda_meta.cu) ----
            if (op_kind_id(o) == (uint16_t)OK::sum_all)
            {
                if (o.gin.empty() || !o.gin[0]) return;
                const size_t n = o.in[0]->size();
                CUdeviceptr g = grad_ptr(tp, o.out_names[0]);
                DevEntry &dx = slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float));
                check_launch(tape_launch_sum_all_bw(fp(dx.d), cfp(g), (long long)n, stream_),
                             "tape_sum_all_bw");
                wrote(key(&tp, "g/", o.in_names[0]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::ew_chain ||
                op_kind_id(o) == (uint16_t)OK::ew_reduce)
            {
                if (o.gout.empty() || !o.gout[0]) return;
                const bool reduce = op_kind_id(o) == (uint16_t)OK::ew_reduce;
                auto &ms = state_cref<meta::ew_state<float>>(o.cache);
                const int k = (int)ms.stages.size();
                const size_t n = o.in[0]->size();
                CUdeviceptr px = eff(tp, o, 0, bf16 && o.round_inputs);
                CUdeviceptr pz = o.in.size() > 1 ? eff(tp, o, 1, bf16 && o.round_inputs)
                                                 : (CUdeviceptr)0;
                CUdeviceptr od[3] = {0, 0, 0}, gm[3] = {0, 0, 0};
                CUdeviceptr gy = 0;
                std::vector<size_t> gmid_idx;
                if (reduce)
                {
                    // dL/d(last stage output) = broadcast(dL/dloss)
                    const size_t li = (size_t)k; // out_names[1 + (k - 1)]
                    gy = slot(key(&tp, "g/", o.out_names[li]), n * sizeof(float)).d;
                    CUdeviceptr gsel = grad_ptr(tp, o.out_names[0]);
                    check_launch(tape_launch_sum_all_bw(fp(gy), cfp(gsel), (long long)n, stream_),
                                 "tape_sum_all_bw");
                    wrote(key(&tp, "g/", o.out_names[li]), false);
                    for (int j = 0; j < k; ++j)
                    {
                        od[j] = slot(key(&tp, "t/", o.out_names[1 + (size_t)j]),
                                     n * sizeof(float)).d;
                        if (j < k - 1)
                        {
                            gm[j] = slot(key(&tp, "g/", o.out_names[1 + (size_t)j]),
                                         n * sizeof(float)).d;
                            gmid_idx.push_back(1 + (size_t)j);
                        }
                    }
                }
                else
                {
                    gy = grad_ptr(tp, o.out_names[0]);
                    for (int j = 0; j < k; ++j)
                    {
                        const size_t idx = (j == k - 1) ? (size_t)0 : (size_t)(1 + j);
                        od[j] = slot(key(&tp, "t/", o.out_names[idx]), n * sizeof(float)).d;
                        if (j < k - 1 && o.gout.size() > idx && o.gout[idx])
                        {
                            gm[j] = slot(key(&tp, "g/", o.out_names[idx]), n * sizeof(float)).d;
                            gmid_idx.push_back(idx);
                        }
                    }
                }
                CUdeviceptr dx = (o.gin.size() > 0 && o.gin[0])
                                     ? slot(key(&tp, "g/", o.in_names[0]), n * sizeof(float)).d
                                     : (CUdeviceptr)0;
                CUdeviceptr dz = (o.gin.size() > 1 && o.gin[1])
                                     ? slot(key(&tp, "g/", o.in_names[1]), n * sizeof(float)).d
                                     : (CUdeviceptr)0;
                tape_stage_desc sd[3];
                int kk = 0;
                meta_desc(ms.stages, sd, kk);
                check_launch(tape_launch_ew_chain_bw(
                                 cfp(px), pz ? cfp(pz) : nullptr,
                                 od[0] ? cfp(od[0]) : nullptr, od[1] ? cfp(od[1]) : nullptr,
                                 od[2] ? cfp(od[2]) : nullptr, cfp(gy),
                                 gm[0] ? fp(gm[0]) : nullptr, gm[1] ? fp(gm[1]) : nullptr,
                                 dx ? fp(dx) : nullptr, dz ? fp(dz) : nullptr, sd[0], sd[1], sd[2],
                                 k, bf16 ? 1 : 0, (long long)n, stream_),
                             "tape_ew_chain_bw");
                for (size_t idx : gmid_idx) wrote(key(&tp, "g/", o.out_names[idx]), false);
                if (dx) wrote(key(&tp, "g/", o.in_names[0]), false);
                if (dz) wrote(key(&tp, "g/", o.in_names[1]), false);
                return;
            }
            if (op_kind_id(o) == (uint16_t)OK::gemm_epi)
            {
                if (o.gout.empty() || !o.gout[0]) return;
                auto &ms = state_cref<meta::ew_state<float>>(o.cache);
                const int k = (int)ms.stages.size();
                size_t M = 0, K = 0, N = 0;
                if (ms.producer == 0)
                {
                    const auto &xs = o.in[0]->shape();
                    const auto &ws = o.in[1]->shape();
                    M = xs[0];
                    K = xs[1];
                    N = ws[0];
                }
                else
                {
                    const auto &as = o.in[0]->shape();
                    const auto &bs = o.in[1]->shape();
                    M = as[0];
                    K = as[1];
                    N = bs[1];
                }
                const size_t nel = M * N;
                CUdeviceptr pm = slot(key(&tp, "t/", o.out_names[1]), nel * sizeof(float)).d;
                CUdeviceptr gy = grad_ptr(tp, o.out_names[0]);
                CUdeviceptr dmid = slot(key(&tp, "g/", o.out_names[1]), nel * sizeof(float)).d;
                CUdeviceptr pz = ms.z_slot >= 0
                                     ? eff(tp, o, (size_t)ms.z_slot, bf16 && o.round_inputs)
                                     : (CUdeviceptr)0;
                CUdeviceptr dz =
                    (ms.z_slot >= 0 && o.gin.size() > (size_t)ms.z_slot && o.gin[ms.z_slot])
                        ? slot(key(&tp, "g/", o.in_names[ms.z_slot]), nel * sizeof(float)).d
                        : (CUdeviceptr)0;
                CUdeviceptr od[3] = {0, 0, 0}, gm[3] = {0, 0, 0};
                std::vector<size_t> gmid_idx;
                for (int j = 0; j < k; ++j)
                {
                    const size_t idx = (j == k - 1) ? (size_t)0 : (size_t)(2 + j);
                    od[j] = slot(key(&tp, "t/", o.out_names[idx]), nel * sizeof(float)).d;
                    if (j < k - 1 && o.gout.size() > idx && o.gout[idx])
                    {
                        gm[j] = slot(key(&tp, "g/", o.out_names[idx]), nel * sizeof(float)).d;
                        gmid_idx.push_back(idx);
                    }
                }
                tape_stage_desc sd[3];
                int kk = 0;
                meta_desc(ms.stages, sd, kk);
                check_launch(tape_launch_ew_chain_bw(
                                 cfp(pm), pz ? cfp(pz) : nullptr,
                                 od[0] ? cfp(od[0]) : nullptr, od[1] ? cfp(od[1]) : nullptr,
                                 od[2] ? cfp(od[2]) : nullptr, cfp(gy),
                                 gm[0] ? fp(gm[0]) : nullptr, gm[1] ? fp(gm[1]) : nullptr,
                                 fp(dmid), dz ? fp(dz) : nullptr, sd[0], sd[1], sd[2], k,
                                 bf16 ? 1 : 0, (long long)nel, stream_),
                             "tape_ew_chain_bw");
                // dmid now holds dL/dmid0 — the producer's incoming gradient
                wrote(key(&tp, "g/", o.out_names[1]), false);
                for (size_t idx : gmid_idx) wrote(key(&tp, "g/", o.out_names[idx]), false);
                if (dz) wrote(key(&tp, "g/", o.in_names[ms.z_slot]), false);
                CUdeviceptr gx = eff(tp, o, 0, bf16 && o.round_inputs);
                CUdeviceptr gw = eff(tp, o, 1, bf16 && o.round_inputs);
                if (ms.producer == 0)
                {
                    if (o.gin.size() > 0 && o.gin[0])
                    {
                        CUdeviceptr d =
                            slot(key(&tp, "g/", o.in_names[0]), M * K * sizeof(float)).d;
                        gemm(0, 0, (int)K, (int)M, (int)N, gw, (int)K, dmid, (int)N, 1.f, d,
                             (int)K);
                        wrote(key(&tp, "g/", o.in_names[0]), false);
                    }
                    if (o.gin.size() > 1 && o.gin[1])
                    {
                        CUdeviceptr d =
                            slot(key(&tp, "g/", o.in_names[1]), N * K * sizeof(float)).d;
                        gemm(0, 1, (int)K, (int)N, (int)M, gx, (int)K, dmid, (int)N, 1.f, d,
                             (int)K);
                        wrote(key(&tp, "g/", o.in_names[1]), false);
                    }
                    if (ms.bias_slot >= 0 && o.gin.size() > (size_t)ms.bias_slot &&
                        o.gin[ms.bias_slot])
                    {
                        CUdeviceptr db =
                            slot(key(&tp, "g/", o.in_names[ms.bias_slot]), N * sizeof(float)).d;
                        check_launch(tape_launch_bias_db(cfp(dmid), fp(db), (int)M, (int)N,
                                                         stream_),
                                     "tape_bias_db");
                        wrote(key(&tp, "g/", o.in_names[ms.bias_slot]), false);
                    }
                }
                else
                {
                    if (o.gin.size() > 0 && o.gin[0])
                    {
                        CUdeviceptr da =
                            slot(key(&tp, "g/", o.in_names[0]), M * K * sizeof(float)).d;
                        gemm(1, 0, (int)K, (int)M, (int)N, gw, (int)N, dmid, (int)N, 1.f, da,
                             (int)K);
                        wrote(key(&tp, "g/", o.in_names[0]), false);
                    }
                    if (o.gin.size() > 1 && o.gin[1])
                    {
                        CUdeviceptr db =
                            slot(key(&tp, "g/", o.in_names[1]), K * N * sizeof(float)).d;
                        gemm(0, 1, (int)K, (int)N, (int)M, gx, (int)K, dmid, (int)N, 1.f, db,
                             (int)N);
                        wrote(key(&tp, "g/", o.in_names[1]), false);
                    }
                }
                return;
            }
            tape_fail("CUDA backend: unsupported backward op '" + o.kind + "'");
        }

        template <typename TapeT>
        inline void Backend::adamw(TapeT &tp, const std::string &pname,
                                   tensor_f &w, tensor_f &g, tensor_f &m, tensor_f &v,
                                   float lr, float b1, float b2, float eps, float wd,
                                   float bc1, float bc2, float gs)
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t n = w.size();
            if (g.size() != n) return;
            CUdeviceptr dw = upload(key(&tp, "t/", pname), w);
            CUdeviceptr dg = upload(key(&tp, "g/", pname), g);
            DevEntry &em = slot(key(&tp, "m/", pname), n * sizeof(float));
            DevEntry &ev = slot(key(&tp, "v/", pname), n * sizeof(float));
            if (!em.dev) { zero_dev(em.d, n); em.dev = true; }
            if (!ev.dev) { zero_dev(ev.d, n); ev.dev = true; }
            check_launch(tape_launch_adamw(fp(dw), cfp(dg), fp(em.d), fp(ev.d), (long long)n,
                                           lr, b1, b2, eps, wd, bc1, bc2, gs, stream_),
                         "tape_adamw");
            DevEntry &ew = slot(key(&tp, "t/", pname), n * sizeof(float));
            ew.dev = true;
            ew.host = false;
            em.host = false;
            ev.host = false;
            wver_.erase(key(&tp, "w/", pname));
        }

        template <typename TapeT>
        inline void Backend::muon(TapeT &tp, const std::string &pname,
                                  tensor_f &w, tensor_f &g, tensor_f &mom,
                                  int rows, int cols, float lr, float wd, float momentum,
                                  int nesterov, int ns_steps, float lr_scale)
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!ok_) return;
            const size_t n = (size_t)rows * (size_t)cols;
            if (!n || w.size() != n || g.size() != n) return;
            CUdeviceptr dw = upload(key(&tp, "t/", pname), w);
            CUdeviceptr dg = upload(key(&tp, "g/", pname), g);
            DevEntry &em = slot(key(&tp, "m/", pname), n * sizeof(float), true);
            if (!em.dev)
            {
                zero_dev(em.d, n);
                em.dev = true;
            }
            CUdeviceptr dm = em.d;
            check_launch(tape_launch_muon_buf(fp(dm), cfp(dg), (long long)n, momentum, stream_),
                         "tape_muon_buf");

            const bool tr = rows > cols;
            const int M = tr ? cols : rows;
            const int N = tr ? rows : cols;
            const size_t mn = (size_t)M * (size_t)N;
            const size_t mm = (size_t)M * (size_t)M;
            const size_t xb = mn * sizeof(float), ab = mm * sizeof(float);
            CUdeviceptr dX = alloc_raw(xb), dY = alloc_raw(xb);
            CUdeviceptr dA = alloc_raw(ab), dB = alloc_raw(ab);
            CUdeviceptr dSS = alloc_raw(sizeof(double));

            check_launch(tape_launch_muon_nesterov(cfp(dm), cfp(dg), fp(dX), rows, cols,
                                                   tr ? 1 : 0, momentum, nesterov ? 1 : 0,
                                                   stream_),
                         "tape_muon_nesterov");
            cudaMemsetAsync(vp(dSS), 0, sizeof(double), stream_);
            check_launch(tape_launch_sum_sq(cfp(dX), (long long)mn,
                                            reinterpret_cast<double *>(vp(dSS)), stream_),
                         "tape_sum_sq");
            double ss = 0.0;
            cudaMemcpyAsync(&ss, vp(dSS), sizeof(double), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            const float inv = 1.f / (std::sqrt((float)ss) + 1e-7f);
            check_launch(tape_launch_muon_scale(fp(dX), (long long)mn, inv, stream_),
                         "tape_muon_scale");

            const float na = 3.4445f, nb = -4.7750f, nc = 2.0315f;
            for (int it = 0; it < ns_steps; ++it)
            {
                // A = X @ X^T (row-major M x M, symmetric)
                gemm(1, 0, M, M, N, dX, N, dX, N, 0.f, dA, M);
                // B = A @ A
                gemm(0, 0, M, M, M, dA, M, dA, M, 0.f, dB, M);
                check_launch(tape_launch_muon_bcomb(fp(dB), cfp(dA), (long long)mm, nb, nc,
                                                    stream_),
                             "tape_muon_bcomb");
                // Y = B @ X
                gemm(0, 0, N, M, M, dX, N, dB, M, 0.f, dY, N);
                check_launch(tape_launch_muon_axpby(fp(dX), cfp(dY), (long long)mn, na, stream_),
                             "tape_muon_axpby");
            }

            const float decay = 1.f - lr * wd;
            const float adj_lr = lr * lr_scale * std::sqrt((float)std::max(rows, cols));
            check_launch(tape_launch_muon_apply(fp(dw), cfp(dX), rows, cols, tr ? 1 : 0,
                                                decay, adj_lr, stream_),
                         "tape_muon_apply");

            free_raw(dX, xb);
            free_raw(dY, xb);
            free_raw(dA, ab);
            free_raw(dB, ab);
            free_raw(dSS, sizeof(double));

            DevEntry &ew = slot(key(&tp, "t/", pname), n * sizeof(float), true);
            ew.dev = true;
            ew.host = false;
            ew.rounded = false;
            em.dev = true;
            em.host = false;
            em.rounded = false;
            wver_.erase(key(&tp, "w/", pname));
        }

        inline void release_all_for(const void *owner) { backend().release(owner); }

    } // namespace cuda_be
} // namespace Tape

#endif // __TAPE_OPS_CUDA_H__
