#ifndef __TAPE_OPS_CUDA_STUB_H__
#define __TAPE_OPS_CUDA_STUB_H__
// ============================================================================
// ops/cuda_stub.hpp — inert stand-in for ops/cuda.hpp (CPU-only builds).
//
// ops/cuda.hpp links `cuda_runtime.h` / `cublas_v2.h` and the kernels in
// ops/*.cu, so building any translation unit that uses Tape needs the CUDA SDK
// and a CUDA-capable host compiler (nvcc requires cl.exe on Windows).  This
// header provides the *same* Tape::cuda_be::Backend surface with no CUDA
// dependency at all: `ok()` stays false, so `Tape::cuda_ready()` is false and
// every operator runs on the CPU path exactly as it does when no GPU is found.
//
// Selected by ops/ops.hpp when TAPE_NO_CUDA is defined or <cuda_runtime.h> is
// not on the include path.  `set_device(Device::CUDA)` fails with the
// backend's `error()` message instead of silently degrading.
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

// Types that other headers mention directly (parallel/data_parallel.hpp holds
// a `cudaStream_t` when device collectives are compiled in).
using cudaStream_t = void *;
using cudaError_t = int;
inline constexpr cudaError_t cudaSuccess = 0;
inline constexpr int cudaMemcpyHostToDevice = 1;
inline constexpr int cudaMemcpyDeviceToHost = 2;
inline constexpr int cudaMemcpyDeviceToDevice = 3;
inline constexpr int cudaMemcpyDefault = 4;
inline const char *cudaGetErrorString(cudaError_t) { return "no CUDA backend"; }

namespace Tape
{
    namespace cuda_be
    {
        // Device pointer handle: opaque 64-bit value, never dereferenced by the
        // stub (nothing allocates).
        using CUdeviceptr = uint64_t;

        using tensor_f = TensorN::Tensor<float>;

        class Backend
        {
        public:
            // ---- capability / status -------------------------------------
            bool ok() const { return false; }
            const std::string &error() const { return err_; }
            int sm_major() const { return 0; }
            int sm_minor() const { return 0; }
            int device_index() const { return -1; }
            cudaStream_t stream() const { return nullptr; }
            size_t peak_bytes() const { return 0; }
            size_t current_bytes() const { return 0; }

            bool init()
            {
                err_ = "Tape was built without the CUDA backend "
                       "(ops/cuda_stub.hpp): rebuild with <cuda_runtime.h> available "
                       "and link the ops/*.cu kernels";
                return false;
            }
            void sync() {}

            // ---- CUDA Graph ----------------------------------------------
            bool graphs_enabled() const { return false; }
            bool graph_can_replay(const std::string &) { return false; }
            bool graph_was_seen(const std::string &) { return false; }
            void graph_mark_seen(const std::string &) {}
            void graph_mark_failed(const std::string &) {}
            bool graph_note_capture_error(const std::string &) { return true; }
            std::string graph_report() { return "cuda graph: disabled (CUDA backend not built)"; }
            bool graph_begin_capture() { return false; }
            bool graph_end_capture(const std::string &) { return false; }
            void graph_abort_capture() {}
            void graph_launch(const std::string &) {}

            // ---- memory accounting ---------------------------------------
            bool memory_info(size_t &free_bytes, size_t &total_bytes)
            {
                free_bytes = 0;
                total_bytes = 0;
                return false;
            }
            size_t device_bytes_of(const void *) { return 0; }
            size_t shrink_pool(size_t) { return 0; }
            bool warn_vram_pressure(const char * = nullptr) { return false; }

            // ---- device mirrors ------------------------------------------
            CUdeviceptr upload(const std::string &, tensor_f &) { return 0; }
            void download(const std::string &, tensor_f &) {}
            void download_many(const std::vector<std::pair<std::string, tensor_f *>> &) {}
            void invalidate(const std::string &) {}
            void zero_momentum(const std::string &) {}
            CUdeviceptr upload_persistent(const std::string &, tensor_f &) { return 0; }
            CUdeviceptr reserve_persistent(const std::string &, size_t) { return 0; }
            void release(const void *) {}

            static std::string key(const void *owner, const char *ns, const std::string &n)
            {
                char b[40];
                std::snprintf(b, sizeof b, "%p:", owner);
                return std::string(b) + ns + n;
            }

            template <typename TapeT>
            void trim(TapeT &, const std::unordered_set<std::string> &,
                      const std::unordered_set<std::string> &)
            {
            }
            template <typename TapeT>
            void preupload_dynamic(TapeT &, op<float> &)
            {
            }
            template <typename TapeT>
            void download_grad(TapeT &, const std::string &)
            {
            }
            template <typename TapeT>
            void materialize_inputs(TapeT &, op<float> &)
            {
            }
            template <typename TapeT>
            void materialize_grads(TapeT &, op<float> &)
            {
            }
            template <typename TapeT>
            void begin_backward(TapeT &, std::string_view, const BackwardConfig &)
            {
            }
            template <typename TapeT>
            void zero_grads(TapeT &)
            {
            }
            template <typename TapeT>
            CUdeviceptr grad_dev_ptr(TapeT &, const std::string &, size_t &n_floats)
            {
                n_floats = 0;
                return 0;
            }
            template <typename TapeT>
            void mark_grad_device(TapeT &, const std::string &)
            {
            }
            template <typename TapeT>
            double grad_norm_sq(TapeT &, const std::vector<std::string> &)
            {
                return 0.0;
            }

            // ---- operators / optimizer -----------------------------------
            bool supports(const op<float> &) const { return false; }
            template <typename TapeT>
            void forward(TapeT &, op<float> &o)
            {
                tape_fail("CUDA backend unavailable (built without CUDA): cannot run op '" +
                          o.kind + "' on device");
            }
            template <typename TapeT>
            void backward(TapeT &, op<float> &o, const BackwardConfig *)
            {
                tape_fail("CUDA backend unavailable (built without CUDA): cannot run op '" +
                          o.kind + "' on device");
            }
            template <typename TapeT>
            void adamw(TapeT &, const std::string &, tensor_f &, tensor_f &, tensor_f &,
                       tensor_f &, float, float, float, float, float, float, float, float)
            {
                tape_fail("CUDA backend unavailable (built without CUDA)");
            }
            template <typename TapeT>
            void muon(TapeT &, const std::string &, tensor_f &, tensor_f &, tensor_f &, int, int,
                      float, float, float, int, int, float)
            {
                tape_fail("CUDA backend unavailable (built without CUDA)");
            }

        private:
            std::string err_ = "CUDA backend not built";
        };

        inline Backend &backend()
        {
            static Backend b;
            return b;
        }
    } // namespace cuda_be
} // namespace Tape

#endif // __TAPE_OPS_CUDA_STUB_H__
