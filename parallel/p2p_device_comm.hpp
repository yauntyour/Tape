#ifndef __TAPE_PARALLEL_P2P_DEVICE_COMM_HPP__
#define __TAPE_PARALLEL_P2P_DEVICE_COMM_HPP__
// ============================================================================
// parallel/p2p_device_comm.hpp — GPU-direct data-parallel collective.
//
// Replaces the host / shared-memory gradient path with CUDA IPC P2P over PCIe
// (one process per GPU, every process sees all rank GPUs via CUDA_VISIBLE_DEVICES
// and selects its own with TAPE_CUDA_DEVICE):
//
//   * each rank cudaMallocs one communication buffer on its GPU:
//       [ bucket: cap floats ][ recv: (world-1) * chunk floats ]
//     and exports a CUDA IPC handle; handles are exchanged over the small
//     control Comm (metadata only), then opened with cudaIpcOpenMemHandle.
//   * all_reduce(n) is a reduce-scatter + all-gather shaped owner scheme:
//       1) rank p pushes its slice s (for every owner s != p) into owner s's
//          recv slot via cudaMemcpyPeerAsync (PCIe P2P write)
//       2) owner r adds its local slice r and the received slices in place
//       3) every rank pulls the reduced slice s from owner s via
//          cudaMemcpyPeerAsync (PCIe P2P read)
//     Total per-rank traffic is 1.5 * n floats (0.75n send + 0.75n receive),
//     there is no gradient data on the host and no host reduction.
//   * only tiny control barriers run on the host Comm; all payload traffic
//     stays on the GPU/PCIe path.
// ============================================================================

#include "data_parallel.hpp"

#if defined(TAPE_HAS_CUDA) && defined(__linux__)

#include <algorithm>
#include <array>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../ops/cuda_launch.hpp"

namespace Tape
{
    namespace dist
    {
        class P2PDeviceComm
        {
        public:
            P2PDeviceComm(int world, int rank, Comm &ctrl, size_t capacity_floats,
                          cudaStream_t stream)
                : world_(world), rank_(rank), ctrl_(ctrl), stream_(stream)
            {
                if (world_ < 1 || rank_ < 0 || rank_ >= world_)
                    tape_fail("dist::P2PDeviceComm: bad rank/world");
                int cur = -1;
                cudaError_t e = cudaGetDevice(&cur);
                ck(e, "cudaGetDevice");
                if (cur != rank_)
                    tape_fail("dist::P2PDeviceComm: current CUDA device " + std::to_string(cur) +
                              " != rank " + std::to_string(rank_) +
                              " (need CUDA_VISIBLE_DEVICES listing all rank GPUs and "
                              "TAPE_CUDA_DEVICE=rank)");
                cap_ = (capacity_floats + 15ull) & ~15ull;
                if (cap_ == 0) cap_ = 16;
                chunk_ = (cap_ + (size_t)world_ - 1) / (size_t)world_;
                chunk_ = (chunk_ + 15ull) & ~15ull;
                bucket_bytes_ = cap_ * sizeof(float);
                recv_slots_ = world_ > 1 ? (size_t)world_ - 1 : 0;
                total_bytes_ = bucket_bytes_ + recv_slots_ * chunk_ * sizeof(float);

                e = cudaMalloc(reinterpret_cast<void **>(&local_), total_bytes_);
                if (e != cudaSuccess || !local_)
                {
                    local_ = nullptr;
                    tape_fail(std::string("dist::P2PDeviceComm: cudaMalloc failed: ") +
                              cudaGetErrorString(e));
                }
                peer_.assign((size_t)world_, nullptr);
                prof_ = std::getenv("TAPE_P2P_PROF") != nullptr;
                conc_ = std::getenv("TAPE_P2P_CONC") != nullptr;
                if (conc_ && world_ > 1)
                {
                    copy_streams_.resize((size_t)world_, nullptr);
                    for (int i = 0; i < world_; ++i)
                    {
                        cudaError_t se = cudaStreamCreateWithFlags(&copy_streams_[(size_t)i],
                                                                   cudaStreamNonBlocking);
                        ck(se, "create copy stream");
                    }
                    ck(cudaEventCreateWithFlags(&ready_ev_, cudaEventDisableTiming),
                       "create ready event");
                }
                if (world_ == 1)
                {
                    peer_[0] = local_;
                    return;
                }

                cudaIpcMemHandle_t h;
                e = cudaIpcGetMemHandle(&h, local_);
                ck(e, "cudaIpcGetMemHandle");
                constexpr size_t kHandleFloats = sizeof(cudaIpcMemHandle_t) / sizeof(float);
                static_assert(sizeof(cudaIpcMemHandle_t) % sizeof(float) == 0,
                              "IPC handle must be float-aligned");
                std::array<float, kHandleFloats> send{};
                std::memcpy(send.data(), &h, sizeof h);
                std::vector<float> all(send.size() * (size_t)world_, 0.f);
                ctrl_.all_gather(send.data(), send.size(), all.data());

                for (int p = 0; p < world_; ++p)
                {
                    if (p == rank_) continue;
                    int can = 0;
                    e = cudaDeviceCanAccessPeer(&can, cur, p);
                    ck(e, "cudaDeviceCanAccessPeer");
                    if (!can)
                        tape_fail("dist::P2PDeviceComm: no peer access between devices " +
                                  std::to_string(cur) + " and " + std::to_string(p));
                    e = cudaDeviceEnablePeerAccess(p, 0);
                    if (e == cudaErrorPeerAccessAlreadyEnabled)
                    {
                        (void)cudaGetLastError();
                    }
                    else
                    {
                        ck(e, "cudaDeviceEnablePeerAccess");
                    }
                }
                for (int p = 0; p < world_; ++p)
                {
                    if (p == rank_)
                    {
                        peer_[p] = local_;
                        continue;
                    }
                    cudaIpcMemHandle_t ph;
                    std::memcpy(&ph, &all[(size_t)p * kHandleFloats], sizeof ph);
                    void *ptr = nullptr;
                    e = cudaIpcOpenMemHandle(&ptr, ph, cudaIpcMemLazyEnablePeerAccess);
                    ck(e, "cudaIpcOpenMemHandle");
                    peer_[p] = static_cast<char *>(ptr);
                }
            }

            ~P2PDeviceComm()
            {
                if (!local_) return;
                for (auto st : copy_streams_)
                    if (st) (void)cudaStreamDestroy(st);
                if (ready_ev_) (void)cudaEventDestroy(ready_ev_);
                for (int p = 0; p < world_; ++p)
                    if (p != rank_ && peer_[p]) (void)cudaIpcCloseMemHandle(peer_[p]);
                (void)cudaFree(local_);
            }

            P2PDeviceComm(const P2PDeviceComm &) = delete;
            P2PDeviceComm &operator=(const P2PDeviceComm &) = delete;

            float *bucket_ptr() const { return reinterpret_cast<float *>(local_); }
            size_t capacity_floats() const { return cap_; }
            int world_size() const { return world_; }
            int rank() const { return rank_; }

            // In-place sum over the first n floats of every rank's bucket.
            // Payload travels only GPU<->GPU over PCIe P2P; the control Comm
            // contributes three host barriers per call.
            void all_reduce(size_t n)
            {
                if (world_ <= 1 || n == 0) return;
                if (n > cap_)
                    tape_fail("dist::P2PDeviceComm: all_reduce payload " + std::to_string(n) +
                              " exceeds capacity " + std::to_string(cap_));

                auto now = [] { return std::chrono::steady_clock::now(); };
                auto ms = [](auto a, auto b) {
                    return std::chrono::duration<double>(b - a).count() * 1e3;
                };
                auto t0 = now();
                if (conc_) ck(cudaEventRecord(ready_ev_, stream_), "record ready");

                // (1) push every non-owned slice into its owner recv slot
                bool used_stream[64] = {};
                for (int s = 0; s < world_; ++s)
                {
                    if (s == rank_) continue;
                    const size_t lo = (size_t)s * chunk_;
                    if (lo >= n) continue;
                    const size_t len = std::min(chunk_, n - lo);
                    const int slot = (rank_ < s) ? rank_ : rank_ - 1;
                    char *dst = peer_[s] + bucket_bytes_ +
                                (size_t)slot * chunk_ * sizeof(float);
                    const float *src = bucket_ptr() + lo;
                    cudaStream_t cst = conc_ ? copy_streams_[(size_t)s] : stream_;
                    if (conc_) ck(cudaStreamWaitEvent(cst, ready_ev_, 0), "push wait event");
                    cudaError_t e = cudaMemcpyPeerAsync(dst, s, src, rank_,
                                                        len * sizeof(float), cst);
                    ck(e, "push cudaMemcpyPeerAsync");
                    if (conc_) used_stream[s] = true;
                }
                if (conc_)
                {
                    for (int s = 0; s < world_; ++s)
                        if (used_stream[s])
                            ck(cudaStreamSynchronize(copy_streams_[(size_t)s]),
                               "push stream sync");
                    ck(cudaStreamSynchronize(stream_), "push local sync");
                }
                else
                    ck(cudaStreamSynchronize(stream_), "push sync");
                auto t1 = now();
                ctrl_.barrier();
                auto t2 = now();

                // (2) owner rank_ sums its slice from itself + received slots
                {
                    const size_t lo = (size_t)rank_ * chunk_;
                    if (lo < n)
                    {
                        const size_t len = std::min(chunk_, n - lo);
                        float *acc = bucket_ptr() + lo;
                        for (int p = 0; p < world_; ++p)
                        {
                            if (p == rank_) continue;
                            const int slot = (p < rank_) ? p : p - 1;
                            const float *recv = reinterpret_cast<const float *>(
                                local_ + bucket_bytes_ +
                                (size_t)slot * chunk_ * sizeof(float));
                            const int rc = tape_launch_add_inplace(acc, recv, (long long)len,
                                                                   stream_);
                            if (rc != 0)
                                tape_fail(std::string("dist::P2PDeviceComm: reduce add: ") +
                                          cudaGetErrorString((cudaError_t)rc));
                        }
                    }
                }
                ck(cudaStreamSynchronize(stream_), "reduce sync");
                auto t3 = now();
                ctrl_.barrier();
                auto t4 = now();

                // (3) pull reduced slices from each owner
                for (int s = 0; s < world_; ++s)
                    used_stream[s] = false;
                if (conc_) ck(cudaEventRecord(ready_ev_, stream_), "record ready2");
                for (int s = 0; s < world_; ++s)
                {
                    if (s == rank_) continue;
                    const size_t lo = (size_t)s * chunk_;
                    if (lo >= n) continue;
                    const size_t len = std::min(chunk_, n - lo);
                    const void *src = peer_[s] + lo * sizeof(float);
                    float *dst = bucket_ptr() + lo;
                    cudaStream_t cst = conc_ ? copy_streams_[(size_t)s] : stream_;
                    if (conc_) ck(cudaStreamWaitEvent(cst, ready_ev_, 0), "pull wait event");
                    cudaError_t e = cudaMemcpyPeerAsync(dst, rank_, src, s,
                                                        len * sizeof(float), cst);
                    ck(e, "pull cudaMemcpyPeerAsync");
                    if (conc_) used_stream[s] = true;
                }
                if (conc_)
                {
                    for (int s = 0; s < world_; ++s)
                        if (used_stream[s])
                            ck(cudaStreamSynchronize(copy_streams_[(size_t)s]),
                               "pull stream sync");
                    ck(cudaStreamSynchronize(stream_), "pull local sync");
                }
                else
                    ck(cudaStreamSynchronize(stream_), "pull sync");
                auto t5 = now();
                ctrl_.barrier();
                auto t6 = now();
                if (prof_)
                {
                    const double bytes = 1.5 * (double)n * sizeof(float);
                    std::fprintf(stderr,
                                 "[p2p rank %d] n=%zu push=%.1fms reduce=%.1fms "
                                 "pull=%.1fms barrier=%.1fms total=%.1fms eff=%.2f GB/s "
                                 "(conc=%d)\n",
                                 rank_, n, ms(t0, t1), ms(t2, t3), ms(t4, t5),
                                 ms(t1, t2) + ms(t3, t4) + ms(t5, t6), ms(t0, t6),
                                 bytes / 1e9 / std::max(1e-9, ms(t0, t6) / 1000.0),
                                 conc_ ? 1 : 0);
                }
            }

        private:
            static void ck(cudaError_t e, const char *what)
            {
                if (e != cudaSuccess)
                    tape_fail(std::string("dist::P2PDeviceComm: ") + what + ": " +
                              cudaGetErrorString(e));
            }

            int world_ = 1;
            int rank_ = 0;
            Comm &ctrl_;
            cudaStream_t stream_ = nullptr;
            size_t cap_ = 0;
            size_t chunk_ = 0;
            size_t bucket_bytes_ = 0;
            size_t recv_slots_ = 0;
            size_t total_bytes_ = 0;
            char *local_ = nullptr;
            std::vector<char *> peer_;
            bool prof_ = false;
            bool conc_ = false;
            std::vector<cudaStream_t> copy_streams_;
            cudaEvent_t ready_ev_ = nullptr;
        };
    } // namespace dist
} // namespace Tape

#endif // TAPE_HAS_CUDA && __linux__

#endif // __TAPE_PARALLEL_P2P_DEVICE_COMM_HPP__
