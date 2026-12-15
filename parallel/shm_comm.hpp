#ifndef __TAPE_PARALLEL_SHM_COMM_HPP__
#define __TAPE_PARALLEL_SHM_COMM_HPP__
// ============================================================================
// parallel/shm_comm.hpp — multi-process Comm over POSIX shared memory.
//
// The transport Tape::dist::DataParallel expects is the tiny `Comm` interface
// (rank/world, barrier, all_reduce_sum, all_gather, broadcast).  ThreadComm
// covers several ranks in one process; on a multi-GPU node the usual shape is
// one process per GPU (CUDA device selection is per-process), so this class
// connects those processes through a POSIX shared-memory segment:
//
//   rank 0: creates/initialises the segment (header + sems + buffers)
//   rank r: maps it, waits for ready, then talks to the others through it
//
// Layout (all in one mmap):
//   Header (atomics + per-rank semaphores, 64B aligned)
//   result[max_floats]          reduced/gathered payload
//   stage[world][max_floats]    per-rank input slots
//
// Collectives use the same reduce-scatter + all-gather shape as ThreadComm:
// every rank publishes its contribution into its stage slot, barrier, each
// rank reduces its own contiguous slice of `result` (summing ranks in rank
// order, in double, cast to float) then barrier and copies `result` back.
// Every rank therefore ends up with bitwise-identical sums.  Two barriers per
// collective keep consecutive collectives from overlapping on the buffers.
//
// Usage (one process per rank):
//   dist::ShmComm comm(world, rank, "/tape_ddp_<run>", max_floats);
//   dist::DataParallel dp(opt, comm);
// ============================================================================

#include "data_parallel.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

#if defined(__linux__) || defined(__unix__)
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <new>
#include <semaphore.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace Tape
{
    namespace dist
    {
        class ShmComm final : public Comm
        {
        public:
            static constexpr int kMaxWorld = 64;

            struct Header
            {
                std::atomic<int> ready;
                std::atomic<int> arrived;
                int world;
                uint64_t max_floats;
                sem_t sems[kMaxWorld];
            };

            ShmComm(int world, int rank, const std::string &name, size_t max_floats)
                : world_(world), rank_(rank), name_(name), max_floats_(max_floats)
            {
                if (world_ < 1 || world_ > kMaxWorld)
                    tape_fail("dist::ShmComm: world must be in [1," +
                              std::to_string(kMaxWorld) + "]");
                if (rank_ < 0 || rank_ >= world_)
                    tape_fail("dist::ShmComm: rank out of range");
                if (name_.empty() || name_[0] != '/' || name_.find('/', 1) != std::string::npos)
                    tape_fail("dist::ShmComm: shm name must be '/name' (no extra slashes): '" +
                              name_ + "'");
                if (world_ == 1) return;

                hdr_bytes_ = (sizeof(Header) + 63ull) & ~63ull;
                map_bytes_ = hdr_bytes_ +
                             (size_t)(world_ + 1) * max_floats_ * sizeof(float);

                if (rank_ == 0)
                    create();
                else
                    attach();
            }

            ~ShmComm() override
            {
                if (base_ && base_ != MAP_FAILED) ::munmap(base_, map_bytes_);
                if (fd_ >= 0) ::close(fd_);
                if (rank_ == 0 && !name_.empty()) ::shm_unlink(name_.c_str());
            }

            ShmComm(const ShmComm &) = delete;
            ShmComm &operator=(const ShmComm &) = delete;

            int rank() const override { return rank_; }
            int world_size() const override { return world_; }

            void barrier() override
            {
                if (world_ <= 1) return;
                Header *h = header();
                const int r = h->arrived.fetch_add(1, std::memory_order_acq_rel);
                if (r == world_ - 1)
                {
                    h->arrived.store(0, std::memory_order_release);
                    for (int i = 0; i < world_; ++i) ::sem_post(&h->sems[i]);
                }
                wait_sem(&h->sems[rank_]);
            }

            void all_reduce_sum(float *data, size_t n) override
            {
                if (world_ <= 1 || n == 0) return;
                require(n);
                float *stage = stage_buf();
                float *result = result_buf();
                std::memcpy(stage + (size_t)rank_ * n, data, n * sizeof(float));
                barrier();
                const size_t chunk = (n + (size_t)world_ - 1) / (size_t)world_;
                const size_t lo = std::min(n, (size_t)rank_ * chunk);
                const size_t hi = std::min(n, lo + chunk);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                for (long long ii = (long long)lo; ii < (long long)hi; ++ii)
                {
                    double s = 0.0;
                    for (int r = 0; r < world_; ++r)
                        s += (double)stage[(size_t)r * n + (size_t)ii];
                    result[(size_t)ii] = (float)s;
                }
                barrier();
                std::memcpy(data, result, n * sizeof(float));
            }

            void all_gather(const float *src, size_t n, float *dst) override
            {
                if (world_ <= 1)
                {
                    if (src != dst) std::memmove(dst, src, n * sizeof(float));
                    return;
                }
                require(n);
                float *stage = stage_buf();
                std::memcpy(stage + (size_t)rank_ * n, src, n * sizeof(float));
                barrier();
                std::memcpy(dst, stage, (size_t)world_ * n * sizeof(float));
                barrier();
            }

            void broadcast(float *data, size_t n, int root) override
            {
                if (world_ <= 1 || n == 0) return;
                require(n);
                float *stage = stage_buf();
                if (rank_ == root) std::memcpy(stage, data, n * sizeof(float));
                barrier();
                if (rank_ != root) std::memcpy(data, stage, n * sizeof(float));
                barrier();
            }

            const std::string &name() const { return name_; }
            size_t max_floats() const { return max_floats_; }

        private:
            static void wait_sem(sem_t *s)
            {
                while (::sem_wait(s) != 0 && errno == EINTR)
                {
                }
            }

            void create()
            {
                ::shm_unlink(name_.c_str()); // drop a stale segment from a killed run
                fd_ = ::shm_open(name_.c_str(), O_CREAT | O_RDWR | O_EXCL, 0666);
                if (fd_ < 0)
                    tape_fail("dist::ShmComm: shm_open(" + name_ + ") failed: " +
                              std::strerror(errno));
                if (::ftruncate(fd_, (off_t)map_bytes_) != 0)
                    tape_fail(std::string("dist::ShmComm: ftruncate failed: ") +
                              std::strerror(errno));
                base_ = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
                if (base_ == MAP_FAILED)
                    tape_fail(std::string("dist::ShmComm: mmap failed: ") + std::strerror(errno));
                std::memset(base_, 0, hdr_bytes_);
                Header *h = new (base_) Header();
                h->world = world_;
                h->max_floats = (uint64_t)max_floats_;
                h->arrived.store(0, std::memory_order_relaxed);
                for (int i = 0; i < world_; ++i)
                    if (::sem_init(&h->sems[i], 1, 0) != 0)
                        tape_fail(std::string("dist::ShmComm: sem_init failed: ") +
                                  std::strerror(errno));
                h->ready.store(1, std::memory_order_release);
            }

            void attach()
            {
                const auto t0 = std::chrono::steady_clock::now();
                while (true)
                {
                    fd_ = ::shm_open(name_.c_str(), O_RDWR, 0666);
                    if (fd_ >= 0) break;
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                            .count() > 1800.0)
                        tape_fail("dist::ShmComm: timeout waiting for segment " + name_);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                struct stat st{};
                if (::fstat(fd_, &st) != 0 || (size_t)st.st_size < map_bytes_)
                    tape_fail("dist::ShmComm: segment " + name_ +
                              " is smaller than expected (stale/incompatible run?)");
                base_ = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
                if (base_ == MAP_FAILED)
                    tape_fail(std::string("dist::ShmComm: mmap failed: ") + std::strerror(errno));
                Header *h = reinterpret_cast<Header *>(base_);
                while (h->ready.load(std::memory_order_acquire) != 1)
                {
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                            .count() > 1800.0)
                        tape_fail("dist::ShmComm: timeout waiting for rank 0 to initialise " +
                                  name_);
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                if (h->world != world_)
                    tape_fail("dist::ShmComm: world mismatch (" + std::to_string(h->world) +
                              " vs " + std::to_string(world_) + ")");
                if (h->max_floats < (uint64_t)max_floats_)
                    tape_fail("dist::ShmComm: payload capacity mismatch");
            }

            Header *header() const { return reinterpret_cast<Header *>(base_); }
            float *result_buf() const { return reinterpret_cast<float *>((char *)base_ + hdr_bytes_); }
            float *stage_buf() const { return result_buf() + max_floats_; }

            void require(size_t n) const
            {
                if (n > max_floats_)
                    tape_fail("dist::ShmComm: collective payload " + std::to_string(n) +
                              " floats exceeds capacity " + std::to_string(max_floats_));
            }

            int world_ = 1;
            int rank_ = 0;
            std::string name_;
            size_t max_floats_ = 0;
            size_t hdr_bytes_ = 0;
            size_t map_bytes_ = 0;
            int fd_ = -1;
            void *base_ = nullptr;
        };
    } // namespace dist
} // namespace Tape

#else // !POSIX

namespace Tape
{
    namespace dist
    {
        class ShmComm final : public Comm
        {
        public:
            ShmComm(int, int, const std::string &, size_t)
            {
                tape_fail("dist::ShmComm: POSIX shared memory is required");
            }
            int rank() const override { return 0; }
            int world_size() const override { return 1; }
            void barrier() override {}
            void all_reduce_sum(float *, size_t) override {}
            void all_gather(const float *, size_t, float *) override {}
            void broadcast(float *, size_t, int) override {}
        };
    } // namespace dist
} // namespace Tape

#endif

#endif // __TAPE_PARALLEL_SHM_COMM_HPP__
