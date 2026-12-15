#ifndef __TAPE_PARALLEL_DATA_PARALLEL_HPP__
#define __TAPE_PARALLEL_DATA_PARALLEL_HPP__
// ============================================================================
// parallel/data_parallel.hpp — data-parallel training across ranks.
//
// One step over R ranks; rank r owns n_r samples of the global batch N = Σ n_r:
//
//   (0) init        every rank builds the same weights (same seed, same order)
//   (1) broadcast   rank 0's weights are pushed to every rank
//   (2) local fwd   rank r runs its own graph on its own shard  -> local loss
//   (3) gather      every rank's scalar loss tensor is collected on the root
//   (4) reduce      the collected losses are merged into the big-batch loss
//   (5) local bwd   dL/dW with the per-rank factor n_r / N, so every sample
//                   adds exactly 1/N and the sum over ranks is the gradient of
//                   the *global* loss (not of the local one)
//   (6) all-reduce  sum of the per-rank partial gradients
//   (7) step        identical update on every rank -> the weights stay in sync,
//                   so the next step does not need another broadcast
//
// Loss-agnostic: nothing here is specific to cross-entropy.  Any scalar loss in
// the Tape graph takes part in the same protocol; what differs between loss
// families is only *where* the n_r/N factor has to be applied, which is what
// LossMode encodes (see below):
//
//   ce_head / linear_ce / cross_entropy  -> BackwardConfig::ce_scale
//   router_balance / MoE-MoA balance     -> BackwardConfig::aux_scale
//   mse (and other knob-less mean losses) -> the backward seed (accum_scale)
//   kl / sum_all / other sum losses       -> nothing: the losses just add up
//
// Why (6) is part of the protocol: steps (3)+(4) only merge *numbers*.  The
// backward needs the activations, which live on the rank that computed them,
// so each rank can only produce the partial gradient of its own shard.  Without
// the gradient all-reduce the ranks drift apart and the "global loss" reported
// by (4) no longer describes any of the models being trained
// (tests/dp_threads.cpp runs that variant with --no-grad-reduce and prints the
// divergence).  Therefore reduce_grads = false is refused loudly: the loss
// reduction itself emits a one-time WARNING on stderr saying that the reported
// global loss is only meaningful while the replicas share weights, and that
// skipping the gradient reduction makes them diverge and training unstable.
// StepReport also carries `grad_reduce_skipped` so a driver can surface it in
// its own log.
//
// Transport
// ---------
// `Comm` is the only thing a rank needs from the outside world: rank/world,
// barrier, all_reduce_sum, all_gather, broadcast.  `ThreadComm` implements it
// over threads inside one process (that is how a single box "has" several
// ranks: each rank is a thread with its own Tape/Optimizer/shard), and a real
// multi-GPU / multi-node backend is a subclass of `Comm` (NCCL / Gloo / raw
// sockets) — nothing else in this file changes.
//
// SPMD contract: collectives must be issued in the same order on every rank.
// ============================================================================

#include "../Tape.hpp" // no-op when included from Tape.hpp (guard already set)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Tape
{
    namespace dist
    {
        // ==================================================================
        // Comm — the minimal transport a data-parallel run needs.
        // ==================================================================
        class Comm
        {
        public:
            virtual ~Comm() = default;
            virtual int rank() const = 0;
            virtual int world_size() const = 0;

            virtual void barrier() = 0;
            // In-place element-wise sum over all ranks.
            virtual void all_reduce_sum(float *data, size_t n) = 0;
            // Every rank contributes n floats; every rank receives all R*n of
            // them, concatenated in rank order.
            virtual void all_gather(const float *src, size_t n, float *dst) = 0;
            // Root's n floats are written into every rank's buffer.
            virtual void broadcast(float *data, size_t n, int root) = 0;
        };

        // ==================================================================
        // ThreadRendezvous / ThreadComm — in-process transport.
        //
        // All ranks live in one process (one thread each).  A collective is a
        // publish -> barrier -> reduce -> barrier -> consume sequence over
        // double-buffered payloads, so two collectives cannot overlap on the
        // same buffer: they are at least one generation apart.
        //
        // all_reduce_sum is shaped like NCCL's reduce-scatter + all-gather:
        // rank r reduces its own contiguous slice of the bucket (so the sum
        // work is spread over the ranks instead of piling onto the root) and
        // every rank then gathers the reduced slices.  Each element is summed
        // by exactly one rank in rank order, so the result is bitwise identical
        // everywhere.
        // ==================================================================
        class ThreadRendezvous
        {
        public:
            explicit ThreadRendezvous(int world)
                : world_(world < 1 ? 1 : world),
                  slice_{std::vector<std::vector<float>>((size_t)world_),
                         std::vector<std::vector<float>>((size_t)world_)}
            {
            }
            int world() const { return world_; }

            // Sense-reversing barrier: count arrivals, flip the generation.
            // A rank that fails calls abort() instead of arriving, so the
            // others fail loudly instead of waiting for a peer that is gone.
            void arrive()
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (aborted_) tape_fail("dist: rendezvous aborted: " + why_);
                const int g = gen_;
                if (++arrived_ == world_)
                {
                    arrived_ = 0;
                    ++gen_;
                    cv_.notify_all();
                }
                else
                {
                    cv_.wait(lk, [&] { return gen_ != g; });
                    if (aborted_) tape_fail("dist: rendezvous aborted: " + why_);
                }
            }

            // Fail every rank currently parked in a collective (called by a
            // rank that hit an error before it could arrive).
            void abort(std::string why)
            {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!aborted_)
                    {
                        aborted_ = true;
                        why_ = std::move(why);
                    }
                    ++gen_;
                }
                cv_.notify_all();
            }

            // Run `fn(stage, result)` under the lock, growing both payloads to
            // `need` floats first.  Payloads are per-slot (double buffered).
            template <typename F>
            void locked(size_t slot, size_t need, F &&fn)
            {
                std::lock_guard<std::mutex> lk(mu_);
                std::vector<float> &st = stage_[slot & 1];
                std::vector<float> &re = result_[slot & 1];
                if (st.size() < need) st.resize(need);
                if (re.size() < need) re.resize(need);
                fn(st, re);
            }

            // Published payloads of `slot`.  Only valid between the barrier
            // that ends the publish phase and the next use of the same slot
            // (which is at least two collectives away), which is exactly how
            // all_reduce_sum uses it.
            std::vector<float> &stage(size_t slot) { return stage_[slot & 1]; }

            // Rank r's private reduce slice (reduce-scatter phase).  Only r
            // writes it; everyone reads it after the barrier that follows.
            std::vector<float> &slice(size_t slot, int r)
            {
                return slice_[slot & 1][(size_t)r];
            }

        private:
            int world_;
            std::mutex mu_;
            std::condition_variable cv_;
            int arrived_ = 0;
            int gen_ = 0;
            bool aborted_ = false;
            std::string why_;
            std::vector<float> stage_[2];
            std::vector<float> result_[2];
            std::vector<std::vector<float>> slice_[2];
        };

        class ThreadComm final : public Comm
        {
        public:
            ThreadComm(std::shared_ptr<ThreadRendezvous> r, int rank)
                : r_(std::move(r)), rank_(rank)
            {
                if (!r_ || rank_ < 0 || rank_ >= r_->world())
                    tape_fail("dist::ThreadComm: bad rank/rendezvous");
            }

            int rank() const override { return rank_; }
            int world_size() const override { return r_->world(); }
            void barrier() override { r_->arrive(); }

            // reduce-scatter + all-gather: each rank reduces its own slice of
            // the bucket, then everyone gathers the reduced slices.  The sum
            // work is spread over the ranks (a root-only reduce would pile
            // R*n additions onto one thread) and every element is summed by
            // exactly one rank in rank order, so all ranks end up with the
            // same bits.
            void all_reduce_sum(float *data, size_t n) override
            {
                const int W = r_->world();
                const size_t slot = seq_++ & 1;
                // 1) publish my contribution
                r_->locked(slot, n * (size_t)W, [&](std::vector<float> &st, std::vector<float> &) {
                    std::memcpy(st.data() + (size_t)rank_ * n, data, n * sizeof(float));
                });
                r_->arrive();
                if (W == 1) return; // nothing to reduce (and no second barrier)
                // 2) reduce-scatter: my contiguous slice of the bucket
                const size_t chunk = (n + (size_t)W - 1) / (size_t)W;
                const size_t lo = std::min(n, (size_t)rank_ * chunk);
                const size_t hi = std::min(n, lo + chunk);
                {
                    std::vector<float> &mine = r_->slice(slot, rank_);
                    mine.resize(hi - lo);
                    const std::vector<float> &st = r_->stage(slot);
                    for (size_t i = 0; i < hi - lo; ++i)
                    {
                        double s = 0.0;
                        for (int rr = 0; rr < W; ++rr)
                            s += (double)st[(size_t)rr * n + lo + i];
                        mine[i] = (float)s;
                    }
                }
                r_->arrive();
                // 3) all-gather the reduced slices
                for (int rr = 0; rr < W; ++rr)
                {
                    const size_t rlo = std::min(n, (size_t)rr * chunk);
                    const size_t rhi = std::min(n, rlo + chunk);
                    if (rhi > rlo)
                        std::memcpy(data + rlo, r_->slice(slot, rr).data(),
                                    (rhi - rlo) * sizeof(float));
                }
            }

            void all_gather(const float *src, size_t n, float *dst) override
            {
                const int W = r_->world();
                const size_t slot = seq_++ & 1;
                const size_t need = n * (size_t)W;
                r_->locked(slot, need, [&](std::vector<float> &st, std::vector<float> &) {
                    std::memcpy(st.data() + (size_t)rank_ * n, src, n * sizeof(float));
                });
                r_->arrive();
                r_->locked(slot, need, [&](std::vector<float> &st, std::vector<float> &) {
                    std::memcpy(dst, st.data(), need * sizeof(float));
                });
                r_->arrive();
            }

            void broadcast(float *data, size_t n, int root) override
            {
                const size_t slot = seq_++ & 1;
                if (rank_ == root)
                    r_->locked(slot, n, [&](std::vector<float> &st, std::vector<float> &) {
                        std::memcpy(st.data(), data, n * sizeof(float));
                    });
                r_->arrive();
                r_->locked(slot, n, [&](std::vector<float> &st, std::vector<float> &) {
                    std::memcpy(data, st.data(), n * sizeof(float));
                });
                r_->arrive();
            }

        private:
            std::shared_ptr<ThreadRendezvous> r_;
            int rank_;
            size_t seq_ = 0; // collective index; rank-synchronous by SPMD
        };

        // Split `total` rows over `world` ranks: rank r owns
        // [offset, offset + count) — contiguous, remainder front-loaded.
        struct RowShard
        {
            size_t offset = 0;
            size_t count = 0;
        };
        inline RowShard shard_rows(size_t total, int world, int rank)
        {
            if (world < 1) world = 1;
            if (rank < 0) rank = 0;
            const size_t w = (size_t)world, r = (size_t)rank;
            const size_t base = total / w, rem = total % w;
            RowShard s;
            s.count = base + (r < rem ? 1 : 0);
            s.offset = r * base + std::min(r, rem);
            return s;
        }

        // ==================================================================
        // DataParallel — steps (1) .. (7) of the protocol above.
        //
        //   dist::ThreadRendezvous rz(ranks);        // shared by all ranks
        //   ... one Tape + Optimizer per rank ...
        //   dist::DataParallel dp(opt, comm);
        //   dp.broadcast_params();                   // (1)
        //   for each step:
        //       <local forward on this rank's shard> // (2)
        //       auto rep = dp.finish_step(loss_key, local_n, lr);
        //
        // finish_step() is the loss reduce + backward + grad all-reduce + update
        // in protocol order; reduce_loss()/reduce_ce() and all_reduce_grads()
        // are exposed separately for callers that interleave their own logic.
        // ==================================================================

        // ==================================================================
        // LossMode — how one rank's scalar loss combines into the global
        // (big-batch) loss, and where its gradient factor has to be applied.
        //
        // Tape's scalar losses come in three shapes, and they differ in exactly
        // one place: how the per-rank factor (n_r/N, or nothing) reaches the
        // gradient.  The *value* reduction is the same for both mean shapes.
        //
        //   MeanByKnob : mean over this rank's rows and the op applies a scale
        //                knob from BackwardConfig itself
        //                  ce_scale  -> ce_head / linear_ce / cross_entropy
        //                  aux_scale -> router_balance, MoE/MoA balance terms
        //                (its forward bakes 1/n_r in, so the knob takes n_r/N)
        //   MeanBySeed : mean over this rank's rows but the op has no knob of
        //                its own (mse, ...) — its gradient rides on the backward
        //                seed, i.e. BackwardConfig::accum_scale, "the single
        //                global loss multiplier" (Tape.hpp prepare_backward)
        //   Sum        : the loss is a sum, not a mean (kl, sum_all, ...): the
        //                global loss is the plain sum of the per-rank losses and
        //                no gradient factor is applied at all
        //   GlobalSynced: the loss is *already* the big-batch value on every
        //                rank, because its batch statistic was all-reduced first
        //                (DataParallel::sync_tensor_mean).  Nothing to reduce
        //                for the value; the backward still carries n_r/N on the
        //                seed, because the synced statistic's own backward
        //                divides by the local row count:
        //                    ds[b,j] = (n_r/N) * dL/dstat / n_r = dL/dstat / N
        //                This is how a batch-coupled loss (router_balance,
        //                MoE load balance, batch-norm-style stats) becomes exact:
        //                reduce the *sufficient statistic* (G floats), not the
        //                activations.
        //
        // Only the mean shapes are normalised per row, so only they need the
        // n_r-weighted mean; n_r/N is what keeps every sample contributing 1/N
        // of the *global* mean.  Losses that are already a sum just add up.
        //
        // LossMode fixes where the factor goes, it does not make a loss
        // decomposable: a loss that couples samples through a *batch statistic*
        // (router_balance takes the squared deviation of the batch mean, as do
        // batch-norm-style terms and contrastive losses) has no per-shard
        // decomposition at all — the mean of the shard values is a different
        // number from the value on the big batch (AD-BP bias).  Such a loss has
        // to sync its statistic first (sync_tensor + GlobalSynced), which is
        // exactly what turns it into an exact data-parallel loss; see
        // docs/data_parallel.md.
        // ==================================================================
        enum class LossMode
        {
            MeanByKnob,
            MeanBySeed,
            Sum,
            GlobalSynced
        };
        inline const char *loss_mode_name(LossMode m)
        {
            switch (m)
            {
            case LossMode::MeanByKnob: return "mean/knob";
            case LossMode::MeanBySeed: return "mean/seed";
            case LossMode::Sum: return "sum";
            case LossMode::GlobalSynced: return "global/synced";
            }
            return "?";
        }

        struct ParallelConfig
        {
            // Step (6).  Turning this off is only useful to *show* divergence:
            // DataParallel prints a loud one-time warning on stderr from the
            // loss reduction when this is false with more than one rank, and
            // StepReport::grad_reduce_skipped is set on every step.
            bool reduce_grads = true;
            // One collective over all parameter gradients instead of one per
            // parameter (a bucket, like NCCL's).
            bool bucketed_grads = true;
            // Report the big-batch loss on every rank.  When the gradient
            // all-reduce runs this costs *nothing*: the (n_r-weighted) local
            // loss rides along inside the gradient bucket as one extra float
            // and comes back summed.  Only when reduce_grads is off does it
            // fall back to a standalone all_gather + broadcast.
            bool gather_loss = true;
            // Measure the max |w_r - w_s| across ranks after every update.
            bool check_weight_sync = false;
            // Measure how far this rank's *own* partial gradient is from the
            // reduced one (diagnostic: shows that no rank can derive the total
            // gradient from the loss value alone).
            bool measure_partial_grads = false;
        };

        class DataParallel
        {
        public:
            using TT = Tape<float>;
            using Optimizer = typename TT::Optimizer;
            using tensor_t = typename TT::tensor_t;

            // What one step produced.  Identical on every rank except for
            // local_loss / local_n / grad_factor, which are this rank's own.
            struct StepReport
            {
                size_t local_n = 0;              // samples on this rank
                size_t global_n = 0;             // samples in the big batch
                float local_loss = 0.f;          // this rank's loss tensor
                float global_loss = 0.f;         // big-batch loss (== local if !loss_gathered)
                bool loss_gathered = false;      // global_loss really is the big-batch value
                float grad_factor = 0.f;         // n_r/N (or 1 for a Sum loss)
                LossMode mode = LossMode::MeanByKnob;
                std::vector<float> per_rank_loss; // only filled by reduce_loss()
                std::vector<size_t> per_rank_n;
                bool grad_reduce_skipped = false; // weights will diverge between ranks
                // ||g_this_rank_before_reduce - g_reduced|| / ||g_reduced||
                // (filled only with ParallelConfig::measure_partial_grads)
                double partial_grad_rel = 0.0;
                // Communication of this step: collectives issued and the
                // payload one rank moved (send + receive) for them.
                size_t collectives = 0;
                size_t bytes_moved = 0;
                double loss_reduce_ms = 0.0;
                double grad_reduce_ms = 0.0;
                double weight_divergence = 0.0; // 0 = all ranks bitwise identical
            };

            DataParallel(Optimizer &opt, Comm &comm, ParallelConfig cfg = {})
                : opt_(opt), tape_(opt.tape()), comm_(comm), cfg_(cfg)
            {
                // Canonical parameter order: every rank must flatten the same
                // buffers in the same order, and unordered_map iteration order
                // is not a contract.
                param_names_.reserve(opt_.params().size());
                for (auto &kv : opt_.params()) param_names_.push_back(kv.first);
                std::sort(param_names_.begin(), param_names_.end());
                for (auto &nm : param_names_) param_floats_ += opt_.master(nm).size();
                // Only trainable parameters take part in the gradient bucket:
                // a frozen one is never updated by Optimizer::step(), so its
                // gradient is dead weight on the wire.  This is the one place
                // where "sync less than all gradients" is exactly correct.
                for (auto &nm : param_names_)
                    if (opt_.master(nm).size() && opt_.find(nm)->trainable)
                        grad_names_.push_back(nm);
                for (auto &nm : grad_names_) grad_floats_ += opt_.master(nm).size();
                warn_unreduced_grads_once();
            }

            Comm &comm() const { return comm_; }
            int rank() const { return comm_.rank(); }
            int world_size() const { return comm_.world_size(); }
            const std::vector<std::string> &param_names() const { return param_names_; }
            ParallelConfig &config() { return cfg_; }

            // ---- steps (0)+(1): identical init, then broadcast from root ----
            // Returns max |w_rank - w_root| observed *before* the broadcast
            // (0.0 means the deterministic init already agreed everywhere).
            double broadcast_params(int root = 0)
            {
                // flatten_params() pulls the device-authoritative masters back
                // first when the tape is on CUDA.
                std::vector<float> flat = flatten_params();
                const std::vector<float> mine = flat;
                comm_.broadcast(flat.data(), flat.size(), root);
                double delta = 0.0;
                for (size_t i = 0; i < flat.size(); ++i)
                    delta = std::max(delta, (double)std::fabs(flat[i] - mine[i]));
                scatter_params(flat);
                push_params_to_device();
                return delta;
            }

            // ---- syncing a sufficient statistic (batch-coupled losses) ------
            // Batch-coupled terms (router_balance: (mean_b s − t)², MoE load
            // balance, batch-norm-style statistics) are not decomposable over
            // shards, but they usually depend on the batch only through a *small*
            // statistic — here the column means of the routing scores, G floats.
            // All-reduce the statistic (not the activations) before the loss is
            // computed:
            //
            //     stat_global = Σ_r w_r · stat_r        (w_r = n_r/N -> global mean)
            //
            // After this every rank computes the *same* loss value and the same
            // dL/dstat; the backward only has to spread that over its own rows.
            // With LossMode::GlobalSynced the seed carries n_r/N, so the local
            // row derivative becomes dL/dstat / N, and the gradient all-reduce
            // sums the shards into the exact big-batch gradient.
            //
            // Cost: one extra collective over |stat| floats, not over activations.
            // Call it between the forward that produces the statistic and the
            // ops that consume it (Eager: naturally in between the two).
            //
            // NOTE this does not shrink the gradient all-reduce at all: it makes
            // the loss value and dL/dstat identical on every rank, but each rank
            // still backprops through its *own* rows, so ∂L/∂W is still a
            // per-shard partial that has to be summed over P floats.  The
            // statistics sync is additive (|stat| floats), not a replacement.
            void sync_tensor(std::string_view name, float weight)
            {
                // CUDA: a mirror that is already flagged host-current makes
                // download() return without a stream sync, so without this the
                // host buffer could be read while the kernel that produces it is
                // still in flight (that race shows up as ranks parting ways).
                tape_.sync();
                tensor_t &t = tape_.tensor(name);
                const size_t n = t.size();
                std::vector<float> buf(n);
                for (size_t i = 0; i < n; ++i) buf[i] = t.raw_data()[i] * weight;
                comm_.all_reduce_sum(buf.data(), n);
                for (size_t i = 0; i < n; ++i) t.raw_data()[i] = buf[i];
                if (tape_.cuda_ready())
                    cuda_be::backend().invalidate(
                        cuda_be::Backend::key(&tape_, "t/", std::string(name)));
                pending_collectives_ += 1;
                pending_bytes_ += 2 * n * sizeof(float);
            }
            // stat_global = Σ_r n_r·stat_r / N  (the big-batch mean of a per-row mean)
            void sync_tensor_mean(std::string_view name, size_t local_n, size_t global_n)
            {
                if (global_n == 0) tape_fail("dist: global_n must be > 0");
                sync_tensor(name, (float)((double)local_n / (double)global_n));
            }
            // stat_global = Σ_r stat_r  (the big-batch sum of a per-row sum)
            void sync_tensor_sum(std::string_view name) { sync_tensor(name, 1.f); }

            // ---- steps (3)+(4): gather the loss tensors, reduce to the batch ----
            // `local_loss` is rank r's scalar loss tensor over its n_r samples.
            // Merging the shards into one big batch of N samples is, for both
            // row-normalised shapes (LossMode::MeanByKnob / MeanBySeed):
            //
            //     L_global = Σ_r n_r · L_r / N        (mean of means, weighted)
            //
            // and for LossMode::Sum just
            //
            //     L_global = Σ_r L_r
            //
            // It is computed on the root and handed to every rank so all of them
            // report the same number.
            //
            // NOTE this is *not* needed for training: the gradient factor n_r/N
            // only needs n_r and N, which the sampler already knows, so
            // DataParallel derives it locally and issues zero collectives for
            // the loss.  This function is for callers that want the per-rank
            // breakdown or the big-batch number without a gradient all-reduce
            // (finish_step folds the loss into the gradient bucket instead, for
            // free).  Costs two collectives.
            StepReport reduce_loss(float local_loss, size_t local_n,
                                   LossMode mode = LossMode::MeanByKnob)
            {
                StepReport rep;
                rep.local_loss = local_loss;
                rep.local_n = local_n;
                rep.mode = mode;

                const auto t0 = std::chrono::steady_clock::now();
                const int W = comm_.world_size();
                const int R = comm_.rank();
                std::vector<float> mine{local_loss, (float)local_n};
                std::vector<float> all(2 * (size_t)W, 0.f);
                comm_.all_gather(mine.data(), 2, all.data());

                rep.per_rank_loss.resize((size_t)W);
                rep.per_rank_n.resize((size_t)W);
                size_t N = 0;
                double weighted = 0.0, plain = 0.0;
                for (int r = 0; r < W; ++r)
                {
                    rep.per_rank_loss[(size_t)r] = all[2 * (size_t)r];
                    rep.per_rank_n[(size_t)r] = (size_t)std::lround(all[2 * (size_t)r + 1]);
                    N += rep.per_rank_n[(size_t)r];
                    weighted += (double)rep.per_rank_loss[(size_t)r] *
                                (double)rep.per_rank_n[(size_t)r];
                    plain += (double)rep.per_rank_loss[(size_t)r];
                }
                if (N == 0) tape_fail("dist: empty global batch");
                rep.global_n = N;
                const bool sum_mode = (mode == LossMode::Sum);
                rep.grad_factor = sum_mode ? 1.f : (float)((double)local_n / (double)N);
                rep.grad_reduce_skipped = !cfg_.reduce_grads && W > 1;
                rep.collectives = 2;
                rep.bytes_moved = 2 * (sizeof(float) * 2) * (size_t)std::max(1, W - 1);
                // The number computed here is only trustworthy while the ranks
                // keep training the same weights — which is what step (6)
                // guarantees.  Say so loudly when it is switched off.
                warn_unreduced_grads_once();

                float g = 0.f;
                if (R == 0) g = sum_mode ? (float)plain : (float)(weighted / (double)N);
                comm_.broadcast(&g, 1, 0);
                rep.global_loss = g;
                rep.loss_gathered = true;
                rep.loss_reduce_ms =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                        .count() * 1e3;
                return rep;
            }

            // CE name kept for callers that only ever reduce a cross-entropy.
            StepReport reduce_ce(float local_ce, size_t local_n)
            {
                return reduce_loss(local_ce, local_n, LossMode::MeanByKnob);
            }

            // ---- step (6): sum the per-rank partial gradients ----
            // Each rank already scaled its own shard by n_r/N during backward,
            // so a plain sum is the gradient of the global loss.
            //
            // `extra`/n_extra: floats appended to the same bucket and summed by
            // the same collective — that is how the big-batch loss comes back
            // without a second collective (a sum is all the loss needs, because
            // the n_r weighting is applied before the send).
            void all_reduce_grads(float *extra = nullptr, size_t n_extra = 0)
            {
                // CUDA keeps gradients in device slots; they are pulled to the
                // host here, reduced, then the slot is invalidated so the next
                // device use re-uploads the reduced values.  A real multi-GPU
                // run replaces this with a device collective (NCCL).
                const bool device = tape_.cuda_ready();
                if (cfg_.bucketed_grads)
                {
                    // Sizing must go through the same call that materialises the
                    // buffers: a parameter the local graph never touched (a head
                    // dropped in favour of a direct loss on the hidden state, an
                    // unused expert, ...) has no gradient yet, and grad() creates
                    // the zero buffer on first use.  Sizing from a plain lookup
                    // would leave the bucket too small and overflow it below.
                    size_t total = n_extra;
                    for (auto &n : grad_names_) total += tape_.grad(n).size();
                    // Persistent bucket: no per-step allocation once it fits.
                    if (bucket_.size() < total) bucket_.resize(total, 0.f);
                    float *flat = bucket_.data();
                    size_t off = 0;
                    for (auto &n : grad_names_)
                    {
                        tensor_t &g = tape_.grad(n);
                        std::memcpy(flat + off, g.raw_data(), g.size() * sizeof(float));
                        off += g.size();
                    }
                    for (size_t i = 0; i < n_extra; ++i) flat[off + i] = extra[i];
                    comm_.all_reduce_sum(flat, total);
                    off = 0;
                    for (auto &n : grad_names_)
                    {
                        tensor_t &g = tape_.grad(n);
                        std::memcpy(g.raw_data(), flat + off, g.size() * sizeof(float));
                        off += g.size();
                        if (device) invalidate_grad(n);
                    }
                    for (size_t i = 0; i < n_extra; ++i) extra[i] = flat[off + i];
                }
                else
                {
                    for (auto &n : grad_names_)
                    {
                        tensor_t &g = tape_.grad(n);
                        comm_.all_reduce_sum(g.raw_data(), g.size());
                        if (device) invalidate_grad(n);
                    }
                    for (size_t i = 0; i < n_extra; ++i) comm_.all_reduce_sum(extra + i, 1);
                }
            }

#if defined(TAPE_HAS_CUDA)
            // GPU-direct gradient all-reduce (no host round trip / shared
            // memory): pack each parameter's device gradient slot into
            // `dev.bucket_ptr()` with D2D copies on the backend stream, run the
            // device collective (CUDA IPC P2P over PCIe), then scatter the
            // reduced bucket back into the device gradient slots.  The host
            // mirrors stay stale on purpose (host=false), so the optimizer step
            // consumes the device gradients directly.
            template <class DevCommT>
            void all_reduce_grads_device(DevCommT &dev, float *extra = nullptr,
                                         size_t n_extra = 0)
            {
                auto &cb = cuda_be::backend();
                if (!cb.ok()) tape_fail("all_reduce_grads_device: CUDA backend unavailable");
                cudaStream_t st = cb.stream();
                float *bucket = dev.bucket_ptr();
                const size_t cap = dev.capacity_floats();
                if (!bucket) tape_fail("all_reduce_grads_device: null device bucket");

                size_t off = 0;
                for (auto &nm : grad_names_)
                {
                    tape_.grad_meta(nm);
                    size_t gn = 0;
                    auto gp = cb.grad_dev_ptr(tape_, nm, gn);
                    if (off + gn > cap)
                        tape_fail("all_reduce_grads_device: bucket capacity exceeded");
                    if (gn)
                    {
                        cudaError_t e = cudaMemcpyAsync(
                            bucket + off, reinterpret_cast<const void *>(gp),
                            gn * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        if (e != cudaSuccess)
                            tape_fail(std::string("device DDP gather: ") +
                                      cudaGetErrorString(e));
                    }
                    off += gn;
                }
                if (n_extra)
                {
                    if (off + n_extra > cap)
                        tape_fail("all_reduce_grads_device: extra payload exceeds bucket");
                    cudaError_t e = cudaMemcpyAsync(bucket + off, extra,
                                                    n_extra * sizeof(float),
                                                    cudaMemcpyHostToDevice, st);
                    if (e != cudaSuccess)
                        tape_fail(std::string("device DDP extra H2D: ") +
                                  cudaGetErrorString(e));
                }
                dev.all_reduce(off + n_extra);
                if (n_extra)
                {
                    cudaError_t e = cudaMemcpyAsync(extra, bucket + off,
                                                    n_extra * sizeof(float),
                                                    cudaMemcpyDeviceToHost, st);
                    if (e != cudaSuccess)
                        tape_fail(std::string("device DDP extra D2H: ") +
                                  cudaGetErrorString(e));
                    cudaError_t se = cudaStreamSynchronize(st);
                    if (se != cudaSuccess)
                        tape_fail(std::string("device DDP extra sync: ") +
                                  cudaGetErrorString(se));
                }
                off = 0;
                for (auto &nm : grad_names_)
                {
                    size_t gn = 0;
                    auto gp = cb.grad_dev_ptr(tape_, nm, gn);
                    if (gn)
                    {
                        cudaError_t e = cudaMemcpyAsync(
                            reinterpret_cast<void *>(gp), bucket + off,
                            gn * sizeof(float), cudaMemcpyDeviceToDevice, st);
                        if (e != cudaSuccess)
                            tape_fail(std::string("device DDP scatter: ") +
                                      cudaGetErrorString(e));
                    }
                    cb.mark_grad_device(tape_, nm);
                    off += gn;
                }
                pending_collectives_ = 0;
                pending_bytes_ = 0;
            }
#endif

            // ---- steps (3)..(7) in protocol order ----------------------------
            // Reads this rank's loss tensor (`loss_key`), runs the backward with
            // the loss gradient scaled by n_r/N, sums the gradients across ranks
            // (carrying the loss along for free), then applies the optimizer
            // step.
            //
            // Collectives per step: **one** (the gradient bucket).  Nothing is
            // communicated to obtain n_r/N — n_r and the global batch size N are
            // known locally, so the factor is computed here.  With
            // ParallelConfig::gather_loss the big-batch loss rides along inside
            // the same bucket as one extra float, so all ranks still report the
            // same number at zero extra cost.
            //
            // `mode` says how the loss is normalised (see LossMode): the CE /
            // aux families carry the factor on their BackwardConfig knob, losses
            // with no knob (mse, ...) carry it on the backward seed
            // (accum_scale), sum-type losses (kl, sum_all, ...) need neither, and
            // a loss whose batch statistic was synced beforehand (GlobalSynced)
            // is already the big-batch value and only needs the seed factor.
            // Knob values already present in `bc` are kept and multiplied, so
            // `{ce_scale=1, aux_scale=0.01}` stays 100:1.
            StepReport finish_step(std::string_view loss_key, size_t local_n, size_t global_n,
                                   float lr, BackwardConfig bc = {},
                                   LossMode mode = LossMode::MeanByKnob)
            {
                if (global_n == 0) tape_fail("dist: global_n must be > 0");
                // CUDA: make sure the loss this rank just computed is actually
                // on the host before the value is read (the mirror flag alone
                // is not a completion guarantee).
                tape_.sync();
                const float local_loss = tape_.tensor(loss_key).raw_data()[0];
                const bool sum_mode = (mode == LossMode::Sum);
                // The statistic was synced, so this rank's loss tensor *is* the
                // big-batch loss: nothing to reduce, and the value needs no
                // collective at all.
                const bool synced = (mode == LossMode::GlobalSynced);

                StepReport rep;
                rep.local_loss = local_loss;
                rep.global_loss = local_loss;
                rep.local_n = local_n;
                rep.global_n = global_n;
                rep.mode = mode;
                // Local arithmetic only: no collective for the loss factor.
                rep.grad_factor = sum_mode ? 1.f : (float)((double)local_n / (double)global_n);
                rep.grad_reduce_skipped = !cfg_.reduce_grads && comm_.world_size() > 1;
                rep.collectives = pending_collectives_;
                rep.bytes_moved = pending_bytes_;
                if (synced && cfg_.gather_loss)
                {
                    rep.global_loss = local_loss;
                    rep.loss_gathered = true;
                }
                warn_unreduced_grads_once();

                // (5) backward: the gradient of the *global* loss is the shard
                // gradient times n_r / N.  The ops that normalise by their own
                // row count (ce_head / linear_ce / cross_entropy / balance)
                // bake 1/n_r into their forward, so the factor reaches them
                // through the knob; the ones that do not have a knob (mse, and
                // the synced-statistic chain) take it through the backward seed.
                const float f = rep.grad_factor;
                if (mode == LossMode::MeanByKnob)
                {
                    bc.ce_scale *= f;
                    bc.aux_scale *= f;
                }
                else if (mode == LossMode::MeanBySeed || synced)
                {
                    bc.accum_scale *= f;
                }
                if (!bc.accumulate) opt_.zero_grad();
                opt_.backward(loss_key, bc);
                tape_.sync();

                // Diagnostic: how far is this rank's own partial gradient from
                // the reduced one?  (A rank's backward only ever produces its
                // shard's contribution — the shared loss *value* is not an
                // input to it.)
                std::vector<float> partial;
                if (cfg_.measure_partial_grads) partial = flatten_grads();

                // (6) sum the partial gradients from every rank; the loss rides
                // along in the same bucket (one collective, not three).
                const bool carry_loss = cfg_.gather_loss && !synced;
                if (cfg_.reduce_grads)
                {
                    const auto t0 = std::chrono::steady_clock::now();
                    float loss_carry = sum_mode ? local_loss : local_loss * (float)local_n;
                    all_reduce_grads(carry_loss ? &loss_carry : nullptr,
                                     carry_loss ? 1 : 0);
                    if (carry_loss)
                    {
                        rep.global_loss =
                            sum_mode ? loss_carry : loss_carry / (float)global_n;
                        rep.loss_gathered = true;
                    }
                    rep.grad_reduce_ms =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                            .count() * 1e3;
                    rep.collectives += cfg_.bucketed_grads ? 1 : grad_names_.size();
                    const size_t payload = bucket_bytes() +
                                           (carry_loss ? sizeof(float) : 0);
                    rep.bytes_moved += 2 * payload; // send + receive, per rank
                }
                else if (carry_loss)
                {
                    // No gradient collective to piggyback on: pay for the
                    // standalone loss reduction (all_gather + broadcast).
                    StepReport lr_rep = reduce_loss(local_loss, local_n, mode);
                    rep.global_loss = lr_rep.global_loss;
                    rep.loss_gathered = true;
                    rep.per_rank_loss = lr_rep.per_rank_loss;
                    rep.per_rank_n = lr_rep.per_rank_n;
                    rep.collectives += lr_rep.collectives;
                    rep.bytes_moved += lr_rep.bytes_moved;
                }
                pending_collectives_ = 0;
                pending_bytes_ = 0;
                if (cfg_.measure_partial_grads)
                {
                    const std::vector<float> total = flatten_grads();
                    double dd = 0.0, nn = 0.0;
                    for (size_t i = 0; i < total.size(); ++i)
                    {
                        const double d = (double)partial[i] - (double)total[i];
                        dd += d * d;
                        nn += (double)total[i] * (double)total[i];
                    }
                    rep.partial_grad_rel = nn > 0.0 ? std::sqrt(dd / nn) : 0.0;
                }

                // (7) identical update everywhere -> weights stay in sync.
                opt_.step(lr);
                tape_.sync();

                if (cfg_.check_weight_sync) rep.weight_divergence = param_divergence();
                return rep;
            }

            // Equal-shard convenience: every rank holds the same number of rows,
            // so N = n_r * world_size.  The general form takes global_n
            // explicitly because a wrong N silently biases the gradient scale.
            StepReport finish_step(std::string_view loss_key, size_t local_n, float lr,
                                   BackwardConfig bc = {},
                                   LossMode mode = LossMode::MeanByKnob)
            {
                return finish_step(loss_key, local_n, local_n * (size_t)comm_.world_size(), lr,
                                   bc, mode);
            }

            // Max |w_r - w_s| across every pair of ranks after a gather of the
            // parameter buffers (0.0 = all ranks hold bitwise identical
            // weights).  Diagnostics only: costs one all_gather.
            double param_divergence()
            {
                const std::vector<float> flat = flatten_params();
                const int W = comm_.world_size();
                if (W < 2) return 0.0;
                std::vector<float> all(flat.size() * (size_t)W, 0.f);
                comm_.all_gather(flat.data(), flat.size(), all.data());
                double m = 0.0;
                for (int r = 1; r < W; ++r)
                    for (size_t i = 0; i < flat.size(); ++i)
                        m = std::max(m, (double)std::fabs(all[(size_t)r * flat.size() + i] -
                                                         all[i]));
                return m;
            }

            // Flattened master weights (canonical parameter order).  CUDA keeps
            // the authoritative masters on the device, so they are pulled back
            // first — otherwise this would flatten stale host copies.
            std::vector<float> flatten_params()
            {
                if (tape_.cuda_ready()) opt_.sync();
                size_t n = 0;
                for (auto &nm : param_names_) n += opt_.master(nm).size();
                std::vector<float> flat;
                flat.reserve(n);
                for (auto &nm : param_names_)
                {
                    tensor_t &p = opt_.master(nm);
                    flat.insert(flat.end(), p.raw_data(), p.raw_data() + p.size());
                }
                return flat;
            }

            // Flattened parameter gradients (canonical parameter order; the
            // trainable ones, i.e. exactly what the bucket carries).
            std::vector<float> flatten_grads()
            {
                std::vector<float> flat;
                for (auto &nm : grad_names_)
                {
                    tensor_t &g = tape_.grad(nm);
                    flat.insert(flat.end(), g.raw_data(), g.raw_data() + g.size());
                }
                return flat;
            }

            const std::vector<std::string> &grad_names() const { return grad_names_; }
            size_t grad_floats() const { return grad_floats_; }

        private:
            // One loud warning per DataParallel holding multi-rank weights that
            // are not gradient-synchronised.  Emitted both when the instance is
            // built and right after the loss reduction, because that is the
            // number which stops meaning anything once the replicas drift.
            void warn_unreduced_grads_once()
            {
                if (reported_unreduced_ || cfg_.reduce_grads) return;
                if (comm_.world_size() < 2) return; // nothing to reduce anyway
                reported_unreduced_ = true;
                // Ranks are threads here (and processes in a real run), so the
                // message is serialised to keep it from being split mid-line.
                static std::mutex warn_mu;
                std::lock_guard<std::mutex> lk(warn_mu);
                std::fprintf(stderr,
                    "\n[dist::DataParallel] WARNING (rank %d/%d): "
                    "gradient all-reduce is OFF (reduce_grads = false).\n"
                    "  The loss reduction only merges loss *values* (%d per-rank loss tensors -> "
                    "one big-batch loss).\n"
                    "  The backward still runs on each rank's own activations, so every rank "
                    "updates its\n"
                    "  weights with its own partial gradient: the replicas DIVERGE after the "
                    "first step,\n"
                    "  the global loss reported above stops describing any of the trained models, "
                    "and training\n"
                    "  becomes unstable (loss no longer matches the big-batch reference).\n"
                    "  Keep reduce_grads = true (default) for real runs; false is only for "
                    "demonstrating\n"
                    "  that divergence.  See docs/data_parallel.md.\n\n",
                    comm_.rank(), comm_.world_size(), comm_.world_size());
            }

            // Payload one rank pushes for the gradient bucket, in bytes: only
            // the trainable parameters travel (frozen ones cannot change, so
            // their gradient is dead weight).
            size_t bucket_bytes() const { return grad_floats_ * sizeof(float); }

            // (grad sizing deliberately goes through tape_.grad(), see
            // all_reduce_grads: a plain lookup misses buffers that do not exist
            // yet and silently under-sizes the bucket)

            void scatter_params(const std::vector<float> &flat)
            {
                size_t off = 0;
                for (auto &nm : param_names_)
                {
                    tensor_t &p = opt_.master(nm);
                    std::memcpy(p.raw_data(), flat.data() + off, p.size() * sizeof(float));
                    off += p.size();
                }
            }

            // Host masters just changed: make them authoritative on the device
            // too (no-op on CPU).
            void push_params_to_device()
            {
                if (tape_.cuda_ready())
                {
                    auto &cb = cuda_be::backend();
                    for (auto &nm : param_names_)
                    {
                        const std::string k = cuda_be::Backend::key(&tape_, "t/", nm);
                        cb.invalidate(k);
                        cb.upload(k, opt_.master(nm));
                    }
                }
                tape_.bump_weight_version();
            }

            void invalidate_grad(const std::string &nm)
            {
                if (tape_.cuda_ready())
                    cuda_be::backend().invalidate(
                        cuda_be::Backend::key(&tape_, "g/", nm));
            }

            Optimizer &opt_;
            TT &tape_;
            Comm &comm_;
            ParallelConfig cfg_;
            std::vector<std::string> param_names_;
            size_t param_floats_ = 0;    // Σ |w| across parameters
            size_t grad_floats_ = 0;     // Σ |w| across *trainable* parameters
            std::vector<std::string> grad_names_; // trainable params (what the bucket carries)
            std::vector<float> bucket_;  // persistent grad bucket (no per-step alloc)
            size_t pending_collectives_ = 0; // statistics synced since the last step
            size_t pending_bytes_ = 0;
            bool reported_unreduced_ = false;
        };

    } // namespace dist
} // namespace Tape

#endif // __TAPE_PARALLEL_DATA_PARALLEL_HPP__
