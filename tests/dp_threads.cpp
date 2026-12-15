// ============================================================================
// dp_threads — data-parallel training over threads (several "ranks" in one box)
//
//   Each rank is a thread with its own Tape + Optimizer + data shard and runs
//   the protocol of parallel/data_parallel.hpp every step:
//
//     (0) identical init  ->  (1) broadcast  ->  (2) local forward (CE)
//     -> (3) gather CE    ->  (4) reduce to the big-batch CE mean
//     -> (5) local backward with ce_scale = n_r/N
//     -> (6) gradient all-reduce (sum)  ->  (7) identical optimizer step
//
//   The run is checked against a single-rank reference that trains the same
//   tiny model on the concatenated big batch: per-step CE, the gradient after
//   step 1 and the final weights must all agree, and the ranks must stay
//   bitwise identical to each other.  --no-grad-reduce runs step (6) off and
//   prints how far the ranks drift apart.
//
//   A tiny model (D=32,H=64,V=64, ~10k params) and a tiny dataset keep the
//   whole thing to a few hundred milliseconds, so it works on any box.
//
//   build:  cmake --build --preset msvc-release --target tape_dp_test
//   run:    tape_dp_test [--ranks N] [--steps S] [--rows B] [--lr F]
//                        [--bf16] [--no-grad-reduce] [--no-perturb] [--quiet]
// ============================================================================
#include "Tape.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace tp = Tape;
namespace dist = Tape::dist;
using TT = tp::Tape<float>;

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------
// Scalar loss families the protocol is exercised with.  Each one is a different
// normalisation shape, i.e. a different LossMode:
//
//   ce_head : chunked CE head                 mean over rows, ce_scale knob
//   xent    : token-level cross_entropy       mean over rows, ce_scale knob
//   mse     : flow::mse                       mean over rows, no knob -> seed
//   bal     : make_balance (aux family)       mean over rows, aux_scale knob
//   sumsq   : sum of squares                  sum, no factor at all
//   kl      : flow::kl                        sum, no factor at all
//   rbal    : router_balance with its batch statistic synced first
//             (mean_rows -> sync_tensor_mean -> squared deviation): the loss is
//             the big-batch value on every rank -> LossMode::GlobalSynced
//   rbal_raw: the same formula built *without* syncing the statistic: each rank
//             only sees its own shard mean, so the mean of the shard values is
//             not the big-batch value (AD-BP bias) — expected to differ from the
//             reference.  This is the case sync_tensor exists for.
enum class LossKind
{
    CeHead,
    CrossEntropy,
    Mse,
    Balance,
    SumSq,
    Kl,
    RouterBalance,
    RouterBalanceRaw
};
static const char *loss_name(LossKind k)
{
    switch (k)
    {
    case LossKind::CeHead: return "ce_head";
    case LossKind::CrossEntropy: return "xent";
    case LossKind::Mse: return "mse";
    case LossKind::Balance: return "bal";
    case LossKind::SumSq: return "sumsq";
    case LossKind::Kl: return "kl";
    case LossKind::RouterBalance: return "rbal";
    case LossKind::RouterBalanceRaw: return "rbal_raw";
    }
    return "?";
}
static dist::LossMode loss_mode(LossKind k)
{
    switch (k)
    {
    case LossKind::CeHead:
    case LossKind::CrossEntropy:
    case LossKind::Balance:
    case LossKind::RouterBalanceRaw: return dist::LossMode::MeanByKnob;
    case LossKind::Mse: return dist::LossMode::MeanBySeed;
    case LossKind::SumSq:
    case LossKind::Kl: return dist::LossMode::Sum;
    case LossKind::RouterBalance: return dist::LossMode::GlobalSynced;
    }
    return dist::LossMode::MeanByKnob;
}
// True for losses that couple samples through a batch statistic *and* do not
// sync it: averaging per-shard values is then not the big-batch value (AD-BP
// bias), so the protocol cannot reproduce the reference for them.
static bool loss_batch_coupled(LossKind k) { return k == LossKind::RouterBalanceRaw; }
// True when the loss tensor of every rank already is the big-batch value.
static bool loss_globally_computed(LossKind k) { return k == LossKind::RouterBalance; }

struct Cfg
{
    int D = 32, H = 64, V = 64; // model
    int ranks = 4;              // how many "cards" (threads)
    int rows = 32;              // rows in one global batch (= Σ shard rows)
    int steps = 20;
    float lr = 0.05f;
    bool bf16 = false;          // FP32 by default: the check is bit-exactness
    bool reduce_grads = true;   // protocol step (6)
    bool gather_loss = true;    // report the big-batch loss (folded into the bucket)
    int check_sync = -1;        // -1 = auto (on CPU, off on CUDA), 1 = force, 0 = off
    bool share_device = false;  // --share-device: allow >1 rank on the one GPU
    std::string freeze;         // --freeze NAME: mark a parameter non-trainable
    bool perturb = true;        // scramble ranks > 0 before the broadcast
    int omp_threads = 1;        // OpenMP threads inside a rank (ranks are the parallelism)
    bool cuda = false;          // put every rank on the (one) GPU
    LossKind loss = LossKind::CeHead;
    bool probe = false;         // --probe: single-Tape fwd/bwd/step trace (debug)
    bool partials = false;      // --partials: report ||g_partial - g_total||/||g_total||
    unsigned seed = 20240607u;
    bool quiet = false;
};

// ---------------------------------------------------------------------------
// dataset: x ~ N(0,1), target = argmax_v (x · P_v) for a fixed teacher P.
// A learnable task, so the loss actually goes down and the trace means
// something (ln 64 = 4.159 would be the ceiling for random labels).
// `y` is the teacher's raw projection, used as a regression target by --loss mse.
// ---------------------------------------------------------------------------
struct Dataset
{
    std::vector<float> x;   // [steps*rows, D]
    std::vector<int64_t> tgt;
    std::vector<float> y;   // [steps*rows, V] teacher logits
};

static Dataset make_dataset(const Cfg &c)
{
    Dataset ds;
    std::mt19937 rng(c.seed ^ 0x9e3779b9u);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t n = (size_t)c.steps * (size_t)c.rows;
    ds.x.resize(n * (size_t)c.D);
    ds.tgt.resize(n);
    ds.y.resize(n * (size_t)c.V);

    std::vector<float> P((size_t)c.V * (size_t)c.D); // teacher
    for (auto &v : P) v = nd(rng);

    for (size_t i = 0; i < n; ++i)
    {
        float *row = ds.x.data() + i * (size_t)c.D;
        for (int d = 0; d < c.D; ++d) row[d] = nd(rng);
        float *yrow = ds.y.data() + i * (size_t)c.V;
        int best = 0;
        float bv = -1e30f;
        for (int v = 0; v < c.V; ++v)
        {
            const float *pr = P.data() + (size_t)v * (size_t)c.D;
            float acc = 0.f;
            for (int d = 0; d < c.D; ++d) acc += row[d] * pr[d];
            yrow[v] = acc;
            if (acc > bv)
            {
                bv = acc;
                best = v;
            }
        }
        ds.tgt[i] = best;
    }
    return ds;
}

// ---------------------------------------------------------------------------
// model: one Tape + Optimizer per rank, identical init from one seed
// ---------------------------------------------------------------------------
struct Model
{
    TT t;
    TT::Optimizer opt;
    explicit Model(bool bf16) : opt(t, bf16) {}
};

static void init_params(Model &m, const Cfg &c, unsigned seed)
{
    std::mt19937 rng(seed); // same seed, same order -> same weights everywhere
    m.opt.add("W1", tp::util::randn<float>({(size_t)c.H, (size_t)c.D}, 0.3f, rng));
    m.opt.add("b1", tp::util::filled<float>({(size_t)c.H}, 0.f));
    m.opt.add("W2", tp::util::randn<float>({(size_t)c.H, (size_t)c.H}, 0.2f, rng));
    m.opt.add("b2", tp::util::filled<float>({(size_t)c.H}, 0.f));
    m.opt.add("W3", tp::util::randn<float>({(size_t)c.V, (size_t)c.H}, 0.2f, rng));
    m.opt.set("wd", 0.01f);
    m.opt.set("beta1", 0.9f);
    m.opt.set("beta2", 0.999f);
    m.opt.set("eps", 1e-8f);
    // --freeze NAME: a frozen parameter is never updated by Optimizer::step(),
    // so DataParallel leaves its gradient out of the bucket entirely.
    if (!c.freeze.empty())
    {
        auto *p = m.opt.find(c.freeze);
        if (!p)
        {
            std::cerr << "--freeze: unknown parameter '" << c.freeze << "'\n";
            std::exit(2);
        }
        p->trainable = false;
    }
}

static std::vector<std::string> param_order(TT::Optimizer &opt)
{
    std::vector<std::string> names;
    for (auto &kv : opt.params()) names.push_back(kv.first);
    std::sort(names.begin(), names.end()); // canonical flatten order
    return names;
}

static std::vector<float> flatten_masters(TT::Optimizer &opt)
{
    std::vector<float> flat;
    for (auto &nm : param_order(opt))
    {
        auto &p = opt.master(nm);
        flat.insert(flat.end(), p.raw_data(), p.raw_data() + p.size());
    }
    return flat;
}

static std::vector<float> flatten_grads(TT &t, TT::Optimizer &opt)
{
    // Only trainable parameters: that is exactly what DataParallel buckets, so
    // the two sides stay comparable when --freeze is used.
    std::vector<float> flat;
    for (auto &nm : param_order(opt))
    {
        if (!opt.find(nm)->trainable) continue;
        auto &g = t.grad(nm);
        flat.insert(flat.end(), g.raw_data(), g.raw_data() + g.size());
    }
    return flat;
}

// Put the rank's Tape on the GPU when asked for.  All ranks share the one card
// on this box: the CUDA backend keys its device mirrors by Tape and serialises
// launches, so several rank threads can run on the same GPU — it is only
// slower than one CUDA rank, never incorrect.
static void apply_device(Model &m, const Cfg &c)
{
    if (c.cuda) m.t.set_device(TT::Device::CUDA);
}

// Build the local graph and run the forward.  Under the Eager policy the
// operators execute while they are piped; forward() replays the recorded op
// list, which is what the Async/Hybrid policies need — same call for both.
// `tgt` is the class label per row, `y` the teacher logits (mse target).
// `dp` (null in the single-rank reference) lets a loss sync its batch statistic
// mid-graph: in Eager the ops up to the statistic have already run by then.
static std::string build_and_forward(Model &m, const Cfg &c, const float *x, const float *y,
                                     size_t n, std::vector<int64_t> tgt,
                                     dist::DataParallel *dp = nullptr, size_t global_n = 0)
{
    TensorN::Tensor<float> X({n, (size_t)c.D});
    std::memcpy(X.raw_data(), x, n * (size_t)c.D * sizeof(float));
    m.t.clear_ops();
    auto xv = m.t.input("x", std::move(X));
    auto h1 = xv | tp::flow::linear("W1", "b1") | tp::flow::silu;
    auto h2 = h1 | tp::flow::linear("W2", "b2") | tp::flow::silu;

    tp::Var<float> loss;
    switch (c.loss)
    {
    case LossKind::CeHead:
        loss = tp::flow::ce_head<float>(h2, m.t.var("W3"), std::move(tgt), 64);
        break;
    case LossKind::CrossEntropy: // materialises the logits, node-level CE
    {
        auto logits = h2 | tp::flow::linear("W3");
        loss = tp::flow::cross_entropy<float>(logits, std::move(tgt));
        break;
    }
    case LossKind::Mse: // regression head + L2, no BackwardConfig knob of its own
    {
        auto pred = h2 | tp::flow::linear("W3");
        TensorN::Tensor<float> Y({n, (size_t)c.V});
        std::memcpy(Y.raw_data(), y, n * (size_t)c.V * sizeof(float));
        auto yv = m.t.input("y", std::move(Y));
        loss = tp::flow::mse<float>(pred, yv);
        break;
    }
    case LossKind::Balance: // aux family: consumes BackwardConfig::aux_scale
    {
        // balance = coef * G * Σ_g f_g * mean_b scores[b,g] — linear in the
        // batch mean, so a weighted mean of per-shard values is exact.
        // f must be non-uniform: with uniform f over a softmax row (Σ_g s = 1)
        // the loss is identically 1 and its gradient is exactly 0, which would
        // leave AdamW amplifying float noise instead of testing anything.
        auto scores = h2 | tp::flow::softmax();
        const std::string out = m.t.fresh_name("bal");
        std::vector<float> f((size_t)c.H);
        for (int j = 0; j < c.H; ++j) f[(size_t)j] = (float)(j + 1); // skewed weights
        loss = m.t.run(tp::make_balance<float>(out + "/op", scores.key(), out, std::move(f), 1.f));
        break;
    }
    case LossKind::RouterBalance:
    {
        // The batch-coupled loss, built the *exact* way: reduce the sufficient
        // statistic (the G column means of the routing scores) instead of the
        // activations, so every rank then computes the same loss and the same
        // dL/dstat.  LossMode::GlobalSynced carries n_r/N on the backward seed,
        // which is what turns mean_rows' 1/n_r into the 1/N of the big-batch
        // mean.  Costs one extra collective over G floats.
        //
        //   m_local = mean_rows(softmax(h2))          [G]   (1/n_r)Σ_b s[b,:]
        //   m       = Σ_r (n_r/N)·m_local             [G]   synced, == big-batch mean
        //   L       = Σ_j hw_j·(m_j − target_j)²             identical on all ranks
        auto scores = h2 | tp::flow::softmax();
        auto mrow = scores | tp::flow::mean_rows;
        if (dp) dp->sync_tensor_mean(mrow.key(), n, global_n);
        TensorN::Tensor<float> T({(size_t)c.H}), HW({(size_t)c.H});
        for (int j = 0; j < c.H; ++j)
        {
            T.raw_data()[(size_t)j] = 1.f / (float)c.H; // uniform target
            HW.raw_data()[(size_t)j] = 1.f;             // hw * scale
        }
        m.t.input("rb_target", std::move(T));
        m.t.input("rb_hw", std::move(HW));
        auto d = mrow | tp::flow::sub("rb_target");
        auto d2 = d | tp::flow::mul(d.key());
        auto wsum = d2 | tp::flow::mul("rb_hw");
        loss = wsum | tp::flow::sum_all;
        break;
    }
    case LossKind::RouterBalanceRaw: // same formula, statistic NOT synced
    {
        auto scores = h2 | tp::flow::softmax();
        std::vector<float> tgt_dist((size_t)c.H, 1.f / (float)c.H);
        std::vector<float> hw((size_t)c.H, 1.f);
        loss = tp::flow::router_balance<float>(scores, std::move(tgt_dist), std::move(hw), 1.f);
        break;
    }
    case LossKind::SumSq: // a sum, not a mean: LossMode::Sum
    {
        auto sq = h2 | tp::flow::mul(h2.key());
        loss = sq | tp::flow::sum_all;
        break;
    }
    case LossKind::Kl: // also a sum; Tape's kl is the *negative* KL (an ELBO
                       // term to be maximised), so it runs off to -inf here.
                       // Used only to exercise LossMode::Sum on a second op.
        loss = tp::flow::kl<float>(h2, h1, 1.f);
        break;
    }
    // Under Eager every operator already ran while it was piped (forward() is
    // the Async/Hybrid replay).  Replaying here would re-run the forward
    // *without* the mid-graph statistic sync and clobber it, so it is skipped —
    // a synced-statistic loss therefore needs the Eager policy; see
    // docs/data_parallel.md.
    if (m.t.policy() != TT::Policy::Eager) m.t.forward();
    m.t.sync();
    return loss.key();
}

// ---------------------------------------------------------------------------
// single-rank reference: one Tape, the whole big batch, no scaling at all
// ---------------------------------------------------------------------------
struct RefResult
{
    std::vector<float> losses;
    std::vector<float> grads_step0;
    std::vector<float> params;
};

static RefResult run_reference(const Cfg &c, const Dataset &ds)
{
    TT::set_cpu_threads(c.omp_threads);
    Model m(c.bf16);
    apply_device(m, c);
    init_params(m, c, c.seed);
    RefResult out;
    for (int s = 0; s < c.steps; ++s)
    {
        const size_t base = (size_t)s * (size_t)c.rows;
        std::vector<int64_t> tgt(ds.tgt.begin() + (long long)base,
                                 ds.tgt.begin() + (long long)(base + (size_t)c.rows));
        const std::string lk = build_and_forward(m, c, ds.x.data() + base * (size_t)c.D,
                                                 ds.y.data() + base * (size_t)c.V,
                                                 (size_t)c.rows, std::move(tgt));
        out.losses.push_back(m.t.tensor(lk).raw_data()[0]);
        m.opt.zero_grad();
        // scale = 1: the batch *is* the global batch here.
        m.opt.backward(lk, tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
        m.t.sync();
        if (s == 0) out.grads_step0 = flatten_grads(m.t, m.opt);
        m.opt.step(c.lr);
        m.t.sync();
    }
    m.opt.sync(); // CUDA: pull the device-authoritative masters back
    out.params = flatten_masters(m.opt);
    return out;
}

// ---------------------------------------------------------------------------
// one rank
// ---------------------------------------------------------------------------
struct StepRec
{
    size_t local_n = 0, global_n = 0;
    float local_loss = 0.f, global_loss = 0.f, grad_factor = 0.f;
    std::vector<float> per_rank_loss;
    size_t per_rank_gathered = 0;
    bool grad_reduce_skipped = false; // StepReport::grad_reduce_skipped
    bool loss_gathered = false;       // StepReport::loss_gathered
    double partial_grad_rel = 0.0;    // ||g_partial - g_total|| / ||g_total||
    double weight_divergence = 0.0;
    size_t collectives = 0, bytes_moved = 0;
    double loss_reduce_ms = 0.0, grad_reduce_ms = 0.0;
};

struct RankResult
{
    int rank = 0;
    double pre_broadcast_delta = 0.0;  // max |w_rank - w_root| before the broadcast
    double post_broadcast_divergence = 0.0; // max |w_r - w_s| right after it
    std::vector<StepRec> steps;
    std::vector<float> grads_step0;
    std::vector<float> params_final;
    double train_ms = 0.0;
    std::string error;
};

static void rank_main(int rank, const Cfg &c, const Dataset &ds,
                      std::shared_ptr<dist::ThreadRendezvous> rz, RankResult &out)
{
    out.rank = rank;
    try
    {
        TT::set_cpu_threads(c.omp_threads);
        dist::ThreadComm comm(rz, rank);

        Model m(c.bf16);
        apply_device(m, c);
        init_params(m, c, c.seed); // (0) everyone starts from the same seed ...

        if (c.perturb && rank != 0)
        {
            // ... and we deliberately break ranks > 0 to prove that step (1)
            // (broadcast) is what actually makes the replicas identical.
            float eps = 0.05f * (float)rank;
            for (auto &nm : param_order(m.opt))
            {
                auto &p = m.opt.master(nm);
                float *w = p.raw_data();
                for (size_t i = 0; i < p.size(); ++i)
                    w[i] += eps * (0.5f - (float)(i % 5) * 0.25f);
            }
        }

        dist::ParallelConfig pcfg;
        pcfg.reduce_grads = c.reduce_grads;
        pcfg.gather_loss = c.gather_loss;
        pcfg.check_weight_sync = c.check_sync != 0;
        pcfg.measure_partial_grads = c.partials;
        dist::DataParallel dp(m.opt, comm, pcfg);

        // (1) broadcast the weights from rank 0
        out.pre_broadcast_delta = dp.broadcast_params(0);
        out.post_broadcast_divergence = dp.param_divergence();

        const dist::RowShard sh = dist::shard_rows((size_t)c.rows, c.ranks, rank);
        out.steps.reserve((size_t)c.steps);

        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < c.steps; ++s)
        {
            const size_t base = (size_t)s * (size_t)c.rows + sh.offset;
            std::vector<int64_t> tgt(ds.tgt.begin() + (long long)base,
                                     ds.tgt.begin() + (long long)(base + sh.count));

            // (2) local forward on this rank's shard -> this rank's loss tensor
            const std::string lk = build_and_forward(m, c, ds.x.data() + base * (size_t)c.D,
                                                     ds.y.data() + base * (size_t)c.V, sh.count,
                                                     std::move(tgt), &dp, (size_t)c.rows);

            // (3) gather loss -> (4) reduce -> (5) backward -> (6) all-reduce
            // grads -> (7) step.  The LossMode tells the driver how this loss
            // family is normalised (see the table at the top of this file).
            auto rep = dp.finish_step(lk, sh.count, (size_t)c.rows, c.lr, tp::BackwardConfig{},
                                      loss_mode(c.loss));
            if (s == 0) out.grads_step0 = dp.flatten_grads();

            StepRec rec;
            rec.local_n = rep.local_n;
            rec.global_n = rep.global_n;
            rec.local_loss = rep.local_loss;
            rec.global_loss = rep.global_loss;
            rec.grad_factor = rep.grad_factor;
            rec.per_rank_loss = rep.per_rank_loss;
            rec.per_rank_gathered = rep.per_rank_n.size();
            rec.grad_reduce_skipped = rep.grad_reduce_skipped;
            rec.loss_gathered = rep.loss_gathered;
            rec.partial_grad_rel = rep.partial_grad_rel;
            rec.weight_divergence = rep.weight_divergence;
            rec.collectives = rep.collectives;
            rec.bytes_moved = rep.bytes_moved;
            rec.loss_reduce_ms = rep.loss_reduce_ms;
            rec.grad_reduce_ms = rep.grad_reduce_ms;
            out.steps.push_back(std::move(rec));
        }
        out.train_ms =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
        out.params_final = dp.flatten_params();
    }
    catch (const std::exception &e)
    {
        out.error = e.what();
        rz->abort(e.what()); // do not leave the other ranks parked in a collective
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

static double max_abs_value(const std::vector<float> &a)
{
    double m = 0.0;
    for (auto v : a) m = std::max(m, std::fabs((double)v));
    return m;
}

static double rel_diff(double a, double b)
{
    const double d = std::fabs(a - b);
    const double s = std::max(1e-12, std::max(std::fabs(a), std::fabs(b)));
    return d / s;
}

static bool report(const char *name, bool ok, const std::string &detail)
{
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << std::left << std::setw(34) << name
              << detail << "\n";
    return ok;
}

// Forced-conflict runs (several ranks on one CUDA device): print but do not
// gate the exit code — that configuration is a known backend-level race, so its
// numbers are information, not a verdict.
static bool info(const char *name, bool ok, const std::string &detail)
{
    std::cout << "  INFO  " << std::left << std::setw(34) << name << detail
              << (ok ? "" : "   [expected: known-flaky config]") << "\n";
    return true;
}

static std::string sci(double v)
{
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

// ---------------------------------------------------------------------------
// A scalar loss value is not a gradient.  Tape's backward seeds the graph and
// differentiates it; it never reads the loss *value*.  Blow the value up by
// 1e6 and the gradient is bitwise unchanged — so "each rank computes its
// gradient from the returned loss" can only mean "backward on its own graph"
// (i.e. its shard's partial gradient), never "from the shared number".
// ---------------------------------------------------------------------------
static bool check_loss_value_is_not_a_gradient(const Cfg &c, const Dataset &ds)
{
    TT::set_cpu_threads(c.omp_threads);
    Model m(c.bf16);
    apply_device(m, c);
    init_params(m, c, c.seed);
    std::vector<int64_t> tgt(ds.tgt.begin(), ds.tgt.begin() + (long long)c.rows);
    const std::string lk = build_and_forward(m, c, ds.x.data(), ds.y.data(), (size_t)c.rows,
                                             std::move(tgt));
    const float loss_before = m.t.tensor(lk).raw_data()[0];

    m.opt.zero_grad();
    m.opt.backward(lk, tp::BackwardConfig{});
    m.t.sync();
    const std::vector<float> g1 = flatten_grads(m.t, m.opt);

    // Same graph, same weights, loss *value* multiplied by 1e6.
    m.t.tensor(lk).raw_data()[0] = loss_before * 1e6f;
    m.opt.zero_grad();
    m.opt.backward(lk, tp::BackwardConfig{});
    m.t.sync();
    const std::vector<float> g2 = flatten_grads(m.t, m.opt);

    const double d = max_abs_diff(g1, g2);
    return report("loss value is not a gradient", d == 0.0,
                  "max|dgrad| after loss value x1e6 = " + sci(d));
}

// ---------------------------------------------------------------------------
// --probe: one Tape, one graph, fwd/bwd/step with a flushed trace at every
// stage.  Used to debug a new loss kind before it goes into the parallel run.
// ---------------------------------------------------------------------------
static int probe(const Cfg &c)
{
    TT::set_cpu_threads(c.omp_threads);
    const Dataset ds = make_dataset(c);
    Model m(c.bf16);
    apply_device(m, c);
    init_params(m, c, c.seed);
    for (int s = 0; s < c.steps; ++s)
    {
        const size_t base = (size_t)s * (size_t)c.rows;
        std::vector<int64_t> tgt(ds.tgt.begin() + (long long)base,
                                 ds.tgt.begin() + (long long)(base + (size_t)c.rows));
        std::printf("[probe] %s step %d: build\n", loss_name(c.loss), s);
        std::fflush(stdout);
        const std::string lk = build_and_forward(m, c, ds.x.data() + base * (size_t)c.D,
                                                 ds.y.data() + base * (size_t)c.V,
                                                 (size_t)c.rows, std::move(tgt));
        std::printf("[probe] step %d: fwd ok, loss=%.6f\n", s, m.t.tensor(lk).raw_data()[0]);
        std::fflush(stdout);
        m.opt.zero_grad();
        m.opt.backward(lk, tp::BackwardConfig{});
        m.t.sync();
        std::printf("[probe] step %d: bwd ok\n", s);
        std::fflush(stdout);
        m.opt.step(c.lr);
        m.t.sync();
        std::printf("[probe] step %d: step ok\n", s);
        std::fflush(stdout);
    }
    std::printf("[probe] done\n");
    return 0;
}

// ---------------------------------------------------------------------------
int main(int argc, char **argv)
{
    Cfg c;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--ranks") c.ranks = std::max(1, std::atoi(next().c_str()));
        else if (a == "--steps") c.steps = std::max(1, std::atoi(next().c_str()));
        else if (a == "--rows") c.rows = std::max(1, std::atoi(next().c_str()));
        else if (a == "--lr") c.lr = (float)std::atof(next().c_str());
        else if (a == "--threads") c.omp_threads = std::max(1, std::atoi(next().c_str()));
        else if (a == "--bf16") c.bf16 = true;
        else if (a == "--cuda") c.cuda = true;
        else if (a == "--no-grad-reduce") c.reduce_grads = false;
        else if (a == "--no-loss-gather") c.gather_loss = false;
        else if (a == "--no-sync-check") c.check_sync = 0;
        else if (a == "--sync-check") c.check_sync = 1;
        else if (a == "--share-device") c.share_device = true;
        else if (a == "--freeze") c.freeze = next();
        else if (a == "--no-perturb") c.perturb = false;
        else if (a == "--quiet") c.quiet = true;
        else if (a == "--probe") c.probe = true;
        else if (a == "--partials") c.partials = true;
        else if (a == "--loss")
        {
            const std::string v = next();
            if (v == "ce_head") c.loss = LossKind::CeHead;
            else if (v == "xent") c.loss = LossKind::CrossEntropy;
            else if (v == "mse") c.loss = LossKind::Mse;
            else if (v == "bal") c.loss = LossKind::Balance;
            else if (v == "rbal") c.loss = LossKind::RouterBalance;
            else if (v == "rbal_raw") c.loss = LossKind::RouterBalanceRaw;
            else if (v == "sumsq") c.loss = LossKind::SumSq;
            else if (v == "kl") c.loss = LossKind::Kl;
            else
            {
                std::cout << "unknown --loss '" << v
                          << "' (ce_head|xent|mse|bal|rbal|rbal_raw|sumsq|kl)\n";
                return 2;
            }
        }
        else if (a == "--help" || a == "-h")
        {
            std::cout << "usage: dp_threads [--ranks N] [--steps S] [--rows B] [--lr F]\n"
                         "                 [--loss ce_head|xent|mse|bal|rbal|rbal_raw|sumsq|kl]\n"
                         "                 [--threads N] [--bf16] [--cuda] [--no-grad-reduce]\n"
                         "                 [--no-loss-gather] [--sync-check|--no-sync-check]\n"
                         "                 [--no-perturb] [--probe] [--partials] [--quiet]\n";
            return 0;
        }
    }

    // Several ranks on one CUDA device (one Tape per thread, one shared
    // backend/stream) is racy in this CUDA backend: ~1 run in 5 parts ways.
    // That is a backend-level limitation, not the DP protocol (the CPU path
    // exercises the very same transport and is stable, and 1 rank on the GPU is
    // stable too), so it is opt-in and its numbers are informational.
    const bool shared_gpu = c.cuda && c.ranks > 1;
    if (shared_gpu && !c.share_device)
    {
        std::cout << "refusing to run " << c.ranks << " ranks on one CUDA device.\n"
                     "  several Tapes sharing one device from several threads diverge in\n"
                     "  ~1 run in 5 (backend level, not the DP protocol).\n"
                     "  use one of:\n"
                     "    --cuda --ranks 1        one rank on the GPU (single-device case)\n"
                     "    (no --cuda)             ranks as CPU threads — the protocol test\n"
                     "    --share-device          force it; the comparisons become INFO only\n";
        return 2;
    }

    // Per-step weight-divergence measurement: on CUDA it means pulling every
    // parameter back into host memory each step (Optimizer::sync), which is not
    // safe to interleave with several Tapes sharing one device from several
    // threads.  So it defaults to on for CPU and off for CUDA.
    if (c.check_sync < 0) c.check_sync = c.cuda ? 0 : 1;

    std::cout << "Tape data-parallel over threads\n"
              << "  model   D=" << c.D << " H=" << c.H << " V=" << c.V << ", "
              << (c.bf16 ? "BF16 compute" : "FP32") << ", AdamW lr=" << c.lr << " wd=0.01\n"
              << "  loss    " << loss_name(c.loss) << "  (LossMode = "
              << dist::loss_mode_name(loss_mode(c.loss)) << ")\n"
              << "  device  " << (c.cuda ? "CUDA (every rank on the one card)" : "CPU")
              << "\n"
              << "  ranks   " << c.ranks << "  rows/step " << c.rows << " ("
              << dist::shard_rows((size_t)c.rows, c.ranks, 0).count << " per rank), steps "
              << c.steps << "\n"
              << "  grads   " << (c.reduce_grads ? "all-reduce (sum) = full data parallel"
                                                : "NOT reduced (negative control)") << "\n"
              << "  comm    " << (c.gather_loss ? "loss folded into the gradient bucket"
                                                : "loss NOT gathered (local shard loss only)")
              << "\n"
              << "  sync    "
              << (c.check_sync ? "weights compared across ranks every step"
                               : "weight sync not measured (off / CUDA default)")
              << "\n";
    if (!c.reduce_grads && c.ranks > 1)
        std::cout << "  note    DataParallel will print a WARNING on stderr: without the "
                     "gradient all-reduce\n"
                     "          the replicas diverge and training is unstable\n";
    if (loss_batch_coupled(c.loss))
        std::cout << "  note    batch-coupled loss: per-shard values cannot be averaged into the\n"
                     "          big-batch value (AD-BP bias) — pass --loss rbal to sync the\n"
                     "          statistic instead; see docs/data_parallel.md\n";
    if (!c.freeze.empty())
        std::cout << "  freeze  '" << c.freeze
                  << "' is non-trainable: its gradient stays out of the bucket\n";
    std::cout << "\n";

    if (c.probe) return probe(c);

    const Dataset ds = make_dataset(c);

    // ---- reference: one Tape, the whole big batch -------------------------
    const auto ref_t0 = std::chrono::steady_clock::now();
    const RefResult ref = run_reference(c, ds);
    const double ref_ms =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - ref_t0).count() * 1e3;

    // ---- data-parallel run: one thread per rank ---------------------------
    auto rz = std::make_shared<dist::ThreadRendezvous>(c.ranks);
    std::vector<RankResult> res((size_t)c.ranks);
    const auto dp_t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> th;
        th.reserve((size_t)c.ranks);
        for (int r = 0; r < c.ranks; ++r)
            th.emplace_back([&, r] { rank_main(r, c, ds, rz, res[(size_t)r]); });
        for (auto &t : th) t.join();
    }
    const double dp_ms =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - dp_t0).count() * 1e3;

    for (auto &r : res)
        if (!r.error.empty())
        {
            std::cout << "rank " << r.rank << " failed: " << r.error << "\n";
            return 1;
        }

    // ---- per-step trace ---------------------------------------------------
    const size_t W = (size_t)c.ranks;
    if (!c.quiet)
    {
        const int pad = std::max(0, 30 - 8 * (int)W);
        std::cout << std::right << "step  local loss (per rank)" << std::string((size_t)pad, ' ')
                  << "  global loss     ref loss    |dL|   |w_r-w_s|      spread\n";
        for (int s = 0; s < c.steps; ++s)
        {
            std::cout << std::setw(4) << (s + 1) << "  ";
            double lo = 1e30, hi = -1e30;
            for (size_t r = 0; r < W; ++r)
            {
                const float v = res[r].steps[(size_t)s].local_loss;
                lo = std::min(lo, (double)v);
                hi = std::max(hi, (double)v);
                std::cout << std::fixed << std::setprecision(6) << std::setw(9) << v << " ";
            }
            const double g = res[0].steps[(size_t)s].global_loss;
            std::cout << "  " << std::fixed << std::setprecision(6) << std::setw(9) << g << "  "
                      << std::setw(9) << ref.losses[(size_t)s] << "  " << std::setw(9)
                      << sci(rel_diff(g, ref.losses[(size_t)s])) << "  " << std::setw(9)
                      << sci(res[0].steps[(size_t)s].weight_divergence) << "  " << std::setw(9)
                      << sci(hi - lo) << "\n";
        }
        std::cout << "\n";
    }

    // ---- checks -----------------------------------------------------------
    bool ok = true;
    std::cout << "checks\n";

    // With several ranks forced onto one GPU the comparisons are information
    // only (see the note above): shadow report() with a printing-but-not-gating
    // version for that case.
    const auto report = [&](const char *name, bool pass, const std::string &detail) {
        return shared_gpu ? ::info(name, pass, detail) : ::report(name, pass, detail);
    };

    // Reference tolerances: FP32 on CPU is compared down to float noise, BF16
    // compute and CUDA (TF32 GEMMs by default) are compared at their own
    // rounding level.  The synced-statistic chain (mean_rows -> sub -> square ->
    // weighted sum) squares small differences, so its relative error amplifies
    // by an order of magnitude even though the absolute error is float noise.
    //
    // A batch-coupled loss *without* the statistic synced keeps the ranks
    // bitwise together but cannot reproduce the big-batch reference: its value
    // depends on the batch mean, and the mean of per-shard values is a
    // different number (AD-BP bias).
    const bool coupled = loss_batch_coupled(c.loss);
    const bool expect_match = c.reduce_grads && !coupled;
    // With gather_loss off, every rank only has its own shard's loss: that is
    // all a training step needs (nothing in the gradient path uses it), so the
    // comparisons against the big-batch number are simply not made.
    const bool have_global_loss = c.gather_loss;
    // A synced-statistic loss is already the big-batch value on every rank, so
    // "local != global" is not expected to hold there.
    const bool globally_computed = loss_globally_computed(c.loss);

    const double noise = c.cuda ? 1e-4 : 1e-6;
    const double loss_tol = c.bf16 ? 5e-3
                                   : (globally_computed ? (c.cuda ? 1e-3 : 1e-5) : noise);
    const double grad_tol = c.bf16 ? 5e-3 : noise;
    const double w_tol = c.bf16 ? 5e-2 : (c.cuda ? 1e-2 : 1e-4);

    // (0) deterministic init: rank 0 already matches the reference before the
    // broadcast; the perturbed ranks only match it after step (1).
    ok &= report("init identical on rank 0", res[0].pre_broadcast_delta == 0.0,
                 "max|w_rank0 - w_root| = " + sci(res[0].pre_broadcast_delta));
    if (W > 1)
        ok &= report("init scrambled on ranks>0", c.perturb ? res[1].pre_broadcast_delta > 1e-6
                                                            : res[1].pre_broadcast_delta == 0.0,
                     "max|w_rank1 - w_root| = " + sci(res[1].pre_broadcast_delta));

    // (1) broadcast made every replica bitwise identical to rank 0
    double post = 0.0;
    for (auto &r : res) post = std::max(post, r.post_broadcast_divergence);
    ok &= report("broadcast -> weights identical", post == 0.0,
                 "max|w_r - w_s| = " + sci(post));

    // (3)+(4) every rank gets the same reduced loss, and it is the big batch's
    double loss_spread = 0.0, loss_err = 0.0, local_vs_global = 0.0;
    for (int s = 0; s < c.steps; ++s)
    {
        const double g = res[0].steps[(size_t)s].global_loss;
        for (size_t r = 0; r < W; ++r)
        {
            loss_spread = std::max(loss_spread,
                                   (double)std::fabs(res[r].steps[(size_t)s].global_loss - g));
            local_vs_global =
                std::max(local_vs_global,
                         (double)std::fabs(res[r].steps[(size_t)s].local_loss - g));
        }
        loss_err = std::max(loss_err, rel_diff(g, ref.losses[(size_t)s]));
    }
    if (have_global_loss)
    {
        ok &= report("gathered loss -> one global", loss_spread == 0.0,
                     "max |global_loss_r - global_loss_0| = " + sci(loss_spread));
        if (W > 1 && !globally_computed) // with one rank (or a synced stat) it is equal
            ok &= report("  local loss != global loss", local_vs_global > 0.0,
                         "max |local_loss_r - global_loss| = " + sci(local_vs_global));
    }
    else
    {
        ok &= report("loss not gathered (by design)", loss_spread > 0.0 || W == 1,
                     "each rank keeps its own shard loss; no collective for it");
    }

    // --partials: every rank's backward produces only its own shard's
    // contribution, even though every rank has the same (reduced) loss value.
    if (c.partials && c.reduce_grads)
    {
        double lo = 1e30, hi = 0.0;
        for (size_t r = 0; r < W; ++r)
        {
            const double v = res[r].steps[0].partial_grad_rel;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        ok &= report("partial grads != total grads", lo > 1e-3 || W == 1,
                     "||g_partial - g_total||/||g_total|| in [" + sci(lo) + ", " + sci(hi) +
                         "] on step 1");
    }

    // The loss reduction reports whether it ran with the gradient all-reduce off
    // (it also prints a one-time WARNING on stderr in that case).
    {
        const bool expect_skip = !c.reduce_grads && W > 1;
        bool flag_ok = true;
        for (auto &r : res)
            for (auto &s : r.steps)
                flag_ok = flag_ok && (s.grad_reduce_skipped == expect_skip);
        ok &= report("loss reduce flags skipped", flag_ok,
                     std::string("StepReport::grad_reduce_skipped = ") +
                         (expect_skip ? "true (warned)" : "false"));
    }
    // With the gradient all-reduce on, the replicas follow the big-batch
    // reference exactly; without it they drift, so the same measurement is an
    // *expected* mismatch there.  (Only meaningful when the loss is gathered.)
    if (have_global_loss)
    {
        const bool tol_ok = loss_err < loss_tol;
        ok &= report(expect_match ? "global loss == reference"
                     : coupled     ? "global loss biased (coupled!)"
                                   : "global loss drifts (expected!)",
                     expect_match ? tol_ok : !tol_ok,
                     "max rel |dL| over " + std::to_string(c.steps) + " steps = " +
                         sci(loss_err));
    }

    // (5)+(6) per-rank partial gradients summed == reference gradient
    double g_err = 0.0, g_spread = 0.0;
    for (size_t r = 0; r < W; ++r)
    {
        g_err = std::max(g_err, max_abs_diff(res[r].grads_step0, ref.grads_step0));
        g_spread = std::max(g_spread, max_abs_diff(res[r].grads_step0, res[0].grads_step0));
    }
    const double g_ref_scale = std::max(1e-12, max_abs_value(ref.grads_step0));
    const double g_rel = g_err / g_ref_scale;
    ok &= report(expect_match ? "reduced grads == reference"
                 : coupled    ? "grads biased (coupled!)"
                              : "grads (not reduced)",
                 expect_match ? g_rel < grad_tol : (coupled ? !(g_rel < grad_tol) : true),
                 "rel |dgrad| = " + sci(g_rel) + " (abs " + sci(g_err) + ")");
    if (c.reduce_grads)
        ok &= report("every rank holds the same grad", g_spread == 0.0,
                     "max |g_r - g_0| = " + sci(g_spread));

    // (7) weights: in sync across ranks, and equal to the reference
    double w_div = 0.0, w_err = 0.0;
    for (int s = 0; s < c.steps; ++s)
        for (size_t r = 0; r < W; ++r)
            w_div = std::max(w_div, res[r].steps[(size_t)s].weight_divergence);
    for (size_t r = 0; r < W; ++r)
        w_err = std::max(w_err, max_abs_diff(res[r].params_final, ref.params));
    if (c.reduce_grads)
    {
        if (c.check_sync)
            ok &= report("ranks stay bitwise in sync", w_div == 0.0,
                         "max |w_r - w_s| after " + std::to_string(c.steps) +
                             " steps = " + sci(w_div));
        ok &= report(expect_match ? "final weights == reference" : "weights biased (coupled!)",
                     expect_match ? w_err < w_tol : !(w_err < w_tol),
                     "max |dw| = " + sci(w_err));
    }
    else
    {
        // Negative control: the loss reduction alone cannot keep the replicas
        // together, so this run is *expected* to drift away from the reference.
        ok &= report("ranks drift apart (expected!)", w_div > 1e-6,
                     "max |w_r - w_s| = " + sci(w_div));
        ok &= report("replicas disagree with ref", w_err > 1e-5,
                     "max |dw| = " + sci(w_err));
    }

    // training actually learned something (needs > 1 step to mean anything, and
    // the router-balance family is a regulariser, not a training objective: as
    // the only loss at lr=0.05 AdamW overshoots it and it oscillates around
    // 0.01..0.03, which says nothing about the DP protocol)
    if (c.steps > 1 && !coupled && !globally_computed)
        ok &= report("loss decreased", ref.losses.back() < ref.losses.front(),
                     std::to_string(ref.losses.front()) + " -> " +
                         std::to_string(ref.losses.back()));

    // A scalar loss value is not a gradient: "each rank computes the gradient
    // from the returned loss" cannot mean handing the number to backward — the
    // number is not an input to it at all.
    ok &= check_loss_value_is_not_a_gradient(c, ds);

    // ---- communication ----------------------------------------------------
    // The whole step should cost exactly one collective: the gradient bucket,
    // with the big-batch loss folded into it as one extra float.  The loss
    // factor n_r/N is local arithmetic, so it needs no collective at all.
    {
        size_t coll = 0, bytes = 0;
        bool gathered_all = true;
        for (auto &r : res)
            for (auto &s : r.steps)
            {
                coll += s.collectives;
                bytes += s.bytes_moved;
                gathered_all = gathered_all && (s.loss_gathered == c.reduce_grads ||
                                                s.loss_gathered == (c.gather_loss));
            }
        const double per_step = (double)c.steps * (double)W;
        // A synced statistic costs one extra (tiny) collective before the step.
        const size_t expect = (c.reduce_grads ? 1 : (c.gather_loss && W > 1 ? 2 : 0)) +
                              (globally_computed ? 1 : 0);
        ok &= report(globally_computed ? "collectives per step (1 stat + 1 grad)"
                                       : "one collective per step",
                     coll == expect * (size_t)per_step,
                     "collectives/step = " + std::to_string((size_t)std::llround(coll / per_step)) +
                         " (expected " + std::to_string(expect) +
                         "), payload " + sci((double)bytes / per_step) + " B/rank/step");
    }

    // ---- timing -----------------------------------------------------------
    double ls_ms = 0.0, gr_ms = 0.0, step_ms = 0.0;
    for (auto &r : res)
        for (auto &s : r.steps)
        {
            ls_ms += s.loss_reduce_ms;
            gr_ms += s.grad_reduce_ms;
        }
    const double per_rank_steps = (double)c.steps * (double)W;
    ls_ms /= per_rank_steps;
    gr_ms /= per_rank_steps;
    step_ms = res[0].train_ms / (double)c.steps;

    std::cout << "\ntiming (wall, " << c.ranks << " rank threads)\n"
              << "  reference 1 rank  " << std::fixed << std::setprecision(2) << std::setw(9) << ref_ms
              << " ms  (" << std::setprecision(3) << ref_ms / c.steps << " ms/step)\n"
              << "  data-parallel     " << std::fixed << std::setprecision(2) << std::setw(9)
              << dp_ms << " ms  (" << std::setprecision(3) << step_ms << " ms/step per rank)\n"
              << "    of which grad reduce " << std::setprecision(4) << gr_ms << " ms/step"
              << "  (loss is folded into it)\n";

    std::cout << "\n" << (ok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED") << "\n";
    return ok ? 0 : 1;
}
