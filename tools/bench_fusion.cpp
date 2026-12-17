// ============================================================================
// tools/bench_fusion.cpp — does the meta-operator fusion actually pay off?
//
// Measures the three fused families against the identical unfused graph on the
// selected device (CPU by default, CUDA with ``--gpu``), reporting the wall time
// of a full forward + backward (+ optimizer) step and the speedup.
//
//   tape_bench_fusion                 # CPU
//   tape_bench_fusion --gpu           # CUDA device (needs TAPE_ENABLE_CUDA)
//   tape_bench_fusion --iters 50
//
// The fused and unfused graphs are bit-identical by construction (tests/fusion
// asserts it), so the timing difference is pure scheduling + memory traffic.
// ============================================================================
#include "Tape.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

struct Cfg
{
    bool gpu = false;
    int iters = 30;
    bool bf16 = true;
    int phase = 0; // 0 = fw+bw, 1 = fw only, 2 = bw only
    bool opt = false; // include the AdamW step (dominates; off by default)
};

// linear -> silu -> ... -> linear -> silu -> sum_all   (gemm_epi + gemm_epi)
static size_t g_ops = 0; // operator count of the last run (fusion sanity check)

static double mlp(const Cfg &c, bool fuse, int B, int D, int layers)
{
    std::mt19937 rng(7);
    TT t;
    t.set_fusion(fuse);
    if (c.gpu) t.set_device(TT::Device::CUDA);
    t.set_precision(c.bf16 ? TT::Precision::BFloat16 : TT::Precision::F32);
    TT::Optimizer opt(t, c.bf16);
    for (int i = 0; i < layers; ++i)
    {
        opt.add("W" + std::to_string(i), tp::util::randn<TF>({(size_t)D, (size_t)D}, 0.02f, rng));
        opt.add("b" + std::to_string(i), tp::util::randn<TF>({(size_t)D}, 0.01f, rng));
    }
    auto X = tp::util::randn<TF>({(size_t)B, (size_t)D}, 0.5f, rng);
    // Build the graph once: rebuilding it every iteration (clear_ops + re-add) also
    // reallocates every activation, which would swamp the difference being measured.
    t.set("x", X);
    {
        std::string prev = "x";
        for (int i = 0; i < layers; ++i)
        {
            std::string h = "h" + std::to_string(i), a = "a" + std::to_string(i);
            t.add(tp::make_linear<TF>("lin" + std::to_string(i), prev, "W" + std::to_string(i),
                                      "b" + std::to_string(i), h));
            t.add(tp::make_silu<TF>("act" + std::to_string(i), h, a));
            prev = a;
        }
        t.add(tp::make_sum_all<TF>("sum", prev, "loss"));
    }
    auto step = [&] {
        t.forward();
        if (c.phase != 1)
        {
            opt.zero_grad();
            opt.backward("loss");
            if (c.opt) opt.step(1e-3f);
        }
    };
    step();
    g_ops = t.num_ops();
    t.sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < c.iters; ++i) step();
    t.sync();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / c.iters;
}

// silu -> scale -> clamp -> sum_axis(last)   (ew_chain + a non-fusable reduce)
static double ew_chain(const Cfg &c, bool fuse, size_t rows, size_t cols)
{
    std::mt19937 rng(9);
    TT t;
    t.set_fusion(fuse);
    if (c.gpu) t.set_device(TT::Device::CUDA);
    t.set_precision(TT::Precision::F32);
    auto X = tp::util::randn<TF>({rows, cols}, 0.5f, rng);
    t.mark_param("x"); // keep it across clear_ops(): a per-iteration host copy of the input
    t.set("x", X);     // would dwarf the device work this benchmark measures
    auto step = [&] {
        t.forward();
        // seed the chain's own output: a consumer op here would measure that op
        // (sum_axis is host-only on CUDA and dominates the timing) instead
        if (c.phase != 1) t.backward("y");
    };
    t.add(tp::make_silu<TF>("s1", "x", "a"));
    t.add(tp::make_scale<TF>("s2", "a", "b", 2.f));
    t.add(tp::make_clamp<TF>("s3", "b", "y", -1.f, 1.f));
    step();
    g_ops = t.num_ops();
    t.sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < c.iters; ++i) step();
    t.sync();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / c.iters;
}

// silu -> scale -> sum_all   (ew_reduce)
static double ew_reduce(const Cfg &c, bool fuse, size_t n)
{
    std::mt19937 rng(11);
    TT t;
    t.set_fusion(fuse);
    if (c.gpu) t.set_device(TT::Device::CUDA);
    t.set_precision(TT::Precision::F32);
    auto X = tp::util::randn<TF>({n}, 0.5f, rng);
    t.mark_param("x");
    t.set("x", X);
    auto step = [&] {
        t.forward();
        if (c.phase != 1) t.backward("loss");
    };
    t.add(tp::make_silu<TF>("s1", "x", "a"));
    t.add(tp::make_scale<TF>("s2", "a", "b", 2.f));
    t.add(tp::make_sum_all<TF>("sum", "b", "loss"));
    step();
    g_ops = t.num_ops();
    t.sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < c.iters; ++i) step();
    t.sync();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / c.iters;
}

// Median of several rounds: a single timing at these sizes swings by ~10%, which
// would otherwise show up as a "regression" on whichever side got unlucky.
template <class F>
static double median5(F f)
{
    double v[5];
    for (int i = 0; i < 5; ++i) v[i] = f();
    std::sort(v, v + 5);
    return v[2];
}

static bool report(const char *name, double off, double on)
{
    const double sp = on > 0 ? off / on : 0.0;
    std::printf("  %-34s unfused %8.3f ms   fused %8.3f ms   %5.2fx  (ops %zu)\n", name, off, on,
                sp, g_ops);
    return sp >= 0.99;
}

int main(int argc, char **argv)
{
    Cfg c;
    for (int i = 1; i < argc; ++i)
    {
        if (!std::strcmp(argv[i], "--gpu")) c.gpu = true;
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) c.iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--f32")) c.bf16 = false;
        else if (!std::strcmp(argv[i], "--fw")) c.phase = 1;
        else if (!std::strcmp(argv[i], "--opt")) c.opt = true;
    }
    if (c.gpu)
    {
        if (!tp::cuda_be::backend().init())
        {
            std::printf("CUDA backend unavailable\n");
            return 2;
        }
        std::printf("device: CUDA (sm %d.%d), %d iters%s%s\n", tp::cuda_be::backend().sm_major(),
                    tp::cuda_be::backend().sm_minor(), c.iters,
                    c.phase == 1 ? ", forward only" : "", c.opt ? ", with optimizer step" : "");
    }
    else
    {
        std::printf("device: CPU, %d iters%s%s\n", c.iters, c.phase == 1 ? ", forward only" : "",
                    c.opt ? ", with optimizer step" : "");
    }

    bool ok = true;
    // Evaluate the two sides in a fixed order (argument evaluation order is
    // unspecified; a cold first run would otherwise be charged to whichever side
    // the compiler happens to call first).
    std::printf("gemm_epi (linear -> silu, %s)\n", c.bf16 ? "bf16" : "fp32");
    for (auto p : {std::pair<int, int>{64, 512}, std::pair<int, int>{256, 1024}})
    {
        char nm[64];
        std::snprintf(nm, sizeof nm, "B=%d D=%d x4 layers", p.first, p.second);
        const double off = median5([&] { return mlp(c, false, p.first, p.second, 4); });
        const double on = median5([&] { return mlp(c, true, p.first, p.second, 4); });
        ok &= report(nm, off, on);
    }
    std::printf("ew_chain (silu -> scale -> clamp)\n");
    for (auto p : {std::pair<size_t, size_t>{512, 512}, std::pair<size_t, size_t>{4096, 1024}})
    {
        char nm[64];
        std::snprintf(nm, sizeof nm, "%zux%zu rows x cols", p.first, p.second);
        const double off = median5([&] { return ew_chain(c, false, p.first, p.second); });
        const double on = median5([&] { return ew_chain(c, true, p.first, p.second); });
        ok &= report(nm, off, on);
    }
    std::printf("ew_reduce (silu -> scale -> sum_all)\n");
    for (size_t n : {(size_t)1 << 18, (size_t)1 << 22})
    {
        char nm[64];
        std::snprintf(nm, sizeof nm, "%zu elements", n);
        const double off = median5([&] { return ew_reduce(c, false, n); });
        const double on = median5([&] { return ew_reduce(c, true, n); });
        ok &= report(nm, off, on);
    }
    std::printf("%s\n", ok ? "ALL CONFIGURATIONS GAIN OR TIE" : "AT LEAST ONE REGRESSION");
    return ok ? 0 : 1;
}
