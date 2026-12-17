// Fusion pass driven by meta-operations (ops/meta.hpp).
//
// What is checked:
//   1. every family — gemm_epi (GEMM + epilogue stages), ew_chain (elementwise
//      stages), ew_reduce (elementwise stages + sum_all) — is *observationally
//      equivalent* to the unfused graph: same loss, same gradients, same
//      intermediate activations, bitwise, under FP32 and under BF16 autocast
//      (where each stage has its own rounding point);
//   2. the graph really shrinks: num_ops() drops by one per absorbed operator and
//      the fused kind is the family name;
//   3. the conservative admission rules hold: an intermediate that is read by the
//      application, or that has a second consumer, blocks the rewrite;
//   4. it works through the flow:: DSL under Policy::Async as well.
#include "Tape.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(20240607);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.4f)
{
    return tp::util::randn<TF>(sh, s, rng);
}

static bool ok = true;
static void check(bool cond, const std::string &what)
{
    std::cout << (cond ? "  PASS  " : "  FAIL  ") << what << "\n";
    if (!cond) ok = false;
}

static double maxdiff(const TensorN::Tensor<TF> &a, const TensorN::Tensor<TF> &b)
{
    if (a.size() != b.size()) return 1e300;
    const TF *pa = a.raw_data(), *pb = b.raw_data();
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::abs(pa[i] - pb[i]));
    return m;
}

struct Run
{
    double loss = 0;
    size_t ops = 0;
    std::vector<std::string> kinds;
    std::vector<TensorN::Tensor<TF>> vals, grads;
};

static void collect(TT &t, Run &r, const std::vector<std::string> &names)
{
    for (const auto &n : names)
    {
        auto it = t.tensors.find(n);
        if (it != t.tensors.end()) r.vals.push_back(it->second);
        auto gt = t.grads.find(n);
        if (gt != t.grads.end()) r.grads.push_back(gt->second);
    }
    for (const auto &n : t.order)
    {
        auto it = t.ops.find(n);
        if (it != t.ops.end()) r.kinds.push_back(it->second.kind);
    }
}

// ---------------------------------------------------------------- family 3
// linear -> silu -> linear -> silu -> sum_all
static Run mlp(bool fuse, bool bf16, const TensorN::Tensor<TF> &X, const TensorN::Tensor<TF> &W1,
               const TensorN::Tensor<TF> &b1, const TensorN::Tensor<TF> &W2,
               const TensorN::Tensor<TF> &b2)
{
    TT t;
    t.set_precision(bf16 ? TT::Precision::BFloat16 : TT::Precision::F32);
    t.set_fusion(fuse);
    t.set("x", X);
    t.set("W1", W1);
    t.set("b1", b1);
    t.set("W2", W2);
    t.set("b2", b2);
    t.add(tp::make_linear<TF>("lin1", "x", "W1", "b1", "h1"));
    t.add(tp::make_silu<TF>("act1", "h1", "a1"));
    t.add(tp::make_linear<TF>("lin2", "a1", "W2", "b2", "h2"));
    t.add(tp::make_silu<TF>("act2", "h2", "a2"));
    t.add(tp::make_sum_all<TF>("sum", "a2", "loss"));
    t.forward();
    t.backward("loss");
    Run r;
    r.loss = (double)t.tensor("loss").raw_data()[0];
    r.ops = t.num_ops();
    collect(t, r, {"h1", "a1", "W1", "b1", "x", "W2"});
    return r;
}

// ---------------------------------------------------------------- family 1
// 3-stage unary chain: silu -> scale(2) -> clamp(-1, 1)
static Run chain_unary(bool fuse, bool bf16, const TensorN::Tensor<TF> &X)
{
    TT t;
    t.set_precision(bf16 ? TT::Precision::BFloat16 : TT::Precision::F32);
    t.set_fusion(fuse);
    t.set("x", X);
    t.add(tp::make_silu<TF>("s1", "x", "a"));
    t.add(tp::make_scale<TF>("s2", "a", "b", 2.f));
    t.add(tp::make_clamp<TF>("s3", "b", "y", -1.f, 1.f));
    t.add(tp::make_sum_axis<TF>("sum", "y", "loss", 0));
    t.forward();
    t.backward("loss");
    Run r;
    r.loss = (double)t.tensor("loss").raw_data()[0];
    r.ops = t.num_ops();
    collect(t, r, {"a", "b", "y", "x"});
    return r;
}

// binary first stage: mul(x, z) -> silu -> scale(0.5)
static Run chain_binary(bool fuse, bool bf16, const TensorN::Tensor<TF> &X,
                        const TensorN::Tensor<TF> &Z)
{
    TT t;
    t.set_precision(bf16 ? TT::Precision::BFloat16 : TT::Precision::F32);
    t.set_fusion(fuse);
    t.set("x", X);
    t.set("z", Z);
    t.add(tp::make_mul<TF>("s1", "x", "z", "a"));
    t.add(tp::make_silu<TF>("s2", "a", "b"));
    t.add(tp::make_scale<TF>("s3", "b", "y", 0.5f));
    t.add(tp::make_sum_axis<TF>("sum", "y", "loss", 0));
    t.forward();
    t.backward("loss");
    Run r;
    r.loss = (double)t.tensor("loss").raw_data()[0];
    r.ops = t.num_ops();
    collect(t, r, {"a", "b", "y", "x", "z"});
    return r;
}

// ---------------------------------------------------------------- family 2
// silu -> scale(2) -> sum_all
static Run chain_reduce(bool fuse, bool bf16, const TensorN::Tensor<TF> &X)
{
    TT t;
    t.set_precision(bf16 ? TT::Precision::BFloat16 : TT::Precision::F32);
    t.set_fusion(fuse);
    t.set("x", X);
    t.add(tp::make_silu<TF>("s1", "x", "a"));
    t.add(tp::make_scale<TF>("s2", "a", "b", 2.f));
    t.add(tp::make_sum_all<TF>("sum", "b", "loss"));
    t.forward();
    t.backward("loss");
    Run r;
    r.loss = (double)t.tensor("loss").raw_data()[0];
    r.ops = t.num_ops();
    collect(t, r, {"a", "b", "x"});
    return r;
}

// ---------------------------------------------------------------- family 3b
// linear(x,W,b) -> silu -> add(residual)
static Run gemm_residual(bool fuse, bool bf16, const TensorN::Tensor<TF> &X,
                         const TensorN::Tensor<TF> &W, const TensorN::Tensor<TF> &b,
                         const TensorN::Tensor<TF> &R)
{
    TT t;
    t.set_precision(bf16 ? TT::Precision::BFloat16 : TT::Precision::F32);
    t.set_fusion(fuse);
    t.set("x", X);
    t.set("W", W);
    t.set("b", b);
    t.set("r", R);
    t.add(tp::make_linear<TF>("lin", "x", "W", "b", "h"));
    t.add(tp::make_silu<TF>("act", "h", "a"));
    t.add(tp::make_add<TF>("res", "a", "r", "y"));
    t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
    t.forward();
    t.backward("loss");
    Run r;
    r.loss = (double)t.tensor("loss").raw_data()[0];
    r.ops = t.num_ops();
    collect(t, r, {"h", "a", "x", "W", "b", "r"});
    return r;
}

static void compare(const char *tag, const Run &a, const Run &b, size_t expect_ops,
                    const char *kind)
{
    check(b.ops == expect_ops, std::string(tag) + ": fused graph has " +
                                   std::to_string(expect_ops) + " operators (got " +
                                   std::to_string(b.ops) + ")");
    if (!b.kinds.empty())
        check(b.kinds[0] == kind, std::string(tag) + ": fused kind is " + kind + " (got " +
                                      b.kinds[0] + ")");
    check(a.loss == b.loss, std::string(tag) + ": loss identical (" + std::to_string(a.loss) +
                                " vs " + std::to_string(b.loss) + ")");
    bool vals = a.vals.size() == b.vals.size(), grads = a.grads.size() == b.grads.size();
    double dv = 0, dg = 0;
    for (size_t i = 0; i < a.vals.size() && i < b.vals.size(); ++i)
        dv = std::max(dv, maxdiff(a.vals[i], b.vals[i]));
    for (size_t i = 0; i < a.grads.size() && i < b.grads.size(); ++i)
        dg = std::max(dg, maxdiff(a.grads[i], b.grads[i]));
    check(vals && dv == 0.0, std::string(tag) + ": activations identical (max|d| = " +
                                 std::to_string(dv) + ")");
    check(grads && dg == 0.0, std::string(tag) + ": gradients identical (max|d| = " +
                                  std::to_string(dg) + ")");
}

int main()
{
    const auto X = randt({4, 3});
    const auto W1 = randt({5, 3});
    const auto b1 = randt({5}, 0.1f);
    const auto W2 = randt({2, 5});
    const auto b2 = randt({2}, 0.1f);
    const auto Z = randt({4, 3});
    const auto R = randt({4, 5});

    for (int bf = 0; bf < 2; ++bf)
    {
        const char *mode = bf ? "BF16" : "FP32";
        std::cout << "== gemm_epi: linear -> silu  [" << mode << "] ==\n";
        {
            Run a = mlp(false, bf, X, W1, b1, W2, b2);
            Run b = mlp(true, bf, X, W1, b1, W2, b2);
            check(a.ops == 5, "unfused graph keeps all 5 operators");
            compare("mlp", a, b, 3, "gemm_epi");
        }
        std::cout << "== ew_chain: silu -> scale -> clamp  [" << mode << "] ==\n";
        {
            Run a = chain_unary(false, bf, X);
            Run b = chain_unary(true, bf, X);
            check(a.ops == 4, "unfused graph keeps all 4 operators (got " +
                                  std::to_string(a.ops) + ")");
            compare("chain", a, b, 2, "ew_chain");
        }
        std::cout << "== ew_chain: mul(x,z) -> silu -> scale  [" << mode << "] ==\n";
        {
            Run a = chain_binary(false, bf, X, Z);
            Run b = chain_binary(true, bf, X, Z);
            compare("chain_bin", a, b, 2, "ew_chain");
        }
        std::cout << "== ew_reduce: silu -> scale -> sum_all  [" << mode << "] ==\n";
        {
            Run a = chain_reduce(false, bf, X);
            Run b = chain_reduce(true, bf, X);
            check(a.ops == 3, "unfused graph keeps all 3 operators (got " +
                                  std::to_string(a.ops) + ")");
            compare("reduce", a, b, 1, "ew_reduce");
        }
        std::cout << "== gemm_epi: linear -> silu -> add(residual)  [" << mode << "] ==\n";
        {
            Run a = gemm_residual(false, bf, X, W1, b1, R);
            Run b = gemm_residual(true, bf, X, W1, b1, R);
            check(a.ops == 4, "unfused graph keeps all 4 operators (got " +
                                  std::to_string(a.ops) + ")");
            compare("residual", a, b, 2, "gemm_epi");
        }
    }

    std::cout << "== admission: an observed intermediate blocks fusion ==\n";
    {
        TT t;
        t.set_fusion(true);
        t.set("x", X);
        t.add(tp::make_silu<TF>("s1", "x", "a"));
        t.add(tp::make_sum_all<TF>("sum", "a", "loss"));
        (void)t.tensor("a"); // the application looks at the intermediate
        t.forward();
        check(t.num_ops() == 2, "no ew_reduce when the intermediate was read (got " +
                                    std::to_string(t.num_ops()) + ")");
    }
    std::cout << "== admission: a second consumer blocks fusion ==\n";
    {
        TT t;
        t.set_fusion(true);
        t.set("x", X);
        t.set("W1", W1);
        t.set("b1", b1);
        t.add(tp::make_linear<TF>("lin1", "x", "W1", "b1", "h1"));
        t.add(tp::make_silu<TF>("act1", "h1", "a1"));
        t.add(tp::make_sum_all<TF>("sum1", "h1", "l1")); // second consumer of h1
        t.add(tp::make_sum_all<TF>("sum2", "a1", "loss"));
        t.forward();
        check(t.num_ops() == 4, "no fusion when h1 has two consumers (got " +
                                    std::to_string(t.num_ops()) + ")");
    }
    std::cout << "== fusion stays off by default ==\n";
    {
        TT t;
        check(!t.fusion(), "fusion() is off unless set_fusion/TAPE_FUSE asks for it");
        t.set("x", X);
        t.add(tp::make_silu<TF>("s1", "x", "a"));
        t.add(tp::make_scale<TF>("s2", "a", "b", 2.f));
        t.add(tp::make_sum_all<TF>("sum", "b", "loss"));
        t.forward();
        check(t.num_ops() == 3, "default build is untouched (got " + std::to_string(t.num_ops()) +
                                    ")");
    }

#if defined(TAPE_HAS_CUDA)
    // The fused families now have device kernels too: on a CUDA device the pass
    // must fuse, and the fused GPU graph must be bit-identical to the unfused one
    // (the device stage math mirrors the unfused kernels).
    std::cout << "== CUDA device: the fused families run on the device ==\n";
    if (tp::cuda_be::backend().init())
    {
        struct G
        {
            double loss = 0;
            size_t ops = 0;
            TensorN::Tensor<TF> dW1, db1, dx, dW2, h1, a2;
        };
        auto run = [&](bool fuse) {
            TT t;
            t.set_fusion(fuse);
            t.set_device(TT::Device::CUDA);
            t.set_precision(TT::Precision::BFloat16);
            t.set("x", X);
            t.set("W1", W1);
            t.set("b1", b1);
            t.set("W2", W2);
            t.set("b2", b2);
            t.add(tp::make_linear<TF>("lin1", "x", "W1", "b1", "h1"));
            t.add(tp::make_silu<TF>("act1", "h1", "a1"));
            t.add(tp::make_linear<TF>("lin2", "a1", "W2", "b2", "h2"));
            t.add(tp::make_silu<TF>("act2", "h2", "a2"));
            t.add(tp::make_sum_all<TF>("sum", "a2", "loss"));
            t.forward();
            t.backward("loss");
            t.sync();
            G g;
            g.loss = (double)t.tensor("loss").raw_data()[0];
            g.ops = t.num_ops();
            g.dW1 = t.grad("W1");
            g.db1 = t.grad("b1");
            g.dx = t.grad("x");
            g.dW2 = t.grad("W2");
            g.h1 = t.tensor("h1");
            g.a2 = t.tensor("a2");
            return g;
        };
        G off = run(false), on = run(true);
        Run cpu = mlp(true, true, X, W1, b1, W2, b2);
        check(off.ops == 5, "CUDA unfused graph keeps all 5 operators (got " +
                                std::to_string(off.ops) + ")");
        check(on.ops == 3, "CUDA fused graph has 3 operators (got " + std::to_string(on.ops) +
                               ")");
        check(off.loss == on.loss, "CUDA fused/unfused loss identical (" +
                                       std::to_string(off.loss) + " vs " +
                                       std::to_string(on.loss) + ")");
        check(maxdiff(off.h1, on.h1) == 0.0, "CUDA intermediate h1 identical (max|d| = " +
                                                 std::to_string(maxdiff(off.h1, on.h1)) + ")");
        check(maxdiff(off.a2, on.a2) == 0.0, "CUDA intermediate a2 identical (max|d| = " +
                                                 std::to_string(maxdiff(off.a2, on.a2)) + ")");
        check(maxdiff(off.dW1, on.dW1) == 0.0, "CUDA dW1 identical (max|d| = " +
                                                   std::to_string(maxdiff(off.dW1, on.dW1)) + ")");
        check(maxdiff(off.db1, on.db1) == 0.0, "CUDA db1 identical (max|d| = " +
                                                   std::to_string(maxdiff(off.db1, on.db1)) + ")");
        check(maxdiff(off.dx, on.dx) == 0.0, "CUDA dx identical (max|d| = " +
                                                 std::to_string(maxdiff(off.dx, on.dx)) + ")");
        check(maxdiff(off.dW2, on.dW2) == 0.0, "CUDA dW2 identical (max|d| = " +
                                                   std::to_string(maxdiff(off.dW2, on.dW2)) + ")");
        check(std::abs(on.loss - cpu.loss) < 1e-4, "GPU (fused) loss matches the CPU one (" +
                                                       std::to_string(on.loss) + " vs " +
                                                       std::to_string(cpu.loss) + ")");
    }
    else
    {
        std::cout << "  SKIP  CUDA backend not initialised\n";
    }
#endif

    std::cout << "== policy independence: Async + flow:: DSL ==\n";
    {
        auto run = [&](bool fuse) {
            TT t(TT::Policy::Async, 2);
            t.set_fusion(fuse);
            auto x = t.input("x", X);
            t.set("W1", W1);
            t.set("b1", b1);
            auto h = x | tp::flow::linear("W1", "b1") | tp::flow::silu;
            auto loss = tp::flow::sum_all(h);
            t.forward();
            t.backward(loss);
            return std::make_pair((double)t.tensor(loss).raw_data()[0], t.num_ops());
        };
        auto a = run(false);
        auto b = run(true);
        check(a.second == 3, "unfused Async graph: 3 operators (got " + std::to_string(a.second) +
                                 ")");
        check(b.second == 2, "fused Async graph: 2 operators (got " + std::to_string(b.second) +
                                 ")");
        check(a.first == b.first, "Async loss identical (" + std::to_string(a.first) + " vs " +
                                      std::to_string(b.first) + ")");
    }

    std::cout << "== training loop: rebuild + fuse every step ==\n";
    {
        auto loop = [&](bool fuse) {
            TT t;
            t.set_fusion(fuse);
            TT::Optimizer opt(t, /*bf16_compute=*/true);
            opt.add("W1", W1);
            opt.add("b1", b1);
            opt.add("W2", W2);
            opt.add("b2", b2);
            double last = 0;
            size_t nops = 0;
            for (int step = 0; step < 3; ++step)
            {
                t.clear_ops(); // rebuild the same graph, as a training loop does
                t.set("x", X);
                t.add(tp::make_linear<TF>("lin1", "x", "W1", "b1", "h1"));
                t.add(tp::make_silu<TF>("act1", "h1", "a1"));
                t.add(tp::make_linear<TF>("lin2", "a1", "W2", "b2", "h2"));
                t.add(tp::make_silu<TF>("act2", "h2", "a2"));
                t.add(tp::make_sum_all<TF>("sum", "a2", "loss"));
                t.forward();
                opt.zero_grad();
                opt.backward("loss");
                opt.step(1e-2f);
                last = (double)t.tensor("loss").raw_data()[0];
                nops = t.num_ops();
            }
            return std::make_pair(last, nops);
        };
        auto a = loop(false);
        auto b = loop(true);
        check(b.second == 3, "fused loop keeps 3 operators after each rebuild (got " +
                                 std::to_string(b.second) + ")");
        check(a.first == b.first, "3 AdamW steps land on the same loss (" +
                                      std::to_string(a.first) + " vs " +
                                      std::to_string(b.first) + ")");
    }

    std::cout << (ok ? "ALL PASS" : "SOME FAIL") << "\n";
    return ok ? 0 : 1;
}
