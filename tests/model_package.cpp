#include "Tape.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <system_error>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static TensorN::Tensor<TF> rt(std::vector<size_t> sh, float s, std::mt19937 &g)
{
    return tp::util::randn<TF>(sh, s, g);
}
static double maxdiff(const TensorN::Tensor<TF> &a, const TensorN::Tensor<TF> &b)
{
    return tp::util::max_abs_diff(a, b);
}

int main()
{
    std::mt19937 g(11);
    const int B = 4, D = 8, H = 12, V = 16;
    auto W1 = rt({(size_t)H, (size_t)D}, 0.4f, g), b1 = rt({(size_t)H}, 0.1f, g);
    auto W2 = rt({(size_t)H, (size_t)H}, 0.3f, g), b2 = rt({(size_t)H}, 0.1f, g);
    auto W3 = rt({(size_t)V, (size_t)H}, 0.3f, g), X = rt({(size_t)B, (size_t)D}, 0.5f, g);
    std::vector<int64_t> tgt(B);
    for (int i = 0; i < B; ++i) tgt[i] = i % V;

    // ---- author the graph with the typed DSL ------------------------------
    TT t;
    for (auto [n, w] : std::initializer_list<std::pair<const char *, TensorN::Tensor<TF>>>{
             {"W1", W1}, {"b1", b1}, {"W2", W2}, {"b2", b2}, {"W3", W3}})
    {
        t.set(n, w);
        t.mark_param(n);
    }
    t.set("x", X);
    auto h1 = t.var("x") | tp::flow::linear("W1", "b1") | tp::flow::silu;
    auto h2 = h1 | tp::flow::linear("W2", "b2") | tp::flow::silu;
    auto loss = tp::flow::ce_head<TF>(h2, t.var("W3"), tgt, 64);
    const float l0 = t.tensor(loss.key()).raw_data()[0];

    // ---- capture + save ---------------------------------------------------
    const std::string pkg = "tests/build/mlp.tpkg";
    // tests/build is a generated directory: create it here instead of relying
    // on tests/utilities.cpp (or tests/run_tests.sh) having run first — ctest
    // may start this program on a clean tree.
    {
        std::error_code ec;
        std::filesystem::create_directories("tests/build", ec);
    }
    tp::model::save(pkg, t);
    auto spec = tp::model::capture(t);
    bool ok = spec.tensors.size() == 5 && spec.layers.size() == 5 &&
              spec.meta_value("loss") != nullptr;

    // ---- load into a fresh tape ------------------------------------------
    TT t2;
    auto m = tp::model::load<TF>(pkg, t2);
    m.set_input("x", X);
    auto loss2 = m.forward();
    const float l1 = t2.tensor(loss2.key()).raw_data()[0];
    ok &= m.params().size() == 5;
    ok &= m.loss_name() == loss.key();
    ok &= std::fabs(l0 - l1) < 1e-6f;
    ok &= maxdiff(t.tensor("W3"), t2.tensor("W3")) == 0.0;

    // ---- optimizer attach + gradient parity -------------------------------
    TT::Optimizer opt(t2, false);
    m.attach(opt);
    opt.zero_grad();
    opt.backward(loss2.key());
    t.backward(loss.key());
    for (auto n : {"W1", "b1", "W2", "b2", "W3"})
        ok &= maxdiff(t.grad(n), t2.grad(n)) < 1e-6;
    opt.step(1e-3f);

    // ---- re-capture the loaded graph -------------------------------------
    auto spec2 = tp::model::capture(t2, m.loss_name());
    ok &= spec2.tensors.size() == 5 && spec2.layers.size() == 5;

    // ---- target override --------------------------------------------------
    std::vector<int64_t> tgt2(B, 1);
    TT t3;
    auto m3 = tp::model::load<TF>(pkg, t3, &tgt2);
    m3.set_input("x", X);
    m3.forward();
    ok &= std::fabs(t3.tensor(m3.loss_name()).raw_data()[0] - l0) > 1e-7f;

    std::printf("model package: tensors=%zu layers=%zu params=%zu loss %.6f -> %.6f  %s\n",
                spec.tensors.size(), spec.layers.size(), m.params().size(), l0, l1,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
