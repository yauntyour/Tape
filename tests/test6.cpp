#include "Tape.hpp"
#include <iostream>
#include <random>
#include <cmath>
#include <string>
#include <vector>
namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(2025);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.4f)
{
    return tp::util::randn<TF>(sh, s, rng);
}
static bool near(const TensorN::Tensor<TF> &a, const TensorN::Tensor<TF> &b, float tol = 2e-5f)
{
    if (a.size() != b.size()) return false;
    return tp::util::max_abs_diff(a, b) <= (double)tol;
}
static float bf(float v) { return float(TensorN::bfloat16(v)); }

int main()
{
    bool ok = true;
    const int N = 6, D = 4, V = 9;
    auto X = randt({(size_t)N, (size_t)D});
    auto W0 = randt({(size_t)V, (size_t)D});
    std::vector<int64_t> tgt = {0, 3, 1, 8, 2, 7};

    // ---- 1) chunked ce_head matches cross_entropy (loss + dH + dW) ----
    {
        TT a; // fp32 reference
        a.set("h", X);
        a.set("W", W0);
        auto logits = a.var("h") | tp::flow::linear("W");
        auto la = tp::flow::cross_entropy<TF>(logits, tgt);
        a.backward(la.key());

        TT b;
        b.set("h", X);
        b.set("W", W0);
        auto lb = tp::flow::ce_head<TF>(b.var("h"), b.var("W"), tgt, 4);
        b.backward(lb.key());

        bool eq = std::abs(a.tensor(la.key()).raw_data()[0] - b.tensor(lb.key()).raw_data()[0]) < 2e-5f;
        eq = eq && near(a.grad("h"), b.grad("h"), 3e-5f) && near(a.grad("W"), b.grad("W"), 3e-5f);
        std::cout << "ce_head vs cross_entropy=" << (eq ? "PASS" : "FAIL")
                  << "  lossA=" << a.tensor(la.key()).raw_data()[0]
                  << " lossB=" << b.tensor(lb.key()).raw_data()[0] << std::endl;
        ok &= eq;
    }

    // ---- 2) optimizer training loop: AdamW, buffer reuse, master views ----
    {
        TT t;
        tp::Tape<TF>::Optimizer opt(t); // BF16 compute by default
        opt.set("clip", 1.0f);
        const int V2 = 5;
        std::vector<int64_t> tgt2 = {0, 3, 1, 4, 2, 3};
        auto W1 = randt({5, 3}, 0.6f), b1 = randt({5}, 0.1f);
        auto W2 = randt({(size_t)V2, 5}, 0.6f), b2 = randt({(size_t)V2}, 0.1f);
        opt.add("W1", W1);
        opt.add("b1", b1);
        opt.add("W2", W2);
        opt.add("b2", b2);

        auto Xt = randt({(size_t)N, 3}, 0.8f);
        float first = 0, last = 0;
        const TF *w1_ptr_before = nullptr;
        const TF *g1_ptr_before = nullptr;
        for (int step = 0; step < 40; ++step)
        {
            t.clear_ops();
            auto x = t.input("x", Xt);
            auto y = x | tp::flow::linear("W1", "b1") | tp::flow::silu() | tp::flow::linear("W2", "b2");
            auto loss = tp::flow::ce_head<TF>(y, t.var("W2"), tgt2, 4); // square tied head
            opt.zero_grad();
            opt.backward(loss.key(), tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
            if (step == 0) first = t.tensor(loss.key()).raw_data()[0];
            last = t.tensor(loss.key()).raw_data()[0];
            const TF *wptr = t.tensor("W1").raw_data();
            const TF *gptr = t.grad("W1").raw_data();
            if (step == 0)
            {
                w1_ptr_before = wptr;
                g1_ptr_before = gptr;
            }
            else if (wptr != w1_ptr_before || gptr != g1_ptr_before)
            {
                std::cout << "buffer reuse FAIL at step " << step << "\n";
                ok = false;
            }
            opt.step(0.05f);
        }
        bool conv = last < first * 0.5f;
        bool view = t.tensor("W1").raw_data() == opt.master("W1").raw_data();
        std::cout << "adamw loss " << first << " -> " << last << (conv ? "  PASS" : "  FAIL")
                  << " | master view=" << (view ? "PASS" : "FAIL") << std::endl;
        ok &= conv && view;
    }

    // ---- 3) backward config: ce_scale / accumulate ----
    {
        TT t;
        std::vector<int64_t> tgt3 = {0, 2, 1, 0, 2, 1};
        t.set("Wa", randt({3, 3}, 0.5f));
        t.set("ba", randt({3}, 0.1f));
        t.mark_param("Wa");
        t.mark_param("ba");
        auto Xa = randt({(size_t)N, 3}, 0.8f);
        auto build = [&]()
        {
            t.clear_ops();
            auto x = t.input("x", Xa);
            auto y = x | tp::flow::linear("Wa", "ba");
            return tp::flow::ce_head<TF>(y, t.var("Wa"), tgt3, 4);
        };
        auto l1 = build();
        t.backward(l1.key(), false);
        auto g1 = t.grad("Wa").raw_data()[0];
        auto l2 = build();
        t.backward(l2.key(), false);
        auto g1b = t.grad("Wa").raw_data()[0];

        auto l3 = build();
        t.backward(l3.key(), false); // zero + full
        float gfull = t.grad("Wa").raw_data()[0];
        t.set_backward_config(tp::BackwardConfig{.ce_scale = 0.5f});
        t.backward(l3.key());
        float ghalf = t.grad("Wa").raw_data()[0];
        bool scale_ok = std::abs(ghalf - 0.5f * gfull) < 1e-4f;

        t.set_backward_config(tp::BackwardConfig{});
        t.backward(l3.key(), false);
        float gacc1 = t.grad("Wa").raw_data()[0];
        t.set_backward_config(tp::BackwardConfig{.accumulate = true});
        t.backward(l3.key());
        float gacc2 = t.grad("Wa").raw_data()[0];
        std::cout << "  [dbg] gfull=" << gfull << " ghalf=" << ghalf
                  << " gacc1=" << gacc1 << " gacc2=" << gacc2
                  << " accum=" << (int)t.backward_config().accumulate << std::endl;
        bool acc_ok = std::abs(gacc2 - 2.f * gacc1) < 1e-4f;
        bool det_ok = std::abs(g1b - g1) < 1e-5f;
        std::cout << "config ce_scale=" << (scale_ok ? "PASS" : "FAIL")
                  << " accumulate=" << (acc_ok ? "PASS" : "FAIL")
                  << " deterministic=" << (det_ok ? "PASS" : "FAIL") << std::endl;
        ok &= scale_ok && acc_ok && det_ok;
    }

    // ---- 4) BF16 autocast numerics vs manual reference ----
    {
        const int M = 3, Dd = 3, O = 2;
        auto Xi = randt({(size_t)M, (size_t)Dd}, 0.8f);
        auto Wi = randt({(size_t)O, (size_t)Dd}, 0.7f);
        auto bi = randt({(size_t)O}, 0.2f);
        TT t;
        t.set_precision(TT::Precision::BFloat16);
        t.set("x", Xi);
        t.set("W", Wi);
        t.set("b", bi);
        auto y = t.var("x") | tp::flow::linear("W", "b");
        t.add(tp::make_sum_all<TF>("sum/op", y.key(), "loss"));
        t.backward("loss");

        double maxdiff = 0;
        for (int m = 0; m < M; ++m)
            for (int o = 0; o < O; ++o)
            {
                float acc = bf(bi.raw_data()[o]);
                for (int d = 0; d < Dd; ++d)
                    acc += bf(Xi.raw_data()[m * Dd + d]) * bf(Wi.raw_data()[o * Dd + d]);
                acc = bf(acc);
                float got = t.tensor(y.key()).raw_data()[m * O + o];
                maxdiff = std::max(maxdiff, (double)std::abs(got - acc));
            }
        double gdiff = 0;
        for (int o = 0; o < O; ++o)
            for (int d = 0; d < Dd; ++d)
            {
                float ref = 0;
                for (int m = 0; m < M; ++m) ref += bf(Xi.raw_data()[m * Dd + d]);
                gdiff = std::max(gdiff, (double)std::abs(t.grad("W").raw_data()[o * Dd + d] - ref));
            }
        bool keep = (Wi.raw_data()[0] == t.tensor("W").raw_data()[0]);
        std::cout << "bf16 autocast out maxdiff=" << maxdiff << " dW maxdiff=" << gdiff
                  << " fp32-master=" << (keep ? "PASS" : "FAIL") << std::endl;
        ok &= (maxdiff < 1e-6) && (gdiff < 1e-5) && keep;
    }

    // ---- 5) custom optimizer via cfg hash table ----
    {
        TT t;
        tp::Tape<TF>::Optimizer opt(t, false); // fp32 compute for this test
        auto W = randt({2, 2});
        opt.add("W", W);
        t.clear_ops();
        auto x = t.input("x", randt({2, 2}));
        auto y = x | tp::flow::linear("W");
        auto loss = y | tp::flow::sum_all();
        opt.zero_grad();
        opt.backward(loss.key());
        float w0 = opt.master("W").raw_data()[0];
        opt.set("step", tp::Tape<TF>::Optimizer::StepFn(
                           [](tp::Tape<TF>::Optimizer &o, float)
                           {
                               auto &w = o.master("W");
                               w.raw_data()[0] = 123.f;
                           }));
        opt.step(0.1f);
        bool custom = std::abs(opt.master("W").raw_data()[0] - 123.f) < 1e-6f;
        std::cout << "custom optimizer hook=" << (custom ? "PASS" : "FAIL") << std::endl;
        ok &= custom && (w0 != 123.f);
    }

    std::cout << (ok ? "ALL PASS" : "SOME FAIL") << std::endl;
    return ok ? 0 : 1;
}
