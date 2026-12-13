#include "Tape.hpp"
#include <iostream>
#include <random>
#include <cmath>
#include <string>
#include <vector>
namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(77);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.5f)
{
    return tp::util::randn<TF>(sh, s, rng);
}
static bool near(const TensorN::Tensor<TF> &a, const TensorN::Tensor<TF> &b, float tol = 2e-5f)
{
    if (a.size() != b.size()) return false;
    return tp::util::max_abs_diff(a, b) <= (double)tol;
}
static double gcheck(TT &t, const std::string &p, const std::string &lk, double eps = 1e-2)
{
    auto &P = t.tensor(p);
    float *d = P.raw_data();
    double mr = 0;
    for (size_t i = 0; i < P.size(); ++i)
    {
        float o = d[i];
        d[i] = o + (float)eps;
        t.forward();
        double lp = t.tensor(lk).raw_data()[0];
        d[i] = o - (float)eps;
        t.forward();
        double lm = t.tensor(lk).raw_data()[0];
        d[i] = o;
        double num = (lp - lm) / (2 * eps);
        double ana = t.grad(p).raw_data()[i];
        double den = std::max(1e-3, std::abs(num) + std::abs(ana));
        mr = std::max(mr, std::abs(num - ana) / den);
    }
    return mr;
}
int main()
{
    bool ok = true;

    // ---- 1) stack fw/bw ----
    {
        TT t;
        t.set("a", randt({2, 3}));
        t.set("b", randt({2, 3}));
        auto s = tp::flow::stack<TF>({t.var("a"), t.var("b")});
        auto loss = s | tp::flow::sum_all();
        t.backward(loss.key());
        double m = std::max(gcheck(t, "a", loss.key()), gcheck(t, "b", loss.key()));
        std::cout << "stack gradcheck maxrel=" << m << (m < 2e-2 ? "  PASS" : "  FAIL") << std::endl;
        ok &= (m < 2e-2);
    }

    // ---- 2) grouped_linear fw/bw ----
    {
        const int E = 2, nmax = 2, D = 3, Nout = 2;
        TT t;
        t.set("xg", randt({(size_t)E * nmax, (size_t)D}));
        t.set("W", randt({(size_t)E, (size_t)Nout, (size_t)D}));
        auto y = tp::flow::grouped_linear<TF>(t.var("xg"), t.var("W"), E, nmax);
        auto loss = y | tp::flow::sum_all();
        t.backward(loss.key());
        double m = std::max(gcheck(t, "xg", loss.key()), gcheck(t, "W", loss.key()));
        std::cout << "grouped_linear gradcheck maxrel=" << m << (m < 2e-2 ? "  PASS" : "  FAIL") << std::endl;
        ok &= (m < 2e-2);
    }

    // ---- 3) host dispatch ----
    {
        const int N = 4, E = 3, K = 2;
        std::vector<float> P = {
            0.10f, 0.70f, 0.20f,
            0.60f, 0.30f, 0.10f,
            0.20f, 0.15f, 0.65f,
            0.90f, 0.06f, 0.04f};
        auto d = tp::moe::make_dispatch(P.data(), N, E, K, 1);
        bool okd = d.nmax == 3 && d.E == 3 && d.K == 2;
        okd = okd && d.ecnt == std::vector<int32_t>({3, 3, 2});
        okd = okd && d.eoff == std::vector<int32_t>({0, 3, 6});
        // e0 tokens: 1,2,3 ; e1: 0,1,3 ; e2: 0,2
        std::vector<int32_t> want_src = {1, 2, 3, 0, 1, 3, 0, 2, 0};
        okd = okd && d.src_row == want_src;
        // first sorted entry belongs to expert 0: token1 top-1 weight 0.60
        okd = okd && d.w[0] == 0.60f;
        std::cout << "dispatch=" << (okd ? "PASS" : "FAIL") << " nmax=" << d.nmax << std::endl;
        ok &= okd;
    }

    // ---- 4) composed MoE: dispatch -> gather -> stack -> grouped -> scatter ----
    {
        const int N = 4, Dm = 3, E = 3, K = 2, O = 2;
        auto X = randt({(size_t)N, (size_t)Dm}, 0.8f);
        std::vector<float> P = {
            0.10f, 0.70f, 0.20f,
            0.60f, 0.30f, 0.10f,
            0.20f, 0.15f, 0.65f,
            0.90f, 0.06f, 0.04f};
        auto W0 = randt({(size_t)O, (size_t)Dm});
        auto W1 = randt({(size_t)O, (size_t)Dm});
        auto W2 = randt({(size_t)O, (size_t)Dm});

        TT t;
        auto x = t.input("x", X);
        t.set("probs", TensorN::Tensor<TF>({(size_t)N, (size_t)E}, P));
        t.set("E0", W0); t.set("E1", W1); t.set("E2", W2);
        t.mark_param("E0"); t.mark_param("E1"); t.mark_param("E2");

        auto d = tp::flow::dispatch<TF>(t.var("probs"), N, E, K, 1);
        std::vector<int64_t> src(d.src_row.begin(), d.src_row.end());
        std::vector<float> wpad((size_t)E * d.nmax, 0.f);
        for (int e = 0; e < E; ++e)
            for (int i = 0; i < d.ecnt[(size_t)e]; ++i)
                wpad[(size_t)e * d.nmax + i] = d.w[(size_t)(d.eoff[(size_t)e] + i)];

        auto xg = tp::flow::gather<TF>(x, src);
        auto Ws = tp::flow::stack<TF>({t.var("E0"), t.var("E1"), t.var("E2")});
        auto yg = tp::flow::grouped_linear<TF>(xg, Ws, E, d.nmax);
        auto gate = t.input("gate", TensorN::Tensor<TF>({(size_t)E * d.nmax}, wpad));
        auto out = tp::flow::scatter<TF>(yg, gate, src, (size_t)N);
        auto loss = out | tp::flow::sum_all();
        t.backward(loss.key());

        // manual reference forward
        TensorN::Tensor<TF> ref({(size_t)N, (size_t)O});
        for (int n = 0; n < N; ++n)
            for (int o = 0; o < O; ++o)
            {
                float acc = 0.f;
                for (int e = 0; e < E; ++e)
                    for (int i = 0; i < d.ecnt[(size_t)e]; ++i)
                    {
                        int row = d.src_row[(size_t)e * d.nmax + i];
                        if (row != n) continue;
                        float w = wpad[(size_t)e * d.nmax + i];
                        float dot = 0.f;
                        const TensorN::Tensor<TF> *We = (e == 0 ? &W0 : e == 1 ? &W1 : &W2);
                        for (int dd = 0; dd < Dm; ++dd)
                            dot += X.raw_data()[(size_t)n * Dm + dd] * We->raw_data()[(size_t)o * Dm + dd];
                        acc += w * dot;
                    }
                ref.raw_data()[(size_t)n * O + o] = acc;
            }
        bool same = near(t.tensor(out.key()), ref, 3e-5f);
        double m = std::max({gcheck(t, "E0", loss.key()), gcheck(t, "E1", loss.key()), gcheck(t, "E2", loss.key()), gcheck(t, "x", loss.key())});
        std::cout << "moe compose fwd=" << (same ? "PASS" : "FAIL")
                  << " gradcheck maxrel=" << m << (m < 3e-2 ? "  PASS" : "  FAIL") << std::endl;
        ok &= same && (m < 3e-2);
    }

    std::cout << (ok ? "ALL PASS" : "SOME FAIL") << std::endl;
    return ok ? 0 : 1;
}
