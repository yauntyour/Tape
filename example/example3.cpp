// example3 — MoE: dispatch -> gather -> stack -> grouped_linear -> scatter.
#include "Tape.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;



static int demo_moe()
{
    const int N = 8, Dm = 16, E = 3, K = 2, O = 16;
    std::mt19937 rng(3);
    std::cout << "device: CPU (MoE host routing + grouped GEMM demo)\n";

    auto X = tp::util::randn<TF>({(size_t)N, (size_t)Dm}, 0.8f, rng);
    TensorN::Tensor<TF> probs({(size_t)N, (size_t)E});
    for (int n = 0; n < N; ++n)
    {
        float sum = 0.f;
        for (int e = 0; e < E; ++e)
        {
            probs.raw_data()[(size_t)n * E + e] = (float)((n * 7 + e * 5) % 11 + 1);
            sum += probs.raw_data()[(size_t)n * E + e];
        }
        for (int e = 0; e < E; ++e) probs.raw_data()[(size_t)n * E + e] /= sum;
    }

    TT t;
    t.input("x", X);
    t.set("probs", probs);
    t.set("E0", tp::util::randn<TF>({(size_t)O, (size_t)Dm}, 0.4f, rng));
    t.set("E1", tp::util::randn<TF>({(size_t)O, (size_t)Dm}, 0.4f, rng));
    t.set("E2", tp::util::randn<TF>({(size_t)O, (size_t)Dm}, 0.4f, rng));
    t.mark_param("E0");
    t.mark_param("E1");
    t.mark_param("E2");

    auto d = tp::flow::dispatch<TF>(t.var("probs"), N, E, K, 1);
    std::cout << "dispatch: nmax=" << d.nmax << " ecnt=[";
    for (int e = 0; e < E; ++e) std::cout << (e ? "," : "") << d.ecnt[(size_t)e];
    std::cout << "]\n";

    std::vector<int64_t> src(d.src_row.begin(), d.src_row.end());
    std::vector<float> wpad((size_t)E * d.nmax, 0.f);
    for (int e = 0; e < E; ++e)
        for (int i = 0; i < d.ecnt[(size_t)e]; ++i)
            wpad[(size_t)e * d.nmax + i] = d.w[(size_t)(d.eoff[(size_t)e] + i)];

    auto xg = tp::flow::gather<TF>(t.var("x"), src);
    auto Ws = tp::flow::stack<TF>({t.var("E0"), t.var("E1"), t.var("E2")});
    auto yg = tp::flow::grouped_linear<TF>(xg, Ws, E, d.nmax);
    auto gate = t.input("gate", TensorN::Tensor<TF>({(size_t)E * d.nmax}, wpad));
    auto out = tp::flow::scatter<TF>(yg, gate, src, (size_t)N);
    auto loss = out | tp::flow::sum_all();
    t.backward(loss.key());
    std::cout << "loss=" << t.tensor(loss.key()).raw_data()[0] << "\n";
    for (auto n : {"E0", "E1", "E2", "x"})
        std::cout << "  |grad " << n << "| = " << tp::util::norm(t.grad(n)) << "\n";
    return 0;
}

// ----------------------------------------------------------------------------

int main()
{
    TT::set_cpu_threads(8);
    return demo_moe();
}
