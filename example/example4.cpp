// example4 — linear attention: GLA / Retention / GDN / KDA forward + backward.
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



static int demo_attention()
{
    const int B = 1, H = 2, L = 8, Dk = 8, Dv = 8;
    std::mt19937 rng(9);
    std::cout << "device: CPU (linear-attention kernels)\n";

    auto q = tp::util::randn<TF>({(size_t)B, (size_t)H, (size_t)L, (size_t)Dk}, 0.4f, rng);
    auto k = tp::util::randn<TF>({(size_t)B, (size_t)H, (size_t)L, (size_t)Dk}, 0.4f, rng);
    auto v = tp::util::randn<TF>({(size_t)B, (size_t)H, (size_t)L, (size_t)Dv}, 0.4f, rng);
    auto a1 = tp::util::urand<TF>({(size_t)B, (size_t)H, (size_t)L, 1}, 0.6f, 0.95f, rng);
    auto aD = tp::util::urand<TF>({(size_t)B, (size_t)H, (size_t)L, (size_t)Dk}, 0.6f, 0.95f, rng);
    auto b1 = tp::util::urand<TF>({(size_t)B, (size_t)H, (size_t)L, 1}, 0.1f, 0.6f, rng);

    auto run = [&](const char *name, auto build) {
        TT t;
        t.input("q", q);
        t.input("k", k);
        t.input("v", v);
        t.input("a", a1);
        t.input("aD", aD);
        t.input("b", b1);
        auto y = build(t);
        auto loss = y | tp::flow::sum_all();
        t.backward(loss.key());
        std::cout << name << "  loss=" << t.tensor(loss.key()).raw_data()[0]
                  << "  |dq|=" << tp::util::norm(t.grad("q"))
                  << "  |dk|=" << tp::util::norm(t.grad("k"))
                  << "  |dv|=" << tp::util::norm(t.grad("v")) << "\n";
    };
    run("GLA      ", [&](TT &t) {
        return tp::flow::gla<TF>(t.var("q"), t.var("k"), t.var("v"), t.var("a"), B, H, L, Dk, Dv);
    });
    run("Retention", [&](TT &t) {
        return tp::flow::retention<TF>(t.var("q"), t.var("k"), t.var("v"), B, H, L, Dk, Dv, 0.8f);
    });
    run("GDN      ", [&](TT &t) {
        return tp::flow::gdn<TF>(t.var("q"), t.var("k"), t.var("v"), t.var("a"), t.var("b"),
                                 B, H, L, Dk, Dv);
    });
    run("KDA      ", [&](TT &t) {
        return tp::flow::kda<TF>(t.var("q"), t.var("k"), t.var("v"), t.var("aD"), t.var("b"),
                                 B, H, L, Dk, Dv);
    });
    return 0;
}

// ----------------------------------------------------------------------------

int main()
{
    TT::set_cpu_threads(8);
    return demo_attention();
}
