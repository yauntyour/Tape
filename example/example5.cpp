// example5 — optimizer extension points: register_algo, cfg["step"], clip.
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



static int demo_optimizer()
{
    const int M = 16, D = 8, O = 4;
    std::mt19937 rng(21);
    std::cout << "device: CPU (host-side optimizer demo)\n";

    TT t;
    TT::Optimizer opt(t, false);
    opt.add("W", tp::util::randn<TF>({(size_t)O, (size_t)D}, 0.5f, rng));
    opt.add("b", tp::util::filled<TF>({(size_t)O}, 0.f));
    opt.set("wd", 1e-3f);
    opt.set("clip", 0.5f);

    auto X = tp::util::randn<TF>({(size_t)M, (size_t)D}, 0.8f, rng);
    auto Y = tp::util::randn<TF>({(size_t)M, (size_t)O}, 0.5f, rng);
    t.input("x", X);
    t.input("target", Y);
    auto pred = t.var("x") | tp::flow::linear("W", "b");
    auto loss = tp::flow::mse<TF>(pred, t.var("target"));

    auto train = [&](const char *name, int steps, float lr) {
        float first = 0, last = 0;
        for (int s = 1; s <= steps; ++s)
        {
            t.forward();
            const float lv = t.tensor(loss.key()).raw_data()[0];
            if (s == 1) first = lv;
            last = lv;
            opt.zero_grad();
            opt.backward(loss.key());
            opt.step(lr);
        }
        std::cout << name << "  loss " << first << " -> " << last << "\n";
    };

    train("AdamW     ", 10, 1e-2f);
    std::cout << "clip_scale (clip=0.5) = " << opt.clip_scale() << "\n";

    opt.register_algo("signsgd", [](TT::Optimizer &o, float lr) {
        for (auto &[n, p] : o.params())
        {
            auto it = o.tape().grads.find(n);
            if (it == o.tape().grads.end() || it->second.size() != p.master.size()) continue;
            float *w = p.master.raw_data();
            const float *g = it->second.raw_data();
            for (size_t i = 0; i < p.master.size(); ++i)
                w[i] -= lr * (g[i] > 0.f ? 1.f : (g[i] < 0.f ? -1.f : 0.f));
        }
    });
    opt.set("algo", std::string("signsgd"));
    train("signSGD   ", 5, 2e-3f);

    opt.set("step", TT::Optimizer::StepFn([](TT::Optimizer &o, float lr) {
        std::cout << "  [cfg step hook] lr=" << lr
                  << " W[0]=" << o.master("W").raw_data()[0] << "\n";
    }));
    t.forward();
    opt.zero_grad();
    opt.backward(loss.key());
    opt.step(1e-3f);
    return 0;
}

int main()
{
    TT::set_cpu_threads(8);
    return demo_optimizer();
}
