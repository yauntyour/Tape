// example2 — self-describing model package (capture/save/load).
#include "Tape.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;



static int demo_package(int device_mode, const std::string &out)
{
    const int B = 4, D = 8, H = 12, V = 16;
    std::mt19937 rng(7);
    std::error_code ec;
    std::filesystem::create_directories(out, ec);

    TT t;
    std::string why;
    tp::util::DevicePreference pref =
        device_mode == 1 ? tp::util::DevicePreference::CPU
        : device_mode == 2 ? tp::util::DevicePreference::CUDA
                           : tp::util::DevicePreference::Auto;
    bool cuda = false;
    try
    {
        cuda = tp::util::select_device(t, pref, &why);
    }
    catch (const std::exception &e)
    {
        std::cerr << "CUDA requested but unavailable: " << e.what() << std::endl;
        return 2;
    }
    if (!why.empty()) std::cout << "CUDA unavailable: " << why << " -> using CPU" << std::endl;
    std::cout << tp::util::device_string(cuda);
    std::cout << "\n";

    TT::Optimizer opt(t, false);
    opt.add("W1", tp::util::randn<TF>({(size_t)H, (size_t)D}, 0.4f, rng));
    opt.add("b1", tp::util::randn<TF>({(size_t)H}, 0.1f, rng));
    opt.add("W2", tp::util::randn<TF>({(size_t)H, (size_t)H}, 0.3f, rng));
    opt.add("b2", tp::util::randn<TF>({(size_t)H}, 0.1f, rng));
    opt.add("W3", tp::util::randn<TF>({(size_t)V, (size_t)H}, 0.3f, rng));
    auto X = tp::util::randn<TF>({(size_t)B, (size_t)D}, 0.5f, rng);
    std::vector<int64_t> tgt(B);
    for (int i = 0; i < B; ++i) tgt[i] = i % V;

    t.set("x", X);
    auto h1 = t.var("x") | tp::flow::linear("W1", "b1") | tp::flow::silu;
    auto h2 = h1 | tp::flow::linear("W2", "b2") | tp::flow::silu;
    auto loss = tp::flow::ce_head<TF>(h2, t.var("W3"), tgt, 64);
    const float l0 = t.tensor(loss.key()).raw_data()[0];

    const std::string pkg = out + "/mini_mlp.tpkg";
    tp::model::save(pkg, t);
    std::cout << "captured " << opt.num_params() << " parameters -> " << pkg << "\n";

    TT t2;
    auto m = tp::model::load<TF>(pkg, t2);
    if (cuda) t2.set_device(TT::Device::CUDA);
    m.set_input("x", X);
    auto loss2 = m.forward();
    const float l1 = t2.tensor(loss2.key()).raw_data()[0];
    std::cout << "loaded " << m.params().size() << " parameters, loss " << l0 << " -> " << l1
              << " (" << (std::fabs(l0 - l1) < 1e-6f ? "match" : "MISMATCH") << ")\n";

    TT::Optimizer opt2(t2, false);
    m.attach(opt2);
    opt2.zero_grad();
    opt2.backward(loss2.key());
    opt2.step(1e-3f);
    std::cout << "attached optimizer and ran one step\nparams:";
    for (auto &n : m.params()) std::cout << ' ' << n;
    std::cout << "\n";
    return 0;
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv)
{
    if (tp::util::has_flag(argc, argv, "--help") || tp::util::has_flag(argc, argv, "-h"))
    {
        std::cout << "usage: example2 [--cpu | --cuda] [--threads N] [--out DIR]\n";
        return 0;
    }
    const int threads = tp::util::int_arg(argc, argv, "--threads", 8);
    const std::string out = tp::util::str_arg(argc, argv, "--out", "example/build");
    const int mode = tp::util::has_flag(argc, argv, "--cpu") ? 1
                     : tp::util::has_flag(argc, argv, "--cuda") ? 2
                                                              : 0;
    TT::set_cpu_threads(threads);
    return demo_package(mode, out);
}
