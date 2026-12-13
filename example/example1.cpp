// ============================================================================
// example1 — compact GPT training with automatic CUDA/CPU selection.
//
//   default     GPT training (BF16) + FP32 reference + safetensors export
//   --cpu/--cuda
//   --steps N / --threads N / --fp32 / --out DIR
//
// The GPT demo trains in BF16 (FP32 masters), auto-selects CUDA or CPU, then
// switches to FP32 and exports weights + gradients + reference logits/loss in
// safetensors format.  Verify with:
//
//   python example/gpt_torch_check.py --dir example/build
//
// ============================================================================
#include "Tape.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

// ----------------------------------------------------------------------------
// demo 1: compact GPT, auto CUDA/CPU, export safetensors
// ----------------------------------------------------------------------------
static int demo_gpt(int steps, int threads, bool fp32_train, int device_mode,
                    const std::string &out)
{
    const int B = 4, S = 16, D = 64, H = 4, Dh = 16, F = 256, V = 128, L = 2;
    const float EPS = 1e-6f, LR = 3e-3f;
    std::error_code ec;
    std::filesystem::create_directories(out, ec);

    std::mt19937 rng(1234);
    TT t;
    TT::set_cpu_threads(threads);
    std::string why;
    tp::util::DevicePreference pref =
        device_mode == 1   ? tp::util::DevicePreference::CPU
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
    if (!why.empty())
        std::cout << "CUDA unavailable: " << why << " -> using CPU" << std::endl;
    std::cout << tp::util::device_string(cuda);
    std::cout << " | train " << (fp32_train ? "FP32" : "BF16") << "\n";

    TT::Optimizer opt(t, !fp32_train);
    opt.set("wd", 0.01f);
    opt.set("beta1", 0.9f);
    opt.set("beta2", 0.999f);
    opt.set("eps", 1e-8f);

    // PyTorch state_dict compatible parameter names
    opt.add("tok_emb.weight", tp::util::randn<TF>({(size_t)V, (size_t)D}, 0.02f, rng));
    opt.add("pos_emb.weight", tp::util::randn<TF>({(size_t)S, (size_t)D}, 0.02f, rng));
    for (int i = 0; i < L; ++i)
    {
        const std::string p = "blocks." + std::to_string(i) + ".";
        opt.add(p + "ln1.weight", tp::util::filled<TF>({(size_t)D}, 1.f));
        opt.add(p + "attn.q_proj.weight", tp::util::randn<TF>({(size_t)D, (size_t)D}, 0.02f, rng));
        opt.add(p + "attn.k_proj.weight", tp::util::randn<TF>({(size_t)D, (size_t)D}, 0.02f, rng));
        opt.add(p + "attn.v_proj.weight", tp::util::randn<TF>({(size_t)D, (size_t)D}, 0.02f, rng));
        opt.add(p + "attn.out_proj.weight", tp::util::randn<TF>({(size_t)D, (size_t)D}, 0.02f, rng));
        opt.add(p + "ln2.weight", tp::util::filled<TF>({(size_t)D}, 1.f));
        opt.add(p + "mlp.fc1.weight", tp::util::randn<TF>({(size_t)F, (size_t)D}, 0.02f, rng));
        opt.add(p + "mlp.fc1.bias", tp::util::filled<TF>({(size_t)F}, 0.f));
        opt.add(p + "mlp.fc2.weight", tp::util::randn<TF>({(size_t)D, (size_t)F}, 0.02f, rng));
        opt.add(p + "mlp.fc2.bias", tp::util::filled<TF>({(size_t)D}, 0.f));
    }
    opt.add("ln_f.weight", tp::util::filled<TF>({(size_t)D}, 1.f));
    std::cout << "params: " << opt.num_params() << "\n";

    // fixed next-token batch
    std::vector<int64_t> ids((size_t)B * S), tgt((size_t)B * S), pos((size_t)B * S);
    std::uniform_int_distribution<int> ud(0, V - 1);
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < S; ++s)
        {
            const size_t i = (size_t)b * S + s;
            ids[i] = ud(rng);
            pos[i] = s;
            tgt[i] = ids[(size_t)b * S + (s + 1) % S];
        }

    t.clear_ops();
    auto x = tp::flow::embedding<TF>(t.var("tok_emb.weight"), ids);
    auto pe = tp::flow::gather<TF>(t.var("pos_emb.weight"), pos);
    auto h = x | tp::flow::add(pe.key());
    for (int i = 0; i < L; ++i)
    {
        const std::string p = "blocks." + std::to_string(i) + ".";
        auto n1 = h | tp::flow::rmsnorm(p + "ln1.weight", EPS);
        auto q = n1 | tp::flow::linear(p + "attn.q_proj.weight");
        auto k = n1 | tp::flow::linear(p + "attn.k_proj.weight");
        auto v = n1 | tp::flow::linear(p + "attn.v_proj.weight");
        auto a = tp::flow::mha<TF>(q, k, v, B, S, H, Dh, true);
        auto o = a | tp::flow::linear(p + "attn.out_proj.weight");
        h = h | tp::flow::add(o.key());

        auto n2 = h | tp::flow::rmsnorm(p + "ln2.weight", EPS);
        auto f = n2 | tp::flow::linear(p + "mlp.fc1.weight", p + "mlp.fc1.bias") |
                 tp::flow::gelu_tanh |
                 tp::flow::linear(p + "mlp.fc2.weight", p + "mlp.fc2.bias");
        h = h | tp::flow::add(f.key());
    }
    auto hn = h | tp::flow::rmsnorm("ln_f.weight", EPS);
    auto logits = hn | tp::flow::linear("tok_emb.weight"); // tied head
    auto loss = tp::flow::cross_entropy<TF>(logits, tgt);

    if (cuda)
    {
        size_t gpu = 0, cpu = 0;
        auto &be = tp::cuda_be::backend();
        for (auto &n : t.order)
            (be.supports(t.ops.at(n)) ? gpu : cpu)++;
        std::cout << "ops: " << gpu << " on GPU, " << cpu
                  << " CPU fallback (attention + cross-entropy)\n";
    }

    float first = 0.f, last = 0.f;
    for (int step = 1; step <= steps; ++step)
    {
        t.forward();
        t.sync();
        const float lv = t.tensor(loss.key()).raw_data()[0];
        if (step == 1)
            first = lv;
        last = lv;
        if (!std::isfinite(lv))
        {
            std::cerr << "non-finite loss at step " << step << "\n";
            return 1;
        }
        opt.zero_grad();
        opt.backward(loss.key(), tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
        opt.step(LR);
        t.sync();
        if (step == 1 || step % 10 == 0 || step == steps)
            std::cout << "  step " << std::setw(3) << step << "  loss " << std::fixed
                      << std::setprecision(6) << lv << "\n";
    }
    std::cout << "train loss: " << first << " -> " << last << "\n";

    // FP32 reference forward + backward for the PyTorch check
    t.set_precision(TT::Precision::F32);
    t.bump_weight_version();
    t.forward();
    t.sync();
    const auto &ref_logits = t.tensor(logits.key());
    const auto &ref_loss = t.tensor(loss.key());
    opt.zero_grad();
    opt.backward(loss.key(), tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
    t.sync();
    std::cout << "FP32 reference loss: " << ref_loss.raw_data()[0] << "\n";

    {
        tp::io::SafeTensorsWriter w;
        for (auto &[name, p] : opt.params())
        {
            w.add(name, t.tensor(name));
            w.add("grad." + name, t.grad(name));
        }
        w.add("ref.logits", ref_logits);
        w.add("ref.loss", ref_loss);
        const std::string st_path = out + "/gpt.safetensors";
        w.save(st_path);

        std::ofstream cfg(out + "/gpt_config.json");
        cfg << std::setprecision(9);
        cfg << "{\"B\":" << B << ",\"S\":" << S << ",\"D\":" << D << ",\"H\":" << H
            << ",\"Dh\":" << Dh << ",\"F\":" << F << ",\"V\":" << V << ",\"layers\":" << L
            << ",\"eps\":" << EPS << ",\"steps\":" << steps << ",\"lr\":" << LR
            << ",\"train_dtype\":\"" << (fp32_train ? "float32" : "bfloat16")
            << "\",\"ref_loss\":" << ref_loss.raw_data()[0] << "}\n";

        std::ofstream batch(out + "/gpt_batch.json");
        batch << "{\"ids\":[";
        for (size_t i = 0; i < ids.size(); ++i)
            batch << (i ? "," : "") << ids[i];
        batch << "],\"targets\":[";
        for (size_t i = 0; i < tgt.size(); ++i)
            batch << (i ? "," : "") << tgt[i];
        batch << "]}\n";

        std::cout << "exported " << st_path << " (" << ref_logits.size() << " logits)\n"
                  << "verify with PyTorch:\n  python example/gpt_torch_check.py --dir " << out << "\n";
    }
    return 0;
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
int main(int argc, char **argv)
{
    if (tp::util::has_flag(argc, argv, "--help") || tp::util::has_flag(argc, argv, "-h"))
    {
        std::cout << "usage: example1 [--steps N] [--threads N] [--fp32] [--cpu|--cuda] [--out DIR]\n";
        return 0;
    }
    const int steps = tp::util::int_arg(argc, argv, "--steps", 60);
    const int threads = tp::util::int_arg(argc, argv, "--threads", 8);
    const std::string out = tp::util::str_arg(argc, argv, "--out", "example/build");
    const int mode = tp::util::has_flag(argc, argv, "--cpu")    ? 1
                     : tp::util::has_flag(argc, argv, "--cuda") ? 2
                                                                : 0;
    TT::set_cpu_threads(threads);
    return demo_gpt(steps, threads, tp::util::has_flag(argc, argv, "--fp32"), mode, out);
}
