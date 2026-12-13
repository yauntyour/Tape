// Tape benchmark: shared weights with bench_torch.py, human + JSON output.
#include "Tape.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static constexpr int B = 64, D = 256, H = 512, V = 4096;
static constexpr int STEPS = 30, WARMUP = 3, CHUNK = 1024;
static constexpr float LR = 1e-3f, WD = 0.01f;

static std::unordered_map<std::string, TensorN::Tensor<TF>> load_weights(const char *path, std::vector<int64_t> &tgt)
{
    auto raw = TensorN::load_safetensors_raw(path);
    std::unordered_map<std::string, TensorN::Tensor<TF>> out;
    for (auto &[name, st] : raw)
    {
        if (name == "targets")
        {
            auto t = TensorN::from_safetensor<int64_t>(st);
            tgt.assign(t.raw_data(), t.raw_data() + t.size());
        }
        else
        {
            out.emplace(name, TensorN::from_safetensor<TF>(st));
        }
    }
    if (out.count("x") == 0) tp::tape_fail("weights file needs an 'x' tensor");
    return out;
}

static double cur_mb()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof(pmc)))
        return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
#endif
    return 0.0;
}
static double peak_mb()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof(pmc)))
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
#endif
    return 0.0;
}

int main(int argc, char **argv)
{
    const bool bf16 = argc > 1 && std::strcmp(argv[1], "bf16") == 0;
    const char *wpath = argc > 2 ? argv[2] : "weights.safetensors";
    const int threads = argc > 3 ? std::atoi(argv[3]) : 8;
    const std::string dev = argc > 4 ? argv[4] : "cpu";
    const std::string policy = argc > 5 ? argv[5] : "eager";
    TT::set_cpu_threads(threads);

    const double base_rss = cur_mb();
    std::vector<int64_t> tgt;
    auto W = load_weights(wpath, tgt);

    TT t(policy == "hybrid" ? TT::Policy::Hybrid : TT::Policy::Eager, (unsigned)threads);
    if (dev == "cuda")
        t.set_device(TT::Device::CUDA);
    TT::Optimizer opt(t, bf16);
    opt.set("wd", WD);
    opt.set("beta1", 0.9f);
    opt.set("beta2", 0.999f);
    opt.set("eps", 1e-8f);
    opt.add("W1", W.at("W1"));
    opt.add("b1", W.at("b1"));
    opt.add("W2", W.at("W2"));
    opt.add("b2", W.at("b2"));
    opt.add("W3", W.at("W3"));
    auto X = W.at("x");

    auto build = [&]()
    {
        t.clear_ops();
        auto x = t.input("x", X);
        auto h1 = x | tp::flow::linear("W1", "b1") | tp::flow::silu;
        auto h2 = h1 | tp::flow::linear("W2", "b2") | tp::flow::silu;
        return tp::flow::ce_head<TF>(h2, t.var("W3"), tgt, CHUNK);
    };

    std::vector<double> times, fwt, bwt, optt, losses;
    double first = 0, last = 0;
    for (int step = 0; step < STEPS + WARMUP; ++step)
    {
        const auto t0 = std::chrono::steady_clock::now();
        auto loss = build();
        if (policy != "eager")
            t.forward();
        const auto t1 = std::chrono::steady_clock::now();
        opt.zero_grad();
        opt.backward(loss.key(), tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
        const auto t2 = std::chrono::steady_clock::now();
        opt.step(LR);
        t.sync();
        const auto t3 = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double, std::milli>(t3 - t0).count();
        if (step >= WARMUP)
        {
            times.push_back(dt);
            fwt.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            bwt.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            optt.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
            const float lv = t.tensor(loss.key()).raw_data()[0];
            if (losses.empty())
                first = lv;
            last = lv;
            losses.push_back(lv);
        }
    }
    double sum = 0, sf = 0, sb = 0, so = 0;
    for (double x : times)
        sum += x;
    for (double x : fwt)
        sf += x;
    for (double x : bwt)
        sb += x;
    for (double x : optt)
        so += x;
    const double n = (double)times.size();

    size_t pbytes = 0, gbytes = 0, mbytes = 0;
    for (auto &[nm, p] : opt.params())
    {
        pbytes += p.master.size() * sizeof(TF);
        auto it = t.grads.find(nm);
        if (it != t.grads.end())
            gbytes += it->second.size() * sizeof(TF);
        if (p.m.size())
            mbytes += 2 * p.m.size() * sizeof(TF);
    }
    const double state_mb = (double)(pbytes + gbytes + mbytes) / (1024.0 * 1024.0);
    const double dpeak = (double)t.cuda_peak_bytes() / (1024.0 * 1024.0);

    std::printf("tape-%s %s: %.2f ms/step  loss %.4f->%.4f  peak_rss %.1f MB  base_rss %.1f MB  "
                "state %.1f MB  (threads %d)\n",
                dev.c_str(), bf16 ? "bf16" : "fp32", sum / n, first, last, peak_mb(), base_rss,
                state_mb, threads);
    std::printf("  breakdown: fwd %.2f + bwd %.2f + opt %.2f ms", sf / n, sb / n, so / n);
    if (dev == "cuda")
        std::printf("  device_peak %.1f MB (sm %d.%d)", dpeak,
                    tp::cuda_be::backend().sm_major(), tp::cuda_be::backend().sm_minor());
    std::printf("\n");

    std::printf("JSON {\"impl\":\"tape\",\"device\":\"%s\",\"dtype\":\"%s\",\"threads\":%d,"
                "\"ms\":%.4f,\"fwd\":%.4f,\"bwd\":%.4f,\"opt\":%.4f,"
                "\"peak_rss\":%.2f,\"base_rss\":%.2f,\"state\":%.2f,"
                "\"params\":%.2f,\"grads\":%.2f,\"adam\":%.2f,\"device_peak\":%.2f,"
                "\"loss_first\":%.6f,\"loss_last\":%.6f,\"losses\":[",
                dev.c_str(), bf16 ? "bf16" : "fp32", threads, sum / n, sf / n, sb / n, so / n,
                peak_mb(), base_rss, state_mb,
                (double)pbytes / 1048576.0, (double)gbytes / 1048576.0, (double)mbytes / 1048576.0,
                dpeak, first, last);
    for (size_t i = 0; i < losses.size(); ++i)
        std::printf("%s%.6f", i ? "," : "", losses[i]);
    std::printf("]}\n");
    return 0;
}
