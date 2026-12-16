// ============================================================================
// tests/cuda_vision_parity.cpp — CPU vs CUDA parity for the text/multimodal
// operators whose kernels live in ops/cuda_vision.cu.
//
// tests/vision_kernels.cpp checks the *arithmetic* of those kernels by
// compiling ops/cuda_vision.cu as host C++ against tests/emu (no nvcc, no GPU).
// This program checks the layer above: ops/cuda.hpp's dispatch, device-mirror
// bookkeeping and slot management, on a real GPU with nvcc-compiled kernels —
// each graph is built twice (CPU tape / CUDA tape, same inputs) and the outputs
// and input gradients are compared.
//
//   ./cuda_vision_parity            # skips (exit 0) when no CUDA backend
// ============================================================================
#include "Tape.hpp"
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(4242);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.5f)
{
    return tp::util::randn<TF>(sh, s, rng);
}

static double maxabs(const TensorN::Tensor<TF> &t)
{
    double m = 0.0;
    for (size_t i = 0; i < t.size(); ++i) m = std::max(m, (double)std::fabs(t.raw_data()[i]));
    return m;
}

// Run `build` on a CPU tape and on a CUDA tape, forward + backward on both, and
// compare every named output (`outs`) and input gradient (`grads`).
template <typename Build>
static bool parity(const char *name, Build build, std::initializer_list<const char *> outs,
                   std::initializer_list<const char *> grads)
{
    TT cpu;
    build(cpu);
    cpu.forward();
    cpu.backward("loss");

    TT gpu;
    gpu.set_device(TT::Device::CUDA);
    build(gpu);
    gpu.forward();
    gpu.sync();
    gpu.backward("loss");
    gpu.sync();

    double worst = 0.0;
    const char *worst_name = "";
    bool worst_is_grad = false;
    auto cmp = [&](const TensorN::Tensor<TF> &a, const TensorN::Tensor<TF> &b,
                   const char *what, bool is_grad) {
        if (a.size() != b.size())
        {
            worst = 1e9;
            worst_name = what;
            worst_is_grad = is_grad;
            return;
        }
        const double scale = std::max(1e-6, std::max(maxabs(a), maxabs(b)));
        const double rel = tp::util::max_abs_diff(a, b) / scale;
        if (rel > worst)
        {
            worst = rel;
            worst_name = what;
            worst_is_grad = is_grad;
        }
    };

    for (const char *o : outs) cmp(cpu.tensor(o), gpu.tensor(o), o, false);
    for (const char *g : grads) cmp(cpu.grad(g), gpu.grad(g), g, true);

    const double tol = 5e-6;
    const bool ok = worst <= tol;
    printf("%-34s maxrel=%.3g (%s %s)  %s\n", name, worst, worst_is_grad ? "grad" : "out",
           worst_name, ok ? "PASS" : "FAIL");
    return ok;
}

int main()
{
    // Probe the backend first so a CPU-only build reports one skip instead of
    // an exception per case.
    {
        TT probe;
        try
        {
            probe.set_device(TT::Device::CUDA);
        }
        catch (const std::exception &e)
        {
            printf("cuda unavailable: %s\n", e.what());
            printf("CUDA VISION PARITY SKIPPED (cpu only)\n");
            return 0;
        }
        printf("cuda ok=%d sm=%d.%d\n", (int)probe.cuda_ready(),
               tp::cuda_be::backend().sm_major(), tp::cuda_be::backend().sm_minor());
    }

    bool ok = true;

    // ---- exact (erf) GELU --------------------------------------------------
    {
        auto x = randt({4, 7}, 1.5f);
        ok &= parity(
            "gelu_exact",
            [&](TT &t) {
                t.set("x", x);
                t.add(tp::make_gelu<TF>("g", "x", "y"));
                t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
            },
            {"y"}, {"x"});
    }

    // ---- LayerNorm (gamma/beta) -------------------------------------------
    {
        auto x = randt({5, 8}, 1.0f), g = randt({8}, 0.3f), b = randt({8}, 0.2f);
        ok &= parity(
            "layernorm",
            [&](TT &t) {
                t.set("x", x);
                t.set("g", g);
                t.set("b", b);
                t.add(tp::make_layernorm<TF>("ln", "x", "g", "b", "y", 1e-5f));
                t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
            },
            {"y"}, {"x", "g", "b"});
    }

    // ---- dense multi-head attention --------------------------------------
    for (int causal = 0; causal < 2; ++causal)
    {
        // B=2, S=5, H=3, Dh=8 (per-thread accumulators hold Dh up to 1024)
        auto Q = randt({(size_t)(2 * 5), (size_t)(3 * 8)});
        auto K = randt({(size_t)(2 * 5), (size_t)(3 * 8)});
        auto V = randt({(size_t)(2 * 5), (size_t)(3 * 8)});
        ok &= parity(
            causal ? "dense_mha(causal)" : "dense_mha(bidir)",
            [&](TT &t) {
                t.set("Q", Q);
                t.set("K", K);
                t.set("V", V);
                t.add(tp::make_dense_mha<TF>("mha", "Q", "K", "V", "o", /*B*/ 2, /*S*/ 5, /*H*/ 3,
                                             /*Dh*/ 8, causal != 0));
                t.add(tp::make_sum_all<TF>("sum", "o", "loss"));
            },
            {"o"}, {"Q", "K", "V"});
    }

    // ---- reshape (plain f32 copy) ----------------------------------------
    {
        auto x = randt({2, 6});
        ok &= parity(
            "reshape",
            [&](TT &t) {
                t.set("x", x);
                t.add(tp::make_reshape<TF>("rs", "x", "y", {3, 4}));
                t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
            },
            {"y"}, {"x"});
    }

    // ---- patch embedding (non-involutory spatial-merge order) ------------
    {
        const int C = 3, Tt = 1, ph = 2, pw = 2, O = 5;
        const int grid_h = 4, grid_w = 8, merge = 2;
        const int H = grid_h * ph, W = grid_w * pw, P = grid_h * grid_w;
        std::vector<int64_t> order((size_t)P);
        for (int r = 0; r < P; ++r)
        {
            const int row = r / grid_w, col = r % grid_w;
            order[(size_t)r] = ((row / merge) * (grid_w / merge) + col / merge) * (merge * merge) +
                               (row % merge) * merge + (col % merge);
        }
        auto img = randt({(size_t)C, (size_t)Tt, (size_t)H, (size_t)W});
        auto Wp = randt({(size_t)O, (size_t)C * Tt * ph * pw}, 0.2f);
        auto bp = randt({(size_t)O}, 0.1f);
        auto wm = randt({(size_t)P, (size_t)O}, 1.0f); // row-dependent loss weights
        ok &= parity(
            "vision_patch_embed",
            [&](TT &t) {
                t.set("img", img);
                t.set("W", Wp);
                t.set("b", bp);
                t.add(tp::make_vision_patch_embed<TF>("pe", "img", "W", "b", "y", C, Tt, H, W, ph,
                                                      pw, O, order));
                t.set("wm", wm);
                t.add(tp::make_mul<TF>("w", "y", "wm", "yw"));
                t.add(tp::make_sum_all<TF>("sum", "yw", "loss"));
            },
            {"y", "yw"}, {"img", "W", "b"});
    }

    // ---- bilinear position embedding -------------------------------------
    {
        const int P = 4, D = 6, npos = 9;
        std::vector<int64_t> idx;
        std::vector<float> wgt;
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < 4; ++k)
            {
                idx.push_back((p * 5 + k * 2) % npos);
                wgt.push_back(0.25f * (float)(k + 1));
            }
        auto table = randt({(size_t)npos, (size_t)D});
        ok &= parity(
            "vision_pos_embed",
            [&](TT &t) {
                t.set("table", table);
                t.add(tp::make_vision_pos_embed<TF>("pe", "table", "y", idx, wgt));
                t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
            },
            {"y"}, {"table"});
    }

    // ---- 2D vision RoPE ---------------------------------------------------
    {
        const int P = 4, Hh = 2, Dh = 8;
        std::vector<int64_t> pos;
        for (int p = 0; p < P; ++p)
        {
            pos.push_back(p / 2);
            pos.push_back(p % 2);
        }
        auto x = randt({(size_t)P, (size_t)(Hh * Dh)});
        ok &= parity(
            "vision_rope",
            [&](TT &t) {
                t.set("x", x);
                t.add(tp::make_vision_rope<TF>("vr", "x", "y", P, Hh, Dh, pos));
                t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
            },
            {"y"}, {"x"});
    }

    printf("%s\n", ok ? "CUDA VISION PARITY PASS" : "CUDA VISION PARITY FAIL");
    return ok ? 0 : 1;
}
