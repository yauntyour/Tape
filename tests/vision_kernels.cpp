// ============================================================================
// tests/vision_kernels.cpp — numeric parity of the multimodal CUDA kernels
// against the CPU operators, verified on the host.
//
// The kernels in ops/cuda_vision.cu are compiled here as plain C++ against
// tests/emu/cuda_runtime.h (a tiny host emulation of the CUDA subset they use:
// thread index space, a real block barrier for __syncthreads, block-shared
// storage and atomicAdd).  That makes the *arithmetic* of the kernels — the
// exact-GELU derivative, LayerNorm statistics, the attention softmax and its
// backward, the patch gather/scatter permutation, the bilinear pos_embed taps,
// the 2D vision RoPE — verifiable on any machine, with or without a GPU.
//
// What this does NOT cover: compilation by nvcc, real occupancy/performance,
// and the device-mirror bookkeeping in ops/cuda.hpp (see tests/cuda_parity.cpp
// for the end-to-end CPU-vs-device comparison on a CUDA build).
// ============================================================================
#define TAPE_NO_CUDA 1
#include "Tape.hpp"
#include "emu/cuda_runtime.h"

// Emulator state (declared extern by tests/emu/cuda_runtime.h).
thread_local emu_dim3 emu_thread_idx_;
thread_local emu_dim3 emu_block_idx_;
thread_local emu_dim3 emu_block_dim_;
thread_local emu_barrier *emu_barrier_ = nullptr;
extern "C" { int tape_pdl_enabled = 0; } // referenced by ops/cuda_pdl.cuh

// The kernels + their C launch shims, compiled as host C++.
#include "../ops/cuda_vision.cu"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(777);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.5f)
{
    return tp::util::randn<TF>(sh, s, rng);
}

static std::vector<float> to_vec(const TensorN::Tensor<TF> &t)
{
    return std::vector<float>(t.raw_data(), t.raw_data() + t.size());
}

static double rel_diff(const std::vector<float> &a, const float *b, size_t n)
{
    // Scale-normalised max absolute difference: a per-element relative error
    // blows up on near-zero outputs that differ by a single ULP, which says
    // nothing about the kernel.
    double worst = 0, mag = 0;
    for (size_t i = 0; i < n; ++i)
    {
        worst = std::max(worst, std::fabs((double)a[i] - (double)b[i]));
        mag = std::max(mag, std::fabs((double)a[i]));
    }
    return worst / std::max(1.0, mag);
}

static bool report(const char *name, double err, double tol = 2e-6)
{
    std::cout << name << " maxrel=" << err << (err < tol ? "  PASS" : "  FAIL") << "\n";
    return err < tol;
}

// ---------------------------------------------------------------------------
static bool test_gelu_exact()
{
    const long long n = 37;
    auto x = randt({(size_t)n}, 1.0f);
    auto g = randt({(size_t)n}, 1.0f);
    const float *px = x.raw_data();

    std::vector<float> y((size_t)n), dx((size_t)n, 0.f);
    tape_launch_gelu_exact_fw(px, y.data(), n, nullptr);
    tape_launch_gelu_exact_bw(px, g.raw_data(), dx.data(), n, nullptr);

    const float s = 0.70710678118654752f;
    std::vector<float> ry((size_t)n), rdx((size_t)n);
    for (long long i = 0; i < n; ++i)
    {
        const float v = px[i];
        ry[(size_t)i] = 0.5f * v * (1.f + std::erf(v * s));
        const float e = std::exp(-0.5f * v * v) * 0.3989422804014327f;
        rdx[(size_t)i] = g.raw_data()[i] * (0.5f * (1.f + std::erf(v * s)) + v * e);
    }
    bool ok = true;
    ok &= report("kernel gelu_exact fw", rel_diff(ry, y.data(), (size_t)n), 1e-6);
    ok &= report("kernel gelu_exact bw", rel_diff(rdx, dx.data(), (size_t)n), 1e-6);
    return ok;
}

// ---------------------------------------------------------------------------
static bool test_layernorm()
{
    const int rows = 3, D = 5;
    const float eps = 1e-5f;
    auto X = randt({(size_t)rows, (size_t)D});
    auto G = randt({(size_t)D}, 0.4f);
    auto B = randt({(size_t)D}, 0.3f);

    TT t;
    t.set("x", X);
    t.set("g", G);
    t.set("b", B);
    t.add(tp::make_layernorm<TF>("ln", "x", "g", "b", "y", eps));
    t.add(tp::make_sum_all<TF>("s", "y", "loss"));
    t.forward();
    t.backward("loss");
    auto yref = to_vec(t.tensor("y"));
    auto dxref = to_vec(t.grad("x"));
    auto dgref = to_vec(t.grad("g"));
    auto dbref = to_vec(t.grad("b"));

    const long long n = rows * D;
    std::vector<float> y((size_t)n), dx((size_t)n, 0.f), dg((size_t)D, 0.f), db((size_t)D, 0.f);
    tape_launch_layernorm_fw(X.raw_data(), G.raw_data(), B.raw_data(), y.data(), rows, D, eps,
                             nullptr);
    tape_launch_layernorm_bw(X.raw_data(), G.raw_data(), t.grad("y").raw_data(), dx.data(),
                             dg.data(), db.data(), rows, D, eps, nullptr);

    bool ok = true;
    ok &= report("kernel layernorm fw", rel_diff(yref, y.data(), (size_t)n));
    ok &= report("kernel layernorm dx", rel_diff(dxref, dx.data(), (size_t)n));
    ok &= report("kernel layernorm dg", rel_diff(dgref, dg.data(), (size_t)D));
    ok &= report("kernel layernorm db", rel_diff(dbref, db.data(), (size_t)D));
    return ok;
}

// ---------------------------------------------------------------------------
static bool test_mha(int causal)
{
    const int B = 1, S = 5, H = 2, Dh = 4, D = H * Dh;
    auto Q = randt({(size_t)(B * S), (size_t)D}, 0.6f);
    auto K = randt({(size_t)(B * S), (size_t)D}, 0.6f);
    auto V = randt({(size_t)(B * S), (size_t)D}, 0.6f);
    auto dO = randt({(size_t)(B * S), (size_t)D}, 1.0f);

    TT t;
    t.set("Q", Q);
    t.set("K", K);
    t.set("V", V);
    t.add(tp::make_dense_mha<TF>("mha", "Q", "K", "V", "o", B, S, H, Dh, causal != 0));
    t.add(tp::make_mul<TF>("w", "o", "dO", "ow"));
    t.set("dO", dO);
    t.add(tp::make_sum_all<TF>("s", "ow", "loss"));
    t.forward();
    t.backward("loss");
    auto oref = to_vec(t.tensor("o"));
    auto dQref = to_vec(t.grad("Q"));
    auto dKref = to_vec(t.grad("K"));
    auto dVref = to_vec(t.grad("V"));

    const float scale = 1.f / std::sqrt((float)Dh);
    const int nhs = B * H * S;
    std::vector<float> o((size_t)(B * S * D), 0.f), lse((size_t)nhs, 0.f), dsum((size_t)nhs, 0.f);
    std::vector<float> dQ((size_t)(B * S * D), 0.f), dK((size_t)(B * S * D), 0.f),
        dV((size_t)(B * S * D), 0.f);

    tape_launch_mha_fw(Q.raw_data(), K.raw_data(), V.raw_data(), o.data(), lse.data(), B, S, H, Dh,
                       causal, scale, nullptr);
    tape_launch_mha_bwd_dq(Q.raw_data(), K.raw_data(), V.raw_data(), dO.raw_data(), lse.data(),
                           dQ.data(), dsum.data(), B, S, H, Dh, causal, scale, nullptr);
    tape_launch_mha_bwd_dkv(Q.raw_data(), K.raw_data(), V.raw_data(), dO.raw_data(), lse.data(),
                            dsum.data(), dK.data(), dV.data(), B, S, H, Dh, causal, scale,
                            nullptr);

    const char *tag = causal ? "mha(causal)" : "mha(bidir)";
    bool ok = true;
    ok &= report((std::string("kernel ") + tag + " fw").c_str(), rel_diff(oref, o.data(), o.size()),
                 1e-5);
    ok &= report((std::string("kernel ") + tag + " dQ").c_str(), rel_diff(dQref, dQ.data(), dQ.size()),
                 2e-5);
    ok &= report((std::string("kernel ") + tag + " dK").c_str(), rel_diff(dKref, dK.data(), dK.size()),
                 2e-5);
    ok &= report((std::string("kernel ") + tag + " dV").c_str(), rel_diff(dVref, dV.data(), dV.size()),
                 2e-5);
    return ok;
}

// ---------------------------------------------------------------------------
static bool test_patch_embed()
{
    const int C = 3, Tt = 1, ph = 2, pw = 2, O = 5;
    const int grid_h = 4, grid_w = 8, merge = 2;
    const int H = grid_h * ph, W = grid_w * pw, P = grid_h * grid_w;
    const int win = C * Tt * ph * pw;
    std::vector<int64_t> order((size_t)P), inv((size_t)P, 0);
    for (int r = 0; r < P; ++r)
    {
        const int row = r / grid_w, col = r % grid_w;
        order[(size_t)r] = ((row / merge) * (grid_w / merge) + col / merge) * (merge * merge) +
                           (row % merge) * merge + (col % merge);
    }
    for (int r = 0; r < P; ++r) inv[(size_t)order[(size_t)r]] = r;

    auto img = randt({(size_t)C, (size_t)Tt, (size_t)H, (size_t)W});
    auto Wt = randt({(size_t)O, (size_t)win}, 0.3f);
    auto bias = randt({(size_t)O}, 0.1f);

    TT t;
    t.set("img", img);
    t.set("W", Wt);
    t.set("b", bias);
    t.add(tp::make_vision_patch_embed<TF>("pe", "img", "W", "b", "y", C, Tt, H, W, ph, pw, O,
                                          order));
    t.set("wm", randt({(size_t)P, (size_t)O}, 1.0f));
    t.add(tp::make_mul<TF>("w", "y", "wm", "yw"));
    t.add(tp::make_sum_all<TF>("s", "yw", "loss"));
    t.forward();
    t.backward("loss");
    auto yref = to_vec(t.tensor("y"));
    auto digref = to_vec(t.grad("img"));

    // Kernel side: gather -> GEMM (reference here) -> bias, and the scatter.
    std::vector<float> patchbuf((size_t)P * (size_t)win, 0.f);
    tape_launch_vision_patch_gather(img.raw_data(), order.data(), patchbuf.data(), P, C, Tt, H, W,
                                    ph, pw, nullptr);
    // y = patchbuf @ W^T + b (host reference for the GEMM part)
    std::vector<float> y((size_t)P * (size_t)O, 0.f);
    for (int r = 0; r < P; ++r)
        for (int o = 0; o < O; ++o)
        {
            float acc = bias.raw_data()[o];
            for (int i = 0; i < win; ++i)
                acc += patchbuf[(size_t)r * win + i] * Wt.raw_data()[(size_t)o * win + i];
            y[(size_t)r * O + o] = acc;
        }

    // dPatch = dy @ W (dy is the incoming gradient of y)
    auto dy = to_vec(t.grad("y"));
    std::vector<float> dpatch((size_t)P * (size_t)win, 0.f);
    for (int r = 0; r < P; ++r)
        for (int i = 0; i < win; ++i)
        {
            float acc = 0.f;
            for (int o = 0; o < O; ++o)
                acc += dy[(size_t)r * O + o] * Wt.raw_data()[(size_t)o * win + i];
            dpatch[(size_t)r * win + i] = acc;
        }
    std::vector<float> dimg((size_t)C * Tt * H * W, 0.f);
    tape_launch_vision_patch_scatter(dpatch.data(), inv.data(), dimg.data(), P, C, Tt, H, W, ph,
                                     pw, nullptr);

    bool ok = true;
    ok &= report("kernel patch_embed fw", rel_diff(yref, y.data(), y.size()));
    ok &= report("kernel patch_embed dimg", rel_diff(digref, dimg.data(), dimg.size()));
    return ok;
}

// ---------------------------------------------------------------------------
static bool test_pos_embed()
{
    const int P = 6, D = 5, npos = 9;
    std::vector<int64_t> idx;
    std::vector<float> wgt;
    for (int p = 0; p < P; ++p)
        for (int k = 0; k < 4; ++k)
        {
            idx.push_back((p * 5 + k * 2) % npos);
            wgt.push_back(0.25f * (float)(k + 1));
        }
    auto table = randt({(size_t)npos, (size_t)D});

    TT t;
    t.set("table", table);
    t.add(tp::make_vision_pos_embed<TF>("pe", "table", "y", idx, wgt));
    t.set("wm", randt({(size_t)P, (size_t)D}, 1.0f));
    t.add(tp::make_mul<TF>("w", "y", "wm", "yw"));
    t.add(tp::make_sum_all<TF>("s", "yw", "loss"));
    t.forward();
    t.backward("loss");
    auto yref = to_vec(t.tensor("y"));
    auto dtref = to_vec(t.grad("table"));

    std::vector<float> y((size_t)P * (size_t)D, 0.f);
    std::vector<float> dtable((size_t)npos * (size_t)D, 0.f);
    tape_launch_vision_pos_embed_fw(table.raw_data(), y.data(), idx.data(), wgt.data(), P, D, npos,
                                    nullptr);
    tape_launch_vision_pos_embed_bw(t.grad("y").raw_data(), dtable.data(), idx.data(), wgt.data(),
                                    P, D, npos, nullptr);

    bool ok = true;
    ok &= report("kernel pos_embed fw", rel_diff(yref, y.data(), y.size()));
    ok &= report("kernel pos_embed dtable", rel_diff(dtref, dtable.data(), dtable.size()));
    return ok;
}

// ---------------------------------------------------------------------------
static bool test_vision_rope()
{
    const int P = 4, Hh = 2, Dh = 8;
    std::vector<int64_t> pos;
    for (int p = 0; p < P; ++p)
    {
        pos.push_back(p / 2);
        pos.push_back(p % 2);
    }
    const int nf = Dh / 4;
    std::vector<float> inv_freq((size_t)nf);
    for (int k = 0; k < nf; ++k) inv_freq[(size_t)k] = 1.0f / std::pow(10000.f, (float)k / nf);

    auto X = randt({(size_t)P, (size_t)(Hh * Dh)});

    TT t;
    t.set("x", X);
    t.add(tp::make_vision_rope<TF>("vr", "x", "y", P, Hh, Dh, pos));
    t.set("wm", randt({(size_t)P, (size_t)(Hh * Dh)}, 1.0f));
    t.add(tp::make_mul<TF>("w", "y", "wm", "yw"));
    t.add(tp::make_sum_all<TF>("s", "yw", "loss"));
    t.forward();
    t.backward("loss");
    auto yref = to_vec(t.tensor("y"));
    auto dxref = to_vec(t.grad("x"));

    std::vector<float> y((size_t)P * Hh * Dh, 0.f), dx((size_t)P * Hh * Dh, 0.f);
    tape_launch_vision_rope_fw(X.raw_data(), y.data(), pos.data(), inv_freq.data(), P, Hh, Dh,
                               nullptr);
    tape_launch_vision_rope_bw(t.grad("y").raw_data(), dx.data(), pos.data(), inv_freq.data(), P,
                               Hh, Dh, nullptr);

    bool ok = true;
    ok &= report("kernel vision_rope fw", rel_diff(yref, y.data(), y.size()), 1e-5);
    ok &= report("kernel vision_rope dx", rel_diff(dxref, dx.data(), dx.size()), 2e-5);
    return ok;
}

// ---------------------------------------------------------------------------
static bool test_copy()
{
    const long long n = 23;
    auto X = randt({(size_t)n});
    std::vector<float> y((size_t)n, 0.f);
    tape_launch_copy_f32(X.raw_data(), y.data(), n, nullptr);
    bool ok = true;
    ok &= report("kernel copy_f32", rel_diff(to_vec(X), y.data(), (size_t)n), 1e-9);
    return ok;
}

int main()
{
    bool ok = true;
    std::cout << "== host-emulated CUDA kernel parity ==\n";
    ok &= test_copy();
    ok &= test_gelu_exact();
    ok &= test_layernorm();
    ok &= test_mha(/*causal*/ 0);
    ok &= test_mha(/*causal*/ 1);
    ok &= test_patch_embed();
    ok &= test_pos_embed();
    ok &= test_vision_rope();
    std::cout << (ok ? "ALL PASS" : "FAILURES") << "\n";
    return ok ? 0 : 1;
}
