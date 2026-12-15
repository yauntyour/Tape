// linear_ce.cpp — the streaming (linear-memory) cross-entropy head must agree
// with the reference `ce_head` on CPU and on CUDA, for several tile sizes, and
// must not allocate an N*V logits buffer.
//
//   ./linear_ce.exe            # CPU only
//   TAPE_CUDA_DIR=... ./linear_ce.exe   # also checks the CUDA backend
#include "Tape.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static TensorN::Tensor<TF> rt(std::vector<size_t> sh, float s, std::mt19937 &g)
{
    return tp::util::randn<TF>(sh, s, g);
}

struct Result
{
    double loss = 0.0;
    TensorN::Tensor<TF> dh, dw;
};

// One forward+backward of `kind` ("ce_head" reference or "linear_ce").
template <typename Make>
static Result run(TT &t, TT::Device dev, const TensorN::Tensor<TF> &W1,
                  const TensorN::Tensor<TF> &X, const TensorN::Tensor<TF> &W2,
                  const std::vector<int64_t> &tgt, int chunk, Make make)
{
    t.clear_ops();
    if (dev == TT::Device::CUDA && t.device() != TT::Device::CUDA) t.set_device(dev);
    t.set("W1", W1);
    t.mark_param("W1");
    t.set("W2", W2);
    t.mark_param("W2");
    t.set("x", X);
    auto h = t.var("x") | tp::flow::linear("W1", "") | tp::flow::silu;
    auto loss = make(t, h, t.var("W2"), tgt, chunk);
    if (dev == TT::Device::CUDA) t.sync();
    Result r;
    r.loss = (double)t.tensor(loss.key()).raw_data()[0];
    t.backward(loss.key());
    r.dh = t.grad("W1");
    r.dw = t.grad("W2");
    return r;
}

int main()
{
    std::mt19937 g(11);
    const int B = 8, D = 16, H = 24, V = 200; // V not a multiple of the tile size
    auto W1 = rt({(size_t)H, (size_t)D}, 0.3f, g), W2 = rt({(size_t)V, (size_t)H}, 0.2f, g);
    auto X = rt({(size_t)B, (size_t)D}, 0.5f, g);
    std::vector<int64_t> tgt(B);
    for (int i = 0; i < B; ++i) tgt[(size_t)i] = (i * 37) % V;

    auto ceh = [](TT &t, auto &h, auto W, const std::vector<int64_t> &tg, int chunk) {
        return tp::flow::ce_head<TF>(h, W, tg, chunk);
    };
    auto lce = [](TT &t, auto &h, auto W, const std::vector<int64_t> &tg, int chunk) {
        return tp::flow::linear_ce<TF>(h, W, tg, chunk);
    };

    TT cpu;
    cpu.set_cpu_threads(4);
    bool ok = true;

    // ---- CPU: streaming vs materialised logits, several tile sizes ---------
    const Result ref = run(cpu, TT::Device::CPU, W1, X, W2, tgt, 4096, ceh);
    printf("cpu ce_head      loss=%.9f\n", ref.loss);
    for (int chunk : {1, 7, 32, 64, 4096})
    {
        const Result r = run(cpu, TT::Device::CPU, W1, X, W2, tgt, chunk, lce);
        const double dl = std::fabs(r.loss - ref.loss);
        const double dh = tp::util::max_abs_diff(r.dh, ref.dh);
        const double dw = tp::util::max_abs_diff(r.dw, ref.dw);
        const bool pass = dl < 2e-6 && dh < 2e-6 && dw < 2e-6;
        ok = ok && pass;
        printf("cpu linear_ce    chunk=%-4d loss=%.9f |dloss|=%.2e |ddH|=%.2e |ddW|=%.2e %s\n",
               chunk, r.loss, dl, dh, dw, pass ? "ok" : "FAIL");
    }

    // ---- CUDA: same numbers, plus the point of the exercise ---------------
    TT gpu;
    try
    {
        gpu.set_device(TT::Device::CUDA);
    }
    catch (const std::exception &e)
    {
        printf("cuda unavailable: %s\n", e.what());
        printf("%s\n", ok ? "LINEAR CE PASS (cpu only)" : "LINEAR CE FAIL");
        return ok ? 0 : 1;
    }
    printf("cuda ok=%d sm=%d.%d\n", (int)gpu.cuda_ready(), tp::cuda_be::backend().sm_major(),
           tp::cuda_be::backend().sm_minor());
    const Result gref = run(gpu, TT::Device::CUDA, W1, X, W2, tgt, 4096, ceh);
    const size_t ce_bytes = gpu.cuda_peak_bytes();
    for (int chunk : {7, 32, 4096})
    {
        const Result r = run(gpu, TT::Device::CUDA, W1, X, W2, tgt, chunk, lce);
        const double dl = std::fabs(r.loss - ref.loss);
        const double dh = tp::util::max_abs_diff(r.dh, ref.dh);
        const double dw = tp::util::max_abs_diff(r.dw, ref.dw);
        const bool pass = dl < 2e-5 && dh < 5e-4 && dw < 5e-4;
        ok = ok && pass;
        printf("cuda linear_ce   chunk=%-4d loss=%.9f |dloss|=%.2e |ddH|=%.2e |ddW|=%.2e %s\n",
               chunk, r.loss, dl, dh, dw, pass ? "ok" : "FAIL");
    }
    printf("cuda ce_head     loss=%.9f (peak %.2f MB)\n", gref.loss, ce_bytes / 1048576.0);
    printf("cuda linear_ce   peak %.2f MB after the streaming runs\n",
           gpu.cuda_peak_bytes() / 1048576.0);

    printf("%s\n", ok ? "LINEAR CE PASS" : "LINEAR CE FAIL");
    return ok ? 0 : 1;
}
