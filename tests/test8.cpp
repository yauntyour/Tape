#include "Tape.hpp"
#include <cstdio>
#include <cmath>
namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;
static float bf(float v) { return float(TensorN::bfloat16(v)); }
int main()
{
    const int M = 2, K = 3, O = 2;
    TensorN::Tensor<TF> X({(size_t)M, (size_t)K});
    TensorN::Tensor<TF> W({(size_t)O, (size_t)K});
    for (int i = 0; i < M * K; ++i) X.raw_data()[i] = 0.31f * (float)(i + 1);
    for (int i = 0; i < O * K; ++i) W.raw_data()[i] = 0.17f * (float)(i + 1) - 0.2f;

    TT t;
    tp::Tape<TF>::Optimizer opt(t, true); // BF16 compute
    opt.add("W", W);

    auto build = [&]()
    {
        t.clear_ops();
        auto x = t.input("x", X);
        return x | tp::flow::linear("W");
    };

    auto y1 = build();
    float v1 = y1.tensor().raw_data()[0];

    // Mutate the FP32 master *without* bumping the version: the bf16 cache is
    // still valid, so forward must reuse the stale rounded weights.
    opt.master("W").raw_data()[0] += 0.25f;
    auto y2 = build();
    float v2 = y2.tensor().raw_data()[0];
    bool stale_ok = (v1 == v2);

    // Explicitly invalidate: next forward reloads the rounded weights.
    t.bump_weight_version();
    auto y3 = build();
    float v3 = y3.tensor().raw_data()[0];

    // Manual reference with the *new* master.
    float ref = 0.f;
    for (int d = 0; d < K; ++d)
        ref += bf(X.raw_data()[d]) * bf(opt.master("W").raw_data()[d]);
    ref = bf(ref);
    bool fresh_ok = std::abs(v3 - ref) < 1e-6f && v3 != v2;

    std::printf("weight cache: stale_ok=%d fresh_ok=%d v1=%.6f v2=%.6f v3=%.6f ref=%.6f -> %s\n",
                (int)stale_ok, (int)fresh_ok, v1, v2, v3, ref,
                (stale_ok && fresh_ok) ? "PASS" : "FAIL");
    return (stale_ok && fresh_ok) ? 0 : 1;
}
