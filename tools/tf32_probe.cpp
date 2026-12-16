// ============================================================================
// tools/tf32_probe.cpp — 量化 TAPE_TF32=1 的代价，并把误差归因到具体来源。
//
// 一次 fp32 GEMM  y = x·Wᵀ（M=8, K=24, N=32，和 tests/cuda_parity.cpp 同量级）
// 上比较三者：
//   * GPU 结果（Tape 的 linear 算子，cuBLAS）；
//   * CPU 上精确 fp32 点积（double 累加）；
//   * CPU 上「先把两个操作数舍入到 10 位尾数（round-to-nearest-even），再做
//     精确点积」的软件模拟 —— 也就是 TF32 张量核的输入格式。
//
// 若 GPU(TF32) 与软件模拟结果一致（1e-7 量级），说明误差全部来自**操作数尾数
// 截断**（10 位尾数 => 单个操作数相对误差 ≤ 2^-11 = 4.883e-4），而不是累加精度：
// TF32 张量核的累加仍是 FP32。
//
//   ./tf32_probe                      # 默认（TF32 关闭）
//   TAPE_TF32=1 ./tf32_probe          # TF32 打开
// （后端的 TF32 开关在初始化时读环境变量，所以两种模式要分两个进程跑。）
// ============================================================================
#include "Tape.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

// round-to-nearest-even 到 10 位尾数（TF32 的输入精度）
static float tf32_rne(float x)
{
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if (((u >> 23) & 0xffu) == 0xffu) return x; // inf / nan 原样
    const uint32_t lsb = (u >> 13) & 1u;
    uint32_t v = (u + 0x0fffu + lsb) & ~0x1fffu;
    float r;
    std::memcpy(&r, &v, 4);
    return r;
}

static double rel(const std::vector<double> &a, const std::vector<double> &b)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        num = std::max(num, std::fabs(a[i] - b[i]));
        den = std::max(den, std::fabs(a[i]));
    }
    return num / std::max(1e-12, den);
}

int main()
{
    const int M = 8, K = 24, N = 32;
    std::mt19937 g(7);
    auto X = tp::util::randn<TF>({(size_t)M, (size_t)K}, 0.5f, g);
    auto W = tp::util::randn<TF>({(size_t)N, (size_t)K}, 0.3f, g);

    // CPU: 精确点积（double 累加）与「TF32 操作数」点积
    std::vector<double> y_fp32((size_t)M * N, 0.0), y_tf32((size_t)M * N, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
        {
            double s1 = 0.0, s2 = 0.0;
            for (int k = 0; k < K; ++k)
            {
                const float a = X.raw_data()[m * K + k], b = W.raw_data()[n * K + k];
                s1 += (double)a * b;
                s2 += (double)tf32_rne(a) * tf32_rne(b);
            }
            y_fp32[m * N + n] = s1;
            y_tf32[m * N + n] = s2;
        }

    TT t;
    t.set_device(TT::Device::CUDA);
    t.set("x", X);
    t.set("W", W);
    t.add(tp::make_linear<TF>("lin", "x", "W", "", "y"));
    t.forward();
    t.sync();
    const auto &yg = t.tensor("y");
    std::vector<double> y_gpu((size_t)M * N);
    for (size_t i = 0; i < y_gpu.size(); ++i) y_gpu[i] = (double)yg.raw_data()[i];

    printf("GPU vs CPU fp32        : maxrel = %.3e\n", rel(y_gpu, y_fp32));
    printf("GPU vs CPU tf32-round  : maxrel = %.3e\n", rel(y_gpu, y_tf32));
    printf("tf32-round vs CPU fp32 : maxrel = %.3e\n", rel(y_tf32, y_fp32));
    printf("(operand rounding: <= 2^-11 = %.3e relative each)\n", std::ldexp(1.0, -11));
    return 0;
}
