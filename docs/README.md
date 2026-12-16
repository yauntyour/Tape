# Tape 文档索引

| 文档 | 内容 |
|---|---|
| [设计指南](design_guide.md) | 张量/算子模型、张量流 DSL、Eager/Async/Hybrid 调度、精度策略、优化器、梯度生命周期、分块 CE、MoE、线性注意力、混合图、CPU/CUDA 后端、性能分析 |
| [CUDA 后端](cuda_backend.md) | nvcc 静态编译与链接、初始化与内核派发、PDL、设备镜像、单流有序、行/列主序映射、cuBLASLt/TF32、BF16 语义、支持范围与回退、CUDA Graph、内存与诊断；附录保留「运行时加载 + NVRTC」的历史设计 |
| [数据并行](data_parallel.md) | 多 rank 一步协议（初始化→广播→本地 loss→收集归约→反向→梯度求和→更新）、`LossMode`（CE/MSE/aux/sum 因子落点）、`Comm` 传输层、batch 耦合 loss 边界、单机多线程验证方法 |
| [文本与多模态](text_multimodal.md) | BPE 分词器（id 化快速路径）、Jinja 引擎与聊天模板、图像预处理与 mRoPE、视觉编码器子图、算子后端对照（CPU / OpenBLAS / CUDA）、非算子开销优化与验证方法 |
| [自描述模型包](model_package.md) | capture/save/load、包格式、参数自动分配、训练状态边界、支持层与扩展方式 |
| [工具集与权重 I/O](utilities.md) | Tape::util、Optimizer::num_params、Tape::io safetensors（复用 TensorN/core/HF，内置 json.hpp） |
| [基准报告](benchmark_report.md) | 环境、方法、延迟/拆解/内存/吞吐/数值对齐、PyTorch 对比、注意事项与复现命令 |

## 图

- [架构图](../example/architecture.png)
- [基准图](../example/benchmark.png)（[SVG](../example/benchmark.svg)）

## 示例

- [示例目录](../example/README.md)：精简 GPT（自动 CUDA/CPU）、PyTorch 权重校验、
  自描述模型包、MoE、线性注意力、优化器扩展。

## 构建与验证矩阵

三套构建跑同一组自检程序（`exit code 0 == 通过`，CMake 注册进 CTest）：

| 环境 | 工具链 | 结果 |
|---|---|---|
| Windows + MSVC 19.52 + Ninja + nvcc(sm_120) + vcpkg OpenBLAS | `-DTAPE_ENABLE_CUDA=ON` 完整构建（17 个测试，含真实 GPU 对齐） | `ctest` **17/17** |
| Windows + MinGW g++ 16.2 + MSYS2 OpenBLAS | `tests/run_tests.sh`（CPU-only，15 个测试） | **15/15** |
| WSL2 Arch Linux + GCC 16.2.1 + CMake 4.5.1 | CPU-only、**无 OpenBLAS**（走便携分块 SIMD GEMM） | `ctest` **15/15** |

要点：

- BLAS 探测有两半（链接库 + `cblas.h`），缺一半就静默退回便携内核；`-DTAPE_REQUIRE_BLAS=ON`
  把它变成配置期报错。MSVC 下会忽略 MinGW/MSYS2 前缀的候选（PATH 上有
  `msys2/ucrt64/bin` 时 CMake 默认会命中 `libopenblas.a`，MSVC 链接不了）。
- Windows 上 nvcc 只支持 MSVC 作为宿主，所以带 GPU 的构建走 MSVC；CPU-only 仍可用
  MinGW/g++。没有 CUDA 工具链时 `ops/cuda_stub.hpp` 接管。
- Linux/WSL 与 Windows 的整型宽度不同（LP64 vs LLP64）：CUDA 启动器的索引参数统一
  `int64_t *`，避免把 `long long *` 写死。

## 复现入口

```bash
# CPU-only（任何平台）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j && ctest --test-dir build --output-on-failure

# 完整构建（MSVC + nvcc + vcpkg OpenBLAS，Windows）
cmake -S . -B build_gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DTAPE_ENABLE_CUDA=ON \
      -DTAPE_REQUIRE_BLAS=ON \
      -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
cmake --build build_gpu -j && ctest --test-dir build_gpu --output-on-failure

tests/run_tests.sh                  # 同一组用例的 g++/MinGW 脚本版（CPU-only）
python tools/bench_torch.py --save --weights weights.safetensors
python tools/plot_benchmark.py      # 使用 tools/bench_results.json
g++ -O3 -march=native -std=c++20 -fopenmp -I. tools/bench_text.cpp -lopenblas
```

