# Tape 文档索引

| 文档 | 内容 |
|---|---|
| [设计指南](design_guide.md) | 张量/算子模型、张量流 DSL、Eager/Async/Hybrid 调度、精度、优化器、梯度生命周期、分块 CE、MoE、线性注意力、CPU/CUDA 后端、性能分析 |
| [工具集与权重 I/O](utilities.md) | Tape::util、Optimizer::num_params、Tape::io safetensors（复用 TensorN/core/HF，内置 json.hpp） |
| [自描述模型包](model_package.md) | capture/save/load、包格式、参数自动分配、训练状态边界、支持层与扩展方式 |
| [CUDA 后端](cuda_backend.md) | 设备镜像、单流有序与竞态修复、BF16 语义、算子映射、CUDA Graph/PDL、Hybrid、排错（注：内核现由 nvcc 静态编译并链接 cudart/cuBLASLt，见文首说明） |
| [数据并行](data_parallel.md) | 多 rank 一步协议（初始化→广播→本地 loss→收集归约→反向→梯度求和→更新）、`LossMode`（CE/MSE/aux/sum 因子落点）、`Comm` 传输层、batch 耦合 loss 边界、单机多线程验证方法 |
| [文本与多模态](text_multimodal.md) | BPE 分词器（id 化快速路径）、Jinja 引擎与聊天模板、图像预处理与 mRoPE、视觉编码器子图、三端算子支持、非算子开销优化与验证方法 |
| [基准报告](benchmark_report.md) | 环境、方法、延迟/拆解/内存/吞吐/数值对齐、PyTorch 对比、注意事项与复现命令 |

## 图

- [架构图](../example/architecture.png)
- [基准图](../example/benchmark.png)（[SVG](../example/benchmark.svg)）

## 示例

- [示例目录](../example/README.md)：精简 GPT（自动 CUDA/CPU）、PyTorch 权重校验、
  自描述模型包、MoE、线性注意力、优化器扩展。

## 复现入口

```bash
# CMake + CTest（可加 -DTAPE_ENABLE_CUDA=ON 走 nvcc 真实内核）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      [-DTAPE_ENABLE_CUDA=ON -DCMAKE_PREFIX_PATH=<vcpkg 前缀>]
cmake --build build -j && ctest --test-dir build --output-on-failure

tests/run_tests.sh                  # 同一组用例的 g++/MinGW 脚本版（CPU-only）
python tools/bench_torch.py --save --weights weights.safetensors
python tools/plot_benchmark.py      # 使用 tools/bench_results.json
g++ -O3 -march=native -std=c++26 -fopenmp -I. tools/bench_text.cpp -lopenblas
```
