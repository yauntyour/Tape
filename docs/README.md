# Tape 文档索引

| 文档 | 内容 |
|---|---|
| [设计指南](design_guide.md) | 张量/算子模型、张量流 DSL、Eager/Async/Hybrid 调度、精度、优化器、梯度生命周期、分块 CE、MoE、线性注意力、CPU/CUDA 后端、性能分析 |
| [工具集与权重 I/O](utilities.md) | Tape::util、Optimizer::num_params、Tape::io safetensors（复用 TensorN/core/HF，内置 json.hpp） |
| [自描述模型包](model_package.md) | capture/save/load、包格式、参数自动分配、训练状态边界、支持层与扩展方式 |
| [CUDA 后端](cuda_backend.md) | NVRTC + Driver + cuBLAS 运行时加载、设备镜像、单流有序与竞态修复、BF16 语义、算子映射、Hybrid、排错 |
| [基准报告](benchmark_report.md) | 环境、方法、延迟/拆解/内存/吞吐/数值对齐、PyTorch 对比、注意事项与复现命令 |

## 图

- [架构图](../example/architecture.png)（[SVG](../example/architecture.svg)）
- [基准图](../example/benchmark.png)（[SVG](../example/benchmark.svg)）

## 示例

- [示例目录](../example/README.md)：精简 GPT（自动 CUDA/CPU）、PyTorch 权重校验、
  自描述模型包、MoE、线性注意力、优化器扩展。

## 复现入口

```bash
tests/run_tests.sh                  # 8 组算子/优化器测试 + CUDA 对齐
python tools/bench_torch.py --save --weights weights.safetensors
python tools/plot_benchmark.py      # 使用 tools/bench_results.json
```
