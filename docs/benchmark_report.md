# Tape vs PyTorch 基准报告

> 目标：在**同一模型、同一组权重、同一优化器超参**下，比较 Tape 与 PyTorch 的
> 训练步延迟、前向/反向/优化器拆解、Host 内存、GPU 显存与数值一致性。
> 所有数字为本机多次运行的中位数；原始数据见
> [`tools/bench_results.json`](../tools/bench_results.json)。

---

## 1. 环境

| 项 | 值 |
|---|---|
| CPU | AMD Ryzen 9 9900X，12 核 / 24 线程 |
| GPU | NVIDIA GeForce RTX 5060 Ti 12 GB，sm_120 |
| 驱动 / CUDA | 621.24 / CUDA 13.4 |
| PyTorch | 2.15.0+cu134（Python 3.12） |
| OpenBLAS | 0.3.34（MSYS2 UCRT64，USE_OPENMP） |
| Tape | C++26（当时的口径），g++ 16.2；CUDA 侧为当时的运行时加载实现（NVRTC + cuBLAS）。该后端现已换成 nvcc 静态编译（见 [CUDA 后端](cuda_backend.md)），下表数字未重测 |
| CPU 线程 | OpenMP 与 OpenBLAS 均为 **8** 线程（PyTorch 同为 8） |
| 运行平台 | Windows 11（WDDM） |

> 24 线程不是最优：OpenBLAS 对很小 GEMM 的线程调度反而变慢；PyTorch 在 12/24
> 线程也出现明显抖动。8 线程是双方都稳定的配置。

---

## 2. 模型与训练配置

```text
x[B,D] → Linear(D,H)+bias → SiLU → Linear(H,H)+bias → SiLU → CE(Hidden × W3ᵀ)

B=64, D=256, H=512, V=4096
AdamW: lr=1e-3, weight_decay=0.01, betas=(0.9,0.999), eps=1e-8
30 个计时步 + 3 个 warmup 步
Tape CE chunk = 1024（BLAS 快路径会整块计算，chunk 仍作为大词表回退参数）
```

权重由 PyTorch 生成并写成共享 `weights.safetensors`（F32 权重 + I64 targets）。
C++ 端用 **TensorN/core/HF** 读取同一文件，因此两边是**逐位相同的初始权重**。
初始 loss 对齐：

| 精度 | PyTorch | Tape |
|---|---:|---:|
| FP32 | 5.982492 | 5.982492 |
| BF16 | 5.982923 | 5.983011 |

---

## 3. 方法

- 每个配置重复多次（Tape 5 次、PyTorch 3 次），取 `ms` 的中位数；拆解字段取同一批
  运行的中位数。
- 计时区域：`build + forward + zero_grad + backward + step + sync`。
  - PyTorch：`t0 → zero_grad → forward → CE → backward → step → cuda.synchronize → t3`。
  - Tape：`t0 → build/forward → zero_grad → backward → step → t.sync() → t3`。
- `fwd`：构图 + 前向；`bwd`：反向；`opt`：优化器 step。
- Host 峰值：Windows PSAPI `PeakWorkingSetSize`（PyTorch CPU 由后台 psutil 采样）。
- GPU 峰值：PyTorch `torch.cuda.max_memory_allocated()`；Tape 为后端分配高水位。
- 数值一致性：比较同一设备/精度下 30 步 loss 序列的最大绝对差。

---

## 4. 结果

### 4.1 步延迟（中位数）

| 配置 | PyTorch | Tape | 加速 | PyTorch 范围 | Tape 范围 |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 7.62 ms | **5.11 ms** | **1.49x** | 7.51–8.68 | 4.43–6.00 |
| CPU BF16 | 7.70 ms | **5.64 ms** | **1.36x** | 6.37–8.75 | 5.22–6.23 |
| CUDA FP32 | 1.08 ms | **0.59 ms** | **1.82x** | 1.06–1.17 | 0.58–0.61 |
| CUDA BF16 | 1.17 ms | **0.67 ms** | **1.76x** | 1.15–1.52 | 0.65–0.70 |

### 4.2 拆解（ms）

| 配置 | fwd | bwd | opt | 总 |
|---|---:|---:|---:|---:|
| PyTorch CPU FP32 | 1.753 | 2.525 | 3.343 | 7.62 |
| Tape CPU FP32 | 1.774 | 2.342 | **1.015** | 5.11 |
| PyTorch CPU BF16 | 1.862 | 1.898 | 3.937 | 7.70 |
| Tape CPU BF16 | 2.050 | 2.493 | **1.157** | 5.64 |
| PyTorch CUDA FP32 | 0.296 | 0.410 | 0.393 | 1.08 |
| Tape CUDA FP32 | **0.083** | 0.303 | **0.206** | 0.59 |
| PyTorch CUDA BF16 | 0.366 | 0.416 | 0.397 | 1.17 |
| Tape CUDA BF16 | **0.127** | 0.318 | **0.223** | 0.67 |

### 4.3 内存

| 配置 | Host 峰值 | 其中基线 | 模型状态 | GPU 分配峰值 |
|---|---:|---:|---:|---:|
| PyTorch CPU FP32 | 830.2 MB | 553.0 | 38.0 MB | — |
| Tape CPU FP32 | **63.7 MB** | 6.3 | 38.0 MB | — |
| PyTorch CPU BF16 | 836.4 MB | 553.0 | 38.0 MB | — |
| Tape CPU BF16 | **65.5 MB** | 6.4 | 38.0 MB | — |
| PyTorch CUDA FP32 | 1127.0 MB | 553.0 | 38.0 MB | 71.2 MB |
| Tape CUDA FP32 | **519.1 MB** | 6.3 | 38.0 MB | **41.1 MB** |
| PyTorch CUDA BF16 | 1215.4 MB | 553.0 | 38.0 MB | 70.4 MB |
| Tape CUDA BF16 | **519.2 MB** | 6.3 | 38.0 MB | **42.8 MB** |

- 模型状态（params 9.5 + grads 9.5 + Adam 19.0）完全相同。
- PyTorch 的 553 MB 基线包含 Python、torch 运行时与 CUDA 运行时；Tape CPU 的 6 MB
  基线几乎只有进程本身。
- Tape CUDA 的 519 MB Host RSS 主要是首次初始化时加载的 CUDA 驱动/cuBLAS 上下文，
  不是张量数据；设备侧只有 41–43 MB。

### 4.4 有效吞吐

以训练一步约 **0.956 GFLOP**（前向 2·MACs，反向约 2×前向，含 CE）估算：

| 配置 | PyTorch | Tape |
|---|---:|---:|
| CPU FP32 | 125 GFLOP/s | **187 GFLOP/s** |
| CPU BF16 | 124 GFLOP/s | **169 GFLOP/s** |
| CUDA FP32 | 888 GFLOP/s | **1614 GFLOP/s** |
| CUDA BF16 | 816 GFLOP/s | **1434 GFLOP/s** |

### 4.5 数值一致性

| 配置 | 初始 loss | 30 步最大 \|Tape − PyTorch\| |
|---|---:|---:|
| CPU FP32 | 5.982492 | **1.22e-5** |
| CPU BF16 | 5.9829 | 1.25e-3 |
| CUDA FP32 | 5.982492 | **4.65e-6** |
| CUDA BF16 | 5.9830 | 1.11e-3 |

BF16 的差异来自不同舍入/累加顺序在 30 步训练中的累积；轨迹本身高度重合。
FP32 的差异在 float 归约顺序的量级。

![基准图](../example/benchmark.png)

---

## 5. 分析

### 5.1 CPU：前向/反向已打平，优化器是主要差距

- 前向：Tape 1.77 ms vs PyTorch 1.75 ms（FP32）。两者都在做 3 个 GEMM + 2 个 SiLU
  + CE；Tape 使用 OpenBLAS SGEMM，PyTorch 使用其 CPU 算子库。
- 反向：Tape 2.34 ms vs PyTorch 2.53 ms。Tape 的 CE 反向按词表行并行，且 dH/dW
  各一次 GEMM；线性层 dX/dW 也是 BLAS。
- 优化器：Tape 1.02 ms vs PyTorch 3.34 ms（**3.3x**）。Tape 的 AdamW 是
  `parallel for simd` 的纯 FP32 内核，没有 Tensor/算子分发开销。
- 因此总加速 1.49x 主要来自优化器；若只比较 fwd+bwd，Tape 约 4.12 ms vs 4.28 ms。

### 5.2 CUDA：少了 Python/dispatcher，前向优势最大

- 前向：0.083 vs 0.296 ms（**3.6x**）。Tape 每一步只有 2 个 linear GEMM + 1 个 CE
  GEMM + 4 个 elementwise kernel；PyTorch 有 Python 循环、autograd 节点与 dispatcher。
- 反向：0.303 vs 0.410 ms。两边都要做 5 个 GEMM + SiLU/CE 反向；Tape 仍是单流，
  没有做多流或 CUDA Graph。
- 优化器：0.206 vs 0.393 ms。Tape 的设备侧 AdamW 不逐参数 D2H；PyTorch 的
  `optimizer.step()` 有 Python/foreach 开销。
- 端到端 1.82x，与「前向 3.6x + 反向 1.35x + 优化器 1.9x」的加权一致。

### 5.3 内存

- CPU：Tape 不用解释器/框架运行时，额外激活+临时约 57 MB；PyTorch 的增量约 277 MB。
- GPU：Tape 的设备分配 41 MB 基本就是 38 MB 模型状态 + CE logits/work（各 1 MB）
  + 少量激活；PyTorch 的 caching allocator 峰值 71 MB。
- Host RSS 的 CUDA 数字包含驱动与 cuBLAS 加载，二者都随框架走，不是模型开销。

---

## 6. 注意事项

1. **不是所有 GEMM 都同构**：Tape CPU 走 OpenBLAS；GPU 走 cuBLAS（FP32）。
   PyTorch 的 CPU 后端是其自带 kernels；GPU 走 cuBLAS/cuDNN（本模型无 cuDNN）。
2. **PyTorch 的 Host RSS 包含运行时**（Python + torch + CUDA），Tape 的基线不含；
   比较「模型额外内存」时看增量或模型状态更公平。
3. **CUDA 的 Host RSS** 对 Tape 是在 `set_device(CUDA)` 后加载驱动/cuBLAS 时才增长，
   所以基线只有 6 MB；绝对峰值 519 MB 仍低于 PyTorch 的 1127 MB。
4. **GPU 与 CPU 不可直接比较**：表中 GPU 数字只用于与同设备 PyTorch 对比。
5. **Windows/WDDM**：kernel launch 与 sync 的固定开销高于 Linux；CUDA Graph 会进一步
   降低 Tape 的 GPU 固定开销。
6. **BF16**：Tape 的 CUDA BF16 目前是「bf16 数值语义 + FP32 GEMM」，尚未使用
   bf16 tensor core；PyTorch autocast 使用真正的 bf16 GEMM。即便如此 Tape 仍更快，
   说明当前差距主要来自运行时开销而非 GEMM 峰值。
7. **测量抖动**：8 线程下 PyTorch CPU 在 6.4–8.7 ms 间波动；表中用中位数，范围见 4.1。

---

## 7. 复现

```bash
# 环境：MSYS2 UCRT64 g++ 16.2 + OpenBLAS；CUDA 侧当时走 NVRTC 运行时加载
# （现在是 nvcc 静态编译：cmake -DTAPE_ENABLE_CUDA=ON，运行时只需 CUDA 的
#  cudart/cublas DLL 在 PATH）

# 1) 生成共享权重（仅首次）
python tools/bench_torch.py --save --weights weights.safetensors

# 2) 编译 Tape 基准
g++ -O3 -march=native -fno-math-errno -std=c++20 -fopenmp \
    -I. tools/bench_tape.cpp -lopenblas -lpsapi -o bench_tape.exe
# OpenBLAS 不在默认搜索路径时再补 -I/-L；Windows 下还需要 -lpsapi

# 3) 运行矩阵（示例）
for dt in fp32 bf16; do
  OMP_NUM_THREADS=8 ./bench_tape.exe $dt weights.safetensors 8 cpu  eager
  OMP_NUM_THREADS=8 ./bench_tape.exe $dt weights.safetensors 8 cuda eager
  python tools/bench_torch.py --device cpu  --dtype $dt --threads 8 --json
  python tools/bench_torch.py --device cuda --dtype $dt --json
done

# 4) 只需重新绘图（使用已提交的汇总数据）
python tools/plot_benchmark.py --data tools/bench_results.json --out example/benchmark.png
```

- `tools/bench_tape.cpp`：Tape 侧基准，输出人类可读行与 `JSON {...}`。
- `tools/bench_torch.py`：PyTorch 侧基准，`--save` 生成权重，`--json` 输出同构 JSON。
- `tools/bench_results.json`：本报告使用的 32 次运行原始数据（PyTorch 12 次、Tape 20 次）。
- `tools/plot_benchmark.py`：读取 JSON、按中位数绘图（PNG + SVG）。
