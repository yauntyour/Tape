# Tape

> 基于 **TensorN** 的 C++26 计算图引擎：用一套零拷贝算子描述符，同时支撑
> 编译期展开、动态数据流并行与原生 CUDA 执行。

Tape 把「模型张量」「算子」「梯度」放进同一组哈希表，用 `operator|` 组成张量流
DSL；编译期固定的图与运行时循环构造的图落到**同一份**执行记录上。CPU 侧走
OpenBLAS + OpenMP，GPU 侧通过 NVRTC + CUDA Driver + cuBLAS 在运行时加载，
不需要 nvcc/MSVC，也能在不装 CUDA 的机器上回退到纯 CPU。

## 架构

```text
                  TAPE COMPUTATION ENGINE
        C++26 | TensorN | Automatic Differentiation
+----------------------------------------------------------+
|                   1. USER INTERFACE                      |
|                                                          |
|  +-------------+  +-------------+  +------------------+  |
|  | Tape<T>     |  | Var<T>      |  | TensorN          |  |
|  | Model API   |  | Variables   |  | Tensor Objects   |  |
|  +------+------+  +------+------+  +--------+---------+  |
|         |                |                   |            |
|         +----------------+-------------------+            |
|                          |                               |
|              Flow DSL / Static Graph / Model             |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                2. COMPUTATION GRAPH CORE                 |
|                                                          |
|  +----------------+  +----------------+  +-------------+ |
|  | Tensor Store   |  | Operator Store |  | Grad Store  | |
|  |                |  |                |  |             | |
|  | Tensor Data    |  | Op Descriptors |  | Grad Buffers| |
|  +----------------+  +----------------+  +-------------+ |
|                                                          |
|                 ExecContext                              |
|         Shape / Dtype / Precision / Runtime              |
|                                                          |
|              Zero-copy Operator Descriptors             |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                 3. EXECUTION CONTROLLER                  |
|                                                          |
|                  Execution Policy                        |
|                          |                               |
|          +---------------+---------------+               |
|          |               |               |               |
|          v               v               v               |
|    +-----------+   +------------+   +------------+       |
|    |   EAGER   |   |   ASYNC    |   |   HYBRID   |       |
|    +-----------+   +------------+   +------------+       |
|    | Sequential|   | DAG-based  |   | CPU + CUDA |       |
|    | Execution |   | Scheduling |   | Scheduling |       |
|    +-----------+   +------------+   +------------+       |
|                          |                               |
|                 Persistent Worker Pool                   |
|                 Dependency-aware Dispatch               |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                  4. OPERATOR DISPATCH                    |
|                                                          |
|  +----------------+  +----------------+  +-------------+ |
|  | Tensor Ops     |  | Neural Ops     |  | Loss Ops    | |
|  +----------------+  +----------------+  +-------------+ |
|  | Elementwise    |  | Embedding      |  | CrossEntropy| |
|  | MatMul         |  | Normalization  |  | Reduction   | |
|  | Softmax        |  | RoPE           |  | Chunked CE  | |
|  | Attention      |  | MoE            |  |             | |
|  +----------------+  +----------------+  +-------------+ |
|                                                          |
|  +----------------------------------------------------+  |
|  |       Sparse / Sequence Modeling Operators         |  |
|  |                                                    |  |
|  |  GLA | Retention | GDN | KDA | FCDA | DeltaNet     |  |
|  +----------------------------------------------------+  |
|                                                          |
|                 Operator Execution Contract              |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                    5. COMPUTE BACKENDS                   |
|                                                          |
|           +-------------------+                          |
|           | Backend Dispatcher|                          |
|           +---------+---------+                          |
|                     |                                    |
|          +----------+-----------+                        |
|          |                      |                        |
|          v                      v                        |
|  +----------------+    +----------------------+          |
|  |   CPU Backend  |    |    CUDA Backend      |          |
|  +----------------+    +----------------------+          |
|  | OpenMP         |    | CUDA Driver API       |          |
|  | SIMD           |    | NVRTC                 |          |
|  | Host Kernels   |    | cuBLAS                |          |
|  +----------------+    +----------------------+          |
|                                 |                        |
|                      +----------v-----------+            |
|                      | Device Memory Manager |            |
|                      +-----------------------+            |
|                      | Lazy Device Mirrors   |            |
|                      | Async CUDA Streams    |            |
|                      | H2D / D2H Sync         |            |
|                      +-----------------------+            |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                  6. FORWARD COMPUTATION                  |
|                                                          |
|    Input -> Embedding -> Transformer / MoE -> Output      |
|                                                          |
|             Intermediate Activations                     |
|             Computation Results                          |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                     7. LOSS COMPUTATION                  |
|                                                          |
|             Prediction + Target                          |
|                     |                                    |
|                     v                                    |
|              +--------------+                            |
|              | Loss Function|                            |
|              +--------------+                            |
|                     |                                    |
|                     v                                    |
|                Scalar Loss                                |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                  8. BACKWARD PROPAGATION                 |
|                                                          |
|              Reverse Computation Graph                   |
|                          |                               |
|                          v                               |
|               Operator Backward Kernels                  |
|                          |                               |
|                          v                               |
|                 Gradient Accumulation                    |
|                          |                               |
|                          v                               |
|                   Gradient Buffers                       |
+--------------------------+-------------------------------+
                           |
                           v
+----------------------------------------------------------+
|                    9. OPTIMIZER                           |
|                                                          |
|  +------------------+   +-----------------------------+  |
|  | AdamW / SGD      |   | FP32 Master Parameters      |  |
|  | Optimizer States |   | FP32 Gradients              |  |
|  +------------------+   +-----------------------------+  |
|                                                          |
|                  Parameter Update                        |
+--------------------------+-------------------------------+
                           |
                           |
                           +----------------------+
                                                  |
                                                  v
                                    +-------------------------+
                                    |   NEXT TRAINING STEP    |
                                    |                         |
                                    |   Updated Parameters    |
                                    |           |             |
                                    |           +-----> FORWARD
                                    +-------------------------+


+----------------------------------------------------------+
|                 10. MODEL PERSISTENCE                    |
|                                                          |
|  Tape::model::capture()                                  |
|           |                                              |
|           v                                              |
|  Tape::model::save() / load()                            |
|           |                                              |
|           v                                              |
|  +-------------------+   +----------------------------+  |
|  | Safetensors       |   | PyTorch state_dict         |  |
|  | Parameter Manifest|   | Interoperability           |  |
|  +-------------------+   +----------------------------+  |
+----------------------------------------------------------+


+----------------------------------------------------------+
|                   PRECISION MODEL                        |
|                                                          |
|       BF16 Compute  <---->  FP32 Master Weights           |
|                              FP32 Gradients               |
|                                                          |
|       Shared Tensor / Operator Semantics                  |
+----------------------------------------------------------+
```

## 亮点

| 能力 | 说明 |
|---|---|
| 统一算子模型 | `op<T>`：唯一名称、语义 `kind`、零拷贝 in/out、fw/bw 函数指针、`min_dtype → compute_dtype`、`std::any` 缓存 |
| 同一张图，三种策略 | `Eager`（顺序执行，调度开销≈手写 C++）、`Async`（DAG + 持久线程池）、`Hybrid`（GPU 异步入队 + 单个 CPU 算子保留 OpenMP/BLAS） |
| 张量流 DSL | `auto y = x \| flow::linear("W","b") \| flow::silu;`；支持 adaptor 组合、`std::views`、lambda 内核 |
| 精度模型 | 默认 **BF16 计算 + FP32 存储**：权重按版本缓存做 bf16 舍入，梯度/主权重保持 FP32；FP32 算子（norm/softmax/CE）不受影响 |
| 梯度复用 | 按 name+shape 复用梯度内存；`clear_ops()` 重置命名计数，重建图时自动复用 |
| 分块 CE | `ce_head` 按词表分块，前向不物化 logits，反向重算 tile 并直接累加 dH/dW |
| MoE | 稳定 top-k 路由、`stack` 专家权重、`grouped_linear` 分组 GEMM、`scatter` 回写 |
| 线性注意力 | GLA / Retention / DeltaNet / GDN / KDA 统一 gated-delta 递推 + 反向伴随；FCDA 流控变体 |
| 原生 CUDA | 运行时 NVRTC 编译；驱动 API + cuBLAS；设备镜像懒同步；BF16 语义与 CPU autocast 完全一致 |
| 自描述模型包 | `Tape::model::capture/save/load`：参数 manifest + 层拓扑 + 属性；加载时自动分配参数并重建图 |
| 工具集与 I/O | `Tape::util`（随机/设备/范数/CLI）+ `Tape::io` safetensors（复用 TensorN/core/HF，内置 single-header json.hpp） |
| PyTorch 互操作 | 训练后导出 safetensors（PyTorch state_dict 命名）；PyTorch 可 `strict=True` 加载并复现 logits/loss/梯度（~1e-6 / ~1e-8） |
| 可观测性 | 前向/反向/优化器分段时间、Host RSS、设备分配峰值、loss 对齐 |

## 快速开始

### 获取代码

```bash
git clone --recursive https://github.com/yauntyour/Tape.git
# 已有 clone 时：
git submodule update --init --recursive
```

`TensorN` 以 submodule 形式维护；`TensorN/core/HF/json.hpp` 与
`TensorN/core/cnpy/cnpy.hpp` 已在子模块内直接纳入，不需要额外第三方路径。

### 依赖

- C++26 编译器：GCC 16.2+（本仓库在 MSYS2 UCRT64 / g++ 16.2 验证）或 Clang 20+
- OpenMP（可选但推荐）
- OpenBLAS（可选；检测到 `cblas.h` 时自动启用，否则使用内置分块 SIMD GEMM）
- CUDA 运行时（可选）：NVIDIA 驱动 + `nvcuda`、NVRTC、cuBLAS；无需 nvcc
- Python 3.10+（仅基准/绘图/校验：`torch`, `safetensors`, `numpy`, `psutil`, `matplotlib`）

### 头文件方式

```bash
g++ -O3 -march=native -fno-math-errno -std=c++26 -fopenmp \
    -I. your_model.cpp -lopenblas -o model
# OpenBLAS 不在默认搜索路径时，再补 -I<prefix>/include -L<prefix>/lib
```

### CMake

```cmake
add_subdirectory(Tape)
target_link_libraries(my_app PRIVATE Tape::Tape)
```

`CMakeLists.txt` 会自动探测 OpenMP/BLAS。CUDA 后端在运行时加载，无需
`enable_language(CUDA)`。构建示例：

```bash
cmake -S . -B build -DTAPE_BUILD_EXAMPLES=ON
cmake --build build --target tape_example1 -j
./build/example/tape_example1 --steps 60
```

## 张量流 DSL

```cpp
#include "Tape.hpp"
namespace tp = Tape;
using TT = tp::Tape<float>;

TT t;                       // Eager：顺序执行，调度开销≈手写 C++
tp::Tape<float>::Optimizer opt(t, /*bf16_compute=*/true);

opt.add("W1", W1);          // FP32 master weights
opt.add("b1", b1);
opt.add("W2", W2);
opt.add("b2", b2);
opt.add("W3", W3);

auto x  = t.input("x", X);
auto h1 = x  | tp::flow::linear("W1", "b1") | tp::flow::silu;
auto h2 = h1 | tp::flow::linear("W2", "b2") | tp::flow::silu;
auto loss = tp::flow::ce_head<float>(h2, t.var("W3"), targets, /*chunk=*/1024);

opt.zero_grad();
opt.backward(loss.key(), tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
opt.step(1e-3f);
```

- 编译期固定图：`static_graph<float, node<"h", tags::linear, "x","W","b">, ...>`，
  输入/输出名是模板参数，顺序在编译期校验并展开。
- 运行时构造：在循环里追加算子即可；`clear_ops()` 后重建会复用同名梯度缓冲区。
- `Var<T>` 同时是 range，可接 `std::views::filter/transform`；lambda 适配器
  （`flow::map` / `flow::zip_with`）把闭包类型烘进内核，逐元素调用被内联。

## 工具集与权重 I/O

示例里重复的随机/填充张量、设备选择、范数、参数计数、CLI 与 safetensors writer 已收进引擎：

- `Tape::util`：`randn / urand / filled / norm / select_device / device_string /
  has_flag / str_arg / int_arg`
- `Optimizer::num_params()`
- `Tape::io::SafeTensorsWriter`、`Tape::io::load_safetensors<T>` 与
  `save_safetensors`；纯权重交换用它们，`Tape::model` 则是“图+参数+targets”
  的模型容器。底层直接复用 **TensorN/core/HF** 的 safetensors 实现
  （多 dtype、metadata、分片）；官方 single-header `json.hpp` 已放进
  `TensorN/core/HF/`，HF 目录自包含，构建不需要额外 nlohmann 路径。

```cpp
auto w = Tape::util::randn<float>({256, 64}, 0.02f, rng);  // 参数初始化
Tape::io::SafeTensorsWriter out;
out.add("W", t.tensor("W"));
out.save("model.safetensors");
auto all = Tape::io::load_safetensors<float>("model.safetensors");
```

详见 [工具集与权重 I/O](docs/utilities.md)。

## 自描述模型包（权重 → 计算图）

训练/研究继续用类型安全的 DSL；`Tape::model` 负责把同一张图序列化为自描述包：

```cpp
tp::model::save("mlp.tpkg", t);              // 参数 + 层拓扑 + 算子属性

TT t2;
auto m = tp::model::load<float>("mlp.tpkg", t2); // 自动分配参数
m.set_input("x", X);
auto loss = m.forward();                     // 重建并执行同一张图

TT::Optimizer opt(t2, /*bf16=*/true);
m.attach(opt);                               // 自动注册全部参数（共享存储）
```

包内包含参数 manifest（name/shape/param/data）、层拓扑（type/in/out/attrs）、
CE targets 与 loss 名称。加载时不再出现 `W1/b1` 之类的硬编码；未知层类型会显式
报错。设计取舍、二进制格式、支持层与限制见
[自描述模型包](docs/model_package.md)。

> 原则：模型包是**同一张图的序列化**，不是另一套解释器；训练用 DSL 创作，
> 发布/复现/推理用包。

## 执行策略

| 策略 | 构造 | 行为 | 适用 |
|---|---|---|---|
| `Eager` | `Tape<float> t;` | `run()` 立即执行；反向是逆序平铺循环 | 顺序链、最低调度开销 |
| `Async` | `Tape<float>(threads)` | 记录算子，`forward()` 时按 DAG 唤醒工作线程；梯度缓冲区按地址排序加锁 | 多分支/独立子图 |
| `Hybrid` | `Tape<float>(Policy::Hybrid, threads)` | CUDA 算子在流上异步入队；CPU 算子通过临界区一次一个进入 OpenMP/BLAS | GPU+CPU 混合分支 |

三种策略共享同一份 `ops` / `tensors`，只是调度方式不同。异步模式需要显式调用
`forward()`；Eager 在构图时已经执行。

## 精度与优化器

- 算子的 `min_dtype` **就是计算精度**：`≤ BF16` 走 BF16 autocast，`≥ FP32`
  保持 FP32（norm/softmax/loss/CE/归约）。
- BF16 计算时：输入与权重舍入为 bf16 数值，GEMM/内核以 FP32 累加，输出再舍入；
  参数侧 bf16 缓存按 `weight_version` 失效。
- `Optimizer` 持有 FP32 master / 梯度 / Adam m,v；支持 `adamw`、`sgd`、
  `register_algo` 与 `cfg["step"]` 自定义钩子；`cfg` 即配置哈希表。
- `BackwardConfig` 控制 `ce_scale` / `aux_scale` / `accum_scale` / `accumulate`；
  微批次累积只保留参数梯度。
- 反向默认设备侧权威（CUDA 模式）：避免每步 D2H；`tensor()`/`sync()` 按需回拷。

## 原生 CUDA 后端

`ops/cuda.hpp` 不包含任何 CUDA 头文件：

1. 运行时 `LoadLibrary` 加载 `nvcuda`、`nvrtc`、`cuBLAS`；自动搜索 `TAPE_CUDA_DIR`、
   `CUDA_PATH`、`PATH` 与常见安装目录。
2. NVRTC 以当前设备算力（如 `compute_120`）编译内嵌内核，Driver API 加载模块。
3. 张量仍是 host-resident；按 `(tape, namespace, name)` 维护设备镜像，懒 H2D/D2H。
4. 所有内核/拷贝在一条非阻塞流上排队；**异步 memset** 保证与 cuBLAS 同序。
5. BF16 语义与 CPU 完全一致：有效输入/权重舍入、FP32 GEMM、输出再舍入。
6. 支持：`linear`、`matmul`、`bias_add`、`add`、`silu`、`gelu_tanh`、
   `embedding`、`gather`、`rmsnorm`、分块 `ce_head`、`AdamW`；
   未覆盖的算子（如 MHA、`cross_entropy`）自动回退 CPU，并按其输入/梯度做按需同步。

```cpp
TT t;
t.set_device(TT::Device::CUDA);   // 初始化失败会抛错
// ... 构图与训练同 CPU ...
t.sync();                         // 显式等待设备工作
```

> 运行时需要 CUDA Toolkit 中的 `nvrtc64_*.dll` 与 `cublas64_*.dll`（驱动 `nvcuda.dll`
> 由显卡驱动提供）。不在 PATH 时设置 `TAPE_CUDA_DIR=<CUDA 根目录>`。

详见 [CUDA 后端设计](docs/cuda_backend.md)。

## 基准结果

同一份 `weights.safetensors`（PyTorch 生成、C++ 用 TensorN HF 读取）、同一模型与 AdamW 超参：

```text
x[B,D] → Linear(D,H)+b → SiLU → Linear(H,H)+b → SiLU → CE(Hidden × W3ᵀ)
B=64, D=256, H=512, V=4096, AdamW lr=1e-3 wd=0.01, 30 步，8 CPU 线程
```

| 配置 | PyTorch | Tape | 加速 | Host 峰值 | GPU 分配峰值 |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 7.62 ms | **5.11 ms** | **1.49x** | 830 MB → **64 MB** | — |
| CPU BF16 | 7.70 ms | **5.64 ms** | **1.36x** | 836 MB → **65 MB** | — |
| CUDA FP32 | 1.08 ms | **0.59 ms** | **1.82x** | 1127 MB → **519 MB** | 71.2 → **41.1 MB** |
| CUDA BF16 | 1.17 ms | **0.67 ms** | **1.76x** | 1215 MB → **519 MB** | 70.4 → **42.8 MB** |

- 模型状态（params + grads + Adam）两边都是 **38.0 MB**；Tape 的额外开销主要来自
  激活/设备镜像。
- 初始 loss 对齐：FP32 两边均为 **5.9825**；30 步最大偏差 FP32 **1.2e-5**，
  BF16 **1.2e-3**（bf16 舍入累积差异）。
- 延迟拆解：CPU 前向/反向与 PyTorch 基本持平，优势主要来自优化器
  （1.02 vs 3.34 ms）；CUDA 前向 0.083 vs 0.296 ms。

![Tape vs PyTorch 基准](example/benchmark.png)

完整方法、拆解数据与注意事项见 [基准报告](docs/benchmark_report.md)；
原始数据在 [tools/bench_results.json](tools/bench_results.json)。

## 示例与 PyTorch 互操作

`example/` 按编号拆分（完整说明见 [example/README.md](example/README.md)）：

| 文件 | 内容 | 设备 |
|---|---|---|
| [example1.cpp](example/example1.cpp) | 精简 GPT（2 层、pre-norm、因果 MHA、GELU FFN、tied head）训练 + safetensors 导出 | 自动 / `--cpu` / `--cuda` |
| [example2.cpp](example/example2.cpp) | 自描述模型包 capture/save/load、参数自动分配、优化器 attach | 自动 |
| [example3.cpp](example/example3.cpp) | MoE dispatch → gather → stack → grouped_linear → scatter + 反向 | CPU |
| [example4.cpp](example/example4.cpp) | GLA / Retention / GDN / KDA 前向 + 反向 | CPU |
| [example5.cpp](example/example5.cpp) | AdamW → `register_algo` → `cfg["step"]` 钩子 / clip | CPU |
| [gpt_torch_check.py](example/gpt_torch_check.py) | PyTorch 重建同构 GPT，`strict=True` 加载 C++ 权重，比较 logits/loss/梯度 | CPU/CUDA |

GPT 示例训练 60 步后切 FP32 导出，PyTorch 侧结果：

```text
params 108480, ops 27 on GPU + 3 CPU fallback (attention + cross-entropy)
train loss 4.853251 -> 0.044180,  FP32 reference 0.041276

checkpoint: 23 tensors (loaded with safetensors), model: 23 tensors
logits  max|Δ| = 2.384e-06
loss    |Δ|    = 4.843e-08
grads   worst  = 8.009e-08 (tok_emb.weight)
PASS: Tape weights reproduce exactly in PyTorch
```

这证明了参数布局、tied embedding/head、RMSNorm、GELU(tanh)、因果 MHA 与
cross-entropy 的前向/反向均与 PyTorch 一致；C++ 训练出的 FP32 master 权重可直接
进入 PyTorch 生态。

```bash
mkdir -p example/build
g++ -O3 -march=native -fno-math-errno -std=c++26 -fopenmp -I. example/example1.cpp -lopenblas -o example/build/example1.exe
OMP_NUM_THREADS=8 ./example/build/example1.exe --steps 60     # 自动选择
python example/gpt_torch_check.py --dir example/build
```

## 文件结构

```text
Tape.hpp                 # 引擎：Var / Tape / Optimizer / DataflowPool / static_graph / flow / model
ops/
  ops.hpp                # 算子描述符、ExecContext、精度契约、OpenMP 协作
  elementwise.hpp        # 一元/二元、激活、scale/clamp/swiglu/l2norm
  matmul.hpp             # GEMM / linear / bias / permute（OpenBLAS + SIMD 回退）
  norm.hpp softmax.hpp   # LayerNorm / RMSNorm / softmax / log_softmax / topk
  loss.hpp               # CE / MSE / KL / balance + 分块 ce_head
  embedding.hpp rope.hpp # embedding/gather/scatter、RoPE
  attention.hpp delta.hpp# 因果 MHA、线性注意力族、FCDA
  moe.hpp reduction.hpp  # MoE dispatch/stack/grouped_linear、归约/argmax
  cuda.hpp               # 原生 CUDA 后端（NVRTC + Driver + cuBLAS）
TensorN/                 # TensorN 子模块（tensor/operations/BLAS/HF + json.hpp + cnpy）
tests/                   # 8 组算子/优化器测试 + CUDA 对齐测试 + 运行脚本
tools/                   # 基准与绘图脚本
example/                 # example1..5（GPT/模型包/MoE/线性注意力/优化器）+ PyTorch 校验 + 基准图
docs/                    # 设计指南、CUDA 后端、基准报告
```

## 验证

- 8 组算子/精度/优化器/MoE/权重版本测试：基础算子、扩展算子、BF16 门控、
  GLA/GDN/KDA/FCDA、flow/ranges、优化器/CE/autocast、MoE 组合、权重缓存版本化。
- 自描述模型包：capture/save/load、参数自动分配、loss/梯度一致、targets 覆盖。
- 工具集与 I/O：随机/设备/范数/CLI、`num_params`、safetensors 写入→读回逐元素一致。
- PyTorch 互操作：C++ 训练的精简 GPT 导出 safetensors，PyTorch `strict=True`
  加载并复现 logits（~1e-6）、loss 与梯度（~1e-8）。
- CUDA 对齐测试：同权重下 CPU/CUDA 的 loss 与前向逐位一致，反向梯度最大误差 < 1e-7。
- 基准脚本可重复生成上表与图表（见下）。

```bash
# 算子/优化器/CUDA 对齐测试（自动探测 OpenBLAS；有 GPU 时追加 CUDA 测试）
tests/run_tests.sh

# 生成共享权重（仅首次）
python tools/bench_torch.py --save --weights weights.safetensors

# Tape 端
g++ -O3 -march=native -fno-math-errno -std=c++26 -fopenmp \
    -I. tools/bench_tape.cpp -lopenblas -lpsapi -o bench_tape.exe
OMP_NUM_THREADS=8 ./bench_tape.exe fp32 weights.safetensors 8 cuda eager

# PyTorch 端
python tools/bench_torch.py --device cuda --dtype fp32 --json

# 重新绘图
python tools/plot_benchmark.py --data tools/bench_results.json --out example/benchmark.png
```

## 文档

- [文档索引](docs/README.md)
- [设计指南](docs/design_guide.md)：算子模型、调度、精度、优化器、MoE、CUDA、性能分析。
- [CUDA 后端](docs/cuda_backend.md)：运行时加载、设备镜像、流序、BF16、支持算子与排错。
- [工具集与权重 I/O](docs/utilities.md)：Tape::util / Optimizer::num_params / Tape::io / TensorN HF。
- [基准报告](docs/benchmark_report.md)：环境、方法、原始数据、拆解、限制与复现。

## 已知限制

- CUDA 后端覆盖 `linear/matmul/bias/add/silu/gelu/embedding/gather/rmsnorm/ce_head/AdamW`；
  MHA、`cross_entropy` 等仍回退 CPU，混合图会有额外同步（示例中 27 GPU + 3 CPU）。
- CPU 速度依赖 OpenBLAS；无 BLAS 时使用可移植分块 SIMD 内核，性能会下降。
- `Hybrid` 适合分支图；顺序链仍建议 `Eager`（少一次 DAG/线程池调度）。
- Windows + WDDM 的 kernel launch/同步开销高于 Linux；CUDA Graph、cuBLASLt 融合
  epilogue 与 BF16 tensor-core 是下一步优化点。

## License

Apache License 2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
第三方组件：TensorN（MIT）、cnpy（MIT）、nlohmann/json（MIT）。
