# Tape 设计指南

> 目标读者：维护 Tape 引擎、编写新算子或在 Tape 上搭建训练/推理流程的工程师。
> 本文描述当前实现（C++26、TensorN、OpenBLAS/OpenMP、NVRTC+cuBLAS）的结构、
> 关键决策与扩展方式。

---

## 1. 设计目标与约束

Tape 要解决的问题是：**用一套极薄的运行时，把「算子库 + 自动微分 + 调度 + 精度策略
+ 后端」组织成可读、可组合、可高性能执行的图**。具体约束：

1. **算子零拷贝**。算子只持有指向张量表的指针；前向负责分配输出，反向把梯度累加回
   输入缓冲区。调度层不复制数据。
2. **同一张图，不同调度**。编译期展开、Eager 顺序执行、Async 数据流并行、Hybrid
   混合执行共享同一份 `op<T>` 记录；切换策略不改变数值语义。
3. **精度是可声明的**。算子的 `min_dtype` 同时表达「最低容忍精度」与「设计计算精度」；
   引擎据此决定是否做 BF16 autocast。主权重与梯度始终 FP32。
4. **没有框架税**。不需要 Python、序列化或解释器；顺序模型的调度开销应与手写 C++
   循环同量级。
5. **后端可插拔**。CPU 用 OpenBLAS + OpenMP；CUDA 不做构建期依赖，运行时加载，
   没有 CUDA 的机器仍能运行 CPU 路径。

架构总览：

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

---

## 2. 张量模型

Tape 直接使用 **TensorN** 子模块（`TensorN/core/{tensor,operations,einsum,dtypes,memory_pool}.hpp`），
不引入 JSON/cnpy 等可选依赖。关键事实：

- `Tensor<T>` 是 host 上的 `std::vector<T>` + shape；`shallow_copy()` 共享底层存储。
- 引擎的张量表 `Tape::tensors` 与梯度表 `Tape::grads` 都是
  `std::unordered_map<std::string, Tensor<T>>`。使用 node-based 容器，`add()` 解析出的
  元素指针在 rehash 后依然有效。
- 参数由 `Optimizer` 持有 FP32 master；`tape.set(name, master.shallow_copy())` 让
  张量表与 master 共享同一块 host 内存，因此 CPU 侧权重更新零拷贝可见。

> CUDA 模式下 host 张量仍存在（TensorN 不变），`ops/cuda.hpp` 另外维护设备镜像；
> 详见 [CUDA 后端](cuda_backend.md)。

---

## 3. 算子描述符

`ops/ops.hpp` 中的 `op<T>` 是全部执行策略的共同契约：

```cpp
template <typename T>
struct op {
    std::string name;                  // 图内唯一
    std::string kind;                  // 语义标签："linear"/"silu"/"ce_head"...
    std::vector<std::string> in_names, out_names;
    std::vector<tensor_t*> in, out;    // 零拷贝解析结果
    std::vector<tensor_t*> gin, gout;  // 输入梯度 / 输出梯度
    std::vector<tensor_t*> in_eff;     // BF16 有效输入
    std::vector<tensor_t> scratch_in;  // 非参数输入的舍入 scratch
    kernel_fn<T> fw = nullptr, bw = nullptr;
    dtype_t min_dtype = dtype_t::Float32;
    dtype_t compute_dtype = dtype_of<T>(); // 由 min_dtype 派生
    std::any cache;                    // fw -> bw 的私有状态
    ExecContext<T> make_ctx(const BackwardConfig* = nullptr);
};
```

### 3.1 计算精度由 `min_dtype` 派生

`make_op` 的规则：

```text
rank(min_dtype) <= rank(BFloat16)  -> compute_dtype = BFloat16
否则                               -> compute_dtype = Float32
```

因此：

- `linear/matmul/silu` 等声明 `Float16` → 允许 BF16 计算；
- `norm/softmax/loss/CE/归约` 声明 `Float32` → 永远 FP32；
- 自定义算子可以声明更高的 `min_dtype` 来退出 autocast。

引擎在 `add()` 时检查 tape 的存储精度不低于算子计算精度（`dtype_ok`），避免出现
「BF16 存储却要求 FP32 计算」的非法组合。

### 3.2 ExecContext：零拷贝执行视图

```cpp
template <typename T>
struct ExecContext {
    std::span<tensor_t*> in, out;
    std::span<tensor_t*> gin, gout;
    std::any* cache;
    const BackwardConfig* bcfg; // CE/aux loss 的 scale 来源
};
```

内核只通过 span 访问张量；`fw` 分配输出，`bw` **累加**到 `gin`。这个约定让梯度缓冲区
可以复用、让多分支图可以并发写不同梯度、也让 CUDA 后端用同一份元数据做形状检查。

约定：

- `fw` 必须设置 `*out[0]`（必要时检查 shape）；
- `bw` 必须用 `+=` 累加，不能覆盖；
- 需要 fw 状态（softmax 的 P、permute 的 strides、CE 的 lse）时写入 `*cache`；
- 自定义 CUDA 实现按 `kind` 在 `ops/cuda.hpp` 中绑定，CPU 实现保持不变。

---

## 4. 张量流 DSL 与 C++26

### 4.1 Var 与 operator|

`Var<T>` 是 `(Tape*, Tensor*, key)` 的轻量句柄，同时建模一个元素 range：

```cpp
auto h1 = x | flow::linear("W1", "b1") | flow::silu;
```

`Var` 提供 `begin/end/span/mutable_span/shape/size`，所以可以直接接
`std::views::filter/transform/take`。`operator|` 只对带 `is_flow_adaptor` 标记的
类型启用，避免与 `std::views` 冲突。

### 4.2 Adaptor 组合

`flow::linear / silu / rmsnorm / softmax / scale / ...` 都是可调用对象；两个 adaptor
可以用 `operator|` 组合：

```cpp
auto block = flow::rmsnorm("g") | flow::linear("W", "b") | flow::silu;
auto y = x | block;
```

组合只是把两个 `operator()` 串起来，不引入额外运行时节点。

### 4.3 lambda 内核

`flow::map(f, df)` 与 `flow::zip_with(rhs, f, dfa, dfb)` 把 lambda 的**类型**烘进
模板内核，闭包实例只存一份到 `op.cache` 的 `std::any` 中；逐元素调用由编译器内联，
没有 `std::function` 的每元素开销。

### 4.4 编译期图

`static_graph<T, node<...>...>` 用 `consteval` 校验「输入先于产出」和「无重复生产者」，
然后把前向/反向完全展开：

```cpp
using net = static_graph<float,
    node<"h",  tags::linear, "x", "W", "b">,
    node<"y",  tags::silu,   "h">>;
net g;
g.forward(t);
g.backward(t);
```

展开后的代码直接调用同一组 `tags::*::fw/bw` 函数指针目标，不查表、不虚调用。
动态构造的 `flow` 链产生的是**同一组 `op<T>` 描述符**，只是由 `Tape::run` 追加到表里。

### 4.5 自描述模型包（`Tape::model`）

当前权重文件只有 `name/shape/data`，图与参数名硬编码在 C++ 中。`Tape::model` 把
「同一张图」序列化为自描述包，解决发布/复现/推理时的重复：

```cpp
tp::model::save("mlp.tpkg", t);                 // 参数 + 层拓扑 + 属性
TT t2;
auto m = tp::model::load<float>("mlp.tpkg", t2); // 自动分配参数
m.set_input("x", X);
auto loss = m.forward();                         // 重建并执行同一张图
TT::Optimizer opt(t2, true);
m.attach(opt);                                   // 自动注册全部参数
```

设计取舍：

- **保留 DSL 作为创作路径**，包是序列化/分发路径，不是另一套解释器；
- 包内包含参数 manifest（shape/param 标记/data）、层拓扑（`kind`/in/out/attrs）、
  CE targets、loss 名称；加载时按 shape 自动分配参数并 `mark_param`；
- 未知层显式失败；目前只支持 f32 参数，非参数常量不落盘；
- 训练状态（Adam m/v、step、RNG）不属于模型包，应放独立 checkpoint。

格式与支持层详见 [自描述模型包](model_package.md)。

### 4.6 PyTorch 互操作

C++ 侧训练出的模型可以直接进入 PyTorch 生态：

- [example/example1.cpp](../example/example1.cpp) 定义并训练一个精简 GPT，
  参数使用 PyTorch `state_dict` 命名（`tok_emb.weight`、`blocks.0.attn.q_proj.weight`…），
  训练后切到 FP32，导出 safetensors（权重 + 梯度 + 参考 logits/loss）。
- [example/gpt_torch_check.py](../example/gpt_torch_check.py) 用 PyTorch 重建同构 GPT，
  `load_state_dict(..., strict=True)` 加载，比较 logits/loss/梯度。

本机结果（C++ CUDA 训练 → PyTorch CPU 校验）：

```text
logits max|Δ| = 2.384e-06
loss   |Δ|    = 4.843e-08
grads  worst  = 8.009e-08 (tok_emb.weight)
PASS
```

这验证了参数布局、tied embedding/head、RMSNorm、GELU(tanh)、因果 MHA、
cross-entropy 的前向和反向语义。示例与运行命令见
[example/README.md](../example/README.md)。

### 4.7 工具集与 I/O

- `Tape::util`：`randn / urand / filled / norm / select_device / device_string`
  以及示例共用的 CLI 解析。
- `Optimizer::num_params()`：所有 master 的参数元素数。
- `Tape::io`：safetensors 读写薄封装，底层是 **TensorN/core/HF** 的完整实现
  （多 dtype、metadata、分片）。官方 single-header `json.hpp` 已放入
  `TensorN/core/HF/`，HF 目录自包含，构建不需要外部 nlohmann 路径。
- `tests/utilities.cpp` 覆盖工厂、设备、CLI、范数、参数计数与 safetensors 往返。

详见 [工具集与权重 I/O](utilities.md)。

---

## 5. 执行与调度

### 5.1 Eager

`Tape<T> t;` 的 `run(op)` 会立刻 `execute_fw`。反向是逆插入序的平铺循环——对顺序
构造的图，逆插入序就是逆拓扑序。调度成本≈一次函数调用，这是顺序模型的首选。

### 5.2 Async：持久数据流池

`build_plan()` 从 `out_names → producer` 构建依赖：

- `dependents[i]`：i 完成后可运行的算子；
- `rem[i]`：i 尚未就绪的生产者数量。

`DataflowPool` 维护一个 `Batch{ready, rem, deps, body}`，工作线程反复弹出 ready 并
递减后继的 `rem`。单线程配置走 `inline_` 路径，在调用线程执行，保留算子的 intra-op
OpenMP。

反向使用**反向 DAG**：每个算子等待其所有消费者完成；梯度缓冲区按地址排序后
lock-all，避免死锁。

### 5.3 Hybrid：CUDA 异步 + OpenMP 协作

`Policy::Hybrid` 使用同一个数据流池，但：

- CUDA 算子只做「入队」，立即返回；设备流继续工作；
- CPU 算子进入 `hybrid_mu_` 临界区，把 `worker_flag()` 临时置为 false，使
  `omp_ok()` 为真，从而可以使用 OpenMP/BLAS；同一时刻只有一个 CPU 算子进入
  外部 OpenMP 区域，避免 libgomp 外来线程并发进入导致的死锁。

顺序链没有可重叠的分支，`Eager` 仍是最优；Hybrid 面向「GPU 分支 + CPU 分支」的图。

### 5.4 OpenMP 协作规则

`ops/ops.hpp` 提供：

```cpp
inline bool& worker_flag();  // 线程局部：该线程是池 worker 吗？
inline bool omp_ok();        // !worker_flag()
```

所有 `#pragma omp ... if (omp_ok())` 的内核在工作线程中自动退化为串行实现；
池本身已经提供算子级并行。单线程 Tape 与 Hybrid 的 CPU 临界区保留 intra-op 并行。

---

## 6. 精度模型：BF16 计算 + FP32 存储

训练默认行为：

1. 参数 master、梯度、Adam m/v 全部 FP32；
2. `min_dtype ≤ BF16` 的算子在前向看到 **bf16 数值**的输入/权重；
3. 内核以 FP32 累加/计算，输出再舍入为 bf16 数值；
4. 反向使用前向的有效输入计算 dW/dX，梯度保持 FP32；
5. 优化器用 FP32 梯度更新 FP32 master。

实现要点：

- `Tape::prepare_inputs(o)`：对 BF16 算子准备 `in_eff`：
  - 参数：`bf16_param_cache_[name]`，由 `weight_version_` 失效；
  - 非参数：`scratch_in[j] = round_bf16(*in[j])`；
  - FP32 算子直接使用原张量。
- `round_bf16` 使用 `TensorN::bfloat16` 的 round-to-nearest-even 位运算。
- `Optimizer::step` 后 `bump_weight_version()` 清空 bf16 权重缓存。
- CUDA 侧用同一舍入公式的 `tape_round_bf16` 内核，保证 CPU/GPU 数值路径一致。

`is_param` 由 `Optimizer::add` / `mark_param` 标记；只有参数享受跨算子共享的
版本化舍入缓存。

---

## 7. 优化器与梯度生命周期

### 7.1 Optimizer

```cpp
class Tape<T>::Optimizer {
    struct Param { Tensor master, m, v; std::unordered_map<std::string, Tensor> state;
                   bool trainable; };
    std::unordered_map<std::string, Param> params_;
    std::unordered_map<std::string, std::any> cfg; // beta1/beta2/eps/wd/clip/algo/step
    std::unordered_map<std::string, StepFn> algos_;
};
```

- `add(name, master)`：把 tape 张量设为 master 的 shallow copy，并 `mark_param`。
- `backward(loss, BackwardConfig)`：设置 `tape_.bcfg_` 后调用 `tape_.backward`。
- `zero_grad()`：CPU 清零 host 梯度；CUDA 清零设备梯度并标记 host 失效。
- `step(lr)`：自定义钩子 (`cfg["step"]`) → 注册算法 → 内置 adamw/sgd；之后
  `bump_weight_version()`。
- `clip_scale()`：全局梯度范数裁剪；CUDA 下先按需回拷梯度。
- CUDA 路径下设备镜像权威：不在每步 D2H master，`Tape::tensor` / `Optimizer::sync`
  按需回拷，省掉 5 次/步的主权重同步。

### 7.2 梯度缓冲复用

`prepare_backward`：

1. 为每个算子的 in/out 名字调用 `make_grad`；同名同 shape 直接复用旧缓冲；
2. 非累积（`accumulate=false`）清零全部梯度；累积时只清零非参数梯度，保留参数梯度；
3. 解析 `o.gin/o.gout` 指针；
4. 把 seed 张量填为 `accum_scale`。

`clear_ops()` 会清空算子、重置名称计数器、删除非参数张量，但保留参数与梯度缓冲。
因此「重建同一张图」会自然复用同一组梯度 storage，没有释放/分配抖动。

CUDA 模式下 `begin_backward` 在设备流上清零并 seed，避免与 cuBLAS 乱序。

---

## 8. 分块交叉熵（CE Head）

`flow::ce_head(hidden[N,D], W[V,D], targets, chunk)` 用于大词表：

- 前向按 V 分块计算 logits tile，只维护每行 `(max, sum)` 与 target logit；**不物化**
  `N×V` 矩阵；
- 反向重算每个 tile 的 logits，得到 `p = softmax - onehot`，直接累加 `dH` 与 `dW`；
- `lse` 缓存在 `ce_head_state` 中供反向使用。

两条快路径：

1. **CPU + OpenBLAS 且 N×V ≤ 8M**：一次性 GEMM 出 logits，再用并行 kernel 求
   max/sum 与 NLL；反向用 `p` 做两次 GEMM（dH、dW）。V=4096 时这条路径最快。
2. **CUDA**：cuBLAS 出 logits → `tape_ce_rows` 求 lse/loss → `tape_dlogits` →
   cuBLAS 累加 dH/dW。
3. 其余情况回退到分块标量/OpenMP 路径，保证任意 V 都能跑。

`BackwardConfig.ce_scale` 在反向时乘到 `dlogits` 上；`accum_scale` 由 seed 负责。

---

## 9. MoE

主机侧路由：

```cpp
moe::Dispatch d = moe::make_dispatch(probs.data(), N, E, K, bucket);
// d.nmax, d.ecnt, d.eoff, d.src_row, d.w
```

- 对每个 token 做 stable top-k，按 expert 稳定排序，统计每个 expert 的 token 数与偏移；
- `nmax` 是最大桶容量，供 padded grouped GEMM 使用。

图内组合：

```cpp
auto xg = flow::gather(x, src_row);                 // [E*nmax, D]
auto Ws = flow::stack({E0, E1, ...});               // [E, O, D]
auto yg = flow::grouped_linear(xg, Ws, E, nmax);    // [E*nmax, O]
auto out = flow::scatter(yg, gate, src_row, N);     // [N, O]
```

- `stack` 前向把专家权重堆叠，反向把梯度散射回各专家；
- `grouped_linear` 按 expert 做 padded batched GEMM；
- `scatter` 用路由权重把专家输出聚合回 token，反向按同一路由回传。

---

## 10. 线性注意力族

`ops/delta.hpp` 用统一 gated-delta 递推覆盖：

- GLA、Retention、DeltaNet、GDN、KDA；
- 递推状态 S 在每步更新，前向保存 snapshot，反向按时间逆序应用伴随；
- FCDA 是带流控/门控的变体，额外接收 b/w/alpha/s/gamma；
- 所有实现都提供解析反向，不依赖 autograd 或数值微分。

这些算子与 dense MHA 共享 `flow` 接口，可以按层替换。

---

## 11. 原生 CUDA 后端（摘要）

完整细节见 [cuda_backend.md](cuda_backend.md)。设计要点：

- **无构建期 CUDA 依赖**：运行时加载 `nvcuda` / NVRTC / cuBLAS；NVRTC 按设备算力
  编译内核；适用于 Windows + MinGW（nvcc 只支持 MSVC）等工具链受限环境。
- **设备镜像**：按 `(tape, namespace, name)` 缓存；namespace 区分 `t/` 张量、`g/`
  梯度、`w/` bf16 权重、`r/` 舍入 scratch、`m/`/`v/` Adam 状态、`ce/` CE 辅助缓冲。
- **单流有序**：内核、cuBLAS、H2D/D2H、memset 全部在同一条非阻塞流上；所有 memset
  必须是 **async** 版本，否则默认流与自定义流不保序（曾导致首步梯度被清零）。
- **BF16 一致**：有效输入/权重舍入、FP32 GEMM、输出舍入；参数舍入缓存按
  `weight_version` 失效。
- **按需回拷**：host 读取（`tensor()`/`grad()`/CPU 回退算子）触发同步与 D2H；
  训练热路径不做逐参数 D2H。
- **支持范围**：`linear`、`matmul`、`bias_add`、`add`、`silu`、`gelu_tanh`、
  `embedding`、`gather`、`rmsnorm`、`ce_head`、`AdamW`；MHA、`cross_entropy` 等
  自动回退 CPU。CPU 算子写回后会使对应设备镜像失效，避免混合图读到旧值。

运行时依赖：

```text
nvcuda.dll                 显卡驱动
nvrtc64_*.dll              CUDA Toolkit
cublas64_*.dll             CUDA Toolkit
TAPE_CUDA_DIR              （可选）指向 CUDA 根目录
```

---

## 12. CPU 后端优化

- **GEMM**：检测到 `cblas.h` 时，`linear/matmul/CE` 的 FP32 路径直接调用
  `cblas_sgemm`；否则使用内置的缓存分块 SIMD 内核（`mm::simd::*`）。
- **CE**：前向/反向的 dot 使用 `omp simd reduction`；反向 `dW` 按词表行并行；
  批量 logits 路径使用 BLAS。
- **优化器**：AdamW 使用 `parallel for simd`，`sqrtf` 允许在 `-fno-math-errno` 下
  向量化；全局 clip 仍未走设备归约。
- **线程策略**：`Tape::set_cpu_threads(n)` 同时设置 OpenMP 与 OpenBLAS；顺序模型下
  8 线程是当前硬件的最佳点（OpenBLAS 对非常小的 GEMM 在 12/24 线程会出现调度反效果）。

---

## 13. 基准与性能分析

环境：Ryzen 9 9900X（12C/24T）、RTX 5060 Ti 12GB（sm_120）、CUDA 13.4、
PyTorch 2.15.0+cu134、OpenBLAS 0.3.34、8 CPU 线程。

| 配置 | PyTorch | Tape | 加速 |
|---|---:|---:|---:|
| CPU FP32 | 7.62 ms | **5.11 ms** | **1.49x** |
| CPU BF16 | 7.70 ms | **5.64 ms** | **1.36x** |
| CUDA FP32 | 1.08 ms | **0.59 ms** | **1.82x** |
| CUDA BF16 | 1.17 ms | **0.67 ms** | **1.76x** |

关键观察：

1. **CPU 前向/反向已与 PyTorch 基本持平**（1.77 vs 1.75 / 2.34 vs 2.53 ms），
   总优势主要来自优化器（1.02 vs 3.34 ms）。
2. **CUDA 前向优势最大**（0.083 vs 0.296 ms），因为 Tape 没有 Python/dispatcher
   开销，且 CE 只做必要 kernel。
3. **内存**：Host 峰值 CPU 64 MB vs 830 MB（约 13x 低）；GPU 分配峰值 41 MB vs 71 MB；
   模型状态两边同为 38 MB。
4. **数值**：FP32 初始 loss 完全一致（5.9825），30 步最大偏差 1.2e-5；BF16 最大
   偏差 1.2e-3，来自不同舍入顺序的累积。

![基准图](../example/benchmark.png)

完整拆解与注意事项见 [基准报告](benchmark_report.md)。

---

## 14. 验证

运行 `tests/run_tests.sh` 即可复现（自动探测 OpenBLAS；有 GPU 时追加 CUDA 对齐）。覆盖：

- 基础/扩展算子 fw+bw 数值梯度检查；
- BF16 门控：低精度存储拒绝高精度算子；
- GLA/GDN/KDA/FCDA 前向/反向；
- flow/ranges、adaptor 组合、编译期 `static_graph` 与动态图一致性；
- Optimizer/CE/autocast/自定义 step 钩子/梯度累积；
- MoE dispatch + stack + grouped_linear + scatter 组合；
- 权重 bf16 缓存版本化；
- CUDA 对 CPU 的 loss/梯度对齐（同权重下 loss 一致，梯度最大误差 < 1e-7）；
- 自描述模型包：capture/save/load、参数自动分配、loss/梯度一致、targets 覆盖；
- PyTorch 互操作：C++ 训练的精简 GPT 导出 safetensors，PyTorch strict 加载并复现
  logits/loss/梯度（示例中 ~1e-6 / ~1e-8）；
- 工具集与 I/O：工厂/设备/CLI/范数/参数计数，safetensors 写入→读回一致。

---

## 15. 限制与路线图

- CUDA 后端尚未覆盖 norm/softmax/embedding/attention；这些算子会回退 CPU 并同步。
- 未使用 CUDA Graph；Windows WDDM 下 kernel launch 与 sync 仍是主要固定开销。
- GEMM 尚未使用 cuBLASLt 的 fused epilogue / tensor-core BF16；这是下一步最大的
  GPU 收益点。
- 线性注意力仍是逐时间步递推；chunked / WY 表示可进一步提升长序列吞吐。
- 优化器状态尚未做 checkpoint 序列化；多卡/分布式不在当前范围。
- CPU 侧依赖 OpenBLAS 才能达到文中数字；无 BLAS 时以可移植内核运行。
