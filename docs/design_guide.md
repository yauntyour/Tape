# Tape 设计指南

> 目标读者：维护 Tape 引擎、编写新算子或在 Tape 上搭建训练/推理流程的工程师。
> 本文描述当前实现（C++20、TensorN、OpenBLAS/OpenMP CPU 后端、nvcc 编译的 CUDA 内核
> + cudart/cuBLAS/cuBLASLt）的结构、关键决策与扩展方式。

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
5. **后端可插拔**。CPU 用 OpenBLAS + OpenMP；CUDA 内核在构建期由 nvcc 编译
   （`-DTAPE_ENABLE_CUDA=ON`）。没有 CUDA 工具链时 `ops/cuda_stub.hpp` 接管，
   构建与运行都回到纯 CPU（同一套 `cuda_be::Backend` 接口，`ok()==false`）。

架构总览：

![Tape 引擎架构](../example/architecture.png)

> 前端 -> 图核心 -> 调度器 -> 分发与精度 -> 后端；Engine Services 与执行流正交。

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

## 4. 张量流 DSL 与 C++20

### 4.1 Var 与 operator|

`Var<T>` 是 `(Tape*, Tensor*, key)` 的轻量句柄，同时建模一个元素 range：

```cpp
auto h1 = x | flow::linear("W1", "b1") | flow::silu;
```

`Var` 提供 `begin/end/span/mutable_span/shape/size`，所以可以直接接
`std::views::filter/transform/take`。`operator|` 只对带 `is_flow_adaptor` 标记的
类型启用，避免与 `std::views` 冲突。

#### Var 就是它的名字

`Var` 隐式转 `std::string`（按值，临时量安全）和 `std::string_view`（`Tape` 的
`tensor/grad/backward/var/set/has` 走 view），所以**凡是吃张量名的位置都可以直接写
`Var`**，不必写 `.key()`：

```cpp
auto h = x | flow::add(delta);      // 不是 fl::add(delta.key())
t.backward(loss);                   // 不是 t.backward(loss.key())
t.tensor(sample);                   // string_view 入口同样吃 Var
```

`key()` 仍在（返回 `const std::string&`，零拷贝），作为需要长存名字时的逃生口；
`operator std::string_view()` 指向 `Var` 内部的 key，**不要存下来**（临时 `Var` 在
整个表达式结束时销毁）。

一次要回读多个标量（如 step 末尾的 ce 与 aux）用 `t.scalars({a, b}, buf)`：CUDA 上把
所有 device→host 拷贝排进同一个 stream 再 `cudaStreamSynchronize` 一次，bias 式的一次
一 sync 没有了；无效的 `Var` 读出 0，缺项不用特判。

默认构造的 `Var` 不指向任何张量，`v.valid()`（或 `if (v)`）就是"没有张量"的判断，
因此可选输出不需要额外的 `empty()` 标志位。

#### 模块 = 可调用对象

构图代码里的"模块"（一组参数 + 一张子图）没有 `build(t, ...)` 这种形式：`Var` 已经
带着 `Tape`，模块直接重载 `operator()`，`build` / `build_step` 变成参数不同的重载：

```cpp
struct DecoderLayer {
    Out operator()(TVar x, int B, int L, std::string *S_last = nullptr) const;  // 整段序列
    Out operator()(TVar x, const std::string &S_in, std::string &S_out) const;   // 单 token
    // 主体：TVar delta = attn(rmsnorm(x, p + "norm.weight", eps), B, L, S_last);
};
```

`t` 通过 `x.tape()` 取得，模块之间不再传 tape；`flow::` 侧的组合接口（
`split_qkv / moa / fcda_state / fcda_step / heads_split / ...`）拿到的都是 `Var`，
模块代码里因此只剩 `|` 和函数调用，没有裸的 `make_*` 算子构造。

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

### 4.8 模块化：子 Tape、命名域与图合并

模型可以拆成多个**模块 Tape**：每个模块在共享图上拿到一个命名域，构建自己的子图，
算子按构建顺序并入同一份 `ops`/`order` —— 组合出来的模型在运行期就是**一个 Tape**
（一次 `forward()`、一次 `backward()`、一个 `Optimizer`），中间张量名带模块前缀，
排查时能直接看出是哪一层哪一块产生的。

```cpp
TVar moa_block(Tape<float> &t, TVar x) {          // 一个模块
    Tape<float>::Scope sc(t, "layers.0.moa");     // 命名域（RAII）
    auto h = x | flow::linear("...") | ...;       // 名字形如 layers.0.moa/lin#42
    return h;
}
Tape<float> sub = t.sub();                        // 同一张图的另一个句柄
```

需要先独立开发、单测、再拼进模型的模块，可以建在自己的 `Tape` 上，用
`merge(other, prefix, bind)` 折叠进来：算子按插入序重放，参数按值复制并保持参数
身份，激活重新分配，`bind` 把模块输入接到目标图里已有的张量上，返回「源名 → 新名」
映射。`tests/test9.cpp` 验证了三种建法（扁平 / 命名域 / merge）的数值与梯度逐位一致。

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

池本身是**全无锁**的（无 `std::mutex` / `condition_variable`）：

- **就绪队列**：Vyukov 有界 MPMC（每格一个 `seq` 原子），容量取 ≥ 算子数的 2 的幂。
  一批里 push 的总次数恰好等于算子数（每个算子只就绪一次），所以永远不会满，不需要
  回退路径。
- **发布/撤离**：调用者把 `Batch*` 存进 `current_` 后 `bump()`。每个 worker 先往自己的
  `hazard_` 槽登记"我正在用这个 batch"，再复查 `current_`（两侧 `seq_cst` 即 Dekker
  互斥）；调用者摘掉指针后等所有槽空才析构 `Batch`。
- **等待**：`std::atomic::wait/notify`（futex 语义，不占 CPU）；只有 `waiters_ != 0`
  时才真的发 notify，省掉系统调用。老标准库没有 `atomic_wait` 时退化为自旋。
- **调用者也参与执行**：省掉每次 worker→worker 的 futex 交接。实测链式图上比让调用者
  空等快 3 倍以上。参与期间与 worker 同权（`worker_flag() = true`），保持"op 只在
  `worker_flag` 为真的线程上跑"这个不变式 —— `hybrid_mu_` 的语义因此不变。
- **嵌套调用降级**：pool worker 内部再调 `run()` 会走串行路径（老实现靠条件变量，那里
  是直接死锁）。
- 并发 `run()` 用 `atomic_flag` 自旋串行化：一个池同一时刻只承载一个 batch。

反向使用**反向 DAG**：每个算子等待其所有消费者完成；梯度缓冲区按地址排序后
lock-all，避免死锁。这里的锁是**语义性**的（多 consumer 累加进同一梯度缓冲区），
所以保留 `std::mutex`：去锁就得逐元素原子浮点加，代价更大。

BF16 参数副本缓存（`prepare_inputs`）同样是无锁的：名字 → 槽位 的映射只在构图期
（`mark_param`）写、前向期只读；槽位内 `(tensor, version)` 用原子发布，热路径只是
两次 acquire load。换版本时旧副本由 `bump_weight_version` 在 step 之间统一回收
（此时没有 worker 在跑），所以并发读者不会踩到已释放的副本。

### 5.3 Hybrid：CUDA 异步 + OpenMP 协作

`Policy::Hybrid` 使用同一个数据流池，但：

- CUDA 算子只做「入队」，立即返回；设备流继续工作；
- CPU 算子进入 `hybrid_mu_` 临界区，把 `worker_flag()` 临时置为 false，使
  `omp_ok()` 为真，从而可以使用 OpenMP/BLAS；同一时刻只有一个 CPU 算子进入
  外部 OpenMP 区域，避免 libgomp 外来线程并发进入导致的死锁。

顺序链没有可重叠的分支，`Eager` 仍是最优；Hybrid 面向「GPU 分支 + CPU 分支」的图。

### 5.4 OpenMP / BLAS 协作与规模门槛

`ops/ops.hpp` 提供：

```cpp
inline bool& worker_flag();             // 线程局部：该线程是池 worker 吗？
inline bool  omp_ok();                  // !worker_flag() && 当前算子够大
inline bool  blas_ok(long long macs);   // !worker_flag() && macs >= 门槛
struct omp_work_scope { /* 设置当前算子的元素数 */ };
```

所有 `#pragma omp ... if (omp_ok())` 的内核在工作线程中自动退化为串行实现
（池本身已经提供算子级并行）；单线程 Tape 与 Hybrid 的 CPU 临界区保留 intra-op 并行。

**规模门槛**：一个并行区在 24 核上要 10~50 µs，`[64, 64]` 这种小张量的整个循环
只要 0.7 µs —— 无条件开区是净亏。实测（Ryzen 类 24 线程机，`d_model=64, B=4, L=16`）
一步训练：无条件开区 46.4 ms，加门槛后 25.9 ms（1.8x），而纯串行是 28.6 ms
（门槛比单纯关掉并行还好，因为大张量仍然并行）。

机制只有一个注入点：`Tape::forward_cpu` / `backward_one` 在调内核前用
`omp_work_scope(op_elems(o))` 把该算子的元素数（最大操作数大小）放进线程局部提示，
`omp_ok()` 据此决定是否开区。**在 dispatch 之外**（优化器、app 代码）提示是「无上限」，
`omp_ok()` 退化成原来的 `!worker_flag()`。

同类门槛也加在了 BLAS 选择上：`blas_ok(M*N*K)` 在 1M MACs 以下走自家 SIMD 路径
（OpenBLAS 对小 GEMM 的调用 + 线程组开销比计算本身还贵，与 §12 的 8 线程结论一致）。
两个门槛都可以用环境变量调：`TAPE_OMP_MIN=<元素数>`（默认 262144）、
`TAPE_BLAS_MIN=<MACs>`（默认 1<<20，`0` = 永远优先 BLAS）。

---

### 5.5 元操作与自动融合（可选，`ops/meta.hpp`）

默认关闭；`Tape::set_fusion(true)` 或 `TAPE_FUSE=1` 打开。打开后 `forward()` 先做一次
**图改写**，把可融的相邻算子折成融合算子，再执行改写后的图。

#### 5.5.1 元操作：把「算子之间的差异」抽出来

融合的难点不是写内核，而是**算子之间到底差在哪**。答案被收拢成一个封闭的元操作集合
（`meta::EW`，`ops/meta.hpp`）：每个元操作只提供三样东西

```text
trait<E>::f  (x, z, s)     值            s = 该元的运行期标量（k / lo / hi）
trait<E>::gx (x, y, z, s)  ∂y/∂x         y = 该元的输出（sigmoid/tanh 的导数要用）
trait<E>::gz (x, y, z, s)  ∂y/∂z         仅二元元（add/sub/mul/div/add_scale）
```

目前有 12 个：`scale / clamp / add / sub / mul / div / add_scale` 与
`relu / silu / sigmoid / tanh / gelu_tanh`。它们**委托给 `ops/elementwise.hpp` 里已有的
`ew::*_f` 仿函数**，所以数值同源——融合内核与未融合算子逐位一致是构造出来的，不是测出来的。

`f`/`gx` 是编译期内联的模板特化，因此每个 stage 的循环都是紧密可向量化的；
stage 的**序列**是运行期配置的（动态图只能在构图期发现它），但分派是
**每个 tile 一次**（`apply_dispatch` 的 switch 摊到 512 个元素上），不是逐元素。

#### 5.5.2 三个算子族共用同一套元操作

| 族 | kind | 形状 | 谁被吸收 |
|---|---|---|---|
| `gemm_epi` | `gemm_epi` | `linear/matmul` + epilogue stages | `linear → silu`、`linear → silu → add(residual)` |
| `ew_chain` | `ew_chain` | 2~3 个逐元素 stage | `silu → scale → clamp`、`mul(x,z) → silu → scale` |
| `ew_reduce` | `ew_reduce` | 逐元素 stage + `sum_all` | `silu → scale → sum_all` 整个损失头 |

三者都是**tile 内核**：一个 tile（`kTile = 512` 个 float，2 KB）在 stage 之间留在 L1，
所以 k 段链只读一次输入、写一次输出，而不是走 k 趟内存。`gemm_epi` 复用 `mm::linear_fw`
/ `mm::linear_bw` 做 GEMM 本体，epilogue 用同一套元操作生成。

#### 5.5.3 为什么改写是「透明」的

每个 stage 的输出都是融合算子的**真实输出张量**，梯度缓冲也照旧被填：

| 契约 | 效果 |
|---|---|
| 中间张量的值与舍入 | 内核按该 stage 的 BF16 契约复现（见下） |
| `t.tensor(mid)` | 与未融合逐位相同 |
| `t.grad(mid)` | 反向把 `dL/dmid` 累加进它自己的梯度缓冲，语义不变 |
| 最终输出的舍入 | 跟随最后一个 stage 的精度契约（`op::round_outputs`） |

**BF16 契约必须按「stage」而不是按「算子」记**：一个 BF16 标记的算子会舍入它的
**输入**（`prepare_inputs`）和**输出**（`forward_cpu` 的 round-after-fw），所以融合的
stage 内是「按自身标志舍入输入 → 计算 → 舍入输出」。这正是未融合的一对算子做的事，
也是中间张量能被逐位复现的原因。`op::round_inputs` / `round_outputs` + 元操作里的
`stage::round` 三者一起表达这条契约；`ExecContext::bf16` 把 tape 的运行期精度策略带进内核
（`meta::bf16_flag()`），因此 FP32 下不会误舍入。

`tests/fusion.cpp` 对三族各两个精度模式都断言：loss、中间激活、全部梯度 `max|Δ| == 0`。

#### 5.5.4 准入条件（保守，全部满足才融）

1. 用**函数指针**匹配（`a.fw == &mm::linear_fw<T>`、`ew::unary_fw<T, ew::silu_f<T>>`…），
   不看 `kind` 字符串——`make_*` 工厂不写 kind 而 `flow::` 会写；
2. 每段相邻、单消费者，链上的中间张量**消费者数 == 1**，且不在
   `param_names_` / `observed_names_` 里（`t.tensor/t.grad/t.var/t.set/mark_param` 会登记）；
3. 二元 stage 的第二个操作数必须全程是同一个张量，且它的 BF16 标记要与融合算子的
   `round_inputs` 一致（否则它的输入舍入无法复现）；
4. 链长 ≤ 3（`kMaxStages`），`gemm_epi` 的 epilogue ≤ 2 段；
5. `Device::CUDA` 时，每个 stage 必须是**设备端已实现**的元操作
   （`meta::cuda_stage`：scale/add/mul/silu/sigmoid/tanh/gelu_tanh）。这一条不是
   「CUDA 不支持融合」，而是「融合后必须和非融合走同一台设备」：如果某个 stage 在非融合
   图里是 host 回退（如 sub/div/relu/clamp 目前没有 CUDA 内核），把它塞进设备内核就会
   换一套数学（host `libm` vs device `__expf`），逐位一致就不成立了；
6. 非 `forward_replay_`。

被跳过的情形一律保持原图不变；融合幂等（融合后的 op 既不是生产者也不是元操作）。

#### 5.5.5 设备端实现（`ops/cuda_meta.cu`）与性能

三族在 CPU 与 CUDA 上都有内核，且两边都保持「fused ≡ unfused 逐位相等」。设备端有三条
硬约束，也正好是让融合真正变成正收益的三处调优：

1. **stage 数学逐字照搬非融合内核**（含**乘法结合序**：`silu_bw` 是 `(g*s)*(1+x-x*s)`，
   不是 `g*(s*(...))`；sigmoid 是 `(g*y)*(1-y)`）。差一个结合序就是 1 ULP。
2. **反向按需读操作数**：`scale`/`add` 的导数是常数，用不到 `x`/`y`。设备端 `tape_stage_back`
   是运行期 switch，编译器没法像 CPU 模板那样 DCE 掉多余读取——无条件读会让 3 段链的
   反向多 40% 读流量，直接把融合变成负收益（`tape_stage_needs` 位掩码按需加载）。
3. **反向按 k 展开**：`o[j]` / `S[j]` 这种运行期下标的局部数组在设备上会落到 local memory，
   实测把 3 段链的反向拖慢近一倍；改成 `k==3/2/1` 三分支后消失。
4. `gemm_epi` 的 epilogue 用 **2D grid**（列由 `blockIdx.x*blockDim.x+threadIdx.x` 给出），
   避免逐元素的 64 位 `i % cols` 取 bias。
5. `ew_reduce` 把**归约融进链内核**（`tape_launch_ew_reduce_fw`）：分块与累加顺序与
   `tape_sum_all_part_k` 完全一致（每块连续 chunk、线程跨步 double 累加、同样的树），
   所以结果逐位相同，但最后一段输出只读一次。块数上限也从 64 提到 1024——64 块时该内核
   只有约 20% 占用率，反而跑不过非融合。

**A/B 基准**：`tools/bench_fusion.cpp`（CPU 默认，`--gpu` 走设备，`--fw` 只测正向，
`--iters N`）。每个配置跑 5 轮取中位数，低于 1.00x 会打印 `REGRESSION` 并以非零退出。
当前实测（RTX 5060 Ti / 8 线程 CPU，bf16）：

| 配置 | CPU | GPU |
|---|---:|---:|
| `linear → silu` B=64 D=512 ×4 | 1.10x | 1.17x |
| `linear → silu` B=256 D=1024 ×4 | 1.00x（GEMM 主导） | 1.04x |
| `silu → scale → clamp` 512×512 | 1.23x | 1.07x |
| `silu → scale → clamp` 4096×1024 | 1.22x | 1.03x |
| `silu → scale → sum_all` 256K | 1.23x | 1.02x |
| `silu → scale → sum_all` 4M | 1.24x | 1.12x |

CPU 侧还有一处结构性差异：`ew_chain`/`ew_reduce` 的 CPU 内核按 **tile（2 KB）· stage 外层**
组织，switch 摊到 512 个元素上；设备端是一条线程走完整条链（值留在寄存器里）。

#### 5.5.6 使用位置与限制

- **`add()`/`model::load` 构建 → `forward()`**：融合生效（`Eager`/`Async`/`Hybrid` 都可）。
- **`run()` 直接构图**（`Eager` 策略下的 `x | flow::linear | flow::silu`）：算子已经边建边跑，
  只有随后再调 `forward()` 时才会融合重执行。要一次成型，用 `Policy::Async`
  （`run()` 只记录、`forward()` 才执行）。
- 归约目前只吸收 `sum_all`；`sum_axis`/`mean_rows` 需要「轴是不是最后一维」的判断，
  而改写发生在形状未知的构图期，`ew_reduce::red == 1` 已备好但未启用。
- 收益来自「少 k-1 趟内存访问 + 少 k-1 次算子调度」。GEMM 本体仍是同一个（BLAS 还是 BLAS），
  所以大 GEMM 配置下收益小、逐元素/小 batch 配置下收益大；GPU 侧还要靠 cuBLASLt epilogue。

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

### 9.1 MoA：两阶段专家混合（`ops/moa.hpp`）

`moe.hpp` 给的是"一算一散"的 MoE 骨架，专家选择由主机侧 dispatch 决定；
`moa.hpp` 则是把路由、混合与辅助损失整体做成**一个算子**的两阶段 MoA：

```text
up_logits   = x Wg^T + bg                       [N, E]
(a, up_i)   = topk(softmax(up_logits), K);  up_w = a / (sum a + eps)
h           = sum_k up_w[k] * swiglu(x; up_i[k])            [N, H]
down_logits = h Wd^T + bd + up_logits           (残差路由信号)
(b, down_i) = topk(softmax(down_logits), K); down_w = b / (sum b + eps)
delta       = sum_k down_w[k] * (h W_down[k]^T)             [N, D]
aux         = coef * [bal(up_scores) + bal(down_scores)]     [1]
```

```cpp
auto cfg = moa::moa_cfg{N, D, E, K, H, /*coef=*/0.5f * moe_coef};
auto [delta, aux] = flow::moa(x, {Wg, bg, Wd, bd, gu0, dn0, ...}, cfg);
```

- 输出 `delta` 与 `aux` 两个张量：`aux` 是 MoA 的负载均衡辅助损失，反向时按
  `bcfg->aux_scale` 缩放，与引擎里其它 aux loss 的语义一致；
- 反向是解析的：top-k 权重的归一化（含 eps 的除法）、两次 softmax、两个专家栈的
  上下投影与路由器权重梯度全部手写，不依赖 autograd；
- 与 `stack`/`grouped_linear`/`scatter` 组合相比，MoA 的专家选择在向**前向内部**
  完成，因此主机侧不需要 dispatch 表，router 权重也能拿到梯度。

### 9.2 层间路由原语（`ops/route.hpp`）

稀疏层间路由（每层执行一次、由序列级 router 排序）需要几个额外的形状：

| 算子 | 语义 | 反向 |
|---|---|---|
| `summary[B*L, D] -> [B, D]` | 整段序列的 latent（`mean` 或末位） | 平均回填 / 只回填末位 |
| `take_col[B, C] + idx -> [B, 1]` | 取每行被选中的那一列（选中权重） | 只累加被选列 |
| `row_scale[rows, D] * g[rows]` | 按序列门控整个序列的增量 | `dg[r] = Σ_d gout·x` |
| `scalar_scale x * s[1]` | 可学习分支缩放（参数梯度回传给 `s`） | `ds = Σ gout·x` |
| `router_balance scores[B, N] -> [1]` | `scale·Σ_j hw_j (mean_b s[b,j] − u_j)²` | `2·hw_j·(mean_j − u_j)/B`，`aux_scale` 生效 |

`flow` 侧的组合接口与 `flow::gather`/`flow::scatter` 写法一致：
`summary / take_col / row_scale / scalar_scale / router_balance /
split_qkv / moa / fcda / fcda_state / fcda_step`。

`split_qkv` 返回聚合体，三个输出用结构化绑定取：

```cpp
auto [q, k, v] = fl::split_qkv<T>(x);              // 1 输入 -> 3 输出
auto [o, S_last] = fl::fcda_state<T>(qh, kh, ...);  // 顺带导出末态
TVar y = fl::fcda_step<T>(qh, kh, ..., S_in, S_out, H, Dk, Dv, G);  // 单 token
```

多个输出/可选输出统一用「`Var` 默认构造 = 没有张量」表示，判断用 `v.valid()`（或
`if (v)`），不需要额外的 `empty()` 标志位；`v` 直接当名字用（见 §4.1）。

---

## 10. 线性注意力族

`ops/delta.hpp` 用统一 gated-delta 递推覆盖：

- GLA、Retention、DeltaNet、GDN、KDA；
- 递推状态 S 在每步更新，前向保存 snapshot，反向按时间逆序应用伴随；
- FCDA 是带流控/门控的变体，额外接收 b/w/alpha/s/gamma；
- 所有实现都提供解析反向，不依赖 autograd 或数值微分。

### 10.1 FCDA 与它的门构造

`make_fcda`（`flow::fcda`）实现 Flow-Controlled Delta Attention：

```text
P = α ⊙ S,  pred = κᵀP,  er = bᵀP
u = w + γ ⊙ s ⊙ (v − pred)
S ← (I − κbᵀ) P + κuᵀ,   o = qᵀS
```

输入的 b/w/α/s/γ 由模型侧的门投影给出，随后由

- `make_unit_norm_heads`：逐头 L2 单位化键（`‖κ‖ ≤ 1`，写入增益有界）；
- `make_expand_heads`：逐 token 的 β / γ 广播到每个头；
- `make_fcda_erase`（`flow::fcda_erase`）：
  `gain = γ·max_g s_g·‖κ‖²`、`β = min(β₀, 1.96 − gain)`、`b = β·κ/(‖κ‖+ε)`；
- `make_heads_split` / `make_heads_merge`：位置主序 `[B*L, H*D]` ↔ 头主序 `[B·H, L, D]`
  （FCDA / GLA / DeltaNet 等递推核都吃头主序，密排 kernel 吃位置主序）。

擦除方向必须平行于键（否则 `‖I−κbᵀ‖₂ > 1`，见 Model-Design/docs/FCDA.md §3.1），
因此 `b · κ = β‖κ‖²/(‖κ‖+ε) ≤ β`；`β` 被写入回路增益截顶后，
单步乘子 `1 − (β + γs‖κ‖²)` 落在 `(−1, 1)`，递推非扩张不需要额外的谱范数投影。


`ops/attention.hpp` 另外提供两个 ELU+1（`phi(x) = elu(x) + 1`）核注意力：

- `make_linear_attn`：单头，显式 O(L²) 因果收缩，梯度按解析式直接求；
- `make_linear_attn_heads`（`flow::linear_attn_heads`）：**分头 + 分块前缀**，
  与 dense MHA 同布局（`[B*L, H*Dk]`），`chunk` 控制前缀块大小。它保留了参考
  实现（MetaModel `LinearAttention`）的分母形式——块内用 `(Σq)·(Σk)`、跨块用
  `q·(Σk)` 点积——以便逐位复现该模型；`Dk == 1` 时两者等价，可与精确前缀注意力
  对齐（`tests/test9.cpp` 即用这一点做语义校验）。
- 反向按时间序做两遍前缀/一遍逆序前缀：`dphi(q)` 用正向前缀，`dphi(k)`/`dphi(v)`
  用逆序前缀（含 `s = t` 对角项）。

这些算子与 dense MHA 共享 `flow` 接口，可以按层替换。

---

## 11. 原生 CUDA 后端（摘要）

完整细节见 [cuda_backend.md](cuda_backend.md)。设计要点：

- **构建期编译**：`-DTAPE_ENABLE_CUDA=ON` 时 `enable_language(CUDA)`，`ops/cuda_kernels.cu`
  / `cuda_ops.cu` / `cuda_ops2.cu` / `cuda_vision.cu` 由 nvcc 编成静态库，宿主蓝图链接
  `CUDA::cudart` / `CUDA::cublas` / `CUDA::cublasLt`（`TAPE_HAS_CUDA=1`）。Windows 上
  nvcc 需要 MSVC 宿主，所以 GPU 构建走 `cmake + MSVC`，CPU-only 仍可在 MinGW/g++ 上跑。
- **设备镜像**：按 `(tape, namespace, name)` 缓存；namespace 区分 `t/` 张量、`g/` 梯度、
  `w/` bf16 权重、`r/` 舍入 scratch、`m/`/`v/` 优化器状态、`ce/` CE 辅助缓冲、`idx/`
  索引/目标、`rb/` router-balance 统计。容量按 key 单调增长并复用。
- **单流有序**：内核、cuBLAS/cuBLASLt、H2D/D2H、memset 全部在同一条非阻塞流上；所有
  memset 必须是 **async** 版本，否则默认流与自定义流不保序（曾导致首步梯度被清零）。
- **BF16 一致**：有效输入/权重舍入、FP32 GEMM、输出舍入；参数舍入缓存按
  `weight_version` 失效。
- **CUDA Graph + PDL**：反向图按签名捕获成 `cudaGraphExec_t` 回放（`TAPE_CUDA_GRAPH=0`
  关闭，缓存上限 `TAPE_CUDA_GRAPH_CACHE_CAP`），回放前校验设备指针与分配代数；连续内核
  之间可用 PDL（`ops/cuda_pdl.cuh`，`sm_90+` 才有实际收益）。
- **按需回拷**：host 读取（`tensor()`/`grad()`/CPU 回退算子）触发同步与 D2H；
  训练热路径不做逐参数 D2H。
- **支持范围**：30 多个 `kind`（`linear`/`matmul`/`bias_add`/`add`/`silu`/`gelu*`/
  `layernorm`/`rmsnorm`/`embedding`/`gather`/`scatter`/`ce_head`/`linear_ce`/`softmax`/
  `mha`/`vision_*`/`fcda`/`moa`…，完整清单见 [cuda_backend.md](cuda_backend.md) §9）；
  不在清单里的算子自动回退 CPU。CPU 算子写回后会使对应设备镜像失效，避免混合图读到旧值。
  `Tape::cuda_covers_all_ops()` 可在建模后核对，`MM_OPSTATS=1` 可统计回退情况。

构建期 / 运行期依赖：

```text
nvcc + CUDA Toolkit（头文件与库）  构建期，仅 -DTAPE_ENABLE_CUDA=ON
cudart64_*.dll                   运行期（CUDA::cudart）
cublas64_*.dll、cublasLt64_*.dll 运行期（CUDA::cublas / CUDA::cublasLt）
nvcuda.dll                       显卡驱动
```

---

## 12. CPU 后端优化

- **GEMM**：检测到 `cblas.h` 时，`linear/matmul/CE` 的 FP32 路径直接调用
  `cblas_sgemm`；否则使用内置的缓存分块 SIMD 内核（`mm::simd::*`）。
  目前只有 `ops/matmul.hpp`、`ops/loss.hpp`、`ops/vision.hpp`（`vision_patch_embed`
  投影的三条 GEMM）带 `TAPE_HAS_OPENBLAS` 分支：`gelu/layernorm/reshape/rope/
  pos_embed` 是逐元素、归约或 gather 类算子，BLAS 没有对应原语；`mha` 的 QKᵀ/PV
  虽是 GEMM，但每头很小，且下面的 serialized GEMM 锁会让按 head 的并发串行化。
  探测分外两半（库 + 头文件），`-DTAPE_REQUIRE_BLAS=ON` 把"少一半"变成配置期报错，
  免得静默退回便携内核。
- **CE**：前向/反向的 dot 使用 `omp simd reduction`；反向 `dW` 按词表行并行；
  批量 logits 路径使用 BLAS。
- **优化器**：AdamW 使用 `parallel for simd`，`sqrtf` 允许在 `-fno-math-errno` 下
  向量化；全局 clip 仍未走设备归约。
- **线程策略**：`Tape::set_cpu_threads(n)` 同时设置 OpenMP 与 OpenBLAS；顺序模型下
  8 线程是当前硬件的最佳点（OpenBLAS 对非常小的 GEMM 在 12/24 线程会出现调度反效果）。
  这个设置是进程级的，且**只在数值真的变化时**才调 `openblas_set_num_threads`
  （`openblas_get_num_threads()` 先查后设，外面加锁）：在别的线程还在 GEMM 里时改线程数
  会让 OpenBLAS 释放它正在用的池缓冲。
- **BLAS 并发**：OpenBLAS 若按 `USE_THREAD=OFF` / `USE_LOCKING=OFF` 构建（vcpkg 的
  Windows 端口就是这样），库内部没有任何锁，多个线程同时进 `cblas_sgemm` 会互相覆盖
  内存池，表现为「偶尔某一个 rank 的 loss 突然不对」。所以所有 FP32 GEMM 都走
  `mm::sgemm_serialized`（进程级 mutex）；单线程训练不受影响，数据并行的 rank 线程之间
  会串行调用 BLAS。换成带锁的 OpenBLAS/MKL 时用 `TAPE_BLAS_LOCK=0` 关掉锁。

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
- MoA：前向对独立 host 参考实现（含 aux 平衡项）逐元素一致，全部输入/权重的解析梯度
  与数值梯度一致；
- 分头 ELU+1 线性注意力：梯度检查、因果性（改 `v_t` 不影响 `s < t`）、`Dk == 1` 时与
  精确前缀注意力一致；
- 路由原语：summary / take_col / row_scale / scalar_scale / router_balance 的数值与梯度；
- 权重 bf16 缓存版本化；
- CUDA 对 CPU 的 loss/梯度对齐（同权重下 loss 一致，梯度最大误差 < 1e-7）；
- 自描述模型包：capture/save/load、参数自动分配、loss/梯度一致、targets 覆盖；
- PyTorch 互操作：C++ 训练的精简 GPT 导出 safetensors，PyTorch strict 加载并复现
  logits/loss/梯度（示例中 ~1e-6 / ~1e-8）；
- 工具集与 I/O：工厂/设备/CLI/范数/参数计数，safetensors 写入→读回一致。

三套构建（见 [文档索引](README.md) 的构建矩阵）跑同一组用例：Windows + MSVC + nvcc +
vcpkg OpenBLAS（`ctest` 17/17，含真实 GPU 对齐）、Windows + MinGW g++ 的
`tests/run_tests.sh`（15/15）、WSL2 Arch Linux + GCC 16.2.1 无 OpenBLAS（`ctest` 15/15，
走便携分块 SIMD GEMM）。
- FCDA：首 token 闭式解（`o = (q·κ)(w + γ s v)`）、八路输入梯度检查、因果性
  （改 `v_t` 不移动 `s < t`）、擦除不变量 `b·κ = min(β, 1.96−gain)·‖κ‖²/(‖κ‖+ε)`；
  `heads_split/heads_merge` 往返一致性与梯度、`unit_norm_heads` 的 `‖y‖² = 1`。

---

## 15. 限制与路线图

- CUDA 后端覆盖 30 多个算子（完整清单见 [cuda_backend.md](cuda_backend.md) §9）；线性注意力
  族、部分组合算子仍回退 CPU 并同步。
- CUDA Graph 与 cuBLASLt 已在用（`TAPE_CUDA_GRAPH=0` 可关）；剩下最大的 GPU 收益点是
  BF16 tensor-core GEMM（`cublasGemmEx` + `CUDA_R_16BF`）与 cuBLASLt 的 fused epilogue /
  split-K。`linear` 目前是 GEMM + `bias_add` + `round_bf16` 三次 launch，用
  `CUBLASLT_MATMUL_DESC_EPILOGUE` 可以收成一次；`ops/meta.hpp`（§5.5）的三族融合算子
  `gemm_epi` / `ew_chain` / `ew_reduce` 已经带上设备内核（`ops/cuda_meta.cu`），
  `linear → silu` 在 GPU 上已从 4 次 launch 降到 2 次（cuBLASLt GEMM + 一次 epilogue pass）。
- MHA 的 CUDA 内核是正确性优先的在线 softmax 实现，长序列解码还缺 flash-attention 快路径。
- 线性注意力仍是逐时间步递推；chunked / WY 表示可进一步提升长序列吞吐。
- 优化器状态尚未做 checkpoint 序列化；多卡/分布式不在当前范围。
- CPU 侧依赖 OpenBLAS 才能达到文中数字；无 BLAS 时以可移植内核运行
  （Windows 上 vcpkg 的 OpenBLAS 还受 `USE_THREAD=OFF` 影响，见 §12）。
