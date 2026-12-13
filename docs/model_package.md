# 自描述模型包：从权重映射到计算图

> 对应实现：[`Tape.hpp`](../Tape.hpp) 中的 `Tape::model` 命名空间；验证：[`tests/model_package.cpp`](../tests/model_package.cpp)。

## 1. 问题：图与权重各说各话

当前的训练代码长这样：

```cpp
auto build = [&]() {
    t.clear_ops();
    auto x  = t.input("x", X);
    auto h1 = x  | flow::linear("W1", "b1") | flow::silu;
    auto h2 = h1 | flow::linear("W2", "b2") | flow::silu;
    return flow::ce_head<float>(h2, t.var("W3"), tgt, 1024);
};
```

权重文件只存 `name/shape/data`，所以：

- 层拓扑、参数名、bias 是否存在、norm 的 eps、CE 的 chunk/targets 都只存在于 C++ 里；
- 同一个模型要发布/复现时，必须同时提供代码和权重；
- 参数名在构图处、`opt.add` 处、权重文件里各写一遍，容易漂移；
- 想「加载一个权重就得到图」是不可能的。

你的直觉是对的：**自描述权重/模型包**能消除这种重复。

---

## 2. 但不要让「权重文件」成为训练代码的唯一真相

「权重里带算子信息，直接映射成图」有两种极端：

1. **纯文件驱动**：图完全由文件里的字符串描述，C++ 只做解释器。
   - 优点：发布/推理简单，无需重编译。
   - 代价：图层是 stringly-typed；自定义融合算子、编译期 `static_graph`、
     类型约束、调试断点都会变弱；文件与代码版本容易漂移。
2. **纯代码驱动**（当前）：图在 C++ 中，权重只是参数。
   - 优点：类型安全、可调试、可做编译期检查。
   - 代价：发布/复现必须带代码；参数名重复。

推荐的是中间路线：**双层设计**。

```text
┌──────────────────────────────┐
│ 1. 类型安全的 C++ 构图层      │  DSL / static_graph / 自定义 op
│    authoring & training      │
└──────────────┬───────────────┘
               │ capture()
┌──────────────▼───────────────┐
│ 2. 自描述模型包 (.tpkg)       │  tensor manifest + layer graph + attrs
│    distribution / rebuild    │  load() -> 自动分配参数 + 重建图
└──────────────────────────────┘
```

- 训练/研究仍然写 DSL：类型安全、可组合、可写自定义算子。
- 发布/复现/推理用模型包：`load()` 自动分配参数并重建图，调用方不再硬编码
  `W1/b1`。
- 两者由 `capture()` 保证一致；模型包不是「另一套图」，而是同一张图的序列化。

---

## 3. 用法

### 3.1 导出（作者仍用 DSL）

```cpp
TT t;
// ... opt.add / flow 构图 ...
auto loss = flow::ce_head<float>(h2, t.var("W3"), targets, 1024);
t.tensor(loss.key());            // 前向已执行，形状/参数就绪

tp::model::save("mlp.tpkg", t);  // 参数 + 图 + CE targets 一起写入
```

### 3.2 加载（不再出现参数名）

```cpp
TT t;
auto model = tp::model::load<float>("mlp.tpkg", t);  // 自动分配 5 个参数
model.set_input("x", X);
auto loss = model.forward();                          // 执行重建后的图

TT::Optimizer opt(t, /*bf16=*/true);
model.attach(opt);                                    // 参数共享存储，不复制
opt.backward(loss.key());
opt.step(1e-3f);
```

- `model.params()` 返回参数名列表；
- `model.loss_name()` 返回包中记录的 loss 张量；
- `model.var("h1")` 可拿任意中间张量；
- `load` 可以接收 `targets_override`，用于训练时换 batch 的标签：

```cpp
std::vector<int64_t> batch_targets = ...;
auto model = tp::model::load<float>("mlp.tpkg", t, &batch_targets);
```

> 目前 CE Head 的 targets 是 op 属性而不是张量输入；包中存一份作为默认值，
> 训练批次用 override。更彻底的方案是让 `ce_head` 接受运行时 targets 张量，
> 见「后续」。

---

## 4. 包格式

二进制、小端、无第三方依赖（不需要 JSON 库）：

```text
magic "TAPEMDL1"
u32 version = 1
meta:    [key, value] * n        // format/version/dtype/loss/arch...
tensors: [name, dtype(u8), flags(u8), rank, dims..., count, f32 data...] * n
         flags bit0 = parameter
layers:  [type, name, inputs, outputs, attrs, has_targets, i64 targets...] * n
```

- **tensors** 是自动分配的依据：`load` 读取 shape 后直接构造 `Tensor<float>`，
  参数打上 `mark_param`，不需要手写 `opt.add(W1)`。
- **layers** 是重建图的依据：`type` 对应 `op<T>::kind`，`in/out` 是张量名，
  `attrs` 存 eps/one_plus/causal/axes/E/nmax/chunk 等。
- **targets** 是 CE Head 的默认标签；训练时可以 override。
- 目前只支持 `float32` 权重；dtype 字段为后续 BF16/FP16 预留。

导出时只保存**参数**（`tape.is_param(name)`），激活不落盘；加载时由层重新产生。
非参数常量（固定 mask 等）目前需要用户自行重新注入，这是有意的边界。

---

## 5. 支持的层类型

`Tape::model::detail::build_layer` 目前覆盖：

| 类别 | 类型 |
|---|---|
| 代数 | `linear`（含/不含 bias）、`matmul`、`bias_add`、`scale`、`clamp` |
| 激活 | `silu`、`relu`、`leaky`、`elu`、`phi`、`sigmoid`、`tanh`、`gelu`、`gelu_tanh` |
| 归一化 | `rmsnorm`、`layernorm`（含/不含 beta）、`l2norm` |
| 注意力/softmax | `softmax`（causal attr） |
| 形状 | `transpose`、`permute`（axes attr） |
| MoE | `stack`、`grouped_linear`（E/nmax attr） |
| 损失 | `ce_head`（chunk + targets） |
| 逐元素二元 | `add`、`sub`、`mul`、`div` |

不在表中的类型在 `load` 时会**显式失败**并给出层名，而不是静默构造错图。
`capture` 会保留未知类型（便于前向兼容），但当前加载器不支持。

扩展方式：在 `detail::build_layer` 增加一个分支，并在对应 factory 设置
`o.kind`。如果类型很多，可以进一步做成注册表：

```cpp
registry["linear"] = [](Tape<float>&, const LayerDesc&) { ... };
```

---

## 6. 内存与自动分配

- `load` 按 manifest 的 shape 为每个参数分配 `Tensor<float>` 并填充数据；
  这是「自动分配权重内存」。
- `attach(opt)` 用 `shallow_copy` 把参数交给优化器，master 与 tape 张量共享
  同一块存储，**不复制权重**。
- 当前是「一 tensor 一 allocation」。如果要做单一大 arena + 零拷贝视图，需要
  TensorN 支持非拥有外部 buffer 的 view；这是后续优化项。
- CUDA 模式下，`load` 只分配 host 张量；首次前向时 `ops/cuda.hpp` 再懒加载设备
  镜像，不会在加载阶段占用显存。

---

## 7. 训练状态该放哪

模型包只应该放「结构 + 参数 + 结构相关常量」：

| 内容 | 放在模型包？ | 原因 |
|---|---|---|
| 层拓扑、参数 shape、bias 存在性 | ✅ | 重建图必需 |
| norm eps / causal / chunk 等结构属性 | ✅ | 影响图语义 |
| CE 默认 targets | ✅（可 override） | 评估/示例方便；训练批次应 override |
| Adam m/v、step、lr、RNG | ❌ | 属于训练 checkpoint，不是模型定义 |
| 优化器算法/超参 | ❌（可另存 config） | 可从训练配置复现 |

建议后续把「模型包（`.tpkg`）」与「训练检查点（optimizer state + step + RNG）」
分开；`Optimizer::sync` 已经能把设备侧状态回拷到 host，便于后续序列化。

---

## 8. 局限与后续

1. **CE targets 仍是 op 属性**：更干净的做法是让 `ce_head` 接收 targets 张量
   （或 `int64` 输入张量），这样 targets 不进入权重包，训练/推理一致。
2. **只保存参数**：固定常量、RoPE 表、mask 等非参数常量需要另行注入。
3. **注册表化**：当前是 `if/else` 构建器；层类型增多后应改为注册表 + 版本化。
4. **dtype**：目前 f32；字段已预留，BF16/FP16 包需要 dtype + 数据转换。
5. **Arena/零拷贝**：需要 TensorN 的非拥有 view；当前是逐 tensor 分配。
6. **未知层**：`load` 显式报错；发布方与加载方的版本需要一起管理。
7. **图优化**：模型包加载后仍可做常量折叠/算子融合；目前没有单独的优化 pass。
8. **与 safetensors 的分工**：模型包是“图 + 参数 + targets”的容器，不是
   weights-only 格式；纯权重交换/发布请用 `Tape::io`（TensorN/core/HF
   safetensors）。后续可以把模型包的张量段也换成 safetensors。

---

## 9. 验证

`tests/model_package.cpp`：

- 用 DSL 构造 2 层 MLP + CE Head，5 个参数；
- `save` → 新 `Tape` `load` → 自动分配参数；
- 同输入下 loss 完全一致；
- `attach` 优化器后反向梯度与原图逐元素一致；
- 重新 `capture` 加载后的图，层/参数数量一致；
- `targets_override` 能改变 loss。

运行：

```bash
tests/run_tests.sh      # 包含 model_package
```
