# Tape 原生 CUDA 后端设计

> **现状说明（先看这段）**：本文多数章节描述的是「运行时加载 `nvcuda`/NVRTC/cuBLAS」的
> 旧实现。当前代码已改为 **静态链接**：内核在 `ops/cuda_kernels.cu` / `cuda_ops.cu` /
> `cuda_ops2.cu` / `cuda_vision.cu` 中由 nvcc 编译，宿主侧 `ops/cuda.hpp` 直接链接
> `cudart` 与 `cuBLAS/cuBLASLt`（`-DTAPE_ENABLE_CUDA=ON` / `-DTAPE_HAS_CUDA=1`）。
> 设备镜像、流序、BF16 语义、CUDA Graph/PDL、Hybrid 调度等**设计**部分仍然适用；
> 第 1 节「为什么不用 nvcc」与第 2.3 节「NVRTC 编译」已过时。
>
> 没有 CUDA 工具链时，`ops/ops.hpp` 会改用惰性的 `ops/cuda_stub.hpp`：同一套
> `Tape::cuda_be::Backend` 接口、`ok()==false`、全部算子走 CPU，构建不需要 CUDA SDK。
> 新增的视觉/文本算子（`gelu`/`layernorm`/`mha`/`reshape`/`vision_*`）的内核与分发见
> [文本与多模态](text_multimodal.md)。
>
> **数值开关**：`TAPE_TF32=1` 才让 `cublasGemmEx` 走 `CUBLAS_COMPUTE_32F_FAST_TF32`
> （默认 `CUBLAS_COMPUTE_32F`）。TF32 只有 10 位尾数，与 CPU 的差距会从 ~1e-7 变成
> ~1e-3，而 `tests/cuda_parity.cpp` / `tests/linear_ce.cpp` 的阈值是按 FP32 GEMM 定的；
> 更重要的是 TF32 用不用取决于 cuBLAS 对形状/架构的启发式，同一份代码在不同显卡上
> 结果会不一样。`TAPE_CUDA_GRAPH=0` 关闭 CUDA Graph 捕获。
>
> 误差来源（`tools/tf32_probe.cpp`，`y = x·Wᵀ`，M=8/K=24/N=32）：
>
> ```text
> TF32 关 : GPU vs CPU fp32        maxrel = 1.19e-07      # 只剩累加顺序差
> TF32 开 : GPU vs CPU fp32        maxrel = 3.17e-04
> TF32 开 : GPU vs CPU tf32-round  maxrel = 1.03e-07      # 软件模拟「操作数舍入到 10 位尾数」
> ```
>
> 误差**全部来自操作数的尾数截断**：TF32 把每个 FP32 输入舍入到 10 位尾数（单个操作数
> 相对误差 ≤ 2^-11 = 4.88e-4），乘积和累加仍是 FP32。K 项点积的舍入误差近似独立抵消，
> 实测 ~3e-4；到整图（`linear → silu → ce_head`）上，logits 的 3e-4 经 log-sum-exp
> 传到 loss 约 1e-5 相对（3.55 的 loss 上绝对 3.5e-5），梯度约 1e-4 相对 —— 这就是
> `tests/cuda_parity.cpp`（loss < 2e-5）与 `tests/linear_ce.cpp`（|dloss| < 2e-5）在
> TF32 打开时超阈值的原因。开 `TAPE_TF32=1` 请按这个量级重定阈值。

实现文件：[`ops/cuda.hpp`](../ops/cuda.hpp)。

本文说明它如何维护设备镜像、保证流序与 BF16 语义，以及当前覆盖范围。

---

## 1. 为什么不用 nvcc

Windows 上 nvcc 只支持 MSVC 作为宿主编译器；Tape 使用 C++26（`consteval`、
固定字符串模板参数等），当前工具链是 MinGW g++ 16.2。二者 ABI 不兼容，混编不可行。

> **更新**：仓库现在有两条构建路线——MinGW/g++ 的 CPU-only 构建，和
> `cmake + MSVC + nvcc` 的完整构建（`-DTAPE_ENABLE_CUDA=ON`，`ops/*.cu` 由 nvcc 编译后
> 与 cudart/cuBLAS 静态链接，`ctest` 会跑 `cuda_parity`/`linear_ce` 的真实 GPU 对齐）。
> 下面「运行时加载 + NVRTC」的描述保留作历史设计记录。

因此后端选择：

```text
宿主编译：g++ -std=c++26（无 CUDA 头文件）
运行时加载：nvcuda.dll（Driver API）
内核编译：NVRTC（CUDA C 源码 -> PTX）
GEMM：cuBLAS（cublasSgemm_v2）
```

好处：

- 同一份可执行文件在没有 CUDA 的机器上仍可运行（`set_device(CPU)`）；
- 不需要构建期 `enable_language(CUDA)`；
- 内核源码与宿主代码解耦，升级/调试只影响 `ops/cuda.hpp`。

代价：

- 首次初始化需要 NVRTC 编译（本机约数百毫秒，之后无感）；
- 需要 CUDA Toolkit 的 `nvrtc64_*.dll` 与 `cublas64_*.dll` 在可搜索路径中。

---

## 2. 初始化与动态加载

### 2.1 DLL 搜索

| 组件 | 候选 |
|---|---|
| Driver | `nvcuda.dll`（Linux: `libcuda.so.1`） |
| NVRTC | `nvrtc64_134_0.dll`、`nvrtc64_130_0.dll`、`nvrtc64_120_0.dll`、`nvrtc.dll`、`libnvrtc.so*` |
| cuBLAS | `cublas64_13.dll`、`cublas64_12.dll`、`cublas64_11.dll`、`libcublas.so*` |

搜索顺序：

1. 直接按 DLL 名加载（依赖 `PATH`）；
2. `TAPE_CUDA_DIR`、`CUDA_PATH`、`CUDA_HOME`；
3. 常见根目录 `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA`、`D:/x64/CUDA Kit`，
   并在其子目录（如 `CUDA134`）下查 `bin/x64`、`bin`。

```bash
# 不在 PATH 时
export TAPE_CUDA_DIR="/d/x64/CUDA Kit/CUDA134"
export PATH="$TAPE_CUDA_DIR/bin/x64:$PATH"
```

### 2.2 上下文与流

```text
cuInit(0)
cuDeviceGet(dev, 0)
cuDeviceGetAttribute(major/minor)   // 75/76 -> compute capability
cuCtxCreate(ctx, 0, dev)
cuCtxSetCurrent(ctx)                // 每次加锁入口再设一次（工作线程）
cuStreamCreate(stream, NON_BLOCKING)
cublasCreate(handle)
cublasSetStream(handle, stream)
```

### 2.3 NVRTC 编译

内嵌源码包含：

- `tape_round_bf16` / `tape_round_copy`：bf16 RNE 舍入；
- `tape_silu_fw/bw`、`tape_bias_add`、`tape_bias_db`、`tape_add`；
- `tape_ce_rows`：逐行 max/sum + NLL；
- `tape_dlogits`：`(softmax - onehot) * scale * gout`；
- `tape_adamw`；
- `tape_fill`。

编译选项：

```text
--std=c++17
--gpu-architecture=compute_<major><minor>   // 本机 compute_120
--fmad=true
```

得到 PTX 后 `cuModuleLoadData`，再 `cuModuleGetFunction` 取所有入口。

---

## 3. 设备镜像

host 张量仍然是 TensorN 的 `std::vector<float>`。后端为每个逻辑张量维护：

```cpp
struct DevEntry {
    CUdeviceptr d;      // 设备地址
    size_t bytes;
    bool dev;           // 设备数据有效
    bool host;          // host 数据有效
    bool rounded;       // 值已经是 bf16 舍入后的数值
};
```

键由 `(tape 指针, namespace, name)` 组成，避免多个 Tape 实例互相污染：

| namespace | 用途 |
|---|---|
| `t/` | 图张量（参数/激活/输入） |
| `g/` | 梯度缓冲区 |
| `w/` | 参数的 bf16 舍入缓存（按 `weight_version` 失效） |
| `r/` | 非参数输入的 bf16 舍入 scratch |
| `m/`, `v/` | Adam 一阶/二阶矩 |
| `ce/` | CE Head 的 logits/lse/work/targets |

### 3.1 传输规则

- `upload(key, host)`：若设备无效，`cuMemcpyHtoDAsync` 到流上；标记 dev/host 有效。
- `download(key, host)`：若设备有效且 host 无效，`cuMemcpyDtoHAsync` + `cuStreamSynchronize`。
- `wrote(key, rounded)`：内核写完后标记设备有效、host 失效。
- `invalidate(key)`：host 被外部修改（`Tape::set`）时使设备副本失效。
- `release(tape)`：析构时按前缀释放该 Tape 的全部设备缓冲。

`Tape::tensor()` / `Tape::grad()` 在 CUDA 模式下会先 `download`，因此用户读到的
始终是当前值；内部热路径不经过这两个入口。

### 3.2 输出分配

内核输出不经过 `upload`（避免把未初始化的 host 内容传上去）：

```cpp
DevEntry& y = slot(key("t/", out_name), bytes); // 仅确保容量
gemm(..., y.d);
wrote(key, bf16);
```

`slot` 只在容量变化时 `cuMemFree + cuMemAlloc`；同名激活在重建图时会复用缓冲。

---

## 4. 单流有序与那次竞态

所有操作都在同一条非阻塞 `stream_` 上：

- 自定义内核：`cuLaunchKernel(..., stream_, ...)`
- cuBLAS：`cublasSetStream(handle, stream_)`
- H2D/D2H：`cuMemcpy*Async(..., stream_)`
- 清零/seed：`cuMemsetD32Async(..., stream_)`

**关键坑**：最初使用同步版 `cuMemsetD32`。它没有显式 stream，语义上与默认流关联；
而非阻塞自定义流不会与默认流自动保序。结果是 `begin_backward` 的零化/seed 可能在
反向 GEMM **之后**执行，导致第一步梯度被清零、loss 一步滞后。

修复：全部改为 `cuMemsetD32Async`（CUDA 12+ 提供 `_v2` 后缀）并显式传入 `stream_`；
targets 的 H2D 也改为同流异步拷贝。修复后首步 loss/梯度与 CPU 完全对齐。

经验：**任何没有 stream 参数的 CUDA 调用都要怀疑它与自定义流的顺序关系。**

---

## 5. 算子映射与行/列主序

cuBLAS 是列主序。Tape 的张量是行主序；以下公式是实际使用的映射（`M×K` 乘
`K×N`，C 行主序）：

### 5.1 linear 前向 `Y = X·Wᵀ + b`

`X[M,K]`、`W[N,K]`、`Y[M,N]`：

```text
cublasSgemm(OP_T, OP_N,
            N, M, K,
            W, lda=K, X, ldb=K,
            beta=0, Y, ldc=N)
```

bias 由 `tape_bias_add` 在 `Y` 上原地完成（`y += b[col]`）。

### 5.2 linear 反向

```text
dX[M,K] = dY[M,N] · W[N,K]
cublasSgemm(OP_N, OP_N, K, M, N, W, K, dY, N, beta=1, dX, K)

dW[N,K] = dYᵀ · X
cublasSgemm(OP_N, OP_T, K, N, M, X, K, dY, N, beta=1, dW, K)

db[n] = Σ_m dY[m,n]                 // tape_bias_db
```

`linear` 的 dX/dW 都使用前向的有效输入（BF16 模式下是舍入后的 x/W）。

### 5.3 CE Head

```text
logits[N,V] = H[N,D] · W[V,D]ᵀ
cublasSgemm(OP_T, OP_N, V, N, D, W, D, H, D, 0, logits, V)

dH[N,D] += P[N,V] · W[V,D]
cublasSgemm(OP_N, OP_N, D, N, V, W, D, P, V, 1, dH, D)

dW[V,D] += Pᵀ · H
cublasSgemm(OP_N, OP_T, D, V, N, H, D, P, V, 1, dW, D)
```

`P` 由 `tape_dlogits` 生成，`scale = ce_scale / N`，并乘上 loss 的 `gout`（seed）。

### 5.4 matmul

`C = A·B`（`A[M,K]`, `B[K,N]`）以及反向 `dA = dC·Bᵀ`、`dB = Aᵀ·dC` 使用同样的
列主序映射；见 `Backend::forward/backward` 中 `kind=="matmul"` 分支。

---

## 6. BF16 语义

CPU autocast 的约定：

- 有效输入/权重舍入为 bf16 数值（仍是 FP32 存储）；
- GEMM 用 FP32 累加；
- 输出再舍入为 bf16 数值；
- 梯度/主权重保持 FP32。

CUDA 后端严格复刻：

1. `eff(tp, op, i, bf16)`：
   - 参数：查 `w/` 缓存；版本不匹配则用 `tape_round_copy` 从原权重生成；
   - 已经是 bf16 数值的激活（`rounded=true`）直接使用；
   - 其他非参数输入：生成 `r/` scratch。
2. GEMM 用 FP32 `cublasSgemm`（数据是舍入后的 FP32 值）。
3. BF16 算子输出后调用 `tape_round_bf16`，并标记 `rounded=true`。
4. AdamW 更新后清空 `w/` 缓存条目（`wver_.erase`），下次前向重新舍入。

舍入公式与 `TensorN::bfloat16` 一致（RNE）：

```cuda
unsigned u = __float_as_uint(x);
u += ((u >> 16) & 1u) + 0x7FFFu;
y = __uint_as_float(u & 0xFFFF0000u);
```

> 目前 BF16 只是「数值语义」对齐，GEMM 仍走 FP32 tensor core/FP32 流水；真正的
> BF16 tensor-core GEMM（`cublasGemmEx` + `CUDA_R_16BF`）是后续优化项。

---

## 7. 优化器

`Optimizer::step_adamw` 在 `tape_.cuda_ready()` 时：

1. 需要时先同步设备梯度（仅 `clip > 0` 的路径）；
2. 对每个参数 `backend.adamw(...)`：
   - `t/` 主权重、`g/` 梯度、`m/`、`v/` 设备缓冲；
   - 新增 m/v 时异步清零；
   - 启动 `tape_adamw`；
   - 标记主权重设备有效、host 失效；
3. 不在热路径逐参数 D2H；host master 由 `Tape::tensor()` 或 `Optimizer::sync()` 按需刷新。

因此每步只有一个流同步点（benchmark 在计时段末调用 `t.sync()`）。

---

## 8. Hybrid 调度

`Policy::Hybrid` 的数据流池：

- CUDA 算子：只入队，工作线程立即返回；
- CPU 算子：进入 `hybrid_mu_`，临时 `worker_flag()=false`，使用 OpenMP/BLAS；
- 依赖：CPU 算子读 GPU 输出时 `materialize_inputs` 触发 D2H；GPU 算子读 CPU 输出时
  `upload` 触发 H2D；
- 顺序链没有并行分支，Hybrid 只增加池开销；顺序模型应使用 `Eager`。

当前测得（本机，8 线程）：

| 模式 | MLP 顺序链 |
|---|---:|
| CPU Eager | 5.11 ms |
| CPU Hybrid | 4.58 ms |
| CUDA Eager | 0.59 ms |
| CUDA Hybrid | 0.82 ms |

Hybrid 的收益需要多分支/GPU+CPU 混合图才能体现。

---

## 9. 支持范围与回退

`Backend::supports(op)` 当前接受：

```text
linear, matmul, bias_add, add, silu, gelu_tanh,
embedding, gather, rmsnorm, ce_head
```

反向对同样这些 `kind` 提供实现。`embedding/gather` 的索引向量与 CE targets 一样
按 op 名缓存在设备上（`idx/` 命名空间），变化时才重传。

不在列表中的算子：

- `Tape::execute_fw` 走 CPU 路径，先 `materialize_inputs` 把 GPU 输出 D2H；
- 反向走 CPU 内核，先 `materialize_grads`；
- 之后 GPU 算子再次使用时会 H2D 上传。

这是正确性优先的回退；混合图会有额外同步，性能不如全 GPU 路径。

### 9.1 混合图一致性（重要）

CPU 算子写的是 **host** 张量。如果设备镜像仍然被标记为有效，下一次 GPU 算子会读到
旧值。修复分两处：

- CPU 前向完成后，`Tape::forward_cpu` 使该算子的所有输出设备镜像失效
  （`t/` 命名空间）；
- CPU 反向完成后，`Tape::mark_cpu_grads` 使该算子的输入梯度设备镜像失效
  （`g/` 命名空间），下一次 GPU 操作/优化器会重新 H2D 上传累积后的 host 梯度。

没有这一步时，混合图会出现「CE(CPU) 的 dW 被 embedding(CPU) 追加后，优化器仍读
旧设备梯度」这类错误。精简 GPT 示例（MHA + cross-entropy 回退 CPU）与 PyTorch 的
前向/反向对齐（logits ~1e-6，梯度 ~1e-8）验证了这条路径。

---

## 10. 内存与诊断

- 分配器按 key 保留缓冲，`current_bytes()` / `peak_bytes()` 可观测；benchmark 输出
  `device_peak`。
- 设备峰值（本机，MLP+CE）：FP32 41.1 MB，BF16 42.8 MB；模型状态本身 38 MB。
- 索引/目标缓冲（`idx/`、`ce/`）按 op 名复用；`release(tape)` 会连同它们一起释放。
- `Tape::cuda_peak_bytes()` 返回本 Tape 的分配高水位（后端是进程级单例，按前缀统计）。
- 常见错误：
  - `CUDA backend unavailable: NVRTC library not found` → 设置 `TAPE_CUDA_DIR` 或 PATH；
  - `cuModuleLoadData failed` → NVRTC 编译失败，`error()` 带编译器日志；
  - 数值不对/一步滞后 → 检查是否有同步 CUDA API 未走 `stream_`。

---

## 11. 限制与后续

1. **CUDA Graph**：当前每步 ~15 次 launch；捕获整步可显著降低 WDDM 固定开销。
2. **cuBLASLt**：bias/activation epilogue、split-K、tensor-core BF16。
3. **更多算子**：rmsnorm/softmax/embedding/attention 上 GPU。
4. **多流**：独立分支可用多流并行；当前单流保证顺序简单正确。
5. **异步分配池**：当前按 key 缓存，图形态频繁变化时可引入 slab/stream-ordered allocator。
