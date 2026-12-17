# Tape 原生 CUDA 后端设计

实现文件：

| 文件 | 内容 |
|---|---|
| [`ops/cuda.hpp`](../ops/cuda.hpp) | 宿主侧后端 `Tape::cuda_be::Backend`：设备镜像、GEMM、算子分发、CUDA Graph、优化器 kernel 入口 |
| `ops/cuda_kernels.cu` | 基础内核 + C 启动器（fill/round/emb/layernorm/ce/adamw/muon/…） |
| `ops/cuda_ops.cu`、`ops/cuda_ops2.cu` | MetaModel 侧算子（softmax、heads 拆分/合并、scatter、fcda、moa、moe 路由…） |
| `ops/cuda_vision.cu` | 多模态/文本侧算子（`gelu` exact、`layernorm`、`mha`、`reshape`、`vision_*`） |
| `ops/cuda_launch.hpp`、`ops/cuda_ops_launch.hpp` | 上述启动器的 `extern "C"` 声明（宿主与 nvcc 共享） |
| `ops/cuda_pdl.cuh` | Programmatic Dependent Launch 辅助 |
| `ops/cuda_stub.hpp` | 没有 CUDA 时的惰性替身（同一套接口，`ok()==false`） |

构建与链接：

```text
cmake -DTAPE_ENABLE_CUDA=ON
  → enable_language(CUDA) + find_package(CUDAToolkit REQUIRED)
  → add_library(TapeCuda STATIC ops/cuda_kernels.cu cuda_ops.cu cuda_ops2.cu cuda_vision.cu)
  → CMAKE_CUDA_ARCHITECTURES 默认 native（按本机 GPU 取算力）
  → Tape 接口：TAPE_HAS_CUDA=1，链接 CUDA::cudart / CUDA::cublas / CUDA::cublasLt
```

默认 `OFF`：`ops/ops.hpp` 按 `__has_include(<cuda_runtime.h>)`（或 `-DTAPE_NO_CUDA`）改选
`ops/cuda_stub.hpp`，定义 `TAPE_NO_CUDA=1`，`#include "Tape.hpp"` 不需要 CUDA SDK，
全部算子走 CPU。Windows + MinGW/g++ 且 `TAPE_ENABLE_CUDA=ON` 时 CMake 直接
`FATAL_ERROR`（nvcc 在 Windows 只驱动 `cl.exe`）。

> **数值开关**：`TAPE_TF32=1` 才让 GEMM 走 `CUBLAS_COMPUTE_32F_FAST_TF32`
> （默认 `CUBLAS_COMPUTE_32F`）。TF32 只有 10 位尾数，与 CPU 的差距会从 ~1e-7 变成
> ~1e-3，而 `tests/cuda_parity.cpp` / `tests/linear_ce.cpp` 的阈值是按 FP32 GEMM 定的；
> 更重要的是 TF32 用不用取决于 cuBLAS 对形状/架构的启发式，同一份代码在不同显卡上
> 结果会不一样。`TAPE_CUDA_GRAPH=0` 关闭 CUDA Graph 捕获；`TAPE_CUDA_DEVICE=<n>`
> 选设备；`MM_ALLOC_TRACE=1` 打印设备分配。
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

---

## 1. 为什么是 nvcc 静态编译

早期实现走「运行时加载 `nvcuda`/NVRTC/cuBLAS + 首次调用编译内核」，出发点是在
Windows + MinGW/g++ 上也能用 GPU（nvcc 只支持 MSVC 作为 host 编译器，而 C++20 需要
新编译器）。现在改成构建期编译，理由：

1. **两套构建各司其职**：CPU-only 仍可在 MinGW/g++ 上跑（`tests/run_tests.sh`），
   要 GPU 就用 `cmake + MSVC + nvcc`。宿主与内核同一 ABI，不再有 NVRTC 路径里
   「宿主是 g++、PTX 由 NVRTC 生成」的跨工具链假设。
2. **零运行时编译**：没有首次初始化的 NVRTC 编译延迟，也不依赖 `nvrtc64_*.dll`。
3. **内核与宿主共享声明**：`ops/cuda_launch.hpp` / `ops/cuda_ops_launch.hpp` 是普通
   C 声明，nvcc 与宿主编译器（MSVC/GCC）都读同一份，签名不一致会在编译期报错。

代价是「没有 CUDA SDK 就不能带 GPU 构建」——这正是 `ops/cuda_stub.hpp` 存在的理由：
它提供同一套 `Tape::cuda_be::Backend` 接口，`ok()` 恒为 false，所有算子回退 CPU，
`#include "Tape.hpp"` 在任何机器上都能编译。

历史实现（`nvcuda` / NVRTC / `cuModuleLoadData` / `TAPE_CUDA_DIR`）见文末附录。

---

## 2. 初始化与内核派发

### 2.1 后端初始化

```text
cudaGetDeviceCount(&count)                       // 无设备 -> ok_=false, err_ 记录原因
[ TAPE_CUDA_DEVICE=<n> ] -> 校验范围
cudaSetDevice(dev)
cudaGetDeviceProperties(&prop, dev)              // 记录 major/minor
cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)
cublasCreate(&blas_handle_);  cublasSetStream(blas_handle_, stream_)
cublasLtCreate(&lt_handle_)                      // 失败则退回 cublasGemmEx
cudaMalloc(lt_ws_, 16 MB) + cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES)
```

`init()` 幂等（`tried_` 门闸 + 互斥量），失败时 `ok_==false` 且 `err_` 带
`cudaGetErrorString` 结果；`Tape::cuda_ready()` = `device_==Device::CUDA && ok()`。

| 环境变量 | 作用 |
|---|---|
| `TAPE_CUDA_DEVICE` | 选设备下标（越界直接报错，不静默回落 0） |
| `TAPE_CUDA_GRAPH` | `0` = 关闭 CUDA Graph 捕获/回放 |
| `TAPE_TF32` | `1` = GEMM 允许 TF32（见文首数值开关） |
| `MM_ALLOC_TRACE` | 打印设备缓冲分配/释放 |

### 2.2 C 启动器与错误检查

每个内核都有一个 `extern "C" int tape_launch_*(..., cudaStream_t s)` 启动器，返回
`cudaError_t` 转成的 int（0 成功）。宿主侧统一用 `check_launch(rc, "kernel名")`：

```cpp
check_launch(tape_launch_gelu_exact_fw(cfp(x), fp(y.d), (long long)n, stream_),
             "tape_gelu_exact_fw");
```

启动失败会 `tape_fail`（带内核名 + `cudaGetErrorString`），而不是让异步错误漂到后面
某个无关的同步点上。

**索引数组一律 `int64_t *`**（`emb/gather/take_col/scatter` 的 id、`ce_head` 的 targets、
`vision_*` 的 order/idx/pos），宿主用 `i64p(dev_ptr)` 从 `CUdeviceptr` 取指针。
这里不能写死 `long long`：LP64 Linux 上 `int64_t` 是 `long`，与 `long long` 是不同类型，
`tests/vision_kernels.cpp`（把 `.cu` 当普通 C++ 编译的宿主仿真）会直接编译失败。

### 2.3 PDL（Programmatic Dependent Launch）

`ops/cuda_pdl.cuh` 提供：

```text
TAPE_PDL_LAUNCH(kernel, grid, block, smem, stream, ...)  // tape_pdl_enabled ? cudaLaunchKernelEx(...ProgrammaticStreamSerialization) : kernel<<<>>>
TAPE_PDL_SYNC()      // cudaGridDependencySynchronize()，__CUDA_ARCH__ >= 900 才有实际语义
TAPE_PDL_TRIGGER()   // 提前放行后继 kernel 的 prologue
```

内核在「不依赖前驱输出」的位置 `TAPE_PDL_SYNC()`，在「结果已就绪」的位置
`TAPE_PDL_TRIGGER()`，从而让后继 kernel 的加载/寄存器分配与前驱的执行重叠。
老架构上这些宏展开成空操作。**CUDA Graph 捕获期间 PDL 会被临时关闭**
（`graph_begin_capture` 保存并清零 `tape_pdl_enabled`，捕获结束恢复）：捕获里必须
用普通 launch。

---

## 3. 设备镜像

host 张量仍然是 TensorN 的 `std::vector<float>`。后端为每个逻辑张量维护一份设备副本：

```cpp
struct DevEntry {
    CUdeviceptr d;      // 设备地址
    size_t cap;         // 已分配容量（单调增长，按容量复用）
    size_t bytes;       // 当前逻辑大小
    bool dev;           // 设备数据有效
    bool host;          // host 数据有效
    bool rounded;       // 值已经是 bf16 舍入后的数值
};
```

键由 `(tape 指针, namespace, 名字)` 组成，避免多个 Tape 实例互相污染：

| namespace | 用途 |
|---|---|
| `t/` | 图张量（参数/激活/输入） |
| `g/` | 梯度缓冲区 |
| `w/` | 参数的 bf16 舍入缓存（按 `weight_version` 失效） |
| `r/` | 非参数输入的 bf16 舍入 scratch |
| `m/`、`v/` | Adam 一阶/二阶矩（Muon 的动量缓冲亦按同法维护） |
| `ce/` | CE Head 的 logits/lse/work/targets |
| `idx/` | 按 op 名缓存的索引/目标向量（变化时才重传） |
| `rb/` | router-balance 的目标/硬件统计 |

### 3.1 传输规则

- `upload(key, host)`：设备无效时 `cudaMemcpyAsync(H2D)` 到流上，标记 dev/host 有效。
- `download(key, host)`：设备有效且 host 无效时 `cudaMemcpyAsync(D2H)` + `cudaStreamSynchronize`。
- `wrote(key, rounded)`：内核写完后标记设备有效、host 失效。
- `invalidate(key)`：host 被外部修改（`Tape::set`）时使设备副本失效。
- `release(tape)`：析构时按前缀释放该 Tape 的全部设备缓冲与 Graph。

`Tape::tensor()` / `Tape::grad()` 在 CUDA 模式下会先 `download`，因此用户读到的
始终是当前值；内部热路径不经过这两个入口。

### 3.2 输出分配

内核输出不经过 `upload`（避免把未初始化的 host 内容传上去）：

```cpp
DevEntry &y = slot(key("t/", out_name), bytes);   // 仅确保容量
gemm(..., y.d);
wrote(key, bf16);
```

`slot` 只在容量不足时重新 `cudaMalloc`；容量按 key 单调增长并复用，所以路由
（MoE/MoA）这种每步形状变化的分区不会每步重建显存。

---

## 4. 单流有序与那次竞态

所有操作都在同一条非阻塞 `stream_` 上：

- 自定义内核：`TAPE_PDL_LAUNCH(...)`（或 `kernel<<<...>>>`）
- cuBLAS / cuBLASLt：`cublasSetStream(blas_handle_, stream_)`、`cublasLtMatmul(..., stream_)`
- H2D/D2H：`cudaMemcpyAsync(..., stream_)`
- 清零/seed：`cudaMemsetAsync(..., stream_)`

**关键坑**：最初使用同步版 `cuMemsetD32`。它没有显式 stream，语义上与默认流关联；
而非阻塞自定义流不会与默认流自动保序。结果是 `begin_backward` 的零化/seed 可能在
反向 GEMM **之后**执行，导致第一步梯度被清零、loss 一步滞后。

修复：全部改为带 stream 的异步版本（`cudaMemsetAsync`），targets 的 H2D 也改为同流
异步拷贝。修复后首步 loss/梯度与 CPU 完全对齐。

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

### 5.3 CE Head 与分块线性 CE

```text
logits[N,V] = H[N,D] · W[V,D]ᵀ
cublasSgemm(OP_T, OP_N, V, N, D, W, D, H, D, 0, logits, V)

dH[N,D] += P[N,V] · W[V,D]
cublasSgemm(OP_N, OP_N, D, N, V, W, D, P, V, 1, dH, D)

dW[V,D] += Pᵀ · H
cublasSgemm(OP_N, OP_T, D, V, N, H, D, P, V, 1, dW, D)
```

`P` 由 `tape_dlogits` 生成，`scale = ce_scale / N`，并乘上 loss 的 `gout`（seed）。
大词表走分块路径（`lce_*` 内核：`tape_launch_lce_reduce` 求 mx/sum，`tape_lce_loss`
出 loss，`tape_launch_lce_prob` 生成概率块），CPU 侧的对应逻辑见
[设计指南](design_guide.md) 的分块 CE 一节。

### 5.4 matmul

`C = A·B`（`A[M,K]`, `B[K,N]`）以及反向 `dA = dC·Bᵀ`、`dB = Aᵀ·dC` 使用同样的
列主序映射；见 `Backend::forward/backward` 中 `matmul` 分支。

### 5.5 cuBLASLt 与 TF32

GEMM 优先走 `cublasLtMatmul`：矩阵布局/描述符与 heuristic 结果（`lt_pref_` + 16 MB
workspace）按形状缓存，避免每次前向重算 heuristic；`cublasLt` 不可用或描述符创建
失败时回落 `cublasGemmEx`。是否允许 TF32 只由 `TAPE_TF32` 决定（见文首开关）。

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
2. GEMM 用 FP32 `cublasSgemm` / `cublasLtMatmul`（数据是舍入后的 FP32 值）。
3. BF16 算子输出后调用 `tape_round_bf16`，并标记 `rounded=true`。
4. AdamW/Muon 更新后清空 `w/` 缓存条目（`wver_.erase`），下次前向重新舍入。

舍入公式与 `TensorN::bfloat16` 一致（RNE）：

```cuda
unsigned u = __float_as_uint(x);
u += ((u >> 16) & 1u) + 0x7FFFu;
y = __uint_as_float(u & 0xFFFF0000u);
```

> 目前 BF16 只是「数值语义」对齐，GEMM 仍走 FP32 流水；真正的 BF16 tensor-core GEMM
> （`cublasGemmEx` + `CUDA_R_16BF`）仍是后续优化项。

---

## 7. 优化器

`Optimizer::step_adamw`（以及 Muon 相关更新）在 `tape_.cuda_ready()` 时：

1. 需要时先同步设备梯度（仅 `clip > 0` 的路径）；
2. 对每个参数调 `backend.adamw(...)` / `backend.muon_*`：
   - `t/` 主权重、`g/` 梯度、`m/`、`v/`（Muon 为动量缓冲）设备缓冲；
   - 新增 m/v 时异步清零；
   - 启动 `tape_adamw`（`tape_muon_*`）；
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

`Backend::supports(op)` 当前接受（`ok_` 为假时一律 false）：

```text
linear, matmul, bias_add, add, silu, gelu_tanh, gelu, layernorm, rmsnorm,
embedding, gather, scatter, take_col, ce_head, linear_ce, tanh, sigmoid,
mul, scale, swiglu, softmax, split_qkv, heads_split, heads_merge,
unit_norm_heads, expand_heads, row_scale, scalar_scale, summary,
router_balance, fcda_erase, fcda, moa,
mha, reshape, vision_patch_embed, vision_pos_embed, vision_rope,
sum_all, ew_chain, ew_reduce, gemm_epi
```

两条例外规则：

- `scatter`：只支持单输入形式（`o.in_names.size() == 1`）；
- `mha`：要求 `Q` 是 `[B*S, H*Dh]`、`Dh <= 128 * 8`（容量由内核每线程的累加数组决定）。

不在列表中的算子：

- `Tape::execute_fw` 走 CPU 路径，先 `materialize_inputs` 把 GPU 输出 D2H；
- 反向走 CPU 内核，先 `materialize_grads`；
- 之后 GPU 算子再次使用时会 H2D 上传。

这是正确性优先的回退；混合图会有额外同步，性能不如全 GPU 路径。`Tape` 提供
`cuda_covers_all_ops(allowed_cpu)` / `assert_cuda_covers_all_ops(...)` 用来在模型
搭好后确认「哪些算子其实掉回了 CPU」（基准里 `allowed_cpu` 会显式列出预期回退的算子）。

### 9.1 混合图一致性（重要）

CPU 算子写的是 **host** 张量。如果设备镜像仍然被标记为有效，下一次 GPU 算子会读到
旧值。修复分两处：

- CPU 前向完成后，`Tape::forward_cpu` 使该算子的所有输出设备镜像失效（`t/` 命名空间）；
- CPU 反向完成后，`Tape::mark_cpu_grads` 使该算子的输入梯度设备镜像失效
  （`g/` 命名空间），下一次 GPU 操作/优化器会重新 H2D 上传累积后的 host 梯度。

没有这一步时，混合图会出现「CE(CPU) 的 dW 被 embedding(CPU) 追加后，优化器仍读
旧设备梯度」这类错误。精简 GPT 示例（MHA + cross-entropy 回退 CPU）与 PyTorch 的
前向/反向对齐（logits ~1e-6，梯度 ~1e-8）验证了这条路径。

---

## 10. CUDA Graph

每步几十次 launch 在 WDDM 上有固定开销，所以反向图会被捕获成 CUDA Graph 回放：

```text
graph_begin_capture()   // cudaStreamSynchronize + 关 PDL + cudaStreamBeginCapture(ThreadLocal)
… 记录整段反向（内核/cuBLAS/清零/拷贝都在 stream_ 上）
graph_end_capture(sig)  // cudaStreamEndCapture -> cudaGraphInstantiate -> 存入 graphs_[sig]
graph_launch(sig)       // cudaGraphLaunch(exec, stream_)
graph_abort_capture()   // 出错路径回滚
```

- **缓存键** `sig` 描述这一步的图签名（参与捕获的算子序列 + 形状），`TAPE_CUDA_GRAPH=0`
  可整体关闭；`TAPE_CUDA_GRAPH_CACHE_CAP`（默认 16）限制常驻的 `cudaGraphExec_t` 数量，
  超限按插入顺序淘汰——MoE/MoA 这种路由分区每步变化的模型不会把显存吃满。
- **指针稳定性**：捕获时记录用到的设备指针（`capture_ptrs_`），回放前
  `graph_ptrs_valid()` 核对 `idxs_` 里的地址与 `mem_gen_`（分配代数）是否仍然一致；
  不一致就判定为过期并报错，而不是让 graph 读写已释放的缓冲。
- **动态数据先上传**：`preupload_dynamic()` 在捕获/回放之外把本步的索引与 targets
  刷进固定的设备槽，这样捕获出来的 graph 通过**稳定指针**读到的是当前步的数据。
- 捕获失败/不支持（某些驱动、某些形状）不会中断训练：`graph_failures_` 计数后回退
  到逐算子 launch。
- 计数器：`graph_captures_` / `graph_launches_` / `graph_failures_`，`Tape` 侧可读。

---

## 11. 内存与诊断

- 分配器按 key 保留缓冲：`current_bytes()` / `peak_bytes()`（后端进程级单例），
  `Tape::cuda_peak_bytes()` 按 Tape 前缀统计，`resident_peak_bytes()` 给常驻量；
  `shrink_cuda_pool(keep_bytes)` / `Tape::shrink_cuda_pool()` 主动还给驱动。
- 设备峰值（本机，MLP+CE）：FP32 41.1 MB，BF16 42.8 MB；模型状态本身 38 MB。
- `MM_OPSTATS=1` 打开算子统计：`Tape::cuda_op_stats_report()` 汇总每个 `kind` 在设备侧
  与回退到 CPU 的执行次数及回退数据的字节数——用来发现「以为在 GPU 其实掉回 CPU」的
  算子（未设置该环境变量时不采集，零开销）。
- 常见错误：
  - `no CUDA device` / `cudaGetDeviceCount: ...` → 没有可用 GPU 或驱动版本不够；
  - `TAPE_CUDA_DEVICE invalid: x` → 设备下标越界；
  - `CUDA graph: captured backward graph is stale` → 图签名复用但设备指针已变
    （通常是显存池被回收/重建），设 `TAPE_CUDA_GRAPH=0` 可绕过；
  - 数值不对/一步滞后 → 检查是否有同步 CUDA API 未走 `stream_`。

---

## 12. 限制与后续

1. **BF16 tensor core**：GEMM 仍以 FP32 数据走 FP32 计算路径，`cublasGemmEx` +
   `CUDA_R_16BF` 与 cuBLASLt 的 bias/activation epilogue、split-K 是下一步最大收益项。
2. **多流**：独立分支可用多流并行；当前单流保证顺序简单正确，CUDA Graph 已经吃掉了
   大部分 launch 开销。
3. **异步分配池**：现在按 key 缓存并单调复用；图形态频繁变化时可换 stream-ordered
   allocator（`cudaMallocAsync`）。
4. **PDL 覆盖度**：目前只在部分连续内核之间使用；`sm_90+` 才算真正收益，老卡上是空操作。

---

## 附录：历史设计（运行时加载 + NVRTC）

当前代码已不含这条路径，保留在此是因为它解释了一些命名（`CUdeviceptr`、
`backend().ok()`）与文档里出现过的排错项。

```text
宿主编译：g++ -std=c++20（无 CUDA 头文件）
运行时加载：nvcuda.dll（Driver API，Linux 为 libcuda.so.1）
内核编译：NVRTC（内嵌 CUDA C 源码 -> PTX -> cuModuleLoadData -> cuModuleGetFunction）
GEMM：cuBLAS（cublasSgemm_v2）
```

- DLL 搜索顺序：`PATH` → `TAPE_CUDA_DIR` / `CUDA_PATH` / `CUDA_HOME` → 常见安装根目录。
- NVRTC 编译选项：`--std=c++17 --gpu-architecture=compute_<major><minor> --fmad=true`。
- 好处：单个可执行文件在没有 CUDA 的机器上也能运行；不需要 `enable_language(CUDA)`。
- 代价：首次初始化要编译内核（数百毫秒）；运行期依赖 `nvrtc64_*.dll` / `cublas64_*.dll`。
- 被替换的原因：Windows 上要真 GPU 就得 MSVC 宿主，既然已经有 MSVC 构建，构建期
  编译更简单、更快，也省掉了运行时编译失败这一类问题（原报错文本如
  `CUDA backend unavailable: NVRTC library not found`、`cuModuleLoadData failed`）。
