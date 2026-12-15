# 数据并行（多 rank 训练）

多卡/多机的数据并行在 Tape 里不是另一套引擎：**每个 rank 就是一份完整的
`Tape<float>` + `Optimizer`**，跑同一张图、同一份超参，只是数据不同。把它们
串起来的是 `Tape::dist`：一个极小的通信接口 `Comm` + 一个按协议顺序驱动
一步训练的 `DataParallel`。

```cpp
#include "Tape.hpp"                       // 已包含 parallel/data_parallel.hpp
namespace dist = Tape::dist;

auto rz = std::make_shared<dist::ThreadRendezvous>(ranks);   // 本机多线程模拟

dist::ThreadComm comm(rz, rank);          // 真多卡/多机换成 NCCL / socket 子类
TT t;                                     // 每个 rank 自己的 Tape
TT::Optimizer opt(t, /*bf16=*/true);
init_identical(opt, seed);                // (0) 所有 rank 用同一套初始化
dist::DataParallel dp(opt, comm);
dp.broadcast_params(0);                   // (1) rank0 的权重广播到所有 rank

for (int step = 0; step < steps; ++step)
{
    auto loss = build_local_graph(t, shard_rows);   // (2) 本 rank 的 shard 前向
    auto rep  = dp.finish_step(loss.key(), local_n, global_n, lr);  // (3)~(7)
    // rep.global_loss：所有 rank 一样（loss 搭梯度桶的便车回来，0 额外通信）
}
```

**与 loss 无关**：`DataParallel` 里没有任何 CE 专属逻辑。图里的任意标量 loss 都走
同一套协议（CE / CE head / MSE / KL / aux 平衡项 / 自定义 lambda loss 都行），
差别只在于 `n_r/N` 这个因子该加在哪里——由 `LossMode` 说明（见下）。

## 一步的协议

设共 R 个 rank，rank r 持有全局 batch 中的 n_r 条样本（N = Σ n_r）：

| 步骤 | 做什么 | 通信 | 代码 |
|---|---|---|---|
| (0) 相同初始化 | 所有 rank 用同一 seed、同一顺序建参数 → 权重逐位相同 | — | `util::randn(..., rng)` |
| (1) 广播 | rank 0 的权重推到所有 rank（兜底：初始化写错了也能对齐） | 一次性 | `dp.broadcast_params()` |
| (2) 本地前向 | rank r 只算自己 shard 的 loss 标量 | — | 本 rank 的图 |
| (3) 因子 | `grad_factor = n_r/N`——**本地算**，n_r 和 N 采样器都知道 | 无 | `finish_step()` |
| (4) 本地反向 | 按 `LossMode` 打上该因子（每条样本恰好贡献 1/N） | — | `dp.finish_step()` |
| (5) 梯度全归约 | 各 rank 的偏梯度**求和** = 全局 loss 的梯度；loss 顺带 | **1 次 collective** | `all_reduce_grads()` |
| (6) 更新 | 每个 rank 做同一份更新 → 权重继续逐位相同，下一步不用再广播 | — | `opt.step(lr)` |

**每步只有一次集合通信**（梯度桶），且 loss 做成搭便车（见「通信」一节）。
`dp.reduce_loss()` 仍保留，但只在你想拿到"每 rank 分别的 loss"、或没开梯度归约时才用
（那要 2 次 collective）。

### 归约的数学

逐行归一的 loss（CE 家族、aux 家族、MSE…）输出的标量是**本地 n_r 行上的均值**，
所以把各 rank 的值合成"一个大 batch 的 loss"就是按行数加权：

```
L_global = Σ_r n_r · L_r / N          // 等价于把 N 条样本的 loss 拼起来再求均值
```

求和型 loss（`kl` / `sum_all` 这类，`LossMode::Sum`）本来就是求和，直接相加：

```
L_global = Σ_r L_r
```

两者都是**一次求和**就能算出来：把 `n_r·L_r`（不是 `L_r`）丢进梯度桶，回来的和除以 N。
所以 `global_loss` 不需要单独的集合通信，而且**所有 rank 逐位相同**
（`StepReport::global_loss`，`loss_gathered = true`）。

反向同理：`ce_head_bw` 内部会除以本地行数 n_r，所以把 `ce_scale` 设成
`n_r / N` 后，每条样本的梯度系数正好是 `1/N`——即全局均值的梯度。于是

```
grad_global = Σ_r grad(rank r, 因子 = n_r/N)
```

而这个因子只需要 `n_r`、`N` 两个本地已知的数：**它不需要通信**。

## 通信

一步的通信量 = 参数梯度一次全归约：

| 项 | 值 |
|---|---|
| collective 次数 | **1**（batch 耦合 loss 同步统计量时 **2**：1 个 G-float 统计量 + 1 个梯度桶） |
| 每 rank 负载 | `2 × P × 4` 字节（发 P 个 float + 收 P 个），loss 多 1 个 float，统计量多 `2×G×4` |
| 传输层形状 | reduce-scatter + all-gather：rank r 只负责归约桶里自己那一段，再全体汇聚 |

已经做的优化：

1. **砍掉 loss 集合通信**：原来每步 3 次（loss `all_gather` + loss `broadcast` +
   梯度 `all_reduce`），现在 1 次。归约因子 `n_r/N` 是本地算术。
2. **loss 搭梯度桶便车**：`n_r·L_r` 作为桶里多一个 float 一起求和，回来除以 N 就是
   big-batch loss，所有 rank 逐位相同，**零额外通信**。
3. **桶是常驻缓冲区**（`bucket_`）：不每步分配/释放，也不做额外的零填充。
4. **桶式（bucketed）梯度归约**：P 个 float 一次集合通信，而不是每个参数一次
   （`param_names_.size()` 次）。
5. **reduce-scatter 形状**：每个 rank 只累加桶的 `n/R` 一段（不再把所有加法堆到
   root 一个线程上），每个元素只由固定一个 rank 按 rank 顺序求和 → 各 rank 拿到
   **逐位相同**的结果。
6. **只同步可训练参数**：`Optimizer::Param::trainable == false` 的冻结参数
   `step()` 本来就不会更新，它的梯度是纯冗余。桶按 `grad_names_`（可训练参数）构造，
   冻结多少就省多少（`--freeze W3`：8.295e4 → 5.018e4 B/rank/step，与参考仍一致）。
   这是"合法地少同步梯度"的地方；`sync_tensor` 不是——它只是让 loss 及其对统计量的
   导数在各卡一致，**梯度全归约仍然覆盖全部 P 个可训练参数**（每卡反向经过的是自己
   的行，∂L/∂W 仍是分片偏和）。

还能做的（按收益排序）：

- **只传要动的参数**（已做一半）：上面第 6 条按 `trainable` 过滤；再进一步是
  LoRA/适配器化——只训练低秩增量，通信量从 P 降到 rank·(d_in+d_out)。
- **设备端集合通信**（NCCL）：现在梯度要 D2H → host 归约 → 设备槽失效重传，CUDA
  上这一步是纯额外开销；换 NCCL 后梯度留在显存里。
- **与反向重叠**：bucket 按"梯度就绪"分组，反向一边算一边发（DDP 的标准做法）。
  Tape 目前的反向是一条逆序循环，需要给算子加就绪回调才能做。
- **通信压缩**：fp16/bf16 传梯度、误差反馈、Top-k/随机稀疏——带宽降到 1/2 ~ 1/100，
  代价是收敛性受损。
- **降低同步频率**：local SGD / 异步 SGD（每 K 步同步一次）——通信量除以 K，但引入
  staleness，是换算法而不是单纯优化。
- **ZeRO / FSDP**：把优化器状态、梯度、参数切到各卡，省显存，但集合通信次数增加。

## LossMode：因子加在哪里

Tape 的标量 loss 有四种"归一化形状"，`n_r/N` 的落点各不相同：

| LossMode | 含义 | 因子落点 | 对应算子 |
|---|---|---|---|
| `MeanByKnob` | 对本地行取均值，算子自己有 scale 旋钮 | `ce_scale *= n_r/N`、`aux_scale *= n_r/N` | `ce_head` / `linear_ce` / `cross_entropy`（`ce_scale`）、`make_balance` / MoE-MoA 平衡项（`aux_scale`） |
| `MeanBySeed` | 对本地行取均值，算子没有旋钮 | backward 种子 `accum_scale *= n_r/N`（`Tape.hpp` 里"the single global loss multiplier"） | `mse` 等 |
| `Sum` | loss 本身是求和 | 不加因子（`grad_factor = 1`） | `kl`、`sum_all` 等 |
| `GlobalSynced` | 值的输入统计量已经同步，loss **本身就是 big-batch 值** | 种子 `accum_scale *= n_r/N`（统计量自己的反向会除以本地行数） | 见下「batch 耦合 loss」 |

`finish_step(loss_key, local_n, global_n, lr, bc, mode)` 做的是**乘**而不是覆盖：
`bc` 里已有的 `ce_scale/aux_scale` 会被保留，所以
`{ce_scale=1, aux_scale=0.01}` 这样的 100:1 配比在分布式下不变形。
`MeanByKnob` 同时缩放 `ce_scale` 与 `aux_scale`：一张图里同时有 CE head 和
平衡项时，两者都是"本地行均值"，都要拿同一个 `n_r/N`（图里没有的那类旋钮
缩放了也无副作用）。

### batch 耦合 loss：先把充分统计量同步，再算 loss

`router_balance` 这类 loss 是 `(mean_b scores[b,j] − target[j])²`，作用在**整批
均值**上。每张卡只能算自己 shard 的均值，而"均值的平方"≠"平方的均值"：

```
Σ_r (n_r/N)·(mean_r − t)²  ≠  (mean_global − t)²
```

所以这类 loss **不能**靠加权平均各卡的标量还原大 batch 值（AD-BP 偏差；`--loss
rbal_raw` 就是这种错法，实测偏差 52%，即使各 rank 权重始终逐位相同）。

正确的做法是**归约那个很小的充分统计量**，而不是激活：

```cpp
auto scores = h2 | flow::softmax();                 // [n, G]     本地行
auto mrow   = scores | flow::mean_rows;             // [G]        (1/n_r)Σ_b s[b,:]
dp.sync_tensor_mean(mrow.key(), local_n, global_n); // Σ_r (n_r/N)·m_r  → 全局列均值
auto d      = mrow | flow::sub("rb_target");        // 下面的 loss 每张卡算的完全一样
auto d2     = d | flow::mul(d.key());
auto loss   = (d2 | flow::mul("rb_hw")) | flow::sum_all;   // LossMode::GlobalSynced
```

- **值**：`mrow` 已被 all-reduce 成全局列均值，所以每张卡算出的 loss 就是 big-batch
  值（`loss_gathered = true`，**不需要**再归约 loss 值）。
- **梯度**：`mean_rows` 的反向除以本地行数 `n_r`，而全局均值对每一行的导数是 `1/N`
  ——所以 `GlobalSynced` 把 `n_r/N` 打在 backward 种子上：
  `ds[b,j] = (n_r/N)·dL/dm_j/n_r = dL/dm_j/N` ✔。之后就是各卡本地反向 + 梯度全归约。
- **代价**：一次 `|stat| = G` 个 float 的集合通信（这里 64 个 float = 512 B），
  而不是把激活搬来搬去。每步因此变成 2 次 collective（统计量 + 梯度桶）。

实测（`--loss rbal`，4 rank × 8 行，8 步）：loss 与单卡参考的相对偏差 `1.2e-6`
（绝对 `1.3e-8`）、首步梯度 `2.3e-7`、最终权重 `3.5e-6`，各 rank 权重逐位相同；
不等长 shard（31 行 / 3 rank）同样一致。同类可照此处理：batch-norm 式统计、MoE
负载均衡、对比学习里的跨样本项——**归约对象必须是"共享量"，越小越好**。

注意：`sync_tensor` 是 host 侧集合通信，必须在**图跑到统计量之后、消费它的算子
之前**调用（Eager 下就是天然的"建一半图"）；也正因为在图中间插了一次通信，
`forward()` 的重放会把同步过的值重新算回本地值，所以这一模式要求 **Eager 策略**。

### 为什么 (6) 不能省

(3)+(4) 归约的是**数值**；反向需要的是**激活**，而激活只存在于算出它的那张
卡上。所以每张卡只能算出自己 shard 的偏梯度，必须求和才能得到全局梯度。
省掉这一步的后果是可测的：`tests/dp_threads.cpp --no-grad-reduce` 会打印各
rank 权重发散量，以及"报告的 global loss"与实际模型对不上的现象。

### 为什么不能"拿返回的 loss 直接算梯度"

`finish_step` 返回的 `global_loss` 是**一个标量**，它不参与反向：Tape 的
`backward(seed)` 只读 `gout[seed]`（= `accum_scale`）和图，**从不读 loss 张量的
数值**。测试里有一条专门的检查（`loss value is not a gradient`）：把 loss 值乘
1e6 再反向一次，梯度逐位不变（`max|dgrad| = 0`，六种 loss 家族都一样）。

梯度是 P 维的对象，没法塞进 1 个标量里带回来：`∂L/∂θ = Σ_r (n_r/N)·∂L_r/∂θ`，
而 `∂L_r/∂θ` 需要 rank r 自己的激活（隐藏态、logits），rank 0 手上没有。所以
"每张卡各自反向"只能得到**自己那一片**的偏梯度——实测它离总梯度有多远
（`--partials`，第 1 步）：

```text
R=2:  ||g_partial - g_total|| / ||g_total|| ∈ [0.62, 0.71]
R=4:                                   ∈ [0.82, 0.87]
R=8:                                   ∈ [0.89, 0.94]
```

也就是每张卡手里的方向跟总梯度差 60%~90%（只是总梯度的一个分量，幅值也只有
~1/R）。要让每张卡**自己**算出完整梯度，只能把其它 shard 的激活（或 logits）
也发给它——通信量比"发梯度（P 个 float）"大得多，反向计算还要重复 R 遍，
所以梯度全归约是让那个标量"对每张卡都可等价使用"的最省办法。

因为这一步是"loss 归约"这个数字能不能信的前提，`DataParallel` 会**主动警告**：
`ParallelConfig::reduce_grads = false` 且 rank 数 > 1 时，loss 归约（以及构造
`DataParallel` 时）会往 stderr 打一次警告：

```text
[dist::DataParallel] WARNING (rank 0/4): gradient all-reduce is OFF (reduce_grads = false).
  The loss reduction only merges loss *values* (4 per-rank loss tensors -> one big-batch loss).
  The backward still runs on each rank's own activations, so every rank updates its
  weights with its own partial gradient: the replicas DIVERGE after the first step,
  the global loss reported above stops describing any of the trained models, and training
  becomes unstable (loss no longer matches the big-batch reference).
  Keep reduce_grads = true (default) for real runs; false is only for demonstrating
  that divergence.  See docs/data_parallel.md.
```

同时 `StepReport::grad_reduce_skipped` 在每一步都会置位，调用方可以据此在自己
的日志/监控里标出"这一轮报告的 loss 只在各 rank 权重一致时才成立"。单 rank 时
没有可归约的对象，不报警。

用 `ce_scale = n_r/N` 而不是"每个 rank 各自按本地均值反向后取平均"也很关键：
后者只有在各 rank 行数相同时才等价，一旦 shard 不等长（N 不能被 R 整除）就会
给每个样本错误的权重。`shard_rows()` 就是按"前 rem 个 rank 多一行"切分的，
两条路径在不等长 shard 上依然一致。

## 通信层：`Comm`

```cpp
class Comm
{
    int rank() const;  int world_size() const;
    void barrier();
    void all_reduce_sum(float*, size_t);              // 就地求和
    void all_gather(const float* src, size_t, float* dst);
    void broadcast(float*, size_t, int root);
};
```

SPMD 约定：各 rank 必须以**相同顺序**发起集合通信（`DataParallel` 内部保证）。

- `ThreadComm`（本文件提供）：同进程多线程。集合通信 = 发布 → barrier → 归约 →
  barrier → 取回，负载双缓冲，所以不会出现两个集合通信踩同一个缓冲区；一个 rank
  出错会 `abort()` 整个 rendezvous，其它 rank 立刻报错而不是死等。`all_reduce_sum`
  就是 reduce-scatter + all-gather 的形状（见上文「通信」）。
- 真多卡 / 多机：继承 `Comm`（NCCL、Gloo、裸 socket 都行），
  `DataParallel` 与训练代码不用改。

## 数据并行与其它路径的关系

- **BF16 计算**：不变。`Optimizer` 仍是 FP32 master + bf16 计算，梯度全归约
  作用在 FP32 梯度上。
- **CUDA**：梯度在设备槽里，`all_reduce_grads()` 会先 D2H、host 归约、再让
  设备槽失效（下次使用自动重新上传），所以单卡 CUDA 也能跑通（world=1 或
  多线程共享一张卡）。真多卡应当把这一步换成设备端集合通信（NCCL），这也是
  唯一需要为性能替换的地方。
- **`BackwardConfig`**：`finish_step` 只**乘**上 `n_r/N`（`ce_scale`/`aux_scale`，
  `MeanBySeed` 时再加 `accum_scale`），`accumulate` 透传；需要梯度累积时自己在
  外面多次 `backward`，最后再调一次 `all_reduce_grads()`。

## 测试

`tests/dp_threads.cpp`：D=32/H=64/V=64（约 1 万参数）的 MLP，
4 个 rank 各一个线程。对照实验是"一张 Tape 直接吃拼起来的大 batch"。
`--loss` 选择 loss 家族，每一种都对应一类归一化形状：

| `--loss` | 算子 | LossMode | 与参考对比 |
|---|---|---|---|
| `ce_head`（默认） | `flow::ce_head` | `MeanByKnob`（`ce_scale`） | 一致 |
| `xent` | `flow::cross_entropy` | `MeanByKnob`（`ce_scale`） | 一致 |
| `bal` | `make_balance`（aux 家族） | `MeanByKnob`（`aux_scale`） | 一致 |
| `mse` | `flow::mse` | `MeanBySeed`（`accum_scale`） | 一致 |
| `sumsq` | `h2²` 的 `sum_all` | `Sum` | 一致 |
| `kl` | `flow::kl` | `Sum` | 一致（loss 无下界，只验归约） |
| `rbal` | `mean_rows` → **sync_tensor_mean** → 平方偏差 | `GlobalSynced` | 一致（统计量同步 + 每步 2 次 collective） |
| `rbal_raw` | `flow::router_balance`（统计量**不**同步） | `MeanByKnob` | **预期不一致**（AD-BP 偏差 52%，反证） |

检查项：

- 各 rank 的 `global_loss` 逐位相同，且等于参考 loss（FP32 下 ~1e-7）
- 第 1 步后的梯度等于参考梯度（偏梯度求和 = 全局梯度，按相对误差比较）
- 每步之后各 rank 权重逐位相同（`param_divergence() == 0`）
- 训练结束后权重等于参考权重；loss 下降
- `one collective per step`：`StepReport::collectives == 1`、`bytes_moved`
  （默认 4 rank / 10368 参数 = 8.29e4 B/rank/step；`rbal` 为 2 次 / 8.35e4 B，
  多的 512 B 就是 64 个 float 的统计量）
- `loss value is not a gradient`：把 loss 值乘 1e6 再反向，梯度逐位不变
  （即"返回的 loss"不是梯度的输入）
- `--partials` 报每个 rank 的 `||g_partial − g_total||/||g_total||`
  （R=2/4/8 下为 0.62~0.94，说明各卡单独反向拿不到总梯度）
- `--no-loss-gather`：不收集 loss 也照样训练（梯度/权重与参考一致），只是每张卡
  只知道自己 shard 的 loss
- `--no-grad-reduce` 下各 rank 权重发散 + loss 相对参考漂移（反证 (6) 必需）；
  此时 loss 归约退化成 2 次 collective
- `--loss rbal_raw` 下各 rank 仍然逐位同步，但与参考 loss 偏差 ~52%（batch 耦合）
- `--bf16` 走 BF16 计算路径，检查同结论（容差放宽到 bf16 舍入量级）
- `--rows 31 --ranks 3` 不等长 shard（`rbal` 的统计量同步按 `n_r/N` 加权，也一致）
- `--freeze W3`：冻结参数不进梯度桶，payload 8.295e4 → 5.018e4 B/rank/step，训练仍与
  参考一致（冻结参数在两边的值都不变）
- `--cuda --ranks 1` 单卡单 rank 走设备路径（gradient D2H → host 归约 → 设备槽失效
  重传），结论不变

```bash
# 构建（本仓库的 Tape 已静态链接 CUDA 后端，统一走 CMake）
cmake --preset msvc-release
cmake --build --preset msvc-release --target tape_dp_test
./build/msvc-release/Release/tape_dp_test.exe --ranks 4 --steps 20

# 各种 loss 家族
./build/msvc-release/Release/tape_dp_test.exe --loss xent
./build/msvc-release/Release/tape_dp_test.exe --loss mse
./build/msvc-release/Release/tape_dp_test.exe --loss bal
./build/msvc-release/Release/tape_dp_test.exe --loss sumsq
./build/msvc-release/Release/tape_dp_test.exe --loss kl
./build/msvc-release/Release/tape_dp_test.exe --loss rbal      # 同步统计量 → 精确
./build/msvc-release/Release/tape_dp_test.exe --loss rbal_raw  # 不同步统计量 → 偏差

# 反证实验 / 不等长 shard / BF16 / 单 rank CUDA
./build/msvc-release/Release/tape_dp_test.exe --no-grad-reduce --steps 5
./build/msvc-release/Release/tape_dp_test.exe --no-loss-gather --steps 5
./build/msvc-release/Release/tape_dp_test.exe --rows 31 --ranks 3
./build/msvc-release/Release/tape_dp_test.exe --bf16
./build/msvc-release/Release/tape_dp_test.exe --cuda --ranks 1

# 单 Tape 逐阶段跟踪（调试新 loss 家族用）
./build/msvc-release/Release/tape_dp_test.exe --loss mse --probe --steps 2
```

实测（本机，FP32 计算，20 步，4 rank × 8 行，默认 `ce_head`）：

```text
  PASS  init identical on rank 0          max|w_rank0 - w_root| = 0.000e+00
  PASS  init scrambled on ranks>0         max|w_rank1 - w_root| = 2.500e-02
  PASS  broadcast -> weights identical    max|w_r - w_s| = 0.000e+00
  PASS  gathered loss -> one global       max |global_loss_r - global_loss_0| = 0.000e+00
  PASS    local loss != global loss       max |local_loss_r - global_loss| = 1.869e+00
  PASS  global loss == reference          max rel |dL| over 20 steps = 1.135e-07
  PASS  reduced grads == reference        rel |dgrad| = 2.204e-07 (abs 5.960e-08)
  PASS  every rank holds the same grad    max |g_r - g_0| = 0.000e+00
  PASS  ranks stay bitwise in sync        max |w_r - w_s| after 20 steps = 0.000e+00
  PASS  final weights == reference        max |dw| = 9.537e-07
  PASS  loss decreased                    6.282931 -> 3.892867
  PASS  loss value is not a gradient      max|dgrad| after loss value x1e6 = 0.000e+00
  PASS  one collective per step           collectives/step = 1, payload 8.295e+04 B/rank/step
```

通信/耗时（同一次运行）：

```text
  ranks  collectives/step   payload/rank/step   grad reduce ms/step
      4                 1          8.29e4 B        0.071  (loss 折在里面)
      8                 1          8.29e4 B        0.112
```

各 loss 家族（4 rank × 8 行，8 步）：

```text
ce_head  loss 6.28 -> 4.70        rel|dL| 7.6e-08   rel|dgrad| 2.2e-07   |dw| 6.1e-07
xent     loss 6.28 -> 4.70        rel|dL| 1.2e-07   rel|dgrad| 2.2e-07   |dw| 6.1e-07
mse      loss 37.5 -> 26.9        rel|dL| 1.1e-07   rel|dgrad| 1.8e-07   |dw| 4.0e-07
bal      loss 1995 -> 214         rel|dL| 2.1e-07   rel|dgrad| 1.9e-07   |dw| 7.6e-07
sumsq    loss 3045 -> 23.9        rel|dL| 1.0e-07   rel|dgrad| 1.5e-07   |dw| 4.7e-07
kl       loss -8.0e3 -> -9.6e5     rel|dL| 8.1e-08   rel|dgrad| 9.8e-08   |dw| 4.8e-07
rbal     loss 0.0112 -> 0.0291    rel|dL| 1.2e-06   rel|dgrad| 2.3e-07   |dw| 3.5e-06
         （统计量同步后与参考一致；平衡项作为主目标在 lr=0.05 下会过冲，loss 振荡）
rbal_raw 统计量不同步: rel|dL| 5.2e-01（AD-BP 偏差），各 rank 权重仍逐位相同
```

`--no-grad-reduce`：同一份代码，5 步之后

```text
  PASS  global loss drifts (expected!)    max rel |dL| over 5 steps = 2.935e-01
  PASS  ranks drift apart (expected!)     max |w_r - w_s| = 4.855e-01
```

## 限制

- 集合通信只在 host 侧实现（CPU 特征），多卡时应换设备端集合通信。
- `sync_tensor` 是 host 侧集合通信，插在图中间，因此要求 Eager 策略（`forward()`
  的重放会把同步过的统计量重算回本地值）；真多卡时应做成设备端 op。
- **一张卡上放多个 rank（多个线程、多份 Tape）在这个 CUDA 后端上是竞态的**：
  实测约 1/5 次运行会分叉（ranks 之间 `|w_r − w_s|` 达 1e-1 量级），与
  `--no-grad-reduce` 的现象不同（那是协议层面的必然发散）。所以测试默认拒绝这种
  配置（`--cuda --ranks 4` 会报错退出），要用必须加 `--share-device`，那时所有
  对比降为 `INFO` 不参与判定；多 rank 的正确性验证走 CPU 线程（同一套传输层）与
  `--cuda --ranks 1`（单卡设备路径）。这是后端/设备镜像并发的问题，不是协议问题。
- `Comm` 只提供求和 / gather / broadcast / barrier：数据并行够用，模型并行
  需要的 all-to-all 尚未提供。
- `ThreadComm` 只覆盖"同机多 rank"；跨机需要另一个 `Comm` 实现。
- 没有 overlap：前向、反向、集合通信是顺序的（NCCL 的通信/计算重叠属于通信
  层优化）。
- batch 耦合 loss（`router_balance`、MoE 负载均衡、batch-norm 式统计、对比学习
  的跨样本项）不能靠"加权平均各卡标量"还原大 batch 值（AD-BP 偏差）；正确做法是
  `sync_tensor_mean` 先把**充分统计量** all-reduce，再用 `LossMode::GlobalSynced`
  （见上文的 `rbal`）。`sync_tensor` 要由调用者在图上正确的位置调一次；不做就是
  `rbal_raw` 那种偏差。协议不会静默给出正确的假象。
- 只覆盖"逐样本可分解 + 求和/加权平均"的归约：模型并行需要的 all-to-all、
  变长 shard 的 padding/采样器、梯度压缩等都不在内。
