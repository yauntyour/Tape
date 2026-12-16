# Tape 示例

按编号拆分为 5 个自包含的 C++ 示例 + 1 个 PyTorch 校验脚本。CPU 侧只依赖
`Tape.hpp` + OpenBLAS（可选）；要跑 `--cuda` 需用 `cmake -DTAPE_ENABLE_CUDA=ON`
构建（CUDA 内核由 nvcc 编译，运行期需要 CUDA 的 `cudart`/`cublas` 动态库）。

| 文件 | 内容 | 设备 |
|---|---|---|
| [`example1.cpp`](example1.cpp) | 精简 GPT：2 层 pre-norm、因果 MHA、GELU FFN、tied head；训练 + safetensors 导出 | 自动 / `--cpu` / `--cuda` |
| [`example2.cpp`](example2.cpp) | 自描述模型包 `Tape::model::capture/save/load`、参数自动分配、优化器 attach | 自动 |
| [`example3.cpp`](example3.cpp) | MoE：dispatch → gather → stack → grouped_linear → scatter + 反向 | CPU |
| [`example4.cpp`](example4.cpp) | GLA / Retention / GDN / KDA 前向 + 反向 | CPU |
| [`example5.cpp`](example5.cpp) | AdamW → `register_algo("signsgd")` → `cfg["step"]` 钩子 / clip | CPU |
| [`gpt_torch_check.py`](gpt_torch_check.py) | PyTorch 重建同构 GPT，`strict=True` 加载 C++ 权重，比较 logits/loss/梯度 | CPU/CUDA |

## 编译

```bash
mkdir -p example/build
for i in 1 2 3 4 5; do
  g++ -O3 -march=native -fno-math-errno -std=c++26 -fopenmp -I. \
      example/example$i.cpp -lopenblas -o example/build/example$i.exe
done
```

或 CMake：

```bash
cmake -S . -B build -DTAPE_BUILD_EXAMPLES=ON
cmake --build build --target tape_example1 -j     # tape_example1 .. tape_example5
./build/example/tape_example1 --steps 60
```

## 运行

```bash
./example/build/example1.exe --help
./example/build/example1.exe --steps 60              # GPT，自动 CUDA/CPU
./example/build/example1.exe --cpu --steps 60        # 强制 CPU
./example/build/example1.exe --cuda --steps 60       # 强制 CUDA
./example/build/example2.exe --cpu                   # 或 --cuda
./example/build/example3.exe                         # MoE
./example/build/example4.exe                         # 线性注意力
./example/build/example5.exe                         # 优化器扩展
```

CUDA 运行时若找不到 CUDA 的动态库（`cudart64_*.dll` / `cublas64_*.dll` /
`cublasLt64_*.dll`），把 CUDA 的 `bin` 目录加进 PATH：

```bash
export PATH="/d/x64/CUDA Kit/CUDA134/bin/x64:$PATH"
```

## example1：精简 GPT

```text
x = tok_emb[ids] + pos_emb[pos]
for block in 2:
    h = h + Attn(RMSNorm(h))       # 4 heads, Dh=16, causal, scale=1/sqrt(Dh)
    h = h + MLP(RMSNorm(h))        # Linear(D,F) -> GELU(tanh) -> Linear(F,D)
logits = RMSNorm(h) @ tok_emb.weightᵀ   # tied head
loss = cross_entropy(logits, targets)
B=4, S=16, D=64, H=4, Dh=16, F=256, V=128, layers=2
```

参数使用 PyTorch `state_dict` 命名（`tok_emb.weight`、`blocks.0.attn.q_proj.weight`…）。
默认 BF16 计算 + FP32 master，训练后切 FP32 导出：

- `example/build/gpt.safetensors`：23 个参数张量 + `grad.<name>` + `ref.logits` + `ref.loss`
- `example/build/gpt_config.json`
- `example/build/gpt_batch.json`

本机 60 步（CUDA，27 个算子 GPU + 3 个 CPU 回退）：

```text
params: 108480
ops: 27 on GPU, 3 CPU fallback (attention + cross-entropy)
train loss: 4.853251 -> 0.044180
FP32 reference loss: 0.041276
```

### PyTorch 兼容性验证

```bash
python example/gpt_torch_check.py --dir example/build          # PyTorch CPU
python example/gpt_torch_check.py --dir example/build --device cuda
```

```text
checkpoint: 23 tensors (loaded with safetensors), model: 23 tensors
logits  max|Δ| = 2.384e-06   mean|Δ| = 4.475e-07
loss    |Δ|    = 4.843e-08   (Tape 0.041276 / torch 0.041276)
gradients (worst 5):
  tok_emb.weight                   8.009e-08
  ln_f.weight                      1.001e-08
  ...
PASS: Tape weights reproduce exactly in PyTorch (atol 0.0005)
```

验证了参数布局、tied embedding/head、RMSNorm、GELU(tanh)、因果 MHA、
cross-entropy 的前向与反向语义。CUDA 后端覆盖 `linear / matmul / bias_add /
add / silu / gelu_tanh / embedding / gather / rmsnorm / ce_head / AdamW`；GPT 中的
MHA 与 `cross_entropy` 走 CPU 回退（混合图自动同步）。

## 其他说明

- 随机/填充张量、设备选择、CLI、范数与 safetensors 读写都在 `Tape::util` /
  `Tape::io`（底层 TensorN/core/HF，内置 json.hpp），示例不再重复实现。
- 固定随机 batch 用于演示 loss 下降与可复现的 PyTorch 对齐；真实训练请按 batch
  重建图或扩展为运行时 token 输入。
- `gpt_torch_check.py` 使用 PyTorch 生态的 `safetensors` 包（`pip install safetensors`）。
- `example/build/` 是生成目录，可随时删除后重新运行。
