# 工具集与权重 I/O

示例里重复出现的「随机张量、设备选择、梯度范数、参数计数、CLI、safetensors
writer」已经蒸进引擎：

- `Tape::util`：张量工厂、设备选择、范数、CLI；
- `Optimizer::num_params()`：参数元素数；
- `Tape::io`：safetensors 读写（薄封装，底层是 `TensorN/core/HF`）。

## 1. `Tape::util`

```cpp
#include "Tape.hpp"
std::mt19937 rng(1234);

auto w = Tape::util::randn<float>({256, 64}, 0.02f, rng);
auto b = Tape::util::filled<float>({256}, 0.f);
auto u = Tape::util::urand<float>({4}, -1.f, 1.f, rng);
double n = Tape::util::norm(w);

Tape<float> t;
std::string why;
bool cuda = Tape::util::select_device(t, Tape::util::DevicePreference::Auto, &why);
std::cout << Tape::util::device_string(cuda);
```

- `DevicePreference::{Auto, CPU, CUDA}`：`Auto` 失败返回 false 并给出 `why`；
  `CUDA` 失败会抛异常。
- `device_string` 输出 `CUDA (sm 12.0)` 或 `CPU (8 threads)`。
- CLI 小工具：`has_flag`、`str_arg`、`int_arg`（示例共用）。
- `norm` 是梯度/张量的 L2 范数。

## 2. 参数计数

```cpp
size_t n = opt.num_params();   // 所有 master 的元素总数
```

## 3. `Tape::io`：safetensors

底层直接复用 [`TensorN/core/HF/safetensors.hpp`](../TensorN/core/HF/safetensors.hpp)，
它支持：

- F32/F64/F16/BF16/TF32/FP8/I8…I64/U8…U64；
- `__metadata__`、data_offsets；
- 分片读写（`model.safetensors-00001-of-00002...`）；
- `save_safetensors_multi` / `load_safetensors_multi` / `load_safetensors_raw`。

Tape 侧是薄封装：

```cpp
Tape::io::SafeTensorsWriter w;
w.add("W", t.tensor("W"));
w.add("grad.W", t.grad("W"));
w.save("model.safetensors");

auto all = Tape::io::load_safetensors<float>("model.safetensors"); // 全部张量
```

- `SafeTensorsWriter` 当前写 F32；其他 dtype 可直接调用
  `TensorN::save_safetensors_multi`。
- `load_safetensors<T>` 读全部张量并转换为 T；混合 dtype 用
  `TensorN::load_safetensors_raw`。
- 分片用 `TensorN::save_safetensors_sharded` / `load_safetensors_sharded`。
- `Tape::io::save_safetensors(path, vector<pair<string, Tensor<float>>>)` 是
  多张量入口。
- 基准的共享权重也使用 safetensors：`tools/bench_torch.py --save` 生成，
  `tools/bench_tape.cpp` 用 TensorN HF 读取。

### 自包含依赖

`TensorN/core/HF/safetensors.hpp` 原先 `#include <nlohmann/json.hpp>`，需要外部
头文件路径。现在把官方 **single-header** `json.hpp`（nlohmann/json 3.11.3）放在
`TensorN/core/HF/json.hpp`，并把包含改成：

```cpp
#include "../tensor.hpp"
#include "json.hpp"
```

因此 HF 目录自包含，Tape 的构建只需 `-I.`，不需要额外的 nlohmann 路径。

`TensorN/core/cnpy/cnpy.hpp` 也已作为普通单头文件直接纳入树中（不再是 git
子模块），用于 `.npy/.npz` 读写；它依赖 zlib，使用方需要自行链接 `-lz`。

## 4. 边界：模型包不是权重格式

`Tape::model` 的 `.tpkg` 是“图拓扑 + 参数 + targets”的容器；纯权重/激活交换
（例如与 PyTorch 互操作）请用 safetensors（`Tape::io` / TensorN/core/HF）。
两者不是重复实现：一个是模型容器，一个是权重格式。

## 5. 验证

`tests/utilities.cpp`：

- `randn/urand/filled` 的 shape、范围；
- `norm`、`select_device(CPU)`、`device_string`、CLI 解析；
- `Optimizer::num_params()`；
- `SafeTensorsWriter` 写入 → `Tape::io::load_safetensors` 读回，shape/数值逐元素一致。

运行：

```bash
tests/run_tests.sh      # 包含 utilities
```

GPT 示例的 safetensors 仍由 PyTorch `safetensors` 包严格加载，验证跨生态兼容。
