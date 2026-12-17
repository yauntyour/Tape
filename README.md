# Tape

> 基于 **TensorN** 的 C++20 计算图引擎：用一套零拷贝算子描述符，同时支撑
> 编译期展开、动态数据流并行与原生 CUDA 执行。

Tape 把「模型张量」「算子」「梯度」放进同一组哈希表，用 `operator|` 组成张量流
DSL；编译期固定的图与运行时循环构造的图落到**同一份**执行记录上。CPU 侧走
OpenBLAS + OpenMP；GPU 侧由 `ops/cuda.hpp` 直接链接 cudart + cuBLASLt 与 `ops/*.cu`
内核（早期 NVRTC/Driver 运行时加载方案已被替换）。没有 CUDA 工具链时
`ops/cuda_stub.hpp` 接管，构建与运行都回到纯 CPU。

## 架构

![Tape 引擎架构](example/architecture.png)

> 前端 -> 图核心 -> 调度器 -> 分发与精度 -> 后端；Engine Services 与执行流正交。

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
| 模块组合 | `Tape::Scope` / `merge()`：模块各自是子 Tape（共享同一张图、可独立开发单测），算子按构建顺序并入同一 op 列表 → 一次 `forward()`/`backward()`/优化器 |
| MoA | 两阶段 token 级 SwiGLU 专家混合：up 路由 → 混合 → down 路由（携带 up logits 残差）→ 混合；解析梯度，两个平衡项融合为一个 aux 标量 |
| 线性注意力 | GLA / Retention / DeltaNet / GDN / KDA 统一 gated-delta 递推 + 反向伴随；FCDA 流控变体；分头 ELU+1 分块前缀变体 |
| FCDA 支撑 | `fcda_erase`（平行于键的擦除方向 + 写入增益截顶）、`heads_split`/`heads_merge`（位置主序 ↔ 头主序）、`unit_norm_heads`（逐头单位化键）、`expand_heads`（逐 token 门 → 逐头） |
| 层间路由 | `summary` / `take_col` / `row_scale` / `scalar_scale` / `router_balance`：序列级路由评分、门控与均衡损失原语 |
| 原生 CUDA | 宿主侧 `ops/cuda.hpp` + 内核 `ops/*.cu`（nvcc 静态链接 cudart/cuBLASLt）；设备镜像懒同步、CUDA Graph 捕获重放、PDL；BF16 语义与 CPU autocast 完全一致；无 CUDA 时 `ops/cuda_stub.hpp` 接管 |
| 自描述模型包 | `Tape::model::capture/save/load`：参数 manifest + 层拓扑 + 属性；加载时自动分配参数并重建图 |
| 工具集与 I/O | `Tape::util`（随机/设备/范数/CLI）+ `Tape::io` safetensors（复用 TensorN/core/HF，内置 single-header json.hpp） |
| PyTorch 互操作 | 训练后导出 safetensors（PyTorch state_dict 命名）；PyTorch 可 `strict=True` 加载并复现 logits/loss/梯度（~1e-6 / ~1e-8） |
| 可观测性 | 前向/反向/优化器分段时间、Host RSS、设备分配峰值、loss 对齐 |
| 数据并行 | `Tape::dist`：`Comm`（rank/world/barrier/all_reduce_sum/all_gather/broadcast）+ `DataParallel` 一步协议——相同初始化 → 广播 → 本地 loss → 本地反向（`n_r/N` 本地算）→ **一次**梯度桶全归约（loss 搭便车回来）→ 更新；与 loss 家族无关（CE / MSE / aux / sum 各按其归一化形状落因子，见 `LossMode`），batch 耦合 loss 用 `sync_tensor_mean` 先归约充分统计量 + `LossMode::GlobalSynced`；`ThreadComm` 用同进程多线程即可在单卡机器上验证 |
| 分词器 | `Tape::text::BPETokenizer`：原生 BPE，直接读 HF `tokenizer.json`（三类预分词 + NFC 归一化 + added_tokens trie），**与 `huggingface/tokenizers` 逐 token 一致**，无 Python；id 化合并 + 布隆过滤器 + 线程局部词缓存（MSVC encode **1.38 → 0.197 ms**），另有并行 `encode_batch` / `encode_batch_fast` |
| 聊天模板（Jinja） | `Tape::text::jinja` 是自足的 Jinja2 子集引擎（宏、`namespace`、`loop.*`、切片、`is` 测试、常用过滤器、空白控制）；`ChatTemplate` 直接渲染 HF `chat_template`，内置 Qwen3.5 模板，多模态消息自动插入视觉块 |
| 多模态 | `Tape::vision`：stb_image 解码 → `smart_resize` → 可分离双三次（tap 预计算，**4.9 → 1.97 ms / 2.5×**）→ 归一化 → patch 编号；`VisionModel` 把 ViT + merger 搭成标准 Tape 子图，同尺寸图像**复用算子列表**只重放 `forward()` |
| mRoPE | `Tape::multimodal::build_mrope_positions`：文本 + 图像混合序列的三轴位置与 `rope_delta`（decode 增量步位置） |
| 算子后端 | 新增算子（`gelu`/`layernorm`/`mha`/`reshape`/`vision_pos_embed`/`vision_rope`）是 C++ Native + CUDA 双端；`vision_patch_embed` 的投影 GEMM 另有一条 `cblas_sgemm` 快路径（前向 / dPatch / dW）。BLAS 只覆盖稠密线性代数，逐元素/归约/重排算子没有第三方 BLAS 入口（对照表见 `docs/text_multimodal.md`）。CUDA 侧 `tape_mha_*` 用在线 softmax（只存 `lse`/`D`，不落 S×S 概率矩阵） |
| 纯 CPU 可构建 | `ops/cuda_stub.hpp` 在无 CUDA 头文件（或 `-DTAPE_NO_CUDA`）时代替真实后端：同一套 `cuda_be::Backend` 接口、`ok()==false`、全部走 CPU，`#include "Tape.hpp"` 不再需要 CUDA SDK |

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

- C++20 编译器：**最低 GCC 11 / Clang 14 / MSVC 19.29**（推荐 GCC 12+；在
  MSYS2 UCRT64 g++ 16.2 与 WSL2 Arch g++ 16.2.1 上验证）。这是**实测**的下限：整棵树在
  `-std=c++20` 下编译通过且 `ctest` 15/15 全绿，`-std=c++23` / `-std=c++26` 同样能编，
  而 `-std=c++17` 直接崩在 `std::span` / `consteval` / requires 子句 / `std::ranges` /
  类类型 NTTP / `std::rotl` / `std::countr_zero` / `std::jthread` 上。
  默认就按最低标准 `-std=c++20` 传（老工具链也能编，云端 GCC 11 镜像很常见）；
  想用更新的模式加 `-DTAPE_CXX_FLAG=-std=c++23`（或 `-std=c++26`）。
  **编译器自动回退**（Unix 默认开，`-DTAPE_AUTO_COMPILER=OFF` 关闭）：`project()` 之前先用
  同一段探测源码试默认的 `c++`/`g++`/`clang++`，若它编不过，就按 `g++-12 … g++-16`、
  `clang++-14 … clang++-20`、`g++`/`clang++` 的顺序找机器上第一个能编过的并自动选用
  （显式 `-DCMAKE_CXX_COMPILER=…` 或 `CXX` 环境变量优先，不会被覆盖）
- CMake 3.27+（`cmake_minimum_required(VERSION 3.27)`；在 3.27 与 4.5.1 上验证）
- OpenMP（可选但推荐）
- OpenBLAS（可选；检测到 `cblas.h` **且**找得到库时自动启用，否则使用内置分块 SIMD GEMM；`-DTAPE_REQUIRE_BLAS=ON` 可把"没找到"从静默降级变成配置期报错）
- CUDA 工具链（可选，仅 `TAPE_ENABLE_CUDA=ON` 时需要）：nvcc + cudart + cuBLAS/cuBLASLt
- Python 3.10+（仅基准/绘图/校验：`torch`, `safetensors`, `numpy`, `psutil`, `matplotlib`）

> 没有 CUDA SDK 也能构建：`ops/ops.hpp` 会退回惰性的 `ops/cuda_stub.hpp`
> （同一套后端接口、`ok()==false`、全部走 CPU）。要真的编译 CUDA 内核，用
> `cmake -DTAPE_ENABLE_CUDA=ON`（或 `-DTAPE_HAS_CUDA=1` 并自行编译 `ops/*.cu`）。

### 头文件方式

```bash
g++ -O3 -march=native -fno-math-errno -std=c++20 -fopenmp \
    -I. your_model.cpp -lopenblas -o model
# OpenBLAS 不在默认搜索路径时，再补 -I<prefix>/include -L<prefix>/lib
```

### CMake

```cmake
add_subdirectory(Tape)
target_link_libraries(my_app PRIVATE Tape::Tape)
```

`CMakeLists.txt` 会自动探测 OpenMP/BLAS，并把 `tests/` 下的自检程序注册进 CTest。
BLAS 探测分两半——链接库（`find_package(BLAS)` / `find_library(openblas)`）与头文件
（`find_path(.../cblas.h)`）。只有两半都找到，CMake 才定义 `TAPE_HAS_OPENBLAS=1` 并把库和
头文件目录一起挂到 `Tape::Blas` 接口目标上；缺任一半就是 `TAPE_HAS_OPENBLAS=0`，全部
FP32 GEMM 退回便携内核。头文件不再各自用 `__has_include` 猜，所以"编译进 cblas 调用、
却没链上库"这种 `undefined reference to cblas_sgemm` 不可能再发生；自己建目标时照抄
`target_link_libraries(<tgt> PRIVATE Tape::Blas)` 即可（它会一并带上 OpenBLAS）。
配置输出里应能看到 `Tape: BLAS found (...)`（或 `Tape: OpenBLAS ...`）、
`Tape: cblas.h in ...` 与 `Tape: CPU BLAS backend enabled (...)` 三行，
加 `-DTAPE_REQUIRE_BLAS=ON` 则把降级直接变成配置期 `FATAL_ERROR`。
MSVC 上还会忽略来自 MinGW/MSYS2 前缀的候选：CMake 的 Windows 默认搜索后缀含 `.a`，
于是只要 PATH 上有 `msys2/ucrt64/bin`，`find_library(openblas)` 就会返回
`.../ucrt64/lib/libopenblas.a`（MinGW 归档，MSVC 链接不了）、`find_path` 也会返回对应的
MinGW 头文件目录。现在 MSVC 只用 `""` 前缀 + `.lib` 后缀搜索，并丢弃
`/msys2/ /msys64/ /mingw*/ /ucrt64/ /clang*/` 下的候选（MinGW 构建不受影响，照旧命中；
Windows 上的 CUDA 本来也要求 MSVC 作为 host 编译器）。
CUDA 后端是可选项：`-DTAPE_ENABLE_CUDA=ON` 时用 nvcc 编译 `ops/*.cu` 并链接
cudart/cuBLAS；默认 OFF，走 `ops/cuda_stub.hpp` 的纯 CPU 构建（不需要 CUDA SDK）。

```bash
# CPU-only（Windows / Linux / WSL 通用）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 带 CUDA 后端（Windows 上 nvcc 需要 MSVC 作为宿主编译器；vcpkg 提供 OpenBLAS）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTAPE_ENABLE_CUDA=ON -DTAPE_REQUIRE_BLAS=ON \
      -DCMAKE_TOOLCHAIN_FILE=/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build -j
ctest --test-dir build --output-on-failure

# WSL / Linux（Arch: pacman -S openblas；Debian: apt install libopenblas-dev）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTAPE_REQUIRE_BLAS=ON
cmake --build build -j && ctest --test-dir build --output-on-failure

# 示例
cmake -S . -B build -DTAPE_BUILD_EXAMPLES=ON
cmake --build build --target tape_example1 -j
./build/example/tape_example1 --steps 60

# 一键跑完 ctest 全部自检 + 5 个示例（缺 build 会先配置/构建，最后给汇总表）
./tests/run_all_tests.sh
```

构建要点：

* **C++ 标准怎么选**：默认就是实测的最低标准 `-std=c++20`（MSVC `/std:c++20`）。
  `CMakeLists.txt` 不写 `target_compile_features(...)`，而是现场编译一段 Tape 用到的语言子集
  （concepts / `std::span` / `consteval` 函数 / consteval 构造的类类型 NTTP）来探测
  `-std=c++20` / `-std=c++2a`，再用 `target_compile_options` 传给每个 target，所以
  「编译器认这个开关但标准库太老」会在配置期被抓住。
  **版本自动回退**：这段探测在 `project()` **之前**先跑一次（编译器一旦被 CMake 探测写进
  cache 就改不动了）：默认的 `c++`/`g++`/`clang++` 编不过时，按
  `g++-12 g++-13 g++-14 g++-15 g++-16` → `clang++-14 … clang++-20` → `g++`/`clang++`
  的顺序挑第一个能编过的，打印
  `Tape: default C++ compiler '…' cannot build Tape's C++20 subset; using '…' instead`，
  并用它继续配置；显式 `-DCMAKE_CXX_COMPILER=…` 或 `CXX` 环境变量优先，
  `-DTAPE_AUTO_COMPILER=OFF` 可关掉回退。都找不到时才报错并列出可用编译器与重配命令。
  这样 CMake 3.27（Ubuntu 22.04 自带）不会卡在 `cxx_std_26 is not known to CXX compiler`，
  老机器上装了新编译器也不必手工指定。想升到更新的语言模式：
  `-DTAPE_CXX_FLAG=-std=c++23` 或 `-std=c++26`（都能编过，实测 15/15）。
* **nvcc 的宿主编译器**：Windows 上 nvcc 只能驱动 MSVC 的 `cl.exe`。用 MinGW/g++ 时
  `-DTAPE_ENABLE_CUDA=ON` 会在配置期直接给出可操作的报错；没有 nvcc 的机器仍可用
  `tests/vision_kernels.cpp` + `tests/emu` 的宿主机 CUDA 模拟验证内核算术。
* **OpenBLAS 的并发安全**：vcpkg 的 OpenBLAS 端口按 `USE_THREAD=OFF` /
  `USE_LOCKING=OFF` 构建，库内部没有锁，多个线程同时进 `cblas_sgemm` 会互相踩内存
  （数据并行 rank 线程会撞上）。Tape 因此把所有 FP32 GEMM 走了进程级锁
  （`mm::sgemm_serialized`）；换成带锁的 OpenBLAS/MKL 时可以用 `TAPE_BLAS_LOCK=0`
  关掉锁换并行度。
* **TF32 默认关闭**：`cublasGemmEx` 默认 `CUBLAS_COMPUTE_32F`，与 CPU 结果对齐到
  ~1e-7；`TAPE_TF32=1` 才启用 TF32 张量核（快，但结果偏 ~1e-3，对齐测试默认不开）。
  误差来源用 `tools/tf32_probe.cpp` 量化：GPU(TF32) 与「操作数先舍入到 10 位尾数再
  精确点积」的软件模拟一致到 1e-7，说明误差全部来自操作数尾数截断（≤2^-11 = 4.88e-4），
  累加仍是 FP32；细节见 [CUDA 后端](docs/cuda_backend.md) 文首。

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
opt.backward(loss, tp::BackwardConfig{.ce_scale = 1.f, .accum_scale = 1.f});
opt.step(1e-3f);
```

- **`Var<T>` 就是它的名字**：凡是吃张量名的地方（适配器右操作数、`Tape::run` 的输入、
  `tensor/grad/backward/set/has`）都可以直接传 `Var`，不必再写 `.key()`；`key()`
  仍在（返回 `const std::string&`，零拷贝），只作为需要显式取名的逃生口。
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

## 文本与多模态

`#include "Tape.hpp"` 即可用，无需 Python 侧组件：

```cpp
namespace tx = Tape::text;

tx::BPETokenizer tok;
tok.load("tokenizer.json");                       // HF tokenizer.json，原生 BPE
tx::ChatMessage m;
m.role = "user";
m.content_parts = {{"image", ""}, {"text", "这张图里有什么？"}};
std::string prompt = tx::render_qwen_chat({m});   // Jinja 渲染 HF chat_template
auto ids = tok.encode(prompt, /*with_special=*/false);
```

视觉侧同样是一张 Tape 图（ViT + merger，权重按 `model.visual.*` 原名读入）：

```cpp
Tape::vision::VisionModel vm;
vm.load("Qwen3.5-0.8B");                          // config.json + model.safetensors
Tape::vision::LoadedImage img;
Tape::vision::load_image("cat.jpg", img);
auto prep = Tape::vision::prepare_image(img);     // smart_resize → 双三次 → 归一化 → patch 编号
auto feat = vm.forward(prep);                     // [n_tokens, out_hidden]
```

聊天模板由内置的 Jinja 引擎（`text/jinja.hpp`：宏、`namespace`、`loop.*`、切片、
`is` 测试、常用过滤器、空白控制）渲染，换模型只需
`ChatTemplate::from_tokenizer_config("tokenizer_config.json")`。

| 引擎服务 | 头文件 | 非算子开销（`tools/bench_text.cpp`） |
|---|---|---|
| BPE 分词 `encode` | `text/tokenizer.hpp` | 50,688 字符 → **0.197 ms**（id 化合并 + 词缓存） |
| 聊天模板渲染 | `text/jinja.hpp` + `text/chat.hpp` | 13 条消息 → **0.081 ms** |
| 图像预处理 | `multimodal/image.hpp` | 500×375 → 768×576 → **2.79 ms**（tap 预计算） |
| 视觉塔重放 | `multimodal/vision.hpp` | 同网格尺寸复用算子列表，只更新 `pixels` |

（MSVC 19.52 + `/std:c++latest` 数字；分词器还有确定性校验：四种 `tokenizer.json`
（GPT-2 / Minimind / Qwen / yi64k）在 5.2 MB 语料上约 1650 万个 id 与 HF `tokenizers`
逐 token 完全一致，见 `docs/text_multimodal.md`。）

新增算子（`gelu`/`layernorm`/`mha`/`reshape`/`vision_patch_embed`/`vision_pos_embed`/
`vision_rope`）的 CPU 内核是自足的 C++ Native 实现（`ops/vision.hpp`、`ops/norm.hpp`、
`ops/elementwise.hpp`、`ops/attention.hpp`），CUDA 侧在 `ops/cuda_vision.cu`
（由 `ops/cuda.hpp` 分发）。OpenBLAS 只加在 `vision_patch_embed` 的投影 GEMM 上
（前向 / dPatch / dW 三条 `cblas_sgemm`）：其余几个是逐元素、归约或 gather 类算子，
BLAS 没有对应入口；`mha` 的 QKᵀ/PV 虽是 GEMM，但每头很小，且 vcpkg 的 OpenBLAS
无锁、必须走 `mm::sgemm_serialized` 的进程级锁，按 head 并发反而串行化。

详见 [文本与多模态](docs/text_multimodal.md)。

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

`ops/cuda.hpp` 是后端宿主侧，内核在 `ops/cuda_kernels.cu` / `cuda_ops.cu` / `cuda_ops2.cu` /
`cuda_vision.cu`，由 nvcc 与 cudart/cuBLASLt 静态链接：

1. 张量仍是 host-resident；按 `(tape, namespace, name)` 维护设备镜像，懒 H2D/D2H。
2. 所有内核/拷贝在一条非阻塞流上排队；支持 PDL（programmatic dependent launch）。
3. GEMM 走 cuBLASLt（按形状缓存 descriptor/algo + 常驻 workspace），退化到 `cublasSgemm`。
4. 反复执行的图可被 **CUDA Graph** 捕获重放（`TAPE_CUDA_GRAPH=0` 关闭）。
5. BF16 语义与 CPU 完全一致：有效输入/权重舍入、FP32 GEMM、输出再舍入。
6. 未覆盖的算子自动回退 CPU，并按其输入/梯度做按需同步。

支持：`linear`、`matmul`、`bias_add`、`add`、`silu`、`gelu`、`gelu_tanh`、`embedding`、
`gather`、`rmsnorm`、`layernorm`、`mha`（因果/双向）、`reshape`、`softmax`、`split_qkv`、
`heads_split/merge`、`unit_norm_heads`、`expand_heads`、`row_scale`、`scalar_scale`、
`take_col`、`summary`、`router_balance`、`fcda(_erase)`、`moa`、`scatter`、分块 `ce_head`、
`vision_patch_embed`、`vision_pos_embed`、`vision_rope`、`AdamW`、`Muon`。

> 没有 CUDA 工具链（或 Windows 上没有 MSVC 供 nvcc 使用）时，`ops/ops.hpp` 会退回
> `ops/cuda_stub.hpp`：同一套接口、`ok()==false`、全部走 CPU，构建不需要 CUDA SDK。

```cpp
TT t;
t.set_device(TT::Device::CUDA);   // 初始化失败会抛错
// ... 构图与训练同 CPU ...
t.sync();                         // 显式等待设备工作
```

> 构建期需要 CUDA Toolkit（nvcc + 头文件/库，配合 `-DTAPE_ENABLE_CUDA=ON`）；运行期需要
> CUDA Toolkit 的动态库 `cudart64_*.dll` / `cublas64_*.dll` / `cublasLt64_*.dll`
> （驱动 `nvcuda.dll` 随显卡驱动安装）。这些库不在 `PATH` 中时把 CUDA 的 `bin` 目录加进去。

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
g++ -O3 -march=native -fno-math-errno -std=c++20 -fopenmp -I. example/example1.cpp -lopenblas -o example/build/example1.exe
OMP_NUM_THREADS=8 ./example/build/example1.exe --steps 60     # 自动选择
python example/gpt_torch_check.py --dir example/build
```

## 文件结构

```text
Tape.hpp                 # 引擎：Var / Tape / Optimizer / DataflowPool / static_graph / flow / model
text/
  tokenizer.hpp          # 原生 BPE：tokenizer.json（三类预分词 + NFC）、与 HF 逐 token 一致、批处理
  nfc.hpp                # Unicode NFC 归一化表与算法（normalizer: NFC）
  unicode.hpp            # \p{L}/\p{M}/\p{N} 与空白判定
  jinja.hpp              # Jinja2 子集引擎（词法/语法/求值 + 过滤器）
  chat.hpp qwen35_template.hpp  # ChatTemplate / ChatMessage，内置 Qwen3.5 模板
multimodal/
  image.hpp              # stb_image 解码、smart_resize、双三次、归一化、patch 编号
  mrope.hpp              # 文本+图像三轴位置与 rope_delta
  vision.hpp             # ViT + merger 子图（VisionModel）
ops/
  ops.hpp                # 算子描述符、ExecContext、精度契约、OpenMP 协作
  elementwise.hpp        # 一元/二元、激活、scale/clamp/swiglu/l2norm
  matmul.hpp             # GEMM / linear / bias / permute（OpenBLAS + SIMD 回退）
  norm.hpp softmax.hpp   # LayerNorm / RMSNorm / softmax / log_softmax / topk
  loss.hpp               # CE / MSE / KL / balance + 分块 ce_head
  embedding.hpp rope.hpp # embedding/gather/scatter、RoPE
  attention.hpp          # 因果/双向 MHA、线性注意力族、头主序重排/单位化、FCDA
  delta.hpp              # GLA / Retention / DeltaNet / GDN / KDA / FCDA 递推 + 伴随、FCDA 擦除门
  moe.hpp                # MoE dispatch/stack/grouped_linear
  moa.hpp                # 两阶段 MoA（SwiGLU 专家混合 + 双平衡项 aux）
  route.hpp              # 层间路由原语：summary/take_col/row_scale/scalar_scale/router_balance
  reduction.hpp          # 归约/argmax
  vision.hpp             # vision_patch_embed / vision_pos_embed / vision_rope / reshape
  cuda.hpp               # 原生 CUDA 后端（cudart + cuBLAS/cuBLASLt，设备镜像，CUDA Graph/PDL）
  cuda_kernels.cu        # 基础内核：fill/round/emb/layernorm/ce/adamw/muon/…
  cuda_ops.cu cuda_ops2.cu  # MetaModel 侧算子内核（softmax/heads/scatter/fcda/moa/moe）
  cuda_vision.cu         # 视觉/文本新算子的 CUDA 内核（gelu-exact/layernorm/mha/vision_*）
  cuda_launch.hpp cuda_ops_launch.hpp  # 内核的 extern "C" 启动器声明（宿主与 nvcc 共享）
  cuda_pdl.cuh           # Programmatic Dependent Launch 辅助
  cuda_stub.hpp          # 无 CUDA 时的惰性后端（CPU-only 构建）
TensorN/                 # TensorN 子模块（tensor/operations/BLAS/HF + json.hpp + cnpy）
parallel/
  data_parallel.hpp      # 数据并行：Comm 传输接口 + ThreadComm（同进程多线程）+ DataParallel 一步协议
tests/                   # 9 组算子/优化器测试 + 数据并行 + 文本/多模态 + 内核宿主模拟（emu/）
                         #   + CUDA 对齐（cuda_parity / cuda_vision_parity，需 TAPE_ENABLE_CUDA）
                         #   + run_tests.sh（g++/MinGW CPU-only 脚本版）
tools/                   # 基准与绘图脚本（bench_tape/bench_torch/plot_benchmark、bench_text、
                         #   bench_fusion：融合 on/off 的 A/B 基准、tf32_probe）
example/                 # example1..5（GPT/模型包/MoE/线性注意力/优化器）+ PyTorch 校验 + 架构图/基准图
docs/                    # 设计指南、CUDA 后端、数据并行、文本与多模态、模型包、工具集、基准报告
```

## 验证

- **三套构建跑同一组用例**（自检程序 `exit code 0 == 通过`，CMake 注册进 CTest）：

  | 环境 | 工具链 | 结果 |
  |---|---|---|
  | Windows + MSVC 19.52 + Ninja + nvcc(sm_120) + vcpkg OpenBLAS | 完整构建（`-DTAPE_ENABLE_CUDA=ON`） | `ctest` **17/17**（含 `cuda_parity`、`cuda_vision_parity`、`linear_ce` 的 CUDA 分支） |
  | Windows + MinGW g++ 16.2 + MSYS2 OpenBLAS | `tests/run_tests.sh`（CPU-only） | **15/15** |
  | WSL2 Arch Linux + GCC 16.2.1 + CMake 4.5.1 | 无 OpenBLAS（走便携分块 SIMD GEMM）、CPU-only | `ctest` **15/15** |

  WSL 那套跑通时顺带修掉了一处 LP64 问题：CUDA 启动器的索引/目标参数原先写成
  `long long *`，而 Linux 上 `int64_t` 是 `long`，`tests/vision_kernels.cpp`（把 `.cu`
  当普通 C++ 编译）直接编译失败；现在统一为 `int64_t *`。
- `tests/cuda_vision_parity.cpp`：文本/多模态算子（`gelu` exact/`layernorm`/`dense_mha`/
  `reshape`/`vision_*`）的同一张图分别建在 CPU tape 与 CUDA tape 上，前向输出与输入
  梯度对齐到 ≤1.7e-7 —— `ops/cuda.hpp` 的分发与设备镜像记账在真实 GPU 上的端到端验证。
- 9 组算子/精度/优化器/MoE/MoA/权重版本测试：基础算子、扩展算子、BF16 门控、
  GLA/GDN/KDA/FCDA、flow/ranges、优化器/CE/autocast、MoE 组合、权重缓存版本化，
  以及 MoA（对独立 host 参考实现的前向语义 + 梯度）、分头 ELU+1 线性注意力
  （梯度、因果性、Dk=1 时与精确前缀注意力一致）、路由原语（summary/take_col/
  row_scale/scalar_scale/router_balance 的数值与梯度）、FCDA（首 token 闭式解、
  八路输入梯度、因果性、擦除不变量 `b·κ = β‖κ‖²/(‖κ‖+ε)`）、头主序重排与逐头单位化。
- 自描述模型包：capture/save/load、参数自动分配、loss/梯度一致、targets 覆盖。
- 工具集与 I/O：随机/设备/范数/CLI、`num_params`、safetensors 写入→读回逐元素一致。
- PyTorch 互操作：C++ 训练的精简 GPT 导出 safetensors，PyTorch `strict=True`
  加载并复现 logits（~1e-6）、loss 与梯度（~1e-8）。
- CUDA 对齐测试：同权重下 CPU/CUDA 的 loss 与前向逐位一致，反向梯度最大误差 < 1e-7。
- 数据并行（`tests/dp_threads.cpp`）：4 个 rank 各一线程各一份 Tape/优化器/shard，跑
  "相同初始化 → 广播 → 本地 loss → 反向（`n_r/N` 本地算）→ **一次**梯度桶全归约（loss 搭便车）
  → 更新"；对照单卡大 batch 参考，loss / 首步梯度 / 最终权重全部一致，各 rank 权重逐位相同。
  `--loss` 覆盖六种归一化形状（`ce_head` / `xent` / `mse` / `bal` / `sumsq` / `kl`）全部对齐；
  `--loss rbal` 演示 batch 耦合 loss 先 `sync_tensor_mean` 归约充分统计量后同样精确
  （`--loss rbal_raw` 不同步 → 偏差 52% 的反证）；`--no-grad-reduce` 反证梯度归约不可省。
- 基准脚本可重复生成上表与图表（见下）。
- 文本与多模态（`tests/text_multimodal.cpp`）：分词器 `encode/decode` 往返、ByteLevel 前导
  空格、added token 整串匹配、未知字节；Jinja 的循环/条件/未定义/过滤器/macro+namespace/
  方法、切片与算术；Qwen3.5 聊天模板的文本多轮、`enable_thinking`、多模态内容块、
  `add_vision_id` 与自定义模板；mRoPE 三轴位置、图像段、`rope_delta` 与 decode 增量步；
  `gelu`/`layernorm`/`dense_mha`（因果+双向）/`reshape`/`vision_patch_embed`
  （**非对合** spatial-merge 排列）/`vision_pos_embed`/`vision_rope` 的数值梯度；以及合成
  checkpoint 上视觉塔的 `load → prepare_image → forward` 与同网格重放确定性。
- CUDA 内核宿主模拟（`tests/vision_kernels.cpp`）：把 `ops/cuda_vision.cu` 当普通 C++ 编译到
  `tests/emu/cuda_runtime.h`（线程下标空间、真实块内 barrier、块共享存储、`atomicAdd`），
  逐个内核与 CPU 算子对比，全部在 1.5e-7（float 1~2 ULP）以内 —— 无需 nvcc/GPU 即可验证
  内核算术。

```bash
# 全部测试：CMake + MSVC（含 nvcc 编译 ops/*.cu 的真实 CUDA 对齐）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTAPE_ENABLE_CUDA=ON \
      -DCMAKE_PREFIX_PATH=D:/x64/vcpkg/installed/x64-windows
cmake --build build -j && ctest --test-dir build --output-on-failure

# 一键全套：ctest 全部自检 + example/ 的 5 个示例（缺 build 会先配置并构建）
./tests/run_all_tests.sh                 # 复用 build/，只补 TAPE_BUILD_TESTS/EXAMPLES=ON
./tests/run_all_tests.sh --no-build      # 只跑，不重新配置/编译
./tests/run_all_tests.sh --cpu --steps 60 --with-script --with-python

# 同一套测试的 g++/MinGW 脚本版（自动探测 OpenBLAS；CPU-only，除非另行打开 CUDA）
tests/run_tests.sh
# Windows 上 core.autocrlf=true 会把文本签出成 CRLF，而同一份工作树常被 WSL 通过
# /mnt/d/... 直接用；脚本一旦是 CRLF，shebang 变成 "#!/usr/bin/env bash\r"，会报
#   env: 'bash\r': No such file or directory
# 仓库根的 .gitattributes 把 *.sh / *.py 钉成 eol=lf，老克隆重新签出一次即可：
#   git checkout -- tests/run_tests.sh          （或 sed -i 's/\r$//' tests/run_tests.sh）

# 生成共享权重（仅首次）
python tools/bench_torch.py --save --weights weights.safetensors

# Tape 端
g++ -O3 -march=native -fno-math-errno -std=c++20 -fopenmp \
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
- [数据并行](docs/data_parallel.md)：多 rank 一步协议、`LossMode`（CE/MSE/aux/sum 各自的因子落点）、loss 收集归约、梯度全归约、`Comm` 传输层、batch 耦合 loss 的边界与单机多线程验证。
- [文本与多模态](docs/text_multimodal.md)：BPE 分词器（id 化快速路径）、Jinja 引擎与聊天模板、图像预处理与 mRoPE、视觉编码器子图、CPU/OpenBLAS/CUDA 算子对照与非算子开销优化。
- [CUDA 后端](docs/cuda_backend.md)：nvcc 静态编译与链接、初始化与内核派发、PDL、设备镜像、流序、BF16、支持算子与回退、CUDA Graph、内存/诊断与排错。
- [工具集与权重 I/O](docs/utilities.md)：Tape::util / Optimizer::num_params / Tape::io / TensorN HF。
- [基准报告](docs/benchmark_report.md)：环境、方法、原始数据、拆解、限制与复现。

## 已知限制

- CUDA 后端覆盖 30 多个算子（`linear`/`matmul`/`bias_add`/`add`/`silu`/`gelu*`/
  `layernorm`/`rmsnorm`/`embedding`/`gather`/`scatter`/`ce_head`/`linear_ce`/`softmax`/
  `mha`/`vision_*`/`fcda`/`moa`…，完整清单见 [CUDA 后端](docs/cuda_backend.md) §9）；
  未覆盖的算子（线性注意力族、部分组合算子等）自动回退 CPU，混合图会有额外同步。
  `Tape::cuda_covers_all_ops()` 可在建模后核对覆盖率，`MM_OPSTATS=1` 可统计回退情况。
- CUDA 内核由 nvcc 在构建期编译（`cmake -DTAPE_ENABLE_CUDA=ON`）；Windows 上 nvcc 需要
  MSVC 作为宿主编译器。没有工具链时（或 `-DTAPE_NO_CUDA`）走 `ops/cuda_stub.hpp` 的
  纯 CPU 构建。
- `tape_mha_*` 是「正确性优先」的实现：一个 block 负责一行 query/key，块内 128 线程分摊
  键（或查询）轴，在线 softmax 只保留 `lse`/`D` 两个 S 维向量。视觉塔规模下够用，
  长序列解码的 flash-attention 快路径尚未实现；`head_dim` 上限 1024（每线程 8 个累加器）。
- 算子融合是**可选**的（`Tape::set_fusion(true)` / `TAPE_FUSE=1`，默认关）：把算子之间的
  差异抽成**元操作**（`ops/meta.hpp`，12 个：scale/clamp/add/sub/mul/div/add_scale 与
  relu/silu/sigmoid/tanh/gelu_tanh），再由同一套元操作生成三类融合算子 —— `gemm_epi`
  （linear/matmul + epilogue，含 residual add）、`ew_chain`（2~3 段逐元素链）、
  `ew_reduce`（逐元素链 + `sum_all`）。图改写发生在 `forward()` 时刻
  （`add()`/`model::load`/`Async` 构建的图是标准用法；`run()` 边建边跑的 Eager 图要显式
  再调一次 `forward()`）。fused 与 unfused 的 loss / 中间激活 / 全部梯度**逐位相等**，
  `tests/fusion.cpp` 对三族 × FP32/BF16 都断言 `max|Δ| == 0`。三族在 CPU 与 CUDA 上都已
  实现（设备内核 `ops/cuda_meta.cu`，stage 数学与 `tape_*_fw/bw` 逐位同源；`sum_all` 也
  顺带补了 CUDA 版本），CUDA 设备上同样逐位对齐。收益由 `tools/bench_fusion.cpp` 做
  on/off A/B 对比（`--gpu` 走设备，5 轮取中位数，低于 1.00x 即报 REGRESSION 并返回非零），
  当前 CPU/GPU 全部配置 1.00x–1.24x；机制、准入条件与几处让它变成正收益的设备端调优见
  [设计指南](docs/design_guide.md) §5.5。
- 分词器的预分词是 HF 正则的**专用实现**（不是通用 PCRE/Oniguruma 引擎）：ByteLevel /
  Qwen2-3 `\p{L}\p{M}` / SentencePiece 三类之外的 `pre_tokenizer` 组合会走近似回退；
  这三类的 `normalizer`（NFC、`Replace(" "->"▁")`）已按 `tokenizer.json` 生效。
- Jinja 是子集实现：不支持 `{% extends %}`/`{% include %}`、自定义过滤器、异步等；
  过滤器与 `is` 测试按聊天模板实际用到的集合提供。
- CPU 速度依赖 OpenBLAS；无 BLAS 时使用可移植分块 SIMD 内核，性能会下降。
- `Hybrid` 适合分支图；顺序链仍建议 `Eager`（少一次 DAG/线程池调度）。
- Windows + WDDM 的 kernel launch/同步开销高于 Linux；CUDA Graph 回放与 cuBLASLt 已就位，
  剩下的大头是 BF16 tensor-core GEMM（`cublasGemmEx` + `CUDA_R_16BF`）与 cuBLASLt 的
  fused epilogue / split-K。
- 数据并行：`Tape::dist` 的集合通信在 host 侧（多卡应换 NCCL 设备端）；**多个 Tape
  （多个 rank 线程）共享同一张 CUDA 卡在该后端上是竞态的**（实测约 1/5 次分叉），
  测试默认拒绝该配置（需 `--share-device`，且对比降为 INFO），多 rank 验证走 CPU 线程
  或 `--cuda --ranks 1`。`sync_tensor`（batch 耦合 loss 的充分统计量同步）插在图中间，
  要求 Eager 策略。

## License

Apache License 2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
第三方组件：TensorN（MIT）、cnpy（MIT）、nlohmann/json（MIT）。
