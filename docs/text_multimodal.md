# 文本与多模态引擎服务

Tape 原本只有「张量 + 算子 + 调度」；这一层把**推理链路里非张量的部分**也收进引擎，
使其成为一个可以直接跑多模态对话的完整 C++ 中间层，而不需要外挂 Python 侧组件。

| 模块 | 头文件 | 作用 |
|---|---|---|
| BPE 分词器 | `text/tokenizer.hpp` | 读 HuggingFace `tokenizer.json`，`encode/decode`，与 HF `tokenizers` 逐 token 一致（含 NFC 归一化），无 Python、无第三方正则库 |
| NFC 归一化 | `text/nfc.hpp` | 规范分解/排序/合成 + 块级"已规范"快判（`tokenizer.json` 的 `normalizer: NFC` 用它） |
| Unicode 表 | `text/unicode.hpp` | `\p{L}/\p{M}/\p{N}` 与空白判定（预分词用） |
| Jinja 引擎 | `text/jinja.hpp` | 词法/语法/求值三段的 Jinja2 子集，直接渲染 HF `chat_template` |
| 聊天模板 | `text/chat.hpp` | `ChatMessage` / `ChatRenderOptions` / `ChatTemplate`，内置 Qwen3.5 模板 |
| 图像预处理 | `multimodal/image.hpp` | stb_image 解码 + `smart_resize` + 双三次缩放 + 归一化 + patch 编号 |
| mRoPE 布局 | `multimodal/mrope.hpp` | 文本 + 图像混合序列的三轴位置与 `rope_delta` |
| 视觉编码器 | `multimodal/vision.hpp` | ViT + merger，全部由 Tape 算子搭成的子图 |

这些头文件都在 `Tape.hpp` 末尾被包含，`#include "Tape.hpp"` 即可使用；
单独包含也可以（每个头都会自己包含 `Tape.hpp`）。

## 1. BPE 分词器

```cpp
Tape::text::BPETokenizer tok;
tok.load("tokenizer.json");                     // 或 load_from_json_string(...)

auto ids = tok.encode("<|im_start|>user\n你好<|im_end|>", /*with_special=*/false);
std::string text = tok.decode(ids);

// 批量（无锁持久 jthread 线程池；扁平结果无逐样本 malloc）
auto flat = tok.encode_batch_fast(std::vector<std::string_view>{"prompt A", "prompt B"},
                                  /*with_special=*/false);
```

支持范围（由 `tokenizer.json` 自动判定，与 `huggingface/tokenizers` 逐 token 完全一致）：

- `model.vocab` + `model.merges`（`["a","b"]` 与 `"a b"` 两种写法都接受）
- `added_tokens`：字节 trie 左到右整串匹配、优先于普通文本（`<|im_start|>`、`<|image_pad|>` …）
- ByteLevel 字节表（GPT-2 字节 ↔ Unicode 码点）
- 三类预分词：ByteLevel（GPT-2 / Minimind 正则）、`Sequence[Split, ByteLevel]`（Qwen2/3
  `\p{L}\p{M}` 正则）、无预分词 + `Replace(" "->"▁")` + `byte_fallback`（SentencePiece）
- 归一化：`NFC`（`text/nfc.hpp`）、`Replace(" "->"▁")`
- `encode` / `encode_into` / `encode_batch` / `encode_batch_fast` / `decode` / `decode_one` /
  `token_id` / `vocab_size` / `get_bos_id` / `get_eos_id`

**边界**：分词器是 CPU 组件，`load()` 之后 `const` 方法线程安全（每线程一份词缓存 +
一个无锁持久线程池：原子发布/完成计数 + `std::atomic::wait/notify`，无 `std::mutex`）。
≥256 KB 的单个文本 `encode()` 也会自动按安全分句点切块并行（`num_threads` 参数可覆盖，
传 1 则强制单线程）；归一化与特殊 token 扫描仍在调用线程串行执行。预分词仍是针对三类正则的专用实现，而不是通用
PCRE/Oniguruma 引擎；非常规 `pre_tokenizer` 组合会回退到近似路径。

### 性能：id 化 BPE + 词缓存

合并规则不按字符串查表：加载时**一次性**把规则解析成 id 并打包成 8 字节条目
（`right:21 | rank:22 | merged:21`），按左符号建 CSR 索引，前面挂一层自适应布隆过滤器
（8~128 KB）先否决绝大多数不存在的合并；未命中词缓存时才跑 BPE（短语 O(L²) 无分支最小
扫描 / 长词链表+最小堆）。预分词直接扫描 UTF-8：ASCII 分类表 + SSE2/AVX2 向量化同类
run 扫描，非 ASCII 走 Unicode 表（0x110000 项预计算），NFC 先用块映射判断"已规范"再
决定是否重建。

`tools/bench_text.cpp`（50,688 字符 → 36,096 id，同一语料/词表/计时方式）：

| 阶段 | 上一版（MSVC，id 化 BPE） | 现版本（MSVC） |
|---|---:|---:|
| `encode` | 1.38 ms | **0.197 ms** |
| `decode` | 0.16 ms | **0.024 ms** |

> 重复编码同一段文本，词缓存已热；这也正是推理时 system prompt / 模板前缀的常态场景。
> 该数字与 `tools/bench_text.cpp` 其余阶段（Jinja 渲染、图像预处理）在同一轮输出。

## 2. Jinja 与聊天模板

`text/jinja.hpp` 是一个自足的 Jinja2 子集：词法 → 语法树 → 求值，支持
`{{ }}` / `{% %}` / `{# #}`、空白控制（`{{-`、`{%-`、`trim_blocks`、`lstrip_blocks`）、
`if/elif/else`、`for`（含 `loop.index0/index/first/last/previtem/nextitem`、切片 `[::-1]`）、
`set`、`macro`、`namespace`、三元表达式、`is` 测试（`defined/undefined/none/string/mapping/
iterable/sequence/number/integer/boolean/true/false`）、`in`、`~` 拼接、算术、方法调用
（`split/startswith/endswith/rstrip/lstrip/...`）与过滤器
（`trim/length/count/string/safe/tojson/items/default/list/first/last/upper/lower/capitalize/
replace/join/reverse/int/float/abs/min/max`）。
未定义变量渲染为空串（与 Jinja 的 default undefined 一致），这与 huggingface 的
chat_template 行为对齐。

```cpp
using namespace Tape::text;

std::vector<ChatMessage> msgs;
msgs.push_back({"system", "You are helpful."});
msgs.push_back({"user", "Hi"});

ChatRenderOptions opt;                    // add_generation_prompt / enable_thinking / add_vision_id
std::string prompt = render_qwen_chat(msgs, opt);
// "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n
//  <|im_start|>assistant\n<think>\n\n</think>\n\n"

auto tpl = ChatTemplate::from_tokenizer_config("tokenizer_config.json");  // 换模型
std::string other = tpl.render(msgs, opt);
```

多模态消息把 `content` 变成内容块列表，模板会自动插入
`<|vision_start|><|image_pad|><|vision_end|>`（`ChatMessage::content_parts`）：

| 字段 | 说明 |
|---|---|
| `ChatContentPart::type` | `"text"` / `"image"` / `"video"` |
| `ChatRenderOptions::add_vision_id` | 图像前加 `Picture N: ` 前缀 |
| `ChatRenderOptions::extra` | 追加任意模板变量（`tools`、`enable_thinking` 等） |
| `qwen_image_block(n, text)` | 手写等价块，给出 `n` 个 `<|image_pad|>` |

渲染一次约 **0.095 ms**（13 条消息、1288 字符），相对一次 decode 步可忽略；
`Renderer` 复用共享的已编译模板（`ChatTemplate::qwen35()` 是静态单例）。

## 3. 图像预处理与 mRoPE

```cpp
Tape::vision::LoadedImage img;
Tape::vision::load_image("photo.jpg", img);          // stb_image，转 RGB 平面 [3,H,W] ∈ [0,1]
Tape::vision::ImagePrepConfig cfg;                   // patch/merge/min_pixels/max_pixels/mean/std
Tape::vision::VisionPrep prep = Tape::vision::prepare_image(img, cfg);
```

`prepare_image` 做：`smart_resize`（把 H/W 取整到 `patch*merge` 的倍数并守住像素预算）→
可分离双三次缩放（Keys a=-0.75，torchvision BICUBIC 语义）→ 归一化并按 temporal 帧复制成
`[3, T, H, W]` → 生成 block-major 的 patch 顺序、双线性 `pos_embed` 采样 tap、视觉 RoPE 的
`(h, w)` 位置。

**性能**：双三次的 tap 只与输出下标有关，旧实现每个像素重算一次（`bicubic_taps` 是约 40
次双精度浮点运算）。把 tap 按输出列/行预计算后：

| 输入 | 优化前 | 优化后 | 提升 |
|---|---:|---:|---:|
| 500×375 → 768×576，3 通道 | 4.9 ms | **1.97 ms** | **2.5×** |

mRoPE 位置布局（`multimodal/mrope.hpp`）复刻参考实现的 `build_pos3`：

```cpp
auto lay = Tape::multimodal::build_mrope_positions(ids, /*image_token_id*/ 151655,
                                                  grid_h, grid_w, /*spatial_merge*/ 2);
// lay.pos3   : [T(0..S-1), H(S..2S-1), W(2S..3S-1)]
// lay.rope_delta : max_pos + 1 - S（decode 增量步要加在后续文本位置上）
```

文本 token 三轴同步 +1；一段连续的 `<|image_pad|>` 取 `T = 当前位置`、`H/W = 行/列`
（语言侧网格为 `grid/merge`）；图像之后游标前进 `max(grid_h, grid_w)/merge`。

## 4. 视觉编码器

`multimodal/vision.hpp` 把 Qwen3.5-VL 的视觉塔搭成一张标准 Tape 子图：

```
pixels ─► vision_patch_embed ─► + vision_pos_embed(双线性插值) ─►
  depth × [ LayerNorm ─► linear(qkv) ─► split_qkv ─► vision_rope(Q/K)
            ─► dense_mha(causal=false) ─► linear(proj) ─► +residual
            ─► LayerNorm ─► linear(fc1) ─► gelu(exact) ─► linear(fc2) ─► +residual ]
  ─► merger: LayerNorm ─► reshape 2×2 打包 ─► linear(fc1) ─► gelu ─► linear(fc2)
```

```cpp
Tape::vision::VisionModel model;
model.load("Qwen3.5-0.8B");            // 读 config.json + model.safetensors 的 model.visual.*
auto feat = model.forward(prep);       // [n_tokens, out_hidden]
```

权重按 PyTorch `state_dict` 原名进 Tape（`model.visual.*`），可再导出到 safetensors；
BF16/F16/F32 三种 dtype 都能读。

**引擎开销优化**：patch 顺序、`pos_embed` tap、RoPE 位置与整层拓扑只跟**特征网格尺寸**
有关，与像素无关。`VisionModel::forward` 因此在连续同尺寸图像上**复用已建好的算子列表**：
原地更新 `pixels` 张量后调用一次 `forward()`，避免每帧重建图（免掉 fresh-name 分配、
哈希表插入与 `clear_ops()`）。

## 5. 算子后端对照（CPU / OpenBLAS / CUDA）

视觉/文本新增的算子的 CPU / OpenBLAS / CUDA 实现对照（`—` 表示该算子没有 BLAS 入口，见下表后的说明）：

| 算子 | CPU（C++ Native） | OpenBLAS | CUDA 内核（`ops/cuda_vision.cu`） |
|---|---|---|---|
| `gelu`（exact/erf） | 标量内核 | —（非 BLAS 原语：逐元素超越函数） | `tape_gelu_exact_fw/bw` |
| `layernorm` | 分块向量化 | —（非 BLAS 原语：归约 + 归一化） | `tape_layernorm_fw/bw`（块内归约，`dg/db` 用 `atomicAdd` 累加） |
| `mha`（因果 / 双向） | 参考实现 | —（QKᵀ/PV 是 GEMM，但见下方说明） | `tape_mha_fw` + `tape_mha_bwd_dq` + `tape_mha_bwd_dkv`（在线 softmax，只存 `lse` 与 `D`，不落 S×S 概率矩阵） |
| `reshape` | 直拷 | —（非 BLAS 原语：纯重排） | `tape_copy_f32`（`add_inplace` 做反向累加） |
| `vision_patch_embed` | gather + 分块 GEMM 回退 | `cblas_sgemm`（前向 / dPatch / dW 三条；gather/scatter 段本身不是 BLAS） | `tape_vision_patch_gather/scatter` + 复用后端 cuBLAS GEMM |
| `vision_pos_embed` | 4 tap 双线性 | —（非 BLAS 原语：gather + 加权和） | `tape_vision_pos_embed_fw/bw` |
| `vision_rope` | 半维配对 2D 旋转 | —（非 BLAS 原语：逐元素 sin/cos） | `tape_vision_rope`（fw 覆盖写、bw 累加） |

**关于那一列 `—`**：OpenBLAS 是 BLAS 的实现，只提供稠密线性代数入口
（`axpy/scal/dot/nrm2`、`gemv/ger`、`gemm/symm/syrk/trmm/trsm` 以及
`cblas_sgemm_batch*`），没有逐元素超越函数（那是 VML/SLEEF 的范畴）、没有
"归约+归一化"的融合算子、也没有 gather/scatter/permute 类。所以"没有 OpenBLAS 版"
= 没有可调用的 BLAS 入口，而不是缺实现；装了 OpenBLAS 之后真正变快的只有
`linear/matmul/CE` 与 `vision_patch_embed` 的投影 GEMM
（`ops/matmul.hpp`、`ops/loss.hpp`、`ops/vision.hpp` 里的 `TAPE_HAS_OPENBLAS` 分支），
视觉塔的 FLOPs 也几乎都在这几个 linear 上。

`mha` 是唯一"数学上是 GEMM 但故意不用 BLAS"的：每头 S 很小（视觉窗口/短 prompt 几十
到几百），GEMM 调用开销占比高；而且 vcpkg 的 OpenBLAS 默认不带 `threads` feature
（`USE_THREAD=OFF` / `USE_LOCKING=OFF`），所有 FP32 GEMM 必须走
`mm::sgemm_serialized`（进程级 mutex），按 head 并发调用 `cblas_sgemm` 会在锁上串行化，
比现在 over-`B*H` 的 OpenMP 并行更慢；因果掩码下还会丢掉下三角一半的省算量。
0.3.34 的 `cblas_sgemm_batch_strided` 是将来做这条路径的入口。

> 构建期想确认 BLAS 真的被用上：配置输出里应有 `Tape: BLAS found (...)`（或
> `Tape: OpenBLAS ...`）、`Tape: cblas.h in <prefix>/include` 与
> `Tape: CPU BLAS backend enabled (...)`；这个开关由 CMake 写成
> `TAPE_HAS_OPENBLAS=1/0`（`Tape::Blas` 接口目标携带库、头目录与宏），
> 所以头文件与链接命令行必然一致。加 `-DTAPE_REQUIRE_BLAS=ON`
> 可以把这个静默降级变成配置期报错。

CUDA 后端的分发在 `ops/cuda.hpp`（`supports()` / `forward()` / `backward()`），
设备侧 scratch（MHA 的 `lse`/`dsum`、patch 缓冲）走 `slot()` 复用。

### CUDA 后端可选

`ops/cuda.hpp` 会链接 `cuda_runtime.h` 与 `ops/*.cu`，所以在没有 CUDA SDK（或没有
`cl.exe` 这类 nvcc 宿主编译器）的机器上无法编译。为此 `ops/ops.hpp` 做了编译期选择：

```cpp
#if defined(TAPE_NO_CUDA)              // 显式关闭
#elif __has_include(<cuda_runtime.h>)  // 有 CUDA 头 -> 真后端
#else                                  // 否则
#include "cuda_stub.hpp"               // 惰性后端：ok()==false，全部走 CPU
#endif
```

`ops/cuda_stub.hpp` 提供**同一套** `Tape::cuda_be::Backend` 接口但不含任何 CUDA 依赖；
`cuda_ready()` 恒为 false，`set_device(Device::CUDA)` 报出清晰错误，其余行为与“没有 GPU”
完全一致。这样 `Tape.hpp` 在纯 CPU 机器上也能直接 `#include`。

## 6. 验证

`tests/text_multimodal.cpp`：

- 分词器：`encode/decode` 往返、ByteLevel 前导空格、added token 整串匹配、未知字节
- Jinja：循环 / 条件 / 未定义 / 过滤器 / macro + namespace 状态 / 方法、切片、算术
- 聊天模板：Qwen3.5 文本多轮、`enable_thinking`、多模态内容块、`add_vision_id`、自定义模板
- mRoPE：三轴位置、图像段、`rope_delta`、decode 增量步
- 算子数值梯度（对独立前向做有限差分）：`gelu`、`layernorm`、`dense_mha`（因果 + 双向）、
  `reshape`、`vision_patch_embed`（**非对合**的 spatial-merge 排列）、`vision_pos_embed`、
  `vision_rope`
- 视觉塔端到端：合成 checkpoint 的 `load` → `prepare_image` → `forward`，以及同尺寸重放
  的确定性

`tests/vision_kernels.cpp`（**无需 nvcc/GPU**）：把 `ops/cuda_vision.cu` 当普通 C++ 编译到
`tests/emu/cuda_runtime.h`（宿主端模拟 CUDA 子集：线程下标空间、真实块内 barrier、
块共享存储、`atomicAdd`），逐个内核与 CPU 算子对比。它也是唯一能在 Linux/WSL 上验证
内核算术的路径——正因为它会去调用启动器，索引参数的宽度问题（`long long *` vs
`int64_t *`，LP64 上 `int64_t` 是 `long`）才在 WSL 构建里被暴露出来；现在启动器统一
用 `int64_t *`。

```text
kernel copy_f32        maxrel=0
kernel gelu_exact fw   maxrel=0
kernel layernorm fw    maxrel=1.19e-07
kernel mha(bidir) dQ   maxrel=8.94e-08
kernel mha(causal) fw  maxrel=1.01e-07
kernel patch_embed fw  maxrel=1.53e-07
kernel pos_embed dtable maxrel=0
kernel vision_rope dx  maxrel=0
```

全部在 1.5e-7 以内（即 float 的 1~2 个 ULP），说明内核算术与 CPU 算子一致。
它覆盖不到的是：nvcc 能否编译、真实占用率/性能，以及 `ops/cuda.hpp` 的设备镜像记账
（那一层由 `tests/cuda_parity.cpp` 在 CUDA 构建上端到端对比）。

这两点在 `cmake + MSVC + nvcc` 构建（`-DTAPE_ENABLE_CUDA=ON`）上补上了：
`cuda_vision.cu` 由 nvcc 编到 sm_120，`tests/cuda_vision_parity.cpp` 把每个算子
（`gelu` exact / `layernorm` / `dense_mha` 因果+双向 / `reshape` / `vision_patch_embed`
/ `vision_pos_embed` / `vision_rope`）的同一张图分别建在 CPU tape 与 CUDA tape 上，
前向输出与所有输入梯度逐个比对：

```text
gelu_exact             maxrel=0            reshape                maxrel=0
layernorm              maxrel=1.09e-07     vision_patch_embed     maxrel=1.24e-07
dense_mha(bidir)       maxrel=1.72e-07     vision_pos_embed       maxrel=6.63e-08
dense_mha(causal)      maxrel=1.55e-07     vision_rope            maxrel=5.63e-08
```

（TF32 关闭时；见 [CUDA 后端](cuda_backend.md) 文首的数值开关说明。这也是
`ops/cuda.hpp` 里那些算子分发/设备镜像记账在真实 GPU 上的端到端验证。）

## 7. 一个多模态回合的全流程

```cpp
using namespace Tape;

// 1) 图文输入：文本 + 图像预处理
vision::VisionModel vm;
vm.load("Qwen3.5-0.8B");
vision::LoadedImage img; vision::load_image("cat.jpg", img);
vision::VisionPrep prep = vision::prepare_image(img);
auto vis_feat = vm.forward(prep);                 // [n_tokens, out_hidden]

// 2) 聊天模板（Jinja）渲染，图像位置用 <|image_pad|> 占位
text::ChatMessage m;
m.role = "user";
m.content_parts = {{"image", ""}, {"text", "这张图里有什么？"}};
std::string prompt = text::render_qwen_chat({m});

// 3) 分词 + mRoPE 位置
text::BPETokenizer tok;
tok.load("tokenizer.json");
auto ids = tok.encode(prompt, /*with_special=*/false);
auto lay = multimodal::build_mrope_positions(ids, tok.token_id("<|image_pad|>"),
                                             prep.grid_h, prep.grid_w, prep.merge_size);

// 4) 语言模型：ids + lay.pos3 + vis_feat 进 Tape 图（视觉特征替换 image_pad 位置）
//    decode 阶段用 lay.rope_delta 生成增量位置：
auto step_pos = multimodal::build_text_mrope_positions(/*past_len*/ (int)ids.size(), 1,
                                                      lay.rope_delta);
```
