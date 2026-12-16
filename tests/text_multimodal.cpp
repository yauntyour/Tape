// ============================================================================
// tests/text_multimodal.cpp — engine services added for multimodal inference:
//
//   * text/tokenizer.hpp  : native BPE tokenizer (vocab / merges / added tokens
//                           / ByteLevel alphabet / encode+decode round trip)
//   * text/jinja.hpp      : native Jinja engine (loops, ifs, macros, filters,
//                           namespace, whitespace control)
//   * text/chat.hpp       : chat templates rendered through Jinja — the
//                           embedded Qwen3.5 template for text and multimodal
//                           messages
//   * multimodal/mrope.hpp: 3-axis position layout for text+image prompts
//   * ops/vision.hpp      : vision_patch_embed / vision_pos_embed /
//                           vision_rope / reshape, plus the operators the
//                           vision tower reuses (exact GELU, LayerNorm,
//                           bidirectional dense MHA) — numerical gradients
//   * multimodal/vision.hpp: full ViT + merger graph on a synthetic checkpoint
// ============================================================================
#include "Tape.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
namespace txt = Tape::text;
namespace jinja = Tape::text::jinja;
namespace mm = Tape::multimodal;
namespace vis = Tape::vision;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(4242);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.5f)
{
    return tp::util::randn<TF>(sh, s, rng);
}

static double fwd_loss(TT &t)
{
    t.forward();
    return (double)t.tensor("loss").raw_data()[0];
}

static double gcheck(TT &t, const std::string &p, double eps = 1e-2)
{
    auto &P = t.tensor(p);
    float *d = P.raw_data();
    size_t n = P.size();
    double mr = 0;
    for (size_t i = 0; i < n; i++)
    {
        float o = d[i];
        d[i] = o + (float)eps;
        double lp = fwd_loss(t);
        d[i] = o - (float)eps;
        double lm = fwd_loss(t);
        d[i] = o;
        double num = (lp - lm) / (2 * eps);
        double ana = t.grad(p).raw_data()[i];
        double den = std::max(1e-3, std::abs(num) + std::abs(ana));
        mr = std::max(mr, std::abs(num - ana) / den);
    }
    return mr;
}

static bool report(const char *name, std::initializer_list<double> errs, double tol = 2e-2)
{
    double m = 0;
    for (double e : errs) m = std::max(m, e);
    std::cout << name << " maxrel=" << m << (m < tol ? "  PASS" : "  FAIL") << "\n";
    return m < tol;
}

static bool check(bool cond, const char *name)
{
    std::cout << name << (cond ? "  PASS" : "  FAIL") << "\n";
    return cond;
}

// ---------------------------------------------------------------------------
// 1. tokenizer
// ---------------------------------------------------------------------------
static const char *kTokenizerJson = R"JSON({
  "version": "1.0",
  "added_tokens": [
    {"id": 0, "content": "<|endoftext|>", "special": true},
    {"id": 10, "content": "<|im_start|>", "special": true},
    {"id": 11, "content": "<|im_end|>", "special": true}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "<|endoftext|>": 0,
      "h": 1, "e": 2, "l": 3, "o": 4,
      "he": 5, "hel": 6, "hell": 7, "hello": 8,
      "Ġ": 9,
      "<|im_start|>": 10,
      "<|im_end|>": 11
    },
    "merges": ["h e", "he l", "hel l", "hell o"]
  },
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false}
})JSON";

static bool test_tokenizer()
{
    bool ok = true;
    txt::BPETokenizer tok;
    if (!tok.load_from_json_string(kTokenizerJson))
        return check(false, "tokenizer: load_from_json_string");

    auto ids = tok.encode("hello", false);
    ok &= check(ids == std::vector<txt::BPETokenizer::token_id_t>({8}), "tokenizer: encode('hello')");
    ok &= check(tok.decode(ids) == "hello", "tokenizer: decode round trip");

    // ByteLevel alphabet: a leading space becomes the single-byte token "Ġ",
    // and the remaining letters still merge to "hello".
    auto spaced = tok.encode(" hello", false);
    ok &= check(spaced == std::vector<txt::BPETokenizer::token_id_t>({9, 8}),
                "tokenizer: bytelevel space handling");
    ok &= check(tok.decode(spaced) == " hello", "tokenizer: bytelevel decode");

    // Added/special tokens are matched whole, before plain text.
    auto mixed = tok.encode("<|im_start|>hello<|im_end|>", false);
    ok &= check(mixed == std::vector<txt::BPETokenizer::token_id_t>({10, 8, 11}),
                "tokenizer: added tokens");
    ok &= check(tok.decode(mixed) == "<|im_start|>hello<|im_end|>",
                "tokenizer: added token decode");

    // Unknown characters are dropped (no unk configured) instead of crashing.
    auto punct = tok.encode("h!", false);
    ok &= check(punct == std::vector<txt::BPETokenizer::token_id_t>({1}), "tokenizer: unknown bytes");
    return ok;
}

// ---------------------------------------------------------------------------
// 2. Jinja engine
// ---------------------------------------------------------------------------
static bool test_jinja()
{
    bool ok = true;
    using jinja::Value;
    {
        jinja::Template t("{% for x in xs %}{{ x }},{% endfor %}");
        auto out = t.render({{"xs", Value::array({Value::integer(1), Value::integer(2),
                                                  Value::integer(3)})}});
        ok &= check(out == "1,2,3,", "jinja: for loop");
    }
    {
        jinja::Template t("{% if flag %}yes{% else %}no{% endif %}");
        ok &= check(t.render({{"flag", Value::boolean(true)}}) == "yes", "jinja: if true");
        ok &= check(t.render({{"flag", Value::boolean(false)}}) == "no", "jinja: if false");
    }
    {
        // Undefined renders as empty (HF templates rely on this), filters work.
        jinja::Template t("[{{ missing }}|{{ name|upper }}|{{ xs|length }}|{{ ' a '|trim }}]");
        auto out = t.render({{"name", Value::string("qwen")},
                             {"xs", Value::array({Value::number(1), Value::number(2)})}});
        ok &= check(out == "[|QWEN|2|a]", "jinja: undefined + filters");
    }
    {
        // macro + namespace + whitespace control (the shape the Qwen template uses)
        jinja::Template t(
            "{%- set ns = namespace(n=0) %}"
            "{%- macro inc() %}{% set ns.n = ns.n + 1 %}{{ ns.n }}{% endmacro %}"
            "{%- for i in xs %}{{ inc() }}{% endfor %}");
        auto out = t.render({{"xs", Value::array({Value::integer(0), Value::integer(0),
                                                  Value::integer(0)})}});
        ok &= check(out == "123", "jinja: macro + namespace state");
    }
    {
        jinja::Template t("{{ s.split(',')|join('-') }}|{{ 'abc'[1] }}|{{ 2 ** 3 }}");
        auto out = t.render({{"s", Value::string("a,b,c")}});
        ok &= check(out == "a-b-c|b|8", "jinja: methods, indexing, arithmetic");
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 3. chat templates (rendered through Jinja)
// ---------------------------------------------------------------------------
static bool test_chat()
{
    bool ok = true;
    std::vector<txt::ChatMessage> msgs;
    msgs.push_back(txt::ChatMessage{"system", "You are helpful.", std::nullopt, {}});
    msgs.push_back(txt::ChatMessage{"user", "Hi", std::nullopt, {}});

    txt::ChatRenderOptions opt;
    opt.add_generation_prompt = true;
    std::string out = txt::render_qwen_chat(msgs, opt);
    const std::string want =
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    ok &= check(out == want, "chat: qwen3.5 text conversation");

    // enable_thinking = true switches the generation prefix.
    opt.enable_thinking = true;
    std::string think = txt::render_qwen_chat(msgs, opt);
    ok &= check(think.find("<|im_start|>assistant\n<think>\n") != std::string::npos &&
                    think.find("\n\n</think>\n\n") == std::string::npos,
                "chat: enable_thinking");
    opt.enable_thinking.reset();

    // Multimodal user turn: content parts render the vision block inline.
    std::vector<txt::ChatMessage> mm_msgs;
    txt::ChatMessage um;
    um.role = "user";
    um.content_parts.push_back(txt::ChatContentPart{"image", ""});
    um.content_parts.push_back(txt::ChatContentPart{"text", "What is this?"});
    mm_msgs.push_back(um);
    std::string mmout = txt::render_qwen_chat(mm_msgs, opt);
    const std::string mmpart = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                               "What is this?<|im_end|>\n";
    ok &= check(mmout.find(mmpart) != std::string::npos, "chat: multimodal content parts");

    opt.add_vision_id = true;
    std::string idout = txt::render_qwen_chat(mm_msgs, opt);
    ok &= check(idout.find("Picture 1: <|vision_start|><|image_pad|><|vision_end|>") !=
                    std::string::npos,
                "chat: add_vision_id");
    opt.add_vision_id = false;

    // qwen_image_block() is the hand-built equivalent of the template block.
    ok &= check(txt::qwen_image_block(3, "x") ==
                    "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>\nx",
                "chat: qwen_image_block");

    // A custom template round-trips through the same engine.
    txt::ChatTemplate custom = txt::ChatTemplate::from_string(
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}");
    std::string cout = custom.render(msgs, opt);
    ok &= check(cout == "system: You are helpful.\nuser: Hi\n", "chat: custom template");
    return ok;
}

// ---------------------------------------------------------------------------
// 4. mRoPE position layout
// ---------------------------------------------------------------------------
static bool test_mrope()
{
    bool ok = true;
    // 3 text tokens, 4 image tokens (2x2 language-side grid), 2 text tokens.
    std::vector<int64_t> ids = {5, 6, 7, /*image_pad*/ 9, 9, 9, 9, 8, 10};
    const int grid_h = 4, grid_w = 4, merge = 2, image_id = 9;
    auto lay = mm::build_mrope_positions(ids, image_id, grid_h, grid_w, merge);
    const int S = (int)ids.size();
    ok &= check((int)lay.pos3.size() == 3 * S, "mrope: pos3 size");

    // Text before the image advances all three axes.
    ok &= check(lay.pos3[0] == 0 && lay.pos3[S + 0] == 0 && lay.pos3[2 * S + 0] == 0 &&
                    lay.pos3[2] == 2 && lay.pos3[S + 2] == 2 && lay.pos3[2 * S + 2] == 2,
                "mrope: text prefix positions");

    // Image run: T stays at the running position, H/W walk the 2x2 grid.
    const int base = 3;
    ok &= check(lay.pos3[base + 0] == 3 && lay.pos3[S + base + 0] == 3 &&
                    lay.pos3[2 * S + base + 0] == 3,
                "mrope: image first token");
    ok &= check(lay.pos3[S + base + 1] == 3 && lay.pos3[2 * S + base + 1] == 4 &&
                    lay.pos3[S + base + 3] == 4 && lay.pos3[2 * S + base + 3] == 4,
                "mrope: image h/w axes");

    // After the image the running position jumps by max(grid)/merge.
    const int after = base + 4;
    ok &= check(lay.pos3[after] == 3 + 2, "mrope: post-image position advance");
    ok &= check(lay.rope_delta == lay.pos3[after + 1] + 1 - S, "mrope: rope_delta");

    // Incremental text-only positions (decode step): three axes, each holding
    // `length` values, all equal to past_len + i + rope_delta.
    auto inc = mm::build_text_mrope_positions(/*past_len*/ S, /*length*/ 2, lay.rope_delta);
    ok &= check((int)inc.size() == 6 && inc[0] == S + lay.rope_delta &&
                    inc[1] == S + 1 + lay.rope_delta && inc[2] == S + lay.rope_delta &&
                    inc[3] == S + 1 + lay.rope_delta && inc[4] == S + lay.rope_delta &&
                    inc[5] == S + 1 + lay.rope_delta,
                "mrope: incremental decode positions");
    return ok;
}

// ---------------------------------------------------------------------------
// 5. operators: numerical gradients
// ---------------------------------------------------------------------------
static bool test_ops()
{
    bool ok = true;
    {
        TT t;
        t.set("x", randt({3, 4}));
        t.add(tp::make_gelu<TF>("g", "x", "y"));
        t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report("gelu_exact", {gcheck(t, "x")});
    }
    {
        TT t;
        t.set("x", randt({3, 5}));
        t.set("g", randt({5}, 0.3f));
        t.set("b", randt({5}, 0.2f));
        t.add(tp::make_layernorm<TF>("ln", "x", "g", "b", "y", 1e-5f));
        t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report("layernorm", {gcheck(t, "x"), gcheck(t, "g"), gcheck(t, "b")});
    }
    for (int causal = 0; causal < 2; ++causal)
    {
        TT t;
        t.set("Q", randt({3 * 2, 2 * 2}));
        t.set("K", randt({3 * 2, 2 * 2}));
        t.set("V", randt({3 * 2, 2 * 2}));
        t.add(tp::make_dense_mha<TF>("mha", "Q", "K", "V", "o", /*B*/ 2, /*S*/ 3, /*H*/ 2,
                                     /*Dh*/ 2, causal != 0));
        t.add(tp::make_sum_all<TF>("sum", "o", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report(causal ? "dense_mha(causal)" : "dense_mha(bidir)",
                     {gcheck(t, "Q"), gcheck(t, "K"), gcheck(t, "V")});
    }
    {
        TT t;
        t.set("x", randt({2, 6}));
        t.add(tp::make_reshape<TF>("rs", "x", "y", {3, 4}));
        t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report("reshape", {gcheck(t, "x")});
    }
    {
        // patch embed with a *non-identity, non-involutive* spatial-merge
        // permutation: a scatter that walks rasters instead of block rows (or
        // that assumes the permutation is its own inverse) shows up here.
        const int C = 3, Tt = 1, ph = 2, pw = 2, O = 5;
        const int grid_h = 4, grid_w = 8, merge = 2;
        const int H = grid_h * ph, W = grid_w * pw, P = grid_h * grid_w;
        std::vector<int64_t> order((size_t)P);
        for (int r = 0; r < P; ++r)
        {
            const int row = r / grid_w, col = r % grid_w;
            order[(size_t)r] = ((row / merge) * (grid_w / merge) + col / merge) * (merge * merge) +
                               (row % merge) * merge + (col % merge);
        }
        bool identity = true;
        for (int r = 0; r < P; ++r)
            if (order[(size_t)r] != r) identity = false;

        TT t;
        t.set("img", randt({(size_t)C, (size_t)Tt, (size_t)H, (size_t)W}));
        t.set("W", randt({(size_t)O, (size_t)C * Tt * ph * pw}, 0.2f));
        t.set("b", randt({(size_t)O}, 0.1f));
        t.add(tp::make_vision_patch_embed<TF>("pe", "img", "W", "b", "y", C, Tt, H, W, ph, pw, O,
                                              order));
        // Row-dependent loss weights: a plain sum(y) has identical dPatch rows,
        // which would make any permutation of the rows invisible to the check.
        t.set("wm", randt({(size_t)P, (size_t)O}, 1.0f));
        t.add(tp::make_mul<TF>("w", "y", "wm", "yw"));
        t.add(tp::make_sum_all<TF>("sum", "yw", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report("vision_patch_embed (permuted order)",
                     {gcheck(t, "img"), gcheck(t, "W"), gcheck(t, "b")});
        ok &= check(!identity, "vision_patch_embed: order is non-identity");
    }
    {
        // bilinear pos_embed taps
        const int P = 4, D = 6, npos = 9;
        std::vector<int64_t> idx;
        std::vector<float> wgt;
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < 4; ++k)
            {
                idx.push_back((p * 5 + k * 2) % npos);
                wgt.push_back(0.25f * (float)(k + 1));
            }
        TT t;
        t.set("table", randt({(size_t)npos, (size_t)D}));
        t.add(tp::make_vision_pos_embed<TF>("pe", "table", "y", idx, wgt));
        t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report("vision_pos_embed", {gcheck(t, "table")});
    }
    {
        // 2D vision RoPE
        const int P = 4, Hh = 2, Dh = 8;
        std::vector<int64_t> pos;
        for (int p = 0; p < P; ++p)
        {
            pos.push_back(p / 2);
            pos.push_back(p % 2);
        }
        TT t;
        t.set("x", randt({(size_t)P, (size_t)(Hh * Dh)}));
        t.add(tp::make_vision_rope<TF>("vr", "x", "y", P, Hh, Dh, pos));
        t.add(tp::make_sum_all<TF>("sum", "y", "loss"));
        t.forward();
        t.backward("loss");
        ok &= report("vision_rope", {gcheck(t, "x")});
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 6. end-to-end vision tower on a synthetic checkpoint
// ---------------------------------------------------------------------------
static bool test_vision_model()
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::path("tests/build/vision_tmp");
    fs::create_directories(dir);

    const int depth = 2, hidden = 8, heads = 2, head_dim = 4, inter = 16, out_hidden = 6;
    const int patch = 2, temporal = 2, merge = 2, num_pos = 16; // 4 x 4 grid
    const size_t packed = (size_t)hidden * merge * merge;

    {
        std::ofstream f(dir / "config.json");
        f << R"({"vision_config": {)"
          << R"("depth": )" << depth << R"(, "hidden_size": )" << hidden << R"(, "num_heads": )"
          << heads << R"(, "head_dim": )" << head_dim << R"(, "intermediate_size": )" << inter
          << R"(, "out_hidden_size": )" << out_hidden << R"(, "patch_size": )" << patch
          << R"(, "temporal_patch_size": )" << temporal << R"(, "num_position_embeddings": )"
          << num_pos << R"(, "spatial_merge_size": )" << merge
          << R"(, "layer_norm_eps": 1e-6}})";
    }

    tp::io::SafeTensorsWriter out;
    const std::string P = "model.visual.";
    auto put = [&](const std::string &name, std::vector<size_t> sh, float scale) {
        out.add(name, randt(std::move(sh), scale));
    };
    put(P + "patch_embed.proj.weight",
        {(size_t)hidden, 3u, (size_t)temporal, (size_t)patch, (size_t)patch}, 0.2f);
    put(P + "patch_embed.proj.bias", {(size_t)hidden}, 0.05f);
    put(P + "pos_embed.weight", {(size_t)num_pos, (size_t)hidden}, 0.2f);
    for (int i = 0; i < depth; ++i)
    {
        const std::string b = P + "blocks." + std::to_string(i) + ".";
        put(b + "norm1.weight", {(size_t)hidden}, 0.1f);
        put(b + "norm1.bias", {(size_t)hidden}, 0.05f);
        put(b + "norm2.weight", {(size_t)hidden}, 0.1f);
        put(b + "norm2.bias", {(size_t)hidden}, 0.05f);
        put(b + "attn.qkv.weight", {(size_t)(3 * heads * head_dim), (size_t)hidden}, 0.2f);
        put(b + "attn.qkv.bias", {(size_t)(3 * heads * head_dim)}, 0.05f);
        put(b + "attn.proj.weight", {(size_t)hidden, (size_t)(heads * head_dim)}, 0.2f);
        put(b + "attn.proj.bias", {(size_t)hidden}, 0.05f);
        put(b + "mlp.linear_fc1.weight", {(size_t)inter, (size_t)hidden}, 0.2f);
        put(b + "mlp.linear_fc1.bias", {(size_t)inter}, 0.05f);
        put(b + "mlp.linear_fc2.weight", {(size_t)hidden, (size_t)inter}, 0.2f);
        put(b + "mlp.linear_fc2.bias", {(size_t)hidden}, 0.05f);
    }
    put(P + "merger.norm.weight", {(size_t)hidden}, 0.1f);
    put(P + "merger.norm.bias", {(size_t)hidden}, 0.05f);
    put(P + "merger.linear_fc1.weight", {packed, packed}, 0.2f);
    put(P + "merger.linear_fc1.bias", {packed}, 0.05f);
    put(P + "merger.linear_fc2.weight", {(size_t)out_hidden, packed}, 0.2f);
    put(P + "merger.linear_fc2.bias", {(size_t)out_hidden}, 0.05f);
    const std::string sf = (dir / "model.safetensors").string();
    out.save(sf);

    vis::VisionModel model;
    if (!model.load(dir.string(), sf)) return check(false, "vision: load checkpoint");
    bool ok = true;

    // A 8x8 RGB image -> smart_resize keeps it a multiple of patch*merge (=4).
    vis::LoadedImage img;
    img.w = 8;
    img.h = 8;
    img.rgb.resize((size_t)3 * 64);
    for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = (float)((i * 37) % 100) / 100.f;

    vis::ImagePrepConfig cfg;
    cfg.patch_size = patch;
    cfg.merge_size = merge;
    cfg.num_grid_per_side = 4; // sqrt(num_position_embeddings)
    cfg.temporal_patch_size = temporal;
    cfg.min_pixels = 4 * 4;
    cfg.max_pixels = 64 * 64;
    auto prep = vis::prepare_image(img, cfg);
    ok &= check(prep.grid_h == 4 && prep.grid_w == 4 && prep.n_patches == 16 &&
                    prep.n_tokens == 4,
                "vision: prepare_image grid");

    auto feat = model.forward(prep);
    ok &= check(feat.shape() == std::vector<size_t>({4, (size_t)out_hidden}),
                "vision: forward output shape");
    bool finite = true;
    for (size_t i = 0; i < feat.size(); ++i)
        if (!std::isfinite(feat.raw_data()[i])) finite = false;
    ok &= check(finite, "vision: forward output finite");

    // The graph is rebuilt only when the grid changes: a second call on the
    // same grid replays the existing op list and must give the same numbers.
    auto again = model.forward(prep);
    double md = tp::util::max_abs_diff(feat, again);
    ok &= check(md == 0.0, "vision: graph reuse is deterministic");
    return ok;
}

int main()
{
    bool ok = true;
    std::cout << "== tokenizer ==\n";
    ok &= test_tokenizer();
    std::cout << "== jinja ==\n";
    ok &= test_jinja();
    std::cout << "== chat ==\n";
    ok &= test_chat();
    std::cout << "== mrope ==\n";
    ok &= test_mrope();
    std::cout << "== ops ==\n";
    ok &= test_ops();
    std::cout << "== vision model ==\n";
    ok &= test_vision_model();
    std::cout << (ok ? "ALL PASS" : "FAILURES") << "\n";
    return ok ? 0 : 1;
}
