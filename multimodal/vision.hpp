#ifndef __TAPE_MULTIMODAL_VISION_HPP__
#define __TAPE_MULTIMODAL_VISION_HPP__
// ============================================================================
// multimodal/vision.hpp — Qwen3.5-VL vision encoder as a Tape operator graph.
//
// Mirrors CXX-Model-Inference src/vision.{hpp,cpp}:
//   patch_embed (Conv3d) -> + interpolated pos_embed -> depth x Transformer
//   blocks (LayerNorm -> qkv linear -> 2D vision RoPE -> non-causal MHA ->
//   proj residual -> LayerNorm -> fc1 -> exact GELU -> fc2 residual) ->
//   merger (LayerNorm -> 2x2 pack [nt, 4H] -> fc1 -> exact GELU -> fc2).
//
// Every layer is a Tape op so the engine owns scheduling, precision policy and
// CPU/CUDA fallback:
//   vision_patch_embed / vision_pos_embed / vision_rope / reshape  (ops/vision.hpp)
//   split_qkv / dense_mha(causal=false) / layernorm / gelu / linear  (existing ops)
//
// Weights are read from a HuggingFace safetensors file (BF16/F16/F32) using
// TensorN/core/HF and stored in the model's Tape under their PyTorch
// state_dict names (`model.visual.*`), so they can be inspected or exported
// without renaming.
// ============================================================================

#include "../Tape.hpp"
#include "image.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace Tape::vision
{

struct VisionConfig
{
    int depth = 12;
    int hidden = 768;
    int heads = 12;
    int head_dim = 64;
    int intermediate = 3072;
    int out_hidden = 1024;
    int patch = 16;
    int temporal = 2;
    int num_pos_emb = 2304;
    int spatial_merge = 2;
    float eps = 1e-6f;

    // Reads the `vision_config` object from a Qwen3.5 config.json.
    bool load_json(const std::string &path)
    {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        try
        {
            nlohmann::json j;
            f >> j;
            if (!j.is_object() || !j.contains("vision_config") ||
                !j["vision_config"].is_object())
                return false;
            const auto &vc = j["vision_config"];
            depth = vc.value("depth", depth);
            hidden = vc.value("hidden_size", hidden);
            heads = vc.value("num_heads", heads);
            intermediate = vc.value("intermediate_size", intermediate);
            out_hidden = vc.value("out_hidden_size", out_hidden);
            patch = vc.value("patch_size", patch);
            temporal = vc.value("temporal_patch_size", temporal);
            num_pos_emb = vc.value("num_position_embeddings", num_pos_emb);
            spatial_merge = vc.value("spatial_merge_size", spatial_merge);
            head_dim = vc.value("head_dim", hidden / std::max(heads, 1));
            eps = vc.value("layer_norm_eps", eps);
            return depth > 0 && hidden > 0 && heads > 0 && patch > 0 && temporal > 0 &&
                   num_pos_emb > 0 && spatial_merge > 0;
        }
        catch (...)
        {
            return false;
        }
    }
};

namespace detail
{
    inline TensorN::Tensor<float> safetensor_to_f32(const TensorN::SafeTensor &st,
                                                    const std::string &name)
    {
        std::vector<size_t> shape;
        shape.reserve(st.shape.size());
        size_t numel = 1;
        for (int64_t d : st.shape)
        {
            if (d < 0) tape_fail("VisionModel: negative dim in '" + name + "'");
            shape.push_back((size_t)d);
            numel *= (size_t)d;
        }
        TensorN::Tensor<float> t(shape);
        if (st.dtype == "F32")
        {
            if (st.data.size() != numel * sizeof(float))
                tape_fail("VisionModel: F32 byte size mismatch in '" + name + "'");
            if (numel) std::memcpy(t.raw_data(), st.data.data(), numel * sizeof(float));
        }
        else if (st.dtype == "BF16")
        {
            if (st.data.size() != numel * 2)
                tape_fail("VisionModel: BF16 byte size mismatch in '" + name + "'");
            const uint16_t *src = reinterpret_cast<const uint16_t *>(st.data.data());
            float *dst = t.raw_data();
            for (size_t i = 0; i < numel; ++i)
                dst[i] = (float)TensorN::bfloat16::from_bits(src[i]);
        }
        else if (st.dtype == "F16")
        {
            if (st.data.size() != numel * 2)
                tape_fail("VisionModel: F16 byte size mismatch in '" + name + "'");
            const uint16_t *src = reinterpret_cast<const uint16_t *>(st.data.data());
            float *dst = t.raw_data();
            for (size_t i = 0; i < numel; ++i)
                dst[i] = (float)TensorN::half::from_bits(src[i]);
        }
        else
        {
            tape_fail("VisionModel: unsupported safetensors dtype '" + st.dtype + "' in '" +
                      name + "' (expected F32/BF16/F16)");
        }
        return t;
    }

    inline void expect_shape(const TensorN::Tensor<float> &t,
                             const std::vector<size_t> &want, const std::string &name)
    {
        if (t.shape() != want)
            tape_fail("VisionModel: weight '" + name + "' has unexpected shape");
    }
} // namespace detail

class VisionModel
{
public:
    using tape_t = Tape<float>;
    using tensor_t = TensorN::Tensor<float>;

    VisionConfig cfg;

    // Loads config.json (vision_config) and all model.visual.* weights into the
    // model's Tape as FP32 parameters (BF16 values are converted losslessly).
    // If safetensors_path is empty, tries <dir>/model.safetensors and
    // <dir>/model.safetensors-00001-of-00001.safetensors.
    bool load(const std::string &model_dir, const std::string &safetensors_path = {})
    {
        if (!cfg.load_json(model_dir + "/config.json")) return false;

        std::string sf = safetensors_path;
        if (sf.empty())
        {
            const std::string a = model_dir + "/model.safetensors";
            const std::string b = model_dir + "/model.safetensors-00001-of-00001.safetensors";
            std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
            if (fa.good()) sf = a;
            else if (fb.good()) sf = b;
            else tape_fail("VisionModel::load: no safetensors file under " + model_dir);
        }

        std::unordered_map<std::string, TensorN::SafeTensor> raw;
        try
        {
            raw = TensorN::load_safetensors_raw(sf);
        }
        catch (const std::exception &e)
        {
            tape_fail("VisionModel::load: cannot read safetensors '" + sf + "': " + e.what());
        }

        tape_.clear();
        const std::string P = "model.visual.";
        auto put = [&](const std::string &name, tensor_t t) {
            tape_.set(name, std::move(t));
            tape_.mark_param(name);
        };
        auto get = [&](const std::string &name) -> tensor_t {
            auto it = raw.find(name);
            if (it == raw.end()) tape_fail("VisionModel::load: missing weight '" + name + "'");
            return detail::safetensor_to_f32(it->second, name);
        };

        const int H = cfg.hidden;
        const int D = cfg.heads * cfg.head_dim;
        const size_t win = (size_t)3 * (size_t)cfg.temporal * (size_t)cfg.patch * (size_t)cfg.patch;

        // patch embedding [hidden, 3, temporal, patch, patch] (or flattened)
        {
            tensor_t w = get(P + "patch_embed.proj.weight");
            if (w.shape().empty() || w.shape()[0] != (size_t)H || w.size() != (size_t)H * win)
                tape_fail("VisionModel: patch_embed weight shape mismatch (expected [" +
                          std::to_string(H) + ", 3, " + std::to_string(cfg.temporal) + ", " +
                          std::to_string(cfg.patch) + ", " + std::to_string(cfg.patch) + "])");
            put(P + "patch_embed.proj.weight", std::move(w));
            tensor_t b = get(P + "patch_embed.proj.bias");
            detail::expect_shape(b, {(size_t)H}, P + "patch_embed.proj.bias");
            put(P + "patch_embed.proj.bias", std::move(b));
        }
        {
            tensor_t pos = get(P + "pos_embed.weight");
            detail::expect_shape(pos, {(size_t)cfg.num_pos_emb, (size_t)H}, P + "pos_embed.weight");
            put(P + "pos_embed.weight", std::move(pos));
        }

        for (int i = 0; i < cfg.depth; ++i)
        {
            const std::string b = P + "blocks." + std::to_string(i) + ".";
            auto put_vec = [&](const std::string &suffix, size_t n) {
                tensor_t v = get(b + suffix);
                detail::expect_shape(v, {n}, b + suffix);
                put(b + suffix, std::move(v));
            };
            auto put_mat = [&](const std::string &suffix, size_t out, size_t in) {
                tensor_t v = get(b + suffix);
                detail::expect_shape(v, {out, in}, b + suffix);
                put(b + suffix, std::move(v));
            };
            put_vec("norm1.weight", (size_t)H);
            put_vec("norm1.bias", (size_t)H);
            put_vec("norm2.weight", (size_t)H);
            put_vec("norm2.bias", (size_t)H);
            put_mat("attn.qkv.weight", (size_t)(3 * D), (size_t)H);
            put_vec("attn.qkv.bias", (size_t)(3 * D));
            put_mat("attn.proj.weight", (size_t)H, (size_t)D);
            put_vec("attn.proj.bias", (size_t)H);
            put_mat("mlp.linear_fc1.weight", (size_t)cfg.intermediate, (size_t)H);
            put_vec("mlp.linear_fc1.bias", (size_t)cfg.intermediate);
            put_mat("mlp.linear_fc2.weight", (size_t)H, (size_t)cfg.intermediate);
            put_vec("mlp.linear_fc2.bias", (size_t)H);
        }

        // merger: LayerNorm -> 2x2 pack [nt, hidden*merge^2] -> fc1 -> GELU -> fc2
        {
            const std::string m = P + "merger.";
            tensor_t nw = get(m + "norm.weight");
            detail::expect_shape(nw, {(size_t)H}, m + "norm.weight");
            put(m + "norm.weight", std::move(nw));
            tensor_t nb = get(m + "norm.bias");
            detail::expect_shape(nb, {(size_t)H}, m + "norm.bias");
            put(m + "norm.bias", std::move(nb));

            const size_t packed = (size_t)H * (size_t)cfg.spatial_merge * (size_t)cfg.spatial_merge;
            tensor_t fc1w = get(m + "linear_fc1.weight");
            if (fc1w.shape().size() != 2 || fc1w.shape()[1] != packed)
                tape_fail("VisionModel: merger.linear_fc1.weight shape mismatch");
            const size_t f1 = fc1w.shape()[0];
            put(m + "linear_fc1.weight", std::move(fc1w));
            tensor_t fc1b = get(m + "linear_fc1.bias");
            detail::expect_shape(fc1b, {f1}, m + "linear_fc1.bias");
            put(m + "linear_fc1.bias", std::move(fc1b));
            tensor_t fc2w = get(m + "linear_fc2.weight");
            detail::expect_shape(fc2w, {(size_t)cfg.out_hidden, f1}, m + "linear_fc2.weight");
            put(m + "linear_fc2.weight", std::move(fc2w));
            tensor_t fc2b = get(m + "linear_fc2.bias");
            detail::expect_shape(fc2b, {(size_t)cfg.out_hidden}, m + "linear_fc2.bias");
            put(m + "linear_fc2.bias", std::move(fc2b));
        }

        graph_ready_ = false;
        out_name_.clear();
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    tape_t &tape() { return tape_; }
    const tape_t &tape() const { return tape_; }

    // Rebuilds the encoder graph on the internal Tape for `prep` and executes
    // it (Eager) — returns the output Var of shape [prep.n_tokens, out_hidden].
    Var<float> build(const VisionPrep &prep)
    {
        if (!loaded_) tape_fail("VisionModel::build: model not loaded");
        const VisionConfig &c = cfg;
        if (prep.patch_size != c.patch || prep.merge_size != c.spatial_merge ||
            prep.temporal_patch_size != c.temporal)
            tape_fail("VisionModel::build: VisionPrep patch/merge/temporal does not match config");
        if (prep.grid_h <= 0 || prep.grid_w <= 0 || prep.grid_h % c.spatial_merge != 0 ||
            prep.grid_w % c.spatial_merge != 0)
            tape_fail("VisionModel::build: grid must be positive and divisible by spatial_merge");
        const int P = prep.grid_h * prep.grid_w;
        if (prep.n_patches != P || prep.n_tokens != P / (c.spatial_merge * c.spatial_merge))
            tape_fail("VisionModel::build: VisionPrep counts are inconsistent");
        const int H = prep.grid_h * c.patch;
        const int W = prep.grid_w * c.patch;
        if (prep.pixels.size() !=
            (size_t)3 * (size_t)c.temporal * (size_t)H * (size_t)W)
            tape_fail("VisionModel::build: pixels size does not match grid");

        tape_t &t = tape_;
        t.clear_ops();
        t.set("pixels", tensor_t({(size_t)3, (size_t)c.temporal, (size_t)H, (size_t)W},
                                 prep.pixels));

        const std::string Pn = "model.visual.";
        const std::vector<int64_t> order(prep.patch_order.begin(), prep.patch_order.end());
        const std::vector<int64_t> idx(prep.interp_idx.begin(), prep.interp_idx.end());
        const std::vector<int64_t> pos(prep.vis_pos.begin(), prep.vis_pos.end());

        auto pe_name = t.fresh_name("vis_patch");
        auto patch = t.run(make_vision_patch_embed<float>(
            pe_name + "/op", "pixels", Pn + "patch_embed.proj.weight",
            Pn + "patch_embed.proj.bias", pe_name, 3, c.temporal, H, W, c.patch, c.patch, c.hidden,
            order));
        auto posname = t.fresh_name("vis_pos");
        auto posv = t.run(make_vision_pos_embed<float>(posname + "/op", Pn + "pos_embed.weight",
                                                       posname, idx, prep.interp_wgt));
        auto h = patch | flow::add(posv.key());

        for (int i = 0; i < c.depth; ++i)
        {
            const std::string b = Pn + "blocks." + std::to_string(i) + ".";
            auto n1 = h | flow::layernorm(b + "norm1.weight", b + "norm1.bias", c.eps);
            auto qkv = n1 | flow::linear(b + "attn.qkv.weight", b + "attn.qkv.bias");

            auto qn = t.fresh_name("vis_q");
            auto kn = t.fresh_name("vis_k");
            auto vn = t.fresh_name("vis_v");
            t.run(make_split_qkv<float>(qn + "/op", qkv.key(), qn, kn, vn));
            auto q = t.var(qn) | flow::vision_rope(P, c.heads, c.head_dim, pos);
            auto k = t.var(kn) | flow::vision_rope(P, c.heads, c.head_dim, pos);
            auto an = t.fresh_name("vis_attn");
            auto a = t.run(make_dense_mha<float>(an + "/op", q.key(), k.key(), vn, an, 1, P,
                                                 c.heads, c.head_dim, /*causal=*/false));
            auto o = a | flow::linear(b + "attn.proj.weight", b + "attn.proj.bias");
            auto h2 = h | flow::add(o.key());

            auto n2 = h2 | flow::layernorm(b + "norm2.weight", b + "norm2.bias", c.eps);
            auto f = n2 | flow::linear(b + "mlp.linear_fc1.weight", b + "mlp.linear_fc1.bias") |
                     flow::gelu | flow::linear(b + "mlp.linear_fc2.weight", b + "mlp.linear_fc2.bias");
            h = h2 | flow::add(f.key());
        }

        // merger: per-patch LayerNorm -> pack 2x2 -> fc1 -> exact GELU -> fc2
        const size_t nt = (size_t)prep.n_tokens;
        const size_t packed =
            (size_t)c.hidden * (size_t)c.spatial_merge * (size_t)c.spatial_merge;
        auto m = h | flow::layernorm(Pn + "merger.norm.weight", Pn + "merger.norm.bias", c.eps);
        auto out = m | flow::reshape({nt, packed}) |
                   flow::linear(Pn + "merger.linear_fc1.weight", Pn + "merger.linear_fc1.bias") |
                   flow::gelu |
                   flow::linear(Pn + "merger.linear_fc2.weight", Pn + "merger.linear_fc2.bias");
        graph_ready_ = true;
        cache_grid_h_ = prep.grid_h;
        cache_grid_w_ = prep.grid_w;
        cache_patch_ = c.patch;
        cache_merge_ = c.spatial_merge;
        cache_temporal_ = c.temporal;
        out_name_ = out.key();
        return out;
    }

    // Convenience: run one image preprocessing result through the encoder and
    // return the visual feature tensor [n_tokens, out_hidden].
    //
    // Engine-overhead optimization: all per-image structure (patch order,
    // pos_embed taps, vision-rope positions, layer graph) depends only on the
    // feature-grid size, not on pixel values.  When consecutive images share a
    // grid we update the `pixels` tensor in place and replay the existing op
    // list (one `forward()` call), avoiding graph rebuilds, fresh-name
    // allocations and hash-table lookups for every frame.  A different grid
    // rebuilds once.
    tensor_t forward(const VisionPrep &prep)
    {
        if (graph_ready_ && cache_grid_h_ == prep.grid_h && cache_grid_w_ == prep.grid_w &&
            cache_patch_ == prep.patch_size && cache_merge_ == prep.merge_size &&
            cache_temporal_ == prep.temporal_patch_size)
        {
            const int H = prep.grid_h * cfg.patch;
            const int W = prep.grid_w * cfg.patch;
            tape_.assign_host("pixels",
                              {(size_t)3, (size_t)cfg.temporal, (size_t)H, (size_t)W},
                              prep.pixels);
            tape_.forward();
            return tape_.tensor(out_name_).shallow_copy();
        }
        Var<float> out = build(prep);
        return out.tensor().shallow_copy();
    }

private:
    tape_t tape_;
    bool loaded_ = false;
    bool graph_ready_ = false;
    int cache_grid_h_ = 0, cache_grid_w_ = 0;
    int cache_patch_ = 0, cache_merge_ = 0, cache_temporal_ = 0;
    std::string out_name_;
};

} // namespace Tape::vision

#endif // __TAPE_MULTIMODAL_VISION_HPP__
