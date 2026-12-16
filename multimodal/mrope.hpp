#ifndef __TAPE_MULTIMODAL_MROPE_HPP__
#define __TAPE_MULTIMODAL_MROPE_HPP__
// ============================================================================
// multimodal/mrope.hpp — multimodal RoPE (mRoPE) position layout for Qwen3.5.
//
// Ported from CXX-Model-Inference src/main.cpp build_pos3():
//   * text tokens advance all three axes (T/H/W) by one per token;
//   * a contiguous run of <|image_pad|> tokens (spatial_merge x spatial_merge
//     patches per visual token) gets T = current position, H/W = row/col on the
//     language-side grid (grid_h/merge, grid_w/merge);
//   * after an image the running position advances by max(grid_h, grid_w)/merge;
//   * rope_delta = max_pos + 1 - S is the offset later text tokens must add
//     (used for incremental prefill / decode steps).
//
// `pos3` is laid out as [T(0..S-1), H(S..2S-1), W(2S..3S-1)] (int64 ids).
// ============================================================================

#include "../Tape.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Tape::multimodal
{

struct MRopeLayout
{
    std::vector<int64_t> pos3; // 3*S positions (T, H, W)
    int64_t rope_delta = 0;    // max_pos + 1 - S
};

inline int count_token(const std::vector<int64_t> &ids, int token_id)
{
    int n = 0;
    for (int64_t id : ids)
        if (id == token_id) ++n;
    return n;
}

inline MRopeLayout build_mrope_positions(const std::vector<int64_t> &ids, int image_token_id,
                                         int grid_h, int grid_w, int spatial_merge = 2)
{
    if (spatial_merge <= 0 || grid_h <= 0 || grid_w <= 0)
        throw std::invalid_argument("build_mrope_positions: bad grid/merge config");
    if (grid_h % spatial_merge != 0 || grid_w % spatial_merge != 0)
        throw std::invalid_argument("build_mrope_positions: grid must be divisible by merge");

    const int S = (int)ids.size();
    MRopeLayout out;
    out.pos3.assign((size_t)3 * (size_t)S, 0);

    // Maximal contiguous runs of image tokens.
    std::vector<std::pair<int, int>> img_ranges;
    for (int i = 0; i < S;)
    {
        if (ids[(size_t)i] == image_token_id)
        {
            int j = i;
            while (j < S && ids[(size_t)j] == image_token_id) j++;
            img_ranges.emplace_back(i, j);
            i = j;
        }
        else
        {
            ++i;
        }
    }

    std::vector<std::pair<int, int>> segs;
    int prev = 0;
    for (auto &r : img_ranges)
    {
        if (prev < r.first) segs.emplace_back(prev, r.first);
        segs.push_back(r);
        prev = r.second;
    }
    if (prev < S) segs.emplace_back(prev, S);

    const int llm_h = grid_h / spatial_merge;
    const int llm_w = grid_w / spatial_merge;
    const int n_img_tokens = llm_h * llm_w;
    int cur = 0;
    for (auto &[a, b] : segs)
    {
        if (a == b) continue;
        const bool is_img = ids[(size_t)a] == image_token_id;
        if (!is_img)
        {
            for (int t = a; t < b; ++t)
            {
                out.pos3[(size_t)t] = cur + (t - a);
                out.pos3[(size_t)S + (size_t)t] = cur + (t - a);
                out.pos3[(size_t)(2 * S + t)] = cur + (t - a);
            }
            cur += b - a;
        }
        else
        {
            const int got = b - a;
            if (got != n_img_tokens)
                throw std::invalid_argument(
                    "build_mrope_positions: image_pad run length " + std::to_string(got) +
                    " does not match grid_h/merge * grid_w/merge = " +
                    std::to_string(n_img_tokens));
            for (int k = 0; k < n_img_tokens; ++k)
            {
                const int ph = k / llm_w, pw = k % llm_w;
                out.pos3[(size_t)(a + k)] = cur;
                out.pos3[(size_t)(S + a + k)] = cur + ph;
                out.pos3[(size_t)(2 * S + a + k)] = cur + pw;
            }
            cur += std::max(grid_h, grid_w) / spatial_merge;
        }
    }

    int64_t maxpos = 0;
    for (int64_t v : out.pos3)
        if (v > maxpos) maxpos = v;
    out.rope_delta = maxpos + 1 - S;
    return out;
}

// Incremental (text-only) positions for tokens appended after `past_len`
// tokens: position = past_len + i + rope_delta on all three axes.
inline std::vector<int64_t> build_text_mrope_positions(int past_len, int length,
                                                       int64_t rope_delta)
{
    std::vector<int64_t> pos3((size_t)3 * (size_t)length, 0);
    for (int t = 0; t < length; ++t)
    {
        const int64_t p = (int64_t)past_len + t + rope_delta;
        pos3[(size_t)t] = p;
        pos3[(size_t)(length + t)] = p;
        pos3[(size_t)(2 * length + t)] = p;
    }
    return pos3;
}

} // namespace Tape::multimodal

#endif // __TAPE_MULTIMODAL_MROPE_HPP__
