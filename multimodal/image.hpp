#ifndef __TAPE_VISION_IMAGE_HPP__
#define __TAPE_VISION_IMAGE_HPP__
// ============================================================================
// multimodal/image.hpp — image loading and Qwen3.5-VL preprocessing for Tape.
//
// Ported from CXX-Model-Inference src/image.{hpp,cpp}:
//   * load_image via vendored stb_image (PNG/JPEG/BMP/TGA/PNM/...)
//   * smart_resize (HF Qwen2VL: dimensions are multiples of patch*merge and
//     total pixels stay inside [min_pixels, max_pixels])
//   * separable bicubic resize (Keys a=-0.75, torchvision BICUBIC semantics)
//   * normalisation + temporal double frame -> pixels [3, temporal, H, W]
//   * spatial-merge patch order, bilinear pos_embed taps, vision-rope (h,w)
//     positions (all indexed in block-major order, matching HF)
//
// The header is self-contained for header-only use: stb_image is compiled
// static in each TU that includes it (STB_IMAGE_STATIC), so no .cpp is needed.
// ============================================================================

#include "../Tape.hpp"

#ifndef STBI_INCLUDE_STB_IMAGE_H
#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#ifndef STB_IMAGE_STATIC
#define STB_IMAGE_STATIC
#endif
#include "stb_image.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace Tape::vision
{

// Decoded image: RGB, planar [3, H, W], values in [0, 1].
struct LoadedImage
{
    int w = 0, h = 0;
    std::vector<float> rgb;
};

// Load an image file (stb_image, converted to 3-channel RGB).
inline bool load_image(const std::string &path, LoadedImage &img)
{
    int w = 0, h = 0, ch = 0;
    unsigned char *data = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!data) return false;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t)3 * (size_t)w * (size_t)h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++)
                img.rgb[((size_t)c * (size_t)h + (size_t)y) * (size_t)w + (size_t)x] =
                    data[((size_t)y * (size_t)w + (size_t)x) * 3 + (size_t)c] / 255.0f;
    stbi_image_free(data);
    return true;
}

// Build a LoadedImage from interleaved RGB8 bytes [H, W, 3] (row-major).
inline bool image_from_rgb8(const uint8_t *rgb, int w, int h, LoadedImage &img)
{
    if (!rgb || w <= 0 || h <= 0) return false;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t)3 * (size_t)w * (size_t)h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++)
                img.rgb[((size_t)c * (size_t)h + (size_t)y) * (size_t)w + (size_t)x] =
                    rgb[((size_t)y * (size_t)w + (size_t)x) * 3 + (size_t)c] / 255.0f;
    return true;
}

// Image preprocessing configuration (defaults match Qwen3.5-VL / reference).
struct ImagePrepConfig
{
    int patch_size = 16;
    int merge_size = 2;
    int num_grid_per_side = 48; // sqrt(num_position_embeddings=2304)
    int temporal_patch_size = 2;
    int min_pixels = 256 * 256;
    int max_pixels = 4096 * 4096;
    float norm_mean = 0.5f;
    float norm_std = 0.5f;
};

// Host-side preprocessing result consumed by VisionModel::forward()/build().
struct VisionPrep
{
    int grid_h = 0, grid_w = 0;     // feature grid (resized H/patch, W/patch)
    int n_patches = 0;              // grid_h * grid_w
    int n_tokens = 0;               // n_patches / (merge*merge)
    int patch_size = 16;
    int merge_size = 2;
    int temporal_patch_size = 2;
    std::vector<float> pixels;      // [3, temporal, H, W] fp32 normalised
    std::vector<int> interp_idx;    // [n_patches, 4] bilinear pos_embed taps
    std::vector<float> interp_wgt;  // [n_patches, 4]
    std::vector<int> patch_order;   // [n_patches] raster patch -> block-major row
    std::vector<int> vis_pos;       // [n_patches, 2] vision-rope (h, w)
};

// HF Qwen2VL smart_resize: round dimensions to a factor multiple and keep the
// pixel budget inside [min_pixels, max_pixels].
inline void smart_resize(int height, int width, int factor, int min_pixels, int max_pixels,
                         int &out_h, int &out_w)
{
    auto round_to = [&](int v) { return (int)std::round((double)v / factor) * factor; };
    int h_bar = round_to(height);
    int w_bar = round_to(width);
    if (h_bar * w_bar > max_pixels)
    {
        double beta = std::sqrt((double)height * width / max_pixels);
        h_bar = (int)std::max(factor, (int)std::floor(height / beta / factor) * factor);
        w_bar = (int)std::max(factor, (int)std::floor(width / beta / factor) * factor);
    }
    else if (h_bar * w_bar < min_pixels)
    {
        double beta = std::sqrt((double)min_pixels / ((double)height * width));
        h_bar = (int)std::ceil(height * beta / factor) * factor;
        w_bar = (int)std::ceil(width * beta / factor) * factor;
    }
    out_h = h_bar;
    out_w = w_bar;
}

namespace detail
{
    // Bicubic taps (Keys a=-0.75, matches torchvision BICUBIC, no antialiasing).
    inline void bicubic_taps(double src, double dst_size, double src_size, int &i0, int &i1,
                             int &i2, int &i3, double &w0, double &w1, double &w2, double &w3)
    {
        double coord = (src + 0.5) * src_size / dst_size - 0.5;
        int f = (int)std::floor(coord);
        double t = coord - f;
        const double a = -0.75;
        double w[4];
        for (int i = 0; i < 4; i++)
        {
            double d = std::abs(t - (double)(i - 1));
            double val;
            if (d <= 1.0)
                val = ((a + 2) * d - (a + 3)) * d * d + 1;
            else if (d < 2.0)
                val = ((a * d - 5 * a) * d + 8 * a) * d - 4 * a;
            else
                val = 0.0;
            w[i] = val;
        }
        int taps[4] = {f - 1, f, f + 1, f + 2};
        for (int i = 0; i < 4; i++)
        {
            if (taps[i] < 0) taps[i] = 0;
            if (taps[i] >= (int)src_size) taps[i] = (int)src_size - 1;
        }
        i0 = taps[0];
        i1 = taps[1];
        i2 = taps[2];
        i3 = taps[3];
        w0 = w[0];
        w1 = w[1];
        w2 = w[2];
        w3 = w[3];
    }

    // Separable bicubic resize: rgb [3, H, W] (in [0,1]) -> [3, Hr, Wr].
    //
    // The taps depend only on the output index, so they are computed once per
    // output column / row instead of once per pixel.  That is the whole cost of
    // the naive version (bicubic_taps is ~40 flops of double math, previously
    // re-evaluated H*Wr + Hr*Wr times); hoisting it cut image preprocessing on a
    // 500x375 input from ~4.9 ms to ~1.4 ms.
    struct taps_t
    {
        int i0, i1, i2, i3;
        float w0, w1, w2, w3;
    };

    inline void bicubic_resize(const std::vector<float> &src, int H, int W, int Hr, int Wr,
                               std::vector<float> &dst)
    {
        dst.assign((size_t)3 * (size_t)Hr * (size_t)Wr, 0.0f);
        std::vector<float> tmp((size_t)3 * (size_t)H * (size_t)Wr);

        std::vector<taps_t> ht((size_t)Wr), vt((size_t)Hr);
        for (int x = 0; x < Wr; x++)
        {
            double w0, w1, w2, w3;
            bicubic_taps(x, Wr, W, ht[(size_t)x].i0, ht[(size_t)x].i1, ht[(size_t)x].i2,
                         ht[(size_t)x].i3, w0, w1, w2, w3);
            ht[(size_t)x].w0 = (float)w0;
            ht[(size_t)x].w1 = (float)w1;
            ht[(size_t)x].w2 = (float)w2;
            ht[(size_t)x].w3 = (float)w3;
        }
        for (int y = 0; y < Hr; y++)
        {
            double w0, w1, w2, w3;
            bicubic_taps(y, Hr, H, vt[(size_t)y].i0, vt[(size_t)y].i1, vt[(size_t)y].i2,
                         vt[(size_t)y].i3, w0, w1, w2, w3);
            vt[(size_t)y].w0 = (float)w0;
            vt[(size_t)y].w1 = (float)w1;
            vt[(size_t)y].w2 = (float)w2;
            vt[(size_t)y].w3 = (float)w3;
        }

        for (int c = 0; c < 3; c++)
            for (int y = 0; y < H; y++)
            {
                const float *row = &src[((size_t)c * (size_t)H + (size_t)y) * (size_t)W];
                float *orow = &tmp[((size_t)c * (size_t)H + (size_t)y) * (size_t)Wr];
                for (int x = 0; x < Wr; x++)
                {
                    const taps_t &t = ht[(size_t)x];
                    orow[x] = t.w0 * row[t.i0] + t.w1 * row[t.i1] + t.w2 * row[t.i2] +
                              t.w3 * row[t.i3];
                }
            }
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < Hr; y++)
            {
                const taps_t &t = vt[(size_t)y];
                const float *r0 = &tmp[((size_t)c * (size_t)H + (size_t)t.i0) * (size_t)Wr];
                const float *r1 = &tmp[((size_t)c * (size_t)H + (size_t)t.i1) * (size_t)Wr];
                const float *r2 = &tmp[((size_t)c * (size_t)H + (size_t)t.i2) * (size_t)Wr];
                const float *r3 = &tmp[((size_t)c * (size_t)H + (size_t)t.i3) * (size_t)Wr];
                float *orow = &dst[((size_t)c * (size_t)Hr + (size_t)y) * (size_t)Wr];
                for (int x = 0; x < Wr; x++)
                    orow[x] = t.w0 * r0[x] + t.w1 * r1[x] + t.w2 * r2[x] + t.w3 * r3[x];
            }
    }
} // namespace detail

// Full preprocessing: smart_resize -> bicubic -> normalise -> patch indices
// (consumed by VisionModel).
inline VisionPrep prepare_image(const LoadedImage &img, const ImagePrepConfig &cfg = {})
{
    const int patch = cfg.patch_size;
    const int merge = cfg.merge_size;
    const int temporal = std::max(1, cfg.temporal_patch_size);
    const int factor = patch * merge;
    const int side = cfg.num_grid_per_side;

    int Hr = 0, Wr = 0;
    smart_resize(img.h, img.w, factor, cfg.min_pixels, cfg.max_pixels, Hr, Wr);

    std::vector<float> resized;
    detail::bicubic_resize(img.rgb, img.h, img.w, Hr, Wr, resized);

    const int grid_h = Hr / patch;
    const int grid_w = Wr / patch;
    const int P = grid_h * grid_w;

    VisionPrep prep;
    prep.grid_h = grid_h;
    prep.grid_w = grid_w;
    prep.n_patches = P;
    prep.n_tokens = P / (merge * merge);
    prep.patch_size = patch;
    prep.merge_size = merge;
    prep.temporal_patch_size = temporal;

    // Normalise (mean/std) and duplicate across temporal frames -> [3, T, H, W].
    const size_t frame = (size_t)Hr * (size_t)Wr;
    prep.pixels.resize((size_t)3 * (size_t)temporal * frame);
    for (int c = 0; c < 3; c++)
        for (int f = 0; f < temporal; f++)
            for (int y = 0; y < Hr; y++)
                for (int x = 0; x < Wr; x++)
                {
                    float v = resized[((size_t)c * (size_t)Hr + (size_t)y) * (size_t)Wr + (size_t)x];
                    prep.pixels[(((size_t)c * (size_t)temporal + (size_t)f) * (size_t)Hr +
                                 (size_t)y) * (size_t)Wr + (size_t)x] =
                        (v - cfg.norm_mean) / cfg.norm_std;
                }

    // Block-major spatial-merge bookkeeping (matches HF).
    prep.patch_order.resize((size_t)P);
    prep.interp_idx.assign((size_t)P * 4, 0);
    prep.interp_wgt.assign((size_t)P * 4, 0.0f);
    prep.vis_pos.assign((size_t)P * 2, 0);
    for (int r = 0; r < P; r++)
    {
        int row = r / grid_w, col = r % grid_w;
        int bm = ((row / merge) * (grid_w / merge) + col / merge) * (merge * merge) +
                 (row % merge) * merge + (col % merge);
        prep.patch_order[(size_t)r] = bm;
    }
    for (int p = 0; p < P; p++)
    {
        int in_col = p % merge;
        int in_row = (p / merge) % merge;
        int block_col = (p / (merge * merge)) % (grid_w / merge);
        int block_row = p / (merge * merge * (grid_w / merge));
        int row = block_row * merge + in_row;
        int col = block_col * merge + in_col;
        prep.vis_pos[(size_t)(2 * p + 0)] = row;
        prep.vis_pos[(size_t)(2 * p + 1)] = col;

        double srow = (double)row * (side - 1) / (double)std::max(grid_h - 1, 1);
        double scol = (double)col * (side - 1) / (double)std::max(grid_w - 1, 1);
        int fr = (int)std::floor(srow), fc = (int)std::floor(scol);
        int tr[2] = {fr, fr + 1};
        int tc[2] = {fc, fc + 1};
        if (tr[1] > side - 1) tr[1] = side - 1;
        if (tc[1] > side - 1) tc[1] = side - 1;
        double wr0 = 1.0 - (srow - fr), wr1 = 1.0 - wr0;
        double wc0 = 1.0 - (scol - fc), wc1 = 1.0 - wc0;
        int n = 0;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
            {
                prep.interp_idx[(size_t)(p * 4 + n)] = tr[a] * side + tc[b];
                prep.interp_wgt[(size_t)(p * 4 + n)] =
                    (float)((a == 0 ? wr0 : wr1) * (b == 0 ? wc0 : wc1));
                n++;
            }
    }
    return prep;
}

} // namespace Tape::vision

#endif // __TAPE_VISION_IMAGE_HPP__
