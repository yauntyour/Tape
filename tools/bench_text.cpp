// ============================================================================
// tools/bench_text.cpp — micro-benchmark for the non-operator engine services:
// native BPE tokenizer, Jinja chat-template rendering and image preprocessing.
// These run once per conversation turn, so their cost is engine overhead rather
// than model cost; this is the harness the optimizations were measured with.
//
//   g++ -O3 -march=native -std=c++26 -fopenmp -I. tools/bench_text.cpp -lopenblas
// ============================================================================
#include "Tape.hpp"
#include <chrono>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace txt = Tape::text;
namespace vis = Tape::vision;

static double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// GPT-2 byte <-> unicode codepoint alphabet (same table the tokenizer uses).
static int byte_to_codepoint(int b)
{
    auto mapped = [](int x) {
        return (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    };
    if (mapped(b)) return b;
    int n = 0;
    for (int x = 0; x < b; x++)
        if (!mapped(x)) n++;
    return 256 + n;
}

static std::string utf8_of(int cp)
{
    std::string s;
    if (cp < 0x80)
        s += (char)cp;
    else if (cp < 0x800)
    {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    }
    else
    {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
    return s;
}

static std::string json_escape(const std::string &s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

// A GPT-2-shaped ByteLevel BPE vocabulary: the 256 byte tokens plus the merges
// an off-line greedy pass over `corpus` produces, so BPE has real work to do.
static std::string build_tokenizer_json(const std::string &corpus)
{
    std::vector<std::string> sym; // id-1 -> symbol text
    for (int b = 0; b < 256; ++b) sym.push_back(utf8_of(byte_to_codepoint(b)));

    std::vector<std::string> seq;
    for (size_t i = 0; i < corpus.size(); ++i)
        seq.push_back(sym[(size_t)(unsigned char)corpus[i]]);

    std::vector<std::pair<std::string, int>> merged_vocab;
    std::vector<std::pair<std::string, std::string>> merge_list;
    for (int round = 0; round < 32; ++round)
    {
        std::pair<std::string, std::string> best;
        size_t best_n = 0;
        for (size_t i = 0; i + 1 < seq.size(); ++i)
        {
            size_t n = 0;
            for (size_t j = 0; j + 1 < seq.size(); ++j)
                if (seq[j] == seq[i] && seq[j + 1] == seq[i + 1]) ++n;
            if (n > best_n)
            {
                best_n = n;
                best = {seq[i], seq[i + 1]};
            }
        }
        if (best_n < 2) break;
        merge_list.push_back(best);
        const std::string merged = best.first + best.second;
        merged_vocab.emplace_back(merged, (int)sym.size() + 1);
        sym.push_back(merged);
        std::vector<std::string> next;
        for (size_t i = 0; i < seq.size();)
        {
            if (i + 1 < seq.size() && seq[i] == best.first && seq[i + 1] == best.second)
            {
                next.push_back(merged);
                i += 2;
            }
            else
            {
                next.push_back(seq[i]);
                ++i;
            }
        }
        seq.swap(next);
    }

    std::string json =
        "{\"version\":\"1.0\","
        "\"added_tokens\":[{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true}],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"<|endoftext|>\":0";
    for (int b = 0; b < 256; ++b)
        json += ",\"" + json_escape(utf8_of(byte_to_codepoint(b))) + "\":" + std::to_string(b + 1);
    for (auto &kv : merged_vocab)
        json += ",\"" + json_escape(kv.first) + "\":" + std::to_string(kv.second);
    json += "},\"merges\":[";
    for (size_t i = 0; i < merge_list.size(); ++i)
    {
        if (i) json += ",";
        json += "[\"" + json_escape(merge_list[i].first) + "\",\"" +
                json_escape(merge_list[i].second) + "\"]";
    }
    json += "]},\"pre_tokenizer\":{\"type\":\"ByteLevel\"}}";
    return json;
}

int main()
{
    std::string prompt =
        "The quick brown fox jumps over the lazy dog. "
        "In a distant galaxy, an artificial intelligence researches ancient texts, "
        "gathering information and reasoning about the consequences of its own answers. ";
    for (int i = 0; i < 8; ++i) prompt += prompt;

    std::string json = build_tokenizer_json(prompt);
    txt::BPETokenizer tok;
    if (!tok.load_from_json_string(json))
    {
        std::printf("tokenizer load failed\n");
        return 1;
    }

    auto ids = tok.encode(prompt, false);
    std::string back = tok.decode(ids);
    printf("prompt chars=%zu tokens=%zu roundtrip=%s\n", prompt.size(), ids.size(),
           back == prompt ? "ok" : "MISMATCH");

    const int iters = 200;
    size_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) sink += tok.encode(prompt, false).size();
    double enc_ms = ms_since(t0) / iters;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) sink += tok.decode(ids).size();
    double dec_ms = ms_since(t0) / iters;

    // ---- chat template ----
    std::vector<txt::ChatMessage> msgs;
    msgs.push_back(txt::ChatMessage{"system", "You are a helpful assistant.", std::nullopt, {}});
    for (int i = 0; i < 6; ++i)
    {
        msgs.push_back(txt::ChatMessage{"user",
                                        "Question " + std::to_string(i) +
                                            ": explain the previous answer in detail.",
                                        std::nullopt, {}});
        msgs.push_back(txt::ChatMessage{"assistant",
                                        "Answer: it depends on the context and on the details of "
                                        "the question that was asked.",
                                        std::nullopt, {}});
    }
    auto tpl = txt::ChatTemplate::qwen35();
    txt::ChatRenderOptions opt;
    std::string r = tpl.render(msgs, opt);
    sink += r.size();

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) sink += tpl.render(msgs, opt).size();
    double chat_ms = ms_since(t0) / iters;

    // ---- image preprocessing ----
    vis::LoadedImage img;
    img.w = 500;
    img.h = 375;
    img.rgb.assign((size_t)3 * img.w * img.h, 0.5f);
    vis::ImagePrepConfig cfg;
    auto prep = vis::prepare_image(img, cfg);
    sink += prep.pixels.size();

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) sink += vis::prepare_image(img, cfg).pixels.size();
    double img_ms = ms_since(t0) / 20;

    printf("tokenizer encode : %8.3f ms\n", enc_ms);
    printf("tokenizer decode : %8.3f ms\n", dec_ms);
    printf("chat render      : %8.3f ms  (%zu chars)\n", chat_ms, r.size());
    printf("image preprocess : %8.3f ms  (%d patches -> %d tokens)\n", img_ms, prep.n_patches,
           prep.n_tokens);
    (void)sink;
    return 0;
}
