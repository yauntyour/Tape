#ifndef __TAPE_TEXT_TOKENIZER_HPP__
#define __TAPE_TEXT_TOKENIZER_HPP__

// ============================================================
// text/tokenizer.hpp — Tape 的原生 BPE 分词器 (升级版)
//
// 实现来自 D:\Developments\ML\TokenTrace 的 tokenizer.hpp (专门的优化版本)。
// 相对 Tape 上一版的关键升级:
//   * 归一化链路完整: NFC (nfc.hpp) / Replace(" "->"▁") / byte_fallback
//   * 三类预分词自动判定: ByteLevel (GPT-2) / Qwen Split 正则 / SentencePiece
//   * 与 huggingface/tokenizers 逐 token 完全一致 (旧版只是正则近似)
//   * 向量化 ASCII 类别扫描 + 线程局部词缓存 + id 化合并表 + 布隆过滤器
//   * 并行批处理 encode_batch / encode_batch_fast (扁平结果, 无逐样本 malloc)
// 依赖: 本目录 unicode.hpp / nfc.hpp, 以及 TensorN/core/HF/json.hpp (nlohmann json)
//

// ============================================================

// ============================================================
// BPE Tokenizer (ByteLevel / Qwen / SentencePiece 全支持, C++20, 单头文件)
//
// - 加载 HuggingFace tokenizer.json, 提供 encode / decode / encode_batch /
//   encode_batch_fast, 与 huggingface/tokenizers 逐 token 完全一致
// - 支持三类预分词/归一化 (由 tokenizer.json 自动判定):
//     * ByteLevel (GPT2 / Minimind 正则)
//     * Sequence[Split(regex), ByteLevel] (Qwen 正则 + NFC 归一化)
//     * 无预分词 + Replace(" "->"▁") + byte_fallback (SentencePiece / yi64k)
// - C++20: std::span / std::string_view / std::jthread / std::stop_token /
//          std::countr_zero / consteval 表 / if constexpr / [[likely]]
// - 快速路径:
//     * 预分词直接扫描 UTF-8, 零分配
//       - ASCII 分类表 + AVX2/SSE2 向量化同类 run 扫描, 非 ASCII 走 Unicode 表
//     * Unicode 分类预计算表 (0x110000 项) + 字母含标记版本 (供 Qwen \p{L}\p{M})
//     * NFC 归一化 (nfc.hpp): 块映射快速判定是否已规范, 否则完整分解/排序/合成
//     * 单字节预分词直接映射字节符号 id, 跳过 hash / 查表 / BPE
//     * BPE 以 token id 进行, 合并表为"左符号索引 + 定长切片"
//       - 条目打包成 8 字节 (right:21 | rank:22 | merged:21), 比 12 字节结构更贴 L2
//       - 前置自适应布隆过滤器 (8~128 KB): |merges| 对 / V^2 可能对, 极度稀疏,
//         单次 L1 访问即可否决绝大多数不存在的合并 (完美哈希级别的判定成本)
//     * 线程局部词缓存: 65536 槽 (16 字节/槽, 一缓存行 4 槽), 负载 ~0.63,
//       线性探测平均 ~1.1 次探测; 短词内联 8 字节键 (免 memcmp),
//       单 id 结果内联在槽内 (免二次访存), 长词键与 ids 存于 arena
//     * 未命中时: 短词无分支最小扫描 O(L^2) / 长词 O(L log L) 链表+最小堆 BPE
//     * 整段 BPE (SentencePiece): 两级位图优先队列替代堆, push/pop O(1) 且与
//       (rank,left) 全局堆序完全等价; 长文本按 2048 字符分块并留足上下文
//     * 特殊 token / added_tokens 使用字节 trie 左到右匹配, 不破坏预分词
//     * decode 每 token 预计算 {偏移, 长度}, 8 字节定长拷贝拼接 (越界安全)
//     * 线程池: 持久 std::jthread + 全无锁调度 (无 std::mutex / condition_variable)
//       - 任务发布 = 原子指针 + epoch (release/acquire)
//       - 参与权 = enlisted_.fetch_add; 完成等待 = atomic::wait/notify
//       - 空闲等待 = 短自旋后原子等待; 并发调用用 atomic_flag 自旋串行化
//       - 分块窃取领取任务, 参与线程数 = min(threads, concurrency)
//       - 工作线程内嵌套调用自动降级为串行 (防重入死锁)
//     * 单串 encode 并行: 按"安全分句点"切块 (类变 / 非收缩词处), 静态划分使
//       每线程词缓存只装 1/P 的词; 归一化与特殊 token 扫描仍串行 (<10%)
//     * encode_batch_fast 单次大分配 + 每块一次原子预留, 消除逐样本 malloc
// ============================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <span>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "../TensorN/core/HF/json.hpp"
#include "unicode.hpp"
#include "nfc.hpp"

namespace Tape::text
{

namespace bpe_detail {

enum : uint8_t
{
    C_OTHER = 0,
    C_LETTER = 1,
    C_NUMBER = 2,
    C_SPACE = 3,
    C_NONASCII = 0xFF
};

// ---------------------------------------------------------------------------
// Unicode 分类表: \p{L}, \p{N}, \s (Rust/Unicode White_Space)
// 字母表由 Python unicodedata 15.0 生成 (L 类, 不含 M; GPT-2 regex 语义)
// ---------------------------------------------------------------------------
struct ClassTable
{
    std::array<uint8_t, 0x110000> cls{};

    ClassTable()
    {
        static constexpr int L[][2] = {
        {65,90},{97,122},{170,170},{181,181},{186,186},{192,214},{216,246},{248,705},
        {710,721},{736,740},{748,748},{750,750},{880,884},{886,887},{890,893},{895,895},
        {902,902},{904,906},{908,908},{910,929},{931,1013},{1015,1153},{1162,1327},{1329,1366},
        {1369,1369},{1376,1416},{1488,1514},{1519,1522},{1568,1610},{1646,1647},{1649,1747},{1749,1749},
        {1765,1766},{1774,1775},{1786,1788},{1791,1791},{1808,1808},{1810,1839},{1869,1957},{1969,1969},
        {1994,2026},{2036,2037},{2042,2042},{2048,2069},{2074,2074},{2084,2084},{2088,2088},{2112,2136},
        {2144,2154},{2160,2183},{2185,2190},{2208,2249},{2308,2361},{2365,2365},{2384,2384},{2392,2401},
        {2417,2432},{2437,2444},{2447,2448},{2451,2472},{2474,2480},{2482,2482},{2486,2489},{2493,2493},
        {2510,2510},{2524,2525},{2527,2529},{2544,2545},{2556,2556},{2565,2570},{2575,2576},{2579,2600},
        {2602,2608},{2610,2611},{2613,2614},{2616,2617},{2649,2652},{2654,2654},{2674,2676},{2693,2701},
        {2703,2705},{2707,2728},{2730,2736},{2738,2739},{2741,2745},{2749,2749},{2768,2768},{2784,2785},
        {2809,2809},{2821,2828},{2831,2832},{2835,2856},{2858,2864},{2866,2867},{2869,2873},{2877,2877},
        {2908,2909},{2911,2913},{2929,2929},{2947,2947},{2949,2954},{2958,2960},{2962,2965},{2969,2970},
        {2972,2972},{2974,2975},{2979,2980},{2984,2986},{2990,3001},{3024,3024},{3077,3084},{3086,3088},
        {3090,3112},{3114,3129},{3133,3133},{3160,3162},{3165,3165},{3168,3169},{3200,3200},{3205,3212},
        {3214,3216},{3218,3240},{3242,3251},{3253,3257},{3261,3261},{3293,3294},{3296,3297},{3313,3314},
        {3332,3340},{3342,3344},{3346,3386},{3389,3389},{3406,3406},{3412,3414},{3423,3425},{3450,3455},
        {3461,3478},{3482,3505},{3507,3515},{3517,3517},{3520,3526},{3585,3632},{3634,3635},{3648,3654},
        {3713,3714},{3716,3716},{3718,3722},{3724,3747},{3749,3749},{3751,3760},{3762,3763},{3773,3773},
        {3776,3780},{3782,3782},{3804,3807},{3840,3840},{3904,3911},{3913,3948},{3976,3980},{4096,4138},
        {4159,4159},{4176,4181},{4186,4189},{4193,4193},{4197,4198},{4206,4208},{4213,4225},{4238,4238},
        {4256,4293},{4295,4295},{4301,4301},{4304,4346},{4348,4680},{4682,4685},{4688,4694},{4696,4696},
        {4698,4701},{4704,4744},{4746,4749},{4752,4784},{4786,4789},{4792,4798},{4800,4800},{4802,4805},
        {4808,4822},{4824,4880},{4882,4885},{4888,4954},{4992,5007},{5024,5109},{5112,5117},{5121,5740},
        {5743,5759},{5761,5786},{5792,5866},{5873,5880},{5888,5905},{5919,5937},{5952,5969},{5984,5996},
        {5998,6000},{6016,6067},{6103,6103},{6108,6108},{6176,6264},{6272,6276},{6279,6312},{6314,6314},
        {6320,6389},{6400,6430},{6480,6509},{6512,6516},{6528,6571},{6576,6601},{6656,6678},{6688,6740},
        {6823,6823},{6917,6963},{6981,6988},{7043,7072},{7086,7087},{7098,7141},{7168,7203},{7245,7247},
        {7258,7293},{7296,7304},{7312,7354},{7357,7359},{7401,7404},{7406,7411},{7413,7414},{7418,7418},
        {7424,7615},{7680,7957},{7960,7965},{7968,8005},{8008,8013},{8016,8023},{8025,8025},{8027,8027},
        {8029,8029},{8031,8061},{8064,8116},{8118,8124},{8126,8126},{8130,8132},{8134,8140},{8144,8147},
        {8150,8155},{8160,8172},{8178,8180},{8182,8188},{8305,8305},{8319,8319},{8336,8348},{8450,8450},
        {8455,8455},{8458,8467},{8469,8469},{8473,8477},{8484,8484},{8486,8486},{8488,8488},{8490,8493},
        {8495,8505},{8508,8511},{8517,8521},{8526,8526},{8579,8580},{11264,11492},{11499,11502},{11506,11507},
        {11520,11557},{11559,11559},{11565,11565},{11568,11623},{11631,11631},{11648,11670},{11680,11686},{11688,11694},
        {11696,11702},{11704,11710},{11712,11718},{11720,11726},{11728,11734},{11736,11742},{11823,11823},{12293,12294},
        {12337,12341},{12347,12348},{12353,12438},{12445,12447},{12449,12538},{12540,12543},{12549,12591},{12593,12686},
        {12704,12735},{12784,12799},{13312,19903},{19968,42124},{42192,42237},{42240,42508},{42512,42527},{42538,42539},
        {42560,42606},{42623,42653},{42656,42725},{42775,42783},{42786,42888},{42891,42954},{42960,42961},{42963,42963},
        {42965,42969},{42994,43009},{43011,43013},{43015,43018},{43020,43042},{43072,43123},{43138,43187},{43250,43255},
        {43259,43259},{43261,43262},{43274,43301},{43312,43334},{43360,43388},{43396,43442},{43471,43471},{43488,43492},
        {43494,43503},{43514,43518},{43520,43560},{43584,43586},{43588,43595},{43616,43638},{43642,43642},{43646,43695},
        {43697,43697},{43701,43702},{43705,43709},{43712,43712},{43714,43714},{43739,43741},{43744,43754},{43762,43764},
        {43777,43782},{43785,43790},{43793,43798},{43808,43814},{43816,43822},{43824,43866},{43868,43881},{43888,44002},
        {44032,55203},{55216,55238},{55243,55291},{63744,64109},{64112,64217},{64256,64262},{64275,64279},{64285,64285},
        {64287,64296},{64298,64310},{64312,64316},{64318,64318},{64320,64321},{64323,64324},{64326,64433},{64467,64829},
        {64848,64911},{64914,64967},{65008,65019},{65136,65140},{65142,65276},{65313,65338},{65345,65370},{65382,65470},
        {65474,65479},{65482,65487},{65490,65495},{65498,65500},{65536,65547},{65549,65574},{65576,65594},{65596,65597},
        {65599,65613},{65616,65629},{65664,65786},{66176,66204},{66208,66256},{66304,66335},{66349,66368},{66370,66377},
        {66384,66421},{66432,66461},{66464,66499},{66504,66511},{66560,66717},{66736,66771},{66776,66811},{66816,66855},
        {66864,66915},{66928,66938},{66940,66954},{66956,66962},{66964,66965},{66967,66977},{66979,66993},{66995,67001},
        {67003,67004},{67072,67382},{67392,67413},{67424,67431},{67456,67461},{67463,67504},{67506,67514},{67584,67589},
        {67592,67592},{67594,67637},{67639,67640},{67644,67644},{67647,67669},{67680,67702},{67712,67742},{67808,67826},
        {67828,67829},{67840,67861},{67872,67897},{67968,68023},{68030,68031},{68096,68096},{68112,68115},{68117,68119},
        {68121,68149},{68192,68220},{68224,68252},{68288,68295},{68297,68324},{68352,68405},{68416,68437},{68448,68466},
        {68480,68497},{68608,68680},{68736,68786},{68800,68850},{68864,68899},{69248,69289},{69296,69297},{69376,69404},
        {69415,69415},{69424,69445},{69488,69505},{69552,69572},{69600,69622},{69635,69687},{69745,69746},{69749,69749},
        {69763,69807},{69840,69864},{69891,69926},{69956,69956},{69959,69959},{69968,70002},{70006,70006},{70019,70066},
        {70081,70084},{70106,70106},{70108,70108},{70144,70161},{70163,70187},{70207,70208},{70272,70278},{70280,70280},
        {70282,70285},{70287,70301},{70303,70312},{70320,70366},{70405,70412},{70415,70416},{70419,70440},{70442,70448},
        {70450,70451},{70453,70457},{70461,70461},{70480,70480},{70493,70497},{70656,70708},{70727,70730},{70751,70753},
        {70784,70831},{70852,70853},{70855,70855},{71040,71086},{71128,71131},{71168,71215},{71236,71236},{71296,71338},
        {71352,71352},{71424,71450},{71488,71494},{71680,71723},{71840,71903},{71935,71942},{71945,71945},{71948,71955},
        {71957,71958},{71960,71983},{71999,71999},{72001,72001},{72096,72103},{72106,72144},{72161,72161},{72163,72163},
        {72192,72192},{72203,72242},{72250,72250},{72272,72272},{72284,72329},{72349,72349},{72368,72440},{72704,72712},
        {72714,72750},{72768,72768},{72818,72847},{72960,72966},{72968,72969},{72971,73008},{73030,73030},{73056,73061},
        {73063,73064},{73066,73097},{73112,73112},{73440,73458},{73474,73474},{73476,73488},{73490,73523},{73648,73648},
        {73728,74649},{74880,75075},{77712,77808},{77824,78895},{78913,78918},{82944,83526},{92160,92728},{92736,92766},
        {92784,92862},{92880,92909},{92928,92975},{92992,92995},{93027,93047},{93053,93071},{93760,93823},{93952,94026},
        {94032,94032},{94099,94111},{94176,94177},{94179,94179},{94208,100343},{100352,101589},{101632,101640},{110576,110579},
        {110581,110587},{110589,110590},{110592,110882},{110898,110898},{110928,110930},{110933,110933},{110948,110951},{110960,111355},
        {113664,113770},{113776,113788},{113792,113800},{113808,113817},{119808,119892},{119894,119964},{119966,119967},{119970,119970},
        {119973,119974},{119977,119980},{119982,119993},{119995,119995},{119997,120003},{120005,120069},{120071,120074},{120077,120084},
        {120086,120092},{120094,120121},{120123,120126},{120128,120132},{120134,120134},{120138,120144},{120146,120485},{120488,120512},
        {120514,120538},{120540,120570},{120572,120596},{120598,120628},{120630,120654},{120656,120686},{120688,120712},{120714,120744},
        {120746,120770},{120772,120779},{122624,122654},{122661,122666},{122928,122989},{123136,123180},{123191,123197},{123214,123214},
        {123536,123565},{123584,123627},{124112,124139},{124896,124902},{124904,124907},{124909,124910},{124912,124926},{124928,125124},
        {125184,125251},{125259,125259},{126464,126467},{126469,126495},{126497,126498},{126500,126500},{126503,126503},{126505,126514},
        {126516,126519},{126521,126521},{126523,126523},{126530,126530},{126535,126535},{126537,126537},{126539,126539},{126541,126543},
        {126545,126546},{126548,126548},{126551,126551},{126553,126553},{126555,126555},{126557,126557},{126559,126559},{126561,126562},
        {126564,126564},{126567,126570},{126572,126578},{126580,126583},{126585,126588},{126590,126590},{126592,126601},{126603,126619},
        {126625,126627},{126629,126633},{126635,126651},{131072,173791},{173824,177977},{177984,178205},{178208,183969},{183984,191456},
        {194560,195101},{196608,201546},{201552,205743},
        };
        for (const auto &r : L)
            for (int cp = r[0]; cp <= r[1]; ++cp)
                cls[(size_t)cp] = C_LETTER;
        for (const auto &r : unicode_tbl::N)
            for (int cp = r[0]; cp <= r[1]; ++cp)
                cls[(size_t)cp] = C_NUMBER;

        for (int cp = 0x09; cp <= 0x0D; ++cp)
            cls[(size_t)cp] = C_SPACE;
        cls[0x20] = C_SPACE;
        cls[0x85] = C_SPACE;
        cls[0xA0] = C_SPACE;
        cls[0x1680] = C_SPACE;
        for (int cp = 0x2000; cp <= 0x200A; ++cp)
            cls[(size_t)cp] = C_SPACE;
        cls[0x2028] = C_SPACE;
        cls[0x2029] = C_SPACE;
        cls[0x202F] = C_SPACE;
        cls[0x205F] = C_SPACE;
        cls[0x3000] = C_SPACE;
    }
};

inline const ClassTable &class_table()
{
    static const ClassTable t;
    return t;
}

// 字母 + 组合标记 (\p{L} ∪ \p{M}) 折叠为同一类, 供 Qwen 系正则使用
inline const ClassTable &class_table_lm()
{
    // 注意: ClassTable 是 1.1 MB 的大对象 (0x110000 项)。这里不能按值复制
    // class_table() 到栈上的局部对象 —— Windows 默认线程栈 1 MB, 会立刻
    // STATUS_STACK_OVERFLOW。副本直接构造在堆上, 返回引用。
    static const std::unique_ptr<ClassTable> t = [] {
        auto c = std::make_unique<ClassTable>(class_table());
        for (const auto &r : unicode_tbl::LM)
            for (int cp = r[0]; cp <= r[1]; ++cp)
                if (c->cls[(size_t)cp] == C_OTHER)
                    c->cls[(size_t)cp] = C_LETTER;
        return c;
    }();
    return *t;
}

// ---------------------------------------------------------------------------
// ASCII 分类表 (0x00..0x7F -> 类别, 0x80..0xFF -> C_NONASCII 慢速通道)
// ---------------------------------------------------------------------------
inline const std::array<uint8_t, 256> &ascii_class_table() noexcept
{
    static const std::array<uint8_t, 256> t = []() consteval {
        std::array<uint8_t, 256> a{};
        a.fill(C_NONASCII);
        for (int c = 0; c < 0x80; ++c)
            a[(size_t)c] = C_OTHER;
        for (int c = 'a'; c <= 'z'; ++c)
            a[(size_t)c] = C_LETTER;
        for (int c = 'A'; c <= 'Z'; ++c)
            a[(size_t)c] = C_LETTER;
        for (int c = '0'; c <= '9'; ++c)
            a[(size_t)c] = C_NUMBER;
        for (int c = 0x09; c <= 0x0D; ++c)
            a[(size_t)c] = C_SPACE;
        a[0x20] = C_SPACE;
        return a;
    }();
    return t;
}

// ---------------------------------------------------------------------------
// UTF-8 decode one scalar; returns pointer after char. Invalid bytes are
// treated as a single OTHER byte (raw byte value).
// ---------------------------------------------------------------------------
inline const char *decode_step(const char *p, const char *end, const uint8_t *tbl,
                               uint8_t &cls, char32_t &cp) noexcept
{
    const unsigned char c = (unsigned char)*p;
    if (c < 0x80) [[likely]]
    {
        cp = c;
        cls = tbl[c];
        return p + 1;
    }
    int len;
    if ((c & 0xE0) == 0xC0)
        len = 2;
    else if ((c & 0xF0) == 0xE0)
        len = 3;
    else if ((c & 0xF8) == 0xF0)
        len = 4;
    else
    {
        cp = c;
        cls = C_OTHER;
        return p + 1;
    }
    if (p + len > end)
    {
        cp = c;
        cls = C_OTHER;
        return p + 1;
    }
    for (int k = 1; k < len; ++k)
        if (((unsigned char)p[k] & 0xC0) != 0x80)
        {
            cp = c;
            cls = C_OTHER;
            return p + 1;
        }
    char32_t v;
    if (len == 2)
        v = ((char32_t)(c & 0x1F) << 6) | ((unsigned char)p[1] & 0x3F);
    else if (len == 3)
        v = ((char32_t)(c & 0x0F) << 12) | ((char32_t)((unsigned char)p[1] & 0x3F) << 6) |
            ((unsigned char)p[2] & 0x3F);
    else
        v = ((char32_t)(c & 0x07) << 18) | ((char32_t)((unsigned char)p[1] & 0x3F) << 12) |
            ((char32_t)((unsigned char)p[2] & 0x3F) << 6) | ((unsigned char)p[3] & 0x3F);
    if (v > 0x10FFFF)
    {
        cp = c;
        cls = C_OTHER;
        return p + 1;
    }
    cp = v;
    cls = tbl[(size_t)v];
    return p + len;
}

inline const char *consume_class(const char *q, const char *end, const uint8_t *tbl,
                                 uint8_t want) noexcept
{
    while (q < end)
    {
        uint8_t cl;
        char32_t cp;
        const char *nq = decode_step(q, end, tbl, cl, cp);
        if (cl != want)
            break;
        q = nq;
    }
    return q;
}

inline uint8_t char_class(const char *p, const char *end, const uint8_t *utbl) noexcept
{
    const unsigned char c = (unsigned char)*p;
    if (c < 0x80) [[likely]]
        return ascii_class_table()[c];
    uint8_t cl;
    char32_t cp;
    decode_step(p, end, utbl, cl, cp);
    return cl;
}

// ---------------------------------------------------------------------------
// SIMD ASCII 类别掩码 (位 i=1 表示第 i 字节属于 CL)
// ---------------------------------------------------------------------------
#if defined(__AVX2__) || defined(_M_AVX2)
template <uint8_t CL>
inline uint32_t class_mask32(const char *p) noexcept
{
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    const __m256i lo = _mm256_or_si256(v, _mm256_set1_epi8(0x20));
    const __m256i ta = _mm256_sub_epi8(lo, _mm256_set1_epi8('a'));
    const __m256i mletter = _mm256_cmpeq_epi8(_mm256_min_epu8(ta, _mm256_set1_epi8(25)), ta);
    if constexpr (CL == C_LETTER)
        return (uint32_t)_mm256_movemask_epi8(mletter);
    const __m256i td = _mm256_sub_epi8(v, _mm256_set1_epi8('0'));
    const __m256i mdigit = _mm256_cmpeq_epi8(_mm256_min_epu8(td, _mm256_set1_epi8(9)), td);
    if constexpr (CL == C_NUMBER)
        return (uint32_t)_mm256_movemask_epi8(mdigit);
    const __m256i ts = _mm256_sub_epi8(v, _mm256_set1_epi8(0x09));
    const __m256i msp = _mm256_or_si256(
        _mm256_cmpeq_epi8(_mm256_min_epu8(ts, _mm256_set1_epi8(4)), ts),
        _mm256_cmpeq_epi8(v, _mm256_set1_epi8(0x20)));
    if constexpr (CL == C_SPACE)
        return (uint32_t)_mm256_movemask_epi8(msp);
    const uint32_t hi = (uint32_t)_mm256_movemask_epi8(v);
    const uint32_t known = (uint32_t)_mm256_movemask_epi8(mletter) |
                           (uint32_t)_mm256_movemask_epi8(mdigit) |
                           (uint32_t)_mm256_movemask_epi8(msp);
    return ~known & ~hi;
}
#elif defined(__SSE2__) || defined(_M_X64)
template <uint8_t CL>
inline uint32_t class_mask16(const char *p) noexcept
{
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    const __m128i lo = _mm_or_si128(v, _mm_set1_epi8(0x20));
    const __m128i ta = _mm_sub_epi8(lo, _mm_set1_epi8('a'));
    const __m128i mletter = _mm_cmpeq_epi8(_mm_min_epu8(ta, _mm_set1_epi8(25)), ta);
    if constexpr (CL == C_LETTER)
        return (uint32_t)_mm_movemask_epi8(mletter);
    const __m128i td = _mm_sub_epi8(v, _mm_set1_epi8('0'));
    const __m128i mdigit = _mm_cmpeq_epi8(_mm_min_epu8(td, _mm_set1_epi8(9)), td);
    if constexpr (CL == C_NUMBER)
        return (uint32_t)_mm_movemask_epi8(mdigit);
    const __m128i ts = _mm_sub_epi8(v, _mm_set1_epi8(0x09));
    const __m128i msp = _mm_or_si128(
        _mm_cmpeq_epi8(_mm_min_epu8(ts, _mm_set1_epi8(4)), ts),
        _mm_cmpeq_epi8(v, _mm_set1_epi8(0x20)));
    if constexpr (CL == C_SPACE)
        return (uint32_t)_mm_movemask_epi8(msp);
    const uint32_t hi = (uint32_t)_mm_movemask_epi8(v);
    const uint32_t known = (uint32_t)_mm_movemask_epi8(mletter) |
                           (uint32_t)_mm_movemask_epi8(mdigit) |
                           (uint32_t)_mm_movemask_epi8(msp);
    return ~known & ~hi & 0xFFFFu;
}
#endif

// 扫描 [p, end) 中连续的 ASCII CL 类字节; 遇非 ASCII 或类别不同即停止
template <uint8_t CL>
inline const char *ascii_scan(const char *p, const char *end) noexcept
{
#if (defined(__AVX2__) || defined(_M_AVX2)) && !defined(TT_NO_SIMD)
    while (p + 32 <= end)
    {
        const uint32_t m = class_mask32<CL>(p);
        if (m != 0xFFFFFFFFu)
            return p + std::countr_zero(~m);
        p += 32;
    }
#elif (defined(__SSE2__) || defined(_M_X64)) && !defined(TT_NO_SIMD)
    while (p + 16 <= end)
    {
        const uint32_t m = class_mask16<CL>(p);
        if (m != 0xFFFFu)
            return p + std::countr_zero(~m & 0xFFFFu);
        p += 16;
    }
#endif
    const uint8_t *atbl = ascii_class_table().data();
    while (p < end && atbl[(unsigned char)*p] == CL)
        ++p;
    return p;
}

template <uint8_t CL>
inline const char *consume_run_t(const char *p, const char *end, const uint8_t *utbl) noexcept
{
    for (;;)
    {
        p = ascii_scan<CL>(p, end);
        if (p >= end || (unsigned char)*p < 0x80)
            return p;
        uint8_t k;
        char32_t cp;
        const char *np = decode_step(p, end, utbl, k, cp);
        if (k != CL)
            return p;
        p = np;
    }
}

inline const char *consume_run(const char *p, const char *end, const uint8_t *utbl,
                               uint8_t cl) noexcept
{
    // 字母在前 (最常见), 避免 4 路间接跳转的分支预测失败
    if (cl == C_LETTER) [[likely]]
        return consume_run_t<C_LETTER>(p, end, utbl);
    if (cl == C_OTHER)
        return consume_run_t<C_OTHER>(p, end, utbl);
    if (cl == C_NUMBER)
        return consume_run_t<C_NUMBER>(p, end, utbl);
    return consume_run_t<C_SPACE>(p, end, utbl);
}

// ---------------------------------------------------------------------------
// ByteLevel (GPT-2) pretokenizer:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// emits raw byte ranges, zero allocations.
// ---------------------------------------------------------------------------
template <class Emit>
inline void pretokenize_bytelevel(const char *begin, const char *end, Emit &&emit)
{
    const uint8_t *utbl = class_table().cls.data();
    const uint8_t *atbl = ascii_class_table().data();
    const char *p = begin;
    while (p < end)
    {
        const unsigned char c = (unsigned char)*p;

        // 1) contractions (case-sensitive, lowercase only)
        if (c == '\'')
        {
            uint32_t mlen = 0;
            if (p + 1 < end)
            {
                const unsigned char n1 = (unsigned char)p[1];
                if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd')
                    mlen = 2;
                else if (p + 2 < end)
                {
                    const unsigned char n2 = (unsigned char)p[2];
                    if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') ||
                        (n1 == 'l' && n2 == 'l'))
                        mlen = 3;
                }
            }
            if (mlen)
            {
                emit(p, mlen);
                p += mlen;
                continue;
            }
        }

        // 2) optional single ASCII space + letter/number/other run
        if (c == ' ')
        {
            if (p + 1 < end)
            {
                const uint8_t cl2 = char_class(p + 1, end, utbl);
                if (cl2 != C_SPACE)
                {
                    const char *r = consume_run(p + 1, end, utbl, cl2);
                    emit(p, (uint32_t)(r - p));
                    p = r;
                    continue;
                }
            }
        }
        else
        {
            const uint8_t cl = (c < 0x80) ? atbl[c] : char_class(p, end, utbl);
            if (cl != C_SPACE)
            {
                const char *r = consume_run(p, end, utbl, cl);
                emit(p, (uint32_t)(r - p));
                p = r;
                continue;
            }
        }

        // 3) whitespace run: \s+(?!\S)|\s+
        const char *q;
        if (c < 0x80)
            q = p + 1;
        else
        {
            uint8_t k;
            char32_t cp;
            q = decode_step(p, end, utbl, k, cp);
        }
        const char *last = p;
        int cnt = 1;
        while (q < end)
        {
            uint8_t k;
            const char *nq;
            if ((unsigned char)*q < 0x80)
            {
                k = atbl[(unsigned char)*q];
                nq = q + 1;
            }
            else
            {
                char32_t cp;
                nq = decode_step(q, end, utbl, k, cp);
            }
            if (k != C_SPACE)
                break;
            last = q;
            q = nq;
            ++cnt;
        }
        if (q == end || cnt == 1)
        {
            emit(p, (uint32_t)(q - p));
            p = q;
        }
        else
        {
            emit(p, (uint32_t)(last - p));
            p = last;
        }
    }
}

// ---------------------------------------------------------------------------
// Qwen 系预分词 (Qwen2/3 tokenizer.json):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// 与 GPT-2 的差异: 收缩词大小写不敏感; \p{M} 并入字母; 数字单个切分;
// 可选前导字符可为除 \r \n 字母 数字 之外的任意字符; 换行单独成段。
// ---------------------------------------------------------------------------
inline uint8_t ascii_lower(unsigned char c) noexcept
{
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c | 0x20) : (uint8_t)c;
}

inline const char *consume_crlf(const char *p, const char *end) noexcept
{
    while (p < end && (*p == '\r' || *p == '\n'))
        ++p;
    return p;
}

template <class Emit>
inline void pretokenize_qwen(const char *begin, const char *end, Emit &&emit)
{
    const uint8_t *utbl = class_table_lm().cls.data();
    const uint8_t *atbl = ascii_class_table().data();
    const char *p = begin;
    while (p < end)
    {
        const unsigned char c0 = (unsigned char)*p;

        // A) (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'')
        {
            uint32_t mlen = 0;
            if (p + 1 < end)
            {
                const uint8_t n1 = ascii_lower((unsigned char)p[1]);
                if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd')
                    mlen = 2;
                else if (p + 2 < end)
                {
                    const uint8_t n2 = ascii_lower((unsigned char)p[2]);
                    if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') ||
                        (n1 == 'l' && n2 == 'l'))
                        mlen = 3;
                }
            }
            if (mlen)
            {
                emit(p, mlen);
                p += mlen;
                continue;
            }
        }

        // 当前字符的类别与结束位置
        const char *pn = p + 1;
        uint8_t qc;
        if (c0 < 0x80)
            qc = atbl[c0];
        else
        {
            char32_t cp;
            pn = decode_step(p, end, utbl, qc, cp);
        }

        // B) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (qc == C_LETTER)
        {
            const char *r = consume_run(p, end, utbl, C_LETTER);
            emit(p, (uint32_t)(r - p));
            p = r;
            continue;
        }
        if (qc != C_NUMBER && c0 != '\r' && c0 != '\n' && pn < end)
        {
            uint8_t q2;
            if ((unsigned char)*pn < 0x80)
                q2 = atbl[(unsigned char)*pn];
            else
            {
                char32_t cp2;
                decode_step(pn, end, utbl, q2, cp2);
            }
            if (q2 == C_LETTER)
            {
                const char *r = consume_run(pn, end, utbl, C_LETTER);
                emit(p, (uint32_t)(r - p));
                p = r;
                continue;
            }
        }

        // C) \p{N} : 单个数字
        if (qc == C_NUMBER)
        {
            emit(p, (uint32_t)(pn - p));
            p = pn;
            continue;
        }

        // D) ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        if (c0 == ' ' && pn < end)
        {
            uint8_t q2;
            if ((unsigned char)*pn < 0x80)
                q2 = atbl[(unsigned char)*pn];
            else
            {
                char32_t cp2;
                decode_step(pn, end, utbl, q2, cp2);
            }
            if (q2 == C_OTHER)
            {
                const char *r = consume_crlf(consume_run(pn, end, utbl, C_OTHER), end);
                emit(p, (uint32_t)(r - p));
                p = r;
                continue;
            }
        }
        if (qc == C_OTHER)
        {
            const char *r = consume_crlf(consume_run(p, end, utbl, C_OTHER), end);
            emit(p, (uint32_t)(r - p));
            p = r;
            continue;
        }

        // E/F/G) 空白段: \s*[\r\n]+ | \s+(?!\S) | \s+
        // 注意: 必须以字符为单位回退 (多字节空白如 U+00A0 不能按字节切)
        const char *q = p;
        const char *last_start = p;
        const char *last_nl = nullptr;
        while (q < end)
        {
            uint8_t k;
            const char *nq;
            if ((unsigned char)*q < 0x80)
            {
                k = atbl[(unsigned char)*q];
                nq = q + 1;
            }
            else
            {
                char32_t cp;
                nq = decode_step(q, end, utbl, k, cp);
            }
            if (k != C_SPACE)
                break;
            if (*q == '\r' || *q == '\n')
                last_nl = q;
            last_start = q;
            q = nq;
        }
        if (last_nl != nullptr)
        {
            const char *r = consume_crlf(last_nl, q);
            emit(p, (uint32_t)(r - p));
            p = r;
            continue;
        }
        if (q == end || last_start == p)
        {
            emit(p, (uint32_t)(q - p));
            p = q;
        }
        else
        {
            emit(p, (uint32_t)(last_start - p));
            p = last_start;
        }
    }
}

// ---------------------------------------------------------------------------
// 短键内联 + 哈希: len<=8 时一次 8 字节载入, 键直接内联进缓存槽 (免 memcmp)
// ---------------------------------------------------------------------------
inline uint64_t load_le64(const char *p) noexcept
{
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline constexpr uint64_t key_mask(unsigned n) noexcept
{
    return n >= 8 ? ~0ULL : ((1ULL << (n * 8u)) - 1u);
}

constexpr uint64_t kMixMul = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kMixMul2 = 0xC2B2AE3D27D4EB4FULL;

inline uint64_t short_hash(uint64_t key8, uint32_t len) noexcept
{
    const uint64_t h = (key8 ^ ((uint64_t)len * kMixMul2)) * kMixMul;
    return h ^ (h >> 32);
}

// 返回哈希; len<=8 时同时输出内联键 key8
inline uint64_t hash_key(const char *p, uint32_t len, const char *limit,
                         uint64_t &key8) noexcept
{
    if (len <= 8) [[likely]]
    {
        uint64_t v;
        if (p + 8 <= limit) [[likely]]
            v = load_le64(p);
        else
        {
            v = 0;
            std::memcpy(&v, p, len);
        }
        v &= key_mask(len);
        key8 = v;
        return short_hash(v, len);
    }
    key8 = 0;
    uint64_t h = ((uint64_t)len * kMixMul) ^ 0x2545F4914F6CDD1DULL;
    uint32_t i = 0;
    for (; i + 8 <= len; i += 8)
    {
        h = (h ^ load_le64(p + i)) * kMixMul2;
        h = std::rotl(h, 31);
    }
    if (i < len)
    {
        h = (h ^ load_le64(p + len - 8)) * kMixMul2;
        h = std::rotl(h, 31);
    }
    return h ^ (h >> 32);
}

// ---------------------------------------------------------------------------
// 线程局部词缓存: pretoken bytes -> token ids
//   Slot 16 字节; len<=8 内联键比较, len>8 比对 arena 中的键字节
// ---------------------------------------------------------------------------
class WordCache
{
public:
    struct Slot
    {
        uint64_t key = 0; // len<=8: 内联键字节; len>8: 64 位哈希
        uint32_t off = 0; // nids==1: 内联的单个 token id; 否则 arena 中 ids 偏移
        uint16_t len = 0; // 0 = 空槽
        uint16_t nids = 0;
    };
    static_assert(sizeof(Slot) == 16);

#ifndef TT_CACHE_BITS
#define TT_CACHE_BITS 16
#endif
    static constexpr uint32_t kInitCap = 1u << 13;
    static constexpr uint32_t kMaxCap = 1u << TT_CACHE_BITS;
    static constexpr size_t kArenaMax = 8u << 20;

    static constexpr uint32_t pad4(uint32_t n) noexcept { return (n + 3u) & ~3u; }

    WordCache() { reset(); }

    void reset()
    {
        table_.assign(kInitCap, Slot{});
        mask_ = kInitCap - 1u;
        used_ = 0;
        arena_.clear();
    }

    // 返回 nids (0 = 未命中); nids==1 时结果在 one 中, 否则在 many 指向的 arena 中
    [[nodiscard]] inline uint32_t get(uint64_t h, uint64_t key8, const char *p, uint32_t len,
                                      int32_t &one, const int32_t *&many) noexcept
    {
        const uint64_t kv = (len <= 8) ? key8 : h;
        const Slot *tbl = table_.data();
        const uint32_t mask = mask_;
        uint32_t i = (uint32_t)h & mask;
        for (;;)
        {
            const Slot &s = tbl[i];
            if (s.len == 0)
                return 0;
            if (s.len == (uint16_t)len && s.key == kv)
            {
                if (len <= 8u ||
                    std::memcmp(arena_.data() + s.off - pad4(len), p, len) == 0)
                {
                    if (s.nids == 1u)
                        one = (len <= 8u)
                                  ? (int32_t)s.off
                                  : reinterpret_cast<const int32_t *>(arena_.data() + s.off)[0];
                    else
                        many = reinterpret_cast<const int32_t *>(arena_.data() + s.off);
                    return s.nids;
                }
            }
            i = (i + 1u) & mask;
        }
    }

    inline void put(uint64_t h, uint64_t key8, const char *p, uint32_t len,
                    const int32_t *ids, uint32_t n)
    {
        const bool inline_one = (n == 1u && len <= 8u);
        if ((used_ + 1u) * 10u >= (mask_ + 1u) * 7u) [[unlikely]]
        {
            if (mask_ + 1u < kMaxCap)
                grow();
            else
                return; // 表已到上限: 保留已缓存的热词, 不再插入 (避免整体清空抖动)
        }
        const size_t need = inline_one ? 0u : ((size_t)n * 4u + (len > 8u ? pad4(len) : 0u));
        if (arena_.size() + need > kArenaMax) [[unlikely]]
            return; // arena 上限: 同上
        const uint64_t kv = (len <= 8) ? key8 : h;
        uint32_t i = (uint32_t)h & mask_;
        for (;;)
        {
            Slot &s = table_[i];
            if (s.len == 0)
            {
                if (inline_one)
                    s.off = (uint32_t)ids[0];
                else
                {
                    const uint32_t pad = (len > 8u) ? pad4(len) : 0u;
                    const size_t base = arena_.size();
                    arena_.resize(base + pad + (size_t)n * 4u);
                    s.off = (uint32_t)(base + pad);
                    if (len > 8u)
                        std::memcpy(arena_.data() + base, p, len);
                    std::memcpy(arena_.data() + s.off, ids, (size_t)n * 4u);
                }
                s.key = kv;
                s.len = (uint16_t)len;
                s.nids = (uint16_t)n;
                ++used_;
                return;
            }
            if (s.len == (uint16_t)len && s.key == kv &&
                (len <= 8 || std::memcmp(arena_.data() + s.off - pad4(len), p, len) == 0))
                return;
            i = (i + 1u) & mask_;
        }
    }

    uint32_t size() const noexcept { return used_; }

    // 预取 key 对应的探测槽, 用于软件流水线隐藏探测延迟
    inline void prefetch(uint64_t h) const noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&table_[((uint32_t)h) & mask_], 0, 3);
#elif defined(_MSC_VER)
        _mm_prefetch((const char *)&table_[((uint32_t)h) & mask_], _MM_HINT_T0);
#else
        (void)h;
#endif
    }

private:
    void grow()
    {
        const uint32_t ncap = (mask_ + 1u) * 2u;
        std::vector<Slot> nt(ncap);
        const uint32_t nm = ncap - 1u;
        for (const Slot &s : table_)
        {
            if (s.len == 0)
                continue;
            const uint64_t hh = (s.len <= 8) ? short_hash(s.key, s.len) : s.key;
            uint32_t i = (uint32_t)hh & nm;
            while (nt[i].len != 0)
                i = (i + 1u) & nm;
            nt[i] = s;
        }
        table_.swap(nt);
        mask_ = nm;
    }

    std::vector<Slot> table_;
    std::vector<char> arena_;
    uint32_t mask_ = 0;
    uint32_t used_ = 0;
};

inline void cpu_relax() noexcept
{
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// ---------------------------------------------------------------------------
// 原子等待兼容层
//   C++20 起 std::atomic::wait/notify 可用 (libstdc++ 11+, MSVC 19.28+);
//   更老的标准库没有该设施时退化为自旋 (仍然无锁, 只是空转等待)。
// ---------------------------------------------------------------------------
#if defined(__cpp_lib_atomic_wait) && __cpp_lib_atomic_wait >= 201907L
inline void atomic_wait(std::atomic<uint32_t> &a, uint32_t old) noexcept
{
    a.wait(old, std::memory_order_acquire);
}
inline void atomic_wait(std::atomic<uint64_t> &a, uint64_t old) noexcept
{
    a.wait(old, std::memory_order_acquire);
}
inline void atomic_notify_all(std::atomic<uint32_t> &a) noexcept { a.notify_all(); }
inline void atomic_notify_all(std::atomic<uint64_t> &a) noexcept { a.notify_all(); }
#else
inline void atomic_wait(std::atomic<uint32_t> &a, uint32_t old) noexcept
{
    while (a.load(std::memory_order_acquire) == old)
        cpu_relax();
}
inline void atomic_wait(std::atomic<uint64_t> &a, uint64_t old) noexcept
{
    while (a.load(std::memory_order_acquire) == old)
        cpu_relax();
}
inline void atomic_notify_all(std::atomic<uint32_t> &) noexcept {}
inline void atomic_notify_all(std::atomic<uint64_t> &) noexcept {}
#endif

// 工作线程标记: 工作线程内不允许再发起并行任务 (会重入 run_m_ 死锁)
inline thread_local bool t_is_pool_worker = false;

// ---------------------------------------------------------------------------
// 持久 std::jthread 线程池 — 全无锁 (无 std::mutex / condition_variable)
//   * 任务发布: 原子指针 + epoch (release/acquire)
//   * 参与权争夺: enlisted_.fetch_add (无锁 CAS 语义)
//   * 完成等待: finished_ + std::atomic::wait/notify (futex 语义)
//   * 空闲等待: 短自旋后退避到 atomic::wait
//   * 并发调用串行化: atomic_flag 自旋 (不阻塞 OS 线程)
//   * 工作线程内嵌套调用自动降级为串行 (防重入)
// ---------------------------------------------------------------------------
class ThreadPool
{
public:
    struct Job
    {
        std::atomic<uint32_t> next{0};
        uint32_t n = 0;
        uint32_t chunk = 1;
        void (*call)(void *, uint32_t) = nullptr;
        void *ctx = nullptr;
    };

    explicit ThreadPool(size_t workers)
    {
        workers_.reserve(workers);
        for (size_t i = 0; i < workers; ++i)
            workers_.emplace_back([this](std::stop_token) { worker_loop(); });
        // 等所有工作线程就绪 (各自已采样初始 epoch), 避免漏掉第一个任务
        while (started_.load(std::memory_order_acquire) < workers)
            cpu_relax();
    }

    ~ThreadPool()
    {
        stop_.store(true, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        atomic_notify_all(epoch_);
    }

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    size_t concurrency() const noexcept { return workers_.size() + 1; }

    static void drain(Job &job) noexcept
    {
        // 标记"当前线程正在执行池任务": 期间再调用 parallel_for 会退化为串行
        const bool prev = t_is_pool_worker;
        t_is_pool_worker = true;
        for (;;)
        {
            const uint32_t base = job.next.fetch_add(job.chunk, std::memory_order_relaxed);
            if (base >= job.n)
                break;
            const uint32_t end = std::min(base + job.chunk, job.n);
            for (uint32_t i = base; i < end; ++i)
                job.call(job.ctx, i);
        }
        t_is_pool_worker = prev;
    }

    void run(Job &job, size_t threads)
    {
        // 并发调用串行化 (原子标志自旋, 不进入内核)
        while (run_flag_.test_and_set(std::memory_order_acquire))
        {
            while (run_flag_.test(std::memory_order_relaxed))
                cpu_relax();
        }
        struct Guard
        {
            std::atomic_flag &f;
            ~Guard() { f.clear(std::memory_order_release); }
        } guard{run_flag_};

        const size_t P = std::min<size_t>(threads, concurrency());
        if (P <= 1 || job.n <= 1)
        {
            job.chunk = 1;
            drain(job);
            return;
        }
        job.chunk = (uint32_t)std::clamp<size_t>(job.n / (P * 8u), 1u, 64u);
        cur_.store(&job, std::memory_order_relaxed);
        want_ = (uint32_t)(P - 1u);
        enlisted_.store(0, std::memory_order_relaxed);
        finished_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        atomic_notify_all(epoch_);
        drain(job);
        uint32_t f;
        while ((f = finished_.load(std::memory_order_acquire)) < want_)
            atomic_wait(finished_, f);
        cur_.store(nullptr, std::memory_order_release);
    }

private:
    void worker_loop() noexcept
    {
        t_is_pool_worker = true;
        uint64_t seen = epoch_.load(std::memory_order_acquire);
        started_.fetch_add(1, std::memory_order_release);
        for (;;)
        {
            uint64_t e = epoch_.load(std::memory_order_acquire);
            if (e == seen)
            {
                for (int i = 0; i < 2048; ++i)
                {
                    if (stop_.load(std::memory_order_relaxed))
                        return;
                    cpu_relax();
                    e = epoch_.load(std::memory_order_acquire);
                    if (e != seen)
                        break;
                }
                if (e == seen)
                {
                    atomic_wait(epoch_, seen);
                    if (stop_.load(std::memory_order_relaxed))
                        return;
                    e = epoch_.load(std::memory_order_acquire);
                }
            }
            seen = e;
            if (stop_.load(std::memory_order_relaxed))
                return;
            // 无锁抢夺参与名额; 前 want_ 个线程参与本次任务
            if (enlisted_.fetch_add(1, std::memory_order_acq_rel) < want_)
            {
                Job *j = cur_.load(std::memory_order_acquire);
                if (j != nullptr)
                    drain(*j);
                if (finished_.fetch_add(1, std::memory_order_release) + 1 == want_)
                    atomic_notify_all(finished_);
            }
        }
    }

    std::vector<std::jthread> workers_;
    std::atomic_flag run_flag_ = ATOMIC_FLAG_INIT;
    std::atomic<Job *> cur_{nullptr};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<uint32_t> started_{0};
    std::atomic<uint32_t> enlisted_{0};
    std::atomic<uint32_t> finished_{0};
    std::atomic<bool> stop_{false};
    uint32_t want_ = 0;
};

inline ThreadPool &thread_pool()
{
    static ThreadPool pool([] {
        const unsigned hw = std::thread::hardware_concurrency();
        return hw > 1 ? (size_t)(hw - 1u) : (size_t)0;
    }());
    return pool;
}

template <class Fn>
inline void parallel_for(size_t n, size_t nthreads, Fn &fn)
{
    if (n == 0)
        return;
    // 工作线程内不允许嵌套并行 (会重入 run_m_), 直接串行执行保证正确
    if (nthreads <= 1 || n == 1 || t_is_pool_worker)
    {
        for (size_t i = 0; i < n; ++i)
            fn(i);
        return;
    }
    ThreadPool::Job job;
    job.n = (uint32_t)n;
    job.call = +[](void *p, uint32_t i) { (*static_cast<Fn *>(p))(i); };
    job.ctx = (void *)std::addressof(fn);
    thread_pool().run(job, nthreads);
}

} // namespace bpe_detail

namespace bpe_detail {

struct HeapItem
{
    uint32_t rank;
    int32_t start;
    int32_t left;
    int32_t right;
    uint32_t vl;
    uint32_t vr;
    int32_t merged;
};

struct TlsCache
{
    const void *owner = nullptr;
    uint64_t gen = 0;
    WordCache cache;
    std::vector<int32_t> sym, prv, nxt;
    std::vector<uint32_t> ver;
    std::vector<int32_t> result;
    std::vector<HeapItem> heap;
    std::vector<int32_t> chunkbuf; // 批处理块缓冲
    std::vector<int32_t> unk_off;  // SentencePiece: 未知字符的字节偏移
    std::vector<uint32_t> unk_len;
    std::vector<int32_t> sp_sym;   // SentencePiece: 全文符号序列
    std::vector<int32_t> sp_off;   // 每个符号对应的字节偏移
    std::vector<int32_t> sym_start;
    std::vector<int32_t> bucket_head;  // 按 rank 分桶: 桶头 (链式)
    std::vector<uint64_t> bucket_bits; // 一级位图: 非空桶
    std::vector<uint64_t> bucket_bits2; // 二级位图: 非空的一级位图字
    struct BucketItem
    {
        int32_t left;
        int32_t next;
    };
    std::vector<BucketItem> bucket_items;
    std::string normbuf; // 归一化缓冲
#ifdef TT_PROFILE
    uint64_t p_hits = 0, p_misses = 0, p_miss_cycles = 0, p_miss_bytes = 0, p_miss_out = 0;
    uint64_t p_put_cycles = 0;
    uint64_t p_sp_scan = 0, p_sp_bpe = 0, p_sp_emit = 0;
    uint64_t p_par_build = 0, p_par_run = 0, p_par_cat = 0;
#endif
};

inline TlsCache &tls_cache()
{
    thread_local TlsCache c;
    return c;
}

inline uint64_t next_instance_gen()
{
    static std::atomic<uint64_t> g{1};
    return g.fetch_add(1, std::memory_order_relaxed);
}

} // namespace bpe_detail

class BPETokenizer
{
    // 打包的合并项 (8 字节): right(21) | rank(22) | merged(21)
    // 21 位可容纳 2M 词表, 22 位可容纳 4M 合并项; 相比 12 字节结构更省 L2
    using MergeEntry = uint64_t;
    static constexpr uint64_t kMrRightMask = (1ull << 21) - 1u;
    static inline MergeEntry pack_merge(uint32_t right, uint32_t rank, uint32_t merged) noexcept
    {
        return (uint64_t)right | ((uint64_t)rank << 21) | ((uint64_t)merged << 43);
    }
    static inline uint32_t merge_right(MergeEntry e) noexcept { return (uint32_t)(e & kMrRightMask); }
    static inline uint32_t merge_rank(MergeEntry e) noexcept
    {
        return (uint32_t)((e >> 21) & ((1u << 22) - 1u));
    }
    static inline uint32_t merge_merged(MergeEntry e) noexcept { return (uint32_t)(e >> 43); }

    struct DecEntry
    {
        uint32_t off;
        uint32_t len;
    };

    std::unordered_map<std::string, int> vocab;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> merge_ranks; // fallback path only
    int bos_id = -1, eos_id = -1;
    std::vector<std::string> specials;
    bool bytelevel_ = false;
    bool fast_bpe_ = false;
    bool merge_ok_ = false;
    uint64_t instance_gen_ = 0;
    static constexpr size_t kParallelMinBytes = 262144; // 单串并行的最小字节阈值

    // 预分词 / 归一化模式 (由 tokenizer.json 判定)
    enum PreTokMode : uint8_t
    {
        PT_GPT2 = 0,   // ByteLevel 默认 GPT-2 正则
        PT_QWEN = 1,   // Qwen2/3 Split 正则
        PT_NONE = 2,   // 无预分词 (SentencePiece 风格: 整段一个 word)
        PT_LEGACY = 3  // 未知正则: 近似回退
    };
    enum NormMode : uint8_t
    {
        NORM_NONE = 0,
        NORM_NFC = 1,
        NORM_SPACE_META = 2 // " " -> "▁"
    };
    PreTokMode pt_mode_ = PT_LEGACY;
    NormMode norm_mode_ = NORM_NONE;
    bool byte_fallback_ = false;
    bool fuse_unk_ = false;
    int unk_id_ = -1;
    uint32_t max_tok_chars_ = 16;
    std::vector<int32_t> byte_tok_id_;        // <0x00>..<0xFF> 的 id
    std::vector<int32_t> char_sym_;           // BMP 码位 -> 单字符 token id (0 = 无)
    std::unordered_map<uint32_t, int32_t> char_sym_hi_; // >= 0x10000 的补充

    // fast path tables: 左符号索引的合并表 + L1 布隆过滤器
    std::vector<uint32_t> mo_off_;
    std::vector<MergeEntry> mo_ent_;
    std::vector<uint64_t> mb_;
    uint32_t bloom_mask_ = kBloomBitsMin - 1u;
    std::array<int32_t, 256> byte_sym_id_{};

    // special tokens (added_tokens) byte trie
    std::vector<std::array<int32_t, 256>> sp_next_;
    std::vector<int32_t> sp_term_;
    std::array<uint8_t, 256> sp_first_{};
    int sp_single_first_ = -1;
    uint32_t sp_max_len_ = 0;
    bool has_specials_ = false;

    // decode lookup
    std::vector<DecEntry> dec_;
    std::vector<uint8_t> dec_data_;

    // ------------------------------------------------------------------
    // merge lookup (左符号索引, 小度数线性 / 大度数二分)
    // 前面加一级 8 KB 布隆过滤器: 词表 V 可达数十万, 可能的符号对 O(V^2),
    // 但真实合并对只有 |merges| 个 —— 极度稀疏, 单次 L1 访问即可否决绝大多数查询。
    // ------------------------------------------------------------------
    inline bool merge_lookup(uint32_t a, uint32_t b, uint32_t &rank,
                             uint32_t &merged) const noexcept
    {
        const uint32_t bh = merge_bloom_index(a, b) & bloom_mask_;
        if (((mb_[bh >> 6] >> (bh & 63)) & 1ull) == 0ull) [[likely]]
            return false;
        const uint32_t s = mo_off_[a], e = mo_off_[a + 1];
        if (s == e) [[unlikely]]
            return false;
        if (e - s <= 8) [[likely]]
        {
            for (uint32_t i = s; i < e; ++i)
                if (merge_right(mo_ent_[i]) == b)
                {
                    rank = merge_rank(mo_ent_[i]);
                    merged = merge_merged(mo_ent_[i]);
                    return true;
                }
            return false;
        }
        uint32_t lo = s, hi = e;
        while (lo < hi)
        {
            const uint32_t mid = (lo + hi) >> 1;
            if (merge_right(mo_ent_[mid]) < b)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo < e && merge_right(mo_ent_[lo]) == b)
        {
            rank = merge_rank(mo_ent_[lo]);
            merged = merge_merged(mo_ent_[lo]);
            return true;
        }
        return false;
    }

    static constexpr uint32_t kBloomBitsMin = 1u << 16; // 64 Kbit = 8 KB
    static constexpr uint32_t kBloomBitsMax = 1u << 20; // 1 Mbit = 128 KB
    static inline uint32_t merge_bloom_index(uint32_t a, uint32_t b) noexcept
    {
        uint32_t x = a * 0x9E3779B1u + b;
        x ^= x >> 15;
        x *= 0x2545F491u;
        x ^= x >> 13;
        return x;
    }

    // ------------------------------------------------------------------
    // legacy helpers (UTF-8 / byte-level alphabet)
    // ------------------------------------------------------------------
    static int utf8_char_len(unsigned char first_byte) noexcept
    {
        if ((first_byte & 0x80) == 0)
            return 1;
        if ((first_byte & 0xE0) == 0xC0)
            return 2;
        if ((first_byte & 0xF0) == 0xE0)
            return 3;
        if ((first_byte & 0xF8) == 0xF0)
            return 4;
        return 1;
    }

    static int utf8_decode(const std::string &s, size_t &i) noexcept
    {
        if (i >= s.size())
            return -1;
        unsigned char c = (unsigned char)s[i];
        int cp = 0, len = utf8_char_len(c);
        if (len == 1)
            cp = c;
        else if (len == 2)
            cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
        else if (len == 3)
            cp = ((c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) |
                 ((unsigned char)s[i + 2] & 0x3F);
        else if (len == 4)
            cp = ((c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
                 (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
        i += (size_t)len;
        return cp;
    }

    static bool is_letter_char(const std::string &utf8_char)
    {
        if (utf8_char.empty())
            return false;
        size_t pos = 0;
        int cp = utf8_decode(utf8_char, pos);
        if (cp < 0)
            return false;
        return unicode_tbl::is_letter_mark(cp);
    }

    static bool is_digit_char(const std::string &utf8_char)
    {
        if (utf8_char.empty())
            return false;
        size_t pos = 0;
        int cp = utf8_decode(utf8_char, pos);
        if (cp < 0)
            return false;
        return unicode_tbl::is_number(cp);
    }

    static bool is_space_char(const std::string &utf8_char)
    {
        if (utf8_char.empty())
            return false;
        size_t pos = 0;
        int cp = utf8_decode(utf8_char, pos);
        return cp >= 0 && unicode_tbl::is_whitespace(cp) && cp != '\r' && cp != '\n';
    }

    static bool is_newline_char(const std::string &utf8_char)
    {
        if (utf8_char.empty())
            return false;
        unsigned char c = (unsigned char)utf8_char[0];
        return c == '\r' || c == '\n';
    }

    static constexpr int BL_UNMAPPED = 256;

    static const std::array<uint16_t, 324> &byte_table()
    {
        static const std::array<uint16_t, 324> tbl = [] {
            std::array<uint16_t, 324> t;
            t.fill((uint16_t)BL_UNMAPPED);
            for (int b = 33; b <= 126; b++)
                t[(size_t)b] = (uint16_t)b;
            for (int b = 161; b <= 172; b++)
                t[(size_t)b] = (uint16_t)b;
            for (int b = 174; b <= 255; b++)
                t[(size_t)b] = (uint16_t)b;
            int n = 0;
            for (int b = 0; b < 256; b++)
                if (t[(size_t)b] == BL_UNMAPPED)
                    t[(size_t)(256 + n++)] = (uint16_t)b;
            return t;
        }();
        return tbl;
    }

    static int byte_to_cp(uint8_t b) noexcept
    {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174))
            return b;
        int n = 0;
        for (int x = 0; x < b; x++)
            if (!((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255)))
                n++;
        return 256 + n;
    }

    static bool is_byte_level_cp(int cp) noexcept
    {
        return cp > 0 && cp <= 323 && byte_table()[(size_t)cp] != BL_UNMAPPED;
    }

    static uint8_t cp_to_byte(int cp) noexcept { return (uint8_t)byte_table()[(size_t)cp]; }

    static std::string utf8_encode(int cp)
    {
        std::string s;
        if (cp < 0x80)
            s += (char)cp;
        else if (cp < 0x800)
        {
            s += (char)(0xC0 | (cp >> 6));
            s += (char)(0x80 | (cp & 0x3F));
        }
        else if (cp < 0x10000)
        {
            s += (char)(0xE0 | (cp >> 12));
            s += (char)(0x80 | ((cp >> 6) & 0x3F));
            s += (char)(0x80 | (cp & 0x3F));
        }
        else
        {
            s += (char)(0xF0 | (cp >> 18));
            s += (char)(0x80 | ((cp >> 12) & 0x3F));
            s += (char)(0x80 | ((cp >> 6) & 0x3F));
            s += (char)(0x80 | (cp & 0x3F));
        }
        return s;
    }

    static std::string byte_to_char(uint8_t b) { return utf8_encode(byte_to_cp(b)); }

    // ------------------------------------------------------------------
    // legacy string BPE (fallback when fast tables unavailable, e.g. yi64k)
    // ------------------------------------------------------------------
    int get_merge_rank(const std::string &a, const std::string &b) const
    {
        auto it = merge_ranks.find(a + " " + b);
        return it == merge_ranks.end() ? -1 : it->second;
    }

    std::vector<std::string> bpe_encode_word(const std::string &word) const
    {
        std::string bytes_str;
        bytes_str.reserve(word.size() * 2);
        for (size_t i = 0; i < word.size(); i++)
            bytes_str += byte_to_char((uint8_t)word[i]);

        std::vector<std::string> symbols;
        symbols.reserve(word.size());
        for (size_t i = 0; i < bytes_str.size();)
        {
            int len = utf8_char_len((unsigned char)bytes_str[i]);
            symbols.push_back(bytes_str.substr(i, (size_t)len));
            i += (size_t)len;
        }

        while (symbols.size() > 1)
        {
            int best_rank = 1 << 30;
            size_t best_idx = 0;
            for (size_t i = 0; i + 1 < symbols.size(); i++)
            {
                int r = get_merge_rank(symbols[i], symbols[i + 1]);
                if (r >= 0 && r < best_rank)
                {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if (best_rank == (1 << 30))
                break;
            symbols[best_idx] = symbols[best_idx] + symbols[best_idx + 1];
            symbols.erase(symbols.begin() + (std::ptrdiff_t)best_idx + 1);
        }
        return symbols;
    }

    // 近似 HF Qwen2 预分词正则 (non-ByteLevel tokenizer.json)
    std::vector<std::string> pretokenize(const std::string &text) const
    {
        std::vector<std::string> out;
        size_t n = text.size();
        size_t i = 0;
        auto char_start_before = [&](size_t pos) -> size_t {
            size_t p = pos;
            size_t limit = pos > 4 ? pos - 4 : 0;
            while (p > limit && (((unsigned char)text[p - 1] & 0xC0) == 0x80))
                p--;
            return p;
        };
        while (i < n)
        {
            int len = utf8_char_len((unsigned char)text[i]);
            if (i + (size_t)len > n)
                len = (int)(n - i);
            std::string ch = text.substr(i, (size_t)len);

            if (is_newline_char(ch))
            {
                size_t start = i;
                while (start > 0)
                {
                    size_t cs = char_start_before(start);
                    if (is_space_char(text.substr(cs, start - cs)))
                        start = cs;
                    else
                        break;
                }
                size_t j = i;
                while (j < n)
                {
                    int l2 = utf8_char_len((unsigned char)text[j]);
                    if (j + (size_t)l2 > n)
                        break;
                    if (!is_newline_char(text.substr(j, (size_t)l2)))
                        break;
                    j += (size_t)l2;
                }
                out.push_back(text.substr(start, j - start));
                i = j;
            }
            else if (is_space_char(ch))
            {
                size_t j = i;
                while (j < n)
                {
                    int l2 = utf8_char_len((unsigned char)text[j]);
                    if (j + (size_t)l2 > n)
                        break;
                    if (!is_space_char(text.substr(j, (size_t)l2)))
                        break;
                    j += (size_t)l2;
                }
                size_t run = j - i;
                if (run == (size_t)len && j < n)
                {
                    int l2 = utf8_char_len((unsigned char)text[j]);
                    if (j + (size_t)l2 <= n && is_letter_char(text.substr(j, (size_t)l2)))
                    {
                        size_t k = j;
                        while (k < n)
                        {
                            int l3 = utf8_char_len((unsigned char)text[k]);
                            if (k + (size_t)l3 > n)
                                break;
                            if (!is_letter_char(text.substr(k, (size_t)l3)))
                                break;
                            k += (size_t)l3;
                        }
                        out.push_back(text.substr(i, k - i));
                        i = k;
                        continue;
                    }
                }
                out.push_back(text.substr(i, j - i));
                i = j;
            }
            else if (is_digit_char(ch))
            {
                out.push_back(ch);
                i += (size_t)len;
            }
            else if (is_letter_char(ch))
            {
                size_t j = i;
                while (j < n)
                {
                    int l2 = utf8_char_len((unsigned char)text[j]);
                    if (j + (size_t)l2 > n)
                        break;
                    if (!is_letter_char(text.substr(j, (size_t)l2)))
                        break;
                    j += (size_t)l2;
                }
                out.push_back(text.substr(i, j - i));
                i = j;
            }
            else
            {
                size_t start = i;
                if (i > 0)
                {
                    size_t cs = char_start_before(i);
                    if (is_space_char(text.substr(cs, i - cs)))
                    {
                        bool prev_is_space = cs > 0;
                        if (prev_is_space)
                        {
                            size_t cs2 = char_start_before(cs);
                            prev_is_space = is_space_char(text.substr(cs2, cs - cs2));
                        }
                        if (!prev_is_space)
                            start = cs;
                    }
                }
                size_t j = i;
                while (j < n)
                {
                    int l2 = utf8_char_len((unsigned char)text[j]);
                    if (j + (size_t)l2 > n)
                        break;
                    std::string c2 = text.substr(j, (size_t)l2);
                    if (is_space_char(c2) || is_letter_char(c2) || is_digit_char(c2) ||
                        is_newline_char(c2))
                        break;
                    j += (size_t)l2;
                }
                if (j == i)
                {
                    out.push_back(ch);
                    i += (size_t)len;
                    continue;
                }
                bool single = true;
                if (start != i)
                    single = false;
                if (single && j - i == (size_t)len && j < n)
                {
                    int l2 = utf8_char_len((unsigned char)text[j]);
                    if (j + (size_t)l2 <= n && is_letter_char(text.substr(j, (size_t)l2)))
                    {
                        size_t k = j;
                        while (k < n)
                        {
                            int l3 = utf8_char_len((unsigned char)text[k]);
                            if (k + (size_t)l3 > n)
                                break;
                            if (!is_letter_char(text.substr(k, (size_t)l3)))
                                break;
                            k += (size_t)l3;
                        }
                        out.push_back(text.substr(start, k - start));
                        i = k;
                        continue;
                    }
                }
                out.push_back(text.substr(start, j - start));
                i = j;
            }
        }
        return out;
    }

    // ------------------------------------------------------------------
    // fast path
    // ------------------------------------------------------------------
    bpe_detail::TlsCache &acquire_cache() const
    {
        auto &tc = bpe_detail::tls_cache();
        if (tc.owner != (const void *)this || tc.gen != instance_gen_)
        {
            tc.owner = this;
            tc.gen = instance_gen_;
            tc.cache.reset();
        }
        return tc;
    }

    // 小词 (n <= 128): prk 数组线性扫描, 无堆, 无哈希扫描
    void bpe_linear(uint32_t n, int32_t *sym, int32_t *prv, int32_t *nxt, uint32_t *prk,
                    int32_t *prm) const noexcept
    {
        for (uint32_t i = 0; i + 1 < n; ++i)
        {
            uint32_t rk = 0, mg = 0;
            if (merge_lookup((uint32_t)sym[i], (uint32_t)sym[i + 1], rk, mg))
            {
                prk[i] = rk;
                prm[i] = (int32_t)mg;
            }
            else
            {
                prk[i] = UINT32_MAX;
                prm[i] = -1;
            }
        }
        prk[n - 1] = UINT32_MAX;
        for (;;)
        {
            uint32_t best_rank = UINT32_MAX;
            int32_t best = -1;
            for (int32_t i = 0; i >= 0; i = nxt[i])
            {
                // 无分支最小化 (cmov), 避免扫描中的分支预测失败
                const uint32_t r = prk[i];
                const bool better = r < best_rank;
                best_rank = better ? r : best_rank;
                best = better ? i : best;
            }
            if (best < 0)
                return;
            const int32_t r = nxt[best];
            sym[best] = prm[best];
            sym[r] = -1;
            const int32_t nr = nxt[r];
            nxt[best] = nr;
            if (nr >= 0)
                prv[nr] = best;
            const int32_t pv = prv[best];
            if (pv >= 0)
            {
                uint32_t rk = 0, mg = 0;
                if (merge_lookup((uint32_t)sym[pv], (uint32_t)sym[best], rk, mg))
                {
                    prk[pv] = rk;
                    prm[pv] = (int32_t)mg;
                }
                else
                    prk[pv] = UINT32_MAX;
            }
            if (nr >= 0)
            {
                uint32_t rk = 0, mg = 0;
                if (merge_lookup((uint32_t)sym[best], (uint32_t)sym[nr], rk, mg))
                {
                    prk[best] = rk;
                    prm[best] = (int32_t)mg;
                }
                else
                    prk[best] = UINT32_MAX;
            }
            else
                prk[best] = UINT32_MAX;
        }
    }

    // 大词 (n > 128): 链表 + 最小堆, O(n log n)
    void bpe_heap(uint32_t n, bpe_detail::TlsCache &tc, const char *data) const
    {
        int32_t *sym = tc.sym.data();
        int32_t *prv = tc.prv.data();
        int32_t *nxt = tc.nxt.data();
        uint32_t *vr = tc.ver.data();
        for (uint32_t i = 0; i < n; ++i)
        {
            sym[i] = byte_sym_id_[(size_t)(uint8_t)data[i]];
            prv[i] = (int32_t)i - 1;
            nxt[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
            vr[i] = 0;
        }

        auto cmp = [](const bpe_detail::HeapItem &a, const bpe_detail::HeapItem &b) {
            if (a.rank != b.rank)
                return a.rank > b.rank;
            return a.start > b.start;
        };
        auto &heap = tc.heap;
        heap.clear();
        heap.reserve((size_t)n * 2u + 2u);

        auto push_pair = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0 || sym[l] < 0 || sym[r] < 0)
                return;
            uint32_t rk = 0, mg = 0;
            if (!merge_lookup((uint32_t)sym[l], (uint32_t)sym[r], rk, mg))
                return;
            bpe_detail::HeapItem it;
            it.rank = rk;
            it.merged = (int32_t)mg;
            it.start = l;
            it.left = l;
            it.right = r;
            it.vl = vr[l];
            it.vr = vr[r];
            heap.push_back(it);
            std::push_heap(heap.begin(), heap.end(), cmp);
        };

        for (int32_t i = 0; i + 1 < (int32_t)n; ++i)
            push_pair(i, i + 1);

        while (!heap.empty())
        {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            const bpe_detail::HeapItem it = heap.back();
            heap.pop_back();
            const int32_t l = it.left, r = it.right;
            if (l < 0 || r < 0 || sym[l] < 0 || sym[r] < 0)
                continue;
            if (nxt[l] != r || prv[r] != l)
                continue;
            if (vr[l] != it.vl || vr[r] != it.vr)
                continue;
            sym[l] = it.merged;
            ++vr[l];
            const int32_t nl = prv[l];
            const int32_t nr = nxt[r];
            sym[r] = -1;
            nxt[l] = nr;
            if (nr >= 0)
                prv[nr] = l;
            push_pair(nl, l);
            push_pair(l, nr);
        }
    }

    // 未命中: 运行 BPE 并回填缓存
    void encode_pretoken_miss(const char *data, uint32_t len, uint64_t h, uint64_t key8,
                              bpe_detail::TlsCache &tc, std::vector<int> &out) const
    {
        const uint32_t n = len;
        const bool cacheable = len <= 60000u;
        tc.result.clear();
#ifdef TT_PROFILE
        const uint64_t t0 = __rdtsc();
#endif
        if (n <= 128u) [[likely]]
        {
            int32_t sym[128], prv[128], nxt[128], prm[128];
            uint32_t prk[128];
            for (uint32_t i = 0; i < n; ++i)
            {
                sym[i] = byte_sym_id_[(size_t)(uint8_t)data[i]];
                prv[i] = (int32_t)i - 1;
                nxt[i] = (i + 1u < n) ? (int32_t)(i + 1u) : -1;
            }
            if (n > 1u)
                bpe_linear(n, sym, prv, nxt, prk, prm);
            for (int32_t i = 0; i >= 0; i = nxt[i])
                tc.result.push_back(sym[i]);
        }
        else
        {
            if (tc.sym.size() < n)
            {
                tc.sym.resize(n);
                tc.prv.resize(n);
                tc.nxt.resize(n);
                tc.ver.resize(n);
            }
            bpe_heap(n, tc, data);
            for (int32_t i = 0; i >= 0; i = tc.nxt[i])
                tc.result.push_back(tc.sym[i]);
        }
        if (cacheable)
        {
#ifdef TT_PROFILE
            const uint64_t tput = __rdtsc();
            tc.p_miss_cycles += tput - t0; // BPE 部分
            tc.cache.put(h, key8, data, len, tc.result.data(), (uint32_t)tc.result.size());
            tc.p_put_cycles += __rdtsc() - tput;
#else
            tc.cache.put(h, key8, data, len, tc.result.data(), (uint32_t)tc.result.size());
#endif
        }
        out.insert(out.end(), tc.result.begin(), tc.result.end());
#ifdef TT_PROFILE
        ++tc.p_misses;
        tc.p_miss_bytes += len;
        tc.p_miss_out += tc.result.size();
#endif
    }

    // 已解析出 (h, key8) 的预分词: 查缓存, 未命中再走 BPE
    void encode_pretoken_resolved(const char *data, uint32_t len, uint64_t h, uint64_t key8,
                                  bpe_detail::TlsCache &tc, std::vector<int> &out) const
    {
        if (len <= 60000u) [[likely]]
        {
            int32_t one = 0;
            const int32_t *many = nullptr;
            const uint32_t cnt = tc.cache.get(h, key8, data, len, one, many);
            if (cnt == 1u) [[likely]]
            {
                out.push_back(one);
#ifdef TT_PROFILE
                ++tc.p_hits;
#endif
                return;
            }
            if (cnt > 1u)
            {
                out.insert(out.end(), many, many + cnt);
#ifdef TT_PROFILE
                ++tc.p_hits;
#endif
                return;
            }
        }
        encode_pretoken_miss(data, len, h, key8, tc, out);
    }

    void encode_pretoken_fast(const char *data, uint32_t len, const char *limit,
                              bpe_detail::TlsCache &tc, std::vector<int> &out) const
    {
        // 单字节预分词恒为单个字节符号 token, 无需 hash / 查表 / BPE
        if (len == 1u) [[likely]]
        {
            out.push_back(byte_sym_id_[(size_t)(uint8_t)data[0]]);
#ifdef TT_PROFILE
            ++tc.p_hits;
#endif
            return;
        }
        uint64_t key8 = 0;
        const uint64_t h = bpe_detail::hash_key(data, len, limit, key8);
        encode_pretoken_resolved(data, len, h, key8, tc, out);
    }

    // ByteLevel 快速路径
    void encode_bytelevel_fast(const char *b, const char *e, std::vector<int> &out,
                               bpe_detail::TlsCache &tc) const
    {
        bpe_detail::pretokenize_bytelevel(b, e, [&](const char *s, uint32_t len) {
            encode_pretoken_fast(s, len, e, tc, out);
        });
    }


    void encode_pretoken_legacy(const char *data, uint32_t len, std::vector<int> &out) const
    {
        std::string word(data, len);
        auto syms = bpe_encode_word(word);
        for (auto &s : syms)
        {
            auto it = vocab.find(s);
            if (it != vocab.end())
                out.push_back(it->second);
        }
    }

    void encode_segment(const char *b, const char *e, std::vector<int> &out,
                        bpe_detail::TlsCache *tc, size_t threads = 1) const
    {
        // 归一化 (HF: normalizer 在预分词之前, 且对每个非特殊段独立施加)
        if (norm_mode_ != NORM_NONE && b < e)
        {
            const std::string_view view(b, (size_t)(e - b));
            auto &nb = bpe_detail::tls_cache().normbuf;
            if (norm_mode_ == NORM_NFC)
            {
                if (!nfc_tbl::is_nfc(view))
                {
                    nfc_tbl::normalize_nfc(view, nb);
                    b = nb.data();
                    e = b + nb.size();
                }
            }
            else // NORM_SPACE_META: " " -> "▁" (U+2581)
            {
                if (view.find(' ') != std::string_view::npos)
                {
                    nb.clear();
                    nb.reserve(view.size() + 16u);
                    for (char c : view)
                    {
                        if (c == ' ')
                            nb.append("\xE2\x96\x81");
                        else
                            nb.push_back(c);
                    }
                    b = nb.data();
                    e = b + nb.size();
                }
            }
        }
        encode_segment_body(b, e, out, tc, threads);
    }

    // 已完成归一化的正文编码
    void encode_segment_body(const char *b, const char *e, std::vector<int> &out,
                             bpe_detail::TlsCache *tc, size_t threads = 1) const
    {
        switch (pt_mode_)
        {
        case PT_GPT2:
            if (fast_bpe_)
                encode_bytelevel_fast(b, e, out, *tc);
            else
                bpe_detail::pretokenize_bytelevel(b, e, [&](const char *s, uint32_t len) {
                    encode_pretoken_legacy(s, len, out);
                });
            return;
        case PT_QWEN:
            if (fast_bpe_)
                bpe_detail::pretokenize_qwen(b, e, [&](const char *s, uint32_t len) {
                    encode_pretoken_fast(s, len, e, *tc, out);
                });
            else
                bpe_detail::pretokenize_qwen(b, e, [&](const char *s, uint32_t len) {
                    encode_pretoken_legacy(s, len, out);
                });
            return;
        case PT_NONE:
            encode_sentencepiece(b, e, out, threads);
            return;
        default:
            break;
        }
        auto words = pretokenize(std::string(b, e));
        for (const auto &w : words)
        {
            if (fast_bpe_)
                encode_pretoken_fast(w.data(), (uint32_t)w.size(), w.data() + w.size(), *tc,
                                     out);
            else
                encode_pretoken_legacy(w.data(), (uint32_t)w.size(), out);
        }
    }

    // ------------------------------------------------------------------
    // SentencePiece 风格 (无预分词): 整段作为单一 word + 字节回退 + fuse_unk
    // 归一化后按 Unicode 字符切分: 已知字符 -> token id, 未知字符 -> 字节 token
    // ------------------------------------------------------------------
    int32_t char_symbol(uint32_t cp) const noexcept
    {
        if (cp < 0x10000u)
            return char_sym_[(size_t)cp];
        auto it = char_sym_hi_.find(cp);
        return it == char_sym_hi_.end() ? 0 : it->second;
    }

    // 整段 BPE。合并次序按 rank 严格递增:
    //   · rank 单调 (绝大多数 tokenizer): 用桶队列, O(n + distinct_rank), 无堆
    //   · 否则回退到紧凑堆 O(n log n)
    // starts[i] 记录第 i 个符号在原始序列中的起始下标 (分块时用于定位归属)
    void bpe_sequence(std::vector<int32_t> &sym, std::vector<int32_t> &starts) const
    {
        const size_t n = sym.size();
        starts.resize(n);
        for (size_t i = 0; i < n; ++i)
            starts[i] = (int32_t)i;
        if (n < 2)
            return;
        std::vector<int32_t> nxt(n), prv(n);
        for (size_t i = 0; i < n; ++i)
        {
            nxt[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
            prv[i] = (int32_t)i - 1;
        }

        // 执行一次合并; 新产生的左右两对用 push_fn 入队
        auto do_merge = [&](int32_t l, uint32_t expect_rk, auto &&push_fn) {
            if (sym[(size_t)l] < 0)
                return;
            const int32_t r = nxt[(size_t)l];
            if (r < 0 || sym[(size_t)r] < 0)
                return;
            uint32_t rk = 0, mg = 0;
            if (!merge_lookup((uint32_t)sym[(size_t)l], (uint32_t)sym[(size_t)r], rk, mg))
                return;
            if (rk != expect_rk)
                return; // 过期条目
            sym[(size_t)l] = (int32_t)mg;
            sym[(size_t)r] = -1; // 死亡
            const int32_t nr = nxt[(size_t)r];
            nxt[(size_t)l] = nr;
            if (nr >= 0)
                prv[(size_t)nr] = l;
            const int32_t pv = prv[(size_t)l];
            if (pv >= 0 && sym[(size_t)pv] >= 0)
            {
                uint32_t rk2 = 0, mg2 = 0;
                if (merge_lookup((uint32_t)sym[(size_t)pv], (uint32_t)sym[(size_t)l], rk2, mg2))
                    push_fn(pv, rk2);
            }
            if (nr >= 0 && sym[(size_t)nr] >= 0)
            {
                uint32_t rk2 = 0, mg2 = 0;
                if (merge_lookup((uint32_t)sym[(size_t)l], (uint32_t)sym[(size_t)nr], rk2, mg2))
                    push_fn(l, rk2);
            }
        };

        if (merge_ok_ && !mo_ent_.empty())
        {
            // ---- 两级位图优先队列 (等价于全局堆, push/pop 均 O(1)) ----
            // 桶按 rank 组织; bits1 标记非空桶, bits2 标记非空 bits1 字。
            // 每次取全局最小 rank; 同 rank 的项按 left 升序处理 (与 (rank,left) 堆序一致),
            // 因此即使合并表带前向引用 (新对 rank 更小) 结果也完全相同。
            auto &tc = bpe_detail::tls_cache();
            auto &bhead = tc.bucket_head;
            auto &bits1 = tc.bucket_bits;
            auto &bits2 = tc.bucket_bits2;
            auto &bitems = tc.bucket_items;
            const uint32_t R = (uint32_t)mo_ent_.size();
            if (bhead.size() < R)
                bhead.assign((size_t)R, -1);
            const size_t nw1 = ((size_t)R + 63u) / 64u;
            const size_t nw2 = (nw1 + 63u) / 64u;
            if (bits1.size() < nw1)
                bits1.assign(nw1, 0ull);
            if (bits2.size() < nw2)
                bits2.assign(nw2, 0ull);
            bitems.clear();
            bitems.reserve(n * 2);
            std::vector<int32_t> sorted;

            auto push_b = [&](int32_t l, uint32_t rk) {
                const int32_t idx = (int32_t)bitems.size();
                bitems.push_back(bpe_detail::TlsCache::BucketItem{l, bhead[rk]});
                bhead[rk] = idx;
                const uint32_t w1 = rk >> 6;
                if (bits1[w1] == 0)
                    bits2[w1 >> 6] |= 1ull << (w1 & 63u);
                bits1[w1] |= 1ull << (rk & 63u);
            };
            for (size_t i = 0; i + 1 < n; ++i)
            {
                uint32_t rk = 0, mg = 0;
                if (sym[i] >= 0 && sym[i + 1] >= 0 &&
                    merge_lookup((uint32_t)sym[i], (uint32_t)sym[i + 1], rk, mg))
                    push_b((int32_t)i, rk);
            }
            // 是否还有 rank 更小的待处理项 (合并表带前向引用时会偶尔出现)
            auto has_lower = [&](uint32_t rk) -> bool {
                const uint32_t w1 = rk >> 6;
                const uint32_t w2 = w1 >> 6;
                for (uint32_t k = 0; k < w2; ++k)
                    if (bits2[k] != 0)
                        return true;
                const uint64_t m2 = (w1 & 63u) ? ((1ull << (w1 & 63u)) - 1ull) : 0ull;
                if (bits2[w2] & m2)
                    return true;
                const uint64_t m1 = (rk & 63u) ? ((1ull << (rk & 63u)) - 1ull) : 0ull;
                return (bits1[w1] & m1) != 0;
            };

            for (;;)
            {
                size_t w2 = 0;
                while (w2 < nw2 && bits2[w2] == 0)
                    ++w2;
                if (w2 >= nw2)
                    break;
                const uint32_t w1 =
                    (uint32_t)(w2 * 64u + (uint32_t)std::countr_zero(bits2[w2]));
                const uint32_t rk =
                    (uint32_t)(w1 * 64u + (uint32_t)std::countr_zero(bits1[w1]));
                bits1[w1] &= ~(1ull << (rk & 63u));
                if (bits1[w1] == 0)
                    bits2[w2] &= ~(1ull << (w1 & 63u));
                const int32_t it0 = bhead[rk];
                bhead[rk] = -1;
                if (it0 < 0)
                    continue;
                if (bitems[(size_t)it0].next < 0)
                {
                    do_merge(bitems[(size_t)it0].left, rk, push_b);
                    continue;
                }
                sorted.clear();
                for (int32_t it = it0; it >= 0; it = bitems[(size_t)it].next)
                    sorted.push_back(bitems[(size_t)it].left);
                std::sort(sorted.begin(), sorted.end());
                size_t k = 0;
                for (; k < sorted.size(); ++k)
                {
                    do_merge(sorted[k], rk, push_b);
                    if (k + 1 < sorted.size() && has_lower(rk)) [[unlikely]]
                    {
                        // 产生了更小 rank 的对: 剩余同 rank 项放回桶, 回到取最小 rank
                        for (size_t j = k + 1; j < sorted.size(); ++j)
                            push_b(sorted[j], rk);
                        break;
                    }
                }
            }
            // 所有入队项均已处理 -> bhead/bits1/bits2 已复位
        }
        else
        {
            // ---- 回退: 紧凑堆 (rank, left) ----
            struct Item
            {
                uint32_t rank;
                int32_t left;
            };
            auto cmp = [](const Item &a, const Item &b) {
                return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
            };
            std::vector<Item> heap;
            heap.reserve(n * 2);
            auto push = [&](int32_t l, uint32_t rk) {
                heap.push_back(Item{rk, l});
                std::push_heap(heap.begin(), heap.end(), cmp);
            };
            for (size_t i = 0; i + 1 < n; ++i)
            {
                uint32_t rk = 0, mg = 0;
                if (sym[i] >= 0 && sym[i + 1] >= 0 &&
                    merge_lookup((uint32_t)sym[i], (uint32_t)sym[i + 1], rk, mg))
                    push((int32_t)i, rk);
            }
            while (!heap.empty())
            {
                std::pop_heap(heap.begin(), heap.end(), cmp);
                const Item it = heap.back();
                heap.pop_back();
                do_merge(it.left, it.rank, push);
            }
        }
        // 压缩为存活序列 (保留各 token 的原始起始下标)
        size_t w = 0;
        for (int32_t i = 0; i >= 0; i = nxt[(size_t)i])
        {
            sym[w] = sym[(size_t)i];
            starts[w] = starts[(size_t)i];
            ++w;
        }
        sym.resize(w);
        starts.resize(w);
    }

    void encode_sentencepiece(const char *b, const char *e, std::vector<int> &out,
                              size_t threads = 1) const
    {
        auto &tc = bpe_detail::tls_cache();
        auto &all = tc.sp_sym;
        auto &coff = tc.sp_off;
        auto &unk_off = tc.unk_off;
        auto &unk_len = tc.unk_len;
        all.clear();
        coff.clear();
        unk_off.clear();
        unk_len.clear();

        // 1) UTF-8 -> 符号序列 (未知字符记为 unk 并记录字节范围)
#ifdef TT_PROFILE
        uint64_t tph = __rdtsc();
#endif
        const char *p = b;
        while (p < e)
        {
            uint32_t cp;
            const char *pn = nfc_tbl::utf8_decode1(p, e, cp);
            const int32_t id = char_symbol(cp);
            all.push_back(id > 0 ? id : -1);
            coff.push_back((int32_t)(p - b));
            if (id <= 0)
            {
                unk_off.push_back((int32_t)(p - b));
                unk_len.push_back((uint32_t)(pn - p));
            }
            p = pn;
        }
        const size_t n = all.size();
        if (n == 0)
            return;
        coff.push_back((int32_t)(e - b));
#ifdef TT_PROFILE
        const uint64_t tph1 = __rdtsc();
        tc.p_sp_scan += tph1 - tph;
#endif

        // 2) 分块 BPE: 合并只作用于相邻符号, 单 token 最长 max_tok_chars_ 个字符,
        //    因此给每块左右各留 >= 2*max_tok_chars_ 的上下文即可得到与整段一致的结果
        constexpr size_t kChunk = 2048;
        const size_t ov = std::min<size_t>(
            std::max<size_t>(2u * (size_t)max_tok_chars_, 64u), kChunk / 2);

        auto emit_range_to = [&](std::vector<int> &dst, const std::vector<int32_t> &s,
                                 const std::vector<int32_t> &st, size_t wbase, size_t core_lo,
                                 size_t core_hi, size_t ui_base) {
            size_t ui = ui_base;
            for (size_t k = 0; k < s.size(); ++k)
            {
                const bool is_unk = (s[k] < 0);
                const size_t ui_cur = ui;
                if (is_unk)
                    ++ui;
                const size_t abs_start = wbase + (size_t)st[k];
                if (abs_start < core_lo || abs_start >= core_hi)
                    continue;
                if (!is_unk)
                {
                    dst.push_back(s[k]);
                    continue;
                }
                const uint32_t off = (uint32_t)unk_off[ui_cur];
                const uint32_t len = unk_len[ui_cur];
                for (uint32_t q = 0; q < len; ++q)
                {
                    const int32_t tid = byte_tok_id_[(size_t)(uint8_t)b[off + q]];
                    dst.push_back(tid >= 0 ? tid : unk_id_);
                }
            }
        };
        auto emit_range = [&](const std::vector<int32_t> &s, const std::vector<int32_t> &st,
                              size_t wbase, size_t core_lo, size_t core_hi, size_t ui_base) {
            emit_range_to(out, s, st, wbase, core_lo, core_hi, ui_base);
        };

        if (n <= kChunk)
        {
            tc.sym = all;
            tc.sym_start.resize(n);
            for (size_t i = 0; i < n; ++i)
                tc.sym_start[i] = (int32_t)i;
            bpe_sequence(tc.sym, tc.sym_start);
            emit_range(tc.sym, tc.sym_start, 0, 0, n, 0);
            return;
        }

        const size_t nchunks = (n + kChunk - 1u) / kChunk;
        auto run_chunk = [&](size_t ci, std::vector<int> &dst) {
            auto &ltc = bpe_detail::tls_cache();
            const size_t cs = ci * kChunk;
            const size_t ce = std::min(cs + kChunk, n);
            const size_t ws = (cs > ov) ? cs - ov : 0;
            const size_t we = std::min(ce + ov, n);
            const size_t wn = we - ws;
            ltc.sym.assign(all.begin() + (std::ptrdiff_t)ws, all.begin() + (std::ptrdiff_t)we);
            ltc.sym_start.resize(wn);
            for (size_t i = 0; i < wn; ++i)
                ltc.sym_start[i] = (int32_t)i;
            bpe_sequence(ltc.sym, ltc.sym_start);
            const int32_t byte_at_ws = coff[ws];
            const size_t ui_base = (size_t)(
                std::lower_bound(unk_off.begin(), unk_off.end(), byte_at_ws) - unk_off.begin());
            emit_range_to(dst, ltc.sym, ltc.sym_start, ws, cs, ce, ui_base);
        };

        if (threads <= 1 || nchunks <= 1)
        {
            for (size_t ci = 0; ci < nchunks; ++ci)
                run_chunk(ci, out);
            return;
        }
        // 块之间互不影响 (每块带足上下文), 可完全并行
        std::vector<std::vector<int>> res(nchunks);
        auto fn = [&](size_t ci) { run_chunk(ci, res[ci]); };
        bpe_detail::parallel_for(nchunks, threads, fn);
        size_t total = 0;
        for (const auto &r : res)
            total += r.size();
        out.reserve(out.size() + total);
        for (const auto &r : res)
            out.insert(out.end(), r.begin(), r.end());
    }

    int match_special(const char *p, const char *end, uint32_t &out_len) const noexcept
    {
        int32_t node = 0;
        int32_t best = -1;
        uint32_t len = 0;
        const char *q = p;
        while (q < end && (uint32_t)(q - p) < sp_max_len_)
        {
            const int32_t nx = sp_next_[(size_t)node][(unsigned char)*q];
            if (nx < 0)
                break;
            node = nx;
            ++q;
            if (sp_term_[(size_t)node] >= 0)
            {
                best = sp_term_[(size_t)node];
                len = (uint32_t)(q - p);
            }
        }
        if (best >= 0)
        {
            out_len = len;
            return best;
        }
        return -1;
    }

    // ------------------------------------------------------------------
    // 单串并行编码: 按"安全分句点"切块 -> 各块独立编码 -> 按序拼接
    // 安全点保证 [.., q) 与 [q, ..) 分别预分词后拼接 == 整段预分词结果
    // ------------------------------------------------------------------
    void encode_parallel(std::string_view text, std::vector<int> &out, size_t threads) const
    {
        // SentencePiece 模式: 整段必须作为一个 word, 不能按预分词点切;
        // 其内部已按 2048 字符分块 (带足上下文), 直接交给它并行
        if (pt_mode_ == PT_NONE)
        {
            encode_impl(text, out, fast_bpe_ ? &acquire_cache() : nullptr, threads);
            return;
        }
#ifdef TT_PROFILE
        const uint64_t pp0 = __rdtsc();
#endif
        const char *base = text.data();
        const size_t n = text.size();

        std::deque<std::string> store; // 归一化后的文本 (deque 保证元素地址稳定)
        std::vector<PTask> tasks;
        std::vector<PItem> items;
        tasks.reserve(threads * 4 + 8);
        items.reserve(threads * 4 + 16);

        const size_t target =
            std::clamp<size_t>(n / (threads * 8u), (size_t)8192, (size_t)1 << 22);

        auto add_text = [&](const char *b, const char *e) {
            if (b >= e)
                return;
            std::string_view v(b, (size_t)(e - b));
            if (norm_mode_ == NORM_NFC)
            {
                if (!nfc_tbl::is_nfc(v))
                {
                    store.emplace_back();
                    nfc_tbl::normalize_nfc(v, store.back());
                    v = store.back();
                }
            }
            else if (norm_mode_ == NORM_SPACE_META)
            {
                if (v.find(' ') != std::string_view::npos)
                {
                    store.emplace_back();
                    std::string &s = store.back();
                    s.reserve(v.size() + 16u);
                    for (char c : v)
                    {
                        if (c == ' ')
                            s.append("\xE2\x96\x81");
                        else
                            s.push_back(c);
                    }
                    v = s;
                }
            }
            const char *cur = v.data();
            const char *pend = cur + v.size();
            while (cur < pend)
            {
                if ((size_t)(pend - cur) <= target + 65536u)
                {
                    tasks.push_back(PTask{cur, pend});
                    items.push_back(PItem{-1, (uint32_t)(tasks.size() - 1u)});
                    return;
                }
                const char *sp = find_safe_split(cur + target, pend);
                if (sp == nullptr)
                {
                    tasks.push_back(PTask{cur, pend});
                    items.push_back(PItem{-1, (uint32_t)(tasks.size() - 1u)});
                    return;
                }
                tasks.push_back(PTask{cur, sp});
                items.push_back(PItem{-1, (uint32_t)(tasks.size() - 1u)});
                cur = sp;
            }
        };

        // 与 encode_impl 相同的特殊 token 扫描, 只是把文本段交给 add_text
        if (!has_specials_)
        {
            add_text(base, base + n);
        }
        else
        {
            size_t seg = 0, search = 0;
            while (true)
            {
                size_t pos = n;
                if (sp_single_first_ >= 0)
                {
                    if (search < n)
                    {
                        const char *f = (const char *)std::memchr(base + search, sp_single_first_,
                                                                  n - search);
                        if (f)
                            pos = (size_t)(f - base);
                    }
                }
                else
                {
                    size_t q = search;
                    while (q < n && !sp_first_[(unsigned char)base[q]])
                        ++q;
                    pos = q;
                }
                if (pos >= n)
                {
                    if (seg < n)
                        add_text(base + seg, base + n);
                    break;
                }
                uint32_t mlen = 0;
                const int sid = match_special(base + pos, base + n, mlen);
                if (sid >= 0)
                {
                    if (pos > seg)
                        add_text(base + seg, base + pos);
                    items.push_back(PItem{sid, 0u});
                    seg = pos + mlen;
                    search = seg;
                    if (seg >= n)
                        break;
                }
                else
                {
                    search = pos + 1;
                }
            }
        }

        if (tasks.size() <= 1)
        {
            for (const PItem &it : items)
            {
                if (it.special >= 0)
                    out.push_back(it.special);
                else
                    encode_segment_body(tasks[it.task].b, tasks[it.task].e, out,
                                        fast_bpe_ ? &acquire_cache() : nullptr);
            }
            return;
        }

#ifdef TT_PROFILE
        const uint64_t pp1 = __rdtsc();
#endif
        std::vector<std::vector<int>> results(tasks.size());
        const PTask *tp = tasks.data();
        std::vector<std::vector<int>> *rp = &results;
        auto run_task = [this, tp, rp](size_t i) {
            std::vector<int> &dst = (*rp)[i];
            if (dst.capacity() == 0)
                dst.reserve((size_t)(tp[i].e - tp[i].b) * 3u / 8u + 16u);
            encode_segment_body(tp[i].b, tp[i].e, dst,
                                fast_bpe_ ? &acquire_cache() : nullptr);
        };
        // 静态划分: 每个线程固定处理一段连续 task, 使线程局部词缓存只需容纳 ~1/P 的词,
        // 避免 P 份全量词表把 L3 冲垮 (实测显著优于动态领取)
        const size_t T = tasks.size();
        const size_t P = std::min(threads, T);
        auto fn = [&run_task, T, P](size_t k) {
            const size_t b = (k * T) / P;
            const size_t e = ((k + 1) * T) / P;
            for (size_t i = b; i < e; ++i)
                run_task(i);
        };
        bpe_detail::parallel_for(P, P, fn);
#ifdef TT_PROFILE
        const uint64_t pp2 = __rdtsc();
#endif

        size_t total = 0;
        for (const auto &r : results)
            total += r.size();
        out.reserve(out.size() + total);
        for (const PItem &it : items)
        {
            if (it.special >= 0)
                out.push_back(it.special);
            else
            {
                const std::vector<int> &r = results[it.task];
                out.insert(out.end(), r.begin(), r.end());
            }
        }
#ifdef TT_PROFILE
        {
            const uint64_t pp3 = __rdtsc();
            auto &ltc = bpe_detail::tls_cache();
            ltc.p_par_build += pp1 - pp0;
            ltc.p_par_run += pp2 - pp1;
            ltc.p_par_cat += pp3 - pp2;
        }
#endif
    }

    void encode_impl(std::string_view text, std::vector<int> &out,
                     bpe_detail::TlsCache *tc, size_t threads = 1) const
    {
        const char *base = text.data();
        const size_t n = text.size();
        if (!has_specials_)
        {
            if (n)
                encode_segment(base, base + n, out, tc, threads);
            return;
        }
        size_t seg = 0, search = 0;
        while (true)
        {
            size_t pos = n;
            if (sp_single_first_ >= 0)
            {
                if (search < n)
                {
                    const char *f = (const char *)std::memchr(base + search, sp_single_first_,
                                                              n - search);
                    if (f)
                        pos = (size_t)(f - base);
                }
            }
            else
            {
                size_t q = search;
                while (q < n && !sp_first_[(unsigned char)base[q]])
                    ++q;
                pos = q;
            }
            if (pos >= n)
            {
                if (seg < n)
                    encode_segment(base + seg, base + n, out, tc, threads);
                break;
            }
            uint32_t mlen = 0;
            const int sid = match_special(base + pos, base + n, mlen);
            if (sid >= 0)
            {
                if (pos > seg)
                    encode_segment(base + seg, base + pos, out, tc, threads);
                out.push_back(sid);
                seg = pos + mlen;
                search = seg;
                if (seg >= n)
                    break;
            }
            else
            {
                search = pos + 1;
            }
        }
    }

    // ------------------------------------------------------------------
    // 单串并行编码: 在"安全分句点"切块, 各块独立编码后按序拼接
    // ------------------------------------------------------------------
    struct PTask
    {
        const char *b;
        const char *e;
    };
    struct PItem
    {
        int32_t special; // >=0: 特殊 token; 否则为 task 下标
        uint32_t task;
    };

    static const char *utf8_prev(const char *q, const char *begin) noexcept
    {
        const char *r = q - 1;
        int steps = 0;
        while (r > begin && steps < 3 && ((unsigned char)*r & 0xC0) == 0x80)
        {
            --r;
            ++steps;
        }
        return r;
    }

    inline uint8_t split_class(const char *p, const char *end) const noexcept
    {
        const unsigned char c = (unsigned char)*p;
        if (c < 0x80)
            return bpe_detail::ascii_class_table()[c];
        const uint8_t *tbl = (pt_mode_ == PT_QWEN) ? bpe_detail::class_table_lm().cls.data()
                                                   : bpe_detail::class_table().cls.data();
        uint8_t cl;
        char32_t cp;
        bpe_detail::decode_step(p, end, tbl, cl, cp);
        return cl;
    }

    // q 处是否为安全分句点 (两侧分词互不影响)
    inline bool is_safe_split(const char *begin, const char *q, const char *end) const noexcept
    {
        if (q <= begin)
            return false;
        const char *pb = utf8_prev(q, begin);
        const uint8_t ca = split_class(pb, q);
        const uint8_t cb = split_class(q, end);
        if (ca == bpe_detail::C_SPACE)
            return false; // 空白段可能跨接
        if (ca == cb)
            return false; // 同类 run 可能延续
        const char a0 = *pb, b0 = *q;
        if (pt_mode_ == PT_QWEN)
        {
            // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ : 可选前导字符 + 字母
            if (ca == bpe_detail::C_OTHER && cb == bpe_detail::C_LETTER)
                return false;
            // [^\s...]+[\r\n]* : 非空白 run 后吞换行
            if (ca == bpe_detail::C_OTHER && (b0 == '\r' || b0 == '\n'))
                return false;
            if (a0 == '\'')
            {
                const char l = (b0 >= 'A' && b0 <= 'Z') ? (char)(b0 | 0x20) : b0;
                if (l == 's' || l == 't' || l == 'm' || l == 'd' || l == 'r' || l == 'v' ||
                    l == 'l')
                    return false; // 大小写不敏感收缩词
            }
        }
        else if (a0 == '\'')
        {
            if (b0 == 's' || b0 == 't' || b0 == 'm' || b0 == 'd' || b0 == 'r' || b0 == 'v' ||
                b0 == 'l')
                return false; // 收缩词
        }
        return true;
    }

    // 从 p 起向后寻找安全分句点; 找不到返回 nullptr
    const char *find_safe_split(const char *p, const char *e) const noexcept
    {
        const char *lim = p + 16384 < e ? p + 16384 : e;
        const uint8_t *tbl = (pt_mode_ == PT_QWEN) ? bpe_detail::class_table_lm().cls.data()
                                                   : bpe_detail::class_table().cls.data();
        // 起点必须先对齐到 UTF-8 字符边界, 否则会把续字节误当成独立字符
        const char *q = p;
        while (q < e && ((unsigned char)*q & 0xC0) == 0x80)
            ++q;
        const char *base = q;
        while (q < lim)
        {
            const char *nq = q + 1;
            if ((unsigned char)*q >= 0x80)
            {
                uint8_t cl;
                char32_t cp;
                nq = bpe_detail::decode_step(q, e, tbl, cl, cp);
            }
            if (nq < e && is_safe_split(base, nq, e))
                return nq;
            q = nq;
        }
        return nullptr;
    }

    // ------------------------------------------------------------------
    // load helpers
    // ------------------------------------------------------------------
    void rebuild_decode_table()
    {
        const size_t V = id_to_token.size();
        dec_.assign(V, DecEntry{0u, 0u});
        dec_data_.clear();
        dec_data_.reserve(V * 4u);
        for (size_t id = 0; id < V; ++id)
        {
            const uint32_t off = (uint32_t)dec_data_.size();
            const std::string &token = id_to_token[id];
            for (size_t i = 0; i < token.size();)
            {
                int cp = utf8_decode(token, i);
                if (is_byte_level_cp(cp))
                    dec_data_.push_back(cp_to_byte(cp));
                else if (cp > 0)
                {
                    std::string enc = utf8_encode(cp);
                    dec_data_.insert(dec_data_.end(), enc.begin(), enc.end());
                }
            }
            dec_[id].off = off;
            dec_[id].len = (uint32_t)(dec_data_.size() - off);
        }
        dec_data_.resize(dec_data_.size() + 8u, 0); // 尾部 8 字节, 供定长读取
    }

    void build_special_trie(const std::vector<std::pair<std::string, int>> &added)
    {
        sp_next_.clear();
        sp_term_.clear();
        sp_first_.fill(0);
        sp_single_first_ = -1;
        sp_max_len_ = 0;
        has_specials_ = !added.empty();
        if (added.empty())
            return;
        std::array<int32_t, 256> empty{};
        empty.fill(-1);
        sp_next_.reserve(added.size() * 8u + 1u);
        sp_term_.reserve(added.size() * 8u + 1u);
        sp_next_.push_back(empty);
        sp_term_.push_back(-1);
        for (const auto &kv : added)
        {
            const std::string &s = kv.first;
            if (s.empty())
                continue;
            sp_first_[(size_t)(unsigned char)s[0]] = 1;
            sp_max_len_ = std::max<uint32_t>(sp_max_len_, (uint32_t)s.size());
            int32_t node = 0;
            for (unsigned char b : s)
            {
                int32_t nx = sp_next_[(size_t)node][(size_t)b];
                if (nx < 0)
                {
                    nx = (int32_t)sp_next_.size();
                    sp_next_[(size_t)node][(size_t)b] = nx;
                    sp_next_.push_back(empty);
                    sp_term_.push_back(-1);
                }
                node = nx;
            }
            sp_term_[(size_t)node] = kv.second;
        }
        int first_count = 0;
        for (int b = 0; b < 256; ++b)
            if (sp_first_[(size_t)b])
            {
                ++first_count;
                sp_single_first_ = b;
            }
        if (first_count != 1)
            sp_single_first_ = -1;
    }

public:
    using token_id_t = int; // Tape 侧的历史别名: 内部 id 本身就是 int32

    BPETokenizer() = default;

    bool load(const std::string &json_path)
    {
        std::ifstream f(json_path, std::ios::binary);
        if (!f.is_open())
            return false;
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (!f.good() && !f.eof())
            return false;
        return load_from_json_string(text);
    }

    // Tape 侧接口: 直接从内存中的 tokenizer.json 字符串加载。
    bool load_from_json_string(const std::string &json_text)
    {
        nlohmann::json j;
        try
        {
            j = nlohmann::json::parse(json_text);
        }
        catch (...)
        {
            return false;
        }
        if (!j.is_object() || !j.contains("model") || !j["model"].is_object() ||
            !j["model"].contains("vocab") || !j["model"]["vocab"].is_object())
            return false;

        // ---- pre_tokenizer / normalizer 判定 ------------------------------
        bytelevel_ = false;
        pt_mode_ = PT_NONE;
        norm_mode_ = NORM_NONE;
        {
            const auto &pt = j.contains("pre_tokenizer") ? j["pre_tokenizer"]
                                                         : nlohmann::json();
            auto regex_is_qwen = [](const std::string &re) {
                return re.find("(?i:") != std::string::npos &&
                       re.find("\\p{M}") != std::string::npos;
            };
            if (pt.is_object())
            {
                const std::string ty = pt.value("type", "");
                if (ty == "ByteLevel")
                {
                    bytelevel_ = true;
                    const bool use_regex = pt.value("use_regex", true);
                    pt_mode_ = use_regex ? PT_GPT2 : PT_NONE;
                }
                else if (ty == "Sequence" && pt.contains("pretokenizers") &&
                         pt["pretokenizers"].is_array())
                {
                    bool saw_bytelevel = false, saw_split = false, qwen = false;
                    for (const auto &e : pt["pretokenizers"])
                    {
                        const std::string t2 = e.value("type", "");
                        if (t2 == "ByteLevel")
                            saw_bytelevel = true;
                        else if (t2 == "Split" && e.contains("pattern") &&
                                 e["pattern"].is_object() && e["pattern"].contains("Regex"))
                        {
                            saw_split = true;
                            const std::string re = e["pattern"]["Regex"].get<std::string>();
                            if (regex_is_qwen(re))
                                qwen = true;
                        }
                    }
                    bytelevel_ = saw_bytelevel;
                    if (qwen)
                        pt_mode_ = PT_QWEN;
                    else if (saw_split)
                        pt_mode_ = PT_LEGACY;
                    else if (saw_bytelevel)
                        pt_mode_ = PT_GPT2;
                    else
                        pt_mode_ = PT_NONE;
                }
                else
                    pt_mode_ = PT_LEGACY;
            }
            // normalizer
            if (j.contains("normalizer") && j["normalizer"].is_object())
            {
                const auto &nm = j["normalizer"];
                const std::string ty = nm.value("type", "");
                if (ty == "NFC")
                    norm_mode_ = NORM_NFC;
                else if (ty == "Sequence" && nm.contains("normalizers"))
                {
                    for (const auto &n2 : nm["normalizers"])
                    {
                        const std::string t2 = n2.value("type", "");
                        if (t2 == "NFC")
                            norm_mode_ = NORM_NFC;
                        else if (t2 == "Replace" && n2.contains("pattern") &&
                                 n2["pattern"].is_object() && n2["pattern"].contains("String") &&
                                 n2["pattern"]["String"].get<std::string>() == " " &&
                                 n2.value("content", "") == "\xE2\x96\x81")
                            norm_mode_ = NORM_SPACE_META;
                    }
                }
                else if (ty == "Replace" && nm.contains("pattern") &&
                         nm["pattern"].is_object() && nm["pattern"].contains("String") &&
                         nm["pattern"]["String"].get<std::string>() == " " &&
                         nm.value("content", "") == "\xE2\x96\x81")
                    norm_mode_ = NORM_SPACE_META;
            }
        }

        vocab.clear();
        id_to_token.clear();
        merge_ranks.clear();
        specials.clear();
        fast_bpe_ = false;
        mo_off_.clear();
        mo_ent_.clear();

        auto &model = j["model"];
        auto &v = model["vocab"];
        int max_id = -1;
        for (auto it = v.begin(); it != v.end(); ++it)
            max_id = std::max(max_id, it.value().get<int>());
        id_to_token.assign((size_t)max_id + 1u, std::string());
        vocab.reserve(v.size() + 64u);
        for (auto it = v.begin(); it != v.end(); ++it)
        {
            const std::string token = it.key();
            const int id = it.value();
            vocab[token] = id;
            if ((int)id_to_token.size() <= id)
                id_to_token.resize((size_t)id + 1u);
            id_to_token[(size_t)id] = token;
        }

        std::vector<std::pair<std::string, int>> added;
        if (j.contains("added_tokens") && j["added_tokens"].is_array())
        {
            added.reserve(j["added_tokens"].size());
            for (auto &at : j["added_tokens"])
            {
                std::string token = at["content"].get<std::string>();
                int id = at["id"].get<int>();
                added.emplace_back(token, id);
                if (vocab.find(token) == vocab.end())
                {
                    vocab[token] = id;
                    if ((int)id_to_token.size() <= id)
                        id_to_token.resize((size_t)id + 1u);
                    id_to_token[(size_t)id] = token;
                }
                else if (id >= 0 && (size_t)id < id_to_token.size() &&
                         id_to_token[(size_t)id].empty())
                {
                    id_to_token[(size_t)id] = token;
                }
            }
        }

        build_special_trie(added);

        // ---- merge tables -------------------------------------------------
        auto &merges_arr = model["merges"];
        const size_t merge_count = merges_arr.size();

        std::vector<uint32_t> m_left, m_right, m_merged;
        bool fast_ok = true;
        std::string a, b, ab;
        m_left.reserve(merge_count);
        m_right.reserve(merge_count);
        m_merged.reserve(merge_count);
        for (size_t i = 0; i < merge_count; ++i)
        {
            if (merges_arr[i].is_array())
            {
                a = merges_arr[i][0].get<std::string>();
                b = merges_arr[i][1].get<std::string>();
            }
            else
            {
                const std::string s = merges_arr[i].get<std::string>();
                const size_t sp = s.find(' ');
                if (sp == std::string::npos)
                {
                    fast_ok = false;
                    break;
                }
                a.assign(s, 0, sp);
                b.assign(s, sp + 1, std::string::npos);
            }
            auto ia = vocab.find(a);
            auto ib = vocab.find(b);
            if (ia == vocab.end() || ib == vocab.end())
            {
                fast_ok = false;
                break;
            }
            ab.assign(a);
            ab += b;
            auto im = vocab.find(ab);
            if (im == vocab.end())
            {
                fast_ok = false;
                break;
            }
            m_left.push_back((uint32_t)ia->second);
            m_right.push_back((uint32_t)ib->second);
            m_merged.push_back((uint32_t)im->second);
        }

        // rank 单调性: 任何由 rank i 产生的符号, 若在别的合并里被当作输入, 该引用必须
        // 注: 部分 tokenizer 的合并表带前向引用 (a/b 的生成 rank 晚于引用它的 merge),
        // 因此合并次序必须始终取全局最小 rank; 两级位图优先队列 (见 bpe_sequence)
        // 在 push/pop 上都是 O(1), 且能正确处理这种乱序回插。
        if (fast_ok && !m_left.empty())
        {
            const uint32_t V = (uint32_t)id_to_token.size();
            mo_off_.assign((size_t)V + 1u, 0);
            for (uint32_t x : m_left)
                ++mo_off_[(size_t)x + 1u];
            for (uint32_t i = 0; i < V; ++i)
                mo_off_[(size_t)i + 1u] += mo_off_[i];
            mo_ent_.resize(m_left.size());
            std::vector<uint32_t> cur(mo_off_.begin(), mo_off_.begin() + V);
            for (size_t i = 0; i < m_left.size(); ++i)
                mo_ent_[cur[m_left[i]]++] =
                    pack_merge(m_right[i], (uint32_t)i, m_merged[i]);
            // 注意: 打包后 right 位于低位, 必须按 (right, rank) 显式比较
            for (uint32_t id = 0; id < V; ++id)
            {
                const uint32_t s = mo_off_[id], e = mo_off_[id + 1u];
                if (e - s > 1u)
                    std::sort(mo_ent_.begin() + (std::ptrdiff_t)s,
                              mo_ent_.begin() + (std::ptrdiff_t)e,
                              [](MergeEntry x, MergeEntry y) {
                                  const uint32_t rx = merge_right(x), ry = merge_right(y);
                                  if (rx != ry)
                                      return rx < ry;
                                  return merge_rank(x) < merge_rank(y);
                              });
            }
            // 布隆过滤器: 标记所有真实存在的合并对 (大小随 |merges| 自适应, 保持 ~10% 位密度)
            {
                uint32_t bits = kBloomBitsMin;
                const size_t want = m_left.size() * 8u;
                while (bits < kBloomBitsMax && (size_t)bits < want)
                    bits <<= 1;
                bloom_mask_ = bits - 1u;
                mb_.assign(bits / 64u, 0ull);
            }
            for (size_t i = 0; i < m_left.size(); ++i)
            {
                const uint32_t bh = merge_bloom_index(m_left[i], m_right[i]) & bloom_mask_;
                mb_[bh >> 6] |= 1ull << (bh & 63u);
            }
        }
        else if (fast_ok)
        {
            bloom_mask_ = kBloomBitsMin - 1u;
            mb_.assign(kBloomBitsMin / 64u, 0ull);

            const uint32_t V = (uint32_t)id_to_token.size();
            mo_off_.assign((size_t)V + 1u, 0);
        }

        bool bytes_ok = true;
        if (fast_ok)
        {
            for (int byte = 0; byte < 256; ++byte)
            {
                const std::string ch = byte_to_char((uint8_t)byte);
                auto it = vocab.find(ch);
                if (it == vocab.end())
                {
                    bytes_ok = false;
                    break;
                }
                byte_sym_id_[(size_t)byte] = (int32_t)it->second;
            }
        }
        fast_bpe_ = fast_ok && bytes_ok;
        merge_ok_ = fast_ok;

        if (!fast_ok || (!fast_bpe_ && pt_mode_ != PT_NONE))
        {
            // legacy fallback: merge_ranks string map
            if (!fast_ok)
            {
                mo_off_.clear();
                mo_ent_.clear();
                mb_.clear();
            }
            merge_ranks.reserve(merge_count * 2u + 1u);
            for (size_t i = 0; i < merge_count; ++i)
            {
                if (merges_arr[i].is_array())
                {
                    a = merges_arr[i][0].get<std::string>();
                    b = merges_arr[i][1].get<std::string>();
                }
                else
                {
                    const std::string s = merges_arr[i].get<std::string>();
                    const size_t sp = s.find(' ');
                    if (sp == std::string::npos)
                        continue;
                    a.assign(s, 0, sp);
                    b.assign(s, sp + 1, std::string::npos);
                }
                merge_ranks[a + " " + b] = (int)i;
            }
        }

        // ---- SentencePiece (无预分词) 模式初始化 --------------------------
        byte_fallback_ = model.value("byte_fallback", false);
        fuse_unk_ = model.value("fuse_unk", false);
        unk_id_ = -1;
        char_sym_.assign(0x10000, 0);
        char_sym_hi_.clear();
        byte_tok_id_.assign(256, -1);
        if (pt_mode_ == PT_NONE)
        {
            if (model.contains("unk_token") && model["unk_token"].is_string())
            {
                auto it = vocab.find(model["unk_token"].get<std::string>());
                if (it != vocab.end())
                    unk_id_ = it->second;
            }
            for (const auto &kv : vocab)
            {
                const std::string &s = kv.first;
                // <0xNN> 字节回退 token
                if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>')
                {
                    auto hex = [](char c) -> int {
                        if (c >= '0' && c <= '9') return c - '0';
                        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                        return -1;
                    };
                    const int hi = hex(s[3]), lo = hex(s[4]);
                    if (hi >= 0 && lo >= 0)
                    {
                        byte_tok_id_[(size_t)(hi * 16 + lo)] = kv.second;
                        continue;
                    }
                }
                // 单字符 token -> 初始符号
                if (s.empty())
                    continue;
                uint32_t cp = 0;
                const char *end = s.data() + s.size();
                const char *n1 = nfc_tbl::utf8_decode1(s.data(), end, cp);
                if (n1 != end)
                {
                    // 多字符 token: 统计字符数, 用于分块 BPE 的上下文长度
                    size_t chars = 0;
                    const char *q = s.data();
                    while (q < end)
                    {
                        uint32_t c2;
                        q = nfc_tbl::utf8_decode1(q, end, c2);
                        ++chars;
                    }
                    if (chars > max_tok_chars_)
                        max_tok_chars_ = (uint32_t)chars;
                    continue;
                }
                if (cp < 0x10000u)
                    char_sym_[(size_t)cp] = kv.second;
                else
                    char_sym_hi_[cp] = kv.second;
            }
        }

        auto bos_it = vocab.find("<|im_start|>");
        if (bos_it == vocab.end())
            bos_it = vocab.find("<｜begin▁of▁sentence｜>");
        bos_id = (bos_it == vocab.end()) ? -1 : bos_it->second;
        auto eos_it = vocab.find("<|im_end|>");
        if (eos_it == vocab.end())
            eos_it = vocab.find("<｜im▁end｜>");
        eos_id = (eos_it == vocab.end()) ? -1 : eos_it->second;

        for (auto &kv : vocab)
            if (kv.first.size() >= 2 && kv.first.front() == '<' && kv.first.back() == '>')
                specials.push_back(kv.first);

        rebuild_decode_table();
        instance_gen_ = bpe_detail::next_instance_gen();
        return true;
    }

    // Encode text. with_special wraps BOS/EOS as before.
    // 字符串字面量: 直接走 string_view 重载, 避免 std::string / std::string_view 二义
    std::vector<int> encode(const char *text, bool with_special = true,
                            int num_threads = 0) const
    {
        return encode(std::string_view(text != nullptr ? text : ""), with_special, num_threads);
    }

    std::vector<int> encode(const std::string &text, bool with_special = true,
                            int num_threads = 0) const
    {
        return encode(std::string_view(text), with_special, num_threads);
    }

    std::vector<int> encode(std::string_view text, bool with_special = true,
                            int num_threads = 0) const
    {
        std::vector<int> out;
        out.reserve(text.size() / 2u + 16u);
        encode_append(text, out, with_special, num_threads);
        return out;
    }

    // 追加模式: 不清空 out (供批处理拼接使用)
    void encode_append(std::string_view text, std::vector<int> &out, bool with_special,
                       int num_threads = 0) const
    {
        if (with_special && bos_id >= 0)
            out.push_back(bos_id);
        size_t threads = 0;
        if (num_threads >= 0 && !bpe_detail::t_is_pool_worker &&
            text.size() >= kParallelMinBytes)
        {
            threads = num_threads > 0 ? (size_t)num_threads
                                      : (size_t)std::thread::hardware_concurrency();
            if (threads > 1)
            {
                // 单串并行: 预分词模式下按安全分句点切块; SentencePiece 在内部按块并行
                encode_parallel(text, out, threads);
                if (with_special && eos_id >= 0)
                    out.push_back(eos_id);
                return;
            }
        }
        bpe_detail::TlsCache *tc = fast_bpe_ ? &acquire_cache() : nullptr;
        encode_impl(text, out, tc);
        if (with_special && eos_id >= 0)
            out.push_back(eos_id);
    }

    void encode_into(std::string_view text, std::vector<int> &out,
                     bool with_special = false, int num_threads = 0) const
    {
        out.clear();
        const size_t want = (text.size() * 3u) / 8u + 8u;
        if (out.capacity() < want)
            out.reserve(want);
        encode_append(text, out, with_special, num_threads);
    }

    // 扁平批处理结果: 单次大分配, 按需惰性触页, 无逐样本 malloc
    struct BatchResult
    {
        std::unique_ptr<int32_t[]> data; // 扁平 id 缓冲
        size_t used = 0;                 // data 中有效元素数
        std::vector<uint32_t> off;       // [n] 每个样本的起始偏移
        std::vector<uint32_t> len;       // [n] 每个样本的 token 数

        size_t size() const noexcept { return off.size(); }
        bool empty() const noexcept { return off.empty(); }
        std::span<const int32_t> operator[](size_t i) const noexcept
        {
            return {data.get() + off[i], len[i]};
        }
        std::span<const int32_t> at(size_t i) const noexcept { return (*this)[i]; }
    };

    // encode_batch_fast 的别名 (扁平结果, 无逐样本堆分配)
    BatchResult encode_batch_fast(std::span<const std::string_view> texts,
                                  bool with_special = false, int num_threads = 0) const
    {
        return encode_batch_flat(texts, with_special, num_threads);
    }

    // 并行批处理 (扁平输出): 每块一次原子预留 + 一次 memcpy, 无逐样本堆分配
    BatchResult encode_batch_flat(std::span<const std::string_view> texts,
                                  bool with_special = false, int num_threads = 0) const
    {
        BatchResult res;
        const size_t n = texts.size();
        res.off.assign(n, 0u);
        res.len.assign(n, 0u);
        if (n == 0)
            return res;

        // 硬上界: 每个字节最多 1 token, 再加首尾特殊 token
        size_t bytes = 0;
        for (const std::string_view &t : texts)
            bytes += t.size();
        const size_t cap = bytes + 2u * n + 64u;
        res.data.reset(new int32_t[cap]); // 不初始化, 按需触页

        size_t threads = num_threads > 0 ? (size_t)num_threads
                                         : (size_t)std::thread::hardware_concurrency();
        if (threads == 0)
            threads = 1;

        constexpr size_t kChunk = 64;
        const size_t nchunks = (n + kChunk - 1u) / kChunk;
        std::atomic<size_t> cursor{0};
        int32_t *dst = res.data.get();
        uint32_t *offs = res.off.data();
        uint32_t *lens = res.len.data();
        const std::string_view *tp = texts.data();

        auto fn = [&, this](size_t ci) {
            const size_t b = ci * kChunk;
            const size_t e = std::min(b + kChunk, n);
            auto &local = bpe_detail::tls_cache().chunkbuf;
            local.clear();
            uint32_t cnts[kChunk];
            for (size_t i = b; i < e; ++i)
            {
                const size_t before = local.size();
                encode_append(tp[i], local, with_special);
                cnts[i - b] = (uint32_t)(local.size() - before);
            }
            const size_t need = local.size();
            if (need == 0)
            {
                for (size_t i = b; i < e; ++i)
                    lens[i] = 0;
                // 仍需记录偏移 (取当前位置即可)
                const size_t base0 = cursor.fetch_add(0, std::memory_order_relaxed);
                for (size_t i = b; i < e; ++i)
                    offs[i] = (uint32_t)base0;
                return;
            }
            const size_t base = cursor.fetch_add(need, std::memory_order_relaxed);
            std::memcpy(dst + base, local.data(), need * sizeof(int32_t));
            size_t pos = base;
            for (size_t i = b; i < e; ++i)
            {
                offs[i] = (uint32_t)pos;
                lens[i] = cnts[i - b];
                pos += cnts[i - b];
            }
        };
        bpe_detail::parallel_for(nchunks, threads, fn);
        res.used = cursor.load(std::memory_order_relaxed);
        return res;
    }

    // Parallel batch encode (persistent std::jthread pool + chunked stealing).
    // num_threads <= 0 uses all hardware threads available to the pool.
    std::vector<std::vector<int>>
    encode_batch(std::span<const std::string_view> texts, bool with_special = false,
                 int num_threads = 0) const
    {
        std::vector<std::vector<int>> out(texts.size());
        if (texts.empty())
            return out;
        size_t threads = num_threads > 0 ? (size_t)num_threads
                                         : (size_t)std::thread::hardware_concurrency();
        if (threads == 0)
            threads = 1;
        const std::string_view *tp = texts.data();
        std::vector<std::vector<int>> *op = &out;
        auto fn = [this, tp, op, with_special](size_t i) {
            encode_into(tp[i], (*op)[i], with_special);
        };
        bpe_detail::parallel_for(texts.size(), threads, fn);
        return out;
    }

    std::vector<std::vector<int>>
    encode_batch(std::span<const std::string> texts, bool with_special = false,
                 int num_threads = 0) const
    {
        std::vector<std::vector<int>> out(texts.size());
        if (texts.empty())
            return out;
        size_t threads = num_threads > 0 ? (size_t)num_threads
                                         : (size_t)std::thread::hardware_concurrency();
        if (threads == 0)
            threads = 1;
        const std::string *tp = texts.data();
        std::vector<std::vector<int>> *op = &out;
        auto fn = [this, tp, op, with_special](size_t i) {
            encode_into(std::string_view(tp[i]), (*op)[i], with_special);
        };
        bpe_detail::parallel_for(texts.size(), threads, fn);
        return out;
    }

    std::string decode(const std::vector<int> &ids) const
    {
        const DecEntry *de = dec_.data();
        const uint32_t nv = (uint32_t)dec_.size();
        size_t total = 0;
        for (int id : ids)
        {
            const uint32_t u = (uint32_t)id;
            if (u < nv) [[likely]]
                total += de[u].len;
        }
        std::string out;
        out.resize(total + 8u);
        char *dst = out.data();
        const char *src = (const char *)dec_data_.data();
        for (int id : ids)
        {
            const uint32_t u = (uint32_t)id;
            if (u < nv) [[likely]]
            {
                const DecEntry &d = de[u];
                if (d.len <= 8u) [[likely]]
                {
                    std::memcpy(dst, src + d.off, 8u);
                    dst += d.len;
                }
                else
                {
                    std::memcpy(dst, src + d.off, d.len);
                    dst += d.len;
                }
            }
        }
        out.resize(total);
        return out;
    }

    std::string decode_one(int id) const
    {
        const uint32_t u = (uint32_t)id;
        if (u >= (uint32_t)dec_.size())
            return std::string();
        return std::string((const char *)dec_data_.data() + dec_[u].off, dec_[u].len);
    }

    int token_id(const std::string &token) const
    {
        auto it = vocab.find(token);
        return it == vocab.end() ? -1 : it->second;
    }

    size_t vocab_size() const { return id_to_token.size(); }
    int get_bos_id() const { return bos_id; }
    int get_eos_id() const { return eos_id; }
    const std::vector<std::string> &special_tokens() const { return specials; }

    // ---- Tape 侧兼容接口 (上一版实现公开过的方法) ------------------------
    bool has_token(const std::string &token) const { return vocab.find(token) != vocab.end(); }
    bool is_special_token(const std::string &token) const
    {
        for (const auto &s : specials)
            if (s == token)
                return true;
        return false;
    }
    int get_unk_id() const { return unk_id_; }
    bool is_byte_level() const { return bytelevel_; }
    void set_bos_id(int id) { bos_id = id; }
    void set_eos_id(int id) { eos_id = id; }
};

} // namespace Tape::text

#endif // __TAPE_TEXT_TOKENIZER_HPP__
