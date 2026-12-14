#include "Tape.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(2027);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s = 0.4f)
{
    return tp::util::randn<TF>(sh, s, rng);
}

// relative gradient check of one tensor against central differences
static double gcheck(TT &t, const std::string &p, const std::string &lk, double eps = 1e-2)
{
    auto &P = t.tensor(p);
    float *d = P.raw_data();
    double mr = 0.0;
    const size_t stride = std::max<size_t>(1, P.size() / 8);
    for (size_t i = 0; i < P.size(); i += stride)
    {
        const float o = d[i];
        d[i] = o + (float)eps;
        t.forward();
        const double lp = t.tensor(lk).raw_data()[0];
        d[i] = o - (float)eps;
        t.forward();
        const double lm = t.tensor(lk).raw_data()[0];
        d[i] = o;
        const double num = (lp - lm) / (2 * eps);
        const double ana = t.grad(p).raw_data()[i];
        const double den = std::max(1e-3, std::abs(num) + std::abs(ana));
        mr = std::max(mr, std::abs(num - ana) / den);
    }
    return mr;
}

// ---------------------------------------------------------------------------
// 1) MoA: forward semantics against a host reference + gradient check
// ---------------------------------------------------------------------------
static float silu(float v) { return v / (1.f + std::exp(-v)); }

static void moa_reference(const TensorN::Tensor<TF> &x, const std::vector<TensorN::Tensor<TF>> &p,
                          int N, int D, int E, int K, int H, std::vector<float> &delta,
                          double *aux, float coef)
{
    const auto &Wg = p[0];
    const auto &bg = p[1];
    const auto &Wd = p[2];
    const auto &bd = p[3];
    auto upscore = [&](int n, int e) { return 0.f; };
    (void)upscore;
    std::vector<float> up_l((size_t)N * E), down_l((size_t)N * E);
    std::vector<float> up_s((size_t)N * E), down_s((size_t)N * E);
    std::vector<float> h((size_t)N * H, 0.f);
    std::vector<int> up_i((size_t)N * K), dn_i((size_t)N * K);
    std::vector<float> up_w((size_t)N * K), dn_w((size_t)N * K);
    std::vector<int> up_c((size_t)E, 0), dn_c((size_t)E, 0);
    auto softmax = [](std::vector<float> &v, size_t base, int n)
    {
        float mx = -1e30f;
        for (int i = 0; i < n; ++i) mx = std::max(mx, v[base + (size_t)i]);
        float s = 0.f;
        for (int i = 0; i < n; ++i)
        {
            v[base + (size_t)i] = std::exp(v[base + (size_t)i] - mx);
            s += v[base + (size_t)i];
        }
        for (int i = 0; i < n; ++i) v[base + (size_t)i] /= s;
    };
    auto topk = [](const std::vector<float> &v, size_t base, int E2, int K2, int *idx, float *val)
    {
        std::vector<std::pair<float, int>> buf((size_t)E2);
        for (int e = 0; e < E2; ++e) buf[(size_t)e] = {v[base + (size_t)e], e};
        std::partial_sort(buf.begin(), buf.begin() + K2, buf.end(),
                          [](const auto &a, const auto &b)
                          {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < K2; ++k)
        {
            val[k] = buf[(size_t)k].first;
            idx[k] = buf[(size_t)k].second;
        }
    };
    // stage 1
    for (int n = 0; n < N; ++n)
        for (int e = 0; e < E; ++e)
        {
            float a = bg.raw_data()[e];
            for (int d = 0; d < D; ++d) a += x.raw_data()[(size_t)n * D + d] * Wg.raw_data()[(size_t)e * D + d];
            up_l[(size_t)n * E + e] = a;
        }
    for (int n = 0; n < N; ++n)
    {
        for (int e = 0; e < E; ++e) up_s[(size_t)n * E + e] = up_l[(size_t)n * E + e];
        softmax(up_s, (size_t)n * E, E);
        topk(up_s, (size_t)n * E, E, K, &up_i[(size_t)n * K], &up_w[(size_t)n * K]);
        float S = 1e-8f;
        for (int k = 0; k < K; ++k) S += up_w[(size_t)n * K + k];
        for (int k = 0; k < K; ++k)
        {
            const float w = up_w[(size_t)n * K + k] / S;
            up_w[(size_t)n * K + k] = w;
            const int e = up_i[(size_t)n * K + k];
            up_c[(size_t)e]++;
            const auto &gu = p[4 + (size_t)2 * e]; // gate_up
            for (int hh = 0; hh < H; ++hh)
            {
                float gt = 0.f, vl = 0.f;
                for (int d = 0; d < D; ++d)
                {
                    gt += x.raw_data()[(size_t)n * D + d] * gu.raw_data()[(size_t)hh * D + d];
                    vl += x.raw_data()[(size_t)n * D + d] * gu.raw_data()[(size_t)(H + hh) * D + d];
                }
                h[(size_t)n * H + hh] += w * silu(gt) * vl;
            }
        }
    }
    // stage 2
    for (int n = 0; n < N; ++n)
        for (int e = 0; e < E; ++e)
        {
            float a = bd.raw_data()[e] + up_l[(size_t)n * E + e];
            for (int hh = 0; hh < H; ++hh)
                a += h[(size_t)n * H + hh] * Wd.raw_data()[(size_t)e * H + hh];
            down_l[(size_t)n * E + e] = a;
        }
    delta.assign((size_t)N * D, 0.f);
    for (int n = 0; n < N; ++n)
    {
        for (int e = 0; e < E; ++e) down_s[(size_t)n * E + e] = down_l[(size_t)n * E + e];
        softmax(down_s, (size_t)n * E, E);
        topk(down_s, (size_t)n * E, E, K, &dn_i[(size_t)n * K], &dn_w[(size_t)n * K]);
        float S = 1e-8f;
        for (int k = 0; k < K; ++k) S += dn_w[(size_t)n * K + k];
        for (int k = 0; k < K; ++k)
        {
            const float w = dn_w[(size_t)n * K + k] / S;
            const int e = dn_i[(size_t)n * K + k];
            dn_c[(size_t)e]++;
            const auto &dn = p[5 + (size_t)2 * e]; // down
            for (int d = 0; d < D; ++d)
            {
                float a = 0.f;
                for (int hh = 0; hh < H; ++hh) a += h[(size_t)n * H + hh] * dn.raw_data()[(size_t)d * H + hh];
                delta[(size_t)n * D + d] += w * a;
            }
        }
    }
    // aux = coef * E * sum_e frac_e * mean_n(score)
    double bal = 0.0;
    for (int pass = 0; pass < 2; ++pass)
    {
        const std::vector<float> &s = pass ? down_s : up_s;
        const std::vector<int> &c = pass ? dn_c : up_c;
        for (int e = 0; e < E; ++e)
        {
            if (!c[(size_t)e]) continue;
            double col = 0.0;
            for (int n = 0; n < N; ++n) col += s[(size_t)n * E + e];
            bal += (double)coef * (double)c[(size_t)e] / ((double)N * K) * (col / N);
        }
    }
    *aux = bal * E;
}

static bool test_moa()
{
    const int N = 5, D = 4, E = 5, K = 2, H = 6;
    const float coef = 0.05f;
    TT t;
    TT::Optimizer opt(t, /*bf16=*/false);
    std::vector<TensorN::Tensor<TF>> p;
    p.push_back(randt({(size_t)E, (size_t)D}, 0.5f));  // Wg
    p.push_back(randt({(size_t)E}, 0.1f));             // bg
    p.push_back(randt({(size_t)E, (size_t)H}, 0.4f));  // Wd
    p.push_back(randt({(size_t)E}, 0.1f));             // bd
    for (int e = 0; e < E; ++e)
    {
        p.push_back(randt({(size_t)2 * H, (size_t)D}, 0.5f)); // gate_up
        p.push_back(randt({(size_t)D, (size_t)H}, 0.5f));     // down
    }
    const char *names[] = {"Wg", "bg", "Wd", "bd"};
    for (int i = 0; i < 4; ++i) opt.add(names[i], p[(size_t)i]);
    for (int e = 0; e < E; ++e)
    {
        opt.add("gu" + std::to_string(e), p[(size_t)(4 + 2 * e)]);
        opt.add("dn" + std::to_string(e), p[(size_t)(5 + 2 * e)]);
    }
    auto X = randt({(size_t)N, (size_t)D}, 0.7f);
    t.set("x", X.shallow_copy()); // graph input; gradient checked through it

    tp::moa::moa_cfg cfg{N, D, E, K, H, coef};
    auto delta = tp::flow::moa<TF>(t.var("x"), {t.var("Wg"), t.var("bg"), t.var("Wd"), t.var("bd"),
                                                t.var("gu0"), t.var("dn0"), t.var("gu1"), t.var("dn1"),
                                                t.var("gu2"), t.var("dn2"), t.var("gu3"), t.var("dn3"),
                                                t.var("gu4"), t.var("dn4")},
                                   cfg);
    t.set("c", randt({(size_t)N, (size_t)D}, 1.f));
    auto loss = (delta.first | tp::flow::mul("c") | tp::flow::sum_all()) |
                tp::flow::add(delta.second.key());
    t.set_backward_config(tp::BackwardConfig{});
    t.backward(loss.key());

    // forward semantics vs the host reference
    std::vector<float> ref;
    double ref_aux = 0.0;
    moa_reference(X, p, N, D, E, K, H, ref, &ref_aux, coef);
    double dmax = 0.0;
    for (size_t i = 0; i < ref.size(); ++i)
        dmax = std::max(dmax, (double)std::abs(ref[i] - t.tensor(delta.first.key()).raw_data()[i]));
    const double daux = std::abs(ref_aux - t.tensor(delta.second.key()).raw_data()[0]);

    const double g = std::max({gcheck(t, "Wg", loss.key()), gcheck(t, "bg", loss.key()),
                               gcheck(t, "Wd", loss.key()), gcheck(t, "bd", loss.key()),
                               gcheck(t, "gu0", loss.key()), gcheck(t, "dn1", loss.key()),
                               gcheck(t, "gu4", loss.key()), gcheck(t, "x", loss.key())});
    const bool okf = dmax < 1e-5 && daux < 1e-6;
    const bool okg = g < 3e-2;
    std::cout << "moa forward maxdiff=" << dmax << " auxdiff=" << daux
              << (okf ? "  PASS" : "  FAIL") << " | gradcheck maxrel=" << g
              << (okg ? "  PASS" : "  FAIL") << std::endl;
    return okf && okg;
}

// ---------------------------------------------------------------------------
// 2) per-head chunked ELU+1 linear attention
// ---------------------------------------------------------------------------
static bool test_linear_attn_heads()
{
    bool ok = true;
    const int B = 2, L = 6, H = 2, Dk = 3, Dv = 3;

    // (a) gradient check + causality
    {
        TT t;
        t.set("q", randt({(size_t)B * L, (size_t)H * Dk}, 0.9f));
        t.set("k", randt({(size_t)B * L, (size_t)H * Dk}, 0.9f));
        t.set("v", randt({(size_t)B * L, (size_t)H * Dv}, 0.9f));
        auto o = tp::flow::linear_attn_heads<TF>(t.var("q"), t.var("k"), t.var("v"), B, L, H, Dk, Dv, 3);
        t.set("c", randt({(size_t)B * L, (size_t)H * Dv}, 1.f));
        auto loss = o | tp::flow::mul("c") | tp::flow::sum_all();
        t.backward(loss.key());
        const double g = std::max({gcheck(t, "q", loss.key()), gcheck(t, "k", loss.key()),
                                   gcheck(t, "v", loss.key())});
        // causality: bump v at position 3 of sequence 0, rows < 3 must not move
        auto &V = t.tensor("v");
        const size_t row = (size_t)0 * L + 3;
        const std::vector<float> before(t.tensor(o.key()).raw_data(),
                                        t.tensor(o.key()).raw_data() + t.tensor(o.key()).size());
        for (int h = 0; h < H; ++h)
            for (int e = 0; e < Dv; ++e) V.raw_data()[row * H * Dv + (size_t)h * Dv + e] += 1.0f;
        t.forward();
        double future = 0.0;
        for (int s = 0; s < 3; ++s)
            for (int h = 0; h < H * Dv; ++h)
                future = std::max(future, (double)std::abs(before[(size_t)s * H * Dv + h] -
                                                           t.tensor(o.key()).raw_data()[(size_t)s * H * Dv + h]));
        const bool okc = future == 0.0;
        const bool okg = g < 3e-2;
        std::cout << "linear_attn_heads gradcheck maxrel=" << g << (okg ? "  PASS" : "  FAIL")
                  << " | causal=" << (okc ? "PASS" : "FAIL") << std::endl;
        ok &= okg && okc;
    }

    // (b) with Dk == 1 the (sum q)(sum k) intra-chunk denominator equals q.k, so
    //     the operator must reproduce the exact causal ELU+1 prefix attention.
    {
        const int L1 = 5;
        TT t;
        t.set("q", randt({(size_t)L1, (size_t)1}, 1.0f));
        t.set("k", randt({(size_t)L1, (size_t)1}, 1.0f));
        t.set("v", randt({(size_t)L1, (size_t)2}, 1.0f));
        auto o = tp::flow::linear_attn_heads<TF>(t.var("q"), t.var("k"), t.var("v"), 1, L1, 1, 1, 2, 2);
        const auto &Q = t.tensor("q"), &K = t.tensor("k"), &V = t.tensor("v");
        double dmax = 0.0;
        for (int s = 0; s < L1; ++s)
        {
            float num0 = 0.f, num1 = 0.f, den = 0.f;
            for (int tt = 0; tt <= s; ++tt)
            {
                const float qa = Q.raw_data()[s] > 0 ? Q.raw_data()[s] + 1.f : std::exp(Q.raw_data()[s]);
                const float ka = K.raw_data()[tt] > 0 ? K.raw_data()[tt] + 1.f : std::exp(K.raw_data()[tt]);
                const float a = qa * ka;
                num0 += a * V.raw_data()[(size_t)tt * 2];
                num1 += a * V.raw_data()[(size_t)tt * 2 + 1];
                den += a;
            }
            const float inv = 1.f / std::max(den, 1e-6f);
            dmax = std::max({dmax, (double)std::abs(num0 * inv - t.tensor(o.key()).raw_data()[(size_t)s * 2]),
                             (double)std::abs(num1 * inv - t.tensor(o.key()).raw_data()[(size_t)s * 2 + 1])});
        }
        const bool okd = dmax < 1e-6;
        std::cout << "linear_attn_heads exact-prefix (Dk=1) maxdiff=" << dmax
                  << (okd ? "  PASS" : "  FAIL") << std::endl;
        ok &= okd;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 3) router plumbing: summary / take_col / row_scale / scalar_scale / balance
// ---------------------------------------------------------------------------
static bool test_route_ops()
{
    bool ok = true;
    const int Bs = 3, L = 4, D = 5, NL = 4;

    // summary: mean over the sequence, and its backward
    {
        TT t;
        t.set("state", randt({(size_t)Bs * L, (size_t)D}, 1.f));
        auto s = tp::flow::summary<TF>(t.var("state"), Bs, L, true);
        auto loss = s | tp::flow::sum_all();
        const auto &st = t.tensor("state");
        double dmax = 0.0;
        for (int b = 0; b < Bs; ++b)
            for (int d = 0; d < D; ++d)
            {
                float acc = 0.f;
                for (int l = 0; l < L; ++l) acc += st.raw_data()[((size_t)b * L + l) * D + d];
                dmax = std::max(dmax, (double)std::abs(acc / L - t.tensor(s.key()).raw_data()[(size_t)b * D + d]));
            }
        t.backward(loss.key());
        const bool okb = std::abs(t.grad("state").raw_data()[0] - 1.f / L) < 1e-6f;
        std::cout << "summary mean maxdiff=" << dmax << " dstate=" << t.grad("state").raw_data()[0]
                  << ((dmax < 1e-6 && okb) ? "  PASS" : "  FAIL") << std::endl;
        ok &= (dmax < 1e-6 && okb);
    }

    // take_col / row_scale / scalar_scale / router_balance gradient checks
    {
        TT t;
        t.set("s", randt({(size_t)Bs, (size_t)NL}, 1.f));
        t.set("state", randt({(size_t)Bs * L, (size_t)D}, 1.f));
        t.set("g", randt({(size_t)Bs * L}, 0.5f));
        t.set("sc", TensorN::Tensor<TF>({1}, {0.75f}));
        auto w = tp::flow::take_col<TF>(t.var("s"), {2, 0, 3});
        auto gs = tp::flow::row_scale<TF>(t.var("state"), t.var("g"));
        auto ss = tp::flow::scalar_scale<TF>(t.var("state"), t.var("sc"));
        std::vector<float> target{0.5f, 0.5f, 0.f, 0.f}, hw{1.2f, 1.1f, 1.f, 1.f};
        auto bal = tp::flow::router_balance<TF>(t.var("s"), target, hw, 4.f);
        // balance value: 4 * sum_j hw_j (mean_b s[b,j] - target_j)^2
        double ref = 0.0;
        for (int j = 0; j < NL; ++j)
        {
            double mean = 0.0;
            for (int b = 0; b < Bs; ++b) mean += t.tensor("s").raw_data()[(size_t)b * NL + j];
            mean /= Bs;
            ref += (double)hw[(size_t)j] * (mean - (double)target[(size_t)j]) * (mean - (double)target[(size_t)j]);
        }
        ref *= 4.0;
        const double dval = std::abs(ref - t.tensor(bal.key()).raw_data()[0]);
        auto loss = (((w | tp::flow::sum_all()) | tp::flow::add((gs | tp::flow::sum_all()).key())) |
                     tp::flow::add((ss | tp::flow::sum_all()).key())) |
                    tp::flow::add(bal.key());
        t.set_backward_config(tp::BackwardConfig{});
        t.backward(loss.key());
        const double g = std::max({gcheck(t, "s", loss.key()), gcheck(t, "state", loss.key()),
                                   gcheck(t, "g", loss.key()), gcheck(t, "sc", loss.key())});
        const bool okv = dval < 1e-6, okg = g < 3e-2;
        std::cout << "route ops balance maxdiff=" << dval << (okv ? "  PASS" : "  FAIL")
                  << " | gradcheck maxrel=" << g << (okg ? "  PASS" : "  FAIL") << std::endl;
        ok &= okv && okg;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 4) FCDA: the recurrence the MetaModel attention branch is built on, plus the
//    head-layout / unit-norm / erase-gate ops it needs.
// ---------------------------------------------------------------------------
static bool test_fcda()
{
    bool ok = true;
    const int B = 1, L = 4, H = 2, Dh = 3, G = 1;
    const int R = B * L;
    // FCDA consumes head-major tensors: [B*H, L, D] (= heads_split output).
    auto sp = [&](tp::Var<TF> v, int d) {
        return tp::flow::heads_split<TF>(v, B, L, H, d);
    };

    // (a) first-token closed form: S_1 = kappa u^T (pred = er = 0), so
    //     o = (q . kappa) * u with u = w + gamma*s*v.
    {
        TT t;
        t.set("q", randt({(size_t)R, (size_t)H * Dh}, 0.7f));
        t.set("k", randt({(size_t)R, (size_t)H * Dh}, 0.7f));
        t.set("v", randt({(size_t)R, (size_t)H * Dh}, 0.7f));
        t.set("b", randt({(size_t)R, (size_t)H * Dh}, 0.2f));
        t.set("w", randt({(size_t)R, (size_t)H * Dh}, 0.5f));
        t.set("al", randt({(size_t)R, (size_t)H * Dh}, 0.5f));
        t.set("s", randt({(size_t)R, (size_t)H * G}, 0.5f));
        t.set("ga", randt({(size_t)R, (size_t)H * 1}, 0.5f));
        auto o = tp::flow::fcda<TF>(sp(t.var("q"), Dh), sp(t.var("k"), Dh), sp(t.var("v"), Dh),
                                    sp(t.var("b"), Dh), sp(t.var("w"), Dh), sp(t.var("al"), Dh),
                                    sp(t.var("s"), G), sp(t.var("ga"), 1), B, H, L, Dh, Dh, G);
        const auto &O = t.tensor(o.key());
        auto at = [&](const char *nm, int h, int d) {
            return t.tensor(nm).raw_data()[(size_t)h * Dh + d];
        };
        double dmax = 0.0;
        for (int h = 0; h < H; ++h)
        {
            float dot = 0.f;
            for (int d = 0; d < Dh; ++d) dot += at("q", h, d) * at("k", h, d);
            const float gam = t.tensor("ga").raw_data()[(size_t)h];
            for (int d = 0; d < Dh; ++d)
            {
                const float u = at("w", h, d) +
                                gam * t.tensor("s").raw_data()[(size_t)h * G] * at("v", h, d);
                dmax = std::max(dmax, (double)std::abs(dot * u -
                                                       O.raw_data()[(size_t)h * L * Dh + d]));
            }
        }
        const bool okf = dmax < 1e-6;
        std::cout << "fcda first-step closed form maxdiff=" << dmax
                  << (okf ? "  PASS" : "  FAIL") << std::endl;
        ok &= okf;
    }

    // (b) gradients of all eight inputs + causality
    {
        TT t;
        t.set("q", randt({(size_t)R, (size_t)H * Dh}, 0.9f));
        t.set("k", randt({(size_t)R, (size_t)H * Dh}, 0.9f));
        t.set("v", randt({(size_t)R, (size_t)H * Dh}, 0.9f));
        t.set("b", randt({(size_t)R, (size_t)H * Dh}, 0.3f));
        t.set("w", randt({(size_t)R, (size_t)H * Dh}, 0.6f));
        t.set("al", randt({(size_t)R, (size_t)H * Dh}, 0.6f));
        t.set("s", randt({(size_t)R, (size_t)H * G}, 0.6f));
        t.set("ga", randt({(size_t)R, (size_t)H * 1}, 0.6f));
        auto o = tp::flow::fcda<TF>(sp(t.var("q"), Dh), sp(t.var("k"), Dh), sp(t.var("v"), Dh),
                                    sp(t.var("b"), Dh), sp(t.var("w"), Dh), sp(t.var("al"), Dh),
                                    sp(t.var("s"), G), sp(t.var("ga"), 1), B, H, L, Dh, Dh, G);
        t.set("c", randt({(size_t)R, (size_t)H * Dh}, 1.f));
        auto loss = o | tp::flow::mul("c") | tp::flow::sum_all();
        t.backward(loss.key());
        const double g = std::max({gcheck(t, "q", loss.key()), gcheck(t, "k", loss.key()),
                                   gcheck(t, "v", loss.key()), gcheck(t, "b", loss.key()),
                                   gcheck(t, "w", loss.key()), gcheck(t, "al", loss.key()),
                                   gcheck(t, "s", loss.key()), gcheck(t, "ga", loss.key())});
        auto &V = t.tensor("v");
        std::vector<float> before(t.tensor(o.key()).raw_data(),
                                  t.tensor(o.key()).raw_data() + t.tensor(o.key()).size());
        V.raw_data()[(size_t)2 * H * Dh] += 1.f;   // token 2, head 0, channel 0
        t.forward();
        double future = 0.0;
        for (int h = 0; h < H; ++h)
            for (size_t i = 0; i < 2 * (size_t)Dh; ++i)
                future = std::max(future,
                                  (double)std::abs(before[(size_t)h * L * Dh + i] -
                                                   t.tensor(o.key()).raw_data()[(size_t)h * L * Dh + i]));
        const bool okg = g < 3e-2, okc = future == 0.0;
        std::cout << "fcda gradcheck maxrel=" << g << (okg ? "  PASS" : "  FAIL")
                  << " | causal=" << (okc ? "PASS" : "FAIL") << std::endl;
        ok &= okg && okc;
    }

    // (c) erase invariants (FCDA.md §2.2): b . kappa == min(beta, 1.96 - gain)
    //     and hence stays below the 1.96 budget even for large keys.
    {
        const int R2 = 3, H2 = 2, Dh2 = 4, G2 = 2;
        TT t;
        t.set("beta", TensorN::Tensor<TF>({(size_t)R2, (size_t)H2},
                                          {1.9f, 0.3f, 1.5f, 0.1f, 0.7f, 1.2f}));
        t.set("kap", randt({(size_t)R2 * H2, (size_t)Dh2}, 0.9f));   // head-major
        t.set("gam", TensorN::Tensor<TF>({(size_t)R2, (size_t)H2},
                                         std::vector<float>((size_t)R2 * H2, 0.9f)));
        t.set("s", TensorN::Tensor<TF>({(size_t)R2 * H2, (size_t)G2},
                                       std::vector<float>((size_t)R2 * H2 * G2, 1.f)));
        auto b = tp::flow::fcda_erase<TF>(t.var("beta"), t.var("kap"), t.var("gam"), t.var("s"),
                                          R2, H2, Dh2, G2);
        const auto &Bv = t.tensor(b.key());
        double worst = 0.0;
        for (int rh = 0; rh < R2 * H2; ++rh)
        {
            float dot = 0.f, n2 = 0.f;
            for (int d = 0; d < Dh2; ++d)
            {
                dot += Bv.raw_data()[(size_t)rh * Dh2 + d] *
                       t.tensor("kap").raw_data()[(size_t)rh * Dh2 + d];
                n2 += t.tensor("kap").raw_data()[(size_t)rh * Dh2 + d] *
                      t.tensor("kap").raw_data()[(size_t)rh * Dh2 + d];
            }
            // b = beta * kappa / (||kappa|| + eps), so b.kappa equals
            // beta * ||kappa||^2 / (||kappa|| + eps) <= beta (beta is the budget
            // along the unit key, see FCDA.md §2.2).
            const float beta_c = std::min(t.tensor("beta").raw_data()[rh],
                                          std::max(1.96f - 0.9f * n2, 0.f));
            const float nrm = std::sqrt(n2);
            const float want = beta_c * n2 / (nrm + 1e-6f);
            if (beta_c > 1.96f) worst = 1e9;
            worst = std::max(worst, (double)std::abs(dot - want));
        }
        const bool oke = worst < 1e-5;
        std::cout << "fcda erase b.kappa == min(beta, 1.96 - gain) maxdiff=" << worst
                  << (oke ? "  PASS" : "  FAIL") << std::endl;
        ok &= oke;
    }

    // (d) head-major <-> position-major round-trip and the per-head unit norm
    {
        const int B3 = 2, L3 = 3, H3 = 2, D3 = 3, R3 = B3 * L3;
        TT t;
        t.set("x", randt({(size_t)R3, (size_t)H3 * D3}, 0.8f));
        auto sp = tp::flow::heads_split<TF>(t.var("x"), B3, L3, H3, D3);
        auto mg = tp::flow::heads_merge<TF>(sp, B3, L3, H3, D3);
        double rt = 0.0;
        for (size_t i = 0; i < t.tensor("x").size(); ++i)
            rt = std::max(rt, (double)std::abs(t.tensor("x").raw_data()[i] -
                                               t.tensor(mg.key()).raw_data()[i]));
        auto un = tp::flow::unit_norm_heads<TF>(t.var("x"), H3, D3, 0.f);
        double nr = 0.0;
        for (int r = 0; r < R3 * H3; ++r)
        {
            float s2 = 0.f;
            for (int d = 0; d < D3; ++d)
            {
                const float v = t.tensor(un.key()).raw_data()[(size_t)r * D3 + d];
                s2 += v * v;
            }
            nr = std::max(nr, (double)std::abs(s2 - 1.f));
        }
        t.set("c", randt({(size_t)R3, (size_t)H3 * D3}, 1.f));
        auto loss = un | tp::flow::mul("c") | tp::flow::sum_all();
        t.forward();
        t.backward(loss.key());
        const double g = gcheck(t, "x", loss.key());
        const bool okr = rt < 1e-7, okn = nr < 1e-5, okg = g < 3e-2;
        std::cout << "heads split/merge roundtrip=" << rt << (okr ? "  PASS" : "  FAIL")
                  << " unit-norm ||y||^2-1=" << nr << (okn ? "  PASS" : "  FAIL")
                  << " gradcheck=" << g << (okg ? "  PASS" : "  FAIL") << std::endl;
        ok &= okr && okn && okg;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 5) composing module Tapes: naming scopes and merge()
// ---------------------------------------------------------------------------
static bool test_compose()
{
    bool ok = true;
    const int N = 5, D = 4, K = 6;
    auto X = randt({(size_t)N, (size_t)D}, 0.8f);
    auto W1 = randt({(size_t)K, (size_t)D}, 0.5f);
    auto b1 = randt({(size_t)K}, 0.1f);
    auto W2 = randt({(size_t)D, (size_t)K}, 0.5f);
    auto b2 = randt({(size_t)D}, 0.1f);

    auto C = randt({(size_t)N, (size_t)D}, 1.f);   // fixed loss weights

    // one "module": h = silu(x W1^T + b1) W2^T + b2, built three ways
    auto run = [&](int mode, TensorN::Tensor<TF> *y_out, std::string *ykey) {
        TT t;
        std::string grad_w1 = "W1";
        auto x = t.input("x", X.shallow_copy());
        std::string y;
        if (mode < 2)
        {
            t.set("W1", W1.shallow_copy());
            t.set("b1", b1.shallow_copy());
            t.set("W2", W2.shallow_copy());
            t.set("b2", b2.shallow_copy());
            if (mode == 0)
            {
                y = (x | tp::flow::linear("W1", "b1") | tp::flow::silu() |
                     tp::flow::linear("W2", "b2"))
                        .key();
            }
            else
            {
                TT::Scope sc(t, "mod");   // same graph, prefixed intermediates
                y = (x | tp::flow::linear("W1", "b1") | tp::flow::silu() |
                     tp::flow::linear("W2", "b2"))
                        .key();
            }
        }
        else
        {
            // build the module on its own Graph, then fold it into `t`
            TT sub;
            sub.set("W1", W1.shallow_copy());
            sub.set("b1", b1.shallow_copy());
            sub.set("W2", W2.shallow_copy());
            sub.set("b2", b2.shallow_copy());
            // parameters must be marked, exactly like Optimizer::add does, so the
            // merge copies their data instead of re-allocating them
            for (auto n : {"W1", "b1", "W2", "b2"}) sub.mark_param(n);
            auto xm = sub.input("x", X.shallow_copy());
            auto ym = xm | tp::flow::linear("W1", "b1") | tp::flow::silu() |
                      tp::flow::linear("W2", "b2");
            auto map = t.merge(sub, "mod", {{"x", x.key()}});
            y = map.at(ym.key());
            grad_w1 = "mod/W1";
        }
        grad_w1 = (mode == 2) ? "mod/W1" : "W1";
        t.set("c", C.shallow_copy());
        auto loss = t.var(y) | tp::flow::mul("c") | tp::flow::sum_all();
        t.backward(loss.key());
        if (y_out) *y_out = t.tensor(y).shallow_copy();
        if (ykey) *ykey = grad_w1;
        return std::make_pair(t.grad(grad_w1).raw_data()[0],
                              t.grad(mode == 2 ? "mod/b2" : "b2").raw_data()[0]);
    };

    TensorN::Tensor<TF> y0, y1, y2;
    std::string k0, k1, k2;
    auto g0 = run(0, &y0, &k0);
    auto g1 = run(1, &y1, &k1);
    auto g2 = run(2, &y2, &k2);
    const double dy01 = tp::util::max_abs_diff(y0, y1);
    const double dy02 = tp::util::max_abs_diff(y0, y2);
    const bool okv = dy01 < 1e-6 && dy02 < 1e-6;
    const bool okg = std::abs(g0.first - g1.first) < 1e-6 &&
                     std::abs(g0.first - g2.first) < 1e-6 &&
                     std::abs(g0.second - g1.second) < 1e-6 &&
                     std::abs(g0.second - g2.second) < 1e-6;
    std::cout << "module scope/merge: value |d| scope=" << dy01 << " merge=" << dy02
              << (okv ? "  PASS" : "  FAIL") << " | grad |d|="
              << std::abs(g0.first - g2.first) << (okg ? "  PASS" : "  FAIL") << std::endl;
    ok &= okv && okg;

    // the scope prefix really shows up in the intermediate names
    {
        TT t;
        auto x = t.input("x", X.shallow_copy());
        t.set("W1", W1.shallow_copy());
        t.set("b1", b1.shallow_copy());
        std::string inside;
        {
            TT::Scope sc(t, "mod");
            inside = t.scope_name();
            auto h = x | tp::flow::linear("W1", "b1");
            (void)h;
        }
        const bool okp = inside == "mod/" && t.scope_name().empty();
        std::cout << "module scope prefix='" << inside << "' restored='" << t.scope_name()
                  << "'" << (okp ? "  PASS" : "  FAIL") << std::endl;
        ok &= okp;
    }
    return ok;
}

int main()
{
    TT::set_cpu_threads(4);
    bool ok = true;
    ok &= test_moa();
    ok &= test_linear_attn_heads();
    ok &= test_route_ops();
    ok &= test_fcda();
    ok &= test_compose();
    std::cout << (ok ? "ALL PASS" : "SOME FAIL") << std::endl;
    return ok ? 0 : 1;
}
