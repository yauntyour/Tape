#ifndef __TAPE_OPS_DELTA_H__
#define __TAPE_OPS_DELTA_H__
// Well-known linear-attention recurrences (forward + analytic backward).
//
// Unified gated-delta rule  (GLA / Retention / DeltaNet / GDN / KDA):
//
//   P_t   = diag(alpha_t) S_{t-1}
//   pred_t= k_t^T P_t
//   z_t   = u_t - beta_t * pred_t          (u_t = v_t for GLA, beta_t v_t for delta)
//   S_t   = P_t + k_t ⊗ z_t
//   o_t   = q_t^T S_t
//
//   * GLA / Retention : no beta (u=v, no erase)
//   * DeltaNet        : alpha = 1, beta scalar
//   * GDN             : scalar alpha, beta scalar
//   * KDA (Kimi)      : per-channel alpha (diag decay), beta scalar
//
// Flow-Controlled Delta Attention (MetaModel FCDA):
//
//   pred_t = k_t^T (alpha_t ⊙ S_{t-1})        er_t = b_t^T (alpha_t ⊙ S_{t-1})
//   u_t    = w_t + gamma_t * s_{g,t} * (v_t - pred_t)
//   S_t    = alpha_t ⊙ S_{t-1} + k_t ⊗ (u_t - er_t)
//   o_t    = q_t^T S_t
//
// Layout: BHLD ([B,H,L,D]). Forward state snapshots S_{t-1} are cached for the
// backward scan (O(B*H*L*Dk*Dv); a chunked/recompute variant can replace it).
#include "ops.hpp"

namespace Tape
{
    namespace gd
    {
        struct gd_cfg
        {
            int B = 1, H = 1, L = 1, Dk = 1, Dv = 1;
            bool has_beta = false;
            bool const_alpha = false;
            float alpha_const = 1.f;
        };
        template <typename T>
        struct gd_state
        {
            gd_cfg cfg;
            bool alpha_vec = false;      // detected from alpha tensor size
            TensorN::Tensor<T> states;   // [B*H, L, Dk, Dv]  S_{t-1} snapshots
            // Per-thread working set (see gd_fw): sized omp_team_size() * per so
            // the recurrence never allocates per head or per timestep.
            std::vector<float> scratch;
            gd_state() : states(std::vector<size_t>{0}) {}
            void adopt(const gd_state &fresh)
            {
                cfg = fresh.cfg;
                alpha_vec = fresh.alpha_vec;
            }
        };

        template <typename T>
        void gd_fw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<gd_state<T>>>(*c.cache);
            const gd_cfg &cfg = st->cfg;
            const int R = cfg.B * cfg.H, L = cfg.L, Dk = cfg.Dk, Dv = cfg.Dv;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            int idx = 3;
            const T *pa = nullptr;
            bool avec = false;
            if (!cfg.const_alpha)
            {
                const size_t asz = c.in[idx]->size();
                const size_t base = (size_t)R * L;
                if (asz == base)
                    avec = false;
                else if (asz == base * (size_t)Dk)
                    avec = true;
                else
                    tape_fail("gated_delta: alpha must be [B,H,L,1] or [B,H,L,Dk]");
                pa = c.in[idx++]->raw_data();
            }
            const T *pb = nullptr;
            if (cfg.has_beta)
            {
                if (c.in[idx]->size() != (size_t)R * L)
                    tape_fail("gated_delta: beta must be [B,H,L,1]");
                pb = c.in[idx++]->raw_data();
            }

            auto &o = *c.out[0];
            out_like(o, {(size_t)cfg.B, (size_t)cfg.H, (size_t)L, (size_t)Dv});
            T *po = o.raw_data();
            out_like(st->states, {(size_t)R, (size_t)L, (size_t)Dk, (size_t)Dv});
            T *stt = st->states.raw_data();
            st->alpha_vec = avec;

            // Per-thread scratch: S, P, z, pr -- one buffer per call instead of
            // four heap allocations per head.
            const size_t per = 2 * (size_t)Dk * Dv + 2 * (size_t)Dv;
            float *scr = scratch_of(st->scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < R; ++r)
            {
                float *base = scr + (size_t)omp_tid() * per;
                float *S = base, *P = S + (size_t)Dk * Dv, *z = P + (size_t)Dk * Dv,
                      *pr = z + Dv;
                std::fill(S, S + (size_t)Dk * Dv, 0.f);
                for (int t = 0; t < L; ++t)
                {
                    const long long rt = (long long)r * L + t;
                    T *sp = stt + rt * Dk * Dv;
                    for (int i = 0; i < Dk * Dv; ++i) sp[i] = from_num<T>(S[i]);

                    const T *qp = q + rt * Dk;
                    const T *kp = k + rt * Dk;
                    const T *vp = v + rt * Dv;
                    float as = cfg.const_alpha ? cfg.alpha_const : num(pa[avec ? rt * Dk : rt]);
                    float beta = cfg.has_beta ? num(pb[rt]) : 0.f;

                    for (int d = 0; d < Dk; ++d)
                    {
                        float a = avec ? num(pa[rt * Dk + d]) : as;
                        if (cfg.const_alpha) a = cfg.alpha_const;
                        for (int e = 0; e < Dv; ++e)
                            P[d * Dv + e] = a * S[d * Dv + e];
                    }
                    if (cfg.has_beta)
                    {
                        for (int e = 0; e < Dv; ++e)
                        {
                            float acc = 0.f;
                            for (int d = 0; d < Dk; ++d) acc += num(kp[d]) * P[d * Dv + e];
                            pr[e] = acc;
                        }
                    }
                    for (int e = 0; e < Dv; ++e)
                    {
                        float u = cfg.has_beta ? beta * num(vp[e]) : num(vp[e]);
                        z[e] = u - (cfg.has_beta ? beta * pr[e] : 0.f);
                    }
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            S[d * Dv + e] = P[d * Dv + e] + num(kp[d]) * z[e];
                    T *op = po + rt * Dv;
                    for (int e = 0; e < Dv; ++e)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < Dk; ++d) acc += num(qp[d]) * S[d * Dv + e];
                        op[e] = from_num<T>(acc);
                    }
                }
            }
        }

        template <typename T>
        void gd_bw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<gd_state<T>>>(*c.cache);
            const gd_cfg &cfg = st->cfg;
            const int R = cfg.B * cfg.H, L = cfg.L, Dk = cfg.Dk, Dv = cfg.Dv;
            const bool avec = st->alpha_vec;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            int idx = 3;
            const T *pa = nullptr;
            if (!cfg.const_alpha) pa = c.in[idx++]->raw_data();
            const T *pb = cfg.has_beta ? c.in[idx++]->raw_data() : nullptr;
            const T *pdo = c.gout[0]->raw_data();
            const T *stt = st->states.raw_data();

            T *dq = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dk = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dv = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            T *da = (!cfg.const_alpha && c.gin.size() > 3 && c.gin[3]) ? c.gin[3]->raw_data() : nullptr;
            T *db = (cfg.has_beta && c.gin.size() > (size_t)(cfg.const_alpha ? 3 : 4) &&
                     c.gin[cfg.const_alpha ? 3 : 4])
                        ? c.gin[cfg.const_alpha ? 3 : 4]->raw_data()
                        : nullptr;

            // Per-thread scratch (G, P, dP, z, pr, dz, dr, dbk): one buffer per
            // call instead of an allocation per head and per timestep.
            const size_t per = 3 * (size_t)Dk * Dv + 4 * (size_t)Dv + (size_t)Dk;
            float *scr = scratch_of(st->scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < R; ++r)
            {
                float *base = scr + (size_t)omp_tid() * per;
                float *G = base, *P = G + (size_t)Dk * Dv, *dP = P + (size_t)Dk * Dv;
                float *z = dP + (size_t)Dk * Dv, *pr = z + Dv;
                float *dz = pr + Dv, *dr = dz + Dv, *dbk = dr + Dv;
                std::fill(G, G + (size_t)Dk * Dv, 0.f);                for (int t = L - 1; t >= 0; --t)
                {
                    const long long rt = (long long)r * L + t;
                    const T *sp = stt + rt * Dk * Dv;
                    const T *qp = q + rt * Dk;
                    const T *kp = k + rt * Dk;
                    const T *vp = v + rt * Dv;
                    const T *dop = pdo + rt * Dv;
                    float as = cfg.const_alpha ? cfg.alpha_const : num(pa[avec ? rt * Dk : rt]);
                    float beta = cfg.has_beta ? num(pb[rt]) : 0.f;

                    // recompute P, pred, z from S_{t-1}
                    for (int d = 0; d < Dk; ++d)
                    {
                        float a = cfg.const_alpha ? cfg.alpha_const : (avec ? num(pa[rt * Dk + d]) : as);
                        for (int e = 0; e < Dv; ++e)
                            P[d * Dv + e] = a * num(sp[d * Dv + e]);
                    }
                    if (cfg.has_beta)
                        for (int e = 0; e < Dv; ++e)
                        {
                            float acc = 0.f;
                            for (int d = 0; d < Dk; ++d) acc += num(kp[d]) * P[d * Dv + e];
                            pr[e] = acc;
                        }
                    for (int e = 0; e < Dv; ++e)
                    {
                        float u = cfg.has_beta ? beta * num(vp[e]) : num(vp[e]);
                        z[e] = u - (cfg.has_beta ? beta * pr[e] : 0.f);
                    }

                    // o_t = q_t^T S_t  (S_t = P + k⊗z)
                    for (int d = 0; d < Dk; ++d)
                    {
                        if (dq)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e)
                            {
                                float stv = P[d * Dv + e] + num(kp[d]) * z[e];
                                acc += stv * num(dop[e]);
                            }
                            dq[rt * Dk + d] = from_num<T>(num(dq[rt * Dk + d]) + acc);
                        }
                        for (int e = 0; e < Dv; ++e)
                            G[d * Dv + e] += num(qp[d]) * num(dop[e]);
                    }

                    // S_t = P + k⊗z
                    for (int i = 0; i < Dk * Dv; ++i) dP[i] = G[i];
                    std::fill(dz, dz + Dv, 0.f);
                    for (int e = 0; e < Dv; ++e)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < Dk; ++d) acc += num(kp[d]) * G[d * Dv + e];
                        dz[e] = acc;
                    }
                    if (dk)
                        for (int d = 0; d < Dk; ++d)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += G[d * Dv + e] * z[e];
                            dk[rt * Dk + d] = from_num<T>(num(dk[rt * Dk + d]) + acc);
                        }

                    // z = u - r
                    const float* du = dz;
                    for (int e = 0; e < Dv; ++e) dr[e] = -dz[e];

                    // u
                    if (cfg.has_beta)
                    {
                        if (dv)
                            for (int e = 0; e < Dv; ++e)
                                dv[rt * Dv + e] = from_num<T>(num(dv[rt * Dv + e]) + beta * du[e]);
                        if (db)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += num(vp[e]) * du[e];
                            db[rt] = from_num<T>(num(db[rt]) + acc);
                        }
                    }
                    else if (dv)
                    {
                        for (int e = 0; e < Dv; ++e)
                            dv[rt * Dv + e] = from_num<T>(num(dv[rt * Dv + e]) + du[e]);
                    }

                    // r = beta * k^T P
                    if (cfg.has_beta)
                    {
                        std::fill(dbk, dbk + Dk, 0.f);
                        for (int d = 0; d < Dk; ++d)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += P[d * Dv + e] * dr[e];
                            dbk[d] = acc;
                        }
                        if (dk)
                            for (int d = 0; d < Dk; ++d)
                                dk[rt * Dk + d] = from_num<T>(num(dk[rt * Dk + d]) + beta * dbk[d]);
                        if (db)
                        {
                            float acc = 0.f;
                            for (int d = 0; d < Dk; ++d) acc += num(kp[d]) * dbk[d];
                            db[rt] = from_num<T>(num(db[rt]) + acc);
                        }
                        for (int d = 0; d < Dk; ++d)
                            for (int e = 0; e < Dv; ++e)
                                dP[d * Dv + e] += beta * num(kp[d]) * dr[e];
                    }

                    // P = diag(alpha) S_{t-1}
                    for (int d = 0; d < Dk; ++d)
                    {
                        float a = cfg.const_alpha ? cfg.alpha_const : (avec ? num(pa[rt * Dk + d]) : as);
                        float daacc = 0.f;
                        for (int e = 0; e < Dv; ++e)
                        {
                            daacc += dP[d * Dv + e] * num(sp[d * Dv + e]);
                            G[d * Dv + e] = a * dP[d * Dv + e];
                        }
                        if (da)
                        {
                            if (avec)
                                da[rt * Dk + d] = from_num<T>(num(da[rt * Dk + d]) + daacc);
                            else
                                da[rt] = from_num<T>(num(da[rt]) + daacc);
                        }
                    }
                }
            }
        }

        // ------------------- FCDA (MetaModel flow-controlled) ---------------
        struct fcda_cfg
        {
            int B = 1, H = 1, L = 1, Dk = 1, Dv = 1, G = 1;
            int s_idx = 1;  // output slot carrying S_L (-1: none)
            int u_idx = -1; // output slot carrying the per-token u_t (-1: none)
        };
        template <typename T>
        struct fcda_state
        {
            fcda_cfg cfg;
            TensorN::Tensor<T> states; // [B*H, L, Dk, Dv]
            // Per-thread working set (see fcda_fw/fcda_bw).
            std::vector<float> scratch;
            fcda_state() : states(std::vector<size_t>{0}) {}
            void adopt(const fcda_state &fresh) { cfg = fresh.cfg; }
        };

        inline int group_of(int e, int Dv, int G) { return e * G / Dv; }

        template <typename T>
        void fcda_fw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<fcda_state<T>>>(*c.cache);
            const fcda_cfg &cf = st->cfg;
            const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            const T *b = c.in[3]->raw_data();
            const T *w = c.in[4]->raw_data();
            const T *al = c.in[5]->raw_data();
            const T *s = c.in[6]->raw_data();
            const T *ga = c.in[7]->raw_data();
            auto &o = *c.out[0];
            out_like(o, {(size_t)cf.B, (size_t)cf.H, (size_t)L, (size_t)Dv});
            T *po = o.raw_data();
            out_like(st->states, {(size_t)R, (size_t)L, (size_t)Dk, (size_t)Dv});
            T *stt = st->states.raw_data();
            // Optional outputs: the state after the last token (`s_idx`, so a
            // prefill pass can hand it to the incremental decoder) and the
            // per-token write value u_t (`u_idx`: the rank-1 factor of
            // W_t = kappa_t u_t^T that HippoReplay stores).
            T *pso = nullptr;
            if (cf.s_idx >= 0 && (size_t)cf.s_idx < c.out.size() && c.out[(size_t)cf.s_idx])
            {
                out_like(*c.out[(size_t)cf.s_idx], {(size_t)R, (size_t)Dk, (size_t)Dv});
                pso = c.out[(size_t)cf.s_idx]->raw_data();
            }
            T *puo = nullptr;
            if (cf.u_idx >= 0 && (size_t)cf.u_idx < c.out.size() && c.out[(size_t)cf.u_idx])
            {
                out_like(*c.out[(size_t)cf.u_idx], {(size_t)R, (size_t)L, (size_t)Dv});
                puo = c.out[(size_t)cf.u_idx]->raw_data();
            }

            // Per-thread scratch (S, P, pred, er, z).
            const size_t per = 2 * (size_t)Dk * Dv + 3 * (size_t)Dv;
            float *scr = scratch_of(st->scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < R; ++r)
            {
                float *base = scr + (size_t)omp_tid() * per;
                float *S = base, *P = S + (size_t)Dk * Dv, *pred = P + (size_t)Dk * Dv,
                      *er = pred + Dv, *z = er + Dv;
                std::fill(S, S + (size_t)Dk * Dv, 0.f);
                for (int t = 0; t < L; ++t)
                {
                    const long long rt = (long long)r * L + t;
                    for (int i = 0; i < Dk * Dv; ++i) stt[rt * Dk * Dv + i] = from_num<T>(S[i]);
                    const T *qp = q + rt * Dk, *kp = k + rt * Dk, *bp = b + rt * Dk;
                    const T *vp = v + rt * Dv, *wp = w + rt * Dv;
                    const T *ap = al + rt * Dk, *sp = s + rt * G;
                    float gamma = num(ga[rt]);
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            P[d * Dv + e] = num(ap[d]) * S[d * Dv + e];
                    for (int e = 0; e < Dv; ++e) pred[e] = er[e] = 0.f;
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                        {
                            pred[e] += num(kp[d]) * P[d * Dv + e];
                            er[e] += num(bp[d]) * P[d * Dv + e];
                        }
                    for (int e = 0; e < Dv; ++e)
                    {
                        float u = num(wp[e]) + gamma * num(sp[group_of(e, Dv, G)]) * (num(vp[e]) - pred[e]);
                        if (puo) puo[rt * Dv + e] = from_num<T>(u);
                        z[e] = u - er[e];
                    }
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            S[d * Dv + e] = P[d * Dv + e] + num(kp[d]) * z[e];
                    T *op = po + rt * Dv;
                    for (int e = 0; e < Dv; ++e)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < Dk; ++d) acc += num(qp[d]) * S[d * Dv + e];
                        op[e] = from_num<T>(acc);
                    }
                }
                if (pso)
                    for (int i = 0; i < Dk * Dv; ++i)
                        pso[(size_t)r * Dk * Dv + i] = from_num<T>(S[i]);
            }
        }

        template <typename T>
        void fcda_bw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<fcda_state<T>>>(*c.cache);
            const fcda_cfg &cf = st->cfg;
            const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, NG = cf.G;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            const T *b = c.in[3]->raw_data();
            const T *w = c.in[4]->raw_data();
            const T *al = c.in[5]->raw_data();
            const T *s = c.in[6]->raw_data();
            const T *ga = c.in[7]->raw_data();
            const T *pdo = c.gout[0]->raw_data();
            const T *stt = st->states.raw_data();

            T *dq = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dk = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dv = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            T *db = (c.gin.size() > 3 && c.gin[3]) ? c.gin[3]->raw_data() : nullptr;
            T *dw = (c.gin.size() > 4 && c.gin[4]) ? c.gin[4]->raw_data() : nullptr;
            T *dal = (c.gin.size() > 5 && c.gin[5]) ? c.gin[5]->raw_data() : nullptr;
            T *ds = (c.gin.size() > 6 && c.gin[6]) ? c.gin[6]->raw_data() : nullptr;
            T *dga = (c.gin.size() > 7 && c.gin[7]) ? c.gin[7]->raw_data() : nullptr;

            // Per-thread scratch (Adj, P, dP, pred, er, z, dz, du, der, djs): one
            // buffer per call -- the backward used to allocate per head and, for
            // dz/du/der/djs, per timestep.
            const size_t per = 3 * (size_t)Dk * Dv + 7 * (size_t)Dv;
            float *scr = scratch_of(st->scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < R; ++r)
            {
                float *base = scr + (size_t)omp_tid() * per;
                float *Adj = base, *P = Adj + (size_t)Dk * Dv, *dP = P + (size_t)Dk * Dv;
                float *pred = dP + (size_t)Dk * Dv, *er = pred + Dv, *z = er + Dv;
                float *dz = z + Dv, *du = dz + Dv, *der = du + Dv, *djs = der + Dv;
                std::fill(Adj, Adj + (size_t)Dk * Dv, 0.f);
                for (int t = L - 1; t >= 0; --t)
                {
                    const long long rt = (long long)r * L + t;
                    const T *stp = stt + rt * Dk * Dv;
                    const T *qp = q + rt * Dk, *kp = k + rt * Dk, *bp = b + rt * Dk;
                    const T *vp = v + rt * Dv, *wp = w + rt * Dv;
                    const T *ap = al + rt * Dk;
                    const T *sp = s + rt * NG;
                    float gamma = num(ga[rt]);
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            P[d * Dv + e] = num(ap[d]) * num(stp[d * Dv + e]);
                    for (int e = 0; e < Dv; ++e) pred[e] = er[e] = 0.f;
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                        {
                            pred[e] += num(kp[d]) * P[d * Dv + e];
                            er[e] += num(bp[d]) * P[d * Dv + e];
                        }
                    for (int e = 0; e < Dv; ++e)
                    {
                        float u = num(wp[e]) + gamma * num(sp[group_of(e, Dv, NG)]) * (num(vp[e]) - pred[e]);
                        z[e] = u - er[e];
                    }
                    const T *dop = pdo + rt * Dv;

                    // o
                    for (int d = 0; d < Dk; ++d)
                    {
                        if (dq)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e)
                            {
                                float stv = P[d * Dv + e] + num(kp[d]) * z[e];
                                acc += stv * num(dop[e]);
                            }
                            dq[rt * Dk + d] = from_num<T>(num(dq[rt * Dk + d]) + acc);
                        }
                        for (int e = 0; e < Dv; ++e)
                            Adj[d * Dv + e] += num(qp[d]) * num(dop[e]);
                    }
                    // S = P + k⊗z
                    for (int i = 0; i < Dk * Dv; ++i) dP[i] = Adj[i];
                    for (int e = 0; e < Dv; ++e)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < Dk; ++d) acc += num(kp[d]) * Adj[d * Dv + e];
                        dz[e] = acc;
                    }
                    if (dk)
                        for (int d = 0; d < Dk; ++d)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * z[e];
                            dk[rt * Dk + d] = from_num<T>(num(dk[rt * Dk + d]) + acc);
                        }
                    // z = u - er
                    for (int e = 0; e < Dv; ++e) du[e] = dz[e];
                    for (int e = 0; e < Dv; ++e) der[e] = -dz[e];
                    // er = b^T P
                    if (db)
                        for (int d = 0; d < Dk; ++d)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += P[d * Dv + e] * der[e];
                            db[rt * Dk + d] = from_num<T>(num(db[rt * Dk + d]) + acc);
                        }
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            dP[d * Dv + e] += num(bp[d]) * der[e];

                    // u = w + gamma*s_g*(v-pred)
                    if (dw)
                        for (int e = 0; e < Dv; ++e)
                            dw[rt * Dv + e] = from_num<T>(num(dw[rt * Dv + e]) + du[e]);
                    for (int e = 0; e < Dv; ++e)
                        djs[e] = gamma * num(sp[group_of(e, Dv, NG)]) * du[e];
                    if (dga)
                    {
                        float acc = 0.f;
                        for (int e = 0; e < Dv; ++e)
                            acc += num(sp[group_of(e, Dv, NG)]) * (num(vp[e]) - pred[e]) * du[e];
                        dga[rt] = from_num<T>(num(dga[rt]) + acc);
                    }
                    if (ds)
                        for (int e = 0; e < Dv; ++e)
                        {
                            int g = group_of(e, Dv, NG);
                            float cc = gamma * (num(vp[e]) - pred[e]) * du[e];
                            ds[rt * NG + g] = from_num<T>(num(ds[rt * NG + g]) + cc);
                        }
                    if (dv)
                        for (int e = 0; e < Dv; ++e)
                            dv[rt * Dv + e] = from_num<T>(num(dv[rt * Dv + e]) + djs[e]);
                    // pred = k^T P
                    for (int d = 0; d < Dk; ++d)
                    {
                        if (dk)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += P[d * Dv + e] * (-djs[e]);
                            dk[rt * Dk + d] = from_num<T>(num(dk[rt * Dk + d]) + acc);
                        }
                        for (int e = 0; e < Dv; ++e)
                            dP[d * Dv + e] += num(kp[d]) * (-djs[e]);
                    }
                    // P = alpha ⊙ S_{t-1}
                    for (int d = 0; d < Dk; ++d)
                    {
                        float daacc = 0.f;
                        for (int e = 0; e < Dv; ++e)
                        {
                            daacc += dP[d * Dv + e] * num(stp[d * Dv + e]);
                            Adj[d * Dv + e] = num(ap[d]) * dP[d * Dv + e];
                        }
                        if (dal)
                            dal[rt * Dk + d] = from_num<T>(num(dal[rt * Dk + d]) + daacc);
                    }
                }
            }
        }
        // ------------------- FCDA erase direction (beta budget) --------------
        // Companion of fcda_fw: turns the erase logits into the direction b_t
        // and applies the write-gain cap on the erase strength:
        //   gain = gamma * max_g(s_g) * ||kappa||^2
        //   beta = min(beta0, max(1.96 - gain, 0))
        //   b    = beta * kappa / (||kappa|| + eps)
        // Layout: beta/gamma are per (token, head) [R, H], kappa [R, H*Dk],
        // s [R, H*G] with the G groups of head h contiguous.
        struct fcda_erase_cfg
        {
            int R = 1, H = 1, Dk = 1, G = 1;
            float eps = 1e-6f;
        };

        template <typename T>
        void fcda_erase_fw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<fcda_erase_cfg>(*c.cache);
            const T *bt = c.in[0]->raw_data();
            const T *kp = c.in[1]->raw_data();
            const T *ga = c.in[2]->raw_data();
            const T *sp = c.in[3]->raw_data();
            auto &bo = *c.out[0];
            out_like(bo, {(size_t)cf.R, (size_t)cf.H * cf.Dk});
            T *pb = bo.raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long rh = 0; rh < (long long)cf.R * cf.H; ++rh)
            {
                const int r = (int)(rh / cf.H), hh = (int)(rh % cf.H);
                (void)r;
                const size_t kb = (size_t)rh * cf.Dk;
                float n2 = 0.f;
                for (int d = 0; d < cf.Dk; ++d) n2 += num(kp[kb + d]) * num(kp[kb + d]);
                float smax = num(sp[(size_t)rh * cf.G]);
                for (int g = 1; g < cf.G; ++g) smax = std::max(smax, num(sp[(size_t)rh * cf.G + g]));
                const float gain = num(ga[rh]) * smax * n2;
                const float cap = std::max(1.96f - gain, 0.f);
                const float beta = std::min(num(bt[rh]), cap);
                const float inv = 1.f / (std::sqrt(n2) + cf.eps);
                for (int d = 0; d < cf.Dk; ++d)
                    pb[kb + d] = from_num<T>(beta * num(kp[kb + d]) * inv);
                (void)hh;
            }
        }

        // ------------------- FCDA incremental step -------------------------
        // One token of the same recurrence `fcda_fw` runs over a sequence, but
        // with the state carried across calls instead of restarting at zero:
        //
        //   P  = diag(alpha) S_in
        //   z  = w + gamma s (v - k^T P) - b^T P
        //   S  = P + k z^T                      -> S_out
        //   o  = q^T S
        //
        // This is the KV-cache analogue for a linear-attention layer: the
        // per-layer memory is one [Dk, Dv] matrix per head, independent of the
        // sequence length.  Layout: q,k,b,alpha [H,1,Dk]; v,w [H,1,Dv];
        // s [H,1,G]; gamma [H,1,1]; S_in/S_out [H,Dk,Dv]; o [H,1,Dv].
        struct fcda_step_cfg
        {
            int H = 1, Dk = 1, Dv = 1, G = 1;
            int u_idx = -1; // output slot carrying the per-token u_t (-1: none)
        };

        template <typename T>
        void fcda_step_fw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<fcda_step_cfg>(*c.cache);
            const int H = cf.H, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            const T *b = c.in[3]->raw_data();
            const T *w = c.in[4]->raw_data();
            const T *al = c.in[5]->raw_data();
            const T *sp = c.in[6]->raw_data();
            const T *ga = c.in[7]->raw_data();
            const T *sin = c.in[8]->raw_data();
            auto &o = *c.out[0];
            out_like(o, {(size_t)H, 1, (size_t)Dv});
            auto &so = *c.out[1];
            out_like(so, {(size_t)H, (size_t)Dk, (size_t)Dv});
            T *po = o.raw_data();
            T *ps = so.raw_data();
            // Optional extra output: the write value u_t (see fcda_fw).
            T *puo = nullptr;
            if (cf.u_idx >= 0 && (size_t)cf.u_idx < c.out.size() && c.out[(size_t)cf.u_idx])
            {
                out_like(*c.out[(size_t)cf.u_idx], {(size_t)H, 1, (size_t)Dv});
                puo = c.out[(size_t)cf.u_idx]->raw_data();
            }
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long h = 0; h < H; ++h)
            {
                const T *qp = q + h * Dk, *kp = k + h * Dk, *bp = b + h * Dk;
                const T *vp = v + h * Dv, *wp = w + h * Dv, *ap = al + h * Dk;
                const T *sg = sp + h * (long long)G;
                const float gamma = num(ga[h]);
                const T *sh = sin + (size_t)h * (size_t)Dk * (size_t)Dv;
                T *dst = ps + (size_t)h * (size_t)Dk * (size_t)Dv;
                std::vector<float> pred((size_t)Dv, 0.f), er((size_t)Dv, 0.f);
                for (int d = 0; d < Dk; ++d)
                {
                    const float a = num(ap[d]);
                    const float kd = num(kp[d]), bd = num(bp[d]);
                    for (int e = 0; e < Dv; ++e)
                    {
                        const float p = a * num(sh[(size_t)d * Dv + e]);
                        dst[(size_t)d * Dv + e] = from_num<T>(p);
                        pred[(size_t)e] += kd * p;
                        er[(size_t)e] += bd * p;
                    }
                }
                for (int e = 0; e < Dv; ++e)
                {
                    const float se = num(sg[group_of(e, Dv, G)]);
                    const float u = num(wp[e]) + gamma * se * (num(vp[e]) - pred[(size_t)e]);
                    if (puo) puo[(size_t)h * Dv + e] = from_num<T>(u);
                    const float z = u - er[(size_t)e];
                    for (int d = 0; d < Dk; ++d)
                        dst[(size_t)d * Dv + e] =
                            from_num<T>(num(dst[(size_t)d * Dv + e]) + num(kp[d]) * z);
                }
                for (int e = 0; e < Dv; ++e)
                {
                    float acc = 0.f;
                    for (int d = 0; d < Dk; ++d)
                        acc += num(qp[d]) * num(dst[(size_t)d * Dv + e]);
                    po[(size_t)h * Dv + e] = from_num<T>(acc);
                }
            }
        }

        // ------------------- FCDA chunk with carried state -------------------
        // One token-block of the FCDA recurrence with the state handed in and
        // out as real graph tensors, so chunked/streaming pretraining can carry
        // S_t across blocks without re-running the prefix:
        //
        //   S_0 = S_in
        //   P_t = diag(alpha_t) S_{t-1}
        //   z_t = w_t + gamma_t s_t (v_t - k_t^T P_t) - b_t^T P_t
        //   S_t = P_t + k_t z_t^T
        //   o_t = q_t^T S_t                       -> S_L = S_out
        //
        // Layout matches fcda_fw: q,k,b,alpha [B*H,L,Dk]; v,w [B*H,L,Dv];
        // s [B*H,L,G]; gamma [B*H,L,1]; S_in/S_out [B*H,Dk,Dv]; o [B*H,L,Dv].
        // Backward propagates into every block-local input AND into S_in, so a
        // block graph can be backpropagated on its own (the next block's graph
        // starts from the same S_out, which is the cache-refresh boundary).
        struct fcda_chunk_cfg
        {
            int B = 1, H = 1, L = 1, Dk = 1, Dv = 1, G = 1;
            int u_idx = -1; // output slot carrying the per-token u_t (-1: none)
        };
        template <typename T>
        struct fcda_chunk_state
        {
            fcda_chunk_cfg cfg;
            TensorN::Tensor<T> states; // [B*H, L, Dk, Dv] within the chunk
            std::vector<float> scratch;
            void adopt(const fcda_chunk_state &fresh) { cfg = fresh.cfg; }
        };

        template <typename T>
        void fcda_chunk_fw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<fcda_chunk_state<T>>>(*c.cache);
            const fcda_chunk_cfg &cf = st->cfg;
            const int B = cf.B, H = cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, G = cf.G;
            const int R = B * H;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            const T *b = c.in[3]->raw_data();
            const T *w = c.in[4]->raw_data();
            const T *al = c.in[5]->raw_data();
            const T *s = c.in[6]->raw_data();
            const T *ga = c.in[7]->raw_data();
            const T *sin = c.in[8]->raw_data();
            auto &o = *c.out[0];
            out_like(o, {(size_t)B, (size_t)H, (size_t)L, (size_t)Dv});
            T *po = o.raw_data();
            auto &so = *c.out[1];
            // Flat per-sequence slot: [B, H*Dk*Dv] so the streaming cache can
            // gather/scatter sequence rows when MoL routing splits a batch.
            out_like(so, {(size_t)B, (size_t)H * (size_t)Dk * (size_t)Dv});
            T *pso = so.raw_data();
            out_like(st->states, {(size_t)R, (size_t)L, (size_t)Dk, (size_t)Dv});
            T *stt = st->states.raw_data();
            // Optional extra output: the write value u_t (see fcda_fw).
            T *puo = nullptr;
            if (cf.u_idx >= 0 && (size_t)cf.u_idx < c.out.size() && c.out[(size_t)cf.u_idx])
            {
                out_like(*c.out[(size_t)cf.u_idx], {(size_t)R, (size_t)L, (size_t)Dv});
                puo = c.out[(size_t)cf.u_idx]->raw_data();
            }

            const size_t per = 2 * (size_t)Dk * Dv + 3 * (size_t)Dv;
            float *scr = scratch_of(st->scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < R; ++r)
            {
                float *base = scr + (size_t)omp_tid() * per;
                float *S = base, *P = S + (size_t)Dk * Dv, *pred = P + (size_t)Dk * Dv,
                      *er = pred + Dv, *z = er + Dv;
                const T *s0 = sin + (size_t)r * (size_t)Dk * (size_t)Dv;
                for (int i = 0; i < Dk * Dv; ++i) S[i] = num(s0[i]);
                for (int t = 0; t < L; ++t)
                {
                    const long long rt = (long long)r * L + t;
                    for (int i = 0; i < Dk * Dv; ++i) stt[rt * Dk * Dv + i] = from_num<T>(S[i]);
                    const T *qp = q + rt * Dk, *kp = k + rt * Dk, *bp = b + rt * Dk;
                    const T *vp = v + rt * Dv, *wp = w + rt * Dv;
                    const T *ap = al + rt * Dk, *sp = s + rt * G;
                    const float gamma = num(ga[rt]);
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            P[d * Dv + e] = num(ap[d]) * S[d * Dv + e];
                    for (int e = 0; e < Dv; ++e) pred[e] = er[e] = 0.f;
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                        {
                            pred[e] += num(kp[d]) * P[d * Dv + e];
                            er[e] += num(bp[d]) * P[d * Dv + e];
                        }
                    for (int e = 0; e < Dv; ++e)
                    {
                        const float u = num(wp[e]) + gamma * num(sp[group_of(e, Dv, G)]) *
                                                             (num(vp[e]) - pred[e]);
                        if (puo) puo[rt * Dv + e] = from_num<T>(u);
                        z[e] = u - er[e];
                    }
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            S[d * Dv + e] = P[d * Dv + e] + num(kp[d]) * z[e];
                    T *op = po + rt * Dv;
                    for (int e = 0; e < Dv; ++e)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < Dk; ++d) acc += num(qp[d]) * S[d * Dv + e];
                        op[e] = from_num<T>(acc);
                    }
                }
                T *sout = pso + (size_t)r * (size_t)Dk * (size_t)Dv;
                for (int i = 0; i < Dk * Dv; ++i) sout[i] = from_num<T>(S[i]);
            }
        }

        template <typename T>
        void fcda_chunk_bw(ExecContext<T> &c)
        {
            auto st = std::any_cast<std::shared_ptr<fcda_chunk_state<T>>>(*c.cache);
            const fcda_chunk_cfg &cf = st->cfg;
            const int R = cf.B * cf.H, L = cf.L, Dk = cf.Dk, Dv = cf.Dv, NG = cf.G;
            const T *q = c.in[0]->raw_data();
            const T *k = c.in[1]->raw_data();
            const T *v = c.in[2]->raw_data();
            const T *b = c.in[3]->raw_data();
            const T *w = c.in[4]->raw_data();
            const T *al = c.in[5]->raw_data();
            const T *s = c.in[6]->raw_data();
            const T *ga = c.in[7]->raw_data();
            const T *sin = c.in[8]->raw_data();
            const T *pdo = c.gout[0]->raw_data();

            T *dq = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dk = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dv = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            T *db = (c.gin.size() > 3 && c.gin[3]) ? c.gin[3]->raw_data() : nullptr;
            T *dw = (c.gin.size() > 4 && c.gin[4]) ? c.gin[4]->raw_data() : nullptr;
            T *dal = (c.gin.size() > 5 && c.gin[5]) ? c.gin[5]->raw_data() : nullptr;
            T *ds = (c.gin.size() > 6 && c.gin[6]) ? c.gin[6]->raw_data() : nullptr;
            T *dga = (c.gin.size() > 7 && c.gin[7]) ? c.gin[7]->raw_data() : nullptr;
            T *dsin = (c.gin.size() > 8 && c.gin[8]) ? c.gin[8]->raw_data() : nullptr;

            const size_t per = 3 * (size_t)Dk * Dv + 7 * (size_t)Dv;
            float *scr = scratch_of(st->scratch, (size_t)omp_team_size() * per);
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long r = 0; r < R; ++r)
            {
                float *base = scr + (size_t)omp_tid() * per;
                float *Adj = base, *P = Adj + (size_t)Dk * Dv, *dP = P + (size_t)Dk * Dv;
                float *pred = dP + (size_t)Dk * Dv, *er = pred + Dv, *z = er + Dv;
                float *dz = z + Dv, *du = dz + Dv, *der = du + Dv, *djs = der + Dv;
                const T *stt = st->states.raw_data();
                for (int i = 0; i < Dk * Dv; ++i) Adj[i] = 0.f;
                for (int t = L - 1; t >= 0; --t)
                {
                    const long long rt = (long long)r * L + t;
                    const T *stp = stt + rt * Dk * Dv;
                    const T *qp = q + rt * Dk, *kp = k + rt * Dk, *bp = b + rt * Dk;
                    const T *vp = v + rt * Dv, *wp = w + rt * Dv;
                    const T *ap = al + rt * Dk;
                    const T *sp = s + rt * NG;
                    const float gamma = num(ga[rt]);
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            P[d * Dv + e] = num(ap[d]) * num(stp[d * Dv + e]);
                    for (int e = 0; e < Dv; ++e) pred[e] = er[e] = 0.f;
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                        {
                            pred[e] += num(kp[d]) * P[d * Dv + e];
                            er[e] += num(bp[d]) * P[d * Dv + e];
                        }
                    for (int e = 0; e < Dv; ++e)
                    {
                        const float u = num(wp[e]) + gamma * num(sp[group_of(e, Dv, NG)]) *
                                                             (num(vp[e]) - pred[e]);
                        z[e] = u - er[e];
                    }
                    const T *dop = pdo + rt * Dv;
                    for (int d = 0; d < Dk; ++d)
                    {
                        if (dq)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e)
                            {
                                const float stv = P[d * Dv + e] + num(kp[d]) * z[e];
                                acc += stv * num(dop[e]);
                            }
                            dq[rt * Dk + d] = from_num<T>(num(dq[rt * Dk + d]) + acc);
                        }
                        for (int e = 0; e < Dv; ++e)
                            Adj[d * Dv + e] += num(qp[d]) * num(dop[e]);
                    }
                    for (int i = 0; i < Dk * Dv; ++i) dP[i] = Adj[i];
                    for (int e = 0; e < Dv; ++e)
                    {
                        float acc = 0.f;
                        for (int d = 0; d < Dk; ++d) acc += num(kp[d]) * Adj[d * Dv + e];
                        dz[e] = acc;
                    }
                    if (dk)
                        for (int d = 0; d < Dk; ++d)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += Adj[d * Dv + e] * z[e];
                            dk[rt * Dk + d] = from_num<T>(num(dk[rt * Dk + d]) + acc);
                        }
                    for (int e = 0; e < Dv; ++e) du[e] = dz[e];
                    for (int e = 0; e < Dv; ++e) der[e] = -dz[e];
                    if (db)
                        for (int d = 0; d < Dk; ++d)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += P[d * Dv + e] * der[e];
                            db[rt * Dk + d] = from_num<T>(num(db[rt * Dk + d]) + acc);
                        }
                    for (int d = 0; d < Dk; ++d)
                        for (int e = 0; e < Dv; ++e)
                            dP[d * Dv + e] += num(bp[d]) * der[e];
                    if (dw)
                        for (int e = 0; e < Dv; ++e)
                            dw[rt * Dv + e] = from_num<T>(num(dw[rt * Dv + e]) + du[e]);
                    for (int e = 0; e < Dv; ++e)
                        djs[e] = gamma * num(sp[group_of(e, Dv, NG)]) * du[e];
                    if (dga)
                    {
                        float acc = 0.f;
                        for (int e = 0; e < Dv; ++e)
                            acc += num(sp[group_of(e, Dv, NG)]) * (num(vp[e]) - pred[e]) * du[e];
                        dga[rt] = from_num<T>(num(dga[rt]) + acc);
                    }
                    if (ds)
                        for (int e = 0; e < Dv; ++e)
                        {
                            const int gg = group_of(e, Dv, NG);
                            const float cc = gamma * (num(vp[e]) - pred[e]) * du[e];
                            ds[rt * NG + gg] = from_num<T>(num(ds[rt * NG + gg]) + cc);
                        }
                    if (dv)
                        for (int e = 0; e < Dv; ++e)
                            dv[rt * Dv + e] = from_num<T>(num(dv[rt * Dv + e]) + djs[e]);
                    for (int d = 0; d < Dk; ++d)
                    {
                        if (dk)
                        {
                            float acc = 0.f;
                            for (int e = 0; e < Dv; ++e) acc += P[d * Dv + e] * (-djs[e]);
                            dk[rt * Dk + d] = from_num<T>(num(dk[rt * Dk + d]) + acc);
                        }
                        for (int e = 0; e < Dv; ++e)
                            dP[d * Dv + e] += num(kp[d]) * (-djs[e]);
                    }
                    for (int d = 0; d < Dk; ++d)
                    {
                        float daacc = 0.f;
                        for (int e = 0; e < Dv; ++e)
                        {
                            daacc += dP[d * Dv + e] * num(stp[d * Dv + e]);
                            Adj[d * Dv + e] = num(ap[d]) * dP[d * Dv + e];
                        }
                        if (dal)
                            dal[rt * Dk + d] = from_num<T>(num(dal[rt * Dk + d]) + daacc);
                    }
                }
                if (dsin)
                {
                    T *ds = dsin + (size_t)r * (size_t)Dk * (size_t)Dv;
                    for (int i = 0; i < Dk * Dv; ++i)
                        ds[i] = from_num<T>(num(ds[i]) + Adj[i]);
                }
            }
        }

        template <typename T>
        void fcda_erase_bw(ExecContext<T> &c)
        {
            auto cf = std::any_cast<fcda_erase_cfg>(*c.cache);
            const T *bt = c.in[0]->raw_data();
            const T *kp = c.in[1]->raw_data();
            const T *ga = c.in[2]->raw_data();
            const T *sp = c.in[3]->raw_data();
            const T *g = c.gout[0]->raw_data();
            T *dbt = (c.gin.size() > 0 && c.gin[0]) ? c.gin[0]->raw_data() : nullptr;
            T *dkp = (c.gin.size() > 1 && c.gin[1]) ? c.gin[1]->raw_data() : nullptr;
            T *dga = (c.gin.size() > 2 && c.gin[2]) ? c.gin[2]->raw_data() : nullptr;
            T *dsp = (c.gin.size() > 3 && c.gin[3]) ? c.gin[3]->raw_data() : nullptr;
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long rh = 0; rh < (long long)cf.R * cf.H; ++rh)
            {
                const size_t kb = (size_t)rh * cf.Dk;
                float n2 = 0.f;
                for (int d = 0; d < cf.Dk; ++d) n2 += num(kp[kb + d]) * num(kp[kb + d]);
                const float n = std::sqrt(n2);
                int amax = 0;
                float smax = num(sp[(size_t)rh * cf.G]);
                for (int gg = 1; gg < cf.G; ++gg)
                    if (num(sp[(size_t)rh * cf.G + (size_t)gg]) > smax)
                    {
                        smax = num(sp[(size_t)rh * cf.G + (size_t)gg]);
                        amax = gg;
                    }
                const float gain = num(ga[rh]) * smax * n2;
                const float cap = std::max(1.96f - gain, 0.f);
                const bool capped = num(bt[rh]) > cap;
                const bool cap_live = capped && (1.96f - gain) > 0.f;
                const float beta = capped ? cap : num(bt[rh]);
                const float inv = 1.f / (n + cf.eps);
                float kdotg = 0.f;
                for (int d = 0; d < cf.Dk; ++d) kdotg += num(g[kb + d]) * num(kp[kb + d]);
                // dL/dbeta_out = kappa . g / (||kappa|| + eps)
                const float dbeta = kdotg * inv;
                if (cap_live)
                {
                    // beta = 1.96 - gain, so dL/dgain = -dbeta
                    if (dga) dga[rh] = from_num<T>(num(dga[rh]) - dbeta * smax * n2);
                    if (dsp)
                    {
                        T *dst = dsp + (size_t)rh * cf.G + (size_t)amax;
                        *dst = from_num<T>(num(*dst) - dbeta * num(ga[rh]) * n2);
                    }
                }
                if (dbt) dbt[rh] = from_num<T>(num(dbt[rh]) + (capped ? 0.f : dbeta));
                if (dkp)
                {
                    const float c2 = n > 0.f ? kdotg / ((n + cf.eps) * (n + cf.eps) * n) : 0.f;
                    const float viagain = cap_live ? -dbeta * num(ga[rh]) * smax * 2.f : 0.f;
                    for (int d = 0; d < cf.Dk; ++d)
                    {
                        const float direct = beta * (num(g[kb + d]) * inv - c2 * num(kp[kb + d]));
                        dkp[kb + d] = from_num<T>(num(dkp[kb + d]) + direct +
                                                  viagain * num(kp[kb + d]));
                    }
                }
            }
        }
    } // namespace gd

    // ------------------------- factories ---------------------------------
    template <typename T>
    op<T> make_gla(std::string n, std::string q, std::string k, std::string v,
                   std::string alpha, std::string o, int B, int H, int L, int Dk, int Dv)
    {
        gd::gd_cfg cfg{B, H, L, Dk, Dv, false, false, 1.f};
        auto st = std::make_shared<gd::gd_state<T>>();
        st->cfg = cfg;
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v), std::move(alpha)},
                              {std::move(o)}, &gd::gd_fw<T>, &gd::gd_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::gd_state<T>>;
        return op_;
    }

    // Retention: scalar constant decay gamma applied every step.
    template <typename T>
    op<T> make_retention(std::string n, std::string q, std::string k, std::string v,
                         std::string o, int B, int H, int L, int Dk, int Dv, float gamma = 0.9f)
    {
        gd::gd_cfg cfg{B, H, L, Dk, Dv, false, true, gamma};
        auto st = std::make_shared<gd::gd_state<T>>();
        st->cfg = cfg;
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v)},
                              {std::move(o)}, &gd::gd_fw<T>, &gd::gd_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::gd_state<T>>;
        return op_;
    }

    // DeltaNet: S <- S + beta k (v - S^T k)^T
    template <typename T>
    op<T> make_deltanet(std::string n, std::string q, std::string k, std::string v,
                        std::string beta, std::string o, int B, int H, int L, int Dk, int Dv)
    {
        gd::gd_cfg cfg{B, H, L, Dk, Dv, true, true, 1.f};
        auto st = std::make_shared<gd::gd_state<T>>();
        st->cfg = cfg;
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v), std::move(beta)},
                              {std::move(o)}, &gd::gd_fw<T>, &gd::gd_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::gd_state<T>>;
        return op_;
    }

    // Gated DeltaNet: scalar alpha, beta scalar.
    template <typename T>
    op<T> make_gdn(std::string n, std::string q, std::string k, std::string v,
                   std::string alpha, std::string beta, std::string o,
                   int B, int H, int L, int Dk, int Dv)
    {
        gd::gd_cfg cfg{B, H, L, Dk, Dv, true, false, 1.f};
        auto st = std::make_shared<gd::gd_state<T>>();
        st->cfg = cfg;
        auto op_ = make_op<T>(std::move(n), {std::move(q), std::move(k), std::move(v),
                                             std::move(alpha), std::move(beta)},
                              {std::move(o)}, &gd::gd_fw<T>, &gd::gd_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::gd_state<T>>;
        return op_;
    }

    // Kimi Delta Attention: per-channel alpha (diag decay), beta scalar.
    template <typename T>
    op<T> make_kda(std::string n, std::string q, std::string k, std::string v,
                   std::string alpha, std::string beta, std::string o,
                   int B, int H, int L, int Dk, int Dv)
    {
        return make_gdn<T>(std::move(n), std::move(q), std::move(k), std::move(v),
                           std::move(alpha), std::move(beta), std::move(o), B, H, L, Dk, Dv);
    }

    // FCDA (MetaModel): inputs q,k,v,b,w,alpha,s,gamma -> o [, S_last] [, u]
    // `u_out` (optional) exports the per-token write value u_t, the rank-1
    // factor of W_t = kappa_t u_t^T that the HippoReplay table stores.
    template <typename T>
    op<T> make_fcda(std::string n, std::string q, std::string k, std::string v,
                    std::string b, std::string w, std::string alpha, std::string s,
                    std::string gamma, std::string o,
                    int B, int H, int L, int Dk, int Dv, int G = 1,
                    std::string u_out = {})
    {
        auto st = std::make_shared<gd::fcda_state<T>>();
        st->cfg = gd::fcda_cfg{B, H, L, Dk, Dv, G};
        st->cfg.s_idx = -1;
        st->cfg.u_idx = -1;
        std::vector<std::string> outs{std::move(o)};
        if (!u_out.empty())
        {
            st->cfg.u_idx = (int)outs.size();
            outs.push_back(std::move(u_out));
        }
        auto op_ = make_op<T>(std::move(n),
                              {std::move(q), std::move(k), std::move(v), std::move(b),
                               std::move(w), std::move(alpha), std::move(s), std::move(gamma)},
                              std::move(outs), &gd::fcda_fw<T>, &gd::fcda_bw<T>,
                              dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::fcda_state<T>>;
        op_.kind = "fcda";
        return op_;
    }

    // Same recurrence with the state after the last token exported as a second
    // output [B*H, Dk, Dv]: the prefill pass hands it to the incremental
    // decoder (make_fcda_step).
    template <typename T>
    op<T> make_fcda_state(std::string n, std::string q, std::string k, std::string v,
                          std::string b, std::string w, std::string alpha, std::string s,
                          std::string gamma, std::string o, std::string S_out,
                          int B, int H, int L, int Dk, int Dv, int G = 1,
                          std::string u_out = {})
    {
        auto st = std::make_shared<gd::fcda_state<T>>();
        st->cfg = gd::fcda_cfg{B, H, L, Dk, Dv, G};
        st->cfg.s_idx = 1;
        st->cfg.u_idx = -1;
        std::vector<std::string> outs{std::move(o), std::move(S_out)};
        if (!u_out.empty())
        {
            st->cfg.u_idx = (int)outs.size();
            outs.push_back(std::move(u_out));
        }
        auto op_ = make_op<T>(std::move(n),
                              {std::move(q), std::move(k), std::move(v), std::move(b),
                               std::move(w), std::move(alpha), std::move(s), std::move(gamma)},
                              std::move(outs), &gd::fcda_fw<T>, &gd::fcda_bw<T>,
                              dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::fcda_state<T>>;
        op_.kind = "fcda";
        return op_;
    }

    // FCDA incremental step (single token, carried state): KV-cache analogue
    // for linear attention.  Inputs q,k,v,b,w,alpha,s,gamma,S_in -> o, S_out.
    template <typename T>
    op<T> make_fcda_step(std::string n, std::string q, std::string k, std::string v,
                         std::string b, std::string w, std::string alpha, std::string s,
                         std::string gamma, std::string S_in, std::string o,
                         std::string S_out, int H, int Dk, int Dv, int G = 1,
                         std::string u_out = {})
    {
        gd::fcda_step_cfg cf{H, Dk, Dv, G};
        cf.u_idx = -1;
        std::vector<std::string> outs{std::move(o), std::move(S_out)};
        if (!u_out.empty())
        {
            cf.u_idx = (int)outs.size();
            outs.push_back(std::move(u_out));
        }
        auto op_ = make_op<T>(std::move(n),
                              {std::move(q), std::move(k), std::move(v), std::move(b),
                               std::move(w), std::move(alpha), std::move(s), std::move(gamma),
                               std::move(S_in)},
                              std::move(outs), &gd::fcda_step_fw<T>,
                              nullptr /* inference only */, dtype_t::Float32);
        op_.cache = cf;
        op_.kind = "fcda_step";
        return op_;
    }

    // FCDA token-block with carried recurrent state (streaming pretraining):
    // inputs q,k,v,b,w,alpha,s,gamma,S_in -> o, S_out [, u].  The state is a
    // real graph tensor, so S_in receives a gradient and the next block can
    // start from the same slot (cache refresh / truncated BPTT boundary).
    template <typename T>
    op<T> make_fcda_chunk(std::string n, std::string q, std::string k, std::string v,
                          std::string b, std::string w, std::string alpha, std::string s,
                          std::string gamma, std::string S_in, std::string o,
                          std::string S_out, int B, int H, int L, int Dk, int Dv, int G = 1,
                          std::string u_out = {})
    {
        auto st = std::make_shared<gd::fcda_chunk_state<T>>();
        st->cfg = gd::fcda_chunk_cfg{B, H, L, Dk, Dv, G};
        st->cfg.u_idx = -1;
        std::vector<std::string> outs{std::move(o), std::move(S_out)};
        if (!u_out.empty())
        {
            st->cfg.u_idx = (int)outs.size();
            outs.push_back(std::move(u_out));
        }
        auto op_ = make_op<T>(std::move(n),
                              {std::move(q), std::move(k), std::move(v), std::move(b),
                               std::move(w), std::move(alpha), std::move(s), std::move(gamma),
                               std::move(S_in)},
                              std::move(outs), &gd::fcda_chunk_fw<T>,
                              &gd::fcda_chunk_bw<T>, dtype_t::Float32);
        op_.cache = st;
        op_.adopt = &adopt_ptr_state<gd::fcda_chunk_state<T>>;
        op_.kind = "fcda_chunk"; // CPU-fallback operator (not a CUDA kernel)
        return op_;
    }

    // FCDA erase direction, i.e. the "beta budget" half of the gate construction
    // (see gd::fcda_fw for the recurrence it feeds):
    //
    //   n2    = ||kappa||^2                      (per token, per head)
    //   gain  = gamma * max_g(s_g) * n2          (write feedback on the state)
    //   beta  = min(beta0, clamp(1.96 - gain, 0))
    //   b     = beta * kappa / (||kappa|| + eps)
    //
    // `b` is parallel to `kappa` on purpose: the one-step multiplier along
    // kappa becomes 1 - (beta + gamma*s*||kappa||^2) in (-1, 1), which is what
    // keeps the recurrence non-expansive.  Inputs are per head already
    // (beta[R,H], kappa[R,H*Dk], gamma[R,H], s[R,H*G]).
    template <typename T>
    op<T> make_fcda_erase(std::string n, std::string beta, std::string kappa,
                          std::string gamma, std::string s, std::string b,
                          int R, int H, int Dk, int G = 1, float eps = 1e-6f)
    {
        auto o = make_op<T>(std::move(n),
                            {std::move(beta), std::move(kappa), std::move(gamma), std::move(s)},
                            {std::move(b)}, &gd::fcda_erase_fw<T>, &gd::fcda_erase_bw<T>,
                            dtype_t::Float32);
        o.cache = gd::fcda_erase_cfg{R, H, Dk, G, eps};
        o.kind = "fcda_erase";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_DELTA_H__
