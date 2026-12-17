#ifndef __TAPE_OPS_MATMUL_H__
#define __TAPE_OPS_MATMUL_H__
// Dense algebra: matmul [M,K]x[K,N], linear x·Wᵀ+b (PyTorch [out,in] weight),
// broadcast bias add, and arbitrary permutation (transpose).
//
// Sources: CXX-GPT `Linear` (fwd/bwd), CXX-Model-Inference gemm_nt / gemv,
// MetaModel `op_linear` (y=x·Wᵀ+b, dx=dy·W, dW=dyᵀ·x, db=Σrows).
//
// FP32 GEMMs go through OpenBLAS when it is available (the library's runtime
// dispatcher beats a hand-written kernel on every shape of interest); the
// self-contained blocked kernels below remain the portable fallback, used
// automatically inside dataflow workers where nesting into a foreign OpenMP
// pool is unsafe.
#include "ops.hpp"
#include <cstdlib>
#include <mutex>

#ifndef TAPE_HAS_OPENBLAS
#if __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#define TAPE_HAS_OPENBLAS 1
#elif __has_include(<cblas.h>)
#include <cblas.h>
#define TAPE_HAS_OPENBLAS 1
#else
#define TAPE_HAS_OPENBLAS 0
#endif
#endif

#if TAPE_HAS_OPENBLAS
extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads(void);
#endif

namespace Tape
{
    namespace mm
    {
        // Process-wide BLAS thread count.
        //
        // OpenBLAS keeps one global thread pool; resizing it (set_num_threads)
        // while another thread is inside a GEMM frees pool buffers that the
        // in-flight GEMM is still using, which shows up as silently wrong
        // results.  Data-parallel ranks each call this with the same number, so
        // the fix is to serialise the call and only touch OpenBLAS when the
        // requested value is not already in effect — then a rank-threaded run
        // never resizes the pool underneath a peer.
        inline void blas_threads(int n)
        {
#if TAPE_HAS_OPENBLAS
            static std::mutex mu;
            std::lock_guard<std::mutex> lk(mu);
            if (openblas_get_num_threads() != n)
            {
                openblas_set_num_threads(n);
                // Re-read: OpenBLAS may clamp n to the number of cores.
                (void)openblas_get_num_threads();
            }
#else
            (void)n;
#endif
        }
        // ------------------------------------------------------------------
        // Serialised BLAS GEMM.
        //
        // OpenBLAS built with USE_THREAD=OFF and USE_LOCKING=OFF (vcpkg's
        // default Windows port does exactly that) hands out an internal memory
        // pool without any locking: two threads inside cblas_sgemm at the same
        // time overwrite each other's buffers and silently return wrong
        // numbers.  Tape's data-parallel driver runs one Tape per thread, so
        // those calls really do overlap.
        //
        // Every FP32 GEMM therefore goes through sgemm_serialized(), which
        // takes a process-wide lock.  Sequential training (all GEMMs from one
        // thread, or from OpenMP regions) pays nothing.  A BLAS that is safe
        // for concurrent use — OpenBLAS with locking, MKL, BLIS — can opt out
        // with TAPE_BLAS_LOCK=0.
        // ------------------------------------------------------------------
        inline std::mutex &blas_mutex()
        {
            static std::mutex m;
            return m;
        }
        inline bool blas_lock_enabled()
        {
            static const bool on = [] {
                const char *e = std::getenv("TAPE_BLAS_LOCK");
                return !(e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N'));
            }();
            return on;
        }
        struct blas_guard
        {
            std::unique_lock<std::mutex> lk;
            blas_guard() : lk(blas_mutex(), std::defer_lock)
            {
                if (blas_lock_enabled()) lk.lock();
            }
        };
#if TAPE_HAS_OPENBLAS
        template <typename... Args>
        inline void sgemm_serialized(Args &&...a)
        {
            blas_guard g;
            cblas_sgemm(std::forward<Args>(a)...);
        }
#endif

        // ------------------------------------------------------------------
        // Cache-blocked FP32 GEMM kernels.
        //
        // The generic T loops below are kept as the reference/fallback path;
        // for T=float these kernels restructure the loops so the reused matrix
        // stays in L2 and the inner dimension is contiguous (SIMD-able):
        //
        //   linear fw : parallel over 8 output rows, dot over K
        //   linear dx : parallel over (row, K-block), rank-1 accumulation
        //   linear dw : parallel over output row, axpy over batched rows
        //   matmul    : parallel over rows, rank-1 update over the rhs
        // ------------------------------------------------------------------
        namespace simd
        {
            inline void linear_fw_f32(float *y, const float *x, const float *w, const float *b,
                                      size_t M, size_t N, size_t K)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long n0 = 0; n0 < (long long)N; n0 += 8)
                {
                    const long long nm = std::min<long long>(8, (long long)N - n0);
                    for (size_t m = 0; m < M; ++m)
                    {
                        const float *xm = x + m * K;
                        for (long long j = 0; j < nm; ++j)
                        {
                            const float *wj = w + (size_t)(n0 + j) * K;
                            float acc = b ? b[n0 + j] : 0.f;
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : acc)
#endif
                            for (size_t k = 0; k < K; ++k) acc += xm[k] * wj[k];
                            y[m * N + (size_t)(n0 + j)] = acc;
                        }
                    }
                }
            }

            inline void linear_dx_f32(float *dx, const float *g, const float *w,
                                      size_t M, size_t N, size_t K)
            {
                constexpr size_t KB = 64;
                // MSVC's classic OpenMP runtime (2.0) has no `collapse`: the
                // clause is dropped with warning C4849 and only the outer loop
                // is parallelised, which is still correct here.
#if defined(_MSC_VER)
#pragma omp parallel for if (omp_ok()) schedule(static)
#else
#pragma omp parallel for if (omp_ok()) schedule(static) collapse(2)
#endif
                for (long long m = 0; m < (long long)M; ++m)
                    for (long long kb = 0; kb < (long long)K; kb += (long long)KB)
                    {
                        const size_t kk = std::min(KB, K - (size_t)kb);
                        float acc[KB] = {};
                        for (size_t n = 0; n < N; ++n)
                        {
                            const float gv = g[(size_t)m * N + n];
                            const float *wr = w + n * K + (size_t)kb;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                            for (size_t k = 0; k < kk; ++k) acc[k] += gv * wr[k];
                        }
                        float *d = dx + (size_t)m * K + (size_t)kb;
                        for (size_t k = 0; k < kk; ++k) d[k] += acc[k];
                    }
            }

            inline void linear_dw_f32(float *dw, const float *g, const float *x,
                                      size_t M, size_t N, size_t K)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long n = 0; n < (long long)N; ++n)
                {
                    float *dwr = dw + (size_t)n * K;
                    for (size_t m = 0; m < M; ++m)
                    {
                        const float gv = g[m * N + (size_t)n];
                        const float *xm = x + m * K;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                        for (size_t k = 0; k < K; ++k) dwr[k] += gv * xm[k];
                    }
                }
            }

            inline void linear_db_f32(float *db, const float *g, size_t M, size_t N)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long n = 0; n < (long long)N; ++n)
                {
                    float acc = 0.f;
                    for (size_t m = 0; m < M; ++m) acc += g[m * N + (size_t)n];
                    db[n] += acc;
                }
            }

            inline void matmul_fw_f32(float *y, const float *a, const float *b,
                                      size_t M, size_t K, size_t N)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long m = 0; m < (long long)M; ++m)
                {
                    float *yr = y + (size_t)m * N;
                    for (size_t j = 0; j < N; ++j) yr[j] = 0.f;
                    for (size_t k = 0; k < K; ++k)
                    {
                        const float av = a[(size_t)m * K + k];
                        const float *br = b + k * N;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                        for (size_t j = 0; j < N; ++j) yr[j] += av * br[j];
                    }
                }
            }

            inline void matmul_da_f32(float *da, const float *g, const float *b,
                                      size_t M, size_t N, size_t K)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long m = 0; m < (long long)M; ++m)
                    for (size_t k = 0; k < K; ++k)
                    {
                        const float *gr = g + (size_t)m * N;
                        const float *br = b + k * N;
                        float acc = 0.f;
#if !defined(_MSC_VER)
#pragma omp simd reduction(+ : acc)
#endif
                        for (size_t n = 0; n < N; ++n) acc += gr[n] * br[n];
                        da[(size_t)m * K + k] += acc;
                    }
            }

            inline void matmul_db_f32(float *db, const float *g, const float *a,
                                      size_t M, size_t K, size_t N)
            {
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long k = 0; k < (long long)K; ++k)
                {
                    float *dr = db + (size_t)k * N;
                    for (size_t m = 0; m < M; ++m)
                    {
                        const float av = a[(size_t)m * K + (size_t)k];
                        const float *gr = g + m * N;
#if !defined(_MSC_VER)
#pragma omp simd
#endif
                        for (size_t n = 0; n < N; ++n) dr[n] += av * gr[n];
                    }
                }
            }
        } // namespace simd

        template <typename T>
        void matmul_fw(ExecContext<T> &c)
        {
            auto &A = *c.in[0];
            auto &B = *c.in[1];
            auto &C = *c.out[0];
            const auto &sa = A.shape(), &sb = B.shape();
            if (sa.size() != 2 || sb.size() != 2 || sa[1] != sb[0])
                tape_fail("matmul: expected [M,K]x[K,N]");
            const size_t M = sa[0], K = sa[1], N = sb[1];
            out_like(C, {M, N});
            const T *a = A.raw_data();
            const T *b = B.raw_data();
            T *out = C.raw_data();
            if constexpr (std::is_same_v<T, float>)
            {
#if TAPE_HAS_OPENBLAS
                if (blas_ok((long long)M * N * K))
                {
                    ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)M, (int)N, (int)K, 1.f, a, (int)K, b, (int)N, 0.f, out, (int)N);
                    return;
                }
#endif
                simd::matmul_fw_f32(out, a, b, M, K, N);
                return;
            }
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long m = 0; m < (long long)M; ++m)
            {
                for (size_t n = 0; n < N; ++n)
                {
                    float acc = 0.f;
                    for (size_t k = 0; k < K; ++k)
                        acc += num(a[m * K + k]) * num(b[k * N + n]);
                    out[m * N + n] = from_num<T>(acc);
                }
            }
        }
        template <typename T>
        void matmul_bw(ExecContext<T> &c)
        {
            auto &A = *c.in[0];
            auto &B = *c.in[1];
            auto &dC = *c.gout[0];
            const size_t M = A.shape()[0], K = A.shape()[1], N = B.shape()[1];
            const T *a = A.raw_data();
            const T *b = B.raw_data();
            const T *g = dC.raw_data();
            if constexpr (std::is_same_v<T, float>)
            {
                if (c.gin.size() > 0 && c.gin[0])
                {
#if TAPE_HAS_OPENBLAS
                    if (blas_ok((long long)M * N * K))
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)M, (int)K, (int)N, 1.f, g, (int)N, b, (int)N,
                                    1.f, c.gin[0]->raw_data(), (int)K);
                    else
#endif
                        simd::matmul_da_f32(c.gin[0]->raw_data(), g, b, M, N, K);
                }
                if (c.gin.size() > 1 && c.gin[1])
                {
#if TAPE_HAS_OPENBLAS
                    if (blas_ok((long long)M * N * K))
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    (int)K, (int)N, (int)M, 1.f, a, (int)K, g, (int)N,
                                    1.f, c.gin[1]->raw_data(), (int)N);
                    else
#endif
                        simd::matmul_db_f32(c.gin[1]->raw_data(), g, a, M, K, N);
                }
                return;
            }
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dA = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long m = 0; m < (long long)M; ++m)
                    for (size_t k = 0; k < K; ++k)
                    {
                        float acc = 0.f;
                        for (size_t n = 0; n < N; ++n)
                            acc += num(g[m * N + n]) * num(b[k * N + n]);
                        dA[m * K + k] = from_num<T>(num(dA[m * K + k]) + acc);
                    }
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *dB = c.gin[1]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long k = 0; k < (long long)K; ++k)
                    for (size_t n = 0; n < N; ++n)
                    {
                        float acc = 0.f;
                        for (size_t m = 0; m < M; ++m)
                            acc += num(a[m * K + k]) * num(g[m * N + n]);
                        dB[k * N + n] = from_num<T>(num(dB[k * N + n]) + acc);
                    }
            }
        }

        // y = x · Wᵀ (+ b); x:[M,K], W:[N,K], b:[N]
        template <typename T>
        void linear_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &w = *c.in[1];
            if (x.shape().size() != 2 || w.shape().size() != 2 || x.shape()[1] != w.shape()[1])
                tape_fail("linear: expected x[M,K] and W[N,K]");
            const size_t M = x.shape()[0], K = x.shape()[1];
            const size_t N = w.shape()[0];
            const bool has_bias = c.in.size() > 2 && c.in[2];
            if (has_bias && c.in[2]->size() != N)
                tape_fail("linear: bias size must equal N");
            auto &y = *c.out[0];
            out_like(y, {M, N});
            const T *px = x.raw_data();
            const T *pw = w.raw_data();
            const T *pb = has_bias ? c.in[2]->raw_data() : nullptr;
            T *py = y.raw_data();
            if constexpr (std::is_same_v<T, float>)
            {
#if TAPE_HAS_OPENBLAS
                if (blas_ok((long long)M * N * K))
                {
                    ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasTrans,
                                (int)M, (int)N, (int)K, 1.f, px, (int)K, pw, (int)K,
                                0.f, py, (int)N);
                    if (pb)
                    {
#pragma omp parallel for if (omp_ok()) schedule(static)
                        for (long long m = 0; m < (long long)M; ++m)
                            for (size_t n = 0; n < N; ++n) py[m * N + n] += pb[n];
                    }
                    return;
                }
#endif
                simd::linear_fw_f32(py, px, pw, pb, M, N, K);
                return;
            }
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long m = 0; m < (long long)M; ++m)
                for (size_t n = 0; n < N; ++n)
                {
                    float acc = has_bias ? num(pb[n]) : 0.f;
                    for (size_t k = 0; k < K; ++k)
                        acc += num(px[m * K + k]) * num(pw[n * K + k]);
                    py[m * N + n] = from_num<T>(acc);
                }
        }
        template <typename T>
        void linear_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &w = *c.in[1];
            auto &dy = *c.gout[0];
            const size_t M = x.shape()[0], K = x.shape()[1], N = w.shape()[0];
            const T *px = x.raw_data();
            const T *pw = w.raw_data();
            const T *g = dy.raw_data();
            if constexpr (std::is_same_v<T, float>)
            {
                const bool blas = blas_ok((long long)M * N * K);
#if TAPE_HAS_OPENBLAS
                if (c.gin.size() > 0 && c.gin[0])
                {
                    if (blas)
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)M, (int)K, (int)N, 1.f, g, (int)N, pw, (int)K,
                                    1.f, c.gin[0]->raw_data(), (int)K);
                    else
                        simd::linear_dx_f32(c.gin[0]->raw_data(), g, pw, M, N, K);
                }
                if (c.gin.size() > 1 && c.gin[1])
                {
                    if (blas)
                        ::Tape::mm::sgemm_serialized(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    (int)N, (int)K, (int)M, 1.f, g, (int)N, px, (int)K,
                                    1.f, c.gin[1]->raw_data(), (int)K);
                    else
                        simd::linear_dw_f32(c.gin[1]->raw_data(), g, px, M, N, K);
                }
#else
                (void)blas;
                if (c.gin.size() > 0 && c.gin[0])
                    simd::linear_dx_f32(c.gin[0]->raw_data(), g, pw, M, N, K);
                if (c.gin.size() > 1 && c.gin[1])
                    simd::linear_dw_f32(c.gin[1]->raw_data(), g, px, M, N, K);
#endif
                if (c.gin.size() > 2 && c.gin[2])
                    simd::linear_db_f32(c.gin[2]->raw_data(), g, M, N);
                return;
            }
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dx = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long m = 0; m < (long long)M; ++m)
                    for (size_t k = 0; k < K; ++k)
                    {
                        float acc = 0.f;
                        for (size_t n = 0; n < N; ++n)
                            acc += num(g[m * N + n]) * num(pw[n * K + k]);
                        dx[m * K + k] = from_num<T>(num(dx[m * K + k]) + acc);
                    }
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *dw = c.gin[1]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long n = 0; n < (long long)N; ++n)
                    for (size_t k = 0; k < K; ++k)
                    {
                        float acc = 0.f;
                        for (size_t m = 0; m < M; ++m)
                            acc += num(g[m * N + n]) * num(px[m * K + k]);
                        dw[n * K + k] = from_num<T>(num(dw[n * K + k]) + acc);
                    }
            }
            if (c.gin.size() > 2 && c.gin[2])
            {
                T *db = c.gin[2]->raw_data();
                for (size_t n = 0; n < N; ++n)
                {
                    float acc = 0.f;
                    for (size_t m = 0; m < M; ++m) acc += num(g[m * N + n]);
                    db[n] = from_num<T>(num(db[n]) + acc);
                }
            }
        }

        // y = x + b  (b broadcast over the last axis)
        template <typename T>
        void bias_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto &b = *c.in[1];
            auto sh = x.shape();
            const size_t D = sh.back();
            auto &y = *c.out[0];
            out_like(y, sh);
            const T *px = x.raw_data();
            const T *pb = b.raw_data();
            T *py = y.raw_data();
            const long long n = (long long)x.size();
#pragma omp parallel for if (omp_ok()) schedule(static)
            for (long long i = 0; i < n; ++i)
                py[i] = from_num<T>(num(px[i]) + num(pb[i % D]));
        }
        template <typename T>
        void bias_bw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            const size_t D = x.shape().back();
            auto &dy = *c.gout[0];
            const T *g = dy.raw_data();
            const long long n = (long long)x.size();
            if (c.gin.size() > 0 && c.gin[0])
            {
                T *dx = c.gin[0]->raw_data();
#pragma omp parallel for if (omp_ok()) schedule(static)
                for (long long i = 0; i < n; ++i) dx[i] = from_num<T>(num(dx[i]) + num(g[i]));
            }
            if (c.gin.size() > 1 && c.gin[1])
            {
                T *db = c.gin[1]->raw_data();
                for (size_t d = 0; d < D; ++d)
                {
                    float acc = 0.f;
                    for (long long i = (long long)d; i < n; i += (long long)D) acc += num(g[i]);
                    db[d] = from_num<T>(num(db[d]) + acc);
                }
            }
        }

        struct perm_state
        {
            std::vector<size_t> axes, in_shape, out_shape, in_strides, out_strides;
            size_t rank = 0;
        };
        struct permute_cache
        {
            std::vector<size_t> axes; // empty => default reverse
            perm_state st;
        };

        inline std::vector<size_t> make_strides(const std::vector<size_t> &s)
        {
            std::vector<size_t> st(s.size(), 1);
            for (size_t i = s.size(); i-- > 1;) st[i - 1] = st[i] * s[i];
            return st;
        }

        template <typename T>
        void permute_fw(ExecContext<T> &c)
        {
            auto &x = *c.in[0];
            auto sh = x.shape();
            size_t rank = sh.size();
            permute_cache pc;
            if (c.cache->has_value())
            {
                if (c.cache->type() == typeid(permute_cache))
                    pc = std::any_cast<permute_cache>(*c.cache);
                else if (c.cache->type() == typeid(std::vector<size_t>))
                    pc.axes = std::any_cast<std::vector<size_t>>(*c.cache);
            }
            if (pc.axes.empty())
            {
                pc.axes.resize(rank);
                for (size_t i = 0; i < rank; ++i) pc.axes[i] = rank - 1 - i; // default: reverse
            }
            if (pc.axes.size() != rank)
                tape_fail("permute: axis count mismatch");

            perm_state ps;
            ps.rank = rank;
            ps.axes = pc.axes;
            ps.in_shape = sh;
            ps.out_shape.resize(rank);
            for (size_t i = 0; i < rank; ++i) ps.out_shape[i] = sh[pc.axes[i]];
            ps.in_strides = make_strides(sh);
            ps.out_strides = make_strides(ps.out_shape);

            auto &y = *c.out[0];
            out_like(y, ps.out_shape);
            const T *px = x.raw_data();
            T *py = y.raw_data();
            const size_t total = x.size();
            std::vector<size_t> oidx(rank), iidx(rank);
            for (size_t o = 0; o < total; ++o)
            {
                size_t rem = o;
                for (size_t i = 0; i < rank; ++i)
                {
                    oidx[i] = rem / ps.out_strides[i];
                    rem %= ps.out_strides[i];
                    iidx[pc.axes[i]] = oidx[i];
                }
                size_t in_flat = 0;
                for (size_t i = 0; i < rank; ++i) in_flat += iidx[i] * ps.in_strides[i];
                py[o] = px[in_flat];
            }
            pc.st = ps;
            *c.cache = pc;
        }
        template <typename T>
        void permute_bw(ExecContext<T> &c)
        {
            if (c.gin.empty() || !c.gin[0]) return;
            auto pc = std::any_cast<permute_cache>(*c.cache);
            const perm_state &ps = pc.st;
            T *dx = c.gin[0]->raw_data();
            const T *pd = c.gout[0]->raw_data();
            const size_t total = c.gout[0]->size();
            const size_t rank = ps.rank;
            std::vector<size_t> oidx(rank), iidx(rank);
            for (size_t o = 0; o < total; ++o)
            {
                size_t rem = o;
                for (size_t i = 0; i < rank; ++i)
                {
                    oidx[i] = rem / ps.out_strides[i];
                    rem %= ps.out_strides[i];
                    iidx[ps.axes[i]] = oidx[i];
                }
                size_t in_flat = 0;
                for (size_t i = 0; i < rank; ++i) in_flat += iidx[i] * ps.in_strides[i];
                dx[in_flat] = from_num<T>(num(dx[in_flat]) + num(pd[o]));
            }
        }
    } // namespace mm

    template <typename T>
    op<T> make_matmul(std::string n, std::string a, std::string b, std::string y)
    {
        auto o = make_op<T>(std::move(n), {std::move(a), std::move(b)}, {std::move(y)},
                            &mm::matmul_fw<T>, &mm::matmul_bw<T>, dtype_t::Float16);
        o.kind = "matmul";
        return o;
    }
    template <typename T>
    op<T> make_linear(std::string n, std::string x, std::string w, std::string b, std::string y)
    {
        auto o = make_op<T>(std::move(n), {std::move(x), std::move(w), std::move(b)}, {std::move(y)},
                            &mm::linear_fw<T>, &mm::linear_bw<T>, dtype_t::Float16);
        o.kind = "linear";
        return o;
    }
    template <typename T>
    op<T> make_linear_nobias(std::string n, std::string x, std::string w, std::string y)
    {
        auto o = make_op<T>(std::move(n), {std::move(x), std::move(w)}, {std::move(y)},
                            &mm::linear_fw<T>, &mm::linear_bw<T>, dtype_t::Float16);
        o.kind = "linear";
        return o;
    }
    template <typename T>
    op<T> make_bias_add(std::string n, std::string x, std::string b, std::string y)
    {
        auto o = make_op<T>(std::move(n), {std::move(x), std::move(b)}, {std::move(y)},
                            &mm::bias_fw<T>, &mm::bias_bw<T>, dtype_t::Float16);
        o.kind = "bias_add";
        return o;
    }
    template <typename T>
    op<T> make_transpose(std::string n, std::string x, std::string y)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &mm::permute_fw<T>, &mm::permute_bw<T>, dtype_t::Float16);
        o.kind = "transpose";
        return o;
    }
    template <typename T>
    op<T> make_permute(std::string n, std::string x, std::string y, std::vector<size_t> axes)
    {
        auto o = make_op<T>(std::move(n), {std::move(x)}, {std::move(y)},
                            &mm::permute_fw<T>, &mm::permute_bw<T>, dtype_t::Float16);
        o.cache = mm::permute_cache{std::move(axes), {}};
        o.kind = "permute";
        return o;
    }

} // namespace Tape
#endif // __TAPE_OPS_MATMUL_H__
