/*
 * hbe_fast.c -- optional C kernels for the hybrid-engine runtime.
 *
 * Built on demand by runtime/fastgemv.py:
 *   gcc -O3 -march=native -fopenmp -shared -fPIC -o _hbe_fast.so csrc/hbe_fast.c
 *
 * Two kernels, both numerically equivalent to the numpy path (same dequant
 * formula w = q*s + z, same fp32 accumulation, only the order of summation
 * differs):
 *
 *   hbe_qgemm     y[t,j] = bias[j] + sum_i x[t,i] * (q[i,j]*s[i,j/block] + z[i,j/block])
 *                 reads the int8 codes straight from the HBEM container, so the
 *                 24 layers cost 391 MB of codes + 98 MB of scales instead of
 *                 1.46 GB of resident fp32.
 *   hbe_head_f16  y[t,j] = sum_i h[t,i] * emb_f16[j,i]
 *                 the tied lm_head read directly from the f16 embedding table
 *                 (272 MB) -- no 544 MB fp32 copy.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
#define HBE_AVX512 1
#else
#define HBE_AVX512 0
#endif

static int g_threads = 2;

void hbe_qgemm_range(const float *x, const uint8_t *q, const float *s, const float *z,
                     float *y, int T, int in, int out, int block,
                     int ibeg, int iend);

void hbe_set_threads(int n)
{
    if (n < 1) n = 1;
    g_threads = n;
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
}

int hbe_has_avx512(void) { return HBE_AVX512; }

static void *xalloc(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, (n + 63) / 64 * 64) != 0) return NULL;
    return p;
}

/* ---- scalar reference path (used when AVX-512 is not available) ---------- */

static void qgemm_scalar_range(const float *x, const uint8_t *q, const float *s,
                               const float *z, float *y, int T, int in, int out,
                               int block, int ibeg, int iend)
{
    int nb = out / block;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * in;
        float *yt = y + (size_t)t * out;
        for (int i = ibeg; i < iend; i++) {
            float xv = xt[i];
            const uint8_t *qr = q + (size_t)i * out;
            const float *sr = s + (size_t)i * nb;
            const float *zr = z + (size_t)i * nb;
            for (int b = 0; b < nb; b++) {
                float ss = xv * sr[b], zz = xv * zr[b];
                const uint8_t *qb = qr + (size_t)b * block;
                float *yb = yt + (size_t)b * block;
                for (int j = 0; j < block; j++) yb[j] += ss * (float)qb[j] + zz;
            }
        }
    }
}

/* ---- AVX-512 path -------------------------------------------------------- */

#if HBE_AVX512
/* one (i, b) block of 32 outputs, T=1, y pointer updated in place */
static inline void block32_t1(float xv, const uint8_t *qb, float sb, float zb, float *yb)
{
    __m512 ss = _mm512_set1_ps(xv * sb);
    __m512 zz = _mm512_set1_ps(xv * zb);
    __m512i w0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)qb));
    __m512i w1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qb + 16)));
    __m512 y0 = _mm512_add_ps(_mm512_loadu_ps(yb), zz);
    __m512 y1 = _mm512_add_ps(_mm512_loadu_ps(yb + 16), zz);
    _mm512_storeu_ps(yb, _mm512_fmadd_ps(ss, _mm512_cvtepi32_ps(w0), y0));
    _mm512_storeu_ps(yb + 16, _mm512_fmadd_ps(ss, _mm512_cvtepi32_ps(w1), y1));
}

/* T=1, two input rows at a time: halves the load/store traffic on y and folds
 * the zero-point terms of the two rows into one scalar (no vector add). */
static void qgemm_t1_range(const float *x, const uint8_t *q, const float *s,
                           const float *z, float *y, int in, int out, int block,
                           int ibeg, int iend)
{
    int nb = out / block;
    int i = ibeg;
    if (block == 32) {
        for (; i + 1 < iend; i += 2) {
            float xa = x[i], xb = x[i + 1];
            const uint8_t *qa = q + (size_t)i * out;
            const uint8_t *qb = q + (size_t)(i + 1) * out;
            const float *sa = s + (size_t)i * nb, *za = z + (size_t)i * nb;
            const float *sb = s + (size_t)(i + 1) * nb, *zb = z + (size_t)(i + 1) * nb;
            for (int b = 0; b < nb; b++) {
                float ssa = xa * sa[b], ssb = xb * sb[b];
                float zzt = xa * za[b] + xb * zb[b];
                const uint8_t *pa = qa + (size_t)b * 32;
                const uint8_t *pb = qb + (size_t)b * 32;
                float *yb = y + (size_t)b * 32;
                __m512i a0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)pa));
                __m512i a1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(pa + 16)));
                __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)pb));
                __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(pb + 16)));
                __m512 y0 = _mm512_loadu_ps(yb);
                __m512 y1 = _mm512_loadu_ps(yb + 16);
                y0 = _mm512_fmadd_ps(_mm512_set1_ps(ssa), _mm512_cvtepi32_ps(a0), y0);
                y1 = _mm512_fmadd_ps(_mm512_set1_ps(ssa), _mm512_cvtepi32_ps(a1), y1);
                y0 = _mm512_fmadd_ps(_mm512_set1_ps(ssb), _mm512_cvtepi32_ps(b0), y0);
                y1 = _mm512_fmadd_ps(_mm512_set1_ps(ssb), _mm512_cvtepi32_ps(b1), y1);
                __m512 zz = _mm512_set1_ps(zzt);
                _mm512_storeu_ps(yb, _mm512_add_ps(y0, zz));
                _mm512_storeu_ps(yb + 16, _mm512_add_ps(y1, zz));
            }
        }
    }
    for (; i < iend; i++) {
        float xv = x[i];
        const uint8_t *qr = q + (size_t)i * out;
        const float *sr = s + (size_t)i * nb;
        const float *zr = z + (size_t)i * nb;
        if (block == 32) {
            for (int b = 0; b < nb; b++)
                block32_t1(xv, qr + (size_t)b * 32, sr[b], zr[b], y + (size_t)b * 32);
        } else {
            for (int b = 0; b < nb; b++) {
                float ss = xv * sr[b], zz = xv * zr[b];
                const uint8_t *qb = qr + (size_t)b * block;
                float *yb = y + (size_t)b * block;
                for (int j = 0; j < block; j++) yb[j] += ss * (float)qb[j] + zz;
            }
        }
    }
}

/* T>1 (prefill / speculative verify): each weight block is converted once and
 * reused for every token in the batch. */
static void qgemm_tn_range(const float *x, const uint8_t *q, const float *s,
                           const float *z, float *y, int T, int in, int out,
                           int block, int ibeg, int iend)
{
    int nb = out / block;
    for (int i = ibeg; i < iend; i++) {
        const uint8_t *qr = q + (size_t)i * out;
        const float *sr = s + (size_t)i * nb;
        const float *zr = z + (size_t)i * nb;
        if (block == 32) {
            for (int b = 0; b < nb; b++) {
                const uint8_t *qb = qr + (size_t)b * 32;
                __m512 w0 = _mm512_cvtepi32_ps(
                    _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)qb)));
                __m512 w1 = _mm512_cvtepi32_ps(
                    _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(qb + 16))));
                float sb = sr[b], zb = zr[b];
                for (int t = 0; t < T; t++) {
                    float xv = x[(size_t)t * in + i];
                    __m512 ss = _mm512_set1_ps(xv * sb);
                    __m512 zz = _mm512_set1_ps(xv * zb);
                    float *yb = y + (size_t)t * out + (size_t)b * 32;
                    __m512 y0 = _mm512_add_ps(_mm512_loadu_ps(yb), zz);
                    __m512 y1 = _mm512_add_ps(_mm512_loadu_ps(yb + 16), zz);
                    _mm512_storeu_ps(yb, _mm512_fmadd_ps(ss, w0, y0));
                    _mm512_storeu_ps(yb + 16, _mm512_fmadd_ps(ss, w1, y1));
                }
            }
        } else {
            for (int b = 0; b < nb; b++) {
                const uint8_t *qb = qr + (size_t)b * block;
                float sb = sr[b], zb = zr[b];
                for (int t = 0; t < T; t++) {
                    float xv = x[(size_t)t * in + i];
                    float ss = xv * sb, zz = xv * zb;
                    float *yb = y + (size_t)t * out + (size_t)b * block;
                    for (int j = 0; j < block; j++) yb[j] += ss * (float)qb[j] + zz;
                }
            }
        }
    }
}
#endif /* HBE_AVX512 */

void hbe_qgemm(const float *x, const int8_t *q, const float *s, const float *z,
               const float *bias, float *y, int T, int in, int out, int block,
               int nthreads)
{
    int nt = nthreads;
#ifdef _OPENMP
    if (nt <= 0) nt = g_threads;
    if (nt > omp_get_num_procs()) nt = omp_get_num_procs();
#else
    nt = 1;
#endif
    if (nt < 1) nt = 1;
    /* one parallel region per call: partial sums per thread, barrier, reduce */
    if (nt == 1) {
        memset(y, 0, sizeof(float) * (size_t)T * out);
        hbe_qgemm_range(x, (const uint8_t *)q, s, z, y, T, in, out, block, 0, in);
        if (bias) {
            for (int t = 0; t < T; t++) {
                float *yt = y + (size_t)t * out;
                for (int j = 0; j < out; j++) yt[j] += bias[j];
            }
        }
        return;
    }
    float *part = (float *)xalloc((size_t)nt * T * out * sizeof(float));
    if (!part) {   /* allocation failed: fall back to a single thread */
        memset(y, 0, sizeof(float) * (size_t)T * out);
        hbe_qgemm_range(x, (const uint8_t *)q, s, z, y, T, in, out, block, 0, in);
        if (bias) for (int j = 0; j < out; j++) for (int t = 0; t < T; t++)
            y[(size_t)t * out + j] += bias[j];
        return;
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        size_t slice = (size_t)T * out;
        float *my = part + (size_t)tid * slice;
        memset(my, 0, sizeof(float) * slice);
        int i0 = (int)((int64_t)in * tid / nt);
        int i1 = (int)((int64_t)in * (tid + 1) / nt);
        hbe_qgemm_range(x, (const uint8_t *)q, s, z, my, T, in, out, block, i0, i1);
        #pragma omp barrier
        size_t j0 = slice * tid / nt, j1 = slice * (tid + 1) / nt;
        for (size_t idx = j0; idx < j1; idx++) {
            float acc = 0.0f;
            for (int k = 0; k < nt; k++) acc += part[(size_t)k * slice + idx];
            if (bias) acc += bias[idx % (size_t)out];
            y[idx] = acc;
        }
    }
#else
    memset(y, 0, sizeof(float) * (size_t)T * out);
    hbe_qgemm_range(x, (const uint8_t *)q, s, z, y, T, in, out, block, 0, in);
    if (bias) for (int j = 0; j < out; j++) for (int t = 0; t < T; t++)
        y[(size_t)t * out + j] += bias[j];
#endif
    free(part);
}

/* Range dispatcher: picks the AVX-512 implementation when compiled in. */
void hbe_qgemm_range(const float *x, const uint8_t *q, const float *s, const float *z,
                     float *y, int T, int in, int out, int block,
                     int ibeg, int iend)
{
#if HBE_AVX512
    if (T == 1) qgemm_t1_range(x, q, s, z, y, in, out, block, ibeg, iend);
    else qgemm_tn_range(x, q, s, z, y, T, in, out, block, ibeg, iend);
#else
    qgemm_scalar_range(x, q, s, z, y, T, in, out, block, ibeg, iend);
#endif
}

/* ---- lm_head over the f16 embedding table -------------------------------- */

static inline float dot_f16_row(const float *restrict h, const uint16_t *restrict row, int d)
{
#if HBE_AVX512
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= d; i += 64) {
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i)));
        __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i + 16)));
        __m512 w2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i + 32)));
        __m512 w3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i + 48)));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(h + i), w0, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(h + i + 16), w1, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(h + i + 32), w2, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(h + i + 48), w3, a3);
    }
    for (; i + 16 <= d; i += 16) {
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i)));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(h + i), w0, a0);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1),
                                                   _mm512_add_ps(a2, a3)));
    for (; i < d; i++) acc += h[i] * (float)_cvtsh_ss(row[i]);
    return acc;
#else
    float acc = 0.0f;
    for (int i = 0; i < d; i++) {
        /* f16 -> f32 without FP16 hardware support: simple software convert */
        uint16_t u = row[i];
        uint32_t sign = (uint32_t)(u & 0x8000) << 16;
        uint32_t exp = (u >> 10) & 0x1f, mant = u & 0x3ff, bits;
        if (exp == 0) {
            if (mant == 0) bits = sign;
            else {
                exp = 127 - 15 + 1;
                while (!(mant & 0x400)) { mant <<= 1; exp--; }
                mant &= 0x3ff;
                bits = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
        else bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float w;
        memcpy(&w, &bits, 4);
        acc += h[i] * w;
    }
    return acc;
#endif
}

/* T>1: two tokens share each weight load (w is converted once for both). */
static void head_row_t2(const float *restrict h0, const float *restrict h1,
                        const uint16_t *restrict row, int d, float *out0, float *out1)
{
#if HBE_AVX512
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i)));
        __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i + 16)));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(h0 + i), w0, a0);
        b0 = _mm512_fmadd_ps(_mm512_loadu_ps(h1 + i), w0, b0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(h0 + i + 16), w1, a1);
        b1 = _mm512_fmadd_ps(_mm512_loadu_ps(h1 + i + 16), w1, b1);
    }
    for (; i + 16 <= d; i += 16) {
        __m512 w = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(row + i)));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(h0 + i), w, a0);
        b0 = _mm512_fmadd_ps(_mm512_loadu_ps(h1 + i), w, b0);
    }
    *out0 = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    *out1 = _mm512_reduce_add_ps(_mm512_add_ps(b0, b1));
#else
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < d; i++) {
        uint16_t u = row[i];
        uint32_t sign = (uint32_t)(u & 0x8000) << 16;
        uint32_t exp = (u >> 10) & 0x1f, mant = u & 0x3ff, bits;
        if (exp == 0) {
            if (mant == 0) bits = sign;
            else {
                exp = 127 - 15 + 1;
                while (!(mant & 0x400)) { mant <<= 1; exp--; }
                mant &= 0x3ff;
                bits = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
        else bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float w;
        memcpy(&w, &bits, 4);
        s0 += h0[i] * w;
        s1 += h1[i] * w;
    }
    *out0 = s0; *out1 = s1;
#endif
}

void hbe_head_f16(const float *h, const uint16_t *emb, float *y, int T, int d,
                  int vocab, int nthreads)
{
    int nt = nthreads;
#ifdef _OPENMP
    if (nt <= 0) nt = g_threads;
    if (nt > omp_get_num_procs()) nt = omp_get_num_procs();
#else
    nt = 1;
#endif
    if (nt < 1) nt = 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int j = 0; j < vocab; j++) {
        const uint16_t *row = emb + (size_t)j * d;
        if (T == 1) {
            y[j] = dot_f16_row(h, row, d);
        } else {
            int t = 0;
            for (; t + 1 < T; t += 2) {
                float r0, r1;
                head_row_t2(h + (size_t)t * d, h + (size_t)(t + 1) * d, row, d, &r0, &r1);
                y[(size_t)t * vocab + j] = r0;
                y[(size_t)(t + 1) * vocab + j] = r1;
            }
            for (; t < T; t++) y[(size_t)t * vocab + j] = dot_f16_row(h + (size_t)t * d, row, d);
        }
    }
}