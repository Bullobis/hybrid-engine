/* Qwen3.5 int8 GEMV/GEMM + f16 tied head, for the 0.8B hybrid model.
 *
 * Layout choice: quantised weights stay in the checkpoint's native (N, K) row-major
 * order (one contiguous int8 row per output channel, one f32 scale per row).  The
 * kernel dequantises inside the FMA loop, so a token reads N*K bytes instead of
 * N*K*4 -- that is where the 4x byte reduction over an fp32 path comes from.
 *
 *   y[t, n] = sum_k x[t, k] * q[n, k] * s[n]  (+ bias[n])
 *
 * K is always a multiple of 64 for the matrices we quantise (1024, 2048, 3072,
 * 3584, 4096), so the inner loop is written for 4x16 int8 per 64-wide block and
 * falls back to a scalar tail for anything else.
 */
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define ACC4(base)                                                    \
    do {                                                              \
        __m512i v0 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(base)));        \
        __m512i v1 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(base) + 1));    \
        __m512i v2 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(base) + 2));    \
        __m512i v3 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(base) + 3));    \
        a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v0), _mm512_loadu_ps(xk + 0), a0);          \
        a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v1), _mm512_loadu_ps(xk + 16), a1);         \
        a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v2), _mm512_loadu_ps(xk + 32), a2);         \
        a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v3), _mm512_loadu_ps(xk + 48), a3);         \
    } while (0)

static inline float q35_dot(const float *x, const int8_t *q, const float *sc, int K) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        const float s = sc[k >> 5];
        __m512i v0 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q + k)));
        __m512i v1 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q + k) + 1));
        a0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(v0), _mm512_set1_ps(s)),
                             _mm512_loadu_ps(x + k), a0);
        a1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(v1), _mm512_set1_ps(s)),
                             _mm512_loadu_ps(x + k + 16), a1);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; k < K; ++k) acc += x[k] * (float)q[k] * sc[k >> 5];
    return acc;
}

/* x: (T, K) f32, q: (N, K) int8, sc: (N, K/32) f32, bias: (N,) f32 or NULL, y: (T, N) */
void q35_gemm(const float *x, const int8_t *q, const float *sc, const float *bias,
              float *y, int T, int K, int N) {
    const int NB = K >> 5;
    /* Parallel over output channels: only tiny matrices lose more to the fork
     * than they gain, so gate on N rather than on N*K (a vision-tower GEMM with
     * N=768 and T=256 threads well even though N*K is under 1M). */
    int nthreads = (N * (long)K * (long)T < 2000000) ? 1 : omp_get_max_threads();
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int n = 0; n < N; ++n) {
        const int8_t *qr = q + (size_t)n * K;
        const float *scr = sc + (size_t)n * NB;
        const float b = bias ? bias[n] : 0.0f;
        for (int t = 0; t < T; ++t) {
            y[(size_t)t * N + n] = q35_dot(x + (size_t)t * K, qr, scr, K) + b;
        }
    }
}

/* int4 weight-only variant (borrowed from MNN's weight-only low-bit path: the
 * checkpoint stays packed and the unpack happens inside the FMA loop).
 * Layout: q is (N, K/2) bytes; each 32-weight block is 16 bytes where byte j holds
 * weight k=j in its low nibble and weight k=j+16 in its high nibble; values are
 * stored as (w + 8) in [0,15], i.e. w in [-8, 7].  sc is the same (N, K/32) f32
 * block scale as the int8 path.  One 16-byte load expands straight into the two
 * 16-wide halves of a zmm pair -- no cross-lane shuffles. */
static inline float q35_dot_i4(const float *x, const uint8_t *q, const float *sc, int K) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    const __m512i nib = _mm512_set1_epi32(0x0f), eight = _mm512_set1_epi32(8);
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m512 s = _mm512_set1_ps(sc[k >> 5]);
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(q + (k >> 1))));
        __m512i lo = _mm512_sub_epi32(_mm512_and_si512(b, nib), eight);
        __m512i hi = _mm512_sub_epi32(_mm512_srli_epi32(b, 4), eight);
        a0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(lo), s),
                             _mm512_loadu_ps(x + k), a0);
        a1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(hi), s),
                             _mm512_loadu_ps(x + k + 16), a1);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    return acc;
}

void q35_gemm_i4(const float *x, const uint8_t *q, const float *sc, const float *bias,
                 float *y, int T, int K, int N) {
    const int NB = K >> 5;
    int nthreads = (N * (long)K * (long)T < 2000000) ? 1 : omp_get_max_threads();
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int n = 0; n < N; ++n) {
        const uint8_t *qr = q + (size_t)n * (K >> 1);
        const float *scr = sc + (size_t)n * NB;
        const float b = bias ? bias[n] : 0.0f;
        for (int t = 0; t < T; ++t) {
            y[(size_t)t * N + n] = q35_dot_i4(x + (size_t)t * K, qr, scr, K) + b;
        }
    }
}

/* Single-token fast path used by decode: same math, one row of x, 4 accumulators. */
void q35_gemv(const float *x, const int8_t *q, const float *sc, const float *bias,
              float *y, int K, int N) {
    q35_gemm(x, q, sc, bias, y, 1, K, N);
}

/* logits = h @ E^T for a tied f16 embedding table E: (V, K) _Float16, h: (T, K) f32. */
static inline float q35_half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

static inline float q35_dot_f16(const float *h, const uint16_t *e, int K) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        __m512i r = _mm512_loadu_si512((const void *)(e + k));
        __m512 lo = _mm512_cvtph_ps(_mm512_castsi512_si256(r));
        __m512 hi = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(r, 1));
        a0 = _mm512_fmadd_ps(lo, _mm512_loadu_ps(h + k), a0);
        a1 = _mm512_fmadd_ps(hi, _mm512_loadu_ps(h + k + 16), a1);
        (void)a2; (void)a3;
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; k < K; ++k) acc += h[k] * q35_half_to_float(e[k]);
    return acc;
}

/* logits[t*V+v] = sum_k h[t,k] * E[v,k] */
void q35_head_f16(const float *h, const uint16_t *E, float *logits, int T, int K, int V) {
    int nthreads = (K * (long)V < 2000000) ? 1 : omp_get_max_threads();
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int v = 0; v < V; ++v) {
        const uint16_t *er = E + (size_t)v * K;
        for (int t = 0; t < T; ++t) {
            logits[(size_t)t * V + v] = q35_dot_f16(h + (size_t)t * K, er, K);
        }
    }
}

/* logits[t*V+v] = sum_k h[t,k] * q[v,k] * sc[v,k/32]  (int8 quantised tied head) */
void q35_head_i8(const float *h, const int8_t *q, const float *sc, float *logits,
                 int T, int K, int V) {
    const int NB = K >> 5;
    int nthreads = (K * (long)V * (long)T < 2000000) ? 1 : omp_get_max_threads();
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int v = 0; v < V; ++v) {
        const int8_t *qr = q + (size_t)v * K;
        const float *scr = sc + (size_t)v * NB;
        for (int t = 0; t < T; ++t) {
            logits[(size_t)t * V + v] = q35_dot(h + (size_t)t * K, qr, scr, K);
        }
    }
}

int q35_has_avx512(void) { return __builtin_cpu_supports("avx512f") ? 1 : 0; }
/* Gated delta rule scan for one layer, all heads in parallel, T tokens in C.
 *   S_h <- S_h * exp(g_t) ; kv = S_h^T k_t ; d = (v_t - kv) * beta_t
 *   S_h <- S_h + k_t d^T  ; out_t = S_h^T q_t
 * Layout: q,k: (T, H, K); v: (T, H, V); g,beta: (T, H); S: (H, K, V); out: (T, H, V).
 * q must already be L2-normalised and scaled by 1/sqrt(K), k L2-normalised.
 */
#define Q35_MAXV 256

void q35_delta_scan(const float *q_, const float *k_, const float *v_,
                    const float *g_, const float *beta_,
                    float *S, float *out_, int T, int H, int K, int V) {
    if (V > Q35_MAXV) return;
    /* AVX-512, following MNN's AVX512 LinearAttentionFunctions shape: decay the
     * state row and take both S^T k and S^T q in the same pass over S, then get
     * the output from the algebra  out = (S'^T q) + (q.k) * delta  instead of a
     * third matvec after the rank-1 update. 2 passes over S per token instead of 3.
     * Falls back to the scalar loop for V not a multiple of 16. */
#pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
        float *Sh = S + (size_t)h * K * V;
        float kv[Q35_MAXV];   /* plain arrays: aligned(64) locals crashed when the call came from a non-main pthread (OpenMP outlined body) */
        float oq[Q35_MAXV];
        float delta[Q35_MAXV];
        if (V & 15) {
            for (int t = 0; t < T; ++t) {
                const float gt = expf(g_[t * H + h]);
                const float *kt = k_ + ((size_t)t * H + h) * K;
                const float *qt = q_ + ((size_t)t * H + h) * K;
                const float *vt = v_ + ((size_t)t * H + h) * V;
                const float bt = beta_[t * H + h];
                for (int i = 0; i < K * V; ++i) Sh[i] *= gt;
                for (int j = 0; j < V; ++j) kv[j] = 0.0f;
                for (int i = 0; i < K; ++i) {
                    const float kk = kt[i];
                    const float *row = Sh + (size_t)i * V;
                    for (int j = 0; j < V; ++j) kv[j] += kk * row[j];
                }
                for (int j = 0; j < V; ++j) delta[j] = (vt[j] - kv[j]) * bt;
                for (int i = 0; i < K; ++i) {
                    const float kk = kt[i];
                    float *row = Sh + (size_t)i * V;
                    for (int j = 0; j < V; ++j) row[j] += kk * delta[j];
                }
                float *ot = out_ + ((size_t)t * H + h) * V;
                for (int j = 0; j < V; ++j) ot[j] = 0.0f;
                for (int i = 0; i < K; ++i) {
                    const float qq = qt[i];
                    const float *row = Sh + (size_t)i * V;
                    for (int j = 0; j < V; ++j) ot[j] += qq * row[j];
                }
            }
            continue;
        }
        const int nv = V >> 4;
        for (int t = 0; t < T; ++t) {
            const __m512 gv = _mm512_set1_ps(expf(g_[t * H + h]));
            const float *kt = k_ + ((size_t)t * H + h) * K;
            const float *qt = q_ + ((size_t)t * H + h) * K;
            const float *vt = v_ + ((size_t)t * H + h) * V;
            const float bt = beta_[t * H + h];
            float qk = 0.0f;
            for (int j = 0; j < V; ++j) { kv[j] = 0.0f; oq[j] = 0.0f; }
            for (int i = 0; i < K; ++i) {
                const __m512 kk = _mm512_set1_ps(kt[i]);
                const __m512 qq = _mm512_set1_ps(qt[i]);
                qk += kt[i] * qt[i];
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b) {
                    __m512 sv = _mm512_mul_ps(gv, _mm512_loadu_ps(row + b * 16));
                    _mm512_storeu_ps(row + b * 16, sv);
                    _mm512_storeu_ps(kv + b * 16,
                        _mm512_fmadd_ps(kk, sv, _mm512_loadu_ps(kv + b * 16)));
                    _mm512_storeu_ps(oq + b * 16,
                        _mm512_fmadd_ps(qq, sv, _mm512_loadu_ps(oq + b * 16)));
                }
            }
            for (int b = 0; b < nv; ++b) {
                __m512 d = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + b * 16),
                                                       _mm512_loadu_ps(kv + b * 16)),
                                         _mm512_set1_ps(bt));
                _mm512_storeu_ps(delta + b * 16, d);
                _mm512_storeu_ps(out_ + ((size_t)t * H + h) * V + b * 16,
                    _mm512_fmadd_ps(_mm512_set1_ps(qk), d, _mm512_loadu_ps(oq + b * 16)));
            }
            for (int i = 0; i < K; ++i) {
                const __m512 kk = _mm512_set1_ps(kt[i]);
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b)
                    _mm512_storeu_ps(row + b * 16,
                        _mm512_fmadd_ps(kk, _mm512_loadu_ps(delta + b * 16),
                                        _mm512_loadu_ps(row + b * 16)));
            }
        }
    }
}

/* exp for 16 floats (Cephes expf polynomial, ~2e-7 rel error); gcc 11 has no
 * _mm512_exp_ps and numpy's tanh over 0.8M elements is far too slow. */
static inline __m512 q35_exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)), _mm512_set1_ps(-88.0f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)),
                                    _MM_FROUND_TO_NEAREST_INT);
    __m512 r = _mm512_sub_ps(x, _mm512_mul_ps(n, _mm512_set1_ps(0.6931471805599453f)));
    __m512 p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i ni = _mm512_cvtps_epi32(n);
    __m512i e = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(e));
}

/* GELU (tanh approximation), in place.  numpy's tanh over ~0.8M elements costs
 * ~80 ms here, which dominated the vision tower; this is a few ms. */
void q35_gelu_inplace(float *x, int n) {
    const __m512 c0 = _mm512_set1_ps(0.7978845608028654f);
    const __m512 c1 = _mm512_set1_ps(0.044715f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 half = _mm512_set1_ps(0.5f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 v3 = _mm512_mul_ps(_mm512_mul_ps(v, v), v);
        __m512 t = _mm512_mul_ps(c0, _mm512_fmadd_ps(c1, v3, v));
        /* tanh(t) = 1 - 2/(exp(2t)+1) */
        __m512 e = q35_exp512(_mm512_add_ps(t, t));
        __m512 th = _mm512_sub_ps(one, _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e, one)));
        _mm512_storeu_ps(x + i, _mm512_mul_ps(half, _mm512_mul_ps(v, _mm512_add_ps(one, th))));
    }
    for (; i < n; ++i) {
        float v = x[i];
        float t = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(t));
    }
}
