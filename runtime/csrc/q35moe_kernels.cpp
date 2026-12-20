/* C++17 kernels for the Qwen3.5-MoE (35B-A3B) runtime.
 *
 * Everything here is a pure function over caller-provided buffers: weight
 * pointers normally point straight into the read-only memmap of the original
 * Hugging Face safetensors shards (nothing is copied or pre-converted).
 *
 *   q35moe_bf16_gemv   y[T,N] = x[T,K] @ w[N,K]^T        (w is bf16)
 *   q35moe_gptq4_gemv  y[T,N] = x[T,K] @ dequant(qw)^T   (AutoGPTQ pack, group G, symmetric)
 *   q35moe_delta_scan  gated delta rule with GQA head mapping (Hk query heads -> Hv value heads)
 *   q35moe_silu_mul    z = silu(a) * b  (elementwise)
 *   q35moe_add_scaled  y += alpha * x
 *
 * Build: g++ -O3 -march=native -fopenmp -shared -fPIC q35moe_kernels.cpp -o ...
 */
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#if defined(__AVX512F__)
#include <immintrin.h>
#define Q35MOE_AVX512 1
#else
#define Q35MOE_AVX512 0
#endif

extern "C" int q35moe_has_avx512(void) { return Q35MOE_AVX512; }

/* ------------------------------------------------------------------ bf16 */
static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

/* y[t, n] = sum_k x[t, k] * bf16_to_f32(w[n, k]);  w is (N, K) row-major. */
extern "C" void q35moe_bf16_gemv(const float *x, const uint16_t *w, float *y,
                                 int T, int K, int N) {
#pragma omp parallel for schedule(static) if ((int64_t)T * N >= 4096)
    for (int n = 0; n < N; ++n) {
        const uint16_t *wr = w + (size_t)n * K;
        for (int t = 0; t < T; ++t) {
            const float *xr = x + (size_t)t * K;
            float s = 0.0f;
            int k = 0;
#if Q35MOE_AVX512
            __m512 acc = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                __m256i h = _mm256_loadu_si256((const __m256i *)(wr + k));
                __m512i i32 = _mm512_cvtepu16_epi32(h);
                __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(i32, 16));
                acc = _mm512_fmadd_ps(f, _mm512_loadu_ps(xr + k), acc);
            }
            s = _mm512_reduce_add_ps(acc);
#endif
            for (; k < K; ++k) s += bf16_to_f32(wr[k]) * xr[k];
            y[(size_t)t * N + n] = s;
        }
    }
}

/* IEEE half -> float (scalar tail of the int4 kernel; the AVX-512 path uses cvtph). */
static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r;
    memcpy(&r, &f, 4);
    return r;
}

/* ------------------------------------------------------------------ GPTQ int4 */
/* Layout (AutoGPTQ, bits=4, sym, desc_act=false):
 *   qweight (K/8, N) int32 : qweight[k8, o] packs W[k8*8 + j, o] in nibble j (LSB first)
 *   qzeros  (K/G, N/8) int32: qzeros[g, o8] packs zero[g, o8*8 + j] in nibble j
 *   scales  (K/G, N) fp16
 *   W[k, o] = (q[k, o] - zero[k/G, o]) * scales[k/G, o]
 *   acc_g[o] = sum_{k in g} x[k] * q[k, o]
 *   y[o] = sum_g scales[g, o] * (acc_g[o] - zero[g, o] * sum_{k in g} x[k])
 * The group accumulator is scaled only once per group, and q is kept integral
 * until the float conversion in the FMA. Access to qweight is fully sequential
 * (row k8 is N int32 = contiguous) so a cold expert streams from disk once. */
static void gptq4_gemv_t_range(const float *x, const int32_t *qw, const int32_t *qz,
                               const uint16_t *sc16, float *y, int K, int N, int G,
                               int o0, int o1, int zoff) {
    const int ng = K / G;
    const int rpg = G / 8;
    const int W = o1 - o0;
    std::vector<float> acc((size_t)W);
    for (int n = 0; n < W; ++n) y[o0 + n] = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + (size_t)g * G;
        float sumx = 0.0f;
        for (int k = 0; k < G; ++k) sumx += xg[k];
        memset(acc.data(), 0, sizeof(float) * (size_t)W);
        for (int r = 0; r < rpg; ++r) {
            const int32_t *row = qw + ((size_t)g * rpg + r) * N + o0;
            const float *xr = xg + (size_t)r * 8;
            int o = 0;
#if Q35MOE_AVX512
            const __m512 x0 = _mm512_set1_ps(xr[0]), x1 = _mm512_set1_ps(xr[1]);
            const __m512 x2 = _mm512_set1_ps(xr[2]), x3 = _mm512_set1_ps(xr[3]);
            const __m512 x4 = _mm512_set1_ps(xr[4]), x5 = _mm512_set1_ps(xr[5]);
            const __m512 x6 = _mm512_set1_ps(xr[6]), x7 = _mm512_set1_ps(xr[7]);
            const __m512i m15 = _mm512_set1_epi32(0xF);
            for (; o + 16 <= W; o += 16) {
                __m512i v = _mm512_loadu_si512((const __m512i *)(row + o));
                __m512 a = _mm512_loadu_ps(acc.data() + o);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(v, m15)), x0, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 4), m15)), x1, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 8), m15)), x2, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 12), m15)), x3, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 16), m15)), x4, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 20), m15)), x5, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 24), m15)), x6, a);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(v, 28)), x7, a);
                _mm512_storeu_ps(acc.data() + o, a);
            }
#endif
            for (; o < W; ++o) {
                uint32_t v = (uint32_t)row[o];
                float a = acc[o];
                for (int j = 0; j < 8; ++j) a += xr[j] * (float)((v >> (4 * j)) & 0xF);
                acc[o] = a;
            }
        }
        const uint16_t *scg = sc16 + (size_t)g * N + o0;
        const int32_t *qzg = qz + (size_t)g * (N / 8) + o0 / 8;
        int o = 0;
#if Q35MOE_AVX512
        for (; o + 16 <= W; o += 16) {
            __m512 s = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(scg + o)));
            float zf[16];
            const uint32_t w0 = (uint32_t)qzg[o / 8], w1 = (uint32_t)qzg[o / 8 + 1];
            for (int j = 0; j < 8; ++j) {
                zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
                zf[8 + j] = (float)(((w1 >> (4 * j)) & 0xF) + zoff);
            }
            __m512 a = _mm512_sub_ps(_mm512_loadu_ps(acc.data() + o),
                                     _mm512_mul_ps(_mm512_loadu_ps(zf), _mm512_set1_ps(sumx)));
            _mm512_storeu_ps(y + o0 + o, _mm512_fmadd_ps(s, a, _mm512_loadu_ps(y + o0 + o)));
        }
#endif
        for (; o < W; ++o) {
            float s = fp16_to_f32(scg[o]);
            float z = (float)((((uint32_t)qzg[o / 8] >> (4 * (o % 8))) & 0xF) + zoff);
            y[o0 + o] += s * (acc[o] - z * sumx);
        }
    }
}

extern "C" void q35moe_gptq4_gemv(const float *x, const int32_t *qw, const int32_t *qz,
                                  const uint16_t *sc16, float *y,
                                  int T, int K, int N, int G, int zoff) {
    /* zoff: added to every packed zero point.  AutoGPTQ-style checkpoints (e.g.
     * gptqmodel output) store zero-1, so the caller passes zoff=1 there. */
    /* Column-block split (128 outputs each): a hot GEMV uses both cores; a cold
     * expert still streams each qweight row exactly once (blocks are disjoint). */
    const int BLK = 128;
    const int nb = (N + BLK - 1) / BLK;
    for (int t = 0; t < T; ++t) {
        const float *xt = x + (size_t)t * K;
        float *yt = y + (size_t)t * N;
#pragma omp parallel for schedule(static) if (nb > 1 && (int64_t)T * K * N >= 1048576)
        for (int b = 0; b < nb; ++b) {
            const int o0 = b * BLK;
            const int o1 = o0 + BLK < N ? o0 + BLK : N;
            gptq4_gemv_t_range(xt, qw, qz, sc16, yt, K, N, G, o0, o1, zoff);
        }
    }
}

/* ------------------------------------------------------------------ int8 dense GEMV */
/* y[t, n] = scales[n] * sum_k x[t, k] * w_i8[n, k];  w_i8 is (N, K) int8 row-major,
 * scales is (N,) f32 -- per-output-channel symmetric 8-bit. */
extern "C" void q35moe_int8_gemv(const float *x, const int8_t *w, const float *scales,
                                 float *y, int T, int K, int N) {
#pragma omp parallel for schedule(static) if ((int64_t)T * N >= 4096)
    for (int n = 0; n < N; ++n) {
        const int8_t *wr = w + (size_t)n * K;
        for (int t = 0; t < T; ++t) {
            const float *xr = x + (size_t)t * K;
            float s = 0.0f;
            int k = 0;
#if Q35MOE_AVX512
            __m512 acc = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                __m128i b8 = _mm_loadu_si128((const __m128i *)(wr + k));
                __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b8));
                acc = _mm512_fmadd_ps(f, _mm512_loadu_ps(xr + k), acc);
            }
            s = _mm512_reduce_add_ps(acc);
#endif
            for (; k < K; ++k) s += (float)wr[k] * xr[k];
            y[(size_t)t * N + n] = s * scales[n];
        }
    }
}

/* ------------------------------------------------------------------ gated delta rule */
/* q (T,Hk,K) k (T,Hk,K) v (T,Hv,V) g,beta (T,Hv) S (Hv,K,V) f32 in/out, out (T,Hv,V).
 * Head h uses query/key head h*Hk/Hv (torch repeat_interleave semantics). */
#define Q35MOE_MAXV 256
extern "C" void q35moe_delta_scan(const float *q_, const float *k_, const float *v_,
                                  const float *g_, const float *beta_,
                                  float *S, float *out_, int T, int Hk, int Hv, int K, int V) {
    if (V > Q35MOE_MAXV) return;
    const int rep = Hv / Hk;
#pragma omp parallel for schedule(static)
    for (int h = 0; h < Hv; ++h) {
        const int hk = h / rep;
        float *Sh = S + (size_t)h * K * V;
        float kv[Q35MOE_MAXV], oq[Q35MOE_MAXV], delta[Q35MOE_MAXV];
#if Q35MOE_AVX512
        const int nv = V >> 4;
        const int vt0 = nv * 16;               /* scalar tail when V is not a multiple of 16 */
        for (int t = 0; t < T; ++t) {
            const float gval = expf(g_[t * Hv + h]);
            const __m512 gv = _mm512_set1_ps(gval);
            const float *kt = k_ + ((size_t)t * Hk + hk) * K;
            const float *qt = q_ + ((size_t)t * Hk + hk) * K;
            const float *vt = v_ + ((size_t)t * Hv + h) * V;
            const float bt = beta_[t * Hv + h];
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
                for (int j = vt0; j < V; ++j) {
                    float sv = gval * row[j];
                    row[j] = sv;
                    kv[j] += kt[i] * sv;
                    oq[j] += qt[i] * sv;
                }
            }
            for (int b = 0; b < nv; ++b) {
                __m512 d = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + b * 16),
                                                       _mm512_loadu_ps(kv + b * 16)),
                                         _mm512_set1_ps(bt));
                _mm512_storeu_ps(delta + b * 16, d);
                _mm512_storeu_ps(out_ + ((size_t)t * Hv + h) * V + b * 16,
                    _mm512_fmadd_ps(_mm512_set1_ps(qk), d, _mm512_loadu_ps(oq + b * 16)));
            }
            for (int j = vt0; j < V; ++j) {
                delta[j] = (vt[j] - kv[j]) * bt;
                out_[(size_t)(t * Hv + h) * V + j] = oq[j] + qk * delta[j];
            }
            for (int i = 0; i < K; ++i) {
                const __m512 kk = _mm512_set1_ps(kt[i]);
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b)
                    _mm512_storeu_ps(row + b * 16,
                        _mm512_fmadd_ps(kk, _mm512_loadu_ps(delta + b * 16),
                                        _mm512_loadu_ps(row + b * 16)));
                for (int j = vt0; j < V; ++j) row[j] += kt[i] * delta[j];
            }
        }
#else
        for (int t = 0; t < T; ++t) {
            const float gt = expf(g_[t * Hv + h]);
            const float *kt = k_ + ((size_t)t * Hk + hk) * K;
            const float *qt = q_ + ((size_t)t * Hk + hk) * K;
            const float *vt = v_ + ((size_t)t * Hv + h) * V;
            const float bt = beta_[t * Hv + h];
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
            float *ot = out_ + ((size_t)t * Hv + h) * V;
            for (int j = 0; j < V; ++j) ot[j] = 0.0f;
            for (int i = 0; i < K; ++i) {
                const float qq = qt[i];
                const float *row = Sh + (size_t)i * V;
                for (int j = 0; j < V; ++j) ot[j] += qq * row[j];
            }
        }
#endif
    }
    (void)rep;
}

/* ------------------------------------------------------------------ elementwise */
/* a[i] <- silu(a[i]) * b[i] */
extern "C" void q35moe_silu_mul(float *a, const float *b, int n) {
    for (int i = 0; i < n; ++i) {
        float v = a[i];
        a[i] = v / (1.0f + expf(-v)) * b[i];
    }
}

/* y[i] += alpha * x[i] */
extern "C" void q35moe_add_scaled(float *y, const float *x, float alpha, int n) {
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
}