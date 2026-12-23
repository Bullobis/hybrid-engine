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
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

/* Portable export macro: MinGW/MSVC need an explicit dllexport, ELF/Mach-O
 * builds export every non-static symbol by default. */
#if defined(_WIN32)
#define Q35MOE_API __declspec(dllexport)
#else
#define Q35MOE_API
#endif

/* Instruction-set back-ends.  Exactly one of the three vector paths is
 * compiled when the compiler defines the matching macros, otherwise the plain
 * scalar loops below are used (they are still auto-vectorised by the compiler
 * on any other target: ARMv7, RISC-V, PowerPC, ...). */
#if defined(__AVX512F__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define Q35MOE_AVX512 1
#define Q35MOE_AVX2 1
#define Q35MOE_NEON 0
#elif defined(__AVX2__) && defined(__FMA__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__))
#include <immintrin.h>
#define Q35MOE_AVX512 0
#define Q35MOE_AVX2 1
#define Q35MOE_NEON 0
#elif (defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)) && !defined(Q35MOE_NO_NEON)
#include <arm_neon.h>
#define Q35MOE_AVX512 0
#define Q35MOE_AVX2 0
#define Q35MOE_NEON 1
#else
#define Q35MOE_AVX512 0
#define Q35MOE_AVX2 0
#define Q35MOE_NEON 0
#endif

Q35MOE_API extern "C" int q35moe_has_avx512(void) { return Q35MOE_AVX512; }
Q35MOE_API extern "C" int q35moe_has_avx2(void) { return Q35MOE_AVX2; }
Q35MOE_API extern "C" int q35moe_has_neon(void) { return Q35MOE_NEON; }

/* Set the thread count used by the OpenMP loops below (no-op in builds without
 * OpenMP).  Exported as a C function so the Python side never has to guess the
 * name or location of libgomp / libomp / vcomp on the host platform. */
Q35MOE_API extern "C" void q35moe_set_threads(int n) {
#if defined(_OPENMP)
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}
Q35MOE_API extern "C" int q35moe_get_threads(void) {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* Asynchronous read-ahead of weight ranges (normally inside a read-only file mmap).
 * MADV_WILLNEED turned out to block for the whole range on this kernel (measured
 * ~190 MB/s for a 200 MB range), so prefetching is done by one background worker
 * thread that touches the first byte of every 4 KiB page: the page faults happen
 * in the worker while the main thread keeps computing, and the pages stay mapped
 * in the (shared) address space, so the GEMV that follows finds them present.
 * Requests are queued in order and served one range at a time. */
namespace {
struct PfRange { const char *p; size_t len; };
struct PfState {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<PfRange> q;
    bool busy = false;
    bool started = false;
};
/* Intentionally never destroyed: a waiting worker thread must not race with the
 * static destructors of a mutex / condvar during process exit. */
PfState &pf_state() {
    static PfState *s = new PfState();
    return *s;
}

void pf_worker() {
    PfState &S = pf_state();
    const size_t ps = 4096;
    for (;;) {
        PfRange r;
        {
            std::unique_lock<std::mutex> lk(S.mu);
            S.cv.wait(lk, [&S] { return !S.q.empty(); });
            r = S.q.front();
            S.q.pop_front();
            S.busy = true;
        }
        volatile unsigned char sink = 0;
        const volatile char *p = r.p;
        const volatile char *end = r.p + r.len;
        for (; p < end; p += ps) sink ^= *p;
        (void)sink;
        std::lock_guard<std::mutex> lk(S.mu);
        if (S.q.empty()) {
            S.busy = false;
            S.cv.notify_all();
        }
    }
}
}  // namespace

Q35MOE_API extern "C" void q35moe_prefetch_range(const void *ptr, size_t len) {
    if (!ptr || !len) return;
    PfState &S = pf_state();
    const uintptr_t ps = 4096;
    uintptr_t a = (uintptr_t)ptr & ~(ps - 1);
    uintptr_t b = ((uintptr_t)ptr + len + ps - 1) & ~(ps - 1);
    std::lock_guard<std::mutex> lk(S.mu);
    if (!S.started) {
        S.started = true;
        std::thread(pf_worker).detach();
    }
    S.q.push_back(PfRange{(const char *)a, (size_t)(b - a)});
    S.cv.notify_one();
}

/* Drop everything that is still queued (the range currently being touched is
 * finished first).  Called at the start of each layer so a slow disk can never
 * build up a backlog of stale ranges from earlier layers / tokens. */
Q35MOE_API extern "C" void q35moe_prefetch_clear(void) {
    PfState &S = pf_state();
    std::lock_guard<std::mutex> lk(S.mu);
    S.q.clear();
}

/* Block until every queued prefetch range has been touched (used before the
 * underlying mappings are closed and by tests). */
Q35MOE_API extern "C" void q35moe_prefetch_flush(void) {
    PfState &S = pf_state();
    std::unique_lock<std::mutex> lk(S.mu);
    if (!S.started) return;
    S.cv.wait(lk, [&S] { return S.q.empty() && !S.busy; });
}

#if Q35MOE_AVX2 && !Q35MOE_AVX512
static inline float q35moe_hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

/* ------------------------------------------------------------------ bf16 */
static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

/* y[t, n] = sum_k x[t, k] * bf16_to_f32(w[n, k]);  w is (N, K) row-major. */
Q35MOE_API extern "C" void q35moe_bf16_gemv(const float *x, const uint16_t *w, float *y,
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
#elif Q35MOE_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m128i h = _mm_loadu_si128((const __m128i *)(wr + k));
                __m256i i32 = _mm256_cvtepu16_epi32(h);
                __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(i32, 16));
                acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(xr + k), acc);
            }
            s = q35moe_hsum256(acc);
#elif Q35MOE_NEON
            /* bf16 -> f32 is a 16-bit left shift, then two FMA chains (4 lanes each). */
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            for (; k + 8 <= K; k += 8) {
                uint16x8_t h = vld1q_u16(wr + k);
                uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16);
                uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16);
                acc0 = vfmaq_f32(acc0, vreinterpretq_f32_u32(lo), vld1q_f32(xr + k));
                acc1 = vfmaq_f32(acc1, vreinterpretq_f32_u32(hi), vld1q_f32(xr + k + 4));
            }
            s = vaddvq_f32(vaddq_f32(acc0, acc1));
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
static void gptq4_gemv_t_range_generic(const float *x, const int32_t *qw, const int32_t *qz,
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
            /* 32 output columns per step: two independent accumulator chains
             * (a0/a1) hide the FMA latency that one serial chain would expose. */
            const __m512 x0 = _mm512_set1_ps(xr[0]), x1 = _mm512_set1_ps(xr[1]);
            const __m512 x2 = _mm512_set1_ps(xr[2]), x3 = _mm512_set1_ps(xr[3]);
            const __m512 x4 = _mm512_set1_ps(xr[4]), x5 = _mm512_set1_ps(xr[5]);
            const __m512 x6 = _mm512_set1_ps(xr[6]), x7 = _mm512_set1_ps(xr[7]);
            const __m512i m15 = _mm512_set1_epi32(0xF);
#define Q35MOE_Q4_FMA512(a, v, j, sh) \
            (a) = _mm512_fmadd_ps( \
                _mm512_cvtepi32_ps((sh) == 0 ? _mm512_and_si512((v), m15) \
                                             : _mm512_and_si512(_mm512_srli_epi32((v), (sh)), m15)), \
                x##j, (a))
            for (; o + 32 <= W; o += 32) {
                __m512i v0 = _mm512_loadu_si512((const __m512i *)(row + o));
                __m512i v1 = _mm512_loadu_si512((const __m512i *)(row + o + 16));
                __m512 a0 = _mm512_loadu_ps(acc.data() + o);
                __m512 a1 = _mm512_loadu_ps(acc.data() + o + 16);
                Q35MOE_Q4_FMA512(a0, v0, 0, 0);  Q35MOE_Q4_FMA512(a1, v1, 0, 0);
                Q35MOE_Q4_FMA512(a0, v0, 1, 4);  Q35MOE_Q4_FMA512(a1, v1, 1, 4);
                Q35MOE_Q4_FMA512(a0, v0, 2, 8);  Q35MOE_Q4_FMA512(a1, v1, 2, 8);
                Q35MOE_Q4_FMA512(a0, v0, 3, 12); Q35MOE_Q4_FMA512(a1, v1, 3, 12);
                Q35MOE_Q4_FMA512(a0, v0, 4, 16); Q35MOE_Q4_FMA512(a1, v1, 4, 16);
                Q35MOE_Q4_FMA512(a0, v0, 5, 20); Q35MOE_Q4_FMA512(a1, v1, 5, 20);
                Q35MOE_Q4_FMA512(a0, v0, 6, 24); Q35MOE_Q4_FMA512(a1, v1, 6, 24);
                Q35MOE_Q4_FMA512(a0, v0, 7, 28); Q35MOE_Q4_FMA512(a1, v1, 7, 28);
                _mm512_storeu_ps(acc.data() + o, a0);
                _mm512_storeu_ps(acc.data() + o + 16, a1);
            }
#undef Q35MOE_Q4_FMA512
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
#elif Q35MOE_AVX2
            /* 32 output columns per step with four independent FMA chains (a0..a3);
             * 8-wide tail follows.  xr[j] is broadcast once per j and reused by all
             * four chains, which keeps register pressure under the 16-ymm budget. */
            const __m256 x0 = _mm256_set1_ps(xr[0]), x1 = _mm256_set1_ps(xr[1]);
            const __m256 x2 = _mm256_set1_ps(xr[2]), x3 = _mm256_set1_ps(xr[3]);
            const __m256 x4 = _mm256_set1_ps(xr[4]), x5 = _mm256_set1_ps(xr[5]);
            const __m256 x6 = _mm256_set1_ps(xr[6]), x7 = _mm256_set1_ps(xr[7]);
            const __m256i m15 = _mm256_set1_epi32(0xF);
#define Q35MOE_Q4_FMA256(a, v, j, sh) \
            (a) = _mm256_fmadd_ps( \
                _mm256_cvtepi32_ps((sh) == 0 ? _mm256_and_si256((v), m15) \
                                             : _mm256_and_si256(_mm256_srli_epi32((v), (sh)), m15)), \
                x##j, (a))
            for (; o + 32 <= W; o += 32) {
                __m256i v0 = _mm256_loadu_si256((const __m256i *)(row + o));
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(row + o + 8));
                __m256i v2 = _mm256_loadu_si256((const __m256i *)(row + o + 16));
                __m256i v3 = _mm256_loadu_si256((const __m256i *)(row + o + 24));
                __m256 a0 = _mm256_loadu_ps(acc.data() + o);
                __m256 a1 = _mm256_loadu_ps(acc.data() + o + 8);
                __m256 a2 = _mm256_loadu_ps(acc.data() + o + 16);
                __m256 a3 = _mm256_loadu_ps(acc.data() + o + 24);
                Q35MOE_Q4_FMA256(a0, v0, 0, 0);  Q35MOE_Q4_FMA256(a1, v1, 0, 0);
                Q35MOE_Q4_FMA256(a2, v2, 0, 0);  Q35MOE_Q4_FMA256(a3, v3, 0, 0);
                Q35MOE_Q4_FMA256(a0, v0, 1, 4);  Q35MOE_Q4_FMA256(a1, v1, 1, 4);
                Q35MOE_Q4_FMA256(a2, v2, 1, 4);  Q35MOE_Q4_FMA256(a3, v3, 1, 4);
                Q35MOE_Q4_FMA256(a0, v0, 2, 8);  Q35MOE_Q4_FMA256(a1, v1, 2, 8);
                Q35MOE_Q4_FMA256(a2, v2, 2, 8);  Q35MOE_Q4_FMA256(a3, v3, 2, 8);
                Q35MOE_Q4_FMA256(a0, v0, 3, 12); Q35MOE_Q4_FMA256(a1, v1, 3, 12);
                Q35MOE_Q4_FMA256(a2, v2, 3, 12); Q35MOE_Q4_FMA256(a3, v3, 3, 12);
                Q35MOE_Q4_FMA256(a0, v0, 4, 16); Q35MOE_Q4_FMA256(a1, v1, 4, 16);
                Q35MOE_Q4_FMA256(a2, v2, 4, 16); Q35MOE_Q4_FMA256(a3, v3, 4, 16);
                Q35MOE_Q4_FMA256(a0, v0, 5, 20); Q35MOE_Q4_FMA256(a1, v1, 5, 20);
                Q35MOE_Q4_FMA256(a2, v2, 5, 20); Q35MOE_Q4_FMA256(a3, v3, 5, 20);
                Q35MOE_Q4_FMA256(a0, v0, 6, 24); Q35MOE_Q4_FMA256(a1, v1, 6, 24);
                Q35MOE_Q4_FMA256(a2, v2, 6, 24); Q35MOE_Q4_FMA256(a3, v3, 6, 24);
                Q35MOE_Q4_FMA256(a0, v0, 7, 28); Q35MOE_Q4_FMA256(a1, v1, 7, 28);
                Q35MOE_Q4_FMA256(a2, v2, 7, 28); Q35MOE_Q4_FMA256(a3, v3, 7, 28);
                _mm256_storeu_ps(acc.data() + o, a0);
                _mm256_storeu_ps(acc.data() + o + 8, a1);
                _mm256_storeu_ps(acc.data() + o + 16, a2);
                _mm256_storeu_ps(acc.data() + o + 24, a3);
            }
            for (; o + 8 <= W; o += 8) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(row + o));
                __m256 a = _mm256_loadu_ps(acc.data() + o);
                Q35MOE_Q4_FMA256(a, v, 0, 0);  Q35MOE_Q4_FMA256(a, v, 1, 4);
                Q35MOE_Q4_FMA256(a, v, 2, 8);  Q35MOE_Q4_FMA256(a, v, 3, 12);
                Q35MOE_Q4_FMA256(a, v, 4, 16); Q35MOE_Q4_FMA256(a, v, 5, 20);
                Q35MOE_Q4_FMA256(a, v, 6, 24); Q35MOE_Q4_FMA256(a, v, 7, 28);
                _mm256_storeu_ps(acc.data() + o, a);
            }
#undef Q35MOE_Q4_FMA256
#elif Q35MOE_NEON
            /* 16 output columns per step, four 4-lane accumulator chains.  Same
             * nibble decode as the x86 paths: a packed int32 holds 8 nibbles of
             * one output column; (v >> 4j) & 0xF is the unsigned integer q. */
            {
                const uint32x4_t m15v = vdupq_n_u32(0xFu);
                const float32x4_t xv0 = vdupq_n_f32(xr[0]), xv1 = vdupq_n_f32(xr[1]);
                const float32x4_t xv2 = vdupq_n_f32(xr[2]), xv3 = vdupq_n_f32(xr[3]);
                const float32x4_t xv4 = vdupq_n_f32(xr[4]), xv5 = vdupq_n_f32(xr[5]);
                const float32x4_t xv6 = vdupq_n_f32(xr[6]), xv7 = vdupq_n_f32(xr[7]);
#define Q35MOE_Q4_FMAQ0(a, v, j) do { \
                    (a) = vfmaq_f32((a), vcvtq_f32_u32(vandq_u32((v), m15v)), xv##j); \
                } while (0)
#define Q35MOE_Q4_FMAQ(a, v, j, sh) do { \
                    (a) = vfmaq_f32((a), vcvtq_f32_u32(vandq_u32(vshrq_n_u32((v), sh), m15v)), xv##j); \
                } while (0)
                for (; o + 16 <= W; o += 16) {
                    uint32x4_t v0 = vld1q_u32((const uint32_t *)(row + o));
                    uint32x4_t v1 = vld1q_u32((const uint32_t *)(row + o + 4));
                    uint32x4_t v2 = vld1q_u32((const uint32_t *)(row + o + 8));
                    uint32x4_t v3 = vld1q_u32((const uint32_t *)(row + o + 12));
                    float32x4_t a0 = vld1q_f32(acc.data() + o);
                    float32x4_t a1 = vld1q_f32(acc.data() + o + 4);
                    float32x4_t a2 = vld1q_f32(acc.data() + o + 8);
                    float32x4_t a3 = vld1q_f32(acc.data() + o + 12);
                    Q35MOE_Q4_FMAQ0(a0, v0, 0);  Q35MOE_Q4_FMAQ0(a1, v1, 0);
                    Q35MOE_Q4_FMAQ0(a2, v2, 0);  Q35MOE_Q4_FMAQ0(a3, v3, 0);
                    Q35MOE_Q4_FMAQ(a0, v0, 1, 4);  Q35MOE_Q4_FMAQ(a1, v1, 1, 4);
                    Q35MOE_Q4_FMAQ(a2, v2, 1, 4);  Q35MOE_Q4_FMAQ(a3, v3, 1, 4);
                    Q35MOE_Q4_FMAQ(a0, v0, 2, 8);  Q35MOE_Q4_FMAQ(a1, v1, 2, 8);
                    Q35MOE_Q4_FMAQ(a2, v2, 2, 8);  Q35MOE_Q4_FMAQ(a3, v3, 2, 8);
                    Q35MOE_Q4_FMAQ(a0, v0, 3, 12); Q35MOE_Q4_FMAQ(a1, v1, 3, 12);
                    Q35MOE_Q4_FMAQ(a2, v2, 3, 12); Q35MOE_Q4_FMAQ(a3, v3, 3, 12);
                    Q35MOE_Q4_FMAQ(a0, v0, 4, 16); Q35MOE_Q4_FMAQ(a1, v1, 4, 16);
                    Q35MOE_Q4_FMAQ(a2, v2, 4, 16); Q35MOE_Q4_FMAQ(a3, v3, 4, 16);
                    Q35MOE_Q4_FMAQ(a0, v0, 5, 20); Q35MOE_Q4_FMAQ(a1, v1, 5, 20);
                    Q35MOE_Q4_FMAQ(a2, v2, 5, 20); Q35MOE_Q4_FMAQ(a3, v3, 5, 20);
                    Q35MOE_Q4_FMAQ(a0, v0, 6, 24); Q35MOE_Q4_FMAQ(a1, v1, 6, 24);
                    Q35MOE_Q4_FMAQ(a2, v2, 6, 24); Q35MOE_Q4_FMAQ(a3, v3, 6, 24);
                    Q35MOE_Q4_FMAQ(a0, v0, 7, 28); Q35MOE_Q4_FMAQ(a1, v1, 7, 28);
                    Q35MOE_Q4_FMAQ(a2, v2, 7, 28); Q35MOE_Q4_FMAQ(a3, v3, 7, 28);
                    vst1q_f32(acc.data() + o, a0);
                    vst1q_f32(acc.data() + o + 4, a1);
                    vst1q_f32(acc.data() + o + 8, a2);
                    vst1q_f32(acc.data() + o + 12, a3);
                }
#undef Q35MOE_Q4_FMAQ
#undef Q35MOE_Q4_FMAQ0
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
#elif Q35MOE_AVX2
        for (; o + 8 <= W; o += 8) {
            __m256 s = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(scg + o)));
            const uint32_t w0 = (uint32_t)qzg[o / 8];
            float zf[8];
            for (int j = 0; j < 8; ++j) zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
            __m256 a = _mm256_sub_ps(_mm256_loadu_ps(acc.data() + o),
                                     _mm256_mul_ps(_mm256_loadu_ps(zf), _mm256_set1_ps(sumx)));
            _mm256_storeu_ps(y + o0 + o, _mm256_fmadd_ps(s, a, _mm256_loadu_ps(y + o0 + o)));
        }
#elif Q35MOE_NEON
        for (; o + 4 <= W; o += 4) {
            float32x4_t s = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(scg + o)));
            float zf[4];
            for (int j = 0; j < 4; ++j) {
                const int col = o + j;
                zf[j] = (float)((((uint32_t)qzg[col / 8] >> (4 * (col % 8))) & 0xF) + zoff);
            }
            float32x4_t a = vsubq_f32(vld1q_f32(acc.data() + o),
                                       vmulq_f32(vld1q_f32(zf), vdupq_n_f32(sumx)));
            vst1q_f32(y + o0 + o, vfmaq_f32(vld1q_f32(y + o0 + o), s, a));
        }
#endif
        for (; o < W; ++o) {
            float s = fp16_to_f32(scg[o]);
            float z = (float)((((uint32_t)qzg[o / 8] >> (4 * (o % 8))) & 0xF) + zoff);
            y[o0 + o] += s * (acc[o] - z * sumx);
        }
    }
}

#if Q35MOE_AVX2
/* Fused kernel for output blocks whose width is a multiple of 32.
 * Loop order is (column block of 32, group, 8-value row): the 32 accumulators
 * stay in vector registers for the whole group (no acc[] array in memory) and
 * the scale/zero epilogue runs immediately, so per group the memory traffic is
 * only the packed weights, the scales/zeros and one read-modify-write of y.
 * The generic kernel above is kept for blocks that are not a multiple of 32. */
static void gptq4_gemv_t_range_fast32(const float *x, const int32_t *qw, const int32_t *qz,
                                      const uint16_t *sc16, float *y, int K, int N, int G,
                                      int o0, int o1, int zoff) {
    const int ng = K / G;
    const int rpg = G / 8;
    const int W = o1 - o0;
    for (int n = 0; n < W; ++n) y[o0 + n] = 0.0f;   /* the kernel accumulates into y */
    float sumx[4096];
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + (size_t)g * G;
        float s = 0.0f;
        for (int k = 0; k < G; ++k) s += xg[k];
        sumx[g] = s;
    }
    for (int o = 0; o < W; o += 32) {
        const int col = o0 + o;
        for (int g = 0; g < ng; ++g) {
            const float *xg = x + (size_t)g * G;
            const uint16_t *scg = sc16 + (size_t)g * N + col;
            const int32_t *qzg = qz + (size_t)g * (N / 8) + col / 8;
            const float sx = sumx[g];
            float *yp = y + col;
#if Q35MOE_AVX512
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            const __m512i m15 = _mm512_set1_epi32(0xF);
            for (int r = 0; r < rpg; ++r) {
                const float *xr = xg + (size_t)r * 8;
                const int32_t *row = qw + ((size_t)g * rpg + r) * N + col;
                __m512i v0 = _mm512_loadu_si512((const __m512i *)(row));
                __m512i v1 = _mm512_loadu_si512((const __m512i *)(row + 16));
#define Q35MOE_F512(a, v, j, sh) do { \
                    const __m512 xj = _mm512_set1_ps(xr[(j)]); \
                    __m512i t = ((sh) == 0) ? _mm512_and_si512((v), m15) \
                                            : _mm512_and_si512(_mm512_srli_epi32((v), (sh)), m15); \
                    (a) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(t), xj, (a)); \
                } while (0)
                Q35MOE_F512(a0, v0, 0, 0);  Q35MOE_F512(a1, v1, 0, 0);
                Q35MOE_F512(a0, v0, 1, 4);  Q35MOE_F512(a1, v1, 1, 4);
                Q35MOE_F512(a0, v0, 2, 8);  Q35MOE_F512(a1, v1, 2, 8);
                Q35MOE_F512(a0, v0, 3, 12); Q35MOE_F512(a1, v1, 3, 12);
                Q35MOE_F512(a0, v0, 4, 16); Q35MOE_F512(a1, v1, 4, 16);
                Q35MOE_F512(a0, v0, 5, 20); Q35MOE_F512(a1, v1, 5, 20);
                Q35MOE_F512(a0, v0, 6, 24); Q35MOE_F512(a1, v1, 6, 24);
                Q35MOE_F512(a0, v0, 7, 28); Q35MOE_F512(a1, v1, 7, 28);
            }
#undef Q35MOE_F512
            for (int c = 0; c < 32; c += 16) {
                __m512 s = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(scg + c)));
                const uint32_t w0 = (uint32_t)qzg[c / 8];
                const uint32_t w1 = (uint32_t)qzg[c / 8 + 1];
                float zf[16];
                for (int j = 0; j < 8; ++j) {
                    zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
                    zf[8 + j] = (float)(((w1 >> (4 * j)) & 0xF) + zoff);
                }
                __m512 ac = c == 0 ? a0 : a1;
                __m512 v = _mm512_sub_ps(ac, _mm512_mul_ps(_mm512_loadu_ps(zf), _mm512_set1_ps(sx)));
                _mm512_storeu_ps(yp + c, _mm512_fmadd_ps(s, v, _mm512_loadu_ps(yp + c)));
            }
#else  /* AVX2 + FMA */
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            const __m256i m15 = _mm256_set1_epi32(0xF);
            for (int r = 0; r < rpg; ++r) {
                const float *xr = xg + (size_t)r * 8;
                const int32_t *row = qw + ((size_t)g * rpg + r) * N + col;
                __m256i v0 = _mm256_loadu_si256((const __m256i *)(row));
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(row + 8));
                __m256i v2 = _mm256_loadu_si256((const __m256i *)(row + 16));
                __m256i v3 = _mm256_loadu_si256((const __m256i *)(row + 24));
#define Q35MOE_F256(a, v, xj, sh) do { \
                    __m256i t = ((sh) == 0) ? _mm256_and_si256((v), m15) \
                                            : _mm256_and_si256(_mm256_srli_epi32((v), (sh)), m15); \
                    (a) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), (xj), (a)); \
                } while (0)
#define Q35MOE_F256_J(j, sh) do { \
                    const __m256 xj = _mm256_broadcast_ss(xr + (j)); \
                    Q35MOE_F256(a0, v0, xj, (sh)); Q35MOE_F256(a1, v1, xj, (sh)); \
                    Q35MOE_F256(a2, v2, xj, (sh)); Q35MOE_F256(a3, v3, xj, (sh)); \
                } while (0)
                Q35MOE_F256_J(0, 0);  Q35MOE_F256_J(1, 4);
                Q35MOE_F256_J(2, 8);  Q35MOE_F256_J(3, 12);
                Q35MOE_F256_J(4, 16); Q35MOE_F256_J(5, 20);
                Q35MOE_F256_J(6, 24); Q35MOE_F256_J(7, 28);
#undef Q35MOE_F256_J
#undef Q35MOE_F256
            }
            for (int c = 0; c < 32; c += 8) {
                __m256 s = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(scg + c)));
                const uint32_t w0 = (uint32_t)qzg[c / 8];
                float zf[8];
                for (int j = 0; j < 8; ++j) zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
                __m256 ac = c == 0 ? a0 : (c == 8 ? a1 : (c == 16 ? a2 : a3));
                __m256 v = _mm256_sub_ps(ac, _mm256_mul_ps(_mm256_loadu_ps(zf), _mm256_set1_ps(sx)));
                _mm256_storeu_ps(yp + c, _mm256_fmadd_ps(s, v, _mm256_loadu_ps(yp + c)));
            }
#endif
        }
    }
}

static void gptq4_gemv_t_range(const float *x, const int32_t *qw, const int32_t *qz,
                               const uint16_t *sc16, float *y, int K, int N, int G,
                               int o0, int o1, int zoff) {
    if (((o1 - o0) & 31) == 0 && (o0 & 31) == 0 && (K / G) <= 4096)
        gptq4_gemv_t_range_fast32(x, qw, qz, sc16, y, K, N, G, o0, o1, zoff);
    else
        gptq4_gemv_t_range_generic(x, qw, qz, sc16, y, K, N, G, o0, o1, zoff);
}
#else
static void gptq4_gemv_t_range(const float *x, const int32_t *qw, const int32_t *qz,
                               const uint16_t *sc16, float *y, int K, int N, int G,
                               int o0, int o1, int zoff) {
    gptq4_gemv_t_range_generic(x, qw, qz, sc16, y, K, N, G, o0, o1, zoff);
}
#endif

Q35MOE_API extern "C" void q35moe_gptq4_gemv(const float *x, const int32_t *qw, const int32_t *qz,
                                  const uint16_t *sc16, float *y,
                                  int T, int K, int N, int G, int zoff) {
    /* zoff: added to every packed zero point.  AutoGPTQ-style checkpoints (e.g.
     * gptqmodel output) store zero-1, so the caller passes zoff=1 there. */
    /* Column-block split (128 outputs each): a hot GEMV uses both cores; a cold
     * expert still streams each qweight row exactly once (blocks are disjoint). */
    const int BLK = 128;
    const int nb = (N + BLK - 1) / BLK;
    /* block outer, token inner: one column block of the weights is swept for
     * all T tokens back to back, so for prefill it stays in L2 between them. */
#pragma omp parallel for schedule(static) if (nb > 1 && (int64_t)T * K * N >= 1048576)
    for (int b = 0; b < nb; ++b) {
        const int o0 = b * BLK;
        const int o1 = o0 + BLK < N ? o0 + BLK : N;
        for (int t = 0; t < T; ++t)
            gptq4_gemv_t_range(x + (size_t)t * K, qw, qz, sc16, y + (size_t)t * N,
                               K, N, G, o0, o1, zoff);
    }
}

/* ------------------------------------------------------------------ GPTQ int4 with int8 activations (Q4 x Q8) */
/* Same maths as q35moe_gptq4_gemv, but first quantise each activation row to
 * int8 with one scale per quantization group (Q8_0-style, block = G):
 *     x[k] ~= ax[g] * xq[k],   xq[k] in [-127, 127]
 *     y[t,o] += sc[g,o] * ax[g] * ( sum_{k in g} xq[k]*q[k,o] - z[g,o] * sumxq[g] )
 * The integer dot product maps directly onto AVX-512 VNNI (vpdpbusd) or AVX2
 * vpmaddubsw+vpmaddwd: one packed AutoGPTQ int32 holds eight nibbles q0..q7 of
 * ONE output column, so (v & 0x0F0F0F0F) carries the unsigned bytes
 * q0,q2,q4,q6 and ((v>>4) & 0x0F0F0F0F) the bytes q1,q3,q5,q7.  The matching
 * quantised activations are the signed bytes x0,x2,x4,x6 / x1,x3,x5,x7
 * broadcast as one 32-bit lane.  Weights are read from the original layout. */
static void quantize_act_q8(const float *x, int8_t *xq, float *ax, float *sumxq, int K, int G) {
    const int ng = K / G;
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + (size_t)g * G;
        float am = 0.0f;
        for (int k = 0; k < G; ++k) {
            const float a = fabsf(xg[k]);
            if (a > am) am = a;
        }
        const float s = am > 0.0f ? am / 127.0f : 0.0f;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        ax[g] = s;
        int8_t *q = xq + (size_t)g * G;
        int isum = 0;
        for (int k = 0; k < G; ++k) {
            int v = (int)lrintf(xg[k] * inv);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            q[k] = (int8_t)v;
            isum += v;
        }
        sumxq[g] = (float)isum;
    }
}

static void gptq4_gemv_q8_range_generic(const int8_t *xq, const float *ax, const float *sumxq,
                                        const int32_t *qw, const int32_t *qz, const uint16_t *sc16,
                                        float *y, int T, int K, int N, int G, int o0, int o1, int zoff) {
    const int ng = K / G;
    const int rpg = G / 8;
    const int W = o1 - o0;
    for (int t = 0; t < T; ++t) {
        const int8_t *xqt = xq + (size_t)t * K;
        const float *axt = ax + (size_t)t * ng;
        const float *sqt = sumxq + (size_t)t * ng;
        float *yt = y + (size_t)t * N + o0;
        for (int n = 0; n < W; ++n) {
            float acc = 0.0f;
            const int col = o0 + n;
            for (int g = 0; g < ng; ++g) {
                int is = 0;
                for (int r = 0; r < rpg; ++r) {
                    const uint32_t v = (uint32_t)qw[((size_t)g * rpg + r) * N + col];
                    const int8_t *xr = xqt + (size_t)g * G + (size_t)r * 8;
                    for (int j = 0; j < 8; ++j)
                        is += (int)((v >> (4 * j)) & 0xF) * (int)xr[j];
                }
                const float sc = fp16_to_f32(sc16[(size_t)g * N + col]);
                const int z = (int)((((uint32_t)qz[(size_t)g * (N / 8) + col / 8] >> (4 * (col % 8))) & 0xF) + zoff);
                acc += sc * axt[g] * ((float)is - (float)z * sqt[g]);
            }
            yt[n] = acc;
        }
    }
}

#if Q35MOE_AVX2
static void gptq4_gemv_q8_range(const int8_t *xq, const float *ax, const float *sumxq,
                                const int32_t *qw, const int32_t *qz, const uint16_t *sc16,
                                float *y, int T, int K, int N, int G, int o0, int o1, int zoff) {
    const int ng = K / G;
    const int rpg = G / 8;
    const int W = o1 - o0;
#if Q35MOE_AVX512 && defined(__AVX512VNNI__)
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < W; ++o) y[(size_t)t * N + o0 + o] = 0.0f;
    const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
    const int TB = 4;
    for (int o = 0; o < W; o += 32) {
        const int col = o0 + o;
        const int32_t *qwc = qw + col;
        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tb = (T - t0) < TB ? (T - t0) : TB;
            for (int g = 0; g < ng; ++g) {
                __m512i a0[TB], a1[TB];
                for (int tt = 0; tt < tb; ++tt) {
                    a0[tt] = _mm512_setzero_si512();
                    a1[tt] = _mm512_setzero_si512();
                }
                const int32_t *qwg = qwc + (size_t)g * rpg * N;
                for (int r = 0; r < rpg; ++r) {
                    const int32_t *row = qwg + (size_t)r * N;
                    const __m512i v0 = _mm512_loadu_si512((const __m512i *)row);
                    const __m512i v1 = _mm512_loadu_si512((const __m512i *)(row + 16));
                    const __m512i l0 = _mm512_and_si512(v0, m0f);
                    const __m512i h0 = _mm512_and_si512(_mm512_srli_epi32(v0, 4), m0f);
                    const __m512i l1 = _mm512_and_si512(v1, m0f);
                    const __m512i h1 = _mm512_and_si512(_mm512_srli_epi32(v1, 4), m0f);
                    for (int tt = 0; tt < tb; ++tt) {
                        const int8_t *xr = xq + (size_t)(t0 + tt) * K + (size_t)g * G + (size_t)r * 8;
                        const uint32_t e = (uint32_t)(uint8_t)xr[0] | ((uint32_t)(uint8_t)xr[2] << 8) |
                                           ((uint32_t)(uint8_t)xr[4] << 16) | ((uint32_t)(uint8_t)xr[6] << 24);
                        const uint32_t od = (uint32_t)(uint8_t)xr[1] | ((uint32_t)(uint8_t)xr[3] << 8) |
                                            ((uint32_t)(uint8_t)xr[5] << 16) | ((uint32_t)(uint8_t)xr[7] << 24);
                        const __m512i xe = _mm512_set1_epi32((int)e);
                        const __m512i xo = _mm512_set1_epi32((int)od);
                        a0[tt] = _mm512_dpbusd_epi32(a0[tt], l0, xe);
                        a0[tt] = _mm512_dpbusd_epi32(a0[tt], h0, xo);
                        a1[tt] = _mm512_dpbusd_epi32(a1[tt], l1, xe);
                        a1[tt] = _mm512_dpbusd_epi32(a1[tt], h1, xo);
                    }
                }
                const uint16_t *scg = sc16 + (size_t)g * N + col;
                const int32_t *qzg = qz + (size_t)g * (N / 8) + (size_t)col / 8;
                for (int c = 0; c < 32; c += 16) {
                    const __m512 s = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(scg + c)));
                    const uint32_t w0 = (uint32_t)qzg[c / 8], w1 = (uint32_t)qzg[c / 8 + 1];
                    float zf[16];
                    for (int j = 0; j < 8; ++j) {
                        zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
                        zf[8 + j] = (float)(((w1 >> (4 * j)) & 0xF) + zoff);
                    }
                    const __m512 zv = _mm512_loadu_ps(zf);
                    for (int tt = 0; tt < tb; ++tt) {
                        const float sx = sumxq[(size_t)(t0 + tt) * ng + g];
                        const float axv = ax[(size_t)(t0 + tt) * ng + g];
                        const __m512 ac = c == 0 ? _mm512_cvtepi32_ps(a0[tt]) : _mm512_cvtepi32_ps(a1[tt]);
                        const __m512 v = _mm512_mul_ps(
                            _mm512_mul_ps(s, _mm512_sub_ps(ac, _mm512_mul_ps(zv, _mm512_set1_ps(sx)))),
                            _mm512_set1_ps(axv));
                        float *yp = y + (size_t)(t0 + tt) * N + col + c;
                        _mm512_storeu_ps(yp, _mm512_add_ps(_mm512_loadu_ps(yp), v));
                    }
                }
            }
        }
    }
#elif Q35MOE_AVX512
    /* AVX-512 without VNNI: vpmaddubsw + vpmaddwd gives the same integer sums
     * (pair sums are at most 2*15*127 = 3810, far below int16 saturation). */
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < W; ++o) y[(size_t)t * N + o0 + o] = 0.0f;
    const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i one16 = _mm512_set1_epi16(1);
    const int TB = 4;
    for (int o = 0; o < W; o += 32) {
        const int col = o0 + o;
        const int32_t *qwc = qw + col;
        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tb = (T - t0) < TB ? (T - t0) : TB;
            for (int g = 0; g < ng; ++g) {
                __m512i a0[TB], a1[TB];
                for (int tt = 0; tt < tb; ++tt) {
                    a0[tt] = _mm512_setzero_si512();
                    a1[tt] = _mm512_setzero_si512();
                }
                const int32_t *qwg = qwc + (size_t)g * rpg * N;
                for (int r = 0; r < rpg; ++r) {
                    const int32_t *row = qwg + (size_t)r * N;
                    const __m512i v0 = _mm512_loadu_si512((const __m512i *)row);
                    const __m512i v1 = _mm512_loadu_si512((const __m512i *)(row + 16));
                    const __m512i l0 = _mm512_and_si512(v0, m0f);
                    const __m512i h0 = _mm512_and_si512(_mm512_srli_epi32(v0, 4), m0f);
                    const __m512i l1 = _mm512_and_si512(v1, m0f);
                    const __m512i h1 = _mm512_and_si512(_mm512_srli_epi32(v1, 4), m0f);
                    for (int tt = 0; tt < tb; ++tt) {
                        const int8_t *xr = xq + (size_t)(t0 + tt) * K + (size_t)g * G + (size_t)r * 8;
                        const uint32_t e = (uint32_t)(uint8_t)xr[0] | ((uint32_t)(uint8_t)xr[2] << 8) |
                                           ((uint32_t)(uint8_t)xr[4] << 16) | ((uint32_t)(uint8_t)xr[6] << 24);
                        const uint32_t od = (uint32_t)(uint8_t)xr[1] | ((uint32_t)(uint8_t)xr[3] << 8) |
                                            ((uint32_t)(uint8_t)xr[5] << 16) | ((uint32_t)(uint8_t)xr[7] << 24);
                        const __m512i xe = _mm512_set1_epi32((int)e);
                        const __m512i xo = _mm512_set1_epi32((int)od);
                        a0[tt] = _mm512_add_epi32(a0[tt], _mm512_madd_epi16(_mm512_maddubs_epi16(l0, xe), one16));
                        a0[tt] = _mm512_add_epi32(a0[tt], _mm512_madd_epi16(_mm512_maddubs_epi16(h0, xo), one16));
                        a1[tt] = _mm512_add_epi32(a1[tt], _mm512_madd_epi16(_mm512_maddubs_epi16(l1, xe), one16));
                        a1[tt] = _mm512_add_epi32(a1[tt], _mm512_madd_epi16(_mm512_maddubs_epi16(h1, xo), one16));
                    }
                }
                const uint16_t *scg = sc16 + (size_t)g * N + col;
                const int32_t *qzg = qz + (size_t)g * (N / 8) + (size_t)col / 8;
                for (int c = 0; c < 32; c += 16) {
                    const __m512 s = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(scg + c)));
                    const uint32_t w0 = (uint32_t)qzg[c / 8], w1 = (uint32_t)qzg[c / 8 + 1];
                    float zf[16];
                    for (int j = 0; j < 8; ++j) {
                        zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
                        zf[8 + j] = (float)(((w1 >> (4 * j)) & 0xF) + zoff);
                    }
                    const __m512 zv = _mm512_loadu_ps(zf);
                    for (int tt = 0; tt < tb; ++tt) {
                        const float sx = sumxq[(size_t)(t0 + tt) * ng + g];
                        const float axv = ax[(size_t)(t0 + tt) * ng + g];
                        const __m512 ac = c == 0 ? _mm512_cvtepi32_ps(a0[tt]) : _mm512_cvtepi32_ps(a1[tt]);
                        const __m512 v = _mm512_mul_ps(
                            _mm512_mul_ps(s, _mm512_sub_ps(ac, _mm512_mul_ps(zv, _mm512_set1_ps(sx)))),
                            _mm512_set1_ps(axv));
                        float *yp = y + (size_t)(t0 + tt) * N + col + c;
                        _mm512_storeu_ps(yp, _mm512_add_ps(_mm512_loadu_ps(yp), v));
                    }
                }
            }
        }
    }
#else  /* AVX2: vpmaddubsw + vpmaddwd */
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < W; ++o) y[(size_t)t * N + o0 + o] = 0.0f;
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i one16 = _mm256_set1_epi16(1);
    const int TB = 2;
    for (int o = 0; o < W; o += 32) {
        const int col = o0 + o;
        const int32_t *qwc = qw + col;
        for (int t0 = 0; t0 < T; t0 += TB) {
            const int tb = (T - t0) < TB ? (T - t0) : TB;
            for (int g = 0; g < ng; ++g) {
                __m256i a0[TB], a1[TB], a2[TB], a3[TB];
                for (int tt = 0; tt < tb; ++tt) {
                    a0[tt] = _mm256_setzero_si256(); a1[tt] = _mm256_setzero_si256();
                    a2[tt] = _mm256_setzero_si256(); a3[tt] = _mm256_setzero_si256();
                }
                const int32_t *qwg = qwc + (size_t)g * rpg * N;
                for (int r = 0; r < rpg; ++r) {
                    const int32_t *row = qwg + (size_t)r * N;
                    const __m256i v0 = _mm256_loadu_si256((const __m256i *)row);
                    const __m256i v1 = _mm256_loadu_si256((const __m256i *)(row + 8));
                    const __m256i v2 = _mm256_loadu_si256((const __m256i *)(row + 16));
                    const __m256i v3 = _mm256_loadu_si256((const __m256i *)(row + 24));
                    const __m256i l0 = _mm256_and_si256(v0, m0f), h0 = _mm256_and_si256(_mm256_srli_epi32(v0, 4), m0f);
                    const __m256i l1 = _mm256_and_si256(v1, m0f), h1 = _mm256_and_si256(_mm256_srli_epi32(v1, 4), m0f);
                    const __m256i l2 = _mm256_and_si256(v2, m0f), h2 = _mm256_and_si256(_mm256_srli_epi32(v2, 4), m0f);
                    const __m256i l3 = _mm256_and_si256(v3, m0f), h3 = _mm256_and_si256(_mm256_srli_epi32(v3, 4), m0f);
                    for (int tt = 0; tt < tb; ++tt) {
                        const int8_t *xr = xq + (size_t)(t0 + tt) * K + (size_t)g * G + (size_t)r * 8;
                        const uint32_t e = (uint32_t)(uint8_t)xr[0] | ((uint32_t)(uint8_t)xr[2] << 8) |
                                           ((uint32_t)(uint8_t)xr[4] << 16) | ((uint32_t)(uint8_t)xr[6] << 24);
                        const uint32_t od = (uint32_t)(uint8_t)xr[1] | ((uint32_t)(uint8_t)xr[3] << 8) |
                                            ((uint32_t)(uint8_t)xr[5] << 16) | ((uint32_t)(uint8_t)xr[7] << 24);
                        const __m256i xe = _mm256_set1_epi32((int)e);
                        const __m256i xo = _mm256_set1_epi32((int)od);
#define Q35MOE_Q8_AVX2(acc, l, h) do { \
                            (acc) = _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((l), xe), one16)); \
                            (acc) = _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((h), xo), one16)); \
                        } while (0)
                        Q35MOE_Q8_AVX2(a0[tt], l0, h0); Q35MOE_Q8_AVX2(a1[tt], l1, h1);
                        Q35MOE_Q8_AVX2(a2[tt], l2, h2); Q35MOE_Q8_AVX2(a3[tt], l3, h3);
#undef Q35MOE_Q8_AVX2
                    }
                }
                const uint16_t *scg = sc16 + (size_t)g * N + col;
                const int32_t *qzg = qz + (size_t)g * (N / 8) + (size_t)col / 8;
                for (int c = 0; c < 32; c += 8) {
                    const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(scg + c)));
                    const uint32_t w0 = (uint32_t)qzg[c / 8];
                    float zf[8];
                    for (int j = 0; j < 8; ++j) zf[j] = (float)(((w0 >> (4 * j)) & 0xF) + zoff);
                    const __m256 zv = _mm256_loadu_ps(zf);
                    for (int tt = 0; tt < tb; ++tt) {
                        const float sx = sumxq[(size_t)(t0 + tt) * ng + g];
                        const float axv = ax[(size_t)(t0 + tt) * ng + g];
                        const __m256i ai = c == 0 ? a0[tt] : (c == 8 ? a1[tt] : (c == 16 ? a2[tt] : a3[tt]));
                        const __m256 ac = _mm256_cvtepi32_ps(ai);
                        const __m256 v = _mm256_mul_ps(
                            _mm256_mul_ps(s, _mm256_sub_ps(ac, _mm256_mul_ps(zv, _mm256_set1_ps(sx)))),
                            _mm256_set1_ps(axv));
                        float *yp = y + (size_t)(t0 + tt) * N + col + c;
                        _mm256_storeu_ps(yp, _mm256_add_ps(_mm256_loadu_ps(yp), v));
                    }
                }
            }
        }
    }
#endif
}
#endif

Q35MOE_API extern "C" void q35moe_gptq4_gemv_q8(const float *x, const int32_t *qw, const int32_t *qz,
                                     const uint16_t *sc16, float *y,
                                     int T, int K, int N, int G, int zoff) {
    const int ng = K / G;
    std::vector<int8_t> xq((size_t)T * K);
    std::vector<float> ax((size_t)T * ng), sumxq((size_t)T * ng);
    for (int t = 0; t < T; ++t)
        quantize_act_q8(x + (size_t)t * K, xq.data() + (size_t)t * K,
                        ax.data() + (size_t)t * ng, sumxq.data() + (size_t)t * ng, K, G);
    const int BLK = 128;
    const int nb = (N + BLK - 1) / BLK;
#pragma omp parallel for schedule(static) if (nb > 1 && (int64_t)T * K * N >= 1048576)
    for (int b = 0; b < nb; ++b) {
        const int o0 = b * BLK;
        const int o1 = o0 + BLK < N ? o0 + BLK : N;
#if Q35MOE_AVX2
        if (((o1 - o0) & 31) == 0 && (o0 & 31) == 0)
            gptq4_gemv_q8_range(xq.data(), ax.data(), sumxq.data(), qw, qz, sc16, y,
                                T, K, N, G, o0, o1, zoff);
        else
#endif
            gptq4_gemv_q8_range_generic(xq.data(), ax.data(), sumxq.data(), qw, qz, sc16, y,
                                        T, K, N, G, o0, o1, zoff);
    }
}

/* ------------------------------------------------------------------ int8 dense GEMV */
/* y[t, n] = scales[n] * sum_k x[t, k] * w_i8[n, k];  w_i8 is (N, K) int8 row-major,
 * scales is (N,) f32 -- per-output-channel symmetric 8-bit. */
Q35MOE_API extern "C" void q35moe_int8_gemv(const float *x, const int8_t *w, const float *scales,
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
#elif Q35MOE_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m128i b8 = _mm_loadl_epi64((const __m128i *)(wr + k));
                __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(xr + k), acc);
            }
            s = q35moe_hsum256(acc);
#elif Q35MOE_NEON
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            for (; k + 8 <= K; k += 8) {
                int8x8_t b = vld1_s8(wr + k);
                int16x8_t w16 = vmovl_s8(b);
                float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
                float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
                acc0 = vfmaq_f32(acc0, f0, vld1q_f32(xr + k));
                acc1 = vfmaq_f32(acc1, f1, vld1q_f32(xr + k + 4));
            }
            s = vaddvq_f32(vaddq_f32(acc0, acc1));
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
Q35MOE_API extern "C" void q35moe_delta_scan(const float *q_, const float *k_, const float *v_,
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
#elif Q35MOE_AVX2
        const int nv = V >> 3;
        const int vt0 = nv * 8;                /* scalar tail when V is not a multiple of 8 */
        for (int t = 0; t < T; ++t) {
            const float gval = expf(g_[t * Hv + h]);
            const __m256 gv = _mm256_set1_ps(gval);
            const float *kt = k_ + ((size_t)t * Hk + hk) * K;
            const float *qt = q_ + ((size_t)t * Hk + hk) * K;
            const float *vt = v_ + ((size_t)t * Hv + h) * V;
            const float bt = beta_[t * Hv + h];
            float qk = 0.0f;
            for (int j = 0; j < V; ++j) { kv[j] = 0.0f; oq[j] = 0.0f; }
            for (int i = 0; i < K; ++i) {
                const __m256 kk = _mm256_set1_ps(kt[i]);
                const __m256 qq = _mm256_set1_ps(qt[i]);
                qk += kt[i] * qt[i];
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b) {
                    __m256 sv = _mm256_mul_ps(gv, _mm256_loadu_ps(row + b * 8));
                    _mm256_storeu_ps(row + b * 8, sv);
                    _mm256_storeu_ps(kv + b * 8,
                        _mm256_fmadd_ps(kk, sv, _mm256_loadu_ps(kv + b * 8)));
                    _mm256_storeu_ps(oq + b * 8,
                        _mm256_fmadd_ps(qq, sv, _mm256_loadu_ps(oq + b * 8)));
                }
                for (int j = vt0; j < V; ++j) {
                    float sv = gval * row[j];
                    row[j] = sv;
                    kv[j] += kt[i] * sv;
                    oq[j] += qt[i] * sv;
                }
            }
            for (int b = 0; b < nv; ++b) {
                __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + b * 8),
                                                       _mm256_loadu_ps(kv + b * 8)),
                                         _mm256_set1_ps(bt));
                _mm256_storeu_ps(delta + b * 8, d);
                _mm256_storeu_ps(out_ + ((size_t)t * Hv + h) * V + b * 8,
                    _mm256_fmadd_ps(_mm256_set1_ps(qk), d, _mm256_loadu_ps(oq + b * 8)));
            }
            for (int j = vt0; j < V; ++j) {
                delta[j] = (vt[j] - kv[j]) * bt;
                out_[(size_t)(t * Hv + h) * V + j] = oq[j] + qk * delta[j];
            }
            for (int i = 0; i < K; ++i) {
                const __m256 kk = _mm256_set1_ps(kt[i]);
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b)
                    _mm256_storeu_ps(row + b * 8,
                        _mm256_fmadd_ps(kk, _mm256_loadu_ps(delta + b * 8),
                                        _mm256_loadu_ps(row + b * 8)));
                for (int j = vt0; j < V; ++j) row[j] += kt[i] * delta[j];
            }
        }
#elif Q35MOE_NEON
        const int nv = V >> 2;
        const int vt0 = nv * 4;                /* scalar tail when V is not a multiple of 4 */
        for (int t = 0; t < T; ++t) {
            const float gval = expf(g_[t * Hv + h]);
            const float32x4_t gv = vdupq_n_f32(gval);
            const float *kt = k_ + ((size_t)t * Hk + hk) * K;
            const float *qt = q_ + ((size_t)t * Hk + hk) * K;
            const float *vt = v_ + ((size_t)t * Hv + h) * V;
            const float bt = beta_[t * Hv + h];
            float qk = 0.0f;
            for (int j = 0; j < V; ++j) { kv[j] = 0.0f; oq[j] = 0.0f; }
            for (int i = 0; i < K; ++i) {
                const float32x4_t kk = vdupq_n_f32(kt[i]);
                const float32x4_t qq = vdupq_n_f32(qt[i]);
                qk += kt[i] * qt[i];
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b) {
                    float32x4_t sv = vmulq_f32(gv, vld1q_f32(row + b * 4));
                    vst1q_f32(row + b * 4, sv);
                    vst1q_f32(kv + b * 4, vfmaq_f32(vld1q_f32(kv + b * 4), kk, sv));
                    vst1q_f32(oq + b * 4, vfmaq_f32(vld1q_f32(oq + b * 4), qq, sv));
                }
                for (int j = vt0; j < V; ++j) {
                    float sv = gval * row[j];
                    row[j] = sv;
                    kv[j] += kt[i] * sv;
                    oq[j] += qt[i] * sv;
                }
            }
            for (int b = 0; b < nv; ++b) {
                float32x4_t d = vmulq_f32(vsubq_f32(vld1q_f32(vt + b * 4), vld1q_f32(kv + b * 4)),
                                           vdupq_n_f32(bt));
                vst1q_f32(delta + b * 4, d);
                vst1q_f32(out_ + ((size_t)t * Hv + h) * V + b * 4,
                          vfmaq_f32(vld1q_f32(oq + b * 4), vdupq_n_f32(qk), d));
            }
            for (int j = vt0; j < V; ++j) {
                delta[j] = (vt[j] - kv[j]) * bt;
                out_[(size_t)(t * Hv + h) * V + j] = oq[j] + qk * delta[j];
            }
            for (int i = 0; i < K; ++i) {
                const float32x4_t kk = vdupq_n_f32(kt[i]);
                float *row = Sh + (size_t)i * V;
                for (int b = 0; b < nv; ++b)
                    vst1q_f32(row + b * 4, vfmaq_f32(vld1q_f32(row + b * 4), kk,
                                                     vld1q_f32(delta + b * 4)));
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
Q35MOE_API extern "C" void q35moe_silu_mul(float *a, const float *b, int n) {
    for (int i = 0; i < n; ++i) {
        float v = a[i];
        a[i] = v / (1.0f + expf(-v)) * b[i];
    }
}

/* y[i] += alpha * x[i] */
Q35MOE_API extern "C" void q35moe_add_scaled(float *y, const float *x, float alpha, int n) {
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
}