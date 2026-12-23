// Kernel self-test harness: reads named blobs (tests/kernel_ref.py writes them), runs the
// exported kernels through their C ABI and writes named output blobs.  Built for a
// foreign target (aarch64) with `zig c++ -static` and run under qemu, it verifies the
// NEON / scalar back-ends without a native ARM machine.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>

extern "C" {
int q35moe_has_avx512(void); int q35moe_has_avx2(void); int q35moe_has_neon(void);
void q35moe_set_threads(int); int q35moe_get_threads(void);
void q35moe_bf16_gemv(const float*, const uint16_t*, float*, int, int, int);
void q35moe_gptq4_gemv(const float*, const int32_t*, const int32_t*, const uint16_t*, float*, int, int, int, int, int);
void q35moe_gptq4_gemv_q8(const float*, const int32_t*, const int32_t*, const uint16_t*, float*, int, int, int, int, int);
void q35moe_int8_gemv(const float*, const int8_t*, const float*, float*, int, int, int);
void q35moe_delta_scan(const float*, const float*, const float*, const float*, const float*, float*, float*, int, int, int, int, int);
void q35moe_silu_mul(float*, const float*, int);
void q35moe_add_scaled(float*, const float*, float, int);
}

static std::map<std::string, std::vector<uint8_t>> blobs;
static std::vector<uint8_t> rd(const std::string &n) { return blobs.at(n); }
static const void *P(const std::string &n) { auto it = blobs.find(n); if (it == blobs.end()) { fprintf(stderr, "missing: %s\n", n.c_str()); exit(9); } return it->second.data(); }
static const float *F(const std::string &n) { return (const float *)P(n); }

static void put(const std::string &n, const void *p, size_t nb) {
    std::vector<uint8_t> b((const uint8_t *)p, (const uint8_t *)p + nb);
    blobs[n] = std::move(b);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    for (;;) {
        uint32_t nl;
        if (fread(&nl, 4, 1, f) != 1) break;
        std::string nm(nl, '\0');
        if (fread(&nm[0], 1, nl, f) != nl) return 4;
        uint64_t nb;
        if (fread(&nb, 8, 1, f) != 1) return 4;
        std::vector<uint8_t> b(nb);
        if (nb && fread(b.data(), 1, nb, f) != nb) return 4;
        blobs[nm] = std::move(b);
    }
    fclose(f);
    q35moe_set_threads(1);
    int info[4] = {q35moe_has_avx512(), q35moe_has_avx2(), q35moe_has_neon(), q35moe_get_threads()};

    // 1) bf16 gemv: config ids in blob "cfg" as int32 quadruples (T,K,N,case)
    {
        const int32_t *c = (const int32_t *)P("cfg");
        for (int i = 0; i < 6; i += 3) {
            int T = c[i], K = c[i + 1], N = c[i + 2];
            std::string k = "bf16" + std::to_string(i / 3) + ".";
            std::vector<float> y((size_t)T * N);
            q35moe_bf16_gemv(F(k + "x"), (const uint16_t *)P(k + "w"), y.data(), T, K, N);
            put(k + "y", y.data(), y.size() * 4);
        }
        // int8
        for (int i = 0; i < 6; i += 3) {
            int T = c[i], K = c[i + 1], N = c[i + 2];
            std::string k = "i8_" + std::to_string(i / 3) + ".";
            std::vector<float> y((size_t)T * N);
            q35moe_int8_gemv(F(k + "x"), (const int8_t *)P(k + "w"), F(k + "s"), y.data(), T, K, N);
            put(k + "y", y.data(), y.size() * 4);
        }
        // gptq4 + q8
        const int64_t *g = (const int64_t *)P("qcfg");
        int nq = (int)(rd("qcfg").size() / 32);
        for (int i = 0; i < 4 * nq; i += 4) {
            int T = (int)g[i], K = (int)g[i + 1], N = (int)g[i + 2], G = (int)g[i + 3];
            int cid = i / 4;
            std::string k = "q4_" + std::to_string(cid) + ".";
            std::vector<float> y((size_t)T * N);
            q35moe_gptq4_gemv(F(k + "x"), (const int32_t *)P(k + "qw"),
                              (const int32_t *)P(k + "qz"), (const uint16_t *)P(k + "sc"),
                              y.data(), T, K, N, G, 1);
            put(k + "y", y.data(), y.size() * 4);
            std::vector<float> y8((size_t)T * N);
            q35moe_gptq4_gemv_q8(F(k + "x"), (const int32_t *)P(k + "qw"),
                                 (const int32_t *)P(k + "qz"), (const uint16_t *)P(k + "sc"),
                                 y8.data(), T, K, N, G, 0);
            put(k + "y8", y8.data(), y8.size() * 4);
        }
        // delta_scan
        for (int cid = 0; cid < 2; ++cid) {
            std::string k = "d" + std::to_string(cid) + ".";
            const int32_t *d = (const int32_t *)P(k + "dims");
            int T = d[0], Hk = d[1], Hv = d[2], K = d[3], V = d[4];
            std::vector<float> S(F(k + "S"), F(k + "S") + (size_t)Hv * K * V);
            std::vector<float> out((size_t)T * Hv * V);
            q35moe_delta_scan(F(k + "q"), F(k + "k"), F(k + "v"), F(k + "g"), F(k + "beta"),
                              S.data(), out.data(), T, Hk, Hv, K, V);
            put(k + "out", out.data(), out.size() * 4);
            put(k + "S1", S.data(), S.size() * 4);
        }
    }
    // elementwise
    {
        std::vector<float> a(rd("s.a").size() / 4), y(rd("e.y").size() / 4);
        memcpy(a.data(), rd("s.a").data(), a.size() * 4);
        const float *b = F("s.b");
        q35moe_silu_mul(a.data(), b, (int)a.size());
        put("s.out", a.data(), a.size() * 4);
        memcpy(y.data(), rd("e.y").data(), y.size() * 4);
        q35moe_add_scaled(y.data(), F("e.x"), 0.375f, (int)y.size());
        put("e.out", y.data(), y.size() * 4);
    }
    put("info", info, sizeof(info));
    FILE *o = fopen(argv[2], "wb");
    for (auto &kv : blobs) {
        uint32_t nl = (uint32_t)kv.first.size();
        uint64_t nb = kv.second.size();
        fwrite(&nl, 4, 1, o); fwrite(kv.first.data(), 1, nl, o);
        fwrite(&nb, 8, 1, o); if (nb) fwrite(kv.second.data(), 1, nb, o);
    }
    fclose(o);
    return 0;
}
