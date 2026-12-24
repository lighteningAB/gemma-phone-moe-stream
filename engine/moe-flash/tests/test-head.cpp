// Unit test of the two-stage output head (moe-flash-head.*) on a synthetic Q6_K head:
//   - for each screen type (Q4_0, Q3_K, Q2_K): the argmax of every row equals the exact head's, and its logit is
//     bit-identical (the candidates are rescored with the same vec_dot as ggml_mul_mat); at least n_cand logits per
//     row are bit-identical to the exact ones,
//   - the screen cache (MOE_FLASH_HEAD_SCREEN_CACHE): built and written once, read back with the same logits,
//     rebuilt (and rewritten) when the file holds another type, another head (one byte changed), or damaged rows,
//   - a type that needs an importance matrix, or one not smaller than the head, is refused.
//   test-moe-flash-head CACHE_FILE

#include "moe-flash-head.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

static const int64_t N_EMBD = 512, N_VOCAB = 8192, N_ROWS = 6;
static int fails = 0;

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++fails; } } while (0)

// logits [N_VOCAB, N_ROWS] of the screened head and of the exact one
static void run(moe_flash_head & H, ggml_tensor * w, const std::vector<float> & h, std::vector<float> & got, std::vector<float> & exact) {
    ggml_init_params ip = { 64ull << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_ROWS);
    memcpy(cur->data, h.data(), h.size() * sizeof(float));
    ggml_tensor * a = H.build(ctx, cur, w);
    ggml_tensor * b = ggml_mul_mat(ctx, w, cur);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, a);
    ggml_build_forward_expand(gf, b);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    got.assign((const float *) a->data, (const float *) a->data + N_VOCAB * N_ROWS);
    exact.assign((const float *) b->data, (const float *) b->data + N_VOCAB * N_ROWS);
    ggml_free(ctx);
}

static long file_size(const char * p) {
    struct stat st;
    return stat(p, &st) == 0 ? (long) st.st_size : -1;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s CACHE_FILE\n", argv[0]);
        return 2;
    }
    const char * cache = argv[1];
    remove(cache);
    ggml_cpu_init();
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // head: rows with a per-row scale, quantized to Q6_K (as Gemma 4's tied embedding)
    std::vector<float> wf(N_EMBD * N_VOCAB);
    for (int64_t r = 0; r < N_VOCAB; ++r) {
        const float s = 0.02f * (1.0f + 0.5f * std::fabs(nd(rng)));
        for (int64_t j = 0; j < N_EMBD; ++j) {
            wf[r * N_EMBD + j] = s * nd(rng);
        }
    }
    ggml_init_params wp = { ggml_row_size(GGML_TYPE_Q6_K, N_EMBD) * N_VOCAB + ggml_tensor_overhead(), nullptr, false };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q6_K, N_EMBD, N_VOCAB);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, wf.data(), w->data, 0, N_VOCAB, N_EMBD, nullptr);
    std::vector<float> h(N_EMBD * N_ROWS);
    for (float & x : h) {
        x = 3.0f * nd(rng);
    }

    const int n_cand = 1024;
    const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K };
    for (ggml_type t : types) {
        auto H = moe_flash_head::create(w, n_cand, true, t);
        CHECK(H != nullptr, "%s: screen not built", ggml_type_name(t));
        if (!H) {
            continue;
        }
        std::vector<float> got, exact;
        run(*H, w, h, got, exact);
        for (int64_t r = 0; r < N_ROWS; ++r) {
            const float * g = got.data() + r * N_VOCAB;
            const float * e = exact.data() + r * N_VOCAB;
            int64_t ag = 0, ae = 0, same = 0;
            for (int64_t v = 0; v < N_VOCAB; ++v) {
                ag = g[v] > g[ag] ? v : ag;
                ae = e[v] > e[ae] ? v : ae;
                same += memcmp(&g[v], &e[v], sizeof(float)) == 0;
            }
            CHECK(ag == ae, "%s row %lld: argmax %lld, exact %lld", ggml_type_name(t), (long long) r, (long long) ag, (long long) ae);
            CHECK(memcmp(&g[ag], &e[ae], sizeof(float)) == 0, "%s row %lld: top logit not bit-identical", ggml_type_name(t), (long long) r);
            CHECK(same >= n_cand, "%s row %lld: %lld exact logits, want >= %d", ggml_type_name(t), (long long) r, (long long) same, n_cand);
        }
        printf("%-5s screen: argmax and top logit identical in %lld rows\n", ggml_type_name(t), (long long) N_ROWS);
    }

    // cache: written by the first build, read by the second (same logits), rebuilt for another type
    {
        std::vector<float> g1, g2, e;
        auto A = moe_flash_head::create(w, n_cand, false, GGML_TYPE_Q2_K, cache);
        const long sz = file_size(cache);
        CHECK(A && sz == (long) (ggml_row_size(GGML_TYPE_Q2_K, N_EMBD) * N_VOCAB + 48), "cache not written (size %ld)", sz);
        auto B = moe_flash_head::create(w, n_cand, false, GGML_TYPE_Q2_K, cache);
        CHECK(B != nullptr, "cached screen not built");
        if (A && B) {
            run(*A, w, h, g1, e);
            run(*B, w, h, g2, e);
            CHECK(g1 == g2, "screen read from the cache gives other logits");
        }
        auto C = moe_flash_head::create(w, n_cand, false, GGML_TYPE_Q3_K, cache);
        CHECK(C && file_size(cache) == (long) (ggml_row_size(GGML_TYPE_Q3_K, N_EMBD) * N_VOCAB + 48), "cache of another type not rebuilt");
        auto state = [&](ggml_tensor * src) {
            auto X = moe_flash_head::create(src, n_cand, false, GGML_TYPE_Q3_K, cache);
            return std::string(X && X->cache_status() ? X->cache_status() : "none");
        };
        CHECK(state(w) == "read", "unchanged cache not read");
        // another head: one byte of one row changed (a fine-tune that retrains a few token rows)
        ((uint8_t *) w->data)[ggml_row_size(GGML_TYPE_Q6_K, N_EMBD) * 1 + 7] ^= 0x10;
        CHECK(state(w) == "built", "cache of another head read");
        ((uint8_t *) w->data)[ggml_row_size(GGML_TYPE_Q6_K, N_EMBD) * 1 + 7] ^= 0x10;
        CHECK(state(w) == "built", "cache of the restored head not rebuilt"); // rewrites it for w
        // damaged rows (right size and header, one byte flipped), then one extra byte at the end
        auto poke = [&](long off, bool append) {
            FILE * f = fopen(cache, append ? "ab" : "r+b");
            if (f) {
                if (!append) { fseek(f, off, SEEK_SET); int c = fgetc(f); fseek(f, off, SEEK_SET); fputc(c ^ 0x01, f); }
                else { fputc(0, f); }
                fclose(f);
            }
        };
        poke(48 + 1000, false);
        CHECK(state(w) == "built", "cache with damaged rows read");
        poke(0, true);
        CHECK(state(w) == "built", "cache with trailing bytes read");
        CHECK(state(w) == "read", "rewritten cache not read");
        printf("cache: written, read back, rebuilt for another type, another head, damaged or long file\n");
    }
    remove(cache);

    CHECK(moe_flash_head::create(w, n_cand, false, GGML_TYPE_IQ2_XXS) == nullptr, "IQ2_XXS (needs an imatrix) accepted");
    CHECK(moe_flash_head::create(w, n_cand, false, GGML_TYPE_Q8_0) == nullptr, "Q8_0 (larger than the Q6_K head) accepted");
    ggml_free(wctx);
    if (fails) {
        fprintf(stderr, "test-moe-flash-head: %d failure(s)\n", fails);
        return 1;
    }
    printf("test-moe-flash-head: OK\n");
    return 0;
}
