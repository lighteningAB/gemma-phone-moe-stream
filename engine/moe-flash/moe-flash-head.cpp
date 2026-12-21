#include "moe-flash-head.h"
#include "moe-flash.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

namespace {
// header of a screen cache file (MOE_FLASH_HEAD_SCREEN_CACHE); the quantized rows follow in the plain layout
struct head_cache_key {
    char     magic[8];
    int32_t  type, src_type;
    int64_t  n_embd, n_vocab;
    uint64_t src_hash;  // every byte of the source head
    uint64_t data_hash; // every byte of the screen rows that follow
};

// 64-bit words, FNV-style multiply; about 0.1 s over the 606 MB head, small next to a K-quant build
uint64_t hash_bytes(const uint8_t * p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}
} // namespace

std::unique_ptr<moe_flash_head> moe_flash_head::create(const ggml_tensor * output, int n_cand, bool check, int type_id, const char * cache) {
    const ggml_type type = (ggml_type) type_id;
    if (!output || !output->data || n_cand <= 0 || !ggml_is_quantized(output->type) || output->type == type ||
            type_id < 0 || type_id >= GGML_TYPE_COUNT || !ggml_is_quantized(type) || ggml_quantize_requires_imatrix(type) ||
            ggml_n_dims(output) != 2 || output->ne[0] % 256 != 0 || output->ne[0] % ggml_blck_size(type) != 0 ||
            ggml_row_size(output->type, output->ne[0]) <= ggml_row_size(type, output->ne[0])) {
        return nullptr;
    }
    const int64_t t0 = ggml_time_us();
    std::unique_ptr<moe_flash_head> H(new moe_flash_head());
    H->n_cand = n_cand;
    H->check  = check;
    const int64_t n_embd = output->ne[0], n_vocab = output->ne[1];
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    H->ctx    = ggml_init(ip);
    H->screen = ggml_new_tensor_2d(H->ctx, type, n_embd, n_vocab);
    ggml_set_name(H->screen, "moe_flash.head_screen");
    const bool repack = n_vocab % MOE_FLASH_REPACK_ROWS == 0 && !moe_flash_layout_id(type).empty();
    H->buf = ggml_backend_alloc_ctx_tensors_from_buft(H->ctx, repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type());
    if (!H->buf) {
        return nullptr;
    }
    // requantize row by row; ggml_backend_tensor_set then stores it in the buffer's layout (repacked if it has one)
    const size_t in_row = ggml_row_size(output->type, n_embd), q_row = ggml_row_size(type, n_embd);
    std::vector<uint8_t> q(q_row * n_vocab);
    // cache: the K-quant screens take seconds to build (Q2_K: 6 s on the Mac); a file written once is read back instead
    const std::string cache_path = cache ? cache : "";
    head_cache_key key = {};
    memcpy(key.magic, "MFHSCR02", 8);
    key.type = type_id;
    key.src_type = output->type;
    key.n_embd = n_embd;
    key.n_vocab = n_vocab;
    key.src_hash = hash_bytes((const uint8_t *) output->data, in_row * n_vocab); // a cache of another head is never read
    bool loaded = false;
    if (!cache_path.empty()) {
        if (FILE * f = fopen(cache_path.c_str(), "rb")) {
            head_cache_key k = {};
            // header must match except the data hash; then the rows, exactly to the end of the file, must hash to it
            loaded = fread(&k, sizeof(k), 1, f) == 1 && memcmp(&k, &key, offsetof(head_cache_key, data_hash)) == 0 &&
                     fread(q.data(), 1, q.size(), f) == q.size() && fgetc(f) == EOF &&
                     hash_bytes(q.data(), q.size()) == k.data_hash;
            fclose(f);
        }
        H->cache_state = loaded ? "read" : "built";
    }
    if (!loaded) {
        const ggml_type_traits * tr = ggml_get_type_traits(output->type);
        ggml_quantize_init(type);
        const int nth = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&, t] {
                std::vector<float> f(n_embd);
                for (int64_t r = n_vocab * t / nth; r < n_vocab * (t + 1) / nth; ++r) {
                    tr->to_float((const uint8_t *) output->data + r * in_row, f.data(), n_embd);
                    ggml_quantize_chunk(type, f.data(), q.data() + r * q_row, 0, 1, n_embd, nullptr);
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
        if (!cache_path.empty()) {
            // written under a per-process temporary name, synced, then renamed, so neither a killed process, a
            // power loss nor two loads at once leave a file that reads as valid; the data hash catches the rest
            key.data_hash = hash_bytes(q.data(), q.size());
            const std::string tmp = cache_path + ".tmp." + std::to_string((long) getpid());
            FILE * f = fopen(tmp.c_str(), "wb");
            bool ok = f && fwrite(&key, sizeof(key), 1, f) == 1 && fwrite(q.data(), 1, q.size(), f) == q.size() &&
                      fflush(f) == 0 && fsync(fileno(f)) == 0;
            if (f) {
                ok = fclose(f) == 0 && ok;
            }
            if (!ok || rename(tmp.c_str(), cache_path.c_str()) != 0) {
                remove(tmp.c_str());
                H->cache_state = "write failed";
            }
        }
    }
    ggml_backend_tensor_set(H->screen, q.data(), 0, q.size());
    H->build_ms = (ggml_time_us() - t0) / 1000.0;
    return H;
}

moe_flash_head::~moe_flash_head() {
    fprintf(stderr, "metric: head_screen_cand=%d\n",      n_cand);
    fprintf(stderr, "metric: head_screen_type=%s\n",      screen ? ggml_type_name(screen->type) : "none");
    fprintf(stderr, "metric: head_screen_build_ms=%.0f\n", build_ms);
    if (cache_state) {
        fprintf(stderr, "metric: head_screen_cache=%s\n", cache_state);
    }
    fprintf(stderr, "metric: head_screen_mib=%.0f\n",      screen ? ggml_nbytes(screen) / 1048576.0 : 0.0);
    fprintf(stderr, "metric: head_rows=%llu\n",            (unsigned long long) rows.load());
    if (check) {
        // per row and thread chunk: was the chunk's exact best token among the chunk's candidates
        fprintf(stderr, "metric: head_checked=%llu\n",     (unsigned long long) checked.load());
        fprintf(stderr, "metric: head_missed=%llu\n",      (unsigned long long) missed.load());
    }
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
    if (ctx) {
        ggml_free(ctx);
    }
}

ggml_tensor * moe_flash_head::build(ggml_context * c, ggml_tensor * cur, ggml_tensor * output) {
    ggml_tensor * approx = ggml_mul_mat(c, screen, cur); // [n_vocab, n_rows]
    return ggml_map_custom3(c, approx, cur, output, op, GGML_N_TASKS_MAX, this);
}

// each thread: its share of the vocabulary; copies the screen's logits, then replaces its best n_cand / nth
// with the exact ones (same quantized activation and dot product as ggml's mul_mat)
void moe_flash_head::op(ggml_tensor * dst, const ggml_tensor * approx, const ggml_tensor * h, const ggml_tensor * w, int ith, int nth, void * userdata) {
    moe_flash_head & H = *static_cast<moe_flash_head *>(userdata);
    const int64_t n_embd = w->ne[0], n_vocab = w->ne[1], n_rows = approx->ne[1];
    GGML_ASSERT(w->data && approx->ne[0] == n_vocab && h->ne[0] == n_embd && h->type == GGML_TYPE_F32 && approx->type == GGML_TYPE_F32);
    const int64_t v0 = n_vocab * ith / nth, v1 = n_vocab * (ith + 1) / nth, nv = v1 - v0;
    const int64_t nc = std::min<int64_t>(nv, std::max<int64_t>(16, H.n_cand / nth));
    const ggml_type_traits_cpu * tc = ggml_get_type_traits_cpu(w->type);
    const size_t w_row = ggml_row_size(w->type, n_embd);
    std::vector<uint8_t> hq(ggml_row_size(tc->vec_dot_type, n_embd));
    std::vector<int32_t> idx(nv);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * a = (const float *) ((const char *) approx->data + r * approx->nb[1]);
        float *       d = (float *) ((char *) dst->data + r * dst->nb[1]);
        std::memcpy(d + v0, a + v0, nv * sizeof(float));
        for (int64_t i = 0; i < nv; ++i) {
            idx[i] = (int32_t) (v0 + i);
        }
        std::nth_element(idx.begin(), idx.begin() + (nc - 1), idx.end(), [a](int32_t x, int32_t y) { return a[x] > a[y]; });
        ggml_get_type_traits_cpu(tc->vec_dot_type)->from_float((const float *) ((const char *) h->data + r * h->nb[1]), hq.data(), n_embd);
        for (int64_t i = 0; i < nc; ++i) {
            tc->vec_dot((int) n_embd, d + idx[i], 0, (const uint8_t *) w->data + idx[i] * w_row, 0, hq.data(), 0, 1);
        }
        if (H.check) {
            float best = 0, s = 0;
            int32_t best_i = -1;
            for (int64_t v = v0; v < v1; ++v) {
                tc->vec_dot((int) n_embd, &s, 0, (const uint8_t *) w->data + v * w_row, 0, hq.data(), 0, 1);
                if (best_i < 0 || s > best) {
                    best = s;
                    best_i = (int32_t) v;
                }
            }
            H.checked++;
            H.missed += std::find(idx.begin(), idx.begin() + nc, best_i) == idx.begin() + nc;
        }
    }
    if (ith == 0) {
        H.rows += n_rows;
    }
}
