// head-screen: offline check of a two-stage output head. Gemma's head is the tied token embedding
// (262,144 x 2,816, Q6_K, 606 MB), read in full for every decoded token. Could a small low-precision copy
// pick a candidate set that always holds the tokens that matter, so that only those rows are scored exactly?
//
//   head-screen MODEL.gguf TEXT [N_POSITIONS]
//
// Runs the model over TEXT (engine, 4 GB pool), takes the final hidden state h at N positions, and for each
// screen (a cheaper stand-in for the head) reports where the exact top-1 token and the worst of the exact
// top-40 land in the screen's ranking. Exact = float dot product with the dequantized Q6_K rows.
// Screens: 1 bit per weight (sign, per-row scale), 2 bits, 4 bits (uniform per row), first quarter of dims.

#include "llama.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static const int   NV = 5; // exact + 4 screens
static const char * NAMES[NV] = { "exact", "1 bit", "2 bit", "4 bit", "dims/4" };

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT [N_POSITIONS]\n", argv[0]);
        return 2;
    }
    const int want = argc > 3 ? atoi(argv[3]) : 300;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 64;
    cp.n_ubatch = 4;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.moe_flash = argv[1];
    cp.moe_flash_size = 4096ull << 20;
    cp.moe_flash_direct = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);

    std::stringstream ss;
    ss << std::ifstream(argv[2]).rdbuf();
    const std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 8);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
    toks.resize(std::min(n_tok, 2000));

    // hidden states: every third position after the first 32, so that they spread over the text
    std::vector<float> H;
    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < toks.size(); i += 64) {
        batch.n_tokens = (int32_t) std::min<size_t>(64, toks.size() - i);
        for (int j = 0; j < batch.n_tokens; ++j) {
            batch.token[j] = toks[i + j];
            batch.pos[j] = (llama_pos) (i + j);
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        for (int j = 0; j < batch.n_tokens; ++j) {
            if (i + j >= 32 && (i + j) % 3 == 0 && (int) (H.size() / n_embd) < want) {
                const float * e = llama_get_embeddings_ith(ctx, j);
                H.insert(H.end(), e, e + n_embd);
            }
        }
        fprintf(stderr, "\rdecoded %zu / %zu tokens", i + batch.n_tokens, toks.size());
    }
    const int P = (int) (H.size() / n_embd);
    fprintf(stderr, "\n%d positions, n_embd %d\n", P, n_embd);
    llama_free(ctx);

    // the head's rows, straight from the file
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(argv[1], gp);
    const int64_t ti = gguf_find_tensor(g, "token_embd.weight");
    const ggml_tensor * E = ggml_get_tensor(meta, "token_embd.weight");
    const int64_t n_vocab = E->ne[1];
    const size_t row_bytes = ggml_row_size(E->type, E->ne[0]);
    FILE * f = fopen(argv[1], "rb");
    std::vector<uint8_t> raw(row_bytes * n_vocab);
    fseeko(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti)), SEEK_SET);
    if (E->ne[0] != n_embd || fread(raw.data(), 1, raw.size(), f) != raw.size()) {
        fprintf(stderr, "cannot read token_embd\n");
        return 1;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(E->type);

    // S[v][p][row]
    std::vector<std::vector<float>> S(NV, std::vector<float>((size_t) P * n_vocab));
    const int nth = 10;
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t) {
        th.emplace_back([&, t] {
            std::vector<float> e(n_embd), q(n_embd);
            for (int64_t r = t; r < n_vocab; r += nth) {
                tr->to_float(raw.data() + r * row_bytes, e.data(), n_embd);
                double sa = 0, s2 = 0, mx = 0;
                for (int j = 0; j < n_embd; ++j) {
                    sa += std::fabs(e[j]);
                    s2 += (double) e[j] * e[j];
                    mx = std::max(mx, (double) std::fabs(e[j]));
                }
                const float mean_abs = (float) (sa / n_embd), sd = (float) std::sqrt(s2 / n_embd);
                for (int v = 0; v < NV; ++v) {
                    int n = n_embd;
                    for (int j = 0; j < n_embd; ++j) {
                        const float x = e[j];
                        switch (v) {
                            case 0: q[j] = x; break;
                            case 1: q[j] = x < 0 ? -mean_abs : mean_abs; break;
                            case 2: { // 4 levels, step ~ sd (Lloyd-Max step for a Gaussian is 0.996 sd)
                                const float a = std::fabs(x) < sd ? 0.5f * sd : 1.5f * sd;
                                q[j] = x < 0 ? -a : a;
                            } break;
                            case 3: { // as Q4_0: 16 levels, scale from the largest magnitude
                                const float d = (float) mx / 8.0f;
                                q[j] = d > 0 ? d * std::fmin(7.0f, std::fmax(-8.0f, std::round(x / d))) : 0.0f;
                            } break;
                            default: q[j] = x; n = n_embd / 4; break;
                        }
                    }
                    for (int p = 0; p < P; ++p) {
                        const float * h = H.data() + (size_t) p * n_embd;
                        float s = 0;
                        for (int j = 0; j < n; ++j) {
                            s += q[j] * h[j];
                        }
                        S[v][(size_t) p * n_vocab + r] = s;
                    }
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }

    const int NS[] = { 64, 256, 1024, 4096, 16384 };
    std::vector<int> idx(n_vocab);
    for (int v = 1; v < NV; ++v) {
        std::vector<int64_t> r1, r40;
        for (int p = 0; p < P; ++p) {
            const float * ex = S[0].data() + (size_t) p * n_vocab;
            const float * sc = S[v].data() + (size_t) p * n_vocab;
            for (int64_t i = 0; i < n_vocab; ++i) {
                idx[i] = (int) i;
            }
            std::partial_sort(idx.begin(), idx.begin() + 40, idx.end(), [&](int a, int b) { return ex[a] > ex[b]; });
            int64_t worst = 0;
            for (int k = 0; k < 40; ++k) {
                const float s = sc[idx[k]];
                int64_t rank = 0;
                for (int64_t i = 0; i < n_vocab; ++i) {
                    rank += sc[i] > s;
                }
                if (k == 0) {
                    r1.push_back(rank);
                }
                worst = std::max(worst, rank);
            }
            r40.push_back(worst);
        }
        std::sort(r1.begin(), r1.end());
        std::sort(r40.begin(), r40.end());
        printf("%-7s top-1 rank: median %lld, 99%% %lld, max %lld | worst of top-40: median %lld, 99%% %lld, max %lld\n", NAMES[v],
                (long long) r1[P / 2], (long long) r1[(size_t) (P * 0.99)], (long long) r1.back(),
                (long long) r40[P / 2], (long long) r40[(size_t) (P * 0.99)], (long long) r40.back());
        for (int n : NS) {
            const auto in = [&](const std::vector<int64_t> & r) { return 100.0 * (std::lower_bound(r.begin(), r.end(), n) - r.begin()) / P; };
            printf("        N=%-6d top-1 inside %.1f%%, all of top-40 inside %.1f%%\n", n, in(r1), in(r40));
        }
    }
    return 0;
}
