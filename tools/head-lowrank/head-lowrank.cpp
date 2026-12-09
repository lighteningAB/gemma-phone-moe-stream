// head-lowrank: offline check of a low-rank screen for the two-stage output head (notebook 06, l18).
// The head E (262,144 x 2,816, Q6_K) is projected on its top r right-singular directions V_r (eigenvectors of
// E^T E). Screen score of row i: (Q(E V_r))_i . (V_r^T h), with Q = Q8_0 or Q4_0 on blocks of 32. Optional
// bound: + |h_perp| |e_perp,i| (one float per row), which cannot rank a row below its exact score.
// Reports the spectrum, then per (r, type): size, worst screen rank of the exact top-1, and the fraction of
// states whose exact top-40 all fall inside the screen's top n.
//
//   head-lowrank MODEL.gguf TEXT [N_POSITIONS]
//
// Needs ~5 GB of RAM (the head in float plus its projections); macOS only (Accelerate).

#include "llama.h"
#include "ggml.h"
#include "gguf.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static void fake_quant(float * v, int64_t n, int bits) { // blocks of 32, as ggml Q8_0 / Q4_0
    for (int64_t b = 0; b + 32 <= n; b += 32) {
        float amax = 0, mx = 0;
        for (int i = 0; i < 32; ++i) {
            if (std::fabs(v[b + i]) > amax) { amax = std::fabs(v[b + i]); mx = v[b + i]; }
        }
        if (amax == 0) {
            continue;
        }
        const float d = bits == 8 ? amax / 127.0f : mx / -8.0f;
        for (int i = 0; i < 32; ++i) {
            float q = std::round(v[b + i] / d);
            q = bits == 8 ? std::fmin(127.0f, std::fmax(-127.0f, q)) : std::fmin(7.0f, std::fmax(-8.0f, q));
            v[b + i] = q * d;
        }
    }
}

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
    const int D = n_embd;
    const int64_t NVOC = n_vocab;
    std::vector<float> Ef((size_t) NVOC * D); // row-major [NVOC][D]
    {
        std::vector<std::thread> th;
        for (int t = 0; t < 10; ++t) {
            th.emplace_back([&, t] {
                for (int64_t r = t; r < NVOC; r += 10) {
                    tr->to_float(raw.data() + r * row_bytes, Ef.data() + (size_t) r * D, D);
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
    }
    std::vector<uint8_t>().swap(raw);

    // exact scores X[p][i] = E_i . h_p   (P x NVOC)
    std::vector<float> X((size_t) P * NVOC);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, (int) NVOC, D, 1.0f, H.data(), D, Ef.data(), D, 0.0f, X.data(), (int) NVOC);

    // Gram G = E^T E and its eigenvectors (ascending eigenvalues from ssyev)
    std::vector<float> G((size_t) D * D);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, D, (int) NVOC, 1.0f, Ef.data(), D, 0.0f, G.data(), D);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < i; ++j) {
            G[(size_t) i * D + j] = G[(size_t) j * D + i];
        }
    }
    std::vector<float> w(D);
    {
        __LAPACK_int n = D, lda = D, info = 0, lwork = -1, liwork = -1, iw = 0;
        char jobz = 'V', uplo = 'U';
        float wq = 0;
        ssyevd_(&jobz, &uplo, &n, G.data(), &lda, w.data(), &wq, &lwork, &iw, &liwork, &info);
        lwork = (__LAPACK_int) wq; liwork = iw;
        std::vector<float> work(lwork);
        std::vector<__LAPACK_int> iwork(liwork);
        ssyevd_(&jobz, &uplo, &n, G.data(), &lda, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0) {
            fprintf(stderr, "ssyevd failed: %d\n", (int) info);
            return 1;
        }
    }
    // G is symmetric and column-major for LAPACK = row-major transposed: eigenvector k is row k of G (row-major view)
    double tot = 0;
    for (float x : w) tot += x;
    const int RS[] = { 256, 384, 512, 768, 1024 };
    printf("positions %d, vocab %lld, n_embd %d\n", P, (long long) NVOC, D);
    printf("spectrum: energy in the top r directions:");
    for (int r : { 64, 128, 256, 384, 512, 768, 1024, 1536, 2048 }) {
        double s = 0;
        for (int k = 0; k < r; ++k) s += w[D - 1 - k];
        printf(" r=%d %.3f", r, s / tot);
    }
    printf("\n");
    // the hidden states' energy in the same directions (what the screen sees)
    for (int r : RS) {
        // V_r: r x D, rows = top eigenvectors
        std::vector<float> V((size_t) r * D);
        for (int k = 0; k < r; ++k) {
            std::memcpy(V.data() + (size_t) k * D, G.data() + (size_t) (D - 1 - k) * D, D * sizeof(float));
        }
        std::vector<float> Hr((size_t) P * r), Er((size_t) NVOC * r);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, r, D, 1.0f, H.data(), D, V.data(), D, 0.0f, Hr.data(), r);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) NVOC, r, D, 1.0f, Ef.data(), D, V.data(), D, 0.0f, Er.data(), r);
        // residual norms
        std::vector<float> eperp(NVOC), hperp(P);
        double hfrac = 0;
        for (int64_t i = 0; i < NVOC; ++i) {
            double a = 0, b = 0;
            for (int j = 0; j < D; ++j) a += (double) Ef[(size_t) i * D + j] * Ef[(size_t) i * D + j];
            for (int k = 0; k < r; ++k) b += (double) Er[(size_t) i * r + k] * Er[(size_t) i * r + k];
            eperp[i] = (float) std::sqrt(std::max(0.0, a - b));
        }
        for (int p = 0; p < P; ++p) {
            double a = 0, b = 0;
            for (int j = 0; j < D; ++j) a += (double) H[(size_t) p * D + j] * H[(size_t) p * D + j];
            for (int k = 0; k < r; ++k) b += (double) Hr[(size_t) p * r + k] * Hr[(size_t) p * r + k];
            hperp[p] = (float) std::sqrt(std::max(0.0, a - b));
            hfrac += b / a;
        }
        for (int bits : { 8, 4 }) {
            std::vector<float> Q = Er;
            for (int64_t i = 0; i < NVOC; ++i) fake_quant(Q.data() + (size_t) i * r, r, bits);
            std::vector<float> Y((size_t) P * NVOC);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, (int) NVOC, r, 1.0f, Hr.data(), r, Q.data(), r, 0.0f, Y.data(), (int) NVOC);
            const double mb = (double) NVOC * r * (bits == 8 ? 34.0 : 18.0) / 32.0 / 1e6;
            for (int bound = 0; bound < 2; ++bound) {
                long worst1 = 0;
                const int NS[] = { 1024, 4096, 8192, 16384 };
                long inside[4] = { 0, 0, 0, 0 };
                std::vector<int> idx(NVOC);
                std::vector<float> ys(NVOC);
                for (int p = 0; p < P; ++p) {
                    const float * x = X.data() + (size_t) p * NVOC;
                    for (int64_t i = 0; i < NVOC; ++i) {
                        ys[i] = Y[(size_t) p * NVOC + i] + (bound ? hperp[p] * eperp[i] : 0.0f);
                    }
                    for (int64_t i = 0; i < NVOC; ++i) idx[i] = (int) i;
                    std::partial_sort(idx.begin(), idx.begin() + 40, idx.end(), [&](int a, int b) { return x[a] > x[b]; });
                    long worst = 0;
                    for (int k = 0; k < 40; ++k) {
                        const float s = ys[idx[k]];
                        long rank = 0;
                        for (int64_t i = 0; i < NVOC; ++i) rank += ys[i] > s;
                        if (k == 0) worst1 = std::max(worst1, rank);
                        worst = std::max(worst, rank);
                    }
                    for (int n = 0; n < 4; ++n) inside[n] += worst < NS[n];
                }
                printf("r=%-5d %s %s: %6.1f MB | top-1 worst rank %ld | top-40 inside n: 1024 %.1f%%, 4096 %.1f%%, 8192 %.1f%%, 16384 %.1f%% | h energy kept %.3f\n",
                        r, bits == 8 ? "Q8_0" : "Q4_0", bound ? "+bound" : "plain ", mb + (bound ? NVOC * 4 / 1e6 : 0.0), worst1,
                        100.0 * inside[0] / P, 100.0 * inside[1] / P, 100.0 * inside[2] / P, 100.0 * inside[3] / P, hfrac / P);
                fflush(stdout);
            }
        }
    }
    return 0;
}
