// Build (Mac, against the core's CPU build, see scripts/test-core.sh):
//   L=build/core-mac/llama.cpp; I=third_party/llama.cpp
//   c++ -O2 -std=c++17 -I$I/include -I$I/ggml/include -I$I/common -I$I/vendor tools/kv-quality/kvkl.cpp -o build/kvkl \
//     $L/common/libllama-common.a $L/common/libllama-common-base.a $L/vendor/cpp-httplib/libcpp-httplib.a $L/src/libllama.a \
//     $L/ggml/src/libggml.a $L/ggml/src/libggml-cpu.a $L/ggml/src/ggml-blas/libggml-blas.a $L/ggml/src/libggml-base.a -framework Accelerate
// Run: PREFIX_CHARS=N build/kvkl -m MODEL -c 12288 -b 256 -ub 256 --moe-flash-mib 1536 -f TEXT
//   (scores only the tokens after the first N characters; SCORE_FROM=pos instead scores from a token position)
// KL divergence and top-1 agreement of next-token distributions: f16 KV cache vs q8_0 KV cache (both flash attention),
// teacher-forced over one text (special tokens parsed), same model, two contexts side by side.
//   kvkl <common args incl. -m, -c, --moe-flash-mib> -f TEXT  [env SCORE_FROM=1024]
#include "arg.h"
#include "common.h"
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

static void logsoftmax(const float * x, int n, std::vector<double> & out) {
    double mx = -1e30; for (int i = 0; i < n; i++) mx = std::max(mx, (double) x[i]);
    double s = 0; for (int i = 0; i < n; i++) s += std::exp(x[i] - mx);
    const double l = mx + std::log(s);
    out.resize(n); for (int i = 0; i < n; i++) out[i] = x[i] - l;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) return 1;
    llama_backend_init();
    auto mp = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mp);
    if (!model) return 1;
    auto cp = common_context_params_to_llama(params);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    llama_context * c16 = llama_init_from_model(model, cp);
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    llama_context * c8 = llama_init_from_model(model, cp);
    if (!c16 || !c8) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    auto toks = common_tokenize(vocab, params.prompt, true, true);
    const int n_ctx = llama_n_ctx(c16);
    if ((int) toks.size() > n_ctx) toks.resize(n_ctx);
    const int nv = llama_vocab_n_tokens(vocab);
    int score_from = getenv("SCORE_FROM") ? atoi(getenv("SCORE_FROM")) : 1024;
    if (getenv("PREFIX_CHARS")) { // score only after the first PREFIX_CHARS characters of the text
        score_from = (int) common_tokenize(vocab, params.prompt.substr(0, atoi(getenv("PREFIX_CHARS"))), true, true).size();
    }
    const int nb = llama_n_batch(c16);
    fprintf(stderr, "kvkl: %zu tokens, scoring from %d, batch %d\n", toks.size(), score_from, nb);
    // buckets of 2048 positions
    std::vector<double> kl_b(64, 0), n_b(64, 0), top_b(64, 0), nll16_b(64, 0), nll8_b(64, 0);
    std::vector<double> a, b;
    for (int i0 = 0; i0 < (int) toks.size() - 1; i0 += nb) {
        const int n = std::min(nb, (int) toks.size() - 1 - i0);
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; j++) {
            batch.token[j] = toks[i0 + j]; batch.pos[j] = i0 + j; batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
            batch.logits[j] = i0 + j >= score_from;
        }
        batch.n_tokens = n;
        if (llama_decode(c16, batch) || llama_decode(c8, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int j = 0; j < n; j++) {
            if (!batch.logits[j]) continue;
            logsoftmax(llama_get_logits_ith(c16, j), nv, a);
            logsoftmax(llama_get_logits_ith(c8, j), nv, b);
            double kl = 0; int ta = 0, tb = 0;
            for (int t = 0; t < nv; t++) { kl += std::exp(a[t]) * (a[t] - b[t]); if (a[t] > a[ta]) ta = t; if (b[t] > b[tb]) tb = t; }
            const int bk = (i0 + j) / 2048, nxt = toks[i0 + j + 1];
            kl_b[bk] += kl; n_b[bk] += 1; top_b[bk] += ta == tb; nll16_b[bk] -= a[nxt]; nll8_b[bk] -= b[nxt];
        }
        llama_batch_free(batch);
        fprintf(stderr, "\rkvkl: %d / %zu", i0 + n, toks.size());
        if ((i0 / nb) % 8 == 7) { double K=0,N=0,T=0; for (int k=0;k<64;k++){K+=kl_b[k];N+=n_b[k];T+=top_b[k];} if (N) { printf("partial at %d: n %.0f KL %.5f top-1 %.2f %%\n", i0+n, N, K/N, 100*T/N); fflush(stdout);} }
    }
    fprintf(stderr, "\n");
    double K = 0, N = 0, T = 0, A = 0, B = 0;
    for (int k = 0; k < 64; k++) {
        if (!n_b[k]) continue;
        printf("positions %5d-%5d: n %5.0f  KL %.5f  same top-1 %.2f %%  NLL f16 %.4f q8 %.4f\n", k * 2048, k * 2048 + 2047, n_b[k],
               kl_b[k] / n_b[k], 100 * top_b[k] / n_b[k], nll16_b[k] / n_b[k], nll8_b[k] / n_b[k]);
        K += kl_b[k]; N += n_b[k]; T += top_b[k]; A += nll16_b[k]; B += nll8_b[k];
    }
    printf("all: n %.0f  KL %.5f  same top-1 %.2f %%  NLL f16 %.4f q8 %.4f (ppl %.3f vs %.3f)\n", N, K / N, 100 * T / N, A / N, B / N, exp(A / N), exp(B / N));
    return 0;
}
