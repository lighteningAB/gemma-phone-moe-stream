// What does a window with 0..4 tokens missing at its far end do to a reply? Rule and method: ../allowance-rule.md
// allowance MODEL POOL_MIB THREADS N_WORDS TEXT_FILE...    CSV on stdout, summary and verdict on stderr
#include "moeflash-core.h"
#include "llama-kv-cache-iswa.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

typedef std::vector<llama_token> toks;
static std::vector<float> decode(llama_context * ctx, const toks & t, int from, int to) { // logits of the last one
    const int nb = (int) llama_n_batch(ctx), nv = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int i = from; i < to; i += nb) {
        common_batch b(ctx);
        for (int k = i; k < std::min(to, i + nb); k++) { b.add(t[k], k, 0, k == to - 1); }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { throw std::runtime_error("decode failed"); }
    }
    const float * l = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(l, l + nv);
}
static int best(const std::vector<float> & l) { return (int) (std::max_element(l.begin(), l.end()) - l.begin()); }
static double lse(const std::vector<float> & l) { const float m = l[best(l)]; double s = 0; for (float x : l) { s += std::exp((double) x - m); } return m + std::log(s); }
static double kl(const std::vector<float> & p, const std::vector<float> & q) {
    const double zp = lse(p), zq = lse(q); double s = 0;
    for (size_t i = 0; i < p.size(); i++) { const double a = p[i] - zp; if (a > -30) { s += std::exp(a) * (a - (q[i] - zq)); } }
    return s;
}

int main(int argc, char ** v) {
    moeflash_load_args la;
    la.path = v[1]; la.pool_mib = atoi(v[2]); la.threads = atoi(v[3]);
    const int n_words = atoi(v[4]);
    auto e = moeflash_load(la);
    llama_context * ctx = moeflash_ctx(e.get());
    llama_memory_t mem = llama_get_memory(ctx);
    llama_kv_cache * swa = dynamic_cast<llama_kv_cache_iswa &>(*mem).get_swa();
    const int W = llama_model_n_swa(e->model);
    typedef std::vector<std::pair<std::string, std::string>> chat;
    auto tokens = [&](const chat & c) {
        toks t = common_tokenize(e->vocab, moeflash_apply_template(e.get(), c), true, true);
        const llama_token bos = llama_vocab_bos(e->vocab);
        if (t.size() > 1 && t[0] == bos && t[1] == bos) { t.erase(t.begin()); }
        return t;
    };
    static const char * Q1[] = {"What is this text about? Answer in one sentence.", "Which facts matter most here?", "Summarise the text in one sentence.", "Who is this text written for?"};
    static const char * Q2[] = {"Explain the main point again in about 80 words, for a beginner.", "Write a short paragraph that criticises the text.", "Which three details would you check first, and why?",
                                "Turn the most important idea into a short story.", "What does the text leave out? Answer in a few sentences."};
    const char * NAME[] = {"0a", "1", "2", "3", "4", "0b"};
    struct row { int changed = 0, worse = 0, better = 0; double gap = 0, kl = 0; int n = 0, open_changed = 0, open_n = 0; double open_gap = 0; } R[6];

    struct piece { std::string text, name; bool opening; };
    std::vector<piece> pieces;
    for (int f = 5; f < argc; f++) {
        std::stringstream ss; ss << std::ifstream(v[f]).rdbuf();
        const toks t = common_tokenize(e->vocab, ss.str(), false, false);
        const std::string name = std::string(v[f]).substr(std::string(v[f]).find_last_of('/') + 1);
        auto cut = [&](size_t a, size_t n) { return common_detokenize(e->vocab, toks(t.begin() + a, t.begin() + std::min(t.size(), a + n)), false); };
        const size_t n = (size_t) (W * (1.15 + 0.1 * (f % 4)));
        if (t.size() < n) { fprintf(stderr, "%s is too short (%zu tokens)\n", name.c_str(), t.size()); return 2; }
        pieces.push_back({cut((t.size() - n) / 2, n), name, false}); // from the middle of the file
        if (f - 5 < 3) { // "opening": the length for which the first window that is full starts right after the start token
            for (size_t len = W; len > (size_t) W / 2; len--) {
                const toks p = tokens({{"user", cut(0, len) + "\n\n" + Q1[(f - 5) % 4]}});
                const toks q = tokens({{"user", cut(0, len) + "\n\n" + Q1[(f - 5) % 4]}, {"assistant", "x"}, {"user", "y"}});
                int k = 0; while (k < (int) p.size() && p[k] == q[k]) { k++; }
                if (k == W) { pieces.push_back({cut(0, len), name, true}); break; }
            }
        }
    }
    printf("text,opening,word,run,ref_id,ref_margin,id,gap,kl\n");
    for (size_t i = 0; i < pieces.size(); i++) {
        const auto & pc = pieces[i];
        chat c = {{"user", pc.text + "\n\n" + Q1[(pc.opening ? 0 : i) % 4]}};
        if (pc.opening) { // the question the length was found with
            for (int f = 5; f < 8 && f < argc; f++) { if (std::string(v[f]).find(pc.name) != std::string::npos) { c[0].second = pc.text + "\n\n" + Q1[(f - 5) % 4]; } }
        }
        const toks p = tokens(c);
        c.push_back({"assistant", "It explains a technical topic step by step and gives measured numbers for each step."});
        c.push_back({"user", Q2[i % 5]});
        toks full = tokens(c);
        int k = 0; while (k < (int) p.size() && p[k] == full[k]) { k++; }       // what the engine keeps of the first request
        const int lo = k + 1 - W, n = (int) full.size();
        if (lo < 1 || (pc.opening && lo != 1)) { fprintf(stderr, "%s: window not full (%d)\n", pc.name.c_str(), lo); return 2; }
        // the fresh read writes the reply
        llama_memory_clear(mem, true);
        std::vector<std::vector<float>> ref;
        toks reply;
        for (int w = 0; w < n_words; w++) {
            ref.push_back(w == 0 ? decode(ctx, full, 0, n) : decode(ctx, full, n + w - 1, n + w));
            reply.push_back(best(ref.back()));
            full.push_back(reply.back());
            if (llama_vocab_is_eog(e->vocab, reply.back())) { break; }
        }
        llama_memory_clear(mem, true);
        decode(ctx, full, 0, k);
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));            // as the hand-over from the GPU: one window
        if (llama_state_seq_get_data(ctx, state.data(), state.size(), 0) != state.size()) { fprintf(stderr, "state out failed\n"); return 1; }
        std::vector<char> changed0(reply.size());
        for (int r = 0; r < 6; r++) {
            llama_memory_clear(mem, true);
            if (r < 5) {
                if (llama_state_seq_set_data(ctx, state.data(), state.size(), 0) == 0) { fprintf(stderr, "state in failed\n"); return 1; }
                swa->seq_rm(0, 0, lo + r);
                if (llama_memory_seq_pos_min(mem, 0) != lo + r || llama_memory_seq_pos_max(mem, 0) != k - 1) { fprintf(stderr, "wrong window\n"); return 1; }
            } else {
                decode(ctx, full, 0, k / 2 + 7);
                decode(ctx, full, k / 2 + 7, k);
            }
            for (size_t w = 0; w < reply.size(); w++) {
                const auto l = w == 0 ? decode(ctx, full, k, n) : decode(ctx, full, n + (int) w - 1, n + (int) w);
                const int id = best(l);
                const bool ch = id != reply[w];
                const double gap = ref[w][reply[w]] - ref[w][id], d = kl(ref[w], l);
                if (r == 0) { changed0[w] = ch; }
                row & x = R[r];
                x.n++; x.changed += ch; x.worse += ch && !changed0[w]; x.better += !ch && changed0[w]; x.gap = std::max(x.gap, gap); x.kl += d;
                if (pc.opening) { x.open_n++; x.open_changed += ch; x.open_gap = std::max(x.open_gap, gap); }
                auto two = ref[w]; std::nth_element(two.begin(), two.begin() + 1, two.end(), std::greater<float>());
                printf("%s,%d,%zu,%s,%d,%.4f,%d,%.4f,%.3e\n", pc.name.c_str(), pc.opening, w, NAME[r], reply[w], ref[w][reply[w]] - two[1], id, gap, d);
            }
        }
        fflush(stdout);
        fprintf(stderr, "text: %s%s, %d tokens kept, %zu words\n", pc.name.c_str(), pc.opening ? " (opening)" : "", k, reply.size());
    }
    const double limit = std::max(2 * std::max(R[0].gap, R[5].gap), 0.1);
    bool fail = false;
    fprintf(stderr, "summary: %zu texts, gap limit %.3f\n", pieces.size(), limit);
    for (int r : {0, 5, 1, 2, 3, 4}) {
        const row & x = R[r];
        double p = 0, t = std::pow(0.5, x.worse + x.better); // P(at least `worse` of worse + better)
        for (int j = 0, m = x.worse + x.better; j <= m; j++) { if (j >= x.worse) { p += t; } t = t * (m - j) / (j + 1); }
        const bool bad = r >= 1 && r <= 4 && (x.gap > limit || p < 0.05);
        fail = fail || bad;
        fprintf(stderr, "summary: missing %-2s: first choice changed %3d of %d, largest gap %.3f, only here %d, only in 0a %d (p %.3f), mean KL %.2e | opening: %d of %d, gap %.3f%s\n", NAME[r],
                x.changed, x.n, x.gap, x.worse, x.better, p, x.kl / std::max(1, x.n), x.open_changed, x.open_n, x.open_gap, bad ? "  FAILS" : "");
    }
    fprintf(stderr, "verdict: %s\n", fail ? "the allowance FAILS" : "the allowance passes");
    return fail ? 3 : 0;
}
