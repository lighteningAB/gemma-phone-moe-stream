// What does the model lose when old messages leave a long chat? Teacher-forced on finished chats.
//
//   long-chat MODEL.gguf CHATS.txt     (CHATS.txt from prep.py: token ids only)
//
// Each chat is head (system prompt + opener) | old messages | recent messages | tail (the last replies, scored).
//   full      everything kept (the reference)
//   reread    old messages left out and the rest read again from the head on: what the app does today
//   gap       old messages deleted from the chat state, nothing read again; positions keep their gap
//   +note     the same with a short summary of the old messages: after the head (reread), after the recent messages (gap)
//   q8 ...    chat state stored in 8 bits
// Scored on the tokens the model wrote: -log p of the token that was written, KL(full || variant), same first choice.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

typedef std::vector<llama_token> toks;
static const int UB = 512;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct runner {
    llama_context * ctx;
    int n_vocab, pos = 0, n_read = 0;

    void reset() { llama_memory_clear(llama_get_memory(ctx), true); pos = 0; n_read = 0; }

    // reads t; with lp, the log-probabilities after each token are appended for the rows where want[i]
    void read(const toks & t, const std::vector<int> * want = nullptr, std::vector<float> * lp = nullptr) {
        const int step = lp ? 128 : UB;
        for (size_t i = 0; i < t.size(); i += step) {
            const int n = (int) std::min<size_t>(step, t.size() - i);
            llama_batch b = llama_batch_init(n, 0, 1);
            b.n_tokens = n;
            for (int j = 0; j < n; ++j) {
                b.token[j] = t[i + j]; b.pos[j] = pos + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0;
                b.logits[j] = lp ? (*want)[i + j] : 0;
            }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", pos); exit(1); }
            for (int j = 0; lp && j < n; ++j) {
                if (!(*want)[i + j]) { continue; }
                const float * l = llama_get_logits_ith(ctx, j);
                const float m = *std::max_element(l, l + n_vocab);
                double s = 0;
                for (int v = 0; v < n_vocab; ++v) { s += std::exp((double) l[v] - m); }
                const float z = m + (float) std::log(s);
                for (int v = 0; v < n_vocab; ++v) { lp->push_back(l[v] - z); }
            }
            llama_batch_free(b);
            pos += n; n_read += n;
        }
    }
};

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.gguf CHATS.txt\n", argv[0]); return 2; }
    llama_backend_init();
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) { fputs(s, stderr); } }, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto make = [&](ggml_type t) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 8192; cp.n_batch = UB; cp.n_ubatch = UB; cp.n_threads = cp.n_threads_batch = 6;
        cp.type_k = cp.type_v = t; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.swa_full = false;
        cp.moe_flash = argv[1]; cp.moe_flash_size = 1024ull << 20; cp.moe_flash_direct = true;
        llama_context * c = llama_init_from_model(model, cp);
        if (!c) { exit(1); }
        return runner{c, nv};
    };
    runner f16 = make(GGML_TYPE_F16), q8 = make(GGML_TYPE_Q8_0);

    std::ifstream in(argv[2]);
    std::string name, line;
    printf("chat,variant,scored,nll,kl,same_first,tokens_in_state,read_at_trim,drop_ms\n");
    while (std::getline(in, name)) {
        const auto ints = [&] { std::getline(in, line); std::istringstream s(line); toks v; int x; while (s >> x) { v.push_back(x); } return v; };
        const toks head = ints(), old = ints(), recent = ints(), note = ints(), tail = ints(), wrote = ints();
        // row i predicts token i + 1
        std::vector<int> want(tail.size(), 0);
        toks target;
        for (size_t i = 0; i + 1 < tail.size(); ++i) { if (wrote[i + 1]) { want[i] = 1; target.push_back(tail[i + 1]); } }
        std::vector<float> ref;
        const auto run = [&](const char * label, runner & r, bool drop, bool gap, bool with_note) {
            r.reset();
            double ms = 0;
            int at_trim = 0;
            if (!drop || gap) {
                r.read(head); r.read(old); r.read(recent);
                const int before = r.n_read;
                if (gap) {
                    const double t0 = now_ms();
                    if (!llama_memory_seq_rm(llama_get_memory(r.ctx), 0, (llama_pos) head.size(), (llama_pos) (head.size() + old.size()))) { fprintf(stderr, "seq_rm refused\n"); exit(1); }
                    ms = now_ms() - t0;
                }
                if (with_note) { r.read(note); }
                at_trim = r.n_read - before;
            } else {
                r.read(head);
                if (with_note) { r.read(note); }
                r.read(recent);
                at_trim = r.n_read - (int) head.size(); // the head is still in the state, the rest is read again
            }
            const int state = (int) (head.size() + (drop ? 0 : old.size()) + recent.size() + (with_note ? note.size() : 0));
            std::vector<float> lp;
            lp.reserve(target.size() * (size_t) nv);
            r.read(tail, &want, &lp);
            if (ref.empty()) { ref = lp; }
            double nll = 0, kl = 0; int same = 0;
            for (size_t i = 0; i < target.size(); ++i) {
                const float * p = &ref[i * nv], * q = &lp[i * nv];
                nll -= q[target[i]];
                for (int v = 0; v < nv; ++v) { if (p[v] > -25) { kl += std::exp((double) p[v]) * (p[v] - q[v]); } }
                same += std::max_element(p, p + nv) - p == std::max_element(q, q + nv) - q;
            }
            const double n = (double) target.size();
            printf("%s,%s,%zu,%.4f,%.4f,%.4f,%d,%d,%.2f\n", name.c_str(), label, target.size(), nll / n, kl / n, same / n, state, at_trim, ms);
            fflush(stdout);
        };
        run("full",        f16, false, false, false);
        run("reread",      f16, true,  false, false);
        run("gap",         f16, true,  true,  false);
        run("reread+note", f16, true,  false, true);
        run("gap+note",    f16, true,  true,  true);
        run("q8 full",     q8,  false, false, false);
        run("q8 gap+note", q8,  true,  true,  true);
    }
    return 0;
}
