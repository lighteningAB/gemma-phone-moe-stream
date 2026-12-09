// route-ahead: can a MoE layer's routed experts be predicted before its router runs, early enough to
// start reading the missing ones from flash? Offline measurement on the real model.
//
//   route-ahead MODEL.gguf TEXT [N_TOKENS] [K]
//
// Decodes TEXT one token at a time (engine, 4 GB pool) and records, per token and layer L: the router
// logits (-> the experts used), the router's input direction u_L, and the layer output x_L. Predictors for
// the experts of layer L+1, both applying layer L+1's own router to an earlier vector:
//   early: to u_L, the router input of layer L (known when layer L's reads are kicked: one layer of lead)
//   late:  to x_L, the output of layer L (known before layer L+1's attention: one attention of lead)
// A per-layer LRU cache of SLOTS experts is simulated on the true sequence; for each true miss the tool
// asks whether the predictor's top-m held it (the read could have started early), and counts the reads a
// predictor would have started for experts that were then not used (wasted).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <sstream>
#include <string>
#include <vector>

struct rec { std::vector<float> logits, u, x; };
struct capture {
    int n_layer = 0;
    std::vector<rec> cur; // per layer, the token being decoded
};

static bool on_eval(ggml_tensor * t, bool ask, void * user) {
    capture & c = *(capture *) user;
    int il = -1;
    const bool is_logits = sscanf(t->name, "ffn_moe_logits-%d", &il) == 1;
    const bool is_out    = !is_logits && sscanf(t->name, "l_out-%d", &il) == 1;
    if (!is_logits && !is_out) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (il < 0 || il >= c.n_layer) {
        return true;
    }
    const auto get = [](const ggml_tensor * x) { // last column
        const int64_t n = x->ne[0], col = x->ne[1] - 1;
        std::vector<float> v(n);
        ggml_backend_tensor_get(x, v.data(), col * n * sizeof(float), n * sizeof(float));
        return v;
    };
    if (is_logits) {
        c.cur[il].logits = get(t);
        c.cur[il].u      = get(t->src[1]); // rms_norm(attn_out) / sqrt(n) * scale_L; the scale is divided out below
    } else {
        c.cur[il].x = get(t);
    }
    return true;
}

static std::vector<int> top(const std::vector<float> & v, int m) {
    std::vector<int> idx(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        idx[i] = (int) i;
    }
    std::partial_sort(idx.begin(), idx.begin() + m, idx.end(), [&](int a, int b) { return v[a] > v[b]; });
    idx.resize(m);
    return idx;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT [N_TOKENS] [K]\n", argv[0]);
        return 2;
    }
    const int want = argc > 3 ? atoi(argv[3]) : 600;
    const int K    = argc > 4 ? atoi(argv[4]) : 8;
    const int SLOTS = 42; // 4 GB pool on the 26B
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    capture cap;
    cap.n_layer = llama_model_n_layer(model);
    cap.cur.resize(cap.n_layer);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.moe_flash = argv[1];
    cp.moe_flash_size = 4096ull << 20;
    cp.moe_flash_direct = true;
    cp.cb_eval = on_eval;
    cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);

    std::stringstream ss;
    ss << std::ifstream(argv[2]).rdbuf();
    const std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 8);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
    toks.resize(std::min(n_tok, want));

    std::vector<std::vector<rec>> all; // [token][layer]
    llama_batch batch = llama_batch_init(1, 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.n_tokens = 1;
        batch.token[0] = toks[i];
        batch.pos[0] = (llama_pos) i;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        all.push_back(cap.cur);
        if (i % 50 == 0) {
            fprintf(stderr, "\rdecoded %zu / %zu", i, toks.size());
        }
    }
    fprintf(stderr, "\n");
    llama_free(ctx);

    // routers: gate_inp [n_embd, n_expert] F32 and its input scale [n_embd] F32, from the file
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(argv[1], gp);
    FILE * f = fopen(argv[1], "rb");
    const auto load = [&](const std::string & name) {
        std::vector<float> v;
        const int64_t ti = gguf_find_tensor(g, name.c_str());
        const ggml_tensor * t = ti >= 0 ? ggml_get_tensor(meta, name.c_str()) : nullptr;
        if (t && t->type == GGML_TYPE_F32) {
            v.resize(ggml_nelements(t));
            fseeko(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti)), SEEK_SET);
            if (fread(v.data(), sizeof(float), v.size(), f) != v.size()) {
                v.clear();
            }
        }
        return v;
    };
    std::vector<std::vector<float>> G(cap.n_layer), S(cap.n_layer);
    int n_expert = 0;
    for (int l = 0; l < cap.n_layer; ++l) {
        G[l] = load("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
        S[l] = load("blk." + std::to_string(l) + ".ffn_gate_inp.scale");
        if (!G[l].empty()) {
            n_expert = (int) (G[l].size() / n_embd);
        }
    }
    const auto route = [&](int l, const std::vector<float> & dir) { // logits of layer l's router on a unit-rms direction / sqrt(n)
        std::vector<float> out(n_expert, 0.0f);
        for (int e = 0; e < n_expert; ++e) {
            const float * w = G[l].data() + (size_t) e * n_embd;
            float s = 0;
            for (int j = 0; j < n_embd; ++j) {
                s += w[j] * dir[j] * S[l][j];
            }
            out[e] = s;
        }
        return out;
    };

    // check: the recorded u_L reproduces layer L's own logits
    {
        const rec & r = all.back()[cap.n_layer / 2];
        std::vector<float> dir(n_embd);
        for (int j = 0; j < n_embd; ++j) {
            dir[j] = r.u[j] / S[cap.n_layer / 2][j];
        }
        const std::vector<float> re = route(cap.n_layer / 2, dir);
        double err = 0;
        for (int e = 0; e < n_expert; ++e) {
            err = std::max(err, (double) std::fabs(re[e] - r.logits[e]));
        }
        printf("check: router recomputed from the recorded input, max |diff| %.2g\n", err);
    }

    // Simulation with the prefetches in the cache: before layer l's router runs, the predictor's top-m that
    // are not resident are read (and take a slot, evicting the least recently used); then the true experts
    // are used, and those still not resident are blocking misses (the token waits for them).
    const int MS[] = { 0, K / 2, (3 * K) / 4, K, K + K / 2, 2 * K };
    printf("tokens %zu, layers %d, experts %d, k = %d, cache %d slots per layer (LRU)\n", all.size(), cap.n_layer, n_expert, K, SLOTS);
    for (int mode = 0; mode < 2; ++mode) {
        for (int m : MS) {
            if (m == 0 && mode == 1) {
                continue;
            }
            long used = 0, blocking = 0, spec = 0, spec_used = 0;
            for (int l = 1; l < cap.n_layer; ++l) {
                if (G[l].empty() || all[0][l].logits.empty() || all[0][l - 1].u.empty()) {
                    continue;
                }
                std::list<int> lru; // front = most recent
                const auto cached = [&](int e) { return std::find(lru.begin(), lru.end(), e) != lru.end(); };
                const auto touch = [&](int e) {
                    lru.remove(e);
                    lru.push_front(e);
                    while ((int) lru.size() > SLOTS) {
                        lru.pop_back();
                    }
                };
                for (size_t t = 0; t < all.size(); ++t) {
                    const rec & prev = all[t][l - 1];
                    const std::vector<int> act = top(all[t][l].logits, K);
                    if (m > 0) {
                        std::vector<float> dir(n_embd);
                        if (mode == 0) {
                            for (int j = 0; j < n_embd; ++j) {
                                dir[j] = prev.u[j] / S[l - 1][j];
                            }
                        } else {
                            double s2 = 0;
                            for (int j = 0; j < n_embd; ++j) {
                                s2 += (double) prev.x[j] * prev.x[j];
                            }
                            const float sc = 1.0f / (float) std::sqrt(s2 / n_embd + 1e-6) / std::sqrt((float) n_embd);
                            for (int j = 0; j < n_embd; ++j) {
                                dir[j] = prev.x[j] * sc;
                            }
                        }
                        for (int e : top(route(l, dir), m)) {
                            if (!cached(e)) {
                                spec++;
                                spec_used += std::find(act.begin(), act.end(), e) != act.end();
                                touch(e);
                            }
                        }
                    }
                    for (int e : act) {
                        used++;
                        blocking += !cached(e);
                    }
                    for (int e : act) {
                        touch(e);
                    }
                }
            }
            const double per_tok = 1.0 / all.size();
            printf("%-5s top-%-2d: blocking misses %.1f / token | early reads %.1f / token (%.0f%% then used) | all reads %.1f / token\n",
                    m == 0 ? "none" : mode == 0 ? "early" : "late", m, blocking * per_tok, spec * per_tok,
                    spec ? 100.0 * spec_used / spec : 0.0, (blocking + spec) * per_tok);
        }
    }

    // Early predictor with a cheaper router copy and with a confidence gate. A router copy quantized like
    // ggml's Q8_0 / Q4_0 (blocks of 32, the activation quantized to Q8_0 as the CPU matmul does) is compared
    // with the F32 predictor (same top-m set). The gate reads an early expert only if its softmax probability
    // under the predictor (over all experts) is at least t.
    const auto fake_quant = [&](std::vector<float> & v, int bits) { // in place, blocks of 32 along each row
        const float qmax = bits == 8 ? 127.0f : 8.0f;
        for (size_t b = 0; b + 32 <= v.size(); b += 32) {
            float amax = 0, mx = 0;
            for (int i = 0; i < 32; ++i) {
                if (std::fabs(v[b + i]) > amax) { amax = std::fabs(v[b + i]); mx = v[b + i]; }
            }
            if (amax == 0) {
                continue;
            }
            // Q8_0: d = amax/127, q = round(x/d); Q4_0: d = max/-8, q = clamp(round(x/d) + 8, 0, 15) - 8
            const float d = bits == 8 ? amax / 127.0f : mx / -8.0f;
            for (int i = 0; i < 32; ++i) {
                float q = std::round(v[b + i] / d);
                if (bits == 4) {
                    q = std::fmin(7.0f, std::fmax(-8.0f, q));
                } else {
                    q = std::fmin(qmax, std::fmax(-qmax, q));
                }
                v[b + i] = q * d;
            }
        }
    };
    std::vector<std::vector<float>> GS[3]; // [0] F32 router, [1] Q8_0 of it, [2] Q4_0 of it
    for (int q = 0; q < 3; ++q) {
        GS[q].resize(cap.n_layer);
        for (int l = 0; l < cap.n_layer; ++l) {
            if (G[l].empty()) {
                continue;
            }
            GS[q][l] = G[l]; // the weight as stored; the scale goes into the activation, as in the graph
            if (q > 0) {
                fake_quant(GS[q][l], q == 1 ? 8 : 4);
            }
        }
    }
    const auto route_q = [&](int q, int l, std::vector<float> dir) {
        for (int j = 0; j < n_embd; ++j) {
            dir[j] *= S[l][j];
        }
        if (q > 0) {
            fake_quant(dir, 8);
        }
        std::vector<float> out(n_expert, 0.0f);
        for (int e = 0; e < n_expert; ++e) {
            const float * w = GS[q][l].data() + (size_t) e * n_embd;
            float s = 0;
            for (int j = 0; j < n_embd; ++j) {
                s += w[j] * dir[j];
            }
            out[e] = s;
        }
        return out;
    };
    const auto early_dir = [&](int l, size_t t) {
        const rec & prev = all[t][l - 1];
        std::vector<float> dir(n_embd);
        for (int j = 0; j < n_embd; ++j) {
            dir[j] = prev.u[j] / S[l - 1][j];
        }
        return dir;
    };
    {
        const int ms[] = { 4, 6, 8 };
        for (int q = 1; q < 3; ++q) {
            for (int m : ms) {
                long same = 0, total = 0, sets = 0, sets_same = 0;
                for (int l = 1; l < cap.n_layer; ++l) {
                    if (G[l].empty() || all[0][l - 1].u.empty()) {
                        continue;
                    }
                    for (size_t t = 0; t < all.size(); ++t) {
                        const std::vector<float> dir = early_dir(l, t);
                        std::vector<int> a = top(route_q(0, l, dir), m), b = top(route_q(q, l, dir), m);
                        std::sort(a.begin(), a.end());
                        std::sort(b.begin(), b.end());
                        std::vector<int> c;
                        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(c));
                        same += (long) c.size();
                        total += m;
                        sets++;
                        sets_same += a == b;
                    }
                }
                printf("cheap router %s, early top-%d: %.1f%% of experts agree with F32, %.1f%% identical sets\n",
                        q == 1 ? "Q8_0" : "Q4_0", m, 100.0 * same / total, 100.0 * sets_same / sets);
            }
        }
    }
    // second chance (l15): early top-4 (Q8_0 router, as on the phone), then a late predictor (layer L+1's
    // router on layer L's output, Q8_0) reads its top-m2 that are still not resident. Blocking misses split by
    // which read covered them: early (one layer of lead), late (lead = L+1's attention + shared expert, ~1 ms
    // on the phone), none.
    {
        const auto late_dir = [&](int l, size_t t) {
            const rec & prev = all[t][l - 1];
            double s2 = 0;
            for (int j = 0; j < n_embd; ++j) {
                s2 += (double) prev.x[j] * prev.x[j];
            }
            const float sc = 1.0f / (float) std::sqrt(s2 / n_embd + 1e-6) / std::sqrt((float) n_embd);
            std::vector<float> dir(n_embd);
            for (int j = 0; j < n_embd; ++j) {
                dir[j] = prev.x[j] * sc;
            }
            return dir;
        };
        for (int m2 : { 0, 2, 4, 6, 8 }) {
            long miss_none = 0, miss_late = 0, miss_early = 0, early = 0, early_used = 0, late = 0, late_used = 0;
            for (int l = 1; l < cap.n_layer; ++l) {
                if (G[l].empty() || all[0][l].logits.empty() || all[0][l - 1].u.empty() || all[0][l - 1].x.empty()) {
                    continue;
                }
                std::list<int> lru;
                std::vector<int> how(n_expert, 0); // 1 = early read this token, 2 = late read this token
                const auto cached = [&](int e) { return std::find(lru.begin(), lru.end(), e) != lru.end(); };
                const auto touch = [&](int e) {
                    lru.remove(e);
                    lru.push_front(e);
                    while ((int) lru.size() > SLOTS) {
                        how[lru.back()] = 0;
                        lru.pop_back();
                    }
                };
                for (size_t t = 0; t < all.size(); ++t) {
                    std::fill(how.begin(), how.end(), 0);
                    const std::vector<int> act = top(all[t][l].logits, K);
                    const auto is_act = [&](int e) { return std::find(act.begin(), act.end(), e) != act.end(); };
                    for (int e : top(route_q(1, l, early_dir(l, t)), 4)) {
                        if (!cached(e)) {
                            early++;
                            early_used += is_act(e);
                            touch(e);
                            how[e] = 1;
                        }
                    }
                    if (m2 > 0) {
                        for (int e : top(route_q(1, l, late_dir(l, t)), m2)) {
                            if (!cached(e)) {
                                late++;
                                late_used += is_act(e);
                                touch(e);
                                how[e] = 2;
                            }
                        }
                    }
                    for (int e : act) {
                        if (!cached(e)) {
                            miss_none++;
                        } else if (how[e] == 1) {
                            miss_early++;
                        } else if (how[e] == 2) {
                            miss_late++;
                        }
                    }
                    for (int e : act) {
                        touch(e);
                    }
                }
            }
            const double pt = 1.0 / all.size();
            printf("second chance top-%d: misses per token not read early %.2f | covered by early read %.2f, late read %.2f | "
                   "early reads %.2f (%.0f%% used), late reads %.2f (%.0f%% used)\n", m2, miss_none * pt, miss_early * pt,
                   miss_late * pt, early * pt, early ? 100.0 * early_used / early : 0.0, late * pt, late ? 100.0 * late_used / late : 0.0);
        }
    }
    // l16 variants: reads issued two layers ahead (layer l's router on layer l-2's router input), one layer ahead
    // (early), and after layer l-1 (late), each its top-m of what is not resident; Q8_0 routers. Misses that no
    // read covered, per token and per layer.
    {
        struct variant { const char * name; int two, early, late; };
        const variant vs[] = {
            { "A  early 4",               0, 4, 0 }, { "B  early 4 + late 4",       0, 4, 4 },
            { "C  late 4",                0, 0, 4 }, { "C  late 6",                 0, 0, 6 },
            { "E  two-ahead 2 + early 4", 2, 4, 0 }, { "E+ two-ahead 2 + early 4 + late 4", 2, 4, 4 },
        };
        const auto late_dir2 = [&](int l, size_t t) {
            const rec & prev = all[t][l - 1];
            double s2 = 0;
            for (int j = 0; j < n_embd; ++j) {
                s2 += (double) prev.x[j] * prev.x[j];
            }
            const float sc = 1.0f / (float) std::sqrt(s2 / n_embd + 1e-6) / std::sqrt((float) n_embd);
            std::vector<float> dir(n_embd);
            for (int j = 0; j < n_embd; ++j) {
                dir[j] = prev.x[j] * sc;
            }
            return dir;
        };
        for (const variant & V : vs) {
            long uncovered = 0, reads = 0, reads_used = 0;
            std::vector<long> per_layer(cap.n_layer, 0);
            for (int l = 1; l < cap.n_layer; ++l) {
                if (G[l].empty() || all[0][l].logits.empty() || all[0][l - 1].u.empty() || all[0][l - 1].x.empty()) {
                    continue;
                }
                std::list<int> lru;
                const auto cached = [&](int e) { return std::find(lru.begin(), lru.end(), e) != lru.end(); };
                const auto touch = [&](int e) {
                    lru.remove(e);
                    lru.push_front(e);
                    while ((int) lru.size() > SLOTS) {
                        lru.pop_back();
                    }
                };
                for (size_t t = 0; t < all.size(); ++t) {
                    const std::vector<int> act = top(all[t][l].logits, K);
                    const auto issue = [&](const std::vector<float> & lg, int m) {
                        for (int e : top(lg, m)) {
                            if (!cached(e)) {
                                reads++;
                                reads_used += std::find(act.begin(), act.end(), e) != act.end();
                                touch(e);
                            }
                        }
                    };
                    if (V.two > 0 && l >= 2 && !all[t][l - 2].u.empty()) {
                        std::vector<float> dir(n_embd);
                        for (int j = 0; j < n_embd; ++j) {
                            dir[j] = all[t][l - 2].u[j] / S[l - 2][j];
                        }
                        issue(route_q(1, l, dir), V.two);
                    }
                    if (V.early > 0) {
                        issue(route_q(1, l, early_dir(l, t)), V.early);
                    }
                    if (V.late > 0) {
                        issue(route_q(1, l, late_dir2(l, t)), V.late);
                    }
                    for (int e : act) {
                        if (!cached(e)) {
                            uncovered++;
                            per_layer[l]++;
                        }
                    }
                    for (int e : act) {
                        touch(e);
                    }
                }
            }
            const double pt = 1.0 / all.size();
            printf("l16 %-34s: uncovered misses %.2f / token | reads ahead %.2f / token (%.0f%% used) | per layer:",
                    V.name, uncovered * pt, reads * pt, reads ? 100.0 * reads_used / reads : 0.0);
            for (int l = 1; l < cap.n_layer; ++l) {
                printf(" %.2f", per_layer[l] * pt);
            }
            printf("\n");
        }
    }
    // gate sweep: LRU simulation as above, early mode, predictor top-m with softmax prob >= t
    {
        const int   ms[] = { 4, 6, 8 };
        const float ts[] = { 0.0f, 0.02f, 0.025f, 0.03f, 0.035f, 0.04f, 0.045f, 0.05f, 0.08f, 0.12f };
        for (int q = 0; q < 2; q += 1) {
            for (int m : ms) {
                for (float th : ts) {
                    if (q > 0 && !(m == 4 || m == 6)) {
                        continue;
                    }
                    long blocking = 0, spec = 0, spec_used = 0;
                    for (int l = 1; l < cap.n_layer; ++l) {
                        if (G[l].empty() || all[0][l].logits.empty() || all[0][l - 1].u.empty()) {
                            continue;
                        }
                        std::list<int> lru;
                        const auto cached = [&](int e) { return std::find(lru.begin(), lru.end(), e) != lru.end(); };
                        const auto touch = [&](int e) {
                            lru.remove(e);
                            lru.push_front(e);
                            while ((int) lru.size() > SLOTS) {
                                lru.pop_back();
                            }
                        };
                        for (size_t t = 0; t < all.size(); ++t) {
                            const std::vector<int> act = top(all[t][l].logits, K);
                            const std::vector<float> lg = route_q(q, l, early_dir(l, t));
                            const float mx = *std::max_element(lg.begin(), lg.end());
                            double z = 0;
                            for (float v : lg) {
                                z += std::exp((double) v - mx);
                            }
                            for (int e : top(lg, m)) {
                                const double p = std::exp((double) lg[e] - mx) / z;
                                if (p < th || cached(e)) {
                                    continue;
                                }
                                spec++;
                                spec_used += std::find(act.begin(), act.end(), e) != act.end();
                                touch(e);
                            }
                            for (int e : act) {
                                blocking += !cached(e);
                            }
                            for (int e : act) {
                                touch(e);
                            }
                        }
                    }
                    const double per_tok = 1.0 / all.size();
                    printf("gate %s top-%d p>=%.2f: blocking misses %.2f / token | early reads %.2f / token (%.0f%% used)\n",
                            q == 0 ? "F32 " : q == 1 ? "Q8_0" : "Q4_0", m, th, blocking * per_tok, spec * per_tok,
                            spec ? 100.0 * spec_used / spec : 0.0);
                }
            }
        }
    }
    return 0;
}
