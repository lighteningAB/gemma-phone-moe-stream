// head-screen-quant: offline check of cheaper screens for the two-stage output head (engine/moe-flash/moe-flash-head.*).
// The engine screens all 262,144 tokens with a Q4_0 copy of Gemma 4's tied Q6_K head (396 MiB), then rescores its
// best n candidates exactly. Here: would a smaller ggml quant type (Q3_K, Q2_K, IQ3_*, IQ2_*, IQ4_XS ...) pick
// candidate sets that hold the same tokens, for greedy decoding and for sampling?
//
//   head-screen-quant dump MODEL.gguf OUT.bin TEXT...     final hidden states (after the output norm) of every
//                                                          position >= 8 of each text, up to 600 per text (moe-flash, 2 GB pool)
//   head-screen-quant eval MODEL.gguf STATES.bin SPEC...  SPEC = type[:imatrix], imatrix = none | gamma | hsq
//   head-screen-quant bench MODEL.gguf THREADS TYPE...    time of one screen matmul [n_embd x n_vocab] x 1 column, as
//                                                          the engine builds it (repacked buffer where ggml has a layout)
//
// imatrix: importance weights for the quantizer (per input dimension). gamma = output_norm.weight^2 (the final
// norm's scale, read from the model, no data needed); hsq = mean h^2 over the even-numbered states (only the odd
// ones are then scored, so the weights never see the states they are judged on).
//
// "exact" is what the engine and stock compute: the Q6_K rows dotted with the Q8_K-quantized hidden state (vec_dot).
// The screen is the type's own vec_dot with its own quantized activation, as ggml_mul_mat computes it.
// Candidates are picked as in the engine: the vocabulary is split in NTH (6) chunks, each keeps its best n / NTH.
// Per n it reports
//   miss1   exact top-1 not a candidate (greedy output would differ only if that happens)
//   chunk   the engine's MOE_FLASH_HEAD_CHECK counter: a chunk's exact best not among the chunk's candidates
//   smiss   any token of the exact sampling set (top_k 40, top_p 0.95, min_p 0.05: llama.cpp's defaults) not a candidate
//   TV      total variation distance between the final sampling distributions (temperature 0.8) from the exact
//           logits and from the engine's logits (exact for candidates, screen for the rest); mean and max
// Logits are soft-capped (Gemma 4: 30 tanh(x / 30)) before sampling, as in the model graph.

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static int dump(int argc, char ** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) {
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.moe_flash = argv[2];
    cp.moe_flash_size = 2048ull << 20;
    cp.moe_flash_direct = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_embd = llama_model_n_embd(model);
    FILE * out = fopen(argv[3], "wb");
    int32_t P = 0;
    fwrite(&n_embd, 4, 1, out);
    fwrite(&P, 4, 1, out); // patched at the end
    std::vector<float> H;
    std::vector<int32_t> tags;
    llama_batch batch = llama_batch_init(64, 0, 1);
    for (int a = 4; a < argc; ++a) {
        std::stringstream ss;
        ss << std::ifstream(argv[a]).rdbuf();
        const std::string text = ss.str();
        std::vector<llama_token> toks(text.size() + 8);
        const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
        toks.resize(std::min(n_tok, 4000));
        llama_memory_clear(llama_get_memory(ctx), true);
        int taken = 0;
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
                if (i + j >= 8 && taken < 600) {
                    const float * e = llama_get_embeddings_ith(ctx, j);
                    H.insert(H.end(), e, e + n_embd);
                    tags.push_back(a - 4);
                    ++taken;
                }
            }
        }
        fprintf(stderr, "%s: %zu tokens, %d states\n", argv[a], toks.size(), taken);
    }
    P = (int32_t) tags.size();
    fwrite(H.data(), sizeof(float), H.size(), out);
    fwrite(tags.data(), 4, tags.size(), out);
    fseek(out, 4, SEEK_SET);
    fwrite(&P, 4, 1, out);
    fclose(out);
    fprintf(stderr, "%d states written\n", P);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

struct screen {
    std::string name;
    ggml_type type;
    std::vector<uint8_t> q;
    size_t row = 0;
    double build_s = 0;
};

static const int NTH = 6;
static const int NS[] = { 256, 512, 1024, 2048, 4096 };
static const int NNS = 5;

// llama.cpp default chain on soft-capped logits: top_k 40, top_p 0.95, min_p 0.05 (on temperature-1 probabilities),
// then temperature 0.8; returns token -> probability
static std::vector<std::pair<int, double>> sample_dist(const float * l, int64_t nv) {
    std::vector<int> idx(40);
    std::vector<int> all(nv);
    for (int64_t i = 0; i < nv; ++i) {
        all[i] = (int) i;
    }
    std::partial_sort(all.begin(), all.begin() + 40, all.end(), [l](int a, int b) { return l[a] > l[b]; });
    std::copy(all.begin(), all.begin() + 40, idx.begin());
    std::vector<double> p(40);
    double z = 0;
    for (int k = 0; k < 40; ++k) {
        p[k] = std::exp((double) l[idx[k]] - l[idx[0]]);
        z += p[k];
    }
    int keep = 40;
    double cum = 0;
    for (int k = 0; k < 40; ++k) {
        cum += p[k] / z;
        if (cum >= 0.95) {
            keep = k + 1;
            break;
        }
    }
    int keep2 = 0;
    for (int k = 0; k < keep; ++k) {
        keep2 += p[k] >= 0.05 * p[0];
    }
    keep = std::max(1, keep2);
    std::vector<std::pair<int, double>> d(keep);
    double z2 = 0;
    for (int k = 0; k < keep; ++k) {
        d[k] = { idx[k], std::exp(((double) l[idx[k]] - l[idx[0]]) / 0.8) };
        z2 += d[k].second;
    }
    for (auto & x : d) {
        x.second /= z2;
    }
    return d;
}

static int eval(int argc, char ** argv) {
    ggml_cpu_init();
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(argv[2], gp);
    if (!g) {
        return 1;
    }
    float softcap = 0;
    for (int64_t k = 0; k < gguf_get_n_kv(g); ++k) {
        if (strstr(gguf_get_key(g, k), "final_logit_softcapping")) {
            softcap = gguf_get_val_f32(g, k);
        }
    }
    FILE * f = fopen(argv[2], "rb");
    const auto read_tensor = [&](const char * name, std::vector<uint8_t> & raw) -> const ggml_tensor * {
        const int64_t ti = gguf_find_tensor(g, name);
        const ggml_tensor * t = ggml_get_tensor(meta, name);
        if (ti < 0 || !t) {
            return nullptr;
        }
        raw.resize(ggml_nbytes(t));
        fseeko(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti)), SEEK_SET);
        return fread(raw.data(), 1, raw.size(), f) == raw.size() ? t : nullptr;
    };
    std::vector<uint8_t> raw, rawn;
    const ggml_tensor * E = read_tensor("token_embd.weight", raw);
    const ggml_tensor * N = read_tensor("output_norm.weight", rawn);
    if (!E) {
        fprintf(stderr, "cannot read token_embd.weight\n");
        return 1;
    }
    const int64_t n_embd = E->ne[0], n_vocab = E->ne[1];
    const size_t e_row = ggml_row_size(E->type, n_embd);

    FILE * fs = fopen(argv[3], "rb");
    int32_t ne = 0, P = 0;
    if (fread(&ne, 4, 1, fs) != 1 || fread(&P, 4, 1, fs) != 1 || ne != n_embd) {
        fprintf(stderr, "bad states file\n");
        return 1;
    }
    std::vector<float> H((size_t) P * ne);
    std::vector<int32_t> tag(P);
    if (fread(H.data(), sizeof(float), H.size(), fs) != H.size() || fread(tag.data(), 4, P, fs) != (size_t) P) {
        fprintf(stderr, "short states file\n");
        return 1;
    }
    fclose(fs);
    printf("model head %s [%lld x %lld], softcap %.1f, %d states\n", ggml_type_name(E->type), (long long) n_embd, (long long) n_vocab, softcap, P);

    // importance weights
    std::vector<float> w_gamma(n_embd, 1.0f), w_hsq(n_embd, 0.0f);
    if (N && N->type == GGML_TYPE_F32) {
        const float * gm = (const float *) rawn.data();
        for (int64_t j = 0; j < n_embd; ++j) {
            w_gamma[j] = gm[j] * gm[j];
        }
    }
    for (int p = 0; p < P; p += 2) {
        for (int64_t j = 0; j < n_embd; ++j) {
            w_hsq[j] += H[(size_t) p * n_embd + j] * H[(size_t) p * n_embd + j];
        }
    }

    const int nth = (int) std::max(1u, std::min(10u, std::thread::hardware_concurrency()));
    const ggml_type_traits * tr = ggml_get_type_traits(E->type);
    std::vector<screen> S;
    bool any_hsq = false;
    for (int a = 4; a < argc; ++a) {
        std::string spec = argv[a], tn = spec, im = "none";
        if (size_t c = spec.find(':'); c != std::string::npos) {
            tn = spec.substr(0, c);
            im = spec.substr(c + 1);
        }
        ggml_type t = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && strcasecmp(nm, tn.c_str()) == 0) {
                t = (ggml_type) i;
            }
        }
        if (t == GGML_TYPE_COUNT || (im != "none" && im != "gamma" && im != "hsq")) {
            fprintf(stderr, "bad spec %s\n", spec.c_str());
            return 2;
        }
        any_hsq |= im == "hsq";
        const float * qw = im == "gamma" ? w_gamma.data() : im == "hsq" ? w_hsq.data() : nullptr;
        if (ggml_quantize_requires_imatrix(t) && !qw) {
            fprintf(stderr, "%s needs an imatrix\n", tn.c_str());
            return 2;
        }
        screen s;
        s.name = spec;
        s.type = t;
        s.row = ggml_row_size(t, n_embd);
        s.q.resize(s.row * n_vocab);
        ggml_quantize_init(t);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int i = 0; i < nth; ++i) {
            th.emplace_back([&, i] {
                std::vector<float> fr(n_embd);
                for (int64_t r = n_vocab * i / nth; r < n_vocab * (i + 1) / nth; ++r) {
                    tr->to_float(raw.data() + r * e_row, fr.data(), n_embd);
                    ggml_quantize_chunk(t, fr.data(), s.q.data() + r * s.row, 0, 1, n_embd, qw);
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
        s.build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        S.push_back(std::move(s));
    }

    // states scored: all, or only the odd ones if some screen's weights came from the even ones
    std::vector<int> eval_p;
    for (int p = any_hsq ? 1 : 0; p < P; p += any_hsq ? 2 : 1) {
        eval_p.push_back(p);
    }
    const int PE = (int) eval_p.size();
    const int BLK = 32;

    struct acc {
        int64_t miss1[NNS] = {}, chunk[NNS] = {}, smiss[NNS] = {};
        double tv_sum[NNS] = {}, tv_max[NNS] = {};
        int64_t tv_big[NNS] = {}; // TV > 0.01
        std::vector<int64_t> rank1;
        std::map<int, std::pair<int64_t, int64_t>> tag_miss; // tag -> (states, smiss at n = 1024)
    };
    std::vector<acc> A(S.size());
    int64_t setsize = 0;

    const ggml_type_traits_cpu * te = ggml_get_type_traits_cpu(E->type);
    std::vector<float> ex((size_t) BLK * n_vocab), sc((size_t) BLK * n_vocab);
    const auto t_start = std::chrono::steady_clock::now();
    for (int b0 = 0; b0 < PE; b0 += BLK) {
        const int nb = std::min(BLK, PE - b0);
        // matrix product rows x block of states with a type's vec_dot
        const auto score = [&](const uint8_t * rows, size_t row, ggml_type t, float * outp) {
            const ggml_type_traits_cpu * tc = ggml_get_type_traits_cpu(t);
            const size_t aq = ggml_row_size(tc->vec_dot_type, n_embd);
            std::vector<uint8_t> hq((size_t) nb * aq);
            for (int k = 0; k < nb; ++k) {
                ggml_get_type_traits_cpu(tc->vec_dot_type)->from_float(H.data() + (size_t) eval_p[b0 + k] * n_embd, hq.data() + k * aq, n_embd);
            }
            std::vector<std::thread> th;
            for (int i = 0; i < nth; ++i) {
                th.emplace_back([&, i] {
                    for (int64_t r0 = n_vocab * i / nth; r0 < n_vocab * (i + 1) / nth; r0 += 64) {
                        const int64_t r1 = std::min<int64_t>(r0 + 64, n_vocab * (i + 1) / nth);
                        for (int k = 0; k < nb; ++k) {
                            for (int64_t r = r0; r < r1; ++r) {
                                tc->vec_dot((int) n_embd, outp + (size_t) k * n_vocab + r, 0, rows + r * row, 0, hq.data() + k * aq, 0, 1);
                            }
                        }
                    }
                });
            }
            for (auto & x : th) {
                x.join();
            }
            if (softcap > 0) {
                for (size_t i = 0; i < (size_t) nb * n_vocab; ++i) {
                    outp[i] = softcap * std::tanh(outp[i] / softcap);
                }
            }
        };
        score(raw.data(), e_row, E->type, ex.data());
        (void) te;
        for (size_t si = 0; si < S.size(); ++si) {
            score(S[si].q.data(), S[si].row, S[si].type, sc.data());
            std::vector<std::thread> th;
            std::vector<acc> part(nb);
            std::vector<int64_t> part_set(nb, 0);
            std::atomic<int> next{0};
            for (int i = 0; i < nth; ++i) {
                th.emplace_back([&] {
                    std::vector<int32_t> idx(n_vocab);
                    std::vector<char> is_cand(n_vocab);
                    std::vector<float> mixed(n_vocab);
                    for (int k; (k = next++) < nb;) {
                        const float * e = ex.data() + (size_t) k * n_vocab;
                        const float * s = sc.data() + (size_t) k * n_vocab;
                        acc & o = part[k];
                        const int64_t top1 = std::max_element(e, e + n_vocab) - e;
                        int64_t rk = 0;
                        for (int64_t v = 0; v < n_vocab; ++v) {
                            rk += s[v] > s[top1];
                        }
                        o.rank1.push_back(rk);
                        const auto ed = sample_dist(e, n_vocab);
                        part_set[k] = (int64_t) ed.size();
                        for (int ni = 0; ni < NNS; ++ni) {
                            std::fill(is_cand.begin(), is_cand.end(), 0);
                            int chunk_miss = 0;
                            for (int c = 0; c < NTH; ++c) {
                                const int64_t v0 = n_vocab * c / NTH, v1 = n_vocab * (c + 1) / NTH, nv = v1 - v0;
                                const int64_t nc = std::min<int64_t>(nv, std::max<int64_t>(16, NS[ni] / NTH));
                                for (int64_t v = 0; v < nv; ++v) {
                                    idx[v] = (int32_t) (v0 + v);
                                }
                                std::nth_element(idx.begin(), idx.begin() + (nc - 1), idx.begin() + nv, [s](int32_t x, int32_t y) { return s[x] > s[y]; });
                                for (int64_t v = 0; v < nc; ++v) {
                                    is_cand[idx[v]] = 1;
                                }
                                const int64_t cb = std::max_element(e + v0, e + v1) - e;
                                chunk_miss += !is_cand[cb];
                            }
                            o.chunk[ni] += chunk_miss;
                            o.miss1[ni] += !is_cand[top1];
                            bool sm = false;
                            for (auto & x : ed) {
                                sm |= !is_cand[x.first];
                            }
                            o.smiss[ni] += sm;
                            for (int64_t v = 0; v < n_vocab; ++v) {
                                mixed[v] = is_cand[v] ? e[v] : s[v];
                            }
                            const auto md = sample_dist(mixed.data(), n_vocab);
                            std::map<int, double> diff;
                            for (auto & x : ed) {
                                diff[x.first] += x.second;
                            }
                            for (auto & x : md) {
                                diff[x.first] -= x.second;
                            }
                            double tv = 0;
                            for (auto & x : diff) {
                                tv += std::fabs(x.second);
                            }
                            tv *= 0.5;
                            o.tv_sum[ni] += tv;
                            o.tv_max[ni] = std::max(o.tv_max[ni], tv);
                            o.tv_big[ni] += tv > 0.01;
                            if (NS[ni] == 1024) {
                                o.tag_miss[tag[eval_p[b0 + k]]] = { 1, sm };
                            }
                        }
                    }
                });
            }
            for (auto & x : th) {
                x.join();
            }
            acc & a = A[si];
            for (int k = 0; k < nb; ++k) {
                for (int ni = 0; ni < NNS; ++ni) {
                    a.miss1[ni] += part[k].miss1[ni];
                    a.chunk[ni] += part[k].chunk[ni];
                    a.smiss[ni] += part[k].smiss[ni];
                    a.tv_sum[ni] += part[k].tv_sum[ni];
                    a.tv_max[ni] = std::max(a.tv_max[ni], part[k].tv_max[ni]);
                    a.tv_big[ni] += part[k].tv_big[ni];
                }
                a.rank1.insert(a.rank1.end(), part[k].rank1.begin(), part[k].rank1.end());
                for (auto & x : part[k].tag_miss) {
                    a.tag_miss[x.first].first += x.second.first;
                    a.tag_miss[x.first].second += x.second.second;
                }
                if (si == 0) {
                    setsize += part_set[k];
                }
            }
        }
        fprintf(stderr, "\r%d / %d states, %.0f s", b0 + nb, PE, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    }
    fprintf(stderr, "\n");
    printf("%d states scored, mean sampling set %.2f tokens; candidates per n: %d chunks of n / %d\n", PE, (double) setsize / PE, NTH, NTH);
    for (size_t si = 0; si < S.size(); ++si) {
        acc & a = A[si];
        std::sort(a.rank1.begin(), a.rank1.end());
        printf("\n%-14s %7.1f MiB (%.3f bpw), quantized in %.1f s | top-1 rank in screen: median %lld, 99%% %lld, max %lld\n", S[si].name.c_str(),
                S[si].q.size() / 1048576.0, 8.0 * S[si].row / n_embd, S[si].build_s, (long long) a.rank1[PE / 2],
                (long long) a.rank1[(size_t) (PE * 0.99)], (long long) a.rank1.back());
        for (int ni = 0; ni < NNS; ++ni) {
            printf("  n=%-5d miss1 %4lld  chunk %4lld/%lld  smiss %4lld (%.2f%%)  TV mean %.2e max %.3f  TV>0.01 %lld\n", NS[ni],
                    (long long) a.miss1[ni], (long long) a.chunk[ni], (long long) PE * NTH, (long long) a.smiss[ni], 100.0 * a.smiss[ni] / PE,
                    a.tv_sum[ni] / PE, a.tv_max[ni], (long long) a.tv_big[ni]);
        }
        printf("  smiss at n=1024 per text:");
        for (auto & x : a.tag_miss) {
            printf(" %d:%lld/%lld", x.first, (long long) x.second.second, (long long) x.second.first);
        }
        printf("\n");
    }
    return 0;
}

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

static int bench(int argc, char ** argv) {
    ggml_cpu_init();
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(argv[2], gp);
    const int nthreads = atoi(argv[3]);
    const int64_t ti = gguf_find_tensor(g, "token_embd.weight");
    const ggml_tensor * E = ggml_get_tensor(meta, "token_embd.weight");
    std::vector<uint8_t> raw(ggml_nbytes(E));
    FILE * f = fopen(argv[2], "rb");
    fseeko(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti)), SEEK_SET);
    if (fread(raw.data(), 1, raw.size(), f) != raw.size()) {
        return 1;
    }
    const int64_t n_embd = E->ne[0], n_vocab = E->ne[1];
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nthreads);
    std::vector<float> h(n_embd);
    for (int64_t j = 0; j < n_embd; ++j) {
        h[j] = std::sin(0.37f * j) * 3.0f;
    }
    for (int a = 4; a < argc; ++a) {
        // TYPE/plain: never the repacked buffer
        std::string tn = argv[a];
        const bool force_plain = tn.size() > 6 && tn.compare(tn.size() - 6, 6, "/plain") == 0;
        if (force_plain) {
            tn.resize(tn.size() - 6);
        }
        ggml_type t = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && strcasecmp(nm, tn.c_str()) == 0) {
                t = (ggml_type) i;
            }
        }
        if (t == GGML_TYPE_COUNT) {
            fprintf(stderr, "bad type %s\n", argv[a]);
            return 2;
        }
        // weights: the head requantized (or as stored, for its own type)
        const size_t row = ggml_row_size(t, n_embd);
        std::vector<uint8_t> q(row * n_vocab);
        if (t == E->type) {
            q = raw;
        } else {
            ggml_quantize_init(t);
            std::vector<float> w_one(n_embd, 1.0f);
            std::vector<std::thread> th;
            for (int i = 0; i < 8; ++i) {
                th.emplace_back([&, i] {
                    std::vector<float> fr(n_embd);
                    for (int64_t r = n_vocab * i / 8; r < n_vocab * (i + 1) / 8; ++r) {
                        ggml_get_type_traits(E->type)->to_float(raw.data() + r * ggml_row_size(E->type, n_embd), fr.data(), n_embd);
                        ggml_quantize_chunk(t, fr.data(), q.data() + r * row, 0, 1, n_embd, ggml_quantize_requires_imatrix(t) ? w_one.data() : nullptr);
                    }
                });
            }
            for (auto & x : th) {
                x.join();
            }
        }
        ggml_init_params wp = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * wc = ggml_init(wp);
        ggml_tensor * W = ggml_new_tensor_2d(wc, t, n_embd, n_vocab);
        const bool repack = !force_plain && (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
                            t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q1_0);
        ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(W, q.data(), 0, q.size());
        q.clear();
        q.shrink_to_fit();
        ggml_init_params gp2 = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gc = ggml_init(gp2);
        ggml_tensor * x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, n_embd, 1);
        ggml_tensor * y = ggml_mul_mat(gc, W, x);
        ggml_cgraph * gf = ggml_new_graph(gc);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(gc, be);
        ggml_backend_tensor_set(x, h.data(), 0, h.size() * sizeof(float));
        std::vector<double> ms;
        for (int it = 0; it < 40; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin() + 5, ms.end());
        printf("%-8s %7.1f MiB  %s  matmul median %.2f ms  min %.2f ms  (%d threads)\n", ggml_type_name(t), ggml_nbytes(W) / 1048576.0,
                repack ? "repacked" : "plain   ", ms[5 + (ms.size() - 5) / 2], ms[5], nthreads);
        ggml_backend_buffer_free(gb);
        ggml_free(gc);
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
    }
    ggml_backend_free(be);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 5 && strcmp(argv[1], "dump") == 0) {
        return dump(argc, argv);
    }
    if (argc >= 5 && strcmp(argv[1], "eval") == 0) {
        return eval(argc, argv);
    }
    if (argc >= 5 && strcmp(argv[1], "bench") == 0) {
        return bench(argc, argv);
    }
    fprintf(stderr, "usage: %s dump MODEL.gguf OUT.bin TEXT...\n       %s eval MODEL.gguf STATES.bin TYPE[:none|gamma|hsq]...\n", argv[0], argv[0]);
    return 2;
}
