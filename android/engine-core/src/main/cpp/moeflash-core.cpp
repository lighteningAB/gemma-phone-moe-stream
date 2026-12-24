// Engine core of the service (see moeflash-core.h). One engine = one model + one decode context. All calls on an
// engine except setting `cancel` and moe_hybrid_session::release_gpu() come from one (worker) thread.

#include "moeflash-core.h"

#include "arg.h"
#include "json.h"
#include "json-schema-to-grammar.h"
#include "sampling.h"

#include "llama-context.h" // private llama.cpp header: llama_context::get_cparams().moe_flash
#include "moe-flash.h"     // engine statistics

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

std::atomic<bool> g_moeflash_abort_load{false};

namespace {

bool load_progress(float, void *) { return !g_moeflash_abort_load.load(); }

llama_token single_token(const llama_vocab * vocab, const char * text) {
    auto t = common_tokenize(vocab, text, false, true);
    return t.size() == 1 ? t[0] : LLAMA_TOKEN_NULL;
}

// length of the longest prefix of s[0, n) that ends on a UTF-8 character boundary
size_t utf8_complete(const std::string & s, size_t n) {
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) == 0x80) { i--; back++; continue; } // continuation byte
        int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return (int) (n - (i - 1)) >= need ? n : i - 1;
    }
    return n;
}

std::vector<common_chat_msg> to_msgs(const std::vector<std::pair<std::string, std::string>> & in) {
    std::vector<common_chat_msg> msgs;
    for (const auto & rc : in) {
        common_chat_msg m;
        m.role    = rc.first;
        m.content = rc.second;
        msgs.push_back(std::move(m));
    }
    return msgs;
}

// The schema is not given to the template: Gemma 4's handler would wrap the answer in a ```json
// fence and allow a thought block first. Grammars are applied from the first generated token instead.
common_chat_params apply_template(moeflash_engine * e, std::vector<common_chat_msg> msgs, bool thinking) {
    common_chat_templates_inputs in;
    in.messages              = std::move(msgs);
    in.add_generation_prompt = true;
    in.use_jinja             = true;
    in.enable_thinking       = thinking;
    return common_chat_templates_apply(e->tmpls.get(), in);
}

// template text is tokenised with special tokens parsed, user input parts without
std::vector<llama_token> tokenize_chat(moeflash_engine * e, const common_chat_prompt & prompt) {
    std::vector<llama_token> out;
    for (size_t i = 0; i < prompt.parts.size(); i++) {
        auto t = common_tokenize(e->vocab, prompt.parts[i].text, i == 0, !prompt.parts[i].is_input);
        out.insert(out.end(), t.begin(), t.end());
    }
    const llama_token bos = llama_vocab_bos(e->vocab);
    if (out.size() >= 2 && out[0] == bos && out[1] == bos) { out.erase(out.begin()); }
    return out;
}

const moe_flash_engine::stats * engine_stats(llama_context * ctx) {
    return ctx && ctx->get_cparams().moe_flash ? &ctx->get_cparams().moe_flash->get_stats() : nullptr;
}

// thread pools as common_init_from_params() attaches them: one per context, freed with the context
void pools_hook(llama_context * ctx, bool created, bool, void * ud) {
    auto * e = (moeflash_engine *) ud;
    if (created) {
        auto tp = std::make_unique<common_threadpools>();
        tp->init(ctx, e->params);
        e->pools[ctx] = std::move(tp);
    } else {
        e->pools.erase(ctx);
    }
}

} // namespace

moeflash_reuse_plan moeflash_plan_reuse(const std::vector<llama_token> & cached, const std::vector<llama_token> & prompt, size_t min_suffix) {
    moeflash_reuse_plan r;
    if (prompt.empty()) { return r; }
    const size_t limit = prompt.size() - 1; // the last prompt token is always read (its logits)
    while (r.n_prefix < cached.size() && r.n_prefix < limit && cached[r.n_prefix] == prompt[r.n_prefix]) { r.n_prefix++; }
    const size_t p = r.n_prefix;
    if (p == 0 || p >= limit || p >= cached.size()) { return r; }
    // cut run [p, p + cut) of cached: the prompt goes on with cached[p + cut ...]. The longest kept suffix wins (ties:
    // the shortest cut); a suffix can be at most cached.size() - p - cut long, so the search stops once that is no
    // longer than the best found.
    size_t best_cut = 0, best_len = 0;
    for (size_t cut = 1; p + cut < cached.size(); cut++) {
        const size_t max_len = std::min(cached.size() - p - cut, limit - p);
        if (max_len <= best_len || max_len < min_suffix) { break; }
        if (cached[p + cut] != prompt[p]) { continue; }
        size_t m = 0;
        while (m < max_len && cached[p + cut + m] == prompt[p + m]) { m++; }
        if (m > best_len) { best_len = m; best_cut = cut; }
    }
    if (best_len >= min_suffix && best_len > 0) {
        r.n_removed = best_cut;
        r.n_suffix  = best_len;
    }
    return r;
}

int moeflash_n_ctx(moeflash_engine * e) {
    llama_context * ctx = moeflash_ctx(e);
    return ctx ? (int) llama_n_ctx(ctx) : 0;
}

llama_context * moeflash_ctx(moeflash_engine * e) {
    return e->S ? e->S->ctx() : e->init ? e->init->context() : nullptr;
}

std::unique_ptr<moeflash_engine> moeflash_load(const moeflash_load_args & a) {
    static bool backend_ready = false;
    if (!backend_ready) {
        llama_backend_init();
        backend_ready = true;
    }
    const bool flash = a.pool_mib != 0; // 0 = dense model, no engine
    if (flash && (a.pool_mib < 256 || a.pool_mib > 4096)) { throw std::runtime_error("pool size must be 256..4096 MiB"); }

    // the same flags the shell runs use, parsed by llama.cpp's own argument parser
    std::vector<std::string> args = {
        "moeflash", "-m", a.path, "-c", std::to_string(a.n_ctx), "-t", std::to_string(a.threads), "-ngl", "0",
    };
    if (a.kv_q8) {
        for (const char * s : {"-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"}) { args.push_back(s); }
    }
    // dense model on a low-memory phone (MOEFLASH_DENSE_NO_REPACK=1, set by the app for the 8 GB profile): no weight
    // repacking, so the weights stay file-backed pages the kernel can drop and re-read, instead of 2.7 GB of
    // anonymous memory (E4B). Costs about 58% prompt speed and 15% decode speed (Phone 3).
    if (!flash) {
        const char * nr = getenv("MOEFLASH_DENSE_NO_REPACK");
        if (nr && atoi(nr) != 0) { args.push_back("-nr"); }
    }
    if (flash) {
        for (const char * s : {"--moe-flash-mib", "", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4"}) {
            args.push_back(*s ? s : std::to_string(a.pool_mib));
        }
        // the fastest shell configuration (docs/notebook/06): two-stage head, hits first, lookahead 4
        // with the Q8_0 predictor router; the engine reads these when it is created. An already set
        // variable is kept (overwrite = 0).
        // Head screen: Q4_0 / 1,024 candidates; on a small pool (8 GB phones, pool <= 1536 MiB) Q2_K / 2,048, 169 MB
        // smaller for about 3.5% decode speed (phone, docs/notebook/06 section 22), cached in MOEFLASH_CACHE_DIR (the
        // app's files directory) so only the first load pays its build. Set per load (a profile change applies at the
        // next load), unless the caller set MOE_FLASH_HEAD_SCREEN_TYPE before the first load (shell tests).
        static const bool head_fixed = getenv("MOE_FLASH_HEAD_SCREEN_TYPE") != nullptr;
        if (head_fixed) {
            setenv("MOE_FLASH_HEAD_SCREEN", "1024", 0);
        } else {
            const bool small = a.pool_mib <= 1536;
            setenv("MOE_FLASH_HEAD_SCREEN", small ? "2048" : "1024", 1);
            setenv("MOE_FLASH_HEAD_SCREEN_TYPE", small ? "q2_K" : "q4_0", 1);
            const char * dir = getenv("MOEFLASH_CACHE_DIR");
            if (small && dir && *dir) {
                const std::string name = a.path.substr(a.path.find_last_of('/') + 1);
                setenv("MOE_FLASH_HEAD_SCREEN_CACHE", (std::string(dir) + "/" + name + ".head-q2_K.screen").c_str(), 1);
            } else {
                unsetenv("MOE_FLASH_HEAD_SCREEN_CACHE");
            }
        }
        setenv("MOE_FLASH_HITS_FIRST", "1", 0);
        setenv("MOE_FLASH_LOOKAHEAD", "4", 0);
        setenv("MOE_FLASH_LOOKAHEAD_Q8", "1", 0);
        if (a.k > 0 && a.k != 8) {
            args.push_back("--override-kv");
            args.push_back("gemma4.expert_used_count=int:" + std::to_string(a.k));
        }
    } else {
        // no device: with an OpenCL build llama.cpp would otherwise offload large prompt batches of a dense
        // model to the GPU even at -ngl 0
        args.push_back("-dev");
        args.push_back("none");
    }
    std::vector<char *> argv;
    for (auto & s : args) { argv.push_back(s.data()); }

    auto e = std::make_unique<moeflash_engine>();
    if (!common_params_parse((int) argv.size(), argv.data(), e->params, LLAMA_EXAMPLE_COMPLETION)) {
        throw std::runtime_error("engine arguments rejected");
    }
    e->params.n_gpu_layers = 0; // the decode model never offloads
    g_moeflash_abort_load.store(false);
    e->params.load_progress_callback = load_progress;

    if (flash) {
        moe_hybrid_params hp;
        hp.model_path          = a.path;
        hp.mparams             = common_model_params_to_llama(e->params);
        hp.cparams             = common_context_params_to_llama(e->params);
        hp.gpu                 = a.gpu == MOE_HYBRID_GPU_AUTO && !a.stage_path.empty() ? MOE_HYBRID_GPU_AUTO : MOE_HYBRID_GPU_OFF;
        hp.stage_path          = hp.gpu == MOE_HYBRID_GPU_OFF ? "" : a.stage_path;
        hp.require_sum         = true;  // the integrity-stamped file only
        hp.preload_gpu         = 0;     // model G only when a long prompt comes (keeps memory free for decode)
        hp.policy.heat_predict = false; // the stop on a zone reading at the limit stays on
        hp.gpu_temp_c          = -1000; // never a fixed value: the session reads the GPU zone from sysfs
        hp.gpu_temp_fn         = nullptr;
        hp.test_fail           = a.test_fail;
        hp.test_guard_mem_kb   = a.test_guard_mem_kb;
        if (a.test_min_tokens > 0) { // test driver only
            hp.policy.min_tokens = a.test_min_tokens;
            hp.policy.min_rows   = std::min(hp.policy.min_rows, a.test_min_tokens);
        }
        if (moe_hybrid_zone_known(a.test_zone_c)) { // test driver only
            e->test_zone_c        = a.test_zone_c;
            hp.gpu_temp_fn        = [](void * ud) { return ((moeflash_engine *) ud)->test_zone_c; };
            hp.gpu_temp_user_data = e.get();
        }
        hp.cancel_flag         = &e->cancel; // a cancelled job (or the memory guard) stops a GPU prompt read: ingest() -7
        hp.ctx_hook            = pools_hook;
        hp.ctx_hook_user_data  = e.get();
        std::string err;
        e->S = moe_hybrid_session::create(hp, &err);
        if (!e->S) {
            throw std::runtime_error((g_moeflash_abort_load.load() ? "model load aborted: " : "failed to load model: ") + a.path + (err.empty() ? "" : " (" + err + ")"));
        }
        e->model = e->S->model();
        llama_context * ctx = e->S->ctx(); // the decode context with its pool, made now as before (not at the first prompt)
        if (!ctx) { throw std::runtime_error("decode context could not be created"); }
        if (!ctx->get_cparams().moe_flash) { throw std::runtime_error("model loaded without the moe-flash engine; refusing to run"); }
    } else {
        e->init  = common_init_from_params(e->params);
        e->model = e->init ? e->init->model() : nullptr;
        llama_context * ctx = e->init ? e->init->context() : nullptr;
        if (!e->model || !ctx) {
            throw std::runtime_error((g_moeflash_abort_load.load() ? "model load aborted: " : "failed to load model: ") + a.path);
        }
        if (ctx->get_cparams().moe_flash) { throw std::runtime_error("dense load came up with the moe-flash engine"); }
    }
    e->vocab = llama_model_get_vocab(e->model);
    e->tmpls = common_chat_templates_init(e->model, "");
    e->tok_channel_open  = single_token(e->vocab, "<|channel>");
    e->tok_channel_close = single_token(e->vocab, "<channel|>");
    llama_memory_clear(llama_get_memory(moeflash_ctx(e.get())), true);
    return e;
}

std::string moeflash_apply_template(moeflash_engine * e, const std::vector<std::pair<std::string, std::string>> & msgs) {
    return apply_template(e, to_msgs(msgs), false).prompt.str();
}

std::string moeflash_gpu_status(moeflash_engine * e) {
    if (!e->S) { return "not available: dense model"; }
    std::string why;
    return e->S->gpu_available(&why) ? "available" : "not available: " + why;
}

void moeflash_engine_stats(moeflash_engine * e, double out[7]) {
    llama_context * ctx = moeflash_ctx(e);
    const auto * st = engine_stats(ctx);
    for (int i = 0; i < 7; i++) { out[i] = 0; }
    if (st) {
        out[0] = (double) st->hits;          out[1] = (double) st->misses;
        out[2] = (double) st->decode_hits;   out[3] = (double) st->decode_misses;
        out[4] = (double) st->bytes_read;    out[5] = (double) ctx->get_cparams().moe_flash->n_slots();
        out[6] = (double) st->staged_ubatches;
    }
}

// Output text: Gemma 4 wraps reasoning in <|channel>thought\n ... <channel|>. Text between those two
// tokens never goes to sink.on_token; it goes to sink.on_thought when `thinking` is set and is dropped
// otherwise. Special tokens are never rendered. Stop strings apply to the answer text only. A grammar
// (or JSON schema) constrains the output from the first token, so no thought block can appear with one.
void moeflash_generate(moeflash_engine * e, const moeflash_gen_args & a, const moeflash_sink & sink, double * out) {
    common_sampler * smpl = nullptr;
    try {
        std::string grammar = a.grammar;
        if (grammar.empty() && !a.schema.empty()) {
            try {
                grammar = json_schema_to_grammar(common_json::parse(a.schema));
            } catch (const std::exception & ex) {
                throw std::runtime_error(std::string("bad JSON schema: ") + ex.what());
            }
        }
        std::vector<llama_token> prompt;
        if (a.raw) {
            prompt = common_tokenize(e->vocab, a.raw_prompt, true, true);
        } else {
            auto chat = apply_template(e, to_msgs(a.messages), a.thinking && grammar.empty());
            prompt    = tokenize_chat(e, chat.prompt);
        }
        llama_context * ctx = moeflash_ctx(e);
        if (!ctx) { throw std::runtime_error("no decode context (memory?)"); }
        const int n_ctx = (int) llama_n_ctx(ctx);
        const int max_tokens = std::max(1, a.max_tokens);
        if (prompt.empty()) { throw std::runtime_error("empty prompt"); }
        if ((int) prompt.size() + max_tokens > n_ctx) {
            throw std::runtime_error("prompt (" + std::to_string(prompt.size()) + " tokens) + max tokens exceeds the context of " + std::to_string(n_ctx));
        }

        std::vector<std::string> stops;
        for (const auto & s : a.stops) { if (!s.empty()) { stops.push_back(s); } }

        common_params_sampling sp = e->params.sampling;
        sp.temp = a.temperature;
        if (a.seed >= 0) { sp.seed = (uint32_t) a.seed; }
        if (!grammar.empty()) { sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, grammar); }
        smpl = common_sampler_init(e->model, sp);
        if (!smpl) { throw std::runtime_error("sampler init failed (bad grammar?)"); }

        // context memory (cache_prompt): keep the common prefix with the previous job, and the old tokens after a
        // run the new prompt cut out (moeflash_plan_reuse); the rest is removed, and only the new tokens are read.
        // Positions are not shifted (Gemma 4's sliding-window cache cannot shift): the kept suffix keeps its old
        // positions, and new tokens go on from the highest one. The sliding-window layers may NOT hold every cell their
        // window needs: their cache (about n_swa + ubatch cells) has already overwritten old positions, so removing a
        // tail (a retried or edited reply) moves the window back onto cells that are gone. That is checked below, as
        // llama-server does, and the prompt is read again in full when a kept position in the window has no cell.
        llama_memory_t mem = llama_get_memory(ctx);
        if (e->cached_pos.size() != e->cached.size()) { e->cached.clear(); e->cached_pos.clear(); }
        moeflash_reuse_plan plan;
        if (a.cache_prompt) {
            // MOEFLASH_TRIM=0: prefix reuse only, as before in-place trimming (A/B runs)
            static const bool trim_on = !getenv("MOEFLASH_TRIM") || atoi(getenv("MOEFLASH_TRIM")) != 0;
            plan = moeflash_plan_reuse(e->cached, prompt, trim_on ? (size_t) MOEFLASH_MIN_TRIM_SUFFIX : SIZE_MAX);
            // the positions only grow; stay inside the model's training context (else read again without the gap)
            if (plan.n_removed > 0) {
                const llama_pos last = e->cached_pos[plan.n_prefix + plan.n_removed + plan.n_suffix - 1];
                if ((int64_t) last + 1 + (int64_t) (prompt.size() - plan.kept()) + max_tokens > (int64_t) llama_model_n_ctx_train(e->model)) {
                    plan.n_removed = plan.n_suffix = 0;
                }
            }
        }
        bool mem_ok = plan.n_prefix > 0;
        if (mem_ok) {
            const size_t tail = plan.n_prefix + plan.n_removed + plan.n_suffix; // first old token after the kept ones
            if (tail < e->cached.size()) {
                mem_ok = llama_memory_seq_rm(mem, 0, e->cached_pos[tail], -1);
            }
            if (mem_ok && plan.n_removed > 0) {
                mem_ok = llama_memory_seq_rm(mem, 0, e->cached_pos[plan.n_prefix], e->cached_pos[plan.n_prefix + plan.n_removed]);
            }
            const int32_t n_swa = llama_model_n_swa(e->model);
            if (mem_ok && n_swa > 0) {
                // first kept position inside the newest kept token's window; the sliding-window cache must reach it
                // (it drops the oldest positions first, so every kept position above it is then there too)
                // the cache keeps cells down to newest + 2 - n_swa; 4 more tokens of slack, as in #23, so that a normal
                // follow-up is not read again from the start
                llama_pos lo = e->cached_pos[tail - 1] + 2 - n_swa;
                if (lo > 0) { lo += 4; }
                size_t i = std::lower_bound(e->cached_pos.begin(), e->cached_pos.begin() + tail, lo) - e->cached_pos.begin();
                if (i >= plan.n_prefix && i < plan.n_prefix + plan.n_removed) { i = plan.n_prefix + plan.n_removed; }
                const llama_pos pos_min = llama_memory_seq_pos_min(mem, 0);
                if (pos_min < 0 || pos_min > e->cached_pos[i]) {
                    fprintf(stderr, "moeflash-core: context memory: sliding window needs position %d, oldest cell %d: reading the prompt again\n",
                            (int) e->cached_pos[i], (int) pos_min);
                    mem_ok = false;
                }
            }
        }
        if (!mem_ok) {
            llama_memory_clear(mem, true);
            plan = moeflash_reuse_plan{};
            e->cached.clear();
            e->cached_pos.clear();
        } else if (plan.n_removed > 0) {
            e->cached.erase(e->cached.begin() + plan.n_prefix, e->cached.begin() + plan.n_prefix + plan.n_removed);
            e->cached_pos.erase(e->cached_pos.begin() + plan.n_prefix, e->cached_pos.begin() + plan.n_prefix + plan.n_removed);
        }
        const size_t n_keep = plan.kept();
        e->cached.resize(n_keep);
        e->cached_pos.resize(n_keep);
        if (plan.n_removed > 0) {
            fprintf(stderr, "moeflash-core: context memory: kept %zu + %zu tokens, cut %zu in place (positions %d..%d), reading %zu\n",
                    plan.n_prefix, plan.n_suffix, plan.n_removed, (int) e->cached_pos[plan.n_prefix - 1] + 1,
                    (int) e->cached_pos[plan.n_prefix] - 1, prompt.size() - n_keep);
        }
        // next position of sequence 0 (the gap makes it differ from the token count); appends the positions of tokens read
        auto next_pos = [&]() -> llama_pos { return e->cached_pos.empty() ? 0 : e->cached_pos.back() + 1; };
        auto append = [&](const llama_token * t, size_t n, llama_pos p0) {
            for (size_t i = 0; i < n; i++) { e->cached.push_back(t[i]); e->cached_pos.push_back(p0 + (llama_pos) i); }
        };

        for (int i = 0; i < MOEFLASH_GEN_N; i++) { out[i] = 0; }
        out[15] = out[16] = -1000;
        out[18] = (double) n_keep;
        out[19] = (double) plan.n_removed;
        e->last_why = "";

        // prompt
        double prompt_ms = 0;
        int    n_p_eval  = 0;
        bool   prompt_cancelled = false; // ingest() -7 by the cancel flag: no logits, no decode step
        if (e->S) {
            // one call for the whole new part, so that the session can route a long prompt to the GPU. The session
            // reads e->cancel (params.cancel_flag) inside it: a cancel or its memory guard ends the read with -7.
            if (!e->cancel.load()) {
                const auto t0 = std::chrono::steady_clock::now();
                const int  n  = (int) (prompt.size() - n_keep);
                const llama_pos p0 = next_pos();
                if (e->S->n_past() != (int) p0) { // the bookkeeping must match the memory (never seen; cheap to check)
                    throw std::runtime_error("context memory out of step (n_past " + std::to_string(e->S->n_past()) + ", expected " + std::to_string(p0) + ")");
                }
                const int  rc = e->S->ingest(prompt.data() + n_keep, n, true);
                prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const moe_hybrid_stats & st = e->S->stats();
                e->last_why = st.why ? st.why : "";
                out[10] = st.gpu ? 1 : 0;         out[11] = st.n_gpu;      out[12] = st.ubatch;
                out[13] = st.heat_stop ? 1 : 0;   out[14] = st.fell_back ? 1 : 0;
                out[15] = st.heat_max_c;          out[16] = st.gpu_temp_c; out[17] = st.threshold == INT_MAX ? -1 : st.threshold;
                if (st.gpu && st.gpu_read_ms > 0) { // evidence that the heat stop gets its readings in this process
                    fprintf(stderr, "moeflash-core: GPU part: %d zone readings in %.0f ms (one per %.0f ms), zone max %.1f C\n",
                            st.heat_samples, st.gpu_read_ms, st.gpu_read_ms / std::max(1, st.heat_samples), st.heat_max_c);
                }
                if (rc == -4) {
                    e->cached.clear(); e->cached_pos.clear();
                    throw std::runtime_error("GPU prompt path failed and the conversation could not be restored (code -4); "
                                             "the GPU stays off until the model is loaded again; send the request again");
                }
                if (rc == -5) {
                    e->cached.clear(); e->cached_pos.clear();
                    throw std::runtime_error("no decode context could be made (code -5, memory); nothing was read; try again later");
                }
                if (rc == -7) {
                    // the rows read before the stop stay in the decode context (no logits): keep them as the cached prefix
                    const size_t got = (size_t) std::clamp(e->S->n_past() - (int) p0, 0, n);
                    append(prompt.data() + n_keep, got, p0);
                    n_p_eval = (int) got;
                    if (std::string(st.stopped) != "cancel") {
                        throw std::runtime_error("prompt read stopped: low memory (MemAvailable below the guard, code -7); "
                                                 "close other apps or try again later");
                    }
                    prompt_cancelled = true;
                } else if (rc != 0) {
                    throw std::runtime_error("prompt eval failed (code " + std::to_string(rc) + ")");
                } else {
                    n_p_eval = n;
                    append(prompt.data() + n_keep, (size_t) n, p0);
                }
            }
            ctx = e->S->ctx(); // a new decode context when the prompt went to the GPU
            if (!ctx) { throw std::runtime_error("no decode context after the prompt"); }
            llama_perf_context_reset(ctx); // decode timings only
        } else {
            llama_perf_context_reset(ctx);
            const int n_batch = (int) llama_n_batch(ctx);
            for (size_t i = n_keep; i < prompt.size() && !e->cancel.load(); i += n_batch) {
                std::vector<llama_token> chunk(prompt.begin() + i, prompt.begin() + std::min(prompt.size(), i + n_batch));
                common_batch batch = common_batch_get_one(ctx, chunk);
                const llama_pos p0 = next_pos();
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { throw std::runtime_error("prompt eval failed"); }
                append(chunk.data(), chunk.size(), p0);
            }
        }

        // pool statistics of the decode steps (read after the prompt: a GPU prompt makes a new decode context)
        const auto * st0 = engine_stats(ctx);
        const uint64_t hits0 = st0 ? st0->decode_hits : 0, miss0 = st0 ? st0->decode_misses : 0;

        std::string pending; // answer bytes not yet delivered
        std::string thought; // thought bytes not yet delivered
        int n_gen = 0, n_thought = 0, stop_reason = 1;
        bool in_thought = false, thought_header = false, answer_started = false, aborted = false;
        auto send = [&](const std::function<bool(const std::string &)> & f, std::string & buf, size_t n) {
            if (n == 0 || aborted) { return; }
            if (f && !f(buf.substr(0, n))) { aborted = true; }
            buf.erase(0, n);
        };
        auto emit = [&](size_t n) { send(sink.on_token, pending, n); };
        // thought text: the channel name line ("thought\n") is dropped, the rest is sent when asked for
        auto emit_thought = [&](bool flush) {
            if (thought_header) {
                static const std::string hdr = "thought";
                const size_t n = std::min(hdr.size(), thought.size());
                if (thought.compare(0, n, hdr, 0, n) != 0) {
                    thought_header = false; // some other channel name: keep the text
                } else if (thought.size() > hdr.size() || flush) {
                    thought.erase(0, n);
                    thought_header = false;
                } else {
                    return;
                }
                thought.erase(0, thought.find_first_not_of("\r\n"));
            }
            if (!a.thinking) { thought.clear(); return; }
            send(sink.on_thought, thought, flush ? thought.size() : utf8_complete(thought, thought.size()));
        };
        auto step = [&](llama_token id) {
            common_batch batch = common_batch_get_one(ctx, &id, 1);
            const llama_pos p0 = next_pos();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { throw std::runtime_error("decode failed"); }
            append(&id, 1, p0);
        };

        if (prompt_cancelled) { stop_reason = 3; }
        while (!aborted && !prompt_cancelled) {
            if (e->cancel.load()) { stop_reason = 3; break; }
            const llama_token id = common_sampler_sample(smpl, ctx, -1);
            common_sampler_accept(smpl, id, true);
            if (sink.on_id) { sink.on_id(id); }
            if (llama_vocab_is_eog(e->vocab, id)) { stop_reason = 0; break; }
            n_gen++;
            bool marker = false;
            if (id == e->tok_channel_open) {
                in_thought = thought_header = marker = true;
            } else if (id == e->tok_channel_close) {
                if (in_thought) { emit_thought(true); }
                in_thought = false;
                marker = true;
            } else if (in_thought) {
                n_thought++;
                thought += common_token_to_piece(e->vocab, id, false);
                emit_thought(false);
            } else {
                std::string piece = common_token_to_piece(e->vocab, id, false);
                // the answer starts at its first visible character (the model may put a newline after a thought block)
                if (!answer_started && !a.raw) { piece.erase(0, piece.find_first_not_of(" \t\r\n")); }
                answer_started = answer_started || !piece.empty();
                pending += piece;
            }
            if (marker || in_thought) {
                if (n_gen >= max_tokens) { stop_reason = 1; break; }
                step(id);
                continue;
            }

            size_t hold = 0;
            bool   hit  = false;
            for (const auto & s : stops) {
                size_t pos = pending.find(s);
                if (pos != std::string::npos) { pending.resize(pos); hit = true; break; }
                for (size_t l = std::min(s.size() - 1, pending.size()); l > hold; l--) {
                    if (pending.compare(pending.size() - l, l, s, 0, l) == 0) { hold = l; break; }
                }
            }
            if (hit) { stop_reason = 2; break; }
            emit(utf8_complete(pending, pending.size() - hold));
            if (aborted) { break; }

            if (n_gen >= max_tokens) { stop_reason = 1; break; }
            step(id);
        }
        if (!aborted && in_thought) { emit_thought(true); }
        if (!aborted) { emit(pending.size()); }
        common_sampler_free(smpl);
        smpl = nullptr;
        if (aborted) { throw std::runtime_error("output callback failed"); }

        const auto   perf = llama_perf_context(ctx);
        const auto * st1  = engine_stats(ctx);
        out[0] = (double) prompt.size();
        out[1] = e->S ? (double) n_p_eval : (double) perf.n_p_eval;
        out[2] = e->S ? prompt_ms : perf.t_p_eval_ms;
        out[3] = (double) perf.n_eval;
        out[4] = perf.t_eval_ms;
        out[5] = (double) n_gen;
        out[6] = (double) stop_reason;
        out[7] = (double) ((st1 ? st1->decode_hits : 0) - hits0);
        out[8] = (double) ((st1 ? st1->decode_misses : 0) - miss0);
        out[9] = (double) n_thought;
    } catch (...) {
        if (smpl) { common_sampler_free(smpl); }
        // the context memory may be half written: forget it (never makes a new context here)
        e->cached.clear();
        e->cached_pos.clear();
        if (e->S) {
            e->S->clear();
        } else if (llama_context * c = moeflash_ctx(e)) {
            llama_memory_clear(llama_get_memory(c), true);
        }
        throw;
    }
}
