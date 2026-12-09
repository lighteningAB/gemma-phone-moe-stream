// Thin JNI layer over the patched llama.cpp + moe-flash engine.
// One engine handle = one model + one context. All calls on a handle except nativeSetCancel must
// come from the same (worker) thread. CPU only: n_gpu_layers is forced to 0.
// A model is loaded either with the moe-flash engine (pool_mib > 0, MoE models) or as a plain
// dense model (pool_mib == 0, no engine flags).

#include <jni.h>
#include <android/log.h>

#include "llama.h"
#include "gguf.h"
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "json.h"
#include "json-schema-to-grammar.h"
#include "sampling.h"

#include "llama-context.h" // private llama.cpp header: llama_context::get_cparams().moe_flash
#include "moe-flash.h"     // engine statistics

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define TAG "moeflash-jni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

struct engine {
    common_params             params;
    common_init_result_ptr    init;
    llama_model *             model = nullptr;
    llama_context *           ctx   = nullptr;
    const llama_vocab *       vocab = nullptr;
    common_chat_templates_ptr tmpls;
    std::atomic<bool>         cancel{false};
    std::vector<llama_token>  cached; // tokens currently in the context memory
    llama_token               tok_channel_open  = LLAMA_TOKEN_NULL; // "<|channel>"
    llama_token               tok_channel_close = LLAMA_TOKEN_NULL; // "<channel|>"
};

// set from the memory guard thread while a load is in progress; the load stops at the next progress step
std::atomic<bool> g_abort_load{false};

bool load_progress(float, void *) { return !g_abort_load.load(); }

llama_token single_token(const llama_vocab * vocab, const char * text) {
    auto t = common_tokenize(vocab, text, false, true);
    return t.size() == 1 ? t[0] : LLAMA_TOKEN_NULL;
}

void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_write(ANDROID_LOG_ERROR, "llama", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_write(ANDROID_LOG_WARN, "llama", text);
    }
}

void throw_java(JNIEnv * env, const std::string & msg) {
    LOGE("%s", msg.c_str());
    if (!env->ExceptionCheck()) {
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), msg.c_str());
    }
}

std::string from_bytes(JNIEnv * env, jbyteArray a) {
    if (!a) { return ""; }
    jsize n = env->GetArrayLength(a);
    std::string s((size_t) n, '\0');
    if (n) { env->GetByteArrayRegion(a, 0, n, (jbyte *) s.data()); }
    return s;
}

jbyteArray to_bytes(JNIEnv * env, const std::string & s) {
    jbyteArray a = env->NewByteArray((jsize) s.size());
    if (a && !s.empty()) { env->SetByteArrayRegion(a, 0, (jsize) s.size(), (const jbyte *) s.data()); }
    return a;
}

std::string from_jstring(JNIEnv * env, jstring s) {
    if (!s) { return ""; }
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string r(c ? c : "");
    if (c) { env->ReleaseStringUTFChars(s, c); }
    return r;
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

std::vector<common_chat_msg> read_messages(JNIEnv * env, jobjectArray roles, jobjectArray contents) {
    std::vector<common_chat_msg> msgs;
    jsize n = roles ? env->GetArrayLength(roles) : 0;
    for (jsize i = 0; i < n; i++) {
        common_chat_msg m;
        auto r = (jstring) env->GetObjectArrayElement(roles, i);
        auto c = (jbyteArray) env->GetObjectArrayElement(contents, i);
        m.role    = from_jstring(env, r);
        m.content = from_bytes(env, c);
        env->DeleteLocalRef(r);
        env->DeleteLocalRef(c);
        msgs.push_back(std::move(m));
    }
    return msgs;
}

// The schema is not given to the template: Gemma 4's handler would wrap the answer in a ```json
// fence and allow a thought block first. Grammars are applied from the first generated token instead.
common_chat_params apply_template(engine * e, std::vector<common_chat_msg> msgs, bool thinking) {
    common_chat_templates_inputs in;
    in.messages              = std::move(msgs);
    in.add_generation_prompt = true;
    in.use_jinja             = true;
    in.enable_thinking       = thinking;
    return common_chat_templates_apply(e->tmpls.get(), in);
}

// template text is tokenised with special tokens parsed, user input parts without
std::vector<llama_token> tokenize_chat(engine * e, const common_chat_prompt & prompt) {
    std::vector<llama_token> out;
    for (size_t i = 0; i < prompt.parts.size(); i++) {
        auto t = common_tokenize(e->vocab, prompt.parts[i].text, i == 0, !prompt.parts[i].is_input);
        out.insert(out.end(), t.begin(), t.end());
    }
    const llama_token bos = llama_vocab_bos(e->vocab);
    if (out.size() >= 2 && out[0] == bos && out[1] == bos) { out.erase(out.begin()); }
    return out;
}

const moe_flash_engine::stats * engine_stats(engine * e) {
    return e->ctx && e->ctx->get_cparams().moe_flash ? &e->ctx->get_cparams().moe_flash->get_stats() : nullptr;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeLoad(JNIEnv * env, jobject, jstring jpath, jint pool_mib, jint k,
                                                 jint threads, jint n_ctx) {
    try {
        static bool backend_ready = false;
        if (!backend_ready) {
            llama_log_set(log_cb, nullptr);
            llama_backend_init();
            backend_ready = true;
        }
        const std::string path = from_jstring(env, jpath);
        const bool flash = pool_mib != 0; // 0 = dense model, no engine
        if (flash && (pool_mib < 256 || pool_mib > 4096)) { throw std::runtime_error("pool size must be 256..4096 MiB"); }

        // the same flags the shell runs use, parsed by llama.cpp's own argument parser
        std::vector<std::string> args = {
            "moeflash", "-m", path, "-c", std::to_string(n_ctx), "-t", std::to_string(threads), "-ngl", "0",
        };
        if (flash) {
            for (const char * a : {"--moe-flash-mib", "", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4"}) {
                args.push_back(*a ? a : std::to_string(pool_mib));
            }
        }
        if (flash) {
            // the fastest shell configuration (docs/notebook/06): two-stage head, hits first, lookahead 4
            // with the Q8_0 predictor router; the engine reads these when it is created. An already set
            // variable is kept (overwrite = 0).
            setenv("MOE_FLASH_HEAD_SCREEN", "1024", 0);
            setenv("MOE_FLASH_HITS_FIRST", "1", 0);
            setenv("MOE_FLASH_LOOKAHEAD", "4", 0);
            setenv("MOE_FLASH_LOOKAHEAD_Q8", "1", 0);
        }
        if (flash && k > 0 && k != 8) {
            args.push_back("--override-kv");
            args.push_back("gemma4.expert_used_count=int:" + std::to_string(k));
        }
        std::vector<char *> argv;
        for (auto & a : args) { argv.push_back(a.data()); }

        auto e = std::make_unique<engine>();
        if (!common_params_parse((int) argv.size(), argv.data(), e->params, LLAMA_EXAMPLE_COMPLETION)) {
            throw std::runtime_error("engine arguments rejected");
        }
        e->params.n_gpu_layers = 0; // never offload
        g_abort_load.store(false);
        e->params.load_progress_callback = load_progress;
        llama_log_set(log_cb, nullptr); // the parser may reset logging

        e->init  = common_init_from_params(e->params);
        e->model = e->init ? e->init->model() : nullptr;
        e->ctx   = e->init ? e->init->context() : nullptr;
        if (!e->model || !e->ctx) {
            throw std::runtime_error((g_abort_load.load() ? "model load aborted: " : "failed to load model: ") + path);
        }
        if (flash && !e->ctx->get_cparams().moe_flash) { throw std::runtime_error("model loaded without the moe-flash engine; refusing to run"); }
        if (!flash && e->ctx->get_cparams().moe_flash) { throw std::runtime_error("dense load came up with the moe-flash engine"); }
        e->vocab = llama_model_get_vocab(e->model);
        e->tmpls = common_chat_templates_init(e->model, "");
        e->tok_channel_open  = single_token(e->vocab, "<|channel>");
        e->tok_channel_close = single_token(e->vocab, "<channel|>");
        llama_memory_clear(llama_get_memory(e->ctx), true);
        LOGI("loaded %s pool=%d MiB k=%d threads=%d n_ctx=%d slots/layer=%u channel tokens=%d/%d", path.c_str(), pool_mib, k, threads,
             (int) llama_n_ctx(e->ctx), flash ? e->ctx->get_cparams().moe_flash->n_slots() : 0u,
             (int) e->tok_channel_open, (int) e->tok_channel_close);
        return (jlong) e.release();
    } catch (const std::exception & ex) {
        throw_java(env, std::string("load: ") + ex.what());
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeUnload(JNIEnv *, jobject, jlong h) {
    delete (engine *) h;
}

// Stops a load in progress (any thread). Cleared at the start of every load.
JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeAbortLoad(JNIEnv *, jobject) {
    g_abort_load.store(true);
}

// GGUF metadata without loading the model: {expert_count (0 = dense), architecture known (0/1)}; null if unreadable
JNIEXPORT jintArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeModelInfo(JNIEnv * env, jobject, jstring jpath) {
    const std::string path = from_jstring(env, jpath);
    gguf_init_params ip = {true, nullptr};
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) { return nullptr; }
    jint out[2] = {0, 0};
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
        out[1] = 1;
        const std::string key = std::string(gguf_get_val_str(g, ka)) + ".expert_count";
        const int64_t ke = gguf_find_key(g, key.c_str());
        if (ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_UINT32) { out[0] = (jint) gguf_get_val_u32(g, ke); }
    }
    gguf_free(g);
    jintArray a = env->NewIntArray(2);
    env->SetIntArrayRegion(a, 0, 2, out);
    return a;
}

JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeSetCancel(JNIEnv *, jobject, jlong h, jboolean on) {
    if (h) { ((engine *) h)->cancel.store(on); }
}

JNIEXPORT jstring JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeModelDesc(JNIEnv * env, jobject, jlong h) {
    char buf[256] = {0};
    auto e = (engine *) h;
    if (llama_model_meta_val_str(e->model, "general.name", buf, sizeof(buf)) <= 0) {
        llama_model_desc(e->model, buf, sizeof(buf));
    }
    return env->NewStringUTF(buf);
}

JNIEXPORT jintArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeTokenize(JNIEnv * env, jobject, jlong h, jbyteArray text,
                                                     jboolean add_special, jboolean parse_special) {
    try {
        auto e    = (engine *) h;
        auto toks = common_tokenize(e->vocab, from_bytes(env, text), add_special, parse_special);
        jintArray a = env->NewIntArray((jsize) toks.size());
        env->SetIntArrayRegion(a, 0, (jsize) toks.size(), (const jint *) toks.data());
        return a;
    } catch (const std::exception & ex) {
        throw_java(env, std::string("tokenize: ") + ex.what());
        return nullptr;
    }
}

JNIEXPORT jbyteArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeApplyTemplate(JNIEnv * env, jobject, jlong h, jobjectArray roles,
                                                          jobjectArray contents) {
    try {
        auto e = (engine *) h;
        return to_bytes(env, apply_template(e, read_messages(env, roles, contents), false).prompt.str());
    } catch (const std::exception & ex) {
        throw_java(env, std::string("chat template: ") + ex.what());
        return nullptr;
    }
}

// Returns {n_prompt_tokens, n_prompt_evaluated, prompt_ms, n_decode_evals, decode_ms, n_generated,
//          stop_reason (0 end of turn, 1 max tokens, 2 stop string, 3 cancelled), decode_hits, decode_misses,
//          n_thought_tokens}
// Output text: Gemma 4 wraps reasoning in <|channel>thought\n ... <channel|>. Text between those two
// tokens never goes to sink.onToken; it goes to sink.onThought when `thinking` is set and is dropped
// otherwise. Special tokens are never rendered. Stop strings apply to the answer text only. A grammar
// (or JSON schema) constrains the output from the first token, so no thought block can appear with one.
JNIEXPORT jdoubleArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeGenerate(JNIEnv * env, jobject, jlong h, jbyteArray raw_prompt,
                                                     jobjectArray roles, jobjectArray contents, jint max_tokens,
                                                     jfloat temperature, jint seed, jobjectArray jstops,
                                                     jbyteArray jgrammar, jbyteArray jschema, jboolean cache_prompt,
                                                     jboolean thinking, jobject sink) {
    auto e = (engine *) h;
    common_sampler * smpl = nullptr;
    try {
        const std::string schema = from_bytes(env, jschema);
        std::string grammar      = from_bytes(env, jgrammar);

        if (grammar.empty() && !schema.empty()) {
            try {
                grammar = json_schema_to_grammar(common_json::parse(schema));
            } catch (const std::exception & ex) {
                throw std::runtime_error(std::string("bad JSON schema: ") + ex.what());
            }
        }
        std::vector<llama_token> prompt;
        if (raw_prompt) {
            prompt = common_tokenize(e->vocab, from_bytes(env, raw_prompt), true, true);
        } else {
            auto chat = apply_template(e, read_messages(env, roles, contents), thinking && grammar.empty());
            prompt    = tokenize_chat(e, chat.prompt);
        }
        const int n_ctx = (int) llama_n_ctx(e->ctx);
        if (prompt.empty()) { throw std::runtime_error("empty prompt"); }
        if (max_tokens < 1) { max_tokens = 1; }
        if ((int) prompt.size() + max_tokens > n_ctx) {
            throw std::runtime_error("prompt (" + std::to_string(prompt.size()) + " tokens) + max tokens exceeds the context of " + std::to_string(n_ctx));
        }

        std::vector<std::string> stops;
        for (jsize i = 0, n = jstops ? env->GetArrayLength(jstops) : 0; i < n; i++) {
            auto s = (jbyteArray) env->GetObjectArrayElement(jstops, i);
            auto v = from_bytes(env, s);
            env->DeleteLocalRef(s);
            if (!v.empty()) { stops.push_back(std::move(v)); }
        }

        common_params_sampling sp = e->params.sampling;
        sp.temp = temperature;
        if (seed >= 0) { sp.seed = (uint32_t) seed; }
        if (!grammar.empty()) { sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, grammar); }
        smpl = common_sampler_init(e->model, sp);
        if (!smpl) { throw std::runtime_error("sampler init failed (bad grammar?)"); }

        // context memory: keep the common prefix with the previous job if asked, else start clean
        llama_memory_t mem = llama_get_memory(e->ctx);
        size_t n_keep = 0;
        if (cache_prompt) {
            while (n_keep < e->cached.size() && n_keep + 1 < prompt.size() && e->cached[n_keep] == prompt[n_keep]) { n_keep++; }
        }
        if (n_keep == 0 || !llama_memory_seq_rm(mem, 0, (llama_pos) n_keep, -1)) {
            llama_memory_clear(mem, true);
            n_keep = 0;
        }
        e->cached.assign(prompt.begin(), prompt.begin() + n_keep);

        const auto * st0 = engine_stats(e);
        const uint64_t hits0 = st0 ? st0->decode_hits : 0, miss0 = st0 ? st0->decode_misses : 0;
        llama_perf_context_reset(e->ctx);

        jclass    sink_cls = env->GetObjectClass(sink);
        jmethodID on_token   = env->GetMethodID(sink_cls, "onToken", "([B)V");
        jmethodID on_thought = env->GetMethodID(sink_cls, "onThought", "([B)V");

        // prompt, in chunks of the logical batch size
        const int n_batch = (int) llama_n_batch(e->ctx);
        int stop_reason = 1;
        for (size_t i = n_keep; i < prompt.size() && !e->cancel.load(); i += n_batch) {
            std::vector<llama_token> chunk(prompt.begin() + i, prompt.begin() + std::min(prompt.size(), i + n_batch));
            common_batch batch = common_batch_get_one(e->ctx, chunk);
            if (llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { throw std::runtime_error("prompt eval failed"); }
            e->cached.insert(e->cached.end(), chunk.begin(), chunk.end());
        }

        std::string pending; // answer bytes not yet delivered
        std::string thought; // thought bytes not yet delivered
        int n_gen = 0, n_thought = 0;
        bool in_thought = false, thought_header = false, answer_started = false;
        auto send = [&](jmethodID m, std::string & buf, size_t n) {
            if (n == 0) { return; }
            jbyteArray a = to_bytes(env, buf.substr(0, n));
            env->CallVoidMethod(sink, m, a);
            env->DeleteLocalRef(a);
            buf.erase(0, n);
        };
        auto emit = [&](size_t n) { send(on_token, pending, n); };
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
            if (!thinking) { thought.clear(); return; }
            send(on_thought, thought, flush ? thought.size() : utf8_complete(thought, thought.size()));
        };

        while (!env->ExceptionCheck()) {
            if (e->cancel.load()) { stop_reason = 3; break; }
            const llama_token id = common_sampler_sample(smpl, e->ctx, -1);
            common_sampler_accept(smpl, id, true);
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
                if (!answer_started && !raw_prompt) { piece.erase(0, piece.find_first_not_of(" \t\r\n")); }
                answer_started = answer_started || !piece.empty();
                pending += piece;
            }
            if (marker) { LOGI("channel %s token at generated token %d", id == e->tok_channel_open ? "open" : "close", n_gen); }
            if (marker || in_thought) {
                if (n_gen >= max_tokens) { stop_reason = 1; break; }
                common_batch batch = common_batch_get_one(e->ctx, &id, 1);
                if (llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { throw std::runtime_error("decode failed"); }
                e->cached.push_back(id);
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

            if (n_gen >= max_tokens) { stop_reason = 1; break; }
            common_batch batch = common_batch_get_one(e->ctx, &id, 1);
            if (llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { throw std::runtime_error("decode failed"); }
            e->cached.push_back(id);
        }
        if (!env->ExceptionCheck() && in_thought) { emit_thought(true); }
        if (!env->ExceptionCheck()) { emit(pending.size()); }
        common_sampler_free(smpl);
        smpl = nullptr;
        if (env->ExceptionCheck()) { return nullptr; }

        const auto   perf = llama_perf_context(e->ctx);
        const auto * st1  = engine_stats(e);
        const double out[10] = {
            (double) prompt.size(), (double) perf.n_p_eval, perf.t_p_eval_ms, (double) perf.n_eval, perf.t_eval_ms,
            (double) n_gen, (double) stop_reason,
            (double) ((st1 ? st1->decode_hits : 0) - hits0), (double) ((st1 ? st1->decode_misses : 0) - miss0),
            (double) n_thought,
        };
        jdoubleArray a = env->NewDoubleArray(10);
        env->SetDoubleArrayRegion(a, 0, 10, out);
        return a;
    } catch (const std::exception & ex) {
        if (smpl) { common_sampler_free(smpl); }
        // the context memory may be half written: forget it
        e->cached.clear();
        llama_memory_clear(llama_get_memory(e->ctx), true);
        throw_java(env, std::string("generate: ") + ex.what());
        return nullptr;
    }
}

// Cumulative engine statistics since load:
// {hits, misses, decode_hits, decode_misses, bytes_read, slots_per_layer, staged_ubatches}
JNIEXPORT jdoubleArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeEngineStats(JNIEnv * env, jobject, jlong h) {
    auto e = (engine *) h;
    const auto * st = engine_stats(e);
    double out[7] = {0};
    if (st) {
        out[0] = (double) st->hits;          out[1] = (double) st->misses;
        out[2] = (double) st->decode_hits;   out[3] = (double) st->decode_misses;
        out[4] = (double) st->bytes_read;    out[5] = (double) e->ctx->get_cparams().moe_flash->n_slots();
        out[6] = (double) st->staged_ubatches;
    }
    jdoubleArray a = env->NewDoubleArray(7);
    env->SetDoubleArrayRegion(a, 0, 7, out);
    return a;
}

// Storage read benchmark, same method as tools/flash-bench: random, non-overlapping reads of
// read_bytes at 32-byte-aligned (not page-aligned) offsets, pulled by `threads` threads from a shared
// counter. direct: O_DIRECT on the enclosing 4096-aligned range into an aligned bounce buffer + memcpy.
// Returns {MB_per_s (1e6 bytes), p50_ms, p99_ms, errors, first_errno, n_reads}
JNIEXPORT jdoubleArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeReadBench(JNIEnv * env, jobject, jstring jpath, jlong read_bytes,
                                                      jint n_reads, jint threads, jboolean direct) {
    const std::string path = from_jstring(env, jpath);
    const size_t PG = 4096;
    const size_t size = (size_t) read_bytes;
    double out[6] = {0, 0, 0, 0, 0, 0};
    struct stat sb{};
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
    if (fd < 0 || fstat(fd, &sb) != 0) {
        out[3] = 1; out[4] = errno;
        if (fd >= 0) { close(fd); }
    } else {
        const uint64_t fsize  = (uint64_t) sb.st_size;
        const uint64_t stride = n_reads > 0 ? fsize / (uint64_t) n_reads : 0;
        if (stride < size + 64) { n_reads = (jint) (fsize / (size + 64)); }
        std::vector<uint64_t> offs;
        std::mt19937_64 rng(12345);
        for (int i = 0; i < n_reads; i++) {
            const uint64_t base  = (fsize / (uint64_t) n_reads) * (uint64_t) i;
            const uint64_t slack = fsize / (uint64_t) n_reads - size;
            offs.push_back(((base + rng() % (slack + 1)) & ~31ull) | 32ull);
        }
        std::shuffle(offs.begin(), offs.end(), rng);
        for (auto & o : offs) { if (o + size > fsize) { o = (fsize - size) & ~31ull; } }

        std::atomic<int> next{0}, errors{0}, first_errno{0};
        std::vector<double> lat((size_t) n_reads, 0.0);
        auto worker = [&]() {
            char * dst = nullptr; char * bounce = nullptr;
            if (posix_memalign((void **) &dst, PG, size + PG) || (direct && posix_memalign((void **) &bounce, PG, size + 2 * PG))) {
                errors++; return;
            }
            for (int i; (i = next.fetch_add(1)) < n_reads;) {
                const uint64_t off = offs[(size_t) i];
                const auto t0 = std::chrono::steady_clock::now();
                const uint64_t a = direct ? off & ~(uint64_t) (PG - 1) : off;
                const uint64_t b = direct ? std::min<uint64_t>((off + size + PG - 1) & ~(uint64_t) (PG - 1), (fsize + PG - 1) & ~(uint64_t) (PG - 1)) : off + size;
                char * buf = direct ? bounce : dst;
                size_t got = 0; const size_t want = (size_t) (b - a), need = (size_t) (off + size - a);
                while (got < want) {
                    ssize_t r = pread(fd, buf + got, want - got, (off_t) (a + got));
                    if (r <= 0) { break; }
                    got += (size_t) r;
                }
                if (got < need) { int z = 0; first_errno.compare_exchange_strong(z, errno ? errno : EIO); errors++; continue; }
                if (direct) { memcpy(dst, bounce + (off - a), size); }
                lat[(size_t) i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            free(dst); free(bounce);
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; t++) { ts.emplace_back(worker); }
        for (auto & t : ts) { t.join(); }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        close(fd);
        std::sort(lat.begin(), lat.end());
        const int ok = n_reads - errors.load();
        out[0] = wall > 0 ? (double) ok * (double) size / 1e6 / wall : 0;
        if (n_reads > 0) { out[1] = lat[(size_t) (n_reads * 0.50)]; out[2] = lat[std::min<size_t>((size_t) n_reads - 1, (size_t) (n_reads * 0.99))]; }
        out[3] = errors.load(); out[4] = first_errno.load(); out[5] = n_reads;
    }
    jdoubleArray a = env->NewDoubleArray(6);
    env->SetDoubleArrayRegion(a, 0, 6, out);
    return a;
}

} // extern "C"
