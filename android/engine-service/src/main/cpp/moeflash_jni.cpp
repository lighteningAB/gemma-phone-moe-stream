// Thin JNI layer over moeflash-core (the patched llama.cpp + moe-flash engine + hybrid session).
// One engine handle = one model + one decode context. All calls on a handle except nativeSetCancel and
// nativeReleaseGpu must come from the same (worker) thread.
// A model is loaded either with the moe-flash engine (pool_mib > 0, MoE models: prompts through the hybrid
// session, long ones on the GPU when its policy says so; decode on the CPU) or as a plain dense model
// (pool_mib == 0, no engine flags) on the CPU or, when asked, on the Hexagon NPU (moeflash_device).
// OpenCL is loaded lazily (opencl-loader.c): without libOpenCL.so the library still loads and runs on the CPU. The
// Hexagon backend opens libcdsprpc.so itself with dlopen; its DSP libraries (libggml-htp-v*.so) sit next to this
// library in the app's native library directory (extracted at install), where the backend looks for them.

#include <jni.h>
#include <android/log.h>

#include "moeflash-core.h"
#include "opencl-loader.h"

#include "gguf.h"
#include "llama-context.h" // private llama.cpp header: llama_context::get_cparams().moe_flash
#include "moe-flash.h"     // n_slots()

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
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

char g_opencl_msg[512] = "";

void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_write(ANDROID_LOG_ERROR, "llama", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_write(ANDROID_LOG_WARN, "llama", text);
    } else if (level == GGML_LOG_LEVEL_INFO && (strncmp(text, "ggml_opencl:", 12) == 0 || strncmp(text, "ggml-hex:", 9) == 0)) {
        __android_log_write(ANDROID_LOG_INFO, "llama", text); // device lines of the GPU and NPU sides
    }
}

// The hybrid session logs to stderr (`moe-hybrid: ...` lines: routing, heat stop, fallback), which is /dev/null in an
// app process. A pipe on fd 2 and a reader thread put every line into logcat (tag moeflash-native).
void start_stderr_pump() {
    int fds[2];
    if (pipe(fds) != 0) { return; }
    if (dup2(fds[1], STDERR_FILENO) < 0) { close(fds[0]); close(fds[1]); return; }
    close(fds[1]);
    setvbuf(stderr, nullptr, _IOLBF, 0);
    std::thread([rd = fds[0]] {
        std::string line;
        char buf[1024];
        for (ssize_t n; (n = read(rd, buf, sizeof(buf))) > 0 || (n < 0 && errno == EINTR);) {
            for (ssize_t i = 0; i < n; i++) {
                if (buf[i] == '\n') {
                    __android_log_write(ANDROID_LOG_INFO, "moeflash-native", line.c_str());
                    line.clear();
                } else if (line.size() < 4000) {
                    line += buf[i];
                }
            }
        }
    }).detach();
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

std::vector<std::pair<std::string, std::string>> read_messages(JNIEnv * env, jobjectArray roles, jobjectArray contents) {
    std::vector<std::pair<std::string, std::string>> msgs;
    jsize n = roles ? env->GetArrayLength(roles) : 0;
    for (jsize i = 0; i < n; i++) {
        auto r = (jstring) env->GetObjectArrayElement(roles, i);
        auto c = (jbyteArray) env->GetObjectArrayElement(contents, i);
        msgs.emplace_back(from_jstring(env, r), from_bytes(env, c));
        env->DeleteLocalRef(r);
        env->DeleteLocalRef(c);
    }
    return msgs;
}

std::vector<llama_token> from_ints(JNIEnv * env, jintArray a) {
    std::vector<llama_token> v(a ? (size_t) env->GetArrayLength(a) : 0);
    if (!v.empty()) { env->GetIntArrayRegion(a, 0, (jsize) v.size(), (jint *) v.data()); }
    return v;
}

jintArray to_ints(JNIEnv * env, const std::vector<llama_token> & v) {
    jintArray a = env->NewIntArray((jsize) v.size());
    if (a && !v.empty()) { env->SetIntArrayRegion(a, 0, (jsize) v.size(), (const jint *) v.data()); }
    return a;
}

jstring to_jstring(JNIEnv * env, const std::string & s) {
    // the strings here are ASCII log text; NewStringUTF needs modified UTF-8, so drop anything else
    std::string a;
    for (char c : s) { if ((unsigned char) c < 0x80 && c) { a += c; } }
    return env->NewStringUTF(a.c_str());
}

} // namespace

extern "C" {

JNIEXPORT jint JNI_OnLoad(JavaVM *, void *) {
    moeflash_process_init(); // before anything builds the ggml backend registry
    start_stderr_pump();
    moeflash_opencl_load(g_opencl_msg, sizeof(g_opencl_msg));
    LOGI("%s", g_opencl_msg);
    llama_log_set(log_cb, nullptr);
    return JNI_VERSION_1_6;
}

// gpu_mode: -1 auto, 0 off. stage_path: GPU-layout expert file ("" = none: CPU only). MoE models only.
// device: moeflash_device (0 CPU, 1 NPU), dense models only; NPU asked but not available = exception, never the CPU.
// kv_q8: chat state (KV cache) as q8_0 with flash attention (ignored for NPU loads, which keep 16-bit).
JNIEXPORT jlong JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeLoad(JNIEnv * env, jobject, jstring jpath, jint pool_mib, jint k,
                                                 jint threads, jint n_ctx, jint gpu_mode, jstring jstage,
                                                 jint device, jboolean kv_q8) {
    try {
        moeflash_load_args a;
        a.path       = from_jstring(env, jpath);
        a.pool_mib   = pool_mib;
        a.k          = k;
        a.threads    = threads;
        a.n_ctx      = n_ctx;
        a.gpu        = gpu_mode < 0 ? MOE_HYBRID_GPU_AUTO : MOE_HYBRID_GPU_OFF;
        a.stage_path = from_jstring(env, jstage);
        a.device     = device;
        a.kv_q8      = kv_q8;
        auto e = moeflash_load(a);
        llama_log_set(log_cb, nullptr); // the argument parser may reset logging
        llama_context * ctx = moeflash_ctx(e.get());
        const bool effective_kv_q8 = a.kv_q8 && (pool_mib != 0 || device != MOEFLASH_DEVICE_NPU);
        LOGI("loaded %s on %s pool=%d MiB k=%d threads=%d n_ctx=%d kv=%s slots/layer=%u channel tokens=%d/%d; GPU prompt: %s",
             a.path.c_str(), e->device_desc.c_str(), pool_mib, k, threads, (int) llama_n_ctx(ctx),
             effective_kv_q8 ? "q8_0" : "f16",
             ctx->get_cparams().moe_flash ? ctx->get_cparams().moe_flash->n_slots() : 0u,
             (int) e->tok_channel_open, (int) e->tok_channel_close, moeflash_gpu_status(e.get()).c_str());
        return (jlong) e.release();
    } catch (const std::exception & ex) {
        llama_log_set(log_cb, nullptr);
        throw_java(env, std::string("load: ") + ex.what());
        return 0;
    }
}

// Never called from a destructor or a finaliser: the worker thread unloads explicitly.
JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeUnload(JNIEnv *, jobject, jlong h) {
    delete (moeflash_engine *) h;
}

// Stops a load in progress (any thread). Cleared at the start of every load.
JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeAbortLoad(JNIEnv *, jobject) {
    g_moeflash_abort_load.store(true);
}

// Frees the GPU-side model (model G) now, or when a prompt read in progress returns. Any thread; the caller makes
// sure the handle is not being unloaded meanwhile (EngineHost holds its lock). For onTrimMemory.
JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeReleaseGpu(JNIEnv *, jobject, jlong h) {
    auto e = (moeflash_engine *) h;
    if (e && e->S) { e->S->release_gpu(); }
}

// chat state capacity in tokens (prompt + generated tokens of one job must fit)
JNIEXPORT jint JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeContextTokens(JNIEnv *, jobject, jlong h) {
    return moeflash_n_ctx((moeflash_engine *) h);
}

// "available" / "not available: <why>"
JNIEXPORT jstring JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeGpuStatus(JNIEnv * env, jobject, jlong h) {
    return to_jstring(env, moeflash_gpu_status((moeflash_engine *) h));
}

// routing reason of the last prompt (moe_hybrid_why_str, "gpu-off", "gpu-failed"; "" for a dense model)
JNIEXPORT jstring JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeLastWhy(JNIEnv * env, jobject, jlong h) {
    return to_jstring(env, ((moeflash_engine *) h)->last_why);
}

// where the loaded model runs: "CPU" or "NPU (HTP0 v73, ... skel <path>)"
JNIEXPORT jstring JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeDevice(JNIEnv * env, jobject, jlong h) {
    return to_jstring(env, ((moeflash_engine *) h)->device_desc);
}

// Hexagon version the compute DSP reports (73 = V73), no model needed; 0 = unknown / no Qualcomm DSP
JNIEXPORT jint JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeNpuArch(JNIEnv *, jobject) {
    return moeflash_npu_arch();
}

// what the OpenCL loader did at library load (one line)
JNIEXPORT jstring JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeOpenclStatus(JNIEnv * env, jobject) {
    return to_jstring(env, g_opencl_msg);
}

// GGUF metadata without loading the model: {expert_count (0 = dense), architecture known (0/1)}; null if unreadable
JNIEXPORT jintArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeModelInfo(JNIEnv * env, jobject, jstring jpath) {
    const std::string path = from_jstring(env, jpath);
    gguf_init_params ip = {true, nullptr};
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) { return nullptr; }
    jint out[3] = {0, 0, 0};
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
        out[1] = 1;
        const std::string key = std::string(gguf_get_val_str(g, ka)) + ".expert_count";
        const int64_t ke = gguf_find_key(g, key.c_str());
        if (ke >= 0 && gguf_get_kv_type(g, ke) == GGUF_TYPE_UINT32) { out[0] = (jint) gguf_get_val_u32(g, ke); }
    }
    // per-layer token embeddings (Gemma 4 E2B / E4B: 2.3 GB of E4B's 5.1 GB): one row per token is read, so these
    // pages stay mostly on flash and do not count toward the memory a dense load needs
    int64_t sparse = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        if (strncmp(gguf_get_tensor_name(g, i), "per_layer_token_embd", 20) == 0) { sparse += (int64_t) gguf_get_tensor_size(g, i); }
    }
    out[2] = (jint) (sparse >> 20);
    gguf_free(g);
    jintArray a = env->NewIntArray(3);
    env->SetIntArrayRegion(a, 0, 3, out);
    return a;
}

JNIEXPORT void JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeSetCancel(JNIEnv *, jobject, jlong h, jboolean on) {
    if (h) { ((moeflash_engine *) h)->cancel.store(on); }
}

JNIEXPORT jstring JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeModelDesc(JNIEnv * env, jobject, jlong h) {
    char buf[256] = {0};
    auto e = (moeflash_engine *) h;
    if (llama_model_meta_val_str(e->model, "general.name", buf, sizeof(buf)) <= 0) {
        llama_model_desc(e->model, buf, sizeof(buf));
    }
    return env->NewStringUTF(buf);
}

JNIEXPORT jintArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeTokenize(JNIEnv * env, jobject, jlong h, jbyteArray text,
                                                     jboolean add_special, jboolean parse_special) {
    try {
        auto e    = (moeflash_engine *) h;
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
        return to_bytes(env, moeflash_apply_template((moeflash_engine *) h, read_messages(env, roles, contents)));
    } catch (const std::exception & ex) {
        throw_java(env, std::string("chat template: ") + ex.what());
        return nullptr;
    }
}

// NPU first-load check (moeflash-core.h): prompt tokens of a chat, greedy ids, teacher-forced scores
JNIEXPORT jintArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeChatTokens(JNIEnv * env, jobject, jlong h, jobjectArray roles, jobjectArray contents) {
    try {
        return to_ints(env, moeflash_chat_tokens((moeflash_engine *) h, read_messages(env, roles, contents)));
    } catch (const std::exception & ex) {
        throw_java(env, std::string("check: ") + ex.what());
        return nullptr;
    }
}

JNIEXPORT jintArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeGreedy(JNIEnv * env, jobject, jlong h, jintArray prompt, jint n) {
    try {
        return to_ints(env, moeflash_greedy((moeflash_engine *) h, from_ints(env, prompt), n));
    } catch (const std::exception & ex) {
        throw_java(env, std::string("check: ") + ex.what());
        return nullptr;
    }
}

JNIEXPORT jfloatArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeScore(JNIEnv * env, jobject, jlong h, jintArray tokens, jint n, jint k) {
    try {
        const std::vector<float> v = moeflash_score((moeflash_engine *) h, from_ints(env, tokens), n, k);
        jfloatArray a = env->NewFloatArray((jsize) v.size());
        if (a) { env->SetFloatArrayRegion(a, 0, (jsize) v.size(), v.data()); }
        return a;
    } catch (const std::exception & ex) {
        throw_java(env, std::string("check: ") + ex.what());
        return nullptr;
    }
}

// Returns MOEFLASH_GEN_N values, layout in moeflash-core.h. Output pieces go to sink.onToken / sink.onThought.
JNIEXPORT jdoubleArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeGenerate(JNIEnv * env, jobject, jlong h, jbyteArray raw_prompt,
                                                     jobjectArray roles, jobjectArray contents, jint max_tokens,
                                                     jfloat temperature, jint seed, jobjectArray jstops,
                                                     jbyteArray jgrammar, jbyteArray jschema, jboolean cache_prompt,
                                                     jboolean thinking, jobject sink) {
    auto e = (moeflash_engine *) h;
    try {
        moeflash_gen_args a;
        a.raw = raw_prompt != nullptr;
        if (a.raw) {
            a.raw_prompt = from_bytes(env, raw_prompt);
        } else {
            a.messages = read_messages(env, roles, contents);
        }
        a.max_tokens   = max_tokens;
        a.temperature  = temperature;
        a.seed         = seed;
        for (jsize i = 0, n = jstops ? env->GetArrayLength(jstops) : 0; i < n; i++) {
            auto s = (jbyteArray) env->GetObjectArrayElement(jstops, i);
            a.stops.push_back(from_bytes(env, s));
            env->DeleteLocalRef(s);
        }
        a.grammar      = from_bytes(env, jgrammar);
        a.schema       = from_bytes(env, jschema);
        a.cache_prompt = cache_prompt;
        a.thinking     = thinking;

        jclass    sink_cls   = env->GetObjectClass(sink);
        jmethodID on_token   = env->GetMethodID(sink_cls, "onToken", "([B)V");
        jmethodID on_thought = env->GetMethodID(sink_cls, "onThought", "([B)V");
        auto call = [&](jmethodID m, const std::string & s) {
            jbyteArray b = to_bytes(env, s);
            env->CallVoidMethod(sink, m, b);
            env->DeleteLocalRef(b);
            return !env->ExceptionCheck();
        };
        moeflash_sink sk;
        sk.on_token   = [&](const std::string & s) { return call(on_token, s); };
        sk.on_thought = [&](const std::string & s) { return call(on_thought, s); };

        double out[MOEFLASH_GEN_N];
        moeflash_generate(e, a, sk, out);
        jdoubleArray r = env->NewDoubleArray(MOEFLASH_GEN_N);
        env->SetDoubleArrayRegion(r, 0, MOEFLASH_GEN_N, out);
        return r;
    } catch (const std::exception & ex) {
        throw_java(env, std::string("generate: ") + ex.what()); // keeps a pending Java exception from the sink
        return nullptr;
    }
}

// Cumulative engine statistics of the current decode context (a prompt read on the GPU makes a new one):
// {hits, misses, decode_hits, decode_misses, bytes_read, slots_per_layer, staged_ubatches}
JNIEXPORT jdoubleArray JNICALL
Java_dev_moeflash_engine_NativeEngine_nativeEngineStats(JNIEnv * env, jobject, jlong h) {
    double out[7];
    moeflash_engine_stats((moeflash_engine *) h, out);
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
