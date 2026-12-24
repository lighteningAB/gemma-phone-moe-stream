#pragma once
// Engine core of the service, without JNI: model load, generation, statistics. moeflash_jni.cpp wraps it for
// Kotlin; moeflash-core-test.cpp runs the same code from a shell (phone checks without installing the app).
//
// MoE models (pool_mib > 0) run through the hybrid session (engine/moe-flash/moe-hybrid.h): the prompt is
// ingested in one call, so a long prompt can be read on the GPU when the session's policy says so; decode is the
// CPU engine as before. Dense models (pool_mib == 0) are loaded with common_init_from_params on the device that
// moeflash_load_args::device names: the CPU (no device), or the Hexagon NPU (every layer on HTP0, prompt and reply).

#include "llama.h"
#include "chat.h"
#include "common.h"

#include "moe-hybrid.h"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// device of a dense model (moeflash_load_args::device; the ints of nativeLoad). New NPU modes get new values
// (stream 2: a split mode, graphics chip for prompts and NPU for replies); MoE models ignore it (CPU + hybrid GPU).
enum moeflash_device {
    MOEFLASH_DEVICE_CPU = 0, // no device (-dev none), n_gpu_layers 0
    MOEFLASH_DEVICE_NPU = 1, // HTP0, all layers, no host buffer type (--no-host), HVX only (GGML_HEXAGON_NHMX=0); the
                             // embedding tables stay on the CPU side, mapped from the file (--load-mode mmap)
};

struct moeflash_load_args {
    std::string path;
    int         pool_mib = 4096; // 0 = dense model, no engine
    int         k        = 8;    // experts per token (MoE only)
    int         threads  = 6;
    int         n_ctx    = 4096;
    // chat state (KV cache) stored as q8_0 instead of f16, flash attention on: about half the memory per token
    // (Gemma 4 26B: KL 0.007 vs f16). MoE models: the GPU prompt path's context uses the same types (the state hand-off
    // needs both sides to agree).
    bool        kv_q8    = false;
    int         gpu      = MOE_HYBRID_GPU_OFF; // MOE_HYBRID_GPU_AUTO or _OFF (MoE only)
    std::string stage_path;                    // GPU-layout expert file; "" = no GPU
    int         device   = MOEFLASH_DEVICE_CPU; // dense models only (moeflash_device)
    // test hooks of moeflash-core-test only (the JNI layer never sets them): moe_hybrid_params::test_fail, and a
    // fixed GPU zone source (gpu_temp_fn) for hosts without a GPU zone in sysfs (the Mac, with stage_path "host")
    int         test_fail   = 0;
    float       test_zone_c = -1000;
    int         test_min_tokens = 0;           // policy.min_tokens (and min_rows) for short test prompts
    long long   test_guard_mem_kb = -2;        // >= -1: the memory guard's MemAvailable reading during a GPU chunk
    bool        test_allow_hmx  = false;       // NPU with HMX on (GGML_HEXAGON_NHMX=1) allowed on v73, to show the check fails
};

struct moeflash_gen_args {
    bool                                             raw = false; // raw_prompt, else messages
    std::string                                      raw_prompt;
    std::vector<std::pair<std::string, std::string>> messages; // role, content
    int                                              max_tokens   = 128;
    float                                            temperature  = 0;
    int                                              seed         = -1;
    std::vector<std::string>                         stops;
    std::string                                      grammar;
    std::string                                      schema;
    bool                                             cache_prompt = false;
    bool                                             thinking     = false;
};

// output pieces; a callback returns false to stop the job (the JNI layer: a Java exception is pending)
struct moeflash_sink {
    std::function<bool(const std::string &)> on_token;
    std::function<bool(const std::string &)> on_thought;
    std::function<void(llama_token)>         on_id; // every generated id (incl. markers and EOG), may be empty
};

// result of moeflash_generate. Layout (also what nativeGenerate returns):
//  0 n_prompt_tokens, 1 n_prompt_evaluated, 2 prompt_ms, 3 n_decode_evals, 4 decode_ms, 5 n_generated,
//  6 stop_reason (0 end of turn, 1 max tokens, 2 stop string, 3 cancelled), 7 decode_hits, 8 decode_misses,
//  9 n_thought_tokens,
//  hybrid session (MoE only; dense: 0 / -1000):
//  10 route (1 = the prompt was read on the GPU), 11 GPU rows, 12 GPU ubatch, 13 heat stop (0/1), 14 fell back (0/1),
//  15 max GPU zone during the GPU read (C), 16 GPU zone at the routing decision (C), 17 threshold (tokens, -1 = never)
//  18 prompt tokens kept from the context memory (cache_prompt), 19 old tokens cut out of it in place (0 = plain prefix)
enum { MOEFLASH_GEN_N = 20 };
// a cut must keep at least this many old tokens after it: shorter runs are cheaper to read again than to keep with a gap
enum { MOEFLASH_MIN_TRIM_SUFFIX = 64 };

// What a job keeps of the context memory (cache_prompt): the common prefix with the previous job's tokens, and,
// when the new prompt is the old tokens with one run cut out after that prefix (the app dropped old messages), the
// old tokens after the cut ("suffix") too. Their cells stay where they are: positions keep the gap and nothing is
// read again. kept tokens = prompt[0, n_prefix + n_suffix) = cached[0, n_prefix) + cached[n_prefix + n_removed, +n_suffix).
struct moeflash_reuse_plan {
    size_t n_prefix  = 0;
    size_t n_removed = 0; // cut run (0 = plain prefix reuse)
    size_t n_suffix  = 0;
    size_t kept() const { return n_prefix + n_suffix; }
};
// pure function (unit tested): at least one prompt token is always left to read; a cut is used only when the kept
// suffix has min_suffix tokens or more and the prefix is not empty
moeflash_reuse_plan moeflash_plan_reuse(const std::vector<llama_token> & cached, const std::vector<llama_token> & prompt,
                                        size_t min_suffix = MOEFLASH_MIN_TRIM_SUFFIX);

// Closes the Hexagon DSP session when an NPU engine is freed (ggml_backend_hexagon_release_idle). The first member of
// moeflash_engine, so it runs after the model, contexts and their buffers are gone.
struct moeflash_npu_guard {
    bool armed = false;
    ~moeflash_npu_guard();
};

struct moeflash_engine {
    moeflash_npu_guard       npu_guard;      // keep first: destroyed last
    common_params            params;
    // thread pools per context (as common_init_from_params attaches them); must outlive S
    std::map<llama_context *, std::unique_ptr<common_threadpools>> pools;
    common_init_result_ptr   init;           // dense models
    std::unique_ptr<moe_hybrid_session> S;   // MoE models
    llama_model *            model = nullptr;
    const llama_vocab *      vocab = nullptr;
    common_chat_templates_ptr tmpls;
    std::atomic<bool>        cancel{false};
    std::vector<llama_token> cached;         // tokens currently in the context memory
    std::vector<llama_pos>   cached_pos;     // their positions (increasing; gaps where a run was trimmed in place)
    llama_token              tok_channel_open  = LLAMA_TOKEN_NULL; // "<|channel>"
    llama_token              tok_channel_close = LLAMA_TOKEN_NULL; // "<channel|>"
    std::string              last_why = "";  // routing reason of the last prompt (session stats)
    float                    test_zone_c = -1000;
    std::string              device_desc = "CPU"; // where the model runs: "CPU" or "NPU (...)", for the UI and logs
};

// Call once at process start, before any other llama/ggml call: sets what the Hexagon backend reads when the backend
// registry is first built (GGML_HEXAGON_NHMX=0: HVX only, HMX gives wrong text on v73; GGML_HEXAGON_HOSTBUF=0;
// GGML_HEXAGON_IDLE_MS=1000: drop DSP power votes after 1 s idle, 0 turns it off). A value already set is kept.
void moeflash_process_init();
// Hexagon arch the compute DSP reports (73 = V73), without loading a model: the real one, not capped to the oldest
// supported (73) as the backend does. 0 if unknown: no Qualcomm DSP, libcdsprpc.so not loadable, a build without
// the backend, or the query failed. Never throws. Builds the backend registry if it does not exist yet.
int moeflash_npu_arch();

// set from another thread while a load is in progress; the load stops at the next progress step
extern std::atomic<bool> g_moeflash_abort_load;

// throws std::runtime_error. Calls llama_backend_init() once.
std::unique_ptr<moeflash_engine> moeflash_load(const moeflash_load_args & a);
// the decode context (nullptr only after a hybrid failure that left none)
llama_context * moeflash_ctx(moeflash_engine * e);
// throws std::runtime_error (the context memory is then cleared); out gets MOEFLASH_GEN_N values
void moeflash_generate(moeflash_engine * e, const moeflash_gen_args & a, const moeflash_sink & sink, double * out);
// rendered chat prompt (thinking off)
std::string moeflash_apply_template(moeflash_engine * e, const std::vector<std::pair<std::string, std::string>> & msgs);
// cumulative engine statistics of the current decode context:
// {hits, misses, decode_hits, decode_misses, bytes_read, slots_per_layer, staged_ubatches}
void moeflash_engine_stats(moeflash_engine * e, double out[7]);
// chat state capacity in tokens (n_ctx of the decode context; 0 = none)
int moeflash_n_ctx(moeflash_engine * e);
// "available" or "not available: <why>" (dense: "not available: dense model")
std::string moeflash_gpu_status(moeflash_engine * e);

// First-load check of an NPU model (EngineHost.loadChecked): greedy ids on the CPU, then the NPU's scores for them
// (teacher forcing). Dense models only. Plain argmax, no sampler. Each call starts and ends with empty context memory.
// prompt tokens of a chat, as a job sends them (template, thinking off)
std::vector<llama_token> moeflash_chat_tokens(moeflash_engine * e, const std::vector<std::pair<std::string, std::string>> & msgs);
// up to n greedy ids after `prompt`; ends after an end-of-generation id (included)
std::vector<llama_token> moeflash_greedy(moeflash_engine * e, const std::vector<llama_token> & prompt, int n);
// tokens = prompt + n continuation ids, teacher forced as a reply is written: the prompt (tokens[0, size-n)) in one batch,
// then the continuation ids one at a time (decode steps of one token). Row i comes from the logits that predict
// tokens[size-n+i] (row 0: the prompt batch; rows 1..: decode steps). Every id must be in the vocabulary (else throws).
// Per row MOEFLASH_SCORE_W(k) floats: logit of the continuation id, its rank (logits strictly above it; the vocabulary
// size if the row has a NaN or inf), its ties (other ids with exactly the same logit; 0 for a non-finite row), then k
// (id, logit) pairs, highest first.
#define MOEFLASH_SCORE_W(k) (3 + 2 * (k))
std::vector<float> moeflash_score(moeflash_engine * e, const std::vector<llama_token> & tokens, int n, int k);
