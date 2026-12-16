#pragma once

// Hybrid session: one conversation (sequence 0) whose long prompt chunks are read on the GPU and whose decode
// runs on the CPU engine. Library code in the llama target; callers: tools/moe-hybrid (llama-moe-hybrid) and the
// Android service's JNI layer. Uses the public llama.h API only.
//
//   decode side ("C"): the caller's model and context parameters, no GPU device. The context holds the slot pool.
//   prompt side ("G"): the same file loaded with GPU layers and lazy experts ("model G"), and a stage-only
//                      context (llama_context_params::moe_flash_stage_only) that lives for one chunk.
//
// ingest(tokens) appends a chunk to the conversation and leaves logits for its last token on the decode context:
//   - policy (moe-hybrid-policy.h): short chunks, a hot GPU, too little memory, GPU not available, GPU zone
//     unknown -> the CPU context reads the chunk, as without this layer. Zone unknown: the source a GPU chunk reads
//     (fixed gpu_temp_c, else gpu_temp_fn, else sysfs) gives < -500 or a non-finite value (NaN, inf); reason "temp-unknown", one log line per
//     session. A per-ingest value does not lift it (the heat stop needs the source during the chunk). A fixed
//     gpu_temp_c counts as known and decides the routing, but during a GPU chunk the heat stop reads the real zone
//     (gpu_temp_fn, else sysfs) whenever that is known; only without one it reads the fixed value (no real stop).
//   - else: state of the decode context -> host buffer, decode context freed (the pool and the G side do not fit
//     together), model G loaded if it is not, GPU context made, state in, chunk but its last token read in
//     ubatches of 512 rows (policy.ubatch_cool / ubatch_warm; 1,024 only when set or forced; the first one at most
//     policy.ubatch_first, 512) without logits, state out, GPU context freed (model G too, unless the memory
//     rule lets it stay), decode context made again, state in, last token(s) with logits on the CPU.
//   - heat: while a GPU chunk runs a thread reads the GPU zone (gpu_temp_fn, else sysfs; a fixed gpu_temp_c only
//     when neither is known)
//     every policy.heat_sample_ms (100 ms) and the session thread reads it at each ubatch boundary. The GPU part
//     stops when policy.heat_stop_k (2) readings >= policy.temp_gpu_stop_c (95 C) fall within
//     policy.heat_stop_window_ms (1 s), each counted one >= policy.heat_stop_gap_ms (50 ms) after the one before
//     (moe_hybrid_heat_count), or when the zone became unreadable (policy.heat_predict, off by default: also when
//     last reading + largest rise within one ubatch seen in this session  reaches the limit). Overrides may only make
//     the stop stricter (moe_hybrid_heat_clamp). The stop acts before the next ubatch, or inside the running one at
//     its next CPU node (abort callback; llama_decode then removes that ubatch's KV cells). The decode context reads
//     the rest of the chunk. One log line.
//   - cancel (set_cancel(), params.cancel_flag) and the memory guard (policy.mem_guard_ms) stop the GPU part the
//     same way, but the rest of the chunk is not read: ingest() returns -7 (see there).
//   - any failure on the GPU side (model G load, context creation: missing OpenCL extension, allocation, expert
//     file refused; a failed decode call; a failed state copy): one log line, the GPU is switched off for this
//     session, the decode context is restored from the saved state and reads the whole chunk. No abort, no
//     token is lost. Not catchable here: a kernel build failure inside ggml-opencl (it calls exit(1)).
// The caller samples and decodes single tokens on ctx() itself; the session reads the position back from the
// context. ctx() changes whenever a chunk went to the GPU: fetch it again after every ingest().
//
// Threads: all calls from one thread (the session thread), except release_gpu(), which any thread may call at any
// time (Android onTrimMemory) except during the destructor. It never waits for a chunk: while ingest() runs it
// only marks the request, and ingest() frees model G before it returns (a GPU chunk in progress finishes on the
// GPU; model G is not kept after it). Otherwise it frees model G at once (waits for a background load to stop).
// Model G may load on a thread of the session's own (preload_gpu()).

#include "moe-hybrid-policy.h"

#include "llama.h"

#include <atomic>
#include <memory>
#include <string>

enum moe_hybrid_gpu_mode {
    MOE_HYBRID_GPU_AUTO = -1, // on when available (the default)
    MOE_HYBRID_GPU_OFF  = 0,  // the off switch: CPU only, nothing of the G side is touched
    MOE_HYBRID_GPU_ON   = 1,  // as auto; create() fails if the GPU is not available (tests, benchmarks), the GPU
                              // zone unknown included. "on" does not lift the heat rules: per chunk the policy, the
                              // zone and the heat stop still decide (a chunk may go to the CPU).
};
// GPU_OFF: no GPU zone rule applies; the zone is still read once per ingest for stats.gpu_temp_c.

struct moe_hybrid_params {
    std::string          model_path;
    llama_model_params   mparams; // decode model. The session forces: no devices, n_gpu_layers 0
    llama_context_params cparams; // decode context (n_ctx, n_batch, n_ubatch, threads, moe_flash* ...). The session
                                  // forces moe_flash_gpu_stage = "" on it (no GPU staging in the decode context)
    int                  gpu = MOE_HYBRID_GPU_AUTO;
    std::string          stage_path;         // expert file in the GPU layout; "host" = the engine's host test device; "" = GPU off
    bool                 require_sum = true; // the expert file must carry an integrity block that matches the model
    int                  gpu_ngl     = 99;   // GPU layers of model G
    int                  gpu_sets    = 1;    // staging sets (2 passes 105 C on the test phone: not a default)
    int                  gpu_ubatch  = 0;    // 0 = the policy's (512 at every zone by default; CPU above 51 C), else fixed
    int                  keep_gpu_model = -1;// model G after a chunk: -1 = memory rule, 0 = always freed, 1 = always kept
    int                  preload_gpu = 0;    // model G at create(): 0 = not loaded (default: keeps ~1.6 GB free for decode; gate 4b saw
                                             // slow decode near 2.7 GB free with reclaim, cause open), 1 = on a thread if memory lets it stay next to
                                             // the pool (preload_gpu(), decided after the decode model is loaded), 2 = on a thread in any case (a long chunk is known to come first)
    moe_hybrid_policy    policy;
    // GPU zone temperature in C for the routing (heat rule); < -500 = read /sys/class/thermal (works from a shell; an
    // app context usually may not read it: then gpu_temp_fn, else "unknown" and the CPU). Per ingest the caller can
    // pass a fresher value. Not used by the heat stop inside a GPU chunk while gpu_temp_fn / sysfs give a known
    // reading (a fixed value must not switch the stop off); the service should not set it.
    float                gpu_temp_c = -1000;
    // GPU zone source used where sysfs would be read (gpu_temp_c < -500; routing and during a GPU chunk): for an
    // app context that cannot read /sys/class/thermal. nullptr = sysfs. Called from the session thread and, during
    // a GPU chunk, from the session's sampler thread: it must be thread-safe and return quickly (< -500, NaN or inf =
    // unknown: CPU at routing; during a chunk the GPU part stops, inside the running ubatch or at the next boundary).
    float (*gpu_temp_fn)(void * user_data) = nullptr;
    void *               gpu_temp_user_data = nullptr;
    // CPU route: read the chunk as the GPU route splits it (all but the last token without logits, then the last
    // one alone). Logits depend on the batch split (Gate 3: 0.1-0.6 logits), so with this on the two routes differ
    // only by the GPU's arithmetic. Off (default): one pass, as llama-completion reads a prompt. Costs one more
    // single-token graph per chunk.
    bool                 cpu_same_split = false;
    // called right after a context is created (created = true) and right after it was freed (created = false; ctx
    // is then only a key). gpu: the stage-only context. For thread pools and the like, which must outlive the context.
    void (*ctx_hook)(llama_context * ctx, bool created, bool gpu, void * user_data) = nullptr;
    void *               ctx_hook_user_data = nullptr;
    // the caller's cancel flag (e.g. the service's job flag), read like set_cancel(true); nullptr = none. Must
    // outlive the session.
    const std::atomic<bool> * cancel_flag = nullptr;
    // test hooks (scripts/test-engine.sh): fail the GPU path at a step, pretend a MemAvailable value
    int                  test_fail = 0;            // 1 = model G load, 2 = GPU context, 3 = second GPU ubatch (first if only one), 4 = state out of the GPU context,
                                                   // 5 = state into the decode context after the GPU read (the conversation is lost: -4)
    long long            test_mem_avail_kb = -2;   // >= -1: used in place of /proc/meminfo
    long long            test_guard_mem_kb = -2;   // >= -1: the memory guard's reading during a GPU chunk (routing: test_mem_avail_kb)
    bool                 verbose = true;           // one `moe-hybrid:` line per ingest on stderr
};

struct moe_hybrid_stats {
    // the last ingest()
    bool   gpu         = false;       // the chunk (but its tail) was read on the GPU
    bool   fell_back   = false;       // the GPU path failed and the CPU read the chunk
    bool   heat_stop   = false;       // the GPU part stopped early (zone >= policy.temp_gpu_stop_c, predicted, unreadable); n_gpu rows done
    bool   heat_pred   = false;       // of it: by the predictive rule (last reading + largest rise in one ubatch)
    bool   heat_mid    = false;       // of it: inside a ubatch (graph stopped by the abort callback; its rows go to the CPU)
    const char * stopped = "";        // "cancel" / "memory": ingest() returned -7 (see there)
    float  heat_max_c  = -1000;       // max zone reading during the GPU chunk (incl. the routing reading)
    int    heat_samples = 0;          // zone readings during the GPU chunk (thread + boundaries)
    const char * why   = "";          // policy reason, or "gpu-off", "gpu-failed"
    int    n_tokens    = 0;           // chunk
    int    n_gpu       = 0;           // of them on the GPU
    int    ubatch      = 0;           // GPU context
    int    threshold   = 0;           // policy threshold in that situation
    float  gpu_temp_c  = -1000;
    long long mem_avail_kb = -1;
    double to_gpu_ms   = 0;           // state out of the decode context + its free
    double gpu_load_ms = 0;           // model G load (or the wait for the background load)
    double gpu_ctx_ms  = 0;           // GPU context creation + state in
    double gpu_read_ms = 0;           // the chunk on the GPU
    double handoff_ms  = 0;           // state out, free, decode context, state in
    double cpu_ctx_ms  = 0;           // decode context creation (inside handoff_ms on the GPU route)
    double cpu_read_ms = 0;           // tokens read on the decode context
    int    n_cpu_logits_alone = 0;    // 1 when the last token was read in a batch of its own
    double total_ms    = 0;
    size_t state_bytes = 0;
    bool   gpu_model_kept = false;
    // session totals
    int    n_ingest = 0, n_gpu_chunks = 0, n_fallbacks = 0;
    int    n_gpu_loads = 0;           // model G loads that finished: in ingest() or on the background thread (used or not)
};

class moe_hybrid_session {
public:
    // never throws. nullptr (and *err) only when the decode model cannot be loaded, or with MOE_HYBRID_GPU_ON
    // when the GPU side is not available. In auto mode an unavailable GPU is logged in one line.
    static std::unique_ptr<moe_hybrid_session> create(const moe_hybrid_params & params, std::string * err = nullptr);
    ~moe_hybrid_session();

    llama_model *   model();           // decode model (vocabulary, chat template, sampler)
    // decode context; created on first use (nullptr if that fails: check it). Valid until the next ingest().
    // After ingest() returned -4 or -5 it is an empty context (n_past() == 0) or nullptr; never one half restored.
    llama_context * ctx();
    // Appends n tokens at the end of sequence 0; the last one gets logits when logits_last.
    // gpu_temp_c: fresher GPU zone temperature for this chunk (< -500 = the params' value / sysfs).
    // 0 = ok.
    // -4 = the GPU path failed and the conversation could not be put back on the decode context: it is lost. The GPU
    //      is off for this session. The caller must not sample; it starts over: ingest() the whole conversation
    //      again (ctx() is empty, or nullptr if no decode context can be made; then give up).
    // -5 = no decode context could be made (memory): nothing was read; the caller may retry later or give up.
    // -7 = stopped (stats().stopped): "cancel" (set_cancel(true) or params.cancel_flag; checked at the start, before
    //      each GPU ubatch, inside a GPU ubatch at its next CPU graph node, and between the decode context's batches)
    //      or "memory" (policy.mem_guard_ms; during the GPU part only). The rows read before the stop are kept, as
    //      with a heat stop: the decode context holds the conversation plus tokens [0, n_past() - n_past before the
    //      call); the rest is not read and no logits are there. The caller must not sample; it may ingest() the rest
    //      later (after set_cancel(false)) or clear(). A stop inside a GPU ubatch drops that ubatch's rows (as the
    //      heat stop does). The GPU route still pays its hand-off (decode context, ~2 s on the phone) before -7.
    // else llama_process()'s code from the decode context (the conversation is then as far as it got).
    int ingest(const llama_token * tokens, int n, bool logits_last = true, float gpu_temp_c = -1000);
    int n_past();                      // next position of sequence 0
    int ctx_generation() const;        // counts decode contexts made so far (changes when ctx() changed)
    void clear();                      // new conversation: the memory of the decode context is cleared

    // starts loading model G on a thread, if the GPU is available and the memory rule lets model G stay next to
    // the pool (else nothing happens: it will be loaded when a long chunk arrives). A short chunk never waits for it.
    // force: start it whatever the memory rule says (the caller knows a long chunk comes first).
    void preload_gpu(bool force = false);
    // frees model G, now or (while ingest() runs on the session thread) when that ingest() returns; waits for a
    // running background load to stop. Any thread (see "Threads" above). For memory pressure callbacks.
    void release_gpu();
    // whether long chunks can go to the GPU, and if not, why (one of: off, no expert file, integrity, build has
    // no device, memory, failed earlier)
    bool gpu_available(std::string * why = nullptr) const;
    // closes the GPU route for this session ("off" switch at run time); release_gpu() is called
    void disable_gpu(const char * why);

    // cancel request for the running or the next ingest() (-7); stays set until set_cancel(false). Any thread.
    void set_cancel(bool on);

    const moe_hybrid_stats & stats() const;
    void test_set_fail(int step);      // test hook: moe_hybrid_params::test_fail from now on
    void test_set_guard_mem(long long kb); // test hook: moe_hybrid_params::test_guard_mem_kb from now on

private:
    moe_hybrid_session();
    struct impl;
    std::unique_ptr<impl> p;
};

// GPU zone temperature from /sys/class/thermal (hottest zone whose type starts with "gpu"), < -500 if unreadable
float moe_hybrid_read_gpu_temp_c();
// MemAvailable from /proc/meminfo in kB, -1 if unreadable (macOS)
long long moe_hybrid_mem_avail_kb();
