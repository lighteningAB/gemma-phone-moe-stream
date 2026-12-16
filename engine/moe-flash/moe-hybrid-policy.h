#pragma once

// Routing policy of the hybrid session (moe-hybrid.h): which new prompt chunks are read on the GPU, with which
// ubatch, and whether the GPU core weights ("model G") may stay loaded next to the CPU slot pool.
// Pure functions of numbers: no model, no device (scripts/test-engine.sh runs them through test-hybrid-policy).
//
// Defaults: Gemma 4 26B, k = 6, Adreno 825 phone, one staging set (notes: Gate 2 / Gate 3, 2026-12-14).
// Measured there (m) or estimated from those runs (e):
//   CPU engine prompt speed                 39 tok/s   (m: 38.3-40.2, -ub 512, 4 GB pool)
//   GPU prompt speed, -ub 1024             125 tok/s   (m: 122-129, prompts of 2.7k-2.8k tokens)
//   GPU prompt speed, -ub 512               91 tok/s   (m: 91-98; 80-93 on prompts of 516-610 tokens)
//   model G load                           6.5 s       (e: 10.3 s (m) for load + first graph, minus the kernel build)
//   first GPU graph of the process         4.0 s       (m: 4.5-4.6 s kernel build + staging mappings; the OpenCL binary
//                                                       cache should remove most of it on a second process: not measured)
//   GPU context creation                   0.5 s       (e: part of the 10.3 s, not timed alone)
//   hand-off GPU -> CPU                    2.1 s       (m: state out 0.17, free 0.28, CPU context 1.6 (pool pre-fault), state in 0.02)
//   of it the CPU context                  1.6 s       (m), which the CPU path pays too when no CPU context exists yet
//   CPU -> GPU before the chunk            0.7 s       (e: state out 0.2, free of the CPU context 0.3, state into the GPU context 0.2;
//                                                       only when a CPU context exists: a later chunk)
// The chunk goes to the GPU when   margin * t_gpu <= t_cpu   with
//   t_cpu = n / cpu_tps + (CPU context exists ? 0 : cpu_ctx_s)
//   t_gpu = (model G loaded ? 0 : gpu_load_s) + gpu_ctx_s + (GPU used before in this process ? 0 : gpu_first_use_s)
//           + (CPU context exists ? cpu_to_gpu_s : 0) + n / gpu_tps + handoff_s
//   gpu_tps = the -ub 1024 rate when the ubatch is 1024 and n >= 1024, else the -ub 512 rate
// With the defaults (margin 1.15) the smallest n that goes to the GPU is
//   first prompt, model G not loaded:            1,036 tokens   (1.15 * (6.5 + 0.5 + 4.0 + 2.1) - 1.6 = 13.47 s; / (1/39 - 1.15/91))
//   first prompt, model G loaded in background:    461 tokens   (1.15 * 6.6 - 1.6 = 5.99 s)
//   later chunk, model G reloaded:                 867 tokens   (1.15 * (6.5 + 0.5 + 0.7 + 2.1) = 11.27 s)
//   later chunk, model G kept:                     292 tokens   (1.15 * 3.3 = 3.80 s)
// moe_hybrid_threshold() computes these; min_tokens / max_cpu_tokens override them.
//
// Heat (GPU zone, limit 105 C in the bench rules): -ub 1024 raised the zone by 53-62 C in 21 s, -ub 512 by 46-54 C,
// from starts of 33-41 C (m; hotter starts were never run). Limits: -ub 1024 up to 43 C at the start, -ub 512 up
// to 51 C, CPU above (43 + 62 = 105, 51 + 54 = 105). Since gate 7 both ubatch_cool and ubatch_warm are 512, so the
// default is -ub 512 up to 51 C (1,024 only when ubatch_cool is set to it or the caller forces it). Temperature unknown (not readable, not given): CPU
// (MOE_HYBRID_TEMP_UNKNOWN): without a zone reading the heat stop inside a GPU chunk cannot work either.
// moe_hybrid_ubatch() alone still answers -ub 512 for an unknown zone; moe_hybrid_decide() refuses first.
//
// Memory (MemAvailable, kB; the bench watchdog floor is 2,000,000 kB): measured with 11.2-11.3 GB at the start:
// G side (model G + GPU context at -ub 1024 + staging set) 3.4 GB, CPU side (context with the 4 GB pool) 5.2-6.0 GB,
// minimum during CPU context creation 3.9-4.3 GB with model G freed. Model G is about 1.6 GB of that 3.4 GB.
//   GPU route allowed:  avail (+ pool, if a CPU context exists and will be freed) - g_side >= floor + margin
//   model G kept next to the pool:  avail (model G loaded, no CPU context) - cpu_side >= floor + keep_margin
// On the test phone the second rule says "free it" (9.1-10.3 GB - 1.6 - 6.0 = 1.5-2.7 GB < 3.0 GB).

#include <cmath>
#include <cstdint>
#include <vector>

struct moe_hybrid_policy {
    // speeds and fixed costs (see above)
    float cpu_tps         = 39.0f;
    float gpu_tps_1024    = 125.0f;
    float gpu_tps_512     = 91.0f;
    float gpu_load_s      = 6.5f;
    float gpu_first_use_s = 4.0f;
    float gpu_ctx_s       = 0.5f;
    float handoff_s       = 2.1f;
    float cpu_ctx_s       = 1.6f;
    float cpu_to_gpu_s    = 0.7f;
    float margin          = 1.15f; // the GPU path must win by this factor
    int   min_tokens      = 0;     // > 0: fixed threshold, the cost model is not used
    int   min_rows        = 64;    // never the GPU below this many new tokens
    // heat
    float temp_ub1024_max_c = 43.0f;
    float temp_ub512_max_c  = 51.0f;
    int   ubatch_cool       = 512;  // gate 7: a 1024 route stopped at the 95 C limit in ub 2-3 (2/2, TTFT 66.6-85 s);
                                    // 512 at every zone did not stop (5/5, TTFT 42.0-43.1 s). 1024 only when set
    int   ubatch_warm       = 512;
    // rows of the first GPU ubatch of a chunk when the GPU context's ubatch is larger (later ubatches use the full
    // ubatch; the context is made for the larger one, so this costs no second context). 0 = off. Gate 6: a 1024-row
    // first ubatch from a cool start (41-46 C) read 94-98.6 C on the phone (n = 2; gate 5: 97.1 C), so at the 95 C
    // stop it would abort ubatch 1 (TTFT 88.7-92.9 s against 76.0 s GPU off); a 512-row first ubatch read 81.7-82.1 C
    // (n = 2), whole 512-row chunks 89.2-90.3 C (gate 5, n = 2). Cost estimate: 512 rows at the 512 rate, about 1.5 s per chunk (not measured).
    int   ubatch_first      = 512;
    // a GPU chunk in progress: a zone reading at this value or more stops the GPU part (inside the running ubatch,
    // else at the next boundary) and the decode context reads the rest of the chunk (moe-hybrid.cpp, gpu_read). A
    // limit on sampled readings, not on the true peak. 95 C (gate 6, phone, 85 C stop x3 at -ub 1024): overshoot
    // from the first reading >= limit to the abort +0.6 to +6.9 C (105 - 7 = 98 C), and the 0.13-0.2 s samplers
    // miss peaks of the 20-30 C sawtooth by about 4 C (engine 98.6 vs trace 94.3 C): 3 C more margin. n = 3.
    // A maximum: create() caps a higher value at this default (llama-moe-session --hybrid-heat-stop may only lower it)
    float temp_gpu_stop_c   = 95.0f;
    // zone readings while a GPU chunk runs: a thread reads the zone every heat_sample_ms and keeps the max of each
    // ubatch (the zone moved 10-20 C between 0.5 s samples inside a 1024-row ubatch on the phone; one reading per
    // ubatch missed every peak over 100 C, gate 5). 0 = readings at ubatch boundaries only (deterministic tests).
    // 100 ms (gate 8): about 10 readings per s for the 2-in-1-s stop rule; 200 ms cost < 0.15 % of the GPU read rate.
    int   heat_sample_ms    = 100;
    // the stop needs heat_stop_k readings >= temp_gpu_stop_c within heat_stop_window_ms (1 = any single reading).
    // Gate 8: the zone saws 20-23 C between 0.13 s readings; one 200 ms reading of 99.0 C stopped a run whose 0.13 s
    // trace never passed 93.1 C. Replay of the gate 6/7 traces (bench/heat-replay.py): 2 readings >= 95 C within 1 s
    // stops the one trace that passed 97 C (97.8 C) and none of the 15 that stayed <= 94.7 C. k: at most this default,
    // window: at least this default (moe_hybrid_heat_clamp(), called by create(): an override may only make the stop
    // stricter). With heat_sample_ms 0 (boundary readings, seconds apart on the phone) k = 2 rarely fires.
    int   heat_stop_k         = 2;
    int   heat_stop_window_ms = 1000;
    // a reading >= the limit counts towards k only when it comes this long after the last one counted: a ubatch
    // boundary reading and a sampler reading a few ms apart see one spike, not two. At most this default (clamped).
    int   heat_stop_gap_ms    = 50;
    // while a GPU chunk runs: MemAvailable read at most every mem_guard_ms (abort callback of the GPU context and
    // ubatch boundaries); below mem_floor_kb + mem_margin_kb (2.5 GB) the GPU part stops and ingest() returns -7
    // (moe-hybrid.h). 0 = off. Unknown MemAvailable (macOS) = no stop. Phone, gate 8 CLI default long runs: minimum
    // over the whole prompt (GPU read + hand-off) 3.9-4.2 GB, n = 9.
    int   mem_guard_ms        = 500;
    // predictive stop (off by default): before each ubatch the GPU part also stops when  last reading + largest rise
    // within one ubatch seen in this session >= temp_gpu_stop_c  (rise = max during the ubatch - reading at its
    // start). Off: on the phone the zone is a fast junction sensor (idle 44 C, 64 C 0.1 s into GPU work, 63-94 C
    // sawtooth); the rule learned ub1's cool-start rise (38-55 C) and added it to a busy reading, so it stopped every
    // default long run after ub1 (gate 6: TTFT 80 s against 42 s). The stop on a reading at the limit stays on.
    bool  heat_predict      = false;
    // memory, kB
    int64_t mem_floor_kb       = 2000000;
    int64_t mem_margin_kb      = 500000;
    int64_t mem_keep_margin_kb = 1000000;
    int64_t g_side_1024_kb     = 3400000;
    int64_t g_side_512_kb      = 2600000; // e: 0.85 GB less than -ub 1024 (Gate 2, pool 800: minimum 5.6 against 4.75 GB)
    int64_t g_model_kb         = 1600000;
    int64_t cpu_side_kb        = 6000000;
};

struct moe_hybrid_situation {
    int     n_new            = 0;     // tokens the GPU would read (the chunk without its last token)
    bool    gpu_model_loaded = false; // model G is loaded or its background load is running
    bool    gpu_used         = false; // a GPU graph ran in this process (kernels built)
    bool    cpu_ctx          = false; // a CPU context exists (with its pool)
    float   gpu_temp_c       = -1000; // GPU zone at the start; unknown: see moe_hybrid_zone_known()
    int64_t mem_avail_kb     = -1;    // MemAvailable now; < 0 = unknown (no rule applied)
    int64_t pool_kb          = 0;     // the CPU context's pool (returned when it is freed)
    int     ubatch_forced    = 0;     // > 0: the caller's ubatch, the temperature only decides GPU or CPU
};

enum moe_hybrid_why {
    MOE_HYBRID_GPU = 0,      // chunk goes to the GPU
    MOE_HYBRID_SHORT,        // below the threshold
    MOE_HYBRID_HOT,          // GPU zone above the -ub 512 limit
    MOE_HYBRID_MEMORY,       // not enough MemAvailable for the G side
    MOE_HYBRID_TEMP_UNKNOWN, // GPU zone unknown (< -500 or not finite): no heat rule and no heat stop possible
};

struct moe_hybrid_decision {
    bool           gpu       = false;
    moe_hybrid_why why       = MOE_HYBRID_SHORT;
    int            ubatch    = 0;   // of the GPU context
    int            threshold = 0;   // smallest n_new that would go to the GPU in this situation
    float          t_cpu_s   = 0;   // model estimates for this chunk
    float          t_gpu_s   = 0;
};

// ubatch for a GPU context at this zone temperature: 0 = too hot, stay on the CPU
int moe_hybrid_ubatch(const moe_hybrid_policy & p, float gpu_temp_c, int forced = 0);
// a GPU zone reading is known when it is finite and >= -500 C; NaN, +-inf and < -500 are unknown (a gpu_temp_fn
// may return NaN as its error value). Used for routing, for every reading during a chunk, and for per-ingest values.
inline bool moe_hybrid_zone_known(float t) { return std::isfinite(t) && t >= -500; }
// estimated seconds for n new tokens on either path
float moe_hybrid_t_cpu(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int n);
float moe_hybrid_t_gpu(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int n, int ubatch);
// smallest n that goes to the GPU (ignores heat and memory); INT32_MAX when the GPU never wins
int moe_hybrid_threshold(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int ubatch);
moe_hybrid_decision moe_hybrid_decide(const moe_hybrid_policy & p, const moe_hybrid_situation & s);
// whether model G may stay loaded while a CPU context (with its pool) is created and used.
// mem_avail_kb: now, model G loaded; cpu_ctx: the CPU context exists already (its memory is in use)
bool moe_hybrid_keep_gpu_model(const moe_hybrid_policy & p, int64_t mem_avail_kb, bool cpu_ctx);
const char * moe_hybrid_why_str(moe_hybrid_why w);

// heat stop overrides that would weaken the stop are set back to the default: temp_gpu_stop_c above (or not a
// number), heat_stop_k above, heat_stop_window_ms below, heat_stop_gap_ms above. Returns the MOE_HYBRID_CLAMP_* bits
// of what was changed (0 = nothing).
enum { MOE_HYBRID_CLAMP_LIMIT = 1, MOE_HYBRID_CLAMP_K = 2, MOE_HYBRID_CLAMP_WINDOW = 4, MOE_HYBRID_CLAMP_GAP = 8 };
int moe_hybrid_heat_clamp(moe_hybrid_policy & p);

// the stop rule on the zone readings of one GPU chunk: heat_stop_k readings >= temp_gpu_stop_c within
// heat_stop_window_ms, each counted reading at least heat_stop_gap_ms after the one before it
struct moe_hybrid_heat_count {
    std::vector<double> hot_ms; // times of the counted readings still inside the window
    // reading z (C) at time t_ms (monotonic); true when the rule fires with this reading
    bool add(const moe_hybrid_policy & p, float z, double t_ms);
};
