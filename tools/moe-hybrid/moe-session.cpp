// llama-moe-session: command-line driver of the hybrid session (engine/moe-flash/moe-hybrid.h): long prompt chunks on
// the GPU, decode on the CPU engine, one process, more than one chunk per process. The routing, the fallback and the
// hand-offs are the session's; this tool tokenizes, samples and prints timings.
// (tools/moe-hybrid/moe-hybrid.cpp, llama-moe-hybrid, is the older one-prompt driver with its own hand-off code.)
//
// Options of this tool (all others are llama-completion's; use -no-cnv -f FILE):
//   --hybrid-stage FILE   GPU-layout expert file ("host" = the engine's host test device). Default: $MOE_FLASH_GPU_STAGE.
//                         Without one the GPU is not used.
//   --hybrid-gpu auto|on|off
//         auto (default): the policy decides per chunk (length, GPU temperature, memory); any GPU failure falls back to the CPU.
//         on:   as auto, but the tool exits with an error when the GPU side is not available at start.
//         off:  CPU only.
//   --hybrid-min-tokens N chunks with N or more new tokens go to the GPU (default: the cost model, moe-hybrid-policy.h)
//   --hybrid-ub N         ubatch rows of the GPU context (default: the policy's, 512 at every zone)
//   --hybrid-temp C       GPU zone temperature for the routing (default: read from /sys/class/thermal). The heat stop
//                         during a GPU chunk still reads the real zone (sysfs / test source) when it is readable
//   --hybrid-ngl N        GPU layers of model G (default 99)
//   --hybrid-sets N       staging sets (default 1)
//   --hybrid-preload      start loading model G at once, next to the decode model (for a first chunk known to be long)
//   --hybrid-keep-g N     model G after a GPU chunk: -1 memory rule (default), 0 freed, 1 kept
//   --hybrid-then FILE    after the first -n tokens: append FILE's text as a further chunk and generate -n tokens again
//                         (may be given several times: a conversation with more than one long chunk)
//   --hybrid-pause-ms N   wait N ms before each chunk after the first (the time a user takes to answer; the GPU zone
//                         cools meanwhile). Not counted in any chunk's timings
//   --hybrid-same-split   CPU route reads a chunk in the GPU route's batches (all but the last token, then the last one)
//   --hybrid-no-sum       accept an expert file without an integrity block
//   --hybrid-fail N       test: make the GPU path fail at step N (1 model G, 2 context, 3 a prompt batch, 4 state out,
//                         5 state into the decode context: conversation lost, exit 1)
//   --hybrid-fail-chunk K test: apply --hybrid-fail from chunk K on (default 0)
//   --hybrid-mem KB       test: MemAvailable value the policy sees
//   --hybrid-heat-stop C  stop a GPU chunk when the GPU zone reaches C (default and maximum: the policy's 95 C;
//                         only a lower value is accepted)
//   --hybrid-test-zone C        test: GPU zone source (gpu_temp_fn) that reads C (where sysfs has no zone: the Mac)
//   --hybrid-test-hot-call N    test: that source (30 C without --hybrid-test-zone) reads 101 C from its N-th call in
//                               each chunk on (call 1 = the routing decision, call k+1 = after GPU ubatch k)
//   --hybrid-test-hot-c C       test: the hot value of that source (default 101)
//   --hybrid-test-zone-seq A,B,..  test: that source reads A at call 1, B at call 2, ... in each chunk (the last value
//                               repeats); overrides --hybrid-test-zone / -hot-call
//   --hybrid-heat-sample-ms N   zone readings during a GPU chunk every N ms (policy default 100; 0 = boundaries only;
//                               -1 = test: one reading per CPU graph node of the GPU context, fixed call numbers)
//   --hybrid-heat-k N           the heat stop needs N readings >= the limit within --hybrid-heat-window-ms (policy
//                               default 2, also the maximum; 1 = any single reading)
//   --hybrid-heat-window-ms N   that window (policy default 1000, also the minimum: only a longer window is accepted)
//   --hybrid-heat-gap-ms N      a reading >= the limit counts only N ms or more after the last one counted (policy
//                               default 50, also the maximum: one spike seen by a boundary and a sampler reading)
//   --hybrid-first-ub N         rows of the first GPU ubatch of a chunk when the GPU ubatch is larger (policy default
//                               512; 0 = off)
//   --hybrid-heat-predict       also stop by the predictive rule (policy.heat_predict; off by default)
//   --hybrid-force-ids FILE     teacher forcing: generated token i (all chunks) is the i-th id of FILE (whitespace
//                               separated) instead of the sampled one; the top-5 logits and sampled ids are printed as
//                               usual, plus `moe_force: i= sampled= forced=` (ids of a reference run, to compare logits).
//                               An item that is not an integer, or an id outside the model's vocabulary: error, exit 2
//   --hybrid-test-release-us N  test: a second thread calls release_gpu() every N us for the whole run
//   --hybrid-test-cancel-call N test: the test zone source calls set_cancel(true) at its N-th call in each chunk (needs
//                               --hybrid-test-zone or -seq; with --hybrid-heat-sample-ms -1 the call numbers are fixed)
//   --hybrid-test-guard-mem KB  test: MemAvailable the memory guard reads during GPU chunks, from chunk
//                               --hybrid-test-guard-chunk K on (default 0)
//   --hybrid-test-resume        after a stop (ingest() -7): set_cancel(false), guard reading back to normal, and
//                               ingest() the chunk's unread tokens once more (rows kept by the stop are not read
//                               again). Without it a stop ends the tool with exit 1
// Environment: MOE_HYBRID_TOKEN_MS=1 prints the time of every decode step. MOE_LOG_TOPK=n prints the top-5 logits of
// the first n generated tokens and every sampled id (same lines as llama-completion with patch 0021).
//
// Output: generated text on stdout; llama-style perf lines and `metric: hyb_*` lines on stderr (per chunk
// `hyb_c<k>_*`; chunk 0 also under the names llama-moe-hybrid printed).

#include "arg.h"
#include "common.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"

#include "moe-hybrid.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>

static int64_t g_t0 = 0;
static double ms_since(int64_t t) { return (ggml_time_us() - t) / 1000.0; }

static long status_kb(const char * key) {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) {
        return -1;
    }
    char line[256];
    long res = -1;
    const size_t n = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, n) == 0) {
            res = atol(line + n);
            break;
        }
    }
    fclose(f);
    return res;
}

static double peak_rss_mib() {
    if (const long hwm = status_kb("VmHWM:"); hwm >= 0) {
        return hwm / 1024.0;
    }
    rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / 1048576.0;
#else
    return ru.ru_maxrss / 1024.0;
#endif
}

// MemAvailable minimum per phase, sampled every 100 ms (Linux / Android only)
struct mem_watch {
    std::atomic<long long> min_kb{-1};
    std::atomic<bool> stop{false};
    std::thread       th;
    void start() {
        if (moe_hybrid_mem_avail_kb() < 0) {
            return;
        }
        th = std::thread([this] {
            while (!stop.load()) {
                const long long v = moe_hybrid_mem_avail_kb();
                long long cur = min_kb.load();
                while (v >= 0 && (cur < 0 || v < cur) && !min_kb.compare_exchange_weak(cur, v)) {
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }
    // the minimum since the last call
    long long take() {
        const long long now = moe_hybrid_mem_avail_kb();
        long long v = min_kb.exchange(now);
        return v < 0 || (now >= 0 && now < v) ? now : v;
    }
    ~mem_watch() {
        stop = true;
        if (th.joinable()) {
            th.join();
        }
    }
};

// thread pools as common_init_from_params() attaches them: one per context, freed after the context
struct pools {
    const common_params * params = nullptr;
    std::map<llama_context *, std::unique_ptr<common_threadpools>> m;
    static void hook(llama_context * ctx, bool created, bool, void * ud) {
        pools & P = *(pools *) ud;
        if (created) {
            auto tp = std::make_unique<common_threadpools>();
            tp->init(ctx, *P.params);
            P.m[ctx] = std::move(tp);
        } else {
            P.m.erase(ctx);
        }
    }
};

int main(int argc, char ** argv) {
    ggml_time_init();
    g_t0 = ggml_time_us();

    std::string stage = getenv("MOE_FLASH_GPU_STAGE") ? getenv("MOE_FLASH_GPU_STAGE") : "";
    std::string gpu = "auto";
    std::vector<std::string> then_files;
    int   hyb_ub = 0, hyb_ngl = 99, hyb_sets = 1, min_tokens = 0, keep_g = -1, fail = 0, fail_chunk = 0;
    long long test_mem = -2;
    long  rel_us = -1;
    int   hot_call = 0, cancel_call = 0, guard_chunk = 0;
    long long guard_mem = -2;
    bool  resume = false;
    float test_zone = -1000, test_hot_c = 101.0f, heat_stop = -1000;
    int   heat_sample_ms = -1000, first_ub = -1, pause_ms = 0, heat_k = 0, heat_win = 0, heat_gap = -1;
    std::vector<float> zone_seq;
    std::vector<long long>   force_ids_raw; // checked against the vocabulary once the model is loaded
    std::vector<llama_token> force_ids;
    float temp = -1000;
    bool  preload = false, same_split = false, no_sum = false, heat_predict = false;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if      (a == "--hybrid-stage" && has)      { stage = argv[++i]; }
        else if (a == "--hybrid-ub" && has)         { hyb_ub = atoi(argv[++i]); }
        else if (a == "--hybrid-ngl" && has)        { hyb_ngl = atoi(argv[++i]); }
        else if (a == "--hybrid-sets" && has)       { hyb_sets = atoi(argv[++i]); }
        else if (a == "--hybrid-gpu" && has)        { gpu = argv[++i]; }
        else if (a == "--hybrid-min-tokens" && has) { min_tokens = atoi(argv[++i]); }
        else if (a == "--hybrid-temp" && has)       { temp = (float) atof(argv[++i]); }
        else if (a == "--hybrid-keep-g" && has)     { keep_g = atoi(argv[++i]); }
        else if (a == "--hybrid-then" && has)       { then_files.push_back(argv[++i]); }
        else if (a == "--hybrid-fail" && has)       { fail = atoi(argv[++i]); }
        else if (a == "--hybrid-fail-chunk" && has) { fail_chunk = atoi(argv[++i]); }
        else if (a == "--hybrid-mem" && has)        { test_mem = atoll(argv[++i]); }
        else if (a == "--hybrid-test-release-us" && has) { rel_us = atol(argv[++i]); }
        else if (a == "--hybrid-test-hot-call" && has)   { hot_call = atoi(argv[++i]); }
        else if (a == "--hybrid-test-zone" && has)       { test_zone = (float) atof(argv[++i]); }
        else if (a == "--hybrid-test-hot-c" && has)      { test_hot_c = (float) atof(argv[++i]); }
        else if (a == "--hybrid-heat-stop" && has)       { heat_stop = (float) atof(argv[++i]); }
        else if (a == "--hybrid-heat-sample-ms" && has)  { heat_sample_ms = atoi(argv[++i]); }
        else if (a == "--hybrid-first-ub" && has)        { first_ub = atoi(argv[++i]); }
        else if (a == "--hybrid-force-ids" && has)       {
            std::ifstream in(argv[++i]);
            if (!in) { fprintf(stderr, "error: --hybrid-force-ids: cannot read %s\n", argv[i]); return 2; }
            long long v;
            while (in >> v) { force_ids_raw.push_back(v); }
            if (!in.eof()) { // stopped at something that is not an integer
                fprintf(stderr, "error: --hybrid-force-ids: item %zu of %s is not an integer id\n", force_ids_raw.size(), argv[i]);
                return 2;
            }
            if (force_ids_raw.empty()) { fprintf(stderr, "error: no ids in %s\n", argv[i]); return 2; }
        }
        else if (a == "--hybrid-heat-k" && has)          { heat_k = atoi(argv[++i]); }
        else if (a == "--hybrid-heat-window-ms" && has)  { heat_win = atoi(argv[++i]); }
        else if (a == "--hybrid-heat-gap-ms" && has)     { heat_gap = atoi(argv[++i]); }
        else if (a == "--hybrid-pause-ms" && has)        { pause_ms = atoi(argv[++i]); }
        else if (a == "--hybrid-test-zone-seq" && has)   {
            std::stringstream ss(argv[++i]);
            std::string v;
            while (std::getline(ss, v, ',')) { zone_seq.push_back((float) atof(v.c_str())); }
        }
        else if (a == "--hybrid-test-cancel-call" && has) { cancel_call = atoi(argv[++i]); }
        else if (a == "--hybrid-test-guard-mem" && has)   { guard_mem = atoll(argv[++i]); }
        else if (a == "--hybrid-test-guard-chunk" && has) { guard_chunk = atoi(argv[++i]); }
        else if (a == "--hybrid-test-resume")       { resume = true; }
        else if (a == "--hybrid-preload")           { preload = true; }
        else if (a == "--hybrid-heat-predict")      { heat_predict = true; }
        else if (a == "--hybrid-same-split")        { same_split = true; }
        else if (a == "--hybrid-no-sum")            { no_sum = true; }
        else                                        { args.push_back(argv[i]); }
    }
    if (gpu != "auto" && gpu != "on" && gpu != "off") {
        fprintf(stderr, "error: --hybrid-gpu must be auto, on or off\n");
        return 2;
    }
    if (heat_stop > -500 && heat_stop > moe_hybrid_policy().temp_gpu_stop_c) {
        fprintf(stderr, "error: --hybrid-heat-stop %.1f is above the default %.1f C: it may only lower the limit\n",
                heat_stop, moe_hybrid_policy().temp_gpu_stop_c);
        return 2;
    }
    if (heat_win > 0 && heat_win < moe_hybrid_policy().heat_stop_window_ms) {
        fprintf(stderr, "error: --hybrid-heat-window-ms %d is below the default %d ms: it may only make the stop stricter\n",
                heat_win, moe_hybrid_policy().heat_stop_window_ms);
        return 2;
    }
    if (heat_gap > moe_hybrid_policy().heat_stop_gap_ms) {
        fprintf(stderr, "error: --hybrid-heat-gap-ms %d is above the default %d ms: it may only make the stop stricter\n",
                heat_gap, moe_hybrid_policy().heat_stop_gap_ms);
        return 2;
    }

    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    const int topk_n = getenv("MOE_LOG_TOPK") ? atoi(getenv("MOE_LOG_TOPK")) : 0;

    mem_watch mw;
    mw.start();
    const long long mem_start_kb = moe_hybrid_mem_avail_kb();

    pools tp;
    tp.params = &params;
    moe_hybrid_params hp;
    hp.model_path  = params.model.path;
    hp.mparams     = common_model_params_to_llama(params);
    hp.cparams     = common_context_params_to_llama(params);
    hp.gpu         = gpu == "off" ? MOE_HYBRID_GPU_OFF : gpu == "on" ? MOE_HYBRID_GPU_ON : MOE_HYBRID_GPU_AUTO;
    hp.stage_path  = stage;
    hp.require_sum = !no_sum;
    hp.gpu_ngl     = hyb_ngl;
    hp.gpu_sets    = hyb_sets;
    hp.gpu_ubatch  = hyb_ub;
    hp.keep_gpu_model = keep_g;
    hp.preload_gpu = preload ? 2 : 0;
    hp.policy.min_tokens = min_tokens;
    if (heat_stop > -500) {
        hp.policy.temp_gpu_stop_c = heat_stop;
    }
    if (heat_sample_ms > -1000) {
        hp.policy.heat_sample_ms = heat_sample_ms;
    }
    hp.policy.heat_predict = heat_predict;
    if (heat_k > 0) {
        hp.policy.heat_stop_k = heat_k;
    }
    if (heat_win > 0) {
        hp.policy.heat_stop_window_ms = heat_win;
    }
    if (heat_gap >= 0) {
        hp.policy.heat_stop_gap_ms = heat_gap;
    }
    if (first_ub >= 0) {
        hp.policy.ubatch_first = first_ub;
    }
    if (min_tokens > 0 && min_tokens < hp.policy.min_rows) {
        hp.policy.min_rows = min_tokens;
    }
    hp.gpu_temp_c        = temp;
    hp.cpu_same_split    = same_split;
    hp.test_fail         = fail_chunk == 0 ? fail : 0;
    hp.test_mem_avail_kb = test_mem;
    hp.test_guard_mem_kb = guard_chunk == 0 ? guard_mem : -2;
    struct hot_src {
        int after = 0; // 0: never hot
        float base = 30.0f, hot = 101.0f;
        std::atomic<int> calls{0};
        std::vector<float> seq;
        int cancel_at = 0;                            // test: set_cancel(true) at this call
        std::atomic<moe_hybrid_session *> S{nullptr};
        static float fn(void * u) {
            hot_src * h = (hot_src *) u;
            const int c = ++h->calls;
            if (h->cancel_at > 0 && c == h->cancel_at && h->S.load()) {
                h->S.load()->set_cancel(true);
            }
            if (!h->seq.empty()) {
                return h->seq[std::min((size_t) c, h->seq.size()) - 1];
            }
            return h->after > 0 && c >= h->after ? h->hot : h->base;
        }
    } hot;
    hot.after = hot_call;
    hot.hot   = test_hot_c;
    hot.seq   = zone_seq;
    hot.cancel_at = cancel_call;
    if (test_zone > -500) {
        hot.base = test_zone;
    }
    if (hot_call > 0 || test_zone > -500 || !zone_seq.empty()) {
        hp.gpu_temp_fn        = hot_src::fn;
        hp.gpu_temp_user_data = &hot;
    }
    hp.ctx_hook           = pools::hook;
    hp.ctx_hook_user_data = &tp;

    int64_t t = ggml_time_us();
    std::string err;
    std::unique_ptr<moe_hybrid_session> S = moe_hybrid_session::create(hp, &err);
    if (!S) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = ms_since(t);
    hot.S = S.get();
    // test: release_gpu() from another thread (as Android's onTrimMemory would) while the chunks run
    struct releaser {
        std::atomic<bool> stop{false};
        std::atomic<long> calls{0};
        std::thread       th;
        void join() { stop = true; if (th.joinable()) { th.join(); } }
        ~releaser() { join(); }
    } rel; // declared after S: joined before S is destroyed
    if (rel_us >= 0) {
        moe_hybrid_session * sp = S.get();
        rel.th = std::thread([&rel, sp, rel_us] {
            while (!rel.stop) {
                sp->release_gpu();
                rel.calls++;
                std::this_thread::sleep_for(std::chrono::microseconds(rel_us));
            }
        });
    }
    const llama_vocab * vocab = llama_model_get_vocab(S->model());
    for (size_t i = 0; i < force_ids_raw.size(); ++i) {
        const int n_vocab = llama_vocab_n_tokens(vocab);
        if (force_ids_raw[i] < 0 || force_ids_raw[i] >= n_vocab) {
            fprintf(stderr, "error: --hybrid-force-ids: id %lld (item %zu) is outside the vocabulary of %d tokens (0..%d)\n",
                    force_ids_raw[i], i, n_vocab, n_vocab - 1);
            return 2;
        }
        force_ids.push_back((llama_token) force_ids_raw[i]);
    }
    std::string gpu_why;
    const bool gpu_avail = S->gpu_available(&gpu_why);
    fprintf(stderr, "hybrid: GPU prompt path %s%s%s\n", gpu_avail ? "available" : "not available (", gpu_avail ? "" : gpu_why.c_str(), gpu_avail ? "" : ")");

    // the chunks: the prompt, then each --hybrid-then file
    std::vector<std::vector<llama_token>> chunks;
    chunks.push_back(common_tokenize(vocab, params.prompt, true, true));
    for (const auto & f : then_files) {
        std::ifstream in(f, std::ios::binary);
        if (!in) {
            fprintf(stderr, "error: cannot read %s\n", f.c_str());
            return 1;
        }
        std::stringstream ss;
        ss << in.rdbuf();
        chunks.push_back(common_tokenize(vocab, ss.str(), false, true));
    }
    const int n_ctx = (int) hp.cparams.n_ctx;
    const int n_predict = std::max(0, params.n_predict);
    {
        int need = 0;
        for (const auto & c : chunks) {
            need += (int) c.size() + n_predict;
        }
        if (chunks[0].empty() || (n_ctx > 0 && need > n_ctx)) {
            fprintf(stderr, "error: %d tokens (chunks + generated) do not fit the context of %d\n", need, n_ctx);
            return 1;
        }
    }

    common_sampler * smpl = common_sampler_init(S->model(), params.sampling);
    std::vector<int64_t> t_tok; // time each token was sampled (all chunks)
    int n_gen_all = 0;
    double ttft_ms = 0;
    long long mem_min_all = -1;
    auto mem_min = [&](long long v) {
        if (v >= 0 && (mem_min_all < 0 || v < mem_min_all)) {
            mem_min_all = v;
        }
        return v;
    };
    mem_min(mw.take());

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const std::vector<llama_token> & tok = chunks[ci];
        const int n = (int) tok.size();
        if (n == 0) {
            continue;
        }
        if (fail != 0 && (int) ci == fail_chunk) {
            S->test_set_fail(fail);
        }
        if (ci > 0 && pause_ms > 0) {
            fprintf(stderr, "moe-session: pause %d ms before chunk %zu\n", pause_ms, ci);
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
        }
        if (guard_chunk > 0 && (int) ci == guard_chunk) {
            S->test_set_guard_mem(guard_mem);
        }
        hot.calls = 0;
        const int64_t t_chunk = ggml_time_us();
        const int past0 = S->n_past();
        int rc = S->ingest(tok.data(), n, true, temp);
        if (rc == -7) {
            const int kept = S->n_past() - past0;
            fprintf(stderr, "moe-session: chunk %zu stopped (%s) after %d of %d tokens; n_past %d\n", ci, S->stats().stopped, kept, n, S->n_past());
            fprintf(stderr, "metric: hyb_c%zu_stopped=%s\nmetric: hyb_c%zu_stopped_kept=%d\n", ci, S->stats().stopped, ci, kept);
            if (!resume) {
                fprintf(stderr, "error: chunk %zu: stopped (code -7, %s); n_past %d\n", ci, S->stats().stopped, S->n_past());
                return 1;
            }
            S->set_cancel(false);
            S->test_set_guard_mem(-2);
            rc = S->ingest(tok.data() + kept, n - kept, true, temp); // the unread rest; its stats are the chunk's metrics
        }
        if (rc == -4) {
            llama_context * c = S->ctx();
            fprintf(stderr, "error: chunk %zu: conversation lost (code -4); decode context %s, n_past %d\n", ci, c ? "present" : "none", S->n_past());
            return 1;
        }
        if (rc != 0) {
            fprintf(stderr, "error: chunk %zu: prompt eval failed with code %d\n", ci, rc);
            return 1;
        }
        const double ingest_ms = ms_since(t_chunk);
        const moe_hybrid_stats st = S->stats();
        const long long mem_prompt_kb = mem_min(mw.take());
        llama_context * ctx = S->ctx();
        if (!ctx) {
            fprintf(stderr, "error: no decode context\n");
            return 1;
        }

        // ---- decode
        int n_gen = 0;
        double first_ms = 0;
        const size_t tok0 = t_tok.size();
        int n_past = S->n_past();
        common_batch b(ctx);
        while (n_gen < n_predict) {
            if (n_gen_all < topk_n) {
                const float * lg = llama_get_logits_ith(ctx, -1);
                const int nv = llama_vocab_n_tokens(vocab);
                int best[5] = { -1, -1, -1, -1, -1 };
                for (int v = 0; v < nv; v++) {
                    for (int j = 0; j < 5; j++) {
                        if (best[j] < 0 || lg[v] > lg[best[j]]) {
                            for (int m = 4; m > j; m--) { best[m] = best[m - 1]; }
                            best[j] = v;
                            break;
                        }
                    }
                }
                for (int j = 0; j < 5; j++) {
                    std::string pc = common_token_to_piece(ctx, best[j], true);
                    for (auto & ch : pc) { if (ch == '\n') { ch = ' '; } }
                    fprintf(stderr, "moe_topk: tok=%d rank=%d id=%d logit=%.6f piece='%s'\n", n_gen_all, j, best[j], lg[best[j]], pc.c_str());
                }
            }
            llama_token id = common_sampler_sample(smpl, ctx, -1);
            if (topk_n != 0) {
                fprintf(stderr, "moe_tok: i=%d id=%d\n", n_gen_all, id);
            }
            if (n_gen_all < (int) force_ids.size()) {
                fprintf(stderr, "moe_force: i=%d sampled=%d forced=%d\n", n_gen_all, id, force_ids[n_gen_all]);
                id = force_ids[n_gen_all];
            }
            common_sampler_accept(smpl, id, true);
            if (n_gen == 0) {
                first_ms = ms_since(t_chunk);
                if (ci == 0) {
                    ttft_ms = ms_since(g_t0);
                }
            }
            n_gen++;
            n_gen_all++;
            t_tok.push_back(ggml_time_us());
            if (llama_vocab_is_eog(vocab, id)) {
                break;
            }
            const std::string piece = common_token_to_piece(ctx, id, params.special);
            fputs(piece.c_str(), stdout);
            fflush(stdout);
            if (n_gen >= n_predict && ci + 1 == chunks.size()) {
                break; // the last token of the run is not evaluated
            }
            b.clear();
            b.add(id, n_past++, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
                fprintf(stderr, "error: decode failed at token %d of chunk %zu\n", n_gen, ci);
                return 1;
            }
        }
        const int    n_runs = std::max(0, n_gen - 1);
        const double dec_ms = n_runs ? (t_tok.back() - t_tok[tok0]) / 1000.0 : 0.0;
        const long long mem_dec_kb = mem_min(mw.take());
        fputc('\n', stdout);
        fflush(stdout);

        // prompt time of the chunk: the GPU read + the CPU read; the hand-offs and loads are reported on their own
        // and in *_incl (everything between the start of the chunk and its logits)
        const double read_ms = st.gpu_read_ms + st.cpu_read_ms;
        const std::string k = "hyb_c" + std::to_string(ci) + "_";
        fprintf(stderr, "\n");
        fprintf(stderr, "hybrid: chunk %zu: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                ci, read_ms, n, read_ms / n, n / read_ms * 1000.0);
        fprintf(stderr, "hybrid: chunk %zu:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                ci, dec_ms, n_runs, n_runs ? dec_ms / n_runs : 0.0, n_runs ? n_runs / dec_ms * 1000.0 : 0.0);
        auto M = [&](const char * name, double v, const char * fmt = "%.1f") {
            char buf[64];
            snprintf(buf, sizeof(buf), fmt, v);
            fprintf(stderr, "metric: %s%s=%s\n", k.c_str(), name, buf);
            if (ci == 0) {
                fprintf(stderr, "metric: hyb_%s=%s\n", name, buf); // chunk 0 also under the older names
            }
        };
        fprintf(stderr, "metric: %sroute=%s\nmetric: %swhy=%s\n", k.c_str(), st.gpu ? "gpu" : "cpu", k.c_str(), st.why);
        if (ci == 0) {
            fprintf(stderr, "metric: hyb_mode=%s\n", st.gpu ? "gpu" : "off");
        }
        M("n_prompt", n, "%.0f");
        M("n_first", st.n_gpu, "%.0f");
        M("n_cpu_prompt_tokens", n - st.n_gpu, "%.0f");
        M("fell_back", st.fell_back ? 1 : 0, "%.0f");
        M("heat_stop", st.heat_stop ? 1 : 0, "%.0f");
        M("heat_pred", st.heat_pred ? 1 : 0, "%.0f");
        M("heat_mid", st.heat_mid ? 1 : 0, "%.0f");
        M("heat_max_c", st.heat_max_c);
        M("heat_samples", st.heat_samples, "%.0f");
        M("threshold", st.threshold == INT_MAX ? -1 : st.threshold, "%.0f");
        M("first_ubatch", st.ubatch, "%.0f");
        M("gpu_temp_c", st.gpu_temp_c);
        M("memavail_decision_kb", (double) st.mem_avail_kb, "%.0f");
        M("to_gpu_ms", st.to_gpu_ms);
        M("gpu_load_ms", st.gpu_load_ms);
        M("gpu_ctx_ms", st.gpu_ctx_ms);
        M("prompt_first_ms", st.gpu_read_ms);
        M("prompt_first_tps", st.n_gpu > 0 ? st.n_gpu / st.gpu_read_ms * 1000.0 : 0.0, "%.2f");
        M("handoff_ms", st.handoff_ms);
        M("cpu_ready_ms", st.cpu_ctx_ms);
        M("tail_ms", st.cpu_read_ms);
        M("state_mib", st.state_bytes / 1048576.0);
        M("gpu_model_kept", st.gpu_model_kept ? 1 : 0, "%.0f");
        M("prompt_tps", n / read_ms * 1000.0, "%.2f");
        M("prompt_incl_handoff_tps", n / ingest_ms * 1000.0, "%.2f"); // everything of the chunk: loads, contexts, state copies
        M("ingest_ms", ingest_ms);
        M("first_token_ms", first_ms);
        M("decode_tps", n_runs ? n_runs / dec_ms * 1000.0 : 0.0, "%.2f");
        if (n_gen > 9) {
            // the decode rate without its start (the pool of a fresh CPU context is empty): runs 1-8, then the rest
            M("decode_first8_ms", (t_tok[tok0 + 8] - t_tok[tok0]) / 1000.0);
            M("decode_rest_tps", (n_gen - 9) / ((t_tok.back() - t_tok[tok0 + 8]) / 1e6), "%.2f");
        }
        M("n_gen", n_gen, "%.0f");
        M("memavail_min_prompt_kb", (double) mem_prompt_kb, "%.0f");
        M("memavail_min_decode_kb", (double) mem_dec_kb, "%.0f");
        if (getenv("MOE_HYBRID_TOKEN_MS")) {
            for (size_t i = tok0 + 1; i < t_tok.size(); ++i) {
                fprintf(stderr, "hyb_tok_ms: chunk=%zu i=%zu ms=%.1f at=%.0f\n", ci, i - tok0, (t_tok[i] - t_tok[i - 1]) / 1000.0, t_tok[i] / 1000.0);
            }
        }
    }

    rel.join();
    if (rel_us >= 0) {
        fprintf(stderr, "metric: hyb_test_release_calls=%ld\n", rel.calls.load());
    }
    const moe_hybrid_stats st = S->stats();
    const double total_ms = ms_since(g_t0);
    fprintf(stderr, "hybrid:        load time = %10.2f ms\n", load_ms);
    fprintf(stderr, "hybrid:       total time = %10.2f ms\n", total_ms);
    fprintf(stderr, "metric: hyb_clock0_ms=%.0f\n", g_t0 / 1000.0); // ggml clock at main(): hyb_tok_ms at= and model G load times minus this
    fprintf(stderr, "metric: hyb_load_ms=%.1f\n", load_ms); // decode model (model G: hyb_c*_gpu_load_ms)
    fprintf(stderr, "metric: hyb_gpu_available=%d\n", gpu_avail ? 1 : 0);
    fprintf(stderr, "metric: hyb_n_chunks=%zu\n", chunks.size());
    fprintf(stderr, "metric: hyb_n_gpu_chunks=%d\n", st.n_gpu_chunks);
    fprintf(stderr, "metric: hyb_n_fallbacks=%d\n", st.n_fallbacks);
    fprintf(stderr, "metric: hyb_n_gpu_loads=%d\n", st.n_gpu_loads);
    fprintf(stderr, "metric: hyb_n_reeval=0\n"); // no token is evaluated twice (a fallback reads the chunk once, on the CPU)
    fprintf(stderr, "metric: hyb_ttft_ms=%.1f\n", ttft_ms);
    fprintf(stderr, "metric: hyb_total_ms=%.1f\n", total_ms);
    fprintf(stderr, "metric: hyb_peak_rss_mib=%.0f\n", peak_rss_mib());
    fprintf(stderr, "metric: hyb_memavail_start_kb=%lld\n", mem_start_kb);
    fprintf(stderr, "metric: hyb_memavail_min_kb=%lld\n", mem_min_all);
    fprintf(stderr, "metric: ttft_ms=%.1f\n", ttft_ms);

    common_sampler_free(smpl);
    S.reset();
    llama_backend_free();
    return 0;
}
