// moeflash-core-test: runs the engine service's native code path (moeflash-core + the lazy OpenCL loader, the code
// libmoeflash_jni.so wraps) from a shell, so it can be checked on the phone without installing the app.
// Same calls as EngineHost -> NativeEngine: moeflash_opencl_load() (JNI_OnLoad), moeflash_load() (nativeLoad),
// moeflash_generate() (nativeGenerate), release_gpu() (nativeReleaseGpu).
//
//   moeflash-core-test -m MODEL [--pool MIB] [-k K] [-t N] [-c N_CTX] [--gpu auto|off] [--stage FILE]
//                      -f PROMPT_FILE [--chat] [-n N] [--jobs J] [--cache] [--release-after]
//                      [--test-fail STEP] [--test-zone C] [--test-min-tokens N] [--cancel-ms MS] [--test-guard-mem KB]
//   --cancel-ms MS: job 0 is cancelled MS ms after it starts (as EngineHost.cancelJob: e->cancel from another thread);
//   later jobs start with the flag cleared. Prints `metric: svc_cancel_to_end_ms`. --test-guard-mem KB: the memory
//   guard reads KB during every GPU chunk (moe_hybrid_params::test_guard_mem_kb; below 2.5 GB it stops the read).
//   -f: the file is a raw prompt (special tokens parsed, BOS added), as Request.rawPrompt; --chat: its text is one
//       user message, as Request.messages. Greedy (temperature 0).
//   --jobs J: the same request J times on the one engine, as successive service jobs (--cache: cachePrompt). A failed
//       job prints `job k: error: ...` and the next one runs, as EngineHost does (onError, service stays up).
//   --release-after: release_gpu() after each job (onTrimMemory).
//   --trim-newline: drop one trailing newline of the file, as llama.cpp's -f does (same tokens as llama-moe-session
//       -f FILE; the service itself sends the text as it gets it).
//   Test hooks (never set by the JNI layer): --test-fail = moe_hybrid_params::test_fail (5: conversation lost, -4),
//   --test-zone = a fixed GPU zone source (hosts without one, e.g. the Mac with --stage host), --test-min-tokens =
//   policy.min_tokens.
//   --kv-q8: chat state (KV cache) as q8_0 with flash attention (moeflash_load_args::kv_q8).
//   --msgs: the files hold chat messages, each started by a line "### user", "### assistant" or "### system".
//   --then FILE (repeatable): job j >= 1 sends the j-th such file instead of -f (--jobs defaults to 1 + their count).
//   --fresh-last: afterwards the last job's request again on an empty context memory (cache off), as the reference
//       for the cached run: prints `metric: fresh_same_ids=K` (leading generated ids equal), `fresh_ids=N`.
//   --expect-trim: exit code 3 unless the last job cut a run out of the context memory in place and read only the
//       tokens after the kept ones (in-place trimming, moeflash_plan_reuse).
//   --selftest-plan: unit test of moeflash_plan_reuse (no model needed); exit code 0 = pass.
// Output: answer text on stdout; on stderr llama-style timing lines, `moe_tok: i= id=` per generated id and
// `metric: name=value` lines (bench/run.py parser llama-cli; job k > 0 as `metric: j<k>_name=value`).

#include "moeflash-core.h"
#include "opencl-loader.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

// "### role" lines start messages
static std::vector<std::pair<std::string, std::string>> parse_msgs(const std::string & text) {
    std::vector<std::pair<std::string, std::string>> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("### ", 0) == 0) {
            if (!out.empty() && !out.back().second.empty() && out.back().second.back() == '\n') { out.back().second.pop_back(); }
            out.emplace_back(line.substr(4), "");
        } else if (!out.empty()) {
            out.back().second += line + "\n";
        }
    }
    if (!out.empty() && !out.back().second.empty() && out.back().second.back() == '\n') { out.back().second.pop_back(); }
    return out;
}

static int selftest_plan() {
    int fail = 0;
    auto check = [&](const char * name, const std::vector<llama_token> & c, const std::vector<llama_token> & p, size_t min_suffix,
                     size_t want_prefix, size_t want_removed, size_t want_suffix) {
        const moeflash_reuse_plan r = moeflash_plan_reuse(c, p, min_suffix);
        const bool ok = r.n_prefix == want_prefix && r.n_removed == want_removed && r.n_suffix == want_suffix;
        fprintf(stderr, "plan %-22s prefix %zu cut %zu suffix %zu %s\n", name, r.n_prefix, r.n_removed, r.n_suffix, ok ? "ok" : "FAIL");
        fail += !ok;
    };
    auto seq = [](int a, int b) { std::vector<llama_token> v; for (int i = a; i < b; i++) { v.push_back(i); } return v; };
    auto cat = [](std::vector<llama_token> a, const std::vector<llama_token> & b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    const auto open = seq(0, 10), dropped = seq(100, 150), kept = seq(200, 300), fresh = seq(500, 520);
    check("empty cache", {}, cat(open, fresh), 8, 0, 0, 0);
    check("prefix extension", cat(open, kept), cat(cat(open, kept), fresh), 8, 110, 0, 0);
    check("same prompt", cat(open, kept), cat(open, kept), 8, 109, 0, 0);           // the last token is read again
    check("regenerate", cat(cat(open, kept), fresh), cat(open, kept), 8, 109, 0, 0); // shorter prompt: prefix only
    check("trim + new", cat(cat(open, dropped), kept), cat(cat(open, kept), fresh), 8, 10, 50, 100);
    check("trim, answer after", cat(cat(cat(open, dropped), kept), seq(600, 640)), cat(cat(open, kept), fresh), 8, 10, 50, 100);
    check("trim, nothing new", cat(cat(open, dropped), kept), cat(open, kept), 8, 10, 50, 99); // last token read again
    check("suffix too short", cat(cat(open, dropped), seq(200, 205)), cat(cat(open, seq(200, 205)), fresh), 8, 10, 0, 0);
    check("no shared prefix", cat(dropped, kept), cat(kept, fresh), 8, 0, 0, 0);
    check("edit (no cut)", cat(open, kept), cat(cat(open, seq(700, 720)), kept), 8, 10, 0, 0);
    // repeated tokens: the longest suffix and the shortest cut
    check("repeats", cat(cat(open, std::vector<llama_token>(5, 8)), std::vector<llama_token>(40, 7)),
          cat(cat(open, std::vector<llama_token>(30, 7)), fresh), 8, 10, 5, 30);
    return fail ? 1 : 0;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char ** argv) {
    const auto t_main = std::chrono::steady_clock::now();
    moeflash_load_args la;
    la.gpu = MOE_HYBRID_GPU_AUTO;
    std::string prompt_file;
    bool chat = false, release_after = false, cache = false, trim_nl = false, msgs = false, fresh_last = false, expect_trim = false;
    std::vector<std::string> then_files;
    int  n_predict = 64, jobs = 1, cancel_ms = -1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if      (a == "-m" && has)       { la.path = argv[++i]; }
        else if (a == "--pool" && has)   { la.pool_mib = atoi(argv[++i]); }
        else if (a == "-k" && has)       { la.k = atoi(argv[++i]); }
        else if (a == "-t" && has)       { la.threads = atoi(argv[++i]); }
        else if (a == "-c" && has)       { la.n_ctx = atoi(argv[++i]); }
        else if (a == "--gpu" && has)    { const std::string g = argv[++i]; la.gpu = g == "off" ? MOE_HYBRID_GPU_OFF : MOE_HYBRID_GPU_AUTO; }
        else if (a == "--stage" && has)  { la.stage_path = argv[++i]; }
        else if (a == "-f" && has)       { prompt_file = argv[++i]; }
        else if (a == "-n" && has)       { n_predict = atoi(argv[++i]); }
        else if (a == "--chat")          { chat = true; }
        else if (a == "--release-after") { release_after = true; }
        else if (a == "--cache")         { cache = true; }
        else if (a == "--trim-newline")  { trim_nl = true; }
        else if (a == "--jobs" && has)   { jobs = atoi(argv[++i]); }
        else if (a == "--test-fail" && has)       { la.test_fail = atoi(argv[++i]); }
        else if (a == "--test-zone" && has)       { la.test_zone_c = (float) atof(argv[++i]); }
        else if (a == "--test-min-tokens" && has) { la.test_min_tokens = atoi(argv[++i]); }
        else if (a == "--cancel-ms" && has)       { cancel_ms = atoi(argv[++i]); }
        else if (a == "--test-guard-mem" && has)  { la.test_guard_mem_kb = atoll(argv[++i]); }
        else if (a == "--kv-q8")         { la.kv_q8 = true; }
        else if (a == "--msgs")          { msgs = true; }
        else if (a == "--then" && has)   { then_files.push_back(argv[++i]); }
        else if (a == "--fresh-last")    { fresh_last = true; }
        else if (a == "--expect-trim")   { expect_trim = true; }
        else if (a == "--selftest-plan") { return selftest_plan(); }
        else { fprintf(stderr, "error: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (la.path.empty() || prompt_file.empty()) {
        fprintf(stderr, "usage: %s -m MODEL -f PROMPT_FILE [--pool MIB] [-k K] [-t N] [-c N_CTX] [--gpu auto|off] [--stage FILE] [--chat] [-n N] [--release-after]\n", argv[0]);
        return 2;
    }
    auto read_file = [&](const std::string & path, std::string & text) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { fprintf(stderr, "error: cannot read %s\n", path.c_str()); return false; }
        std::stringstream ss;
        ss << in.rdbuf();
        text = ss.str();
        if (trim_nl && !text.empty() && text.back() == '\n') { text.pop_back(); }
        return true;
    };
    std::vector<std::string> texts(1);
    if (!read_file(prompt_file, texts[0])) { return 1; }
    for (const auto & f : then_files) {
        texts.emplace_back();
        if (!read_file(f, texts.back())) { return 1; }
    }
    if (!then_files.empty() && jobs == 1) { jobs = (int) texts.size(); }

    char msg[512];
    const int cl = moeflash_opencl_load(msg, sizeof(msg));
    fprintf(stderr, "moeflash-core-test: %s\n", msg);

    std::unique_ptr<moeflash_engine> e;
    const auto t_load = std::chrono::steady_clock::now();
    try {
        e = moeflash_load(la);
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: load: %s\n", ex.what());
        return 1;
    }
    const double load_ms = ms_since(t_load);
    fprintf(stderr, "moeflash-core-test: GPU prompt: %s\n", moeflash_gpu_status(e.get()).c_str());

    auto make_args = [&](const std::string & text) {
        moeflash_gen_args ga;
        if (msgs) {
            ga.messages = parse_msgs(text);
        } else if (chat) {
            ga.messages.emplace_back("user", text);
        } else {
            ga.raw        = true;
            ga.raw_prompt = text;
        }
        ga.max_tokens   = n_predict;
        ga.temperature  = 0;
        ga.cache_prompt = cache;
        return ga;
    };
    int n_fail = 0;
    std::vector<llama_token> last_ids;
    double last_out[MOEFLASH_GEN_N] = {0};
    const int n_runs = jobs + (fresh_last ? 1 : 0);
    for (int j = 0; j < n_runs; j++) {
        const bool fresh = j == jobs;
        moeflash_gen_args ga = make_args(texts[std::min(fresh ? jobs - 1 : j, (int) texts.size() - 1)]);
        if (fresh) {
            ga.cache_prompt = false; // empty context memory: the reference for the cached run
        }
        const std::string pre = fresh ? "fresh_" : j == 0 ? "" : "j" + std::to_string(j) + "_";
        std::vector<llama_token> ids;
        int    n_id = 0;
        double first_ms = -1, ttft_ms = -1;
        const auto t_job = std::chrono::steady_clock::now();
        moeflash_sink sk;
        sk.on_token   = [](const std::string & s) { fputs(s.c_str(), stdout); fflush(stdout); return true; };
        sk.on_thought = [](const std::string &) { return true; };
        sk.on_id      = [&](llama_token id) {
            if (n_id == 0) { first_ms = ms_since(t_job); ttft_ms = ms_since(t_main); }
            fprintf(stderr, "moe_tok: %si=%d id=%d\n", pre.c_str(), n_id++, id);
            ids.push_back(id);
        };
        double o[MOEFLASH_GEN_N];
        e->cancel.store(false);
        std::atomic<bool> job_done{false};
        std::chrono::steady_clock::time_point t_cancel{};
        std::thread canceller;
        if (j == 0 && cancel_ms >= 0) {
            canceller = std::thread([&] {
                const auto until = t_job + std::chrono::milliseconds(cancel_ms);
                while (!job_done.load() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
                if (job_done.load()) { return; }
                t_cancel = std::chrono::steady_clock::now();
                e->cancel.store(true);
                fprintf(stderr, "moeflash-core-test: job 0 cancelled at %.1f ms\n", ms_since(t_job));
            });
        }
        auto join_canceller = [&] {
            job_done.store(true);
            if (canceller.joinable()) { canceller.join(); }
            if (t_cancel != std::chrono::steady_clock::time_point{}) {
                fprintf(stderr, "metric: %ssvc_cancel_to_end_ms=%.1f\n", pre.c_str(), ms_since(t_cancel));
            }
        };
        try {
            moeflash_generate(e.get(), ga, sk, o);
            join_canceller();
        } catch (const std::exception & ex) {
            join_canceller();
            fprintf(stderr, "job %d: error: generate: %s (GPU prompt now: %s)\n", j, ex.what(), moeflash_gpu_status(e.get()).c_str());
            fprintf(stderr, "metric: %ssvc_error=1\n", pre.c_str());
            n_fail++;
            continue;
        }
        fputc('\n', stdout);
        if (release_after && e->S) {
            e->S->release_gpu();
            fprintf(stderr, "moeflash-core-test: release_gpu() called after job %d\n", j);
        }
        double st[7];
        moeflash_engine_stats(e.get(), st);

        // the same numbers EngineHost puts into GenStats and its "job done" / "prompt:" log lines
        fprintf(stderr, "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                o[2], (int) o[1], o[1] > 0 ? o[2] / o[1] : 0.0, o[2] > 0 ? o[1] * 1000.0 / o[2] : 0.0);
        fprintf(stderr, "       eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                o[4], (int) o[3], o[3] > 0 ? o[4] / o[3] : 0.0, o[4] > 0 ? o[3] * 1000.0 / o[4] : 0.0);
        auto M = [&](const char * name, const char * fmt, double v) {
            fprintf(stderr, "metric: %s%s=", pre.c_str(), name);
            fprintf(stderr, fmt, v);
            fputc('\n', stderr);
        };
        fprintf(stderr, "metric: %ssvc_route=%s\n", pre.c_str(), o[10] > 0 ? "gpu" : "cpu");
        fprintf(stderr, "metric: %ssvc_why=%s\n", pre.c_str(), e->last_why.empty() ? "-" : e->last_why.c_str());
        M("svc_gpu_rows", "%.0f", o[11]);
        M("svc_ubatch", "%.0f", o[12]);
        M("svc_heat_stop", "%.0f", o[13]);
        M("svc_fell_back", "%.0f", o[14]);
        M("svc_heat_max_c", "%.1f", o[15]);
        M("svc_gpu_temp_c", "%.1f", o[16]);
        M("svc_threshold", "%.0f", o[17]);
        M("svc_stop_reason", "%.0f", o[6]);
        M("svc_pool_hit", "%.4f", o[7] + o[8] > 0 ? o[7] / (o[7] + o[8]) : -1.0);
        M("svc_slots_per_layer", "%.0f", st[5]);
        M("n_prompt", "%.0f", o[0]);
        M("svc_n_prompt_eval", "%.0f", o[1]);
        M("n_gen", "%.0f", o[5]);
        M("prompt_tps", "%.2f", o[2] > 0 ? o[1] * 1000.0 / o[2] : 0.0);
        M("decode_tps", "%.2f", o[4] > 0 ? o[3] * 1000.0 / o[4] : 0.0);
        M("svc_first_token_ms", "%.1f", first_ms);
        M("ttft_ms", "%.1f", ttft_ms); // from main(), load included (as hyb_ttft_ms)
        M("svc_job_ms", "%.1f", ms_since(t_job));
        M("svc_kept", "%.0f", o[18]);
        M("svc_cut", "%.0f", o[19]);
        if (fresh) {
            size_t same = 0;
            while (same < ids.size() && same < last_ids.size() && ids[same] == last_ids[same]) { same++; }
            fprintf(stderr, "metric: fresh_same_ids=%zu\nmetric: fresh_ids=%zu\n", same, std::min(ids.size(), last_ids.size()));
        } else {
            last_ids = ids;
            for (int i = 0; i < MOEFLASH_GEN_N; i++) { last_out[i] = o[i]; }
        }
    }
    int rc_trim = 0;
    if (expect_trim) {
        const bool ok = last_out[19] > 0 && last_out[1] == last_out[0] - last_out[18];
        fprintf(stderr, "moeflash-core-test: expect-trim: %s (prompt %.0f, kept %.0f, cut %.0f, read %.0f)\n", ok ? "ok" : "FAILED",
                last_out[0], last_out[18], last_out[19], last_out[1]);
        rc_trim = ok ? 0 : 3;
    }
    fprintf(stderr, "metric: svc_opencl_loaded=%d\n", cl);
    fprintf(stderr, "metric: svc_load_ms=%.1f\n", load_ms);
    fprintf(stderr, "metric: svc_jobs_failed=%d\n", n_fail);
    fprintf(stderr, "metric: svc_total_ms=%.1f\n", ms_since(t_main));
    e.reset();
    return n_fail == n_runs ? 1 : rc_trim;
}
