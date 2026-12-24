// moeflash-core-test: runs the engine service's native code path (moeflash-core + the lazy OpenCL loader, the code
// libmoeflash_jni.so wraps) from a shell, so it can be checked on the phone without installing the app.
// Same calls as EngineHost -> NativeEngine: moeflash_opencl_load() (JNI_OnLoad), moeflash_load() (nativeLoad),
// moeflash_generate() (nativeGenerate), release_gpu() (nativeReleaseGpu).
//
//   moeflash-core-test -m MODEL [--pool MIB] [-k K] [-t N] [-c N_CTX] [--gpu auto|off] [--stage FILE] [--device cpu|npu]
//                      -f PROMPT_FILE [--chat] [-n N] [--jobs J] [--cache] [--release-after]
//                      [--test-fail STEP] [--test-zone C] [--test-min-tokens N] [--cancel-ms MS] [--test-guard-mem KB]
//   --cancel-ms MS: job 0 is cancelled MS ms after it starts (as EngineHost.cancelJob: e->cancel from another thread);
//   later jobs start with the flag cleared. Prints `metric: svc_cancel_to_end_ms`. --test-guard-mem KB: the memory
//   guard reads KB during every GPU chunk (moe_hybrid_params::test_guard_mem_kb; below 2.5 GB it stops the read).
//   -f: the file is a raw prompt (special tokens parsed, BOS added), as Request.rawPrompt; --chat: its text is one
//       user message, as Request.messages. Greedy (temperature 0).
//   --edits: instead of the jobs above, chats edited in several places and a new chat, with cachePrompt on, each reply judged against a
//       fresh read (run_edits below). -f: a plain text of about 1,900 tokens or more. Exit code 3 when a case fails.
//   --jobs J: the same request J times on the one engine, as successive service jobs (--cache: cachePrompt). A failed
//       job prints `job k: error: ...` and the next one runs, as EngineHost does (onError, service stays up).
//   --release-after: release_gpu() after each job (onTrimMemory).
//   --device npu: a dense model (--pool 0) on the Hexagon NPU (nativeLoad device 1); the DSP library libggml-htp-v*.so
//       must be next to this binary or in GGML_HEXAGON_LIBHTP_DIR. Prints `metric: svc_device=` and `svc_npu_arch=`.
//   --expect-mapped MIB: right after the load, fail (exit 1) unless at least MIB MiB of the model file are mapped in this
//       process (/proc/self/smaps). Always prints `metric: svc_load_file_mapped_mib=`, `svc_load_anon_mib=` (private memory).
//   --npu-arch: prints the DSP's Hexagon version (73) or 0, loads nothing, exits.
//   --check N: the app's NPU first-load check (EngineHost.loadChecked) with the -f text as the user message: CPU load,
//       N greedy ids, CPU scores for them, unload; NPU load, NPU scores (teacher forced: the prompt in one batch, then
//       the CPU's ids one decode step at a time). Prints one `chk:` line per position (step=prompt for the row of the
//       prompt batch, step=decode for the rest) and `metric: chk_*` (gap = NPU top logit - logit of the CPU's id;
//       rank = NPU logits above it; ties = other ids with the same NPU logit).
//       --test-allow-hmx: lets the NPU load run with HMX on (GGML_HEXAGON_NHMX=1 in the environment; wrong text on v73).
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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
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

// Edited and new chats with cachePrompt on. The sliding-window layers of Gemma keep only their latest cells, so after a cut far
// back the memory cannot be reused. Per job: how much of the prompt was read again, and how good the reply is for a fresh
// read of the same tokens: the largest gap between the fresh read's best score and its score for the word written.
static int run_edits(moeflash_engine * e, const std::string & text_file, int n_predict) {
    struct job { std::string name; int reread; size_t n_prompt; double n_read; std::vector<llama_token> all, ids; }; // reread: 1 must, 0 must not, -1 either
    typedef std::vector<std::pair<std::string, std::string>> chat;
    std::vector<job> jobs;
    std::stringstream text;
    text << std::ifstream(text_file, std::ios::binary).rdbuf();
    const auto words = common_tokenize(e->vocab, text.str(), false, false);
    const int  w     = llama_model_n_swa(e->model);
    if (words.empty() || w <= 0) { fprintf(stderr, "error: --edits needs a text and a model with a sliding window\n"); return 2; }
    auto take = [&](double from, double n) { // n windows of text
        std::vector<llama_token> t;
        for (int i = 0; i < (int) (n * w); i++) { t.push_back(words[((size_t) (from * w) + i) % words.size()]); }
        return common_detokenize(e->vocab, t, false);
    };
    auto run = [&](const char * name, const chat & msgs, bool cache, int reread) {
        moeflash_gen_args ga;
        ga.messages     = msgs;
        ga.max_tokens   = n_predict;
        ga.cache_prompt = cache;
        job         j{name, reread, 0, 0, {}, {}};
        std::string reply;
        moeflash_sink sk;
        sk.on_token = [&](const std::string & s) { reply += s; return true; };
        sk.on_id    = [&](llama_token id) { j.ids.push_back(id); };
        double o[MOEFLASH_GEN_N];
        moeflash_generate(e, ga, sk, o);
        j.n_prompt = (size_t) o[0];
        j.n_read   = o[1];
        j.all      = e->cached; // prompt + reply without its last token
        printf("%s: %s\n", name, reply.c_str());
        if (cache) { jobs.push_back(j); }
        return reply;
    };
    const std::string q1 = "\n\nWhich topics did the text above cover last? Answer in two sentences.";
    const std::string q2 = "\n\nWhat is this last part about? Answer in two sentences.";

    // a GPU prompt read leaves exactly one window: an edit cannot be reused then
    const int in_window = e->S && e->S->gpu_available(nullptr) ? -1 : 0;

    chat c = {{"user", take(0, 1.4) + q1}};
    c.push_back({"assistant", run("first message", c, true, 1)});
    c.push_back({"user", take(1.4, 0.4) + q2});
    run("follow-up", c, true, 0);
    run("same again", c, true, 0);
    c.back().second = take(1.4, 0.2) + q1;
    run("edit in window", c, true, in_window);
    run("long chat", {{"user", take(0, 3.6)}}, false, -1);
    run("cut far back", {{"user", take(0, 1.4) + q1}}, true, 1);
    run("long chat", {{"user", take(0, 2.7)}}, false, -1);
    run("new chat", {{"user", "Write a short poem about the sea."}}, true, 1); // shares the template's first tokens only
    // an edit in the window, much new text, then a cut: the cache's cells are not in order any more
    // (lengths made for E4B, whose cache holds 2 windows; the 26B's holds 1.5, too few for an edit 0.83 of a window back)
    run("long chat 2", {{"user", take(0, 2.09)}}, false, -1);
    run("edit in window 2", {{"user", take(0, 1.26) + take(2.2, 2.79)}}, true, w == 512 ? in_window : -1);
    run("cut after edit", {{"user", take(0, 1.26) + take(2.2, 1.44) + q1}}, true, w == 512 ? 1 : -1);

    llama_context * ctx = moeflash_ctx(e);
    const int n_vocab = llama_vocab_n_tokens(e->vocab), n_batch = (int) llama_n_batch(ctx);
    int n_bad = 0;
    for (const job & j : jobs) {
        llama_memory_clear(llama_get_memory(ctx), true);
        float gap = 0;
        int   off = 0;
        for (size_t i = 0; i < j.all.size(); i += n_batch) {
            common_batch b(ctx);
            const size_t end = std::min(j.all.size(), i + n_batch);
            for (size_t k = i; k < end; k++) { b.add(j.all[k], (llama_pos) k, 0, k + 1 >= j.n_prompt); }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "error: fresh read failed\n"); return 1; }
            for (size_t k = std::max(i, j.n_prompt - 1); k < end; k++) {
                const float * l = llama_get_logits_ith(ctx, (int32_t) (k - i));
                const float   d = *std::max_element(l, l + n_vocab) - l[j.ids[k + 1 - j.n_prompt]];
                gap = std::max(gap, d);
                off += d > 0;
            }
        }
        const bool reread = j.n_read == (double) j.n_prompt;
        const bool ok     = gap < 0.5f && (j.reread < 0 || reread == (j.reread == 1));
        n_bad += !ok;
        fprintf(stderr, "edits: %-16s %-6s read %4.0f of %4zu (%s), %2d of %2zu words not a fresh read's first choice, worst gap %.3f\n", j.name.c_str(),
                ok ? "ok" : "FAILED", j.n_read, j.n_prompt, j.reread == 1 ? "must read all" : j.reread == 0 ? "must reuse" : "either", off, j.ids.size(), gap);
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    e->cached.clear();
    e->cached_pos.clear();
    fprintf(stderr, "metric: edits_failed=%d\n", n_bad);
    return n_bad ? 3 : 0;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// KiB of `file` mapped in this process now, and *anon_kb = its private (anonymous) resident memory. Linux only, else 0
static long mapped_kb(const std::string & file, long * anon_kb) {
    char real[PATH_MAX]; // smaps has the resolved path: match that, so a symlink or a relative path works too
    const std::string path = realpath(file.c_str(), real) ? real : file;
    long kb = 0;
    bool in = false;
    std::ifstream f("/proc/self/smaps");
    for (std::string l; std::getline(f, l);) {
        if (l.compare(0, 5, "Size:") == 0) { kb += in ? atol(l.c_str() + 5) : 0; }
        else if (l.size() > path.size() && l.compare(l.size() - path.size(), path.size(), path) == 0) { in = true; }
        else if (l.compare(0, 8, "VmFlags:") == 0) { in = false; } // the last line of each mapping
    }
    std::ifstream st("/proc/self/status");
    for (std::string l; std::getline(st, l);) { if (l.compare(0, 8, "RssAnon:") == 0) { *anon_kb = atol(l.c_str() + 8); } }
    return kb;
}

static int run_check(moeflash_load_args la, const std::string & text, int n) {
    const int K = 3, W = MOEFLASH_SCORE_W(K);
    std::vector<llama_token> all, ref;
    std::vector<float> cpu, npu;
    auto t = std::chrono::steady_clock::now();
    try {
        la.device = MOEFLASH_DEVICE_CPU;
        {
            auto e = moeflash_load(la);
            all = moeflash_chat_tokens(e.get(), {{"user", text}});
            ref = moeflash_greedy(e.get(), all, n);
            all.insert(all.end(), ref.begin(), ref.end());
            cpu = moeflash_score(e.get(), all, (int) ref.size(), K); // the CPU's own margins, scored as on the NPU
        }
        fprintf(stderr, "metric: chk_prompt_tokens=%zu\nmetric: chk_cpu_ms=%.0f\n", all.size() - ref.size(), ms_since(t));
        t = std::chrono::steady_clock::now();
        la.device = MOEFLASH_DEVICE_NPU;
        auto e = moeflash_load(la);
        const char * idle_ms_env = getenv("GGML_HEXAGON_IDLE_MS");
        fprintf(stderr, "metric: chk_npu_load_ms=%.0f\nmetric: svc_device=%s\nmetric: svc_npu_idle_ms=%s\n",
                ms_since(t), e->device_desc.c_str(), idle_ms_env ? idle_ms_env : "");
        t = std::chrono::steady_clock::now();
        npu = moeflash_score(e.get(), all, (int) ref.size(), K);
        fprintf(stderr, "metric: chk_score_ms=%.0f\n", ms_since(t));
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: check: %s\n", ex.what());
        return 1;
    }
    float max_gap = 0, min_cpu_margin = 1e9f, dec_max_gap = 0;
    int off = 0, max_rank = 0, ties = 0, dec_off = 0, dec_out3 = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        // row: logit, rank, ties, then (id, logit) x K
        const float * c = &cpu[i * W], * p = &npu[i * W];
        const float gap = p[1] == 0 ? 0 : p[4] - p[0], cpu_margin = c[4] - c[6]; // CPU top-1 minus top-2
        max_gap = std::max(max_gap, gap); max_rank = std::max(max_rank, (int) p[1]); off += p[1] != 0; ties += p[2] != 0;
        if (i > 0) { dec_max_gap = std::max(dec_max_gap, gap); dec_off += p[1] != 0; dec_out3 += p[1] >= K; }
        min_cpu_margin = std::min(min_cpu_margin, cpu_margin);
        fprintf(stderr, "chk: i=%zu step=%s cpu_id=%d npu_rank=%d npu_ties=%d gap=%.3f npu_top=[%d %.3f, %d %.3f, %d %.3f] cpu_logit=%.3f cpu_margin=%.3f cpu_rank=%d\n",
                i, i == 0 ? "prompt" : "decode", ref[i], (int) p[1], (int) p[2], gap, (int) p[3], p[4], (int) p[5], p[6], (int) p[7], p[8], c[0], cpu_margin, (int) c[1]);
    }
    fprintf(stderr, "metric: chk_positions=%zu\nmetric: chk_max_gap=%.3f\nmetric: chk_off_argmax=%d\nmetric: chk_max_rank=%d\nmetric: chk_ties=%d\n"
            "metric: chk_decode_off_argmax=%d\nmetric: chk_decode_out_top%d=%d\nmetric: chk_decode_max_gap=%.3f\nmetric: chk_min_cpu_margin=%.3f\n",
            ref.size(), max_gap, off, max_rank, ties, dec_off, K, dec_out3, dec_max_gap, min_cpu_margin);
    return 0;
}

int main(int argc, char ** argv) {
    moeflash_process_init(); // as JNI_OnLoad
    const auto t_main = std::chrono::steady_clock::now();
    moeflash_load_args la;
    la.gpu = MOE_HYBRID_GPU_AUTO;
    bool edits = false;
    std::string prompt_file;
    bool chat = false, release_after = false, cache = false, trim_nl = false, msgs = false, fresh_last = false, expect_trim = false, npu_arch_only = false;
    std::vector<std::string> then_files;
    int  n_predict = 64, jobs = 1, cancel_ms = -1, check_n = 0, expect_mapped = 0;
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
        else if (a == "--device" && has) { const std::string d = argv[++i]; la.device = d == "npu" ? MOEFLASH_DEVICE_NPU : d == "cpu" ? MOEFLASH_DEVICE_CPU : -1; }
        else if (a == "-f" && has)       { prompt_file = argv[++i]; }
        else if (a == "-n" && has)       { n_predict = atoi(argv[++i]); }
        else if (a == "--chat")          { chat = true; }
        else if (a == "--npu-arch")      { npu_arch_only = true; }
        else if (a == "--release-after") { release_after = true; }
        else if (a == "--cache")         { cache = true; }
        else if (a == "--trim-newline")  { trim_nl = true; }
        else if (a == "--edits")         { edits = true; }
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
        else if (a == "--check" && has)           { check_n = atoi(argv[++i]); }
        else if (a == "--expect-mapped" && has)   { expect_mapped = atoi(argv[++i]); }
        else if (a == "--test-allow-hmx")         { la.test_allow_hmx = true; }
        else { fprintf(stderr, "error: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (npu_arch_only) { // as nativeNpuArch, after the OpenCL loader (JNI_OnLoad order): building the registry calls OpenCL
        char m[512];
        moeflash_opencl_load(m, sizeof(m));
        printf("%d\n", moeflash_npu_arch());
        return 0;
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
    if (check_n > 0) { return run_check(la, texts[0], check_n); }

    std::unique_ptr<moeflash_engine> e;
    const auto t_load = std::chrono::steady_clock::now();
    try {
        e = moeflash_load(la);
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: load: %s\n", ex.what());
        return 1;
    }
    if (edits) { return run_edits(e.get(), prompt_file, n_predict); }
    const double load_ms = ms_since(t_load);
    long anon_kb = 0;
    const long file_mib = mapped_kb(la.path, &anon_kb) / 1024;
    fprintf(stderr, "metric: svc_load_file_mapped_mib=%ld\nmetric: svc_load_anon_mib=%ld\n", file_mib, anon_kb / 1024);
    if (file_mib < expect_mapped) {
        fprintf(stderr, "error: only %ld MiB of the model file are mapped after the load, expected at least %d\n", file_mib, expect_mapped);
        return 1;
    }
    fprintf(stderr, "moeflash-core-test: GPU prompt: %s\n", moeflash_gpu_status(e.get()).c_str());
    fprintf(stderr, "metric: svc_device=%s\n", e->device_desc.c_str());
    fprintf(stderr, "metric: svc_npu_arch=%d\n", moeflash_npu_arch());
    const char * idle_ms_env = getenv("GGML_HEXAGON_IDLE_MS");
    fprintf(stderr, "metric: svc_npu_idle_ms=%s\n", idle_ms_env ? idle_ms_env : "");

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
