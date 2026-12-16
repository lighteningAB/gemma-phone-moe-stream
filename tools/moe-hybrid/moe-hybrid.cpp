// llama-moe-hybrid: one process, prompt on the GPU, decode on the CPU engine.
//
//   1. model G (-ngl N, lazy experts) + context G: engine in stage-only mode (MOE_FLASH_GPU_STAGE +
//      MOE_FLASH_STAGE_ONLY: no slot pool, no head screen / hits first / lookahead). Reads the prompt
//      but its last token(s) in ubatches of --hybrid-ub rows, no logits.
//   2. hand-off: llama_state_seq_get_data(G) -> host buffer; context G and model G are freed (staging
//      sets, KV, GPU weights) before anything of the CPU side exists.
//   3. model C (no GPU device) + context C: the command line's own configuration (slot pool, and the
//      decode switches from the environment). llama_state_seq_set_data(C), then the rest of the
//      prompt (1 or 2 tokens) with logits, then greedy / sampled decode of -n tokens.
//
// Options of this tool (all others are llama-completion's; use -no-cnv -f FILE):
//   --hybrid-stage FILE   GPU-layout expert file ("host" = the engine's host test device). Default: $MOE_FLASH_GPU_STAGE
//   --hybrid-ub N         ubatch rows of the first context, in every mode (default: -ub)
//   --hybrid-ngl N        GPU layers of model G (default 99)
//   --hybrid-sets N       staging sets (default 1)
//   --hybrid-prefill gpu|cpu|off
//         gpu (default): as above.
//         cpu: step 1 runs on a CPU context made like context C (test of the hand-off alone).
//         off: no hand-off; one CPU context reads the prompt with the same batches as the other modes
//              (tokens [0, n_g) without logits, then the rest) and decodes. Reference for cpu / gpu.
//   --hybrid-keep-first   cpu mode: keep the first context and model alive during decode (memory is not sequenced)
//   --hybrid-split N      rows the first phase leaves to context C at least (default 1)
//   --hybrid-state-file F write the hand-off state to F as well (debug)
//   --hybrid-preload      load the CPU model on a thread while the first phase reads the prompt (the CPU context,
//                         with its pool, is still made after the first context and model are freed; no warm-up decode)
//   --hybrid-verify       read the state back from the decode context and compare the bytes (test; not timed)
// List mode (scored sets, tools/quality/phone_tasks.py): many prompts in one process, one result per prompt, resumable.
//   --hybrid-list FILE    manifest, one prompt per line: ID <tab> N_PREDICT <tab> LETTERS(0|1) <tab> PROMPT_FILE.
//                         LETTERS=1: the reply is constrained to one of A B C D (grammar `root ::= [ABCD]`).
//   --hybrid-out DIR      DIR/ID.txt = the reply (special tokens shown), DIR/done.tsv = one line per finished prompt.
//                         Prompts already in done.tsv are skipped.
//   --hybrid-list-max N   stop after N prompts; --hybrid-list-secs S: start no new prompt after S seconds
//   --hybrid-zone-stop FILE:LIMIT[:RESUME]   (repeatable) FILE is read every 250 ms; when its maximum during a prompt
//                         is over LIMIT, no new prompt is started; with RESUME the tool waits until FILE <= RESUME and
//                         goes on (thermal zone files: milli-degrees)
//   --hybrid-state-mib N  gpu mode: size of the states kept between the two phases (default 512)
//   The CPU model stays loaded for the whole list.
//   --hybrid-prefill gpu: in cycles. Model G + context G are made and read prompt after prompt (memory cleared in
//   between; all but the last token, no logits), each state goes to a host buffer, until the buffers pass
//   --hybrid-state-mib; G is freed; one CPU context (with its pool) takes each state, reads the last token and
//   decodes; it is freed before the next cycle. So the load of model G is paid once per cycle, not per prompt.
//   --hybrid-prefill off: one CPU context for the whole list, cleared per prompt; the prompt is read in the plain way
//   (batches of -b, ubatches of -ub, the last token in the same batch): the reference of llama-completion.
// Environment: MOE_HYBRID_TOKEN_MS=1 prints the time of every decode step. MOE_LOG_TOPK=n prints the top-5 logits of the first n generated tokens and every sampled id
// (same lines as llama-completion with patch 0021).
//
// Output: generated text on stdout; llama-style perf lines and `metric: hyb_*` lines on stderr.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"

#include <atomic>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>

static int64_t g_t0 = 0;
static double ms_since(int64_t t) { return (ggml_time_us() - t) / 1000.0; }

static long meminfo_kb(const char * key) {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return -1;
    }
    char k[64];
    long v;
    long res = -1;
    while (fscanf(f, "%63s %ld%*[^\n]", k, &v) == 2) {
        if (strcmp(k, key) == 0) {
            res = v;
            break;
        }
    }
    fclose(f);
    return res;
}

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
    std::atomic<long> min_kb{-1};
    std::atomic<bool> stop{false};
    std::thread       th;
    void start() {
        if (meminfo_kb("MemAvailable:") < 0) {
            return;
        }
        th = std::thread([this] {
            while (!stop.load()) {
                const long v = meminfo_kb("MemAvailable:");
                long cur = min_kb.load();
                while (v >= 0 && (cur < 0 || v < cur) && !min_kb.compare_exchange_weak(cur, v)) {
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }
    // the minimum since the last call
    long take() {
        const long now = meminfo_kb("MemAvailable:");
        long v = min_kb.exchange(now);
        return v < 0 || (now >= 0 && now < v) ? now : v;
    }
    ~mem_watch() {
        stop = true;
        if (th.joinable()) {
            th.join();
        }
    }
};

static void set_env(const char * k, const char * v) {
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
}

// ---------------------------------------------------------------- list mode
struct list_zone { std::string file; long limit; long resume; }; // resume < 0: stop the list, else wait until <= resume
struct list_opts {
    std::string file, out;
    int    max_items = 0;
    double max_secs  = 0;
    double state_mib = 512; // gpu mode: prompts are read on the GPU until their states pass this size, then decoded
    std::vector<list_zone> zones;
};

static bool read_text(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

static long read_long(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    long v = LONG_MIN;
    if (f) {
        if (fscanf(f, "%ld", &v) != 1) {
            v = LONG_MIN;
        }
        fclose(f);
    }
    return v;
}

// maximum of each zone file since the last take(), sampled every 250 ms
struct zone_watch {
    const std::vector<list_zone> & z;
    std::vector<std::atomic<long>> mx;
    std::atomic<bool>              stop{false};
    std::thread                    th;
    explicit zone_watch(const std::vector<list_zone> & zones) : z(zones), mx(zones.size()) {
        for (auto & m : mx) {
            m = LONG_MIN;
        }
        if (!z.empty()) {
            th = std::thread([this] {
                while (!stop.load()) {
                    sample();
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                }
            });
        }
    }
    void sample() {
        for (size_t i = 0; i < z.size(); ++i) {
            const long v = read_long(z[i].file);
            long cur = mx[i].load();
            while (v > cur && !mx[i].compare_exchange_weak(cur, v)) {
            }
        }
    }
    std::vector<long> take() {
        sample();
        std::vector<long> r;
        for (auto & m : mx) {
            r.push_back(m.exchange(LONG_MIN));
        }
        return r;
    }
    // after a prompt: 0 = go on (after waiting for the zones with a resume value), 1 = stop the list
    int gate(const std::vector<long> & zm, double & paused_ms) {
        bool wait = false;
        for (size_t i = 0; i < z.size(); ++i) {
            if (zm[i] > z[i].limit) {
                if (z[i].resume < 0) {
                    return 1;
                }
                wait = true;
            }
        }
        const int64_t t = ggml_time_us();
        while (wait) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            wait = false;
            for (size_t i = 0; i < z.size(); ++i) {
                wait = wait || (z[i].resume >= 0 && read_long(z[i].file) > z[i].resume);
            }
        }
        const double ms = ms_since(t);
        if (ms > 1000) {
            fprintf(stderr, "hyb_list: paused %.0f s for a zone over its limit\n", ms / 1000);
            paused_ms += ms;
            take();
        }
        return 0;
    }
    ~zone_watch() {
        stop = true;
        if (th.joinable()) {
            th.join();
        }
    }
};

static bool decode_range(llama_context * ctx, const std::vector<llama_token> & tok, int from, int to, int n_batch, bool last_output);

static int run_list(const common_params & params, const list_opts & lo, const std::string & prefill, const std::string & stage,
                    int hyb_ub, int hyb_ngl, int hyb_sets, int hyb_split) {
    if (prefill == "cpu") {
        fprintf(stderr, "error: --hybrid-list works with --hybrid-prefill gpu or off\n");
        return 2;
    }
    const bool gpu = prefill == "gpu";
    struct item {
        std::string id; int n_predict; bool letters; std::string path;
        // filled by the first phase
        std::vector<llama_token> tok;
        std::vector<uint8_t>     state;
        int    n_g = 0;
        double prompt_ms = 0;
        std::vector<long> zm;
    };
    std::vector<item> items;
    {
        std::vector<std::string> done;
        std::ifstream fd(lo.out + "/done.tsv");
        std::string line;
        while (std::getline(fd, line)) {
            done.push_back(line.substr(0, line.find('\t')));
        }
        std::ifstream f(lo.file);
        size_t n_all = 0;
        while (std::getline(f, line)) {
            const size_t a = line.find('\t'), b = line.find('\t', a + 1), c = line.find('\t', b + 1);
            if (a == std::string::npos || b == std::string::npos || c == std::string::npos) {
                continue;
            }
            n_all++;
            item it;
            it.id = line.substr(0, a);
            it.n_predict = atoi(line.substr(a + 1, b - a - 1).c_str());
            it.letters = line[b + 1] == '1';
            it.path = line.substr(c + 1);
            bool skip = false;
            for (const std::string & d : done) {
                skip = skip || d == it.id;
            }
            if (!skip) {
                items.push_back(std::move(it));
            }
        }
        fprintf(stderr, "hyb_list: mode %s, %zu prompts, %zu to do\n", prefill.c_str(), n_all, items.size());
    }
    FILE * fdone = fopen((lo.out + "/done.tsv").c_str(), "a");
    if (!fdone) {
        fprintf(stderr, "error: cannot write %s/done.tsv\n", lo.out.c_str());
        return 2;
    }

    mem_watch mw;
    mw.start();
    zone_watch zw(lo.zones);

    // the decode side: model C stays loaded for the whole list
    common_params p2 = params;
    p2.devices = { nullptr };
    p2.n_gpu_layers = 0;
    llama_model * model2 = llama_model_load_from_file(p2.model.path.c_str(), common_model_params_to_llama(p2));
    if (!model2) {
        fprintf(stderr, "error: cannot load the CPU model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model2);
    llama_token letter_id[4];
    for (int i = 0; i < 4; ++i) {
        const std::vector<llama_token> lt = common_tokenize(vocab, std::string(1, "ABCD"[i]), false, false);
        letter_id[i] = lt.size() == 1 ? lt[0] : -1;
    }
    common_params p1 = params;
    p1.n_ubatch       = hyb_ub;
    p1.n_batch        = std::max(params.n_batch, hyb_ub);
    p1.n_gpu_layers   = hyb_ngl;
    p1.moe_flash      = true;
    p1.moe_flash_size = 0;
    p1.warmup         = false;
    const int n_ctx = (int) params.n_ctx;

    int n_run = 0, n_cycles = 0;
    double paused_ms = 0;
    const char * why = "done";
    size_t next = 0;
    bool stop = false;
    while (next < items.size() && !stop) {
        // ---- first phase: which prompts this cycle takes; in gpu mode their prompt pass and state
        const size_t first = next;
        size_t state_bytes = 0;
        double load_ms = 0;
        common_init_result_ptr i1;
        llama_context * ctx1 = nullptr;
        int ub1 = 0, nb1 = 0;
        while (next < items.size()) {
            if (lo.max_items > 0 && n_run + (int) (next - first) >= lo.max_items) {
                why = "max";
                stop = true;
                break;
            }
            if (lo.max_secs > 0 && ms_since(g_t0) > lo.max_secs * 1000.0) {
                why = "budget";
                stop = true;
                break;
            }
            if (next > first && (!gpu ? true : state_bytes >= (size_t) (lo.state_mib * 1048576.0))) {
                break; // off mode: one prompt per cycle
            }
            item & it = items[next];
            std::string text;
            if (!read_text(it.path, text)) {
                fprintf(stderr, "error: cannot read %s\n", it.path.c_str());
                return 1;
            }
            it.tok = common_tokenize(vocab, text, true, true);
            const int n = (int) it.tok.size();
            if (n < 4 || n + 1 > n_ctx) {
                fprintf(stderr, "error: %s: prompt of %d tokens does not fit the context of %d\n", it.id.c_str(), n, n_ctx);
                return 1;
            }
            next++;
            if (!gpu) {
                continue;
            }
            if (!ctx1) {
                // model G + context G: once per cycle
                set_env("MOE_FLASH_GPU_STAGE", stage.c_str());
                set_env("MOE_FLASH_STAGE_ONLY", "1");
                if (hyb_sets == 2) {
                    set_env("MOE_FLASH_GPU_STAGE_SETS", "2");
                }
                const int64_t t = ggml_time_us();
                i1 = common_init_from_params(p1);
                unsetenv("MOE_FLASH_GPU_STAGE");
                unsetenv("MOE_FLASH_STAGE_ONLY");
                unsetenv("MOE_FLASH_GPU_STAGE_SETS");
                if (!i1 || !i1->model() || !i1->context()) {
                    fprintf(stderr, "error: cannot create the first model / context\n");
                    return 1;
                }
                ctx1 = i1->context();
                ub1 = (int) llama_n_ubatch(ctx1);
                nb1 = std::max(ub1, (int) llama_n_batch(ctx1) / ub1 * ub1);
                const std::vector<llama_token> w = { it.tok[0], it.tok[1] };
                if (!decode_range(ctx1, w, 0, 2, 2, false)) {
                    fprintf(stderr, "error: warm-up failed\n");
                    return 1;
                }
                llama_synchronize(ctx1);
                load_ms = ms_since(t);
            }
            zw.take();
            llama_memory_clear(llama_get_memory(ctx1), true);
            it.n_g = n - hyb_split;
            if (it.n_g % ub1 == 1) {
                it.n_g--;
            }
            const int64_t t = ggml_time_us();
            if (it.n_g < 2 || !decode_range(ctx1, it.tok, 0, it.n_g, nb1, false)) {
                fprintf(stderr, "error: %s: prompt eval failed (first phase %d tokens)\n", it.id.c_str(), it.n_g);
                return 1;
            }
            llama_synchronize(ctx1);
            it.prompt_ms = ms_since(t);
            it.state.resize(llama_state_seq_get_size(ctx1, 0));
            const size_t nb = llama_state_seq_get_data(ctx1, it.state.data(), it.state.size(), 0);
            if (nb == 0) {
                fprintf(stderr, "error: %s: llama_state_seq_get_data failed\n", it.id.c_str());
                return 1;
            }
            it.state.resize(nb);
            state_bytes += nb;
            it.zm = zw.take();
            if (zw.gate(it.zm, paused_ms)) {
                why = "zone";
                stop = true;
                break;
            }
        }
        if (next == first) {
            break;
        }
        i1.reset(); // context G, then model G, before the CPU context (and its pool) exists
        ctx1 = nullptr;
        n_cycles++;

        // ---- second phase: the CPU context reads the rest of each prompt and decodes
        common_threadpools tp;
        llama_context * ctx = llama_init_from_model(model2, common_context_params_to_llama(p2));
        if (!ctx) {
            fprintf(stderr, "error: cannot create the CPU context\n");
            return 1;
        }
        tp.init(ctx, p2);
        // off mode keeps this context for the rest of the list
        for (size_t k = first; k < (gpu ? next : items.size()); ++k) {
            item & it = items[k];
            if (stop && k > first && strcmp(why, "zone") == 0) {
                break; // a zone passed its limit in this phase: the rest of the cycle is not decoded (not in done.tsv)
            }
            if (!gpu && k > first) {
                if (lo.max_items > 0 && n_run >= lo.max_items) {
                    why = "max";
                    stop = true;
                    break;
                }
                if (lo.max_secs > 0 && ms_since(g_t0) > lo.max_secs * 1000.0) {
                    why = "budget";
                    stop = true;
                    break;
                }
                std::string text;
                if (!read_text(it.path, text)) {
                    fprintf(stderr, "error: cannot read %s\n", it.path.c_str());
                    return 1;
                }
                it.tok = common_tokenize(vocab, text, true, true);
                if ((int) it.tok.size() < 4 || (int) it.tok.size() + 1 > n_ctx) {
                    fprintf(stderr, "error: %s: prompt of %d tokens does not fit the context of %d\n", it.id.c_str(), (int) it.tok.size(), n_ctx);
                    return 1;
                }
                next = k + 1;
            }
            const int n = (int) it.tok.size();
            const int n_predict = std::min(it.n_predict, n_ctx - n);
            mw.take();
            zw.take();
            const int64_t t_item = ggml_time_us();
            double hand_ms = 0;
            llama_memory_clear(llama_get_memory(ctx), true);
            if (gpu) {
                if (llama_state_seq_set_data(ctx, it.state.data(), it.state.size(), 0) == 0 ||
                    (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != it.n_g - 1) {
                    fprintf(stderr, "error: %s: llama_state_seq_set_data failed\n", it.id.c_str());
                    return 1;
                }
                std::vector<uint8_t>().swap(it.state);
                hand_ms = ms_since(t_item);
            }
            int64_t t = ggml_time_us();
            if (!decode_range(ctx, it.tok, it.n_g, n, std::max(1, (int) llama_n_batch(ctx)), true)) {
                fprintf(stderr, "error: %s: eval of the prompt on the CPU context failed\n", it.id.c_str());
                return 1;
            }
            const double tail_ms = ms_since(t);

            common_params_sampling sp = params.sampling;
            if (it.letters) {
                sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= [ABCD]");
            }
            common_sampler * smpl = common_sampler_init(model2, sp);
            std::string reply, first_tok;
            int  n_gen = 0;
            bool eog = false;
            t = ggml_time_us();
            while (n_gen < n_predict) {
                if (n_gen == 0) {
                    // top 5 of the first token, and the four letters: the margins the prompt pass decides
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
                    char buf[64];
                    first_tok = "top5=";
                    for (int j = 0; j < 5; j++) {
                        snprintf(buf, sizeof(buf), "%s%d:%.6f", j ? "," : "", best[j], lg[best[j]]);
                        first_tok += buf;
                    }
                    first_tok += "\tletters=";
                    for (int j = 0; j < 4; j++) {
                        snprintf(buf, sizeof(buf), "%s%d:%.6f", j ? "," : "", letter_id[j], letter_id[j] >= 0 ? lg[letter_id[j]] : 0.0f);
                        first_tok += buf;
                    }
                }
                const llama_token id = common_sampler_sample(smpl, ctx, -1);
                common_sampler_accept(smpl, id, true);
                n_gen++;
                if (llama_vocab_is_eog(vocab, id)) {
                    eog = true;
                    break;
                }
                reply += common_token_to_piece(ctx, id, true);
                if (n_gen >= n_predict) {
                    break;
                }
                common_batch b(ctx);
                b.add(id, n + n_gen - 1, 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
                    fprintf(stderr, "error: %s: decode failed at token %d\n", it.id.c_str(), n_gen);
                    return 1;
                }
            }
            const double dec_ms = ms_since(t);
            common_sampler_free(smpl);
            const long mem_min = mw.take();
            std::vector<long> zm = zw.take();
            for (size_t i = 0; i < zm.size() && i < it.zm.size(); ++i) {
                zm[i] = std::max(zm[i], it.zm[i]);
            }
            {
                std::ofstream o(lo.out + "/" + it.id + ".txt", std::ios::binary);
                o.write(reply.data(), (std::streamsize) reply.size());
            }
            std::string zs;
            for (size_t i = 0; i < zm.size(); ++i) {
                zs += (i ? "," : "") + std::to_string(zm[i]);
            }
            const double item_ms = it.prompt_ms + ms_since(t_item);
            fprintf(fdone, "%s\tmode=%s\tn_prompt=%d\tn_first=%d\tn_gen=%d\teog=%d\tn_predict=%d\tload_ms=%.0f\tprompt_ms=%.0f\thand_ms=%.0f\tdec_ms=%.0f\titem_ms=%.0f\tmemavail_min_kb=%ld\trss_peak_mib=%.0f\tzones=%s\t%s\tprompt_first_ms=%.0f\tcycle=%d\n",
                    it.id.c_str(), prefill.c_str(), n, it.n_g, n_gen, eog ? 1 : 0, n_predict, k == first ? load_ms : 0.0, it.prompt_ms + tail_ms, hand_ms, dec_ms, item_ms,
                    mem_min, peak_rss_mib(), zs.c_str(), first_tok.c_str(), it.prompt_ms, n_cycles);
            fflush(fdone);
            fprintf(stderr, "hyb_list: %s n_prompt=%d n_gen=%d eog=%d item_ms=%.0f memavail_min_kb=%ld zones=%s\n", it.id.c_str(), n, n_gen, eog ? 1 : 0,
                    item_ms, mem_min, zs.c_str());
            std::vector<llama_token>().swap(it.tok);
            n_run++;
            if (zw.gate(zm, paused_ms)) {
                why = "zone";
                stop = true;
            }
        }
        llama_free(ctx);
        if (!gpu) {
            break;
        }
    }
    fclose(fdone);
    fprintf(stderr, "hyb_list: stop=%s\nmetric: hyb_list_ran=%d\nmetric: hyb_list_cycles=%d\nmetric: hyb_list_paused_ms=%.0f\nmetric: hyb_list_total_ms=%.0f\n",
            why, n_run, n_cycles, paused_ms, ms_since(g_t0));
    llama_model_free(model2);
    return 0;
}

static bool decode_range(llama_context * ctx, const std::vector<llama_token> & tok, int from, int to, int n_batch, bool last_output) {
    for (int off = from; off < to; off += n_batch) {
        const int end = std::min(to, off + n_batch);
        common_batch b(ctx);
        for (int i = off; i < end; ++i) {
            b.add(tok[i], i, 0, last_output && i == to - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    ggml_time_init();
    g_t0 = ggml_time_us();

    std::string stage = getenv("MOE_FLASH_GPU_STAGE") ? getenv("MOE_FLASH_GPU_STAGE") : "";
    std::string prefill = "gpu";
    std::string state_file;
    int  hyb_ub = 0, hyb_ngl = 99, hyb_sets = 1, hyb_split = 1;
    bool keep_first = false, verify = false, preload = false;
    list_opts lo;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if      (a == "--hybrid-stage" && has)      { stage = argv[++i]; }
        else if (a == "--hybrid-ub" && has)         { hyb_ub = atoi(argv[++i]); }
        else if (a == "--hybrid-ngl" && has)        { hyb_ngl = atoi(argv[++i]); }
        else if (a == "--hybrid-sets" && has)       { hyb_sets = atoi(argv[++i]); }
        else if (a == "--hybrid-split" && has)      { hyb_split = std::max(1, atoi(argv[++i])); }
        else if (a == "--hybrid-prefill" && has)    { prefill = argv[++i]; }
        else if (a == "--hybrid-state-file" && has) { state_file = argv[++i]; }
        else if (a == "--hybrid-keep-first")        { keep_first = true; }
        else if (a == "--hybrid-verify")            { verify = true; }
        else if (a == "--hybrid-preload")           { preload = true; }
        else if (a == "--hybrid-list" && has)       { lo.file = argv[++i]; }
        else if (a == "--hybrid-out" && has)        { lo.out = argv[++i]; }
        else if (a == "--hybrid-list-max" && has)   { lo.max_items = atoi(argv[++i]); }
        else if (a == "--hybrid-list-secs" && has)  { lo.max_secs = atof(argv[++i]); }
        else if (a == "--hybrid-state-mib" && has)  { lo.state_mib = atof(argv[++i]); }
        else if (a == "--hybrid-zone-stop" && has)  {
            const std::string z = argv[++i];
            const size_t c = z.find(':');
            const size_t c2 = c != std::string::npos ? z.find(':', c + 1) : c;
            if (c != std::string::npos) { lo.zones.push_back({ z.substr(0, c), atol(z.c_str() + c + 1), c2 != std::string::npos ? atol(z.c_str() + c2 + 1) : -1 }); }
        }
        else                                        { args.push_back(argv[i]); }
    }
    if (prefill != "gpu" && prefill != "cpu" && prefill != "off") {
        fprintf(stderr, "error: --hybrid-prefill must be gpu, cpu or off\n");
        return 2;
    }
    // the engine reads its switches from the environment when a context is made: the staging switches must reach
    // context G only, the decode switches context C only (stage-only ignores them)
    unsetenv("MOE_FLASH_GPU_STAGE");
    unsetenv("MOE_FLASH_STAGE_ONLY");
    unsetenv("MOE_FLASH_GPU_STAGE_SETS");

    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    if (prefill == "gpu" && stage.empty()) {
        fprintf(stderr, "error: --hybrid-prefill gpu needs --hybrid-stage FILE (or MOE_FLASH_GPU_STAGE)\n");
        return 2;
    }
    if (prefill == "gpu" && !params.moe_flash) {
        // stock placement of the 26B's experts on the GPU must never happen
        fprintf(stderr, "error: the hybrid needs --moe-flash-mib (the experts must stay on flash)\n");
        return 2;
    }
    if (hyb_ub <= 0) {
        hyb_ub = params.n_ubatch;
    }
    if (!lo.file.empty()) {
        const int rc = run_list(params, lo, prefill, stage, hyb_ub, hyb_ngl, hyb_sets, hyb_split);
        llama_backend_free();
        return rc;
    }
    const int topk_n = getenv("MOE_LOG_TOPK") ? atoi(getenv("MOE_LOG_TOPK")) : 0;

    mem_watch mw;
    mw.start();
    const long mem_start_kb = meminfo_kb("MemAvailable:");

    // ---- phase 1: the first context
    common_params p1 = params;
    p1.n_ubatch = hyb_ub; // all modes, so that off / cpu read the prompt in the same ubatches as gpu
    p1.n_batch  = std::max(params.n_batch, hyb_ub);
    if (prefill == "gpu") {
        p1.n_gpu_layers   = hyb_ngl;
        p1.moe_flash      = true;
        p1.moe_flash_size = 0;     // stage only: no pool
        p1.warmup         = false; // own warm-up below: common's asks for logits, which is a 1-row graph in the last layer
        set_env("MOE_FLASH_GPU_STAGE", stage.c_str());
        set_env("MOE_FLASH_STAGE_ONLY", "1");
        if (hyb_sets == 2) {
            set_env("MOE_FLASH_GPU_STAGE_SETS", "2");
        }
    } else {
        p1.devices = { nullptr };
        p1.n_gpu_layers = 0;
    }
    int64_t t = ggml_time_us();
    common_init_result_ptr i1 = common_init_from_params(p1);
    unsetenv("MOE_FLASH_GPU_STAGE");
    unsetenv("MOE_FLASH_STAGE_ONLY");
    unsetenv("MOE_FLASH_GPU_STAGE_SETS");
    if (!i1 || !i1->model() || !i1->context()) {
        fprintf(stderr, "error: cannot create the first model / context\n");
        return 1;
    }
    llama_context * ctx1 = i1->context();
    const llama_vocab * vocab = llama_model_get_vocab(i1->model());
    std::vector<llama_token> tok = common_tokenize(ctx1, params.prompt, true, true);
    const int n = (int) tok.size();
    if (n < 1 || n + std::max(0, params.n_predict) > (int) llama_n_ctx(ctx1)) {
        fprintf(stderr, "error: prompt of %d tokens + %d does not fit the context of %d\n", n, params.n_predict, (int) llama_n_ctx(ctx1));
        return 1;
    }
    const int ub1 = (int) llama_n_ubatch(ctx1);
    const int nb1 = std::max(ub1, (int) llama_n_batch(ctx1) / ub1 * ub1);
    // tokens [0, n_g) go to the first phase; its last ubatch must not be a short one the GPU staging refuses (min 2 rows)
    int n_g = n - hyb_split;
    if (n_g % ub1 == 1) {
        n_g--;
    }
    if (n_g < 2) {
        n_g = 0;
    }
    if (prefill == "gpu") {
        // warm-up: compiles the kernels, creates the staging mappings; 2 rows, no logits
        std::vector<llama_token> w = { tok[0], tok[n > 1 ? 1 : 0] };
        if (!decode_range(ctx1, w, 0, 2, 2, false)) {
            fprintf(stderr, "error: warm-up failed\n");
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx1), true);
        llama_synchronize(ctx1);
        llama_perf_context_reset(ctx1);
    }
    const double load1_ms = ms_since(t);
    const double t_prompt_start_ms = ms_since(g_t0);
    const long mem_load1_kb = mw.take();
    fprintf(stderr, "hybrid: mode %s, prompt %d tokens, first phase %d tokens (ubatch %d, batch %d), second phase %d token(s)\n",
            prefill.c_str(), n, n_g, ub1, nb1, n - n_g);

    // the decode side's parameters; with --hybrid-preload its model loads now, next to the first phase
    common_params p2 = params;
    p2.devices = { nullptr }; // no GPU backend in the decode context
    p2.n_gpu_layers = 0;
    common_threadpools tp2;   // freed after the context and model below
    llama_model *   model2 = nullptr;
    llama_context * ctx2   = nullptr;
    double preload_ms = 0, preload_wait_ms = 0;
    std::thread pre;
    preload = preload && prefill != "off";
    if (preload) {
        pre = std::thread([&] {
            const int64_t tp = ggml_time_us();
            llama_model_params mp = common_model_params_to_llama(p2);
            model2 = llama_model_load_from_file(p2.model.path.c_str(), mp);
            preload_ms = ms_since(tp);
        });
    }

    t = ggml_time_us();
    if (n_g > 0 && !decode_range(ctx1, tok, 0, n_g, nb1, false)) {
        fprintf(stderr, "error: prompt eval failed\n");
        return 1;
    }
    llama_synchronize(ctx1);
    const double prompt1_ms = ms_since(t);
    const long mem_prompt1_kb = mw.take();
    const double rss_prompt1 = peak_rss_mib();

    // ---- hand-off
    double get_ms = 0, free_ms = 0, load2_ms = 0, set_ms = 0;
    size_t state_bytes = 0;
    long mem_free_kb = -1, mem_ready_kb = -1;
    common_init_result_ptr i2;
    llama_context * ctx = ctx1;
    const int64_t t_hand = ggml_time_us();
    if (prefill != "off") {
        std::vector<uint8_t> state;
        t = ggml_time_us();
        if (n_g > 0) {
            state.resize(llama_state_seq_get_size(ctx1, 0));
            state_bytes = llama_state_seq_get_data(ctx1, state.data(), state.size(), 0);
            if (state_bytes == 0) {
                fprintf(stderr, "error: llama_state_seq_get_data failed\n");
                return 1;
            }
        }
        get_ms = ms_since(t);
        if (!state_file.empty()) {
            std::ofstream(state_file, std::ios::binary).write((const char *) state.data(), (std::streamsize) state_bytes);
        }
        t = ggml_time_us();
        if (!keep_first) {
            i1.reset(); // context (engine, staging sets, KV, compute buffers), then the model (GPU weights)
            ctx1 = nullptr;
        }
        free_ms = ms_since(t);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        mem_free_kb = meminfo_kb("MemAvailable:");
        mw.take();

        t = ggml_time_us();
        if (preload) {
            pre.join();
            preload_wait_ms = ms_since(t);
            if (!model2) {
                fprintf(stderr, "error: cannot load the CPU model\n");
                return 1;
            }
            ctx2 = llama_init_from_model(model2, common_context_params_to_llama(p2));
            if (!ctx2) {
                fprintf(stderr, "error: cannot create the CPU context\n");
                return 1;
            }
            tp2.init(ctx2, p2);
            ctx   = ctx2;
            vocab = llama_model_get_vocab(model2);
        } else {
            i2 = common_init_from_params(p2);
            if (!i2 || !i2->model() || !i2->context()) {
                fprintf(stderr, "error: cannot create the CPU model / context\n");
                return 1;
            }
            ctx = i2->context();
            vocab = llama_model_get_vocab(i2->model());
        }
        load2_ms = ms_since(t);
        mem_ready_kb = mw.take();

        t = ggml_time_us();
        if (n_g > 0) {
            const size_t rd = llama_state_seq_set_data(ctx, state.data(), state_bytes, 0);
            if (rd == 0) {
                fprintf(stderr, "error: llama_state_seq_set_data failed (state %zu bytes)\n", state_bytes);
                return 1;
            }
            const int pmax = (int) llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
            if (pmax != n_g - 1) {
                fprintf(stderr, "error: after the hand-off the last position is %d, expected %d\n", pmax, n_g - 1);
                return 1;
            }
        }
        set_ms = ms_since(t);
        if (verify && n_g > 0) {
            // the state read back from the decode context must be the bytes that went in
            std::vector<uint8_t> back(llama_state_seq_get_size(ctx, 0));
            const size_t nb = llama_state_seq_get_data(ctx, back.data(), back.size(), 0);
            size_t n_diff = nb == state_bytes ? 0 : 1;
            for (size_t i = 0; i < std::min(nb, state_bytes); ++i) {
                n_diff += back[i] != state[i];
            }
            fprintf(stderr, "metric: hyb_verify_state_bytes=%zu\nmetric: hyb_verify_bytes_differ=%zu\n", nb, n_diff);
        }
        std::vector<uint8_t>().swap(state);
    }
    const double hand_ms = ms_since(t_hand);

    // ---- the rest of the prompt on the decode context, with logits
    t = ggml_time_us();
    if (!decode_range(ctx, tok, n_g, n, std::max(1, (int) llama_n_batch(ctx)), true)) {
        fprintf(stderr, "error: eval of the last prompt token(s) failed\n");
        return 1;
    }
    const double tail_ms = ms_since(t);
    const long mem_tail_kb = mw.take();

    // ---- decode
    common_sampler * smpl = common_sampler_init(llama_get_model(ctx), params.sampling);
    const int n_predict = params.n_predict < 0 ? (int) llama_n_ctx(ctx) - n : params.n_predict;
    int n_gen = 0;
    double ttft_ms = 0, first_tok_ms = 0;
    const int64_t t_dec = ggml_time_us();
    int64_t t_after_first = 0;
    std::vector<llama_token> out_ids;
    std::vector<int64_t> t_tok; // time each token was sampled
    while (n_gen < n_predict) {
        if (n_gen < topk_n) {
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
                fprintf(stderr, "moe_topk: tok=%d rank=%d id=%d logit=%.6f piece='%s'\n", n_gen, j, best[j], lg[best[j]], pc.c_str());
            }
        }
        const llama_token id = common_sampler_sample(smpl, ctx, -1);
        if (topk_n != 0) {
            fprintf(stderr, "moe_tok: i=%d id=%d\n", n_gen, id);
        }
        common_sampler_accept(smpl, id, true);
        if (n_gen == 0) {
            ttft_ms       = ms_since(g_t0);
            first_tok_ms  = ms_since(t_dec);
            t_after_first = ggml_time_us();
        }
        n_gen++;
        out_ids.push_back(id);
        t_tok.push_back(ggml_time_us());
        if (llama_vocab_is_eog(vocab, id)) {
            break;
        }
        const std::string piece = common_token_to_piece(ctx, id, params.special);
        fputs(piece.c_str(), stdout);
        fflush(stdout);
        if (n_gen >= n_predict) {
            break;
        }
        common_batch b(ctx);
        b.add(id, n + n_gen - 1, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
            fprintf(stderr, "error: decode failed at token %d\n", n_gen);
            return 1;
        }
    }
    const double dec_ms  = t_after_first ? ms_since(t_after_first) : 0.0; // n_gen - 1 evaluations
    const int    n_runs  = std::max(0, n_gen - 1);
    const long mem_dec_kb = mw.take();
    const double total_ms = ms_since(g_t0);
    fputc('\n', stdout);
    fflush(stdout);

    // prompt time: first phase + the rest on the decode context; the hand-off is reported on its own and in *_incl
    const double prompt_ms      = prompt1_ms + tail_ms;
    const double prompt_incl_ms = prompt1_ms + hand_ms + tail_ms;
    fprintf(stderr, "\n");
    fprintf(stderr, "hybrid:        load time = %10.2f ms\n", load1_ms);
    fprintf(stderr, "hybrid: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            prompt_ms, n, prompt_ms / n, n / prompt_ms * 1000.0);
    fprintf(stderr, "hybrid:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            dec_ms, n_runs, n_runs ? dec_ms / n_runs : 0.0, n_runs ? n_runs / dec_ms * 1000.0 : 0.0);
    fprintf(stderr, "hybrid:       total time = %10.2f ms / %5d tokens\n", total_ms, n + n_gen);
    fprintf(stderr, "metric: hyb_mode=%s\n", prefill.c_str());
    fprintf(stderr, "metric: hyb_n_prompt=%d\n", n);
    fprintf(stderr, "metric: hyb_n_first=%d\n", n_g);
    fprintf(stderr, "metric: hyb_n_cpu_prompt_tokens=%d\n", n - n_g);
    fprintf(stderr, "metric: hyb_n_reeval=0\n"); // no token is evaluated twice
    fprintf(stderr, "metric: hyb_first_ubatch=%d\n", ub1);
    fprintf(stderr, "metric: hyb_load_ms=%.1f\n", load1_ms);
    fprintf(stderr, "metric: hyb_prompt_start_ms=%.1f\n", t_prompt_start_ms);
    fprintf(stderr, "metric: hyb_prompt_first_ms=%.1f\n", prompt1_ms);
    fprintf(stderr, "metric: hyb_prompt_first_tps=%.2f\n", n_g > 0 ? n_g / prompt1_ms * 1000.0 : 0.0);
    fprintf(stderr, "metric: hyb_state_mib=%.1f\n", state_bytes / 1048576.0);
    fprintf(stderr, "metric: hyb_state_get_ms=%.1f\n", get_ms);
    fprintf(stderr, "metric: hyb_free_ms=%.1f\n", free_ms);
    fprintf(stderr, "metric: hyb_cpu_ready_ms=%.1f\n", load2_ms); // CPU model + context: pool allocation and pre-fault, head screen, warm-up
    fprintf(stderr, "metric: hyb_preload=%d\n", preload ? 1 : 0);
    fprintf(stderr, "metric: hyb_preload_ms=%.1f\n", preload_ms);           // CPU model load on the thread
    fprintf(stderr, "metric: hyb_preload_wait_ms=%.1f\n", preload_wait_ms); // part of hyb_cpu_ready_ms spent waiting for that thread
    fprintf(stderr, "metric: hyb_state_set_ms=%.1f\n", set_ms);
    fprintf(stderr, "metric: hyb_handoff_ms=%.1f\n", hand_ms);
    fprintf(stderr, "metric: hyb_tail_ms=%.1f\n", tail_ms);
    fprintf(stderr, "metric: hyb_prompt_tps=%.2f\n", n / prompt_ms * 1000.0);
    fprintf(stderr, "metric: hyb_prompt_incl_handoff_tps=%.2f\n", n / prompt_incl_ms * 1000.0);
    fprintf(stderr, "metric: hyb_first_token_ms=%.1f\n", first_tok_ms);
    fprintf(stderr, "metric: hyb_ttft_ms=%.1f\n", ttft_ms);
    fprintf(stderr, "metric: hyb_decode_tps=%.2f\n", n_runs ? n_runs / dec_ms * 1000.0 : 0.0);
    // the decode rate without its start (the pool of a fresh CPU context is empty): runs 1-8, then the rest
    if (n_gen > 9) {
        fprintf(stderr, "metric: hyb_decode_first8_ms=%.1f\n", (t_tok[8] - t_tok[0]) / 1000.0);
        fprintf(stderr, "metric: hyb_decode_rest_tps=%.2f\n", (n_gen - 9) / ((t_tok[n_gen - 1] - t_tok[8]) / 1e6));
    }
    if (getenv("MOE_HYBRID_TOKEN_MS")) {
        for (int i = 1; i < n_gen; ++i) {
            fprintf(stderr, "hyb_tok_ms: i=%d ms=%.1f\n", i, (t_tok[i] - t_tok[i - 1]) / 1000.0);
        }
    }
    fprintf(stderr, "metric: hyb_n_gen=%d\n", n_gen);
    fprintf(stderr, "metric: hyb_total_ms=%.1f\n", total_ms);
    fprintf(stderr, "metric: hyb_peak_rss_first_mib=%.0f\n", rss_prompt1);
    fprintf(stderr, "metric: hyb_peak_rss_mib=%.0f\n", peak_rss_mib());
    fprintf(stderr, "metric: hyb_memavail_start_kb=%ld\n", mem_start_kb);
    fprintf(stderr, "metric: hyb_memavail_min_load_kb=%ld\n", mem_load1_kb);
    fprintf(stderr, "metric: hyb_memavail_min_prompt_kb=%ld\n", mem_prompt1_kb);
    fprintf(stderr, "metric: hyb_memavail_after_free_kb=%ld\n", mem_free_kb);
    fprintf(stderr, "metric: hyb_memavail_min_cpu_ready_kb=%ld\n", mem_ready_kb);
    fprintf(stderr, "metric: hyb_memavail_min_tail_kb=%ld\n", mem_tail_kb);
    fprintf(stderr, "metric: hyb_memavail_min_decode_kb=%ld\n", mem_dec_kb);
    {
        long mn = -1;
        for (long v : { mem_load1_kb, mem_prompt1_kb, mem_ready_kb, mem_tail_kb, mem_dec_kb }) {
            if (v >= 0 && (mn < 0 || v < mn)) {
                mn = v;
            }
        }
        fprintf(stderr, "metric: hyb_memavail_min_kb=%ld\n", mn);
    }
    fprintf(stderr, "metric: ttft_ms=%.1f\n", ttft_ms);

    common_sampler_free(smpl);
    if (ctx2) {
        llama_free(ctx2);
    }
    if (model2) {
        llama_model_free(model2);
    }
    i2.reset();
    i1.reset();
    llama_backend_free();
    return 0;
}
