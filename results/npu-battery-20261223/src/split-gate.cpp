// Copy of results/npu-s2-gate-20261222/src/split-gate.cpp (commit 8a0fa73f) plus --energy (search for "energy").
//   --energy SETTLE,IDLE,PROMPT,GAP,REPLY,IDLE2   seconds. For the battery test: load, warm-up, then the phases
//     settle, idle, prompt (whole reads of the prompt, repeated until PROMPT seconds have passed), gap, reply (whole replies of
//     -n tokens after the same prompt, repeated until REPLY seconds have passed), gap2, idle2.
//     Split modes: one handover of the chat state per reply, counted in the reply phase.
//     "E " lines carry CLOCK_BOOTTIME ms, the sampler's clock (battery-run.c).
// split-gate: throwaway measurement program (NPU stream 2 gate). One or two copies of a dense model in one process:
//   --mode cpu | npu | gpu           one chip reads the prompt and writes the reply
//   --mode split-gpu | split-cpu     the GPU / CPU reads, its chat state is copied to the NPU context, the NPU writes
// CPU and NPU copies are loaded by the shipped engine code (moeflash_load); the GPU copy below, same settings.
//   -m MODEL -f PROMPT(user message, chat template applied) [--tail FILE (next user message: turn 2)] [-n 150]
//   [--order ABC] turn-2 options of a split: A = state back to the reader, B = reader re-reads the reply, C = NPU reads
//   [--load only|parallel] [--drop-cache] [--diag] [--meminfo] [--warmup 0|1]
//   --ref-out FILE   write prompt + greedy ids (n) of this mode; --score FILE...  same-next-word against such files
//   --count          print token counts and exit; --loop: repeat turn 1 until killed (load generator)
// Every line on stderr that starts with "R " is a result (key=value). "mark" lines carry CLOCK_MONOTONIC ms.
#include "moeflash-core.h"
#include "opencl-loader.h"
#include "arg.h"
#include "sampling.h"
#include "llama-context.h"
#include "llama-model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>

using eng = std::unique_ptr<moeflash_engine>;
using toks = std::vector<llama_token>;

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double boot() { timespec t; clock_gettime(CLOCK_BOOTTIME, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void mark(const char * n) { fprintf(stderr, "mark %s %.0f\n", n, now()); }
static void fail(const std::string & s) { throw std::runtime_error(s); }
static std::string slurp(const std::string & p) { std::ifstream f(p, std::ios::binary); if (!f) fail("cannot read " + p); std::stringstream s; s << f.rdbuf(); return s.str(); }
static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) { auto * b = (const uint8_t *) p; for (size_t i = 0; i < n; i++) { h = (h ^ b[i]) * 1099511628211ull; } return h; }

static double cached_share(const std::string & path) { // share of the file in the page cache
    int fd = open(path.c_str(), O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) return -1;
    void * a = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); size_t n = (st.st_size + 4095) / 4096, c = 0;
    std::vector<unsigned char> v(n); if (a != MAP_FAILED && !mincore(a, st.st_size, v.data())) { for (auto x : v) c += x & 1; }
    if (a != MAP_FAILED) munmap(a, st.st_size); close(fd); return (double) c / n;
}

// ---- GPU copy
struct diag_t { llama_context * ctx = nullptr; std::map<std::string, int> cpu_ops; int n_gpu = 0; bool on = false; } g_diag;
static bool diag_cb(ggml_tensor * t, bool ask, void *) {
    if (!ask || !g_diag.on || !g_diag.ctx) return false;
    if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) return false;
    ggml_backend_t b = ggml_backend_sched_get_tensor_backend(g_diag.ctx->get_sched(), t);
    if (b && ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        std::string s = t->src[0] ? t->src[0]->name : ""; g_diag.cpu_ops[std::string(ggml_op_name(t->op)) + "(" + t->name + " <- " + s + ")"]++;
    } else { g_diag.n_gpu++; }
    return false;
}

static eng load_gpu(const moeflash_load_args & a, bool diag) {
    if (!ggml_backend_dev_by_name("GPUOpenCL")) fail("no OpenCL device");
    std::vector<std::string> args = {"split-gate", "-m", a.path, "-c", std::to_string(a.n_ctx), "-t", std::to_string(a.threads), "-dev", "GPUOpenCL", "-fit", "off"};
    std::vector<char *> argv; for (auto & s : args) argv.push_back(s.data());
    auto e = std::make_unique<moeflash_engine>();
    if (!common_params_parse((int) argv.size(), argv.data(), e->params, LLAMA_EXAMPLE_COMPLETION)) fail("args rejected");
    e->params.n_gpu_layers = 999;
    if (diag) e->params.cb_eval = diag_cb;
    e->init = common_init_from_params(e->params);
    e->model = e->init ? e->init->model() : nullptr;
    llama_context * ctx = e->init ? e->init->context() : nullptr;
    if (!e->model || !ctx) fail("GPU load failed");
    std::map<std::string, size_t> where; std::string cpu_w;
    for (auto & [n, t] : e->model->tensors_by_name) {
        const char * bn = t->buffer ? ggml_backend_buffer_name(t->buffer) : "none";
        where[bn] += ggml_nbytes(t);
        if (!t->buffer || ggml_backend_buffer_is_host(t->buffer)) cpu_w += " " + n;
    }
    std::string w; for (auto & [k, v] : where) w += " " + k + "=" + std::to_string(v >> 20) + "MiB";
    fprintf(stderr, "R gpu_load weights:%s | host weights:%s | head in %s | splits=%d\n", w.c_str(), cpu_w.c_str(),
            e->model->output && e->model->output->buffer ? ggml_backend_buffer_name(e->model->output->buffer) : "none", ggml_backend_sched_get_n_splits(ctx->get_sched()));
    e->vocab = llama_model_get_vocab(e->model);
    e->tmpls = common_chat_templates_init(e->model, "");
    llama_memory_clear(llama_get_memory(ctx), true);
    return e;
}

// ---- one chip's calls
static void clear(eng & e) { llama_memory_clear(llama_get_memory(moeflash_ctx(e.get())), true); }
static int  npast(eng & e) { return llama_memory_seq_pos_max(llama_get_memory(moeflash_ctx(e.get())), 0) + 1; }
static const float * feed(eng & e, const llama_token * t, int n) { // appends, logits of the last one (synchronised)
    llama_context * c = moeflash_ctx(e.get()); const int nb = llama_n_batch(c);
    for (int i = 0; i < n; i += nb) {
        common_batch b = common_batch_get_one(c, t + i, std::min(nb, n - i));
        if (llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b.get())) fail("decode failed");
    }
    const float * lg = llama_get_logits_ith(c, -1);
    if (!lg) fail("no logits");
    return lg;
}
static llama_token top(eng & e, const float * lg) { return (llama_token) (std::max_element(lg, lg + llama_vocab_n_tokens(e->vocab)) - lg); }

struct hand { double get_ms = 0, set_ms = 0; size_t bytes = 0; uint64_t hash = 0; };
static std::vector<uint8_t> g_buf; // reused between hand-overs, as a product would
static size_t state_out(eng & e, std::vector<uint8_t> & b) {
    llama_context * c = moeflash_ctx(e.get()); const size_t n = llama_state_seq_get_size(c, 0);
    if (b.size() < n) b.resize(n);
    if (llama_state_seq_get_data(c, b.data(), n, 0) != n) fail("state get"); return n;
}
static void state_in(eng & e, const std::vector<uint8_t> & b, size_t n) { if (llama_state_seq_set_data(moeflash_ctx(e.get()), b.data(), n, 0) == 0) fail("state set"); }
static hand move_state(eng & from, eng & to) {
    hand h; double t = now(); h.bytes = state_out(from, g_buf); h.get_ms = now() - t;
    t = now(); state_in(to, g_buf, h.bytes); h.set_ms = now() - t;
    if (npast(from) != npast(to)) fail("positions differ after the hand-over");
    return h;
}

struct reply { toks ids; double ms = 0; uint64_t hash = 1469598103934665603ull; std::vector<double> step; std::vector<float> lg; };
// first id is known (from the reader's logits); n ids in all, n-1 decode steps, end-of-text ignored
static reply write_reply(eng & e, llama_token first, int n) {
    reply r; r.ids.push_back(first); const int nv = llama_vocab_n_tokens(e->vocab); const double t = now();
    while ((int) r.ids.size() < n) {
        const double s = now(); llama_token id = r.ids.back(); const float * lg = feed(e, &id, 1);
        r.ids.push_back((llama_token) (std::max_element(lg, lg + nv) - lg)); r.hash = fnv(&lg[r.ids.back()], 4, r.hash); r.lg.push_back(lg[r.ids.back()]); r.step.push_back(now() - s);
    }
    r.ms = now() - t; return r;
}
static std::string text(eng & e, const toks & t) { std::string s; for (auto x : t) s += common_token_to_piece(e->vocab, x, true); return s; }
static std::string esc(std::string s) { std::string o; for (char c : s) { if (c == '\n') o += "\\n"; else o += c; } return o; }

int main(int argc, char ** argv) {
    moeflash_process_init();
    std::string mode, model, prompt, tail, order = "ABC", load_kind, ref_out; std::vector<std::string> refs;
    std::string energy, idle_wake; int n = 150, warm = 1; bool drop = false, diag = false, meminfo = false, count = false, loop = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto v = [&] { if (i + 1 >= argc) exit(2); return std::string(argv[++i]); };
        if (a == "--mode") mode = v(); else if (a == "-m") model = v(); else if (a == "-f") prompt = v(); else if (a == "--tail") tail = v();
        else if (a == "-n") n = atoi(v().c_str()); else if (a == "--order") order = v(); else if (a == "--load") load_kind = v();
        else if (a == "--drop-cache") drop = true; else if (a == "--diag") diag = true; else if (a == "--meminfo") meminfo = true;
        else if (a == "--warmup") warm = atoi(v().c_str()); else if (a == "--ref-out") ref_out = v(); else if (a == "--count") count = true; else if (a == "--loop") loop = true; else if (a == "--energy") energy = v();
        else if (a == "--idle-wake") idle_wake = v();
        else if (a == "--score") { while (i + 1 < argc) refs.push_back(argv[++i]); }
        else { fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    const bool split = mode.rfind("split-", 0) == 0;
    const bool has_phases = !energy.empty() || !idle_wake.empty();
    try {
        if (drop) { int fd = open(model.c_str(), O_RDONLY); posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
        const char * env_nhmx = getenv("GGML_HEXAGON_NHMX");
        const char * env_hostbuf = getenv("GGML_HEXAGON_HOSTBUF");
        const char * env_pmode = getenv("GGML_HEXAGON_POWER_MODE");
        const char * env_idle = getenv("GGML_HEXAGON_IDLE_MS");
        fprintf(stderr, "R start mode=%s file_in_page_cache=%.3f nhmx=%s hostbuf=%s power_mode=%s idle_ms=%s\n",
                mode.c_str(), cached_share(model), env_nhmx ? env_nhmx : "(unset)", env_hostbuf ? env_hostbuf : "(unset)",
                env_pmode ? env_pmode : "(unset)", env_idle ? env_idle : "(unset)");
        if (!env_nhmx || strcmp(env_nhmx, "0")) fail("matrix unit must stay off");
        if (mode == "npu-lowclock") {
            if (!env_pmode || strcmp(env_pmode, "low_power_saver")) fail("npu-lowclock requires GGML_HEXAGON_POWER_MODE=low_power_saver");
            if (env_idle && atoi(env_idle) != 0) fail("npu-lowclock requires GGML_HEXAGON_IDLE_MS=0");
        } else if (mode == "npu-idle") {
            if (!env_idle || atoi(env_idle) <= 0) fail("npu-idle requires GGML_HEXAGON_IDLE_MS>0");
        } else if (mode == "npu" && !idle_wake.empty()) {
            if (env_idle && atoi(env_idle) != 0) fail("npu baseline in --idle-wake requires GGML_HEXAGON_IDLE_MS=0");
        }
        mark("before_load"); if (has_phases) fprintf(stderr, "E phase=load start=%.0f\n", boot());
        double t0 = now(); char msg[512]; moeflash_opencl_load(msg, sizeof msg); fprintf(stderr, "R opencl %s\n", msg);
        moeflash_load_args la; la.path = model; la.pool_mib = 0; // threads 6, n_ctx 4096: the app's defaults
        auto load = [&](const std::string & w) { double t = now(); eng e;
            if (w == "gpu") e = load_gpu(la, diag); else { auto l = la; l.device = w == "npu" ? MOEFLASH_DEVICE_NPU : MOEFLASH_DEVICE_CPU; e = moeflash_load(l); }
            fprintf(stderr, "R load chip=%s ms=%.0f\n", w.c_str(), now() - t); return e; };
        // one thread pool of 6 per context; the idle copy's threads sleep between calls
        eng rd, wr_own;
        const std::string rchip = split ? mode.substr(6) : (mode == "npu-lowclock" || mode == "npu-idle") ? "npu" : mode;
        if (rchip != "cpu" && rchip != "npu" && rchip != "gpu") fail("bad mode");
        double t_init = now(); llama_backend_init(); ggml_backend_dev_count(); fprintf(stderr, "R backend_init ms=%.0f\n", now() - t_init);
        if (split && load_kind == "parallel") {
            std::string err; std::thread th([&] { try { rd = load(rchip); } catch (const std::exception & x) { err = x.what(); } });
            try { wr_own = load("npu"); } catch (const std::exception & x) { th.join(); fail(x.what()); } th.join(); if (!err.empty()) fail(err);
        } else { rd = load(rchip); if (split) { mark("second_load"); wr_own = load("npu"); } }
        eng & wr = split ? wr_own : rd;
        fprintf(stderr, "R load_total ms=%.0f kind=%s\n", now() - t0, split ? (load_kind == "parallel" ? "parallel" : "one-after-other") : "single");
        for (auto * e : {&rd, &wr}) { auto * c = moeflash_ctx(e->get()); fprintf(stderr, "R ctx n_ctx=%u n_batch=%u n_ubatch=%u flash_attn=%d splits=%d state_empty=%zu dev=%s\n", llama_n_ctx(c), llama_n_batch(c), llama_n_ubatch(c),
                (int) c->get_cparams().flash_attn, ggml_backend_sched_get_n_splits(c->get_sched()), llama_state_seq_get_size(c, 0), (*e)->device_desc.c_str()); if (!split) break; }
        mark("loaded"); if (has_phases) fprintf(stderr, "E phase=load end=%.0f reps=1 tokens=0\n", boot());
        auto dump = [&](const char * w) { if (!meminfo) return; std::string m = std::string("dumpsys_") + w + "_start"; mark(m.c_str());
            FILE * p = popen("dumpsys meminfo | grep -A20 'Total RAM'", "r"); char l[512]; while (p && fgets(l, sizeof l, p)) fprintf(stderr, "dumpsys %s %s", w, l); if (p) pclose(p); mark((std::string("dumpsys_") + w + "_end").c_str()); };
        dump("loaded");
        if (load_kind == "only" || load_kind == "parallel") { mark("end"); return 0; }

        if (!refs.empty()) { // same next word: S1's method, prompt by the reader, then one step per given id by the writer
            const int nv = llama_vocab_n_tokens(rd->vocab);
            for (auto & f : refs) {
                std::ifstream in(f); int np, nr; in >> np >> nr; toks p(np), ref(nr); std::vector<float> cm(nr); for (auto & x : p) in >> x; for (int i = 0; i < nr; i++) in >> ref[i] >> cm[i];
                if (!in) fail("bad ref " + f);
                clear(rd); clear(wr); const float * lg = feed(rd, p.data(), np); hand h; int off = 0, ties = 0, out3 = 0, off16 = 0; float mg = 0; double lp = 0; std::vector<float> keep;
                const std::string name = f.substr(f.rfind('/') + 1);
                for (int i = 0; i < nr; i++) {
                    if (i == 1 && split) { h = move_state(rd, wr); }
                    if (i > 0) lg = feed(wr, &ref[i - 1], 1);
                    const float tl = lg[ref[i]]; int rank = 0, tie = 0; bool fin = true; double mx = -1e30;
                    for (int j = 0; j < nv; j++) { fin = fin && std::isfinite(lg[j]); rank += lg[j] > tl; tie += j != ref[i] && lg[j] == tl; mx = std::max(mx, (double) lg[j]); }
                    double z = 0; for (int j = 0; j < nv; j++) z += exp(lg[j] - mx);
                    if (!fin) rank = nv;
                    const llama_token tp = top(rd, lg); const float gap = rank ? lg[tp] - tl : 0; lp += tl - mx - log(z);
                    off += rank > 0; off16 += rank > 0 && i < 16; out3 += rank >= 3; ties += tie > 0; mg = std::max(mg, gap);
                    fprintf(stderr, "chk ref=%s i=%d by=%s want=%d rank=%d ties=%d gap=%.4f top=%d logit=%.4f cpu_margin=%.4f\n", name.c_str(), i, i ? (split ? "writer" : "same") : "reader", ref[i], rank, tie, gap, tp, tl, cm[i]);
                }
                fprintf(stderr, "R score mode=%s ref=%s prompt_tokens=%d positions=%d top_choice=%d off=%d off_first16=%d outside_top3=%d ties=%d max_gap=%.4f mean_logprob=%.5f state_mb=%.1f\n",
                        mode.c_str(), name.c_str(), np, nr, nr - off, off, off16, out3, ties, mg, lp / nr, h.bytes / 1e6);
            }
            mark("end"); return 0;
        }

        const std::string ptxt = slurp(prompt); const toks p = moeflash_chat_tokens(rd.get(), {{"user", ptxt}});
        toks tl; if (!tail.empty()) tl = common_tokenize(rd->vocab, "<turn|>\n<|turn>user\n" + slurp(tail) + "<turn|>\n<|turn>model\n", false, true);
        fprintf(stderr, "R tokens prompt=%zu tail=%zu\n", p.size(), tl.size());
        if (count) { fprintf(stderr, "template: %s\n", esc(moeflash_apply_template(rd.get(), {{"user", "AAA"}, {"assistant", "BBB"}, {"user", "CCC"}})).c_str()); return 0; }

        if (!ref_out.empty()) { // greedy ids with the margin between first and second choice
            const int nv = llama_vocab_n_tokens(rd->vocab); std::ofstream o(ref_out); o << p.size() << " " << n << "\n"; for (auto x : p) o << x << " "; o << "\n"; toks ids;
            const float * lg = feed(rd, p.data(), (int) p.size());
            for (int i = 0; i < n; i++) { llama_token id = top(rd, lg); float s = -1e30f; for (int j = 0; j < nv; j++) if (j != id) s = std::max(s, lg[j]); o << id << " " << lg[id] - s << "\n"; ids.push_back(id); if (i + 1 < n) lg = feed(rd, &id, 1); }
            fprintf(stderr, "text ref %s\n", esc(text(rd, ids)).c_str()); return 0;
        }

        if (warm) { // untimed for the results, but logged: 64 other tokens, a hand-over, 4 words
            toks w = common_tokenize(rd->vocab, "The harbour dries at low water, so the boats leave on the flood and come back before the ebb. The pilot keeps a small notebook with the times of the tide, the wind, and the names of the boats that were late. On Mondays the ferry carries flour, letters and a doctor. In winter the crossing is short of light, and the lamps are lit by four.", true, true); w.resize(std::min<size_t>(w.size(), 64));
            double t = now(); llama_token id = top(rd, feed(rd, w.data(), (int) w.size())); double tr = now() - t; if (split) move_state(rd, wr); t = now(); write_reply(wr, id, 5);
            fprintf(stderr, "R warmup tokens=%zu read_ms=%.0f write4_ms=%.0f\n", w.size(), tr, now() - t); clear(rd); if (split) clear(wr);
        }
        if (diag) { // per-node callback on: not timed. What runs on the CPU in a 512-row batch and in a one-token step?
            g_diag.ctx = moeflash_ctx(rd.get()); g_diag.on = true; feed(rd, p.data(), std::min<int>(512, p.size()));
            for (int k = 0; k < 2; k++) { fprintf(stderr, "R diag %s nodes_not_cpu=%d cpu_kinds=%zu splits=%d\n", k ? "one-token" : "batch", g_diag.n_gpu, g_diag.cpu_ops.size(), ggml_backend_sched_get_n_splits(g_diag.ctx->get_sched()));
                for (auto & [s, c] : g_diag.cpu_ops) fprintf(stderr, "diag %s cpu %s x%d\n", k ? "one-token" : "batch", s.c_str(), c); g_diag.cpu_ops.clear(); g_diag.n_gpu = 0; if (!k) { llama_token id = p[0]; feed(rd, &id, 1); } }
            return 0;
        }

        if (!idle_wake.empty()) { // idle-power + wake-cost test: settle, idle, then one short fixed reply with token capture
            double W[2]; if (sscanf(idle_wake.c_str(), "%lf,%lf", W, W + 1) != 2) fail("bad --idle-wake");
            const int np = (int) p.size(); auto mem = [](eng & e) { return llama_memory_seq_pos_max(llama_get_memory(moeflash_ctx(e.get())), 0) + 1; };
            auto rest = [&](const char * name, double s) { fprintf(stderr, "E phase=%s start=%.0f\n", name, boot()); usleep((useconds_t) (s * 1e6)); fprintf(stderr, "E phase=%s end=%.0f reps=0 tokens=0\n", name, boot()); };
            rest("settle", W[0]); rest("idle", W[1]);
            llama_memory_clear(llama_get_memory(moeflash_ctx(rd.get())), false);
            if (split) llama_memory_clear(llama_get_memory(moeflash_ctx(wr.get())), false);
            fprintf(stderr, "E phase=wake start=%.0f\n", boot());
            const double t_start = now();
            const llama_token first = top(rd, feed(rd, p.data(), np));
            const double first_ms = now() - t_start;
            if (mem(rd) != np) fail("wake prompt: wrong position");
            if (split) move_state(rd, wr);
            reply r = write_reply(wr, first, n + 1);
            if (mem(wr) != np + n) fail("wake reply: wrong position");
            for (float x : r.lg) if (!std::isfinite(x)) fail("reply: score is not a number");
            fprintf(stderr, "E phase=wake end=%.0f reps=1 tokens=%d\n", boot(), n);
            fprintf(stderr, "E wake mode=%s prompt_tokens=%d reply_tokens=%d first_token_ms=%.1f reply_ms=%.1f reply_tps=%.2f first_decode_ms=%.1f ids_hash=%016llx\n",
                    mode.c_str(), np, n, first_ms, r.ms, n * 1e3 / r.ms, r.step.empty() ? 0.0 : r.step[0],
                    (unsigned long long) fnv(r.ids.data(), r.ids.size() * sizeof(llama_token)));
            fprintf(stderr, "E reply_tokens");
            for (auto id : r.ids) fprintf(stderr, " %d", (int) id);
            fprintf(stderr, "\n");
            fprintf(stderr, "text reply %s\n", esc(text(rd, r.ids)).c_str());
            fprintf(stderr, "E done mode=%s prompt_tokens=%d reply_tokens=%d\n", mode.c_str(), np, n);
            mark("end"); return 0;
        }

        if (!energy.empty()) { // battery test: long phases of identical work, nothing printed inside a repetition
            double T[6]; if (sscanf(energy.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf", T, T + 1, T + 2, T + 3, T + 4, T + 5) != 6) fail("bad --energy");
            const int np = (int) p.size(); auto mem = [](eng & e) { return llama_memory_seq_pos_max(llama_get_memory(moeflash_ctx(e.get())), 0) + 1; };
            auto rest = [&](const char * name, double s) { fprintf(stderr, "E phase=%s start=%.0f\n", name, boot()); usleep((useconds_t) (s * 1e6)); fprintf(stderr, "E phase=%s end=%.0f reps=0 tokens=0\n", name, boot()); };
            rest("settle", T[0]); rest("idle", T[1]);
            llama_token first = -1; int reps = 0; double s0 = boot(); fprintf(stderr, "E phase=prompt start=%.0f\n", s0);
            do { // the state is emptied by marking its cells free; no buffer is zeroed
                llama_memory_clear(llama_get_memory(moeflash_ctx(rd.get())), false);
                const double t = boot(); const llama_token f = top(rd, feed(rd, p.data(), np)); reps++;
                if (mem(rd) != np) fail("prompt: wrong position");
                first = f; fprintf(stderr, "E rep phase=prompt i=%d ms=%.1f tokens=%d first=%d\n", reps, boot() - t, np, f);
            } while (boot() - s0 < T[2] * 1e3);
            fprintf(stderr, "E phase=prompt end=%.0f reps=%d tokens=%d\n", boot(), reps, reps * np);
            rest("gap", T[3]);
            reply r0; reps = 0; s0 = boot(); fprintf(stderr, "E phase=reply start=%.0f\n", s0);
            do { // n + 1 ids: the first comes from the prompt, so exactly n tokens are decoded; then back to the end of the prompt
                const double t = boot(); double ho = 0; // split: the reader still holds the prompt; every reply starts with its own handover, inside the reply's time
                if (split) { llama_memory_clear(llama_get_memory(moeflash_ctx(wr.get())), false); move_state(rd, wr); ho = boot() - t; }
                else if (reps && !llama_memory_seq_rm(llama_get_memory(moeflash_ctx(wr.get())), 0, np, -1)) fail("cannot rewind the state");
                reply r = write_reply(wr, first, n + 1); reps++;
                const double ms = boot() - t; if (mem(wr) != np + n) fail("reply: wrong position"); if (reps == 1) r0 = r;
                int same = 0; float d = 0; while (same < n && r.ids[same + 1] == r0.ids[same + 1]) { d = std::max(d, std::fabs(r.lg[same] - r0.lg[same])); same++; } // Not an error: the NPU's scores move by about 0.001 once old, masked cells hold data. Same words as the first time? largest change of a chosen word's score up to there
                for (float x : r.lg) if (!std::isfinite(x)) fail("reply: score is not a number");
                fprintf(stderr, "E rep phase=reply i=%d ms=%.1f tokens=%d handover_ms=%.1f same_words=%d max_score_change=%.4f hash=%016llx\n", reps, ms, n, ho, same, d, (unsigned long long) r.hash);
            } while (boot() - s0 < T[4] * 1e3);
            fprintf(stderr, "E phase=reply end=%.0f reps=%d tokens=%d\n", boot(), reps, reps * n);
            rest("gap2", T[3]); rest("idle2", T[5]);
            fprintf(stderr, "text reply %s\n", esc(text(rd, r0.ids)).c_str()); fprintf(stderr, "E done mode=%s prompt_tokens=%d reply_tokens=%d\n", mode.c_str(), np, n);
            mark("end"); return 0;
        }

        int round = 0; do {
            clear(rd); if (split) clear(wr);
            mark("prompt"); double t = now(); const llama_token first = top(rd, feed(rd, p.data(), (int) p.size())); const double tp = now() - t;
            hand h; mark("handover"); t = now(); if (split) h = move_state(rd, wr); const double th = split ? now() - t : 0;
            if (split) h.hash = fnv(g_buf.data(), h.bytes);
            mark("reply"); reply r = write_reply(wr, first, n); mark("reply_end");
            const int steps = (int) r.ids.size() - 1; std::vector<double> ss = r.step; std::sort(ss.begin(), ss.end());
            fprintf(stderr, "R turn1 mode=%s prompt_tokens=%zu reply_tokens=%zu prompt_ms=%.1f prompt_tps=%.1f handover_ms=%.1f get_ms=%.1f set_ms=%.1f state_mb=%.2f first_word_ms=%.1f second_word_ms=%.1f reply_ms=%.1f reply_tps=%.2f total_ms=%.1f step_median_ms=%.1f state_hash=%016llx reply_hash=%016llx ids_hash=%016llx\n",
                    mode.c_str(), p.size(), r.ids.size(), tp, p.size() * 1e3 / tp, th, h.get_ms, h.set_ms, h.bytes / 1e6, tp, tp + th + (steps ? r.step[0] : 0), r.ms, steps * 1e3 / r.ms, tp + th + r.ms, steps ? ss[steps / 2] : 0,
                    (unsigned long long) h.hash, (unsigned long long) r.hash, (unsigned long long) fnv(r.ids.data(), r.ids.size() * 4));
            if (loop) { fprintf(stderr, "loop %d\n", ++round); continue; }
            fprintf(stderr, "text turn1 %s\n", esc(text(rd, r.ids)).c_str());
            dump("after_reply");

            if (!tl.empty()) { // turn 2: the last word of the reply was never read by anyone; then the new message
                toks shrt = {r.ids.back()}; shrt.insert(shrt.end(), tl.begin(), tl.end());      // what the writer has not seen
                toks lng = r.ids; lng.insert(lng.end(), tl.begin(), tl.end());                   // what the reader has not seen
                std::vector<uint8_t> sw, sr; size_t nw = 0, nr = 0; if (split) { nw = state_out(wr, sw); nr = state_out(rd, sr); }
                for (char o : split ? order : std::string("C")) {
                    if (split) { clear(rd); clear(wr); state_in(wr, sw, nw); state_in(rd, sr, nr); }
                    hand back, fwd; double t_back = 0, t_read, t_fwd = 0; mark((std::string("turn2_") + o).c_str()); llama_token f; int nread; t = now();
                    if (o == 'A') { back = move_state(wr, rd); t_back = now() - t; }
                    const toks & in = o == 'B' ? lng : shrt; nread = (int) in.size(); t = now(); f = top(rd, feed(o == 'C' ? wr : rd, in.data(), nread)); t_read = now() - t;
                    if (o != 'C') { t = now(); fwd = move_state(rd, wr); t_fwd = now() - t; }
                    reply r2 = write_reply(wr, f, n);
                    fprintf(stderr, "R turn2 mode=%s option=%c new_tokens=%zu read_tokens=%d back_ms=%.1f read_ms=%.1f forward_ms=%.1f state_mb=%.2f first_word_ms=%.1f second_word_ms=%.1f reply_ms=%.1f total_ms=%.1f ids_hash=%016llx\n", mode.c_str(), split ? o : '-', tl.size(), nread,
                            t_back, t_read, t_fwd, fwd.bytes / 1e6, t_back + t_read, t_back + t_read + t_fwd + r2.step[0], r2.ms, t_back + t_read + t_fwd + r2.ms, (unsigned long long) fnv(r2.ids.data(), r2.ids.size() * 4));
                    fprintf(stderr, "text turn2_%c %s\n", split ? o : '-', esc(text(rd, r2.ids)).c_str());
                }
            }
        } while (loop);
        mark("end");
    } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
    return 0;
}
