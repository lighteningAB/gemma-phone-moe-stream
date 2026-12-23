#include "moe-hybrid.h"

#include "moe-gpu-stage-file.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include <dirent.h>

static double now_ms() { return ggml_time_us() / 1000.0; }

long long moe_hybrid_mem_avail_kb() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return -1;
    }
    char k[64];
    long long v, res = -1;
    while (fscanf(f, "%63s %lld%*[^\n]", k, &v) == 2) {
        if (strcmp(k, "MemAvailable:") == 0) {
            res = v;
            break;
        }
    }
    fclose(f);
    return res;
}

float moe_hybrid_read_gpu_temp_c() {
    float best = -1000;
    DIR * d = opendir("/sys/class/thermal");
    if (!d) {
        return best;
    }
    while (dirent * e = readdir(d)) {
        if (strncmp(e->d_name, "thermal_zone", 12) != 0) {
            continue;
        }
        char path[320], type[64] = { 0 };
        snprintf(path, sizeof(path), "/sys/class/thermal/%s/type", e->d_name);
        FILE * f = fopen(path, "r");
        if (!f) {
            continue;
        }
        const bool ok = fscanf(f, "%63s", type) == 1;
        fclose(f);
        if (!ok || strncmp(type, "gpu", 3) != 0) {
            continue;
        }
        snprintf(path, sizeof(path), "/sys/class/thermal/%s/temp", e->d_name);
        f = fopen(path, "r");
        long milli = 0;
        if (f && fscanf(f, "%ld", &milli) == 1 && milli / 1000.0f > best) {
            best = milli / 1000.0f;
        }
        if (f) {
            fclose(f);
        }
    }
    closedir(d);
    return best;
}

struct moe_hybrid_session::impl {
    moe_hybrid_params P;
    std::string       policy_str, trace_str;
    ggml_backend_dev_t no_dev[1] = { nullptr };
    std::vector<ggml_backend_dev_t> g_devs; // model G's devices when the build also has the Hexagon backend

    llama_model *   model_c = nullptr;
    llama_context * ctx_c   = nullptr;
    llama_model *   model_g = nullptr;

    std::thread       g_thread;          // background load of model G
    std::atomic<bool> g_cancel{false};
    llama_model *     g_result = nullptr; // written by g_thread, read after join
    std::atomic<int>  n_bg_loads{0};      // background loads of model G that finished (joined or not)
    int               n_fg_loads = 0;     // loads of model G in ingest()

    // release_gpu() may come from another thread. g_mu guards model_g, g_thread and g_result against it: the
    // session thread holds `busy` (set under g_mu) while it uses them; release_gpu() then only sets release_req,
    // which the session thread honours when the call ends (model G is not kept after that chunk either).
    std::mutex        g_mu;
    bool              busy = false;
    std::atomic<bool> release_req{false};
    struct busy_scope {
        impl & I;
        explicit busy_scope(impl & i) : I(i) {
            std::lock_guard<std::mutex> l(I.g_mu);
            I.busy = true;
        }
        ~busy_scope() {
            std::lock_guard<std::mutex> l(I.g_mu);
            if (I.release_req.exchange(false)) {
                I.free_g();
            }
            I.busy = false;
        }
    };

    bool        gpu_ok   = false; // long chunks may go to the GPU
    std::string gpu_why  = "off"; // why not
    bool        gpu_used = false; // a GPU graph ran in this process
    bool        temp_unknown_logged = false;
    float       heat_rise_c = 0;  // largest zone rise within one GPU ubatch seen in this session (predictive stop)

    // zone readings during one GPU chunk: a thread every policy.heat_sample_ms (none at 0) plus the session
    // thread at each ubatch boundary. Keeps the max of the current ubatch and of the chunk; stop is set when
    // policy.heat_stop_k readings within policy.heat_stop_window_ms reach the limit (each counted one at least
    // policy.heat_stop_gap_ms after the one before: moe_hybrid_heat_count), or the zone cannot be read. abort_cb (the GPU context's abort callback) returns
    // stop: the CPU backend asks it after each of its graph nodes, so a ubatch stops at its next CPU node (the
    // OpenCL backend never asks; the stage-only graph has CPU nodes in every MoE layer: the staging op).
    // heat_sample_ms < 0 (test): no thread, a reading at every abort_cb call (fixed call numbers).
    struct heat_watch {
        impl &                  I;
        const float             limit;
        std::mutex              mu;
        std::condition_variable cv;
        bool                    quit = false;
        std::thread             th;
        float                   last, max_ub, max_chunk;
        int                     n_samples = 0;
        bool                    unreadable = false;
        moe_hybrid_heat_count   hot;    // the stop rule (k readings >= limit within the window, gap between them)
        std::atomic<bool>       stop{false};
        // cancel / memory guard: 1 = cancel, 2 = memory (ingest() returns -7). guard() runs on the session thread at
        // ubatch boundaries and in abort_cb (inside llama_process on that thread), never at the same time.
        std::atomic<int>        halt{0};
        long long               halt_mem_kb = -1;
        double                  mem_next_ms = 0;
        bool guard() {
            if (halt.load(std::memory_order_relaxed)) {
                return true;
            }
            if (I.cancelled()) {
                halt = 1;
                return true;
            }
            const int ms = I.P.policy.mem_guard_ms;
            if (ms <= 0) {
                return false;
            }
            const double t = now_ms();
            if (t < mem_next_ms) {
                return false;
            }
            mem_next_ms = t + ms;
            const long long m = I.guard_mem();
            if (m >= 0 && m < I.P.policy.mem_floor_kb + I.P.policy.mem_margin_kb) {
                halt_mem_kb = m;
                halt = 2;
                return true;
            }
            return false;
        }
        const char * halt_str() const { return halt.load() == 2 ? "memory" : "cancel"; }
        heat_watch(impl & i, float start) : I(i), limit(i.P.policy.temp_gpu_stop_c), last(start), max_ub(start), max_chunk(start) {
            const int ms = I.P.policy.heat_sample_ms;
            if (ms > 0) {
                th = std::thread([this, ms] {
                    std::unique_lock<std::mutex> l(mu);
                    while (!cv.wait_for(l, std::chrono::milliseconds(ms), [this] { return quit; })) {
                        l.unlock();
                        sample();
                        l.lock();
                    }
                });
            }
        }
        ~heat_watch() {
            {
                std::lock_guard<std::mutex> l(mu);
                quit = true;
            }
            cv.notify_all();
            if (th.joinable()) {
                th.join();
            }
        }
        static bool abort_cb(void * u) {
            heat_watch * h = (heat_watch *) u;
            if (h->I.P.policy.heat_sample_ms < 0) {
                h->sample();
            }
            return h->stop.load(std::memory_order_relaxed) || h->guard();
        }
        void sample() {
            const float z = I.read_watch(); // gpu_temp_fn: called from this thread too (see moe-hybrid.h)
            std::lock_guard<std::mutex> l(mu);
            n_samples++;
            if (!moe_hybrid_zone_known(z)) { // < -500, NaN, +-inf
                unreadable = true;
                stop       = true;
                return;
            }
            last      = z;
            max_ub    = std::max(max_ub, z);
            max_chunk = std::max(max_chunk, z);
            if (hot.add(I.P.policy, z, now_ms())) {
                stop = true;
            }
        }
    };
    int         ctx_gen  = 0;
    void hook(llama_context * c, bool created, bool gpu) const {
        if (P.ctx_hook) {
            P.ctx_hook(c, created, gpu, P.ctx_hook_user_data);
        }
    }
    moe_hybrid_stats st;

    void log(const char * fmt, ...) const {
        va_list ap;
        va_start(ap, fmt);
        fputs("moe-hybrid: ", stderr);
        vfprintf(stderr, fmt, ap);
        fputc('\n', stderr);
        va_end(ap);
    }

    // the real zone: gpu_temp_fn, else sysfs
    float read_live() const { return P.gpu_temp_fn ? P.gpu_temp_fn(P.gpu_temp_user_data) : moe_hybrid_read_gpu_temp_c(); }
    // routing: a fixed gpu_temp_c first
    float read_temp() const { return moe_hybrid_zone_known(P.gpu_temp_c) ? P.gpu_temp_c : read_live(); }
    // during a GPU chunk (heat stop): the real zone when it is known, so a fixed gpu_temp_c cannot switch the stop
    // off; the fixed value only where no real zone can be read (then no real reading stops the chunk)
    float read_watch() const {
        const float z = read_live();
        return moe_hybrid_zone_known(z) || !moe_hybrid_zone_known(P.gpu_temp_c) ? z : P.gpu_temp_c;
    }

    long long mem_avail() const { return P.test_mem_avail_kb >= -1 ? P.test_mem_avail_kb : moe_hybrid_mem_avail_kb(); }
    std::atomic<bool> cancel_req{false};
    bool cancelled() const { return cancel_req.load() || (P.cancel_flag && P.cancel_flag->load()); }
    std::atomic<long long> guard_mem_test{-2};
    long long guard_mem() const { const long long t = guard_mem_test.load(); return t >= -1 ? t : moe_hybrid_mem_avail_kb(); }

    static bool progress_cb(float, void * ud) { return !((impl *) ud)->g_cancel.load(); }

    llama_model_params g_mparams() {
        llama_model_params mp = P.mparams;
        mp.devices      = nullptr;                 // all devices of the build (the OpenCL one on the phone)
        if (ggml_backend_reg_by_name("HTP")) {     // except the NPU (a GPU-type device): it must get no layers of model G
            g_devs.clear();
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                const auto t = ggml_backend_dev_type(d); // what the default selection takes: GPU and IGPU devices
                if (ggml_backend_dev_backend_reg(d) != ggml_backend_reg_by_name("HTP") &&
                    (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
                    g_devs.push_back(d);
                }
            }
            g_devs.push_back(nullptr);
            mp.devices = g_devs.data();
        }
        mp.n_gpu_layers = P.gpu_ngl;
        mp.lazy_mode    = LLAMA_LAZY_MODE_ON;      // the experts must never be placed on the GPU by the loader
        mp.progress_callback           = progress_cb;
        mp.progress_callback_user_data = this;
        return mp;
    }

    llama_model * load_g() {
        if (P.test_fail == 1) {
            return nullptr;
        }
        try {
            return llama_model_load_from_file(P.model_path.c_str(), g_mparams());
        } catch (const std::exception & e) {
            log("model G load: %s", e.what());
            return nullptr;
        }
    }

    // joins a background load; model_g is then the result (or stays as it was)
    void join_g() {
        if (g_thread.joinable()) {
            g_thread.join();
            if (g_result) {
                model_g  = g_result;
                g_result = nullptr;
            }
        }
    }

    void free_g() {
        g_cancel = true;
        join_g();
        g_cancel = false;
        if (model_g) {
            llama_model_free(model_g);
            model_g = nullptr;
        }
    }

    void free_c_ctx() {
        if (ctx_c) {
            llama_free(ctx_c);
            hook(ctx_c, false, false);
            ctx_c = nullptr;
        }
    }

    bool make_c_ctx() {
        if (ctx_c) {
            return true;
        }
        const double t = now_ms();
        try {
            ctx_c = llama_init_from_model(model_c, P.cparams);
        } catch (const std::exception & e) {
            log("decode context: %s", e.what());
            ctx_c = nullptr;
        }
        st.cpu_ctx_ms += now_ms() - t;
        if (ctx_c) {
            ctx_gen++;
            hook(ctx_c, true, false);
        }
        return ctx_c != nullptr;
    }

    int n_past() const {
        return ctx_c ? (int) llama_memory_seq_pos_max(llama_get_memory(ctx_c), 0) + 1 : 0;
    }

    // tokens [from, to) of tok at positions pos0 + i, in batches of the context's n_batch; logits for the last
    // one when `last`. fail_batch >= 0: the test hook's batch index that reports an error.
    // stop_of: checked before every batch but the first (cancel): -7 with the batches before it kept.
    static int read(llama_context * ctx, const llama_token * tok, int from, int to, int pos0, bool last, int fail_batch = -1,
                    const impl * stop_of = nullptr) {
        const int nb = std::max(1, (int) llama_n_batch(ctx));
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        int rc = 0, ib = 0;
        for (int off = from; off < to && rc == 0; off += nb, ++ib) {
            const int end = std::min(to, off + nb);
            if (stop_of && off > from && stop_of->cancelled()) {
                rc = -7;
                break;
            }
            llama_batch_ext_clear(b);
            for (int i = off; i < end && rc == 0; ++i) {
                const int32_t   idx = llama_batch_ext_add_token(b, 0, tok[i]);
                const llama_pos pos = pos0 + i;
                if (idx < 0 || !llama_batch_ext_set_pos(b, idx, &pos) || !llama_batch_ext_set_output_logits(b, idx, last && i == to - 1)) {
                    rc = -1;
                }
            }
            if (rc == 0 && ib == fail_batch) {
                rc = -3;
            }
            if (rc == 0) {
                rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
            }
        }
        llama_batch_ext_free(b);
        return rc;
    }

    // The GPU route for tokens [0, n_g) of the chunk. true: the decode context holds the conversation plus
    // tokens [0, n_g), n_g possibly made smaller (heat stop at a ubatch boundary). false: `why` says what failed; the decode context holds the conversation as before the call
    // (restored from the saved state), or does not exist if even that failed (*fatal).
    bool gpu_read(const llama_token * tok, int & n_g, int ubatch, float temp0, std::string & why, bool * fatal) {
        *fatal = false;
        const int pos0 = n_past();
        std::vector<uint8_t> saved, state;
        llama_context * ctx_g = nullptr;
        auto fail = [&](const std::string & m) {
            why = m;
            if (ctx_g) {
                llama_free(ctx_g);
                hook(ctx_g, false, true);
                ctx_g = nullptr;
            }
            free_g();
            if (!make_c_ctx()) {
                *fatal = true;
                return false;
            }
            if (!saved.empty() && (llama_state_seq_set_data(ctx_c, saved.data(), saved.size(), 0) == 0 || n_past() != pos0)) {
                *fatal = true; // the conversation cannot be restored
            }
            return false;
        };

        // 1. the conversation so far leaves the decode context; the context (its pool) is freed
        double t = now_ms();
        if (ctx_c && pos0 > 0) {
            saved.resize(llama_state_seq_get_size(ctx_c, 0));
            const size_t n = llama_state_seq_get_data(ctx_c, saved.data(), saved.size(), 0);
            if (n == 0) {
                why = "state out of the decode context failed";
                return false; // nothing was changed
            }
            saved.resize(n);
        }
        free_c_ctx();
        st.to_gpu_ms = now_ms() - t;

        // 2. model G
        t = now_ms();
        join_g();
        if (!model_g) {
            model_g = load_g();
            n_fg_loads += model_g != nullptr;
        }
        st.gpu_load_ms = now_ms() - t;
        if (!model_g) {
            return fail("model G did not load");
        }

        // 3. the stage-only context, and the conversation into it
        t = now_ms();
        llama_context_params cg = P.cparams;
        cg.n_ubatch = (uint32_t) ubatch;
        cg.n_batch  = std::max(cg.n_batch, cg.n_ubatch) / cg.n_ubatch * cg.n_ubatch; // whole ubatches: no short one in the middle of a chunk
        cg.moe_trace                = nullptr;
        cg.moe_flash                = P.model_path.c_str();
        cg.moe_flash_size           = 0;
        cg.moe_flash_gpu_stage      = P.stage_path.c_str();
        cg.moe_flash_gpu_stage_sets = P.gpu_sets == 2 ? 2 : 1;
        cg.moe_flash_stage_only     = true;
        if (P.test_fail != 2) {
            try {
                ctx_g = llama_init_from_model(model_g, cg);
            } catch (const std::exception & e) {
                return fail(std::string("GPU context: ") + e.what());
            }
        }
        if (ctx_g) {
            hook(ctx_g, true, true);
        }
        if (!ctx_g) {
            return fail("GPU context was not created (see the log line above: device, memory or expert file)");
        }
        if (!saved.empty()) {
            if (llama_state_seq_set_data(ctx_g, saved.data(), saved.size(), 0) == 0 ||
                    (int) llama_memory_seq_pos_max(llama_get_memory(ctx_g), 0) + 1 != pos0) {
                return fail("state into the GPU context failed");
            }
        }
        st.gpu_ctx_ms = now_ms() - t;

        // 4. the chunk, one ubatch per call. The last ubatch must have 2 rows or more (the engine refuses a 1-row
        // graph): the caller chose n_g so; a refusal comes back as an error code, an exception of a backend is caught
        // here. The zone is read during the chunk (heat_watch); before each ubatch the GPU part ends when a reading
        // reached temp_gpu_stop_c, or (policy.heat_predict, off by default) when the last reading + the largest rise
        // within one ubatch would reach it.
        t = now_ms();
        int rc = 0, done = 0;
        try {
            heat_watch hw(*this, temp0);
            llama_set_abort_callback(ctx_g, heat_watch::abort_cb, &hw);
            struct abort_off { // destroyed before hw, also when an exception leaves the block: no callback to a dead hw
                llama_context * c;
                ~abort_off() { llama_set_abort_callback(c, nullptr, nullptr); }
            } abort_guard{ ctx_g };
            const float lim = P.policy.temp_gpu_stop_c;
            float ub_start = temp0;
            auto boundary = [&]() { // after a ubatch: one reading, the rise of that ubatch learned
                hw.sample();
                std::lock_guard<std::mutex> l(hw.mu);
                if (!hw.unreadable) {
                    heat_rise_c = std::max(heat_rise_c, hw.max_ub - ub_start);
                }
                ub_start  = hw.last;
                hw.max_ub = hw.last;
            };
            for (int ib = 0; done < n_g && rc == 0; ++ib) {
                if (ib > 0) {
                    boundary();
                    std::lock_guard<std::mutex> l(hw.mu);
                    const int rest = n_g - done;
                    if (hw.unreadable) {
                        log("GPU zone unreadable or not finite during the chunk after %d of %d GPU rows: the decode context reads the other %d", done, n_g, rest);
                        st.heat_stop = true;
                    } else if (hw.stop) {
                        log("GPU zone %.1f C >= %.1f C after %d of %d GPU rows: the decode context reads the other %d (now %.1f C, %d readings)",
                            hw.max_chunk, lim, done, n_g, rest, hw.last, hw.n_samples);
                        st.heat_stop = true;
                    } else if (P.policy.heat_predict && hw.last + heat_rise_c >= lim) {
                        log("GPU zone %.1f C + largest rise in one ubatch %.1f C >= %.1f C after %d of %d GPU rows: the decode context reads the other %d",
                            hw.last, heat_rise_c, lim, done, n_g, rest);
                        st.heat_stop = st.heat_pred = true;
                    }
                    if (st.heat_stop) {
                        break;
                    }
                }
                if (hw.guard()) { // cancel or memory guard, before this ubatch
                    st.stopped = hw.halt_str();
                    log("GPU part stopped (%s%s) before GPU ubatch %d after %d of %d GPU rows: kept, the other %d not read (-7)",
                        st.stopped, hw.halt.load() == 2 ? (", MemAvailable " + std::to_string(hw.halt_mem_kb) + " kB").c_str() : "",
                        ib + 1, done, n_g, n_g - done);
                    break;
                }
                // the first ubatch of the chunk is smaller (policy.ubatch_first); no piece may leave a 1-row tail
                const int first = P.policy.ubatch_first;
                int end = std::min(n_g, done + (ib == 0 && first > 0 && first < ubatch ? first : ubatch));
                if (n_g - end == 1 && end - done > 2) {
                    end--;
                }
                rc = read(ctx_g, tok, done, end, pos0, false, P.test_fail == 3 && ib == (n_g > ubatch ? 1 : 0) ? 0 : -1);
                if (rc == 0) {
                    done = end;
                } else if (rc == 2 && (hw.stop || hw.halt.load())) {
                    // stopped inside the ubatch: llama_decode removed the ubatch's KV cells (positions >= pos0 + done)
                    rc = 0;
                    if (hw.halt.load()) {
                        st.stopped = hw.halt_str();
                        log("GPU part stopped (%s%s) inside GPU ubatch %d (graph stopped) after %d of %d GPU rows: kept, the other %d not read (-7)",
                            st.stopped, hw.halt.load() == 2 ? (", MemAvailable " + std::to_string(hw.halt_mem_kb) + " kB").c_str() : "",
                            ib + 1, done, n_g, n_g - done);
                    } else {
                    st.heat_stop = st.heat_mid = true;
                    {
                        std::lock_guard<std::mutex> l(hw.mu);
                        if (hw.unreadable) {
                            log("GPU zone unreadable or not finite inside GPU ubatch %d (graph stopped) after %d of %d GPU rows: the decode context reads the other %d",
                                ib + 1, done, n_g, n_g - done);
                        } else {
                            log("GPU zone %.1f C >= %.1f C inside GPU ubatch %d (graph stopped) after %d of %d GPU rows: the decode context reads the other %d (%d readings)",
                                hw.max_chunk, lim, ib + 1, done, n_g, n_g - done, hw.n_samples);
                        }
                        heat_rise_c = std::max(heat_rise_c, hw.max_ub - ub_start);
                    }
                    }
                    llama_synchronize(ctx_g);
                    if ((int) llama_memory_seq_pos_max(llama_get_memory(ctx_g), 0) + 1 != pos0 + done) {
                        rc = -6; // the aborted ubatch left cells behind: not used (fallback below)
                    }
                    break;
                }
            }
            llama_set_abort_callback(ctx_g, nullptr, nullptr);
            if (rc == 0 && !st.heat_stop && !*st.stopped) {
                boundary(); // the last ubatch's rise
            }
            if (rc == 0) {
                llama_synchronize(ctx_g);
            }
            std::lock_guard<std::mutex> l(hw.mu);
            st.heat_max_c   = hw.max_chunk;
            st.heat_samples = hw.n_samples;
        } catch (const std::exception & e) {
            return fail(std::string("GPU prompt batch: ") + e.what());
        }
        if (rc != 0) {
            return fail("GPU prompt batch failed with code " + std::to_string(rc));
        }
        gpu_used = true;
        st.gpu_read_ms = now_ms() - t;
        n_g = done;

        // 5. hand-off: state out, GPU context freed, model G freed unless it may stay, decode context, state in
        t = now_ms();
        size_t n = 0;
        if (P.test_fail != 4) {
            state.resize(llama_state_seq_get_size(ctx_g, 0));
            n = state.empty() ? 0 : llama_state_seq_get_data(ctx_g, state.data(), state.size(), 0);
        }
        if (n == 0) {
            return fail("state out of the GPU context failed");
        }
        state.resize(n);
        st.state_bytes = n;
        llama_free(ctx_g);
        hook(ctx_g, false, true);
        ctx_g = nullptr;
        const bool keep = !release_req && (P.keep_gpu_model == 1 || (P.keep_gpu_model < 0 && moe_hybrid_keep_gpu_model(P.policy, mem_avail(), false)));
        if (!keep) {
            free_g();
        }
        st.gpu_model_kept = keep;
        std::vector<uint8_t>().swap(saved); // the GPU's state is complete: the old one is not needed for a fallback
        if (!make_c_ctx()) {
            why    = "decode context was not created after the GPU read";
            *fatal = true;
            return false;
        }
        // test 5 fails after the copy, so the decode context then holds a state that must not be used
        if (llama_state_seq_set_data(ctx_c, state.data(), state.size(), 0) == 0 || P.test_fail == 5 || n_past() != pos0 + n_g) {
            why    = "state into the decode context failed";
            *fatal = true;
            return false;
        }
        st.handoff_ms = now_ms() - t;
        return true;
    }
};

moe_hybrid_session::moe_hybrid_session() : p(new impl) {}

moe_hybrid_session::~moe_hybrid_session() {
    p->free_c_ctx();
    {
        std::lock_guard<std::mutex> l(p->g_mu);
        p->free_g();
    }
    if (p->model_c) {
        llama_model_free(p->model_c);
    }
}

std::unique_ptr<moe_hybrid_session> moe_hybrid_session::create(const moe_hybrid_params & params, std::string * err) {
    std::unique_ptr<moe_hybrid_session> s(new moe_hybrid_session());
    impl & I = *s->p;
    I.P = params;
    I.guard_mem_test = params.test_guard_mem_kb;
    // strings the parameters point at are copied; other pointers (kv_overrides, callbacks) must outlive the session
    if (params.cparams.moe_flash_policy) {
        I.policy_str = params.cparams.moe_flash_policy;
        I.P.cparams.moe_flash_policy = I.policy_str.c_str();
    }
    if (params.cparams.moe_trace) {
        I.trace_str = params.cparams.moe_trace;
        I.P.cparams.moe_trace = I.trace_str.c_str();
    }
    if (params.cparams.moe_flash) {
        I.P.cparams.moe_flash = I.P.model_path.c_str();
    }
    {   // an override may only make the heat stop stricter
        const moe_hybrid_policy asked = I.P.policy, d;
        const int c = moe_hybrid_heat_clamp(I.P.policy);
        if (c & MOE_HYBRID_CLAMP_LIMIT) {
            I.log("heat stop %.1f C is above the default: %.1f C used", asked.temp_gpu_stop_c, d.temp_gpu_stop_c);
        }
        if (c & MOE_HYBRID_CLAMP_K) {
            I.log("heat stop after %d readings is above the default: %d used", asked.heat_stop_k, d.heat_stop_k);
        }
        if (c & MOE_HYBRID_CLAMP_WINDOW) {
            I.log("heat stop window %d ms is below the default: %d ms used", asked.heat_stop_window_ms, d.heat_stop_window_ms);
        }
        if (c & MOE_HYBRID_CLAMP_GAP) {
            I.log("heat stop gap %d ms is above the default: %d ms used", asked.heat_stop_gap_ms, d.heat_stop_gap_ms);
        }
    }
    I.P.cparams.moe_flash_gpu_stage  = ""; // no GPU staging in the decode context, whatever the environment says
    I.P.cparams.moe_flash_stage_only = false;
    I.P.mparams.devices      = I.no_dev;
    I.P.mparams.n_gpu_layers = 0;

    // the GPU side: every reason not to use it is known before anything is loaded
    std::string why;
    if (params.gpu == MOE_HYBRID_GPU_OFF) {
        why = "off";
    } else if (params.stage_path.empty()) {
        why = "no expert file in the GPU layout";
    } else if (!params.cparams.moe_flash) {
        why = "the decode context does not use the engine (moe_flash is not set): the experts would be placed on the GPU";
    } else if (params.stage_path != "host") {
        bool have_cl = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
            have_cl = have_cl || (reg && strstr(ggml_backend_reg_name(reg), "OpenCL") != nullptr);
        }
        if (!have_cl) {
            why = "this build has no OpenCL device";
        } else {
            std::string e;
            const auto chk = moe_gpu_layout::moe_gpu_stage_check(params.stage_path, params.model_path, &e);
            if (chk == moe_gpu_layout::STAGE_BAD) {
                why = "expert file refused: " + e;
            } else if (chk == moe_gpu_layout::STAGE_NO_SUM && params.require_sum) {
                why = "expert file " + params.stage_path + " has no integrity block (tools/moe-gpupack stamp)";
            }
        }
    }
    if (why.empty() && params.gpu == MOE_HYBRID_GPU_ON && !moe_hybrid_zone_known(I.read_temp())) {
        why = "GPU zone unknown (no gpu_temp_fn, /sys/class/thermal not readable, or not finite)"; // auto: logged at the first long chunk
    }
    I.gpu_ok  = why.empty();
    I.gpu_why = why;
    if (!I.gpu_ok && params.gpu == MOE_HYBRID_GPU_ON) {
        if (err) { *err = "GPU prompt path not available: " + why; }
        return nullptr;
    }
    if (!I.gpu_ok && params.gpu != MOE_HYBRID_GPU_OFF) {
        I.log("GPU prompt path not available (%s); prompts stay on the CPU", why.c_str());
    }

    // model G starts loading next to the decode model when asked for (2), or when memory lets it stay (1)
    if (params.preload_gpu == 2) {
        s->preload_gpu(true);
    }
    try {
        I.model_c = llama_model_load_from_file(I.P.model_path.c_str(), I.P.mparams);
    } catch (const std::exception & e) {
        if (err) { *err = e.what(); }
        return nullptr;
    }
    if (!I.model_c) {
        if (err) { *err = "cannot load " + I.P.model_path; }
        return nullptr;
    }
    // 1: decided only now, so that this check and the one at the first chunk (ingest()) see the same state: decode
    // model loaded, no decode context. Model G counts in full here and in part there (its load runs), so the
    // first chunk does not cancel a load this check allowed unless MemAvailable really fell meanwhile.
    if (params.preload_gpu == 1) {
        s->preload_gpu(false);
    }
    return s;
}

llama_model * moe_hybrid_session::model() { return p->model_c; }

llama_context * moe_hybrid_session::ctx() {
    p->make_c_ctx();
    return p->ctx_c;
}

int moe_hybrid_session::n_past() { return p->n_past(); }

int moe_hybrid_session::ctx_generation() const { return p->ctx_gen; }

void moe_hybrid_session::clear() {
    if (p->ctx_c) {
        llama_memory_clear(llama_get_memory(p->ctx_c), true);
    }
}

bool moe_hybrid_session::gpu_available(std::string * why) const {
    if (why) {
        *why = p->gpu_why;
    }
    return p->gpu_ok;
}

void moe_hybrid_session::disable_gpu(const char * why) {
    p->gpu_ok  = false;
    p->gpu_why = why ? why : "off";
    release_gpu();
}

void moe_hybrid_session::preload_gpu(bool force) {
    impl & I = *p;
    std::lock_guard<std::mutex> l(I.g_mu);
    if (!I.gpu_ok || I.model_g || I.g_thread.joinable()) {
        return;
    }
    // model G is not loaded yet: count its own size against what is free now
    const int64_t mem = I.mem_avail();
    const int64_t mem_after_g = mem < 0 ? mem : mem - I.P.policy.g_model_kb;
    if (!force && (I.P.keep_gpu_model == 0 || (I.P.keep_gpu_model < 0 && !moe_hybrid_keep_gpu_model(I.P.policy, mem_after_g, I.ctx_c != nullptr)))) {
        return; // model G could not stay next to the pool: it is loaded when a long chunk arrives
    }
    I.g_thread = std::thread([&I] {
        const double t = now_ms();
        I.g_result = I.load_g();
        if (I.g_result) {
            I.n_bg_loads++;
        }
        // ggml clock (ggml_time_us / 1000): lets a log line up per-token times with the end of the background read
        I.log("model G background load: start %.0f ms, end %.0f ms (ggml clock), %s", t, now_ms(), I.g_result ? "ok" : I.g_cancel.load() ? "cancelled" : "failed");
    });
}

void moe_hybrid_session::release_gpu() {
    std::lock_guard<std::mutex> l(p->g_mu);
    if (p->busy) {
        p->release_req = true; // ingest() runs: model G is freed when it returns
        return;
    }
    p->free_g();
}

const moe_hybrid_stats & moe_hybrid_session::stats() const {
    p->st.n_gpu_loads = p->n_fg_loads + p->n_bg_loads.load();
    return p->st;
}

void moe_hybrid_session::test_set_fail(int step) { p->P.test_fail = step; }

void moe_hybrid_session::test_set_guard_mem(long long kb) { p->guard_mem_test = kb; }

void moe_hybrid_session::set_cancel(bool on) { p->cancel_req = on; }

int moe_hybrid_session::ingest(const llama_token * tok, int n, bool logits_last, float gpu_temp_c) {
    impl & I = *p;
    impl::busy_scope busy(I);
    moe_hybrid_stats & st = I.st;
    const double t0 = now_ms();
    st.gpu = st.fell_back = st.gpu_model_kept = st.heat_stop = st.heat_pred = st.heat_mid = false;
    st.heat_max_c = -1000; st.heat_samples = 0;
    st.total_ms = 0;
    st.n_tokens = n; st.n_gpu = 0; st.ubatch = 0; st.threshold = 0; st.state_bytes = 0;
    st.to_gpu_ms = st.gpu_load_ms = st.gpu_ctx_ms = st.gpu_read_ms = st.handoff_ms = st.cpu_ctx_ms = st.cpu_read_ms = 0;
    st.why = "gpu-off";
    st.stopped = "";
    st.n_ingest++;
    if (n <= 0) {
        return 0;
    }
    if (I.cancelled()) {
        st.stopped = "cancel";
        I.log("chunk %d tokens: cancelled before it started: nothing read (-7)", n);
        return -7;
    }

    const long long mem = I.mem_avail();
    st.mem_avail_kb = mem;
    // src: the zone source a GPU chunk would read while it runs (heat stop). Unknown there = no GPU chunk, even
    // when the caller passed a value for the routing.
    const float src  = I.read_watch();
    const float temp = moe_hybrid_zone_known(gpu_temp_c) ? gpu_temp_c : moe_hybrid_zone_known(I.P.gpu_temp_c) ? I.P.gpu_temp_c : src;
    st.gpu_temp_c = temp;

    int n_g = 0;
    if (I.gpu_ok) {
        // the GPU reads the chunk but its last token (the CPU reads that one with logits); its last ubatch
        // must not be a single row
        moe_hybrid_situation s;
        s.gpu_model_loaded = I.model_g != nullptr || I.g_thread.joinable();
        s.gpu_used         = I.gpu_used;
        s.cpu_ctx          = I.ctx_c != nullptr;
        s.gpu_temp_c       = moe_hybrid_zone_known(src) ? temp : -1000;
        s.mem_avail_kb     = mem;
        s.pool_kb          = (long long) (I.P.cparams.moe_flash_size / 1024);
        s.ubatch_forced    = I.P.gpu_ubatch;
        s.n_new            = n - 1;
        moe_hybrid_decision d = moe_hybrid_decide(I.P.policy, s);
        if (d.why == MOE_HYBRID_TEMP_UNKNOWN && !I.temp_unknown_logged) {
            I.temp_unknown_logged = true;
            I.log("GPU zone unknown (no gpu_temp_fn, /sys/class/thermal not readable, or not finite): temp unknown, long chunks stay on the CPU");
        }
        st.why       = moe_hybrid_why_str(d.why);
        st.threshold = d.threshold;
        st.ubatch    = d.ubatch;
        if (d.gpu) {
            n_g = n - 1;
            if (n_g % d.ubatch == 1) {
                n_g--;
            }
            if (n_g < 2) {
                n_g = 0;
                st.why = "short";
            }
        }
        if (n_g > 0) {
            std::string why;
            bool fatal = false;
            if (I.gpu_read(tok, n_g, d.ubatch, temp, why, &fatal)) {
                st.gpu   = true;
                st.n_gpu = n_g;
                st.n_gpu_chunks++;
            } else {
                // one line; the GPU stays off for this session (a second failure would cost the same seconds again)
                I.log("GPU prompt path failed (%s); this chunk and later ones are read on the CPU", why.c_str());
                I.gpu_ok  = false;
                I.gpu_why = "failed earlier: " + why;
                st.fell_back = true;
                st.why       = "gpu-failed";
                st.n_fallbacks++;
                n_g = 0;
                if (fatal) {
                    I.log("the conversation could not be restored on the decode context");
                    if (I.ctx_c) {
                        llama_memory_clear(llama_get_memory(I.ctx_c), true); // empty, not half restored
                    }
                    return -4;
                }
            }
        }
    }
    if (!st.gpu && (I.model_g || I.g_thread.joinable()) && I.P.keep_gpu_model != 1 &&
            !(I.P.keep_gpu_model < 0 && moe_hybrid_keep_gpu_model(I.P.policy, mem, I.ctx_c != nullptr))) {
        // the chunk stays on the CPU (it never waits for a background load of model G), and model G may not
        // stay, or finish loading, next to the pool: memory got short since it was started
        I.free_g();
    }

    if (!I.make_c_ctx()) {
        return -5;
    }
    double t = now_ms();
    const int pos0 = I.n_past() - n_g;
    if (!*st.stopped && I.cancelled()) {
        st.stopped = "cancel"; // set after the GPU part or during a fallback: the decode context does not start
    }
    if (*st.stopped) {
        st.total_ms = now_ms() - t0;
        I.log("chunk %d tokens: stopped (%s) after %d tokens (%d on the GPU): the decode context holds them, the other %d are not read (-7)",
              n, st.stopped, n_g, n_g, n - n_g);
        return -7;
    }
    int rc = 0;
    st.n_cpu_logits_alone = 0;
    if (!st.gpu && I.P.cpu_same_split && logits_last && n >= 3) {
        // the GPU route's split: [0, m) without logits, then the rest with logits on the last token
        const int ub = std::max(1, (int) I.P.cparams.n_ubatch);
        int m = n - 1;
        if (m % ub == 1) {
            m--;
        }
        rc = impl::read(I.ctx_c, tok, 0, m, pos0, false, -1, &I);
        if (rc == 0) {
            rc = I.cancelled() ? -7 : impl::read(I.ctx_c, tok, m, n, pos0, true);
        }
        st.n_cpu_logits_alone = 1;
    } else {
        rc = impl::read(I.ctx_c, tok, n_g, n, pos0, logits_last, -1, &I);
        st.n_cpu_logits_alone = st.gpu && n - n_g == 1 ? 1 : 0;
    }
    st.cpu_read_ms = now_ms() - t;
    st.total_ms    = now_ms() - t0;
    if (rc == -7) {
        st.stopped = "cancel";
        I.log("chunk %d tokens: cancelled between the decode context's batches: %d of %d tokens read (-7)", n, I.n_past() - pos0, n);
    }
    if (I.P.verbose) {
        I.log("chunk %d tokens: %s (%s), threshold %d, ubatch %d, GPU zone %.1f C, MemAvailable %lld kB; gpu %d tokens in %.0f ms "
              "(to-gpu %.0f, model G %.0f, context %.0f, hand-off %.0f, kept %d), cpu %d tokens in %.0f ms, total %.0f ms",
              n, st.gpu ? "GPU" : "CPU", st.why, st.threshold == INT_MAX ? -1 : st.threshold, st.ubatch, temp, mem, st.n_gpu, st.gpu_read_ms,
              st.to_gpu_ms, st.gpu_load_ms, st.gpu_ctx_ms, st.handoff_ms, st.gpu_model_kept ? 1 : 0, n - n_g, st.cpu_read_ms, st.total_ms);
    }
    return rc;
}
