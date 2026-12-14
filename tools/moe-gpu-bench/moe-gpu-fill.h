// moe-gpu-fill.h: Gate 1.5 phases of moe-gpu-bench (included by moe-gpu-bench.cpp; uses its helpers and interposers).
//
//   pack     (no GPU) convert layers of the plain GGUF on the CPU and write a GPU-layout expert file (moe-gpu-layout.h)
//   cvt      CPU converter speed at 1..T threads; its output against what the corrected GPU conversion kernel wrote
//            for --layer, byte for byte; the file's copy of that layer against both
//   fio      fill a staging tensor from the file: O_DIRECT reads on --io-threads threads straight into the mapped
//            OpenCL weight buffer; alignment probes; the same reads into host RAM, through a bounce buffer, through
//            the page cache, and a memcpy fill for comparison
//   proof    fill layer A, compute, compare with the CPU result for A and for B; fill B, compare again; fill only the
//            quant regions of A over B's scales (must match neither); the outputs must follow the weights
//   partial  fill only the experts a batch uses (ids from the routing trace); time; output identical to a full fill
//   sustain  --cycles back-to-back (fill, GEMM) cycles over the file's layers, the fill of layer i+1 overlapped with
//            the GEMM of layer i on a second staging set (--overlap 1) or serial; optional CPU load (--busy 1)
//
// Staging set = what the engine's GPU staging buffer would be: gate_up and down each in an OpenCL buffer of their
// own (so that the scales region starts at buffer offset 0 and the quants region at a multiple of 4,096), plus the
// 128 per-expert scales of down. It is initialised once with the backend's own upload (which creates the regions and
// the image the kernels read); every later refill goes through clEnqueueMapBuffer.
#pragma once

#include "moe-gpu-layout.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace mgl = moe_gpu_layout;

struct fill_opts {
    std::string gpu_file, ids_all, fill_path = "direct", fill_mode = "full", pack_layers = "13,14,15", proof_layers = "13,15",
                fio_layers = "13,14,15";
    int    io_threads = 4, cvt_threads = 6, cycles = 180, overlap = 1, busy = 0, verify_every = 6, fio_reps = 3, fio_sweep = 1;
    size_t chunk = (size_t) 2 << 20;
};

static std::vector<int> parse_list(const std::string & s) {
    std::vector<int> v;
    for (size_t i = 0; i < s.size(); ) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) v.push_back(atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return v;
}

static uint8_t * alloc_pages(size_t n) { // 4096-aligned, zeroed (so the pages exist before any timing)
    void * p = nullptr;
    const size_t sz = mgl::pad(n ? n : 1);
    if (posix_memalign(&p, 4096, sz) != 0) {
        fprintf(stderr, "moe-gpu-bench: cannot allocate %zu bytes\n", sz);
        abort();
    }
    memset(p, 0, sz);
    return (uint8_t *) p;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

static void summary(const char * name, std::vector<double> v) {
    if (v.empty()) return;
    double sum = 0;
    for (double x : v) sum += x;
    std::sort(v.begin(), v.end());
    printf("metric: %s_ms=%.2f\nmetric: %s_ms_min=%.2f\nmetric: %s_ms_max=%.2f\nmetric: %s_ms_p90=%.2f\nmetric: %s_ms_mean=%.2f\nmetric: %s_n=%zu\n",
            name, median_of(v), name, v.front(), name, v.back(), name, v[std::min(v.size() - 1, (size_t) (v.size() * 0.9))], name, sum / v.size(),
            name, v.size());
    fflush(stdout);
}

// hottest gpu*, shell* and cpu-* thermal zones (degrees C) and the uptime, to line the phases up with the harness samples
static void thermal(const char * tag) {
    double gpu = 0, shell = 0, cpu = 0;
    for (int i = 0; i < 160; ++i) {
        char path[96], type[64] = "";
        snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/type", i);
        FILE * f = fopen(path, "r");
        if (!f) continue;
        if (!fgets(type, sizeof(type), f)) type[0] = 0;
        fclose(f);
        double * dst = strncmp(type, "gpu", 3) == 0 ? &gpu : strncmp(type, "shell", 5) == 0 ? &shell : strncmp(type, "cpu-", 4) == 0 ? &cpu : nullptr;
        if (!dst) continue;
        snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", i);
        f = fopen(path, "r");
        if (!f) continue;
        long t = 0;
        if (fscanf(f, "%ld", &t) == 1) *dst = std::max(*dst, t / 1000.0);
        fclose(f);
    }
    double up = 0;
    if (FILE * f = fopen("/proc/uptime", "r")) {
        if (fscanf(f, "%lf", &up) != 1) up = 0;
        fclose(f);
    }
    printf("metric: %s_gpu_max_c=%.1f\nmetric: %s_shell_max_c=%.1f\nmetric: %s_cpu_max_c=%.1f\nmetric: %s_uptime_s=%.2f\n", tag, gpu, tag, shell, tag,
            cpu, tag, up);
    fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------
// multi-layer ids (make_ids.py TRACE all OUT): 'MOEIDS02', u32 n_layers, u32 n_rows, u32 k, u32 n_expert, then per
// layer u32 layer, u32 src_layer (the trace layer the rows come from), rows of i32 ids[k], f32 w[k]
// ---------------------------------------------------------------------------------------------------------
static bool load_ids_all(const char * path, std::vector<routing> & by_layer) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    char magic[8];
    uint32_t h[4];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "MOEIDS02", 8) != 0 || fread(h, 4, 4, f) != 4) {
        fclose(f);
        return false;
    }
    bool ok = true;
    for (uint32_t l = 0; l < h[0] && ok; ++l) {
        uint32_t lh[2];
        ok = fread(lh, 4, 2, f) == 2;
        if (!ok) break;
        if (by_layer.size() <= lh[0]) by_layer.resize(lh[0] + 1);
        routing & r = by_layer[lh[0]];
        r.n_rows = h[1]; r.k = h[2]; r.n_expert = h[3]; r.layer = lh[0];
        r.ids.resize((size_t) r.n_rows * r.k);
        r.w.resize((size_t) r.n_rows * r.k);
        for (int i = 0; i < r.n_rows && ok; ++i) {
            ok = fread(&r.ids[(size_t) i * r.k], 4, r.k, f) == (size_t) r.k && fread(&r.w[(size_t) i * r.k], 4, r.k, f) == (size_t) r.k;
        }
        r.from_trace = ok;
    }
    fclose(f);
    return ok;
}

static std::vector<int> used_experts(const routing & r, int row0, int n, int k) {
    std::vector<char> u(r.n_expert, 0);
    for (int i = 0; i < n; ++i) for (int j = 0; j < k; ++j) u[r.ids[(size_t) (row0 + i) * r.k + j]] = 1;
    std::vector<int> v;
    for (int e = 0; e < r.n_expert; ++e) if (u[e]) v.push_back(e);
    return v;
}

// ---------------------------------------------------------------------------------------------------------
// GPU-layout expert file: reader
// ---------------------------------------------------------------------------------------------------------
struct gpu_file {
    std::string path;
    int  fd_direct = -1, fd_buf = -1;
    bool direct = false;
    mgl::file_header h{};
    std::vector<mgl::layer_entry> layers;

    const mgl::layer_entry * find(int layer) const {
        for (const auto & e : layers) if ((int) e.layer == layer) return &e;
        return nullptr;
    }
    bool open_file(const std::string & p) {
        path = p;
        fd_buf = open(p.c_str(), O_RDONLY);
        if (fd_buf < 0) return false;
        if (pread(fd_buf, &h, sizeof(h), 0) != (ssize_t) sizeof(h) || memcmp(h.magic, mgl::MAGIC, 8) != 0 || h.version != mgl::VERSION) return false;
        layers.resize(h.n_layers);
        if (pread(fd_buf, layers.data(), h.n_layers * sizeof(mgl::layer_entry), sizeof(h)) != (ssize_t) (h.n_layers * sizeof(mgl::layer_entry))) return false;
#ifdef O_DIRECT
        fd_direct = open(p.c_str(), O_RDONLY | O_DIRECT);
        direct = fd_direct >= 0;
#endif
        if (fd_direct < 0) fd_direct = open(p.c_str(), O_RDONLY);
#if defined(__APPLE__)
        fcntl(fd_direct, F_NOCACHE, 1);
#endif
        return fd_direct >= 0;
    }
    std::vector<float> scale(const mgl::layer_entry & e) const {
        std::vector<float> s(e.size[4] / 4);
        if (!s.empty() && pread(fd_buf, s.data(), e.size[4], e.off[4]) != (ssize_t) e.size[4]) s.clear();
        return s;
    }
};

// ---------------------------------------------------------------------------------------------------------
// pack: plain GGUF -> GPU-layout expert file, on the CPU
// ---------------------------------------------------------------------------------------------------------
static int count_expert_layers(const char * model) {
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(model, gp);
    if (!g) return 0;
    int n = 0;
    char name[128];
    for (;; ++n) {
        snprintf(name, sizeof(name), "blk.%d.ffn_gate_up_exps.weight", n);
        if (gguf_find_tensor(g, name) < 0) break;
    }
    gguf_free(g);
    ggml_free(meta);
    return n;
}

static bool pwrite_all(int fd, const uint8_t * p, size_t n, size_t off) {
    for (size_t done = 0; done < n; ) {
        const ssize_t w = pwrite(fd, p + done, std::min(n - done, (size_t) 8 << 20), (off_t) (off + done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        done += (size_t) w;
    }
    return true;
}

static void free_weights(weights_file & W) {
    free(W.gu); free(W.dn); free(W.dn_scale);
    W.gu = W.dn = nullptr; W.dn_scale = nullptr;
}

static int pack_main(const std::string & model, const std::string & out, std::vector<int> layers, int threads) {
    if (layers.empty()) {
        const int n = count_expert_layers(model.c_str());
        for (int i = 0; i < n; ++i) layers.push_back(i);
    }
    if (layers.empty() || out.empty()) {
        fprintf(stderr, "pack: no layers or no --gpu-file\n");
        return 2;
    }
    int  fd = -1;
    bool direct = false;
#ifdef O_DIRECT
    fd = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    direct = fd >= 0;
#endif
    if (fd < 0) fd = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "pack: cannot create %s: %s\n", out.c_str(), strerror(errno));
        return 1;
    }
    const size_t header_bytes = mgl::pad(sizeof(mgl::file_header) + layers.size() * sizeof(mgl::layer_entry));
    uint8_t * hdr = alloc_pages(header_bytes);
    mgl::file_header fh{};
    memcpy(fh.magic, mgl::MAGIC, 8);
    fh.version = mgl::VERSION; fh.header_bytes = (uint32_t) header_bytes; fh.align = mgl::ALIGN; fh.n_layers = (uint32_t) layers.size();
    fh.src_type = (uint32_t) GGML_TYPE_Q4_0;
    std::vector<mgl::layer_entry> table;
    uint8_t * img[4] = { nullptr, nullptr, nullptr, nullptr };
    uint8_t * sc = alloc_pages(mgl::ALIGN);
    size_t off = header_bytes, sz[5] = { 0, 0, 0, 0, 0 };
    std::vector<double> v_read, v_cvt, v_write;
    const double t_all = now_ms();
    for (size_t li = 0; li < layers.size(); ++li) {
        weights_file W;
        double t0 = now_ms();
        if (!load_weights(model.c_str(), layers[li], W)) return 1;
        const double t_read = now_ms() - t0;
        if (!img[0]) {
            sz[0] = mgl::d_bytes(W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]); sz[1] = mgl::q_bytes(W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
            sz[2] = mgl::d_bytes(W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]); sz[3] = mgl::q_bytes(W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
            for (int i = 0; i < 4; ++i) img[i] = alloc_pages(sz[i]);
            fh.n_expert = (uint32_t) W.ne_gu[2]; fh.n_embd = (uint32_t) W.ne_gu[0]; fh.n_ff = (uint32_t) W.ne_dn[0];
        }
        t0 = now_ms();
        mgl::convert_mt((const uint8_t *) W.gu, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2], img[0], img[1], threads);
        mgl::convert_mt((const uint8_t *) W.dn, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2], img[2], img[3], threads);
        const double t_cvt = now_ms() - t0;
        mgl::layer_entry e{};
        e.layer = (uint32_t) layers[li];
        e.flags = W.dn_scale ? 1 : 0;
        sz[4] = W.dn_scale ? W.n_dn_scale * 4 : 0;
        memset(sc, 0, mgl::ALIGN);
        if (W.dn_scale) memcpy(sc, W.dn_scale, sz[4]);
        t0 = now_ms();
        const size_t layer_start = off;
        for (int i = 0; i < 5; ++i) {
            const uint8_t * p = i < 4 ? img[i] : sc;
            const size_t n = mgl::pad(sz[i]);
            e.off[i] = off; e.size[i] = sz[i];
            if (n && !pwrite_all(fd, p, n, off)) {
#ifdef O_DIRECT
                if (direct) { // some filesystems refuse O_DIRECT writes: fall back to buffered writes
                    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_DIRECT);
                    direct = false;
                    if (pwrite_all(fd, p, n, off)) { off += n; continue; }
                }
#endif
                fprintf(stderr, "pack: write failed at %zu: %s\n", off, strerror(errno));
                return 1;
            }
            off += n;
        }
        if (!direct) {
            fsync(fd);
#ifdef POSIX_FADV_DONTNEED
            posix_fadvise(fd, layer_start, off - layer_start, POSIX_FADV_DONTNEED);
#endif
        }
        const double t_write = now_ms() - t0;
        fh.layer_bytes = off - layer_start;
        table.push_back(e);
        v_read.push_back(t_read); v_cvt.push_back(t_cvt); v_write.push_back(t_write);
        printf("info: pack layer %d: read %.0f ms, convert %.0f ms (%d threads), write %.0f ms, MemAvailable %.0f MB\n", layers[li], t_read, t_cvt,
                threads, t_write, avail_mb());
        fflush(stdout);
        free_weights(W);
    }
    fh.file_bytes = off;
    memcpy(hdr, &fh, sizeof(fh));
    memcpy(hdr + sizeof(fh), table.data(), table.size() * sizeof(mgl::layer_entry));
    if (!pwrite_all(fd, hdr, header_bytes, 0)) {
        fprintf(stderr, "pack: header write failed: %s\n", strerror(errno));
        return 1;
    }
    fsync(fd);
    close(fd);
    const double total = now_ms() - t_all;
    printf("info: wrote %s: %zu layers, %zu bytes\n", out.c_str(), layers.size(), off);
    printf("metric: pack_layers=%zu\nmetric: pack_file_mb=%.1f\nmetric: pack_layer_mb=%.2f\nmetric: pack_direct_write=%d\nmetric: pack_total_s=%.2f\n",
            layers.size(), off / 1e6, fh.layer_bytes / 1e6, (int) direct, total / 1e3);
    summary("pack_read", v_read);
    summary("pack_convert", v_cvt);
    summary("pack_write", v_write);
    printf("metric: pack_write_gbps=%.2f\nmetric: rss_hwm_mb=%.0f\n", fh.layer_bytes / 1e6 / median_of(v_write), hwm_mb());
    for (int i = 0; i < 4; ++i) free(img[i]);
    free(sc);
    free(hdr);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// I/O pool: n threads doing pread at fixed file offsets (the engine's moe_flash_io in miniature)
// ---------------------------------------------------------------------------------------------------------
struct io_job { uint8_t * dst; size_t off, len; const uint8_t * src; };

struct io_pool {
    enum { DIRECT = 0, BOUNCE = 1, COPY = 2 }; // pread into dst | pread into an aligned bounce buffer, then memcpy | memcpy from src
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv_work, cv_done;
    std::vector<io_job> jobs;
    size_t next = 0, remaining = 0;
    int    fd = -1, mode = DIRECT;
    bool   stop = false;
    double t_start = 0, t_done = 0;
    int    n_err = 0, first_errno = 0;
    size_t short_reads = 0;

    explicit io_pool(int n) {
        for (int i = 0; i < std::max(1, n); ++i) th.emplace_back(&io_pool::worker, this);
    }
    ~io_pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : th) t.join();
    }
    void start(int fd_, int mode_, std::vector<io_job> && j) {
        std::lock_guard<std::mutex> lk(m);
        jobs = std::move(j);
        next = 0; remaining = jobs.size(); fd = fd_; mode = mode_; n_err = 0; first_errno = 0; short_reads = 0;
        t_start = t_done = now_ms();
        cv_work.notify_all();
    }
    double wait() { // ms from start() to the end of the last job
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return remaining == 0; });
        return t_done - t_start;
    }
    void worker() {
        uint8_t * bounce = nullptr;
        size_t bounce_sz = 0;
        for (;;) {
            io_job j;
            int f, md;
            {
                std::unique_lock<std::mutex> lk(m);
                cv_work.wait(lk, [&] { return stop || next < jobs.size(); });
                if (stop) break;
                j = jobs[next++];
                f = fd; md = mode;
            }
            int err = 0;
            bool is_short = false;
            if (md == COPY) {
                memcpy(j.dst, j.src, j.len);
            } else {
                uint8_t * to = j.dst;
                if (md == BOUNCE) {
                    if (bounce_sz < j.len) {
                        free(bounce);
                        bounce = alloc_pages(j.len);
                        bounce_sz = j.len;
                    }
                    to = bounce;
                }
                for (size_t done = 0; done < j.len; ) {
                    const ssize_t n = pread(f, to + done, j.len - done, (off_t) (j.off + done));
                    if (n < 0 && errno == EINTR) continue;
                    if (n < 0) { err = errno; break; }
                    if (n == 0) { is_short = true; break; }
                    done += (size_t) n;
                }
                if (md == BOUNCE && !err) memcpy(j.dst, bounce, j.len);
            }
            {
                std::lock_guard<std::mutex> lk(m);
                if (err) { if (!n_err) first_errno = err; n_err++; }
                short_reads += is_short;
                if (--remaining == 0) {
                    t_done = now_ms();
                    cv_done.notify_all();
                }
            }
        }
        free(bounce);
    }
};

static void add_jobs(std::vector<io_job> & jobs, uint8_t * dst_base, const uint8_t * src_base, size_t file_base, size_t beg, size_t end, size_t chunk) {
    for (size_t a = beg; a < end; ) {
        const size_t b = std::min(end, (a / chunk + 1) * chunk); // pieces end at multiples of the chunk
        jobs.push_back({ dst_base + a, file_base + a, b - a, src_base ? src_base + a : nullptr });
        a = b;
    }
}

// Jobs for one layer. dst[i] = where region i (gu_d, gu_q, dn_d, dn_q) goes, nullptr = skip the region.
// used = nullptr: whole regions. Else only those experts: a quant expert is whole pages; an expert's scales are
// widened to whole pages and overlapping ranges are merged, so no page is written twice.
static size_t build_fill(std::vector<io_job> & jobs, const mgl::layer_entry & E, uint8_t * const dst[4], uint8_t * const src[4], size_t chunk,
        const std::vector<int> * used, int n_expert) {
    size_t bytes = 0;
    for (int i = 0; i < 4; ++i) {
        if (!dst[i]) continue;
        if (!used) {
            add_jobs(jobs, dst[i], src ? src[i] : nullptr, E.off[i], 0, E.size[i], chunk);
            bytes += E.size[i];
            continue;
        }
        const size_t pe = E.size[i] / n_expert;
        size_t a0 = 0, b0 = 0;
        bool open_range = false;
        auto flush = [&]() {
            if (open_range) {
                add_jobs(jobs, dst[i], src ? src[i] : nullptr, E.off[i], a0, b0, chunk);
                bytes += b0 - a0;
            }
        };
        for (int e : *used) {
            const size_t a = ((size_t) e * pe) & ~(size_t) 4095, b = std::min((size_t) E.size[i], mgl::pad((size_t) (e + 1) * pe));
            if (open_range && a <= b0) {
                b0 = std::max(b0, b);
            } else {
                flush();
                a0 = a; b0 = b; open_range = true;
            }
        }
        flush();
    }
    return bytes;
}

static int path_mode(const std::string & p) { return p == "bounce" ? io_pool::BOUNCE : p == "memcpy" ? io_pool::COPY : io_pool::DIRECT; }
static int path_fd(const gpu_file & F, const std::string & p) { return p == "buffered" ? F.fd_buf : F.fd_direct; }

// ---------------------------------------------------------------------------------------------------------
// cvt: CPU converter speed; its bytes against the GPU's and the file's
// ---------------------------------------------------------------------------------------------------------
static void cvt_cpu(const weights_file & W, int threads, uint8_t * img[4]) {
    const size_t src_bytes = W.nb_gu + W.nb_dn;
    auto conv = [&](int nt) {
        const double t0 = now_ms();
        mgl::convert_mt((const uint8_t *) W.gu, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2], img[0], img[1], nt);
        mgl::convert_mt((const uint8_t *) W.dn, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2], img[2], img[3], nt);
        return now_ms() - t0;
    };
    conv(threads); // warm-up
    std::vector<int> nts = { 1, 2, 4, threads };
    std::sort(nts.begin(), nts.end());
    nts.erase(std::unique(nts.begin(), nts.end()), nts.end());
    for (int nt : nts) {
        std::vector<double> v;
        for (int i = 0; i < 3; ++i) v.push_back(conv(nt));
        char name[32];
        snprintf(name, sizeof(name), "cvt_t%d", nt);
        stats(name, v);
        printf("metric: cvt_t%d_gbps=%.2f\n", nt, src_bytes / 1e6 / median_of(v));
    }
    // the NEON path against the plain C++ reference, first two experts of each tensor
    size_t diff = 0;
    for (int t = 0; t < 2; ++t) {
        const int64_t * ne = t ? W.ne_dn : W.ne_gu;
        const size_t nd = mgl::d_bytes(ne[0], ne[1], 2), nq = mgl::q_bytes(ne[0], ne[1], 2);
        std::vector<uint8_t> d(nd), q(nq);
        const double t0 = now_ms();
        mgl::convert_scalar((const uint8_t *) (t ? W.dn : W.gu), ne[0], ne[1], 0, 2, d.data(), q.data());
        if (t == 0) printf("metric: cvt_scalar_gbps=%.3f\n", (double) ne[0] / 32 * ne[1] * 2 * 18 / 1e6 / (now_ms() - t0));
        for (size_t i = 0; i < nd; ++i) diff += d[i] != img[2 * t][i];
        for (size_t i = 0; i < nq; ++i) diff += q[i] != img[2 * t + 1][i];
    }
    printf("metric: cvt_neon_vs_scalar_diff_bytes=%zu\n", diff);
    fflush(stdout);
}

static size_t diff_bytes(const uint8_t * a, const uint8_t * b, size_t n, size_t * first) {
    if (memcmp(a, b, n) == 0) return 0;
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (!d && first) *first = i;
            d++;
        }
    }
    return d;
}

static const char * const k_region_names[4] = { "gu_d", "gu_q", "dn_d", "dn_q" };

struct route_inputs { std::vector<float> probs, w; }; // router probabilities [n_expert, N] and weights [k, N] of one batch

#ifdef MOE_GPU_BENCH_OPENCL
// ---------------------------------------------------------------------------------------------------------
// staging set
// ---------------------------------------------------------------------------------------------------------
struct stage_region { cl_mem parent = nullptr; size_t origin = 0, size = 0; uint8_t * map = nullptr; };

struct stage_set {
    ggml_context * ctx[3] = { nullptr, nullptr, nullptr };
    ggml_backend_buffer_t buf[3] = { nullptr, nullptr, nullptr };
    ggml_tensor * gu = nullptr, * dn = nullptr, * sc = nullptr;
    stage_region rg[4]; // gu_d, gu_q, dn_d, dn_q
    std::vector<std::pair<cl_mem, void *>> maps;
    moe_graph      G;
    ggml_gallocr_t ga = nullptr;
};

static bool make_stage_set(ggml_backend_t gpu, const weights_file & W, const std::string & nm_gu, const std::string & nm_dn, stage_set & S, int idx) {
    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    for (int i = 0; i < 3; ++i) S.ctx[i] = ggml_init(ip);
    S.gu = ggml_new_tensor_3d(S.ctx[0], GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
    S.dn = ggml_new_tensor_3d(S.ctx[1], GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
    S.sc = W.dn_scale ? ggml_new_tensor_1d(S.ctx[2], GGML_TYPE_F32, W.n_dn_scale) : nullptr;
    ggml_set_name(S.gu, nm_gu.c_str());
    ggml_set_name(S.dn, nm_dn.c_str());
    for (int i = 0; i < (S.sc ? 3 : 2); ++i) {
        S.buf[i] = ggml_backend_alloc_ctx_tensors(S.ctx[i], gpu); // one OpenCL buffer per tensor
        if (!S.buf[i]) {
            printf("info: staging set %d: buffer %d allocation failed\nmetric: stage_alloc_failed=1\n", idx, i);
            return false;
        }
    }
    g_subs.clear();
    g_rec_sub = true;
    const double t0 = now_ms();
    ggml_backend_tensor_set(S.gu, W.gu, 0, W.nb_gu); // creates the d / q sub-buffers and the q image (and converts on the GPU)
    ggml_backend_synchronize(gpu);
    ggml_backend_tensor_set(S.dn, W.dn, 0, W.nb_dn);
    ggml_backend_synchronize(gpu);
    g_rec_sub = false;
    printf("metric: stage%d_init_upload_ms=%.1f\n", idx, now_ms() - t0);
    if (S.sc) ggml_backend_tensor_set(S.sc, W.dn_scale, 0, ggml_nbytes(S.sc));
    if (g_subs.size() != 4 || g_subs[0].parent != g_subs[1].parent || g_subs[2].parent != g_subs[3].parent ||
        g_subs[1].origin != g_subs[0].origin + g_subs[0].size || g_subs[3].origin != g_subs[2].origin + g_subs[2].size) {
        printf("info: staging set %d: unexpected sub-buffer layout (%zu sub-buffers); is the device on the A8X MoE path?\nmetric: stage_layout_failed=1\n",
                idx, g_subs.size());
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        S.rg[i].parent = g_subs[i].parent; S.rg[i].origin = g_subs[i].origin; S.rg[i].size = g_subs[i].size;
        size_t psz = 0;
        cl_mem_flags pf = 0;
        clGetMemObjectInfo(S.rg[i].parent, CL_MEM_SIZE, sizeof(psz), &psz, nullptr);
        clGetMemObjectInfo(S.rg[i].parent, CL_MEM_FLAGS, sizeof(pf), &pf, nullptr);
        printf("info: staging set %d region %s: buffer of %zu bytes (ALLOC_HOST_PTR %d), origin %zu (mod 4096: %zu), size %zu (mod 4096: %zu)\n", idx,
                k_region_names[i], psz, (int) ((pf & CL_MEM_ALLOC_HOST_PTR) != 0), S.rg[i].origin, S.rg[i].origin % 4096, S.rg[i].size, S.rg[i].size % 4096);
    }
    return true;
}

static void free_stage_set(stage_set & S) {
    if (S.ga) ggml_gallocr_free(S.ga);
    if (S.G.ctx) ggml_free(S.G.ctx);
    for (int i = 0; i < 3; ++i) {
        if (S.buf[i]) ggml_backend_buffer_free(S.buf[i]);
        if (S.ctx[i]) ggml_free(S.ctx[i]);
    }
}

enum { MAP_D = 1, MAP_Q = 2, MAP_ALL = 3 };

// one map call per OpenCL buffer (the scales and quants regions of a tensor are adjacent)
static bool map_set(stage_set & S, int what = MAP_ALL, cl_map_flags flags = CL_MAP_WRITE_INVALIDATE_REGION) {
    for (int t = 0; t < 2; ++t) {
        stage_region & d = S.rg[2 * t], & q = S.rg[2 * t + 1];
        const size_t origin = (what & MAP_D) ? d.origin : q.origin, end = (what & MAP_Q) ? q.origin + q.size : d.origin + d.size;
        cl_int err = 0;
        void * p = clEnqueueMapBuffer(g_queue, d.parent, CL_TRUE, flags, origin, end - origin, 0, nullptr, nullptr, &err);
        if (!p || err != CL_SUCCESS) {
            printf("info: clEnqueueMapBuffer failed: %d\nmetric: map_failed=1\n", (int) err);
            return false;
        }
        S.maps.push_back({ d.parent, p });
        d.map = (what & MAP_D) ? (uint8_t *) p : nullptr;
        q.map = (what & MAP_Q) ? (uint8_t *) p + (q.origin - origin) : nullptr;
    }
    return true;
}

static void unmap_set(stage_set & S) {
    cl_event ev[4];
    cl_uint n = 0;
    for (auto & mp : S.maps) {
        if (clEnqueueUnmapMemObject(g_queue, mp.first, mp.second, 0, nullptr, &ev[n]) == CL_SUCCESS) n++;
    }
    if (n) {
        clWaitForEvents(n, ev);
        for (cl_uint i = 0; i < n; ++i) clReleaseEvent(ev[i]);
    }
    S.maps.clear();
    for (int i = 0; i < 4; ++i) S.rg[i].map = nullptr;
}

static bool stage_graph(ggml_backend_t gpu, stage_set & S, int N, int k) {
    S.G  = build_graph(S.gu, S.dn, S.sc, N, k, true, false);
    // as the scheduler does: ask the backend about every node first (the backend builds its argsort kernel in supports_op)
    for (int i = 0; i < ggml_graph_n_nodes(S.G.gf); ++i) {
        ggml_tensor * t = ggml_graph_node(S.G.gf, i);
        if (!ggml_backend_supports_op(gpu, t)) {
            printf("info: staging graph: op %s (%s) is NOT supported by this backend\nmetric: stage_graph_unsupported=1\n", ggml_op_name(t->op), t->name);
            return false;
        }
    }
    S.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    if (!ggml_gallocr_alloc_graph(S.ga, S.G.gf)) {
        printf("info: staging graph: compute buffer allocation failed\nmetric: stage_graph_alloc_failed=1\n");
        return false;
    }
    printf("metric: stage_compute_buf_mb=%.1f\n", ggml_gallocr_get_buffer_size(S.ga, 0) / 1e6);
    return true;
}

struct step_times { double in = 0, gemm = 0, out = 0; };

// write the inputs (activations, router probabilities and weights, per-expert scale of down), compute, wait, read the result
static step_times gpu_step(ggml_backend_t gpu, stage_set & S, const std::vector<float> & x, const route_inputs & in, const std::vector<float> & scale,
        std::vector<float> & out) {
    step_times T;
    double t0 = now_ms();
    ggml_backend_tensor_set(S.G.x, x.data(), 0, ggml_nbytes(S.G.x));
    ggml_backend_tensor_set(S.G.w, in.w.data(), 0, ggml_nbytes(S.G.w));
    ggml_backend_tensor_set(S.G.probs, in.probs.data(), 0, ggml_nbytes(S.G.probs));
    if (S.sc && !scale.empty()) ggml_backend_tensor_set(S.sc, scale.data(), 0, ggml_nbytes(S.sc));
    ggml_backend_synchronize(gpu);
    double t1 = now_ms();
    T.in = t1 - t0;
    const ggml_status st = ggml_backend_graph_compute(gpu, S.G.gf);
    ggml_backend_synchronize(gpu);
    t0 = now_ms();
    T.gemm = t0 - t1;
    if (st != GGML_STATUS_SUCCESS) printf("info: graph_compute returned %d\n", (int) st);
    out.resize(ggml_nelements(S.G.out));
    ggml_backend_tensor_get(S.G.out, out.data(), 0, ggml_nbytes(S.G.out));
    T.out = now_ms() - t0;
    return T;
}
#endif // MOE_GPU_BENCH_OPENCL

static std::vector<float> make_x(int n_embd, int N) {
    std::vector<float> x((size_t) n_embd * N);
    g_rng = 2026;
    for (float & v : x) v = (urand() + urand() + urand() + urand() - 2.0f) * 1.7320508f;
    return x;
}

// CPU reference: one compute of the same graph, plain Q4_0 weights used in place
struct cpu_ref {
    ggml_context * wctx = nullptr;
    ggml_tensor * gu = nullptr, * dn = nullptr, * sc = nullptr;
    ggml_backend_buffer_t b[3] = { nullptr, nullptr, nullptr };
    moe_graph      G;
    ggml_gallocr_t ga = nullptr;

    bool init(ggml_backend_t cpu, const weights_file & W, int N, int k) {
        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        wctx = ggml_init(ip);
        gu = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
        dn = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
        sc = W.dn_scale ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W.n_dn_scale) : nullptr;
        ggml_set_name(gu, W.name_gu.c_str());
        ggml_set_name(dn, W.name_dn.c_str());
        b[0] = ggml_backend_cpu_buffer_from_ptr(W.gu, W.nb_gu);
        b[1] = ggml_backend_cpu_buffer_from_ptr(W.dn, W.nb_dn);
        ggml_backend_tensor_alloc(b[0], gu, W.gu);
        ggml_backend_tensor_alloc(b[1], dn, W.dn);
        if (sc) {
            b[2] = ggml_backend_cpu_buffer_from_ptr(W.dn_scale, W.n_dn_scale * 4);
            ggml_backend_tensor_alloc(b[2], sc, W.dn_scale);
        }
        G  = build_graph(gu, dn, sc, N, k, true, false);
        ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        return ggml_gallocr_alloc_graph(ga, G.gf);
    }
    double compute(ggml_backend_t cpu, const std::vector<float> & x, const std::vector<float> & probs, const std::vector<float> & w, std::vector<float> * out) {
        ggml_backend_tensor_set(G.x, x.data(), 0, ggml_nbytes(G.x));
        ggml_backend_tensor_set(G.w, w.data(), 0, ggml_nbytes(G.w));
        ggml_backend_tensor_set(G.probs, probs.data(), 0, ggml_nbytes(G.probs));
        const double t0 = now_ms();
        ggml_backend_graph_compute(cpu, G.gf);
        const double ms = now_ms() - t0;
        if (out) {
            out->resize(ggml_nelements(G.out));
            ggml_backend_tensor_get(G.out, out->data(), 0, ggml_nbytes(G.out));
        }
        return ms;
    }
    void free_all() {
        if (ga) ggml_gallocr_free(ga);
        if (G.ctx) ggml_free(G.ctx);
        for (auto x : b) if (x) ggml_backend_buffer_free(x);
        if (wctx) ggml_free(wctx);
    }
};

static double rel_rms(const std::vector<float> & a, const std::vector<float> & ref) {
    if (a.empty() || a.size() != ref.size()) return -1;
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - ref[i];
        se += d * d;
        sr += (double) ref[i] * ref[i];
    }
    return sr > 0 ? std::sqrt(se / sr) : -1;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return -1;
    double mx = 0;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, (double) std::fabs(a[i] - b[i]));
    return mx;
}

// ---------------------------------------------------------------------------------------------------------
// the Gate 1.5 phases
// ---------------------------------------------------------------------------------------------------------
static int fill_main(const std::string & model, const std::string & phases, const std::string & spoof, bool fix_cvt, int hostptr_mb, int layer,
        const run_opts & o, const routing & r_single, const std::string & wname, const fill_opts & fo) {
    gpu_file F;
    const bool have_file = !fo.gpu_file.empty() && F.open_file(fo.gpu_file);
    if (!fo.gpu_file.empty()) {
        printf("metric: gpu_file_ok=%d\n", (int) have_file);
        if (have_file) {
            printf("info: %s: %u layers, %u experts, n_embd %u, n_ff %u, %.2f MB per layer, O_DIRECT open %s\n", F.path.c_str(), F.h.n_layers, F.h.n_expert,
                    F.h.n_embd, F.h.n_ff, F.h.layer_bytes / 1e6, F.direct ? "ok" : "FAILED (buffered fd used)");
            printf("metric: gpu_file_layers=%u\nmetric: gpu_file_direct=%d\n", F.h.n_layers, (int) F.direct);
        }
    }
    std::vector<routing> by_layer;
    if (!fo.ids_all.empty()) {
        printf("metric: ids_all_ok=%d\n", (int) load_ids_all(fo.ids_all.c_str(), by_layer));
    }
    auto route_for = [&](int L) -> const routing & {
        if (L >= 0 && L < (int) by_layer.size() && by_layer[L].from_trace && by_layer[L].n_rows >= o.N && by_layer[L].k >= o.k) return by_layer[L];
        return r_single;
    };

    weights_file W;
    if (!load_weights(model.c_str(), layer, W)) return 1;
    const int n_embd = (int) W.ne_gu[0], n_expert = (int) W.ne_gu[2];
    const std::string nm_gu = W.name_gu + (wname == "as" ? ".as" : ""), nm_dn = W.name_dn + (wname == "as" ? ".as" : "");
    const size_t rsz[4] = { mgl::d_bytes(W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]), mgl::q_bytes(W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]),
                            mgl::d_bytes(W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]), mgl::q_bytes(W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]) };
    const size_t layer_bytes = rsz[0] + rsz[1] + rsz[2] + rsz[3];
    printf("metric: layer_mb=%.2f\nmetric: n_rows=%d\nmetric: k=%d\nmetric: io_threads=%d\nmetric: chunk_kib=%zu\n", layer_bytes / 1e6, o.N, o.k,
            fo.io_threads, fo.chunk >> 10);

    const std::vector<float> x = make_x(n_embd, o.N);
    auto make_route = [&](const routing & r, int row0, route_inputs & in) {
        in.probs.assign((size_t) n_expert * o.N, 0.0f);
        in.w.resize((size_t) o.k * o.N);
        for (int i = 0; i < o.N; ++i) {
            float ws = 0;
            for (int j = 0; j < o.k; ++j) {
                in.probs[(size_t) i * n_expert + r.ids[(size_t) (row0 + i) * r.k + j]] = 1.0f - 0.01f * j;
                ws += r.w[(size_t) (row0 + i) * r.k + j];
            }
            for (int j = 0; j < o.k; ++j) in.w[(size_t) i * o.k + j] = r.w[(size_t) (row0 + i) * r.k + j] / (ws > 0 ? ws : 1.0f);
        }
    };

    // CPU side of "cvt" (also runs in a build without OpenCL)
    uint8_t * cpu_img[4] = { nullptr, nullptr, nullptr, nullptr };
    if (has(phases, "cvt")) {
        for (int i = 0; i < 4; ++i) cpu_img[i] = alloc_pages(rsz[i]);
        cvt_cpu(W, fo.cvt_threads, cpu_img);
    }

#ifndef MOE_GPU_BENCH_OPENCL
    (void) spoof; (void) fix_cvt; (void) hostptr_mb; (void) have_file; (void) make_route; (void) x;
    printf("info: built without OpenCL: only the CPU part of cvt ran\n");
#else
    g_spoof_to = spoof == "none" ? "" : spoof;
    g_fix_cvt = fix_cvt;
    g_hostptr_min = (size_t) hostptr_mb << 20;
    double t0 = now_ms();
    ggml_backend_t gpu = ggml_backend_opencl_init();
    if (!gpu) {
        printf("info: ggml_backend_opencl_init failed\nmetric: gpu_init_failed=1\n");
        return 1;
    }
    stage_set S[2];
    if (!make_stage_set(gpu, W, nm_gu, nm_dn, S[0], 0)) return 1;
    printf("metric: gpu_init_ms=%.1f\nmetric: gpu_fix_cvt=%d\nmetric: gpu_fix_cvt_calls=%d\nmetric: gpu_hostptr_mb=%d\nmetric: gpu_hostptr_buffers=%d\n",
            now_ms() - t0, (int) g_fix_cvt, g_fix_cvt_calls, hostptr_mb, g_hostptr_hits);
    printf("info: device '%s', spoof '%s' (%d strings rewritten)\n", ggml_backend_dev_description(ggml_backend_get_device(gpu)),
            g_spoof_to.empty() ? "none" : g_spoof_to.c_str(), g_spoof_hits);
    const std::vector<float> scale_w(W.dn_scale ? W.dn_scale : nullptr, W.dn_scale ? W.dn_scale + W.n_dn_scale : nullptr);

    // ---- cvt: the CPU converter's bytes against the GPU conversion kernel's (and the file's) ---------------
    if (has(phases, "cvt")) {
        uint8_t * tmp = alloc_pages(rsz[1]);
        size_t total_gpu = 0, total_file_gpu = 0, total_file_cpu = 0;
        const mgl::layer_entry * E = have_file ? F.find(layer) : nullptr;
        for (int i = 0; i < 4; ++i) {
            const cl_int err = clEnqueueReadBuffer(g_queue, S[0].rg[i].parent, CL_TRUE, S[0].rg[i].origin, S[0].rg[i].size, tmp, 0, nullptr, nullptr);
            size_t first = 0;
            const size_t d = S[0].rg[i].size != rsz[i] ? (size_t) -1 : diff_bytes(cpu_img[i], tmp, rsz[i], &first);
            printf("metric: cvt_vs_gpu_%s_diff_bytes=%zu\nmetric: cvt_vs_gpu_%s_bytes=%zu\n", k_region_names[i], d, k_region_names[i], rsz[i]);
            if (d) printf("info: cvt %s: read err %d, GPU region size %zu, CPU region size %zu, first differing byte %zu\n", k_region_names[i], (int) err,
                    S[0].rg[i].size, rsz[i], first);
            total_gpu += d;
            if (E) { // the file's copy of this layer against the GPU's bytes (in tmp) and the CPU converter's
                uint8_t * fb = alloc_pages(rsz[i]);
                size_t got = 0;
                while (got < E->size[i]) {
                    const ssize_t n = pread(F.fd_buf, fb + got, E->size[i] - got, E->off[i] + got);
                    if (n <= 0) break;
                    got += n;
                }
#ifdef POSIX_FADV_DONTNEED
                posix_fadvise(F.fd_buf, E->off[i], E->size[i], POSIX_FADV_DONTNEED);
#endif
                const size_t dg = got != rsz[i] ? (size_t) -1 : diff_bytes(fb, tmp, rsz[i], nullptr);
                const size_t dc = got != rsz[i] ? (size_t) -1 : diff_bytes(fb, cpu_img[i], rsz[i], nullptr);
                printf("metric: file_vs_gpu_%s_diff_bytes=%zu\nmetric: file_vs_cpu_%s_diff_bytes=%zu\n", k_region_names[i], dg, k_region_names[i], dc);
                total_file_gpu += dg; total_file_cpu += dc;
                free(fb);
            }
        }
        printf("metric: cvt_vs_gpu_diff_bytes=%zu\nmetric: cvt_vs_gpu_checked_mb=%.2f\n", total_gpu, layer_bytes / 1e6);
        if (E) {
            printf("metric: file_vs_gpu_diff_bytes=%zu\nmetric: file_vs_cpu_diff_bytes=%zu\n", total_file_gpu, total_file_cpu);
            const std::vector<float> fs = F.scale(*E);
            size_t ds = fs.size() != scale_w.size();
            for (size_t i = 0; i < fs.size() && i < scale_w.size(); ++i) ds += fs[i] != scale_w[i];
            printf("metric: file_down_scale_diff=%zu\n", ds);
        }
        free(tmp);
        for (int i = 0; i < 4; ++i) { free(cpu_img[i]); cpu_img[i] = nullptr; }
    }

    const bool need_file = has(phases, "fio") || has(phases, "proof") || has(phases, "partial") || has(phases, "sustain");
    if (need_file && !have_file) {
        printf("info: no usable --gpu-file: fio / proof / partial / sustain skipped\nmetric: fill_skipped=1\n");
    }
    const std::string path = fo.fill_path;
    bool s0_initial = true; // set 0 still holds the weights of the initial upload
    // fill set S from the file (whole layer or only `used`), blocking; returns the read time, total with map + unmap in *total
    io_pool pool(fo.io_threads);
    auto fill_blocking = [&](io_pool & P, stage_set & St, const mgl::layer_entry & E, const std::vector<int> * used, int what, const std::string & pth,
            size_t chunk, uint8_t * const host[4], double * total, size_t * bytes) {
        const double ta = now_ms();
        if (!map_set(St, what)) return -1.0;
        s0_initial = false;
        uint8_t * dst[4] = { St.rg[0].map, St.rg[1].map, St.rg[2].map, St.rg[3].map };
        std::vector<io_job> jobs;
        const size_t nb = build_fill(jobs, E, dst, pth == "memcpy" ? host : nullptr, chunk, used, n_expert);
        P.start(path_fd(F, pth), path_mode(pth), std::move(jobs));
        const double ms = P.wait();
        unmap_set(St);
        if (total) *total = now_ms() - ta;
        if (bytes) *bytes = nb;
        if (P.n_err || P.short_reads) {
            printf("info: fill of layer %u (%s): %d read errors (first errno %d: %s), %zu short reads\n", E.layer, pth.c_str(), P.n_err, P.first_errno,
                    strerror(P.first_errno), P.short_reads);
            printf("metric: fill_errors=%d\nmetric: fill_first_errno=%d\n", P.n_err + (int) P.short_reads, P.first_errno);
        }
        return ms;
    };

    // ---- fio: flash -> mapped GPU buffer ------------------------------------------------------------------
    if (has(phases, "fio") && have_file) {
        std::vector<const mgl::layer_entry *> Ls;
        for (int l : parse_list(fo.fio_layers)) if (const mgl::layer_entry * e = F.find(l)) Ls.push_back(e);
        if (Ls.empty()) Ls.push_back(&F.layers[0]);
        const mgl::layer_entry & E0 = *Ls[0];
        bool sizes_ok = true;
        for (int i = 0; i < 4; ++i) sizes_ok &= E0.size[i] == rsz[i] && E0.size[i] % 4096 == 0 && E0.off[i] % 4096 == 0;
        printf("metric: fio_file_regions_page_aligned=%d\n", (int) sizes_ok);

        // 1. where the mapping lands, and what O_DIRECT says about it
        bool aligned = false;
        if (map_set(S[0], MAP_ALL, CL_MAP_WRITE)) {
            aligned = true;
            for (int i = 0; i < 4; ++i) {
                printf("info: mapped %s at %p (mod 4096: %zu)\n", k_region_names[i], (void *) S[0].rg[i].map, (size_t) ((uintptr_t) S[0].rg[i].map % 4096));
                aligned &= (uintptr_t) S[0].rg[i].map % 4096 == 0;
            }
            printf("metric: fio_map_page_aligned=%d\n", (int) aligned);
            auto probe = [&](const char * name, int fd, uint8_t * dst, size_t len, size_t off) {
                errno = 0;
                const ssize_t n = pread(fd, dst, len, (off_t) off);
                const int e = n < 0 ? errno : 0;
                printf("info: probe %s: pread(%zu bytes at file offset %zu into %p) = %zd%s%s\n", name, len, off, (void *) dst, n, e ? ", " : "",
                        e ? strerror(e) : "");
                printf("metric: fio_probe_%s_ok=%d\nmetric: fio_probe_%s_errno=%d\n", name, (int) (n == (ssize_t) len), name, e);
                return n == (ssize_t) len;
            };
            uint8_t * hostbuf = alloc_pages(2 << 20);
            uint8_t * q = S[0].rg[1].map;
            probe("direct_host", F.fd_direct, hostbuf, 2 << 20, E0.off[1]);                   // reference: aligned host memory
            const bool ok = probe("direct_map", F.fd_direct, q, 2 << 20, E0.off[1]);          // the mapped GPU pointer, everything aligned
            if (ok) printf("metric: fio_probe_direct_map_diff_bytes=%zu\n", diff_bytes(q, hostbuf, 2 << 20, nullptr));
            probe("direct_map_dst_plus_512", F.fd_direct, q + 512, 4096, E0.off[1]);          // destination not page aligned
            probe("direct_map_off_plus_512", F.fd_direct, q, 4096, E0.off[1] + 512);          // file offset not block aligned
            probe("direct_map_len_512", F.fd_direct, q, 512, E0.off[1]);                      // length not block aligned
            probe("direct_host_dst_plus_512", F.fd_direct, hostbuf + 512, 4096, E0.off[1]);   // same, host memory
            probe("buffered_map", F.fd_buf, q + 512, 4096, E0.off[1] + 512);                  // page cache: no alignment rule
            free(hostbuf);
            unmap_set(S[0]);
        }

        // 2. timed fills of whole layers
        uint8_t * host[4];
        for (int i = 0; i < 4; ++i) host[i] = alloc_pages(rsz[i]);
        auto host_fill = [&](io_pool & P, const mgl::layer_entry & E, const std::string & pth, size_t chunk) {
            std::vector<io_job> jobs;
            build_fill(jobs, E, host, nullptr, chunk, nullptr, n_expert);
            P.start(path_fd(F, pth), path_mode(pth), std::move(jobs));
            return P.wait();
        };
        std::vector<double> v_host, v_map, v_map_total, v_bounce, v_buf, v_cp1, v_cp4;
        size_t map_diff = 0;
        for (int rep = 0; rep < fo.fio_reps; ++rep) {
            for (const mgl::layer_entry * E : Ls) {
                v_host.push_back(host_fill(pool, *E, "direct", fo.chunk)); // flash speed: O_DIRECT into ordinary aligned memory
                double total = 0;
                const double ms = fill_blocking(pool, S[0], *E, nullptr, MAP_ALL, "direct", fo.chunk, nullptr, &total, nullptr);
                if (ms < 0) break;
                v_map.push_back(ms);
                v_map_total.push_back(total);
                if (rep == 0 && pool.n_err == 0) { // did the bytes arrive? mapped content against the host copy of the same layer
                    if (map_set(S[0], MAP_ALL, CL_MAP_READ)) {
                        for (int i = 0; i < 4; ++i) map_diff += diff_bytes(S[0].rg[i].map, host[i], rsz[i], nullptr);
                        unmap_set(S[0]);
                    }
                }
                v_bounce.push_back(fill_blocking(pool, S[0], *E, nullptr, MAP_ALL, "bounce", fo.chunk, nullptr, nullptr, nullptr));
            }
        }
        printf("metric: fio_direct_map_errors=%d\nmetric: fio_direct_map_diff_bytes=%zu\n", pool.n_err, map_diff);
        summary("fio_direct_host", v_host);            // 4 threads, O_DIRECT, aligned host RAM
        summary("fio_direct_map", v_map);              // 4 threads, O_DIRECT, destination = the mapping
        summary("fio_direct_map_total", v_map_total);  // the same including map + unmap
        summary("fio_bounce_map", v_bounce);           // 4 threads, O_DIRECT into a bounce buffer, memcpy into the mapping
        if (!v_host.empty()) printf("metric: fio_direct_host_gbps=%.2f\n", layer_bytes / 1e6 / median_of(v_host));
        if (!v_map.empty())  printf("metric: fio_direct_map_gbps=%.2f\n", layer_bytes / 1e6 / median_of(v_map));
        for (const mgl::layer_entry * E : Ls) { // through the page cache, cold (the cached pages are dropped before and after)
#ifdef POSIX_FADV_DONTNEED
            posix_fadvise(F.fd_buf, E->off[0], F.h.layer_bytes, POSIX_FADV_DONTNEED);
#endif
            v_buf.push_back(fill_blocking(pool, S[0], *E, nullptr, MAP_ALL, "buffered", fo.chunk, nullptr, nullptr, nullptr));
#ifdef POSIX_FADV_DONTNEED
            posix_fadvise(F.fd_buf, E->off[0], F.h.layer_bytes, POSIX_FADV_DONTNEED);
#endif
        }
        summary("fio_buffered_map", v_buf);
        {   // memcpy from host RAM into the mapping (Gate 1's "zero-copy fill"), 1 thread and the pool's threads
            host_fill(pool, *Ls.back(), "direct", fo.chunk);
            io_pool one(1);
            for (int rep = 0; rep < 3; ++rep) {
                double total = 0;
                fill_blocking(one, S[0], *Ls.back(), nullptr, MAP_ALL, "memcpy", fo.chunk, host, &total, nullptr);
                v_cp1.push_back(total);
                fill_blocking(pool, S[0], *Ls.back(), nullptr, MAP_ALL, "memcpy", fo.chunk, host, &total, nullptr);
                v_cp4.push_back(total);
            }
            summary("fio_memcpy_map_1t", v_cp1);
            summary("fio_memcpy_map_pool", v_cp4);
        }
        if (W.gu) { // CPU conversion of the plain layer (already in host RAM) straight into the mapping: the "no second file" route
            for (int nt : { 1, 4, fo.cvt_threads }) {
                std::vector<double> v;
                for (int rep = 0; rep < 3; ++rep) {
                    const double ta = now_ms();
                    if (!map_set(S[0])) break;
                    mgl::convert_mt((const uint8_t *) W.gu, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2], S[0].rg[0].map, S[0].rg[1].map, nt);
                    mgl::convert_mt((const uint8_t *) W.dn, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2], S[0].rg[2].map, S[0].rg[3].map, nt);
                    unmap_set(S[0]);
                    v.push_back(now_ms() - ta);
                }
                char name[48];
                snprintf(name, sizeof(name), "fio_convert_into_map_t%d", nt);
                summary(name, v);
            }
            if (const mgl::layer_entry * E = F.find(layer)) { // the bytes it left in GPU memory against the file's copy of the layer
                host_fill(pool, *E, "direct", fo.chunk);
                size_t d = 0;
                if (map_set(S[0], MAP_ALL, CL_MAP_READ)) {
                    for (int i = 0; i < 4; ++i) d += diff_bytes(S[0].rg[i].map, host[i], rsz[i], nullptr);
                    unmap_set(S[0]);
                }
                printf("metric: fio_convert_into_map_vs_file_diff_bytes=%zu\n", d);
            }
        }
        if (fo.fio_sweep) { // I/O thread count and chunk size, direct into the mapping
            for (int nt : { 1, 2, 6, 8 }) {
                io_pool P(nt);
                std::vector<double> v;
                for (const mgl::layer_entry * E : Ls) v.push_back(fill_blocking(P, S[0], *E, nullptr, MAP_ALL, "direct", fo.chunk, nullptr, nullptr, nullptr));
                char name[48];
                snprintf(name, sizeof(name), "fio_direct_map_t%d", nt);
                summary(name, v);
            }
            for (size_t kib : { 256, 1024, 8192, 32768 }) {
                std::vector<double> v;
                for (const mgl::layer_entry * E : Ls) v.push_back(fill_blocking(pool, S[0], *E, nullptr, MAP_ALL, "direct", kib << 10, nullptr, nullptr, nullptr));
                char name[48];
                snprintf(name, sizeof(name), "fio_direct_map_chunk%zuk", kib);
                summary(name, v);
            }
        }
        for (int i = 0; i < 4; ++i) free(host[i]);
        printf("metric: fio_memavail_mb=%.0f\n", avail_mb());
    }

    const bool need_graph = have_file && (has(phases, "proof") || has(phases, "partial") || has(phases, "sustain"));
    bool graph_ok = false;
    if (need_graph) {
        graph_ok = stage_graph(gpu, S[0], o.N, o.k);
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, o.threads);

    // ---- proof: the outputs follow the weights ------------------------------------------------------------
    if (has(phases, "proof") && graph_ok) {
        const std::vector<int> pl = parse_list(fo.proof_layers);
        const mgl::layer_entry * EA = pl.size() > 0 ? F.find(pl[0]) : nullptr, * EB = pl.size() > 1 ? F.find(pl[1]) : nullptr;
        if (!EA || !EB) {
            printf("info: proof: layers %s are not both in the file\nmetric: proof_skipped=1\n", fo.proof_layers.c_str());
        } else {
            route_inputs in;
            make_route(route_for(layer), 0, in); // one set of ids (layer --layer's) for every weight set
            std::vector<float> ref[2], out, out_init;
            std::vector<float> sc[2] = { F.scale(*EA), F.scale(*EB) };
            for (int i = 0; i < 2; ++i) { // CPU plain Q4_0 references from the GGUF
                weights_file Wl;
                if (!load_weights(model.c_str(), pl[i], Wl)) return 1;
                cpu_ref C;
                if (C.init(cpu, Wl, o.N, o.k)) C.compute(cpu, x, in.probs, in.w, &ref[i]);
                size_t ds = 0;
                for (size_t j = 0; j < sc[i].size() && j < Wl.n_dn_scale; ++j) ds += sc[i][j] != Wl.dn_scale[j];
                printf("metric: proof_file_scale_diff_l%d=%zu\n", pl[i], ds);
                C.free_all();
                free_weights(Wl);
            }
            printf("metric: proof_cpu_a_vs_cpu_b_rel_rms=%.4f\n", rel_rms(ref[0], ref[1])); // how different the two layers' outputs are
            if (s0_initial) { // the set still holds --layer's weights from the initial upload: must match neither A nor B
                gpu_step(gpu, S[0], x, in, scale_w, out_init);
                printf("metric: proof_init_vs_cpu_a_rel_rms=%.4f\nmetric: proof_init_vs_cpu_b_rel_rms=%.4f\n", rel_rms(out_init, ref[0]), rel_rms(out_init, ref[1]));
            }
            auto step = [&](const char * tag, const mgl::layer_entry & E, int what, const std::vector<float> & s) {
                const double ms = fill_blocking(pool, S[0], E, nullptr, what, path, fo.chunk, nullptr, nullptr, nullptr);
                gpu_step(gpu, S[0], x, in, s, out);
                size_t bad = 0;
                for (float v : out) bad += !std::isfinite(v);
                printf("metric: proof_%s_fill_ms=%.2f\nmetric: proof_%s_vs_cpu_a_rel_rms=%.5f\nmetric: proof_%s_vs_cpu_b_rel_rms=%.5f\nmetric: proof_%s_nonfinite=%zu\n",
                        tag, ms, tag, rel_rms(out, ref[0]), tag, rel_rms(out, ref[1]), tag, bad);
                fflush(stdout);
            };
            step("fill_a", *EA, MAP_ALL, sc[0]);        // must match A, not B
            step("fill_b", *EB, MAP_ALL, sc[1]);        // must match B, not A
            step("fill_a_again", *EA, MAP_ALL, sc[0]);  // and A again
            step("b_quants_only", *EB, MAP_Q, sc[0]);   // B's quants under A's scales: must match neither
            step("b_scales_too", *EB, MAP_D, sc[1]);    // now B's scales as well: must match B
            printf("metric: proof_layer_a=%d\nmetric: proof_layer_b=%d\n", pl[0], pl[1]);
        }
    }

    // ---- partial: only the experts the batch uses ---------------------------------------------------------
    if (has(phases, "partial") && graph_ok) {
        std::vector<const mgl::layer_entry *> Ls;
        for (int l : parse_list(fo.fio_layers)) if (const mgl::layer_entry * e = F.find(l)) Ls.push_back(e);
        std::vector<double> v_part, v_full, v_frac, v_used;
        double worst = 0;
        for (size_t li = 0; li < Ls.size(); ++li) {
            const mgl::layer_entry & E = *Ls[li], & other = *Ls[(li + 1) % Ls.size()];
            const routing & r = route_for((int) E.layer);
            const std::vector<int> used = used_experts(r, 0, o.N, o.k);
            const std::vector<float> s = F.scale(E);
            route_inputs in;
            make_route(r, 0, in);
            std::vector<float> out_part, out_full;
            size_t nb = 0;
            double ms = 0, total = 0;
            for (int rep = 0; rep < 3; ++rep) {
                fill_blocking(pool, S[0], other, nullptr, MAP_ALL, path, fo.chunk, nullptr, nullptr, nullptr); // stale content: another layer
                ms = fill_blocking(pool, S[0], E, &used, MAP_ALL, path, fo.chunk, nullptr, &total, &nb);
                v_part.push_back(total);
            }
            gpu_step(gpu, S[0], x, in, s, out_part);
            v_full.push_back(fill_blocking(pool, S[0], E, nullptr, MAP_ALL, path, fo.chunk, nullptr, nullptr, nullptr));
            gpu_step(gpu, S[0], x, in, s, out_full);
            const double d = max_abs_diff(out_part, out_full);
            worst = std::max(worst, d);
            v_frac.push_back((double) nb / layer_bytes);
            v_used.push_back((double) used.size());
            printf("info: partial layer %u: %zu of %d experts used (ids %s), %.1f MB of %.1f MB read, last fill %.2f ms (%.2f with map + unmap), output max abs diff vs full fill %.6g\n",
                    E.layer, used.size(), n_expert, r.from_trace ? "from the trace" : "synthetic", nb / 1e6, layer_bytes / 1e6, ms, total, d);
        }
        summary("partial_fill", v_part); // includes map + unmap
        summary("partial_full_fill", v_full);
        printf("metric: partial_bytes_frac=%.4f\nmetric: partial_experts_used=%.1f\nmetric: partial_vs_full_out_maxabs=%.6g\n", median_of(v_frac),
                median_of(v_used), worst);
        // timing only: 45 (layer, ubatch) pairs of the trace spread over the file's layers, at this N and k
        if (!by_layer.empty()) {
            std::vector<double> v, vf, vu;
            const int nl = (int) F.layers.size();
            for (int n = 0; n < 45; ++n) {
                const mgl::layer_entry & E = F.layers[(n * 7) % nl];
                const routing & r = route_for((int) E.layer);
                if (&r == &r_single) continue;
                const int row0 = std::min((n % 5) * o.N, r.n_rows - o.N);
                const std::vector<int> used = used_experts(r, row0, o.N, o.k);
                size_t nb = 0;
                double total = 0;
                fill_blocking(pool, S[0], E, &used, MAP_ALL, path, fo.chunk, nullptr, &total, &nb);
                v.push_back(total); vf.push_back((double) nb / layer_bytes); vu.push_back((double) used.size());
            }
            summary("partial_trace_fill", v);
            std::sort(vu.begin(), vu.end());
            if (!vu.empty()) printf("metric: partial_trace_bytes_frac=%.4f\nmetric: partial_trace_experts_used=%.1f\nmetric: partial_trace_experts_min=%.0f\n"
                    "metric: partial_trace_experts_max=%.0f\n", median_of(vf), median_of(vu), vu.front(), vu.back());
        }
    }

    // ---- sustain: back-to-back (fill, GEMM) cycles --------------------------------------------------------
    if (has(phases, "sustain") && graph_ok) {
        const int  C = fo.cycles, nl = (int) F.layers.size();
        const bool overlap = fo.overlap != 0, used_mode = fo.fill_mode == "used";
        bool ok = path != "memcpy"; // no host copy of every layer here
        if (overlap && ok) {
            ok = make_stage_set(gpu, W, nm_gu, nm_dn, S[1], 1) && stage_graph(gpu, S[1], o.N, o.k);
        }
        // CPU load: the routed-expert graph of --layer on the CPU backend (o.threads threads), in a loop
        cpu_ref busy_ref;
        std::atomic<bool> busy_stop{ false };
        std::vector<double> busy_ms;
        std::thread busy_thread;
        route_inputs busy_in;
        if (fo.busy && ok) {
            make_route(route_for(layer), 0, busy_in);
            ok = busy_ref.init(cpu, W, o.N, o.k);
            std::vector<double> alone;
            for (int i = 0; i < 4 && ok; ++i) alone.push_back(busy_ref.compute(cpu, x, busy_in.probs, busy_in.w, nullptr));
            if (ok) {
                alone.erase(alone.begin());
                printf("metric: busy_cpu_alone_ms=%.2f\n", median_of(alone));
            }
        } else if (!fo.busy) {
            free_weights(W); // the plain copy is not needed any more
        }
        // per cycle: layer, inputs, experts
        struct cyc { const mgl::layer_entry * E; route_inputs in; std::vector<int> used; int row0; };
        std::vector<cyc> cy(C);
        std::vector<std::vector<float>> scales(nl);
        for (int l = 0; l < nl; ++l) scales[l] = F.scale(F.layers[l]);
        int n_synth = 0;
        for (int c = 0; c < C; ++c) {
            cy[c].E = &F.layers[c % nl];
            const routing & r = route_for((int) cy[c].E->layer);
            n_synth += !r.from_trace || r.layer != (int) cy[c].E->layer;
            cy[c].row0 = std::max(0, std::min((c / nl) * o.N, r.n_rows - o.N)); // pass p reads rows p * N .. (the last pass is shifted back to fit)
            make_route(r, cy[c].row0, cy[c].in);
            if (used_mode) cy[c].used = used_experts(r, cy[c].row0, o.N, o.k);
        }
        printf("metric: sustain_cycles=%d\nmetric: sustain_layers=%d\nmetric: sustain_overlap=%d\nmetric: sustain_used_only=%d\nmetric: sustain_busy=%d\n"
               "metric: sustain_ids_not_from_layer=%d\nmetric: sustain_memavail_start_mb=%.0f\n", C, nl, (int) overlap, (int) used_mode, fo.busy, n_synth,
                avail_mb());
        printf("info: sustain fill path '%s', %d I/O threads, chunk %zu KiB\n", path.c_str(), fo.io_threads, fo.chunk >> 10);
        const size_t stride = 97;
        std::vector<std::vector<float>> sig(C);
        std::vector<double> v_cyc(C), v_fill(C), v_gemm(C), v_in(C), v_out(C), v_wait(C), v_map(C);
        std::vector<float> out;
        size_t nonfinite = 0, fill_bytes = 0;
        int    fill_errors = 0;
        uint8_t * const * no_host = nullptr;
        auto start_fill = [&](stage_set & St, const cyc & c) { // map, queue the reads; returns the map time
            const double ta = now_ms();
            if (!map_set(St)) { ok = false; return 0.0; }
            uint8_t * dst[4] = { St.rg[0].map, St.rg[1].map, St.rg[2].map, St.rg[3].map };
            std::vector<io_job> jobs;
            fill_bytes += build_fill(jobs, *c.E, dst, no_host, fo.chunk, used_mode ? &c.used : nullptr, n_expert);
            const double tb = now_ms();
            pool.start(path_fd(F, path), path_mode(path), std::move(jobs));
            return tb - ta;
        };
        auto end_fill = [&](stage_set & St, double * fill_ms) { // wait for the reads, unmap; returns the time spent waiting here
            const double ta = now_ms();
            *fill_ms = pool.wait();
            fill_errors += pool.n_err + (int) pool.short_reads;
            const double tb = now_ms();
            unmap_set(St);
            return tb - ta;
        };
        if (fo.busy && ok) {
            busy_thread = std::thread([&] {
                while (!busy_stop.load()) busy_ms.push_back(busy_ref.compute(cpu, x, busy_in.probs, busy_in.w, nullptr));
            });
        }
        thermal("sustain_start");
        const double t_begin = now_ms();
        double first_fill_ms = 0;
        if (overlap && ok) { // the first layer's fill has nothing to hide behind
            const double mp = start_fill(S[0], cy[0]);
            end_fill(S[0], &first_fill_ms);
            (void) mp;
        }
        const double t_loop = now_ms();
        for (int c = 0; c < C && ok; ++c) {
            const double tc = now_ms();
            const std::vector<float> & s = scales[c % nl];
            step_times T;
            if (overlap) {
                // layer c is in set c % 2 (filled during the previous cycle); start layer c + 1 into the other set, which is idle
                if (c + 1 < C) v_map[c] = start_fill(S[(c + 1) % 2], cy[c + 1]);
                T = gpu_step(gpu, S[c % 2], x, cy[c].in, s, out);
                if (c + 1 < C) v_wait[c] = end_fill(S[(c + 1) % 2], &v_fill[c]);
            } else {
                v_map[c]  = start_fill(S[0], cy[c]);
                v_wait[c] = end_fill(S[0], &v_fill[c]);
                T = gpu_step(gpu, S[0], x, cy[c].in, s, out);
            }
            v_cyc[c] = now_ms() - tc;
            v_gemm[c] = T.gemm; v_in[c] = T.in; v_out[c] = T.out;
            sig[c].reserve(out.size() / stride + 1);
            for (size_t i = 0; i < out.size(); i += stride) {
                sig[c].push_back(out[i]);
                nonfinite += !std::isfinite(out[i]);
            }
        }
        const double t_end = now_ms();
        thermal("sustain_end");
        if (busy_thread.joinable()) {
            busy_stop = true;
            busy_thread.join();
            if (busy_ms.size() > 2) {
                busy_ms.erase(busy_ms.begin());
                busy_ms.pop_back();
            }
            printf("metric: busy_cpu_loaded_ms=%.2f\nmetric: busy_cpu_iterations=%zu\n", median_of(busy_ms), busy_ms.size());
            busy_ref.free_all();
        }
        for (int c = 0; c < C; ++c) {
            printf("info: cyc %3d layer %2u rows %4d: fill %6.1f gemm %6.1f in %4.1f out %4.1f wait %6.1f total %6.1f ms\n", c, cy[c].E->layer, cy[c].row0,
                    v_fill[c], v_gemm[c], v_in[c], v_out[c], v_wait[c], v_cyc[c]);
        }
        if (overlap && C > 1) { // the last cycle has no fill behind it
            v_fill.pop_back(); v_wait.pop_back(); v_map.pop_back();
        }
        printf("metric: sustain_total_ms=%.1f\nmetric: sustain_loop_ms=%.1f\nmetric: sustain_first_fill_ms=%.1f\nmetric: sustain_fill_errors=%d\n"
               "metric: sustain_nonfinite=%zu\nmetric: sustain_fill_mb_per_cycle=%.1f\n", t_end - t_begin, t_end - t_loop, first_fill_ms, fill_errors,
                nonfinite, fill_bytes / 1e6 / C);
        summary("sustain_cycle", v_cyc);
        summary("sustain_fill", v_fill);   // start of the reads to the end of the last one
        summary("sustain_gemm", v_gemm);   // graph compute + wait
        summary("sustain_wait", v_wait);   // time the main thread waited for the fill (after the GEMM when overlapped)
        summary("sustain_inputs", v_in);
        summary("sustain_readout", v_out);
        summary("sustain_map", v_map);
        if (C >= 40) {
            auto part = [&](const std::vector<double> & v, size_t a, size_t n) { return median_of(std::vector<double>(v.begin() + a, v.begin() + a + n)); };
            const double c0 = part(v_cyc, 0, 20), c1 = part(v_cyc, C - 20, 20), g0 = part(v_gemm, 0, 20), g1 = part(v_gemm, C - 20, 20);
            const double f0 = part(v_fill, 0, 20), f1 = part(v_fill, v_fill.size() - 20, 20);
            printf("metric: sustain_cycle_first20_ms=%.2f\nmetric: sustain_cycle_last20_ms=%.2f\nmetric: sustain_cycle_drift_pct=%.1f\n", c0, c1, 100 * (c1 / c0 - 1));
            printf("metric: sustain_gemm_first20_ms=%.2f\nmetric: sustain_gemm_last20_ms=%.2f\nmetric: sustain_gemm_drift_pct=%.1f\n", g0, g1, 100 * (g1 / g0 - 1));
            printf("metric: sustain_fill_first20_ms=%.2f\nmetric: sustain_fill_last20_ms=%.2f\nmetric: sustain_fill_drift_pct=%.1f\n", f0, f1, 100 * (f1 / f0 - 1));
        }
        // check: every verify_every-th cycle again, serially (fill, wait, compute) on set 0; the sampled outputs must be identical
        if (ok && fo.verify_every > 0) {
            int checked = 0, bad = 0;
            double worst = 0;
            for (int c = 0; c < C; c += fo.verify_every) {
                fill_blocking(pool, S[0], *cy[c].E, used_mode ? &cy[c].used : nullptr, MAP_ALL, path, fo.chunk, nullptr, nullptr, nullptr);
                gpu_step(gpu, S[0], x, cy[c].in, scales[c % nl], out);
                double d = 0;
                size_t j = 0;
                for (size_t i = 0; i < out.size() && j < sig[c].size(); i += stride, ++j) d = std::max(d, (double) std::fabs(out[i] - sig[c][j]));
                worst = std::max(worst, d);
                bad += d != 0;
                checked++;
            }
            printf("metric: sustain_verify_cycles=%d\nmetric: sustain_verify_mismatch=%d\nmetric: sustain_verify_maxabs=%.6g\n", checked, bad, worst);
        }
        printf("metric: sustain_ok=%d\nmetric: sustain_memavail_end_mb=%.0f\n", (int) ok, avail_mb());
    }

    ggml_backend_free(cpu);
    free_stage_set(S[0]);
    free_stage_set(S[1]);
    ggml_backend_free(gpu);
#endif
    printf("metric: rss_hwm_mb=%.0f\nmetric: memavail_end_mb=%.0f\n", hwm_mb(), avail_mb());
    free_weights(W);
    return 0;
}
