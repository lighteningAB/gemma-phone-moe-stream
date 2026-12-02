// flash-bench: storage micro-benchmark for ~MB "expert slab" reads at
// non-4096-aligned offsets. Read-only on the target file. libc + pthreads only.
// See README.md.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#define HAVE_FADVISE 0
typedef char mincore_t;
#else
#define HAVE_FADVISE 1
typedef unsigned char mincore_t;
#endif

static const uint64_t PG = 4096;
static const uint64_t MiB = 1024 * 1024;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Rng {
    uint64_t s;
    uint64_t next() {  // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

static void usage() {
    puts(
"flash-bench FILE [options]   (FILE is only ever opened read-only)\n"
"\n"
"Measures reads of expert-slab-sized ranges at random, deliberately\n"
"non-4096-aligned offsets. One CSV row per configuration on stdout;\n"
"progress and warnings on stderr.\n"
"\n"
"Options:\n"
"  --sizes LIST     read sizes in MiB, comma list (default 3), e.g. 1,2,3,6\n"
"  --n N            reads per configuration (default 400)\n"
"  --threads LIST   thread counts (default 1,2,4,8)\n"
"  --modes LIST     direct,pread_dontneed,pread,mmap (default all)\n"
"  --patterns LIST  rand,seq (default rand,seq)\n"
"  --seed S         RNG seed (default 12345); same args + seed => same offsets\n"
"  --align B        offset alignment in bytes, power of 2 (default 32);\n"
"                   offsets that land 4096-aligned are nudged by B\n"
"  --max-resident P prefer ranges with at most P percent of pages already in the page\n"
"                   cache (mincore), default 5; 100 disables. Falls back to warm\n"
"                   ranges when none are found (see resident_pct_before)\n"
"  --no-header      omit the CSV header\n"
"  --help           this text\n"
"\n"
"Modes:\n"
"  pread           buffered pread into a per-thread buffer (populates page cache)\n"
"  pread_dontneed  pread then posix_fadvise(DONTNEED) on the range\n"
"                  (Linux/Android only; skipped on macOS: no equivalent)\n"
"  direct          O_DIRECT (Linux/Android) or F_NOCACHE (macOS): reads the\n"
"                  enclosing 4096-aligned range into an aligned bounce buffer,\n"
"                  then memcpy to the destination\n"
"  mmap            mmap + MADV_RANDOM, touch one byte per 4 KiB page\n"
"\n"
"CSV columns: mode,pattern,read_size,threads,n_reads,total_bytes,wall_seconds,\n"
"  MB_per_s,p50_ms,p95_ms,p99_ms,max_ms,errors,first_errno,reused_offsets,\n"
"  resident_pct_before\n"
"  read_size is bytes. MB_per_s = 1e6 bytes/s of requested payload.\n"
"  reused_offsets: reads whose range overlaps one already read in this process\n"
"  (unavoidable once the file is exhausted); resident_pct_before: share of the\n"
"  range's pages already in the page cache (mincore) just before the run. For\n"
"  buffered/mmap modes a high value means the number is page-cache-warm.\n"
"  Direct mode may also be served from cache on macOS if pages are resident.\n");
}

struct Job { uint64_t off; };
struct Cfg {
    std::string mode, pattern;
    uint64_t size;
    int threads;
    std::vector<uint64_t> offs;
};

static std::vector<uint64_t> parse_list(const char* s) {
    std::vector<uint64_t> v;
    for (const char* p = s; *p;) {
        char* e;
        v.push_back(strtoull(p, &e, 10));
        if (e == p) break;
        p = (*e == ',') ? e + 1 : e;
        if (*e == 0) break;
    }
    return v;
}
static std::vector<std::string> parse_strs(const char* s) {
    std::vector<std::string> v;
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == ',' || *p == 0) { if (!cur.empty()) v.push_back(cur); cur.clear(); if (!*p) break; }
        else cur += *p;
    }
    return v;
}

typedef std::map<uint64_t, uint64_t> Ivals;  // start -> end
static bool overlaps(const Ivals& m, uint64_t a, uint64_t b) {
    auto it = m.upper_bound(a);
    if (it != m.begin()) { auto pv = std::prev(it); if (pv->second > a) return true; }
    return it != m.end() && it->first < b;
}

static double resident_pct(const uint8_t* map, uint64_t fsize, const std::vector<uint64_t>& offs, uint64_t size) {
    if (!map) return -1;
    uint64_t ps = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t have = 0, tot = 0;
    std::vector<mincore_t> vec;
    for (uint64_t off : offs) {
        uint64_t a = off & ~(ps - 1), b = std::min(fsize, off + size);
        uint64_t len = b - a, np = (len + ps - 1) / ps;
        vec.assign(np, 0);
        if (mincore((void*)(map + a), len, vec.data()) != 0) return -1;
        for (mincore_t c : vec) have += (c & 1);
        tot += np;
    }
    return tot ? 100.0 * have / tot : -1;
}

static const uint8_t* g_qmap = nullptr;
static uint64_t g_fsize = 0;
static double g_max_resident = 5.0;  // --max-resident: prefer ranges at most this % in page cache

// Generate offsets. Avoid overlap with `global` (earlier cache-populating
// configs) and within this config. Falls back to reuse; counts it.
static bool cold_enough(uint64_t off, uint64_t len) {
    if (g_max_resident >= 100.0 || !g_qmap) return true;
    std::vector<uint64_t> one(1, off);
    double r = resident_pct(g_qmap, g_fsize, one, len);
    return r < 0 || r <= g_max_resident;
}

static std::vector<uint64_t> gen_offsets(Rng& r, bool seq, int n, uint64_t size, uint64_t fsize,
                                         uint64_t align, Ivals& global, bool populating, int& reused) {
    std::vector<uint64_t> o;
    reused = 0;
    uint64_t span = fsize - size;
    auto pick = [&](uint64_t extra) {  // random 32-aligned, never 4096-aligned
        uint64_t x = (r.next() % (fsize - extra)) & ~(align - 1);
        if (x % PG == 0) x += align;
        return x;
    };
    if (seq) {
        uint64_t total = (uint64_t)n * size;
        uint64_t st = 0;
        bool ok = false;
        for (int t = 0; t < 200 && !ok; t++) {
            st = pick(total + PG);
            ok = !overlaps(global, st, st + total) && cold_enough(st, total);
        }
        if (!ok) reused = n;
        for (int i = 0; i < n; i++) o.push_back(st + (uint64_t)i * size);
        if (populating) global[st] = st + total;
        return o;
    }
    Ivals local;
    for (int i = 0; i < n; i++) {
        uint64_t x = 0;
        bool ok = false;
        for (int t = 0; t < 200 && !ok; t++) {
            x = pick(size + PG);
            if (x > span) x = span & ~(align - 1), x += (x % PG == 0) ? align : 0;
            ok = !overlaps(local, x, x + size) && !overlaps(global, x, x + size) && cold_enough(x, size);
        }
        if (!ok) reused++;
        local[x] = x + size;
        o.push_back(x);
    }
    if (populating) for (auto& kv : local) global[kv.first] = kv.second;
    return o;
}

struct Shared {
    const Cfg* cfg;
    int fd;
    uint64_t fsize;
    std::atomic<int> next{0};
    std::atomic<int> errors{0};
    std::atomic<int> first_errno{0};
    std::vector<double> lat;  // ms
    bool direct, dontneed, use_mmap;
};

static void note_err(Shared& s, int e) {
    s.errors++;
    int z = 0;
    s.first_errno.compare_exchange_strong(z, e);
}

static bool pread_full(int fd, char* buf, size_t len, uint64_t off, size_t min_ok, int& err) {
    size_t got = 0;
    while (got < len) {
        ssize_t k = pread(fd, buf + got, len - got, (off_t)(off + got));
        if (k < 0) { if (errno == EINTR) continue; err = errno; return false; }
        if (k == 0) break;
        got += (size_t)k;
    }
    if (got < min_ok) { err = EIO; return false; }
    return true;
}

static void worker(Shared* s) {
    const Cfg& c = *s->cfg;
    uint64_t size = c.size;
    char* dst = nullptr;
    char* bounce = nullptr;
    if (posix_memalign((void**)&dst, PG, size + PG)) { note_err(*s, ENOMEM); return; }
    if (s->direct && posix_memalign((void**)&bounce, PG, size + 2 * PG)) { note_err(*s, ENOMEM); return; }
    volatile uint8_t sink = 0;
    const int n = (int)c.offs.size();
    for (;;) {
        int i = s->next.fetch_add(1);
        if (i >= n) break;
        uint64_t off = c.offs[i];
        int err = 0;
        bool ok = true;
        double t0 = now_s();
        if (s->use_mmap) {
            uint64_t ps = (uint64_t)sysconf(_SC_PAGESIZE);  // mmap offset must be a VM page multiple (16K on Apple silicon)
            uint64_t a = off & ~(ps - 1);
            uint64_t len = off + size - a;
            void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, s->fd, (off_t)a);
            if (m == MAP_FAILED) { ok = false; err = errno; }
            else {
                madvise(m, len, MADV_RANDOM);
                uint8_t acc = 0;
                for (uint64_t p = 0; p < len; p += PG) acc += ((volatile uint8_t*)m)[p];
                acc += ((volatile uint8_t*)m)[len - 1];
                sink += acc;
                munmap(m, len);
            }
        } else if (s->direct) {
            uint64_t a = off & ~(PG - 1);
            uint64_t b = (off + size + PG - 1) & ~(PG - 1);
            size_t need = (size_t)(off + size - a);
            ok = pread_full(s->fd, bounce, (size_t)(b - a), a, need, err);
            if (ok) memcpy(dst, bounce + (off - a), size);
        } else {
            ok = pread_full(s->fd, dst, size, off, size, err);
#if HAVE_FADVISE
            if (ok && s->dontneed) posix_fadvise(s->fd, (off_t)(off & ~(PG - 1)), (off_t)(size + PG), POSIX_FADV_DONTNEED);
#endif
        }
        double t1 = now_s();
        s->lat[i] = (t1 - t0) * 1e3;
        if (!ok) note_err(*s, err);
    }
    (void)sink;
    free(dst);
    free(bounce);
}

int main(int argc, char** argv) {
    std::string path;
    std::vector<uint64_t> sizes = {3}, threads = {1, 2, 4, 8};
    std::vector<std::string> modes = {"direct", "pread_dontneed", "pread", "mmap"}, pats = {"rand", "seq"};
    int n = 400;
    uint64_t seed = 12345, align = 32;
    bool header = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> const char* { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--sizes") sizes = parse_list(val());
        else if (a == "--n") n = atoi(val());
        else if (a == "--threads") threads = parse_list(val());
        else if (a == "--modes") modes = parse_strs(val());
        else if (a == "--patterns") pats = parse_strs(val());
        else if (a == "--seed") seed = strtoull(val(), nullptr, 10);
        else if (a == "--align") align = strtoull(val(), nullptr, 10);
        else if (a == "--max-resident") g_max_resident = atof(val());
        else if (a == "--no-header") header = false;
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s (try --help)\n", a.c_str()); return 2; }
        else path = a;
    }
    if (path.empty()) { usage(); return 2; }
    if (align == 0 || (align & (align - 1)) || align >= PG) { fprintf(stderr, "--align must be a power of 2 < 4096\n"); return 2; }

    int rfd = open(path.c_str(), O_RDONLY);
    if (rfd < 0) { fprintf(stderr, "open %s: %s\n", path.c_str(), strerror(errno)); return 1; }
    struct stat st;
    fstat(rfd, &st);
    uint64_t fsize = (uint64_t)st.st_size;
    // Whole-file mapping used ONLY for mincore() residency queries; never touched.
    void* qmap = mmap(nullptr, fsize, PROT_READ, MAP_SHARED, rfd, 0);
    if (qmap == MAP_FAILED) { qmap = nullptr; fprintf(stderr, "# warning: residency map failed: %s\n", strerror(errno)); }
    fprintf(stderr, "# file=%s size=%llu bytes, n=%d, seed=%llu, align=%llu\n", path.c_str(),
            (unsigned long long)fsize, n, (unsigned long long)seed, (unsigned long long)align);
#if HAVE_FADVISE
    fprintf(stderr, "# WARNING: buffered modes are page-cache-warm unless the cache was dropped (echo 3 > /proc/sys/vm/drop_caches as root). Check resident_pct_before.\n");
#else
    fprintf(stderr, "# WARNING: macOS: cannot drop page cache without sudo purge; buffered modes (pread, mmap) are page-cache-warm if resident. Check resident_pct_before.\n");
#endif

    if (header)
        puts("mode,pattern,read_size,threads,n_reads,total_bytes,wall_seconds,MB_per_s,p50_ms,p95_ms,p99_ms,max_ms,errors,first_errno,reused_offsets,resident_pct_before");

    g_qmap = (const uint8_t*)qmap; g_fsize = fsize;
    Rng rng{seed};
    Ivals global;
    for (auto& mode : modes) {
        bool is_direct = mode == "direct", is_dn = mode == "pread_dontneed", is_mm = mode == "mmap";
        if (!is_direct && !is_dn && !is_mm && mode != "pread") { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
        if (is_dn && !HAVE_FADVISE) { fprintf(stderr, "# skipping pread_dontneed: no posix_fadvise(DONTNEED) on macOS\n"); continue; }
        bool populating = !is_direct && !is_dn;
        for (auto smib : sizes) {
            uint64_t size = smib * MiB;
            if (size + 2 * PG >= fsize) { fprintf(stderr, "size too large for file\n"); continue; }
            for (auto& pat : pats) {
                bool seq = pat == "seq";
                int nn = n;
                if (seq && (uint64_t)nn * size + PG >= fsize) nn = (int)((fsize - PG) / size);
                int reused = 0;
                std::vector<uint64_t> offs = gen_offsets(rng, seq, nn, size, fsize, align, global, populating, reused);
                for (auto t : threads) {
                    // Cache-populating modes get fresh (cold, non-overlapping) offsets per thread
                    // count; non-populating modes reuse the same offsets so scaling is comparable.
                    if (populating && t != threads[0])
                        offs = gen_offsets(rng, seq, nn, size, fsize, align, global, populating, reused);
                    Cfg cfg{mode, pat, size, (int)t, offs};
                    Shared s;
                    s.cfg = &cfg; s.fsize = fsize;
                    s.lat.assign(offs.size(), 0.0);
                    s.direct = is_direct; s.dontneed = is_dn; s.use_mmap = is_mm;
                    double resid = resident_pct((const uint8_t*)qmap, fsize, offs, size);
                    int open_err = 0;
                    s.fd = -1;
                    int flags = O_RDONLY;
#ifdef O_DIRECT
                    if (is_direct) flags |= O_DIRECT;
#endif
                    s.fd = open(path.c_str(), flags);
                    if (s.fd < 0) open_err = errno;
#ifdef F_NOCACHE
                    else if (is_direct && fcntl(s.fd, F_NOCACHE, 1) != 0) open_err = errno;
#endif
                    if (open_err) {
                        fprintf(stderr, "# %s: open/F_NOCACHE failed: %s (errno %d)\n", mode.c_str(), strerror(open_err), open_err);
                        printf("%s,%s,%llu,%d,%zu,0,0,0,0,0,0,0,%zu,%d,0,%.1f\n", mode.c_str(), pat.c_str(),
                               (unsigned long long)size, (int)t, offs.size(), offs.size(), open_err, resid);
                        fflush(stdout);
                        if (s.fd >= 0) close(s.fd);
                        continue;
                    }
                    double w0 = now_s();
                    std::vector<std::thread> th;
                    for (uint64_t k = 0; k < t; k++) th.emplace_back(worker, &s);
                    for (auto& x : th) x.join();
                    double wall = now_s() - w0;
                    close(s.fd);
                    int errs = s.errors.load();
                    std::vector<double> sl;  // latencies of reads that were issued
                    sl = s.lat;
                    std::sort(sl.begin(), sl.end());
                    auto pc = [&](double p) { return sl.empty() ? 0.0 : sl[std::min(sl.size() - 1, (size_t)(p * sl.size()))]; };
                    uint64_t total = (uint64_t)(offs.size() - errs) * size;
                    printf("%s,%s,%llu,%d,%zu,%llu,%.4f,%.1f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.1f\n", mode.c_str(), pat.c_str(),
                           (unsigned long long)size, (int)t, offs.size(), (unsigned long long)total, wall,
                           wall > 0 ? total / 1e6 / wall : 0.0, pc(0.5), pc(0.95), pc(0.99), sl.empty() ? 0.0 : sl.back(),
                           errs, s.first_errno.load(), reused, resid);
                    fflush(stdout);
                    if (errs) fprintf(stderr, "# %s %s t=%d: %d errors, first errno %d (%s)\n", mode.c_str(), pat.c_str(), (int)t, errs, s.first_errno.load(), strerror(s.first_errno.load()));
                }
            }
        }
    }
    return 0;
}
