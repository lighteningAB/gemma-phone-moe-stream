// mapkit: phone-side helpers. Build: scripts/build-tools.sh
//   sample OUT.csv      5 samples a second until killed: memory, the engine app's process, battery. HARD STOPS, not optional:
//                       battery >= 45.0 C -> fillers killed and the engine app force-stopped; MemAvailable < 500 MB for 1 s ->
//                       fillers killed. Each stop is a line starting with '#' in OUT.csv.
//   pc FILE stat|drop|read    page cache of the model file: resident share of the tables (0.071-2.934 GB) and the layers (rest)
//   ramp STEP_MIB INTERVAL_MS MAX_MIB [FLOOR_MB HOLD_S]  (FLOOR_MB default 1100, HOLD_S 3) another app that keeps growing: take STEP_MIB of random memory every INTERVAL_MS until the engine
//                       app dies, MemAvailable < 1100 MB (just above the app's own guard) or MAX_MIB is held; hold 3 s; one line per step
//   burst MIB MS HOLD_S  a FIXED amount: MIB of random memory in 32 MiB steps spread evenly over MS, hold HOLD_S, exit. Never looks at what is left.
//                       One line per step and every 100 ms of the hold (time, held, MemAvailable, MemFree)
//   burstp MIB MS HOLD_S THREADS  the same with several threads, for speeds one thread cannot reach; a line every 20 ms while it fills
//   squeeze FLOOR_MIB SECONDS  take random memory until MemAvailable <= FLOOR_MIB, keep it there SECONDS, then exit
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define ENGINE "dev.moeflash.engine"
static double ms(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int slurp(const char *p, char *b, int n) { int f = open(p, O_RDONLY); if (f < 0) return -1; int r = (int) read(f, b, n - 1); close(f); if (r < 0) return -1; b[r] = 0; return r; }
static long field(const char *b, const char *k) { const char *s = strstr(b, k); return s ? atol(s + strlen(k)) : -1; }
static long meminfo(const char *k) { char b[8192]; return slurp("/proc/meminfo", b, sizeof b) > 0 ? field(b, k) : -1; }
static int find(const char *name) { // pid of the process with this cmdline, 0 = none
    DIR *d = opendir("/proc"); struct dirent *e; int pid = 0; char p[64], b[256];
    while (d && (e = readdir(d))) { int i = atoi(e->d_name); if (!i) continue; snprintf(p, sizeof p, "/proc/%d/cmdline", i); if (slurp(p, b, sizeof b) > 0 && !strcmp(b, name)) { pid = i; break; } }
    if (d) closedir(d); return pid; }
static int sample(const char *out) {
    char zb[96] = "", b[8192], s[8192], p[96];
    for (int i = 0; i < 120 && !zb[0]; i++) { snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/type", i); if (slurp(p, b, 64) > 0 && !strcmp(b, "battery\n")) snprintf(zb, sizeof zb, "/sys/class/thermal/thermal_zone%d/temp", i); }
    if (!zb[0] || slurp(zb, b, 64) <= 0 || atol(b) <= 0) { fprintf(stderr, "battery temperature not readable, refusing\n"); return 3; }
    FILE *o = fopen(out, "w"); if (!o) { perror(out); return 2; }
    fprintf(o, "epoch_ms,boot_ms,memavail_kb,memfree_kb,cached_kb,swapfree_kb,pid,rss_anon_kb,rss_file_kb,vmswap_kb,majflt,oom_adj,battery_mc\n");
    int pid = 0, low = 0, hot = 0; double next = ms(CLOCK_MONOTONIC);
    for (;;) {
        slurp("/proc/meminfo", b, sizeof b); long av = field(b, "MemAvailable:"), fr = field(b, "MemFree:"), ca = field(b, "\nCached:"), sw = field(b, "SwapFree:");
        s[0] = 0; if (pid) { snprintf(p, sizeof p, "/proc/%d/cmdline", pid); if (slurp(p, s, 256) <= 0 || strcmp(s, ENGINE)) pid = 0; }
        if (!pid) pid = find(ENGINE);
        long an = -1, fi = -1, vs = -1, mf = -1, adj = -9999;
        if (pid) {
            snprintf(p, sizeof p, "/proc/%d/status", pid); if (slurp(p, s, sizeof s) > 0) { an = field(s, "RssAnon:"); fi = field(s, "RssFile:"); vs = field(s, "VmSwap:"); }
            snprintf(p, sizeof p, "/proc/%d/stat", pid); if (slurp(p, s, sizeof s) > 0) { char *q = strrchr(s, ')'); long v[10]; if (q && sscanf(q + 4, "%ld %ld %ld %ld %ld %ld %ld %ld %ld", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7, v + 8) == 9) mf = v[8]; }
            snprintf(p, sizeof p, "/proc/%d/oom_score_adj", pid); if (slurp(p, s, 32) > 0) adj = atol(s);
        }
        long bt = slurp(zb, s, 64) > 0 ? atol(s) : -1;
        fprintf(o, "%.0f,%.0f,%ld,%ld,%ld,%ld,%d,%ld,%ld,%ld,%ld,%ld,%ld\n", ms(CLOCK_REALTIME), ms(CLOCK_BOOTTIME), av, fr, ca, sw, pid, an, fi, vs, mf, adj, bt);
        low = av < 500000 ? low + 1 : 0;
        if (low == 5) { system("pkill -9 memfill; pkill -9 -f 'mapkit (ramp|squeeze|burst)'"); fprintf(o, "# STOP memory: MemAvailable %ld kB for 1 s, fillers killed\n", av); }
        if ((bt >= 45000 || bt < 0) && !hot) { hot = 1; system("pkill -9 memfill; pkill -9 -f 'mapkit (ramp|squeeze|burst)'; pkill -9 core-; am force-stop " ENGINE); fprintf(o, "# STOP heat: battery %ld, engine app force-stopped\n", bt); }
        if (bt > 0 && bt < 43000) hot = 0;
        fflush(o); next += 200; double w = next - ms(CLOCK_MONOTONIC); if (w < 0) { next = ms(CLOCK_MONOTONIC); w = 0; } usleep((useconds_t) (w * 1000));
    }
}
static int pc(const char *f, const char *what) {
    const long PG = sysconf(_SC_PAGESIZE); struct stat st; int fd = open(f, O_RDONLY); if (fd < 0 || fstat(fd, &st)) { perror(f); return 1; }
    if (!strcmp(what, "drop")) { sync(); posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
    if (!strcmp(what, "read")) { static char b[1 << 20]; while (read(fd, b, sizeof b) > 0) {} }
    size_t n = (st.st_size + PG - 1) / PG; void *a = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0); unsigned char *v = malloc(n);
    if (a == MAP_FAILED || mincore(a, st.st_size, v)) { perror("mincore"); return 1; }
    size_t t0 = 71000000 / PG, t1 = 2934000000u / PG, t = 0, l = 0; if (t1 > n) { t0 = 0; t1 = 0; }
    for (size_t i = 0; i < n; i++) { if (!(v[i] & 1)) continue; if (i >= t0 && i < t1) t++; else l++; }
    printf("%.0f page cache: tables %.1f%% of %.2f GB, rest %.1f%% of %.2f GB\n", ms(CLOCK_REALTIME), t1 > t0 ? 100.0 * t / (t1 - t0) : 0, (t1 - t0) * PG / 1e9, 100.0 * l / (n - (t1 - t0)), (n - (t1 - t0)) * PG / 1e9); return 0; }
static uint64_t r = 88172645463325252ull; static uint64_t xr(void) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; }
static int ramp(long step, long every, long max, long floor_mb, long hold_s) {
    char p[64], s[8192]; long held = 0, av = 0, rf = 0; const int pid = find(ENGINE); const char *end = "max held"; snprintf(p, sizeof p, "/proc/%d/status", pid);
    if (!pid) { printf("ramp: engine not running\n"); return 1; }
    double t0 = ms(CLOCK_BOOTTIME), hold = 0;
    for (;;) {
        double next = ms(CLOCK_BOOTTIME) + (hold ? 100 : every);
        const int alive = slurp(p, s, sizeof s) > 0 && strstr(s, "RssFile:"); if (alive) rf = field(s, "RssFile:");
        av = meminfo("MemAvailable:");
        printf("%.0f ramp: +%.1f s held %ld MiB avail %ld MB free %ld MB engine %s file %ld MB\n", ms(CLOCK_REALTIME), (ms(CLOCK_BOOTTIME) - t0) / 1e3, held, av / 1000, meminfo("MemFree:") / 1000, alive ? "alive" : "DEAD", rf / 1000); fflush(stdout);
        if (!alive) { end = "ENGINE KILLED"; break; }
        if (hold && ms(CLOCK_BOOTTIME) - hold > hold_s * 1000) break;
        if (!hold && (av < floor_mb * 1000 || held + step > max)) { hold = ms(CLOCK_BOOTTIME); if (av < floor_mb * 1000) end = "engine survived to the MemAvailable floor"; }
        if (!hold) { uint64_t *b = mmap(NULL, step << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (b == MAP_FAILED) break; for (size_t i = 0; i < ((size_t) step << 20) / 8; i++) b[i] = xr(); held += step; }
        double w = next - ms(CLOCK_BOOTTIME); if (w > 0) usleep((useconds_t) (w * 1000));
    }
    printf("ramp: RESULT %s at %ld MiB held, MemAvailable %ld MB\n", end, held, av / 1000); return 0; }
static int squeeze(long floor_mib, double secs) {
    enum { MAX = 4096 }; static uint64_t *b[MAX]; const size_t SZ = 32 << 20; int n = 0; double t0 = ms(CLOCK_BOOTTIME), reached = 0;
    while (!reached || ms(CLOCK_BOOTTIME) - reached < secs * 1000) {
        if (meminfo("MemAvailable:") / 1024 > floor_mib && n < MAX) { b[n] = mmap(NULL, SZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (b[n] == MAP_FAILED) break; for (size_t i = 0; i < SZ / 8; i++) b[n][i] = xr(); n++; continue; }
        if (!reached) { reached = ms(CLOCK_BOOTTIME); printf("%.0f squeeze: %ld MiB available after %.1f s, holding %d MiB\n", ms(CLOCK_REALTIME), meminfo("MemAvailable:") / 1024, (reached - t0) / 1e3, n * 32); fflush(stdout); }
        for (int k = 0; k < n; k++) for (size_t i = 0; i < SZ / 8; i += 512) b[k][i] ^= 1; // keep it in RAM
        usleep(100000);
    }
    printf("%.0f squeeze: done, held %d MiB\n", ms(CLOCK_REALTIME), n * 32); return 0; }
static int burst(long mib, double span, double secs) {
    const long STEP = 32; const size_t SZ = (size_t) STEP << 20; long held = 0, k = 0; const double t0 = ms(CLOCK_BOOTTIME); double full = 0; char a[32] = "?"; slurp("/proc/self/oom_score_adj", a, sizeof a);
    printf("%.0f burst: START %ld MiB in %.0f ms, hold %.0f s, own adj %s", ms(CLOCK_REALTIME), mib, span, secs, a);
    for (;;) {
        printf("%.0f burst: +%.3f s held %ld MiB avail %ld kB free %ld kB\n", ms(CLOCK_REALTIME), (ms(CLOCK_BOOTTIME) - t0) / 1e3, held, meminfo("MemAvailable:"), meminfo("MemFree:")); fflush(stdout);
        double next;
        if (held < mib) {
            uint64_t *b = mmap(NULL, SZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (b == MAP_FAILED) { perror("mmap"); return 1; }
            for (size_t i = 0; i < SZ / 8; i++) b[i] = xr();
            held += STEP; next = t0 + ++k * span * STEP / mib;
            if (held >= mib) { full = ms(CLOCK_BOOTTIME); printf("%.0f burst: FULL %ld MiB after %.0f ms\n", ms(CLOCK_REALTIME), held, full - t0); }
        } else { if (ms(CLOCK_BOOTTIME) - full >= secs * 1e3) break; next = ms(CLOCK_BOOTTIME) + 100; }
        double w = next - ms(CLOCK_BOOTTIME); if (w > 0) usleep((useconds_t) (w * 1000));
    }
    printf("%.0f burst: RELEASE %ld MiB\n", ms(CLOCK_REALTIME), held); return 0; }
static long bp_mib; static double bp_t0, bp_span; static atomic_long bp_next, bp_held;
static void *bp_fill(void *seed) { // each thread takes the next 32 MiB step, waits for that step's time, fills it with its own random stream
    uint64_t x = 88172645463325252ull ^ ((uint64_t) (uintptr_t) seed * 0x9E3779B97F4A7C15ull);
    for (;;) {
        const long k = atomic_fetch_add(&bp_next, 1); if (k * 32 >= bp_mib) return NULL;
        double w = bp_t0 + k * bp_span * 32 / bp_mib - ms(CLOCK_BOOTTIME); if (w > 0) usleep((useconds_t) (w * 1000));
        uint64_t *b = mmap(NULL, 32 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (b == MAP_FAILED) { perror("mmap"); exit(1); }
        for (size_t i = 0; i < (32 << 20) / 8; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; b[i] = x; }
        atomic_fetch_add(&bp_held, 32);
    }
}
static int burstp(long mib, double span, double secs, int n) {
    pthread_t t[8]; char a[32] = "?"; slurp("/proc/self/oom_score_adj", a, sizeof a); double full = 0; if (n < 1 || n > 8) return 2;
    bp_mib = mib; bp_span = span; bp_t0 = ms(CLOCK_BOOTTIME);
    printf("%.0f burst: START %ld MiB in %.0f ms, hold %.0f s, %d threads, own adj %s", ms(CLOCK_REALTIME), mib, span, secs, n, a);
    for (long i = 0; i < n; i++) pthread_create(&t[i], NULL, bp_fill, (void *) (i + 1));
    for (;;) {
        const long h = atomic_load(&bp_held); if (h >= mib && !full) { full = ms(CLOCK_BOOTTIME); printf("%.0f burst: FULL %ld MiB after %.0f ms\n", ms(CLOCK_REALTIME), h, full - bp_t0); }
        printf("%.0f burst: +%.3f s held %ld MiB avail %ld kB free %ld kB\n", ms(CLOCK_REALTIME), (ms(CLOCK_BOOTTIME) - bp_t0) / 1e3, h, meminfo("MemAvailable:"), meminfo("MemFree:")); fflush(stdout);
        if (full && ms(CLOCK_BOOTTIME) - full >= secs * 1e3) break;
        usleep(full ? 100000 : 20000);
    }
    printf("%.0f burst: RELEASE %ld MiB\n", ms(CLOCK_REALTIME), atomic_load(&bp_held)); return 0; }
int main(int c, char **v) {
    if (c == 3 && !strcmp(v[1], "sample")) return sample(v[2]);
    if (c == 4 && !strcmp(v[1], "pc")) return pc(v[2], v[3]);
    if ((c == 5 || c == 7) && !strcmp(v[1], "ramp")) return ramp(atol(v[2]), atol(v[3]), atol(v[4]), c == 7 ? atol(v[5]) : 1100, c == 7 ? atol(v[6]) : 3);
    if (c == 4 && !strcmp(v[1], "squeeze")) return squeeze(atol(v[2]), atof(v[3]));
    if (c == 5 && !strcmp(v[1], "burst")) return burst(atol(v[2]), atof(v[3]), atof(v[4]));
    if (c == 6 && !strcmp(v[1], "burstp")) return burstp(atol(v[2]), atof(v[3]), atof(v[4]), atoi(v[5]));
    fprintf(stderr, "usage: see the top of mapkit.c\n"); return 2; }
