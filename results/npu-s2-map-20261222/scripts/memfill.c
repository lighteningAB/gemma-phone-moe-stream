// memfill MIB: allocate MIB MiB of anonymous memory, fill it with incompressible data (so zram cannot shrink it),
// try mlock, report, then sleep until killed. usage: memfill 4096
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/mman.h>
static uint64_t s = 88172645463325252ull;
static inline uint64_t xr(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static long kb(const char *key, const char *f) {
    FILE *fp = fopen(f, "r"); char l[256]; long v = -1; size_t n = strlen(key);
    while (fp && fgets(l, sizeof l, fp)) if (!strncmp(l, key, n)) { v = atol(l + n); break; }
    if (fp) fclose(fp); return v;
}
int main(int argc, char **argv) {
    size_t mib = argc > 1 ? (size_t) atol(argv[1]) : 4096, bytes = mib << 20;
    uint64_t *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }
    for (size_t i = 0; i < bytes / 8; i++) p[i] = xr();
    int lk = mlock(p, bytes);
    printf("holding %zu MiB; mlock=%s; MemAvailable %ld kB; own VmRSS %ld kB; SwapFree %ld kB\n", mib, lk ? "no" : "yes",
           kb("MemAvailable:", "/proc/meminfo"), kb("VmRSS:", "/proc/self/status"), kb("SwapFree:", "/proc/meminfo"));
    fflush(stdout);
    for (;;) { for (size_t i = 0; i < bytes / 8; i += 512) p[i] ^= 1; sleep(5); } // keep the pages hot, so they are not reclaimed first
}
