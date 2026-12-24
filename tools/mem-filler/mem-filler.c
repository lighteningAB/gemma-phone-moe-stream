// mem-filler MAX_MIB FLOOR_KB HOLD_S: takes memory in 128 MiB steps like a large app opening, until it has MAX_MIB or
// MemAvailable falls below FLOOR_KB, keeps it in use for HOLD_S seconds, then exits. The pages hold pseudo-random data
// (zram cannot shrink them). Gives everything back at once if MemAvailable drops 300 MB below the floor.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
static long avail_kb(void) {
    char l[128]; long v = 0; FILE * f = fopen("/proc/meminfo", "r");
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &v) == 1) break;
    if (f) fclose(f);
    return v;
}
int main(int c, char ** v) {
    if (c != 4) return 2;
    long max = atol(v[1]), floor_kb = atol(v[2]), hold = atol(v[3]), got = 0;
    const size_t step = 128u << 20; uint64_t * p[512]; int n = 0; uint64_t x = 88172645463325252ull;
    printf("start MemAvailable %ld kB\n", avail_kb());
    while (got + 128 <= max && n < 512 && avail_kb() > floor_kb + 131072) {
        p[n] = mmap(0, step, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p[n] == MAP_FAILED) break;
        for (size_t i = 0; i < step / 8; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; p[n][i] = x; }
        n++; got += 128; usleep(50000);
    }
    printf("holding %ld MiB, MemAvailable %ld kB\n", got, avail_kb()); fflush(stdout);
    time_t end = time(0) + hold; long lo = avail_kb(); uint64_t s = 0;
    for (int k = 0; time(0) < end; k++) {
        if (n) for (size_t i = 0; i < step / 8; i += 512) s += p[k % n][i];   // stay in use
        long a = avail_kb(); if (a < lo) lo = a;
        if (a < floor_kb - 300000) { printf("below the floor, letting go at %ld kB\n", a); break; }
        usleep(20000);
    }
    printf("done, lowest MemAvailable %ld kB (%d)\n", lo, (int) (s & 1));
    return 0;
}
