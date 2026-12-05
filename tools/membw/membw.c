// Memory read bandwidth: N threads each scan their own slice of a large buffer with NEON loads.
// Prints `metric: membw_tN_gbps=...` (best of the passes) for the thread counts given.
// usage: membw [BUFFER_MIB=2048] [PASSES=4] [THREADS...=1 2 4 6]
// The point of comparison: bytes of weights per second that the model's matmuls get through
// (tools/opprof). Threads are not pinned, like llama.cpp's.
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint8_t * buf;
static size_t    slice;
static volatile int go;
static volatile uint64_t sink;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void * scan(void * arg) {
    const uint8_t * p = buf + (size_t) (intptr_t) arg * slice;
    while (!go) {
    }
    uint8x16_t a = vdupq_n_u8(0), b = a, c = a, d = a;
    for (size_t i = 0; i + 64 <= slice; i += 64) {
        a = veorq_u8(a, vld1q_u8(p + i));
        b = veorq_u8(b, vld1q_u8(p + i + 16));
        c = veorq_u8(c, vld1q_u8(p + i + 32));
        d = veorq_u8(d, vld1q_u8(p + i + 48));
    }
    a = veorq_u8(veorq_u8(a, b), veorq_u8(c, d));
    __sync_fetch_and_add(&sink, vgetq_lane_u64(vreinterpretq_u64_u8(a), 0));
    return NULL;
}

int main(int argc, char ** argv) {
    const size_t mib    = argc > 1 ? strtoull(argv[1], NULL, 10) : 2048;
    const int    passes = argc > 2 ? atoi(argv[2]) : 4;
    int          def[]  = { 1, 2, 4, 6 };
    int          n      = argc > 3 ? argc - 3 : 4;
    const size_t bytes  = mib << 20;
    if (posix_memalign((void **) &buf, 4096, bytes)) {
        return 1;
    }
    for (size_t i = 0; i < bytes; i += 8) { // touch every page with non-trivial data
        *(uint64_t *) (buf + i) = i * 0x9E3779B97F4A7C15ull;
    }
    for (int k = 0; k < n; k++) {
        const int nt = argc > 3 ? atoi(argv[3 + k]) : def[k];
        slice        = (bytes / nt) & ~(size_t) 63;
        double best  = 0;
        for (int pass = 0; pass < passes; pass++) {
            pthread_t th[64];
            go = 0;
            for (int t = 0; t < nt; t++) {
                pthread_create(&th[t], NULL, scan, (void *) (intptr_t) t);
            }
            struct timespec nap = { 0, 20000000 }; // let the threads reach their spin loop
            nanosleep(&nap, NULL);
            const double t0 = now();
            go = 1;
            for (int t = 0; t < nt; t++) {
                pthread_join(th[t], NULL);
            }
            const double dt = now() - t0;
            const double g = slice * (double) nt / dt / 1e9;
            if (g > best) {
                best = g;
            }
        }
        printf("metric: membw_t%d_gbps=%.2f\n", nt, best);
    }
    return (int) (sink & 0);
}
