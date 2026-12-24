// shim.h: lets the phone's battery-run.c run unchanged on a Mac, against a pretend phone in the folder $FAKE.
// Time runs SPEED times faster. "The phone sleeps" = the number in $FAKE/slept_ms grows: CLOCK_BOOTTIME jumps, CLOCK_MONOTONIC does not,
// as on a real phone. Files in $FAKE: ua uah vbat status plugged level (battery), temp, screen, and counters that make the next N
// readings fail: fail_dump fail_prop fail_temp. nokill: the model program ignores SIGKILL, as one stuck in a driver does.
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <dlfcn.h>
#ifndef SPEED
#define SPEED 20
#endif
#define CLOCK_BOOTTIME 1007
#define PR_SET_PDEATHSIG 0
#define PR_SET_NAME 0
#define prctl(...) ((void) 0)
#define PROP_VALUE_MAX 92
#define F_SETPIPE_SZ F_GETFD
int fdatasync(int);
static inline const char * fk(const char * n) { static char p[512]; snprintf(p, sizeof p, "%s/%s", getenv("FAKE"), n); return p; }
static inline double fk_num(const char * n, double other) { FILE * f = fopen(fk(n), "r"); double v = other; if (f) { if (fscanf(f, "%lf", &v) != 1) v = other; fclose(f); } return v; }
static inline bool fk_fail(const char * n) { const int k = (int) fk_num(n, 0); if (k <= 0) return false; FILE * f = fopen(fk(n), "w"); fprintf(f, "%d\n", k - 1); fclose(f); return true; }
static inline int fk_clock(int c, struct timespec * t) {
    struct timespec r; clock_gettime(CLOCK_MONOTONIC, &r); double s = 1000 + (r.tv_sec + r.tv_nsec / 1e9 - atof(getenv("FAKE_T0"))) * SPEED;
    if (c == CLOCK_BOOTTIME) s += fk_num("slept_ms", 0) / 1e3;
    t->tv_sec = (time_t) s; t->tv_nsec = (long) ((s - (double) t->tv_sec) * 1e9); return 0;
}
static inline int fk_usleep(double us) { return usleep((useconds_t) (us / SPEED)); }
static inline int fk_pipe2(int * p, int fl) { if (pipe(p)) return -1; if (fl & O_CLOEXEC) { fcntl(p[0], F_SETFD, FD_CLOEXEC); fcntl(p[1], F_SETFD, FD_CLOEXEC); } return 0; }
static inline int fk_open(const char * p, int fl, ...) { if (strstr(p, "zone0/temp") && fk_fail("fail_temp")) { errno = EIO; return -1; } return open(p, fl, 0644); }
static inline int fk_kill(pid_t p, int s) { if (s == SIGKILL && p > 0 && !access(fk("nokill"), F_OK) && p == (pid_t) fk_num("gate_pid", -1)) return 0; return kill(p, s); }
static inline int __system_property_get(const char * n, char * v) { (void) n; snprintf(v, PROP_VALUE_MAX, "%d", (int) fk_num("screen", 2)); return 1; }

// ---- the two battery services
typedef struct { int which; } AIBinder; typedef struct { int x; } AIBinder_Class; typedef struct { int id, at; } AParcel; typedef int binder_status_t; typedef uint32_t transaction_code_t;
#define STATUS_OK 0
#define STATUS_UNKNOWN_TRANSACTION 1
static AIBinder fk_b[2] = {{0}, {1}}; static AIBinder_Class fk_c; static AParcel fk_p;
static AIBinder * fk_check(const char * n) { return &fk_b[!strcmp(n, "battery")]; }
#define dlopen(a, b) NULL
#define dlsym(h, n) ((void *) fk_check)
#define AIBinder_Class_define(...) (&fk_c)
#define AIBinder_associateClass(b, c) ((b) && (c))
#define AIBinder_decStrong(b) ((void) (b))
static inline int AIBinder_prepareTransaction(AIBinder * b, AParcel ** in) { if (!b) return 2; fk_p.at = 0; *in = &fk_p; return 0; }
#define AParcel_writeInt32(p, v) ((p)->id = (v))
#define AParcel_delete(p) ((void) (p))
static inline int AIBinder_transact(AIBinder * b, int code, AParcel ** in, AParcel ** out, int fl) { (void) b; (void) code; (void) fl; *out = *in; return fk_fail("fail_prop") ? 3 : 0; }
static inline int AParcel_readInt32(AParcel * p, int32_t * v) { *v = p->at++ == 2; return 0; }
static inline int AParcel_readInt64(AParcel * p, int64_t * v) { *v = (int64_t) (p->id == 1 ? fk_num("uah", 3e6) : p->id == 2 ? fk_num("ua", -5e5) : fk_num("status", 3)); return 0; }
static inline int AIBinder_dump(AIBinder * b, int fd, const char ** a, int n) {
    (void) a; (void) n; if (!b || fk_fail("fail_dump")) return 3; const bool in = fk_num("plugged", 0) > 0;
    dprintf(fd, "  AC powered: false\n  USB powered: %s\n  level: %d\n  voltage: 4000\n  Charge counter: 3000000\n", in ? "true" : "false", (int) fk_num("level", 80)); return 0;
}
#define clock_gettime fk_clock
#define usleep fk_usleep
#define pipe2 fk_pipe2
#define open fk_open
#define kill fk_kill
