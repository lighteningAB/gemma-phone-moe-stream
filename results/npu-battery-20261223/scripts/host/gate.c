// gate.c: stands in for split-gate on the Mac. Prints the same marks on the same (shared, pretend) clock; computes nothing.
#include "shim.h"
static double boot(void) { struct timespec t; clock_gettime(CLOCK_BOOTTIME, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void phase(const char * n, double s, int reps, int tok) {
    fprintf(stderr, "E phase=%s start=%.0f\n", n, boot());
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); const double e = t.tv_sec + t.tv_nsec / 1e9 + s;
    do { usleep(200000); while (!access(fk("nokill"), F_OK)) usleep(1000000); clock_gettime(CLOCK_MONOTONIC, &t); } while (t.tv_sec + t.tv_nsec / 1e9 < e);
    fprintf(stderr, "E phase=%s end=%.0f reps=%d tokens=%d\n", n, boot(), reps, tok);
}
int main(int c, char ** v) {
    double T[6] = {0}, W[2] = {0}; int iw = 0, nr = 150; const char * mode = "?";
    for (int i = 1; i + 1 < c; i++) {
        if (!strcmp(v[i], "--energy")) sscanf(v[i + 1], "%lf,%lf,%lf,%lf,%lf,%lf", T, T + 1, T + 2, T + 3, T + 4, T + 5);
        if (!strcmp(v[i], "--idle-wake")) { iw = 1; sscanf(v[i + 1], "%lf,%lf", W, W + 1); }
        if (!strcmp(v[i], "--mode")) mode = v[i + 1];
        if (!strcmp(v[i], "-n")) nr = atoi(v[i + 1]);
    }
    FILE * f = fopen(fk("gate_pid"), "w"); fprintf(f, "%d\n", getpid()); fclose(f);
    const char * nhmx = getenv("GGML_HEXAGON_NHMX"), * pmode = getenv("GGML_HEXAGON_POWER_MODE"), * idle_ms = getenv("GGML_HEXAGON_IDLE_MS"), * lm = getenv("LLAMA_ARG_LOAD_MODE");
    if (!nhmx || strcmp(nhmx, "0")) return 1;
    if (!strcmp(mode, "npu-lowclock") && (!pmode || strcmp(pmode, "low_power_saver") || !idle_ms || strcmp(idle_ms, "0") || lm)) return 2;
    if (!strcmp(mode, "npu-idle") && (pmode || !idle_ms || strcmp(idle_ms, "1000") || lm)) return 3;
    if (!strcmp(mode, "npu") && (pmode || !idle_ms || strcmp(idle_ms, "0") || lm)) return 4;
    if (!strcmp(mode, "cpu") && (pmode || !idle_ms || strcmp(idle_ms, "0") || lm)) return 5;
    fprintf(stderr, "R start mode=%s nhmx=%s power_mode=%s idle_ms=%s\n", mode, nhmx, pmode ? pmode : "(unset)", idle_ms ? idle_ms : "(unset)");
    if (iw) {
        phase("load", 2, 1, 0); phase("settle", W[0], 0, 0); phase("idle", W[1], 0, 0); phase("wake", 2, 1, nr);
        fprintf(stderr, "E wake mode=%s prompt_tokens=40 reply_tokens=%d first_token_ms=320.0 reply_ms=2500.0 reply_tps=16.00 first_decode_ms=62.5 ids_hash=0123456789abcdef\n", mode, nr);
        fprintf(stderr, "E reply_tokens 101 202 303 404 505\n");
        fprintf(stderr, "text reply fixed reply text\nE done mode=%s prompt_tokens=40 reply_tokens=%d\n", mode, nr);
        return 0;
    }
    phase("load", 3, 1, 0); phase("settle", T[0], 0, 0); phase("idle", T[1], 0, 0); phase("prompt", T[2], 6, 6 * 553); phase("gap", T[3], 0, 0);
    phase("reply", T[4], 4, 600); phase("gap2", T[3], 0, 0); phase("idle2", T[5], 0, 0);
    fprintf(stderr, "text reply a carriage return\rlives in this reply\nE done mode=%s prompt_tokens=553 reply_tokens=150\n", mode); return 0;
}
