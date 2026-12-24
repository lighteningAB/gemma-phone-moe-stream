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
    double T[6] = {0}; const char * mode = "?"; for (int i = 1; i + 1 < c; i++) { if (!strcmp(v[i], "--energy")) sscanf(v[i + 1], "%lf,%lf,%lf,%lf,%lf,%lf", T, T + 1, T + 2, T + 3, T + 4, T + 5); if (!strcmp(v[i], "--mode")) mode = v[i + 1]; }
    FILE * f = fopen(fk("gate_pid"), "w"); fprintf(f, "%d\n", getpid()); fclose(f); if (strcmp(getenv("GGML_HEXAGON_NHMX"), "0")) return 1;
    phase("load", 3, 1, 0); phase("settle", T[0], 0, 0); phase("idle", T[1], 0, 0); phase("prompt", T[2], 6, 6 * 553); phase("gap", T[3], 0, 0);
    phase("reply", T[4], 4, 600); phase("gap2", T[3], 0, 0); phase("idle2", T[5], 0, 0);
    fprintf(stderr, "text reply a carriage return\rlives in this reply\nE done mode=%s prompt_tokens=553 reply_tokens=150\n", mode); return 0;
}
