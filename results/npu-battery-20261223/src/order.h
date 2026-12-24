// The order of the runs. Every round holds each mode once. Of all such orders, takes the first with, in this rule order:
//  1. the fewest repeated neighbours (no mode twice in a row; no "B right after A" twice, so nobody always follows a hot mode)
//  2. the most equal mean place (battery level and slow warming fall by place in the row)
//  3. the most different places inside the rounds (nobody is always first or always last)
//  4. the most equal spread of places (a curved drift)
// Up to 4 modes x 4 rounds are searched completely; above that the rounds just rotate. Host test: scripts/test_host.sh
#include <string.h>
#define ORDER_MAX 64
static int order_perms(int n, int out[][8]) {
    int a[8], c = 0; for (int i = 0; i < n; i++) a[i] = i;
    for (;;) { // next permutation, in alphabetical order
        memcpy(out[c++], a, sizeof a); int i = n - 2; while (i >= 0 && a[i] > a[i + 1]) i--; if (i < 0) return c;
        int j = n - 1; while (a[j] < a[i]) j--; int t = a[i]; a[i] = a[j]; a[j] = t; for (int l = i + 1, r = n - 1; l < r; l++, r--) { t = a[l]; a[l] = a[r]; a[r] = t; }
    }
}
static long order_cost(const int * o, int n, int rounds) {
    int follow[8][8] = {{0}}, sum[8] = {0}, sq[8] = {0}, in[8][8] = {{0}}, rep = 0, same = 0; const int len = n * rounds;
    for (int i = 0; i < len; i++) { sum[o[i]] += i + 1; sq[o[i]] += (i + 1) * (i + 1); if (in[o[i]][i % n]++) same++; if (i) { if (o[i] == o[i - 1]) rep += 10; else if (follow[o[i - 1]][o[i]]++) rep++; } }
    int lo = sum[0], hi = sum[0], ql = sq[0], qh = sq[0]; for (int m = 1; m < n; m++) { if (sum[m] < lo) lo = sum[m]; if (sum[m] > hi) hi = sum[m]; if (sq[m] < ql) ql = sq[m]; if (sq[m] > qh) qh = sq[m]; }
    return ((long) rep * 1000 + (hi - lo)) * 1000000L + (long) same * 10000L + (qh - ql);
}
static void order_make(int n, int rounds, int * best) {
    for (int r = 0; r < rounds; r++) for (int i = 0; i < n; i++) best[r * n + i] = (r + i) % n;
    if (n < 2 || n > 4 || rounds < 2 || rounds > 4) return;
    static int p[24][8]; const int np = order_perms(n, p); long bc = order_cost(best, n, rounds); int pick[4] = {0}, o[16];
    for (;;) { // the first round stays in the order of the list: the others say everything
        for (int r = 0; r < rounds; r++) memcpy(o + r * n, p[pick[r]], n * sizeof(int));
        const long c = order_cost(o, n, rounds); if (c < bc) { bc = c; memcpy(best, o, n * rounds * sizeof(int)); }
        int r = rounds - 1; while (r > 0 && ++pick[r] == np) pick[r--] = 0; if (r == 0) return;
    }
}
