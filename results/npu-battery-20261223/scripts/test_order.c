// Checks order.h: 4 modes x 3 and 4 rounds, 3 modes x 3.
#include <assert.h>
#include <stdio.h>
#include "order.h"
int main(void) {
    const char * m[] = {"cpu", "gpu", "npu", "split-cpu"}; const int cfg[][2] = {{4, 3}, {4, 4}, {3, 3}};
    for (int k = 0; k < 3; k++) {
        const int n = cfg[k][0], r = cfg[k][1]; int o[ORDER_MAX], f[8][8] = {{0}}, lo = 1000, hi = 0; order_make(n, r, o);
        printf("order %d modes x %d rounds:", n, r);
        for (int i = 0; i < n * r; i++) { printf(" %s", m[o[i]]); if (i) { assert(o[i] != o[i - 1]); f[o[i - 1]][o[i]]++; } }
        for (int q = 0; q < r; q++) { int seen = 0; for (int i = 0; i < n; i++) seen |= 1 << o[q * n + i]; assert(seen == (1 << n) - 1); }
        for (int a = 0; a < n; a++) { int s = 0, worst = 0; for (int i = 0; i < n * r; i++) if (o[i] == a) s += i + 1; for (int b = 0; b < n; b++) if (f[b][a] > worst) worst = f[b][a]; if (n == 4) assert(worst <= 1 + (r > 3)); if (s < lo) lo = s; if (s > hi) hi = s; }
        assert(hi - lo <= r); printf(" | mean places differ by %.2f at most\n", (double) (hi - lo) / r);
    }
    return 0;
}
