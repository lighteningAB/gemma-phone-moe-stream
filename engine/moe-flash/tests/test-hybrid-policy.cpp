// Routing policy of the hybrid session (moe-hybrid-policy.h): thresholds of the cost model, heat rule, memory rules.
// No model, no device. scripts/test-engine.sh runs it.

#include "moe-hybrid-policy.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <utility>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL line %d: %s\n", __LINE__, #cond); fails++; } } while (0)

int main() {
    moe_hybrid_policy p; // the defaults (Adreno 825 phone, 26B)

    // thresholds in the four situations of the header comment
    moe_hybrid_situation cold;                              // first prompt, nothing loaded
    moe_hybrid_situation pre = cold; pre.gpu_model_loaded = true; // first prompt, model G loaded in the background
    moe_hybrid_situation later = cold; later.cpu_ctx = true; later.gpu_used = true; // later chunk, model G reloaded
    moe_hybrid_situation kept = later; kept.gpu_model_loaded = true;               // later chunk, model G kept
    const int t_cold = moe_hybrid_threshold(p, cold, 512), t_pre = moe_hybrid_threshold(p, pre, 512);
    const int t_later = moe_hybrid_threshold(p, later, 512), t_kept = moe_hybrid_threshold(p, kept, 512);
    printf("threshold tokens: first prompt cold %d, first prompt model G preloaded %d, later chunk reload %d, later chunk kept %d\n",
           t_cold, t_pre, t_later, t_kept);
    CHECK(t_cold == 1036);
    CHECK(t_pre == 461);
    CHECK(t_later == 867);
    CHECK(t_kept == 292);
    // -ub 1024: the faster rate applies from 1,024 tokens on, so the cold threshold drops to 1,024
    CHECK(moe_hybrid_threshold(p, cold, 1024) == 1024);
    CHECK(moe_hybrid_threshold(p, kept, 1024) == 292);
    // at the threshold the GPU estimate wins by the margin, one token below it does not
    CHECK(p.margin * moe_hybrid_t_gpu(p, cold, t_cold, 512) <= moe_hybrid_t_cpu(p, cold, t_cold));
    CHECK(p.margin * moe_hybrid_t_gpu(p, cold, t_cold - 1, 512) > moe_hybrid_t_cpu(p, cold, t_cold - 1));
    // the measured case: 2,674 tokens, cold: CPU 1.6 + 68.6 s, GPU 13.1 + 21.4 s
    CHECK(moe_hybrid_t_cpu(p, cold, 2674) > 69.0f && moe_hybrid_t_cpu(p, cold, 2674) < 71.0f);
    CHECK(moe_hybrid_t_gpu(p, cold, 2674, 1024) > 33.5f && moe_hybrid_t_gpu(p, cold, 2674, 1024) < 35.5f);

    // default: 512 rows at every zone (gate 7); the 1024 rules below are checked with ubatch_cool set to 1024
    CHECK(moe_hybrid_ubatch(p, 30.0f) == 512 && moe_hybrid_ubatch(p, 43.0f) == 512);
    p.ubatch_cool = 1024;

    // routing by length
    moe_hybrid_situation s = cold;
    s.gpu_temp_c = 40;
    s.n_new = 42;
    CHECK(!moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).why == MOE_HYBRID_SHORT);
    s.n_new = 1023;
    CHECK(!moe_hybrid_decide(p, s).gpu);
    s.n_new = 1024;
    CHECK(moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).ubatch == 1024);
    s.n_new = 2673;
    CHECK(moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).ubatch == 1024);

    // heat: 1,024 rows up to 43 C, 512 rows up to 51 C, CPU above; unknown temperature: 512 rows from
    // moe_hybrid_ubatch() alone, but moe_hybrid_decide() keeps the chunk on the CPU
    CHECK(moe_hybrid_ubatch(p, 43.0f) == 1024);
    CHECK(moe_hybrid_ubatch(p, 43.5f) == 512);
    CHECK(moe_hybrid_ubatch(p, 51.0f) == 512);
    CHECK(moe_hybrid_ubatch(p, 51.5f) == 0);
    CHECK(moe_hybrid_ubatch(p, -1000.0f) == 512);
    CHECK(moe_hybrid_ubatch(p, NAN) == 512 && moe_hybrid_ubatch(p, INFINITY) == 512 && moe_hybrid_ubatch(p, -INFINITY) == 512);
    CHECK(!moe_hybrid_zone_known(NAN) && !moe_hybrid_zone_known(INFINITY) && !moe_hybrid_zone_known(-501.0f) && moe_hybrid_zone_known(30.0f));
    CHECK(moe_hybrid_ubatch(p, 30.0f, 512) == 512);   // a forced ubatch stays
    CHECK(moe_hybrid_ubatch(p, 60.0f, 1024) == 0);    // but the heat limit still applies
    s.gpu_temp_c = 47;
    CHECK(moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).ubatch == 512);
    s.gpu_temp_c = 70; // the zone after a decode phase (72-78 C measured at the end of CPU runs)
    CHECK(!moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).why == MOE_HYBRID_HOT);
    s.gpu_temp_c = -1000;
    CHECK(!moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).why == MOE_HYBRID_TEMP_UNKNOWN);
    for (float bad : { NAN, INFINITY, -INFINITY }) { // a gpu_temp_fn's error value is not a cool zone
        s.gpu_temp_c = bad;
        CHECK(!moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).why == MOE_HYBRID_TEMP_UNKNOWN);
    }
    s.gpu_temp_c = -1000;
    s.n_new = 42; // short stays short (the reason a chunk is not on the GPU is its length first)
    CHECK(moe_hybrid_decide(p, s).why == MOE_HYBRID_SHORT);
    s.n_new = 2673;

    // memory: the G side (3.4 GB at 1,024 rows) must leave floor + margin (2.5 GB)
    s.gpu_temp_c = 40;
    s.mem_avail_kb = 11200000; // the test phone at a start
    CHECK(moe_hybrid_decide(p, s).gpu);
    s.mem_avail_kb = 5800000;  // 5.8 - 3.4 = 2.4 GB < 2.5 GB
    CHECK(!moe_hybrid_decide(p, s).gpu && moe_hybrid_decide(p, s).why == MOE_HYBRID_MEMORY);
    s.mem_avail_kb = 5900000;
    CHECK(moe_hybrid_decide(p, s).gpu);
    // later chunk: the pool (4 GB) comes back when the CPU context is freed: 4.6 + 4.0 - 3.4 = 5.2 GB
    moe_hybrid_situation l = later;
    l.n_new = 2000; l.gpu_temp_c = 40; l.mem_avail_kb = 4600000; l.pool_kb = 4096 * 1024;
    CHECK(moe_hybrid_decide(p, l).gpu);
    l.pool_kb = 0; // without that: 4.6 - 3.4 = 1.2 GB
    CHECK(!moe_hybrid_decide(p, l).gpu);

    // model G next to the pool: avail (model G loaded, no CPU context) - 6.0 GB >= 3.0 GB
    CHECK(!moe_hybrid_keep_gpu_model(p, 8700000, false));  // the test phone after a GPU chunk: 10.3 - 1.6 GB
    CHECK(!moe_hybrid_keep_gpu_model(p, 7500000, false));
    CHECK(moe_hybrid_keep_gpu_model(p, 9000000, false));
    CHECK(!moe_hybrid_keep_gpu_model(p, -1, false));       // unknown: not kept
    CHECK(moe_hybrid_keep_gpu_model(p, 3000000, true));    // CPU context exists already: only the floor + margin
    CHECK(!moe_hybrid_keep_gpu_model(p, 2900000, true));

    // overrides
    moe_hybrid_policy q = p;
    q.min_tokens = 300;
    CHECK(moe_hybrid_threshold(q, cold, 512) == 300);
    q = p;
    q.gpu_tps_512 = q.gpu_tps_1024 = 30; // a GPU slower than the CPU never wins
    CHECK(moe_hybrid_threshold(q, cold, 512) == INT_MAX);

    // heat stop overrides: only stricter ones stay (limit and k: at most the default, window: at least, gap: at most)
    q = p;
    CHECK(moe_hybrid_heat_clamp(q) == 0);
    q.temp_gpu_stop_c = 90; q.heat_stop_k = 1; q.heat_stop_window_ms = 3000; q.heat_stop_gap_ms = 0;
    CHECK(moe_hybrid_heat_clamp(q) == 0 && q.temp_gpu_stop_c == 90 && q.heat_stop_k == 1 && q.heat_stop_window_ms == 3000 && q.heat_stop_gap_ms == 0);
    q.temp_gpu_stop_c = 99; q.heat_stop_k = 3; q.heat_stop_window_ms = 1; q.heat_stop_gap_ms = 200;
    CHECK(moe_hybrid_heat_clamp(q) == (MOE_HYBRID_CLAMP_LIMIT | MOE_HYBRID_CLAMP_K | MOE_HYBRID_CLAMP_WINDOW | MOE_HYBRID_CLAMP_GAP));
    CHECK(q.temp_gpu_stop_c == 95 && q.heat_stop_k == 2 && q.heat_stop_window_ms == 1000 && q.heat_stop_gap_ms == 50);
    q.temp_gpu_stop_c = NAN; q.heat_stop_window_ms = 999;
    CHECK(moe_hybrid_heat_clamp(q) == (MOE_HYBRID_CLAMP_LIMIT | MOE_HYBRID_CLAMP_WINDOW) && q.temp_gpu_stop_c == 95 && q.heat_stop_window_ms == 1000);

    // the stop rule on synthetic readings (time ms, zone C), defaults: 2 readings >= 95 C within 1 s, >= 50 ms apart
    auto fires_at = [&](const moe_hybrid_policy & pp, std::initializer_list<std::pair<double, float>> seq) {
        moe_hybrid_heat_count h;
        int i = 0;
        for (const auto & r : seq) {
            if (h.add(pp, r.second, r.first)) { return i; }
            i++;
        }
        return -1;
    };
    // a boundary reading and a sampler reading of one spike 3 ms apart: one reading, no stop
    CHECK(fires_at(p, { { 0, 80 }, { 100, 96 }, { 103, 97 }, { 200, 80 }, { 300, 82 } }) == -1);
    // the spike lasts: the sampler's next reading (100 ms later) is the second one
    CHECK(fires_at(p, { { 0, 80 }, { 100, 96 }, { 103, 97 }, { 200, 96 } }) == 3);
    // 49 ms apart: no; 50 ms: yes
    CHECK(fires_at(p, { { 100, 96 }, { 149, 96 } }) == -1);
    CHECK(fires_at(p, { { 100, 96 }, { 150, 96 } }) == 1);
    // a reading within the gap does not reset the gap: 100, 140 (same spike), 160 (60 ms after 100: counted)
    CHECK(fires_at(p, { { 100, 96 }, { 140, 96 }, { 160, 96 } }) == 2);
    // window: 1,000 ms apart counts, 1,001 does not; a third reading pairs with the one inside its window
    CHECK(fires_at(p, { { 0, 95 }, { 1000, 95 } }) == 1);
    CHECK(fires_at(p, { { 0, 95 }, { 1001, 95 } }) == -1);
    CHECK(fires_at(p, { { 0, 95 }, { 1001, 95 }, { 1500, 94.9f }, { 1900, 96 } }) == 3);
    // below the limit or NaN never counts; k = 1 stops on one reading, gap 0 counts readings 1 ms apart
    CHECK(fires_at(p, { { 0, 94.9f }, { 100, NAN }, { 200, 94.9f } }) == -1);
    q = p; q.heat_stop_k = 1;
    CHECK(fires_at(q, { { 0, 80 }, { 100, 96 } }) == 1);
    q = p; q.heat_stop_gap_ms = 0;
    CHECK(fires_at(q, { { 100, 96 }, { 101, 96 } }) == 1);

    printf(fails ? "hybrid policy: %d FAILED\n" : "hybrid policy: PASS%.0d\n", fails);
    return fails ? 1 : 0;
}
