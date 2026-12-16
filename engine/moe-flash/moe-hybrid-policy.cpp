#include "moe-hybrid-policy.h"

#include <climits>
#include <initializer_list>

int moe_hybrid_ubatch(const moe_hybrid_policy & p, float t, int forced) {
    if (!moe_hybrid_zone_known(t)) {
        return forced > 0 ? forced : p.ubatch_warm; // unknown: the cooler setting
    }
    if (t > p.temp_ub512_max_c) {
        return 0;
    }
    if (forced > 0) {
        return forced;
    }
    return t <= p.temp_ub1024_max_c ? p.ubatch_cool : p.ubatch_warm;
}

float moe_hybrid_t_cpu(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int n) {
    return n / p.cpu_tps + (s.cpu_ctx ? 0.0f : p.cpu_ctx_s);
}

static float gpu_fixed(const moe_hybrid_policy & p, const moe_hybrid_situation & s) {
    return (s.gpu_model_loaded ? 0.0f : p.gpu_load_s) + p.gpu_ctx_s + (s.gpu_used ? 0.0f : p.gpu_first_use_s) +
           (s.cpu_ctx ? p.cpu_to_gpu_s : 0.0f) + p.handoff_s;
}

static float gpu_tps(const moe_hybrid_policy & p, int n, int ubatch) {
    return ubatch >= 1024 && n >= 1024 ? p.gpu_tps_1024 : p.gpu_tps_512;
}

float moe_hybrid_t_gpu(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int n, int ubatch) {
    return gpu_fixed(p, s) + n / gpu_tps(p, n, ubatch);
}

static bool gpu_wins(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int n, int ubatch) {
    return n >= p.min_rows && n >= 2 && p.margin * moe_hybrid_t_gpu(p, s, n, ubatch) <= moe_hybrid_t_cpu(p, s, n);
}

int moe_hybrid_threshold(const moe_hybrid_policy & p, const moe_hybrid_situation & s, int ubatch) {
    if (p.min_tokens > 0) {
        return p.min_tokens < 2 ? 2 : p.min_tokens;
    }
    // the rate changes at 1,024 tokens, so the condition is not one line: search (monotone on each side)
    const int cap = 1 << 20;
    if (!gpu_wins(p, s, cap, ubatch)) {
        return INT_MAX;
    }
    int lo = 1, hi = cap; // lo loses or is below min_rows, hi wins
    for (int probe : { 1023, 1024 }) {
        if (gpu_wins(p, s, probe, ubatch)) {
            hi = probe < hi ? probe : hi;
        }
    }
    if (hi == 1024 && !gpu_wins(p, s, 1023, ubatch)) {
        return 1024; // wins only from the -ub 1024 rate on
    }
    while (hi - lo > 1) {
        const int mid = lo + (hi - lo) / 2;
        if (gpu_wins(p, s, mid, ubatch)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

moe_hybrid_decision moe_hybrid_decide(const moe_hybrid_policy & p, const moe_hybrid_situation & s) {
    moe_hybrid_decision d;
    d.ubatch = moe_hybrid_ubatch(p, s.gpu_temp_c, s.ubatch_forced);
    const int ub = d.ubatch > 0 ? d.ubatch : p.ubatch_warm;
    d.threshold = moe_hybrid_threshold(p, s, ub);
    d.t_cpu_s   = moe_hybrid_t_cpu(p, s, s.n_new);
    d.t_gpu_s   = moe_hybrid_t_gpu(p, s, s.n_new, ub);
    if (s.n_new < d.threshold) {
        d.why = MOE_HYBRID_SHORT;
        return d;
    }
    if (!moe_hybrid_zone_known(s.gpu_temp_c)) {
        d.why = MOE_HYBRID_TEMP_UNKNOWN;
        return d;
    }
    if (d.ubatch == 0) {
        d.why = MOE_HYBRID_HOT;
        return d;
    }
    if (s.mem_avail_kb >= 0) {
        // the CPU context is freed before the GPU context exists; model G's share is in use already when it is loaded
        const int64_t g_side = (ub >= 1024 ? p.g_side_1024_kb : p.g_side_512_kb) - (s.gpu_model_loaded ? p.g_model_kb : 0);
        const int64_t avail  = s.mem_avail_kb + (s.cpu_ctx ? s.pool_kb : 0);
        if (avail - g_side < p.mem_floor_kb + p.mem_margin_kb) {
            d.why = MOE_HYBRID_MEMORY;
            return d;
        }
    }
    d.gpu = true;
    d.why = MOE_HYBRID_GPU;
    return d;
}

bool moe_hybrid_keep_gpu_model(const moe_hybrid_policy & p, int64_t mem_avail_kb, bool cpu_ctx) {
    if (mem_avail_kb < 0) {
        return false; // unknown: do not hold 1.6 GB next to the pool
    }
    return mem_avail_kb - (cpu_ctx ? 0 : p.cpu_side_kb) >= p.mem_floor_kb + p.mem_keep_margin_kb;
}

const char * moe_hybrid_why_str(moe_hybrid_why w) {
    switch (w) {
        case MOE_HYBRID_GPU:    return "gpu";
        case MOE_HYBRID_SHORT:  return "short";
        case MOE_HYBRID_HOT:    return "hot";
        case MOE_HYBRID_MEMORY: return "memory";
        case MOE_HYBRID_TEMP_UNKNOWN: return "temp-unknown"; // one word: metric lines are name=value
    }
    return "?";
}

int moe_hybrid_heat_clamp(moe_hybrid_policy & p) {
    const moe_hybrid_policy d;
    int r = 0;
    if (!(p.temp_gpu_stop_c <= d.temp_gpu_stop_c)) { // NaN too
        p.temp_gpu_stop_c = d.temp_gpu_stop_c;
        r |= MOE_HYBRID_CLAMP_LIMIT;
    }
    if (p.heat_stop_k > d.heat_stop_k) { // more readings = a weaker stop
        p.heat_stop_k = d.heat_stop_k;
        r |= MOE_HYBRID_CLAMP_K;
    }
    if (p.heat_stop_window_ms < d.heat_stop_window_ms) { // a shorter window = a weaker stop (1 ms: never at 100 ms readings)
        p.heat_stop_window_ms = d.heat_stop_window_ms;
        r |= MOE_HYBRID_CLAMP_WINDOW;
    }
    if (p.heat_stop_gap_ms > d.heat_stop_gap_ms) { // a longer gap counts fewer readings
        p.heat_stop_gap_ms = d.heat_stop_gap_ms;
        r |= MOE_HYBRID_CLAMP_GAP;
    }
    return r;
}

bool moe_hybrid_heat_count::add(const moe_hybrid_policy & p, float z, double t) {
    if (!(z >= p.temp_gpu_stop_c)) {
        return false;
    }
    if (!hot_ms.empty() && t - hot_ms.back() < p.heat_stop_gap_ms) {
        return false; // the same spike as the last counted reading
    }
    size_t keep = 0;
    for (double h : hot_ms) {
        if (t - h <= p.heat_stop_window_ms) {
            hot_ms[keep++] = h;
        }
    }
    hot_ms.resize(keep);
    hot_ms.push_back(t);
    return (int) hot_ms.size() >= (p.heat_stop_k > 1 ? p.heat_stop_k : 1);
}
