// fa-bench: time one decode FLASH_ATTN_EXT (one query row) at Gemma 4 26B's shapes, with K and V laid out as
// in llama.cpp's cache (all KV heads of a cell in one row, F16), on the ggml CPU backend.
//
//   fa-bench [N_THREADS=6] [ITERS=200] [N_KV_LOCAL=1024] [N_KV_GLOBAL=2688]
// FA_BENCH_DUMP=prefix writes the outputs; FA_BENCH_HOLES=1 masks every 7th cell.
//
// Shapes: local layer (head dim 256, 16 q heads, 8 KV heads, 1,024 cells: the sliding window) and global layer
// (head dim 512, 16 q heads, 2 KV heads, 2,688 cells: a 2,674-token context). Prints per shape the time per
// call and the K+V bytes one pass over the cells touches, and that over the time.
// GGML_FA_HEADS=0/1 picks the kernel path (patch 0014). Output: `metric: name=value` lines.

#include "ggml.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void run(const char * name, int D, int n_head, int n_head_kv, int n_kv, int n_threads, int iters) {
    ggml_init_params ip = { (size_t) n_kv * n_head_kv * D * 2 * 2 + ((size_t) 16 << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, n_head);
    ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * n_head_kv, n_kv); // cache rows: all heads of a cell
    ggml_tensor * vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * n_head_kv, n_kv);
    ggml_tensor * m  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
    uint32_t x = 1;
    const auto rnd = [&] { x = x * 1664525u + 1013904223u; return ((x >> 8) & 0xffff) / 65536.0f - 0.5f; };
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = rnd();
    for (ggml_tensor * t : { kc, vc }) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(rnd());
    }
    for (int i = 0; i < n_kv; ++i) ((ggml_fp16_t *) m->data)[i] = ggml_fp32_to_fp16(getenv("FA_BENCH_HOLES") && i % 7 == 3 ? -INFINITY : 0.0f);
    // views [D, n_kv, n_head_kv] with the cache's strides
    ggml_tensor * k = ggml_view_3d(ctx, kc, D, n_kv, n_head_kv, kc->nb[1], (size_t) D * 2, 0);
    ggml_tensor * v = ggml_view_3d(ctx, vc, D, n_kv, n_head_kv, vc->nb[1], (size_t) D * 2, 0);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    printf("metric: %s_work_mb=%.1f\n", name, plan.work_size / 1e6);
    ggml_graph_compute(gf, &plan); // warm-up
    // FA_BENCH_COLD=MiB: before every call write that much other memory, so K and V come from DRAM as in the
    // model (where the expert reads pass between two layers' attention); only the call is timed
    static std::vector<uint8_t> junk;
    const size_t cold = getenv("FA_BENCH_COLD") ? (size_t) atoi(getenv("FA_BENCH_COLD")) << 20 : 0;
    junk.resize(cold);
    double ms = 0;
    for (int i = 0; i < iters; ++i) {
        if (cold) {
            memset(junk.data(), i & 0xff, cold);
        }
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute(gf, &plan);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    ms /= iters;
    if (const char * dump = getenv("FA_BENCH_DUMP")) { // raw output, to compare two kernels bit for bit
        FILE * f = fopen((std::string(dump) + "." + name).c_str(), "wb");
        fwrite(out->data, 1, ggml_nbytes(out), f);
        fclose(f);
    }
    const double mb = (double) n_kv * n_head_kv * D * 2 * 2 / 1e6;
    printf("metric: %s_ms=%.4f\nmetric: %s_kv_mb=%.2f\nmetric: %s_gbps=%.2f\n", name, ms, name, mb, name, mb / ms);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const int n_threads = argc > 1 ? atoi(argv[1]) : 6;
    const int iters     = argc > 2 ? atoi(argv[2]) : 200;
    const int n_local  = argc > 3 ? atoi(argv[3]) : 1024;
    const int n_global = argc > 4 ? atoi(argv[4]) : 2688;
    run("local",  256, 16, 8, n_local,  n_threads, iters);
    run("global", 512, 16, 2, n_global, n_threads, iters);
    // per decoded token at a 2,674-token context: 25 local + 5 global layers
    return 0;
}
