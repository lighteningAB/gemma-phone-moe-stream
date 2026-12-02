// Slot remap test (docs/design.md, Correctness): mul_mat_id on the full expert
// tensors with the real ids must equal mul_mat_id on the engine's slot pool with
// the slot ids, byte for byte, while experts are evicted and re-read from a file.
//
// Two expert tensors at unaligned file offsets, like a fused gate_up and a down
// projection; the second has a per-expert scale, which mul_mat_id indexes with
// the matmul ids. Run for both policies, buffered and direct reads, and 1 or 4
// I/O threads. Rows that do not fit the pool run on the staging copy.
//
// Between the route ops and the expert matmuls the graph computes the reference
// (on the full tensors), so the reads really are in flight while other nodes run.
// A scripted phase checks that a miss never evicts an expert a later id of the
// same ubatch needs while the misses' reads run concurrently.

#include "moe-flash.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t E   = 32;   // experts
static constexpr int64_t K   = 4;    // experts per row
static constexpr int64_t D   = 256;  // n_embd
static constexpr int64_t F   = 64;   // n_ff
static constexpr int     N_SLOT = 8; // the engine's minimum, so evictions are frequent

static std::vector<uint8_t> random_q4_0(std::mt19937 & rng, int64_t ne0, int64_t ne1, int64_t ne2) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f(ne0 * ne1 * ne2);
    for (float & v : f) {
        v = nd(rng);
    }
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_0, ne0) * ne1 * ne2);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data(), q.data(), 0, ne1 * ne2, ne0, nullptr);
    return q;
}

static int run(const std::string & path, size_t off_a, size_t off_b, const std::vector<uint8_t> & qa, const std::vector<uint8_t> & qb,
               const std::vector<float> & scale_b, const std::string & policy, bool direct, int io_threads) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 4);

    // the full tensors play the role of the lazily mapped model tensors
    ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * cw = ggml_init(wp);
    ggml_tensor * a  = ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, D, 2*F, E); // gate_up
    ggml_tensor * b  = ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, F, D, E);   // down
    ggml_tensor * sb = ggml_new_tensor_1d(cw, GGML_TYPE_F32, E);          // down scale
    ggml_set_name(a, "a");
    ggml_set_name(b, "b");
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(a,  qa.data(), 0, qa.size());
    ggml_backend_tensor_set(b,  qb.data(), 0, qb.size());
    ggml_backend_tensor_set(sb, scale_b.data(), 0, scale_b.size() * sizeof(float));

    moe_flash_params p;
    p.model_path = path;
    p.pool_bytes = N_SLOT * (a->nb[2] + b->nb[2]);
    p.policy     = policy;
    p.direct     = direct;
    p.io_threads = io_threads;
    std::vector<std::vector<moe_flash_tensor>> layers(1);
    layers[0].push_back({ a, off_a, {} });
    layers[0].push_back({ b, off_b, scale_b });
    moe_flash_engine eng(p, E, K, std::move(layers));
    if (eng.n_slots() != N_SLOT) {
        fprintf(stderr, "expected %d slots, got %u\n", N_SLOT, eng.n_slots());
        return 1;
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> pick(0, E - 1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int fails = 0, wrong_scale_differs = 0, pooled_steps = 0, staged_steps = 0;

    const int n_random = 300;
    // scripted ubatches (rows of K ids). Under LRU the first two leave exactly 24..31 in the pool, 24..27 oldest.
    // Then each ubatch misses first and hits the oldest residents after: the misses must evict other slots,
    // and their reads run concurrently. With the protection that is exactly 2 + 2 + 4 misses.
    const std::vector<std::vector<int32_t>> script = {
        {24, 25, 26, 27}, {28, 29, 30, 31},
        {0, 1, 24, 25}, {2, 3, 28, 29}, {4, 5, 0, 1, 6, 7, 2, 3},
    };
    const int      script_warm     = 2;
    const uint64_t script_expected = 8;
    uint64_t script_misses0 = 0;

    for (int step = 0; step < n_random + (int) script.size(); ++step) {
        const bool scripted = step >= n_random;
        if (step == n_random + script_warm) {
            script_misses0 = eng.get_stats().misses;
        }
        // 1 or 2 rows fit the pool (K*rows <= 8), 3 rows run on the staging copy
        const int n_rows = scripted ? (int) script[step - n_random].size() / K : step % 10 == 9 ? 3 : 1 + step % 2;
        std::vector<int32_t> pos(n_rows);
        std::vector<int8_t>  out(n_rows, 1);
        for (int r = 0; r < n_rows; ++r) {
            pos[r] = step * 3 + r;
        }
        eng.begin_ubatch(n_rows, pos.data(), out.data());

        ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(cg, GGML_TYPE_F32, D, 1, n_rows);
        ggml_tensor * ids = ggml_new_tensor_2d(cg, GGML_TYPE_I32, K, n_rows);
        ggml_tensor * w   = ggml_new_tensor_3d(cg, GGML_TYPE_F32, 1, K, n_rows);
        ggml_set_input(x);
        ggml_set_input(ids);
        ggml_set_input(w);

        ggml_cgraph * gf = ggml_new_graph(cg);
        ggml_tensor * slots = nullptr;
        ggml_tensor * real  = eng.build_route(cg, gf, 0, ids, w, &slots); // adds the kick op to gf
        const bool pooled = n_rows * K <= N_SLOT;
        if (!slots) {
            fprintf(stderr, "step %d: no slot ids with a pool\n", step);
            return 1;
        }

        // reference: full tensors, real ids
        ggml_tensor * ha = ggml_mul_mat_id(cg, a, x, real);                          // [2F, K, rows]
        ggml_tensor * ga = ggml_swiglu_split(cg, ggml_view_3d(cg, ha, F, K, n_rows, ha->nb[1], ha->nb[2], 0),
                                                 ggml_view_3d(cg, ha, F, K, n_rows, ha->nb[1], ha->nb[2], F*ha->nb[0]));
        ggml_tensor * ref = ggml_mul_mat_id_ext(cg, b, ga, real, sb, nullptr);       // [D, K, rows]
        ggml_set_output(ref);

        ggml_tensor * got = nullptr, * bad = nullptr;
        ggml_build_forward_expand(gf, ref); // computed while the reads run
        {
            ggml_tensor * hp = ggml_mul_mat_id(cg, eng.pool_of(a), x, slots);
            ggml_tensor * gq = ggml_swiglu_split(cg, ggml_view_3d(cg, hp, F, K, n_rows, hp->nb[1], hp->nb[2], 0),
                                                     ggml_view_3d(cg, hp, F, K, n_rows, hp->nb[1], hp->nb[2], F*hp->nb[0]));
            got = ggml_mul_mat_id_ext(cg, eng.pool_of(b), gq, slots, eng.pool_scale_of(b), nullptr);
            // the model's scales indexed by slot id instead of expert id: must give a wrong result
            if (pooled) {
                bad = ggml_mul_mat_id_ext(cg, eng.pool_of(b), gq, slots, ggml_view_1d(cg, sb, N_SLOT, 0), nullptr);
                ggml_set_output(bad);
                ggml_build_forward_expand(gf, bad);
            }
            ggml_set_output(got);
            ggml_build_forward_expand(gf, got);
        }

        ggml_gallocr_t ga_ = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(ga_, gf);

        std::vector<float> xv(D * n_rows), wv(K * n_rows, 1.0f);
        for (float & v : xv) {
            v = nd(rng);
        }
        std::vector<int32_t> iv(K * n_rows);
        for (int r = 0; r < n_rows; ++r) {
            for (int k = 0; k < K; ++k) {
                bool dup;
                if (scripted) {
                    iv[r*K + k] = script[step - n_random][r*K + k];
                    continue;
                }
                do {
                    iv[r*K + k] = pick(rng) % (step < 150 ? E : 12); // second half: a smaller working set, so hits happen too
                    dup = false;
                    for (int j = 0; j < k; ++j) {
                        dup |= iv[r*K + j] == iv[r*K + k];
                    }
                } while (dup);
            }
        }
        ggml_backend_tensor_set(x,   xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        if (w->buffer) { // only in the graph when the route op is
            ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
        }
        ggml_backend_graph_compute(be, gf);

        std::vector<float> r0(ggml_nelements(ref));
        ggml_backend_tensor_get(ref, r0.data(), 0, ggml_nbytes(ref));
        std::vector<float> r1(r0.size());
        ggml_backend_tensor_get(got, r1.data(), 0, ggml_nbytes(got));
        if (std::memcmp(r0.data(), r1.data(), ggml_nbytes(ref)) != 0) {
            fprintf(stderr, "step %d: %s result differs from the full-tensor result\n", step, pooled ? "pool" : "staged");
            fails++;
        }
        if (pooled) {
            pooled_steps++;
            std::vector<float> r2(r0.size());
            ggml_backend_tensor_get(bad, r2.data(), 0, ggml_nbytes(bad));
            wrong_scale_differs += std::memcmp(r0.data(), r2.data(), ggml_nbytes(ref)) != 0;
        } else {
            staged_steps++;
        }

        ggml_gallocr_free(ga_);
        ggml_free(cg);
    }

    const auto & st = eng.get_stats();
    const uint64_t script_misses = st.misses - script_misses0;
    printf("policy %-3s direct %d io %d: %d pooled + %d staged steps, %d differ; hits %llu, misses %llu (evictions %llu), "
           "staged experts %llu, scripted misses %llu; model scale indexed by slot differs in %d steps\n",
           policy.c_str(), direct, io_threads, pooled_steps, staged_steps, fails,
           (unsigned long long) st.hits, (unsigned long long) st.misses, (unsigned long long) (st.misses - N_SLOT),
           (unsigned long long) st.staged_experts, (unsigned long long) script_misses, wrong_scale_differs);

    const bool ok = fails == 0 && pooled_steps > 0 && staged_steps > 0 && st.misses > 10*N_SLOT && st.hits > 0 && wrong_scale_differs > 0 &&
                    st.staged_experts > 0 && st.read_ms.size() == st.misses && (policy != "lru" || script_misses == script_expected);

    ggml_backend_buffer_free(bw);
    ggml_free(cw);
    ggml_backend_free(be);
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    const std::string path = argc > 1 ? argv[1] : "test-moe-flash-remap.bin";

    std::mt19937 rng(7);
    const auto qa = random_q4_0(rng, D, 2*F, E);
    const auto qb = random_q4_0(rng, F, D, E);
    std::vector<float> scale_b(E);
    for (int e = 0; e < E; ++e) {
        scale_b[e] = 0.5f + 0.05f * e;
    }

    // a file with both tensors at offsets that are neither 32- nor 4096-aligned
    const size_t off_a = 4096 + 13;
    const size_t off_b = off_a + qa.size() + 7;
    {
        std::vector<uint8_t> file(off_b + qb.size() + 5, 0xAB);
        std::memcpy(file.data() + off_a, qa.data(), qa.size());
        std::memcpy(file.data() + off_b, qb.data(), qb.size());
        FILE * f = fopen(path.c_str(), "wb");
        if (!f || fwrite(file.data(), 1, file.size(), f) != file.size()) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            return 1;
        }
        fclose(f);
    }

    int rc = 0;
    for (const char * policy : { "lru", "lfu" }) {
        for (bool direct : { false, true }) {
            for (int io_threads : { 1, 4 }) {
                rc |= run(path, off_a, off_b, qa, qb, scale_b, policy, direct, io_threads);
            }
        }
    }
    std::remove(path.c_str());
    printf("%s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
