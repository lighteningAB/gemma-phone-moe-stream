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
//
// With MOE_FLASH_HITS_FIRST=1 in the environment the one-row steps run hits first (no wait in the join, per-slot
// waits in the matmuls). test_gate() checks the matmul's readiness gate by itself, on the plain and the
// repacked kernel path: matrices that become ready late, in any order, give the same bytes as no gate.

#include "moe-flash.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <string>
#include <vector>

static constexpr int64_t E   = 32;   // experts
static constexpr int64_t K   = 4;    // experts per row
static constexpr int64_t D   = 256;  // n_embd
static constexpr int64_t F   = 64;   // n_ff
static constexpr int     N_SLOT = 8; // the engine's minimum, so evictions are frequent

// the CPU backend's buffer type for repacked weights (ggml/src/ggml-cpu/repack.h)
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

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
    const char * th = getenv("TEST_THREADS");
    ggml_backend_cpu_set_n_threads(be, th ? std::max(1, atoi(th)) : 4);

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
            // hits first: every matmul on the pool carries its tensor's gate (nullptr when the join waits)
            const auto gated = [&](ggml_tensor * t, const ggml_tensor * of) {
                if (const ggml_mul_mat_id_gate * g = eng.gate_of(of)) {
                    ggml_mul_mat_id_set_gate(t, g);
                }
                return t;
            };
            gated(hp, a);
            ggml_tensor * gq = ggml_swiglu_split(cg, ggml_view_3d(cg, hp, F, K, n_rows, hp->nb[1], hp->nb[2], 0),
                                                     ggml_view_3d(cg, hp, F, K, n_rows, hp->nb[1], hp->nb[2], F*hp->nb[0]));
            got = gated(ggml_mul_mat_id_ext(cg, eng.pool_of(b), gq, slots, eng.pool_scale_of(b), nullptr), b);
            // the model's scales indexed by slot id instead of expert id: must give a wrong result
            if (pooled) {
                bad = gated(ggml_mul_mat_id_ext(cg, eng.pool_of(b), gq, slots, ggml_view_1d(cg, sb, N_SLOT, 0), nullptr), b);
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
    const char * hf_env = getenv("MOE_FLASH_HITS_FIRST");
    const bool   hf     = hf_env && atoi(hf_env) != 0;
    if (hf) {
        printf("    hits first: %llu joins without a wait, %llu per-slot waits (%llu slept), %.2f ms\n",
               (unsigned long long) st.hf_joins, (unsigned long long) st.hf_waits, (unsigned long long) st.hf_sleeps, st.hf_wait_ms);
    }

    // staging ring (MOE_FLASH_STAGE_RING): the staged steps must have streamed experts through it
    const char * ring_env = getenv("MOE_FLASH_STAGE_RING");
    const int    ring_n   = ring_env ? atoi(ring_env) : 16; // the engine's default
    const bool   ring     = ring_n > 0 && ring_n < E;
    if (ring) {
        printf("    staging ring %d: %llu ring reads, %llu from the pool in place, %llu waits\n", ring_n,
               (unsigned long long) st.ring_reads, (unsigned long long) st.ring_pool, (unsigned long long) st.ring_waits);
    }
    const bool ok = (st.ring_reads > 0) == ring && (!ring || st.ring_pool > 0) && (st.hf_joins > 0) == hf && fails == 0 && pooled_steps > 0 && staged_steps > 0 && st.misses > 10*N_SLOT && st.hits > 0 && wrong_scale_differs > 0 &&
                    st.staged_experts > 0 && st.read_ms.size() == st.misses && (policy != "lru" || script_misses == script_expected);

    ggml_backend_buffer_free(bw);
    ggml_free(cw);
    ggml_backend_free(be);
    return ok ? 0 : 1;
}

// The readiness gate of mul_mat_id by itself: K matrices selected, some of them not ready when the op starts
// and released one by one by another thread, in a random order. The result must be the bytes of the same
// op without a gate, and no matrix may be computed before it is released (the test hands out poisoned
// copies: a matrix is filled with its real bytes only just before it is released).
struct gate_state {
    std::atomic<int>  busy[E];
    std::atomic<long> waits{0};
};

static bool tg_ready(void * ud, int id) {
    return static_cast<gate_state *>(ud)->busy[id].load() == 0;
}

static void tg_wait(void * ud, int id, int ith) {
    (void) ith;
    gate_state * g = static_cast<gate_state *>(ud);
    if (g->busy[id].load() != 0) {
        g->waits++;
        while (g->busy[id].load() != 0) {
            std::this_thread::yield();
        }
    }
}

static int test_gate(const std::vector<uint8_t> & qa, bool repacked) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 4);
    ggml_backend_buffer_type_t buft = repacked ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();

    ggml_init_params wp = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * cw = ggml_init(wp);
    ggml_tensor * full = ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, D, 2*F, E); // every matrix in place
    ggml_tensor * late = ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, D, 2*F, E); // matrices arrive while the op runs
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    ggml_backend_tensor_set(full, qa.data(), 0, qa.size()); // a repack buffer converts the layout here
    const size_t nb = full->nb[2];
    if (repacked && full->extra == nullptr) {
        printf("gate %-8s: no repacked layout for Q4_0 on this CPU, skipped\n", "repacked");
        ggml_backend_buffer_free(bw);
        ggml_free(cw);
        ggml_backend_free(be);
        return 0;
    }

    gate_state gs;
    for (auto & b : gs.busy) {
        b = 0;
    }
    const ggml_mul_mat_id_gate gate = { tg_ready, tg_wait, &gs };

    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int fails = 0, late_total = 0;
    const int n_steps = 200;
    for (int step = 0; step < n_steps; ++step) {
        const int n_rows = 1 + step % 3;
        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * cg = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(cg, GGML_TYPE_F32, D, 1, n_rows);
        ggml_tensor * ids = ggml_new_tensor_2d(cg, GGML_TYPE_I32, K, n_rows);
        ggml_set_input(x);
        ggml_set_input(ids);
        ggml_tensor * ref = ggml_mul_mat_id(cg, full, x, ids);
        ggml_tensor * got = ggml_mul_mat_id(cg, late, x, ids);
        ggml_mul_mat_id_set_gate(got, &gate);
        if (ggml_mul_mat_id_get_gate(got) != &gate || ggml_mul_mat_id_get_gate(ref) != nullptr) {
            fprintf(stderr, "gate pointer not kept in the node\n");
            return 1;
        }
        ggml_set_output(ref);
        ggml_set_output(got);
        ggml_cgraph * gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, ref);
        ggml_build_forward_expand(gf, got);
        ggml_gallocr_t ga_ = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(ga_, gf);

        std::vector<float> xv(D * n_rows);
        for (float & v : xv) {
            v = nd(rng);
        }
        std::vector<int32_t> iv(K * n_rows), distinct;
        for (int r = 0; r < n_rows; ++r) {
            for (int k = 0; k < K; ++k) {
                bool dup;
                do {
                    iv[r*K + k] = (int32_t) (rng() % 12);
                    dup = false;
                    for (int j = 0; j < k; ++j) {
                        dup |= iv[r*K + j] == iv[r*K + k];
                    }
                } while (dup);
                if (std::find(distinct.begin(), distinct.end(), iv[r*K + k]) == distinct.end()) {
                    distinct.push_back(iv[r*K + k]);
                }
            }
        }
        ggml_backend_tensor_set(x,   xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));

        // poison every selected matrix of `late`; a random subset is in place before the op, the rest arrive late
        std::shuffle(distinct.begin(), distinct.end(), rng);
        const size_t n_late = step % 5 == 0 ? distinct.size() : rng() % (distinct.size() + 1); // sometimes none ready
        for (int32_t e : distinct) {
            std::memset((uint8_t *) late->data + e*nb, 0x5A, nb);
        }
        for (size_t i = n_late; i < distinct.size(); ++i) {
            std::memcpy((uint8_t *) late->data + distinct[i]*nb, (const uint8_t *) full->data + distinct[i]*nb, nb);
        }
        for (size_t i = 0; i < n_late; ++i) {
            gs.busy[distinct[i]] = 1;
        }
        late_total += (int) n_late;
        std::thread writer([&] {
            for (size_t i = 0; i < n_late; ++i) {
                std::this_thread::sleep_for(std::chrono::microseconds(50 + rng() % 300));
                const int32_t e = distinct[i];
                std::memcpy((uint8_t *) late->data + e*nb, (const uint8_t *) full->data + e*nb, nb);
                gs.busy[e] = 0; // publishes the bytes
            }
        });
        ggml_backend_graph_compute(be, gf);
        writer.join();

        if (std::memcmp(ref->data, got->data, ggml_nbytes(ref)) != 0) {
            fprintf(stderr, "gate step %d: result differs (%zu of %zu matrices late)\n", step, n_late, distinct.size());
            fails++;
        }
        ggml_gallocr_free(ga_);
        ggml_free(cg);
    }
    printf("gate %-8s: %d steps, %d differ; %d matrices late, %ld waits\n", repacked ? "repacked" : "plain", n_steps, fails, late_total, gs.waits.load());
    const bool ok = fails == 0 && late_total > 0 && gs.waits.load() > 0;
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
    rc |= test_gate(qa, false);
    rc |= test_gate(qa, true);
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
