#include "moe-flash.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "../../tools/moe-gpu-bench/moe-gpu-layout.h"
#include "moe-gpu-stage-file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

static inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

// the CPU backend's buffer type for repacked weights (ggml/src/ggml-cpu/repack.h)
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

moe_flash_repack_probe moe_flash_repack_probe_init(const ggml_tensor * w) {
    moe_flash_repack_probe p = { nullptr, nullptr, nullptr };
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    p.ctx = ggml_init(ip);
    p.t   = ggml_new_tensor_2d(p.ctx, w->type, w->ne[0], MOE_FLASH_REPACK_ROWS);
    p.buf = ggml_backend_alloc_ctx_tensors_from_buft(p.ctx, ggml_backend_cpu_repack_buffer_type());
    return p;
}

void moe_flash_repack_probe_free(moe_flash_repack_probe & p) {
    if (p.buf) {
        ggml_backend_buffer_free(p.buf);
    }
    ggml_free(p.ctx);
    p = { nullptr, nullptr, nullptr };
}

bool moe_flash_repackable(const ggml_tensor * w) {
    if (w->ne[1] % MOE_FLASH_REPACK_ROWS != 0) {
        return false;
    }
    moe_flash_repack_probe p = moe_flash_repack_probe_init(w);
    const bool ok = p.buf && p.t->extra != nullptr;
    moe_flash_repack_probe_free(p);
    return ok;
}

void moe_flash_repack_rows(const ggml_tensor * t, uint8_t * data, int64_t row0, int64_t row1) {
    const size_t nb = t->nb[1] * MOE_FLASH_REPACK_ROWS;
    ggml_tensor group = *t; // same type, row length, buffer and repack traits; MOE_FLASH_REPACK_ROWS rows
    group.ne[1] = MOE_FLASH_REPACK_ROWS;
    group.ne[2] = 1;
    group.nb[2] = nb;
    group.nb[3] = nb;
    std::vector<uint8_t> tmp(nb);
    for (int64_t r = row0; r < row1; r += MOE_FLASH_REPACK_ROWS) {
        group.data = data + r * t->nb[1];
        std::memcpy(tmp.data(), group.data, nb);
        ggml_backend_tensor_set(&group, tmp.data(), 0, nb); // the repack buffer's set_tensor converts the layout
    }
}

std::string moe_flash_layout_id(int type) {
    const ggml_type ty = (ggml_type) type;
    if (!ggml_is_quantized(ty)) {
        return "";
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor *  w   = ggml_new_tensor_2d(ctx, ty, 512, MOE_FLASH_REPACK_ROWS); // 512: whole blocks for every block size
    std::string id;
    moe_flash_repack_probe p = moe_flash_repack_probe_init(w);
    if (p.buf && p.t->extra != nullptr) {
        std::vector<uint8_t> data(ggml_nbytes(w));
        uint32_t x = 0x2545f491u;
        for (uint8_t & b : data) {
            x = x * 1664525u + 1013904223u;
            b = (uint8_t) (x >> 24);
        }
        moe_flash_repack_rows(p.t, data.data(), 0, MOE_FLASH_REPACK_ROWS);
        uint64_t h = 0xcbf29ce484222325ull; // FNV-1a
        for (uint8_t b : data) {
            h = (h ^ b) * 0x100000001b3ull;
        }
        char buf[64];
        snprintf(buf, sizeof(buf), "%s:%016llx", ggml_type_name(ty), (unsigned long long) h);
        id = buf;
    }
    moe_flash_repack_probe_free(p);
    ggml_free(ctx);
    return id;
}

std::string moe_flash_layout_find(const std::string & value, int type) {
    const std::string prefix = std::string(ggml_type_name((ggml_type) type)) + ":";
    for (size_t a = 0; a < value.size();) {
        size_t b = value.find(',', a);
        if (b == std::string::npos) {
            b = value.size();
        }
        if (value.compare(a, prefix.size(), prefix) == 0) {
            return value.substr(a, b - a);
        }
        a = b + 1;
    }
    return "";
}

moe_flash_engine::moe_flash_engine(const moe_flash_params & params, uint32_t n_expert, uint32_t n_expert_used,
                                   std::vector<std::vector<moe_flash_tensor>> in)
    : n_expert(n_expert), n_used(n_expert_used), overlap_on(params.overlap), concurrent(params.concurrent && params.overlap) {
    layers.resize(in.size());
    size_t slot_bytes  = 0; // one expert of every layer
    size_t n_tensors   = 0;
    size_t n_tensors_w = 0; // expert tensors, without their scales
    for (uint32_t il = 0; il < in.size(); ++il) {
        layer & L  = layers[il];
        L.engine   = this;
        L.il       = il;
        L.tensors  = std::move(in[il]);
        for (const auto & t : L.tensors) {
            GGML_ASSERT(t.w->ne[2] == n_expert && t.w->ne[3] == 1 && ggml_is_contiguous(t.w));
            GGML_ASSERT(t.scale.empty() || t.scale.size() == n_expert);
            slot_bytes += t.w->nb[2];
            n_tensors  += t.scale.empty() ? 1 : 2;
            n_tensors_w++;
        }
    }

    if (!params.trace_path.empty()) {
        trace = std::make_unique<moe_trace_writer>(params.trace_path, (uint32_t) layers.size(), n_expert, n_expert_used);
    }

    flash = !params.model_path.empty();
    if (flash && params.stage_only && slot_bytes > 0) {
        // Stage only (MOE_FLASH_STAGE_ONLY=1, the prefill context of the hybrid): every graph with experts runs them
        // on the GPU staging sets. No slot pool, no CPU staging copy, none of the decode features (head screen,
        // hits first, lookahead). A graph with 1 .. gpu_min_rows - 1 rows is refused in build_route().
        if (params.gpu_stage_path.empty()) {
            throw std::runtime_error("moe-flash: MOE_FLASH_STAGE_ONLY needs MOE_FLASH_GPU_STAGE");
        }
        if (trace) {
            throw std::runtime_error("moe-flash: MOE_FLASH_STAGE_ONLY cannot be combined with --moe-trace");
        }
        stage_only = true;
        for (auto & L : layers) {
            for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
                const ggml_tensor * w = L.tensors[ti].w;
                L.pre.push_back(!moe_flash_layout_find(params.expert_layout, w->type).empty() && moe_flash_repackable(w));
                L.rp.push_back(L.pre.back());
                n_prepacked += L.pre.back();
                pooled[w] = { L.il, ti };
            }
        }
        if (params.gpu_stage_dev.plain) {
            io = std::make_unique<moe_flash_io>(params.model_path, params.direct, params.io_threads); // the host test device reads the model file
        }
        init_gpu_stage(params);
        fprintf(stderr, "metric: stage_only=1\n");
        return;
    }
    if (!flash || params.pool_bytes == 0 || slot_bytes == 0) {
        if (!params.expert_layout.empty()) {
            throw std::runtime_error("moe-flash: this file stores its experts repacked (tools/moe-repack); it needs a slot pool (--moe-flash-mib)");
        }
        return; // no pool: experts are read through the mmap
    }

    n_slot = (uint32_t) std::clamp<size_t>(params.pool_bytes / slot_bytes, 8, n_expert);
    const bool staging = n_slot < n_expert; // prompt ubatches that do not fit the pool run on a staging copy

    io = std::make_unique<moe_flash_io>(params.model_path, params.direct, params.io_threads);

    // experiment (docs/notebook/05-expert-kernel.md): keep the experts in the CPU backend's repacked layout, so
    // the expert matmuls take the same kernels as the core. Experts are repacked after each read, which costs
    // time in the join; a file that stores them repacked would not need that.
    const char * rp_env = getenv("MOE_FLASH_REPACK");
    // A file converted by tools/moe-repack says so in MOE_FLASH_LAYOUT_KEY: a read of those tensors lands ready
    // to use. The layout must be the one this CPU repacks to, since the kernels are picked from the CPU.
    const bool want_repack = rp_env && atoi(rp_env) != 0;
    const char * jh_env = getenv("MOE_FLASH_JOIN_HELP");
    join_help = jh_env && atoi(jh_env) != 0;
    const char * la_env = getenv("MOE_FLASH_LOOKAHEAD");
    lookahead = la_env ? std::max(0, atoi(la_env)) : 0;
    if (const char * mp = getenv("MOE_FLASH_LOOKAHEAD_MIN_P")) {
        la_min_p = (float) atof(mp);
    }
    // MOE_FLASH_LOOKAHEAD_LATE=m2: second chance, the next layer's router on this layer's output (built in the
    // graph after the layer; patch 0013) reads its top m2 that are still not resident (notebook 06, l16)
    if (const char * gf = getenv("MOE_FLASH_GATE_FIRST")) {
        gate_first = atoi(gf) != 0;
    }
    if (const char * gc = getenv("MOE_FLASH_GATE_CHUNK_KIB")) {
        gate_chunk = (size_t) std::max(4, atoi(gc)) << 10;
    }
    if (const char * lt = getenv("MOE_FLASH_LOOKAHEAD_LATE")) {
        late = std::max(0, atoi(lt));
    }
    // A small pool gets a smaller lookahead instead of none: each token's n_used experts must still find slots
    // after this token's early reads took theirs (protected until the next token), so m + late <= n_slot - n_used.
    // Early reads of an earlier token that are still running also hold slots; prefetch() checks that at run time.
    la_asked   = lookahead;
    late_asked = late;
    if (params.concurrent || !params.trace_path.empty()) {
        lookahead = 0;
        late      = 0;
    } else {
        const int room = std::max(0, (int) n_slot - (int) n_used);
        lookahead = std::min(lookahead, room);
        late      = std::min(late, room - lookahead);
    }
    // MOE_FLASH_LOADGEN=MODE:MB (measurement only, moe_flash_io::load): MB of background work per decoded
    // token, spread over the kicks; MOE_FLASH_LOADGEN_SPIN_US = spin time per CHUNK (2 MiB) for mode D
    if (const char * lg = getenv("MOE_FLASH_LOADGEN")) {
        if (lg[0] >= 'A' && lg[0] <= 'D' && lg[1] == ':') {
            load_mode = lg[0];
            load_mb   = atof(lg + 2);
        }
        const char * sp = getenv("MOE_FLASH_LOADGEN_SPIN_US");
        load_spin_us = sp ? atoi(sp) : 2500;
    }
    const char * hf_env = getenv("MOE_FLASH_HITS_FIRST");
    hits_first = hf_env && atoi(hf_env) != 0;
    if (const char * env = getenv("MOE_FLASH_HITS_FIRST_SPIN_US")) {
        hf_spin_us = atoi(env);
    }
    if (const char * env = getenv("MOE_FLASH_GATE_SPIN_US")) {
        gate_spin_us = strcmp(env, "inf") == 0 ? -1 : atoi(env);
    }
    // not with: compute threads doing the reads in the join; expert matmuls on a second thread pool
    if (join_help || params.concurrent) {
        hits_first = false;
    }
    for (auto & L : layers) {
        for (const auto & t : L.tensors) {
            const std::string in_file = moe_flash_layout_find(params.expert_layout, t.w->type);
            if (!in_file.empty()) {
                const std::string here = moe_flash_layout_id(t.w->type);
                if (in_file != here) {
                    throw std::runtime_error("moe-flash: the file stores its experts repacked as " + in_file + ", this CPU needs " +
                            (here.empty() ? std::string("the plain layout") : here) + "; convert it back with moe-repack --undo where it was made");
                }
            }
            const bool can = moe_flash_repackable(t.w); // as the model loader does: per tensor
            L.pre.push_back(!in_file.empty() && can);   // the tool skips the same tensors (shape)
            L.rp.push_back(L.pre.back() || (want_repack && can));
            n_repacked  += L.rp.back();
            n_prepacked += L.pre.back();
            if (L.rp.back() && !L.pre.back()) {
                hits_first = false; // repack after read (MOE_FLASH_REPACK=1) is queued by the join once the reads are done
            }
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc =*/ true };
    pool_ctx  = ggml_init(ip);
    rpool_ctx = ggml_init(ip);
    scale_ctx = ggml_init(ip);
    bool any_scale = false;
    for (auto & L : layers) {
        for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
            const ggml_tensor * w = L.tensors[ti].w;
            ggml_tensor * p = ggml_new_tensor_3d(L.rp[ti] ? rpool_ctx : pool_ctx, w->type, w->ne[0], w->ne[1], n_slot);
            ggml_format_name(p, "moe_flash.pool.%s", ggml_get_name(w));
            ggml_tensor * s  = nullptr;
            ggml_tensor * ss = nullptr;
            if (!L.tensors[ti].scale.empty()) {
                any_scale = true;
                s = ggml_new_tensor_1d(scale_ctx, GGML_TYPE_F32, n_slot);
                ggml_format_name(s, "moe_flash.pool_scale.%s", ggml_get_name(w));
                if (staging) {
                    ss = ggml_new_tensor_1d(scale_ctx, GGML_TYPE_F32, n_expert);
                    ggml_format_name(ss, "moe_flash.stage_scale.%s", ggml_get_name(w));
                }
            }
            L.pool.push_back(p);
            L.pool_scale.push_back(s);
            L.stage_scale.push_back(ss);
            pooled[w] = { L.il, ti };
        }
        if (!L.tensors.empty()) {
            L.slot_of.assign(n_expert, -1);
            L.expert_of.assign(n_slot, -1);
            L.used_at.assign(n_slot, UINT32_MAX);
            L.spec_at.assign(n_slot, UINT32_MAX);
            L.late_at.assign(n_slot, UINT32_MAX);
            L.pred_at.assign(n_expert, UINT32_MAX);
            L.issued_at.assign(n_expert, UINT32_MAX);
            L.spec_busy.reset(new std::atomic<int>[n_slot]);
            for (uint32_t s = 0; s < n_slot; ++s) {
                L.spec_busy[s] = 0;
            }
            if (hits_first) {
                L.gates.reset(new ggml_mul_mat_id_gate[L.tensors.size()]);
                L.gate_ud.resize(L.tensors.size());
                for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
                    L.busy.emplace_back(new std::atomic<int>[n_slot]);
                    for (uint32_t s = 0; s < n_slot; ++s) {
                        L.busy[ti][s] = 0;
                    }
                    L.gate_ud[ti] = { &L, ti };
                    L.gates[ti]   = { gate_ready, gate_wait, &L.gate_ud[ti] };
                }
            }
            L.policy = moe_flash_make_policy(params.policy, (int) n_slot, (int) n_expert);
            if (!L.policy) {
                throw std::runtime_error("moe-flash: unknown policy " + params.policy);
            }
        }
    }
    // plain CPU buffer by default, not CPU_REPACK: slots are filled straight from the file (see docs/design.md)
    if (n_repacked < n_tensors_w) {
        pool_buf = ggml_backend_alloc_ctx_tensors_from_buft(pool_ctx, ggml_backend_cpu_buffer_type());
        if (!pool_buf) {
            throw std::runtime_error("moe-flash: cannot allocate the slot pool");
        }
    }
    if (n_repacked > 0) {
        rpool_buf = ggml_backend_alloc_ctx_tensors_from_buft(rpool_ctx, ggml_backend_cpu_repack_buffer_type());
        if (!rpool_buf) {
            throw std::runtime_error("moe-flash: cannot allocate the repacked slot pool");
        }
    }
    if (any_scale) {
        scale_buf = ggml_backend_alloc_ctx_tensors_from_buft(scale_ctx, ggml_backend_cpu_buffer_type());
        if (!scale_buf) {
            throw std::runtime_error("moe-flash: cannot allocate the slot scales");
        }
        ggml_backend_buffer_set_usage(scale_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    // like the model's expert tensors, the pool is a weight: the scheduler then runs the expert matmuls
    // on the CPU backend that owns it, instead of copying the whole pool to a GPU backend for every graph
    for (ggml_backend_buffer * b : { pool_buf, rpool_buf }) {
        if (b) {
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
    }
    // Touch every pool page now, so the first read into a slot does not take page faults (the copy out of the
    // bounce buffer did: phone decode +4%, notebook 06). The pool's whole size is resident from the start
    // instead of growing during decode. MOE_FLASH_PREFAULT=0 turns it off.
    if (const char * pf = getenv("MOE_FLASH_PREFAULT"); !pf || atoi(pf) != 0) {
        const int64_t t0 = ggml_time_us();
        size_t n = 0;
        for (ggml_backend_buffer * b : { pool_buf, rpool_buf }) {
            if (b) {
                ggml_backend_buffer_clear(b, 0);
                n += ggml_backend_buffer_get_size(b);
            }
        }
        fprintf(stderr, "metric: prefault_mib=%.0f\nmetric: prefault_ms=%.0f\n", n / 1048576.0, (ggml_time_us() - t0) / 1000.0);
    }
    for (auto & L : layers) {
        for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
            if (L.stage_scale[ti]) {
                ggml_backend_tensor_set(L.stage_scale[ti], L.tensors[ti].scale.data(), 0, n_expert * sizeof(float));
            }
        }
    }

    if (staging) {
        // MOE_FLASH_STAGE_RING=n (default 16): stream staged experts through n slots per expert tensor instead
        // of a copy of the whole layer (0 = the copy). Needs plain-layout experts of types the plain mul_mat_id
        // kernel takes (no repack, no tiled K-quant kernel), no concurrent splits and no op offload.
        const char * ring_env = getenv("MOE_FLASH_STAGE_RING");
        ring_n = (uint32_t) std::max(0, ring_env ? atoi(ring_env) : 16);
        bool ring_ok = ring_n > 0 && ring_n < n_expert && n_repacked == 0 && !params.concurrent && !params.offload;
        for (const auto & L : layers) {
            for (const auto & t : L.tensors) {
                switch (t.w->type) {
                    case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0: case GGML_TYPE_MXFP4: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_F32:
                        break;
                    default:
                        ring_ok = false;
                }
            }
        }
        if (ring_n > 0 && !ring_ok) {
            fprintf(stderr, "moe-flash: staging ring (%u slots) not used (repacked or K-quant experts, concurrent splits, op offload to a device, or n >= experts): whole-layer staging copy\n", ring_n);
        }
        if (!ring_ok) {
            ring_n = 0;
        }
        // one layer's experts; layers run one after another, so they all share it
        ggml_init_params sp = { ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc =*/ true };
        stage_ctx = ggml_init(sp);
        // two buffers: plain and repacked tensors
        for (int rpk = 0; rpk < 2; ++rpk) {
            ggml_backend_buffer_type_t buft = rpk ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
            const size_t align = ggml_backend_buft_get_alignment(buft);
            size_t stage_bytes = 0;
            for (const auto & L : layers) {
                size_t n = 0;
                for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
                    if (L.rp[ti] == rpk) {
                        n = GGML_PAD(n + ggml_nbytes(L.tensors[ti].w), align);
                    }
                }
                stage_bytes = std::max(stage_bytes, n);
            }
            if (stage_bytes == 0) {
                continue;
            }
            ggml_backend_buffer * buf = nullptr;
            if (ring_n > 0) {
                // address space only: the matmuls read through the gate's src0 hook, so nothing touches these
                // pages, and PROT_NONE turns any access that would bypass the ring into a crash
                stage_vm_size = stage_bytes;
                stage_vm = mmap(nullptr, stage_vm_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (stage_vm == MAP_FAILED) {
                    stage_vm = nullptr;
                    throw std::runtime_error("moe-flash: cannot reserve address space for the staging tensors");
                }
                buf = ggml_backend_cpu_buffer_from_ptr(stage_vm, stage_vm_size);
            } else {
                buf = ggml_backend_buft_alloc_buffer(buft, stage_bytes);
            }
            if (!buf) {
                throw std::runtime_error("moe-flash: cannot allocate the staging buffer");
            }
            (rpk ? rstage_buf : stage_buf) = buf;
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS); // see the pool above
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
            for (auto & L : layers) {
                size_t offs = 0;
                L.stage.resize(L.tensors.size());
                for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
                    const moe_flash_tensor & t = L.tensors[ti];
                    if (L.rp[ti] != rpk) {
                        continue;
                    }
                    ggml_tensor * st_ = ggml_new_tensor_3d(stage_ctx, t.w->type, t.w->ne[0], t.w->ne[1], n_expert);
                    ggml_format_name(st_, "moe_flash.stage.%s", ggml_get_name(t.w));
                    ggml_backend_tensor_alloc(buf, st_, base + offs);
                    L.stage[ti] = st_;
                    offs = GGML_PAD(offs + ggml_nbytes(t.w), align);
                }
            }
        }
        if (ring_n > 0) {
            size_t n_ti = 0;
            for (const auto & L : layers) {
                n_ti = std::max(n_ti, L.tensors.size());
            }
            ring_nb.assign(n_ti, 0);
            for (const auto & L : layers) {
                for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
                    ring_nb[ti] = std::max(ring_nb[ti], GGML_PAD(L.tensors[ti].w->nb[2], (size_t) 64));
                }
            }
            size_t ring_bytes = 0;
            for (size_t nb : ring_nb) {
                ring_bytes += ring_n * nb;
            }
            ring_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ring_bytes);
            if (!ring_buf) {
                throw std::runtime_error("moe-flash: cannot allocate the staging ring");
            }
            uint8_t * p = (uint8_t *) ggml_backend_buffer_get_base(ring_buf);
            ring_t.resize(n_ti);
            for (size_t ti = 0; ti < n_ti; ++ti) {
                ring_base.push_back(p);
                p += ring_n * ring_nb[ti];
                ring_t[ti].ptr.assign(n_expert, nullptr);
                ring_t[ti].arrived.reset(new std::atomic<int>[n_expert + 1]);
                ring_t[ti].busy.reset(new std::atomic<int>[n_expert]);
                for (uint32_t e = 0; e < n_expert; ++e) {
                    ring_t[ti].arrived[e] = 0;
                    ring_t[ti].busy[e]    = 0;
                }
                ring_t[ti].arrived[n_expert] = 0;
            }
            ring_seq_of.assign(n_expert, -1);
            ring_miss.assign(n_expert, -1);
            ring_miss_e.assign(n_expert, -1);
            for (auto & L : layers) {
                L.ring_ud.resize(L.tensors.size());
                L.ring_gates.reset(new ggml_mul_mat_id_gate[L.tensors.size()]);
                for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
                    L.ring_ud[ti]    = { &L, ti };
                    L.ring_gates[ti] = { ring_ready, ring_wait, &L.ring_ud[ti], ring_src0, ring_enter };
                }
            }
            fprintf(stderr, "metric: stage_ring=%u\nmetric: stage_ring_mib=%.1f\n", ring_n, ring_bytes / 1048576.0);
        }
    }

    if (!params.gpu_stage_path.empty()) {
        init_gpu_stage(params);
    }
}

// GPU staging (MOE_FLASH_GPU_STAGE). Batch graphs (rows >= gpu_min_rows) run their expert matmuls on staging
// tensors in the device's buffers, with the router's own top-k ids (real expert numbers). One set: kick maps the
// set and queues the reads of the experts the ubatch selects, join waits and unmaps. Two sets: one op per layer
// waits for this layer's whole-layer fill, unmaps its set, then maps the other set and queues the next layer's
// fill, which so overlaps this layer's expert matmuls and the next layer's attention.
void moe_flash_engine::init_gpu_stage(const moe_flash_params & params) {
    namespace mgl = moe_gpu_layout;
    gdev = params.gpu_stage_dev;
    if (!gdev.map || !gdev.unmap || !gdev.buft) {
        throw std::runtime_error("moe-flash: MOE_FLASH_GPU_STAGE is set, but this build / context has no device for it (OpenCL backend with the MoE kernels)");
    }
    if (concurrent) {
        throw std::runtime_error("moe-flash: MOE_FLASH_GPU_STAGE cannot be combined with --moe-flash-concurrent");
    }
    const int n_sets = params.gpu_stage_sets == 2 ? 2 : 1;
    if (n_sets == 2 && trace) {
        throw std::runtime_error("moe-flash: MOE_FLASH_GPU_STAGE_SETS=2 has no kick op, so it cannot be combined with --moe-trace");
    }
    if (const char * env = getenv("MOE_FLASH_GPU_STAGE_MIN_ROWS")) {
        gpu_min_rows = std::max(2, atoi(env)); // single rows (decode) always stay on the CPU pool
    }
    // Layers with the same expert types and shapes share staging tensors (a class). The device layout (and its
    // file) is for one class: a merged gate_up [n_embd, 2 * n_ff, n_expert] and a down [n_ff, n_embd, n_expert],
    // both Q4_0. The host test device takes whatever the model has (a small test model mixes types).
    std::vector<const layer *> cls; // first layer of each class
    std::vector<int> cls_of(layers.size(), -1);
    int prev = -1, ord = 0;
    for (auto & L : layers) {
        if (L.tensors.empty()) {
            continue;
        }
        int c = 0;
        for (; c < (int) cls.size(); ++c) {
            bool same = cls[c]->tensors.size() == L.tensors.size();
            for (size_t ti = 0; same && ti < L.tensors.size(); ++ti) {
                const ggml_tensor * a = cls[c]->tensors[ti].w, * b = L.tensors[ti].w;
                same = a->type == b->type && a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1];
            }
            if (same) {
                break;
            }
        }
        if (c == (int) cls.size()) {
            cls.push_back(&L);
        }
        cls_of[L.il] = c;
        if (!gdev.plain && (c != 0 || L.tensors.size() != 2)) {
            throw std::runtime_error("moe-flash: GPU staging needs layers with a merged gate_up and a down expert tensor of one shape");
        }
        for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
            const ggml_tensor * w = L.tensors[ti].w;
            if (!gdev.plain && (w->type != GGML_TYPE_Q4_0 || w->ne[0] % 32 != 0 || w->ne[1] % 32 != 0)) {
                throw std::runtime_error(std::string("moe-flash: GPU staging: unsupported type or shape of ") + ggml_get_name(w));
            }
            if (gdev.plain && L.pre[ti]) {
                throw std::runtime_error("moe-flash: the host test staging device reads the model file's plain layout; this file stores its experts repacked");
            }
        }
        L.gset = n_sets == 2 ? (ord & 1) : 0; // the class is added below
        if (prev >= 0) {
            layers[prev].next = (int) L.il;
        }
        prev = (int) L.il;
        ord++;
    }
    if (cls.empty()) {
        throw std::runtime_error("moe-flash: GPU staging: the model has no expert tensors");
    }
    const int n_cls = (int) cls.size();
    for (auto & L : layers) {
        if (!L.tensors.empty()) {
            L.gset = L.gset * n_cls + cls_of[L.il];
        }
    }
    size_t rs[4] = { 0, 0, 0, 0 }; // device layout: bytes of gate_up scales, quants, down scales, quants
    if (!gdev.plain) {
        const ggml_tensor * gu = cls[0]->tensors[0].w, * dn = cls[0]->tensors[1].w;
        if (gu->ne[0] != dn->ne[1] || gu->ne[1] != 2 * dn->ne[0]) {
            throw std::runtime_error("moe-flash: GPU staging: unexpected expert shapes");
        }
        rs[0] = mgl::d_bytes(gu->ne[0], gu->ne[1], n_expert);
        rs[1] = mgl::q_bytes(gu->ne[0], gu->ne[1], n_expert);
        rs[2] = mgl::d_bytes(dn->ne[0], dn->ne[1], n_expert);
        rs[3] = mgl::q_bytes(dn->ne[0], dn->ne[1], n_expert);
    }

    if (!gdev.plain) {
        // the GPU-layout expert file (format: tools/moe-gpu-bench/moe-gpu-layout.h)
        const std::string & path = params.gpu_stage_path;
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("moe-flash: cannot open the GPU-layout expert file " + path + ": " + strerror(errno));
        }
        mgl::file_header h;
        bool ok = pread(fd, &h, sizeof(h), 0) == (ssize_t) sizeof(h) && memcmp(h.magic, mgl::MAGIC, 8) == 0 && h.version == mgl::VERSION &&
                  h.align == mgl::ALIGN && h.n_expert == n_expert && h.n_embd == (uint32_t) cls[0]->tensors[0].w->ne[0] && h.n_ff == (uint32_t) cls[0]->tensors[1].w->ne[0] &&
                  h.src_type == (uint32_t) GGML_TYPE_Q4_0 && h.n_layers > 0 && h.n_layers < 4096;
        std::vector<mgl::layer_entry> tab(ok ? h.n_layers : 0);
        ok = ok && pread(fd, tab.data(), tab.size() * sizeof(mgl::layer_entry), sizeof(h)) == (ssize_t) (tab.size() * sizeof(mgl::layer_entry));
        const off_t fsize = lseek(fd, 0, SEEK_END);
        close(fd);
        if (!ok) {
            throw std::runtime_error("moe-flash: " + path + " is not a GPU-layout expert file (MOEGPUX1) for this model");
        }
        for (auto & L : layers) {
            if (L.tensors.empty()) {
                continue;
            }
            const mgl::layer_entry * e = nullptr;
            for (const auto & x : tab) {
                if (x.layer == L.il) {
                    e = &x;
                }
            }
            for (int i = 0; e && i < 4; ++i) {
                if (e->size[i] != rs[i] || e->off[i] % mgl::ALIGN != 0 || (off_t) (e->off[i] + e->size[i]) > fsize) {
                    e = nullptr;
                    break;
                }
                L.goff[i] = e->off[i];
            }
            if (!e) {
                throw std::runtime_error("moe-flash: " + path + ": layer " + std::to_string(L.il) + " is missing or has other region sizes");
            }
        }
        // integrity block (moe-gpu-stage-file.h): the file must be whole and packed from this model
        {
            std::string why;
            const double t0 = ggml_time_us() / 1000.0;
            const mgl::stage_check chk = mgl::moe_gpu_stage_check(path, params.model_path, &why);
            if (chk == mgl::STAGE_BAD) {
                throw std::runtime_error("moe-flash: GPU-layout expert file refused: " + why);
            }
            if (chk == mgl::STAGE_NO_SUM) {
                fprintf(stderr, "moe-flash: warning: %s has no integrity block (tools/moe-gpupack stamp); it is not checked against the model\n", path.c_str());
            }
            fprintf(stderr, "metric: gpu_stage_file_checked=%d\nmetric: gpu_stage_file_check_ms=%.1f\n", chk == mgl::STAGE_OK ? 1 : 0, ggml_time_us() / 1000.0 - t0);
        }
        gio = std::make_unique<moe_flash_io>(path, params.direct, params.io_threads);
    }

    gsets.resize(n_sets * n_cls);
    bool aligned = true;
    for (int si = 0; si < n_sets * n_cls; ++si) {
        gset & S = gsets[si];
        const std::vector<moe_flash_tensor> & w0 = cls[si % n_cls]->tensors;
        const size_t n_t = w0.size();
        S.t.resize(n_t);
        S.ctx.resize(n_t);
        S.buf.resize(n_t);
        S.r.resize(n_t);
        for (size_t ti = 0; ti < n_t; ++ti) {
            // each tensor in a buffer of its own: the regions then start on a page (O_DIRECT reads into the mapping)
            ggml_init_params ip = { ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
            S.ctx[ti] = ggml_init(ip);
            S.t[ti]   = ggml_new_tensor_3d(S.ctx[ti], w0[ti].w->type, w0[ti].w->ne[0], w0[ti].w->ne[1], n_expert);
            // the OpenCL backend picks its MoE kernels by name: "ffn" and "exps"; "as" would re-sort the ids per matmul
            const char * kind = strstr(ggml_get_name(w0[ti].w), "ffn_"); // blk.N.ffn_gate_up_exps.weight -> ffn_gate_up_exps
            const std::string k = kind ? std::string(kind).substr(0, std::string(kind).find('.')) : "ffn_exps" + std::to_string(ti);
            ggml_format_name(S.t[ti], "moe_gstage%d.%s", si, k.c_str());
            GGML_ASSERT(strstr(S.t[ti]->name, "ffn") && strstr(S.t[ti]->name, "exps") && !strstr(S.t[ti]->name, "as"));
            S.buf[ti] = ggml_backend_alloc_ctx_tensors_from_buft(S.ctx[ti], gdev.buft);
            if (!S.buf[ti]) {
                throw std::runtime_error("moe-flash: cannot allocate a GPU staging buffer");
            }
            // a weight: the scheduler runs the expert matmuls on the device that owns it, and never copies it
            ggml_backend_buffer_set_usage(S.buf[ti], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        // first map: the device creates the regions; check that it takes the tensors and what it hands out
        for (size_t ti = 0; ti < n_t; ++ti) {
            if (!gdev.map(gdev.ctx, S.t[ti], S.r[ti].r)) {
                throw std::runtime_error("moe-flash: the device refuses the GPU staging tensors (no batched Q4_0 MoE kernels for this GPU class?)");
            }
        }
        S.mapped = true;
        for (size_t ti = 0; ti < n_t; ++ti) {
            const bool sizes = gdev.plain ? S.r[ti].r[0].size == ggml_nbytes(S.t[ti])
                                          : S.r[ti].r[0].size == rs[2 * ti] && S.r[ti].r[1].size == rs[2 * ti + 1];
            if (!sizes) {
                gpu_unmap(S);
                throw std::runtime_error("moe-flash: GPU staging: the device's regions have unexpected sizes");
            }
            for (int k = 0; k < 2; ++k) {
                aligned = aligned && (uintptr_t) S.r[ti].r[k].p % 4096 == 0;
            }
            fprintf(stderr, "moe-flash: gpu stage set %d %s: %p + %zu, %p + %zu\n", si, S.t[ti]->name, S.r[ti].r[0].p, S.r[ti].r[0].size, S.r[ti].r[1].p, S.r[ti].r[1].size);
        }
        gpu_unmap(S);
    }
    two_sets = n_sets == 2;
    if (two_sets) {
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
        gdummy_ctx = ggml_init(ip);
        gdummy     = ggml_new_tensor_1d(gdummy_ctx, GGML_TYPE_I32, 1);
        ggml_set_name(gdummy, "moe_gstage.token");
        gdummy_buf = ggml_backend_alloc_ctx_tensors_from_buft(gdummy_ctx, ggml_backend_cpu_buffer_type());
        if (!gdummy_buf) {
            throw std::runtime_error("moe-flash: cannot allocate the GPU staging token");
        }
        ggml_backend_buffer_set_usage(gdummy_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(gdummy_buf, 0);
    }
    fprintf(stderr, "metric: gpu_stage_sets=%d\nmetric: gpu_stage_classes=%d\nmetric: gpu_stage_ptrs_page_aligned=%d\nmetric: gpu_stage_min_rows=%lld\n", n_sets, n_cls, aligned ? 1 : 0, (long long) gpu_min_rows);
}

void moe_flash_engine::gpu_map(gset & S) {
    if (S.mapped) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    // blocks until the device has finished the work queued before (the set's last user included)
    for (size_t ti = 0; ti < S.t.size(); ++ti) {
        if (!gdev.map(gdev.ctx, S.t[ti], S.r[ti].r)) {
            GGML_ABORT("moe-flash: mapping a GPU staging set failed");
        }
    }
    S.mapped = true;
    st.gpu_map_ms += (ggml_time_us() - t0) / 1000.0;
}

void moe_flash_engine::gpu_unmap(gset & S) {
    if (!S.mapped) {
        return;
    }
    for (size_t ti = 0; ti < S.t.size(); ++ti) {
        gdev.unmap(gdev.ctx, S.t[ti], S.r[ti].r);
    }
    S.mapped = false;
}

void moe_flash_engine::gpu_fill(layer & L, gset & S, const uint8_t * want) {
    moe_flash_io & f = gpu_io();
    const int fill = f.begin_fill(false);
    // runs of wanted experts become one read each; per region an expert is one contiguous piece
    for (uint32_t a = 0; a < n_expert; ) {
        if (want && !want[a]) {
            a++;
            continue;
        }
        uint32_t b = a + 1;
        while (b < n_expert && (!want || want[b])) {
            b++;
        }
        for (size_t ti = 0; ti < S.t.size(); ++ti) {
            if (gdev.plain) {
                const size_t nb = L.tensors[ti].w->nb[2];
                f.read(fill, (uint8_t *) S.r[ti].r[0].p + a * nb, L.tensors[ti].offs + a * nb, (b - a) * nb);
                st.gpu_bytes += (b - a) * nb;
                continue;
            }
            for (int k = 0; k < 2; ++k) {
                // scales: an expert is not whole pages, so with O_DIRECT these pieces take the bounce buffer;
                // quants (89% of the bytes): whole pages in the file and in the mapping, read in place
                const size_t per = S.r[ti].r[k].size / n_expert;
                f.read(fill, (uint8_t *) S.r[ti].r[k].p + a * per, L.goff[2 * ti + k] + a * per, (b - a) * per);
                st.gpu_bytes += (b - a) * per;
            }
        }
        st.gpu_experts += b - a;
        a = b;
    }
    f.submit();
    S.layer  = (int) L.il;
    S.ubatch = ubatch;
    st.gpu_fills++;
}

void moe_flash_engine::stage_gpu(layer & L, const ggml_tensor * ids, ggml_tensor * dst) {
    gset & S = gsets[L.gset];
    gpu_io().wait(); // normally a no-op: the previous layer's join waited
    gpu_map(S);
    std::vector<uint8_t> want(n_expert, 0);
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            int32_t e;
            std::memcpy(&e, (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1], sizeof(e));
            GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);
            std::memcpy((char *) dst->data + j*dst->nb[0] + r*dst->nb[1], &e, sizeof(e)); // real ids (trace, tests)
            st.staged_experts += !want[e];
            want[e] = 1;
        }
    }
    static const bool full = getenv("MOE_FLASH_GPU_STAGE_FULL") && atoi(getenv("MOE_FLASH_GPU_STAGE_FULL")) != 0;
    gpu_fill(L, S, full ? nullptr : want.data());
}

void moe_flash_engine::stage_gpu_ahead(layer & L) {
    gset & S = gsets[L.gset];
    if (S.layer != (int) L.il || S.ubatch != ubatch || !S.mapped) {
        // not started ahead (the first GPU layer of a graph when begin_ubatch did not start it)
        gpu_io().wait();
        gpu_map(S);
        gpu_fill(L, S, nullptr);
    } else {
        st.gpu_fills_ahead++;
    }
    const double w_ms = gpu_io().wait() / 1000.0;
    st.join_wait_ms += w_ms;
    st.gpu_wait_ms  += w_ms;
    gpu_unmap(S);
    // the next layer's fill into the other set: its last user (the layer before this one) is done, since the
    // scheduler waits for the device before a CPU split that takes no input from it
    if (L.next >= 0 && layers[L.next].gpu && layers[L.next].gset != L.gset) {
        gset & T = gsets[layers[L.next].gset];
        gpu_map(T);
        gpu_fill(layers[L.next], T, nullptr);
    }
}

void moe_flash_engine::gstage_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    (void) dst;
    (void) a;
    (void) nth;
    if (ith != 0) {
        return;
    }
    layer & L = *static_cast<layer *>(userdata);
    L.engine->stage_gpu_ahead(L);
}

moe_flash_engine::~moe_flash_engine() {
    if (flash) {
        get_stats();
        std::vector<float> ms = st.read_ms;
        std::sort(ms.begin(), ms.end());
        auto pct = [&](double p) { return ms.empty() ? 0.0 : (double) ms[std::min(ms.size() - 1, (size_t) (p * ms.size()))]; };
        double sum = 0;
        for (float v : ms) {
            sum += v;
        }
        const uint64_t n  = st.hits + st.misses;
        const uint64_t nd = st.decode_hits + st.decode_misses;
        fprintf(stderr, "metric: hits=%llu\n",              (unsigned long long) st.hits);
        fprintf(stderr, "metric: misses=%llu\n",            (unsigned long long) st.misses);
        fprintf(stderr, "metric: hit_rate=%.4f\n",          n  ? (double) st.hits / n : 0.0);
        fprintf(stderr, "metric: hit_rate_decode=%.4f\n",   nd ? (double) st.decode_hits / nd : 0.0);
        fprintf(stderr, "metric: bytes_read=%llu\n",        (unsigned long long) st.bytes_read);
        fprintf(stderr, "metric: read_ms_sum=%.1f\n",       sum);
        fprintf(stderr, "metric: read_ms_p50=%.3f\n",       pct(0.50));
        fprintf(stderr, "metric: read_ms_p99=%.3f\n",       pct(0.99));
        fprintf(stderr, "metric: io_threads=%d\n",          io ? io->n_threads() : 0);
        fprintf(stderr, "metric: io_busy_ms=%.1f\n",        st.io_busy_ms);
        fprintf(stderr, "metric: io_wall_ms=%.1f\n",        st.io_wall_ms);
        fprintf(stderr, "metric: join_wait_ms=%.1f\n",      st.join_wait_ms);
        fprintf(stderr, "metric: io_overlap_ms=%.1f\n",     st.io_wall_ms - st.join_wait_ms);
        fprintf(stderr, "metric: kick_join_gap_ms=%.1f\n",  st.gap_ms);
        fprintf(stderr, "metric: staged_ubatches=%llu\n",   (unsigned long long) st.staged_ubatches);
        fprintf(stderr, "metric: staged_experts=%llu\n",    (unsigned long long) st.staged_experts);
        fprintf(stderr, "metric: ring_reads=%llu\n",        (unsigned long long) st.ring_reads);
        fprintf(stderr, "metric: ring_pool=%llu\n",         (unsigned long long) st.ring_pool);
        fprintf(stderr, "metric: ring_waits=%llu\n",        (unsigned long long) st.ring_waits);
        fprintf(stderr, "metric: ring_wait_ms=%.1f\n",      st.ring_wait_ms);
        fprintf(stderr, "metric: n_slots_per_layer=%u\n",   n_slot);
        fprintf(stderr, "metric: pool_repacked=%u\n",       n_repacked);
        fprintf(stderr, "metric: file_prepacked=%d\n",      n_prepacked > 0 ? 1 : 0);
        fprintf(stderr, "metric: repack_ms=%.1f\n",         st.repack_ms);
        fprintf(stderr, "metric: lookahead=%d\n",           lookahead);
        fprintf(stderr, "metric: lookahead_asked=%d\n",     la_asked);
        if (st.jf_n > 2) {
            const double n = st.jf_n, den = n * st.jf_xx - st.jf_x * st.jf_x;
            const double slope = den != 0 ? (n * st.jf_xy - st.jf_x * st.jf_y) / den : 0; // ms per MB
            fprintf(stderr, "metric: join_fit_n=%.0f\n",         n);
            fprintf(stderr, "metric: join_fit_mb_mean=%.2f\n",   st.jf_x / n);
            fprintf(stderr, "metric: join_fit_wait_mean_ms=%.3f\n", st.jf_y / n);
            fprintf(stderr, "metric: join_fit_a_ms=%.3f\n",      (st.jf_y - slope * st.jf_x) / n);
            fprintf(stderr, "metric: join_fit_b_gbps=%.2f\n",    slope > 0 ? 1.0 / slope : 0.0);
        }
        fprintf(stderr, "metric: decode_kick_n=%llu\n",     (unsigned long long) st.dk_n);
        fprintf(stderr, "metric: decode_kick_ms=%.1f\n",    st.dk_ms);
        fprintf(stderr, "metric: decode_join_hit_n=%llu\n", (unsigned long long) st.dj0_n);
        fprintf(stderr, "metric: decode_join_hit_ms=%.1f\n", st.dj0_ms);
        fprintf(stderr, "metric: decode_join_miss_n=%llu\n", (unsigned long long) st.dj1_n);
        fprintf(stderr, "metric: decode_join_miss_ms=%.1f\n", st.dj1_ms);
        // hits first: thread 0's per-slot waits inside the expert matmuls (their time is part of join_wait_ms
        // and of decode_join_hit_ms / decode_join_miss_ms above, which thus stay "time blocked on reads")
        uint32_t n_pool_layers = 0;
        for (const layer & L : layers) {
            n_pool_layers += !L.pool.empty();
        }
        const double n_tok = n_pool_layers ? (double) st.dk_n / n_pool_layers : 0.0; // decoded tokens
        fprintf(stderr, "metric: hits_first=%d\n",          hits_first ? 1 : 0);
        fprintf(stderr, "metric: hf_spin_us=%d\n",          hf_spin_us);
        fprintf(stderr, "metric: gate_spin_us=%d\n",        gate_spin_us);
        fprintf(stderr, "metric: hf_joins=%llu\n",          (unsigned long long) st.hf_joins);
        fprintf(stderr, "metric: hf_waits=%llu\n",          (unsigned long long) st.hf_waits);
        fprintf(stderr, "metric: hf_sleeps=%llu\n",         (unsigned long long) st.hf_sleeps);
        fprintf(stderr, "metric: hf_wait_ms=%.1f\n",        st.hf_wait_ms);
        fprintf(stderr, "metric: decode_hf_waits=%llu\n",   (unsigned long long) st.hf_waits_decode);
        fprintf(stderr, "metric: decode_hf_wait_ms=%.1f\n", st.hf_wait_decode_ms);
        fprintf(stderr, "metric: decode_hf_waits_per_token=%.3f\n",   n_tok > 0 ? st.hf_waits_decode / n_tok : 0.0);
        fprintf(stderr, "metric: decode_hf_wait_ms_per_token=%.3f\n", n_tok > 0 ? st.hf_wait_decode_ms / n_tok : 0.0);
        fprintf(stderr, "metric: decode_blocked_ms_per_token=%.3f\n", n_tok > 0 ? (st.dk_ms + st.dj0_ms + st.dj1_ms) / n_tok : 0.0);
        {
            const double nt = n_tok > 0 ? n_tok : 1.0;
            for (int t = 0; t < 2; ++t) {
                fprintf(stderr, "metric: decode_gate_wait_t%d_ms_per_token=%.3f\n", t, st.gw_ms_t[t] / nt);
                fprintf(stderr, "metric: decode_gate_wait_t%d_per_token=%.3f\n", t, st.gw_n_t[t] / nt);
                fprintf(stderr, "metric: decode_gate_spin_t%d_thread_ms_per_token=%.3f\n", t, st.spin_us_t[t].load() / 1000.0 / nt);
                fprintf(stderr, "metric: decode_gate_sleep_t%d_thread_ms_per_token=%.3f\n", t, st.sleep_us_t[t].load() / 1000.0 / nt);
            }
            fprintf(stderr, "metric: decode_gate_wait_spec_ms_per_token=%.3f\n", st.gw_spec_ms / nt);
            fprintf(stderr, "metric: decode_gate_wait_spec_per_token=%.3f\n", st.gw_spec_n / nt);
            fprintf(stderr, "metric: decode_misses_per_token=%.3f\n", st.decode_misses / nt);
            fprintf(stderr, "metric: decode_miss_never_predicted_per_token=%.3f\n", st.mc_never / nt);
            fprintf(stderr, "metric: decode_miss_predicted_not_issued_per_token=%.3f\n", st.mc_not_issued / nt);
            fprintf(stderr, "metric: decode_miss_issued_then_evicted_per_token=%.3f\n", st.mc_evicted / nt);
            fprintf(stderr, "metric: decode_hit_early_read_running_per_token=%.3f\n", st.hit_spec_running / nt);
        }
        if (io) {
            fprintf(stderr, "metric: read_bounce_bytes=%llu\n", (unsigned long long) io->bounce_bytes.load());
            fprintf(stderr, "metric: read_direct_bytes=%llu\n", (unsigned long long) io->direct_bytes.load());
            fprintf(stderr, "metric: read_bounce_copy_ms=%.1f\n", io->copy_us.load() / 1000.0);
            fprintf(stderr, "metric: loadgen=%c:%.1f\n", load_mode ? load_mode : '0', load_mb);
            fprintf(stderr, "metric: loadgen_jobs=%llu\n", (unsigned long long) io->load_jobs.load());
            fprintf(stderr, "metric: loadgen_thread_ms=%.1f\n", io->load_us.load() / 1000.0);
        }
        fprintf(stderr, "metric: spec_reads=%llu\n",        (unsigned long long) st.spec_reads);
        fprintf(stderr, "metric: spec_gated=%llu\n",        (unsigned long long) st.spec_gated);
        fprintf(stderr, "metric: lookahead_late=%d\n",      late);
        fprintf(stderr, "metric: lookahead_late_asked=%d\n", late_asked);
        fprintf(stderr, "metric: spec_no_room=%llu\n",      (unsigned long long) st.spec_no_room);
        fprintf(stderr, "metric: spec_drain_waits=%llu\n",  (unsigned long long) st.spec_drain_waits);
        fprintf(stderr, "metric: spec_drain_waits_decode=%llu\n", (unsigned long long) st.spec_drain_waits_decode);
        fprintf(stderr, "metric: gate_first=%d\n",          gate_first ? 1 : 0);
        fprintf(stderr, "metric: gate_chunk_kib=%zu\n",     gate_chunk >> 10);
        if (io) {
            std::vector<float> gu = io->fill_gu_ms;
            std::sort(gu.begin(), gu.end());
            const auto q = [&](double f) { return gu.empty() ? 0.0 : (double) gu[std::min(gu.size() - 1, (size_t) (f * gu.size()))]; };
            fprintf(stderr, "metric: gate_up_fill_n=%zu\n",      gu.size());
            fprintf(stderr, "metric: gate_up_fill_ms_p50=%.3f\n", q(0.5));
            fprintf(stderr, "metric: gate_up_fill_ms_p90=%.3f\n", q(0.9));
        }
        fprintf(stderr, "metric: late_reads=%llu\n",        (unsigned long long) st.late_reads);
        fprintf(stderr, "metric: late_used=%llu\n",         (unsigned long long) st.late_used);
        fprintf(stderr, "metric: lookahead_min_p=%.3f\n",   la_min_p);
        fprintf(stderr, "metric: lookahead_q8_routers=%d\n", (int) std::count_if(la_router.begin(), la_router.end(), [](ggml_tensor * t) { return t != nullptr; }));
        fprintf(stderr, "metric: spec_used=%llu\n",         (unsigned long long) st.spec_used);
        if (!gsets.empty()) {
            fprintf(stderr, "metric: gpu_fills=%llu\n",          (unsigned long long) st.gpu_fills);
            fprintf(stderr, "metric: gpu_fills_ahead=%llu\n",    (unsigned long long) st.gpu_fills_ahead);
            fprintf(stderr, "metric: gpu_experts=%llu\n",        (unsigned long long) st.gpu_experts);
            fprintf(stderr, "metric: gpu_stage_bytes=%llu\n",    (unsigned long long) st.gpu_bytes);
            fprintf(stderr, "metric: gpu_map_ms=%.1f\n",         st.gpu_map_ms);
            fprintf(stderr, "metric: gpu_fill_wait_ms=%.1f\n",   st.gpu_wait_ms);
            if (gio) {
                fprintf(stderr, "metric: gpu_io_bytes=%llu\n",        (unsigned long long) gio->bytes);
                fprintf(stderr, "metric: gpu_io_busy_ms=%.1f\n",      gio->busy_ms);
                fprintf(stderr, "metric: gpu_io_wall_ms=%.1f\n",      gio->wall_ms);
                fprintf(stderr, "metric: gpu_io_direct_bytes=%llu\n", (unsigned long long) gio->direct_bytes.load());
                fprintf(stderr, "metric: gpu_io_bounce_bytes=%llu\n", (unsigned long long) gio->bounce_bytes.load());
            }
        }
    }
    if (gio) {
        gio->wait_all();
    }
    if (io) {
        io->wait_all();
    }
    for (gset & S : gsets) {
        gpu_unmap(S); // the context frees the engine before its backends
    }
    gio.reset();
    io.reset(); // waits for and stops the reads before their destinations go away
    for (gset & S : gsets) {
        for (size_t ti = 0; ti < S.t.size(); ++ti) {
            if (S.buf[ti]) {
                ggml_backend_buffer_free(S.buf[ti]);
            }
            if (S.ctx[ti]) {
                ggml_free(S.ctx[ti]);
            }
        }
    }
    if (gdummy_buf) {
        ggml_backend_buffer_free(gdummy_buf);
    }
    if (gdummy_ctx) {
        ggml_free(gdummy_ctx);
    }
    for (ggml_backend_buffer * b : { stage_buf, rstage_buf, rpool_buf, ring_buf }) {
        if (b) {
            ggml_backend_buffer_free(b);
        }
    }
    if (stage_vm) {
        munmap(stage_vm, stage_vm_size);
    }
    if (rpool_ctx) {
        ggml_free(rpool_ctx);
    }
    if (stage_ctx) {
        ggml_free(stage_ctx);
    }
    if (la_buf) {
        ggml_backend_buffer_free(la_buf);
    }
    if (la_ctx) {
        ggml_free(la_ctx);
    }
    if (pool_buf) {
        ggml_backend_buffer_free(pool_buf);
    }
    if (scale_buf) {
        ggml_backend_buffer_free(scale_buf);
    }
    if (scale_ctx) {
        ggml_free(scale_ctx);
    }
    if (pool_ctx) {
        ggml_free(pool_ctx);
    }
}

const moe_flash_engine::stats & moe_flash_engine::get_stats() {
    if (gio) {
        gio->wait_all();
    }
    if (io) {
        io->wait_all();
        st.read_ms      = io->fill_ms;
        st.bytes_read   = io->bytes;
        st.io_busy_ms   = io->busy_ms;
        st.io_wall_ms   = io->wall_ms;
    }
    return st;
}

bool moe_flash_engine::fits(int64_t n_rows) const {
    // conservative: assumes every row selects different experts
    return n_slot > 0 && (n_slot >= n_expert || n_rows * n_used <= n_slot);
}

bool moe_flash_engine::begin_ubatch(uint32_t n_tokens, const int32_t * ubatch_pos, const int8_t * output) {
    if (trace) {
        trace->flush(); // previous ubatch is complete; keeps the file usable if the process is killed
    }
    ubatch++;
    st.staged_ubatches += n_slot > 0 && !fits(n_tokens);
    pos.assign(ubatch_pos, ubatch_pos + n_tokens);
    out_rows.clear();
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (output && output[i]) {
            out_rows.push_back((int32_t) i);
        }
    }
    if (stage_only && ((n_tokens > 0 && !gpu_rows(n_tokens)) || (!out_rows.empty() && !gpu_rows((int64_t) out_rows.size())))) {
        // no pool and no CPU staging copy: such a graph would read the experts through the mmap (wrong for a prepacked file)
        // (an error return, not an exception: llama_decode() has no handler and the process would abort)
        fprintf(stderr, "moe-flash: stage only: a ubatch of %u row(s) with %zu output row(s) has no GPU staging path (minimum %lld rows) "
                "and this context has no slot pool: refused\n", n_tokens, out_rows.size(), (long long) gpu_min_rows);
        return false;
    }
    if (two_sets && n_tokens > 1) {
        // two sets: the first GPU layer's whole-layer fill starts now and overlaps that layer's attention.
        // The graph of this ubatch is built already, so layer::gpu says how it runs each layer.
        for (layer & L : layers) {
            if (!L.tensors.empty()) {
                if (L.gpu) {
                    gset & S = gsets[L.gset];
                    gpu_io().wait();
                    gpu_map(S);
                    gpu_fill(L, S, nullptr);
                }
                break;
            }
        }
    }
    return true;
}

ggml_tensor * moe_flash_engine::build_route(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor ** slots) {
    *slots = nullptr;
    ggml_tensor * ovl = overlap;
    ggml_tensor * ovl_in = overlap_in;
    ggml_tensor * la     = la_next;
    overlap    = nullptr;
    overlap_in = nullptr;
    la_next    = nullptr;
    if (il < 0 || il >= (int) layers.size()) {
        return ids;
    }
    layer & L = layers[il];
    if (stage_only && !L.tensors.empty()) {
        if (!gpu_rows(ids->ne[1])) {
            // 0 rows (the last layer of a ubatch without output): the matmuls read nothing. 1 .. gpu_min_rows - 1
            // rows: only the graphs a context reserves at creation; begin_ubatch() refuses to compute one.
            L.gpu = false;
            return ids;
        }
    } else if (L.pool.empty()) {
        if (!trace) {
            return ids;
        }
        // ggml_map_custom2 allocates a new contiguous I32 tensor shaped like ids (which is usually a
        // strided view of the argsort). Custom ops only run on the CPU backend; the scheduler copies
        // ids and weights to host memory first when the router ran on a GPU.
        return ggml_map_custom2(ctx, ids, weights, route_op, 1, &L); // identity copy, for the trace
    }
    // decided per graph from the row count only, so a reused graph stays valid
    L.staged = !fits(ids->ne[1]);
    L.hf     = hf_graph(ids->ne[1]);
    L.gpu    = gpu_rows(ids->ne[1]);
    if (L.gpu) {
        L.staged = false;
    }
    L.ring = L.staged && ring_n > 0;
    if (L.gpu && two_sets) {
        // whole-layer fills one layer ahead: no ids on the CPU, one op that takes no input from the graph, placed
        // after everything the layer computes before its expert matmuls (they are added to the graph after it)
        for (ggml_tensor * t : { ovl, ovl_in }) {
            if (t) {
                ggml_build_forward_expand(gf, t);
            }
        }
        ggml_build_forward_expand(gf, ggml_map_custom1(ctx, gdummy, gstage_op, 1, &L));
        *slots = ids; // the router's own top-k view: the staging set holds the experts at their real numbers
        return ids;
    }
    if (!overlap_on) {
        // one island: everything kick, join and the matmuls need except the ids is computed first
        for (ggml_tensor * t : { ovl, ovl_in }) {
            if (t) {
                ggml_build_forward_expand(gf, t);
            }
        }
        ovl = nullptr;
    }
    // kick: slot (or real) ids, reads queued; in the graph now, so it runs right after the top-k
    // the router weights are only read for the trace: without it they stay on the GPU (one copy less per layer)
    ggml_tensor * kick = nullptr;
    if (concurrent && ovl && ovl_in) {
        // the routed experts' input becomes an input of kick, so it is copied to the CPU together with the ids
        // (one hop before the overlap); the join island then has no inputs from the GPU, and with
        // GGML_SCHED_FLAG_CONCURRENT it runs while the GPU computes the overlap (the shared expert)
        ggml_build_forward_expand(gf, ovl_in);
        kick = trace ? ggml_map_custom3(ctx, ids, weights, ovl_in, kick3_op, 1, &L)
                     : ggml_map_custom2(ctx, ids, ovl_in, kick_in_op, 1, &L);
    } else {
        kick = trace ? ggml_map_custom2(ctx, ids, weights, route_op, 1, &L)
             : la    ? ggml_map_custom2(ctx, ids, la, kick_la_op, 1, &L)
                     : ggml_map_custom1(ctx, ids, kick_op, 1, &L);
    }
    ggml_build_forward_expand(gf, kick);
    if (ovl) {
        ggml_build_forward_expand(gf, ovl); // computed while the reads run
    }
    if (L.gpu) {
        // The matmuls take the router's own top-k view, not the kick output: the OpenCL MoE kernels read the
        // expert count from the row stride of the ids. So nothing reads the join; it goes into the graph here,
        // before the matmuls that are added after this call, and that order is what makes them wait for it.
        ggml_build_forward_expand(gf, ggml_map_custom1_inplace(ctx, kick, join_op, 1, &L));
        *slots = ids;
        return ids;
    }
    // join: waits for the reads; a view of kick, so the matmuls that use it come after it
    *slots = ggml_map_custom1_inplace(ctx, kick, join_op, join_help ? GGML_N_TASKS_MAX : 1, &L);
    return ids;
}

ggml_tensor * moe_flash_engine::pool_of(const ggml_tensor * w) const {
    const auto it = pooled.find(w);
    if (it == pooled.end()) {
        return nullptr;
    }
    const layer & L = layers[it->second.first];
    if (L.gpu) {
        return gsets[L.gset].t[it->second.second];
    }
    return L.staged ? L.stage[it->second.second] : L.pool[it->second.second];
}

bool moe_flash_engine::hf_graph(int64_t n_rows) const {
    // single rows only (decode, or a prompt fed row by row): batches keep the blocking join, and a batched
    // matmul may be offloaded to a backend that knows nothing of the gate
    return hits_first && n_rows == 1 && fits(n_rows);
}

const ggml_mul_mat_id_gate * moe_flash_engine::gate_of(const ggml_tensor * w) const {
    const auto it = pooled.find(w);
    if (it == pooled.end()) {
        return nullptr;
    }
    const layer & L = layers[it->second.first];
    if (L.ring) {
        return &L.ring_gates[it->second.second];
    }
    return L.hf ? &L.gates[it->second.second] : nullptr;
}

bool moe_flash_engine::gate_ready(void * userdata, int slot) {
    const gate_ctx & g = *static_cast<const gate_ctx *>(userdata);
    return g.L->busy[g.ti][slot].load(std::memory_order_acquire) == 0;
}

// Called by the expert matmul on compute thread ith for a slot that was not ready when its turn came.
// Threads 1.. spin: without hits first they would spin in the barrier behind the join for the same time
// (note 05: letting them sleep there was a large loss). Thread 0 spins for hf_spin_us and then sleeps on
// the I/O threads' condition variable, as it does in the blocking join (note 06: spinning thread 0 through
// the whole read gained nothing and keeps one more core hot).
void moe_flash_engine::gate_wait(void * userdata, int slot, int ith) {
    const gate_ctx & g = *static_cast<const gate_ctx *>(userdata);
    const std::atomic<int> & busy = g.L->busy[g.ti][slot];
    if (busy.load(std::memory_order_acquire) == 0) {
        return;
    }
    moe_flash_engine & E = *g.L->engine;
    const uint32_t tix = std::min<uint32_t>(g.ti, 3);
    if (ith != 0) {
        // l22: MOE_FLASH_GATE_SPIN_US >= 0 sleeps on the I/O threads' condition variable after that long
        const int64_t t0 = ggml_time_us();
        int64_t ts = -1;
        for (uint32_t i = 1; busy.load(std::memory_order_acquire) != 0; ++i) {
            cpu_relax();
            if (E.gate_spin_us >= 0 && i % 32 == 0 && ggml_time_us() - t0 >= E.gate_spin_us) {
                ts = ggml_time_us();
                E.io->wait_gate(busy);
                break;
            }
        }
        if (E.pos.size() == 1) {
            const int64_t t1 = ggml_time_us();
            E.st.spin_us_t[tix] += t1 - t0;
            if (ts >= 0) {
                E.st.sleep_us_t[tix] += t1 - ts;
            }
        }
        return;
    }
    const int64_t t0 = ggml_time_us();
    bool slept = false;
    for (uint32_t i = 1; busy.load(std::memory_order_acquire) != 0; ++i) {
        cpu_relax();
        if (E.hf_spin_us >= 0 && i % 32 == 0 && ggml_time_us() - t0 >= E.hf_spin_us) {
            E.io->wait_gate(busy);
            slept = true;
            break;
        }
    }
    const double ms = (ggml_time_us() - t0) / 1000.0;
    E.st.hf_waits++;
    E.st.hf_sleeps    += slept;
    E.st.hf_wait_ms   += ms;
    E.st.join_wait_ms += ms;
    if (E.pos.size() == 1) {
        E.st.hf_waits_decode++;
        E.st.hf_wait_decode_ms += ms;
        (E.kick_misses > 0 ? E.st.dj1_ms : E.st.dj0_ms) += ms;
        E.st.gw_ms_t[tix] += ms;
        E.st.gw_n_t[tix]++;
        E.st.spin_us_t[tix] += (int64_t) (ms * 1000);
        if (g.L->spec_at[slot] == E.ubatch) {
            E.st.gw_spec_ms += ms;
            E.st.gw_spec_n++;
        }
    }
}

ggml_tensor * moe_flash_engine::pool_scale_of(const ggml_tensor * w) const {
    const auto it = pooled.find(w);
    if (it == pooled.end()) {
        return nullptr;
    }
    const layer & L = layers[it->second.first];
    if (L.gpu) {
        return L.tensors[it->second.second].scale_t; // real expert numbers: the model's own scale tensor
    }
    return L.staged ? L.stage_scale[it->second.second] : L.pool_scale[it->second.second];
}

void moe_flash_engine::kick_op(ggml_tensor * dst, const ggml_tensor * ids, int ith, int nth, void * userdata) {
    route_op(dst, ids, nullptr, ith, nth, userdata);
}

void moe_flash_engine::kick_in_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * in, int ith, int nth, void * userdata) {
    GGML_UNUSED(in); // only a dependency
    route_op(dst, ids, nullptr, ith, nth, userdata);
}

void moe_flash_engine::kick3_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, const ggml_tensor * in, int ith, int nth, void * userdata) {
    GGML_UNUSED(in); // only a dependency
    route_op(dst, ids, weights, ith, nth, userdata);
}

bool moe_flash_engine::wants_lookahead(int il, int64_t n_rows) const {
    if (gpu_rows(n_rows)) {
        return false; // batch graphs with GPU staging: the lookahead router would only add a CPU split per layer
    }
    return lookahead > 0 && il >= 0 && il + 1 < (int) layers.size() && !layers[il].pool.empty() && !layers[il + 1].pool.empty();
}

void moe_flash_engine::kick_la_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * next_logits, int ith, int nth, void * userdata) {
    route_op(dst, ids, nullptr, ith, nth, userdata);
    if (ith != 0) {
        return;
    }
    layer & L = *static_cast<layer *>(userdata);
    moe_flash_engine & E = *L.engine;
    E.prefetch(E.layers[L.il + 1], next_logits, E.lookahead, false);
}

// Reads the `lookahead` best-scored experts of layer N that are not resident, as speculative jobs: they run
// when no read of the current layer is waiting. N's join waits only for those N then uses; a slot whose
// early read is still running is not evictable (take_slot).
void moe_flash_engine::prefetch(layer & N, const ggml_tensor * next_logits, int m, bool late) {
    if (pos.size() != 1 || next_logits->ne[1] != 1 || next_logits->ne[0] != (int64_t) n_expert || next_logits->type != GGML_TYPE_F32) {
        return; // decode only
    }
    for (size_t ti = 0; ti < N.tensors.size(); ++ti) {
        if (N.rp[ti] && !N.pre[ti]) {
            return; // repack after read is queued by the join of the layer that kicked: not for early reads
        }
    }
    const float * v = (const float *) next_logits->data;
    // the predictor's softmax over all experts: with MOE_FLASH_LOOKAHEAD_MIN_P an expert is read early only if
    // its probability is at least that (notebook 06, l14: p >= 0.04 halves the early reads, 82% then used)
    float p_min_logit = -INFINITY;
    if (la_min_p > 0.0f) {
        const float mx = *std::max_element(v, v + n_expert);
        double z = 0;
        for (uint32_t e = 0; e < n_expert; ++e) {
            z += std::exp((double) v[e] - mx);
        }
        p_min_logit = mx + (float) std::log(la_min_p * z); // p_e >= min_p  <=>  v[e] >= this
    }
    std::vector<int32_t> best(n_expert);
    for (uint32_t e = 0; e < n_expert; ++e) {
        best[e] = (int32_t) e;
    }
    std::partial_sort(best.begin(), best.begin() + m, best.end(), [v](int32_t a, int32_t b) { return v[a] > v[b]; });
    // slots N can still give up in this token. N's own n_used experts may all miss, so an early read (and the
    // protection of a predicted resident) may only take a slot while more than n_used stay free: then N's
    // remap always finds a victim, whatever earlier early reads are still running (tests/test-remap.cpp)
    int n_free = 0;
    for (uint32_t s = 0; s < n_slot; ++s) {
        n_free += N.used_at[s] != ubatch && N.spec_busy[s].load() == 0;
    }
    for (int i = 0; i < m; ++i) { // first protect the resident ones, so that an early read does not evict them
        const int32_t s = N.slot_of[best[i]];
        if (s < 0 || N.used_at[s] == ubatch) {
            continue;
        }
        if (N.spec_busy[s].load() == 0) {
            if (n_free <= (int) n_used) {
                continue;
            }
            n_free--;
        }
        N.used_at[s] = ubatch;
    }
    for (int i = 0; i < m && !late; ++i) {
        N.pred_at[best[i]] = ubatch;
    }
    for (int i = 0; i < m; ++i) {
        const int32_t e = best[i];
        if (N.slot_of[e] >= 0) {
            continue;
        }
        if (!late && v[e] < p_min_logit) {
            st.spec_gated++;
            continue;
        }
        if (n_free <= (int) n_used) {
            st.spec_no_room++;
            break;
        }
        const int s = take_slot(N);
        if (s < 0) {
            break;
        }
        n_free--;
        io->set_spec(&N.spec_busy[s]);
        fill_slot(N, s, e);
        N.policy->on_fill(s, e, ubatch);
        N.used_at[s] = ubatch; // not evictable in this token
        N.spec_at[s] = ubatch;
        if (late) {
            N.late_at[s] = ubatch;
            st.late_reads++;
        } else {
            N.issued_at[e] = ubatch;
            st.spec_reads++;
        }
    }
    io->set_spec(nullptr);
    io->submit();
}

int moe_flash_engine::sched_flags() const {
    if (!flash || layers.empty()) {
        return 0;
    }
    return GGML_SCHED_FLAG_TIMING | (concurrent ? GGML_SCHED_FLAG_CONCURRENT : 0);
}

void moe_flash_engine::route_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    layer & L = *static_cast<layer *>(userdata);
    moe_flash_engine & E = *L.engine;

    if (E.trace) {
        E.trace_rows(L.il, ids, weights);
    }
    if (!L.pool.empty() || E.stage_only) {
        const int64_t  t0 = ggml_time_us();
        const uint64_t m0 = E.st.decode_misses;
        if (E.io) {
            E.io->wait(); // normally a no-op: the previous layer's join waited already
        }
        if (E.gpu_rows(ids->ne[1])) {
            E.stage_gpu(L, ids, dst);
            E.kick_end_us = ggml_time_us();
            E.kick_misses = 0;
            return;
        }
        if (E.fits(ids->ne[1])) {
            E.remap(L, ids, dst);
        } else {
            E.io->wait_all(); // the staging copy takes resident experts from the pool: no early read may be running
            if (L.ring) {
                E.stage_ring(L, ids, dst);
            } else {
                E.stage(L, ids, dst);
            }
        }
        E.io->submit();
        E.kick_end_us = ggml_time_us();
        E.kick_misses = E.st.decode_misses - m0;
        if (E.pos.size() == 1 && E.load_mode) {
            size_t n_pooled = 0;
            for (const layer & P : E.layers) {
                n_pooled += !P.pool.empty();
            }
            E.io->load(E.load_mode, (size_t) (E.load_mb * 1e6 / std::max<size_t>(1, n_pooled)), E.load_spin_us);
        }
        if (E.pos.size() == 1) {
            E.st.dk_n++;
            E.st.dk_ms += (E.kick_end_us - t0) / 1000.0;
        }
        return;
    }
    // identity: copy the strided ids into the contiguous output
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            std::memcpy((char *) dst->data + j*dst->nb[0] + r*dst->nb[1], (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1], sizeof(int32_t));
        }
    }
}

void moe_flash_engine::join_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    (void) dst;
    (void) a;
    (void) nth;
    layer & L = *static_cast<layer *>(userdata);
    if (L.engine->join_help) {
        // MOE_FLASH_JOIN_HELP=1: the compute threads, otherwise idle until the matmuls, run the reads that
        // are still queued (thread 0 too, before it waits for the ones already running on the I/O threads)
        L.engine->io->help();
    }
    if (ith != 0) {
        return;
    }
    // the reads' writes happen before wait() returns; the graph's barrier after this op publishes them to the other threads
    moe_flash_engine & E = *L.engine;
    const int64_t t_in = ggml_time_us();
    E.st.gap_ms       += (t_in - E.kick_end_us) / 1000.0; // compute the reads could overlap
    if (E.gpu_rows(a->ne[1])) {
        // GPU staging, one set: wait for the reads into the mapping, then hand the set back to the device. The
        // unmap is queued behind whatever the device still computes and ahead of the expert matmuls.
        const double w_ms = E.gpu_io().wait() / 1000.0;
        E.st.join_wait_ms += w_ms;
        E.st.gpu_wait_ms  += w_ms;
        E.gpu_unmap(E.gsets[L.gset]);
        E.join_also.clear();
        return;
    }
    if (L.ring) {
        // staging ring: no wait here; the expert matmuls wait per expert (ring_enter)
        E.join_also.clear();
        return;
    }
    if (E.hf_graph(a->ne[1])) {
        // hits first: no wait here. Each expert matmul of this layer waits per slot (gate_wait) for the reads
        // into the slots it uses, normal and early ones alike; the counter it loads is what publishes a read's
        // bytes to the compute threads (in the blocking join below, wait() and the graph's barrier do that).
        // Every read this kick queued is into a slot the layer uses, so all are done when its last matmul is.
        E.join_also.clear();
        E.st.hf_joins++;
        if (E.pos.size() == 1) {
            (E.kick_misses > 0 ? E.st.dj1_n : E.st.dj0_n)++;
        }
        return;
    }
    const uint64_t bytes0 = E.io->bytes;
    const double   w_ms   = E.io->wait(E.join_also) / 1000.0;
    E.st.join_wait_ms += w_ms;
    E.join_also.clear();
    static uint64_t last = 0; // bytes done by the end of the previous join (any join, so prompt reads are not counted)
    if (E.pos.size() == 1) {
        const double mb = (E.io->bytes - std::min(last, bytes0)) / 1e6;
        if (mb > 0) {
            E.st.jf_n++; E.st.jf_x += mb; E.st.jf_y += w_ms; E.st.jf_xx += mb * mb; E.st.jf_xy += mb * w_ms;
        }
        const double ms = (ggml_time_us() - t_in) / 1000.0;
        if (E.kick_misses > 0) {
            E.st.dj1_n++;
            E.st.dj1_ms += ms;
        } else {
            E.st.dj0_n++;
            E.st.dj0_ms += ms;
        }
    }
    last = E.io->bytes;
    if (!E.repacks.empty()) {
        E.queue_repacks();
        const double ms = E.io->wait() / 1000.0;
        E.st.join_wait_ms += ms;
        E.st.repack_ms    += ms;
    }
}

void moe_flash_engine::queue_repacks() {
    const int fill = io->begin_fill(false);
    for (const repack_job & j : repacks) {
        const int64_t step = 32 * MOE_FLASH_REPACK_ROWS; // a few pieces per expert, so every I/O thread gets work
        for (int64_t r = 0; r < j.t->ne[1]; r += step) {
            const int64_t r1 = std::min<int64_t>(j.t->ne[1], r + step);
            const ggml_tensor * t = j.t;
            uint8_t * data = j.data;
            io->call(fill, [t, data, r, r1] { moe_flash_repack_rows(t, data, r, r1); });
        }
    }
    repacks.clear();
}

static int32_t get_id(const ggml_tensor * ids, int64_t j, int64_t r) {
    int32_t e;
    std::memcpy(&e, (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1], sizeof(e));
    return e;
}

static void set_id(ggml_tensor * dst, int64_t j, int64_t r, int32_t v) {
    std::memcpy((char *) dst->data + j*dst->nb[0] + r*dst->nb[1], &v, sizeof(v));
}

void moe_flash_engine::remap(layer & L, const ggml_tensor * ids, ggml_tensor * dst) {
    const bool decode = pos.size() == 1;
    // first protect every resident expert of this ubatch, so a miss cannot evict one that a later id needs
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            const int32_t e = get_id(ids, j, r);
            GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);
            if (L.slot_of[e] >= 0) {
                L.used_at[L.slot_of[e]] = ubatch;
            }
        }
    }
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            const int32_t e = get_id(ids, j, r);
            int32_t s = L.slot_of[e];
            if (s >= 0) {
                st.hits++;
                st.decode_hits += decode;
                st.spec_used += L.spec_at[s] == ubatch && L.late_at[s] != ubatch;
                st.late_used += L.late_at[s] == ubatch;
                st.hit_spec_running += decode && L.spec_busy[s].load() != 0;
                if (L.spec_busy[s].load() != 0) {
                    join_also.push_back(&L.spec_busy[s]); // its early read is still running
                }
                L.policy->on_hit(s, ubatch);
            } else {
                st.misses++;
                st.decode_misses += decode;
                if (decode && lookahead > 0) {
                    if (L.pred_at[e] != ubatch) {
                        st.mc_never++;
                    } else if (L.issued_at[e] == ubatch) {
                        st.mc_evicted++;
                    } else {
                        st.mc_not_issued++;
                    }
                }
                s = take_slot(L);
                if (s < 0) {
                    // early reads of an earlier token still hold the free slots (a batch right after decode,
                    // where fits() counts every slot): wait until one of them is done
                    st.spec_drain_waits++;
                    st.spec_drain_waits_decode += decode; // should stay 0: decode keeps n_used slots free
                    std::vector<std::atomic<int> *> busy;
                    for (uint32_t i = 0; i < n_slot; ++i) {
                        if (L.used_at[i] != ubatch && L.spec_busy[i].load() != 0) {
                            busy.push_back(&L.spec_busy[i]);
                        }
                    }
                    GGML_ASSERT(!busy.empty());
                    io->wait_any(busy);
                    s = take_slot(L);
                }
                GGML_ASSERT(s >= 0);
                fill_slot(L, s, e); // queues the reads; the slot is protected below, so nothing evicts it before the join
                L.policy->on_fill(s, e, ubatch);
            }
            L.used_at[s] = ubatch; // protects the slot until the next ubatch
            set_id(dst, j, r, s);
        }
    }
}

void moe_flash_engine::stage(layer & L, const ggml_tensor * ids, ggml_tensor * dst) {
    // every selected expert goes into the staging copy at its real index; resident ones are copied from the pool
    std::vector<uint8_t> seen(n_expert, 0);
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            const int32_t e = get_id(ids, j, r);
            GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);
            set_id(dst, j, r, e);
            if (seen[e]) {
                continue;
            }
            seen[e] = 1;
            st.staged_experts++;
            const int fill = io->begin_fill(false);
            for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
                const moe_flash_tensor & t = L.tensors[ti];
                const size_t nb = t.w->nb[2];
                uint8_t * to = (uint8_t *) L.stage[ti]->data + e*nb;
                if (L.slot_of[e] >= 0) {
                    io->copy(fill, to, (const uint8_t *) L.pool[ti]->data + L.slot_of[e]*nb, nb); // same layout as the pool
                } else {
                    io->read(fill, to, t.offs + e*nb, nb);
                    if (L.rp[ti] && !L.pre[ti]) {
                        repacks.push_back({ L.stage[ti], to });
                    }
                }
            }
        }
    }
}

void moe_flash_engine::stage_ring(layer & L, const ggml_tensor * ids, ggml_tensor * dst) {
    // the matmuls take the real expert ids (as with the staging copy) and read expert e at ring_t[ti].ptr[e]
    std::vector<uint8_t> seen(n_expert, 0);
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            const int32_t e = get_id(ids, j, r);
            GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);
            set_id(dst, j, r, e);
            seen[e] = 1;
        }
    }
    // ascending: the order in which every compute thread takes them
    ring_n_used = 0;
    ring_n_miss = 0;
    for (uint32_t e = 0; e < n_expert; ++e) {
        ring_seq_of[e] = -1;
        if (!seen[e]) {
            continue;
        }
        const int32_t k = ring_n_used++;
        ring_seq_of[e] = k;
        if (L.slot_of[e] >= 0) {
            ring_miss[k] = -1;
            st.ring_pool++;
        } else {
            ring_miss[k] = ring_n_miss;
            ring_miss_e[ring_n_miss++] = (int32_t) e;
        }
    }
    st.staged_experts += ring_n_used;
    st.ring_reads     += ring_n_miss;
    for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
        ring_tensor & R = ring_t[ti];
        const size_t nb = L.tensors[ti].w->nb[2];
        for (int32_t k = 0; k <= ring_n_used; ++k) {
            R.arrived[k].store(0, std::memory_order_relaxed);
        }
        for (uint32_t e = 0; e < n_expert; ++e) {
            const int32_t k = ring_seq_of[e];
            if (k < 0) {
                R.ptr[e] = nullptr;
            } else if (ring_miss[k] < 0) {
                R.ptr[e] = (const uint8_t *) L.pool[ti]->data + L.slot_of[e]*nb; // same layout as the pool
            } else {
                R.ptr[e] = ring_base[ti] + (ring_miss[k] % ring_n)*ring_nb[ti];
            }
        }
        for (int32_t q = 0; q < ring_n_miss; ++q) {
            R.busy[q].store(1, std::memory_order_relaxed); // not queued yet
        }
    }
    // the first ring_n misses of each tensor now, the first tensor (the matmul that runs first) first; the rest
    // as the matmuls free their slots
    for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
        for (int32_t q = 0; q < std::min<int32_t>(ring_n_miss, (int32_t) ring_n); ++q) {
            ring_issue(L, ti, q);
        }
    }
}

void moe_flash_engine::ring_issue(layer & L, uint32_t ti, int32_t q) {
    const moe_flash_tensor & t = L.tensors[ti];
    const size_t nb = t.w->nb[2];
    const int32_t e = ring_miss_e[q];
    std::lock_guard<std::mutex> lock(ring_m);
    const int fill = io->begin_fill(false);
    io->set_gate(&ring_t[ti].busy[q]);
    io->read(fill, ring_base[ti] + (q % ring_n)*ring_nb[ti], t.offs + e*nb, nb);
    io->set_gate(nullptr);
    ring_t[ti].busy[q].fetch_sub(1); // queued: from now on zero means every piece has landed
    io->submit();
}

bool moe_flash_engine::ring_ready(void * userdata, int id) {
    (void) userdata;
    (void) id;
    return true; // ascending order on every thread; ring_enter() does the waiting
}

void moe_flash_engine::ring_wait(void * userdata, int id, int ith) {
    (void) userdata;
    (void) id;
    (void) ith;
}

const void * moe_flash_engine::ring_src0(void * userdata, int id) {
    const gate_ctx & g = *static_cast<const gate_ctx *>(userdata);
    const void * p = g.L->engine->ring_t[g.ti].ptr[id];
    GGML_ASSERT(p != nullptr);
    return p;
}

void moe_flash_engine::ring_enter(void * userdata, int id, int ith, int nth) {
    const gate_ctx & g = *static_cast<const gate_ctx *>(userdata);
    moe_flash_engine & E = *g.L->engine;
    ring_tensor & R = E.ring_t[g.ti];
    const int32_t k = id < 0 ? E.ring_n_used : E.ring_seq_of[id];
    GGML_ASSERT(k >= 0);
    // this thread is done with position k - 1; the last thread to leave it frees its ring slot for the miss
    // ring_n later (its reads of that expert happen before its increment, the release sequence on the counter
    // orders them before the read that ring_issue() queues)
    if (k > 0 && R.arrived[k].fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
        const int32_t q = E.ring_miss[k - 1];
        if (q >= 0 && q + (int32_t) E.ring_n < E.ring_n_miss) {
            E.ring_issue(*g.L, g.ti, q + (int32_t) E.ring_n);
        }
    }
    if (id < 0) {
        return;
    }
    const int32_t q = E.ring_miss[k];
    if (q < 0) {
        return; // in the pool
    }
    const std::atomic<int> & busy = R.busy[q];
    if (busy.load(std::memory_order_acquire) == 0) {
        return;
    }
    // spin a little (the read is usually close), then sleep on the I/O threads' condition variable
    const int64_t t0 = ggml_time_us();
    bool slept = false;
    for (uint32_t i = 1; busy.load(std::memory_order_acquire) != 0; ++i) {
        cpu_relax();
        if (i % 32 == 0 && ggml_time_us() - t0 >= 50) {
            E.io->wait_gate(busy);
            slept = true;
            break;
        }
    }
    (void) slept;
    if (ith == 0) {
        const double ms = (ggml_time_us() - t0) / 1000.0;
        E.st.ring_waits++;
        E.st.ring_wait_ms += ms;
        E.st.join_wait_ms += ms;
    }
}

int moe_flash_engine::take_slot(layer & L) {
    for (uint32_t s = 0; s < n_slot; ++s) {
        if (L.expert_of[s] < 0) {
            return (int) s;
        }
    }
    // fits() guarantees fewer distinct experts per ubatch than slots, so one is evictable
    std::vector<uint8_t> evictable(n_slot);
    for (uint32_t s = 0; s < n_slot; ++s) {
        evictable[s] = L.used_at[s] != ubatch && L.spec_busy[s].load() == 0;
    }
    if (std::find(evictable.begin(), evictable.end(), 1) == evictable.end()) {
        return -1; // early reads stop first (prefetch() keeps n_used free); remap then waits for running early reads
    }
    const int v = L.policy->pick_victim(evictable.data());
    GGML_ASSERT(v >= 0 && (uint32_t) v < n_slot && evictable[v]);
    L.slot_of[L.expert_of[v]] = -1;
    L.expert_of[v] = -1;
    return v;
}

void moe_flash_engine::fill_slot(layer & L, int slot, int expert) {
    // hits first, a blocking miss (not an early read): the first tensor (gate_up, which the matmul needs first)
    // is its own fill, timed into fill_gu_ms; MOE_FLASH_GATE_FIRST queues it ahead of everything else and
    // MOE_FLASH_GATE_CHUNK_KIB splits it into smaller pieces, so several threads read it at once (l17)
    const bool demand_gu = hits_first && L.tensors.size() == 2 && !io->speculative();
    const int fill    = io->begin_fill(true);
    const int fill_gu = demand_gu ? io->begin_fill_gu() : fill;
    for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
        const moe_flash_tensor & t = L.tensors[ti];
        ggml_tensor * p = L.pool[ti];
        GGML_ASSERT(p->nb[2] == t.w->nb[2]);
        const bool gu = demand_gu && ti == 0;
        io->set_gate(hits_first ? &L.busy[ti][slot] : nullptr);
        io->set_urgent(gu && gate_first);
        io->read(gu ? fill_gu : fill, (char *) p->data + slot*p->nb[2], t.offs + expert*t.w->nb[2], t.w->nb[2], gu ? gate_chunk : 0);
        io->set_urgent(false);
        io->set_gate(nullptr);
        if (L.rp[ti] && !L.pre[ti]) {
            repacks.push_back({ p, (uint8_t *) p->data + slot*p->nb[2] });
        }
        if (L.pool_scale[ti]) {
            ((float *) L.pool_scale[ti]->data)[slot] = t.scale[expert];
        }
    }
    L.slot_of[expert]  = slot;
    L.expert_of[slot]  = expert;
}

void moe_flash_engine::trace_rows(uint32_t il, const ggml_tensor * ids, const ggml_tensor * weights) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && weights->type == GGML_TYPE_F32);

    const int64_t n_used = ids->ne[0];
    const int64_t n_rows = ids->ne[1];

    // weights are [1, n_used, n_rows] (as built by build_moe_ffn) or [n_used, n_rows]
    const bool   w3d     = weights->ne[0] == 1;
    const size_t w_nb_j  = w3d ? weights->nb[1] : weights->nb[0];
    const size_t w_nb_r  = w3d ? weights->nb[2] : weights->nb[1];
    GGML_ASSERT((w3d ? weights->ne[1] : weights->ne[0]) == n_used);

    // The last layer of most models only computes the rows that produce output
    // (inp_out_ids), so its rows are the ubatch's output rows, not all rows.
    const bool all_rows = n_rows == (int64_t) pos.size();
    GGML_ASSERT(all_rows || n_rows == (int64_t) out_rows.size());

    std::vector<int32_t> id_row(n_used);
    std::vector<float>   w_row (n_used);

    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::memcpy(&id_row[j], (const char *) ids->data     + j*ids->nb[0] + r*ids->nb[1], sizeof(int32_t));
            std::memcpy(&w_row[j],  (const char *) weights->data + j*w_nb_j     + r*w_nb_r,     sizeof(float));
        }
        const uint32_t row = all_rows ? (uint32_t) r : (uint32_t) out_rows[r];

        moe_trace_record_head head = {};
        head.ubatch = ubatch;
        head.row    = row;
        head.n_rows = (uint32_t) pos.size();
        head.pos    = pos[row];
        head.layer  = il;
        trace->write(head, id_row.data(), w_row.data(), (uint32_t) n_used);
    }
}

void moe_flash_engine::build_la_routers(const std::vector<const ggml_tensor *> & routers) {
    std::vector<int> want;
    for (size_t il = 0; il < routers.size(); ++il) {
        const ggml_tensor * r = routers[il];
        if (r && r->type == GGML_TYPE_F32 && r->data && ggml_n_dims(r) == 2 && r->ne[0] % 32 == 0 && ggml_is_contiguous(r)) {
            want.push_back((int) il);
        }
    }
    if (want.empty()) {
        return;
    }
    ggml_init_params ip = { want.size() * ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    la_ctx = ggml_init(ip);
    la_router.assign(routers.size(), nullptr);
    for (int il : want) {
        la_router[il] = ggml_new_tensor_2d(la_ctx, GGML_TYPE_Q8_0, routers[il]->ne[0], routers[il]->ne[1]);
        ggml_format_name(la_router[il], "moe_flash.la_router-%d", il);
    }
    la_buf = ggml_backend_alloc_ctx_tensors_from_buft(la_ctx, ggml_backend_cpu_buffer_type());
    if (!la_buf) {
        la_router.clear();
        return;
    }
    ggml_backend_buffer_set_usage(la_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int il : want) {
        const ggml_tensor * r = routers[il];
        std::vector<uint8_t> q(ggml_nbytes(la_router[il]));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, (const float *) r->data, q.data(), 0, r->ne[1], r->ne[0], nullptr);
        ggml_backend_tensor_set(la_router[il], q.data(), 0, q.size());
    }
}

bool moe_flash_engine::wants_late(int il, int64_t n_rows) const {
    if (gpu_rows(n_rows)) {
        return false;
    }
    return late > 0 && il >= 0 && il + 1 < (int) layers.size() && !layers[il].pool.empty() && !layers[il + 1].pool.empty();
}

ggml_tensor * moe_flash_engine::build_late(ggml_context * ctx, ggml_tensor * next_logits, int il_next) {
    return ggml_map_custom1(ctx, next_logits, late_op, 1, &layers[il_next]);
}

void moe_flash_engine::late_op(ggml_tensor * dst, const ggml_tensor * next_logits, int ith, int nth, void * userdata) {
    (void) dst;
    (void) nth;
    if (ith != 0) {
        return;
    }
    layer & N = *static_cast<layer *>(userdata);
    if (N.staged || N.hf == false) {
        // only with hits first (the late reads land while the matmuls already run) and never with the staging copy
        return;
    }
    N.engine->prefetch(N, next_logits, N.engine->late, true);
}
