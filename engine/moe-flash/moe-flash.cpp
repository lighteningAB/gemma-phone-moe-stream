#include "moe-flash.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static constexpr size_t DIRECT_ALIGN = 4096;

moe_flash_engine::moe_flash_engine(const moe_flash_params & params, uint32_t n_expert, uint32_t n_expert_used,
                                   std::vector<std::vector<moe_flash_tensor>> in)
    : n_expert(n_expert), n_used(n_expert_used) {
    layers.resize(in.size());
    size_t slot_bytes  = 0; // one expert of every layer
    size_t max_tensor  = 0; // largest single read
    size_t n_tensors   = 0;
    for (uint32_t il = 0; il < in.size(); ++il) {
        layer & L  = layers[il];
        L.engine   = this;
        L.il       = il;
        L.tensors  = std::move(in[il]);
        for (const auto & t : L.tensors) {
            GGML_ASSERT(t.w->ne[2] == n_expert && t.w->ne[3] == 1 && ggml_is_contiguous(t.w));
            GGML_ASSERT(t.scale.empty() || t.scale.size() == n_expert);
            slot_bytes += t.w->nb[2];
            max_tensor  = std::max(max_tensor, (size_t) t.w->nb[2]);
            n_tensors  += t.scale.empty() ? 1 : 2;
        }
    }

    if (!params.trace_path.empty()) {
        trace = std::make_unique<moe_trace_writer>(params.trace_path, (uint32_t) layers.size(), n_expert, n_expert_used);
    }

    flash = !params.model_path.empty();
    if (!flash || params.pool_bytes == 0 || slot_bytes == 0) {
        return; // no pool: experts are read through the mmap
    }

    n_slot = (uint32_t) std::clamp<size_t>(params.pool_bytes / slot_bytes, 8, n_expert);

    direct = params.direct;
    int flags = O_RDONLY;
#if defined(O_DIRECT)
    if (direct) {
        flags |= O_DIRECT;
    }
#endif
    fd = open(params.model_path.c_str(), flags);
    if (fd < 0) {
        throw std::runtime_error("moe-flash: cannot open " + params.model_path + ": " + strerror(errno));
    }
#if defined(__APPLE__)
    if (direct && fcntl(fd, F_NOCACHE, 1) != 0) {
        throw std::runtime_error(std::string("moe-flash: F_NOCACHE failed: ") + strerror(errno));
    }
#endif
    if (direct) {
        // GGUF aligns tensors to 32 bytes, direct I/O needs 4096: read the enclosing aligned range and copy
        bounce_size = max_tensor + 2*DIRECT_ALIGN;
        if (posix_memalign((void **) &bounce, DIRECT_ALIGN, bounce_size) != 0) {
            throw std::runtime_error("moe-flash: cannot allocate the bounce buffer");
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc =*/ true };
    pool_ctx = ggml_init(ip);
    for (auto & L : layers) {
        for (uint32_t ti = 0; ti < L.tensors.size(); ++ti) {
            const ggml_tensor * w = L.tensors[ti].w;
            ggml_tensor * p = ggml_new_tensor_3d(pool_ctx, w->type, w->ne[0], w->ne[1], n_slot);
            ggml_format_name(p, "moe_flash.pool.%s", ggml_get_name(w));
            ggml_tensor * s = nullptr;
            if (!L.tensors[ti].scale.empty()) {
                s = ggml_new_tensor_1d(pool_ctx, GGML_TYPE_F32, n_slot);
                ggml_format_name(s, "moe_flash.pool_scale.%s", ggml_get_name(w));
            }
            L.pool.push_back(p);
            L.pool_scale.push_back(s);
            pooled[w] = { L.il, ti };
        }
        if (!L.tensors.empty()) {
            L.slot_of.assign(n_expert, -1);
            L.expert_of.assign(n_slot, -1);
            L.used_at.assign(n_slot, UINT32_MAX);
            L.policy = moe_flash_make_policy(params.policy, (int) n_slot, (int) n_expert);
            if (!L.policy) {
                throw std::runtime_error("moe-flash: unknown policy " + params.policy);
            }
        }
    }
    // plain CPU buffer, not CPU_REPACK: slots are filled straight from the file (see docs/design.md)
    pool_buf = ggml_backend_alloc_ctx_tensors_from_buft(pool_ctx, ggml_backend_cpu_buffer_type());
    if (!pool_buf) {
        throw std::runtime_error("moe-flash: cannot allocate the slot pool");
    }
}

moe_flash_engine::~moe_flash_engine() {
    if (flash) {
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
        fprintf(stderr, "metric: fallback_ubatches=%llu\n", (unsigned long long) st.fallback_ubatches);
        fprintf(stderr, "metric: n_slots_per_layer=%u\n",   n_slot);
    }
    if (pool_buf) {
        ggml_backend_buffer_free(pool_buf);
    }
    if (pool_ctx) {
        ggml_free(pool_ctx);
    }
    if (fd >= 0) {
        close(fd);
    }
    free(bounce);
}

bool moe_flash_engine::fits(int64_t n_rows) const {
    // conservative: assumes every row selects different experts
    return n_slot > 0 && (n_slot >= n_expert || n_rows * n_used <= n_slot);
}

void moe_flash_engine::begin_ubatch(uint32_t n_tokens, const int32_t * ubatch_pos, const int8_t * output) {
    if (trace) {
        trace->flush(); // previous ubatch is complete; keeps the file usable if the process is killed
    }
    if (fallback && n_slot > 0) {
        drop_mapped_experts(); // the previous ubatch faulted experts in through the mmap
    }
    ubatch++;
    fallback = !fits(n_tokens);
    st.fallback_ubatches += fallback;
    pos.assign(ubatch_pos, ubatch_pos + n_tokens);
    out_rows.clear();
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (output && output[i]) {
            out_rows.push_back((int32_t) i);
        }
    }
}

ggml_tensor * moe_flash_engine::build_route(ggml_context * ctx, int il, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor ** slots) {
    *slots = nullptr;
    if (il < 0 || il >= (int) layers.size()) {
        return ids;
    }
    layer & L = layers[il];
    // decided per graph from the row count only, so a reused graph stays valid
    const bool use_pool = !L.pool.empty() && fits(ids->ne[1]);
    if (!use_pool && !trace) {
        return ids;
    }
    // ggml_map_custom2 allocates a new contiguous I32 tensor shaped like ids (which is usually a
    // strided view of the argsort). Custom ops only run on the CPU backend; the scheduler copies
    // ids and weights to host memory first when the router ran on a GPU.
    ggml_tensor * out = ggml_map_custom2(ctx, ids, weights, route_op, 1, &L);
    if (use_pool) {
        *slots = out;
        return ids;
    }
    return out; // identity copy, for the trace
}

ggml_tensor * moe_flash_engine::pool_of(const ggml_tensor * w) const {
    const auto it = pooled.find(w);
    return it == pooled.end() ? nullptr : layers[it->second.first].pool[it->second.second];
}

ggml_tensor * moe_flash_engine::pool_scale_of(const ggml_tensor * w) const {
    const auto it = pooled.find(w);
    return it == pooled.end() ? nullptr : layers[it->second.first].pool_scale[it->second.second];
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
    if (!L.pool.empty() && E.fits(ids->ne[1])) {
        E.remap(L, ids, dst);
        return;
    }
    // identity: copy the strided ids into the contiguous output
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            std::memcpy((char *) dst->data + j*dst->nb[0] + r*dst->nb[1], (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1], sizeof(int32_t));
        }
    }
}

void moe_flash_engine::remap(layer & L, const ggml_tensor * ids, ggml_tensor * dst) {
    const bool decode = pos.size() == 1;
    // first protect every resident expert of this ubatch, so a miss cannot evict one that a later id needs
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            int32_t e;
            std::memcpy(&e, (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1], sizeof(e));
            GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);
            if (L.slot_of[e] >= 0) {
                L.used_at[L.slot_of[e]] = ubatch;
            }
        }
    }
    for (int64_t r = 0; r < ids->ne[1]; ++r) {
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            int32_t e;
            std::memcpy(&e, (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1], sizeof(e));
            GGML_ASSERT(e >= 0 && (uint32_t) e < n_expert);

            int32_t s = L.slot_of[e];
            if (s >= 0) {
                st.hits++;
                st.decode_hits += decode;
                L.policy->on_hit(s, ubatch);
            } else {
                st.misses++;
                st.decode_misses += decode;
                s = take_slot(L);
                fill_slot(L, s, e);
                L.policy->on_fill(s, e, ubatch);
            }
            L.used_at[s] = ubatch; // protects the slot until the next ubatch
            std::memcpy((char *) dst->data + j*dst->nb[0] + r*dst->nb[1], &s, sizeof(s));
        }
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
        evictable[s] = L.used_at[s] != ubatch;
    }
    const int v = L.policy->pick_victim(evictable.data());
    GGML_ASSERT(v >= 0 && (uint32_t) v < n_slot && evictable[v]);
    L.slot_of[L.expert_of[v]] = -1;
    L.expert_of[v] = -1;
    return v;
}

void moe_flash_engine::fill_slot(layer & L, int slot, int expert) {
    const int64_t t0 = ggml_time_us();
    for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
        const moe_flash_tensor & t = L.tensors[ti];
        ggml_tensor * p = L.pool[ti];
        GGML_ASSERT(p->nb[2] == t.w->nb[2]);
        read_exact((char *) p->data + slot*p->nb[2], t.offs + expert*t.w->nb[2], t.w->nb[2]);
        st.bytes_read += t.w->nb[2];
        if (L.pool_scale[ti]) {
            ((float *) L.pool_scale[ti]->data)[slot] = t.scale[expert];
        }
    }
    L.slot_of[expert]  = slot;
    L.expert_of[slot]  = expert;
    st.read_ms.push_back((ggml_time_us() - t0) / 1000.0f);
}

static void pread_all(int fd, uint8_t * dst, size_t size, size_t offs, size_t min_size) {
    size_t done = 0;
    while (done < size) {
        const ssize_t n = pread(fd, dst + done, size - done, (off_t) (offs + done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            GGML_ABORT("moe-flash: pread failed: %s", strerror(errno));
        }
        if (n == 0) {
            break; // end of file
        }
        done += (size_t) n;
    }
    if (done < min_size) {
        GGML_ABORT("moe-flash: short read at offset %zu", offs);
    }
}

void moe_flash_engine::read_exact(void * dst, size_t offs, size_t size) {
    if (!direct) {
        pread_all(fd, (uint8_t *) dst, size, offs, size);
#if defined(POSIX_FADV_DONTNEED)
        posix_fadvise(fd, (off_t) offs, (off_t) size, POSIX_FADV_DONTNEED); // the slot is the only copy we keep
#endif
        return;
    }
    const size_t beg = offs & ~(DIRECT_ALIGN - 1);
    const size_t end = (offs + size + DIRECT_ALIGN - 1) & ~(DIRECT_ALIGN - 1);
    GGML_ASSERT(end - beg <= bounce_size);
    // the aligned range may run past the end of the file; only [offs, offs + size) must be read
    pread_all(fd, bounce, end - beg, beg, offs + size - beg);
    std::memcpy(dst, bounce + (offs - beg), size);
}

void moe_flash_engine::drop_mapped_experts() {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    for (const auto & L : layers) {
        for (const auto & t : L.tensors) {
            const uintptr_t a = ((uintptr_t) t.w->data + page - 1) & ~(uintptr_t) (page - 1);
            const uintptr_t b = ((uintptr_t) t.w->data + ggml_nbytes(t.w)) & ~(uintptr_t) (page - 1);
            if (b > a) {
                posix_madvise((void *) a, b - a, POSIX_MADV_DONTNEED);
            }
        }
    }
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
