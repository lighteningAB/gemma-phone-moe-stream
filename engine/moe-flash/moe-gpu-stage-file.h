// Integrity block of a GPU-layout expert file (format "MOEGPUX1", tools/moe-gpu-bench/moe-gpu-layout.h), and the
// check the engine runs when it opens the file. Header only; needs gguf.h (ggml), no GPU.
//
// The block is optional and lives in the zero padding of the file's header page(s), after the layer table:
// file_header::reserved = its file offset (0 = the file has none). So an existing file is stamped in place
// (tools/moe-gpupack stamp), its regions do not move.
//
//   sum_block (64 bytes, little-endian):
//     magic "MOEGSUM1", version 1, flags
//     table_hash       file_header (with reserved = 0) + the layer table
//     model_hash       what binds the file to a GGUF, whatever layout that GGUF stores its experts in:
//                      for each layer of the table, in table order: name, type and shape of
//                      blk.N.ffn_gate_up_exps.weight and blk.N.ffn_down_exps.weight, then name, type, shape and
//                      DATA of every other tensor named blk.N.ffn_gate_inp* (the router) and of
//                      blk.N.ffn_down_exps.scale. tools/moe-repack does not touch these, so a plain and a
//                      prepacked GGUF of one model give one model_hash.
//     sample_hash      SUM_SAMPLES pages of 4,096 bytes of every region of this file (first, last, evenly between)
//     full_hash        every region byte of this file, in table order (flag FULL; checked by `moe-gpupack check --full`)
//     src_sample_hash  SUM_SAMPLES pages of each expert tensor of the GGUF the file was packed from (flag SRC;
//                      compared at open only when the GGUF in use stores its experts in the plain layout)
//     block_hash       the 56 bytes before it
//
// At open (moe_gpu_stage_check): table_hash, model_hash, sample_hash, and src_sample_hash when it applies: about
// 5 MB of 4 KiB reads from the expert file and the routers (26B: 43 MB) from the model file. Not cryptographic:
// the hash guards against a wrong, truncated, stale or damaged file, not against an attacker.
// Not covered at open: a damaged region byte outside the sampled pages (full_hash covers it, offline), and a GGUF
// with the same routers and shapes but other expert bytes when it is prepacked (src_sample_hash needs the plain layout).
#pragma once

#include "../../tools/moe-gpu-bench/moe-gpu-layout.h"

#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace moe_gpu_layout {

static const char     SUM_MAGIC[8] = { 'M', 'O', 'E', 'G', 'S', 'U', 'M', '1' };
static const uint32_t SUM_VERSION  = 1;
static const int      SUM_SAMPLES  = 8;
enum : uint32_t { SUM_FLAG_FULL = 1, SUM_FLAG_SRC = 2 };

struct sum_block {          // 64 bytes
    char     magic[8];      // "MOEGSUM1"
    uint32_t version;       // 1
    uint32_t flags;         // SUM_FLAG_*
    uint64_t table_hash;
    uint64_t model_hash;
    uint64_t sample_hash;
    uint64_t full_hash;     // valid with SUM_FLAG_FULL
    uint64_t src_sample_hash; // valid with SUM_FLAG_SRC
    uint64_t block_hash;
};
static_assert(sizeof(sum_block) == 64, "sum_block");

// 64-bit running hash, 8 bytes per step (xxHash64's round on one lane, then its avalanche). Streams give the same
// value however the bytes are chunked, as long as every chunk but the last is a multiple of 8 bytes.
struct hash64 {
    uint64_t h = 0x9E3779B185EBCA87ull;
    uint64_t n = 0;
    static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    void add(const void * p, size_t len) {
        const uint8_t * b = (const uint8_t *) p;
        n += len;
        for (; len >= 8; len -= 8, b += 8) {
            uint64_t w;
            memcpy(&w, b, 8);
            h = rotl(h + w * 0xC2B2AE3D27D4EB4Full, 31) * 0x9E3779B185EBCA87ull;
        }
        if (len) {
            uint64_t w = 0;
            memcpy(&w, b, len);
            h = rotl(h + w * 0xC2B2AE3D27D4EB4Full, 31) * 0x9E3779B185EBCA87ull;
        }
    }
    void add_u64(uint64_t v) { add(&v, 8); }
    void add_str(const char * s) { add_u64(strlen(s)); add(s, strlen(s)); }
    uint64_t done() const {
        uint64_t x = h + n;
        x ^= x >> 33; x *= 0xC2B2AE3D27D4EB4Full;
        x ^= x >> 29; x *= 0x165667B19E3779F9ull;
        x ^= x >> 32;
        return x;
    }
};

inline bool pread_all(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * p = (uint8_t *) dst;
    while (n > 0) {
        const ssize_t r = pread(fd, p, n, (off_t) off);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        p += r; n -= (size_t) r; off += (uint64_t) r;
    }
    return true;
}

// SUM_SAMPLES pages of [off, off + size): the first, the last (partial pages hashed as they are), evenly between
inline bool hash_samples(int fd, uint64_t off, uint64_t size, hash64 & H) {
    if (size == 0) {
        return true;
    }
    const uint64_t pages = (size + ALIGN - 1) / ALIGN;
    uint8_t buf[ALIGN];
    for (int i = 0; i < SUM_SAMPLES; ++i) {
        const uint64_t pg = pages <= 1 ? 0 : (uint64_t) i * (pages - 1) / (SUM_SAMPLES - 1);
        const uint64_t o  = pg * ALIGN;
        const size_t   n  = (size_t) std::min<uint64_t>(ALIGN, size - o);
        if (!pread_all(fd, buf, n, off + o)) {
            return false;
        }
        H.add_u64(o);
        H.add(buf, n);
    }
    return true;
}

inline uint64_t table_hash(file_header h, const std::vector<layer_entry> & tab) {
    h.reserved = 0;
    hash64 H;
    H.add(&h, sizeof(h));
    H.add(tab.data(), tab.size() * sizeof(layer_entry));
    return H.done();
}

inline uint64_t block_hash(const sum_block & b) {
    hash64 H;
    H.add(&b, offsetof(sum_block, block_hash));
    return H.done();
}

// the regions of this file, sampled
inline bool file_sample_hash(int fd, const std::vector<layer_entry> & tab, uint64_t * out) {
    hash64 H;
    for (const auto & e : tab) {
        for (int i = 0; i < N_REGIONS; ++i) {
            if (!hash_samples(fd, e.off[i], e.size[i], H)) {
                return false;
            }
        }
    }
    *out = H.done();
    return true;
}

// every region byte of this file (slow: the whole file is read)
inline bool file_full_hash(int fd, const std::vector<layer_entry> & tab, uint64_t * out) {
    hash64 H;
    std::vector<uint8_t> buf(8u << 20);
    for (const auto & e : tab) {
        for (int i = 0; i < N_REGIONS; ++i) {
            for (uint64_t o = 0; o < e.size[i]; o += buf.size()) {
                const size_t n = (size_t) std::min<uint64_t>(buf.size(), e.size[i] - o);
                if (!pread_all(fd, buf.data(), n, e.off[i] + o)) {
                    return false;
                }
                H.add(buf.data(), n);
            }
        }
    }
    *out = H.done();
    return true;
}

// model_hash and src_sample_hash from a GGUF (g: its header, fd: the file). plain: the file stores its experts in
// the plain layout (no moe_flash.expert_layout key), else *src is left alone.
inline bool model_hashes(const gguf_context * g, int fd, const std::vector<layer_entry> & tab, uint64_t * model, uint64_t * src, std::string * err) {
    hash64 M, S;
    const uint64_t base = gguf_get_data_offset(g);
    const int64_t  n_t  = gguf_get_n_tensors(g);
    auto meta = [&](hash64 & H, int64_t id) {
        H.add_str(gguf_get_tensor_name(g, id));
        H.add_u64((uint64_t) gguf_get_tensor_type(g, id));
        const int64_t * ne = gguf_get_tensor_ne(g, id);
        for (int d = 0; d < 4; ++d) {
            H.add_u64((uint64_t) ne[d]);
        }
    };
    std::vector<uint8_t> buf;
    for (const auto & e : tab) {
        char name[128];
        for (const char * what : { "ffn_gate_up_exps", "ffn_down_exps" }) {
            snprintf(name, sizeof(name), "blk.%u.%s.weight", e.layer, what);
            const int64_t id = gguf_find_tensor(g, name);
            if (id < 0) {
                if (err) { *err = std::string("the model has no tensor ") + name; }
                return false;
            }
            meta(M, id);
            if (src && !hash_samples(fd, base + gguf_get_tensor_offset(g, id), gguf_get_tensor_size(g, id), S)) {
                if (err) { *err = std::string("cannot read ") + name; }
                return false;
            }
        }
        char pfx[64], scl[64];
        snprintf(pfx, sizeof(pfx), "blk.%u.ffn_gate_inp", e.layer);
        snprintf(scl, sizeof(scl), "blk.%u.ffn_down_exps.scale", e.layer);
        for (int64_t id = 0; id < n_t; ++id) {
            const char * nm = gguf_get_tensor_name(g, id);
            if (strncmp(nm, pfx, strlen(pfx)) != 0 && strcmp(nm, scl) != 0) {
                continue;
            }
            meta(M, id);
            buf.resize(gguf_get_tensor_size(g, id));
            if (!pread_all(fd, buf.data(), buf.size(), base + gguf_get_tensor_offset(g, id))) {
                if (err) { *err = std::string("cannot read ") + nm; }
                return false;
            }
            M.add(buf.data(), buf.size());
        }
    }
    *model = M.done();
    if (src) {
        *src = S.done();
    }
    return true;
}

// header, table and (if present) the integrity block of an open expert file. false: not a MOEGPUX1 file.
// *has_sum = the file carries a block whose own hash is right.
inline bool read_header(int fd, file_header * h, std::vector<layer_entry> * tab, sum_block * sum, bool * has_sum) {
    *has_sum = false;
    if (!pread_all(fd, h, sizeof(*h), 0) || memcmp(h->magic, MAGIC, 8) != 0 || h->version != VERSION || h->align != ALIGN ||
            h->n_layers == 0 || h->n_layers >= 4096) {
        return false;
    }
    tab->resize(h->n_layers);
    if (!pread_all(fd, tab->data(), tab->size() * sizeof(layer_entry), sizeof(*h))) {
        return false;
    }
    const uint64_t min_off = sizeof(*h) + tab->size() * sizeof(layer_entry);
    if (h->reserved >= min_off && h->reserved + sizeof(sum_block) <= h->header_bytes && pread_all(fd, sum, sizeof(*sum), h->reserved)) {
        *has_sum = memcmp(sum->magic, SUM_MAGIC, 8) == 0 && sum->version == SUM_VERSION && sum->block_hash == block_hash(*sum);
    }
    return true;
}

enum stage_check { STAGE_OK = 0, STAGE_NO_SUM = 1, STAGE_BAD = 2 };

// The open-time check of expert file `path` against GGUF `model_path`. STAGE_NO_SUM: a valid MOEGPUX1 file without
// an integrity block (nothing was compared). STAGE_BAD: *err says what does not match.
inline stage_check moe_gpu_stage_check(const std::string & path, const std::string & model_path, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) { *err = m; } return STAGE_BAD; };
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return fail("cannot open " + path + ": " + strerror(errno));
    }
    struct closer { int fd; ~closer() { if (fd >= 0) { close(fd); } } } c1{fd};
    file_header h;
    std::vector<layer_entry> tab;
    sum_block sum;
    bool has = false;
    if (!read_header(fd, &h, &tab, &sum, &has)) {
        return fail(path + " is not a GPU-layout expert file (MOEGPUX1)");
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t) st.st_size != h.file_bytes) {
        return fail(path + ": size is not the " + std::to_string(h.file_bytes) + " bytes of its header (truncated?)");
    }
    if (!has) {
        return STAGE_NO_SUM;
    }
    if (sum.table_hash != table_hash(h, tab)) {
        return fail(path + ": header or layer table damaged (table hash)");
    }
    uint64_t v = 0;
    if (!file_sample_hash(fd, tab, &v) || v != sum.sample_hash) {
        return fail(path + ": region data damaged (sample hash)");
    }
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(model_path.c_str(), gp);
    if (!g) {
        return fail("cannot read the GGUF header of " + model_path);
    }
    struct gfree { gguf_context * g; ~gfree() { gguf_free(g); } } c2{g};
    const int mfd = open(model_path.c_str(), O_RDONLY);
    if (mfd < 0) {
        return fail("cannot open " + model_path);
    }
    closer c3{mfd};
    const bool plain = gguf_find_key(g, "moe_flash.expert_layout") < 0;
    const bool src   = plain && (sum.flags & SUM_FLAG_SRC);
    uint64_t m = 0, s = 0;
    std::string e;
    if (!model_hashes(g, mfd, tab, &m, src ? &s : nullptr, &e)) {
        return fail(path + " does not belong to " + model_path + ": " + e);
    }
    if (m != sum.model_hash) {
        return fail(path + " was packed from another model than " + model_path + " (model hash)");
    }
    if (src && s != sum.src_sample_hash) {
        return fail(path + " was packed from other expert data than " + model_path + " holds (source sample hash)");
    }
    return STAGE_OK;
}

} // namespace moe_gpu_layout
