// moe-gpupack: builds, stamps and checks the GPU-layout expert file the engine's GPU staging reads
// (format: tools/moe-gpu-bench/moe-gpu-layout.h; integrity block: engine/moe-flash/moe-gpu-stage-file.h). CPU only.
//
//   moe-gpupack pack  --model PLAIN.gguf --out FILE [--threads N]
//       converts every MoE layer's merged gate_up and down expert tensors (Q4_0) of a GGUF in the PLAIN layout
//       (not one converted by tools/moe-repack) and writes FILE with an integrity block, full hash included.
//       Gemma 4 26B: 12.85 GB, about as long as reading 13 GB and writing 12.85 GB takes.
//   moe-gpupack stamp --model GGUF --file FILE [--full]
//       adds (or rewrites) the integrity block of an existing FILE in place: 4 KiB at the start of the file are
//       written, no region moves. GGUF may be the plain or the prepacked file of the same model. --full reads the
//       whole FILE once and stores the hash of every region byte. Trust: stamp says "this file belongs to this
//       model as it is now"; it cannot tell whether the file was converted correctly (check --deep can).
//   moe-gpupack check --model GGUF --file FILE [--full] [--deep]
//       the check the engine runs at open (exit 0 = ok, 3 = no integrity block, 1 = refused).
//       --full: also the hash of every region byte. --deep: converts the GGUF's experts again and compares every
//       byte (GGUF must be plain).
//   moe-gpupack selftest DIR
//       writes a small synthetic GGUF into DIR and runs pack / check / stamp on it and on damaged copies
//       (scripts/test-engine.sh).

#include "moe-gpu-stage-file.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mgl = moe_gpu_layout;

struct src_tensor {
    int64_t  id = -1;
    int64_t  ne[3] = { 0, 0, 0 };
    uint64_t off = 0, size = 0;
};

struct src_layer {
    uint32_t   layer = 0;
    src_tensor gu, dn;
    int64_t    scale_id = -1;
    uint64_t   scale_off = 0, scale_size = 0;
};

static bool find_layers(const gguf_context * g, std::vector<src_layer> & out, std::string & err) {
    const uint64_t base = gguf_get_data_offset(g);
    for (uint32_t il = 0; il < 4096; ++il) {
        char name[128];
        src_layer L;
        L.layer = il;
        bool have = true;
        for (int k = 0; k < 2; ++k) {
            snprintf(name, sizeof(name), "blk.%u.%s.weight", il, k == 0 ? "ffn_gate_up_exps" : "ffn_down_exps");
            const int64_t id = gguf_find_tensor(g, name);
            if (id < 0) {
                have = false;
                break;
            }
            src_tensor & t = k == 0 ? L.gu : L.dn;
            t.id = id;
            const int64_t * ne = gguf_get_tensor_ne(g, id);
            for (int d = 0; d < 3; ++d) {
                t.ne[d] = ne[d];
            }
            t.off  = base + gguf_get_tensor_offset(g, id);
            t.size = gguf_get_tensor_size(g, id);
            if (gguf_get_tensor_type(g, id) != GGML_TYPE_Q4_0 || t.ne[0] % 32 != 0 || t.size != (uint64_t) (t.ne[0] / 32) * 18 * t.ne[1] * t.ne[2]) {
                err = std::string(name) + " is not a Q4_0 tensor with rows of whole blocks";
                return false;
            }
        }
        if (!have) {
            continue;
        }
        snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.scale", il);
        L.scale_id = gguf_find_tensor(g, name);
        if (L.scale_id >= 0) {
            L.scale_off  = base + gguf_get_tensor_offset(g, L.scale_id);
            L.scale_size = gguf_get_tensor_size(g, L.scale_id);
            if (gguf_get_tensor_type(g, L.scale_id) != GGML_TYPE_F32 || L.scale_size > mgl::ALIGN) {
                err = std::string(name) + " is not a small F32 tensor";
                return false;
            }
        }
        if (!out.empty()) {
            const src_layer & F = out[0];
            if (memcmp(F.gu.ne, L.gu.ne, sizeof(F.gu.ne)) != 0 || memcmp(F.dn.ne, L.dn.ne, sizeof(F.dn.ne)) != 0) {
                err = "the MoE layers do not have one shape";
                return false;
            }
        }
        out.push_back(L);
    }
    if (out.empty()) {
        err = "no blk.N.ffn_gate_up_exps.weight / ffn_down_exps.weight tensors (merged gate_up layout) in the model";
        return false;
    }
    const src_layer & F = out[0];
    if (F.gu.ne[2] != F.dn.ne[2] || F.gu.ne[0] != F.dn.ne[1] || F.gu.ne[1] != 2 * F.dn.ne[0]) {
        err = "unexpected expert shapes (gate_up [n_embd, 2 n_ff, n_expert], down [n_ff, n_embd, n_expert])";
        return false;
    }
    return true;
}

static bool pwrite_all(int fd, const void * src, size_t n, uint64_t off) {
    const uint8_t * p = (const uint8_t *) src;
    while (n > 0) {
        const ssize_t r = pwrite(fd, p, n, (off_t) off);
        if (r <= 0) {
            return false;
        }
        p += r; n -= (size_t) r; off += (uint64_t) r;
    }
    return true;
}

struct opened {
    gguf_context * g = nullptr;
    int fd = -1;
    bool plain = true;
    ~opened() {
        if (g) { gguf_free(g); }
        if (fd >= 0) { close(fd); }
    }
    bool open_model(const std::string & path) {
        gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        g  = gguf_init_from_file(path.c_str(), gp);
        fd = open(path.c_str(), O_RDONLY);
        if (!g || fd < 0) {
            fprintf(stderr, "error: cannot read %s\n", path.c_str());
            return false;
        }
        plain = gguf_find_key(g, "moe_flash.expert_layout") < 0;
        return true;
    }
};

// the regions of one layer, converted from the model file
static bool convert_layer(int mfd, const src_layer & L, int threads, std::vector<uint8_t> img[5], std::vector<uint8_t> & src) {
    const src_tensor * T[2] = { &L.gu, &L.dn };
    for (int k = 0; k < 2; ++k) {
        src.resize(T[k]->size);
        if (!mgl::pread_all(mfd, src.data(), src.size(), T[k]->off)) {
            return false;
        }
        img[2 * k].assign(mgl::d_bytes(T[k]->ne[0], T[k]->ne[1], T[k]->ne[2]), 0);
        img[2 * k + 1].assign(mgl::q_bytes(T[k]->ne[0], T[k]->ne[1], T[k]->ne[2]), 0);
        mgl::convert_mt(src.data(), T[k]->ne[0], T[k]->ne[1], T[k]->ne[2], img[2 * k].data(), img[2 * k + 1].data(), threads);
    }
    img[4].assign(L.scale_size, 0);
    return L.scale_size == 0 || mgl::pread_all(mfd, img[4].data(), L.scale_size, L.scale_off);
}

// computes and writes the integrity block of file fd (header h, table tab); full: with the hash of every region byte
// (full_known: that hash is known already)
static bool write_sum(int fd, mgl::file_header & h, const std::vector<mgl::layer_entry> & tab, const opened & M, bool full, const uint64_t * full_known) {
    const uint64_t off = sizeof(h) + tab.size() * sizeof(mgl::layer_entry);
    if (off + sizeof(mgl::sum_block) > h.header_bytes) {
        fprintf(stderr, "error: no room for the integrity block in the header (%u bytes)\n", h.header_bytes);
        return false;
    }
    mgl::sum_block b{};
    memcpy(b.magic, mgl::SUM_MAGIC, 8);
    b.version    = mgl::SUM_VERSION;
    b.table_hash = mgl::table_hash(h, tab);
    std::string err;
    if (!mgl::model_hashes(M.g, M.fd, tab, &b.model_hash, M.plain ? &b.src_sample_hash : nullptr, &err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return false;
    }
    if (M.plain) {
        b.flags |= mgl::SUM_FLAG_SRC;
    }
    if (!mgl::file_sample_hash(fd, tab, &b.sample_hash)) {
        fprintf(stderr, "error: cannot read the regions\n");
        return false;
    }
    if (full_known) {
        b.full_hash = *full_known;
        b.flags |= mgl::SUM_FLAG_FULL;
    } else if (full) {
        if (!mgl::file_full_hash(fd, tab, &b.full_hash)) {
            fprintf(stderr, "error: cannot read the regions\n");
            return false;
        }
        b.flags |= mgl::SUM_FLAG_FULL;
    }
    b.block_hash = mgl::block_hash(b);
    h.reserved   = off;
    if (!pwrite_all(fd, &b, sizeof(b), off) || !pwrite_all(fd, &h, sizeof(h), 0) || fsync(fd) != 0) {
        fprintf(stderr, "error: cannot write the header: %s\n", strerror(errno));
        return false;
    }
    printf("integrity block written: model_hash=%016llx sample_hash=%016llx full_hash=%s src_sample_hash=%s\n",
           (unsigned long long) b.model_hash, (unsigned long long) b.sample_hash,
           (b.flags & mgl::SUM_FLAG_FULL) ? "yes" : "no", (b.flags & mgl::SUM_FLAG_SRC) ? "yes" : "no (model file is prepacked)");
    return true;
}

static int cmd_pack(const std::string & model, const std::string & out, int threads) {
    opened M;
    if (!M.open_model(model)) {
        return 1;
    }
    if (!M.plain) {
        fprintf(stderr, "error: %s stores its experts repacked (tools/moe-repack); pack needs the plain file\n", model.c_str());
        return 1;
    }
    std::vector<src_layer> layers;
    std::string err;
    if (!find_layers(M.g, layers, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const int fd = open(out.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "error: cannot create %s: %s\n", out.c_str(), strerror(errno));
        return 1;
    }
    mgl::file_header h{};
    memcpy(h.magic, mgl::MAGIC, 8);
    h.version      = mgl::VERSION;
    h.header_bytes = (uint32_t) mgl::pad(sizeof(h) + layers.size() * sizeof(mgl::layer_entry) + sizeof(mgl::sum_block));
    h.align        = mgl::ALIGN;
    h.n_layers     = (uint32_t) layers.size();
    h.n_expert     = (uint32_t) layers[0].gu.ne[2];
    h.n_embd       = (uint32_t) layers[0].gu.ne[0];
    h.n_ff         = (uint32_t) layers[0].dn.ne[0];
    h.src_type     = (uint32_t) GGML_TYPE_Q4_0;
    std::vector<mgl::layer_entry> tab;
    std::vector<uint8_t> img[5], src, zeros(mgl::ALIGN, 0);
    uint64_t off = h.header_bytes;
    mgl::hash64 full;
    for (const src_layer & L : layers) {
        if (!convert_layer(M.fd, L, threads, img, src)) {
            fprintf(stderr, "error: cannot read layer %u\n", L.layer);
            return 1;
        }
        mgl::layer_entry e{};
        e.layer = L.layer;
        e.flags = L.scale_size ? 1 : 0;
        const uint64_t start = off;
        for (int i = 0; i < mgl::N_REGIONS; ++i) {
            e.off[i]  = off;
            e.size[i] = img[i].size();
            const size_t padn = mgl::pad(img[i].size()) - img[i].size();
            if (!pwrite_all(fd, img[i].data(), img[i].size(), off) || !pwrite_all(fd, zeros.data(), padn, off + img[i].size())) {
                fprintf(stderr, "error: write failed: %s\n", strerror(errno));
                return 1;
            }
            // chunks of 8 MiB as file_full_hash() reads them (the running hash depends on where a chunk ends
            // only when the chunk is not a multiple of 8 bytes)
            for (size_t o = 0; o < img[i].size(); o += 8u << 20) {
                full.add(img[i].data() + o, std::min<size_t>(8u << 20, img[i].size() - o));
            }
            off += mgl::pad(img[i].size());
        }
        if (tab.empty()) {
            h.layer_bytes = off - start;
        }
        tab.push_back(e);
        printf("layer %u packed (%.1f MB)\n", L.layer, (off - start) / 1e6);
        fflush(stdout);
    }
    h.file_bytes = off;
    std::vector<uint8_t> head(h.header_bytes, 0);
    memcpy(head.data(), &h, sizeof(h));
    memcpy(head.data() + sizeof(h), tab.data(), tab.size() * sizeof(mgl::layer_entry));
    if (!pwrite_all(fd, head.data(), head.size(), 0)) {
        fprintf(stderr, "error: write failed: %s\n", strerror(errno));
        return 1;
    }
    const uint64_t fh = full.done();
    const bool ok = write_sum(fd, h, tab, M, true, &fh);
    close(fd);
    if (ok) {
        printf("packed %zu layers, %llu bytes: %s\n", layers.size(), (unsigned long long) off, out.c_str());
    }
    return ok ? 0 : 1;
}

static int cmd_stamp(const std::string & model, const std::string & file, bool full) {
    opened M;
    if (!M.open_model(model)) {
        return 1;
    }
    const int fd = open(file.c_str(), O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open %s for writing: %s\n", file.c_str(), strerror(errno));
        return 1;
    }
    mgl::file_header h;
    std::vector<mgl::layer_entry> tab;
    mgl::sum_block old;
    bool has = false;
    struct stat st;
    if (!mgl::read_header(fd, &h, &tab, &old, &has) || fstat(fd, &st) != 0 || (uint64_t) st.st_size != h.file_bytes) {
        fprintf(stderr, "error: %s is not a whole GPU-layout expert file (MOEGPUX1)\n", file.c_str());
        close(fd);
        return 1;
    }
    // shapes against the model, before the file is declared to belong to it
    std::vector<src_layer> layers;
    std::string err;
    if (!find_layers(M.g, layers, err)) {
        if (M.plain) {
            fprintf(stderr, "error: %s\n", err.c_str());
            close(fd);
            return 1;
        }
        layers.clear(); // a prepacked file keeps names, types and sizes; find_layers() accepts it as well
    }
    if (!layers.empty() && (h.n_expert != (uint32_t) layers[0].gu.ne[2] || h.n_embd != (uint32_t) layers[0].gu.ne[0] || h.n_ff != (uint32_t) layers[0].dn.ne[0] ||
            h.n_layers != layers.size())) {
        fprintf(stderr, "error: %s has other shapes or another number of MoE layers than %s\n", file.c_str(), model.c_str());
        close(fd);
        return 1;
    }
    if (has) {
        printf("replacing the integrity block (old model_hash=%016llx)\n", (unsigned long long) old.model_hash);
    }
    const bool ok = write_sum(fd, h, tab, M, full, nullptr);
    close(fd);
    return ok ? 0 : 1;
}

static int cmd_check(const std::string & model, const std::string & file, bool full, bool deep, int threads) {
    std::string err;
    const mgl::stage_check c = mgl::moe_gpu_stage_check(file, model, &err);
    if (c == mgl::STAGE_BAD) {
        printf("check: REFUSED: %s\n", err.c_str());
        return 1;
    }
    if (c == mgl::STAGE_NO_SUM) {
        printf("check: no integrity block (moe-gpupack stamp)\n");
        if (!deep) {
            return 3;
        }
    } else {
        printf("check: ok (header, model hash, sampled pages)\n");
    }
    const int fd = open(file.c_str(), O_RDONLY);
    mgl::file_header h;
    std::vector<mgl::layer_entry> tab;
    mgl::sum_block sum;
    bool has = false;
    if (fd < 0 || !mgl::read_header(fd, &h, &tab, &sum, &has)) {
        return 1;
    }
    int rc = c == mgl::STAGE_NO_SUM ? 3 : 0;
    if (full) {
        uint64_t v = 0;
        if (!has || !(sum.flags & mgl::SUM_FLAG_FULL)) {
            printf("check --full: the file carries no full hash (moe-gpupack stamp --full)\n");
            rc = 1;
        } else if (!mgl::file_full_hash(fd, tab, &v) || v != sum.full_hash) {
            printf("check --full: REFUSED: region data differs from the full hash\n");
            rc = 1;
        } else {
            printf("check --full: ok (every region byte)\n");
        }
    }
    if (deep) {
        opened M;
        std::vector<src_layer> layers;
        if (!M.open_model(model) || !M.plain || !find_layers(M.g, layers, err)) {
            printf("check --deep: needs the plain GGUF the file was packed from%s%s\n", err.empty() ? "" : ": ", err.c_str());
            close(fd);
            return 1;
        }
        std::vector<uint8_t> img[5], src, got;
        uint64_t n_diff = 0;
        for (const auto & e : tab) {
            const src_layer * L = nullptr;
            for (const auto & x : layers) {
                if (x.layer == e.layer) {
                    L = &x;
                }
            }
            if (!L || !convert_layer(M.fd, *L, threads, img, src)) {
                printf("check --deep: layer %u is not in the model\n", e.layer);
                close(fd);
                return 1;
            }
            for (int i = 0; i < mgl::N_REGIONS; ++i) {
                got.resize(e.size[i]);
                if (e.size[i] != img[i].size() || !mgl::pread_all(fd, got.data(), got.size(), e.off[i])) {
                    n_diff++;
                    continue;
                }
                n_diff += memcmp(got.data(), img[i].data(), got.size()) != 0;
            }
        }
        printf("check --deep: %llu of %zu regions differ from a fresh conversion\n", (unsigned long long) n_diff, tab.size() * mgl::N_REGIONS);
        rc = n_diff ? 1 : rc;
    }
    close(fd);
    return rc;
}

// ---- selftest: a synthetic model (2 MoE layers, 8 experts, n_embd 256, n_ff 128)
static bool write_synth(const std::string & path, unsigned seed, bool other_router, bool repacked_key) {
    ggml_init_params ip = { 16u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "synthetic");
    if (repacked_key) {
        gguf_set_val_str(g, "moe_flash.expert_layout", "q4_0:0000000000000000");
    }
    unsigned s = seed;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (uint8_t) (s >> 24); };
    for (int il = 0; il < 2; ++il) {
        char name[128];
        auto add = [&](const char * what, ggml_type type, int64_t a, int64_t b, int64_t c, bool flip) {
            ggml_tensor * t = c > 0 ? ggml_new_tensor_3d(ctx, type, a, b, c) : b > 0 ? ggml_new_tensor_2d(ctx, type, a, b) : ggml_new_tensor_1d(ctx, type, a);
            snprintf(name, sizeof(name), "blk.%d.%s", il, what);
            ggml_set_name(t, name);
            uint8_t * d = (uint8_t *) t->data;
            for (size_t i = 0; i < ggml_nbytes(t); ++i) {
                d[i] = rnd();
            }
            if (flip) {
                d[ggml_nbytes(t) / 2] ^= 1;
            }
            gguf_add_tensor(g, t);
        };
        add("ffn_gate_inp.weight", GGML_TYPE_F32, 256, 8, 0, other_router && il == 1);
        add("ffn_gate_up_exps.weight", GGML_TYPE_Q4_0, 256, 256, 8, repacked_key); // a repacked file holds other expert bytes
        add("ffn_down_exps.weight", GGML_TYPE_Q4_0, 128, 256, 8, false);
        add("ffn_down_exps.scale", GGML_TYPE_F32, 8, 0, 0, false);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

static bool copy_file(const std::string & a, const std::string & b, int64_t truncate_to = -1) {
    FILE * fa = fopen(a.c_str(), "rb");
    FILE * fb = fopen(b.c_str(), "wb");
    if (!fa || !fb) {
        return false;
    }
    std::vector<uint8_t> buf(1 << 20);
    int64_t done = 0;
    size_t n;
    while ((n = fread(buf.data(), 1, buf.size(), fa)) > 0) {
        if (truncate_to >= 0 && done + (int64_t) n > truncate_to) {
            n = (size_t) (truncate_to - done);
        }
        fwrite(buf.data(), 1, n, fb);
        done += (int64_t) n;
        if (truncate_to >= 0 && done >= truncate_to) {
            break;
        }
    }
    fclose(fa);
    fclose(fb);
    return true;
}

static bool poke(const std::string & path, uint64_t off, bool zero8 = false) {
    const int fd = open(path.c_str(), O_RDWR);
    uint8_t b[8] = { 0 };
    bool ok = fd >= 0 && pread(fd, b, 1, (off_t) off) == 1;
    if (zero8) {
        memset(b, 0, 8);
        ok = ok && pwrite(fd, b, 8, (off_t) off) == 8;
    } else {
        b[0] ^= 0x40;
        ok = ok && pwrite(fd, b, 1, (off_t) off) == 1;
    }
    if (fd >= 0) {
        close(fd);
    }
    return ok;
}

static int cmd_selftest(const std::string & dir) {
    int fails = 0;
    const std::string m = dir + "/synth.gguf", m2 = dir + "/synth-router.gguf", m3 = dir + "/synth-prepacked.gguf", f = dir + "/synth.gpux", c = dir + "/synth-copy.gpux";
    auto expect = [&](const char * what, int got, int want) {
        printf("selftest %-46s %s\n", what, got == want ? "ok" : "FAIL");
        fails += got != want;
    };
    auto chk = [&](const std::string & model, const std::string & file) {
        std::string e;
        const int r = (int) mgl::moe_gpu_stage_check(file, model, &e);
        if (r == mgl::STAGE_BAD) {
            printf("  (%s)\n", e.c_str());
        }
        return r;
    };
    if (!write_synth(m, 1, false, false) || !write_synth(m2, 1, true, false) || !write_synth(m3, 1, false, true)) {
        printf("selftest: cannot write the synthetic models into %s\n", dir.c_str());
        return 1;
    }
    expect("pack", cmd_pack(m, f, 2), 0);
    expect("check: packed file", chk(m, f), mgl::STAGE_OK);
    expect("check --full --deep", cmd_check(m, f, true, true, 2), 0);
    expect("check: prepacked GGUF of the same model", chk(m3, f), mgl::STAGE_OK);
    expect("check: GGUF with another router refused", chk(m2, f), mgl::STAGE_BAD);
    // geometry of the file for the damage tests
    mgl::file_header h;
    std::vector<mgl::layer_entry> tab;
    mgl::sum_block sum;
    bool has = false;
    {
        const int fd = open(f.c_str(), O_RDONLY);
        if (fd < 0 || !mgl::read_header(fd, &h, &tab, &sum, &has) || !has) {
            printf("selftest: cannot read the packed file back\n");
            return 1;
        }
        close(fd);
    }
    copy_file(f, c);
    poke(c, tab[1].off[1] + tab[1].size[1] - 5); // last page of a quant region: a sampled page
    expect("check: damaged region byte (sampled) refused", chk(m, c), mgl::STAGE_BAD);
    copy_file(f, c);
    poke(c, tab[0].off[1] + mgl::ALIGN + 7);     // second page of a 64-page region: not sampled, the full hash sees it
    expect("check: damaged byte outside the samples passes", chk(m, c), mgl::STAGE_OK);
    expect("check --full: that byte refused", cmd_check(m, c, true, false, 2), 1);
    expect("check --deep: that byte found", cmd_check(m, c, false, true, 2), 1);
    copy_file(f, c, (int64_t) h.file_bytes - mgl::ALIGN);
    expect("check: truncated file refused", chk(m, c), mgl::STAGE_BAD);
    copy_file(f, c);
    poke(c, sizeof(h) + offsetof(mgl::layer_entry, off) + 8); // layer table
    expect("check: damaged layer table refused", chk(m, c), mgl::STAGE_BAD);
    copy_file(f, c);
    poke(c, offsetof(mgl::file_header, reserved), true);       // a file from before the integrity block
    expect("check: file without a block reports that", chk(m, c), mgl::STAGE_NO_SUM);
    expect("stamp with the prepacked GGUF", cmd_stamp(m3, c, false), 0);
    expect("check: stamped file, plain GGUF", chk(m, c), mgl::STAGE_OK);
    expect("check: stamped file, other router refused", chk(m2, c), mgl::STAGE_BAD);
    expect("stamp --full with the plain GGUF", cmd_stamp(m, c, true), 0);
    expect("check --full: stamped file", cmd_check(m, c, true, false, 2), 0);
    for (const std::string & p : { m, m2, m3, f, c }) {
        remove(p.c_str());
    }
    printf(fails ? "moe-gpupack selftest: %d FAILED\n" : "moe-gpupack selftest: PASS%.0d\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char ** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    std::string model, file;
    bool full = false, deep = false;
    int threads = 6;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if      (a == "--model" && i + 1 < argc)   { model = argv[++i]; }
        else if ((a == "--file" || a == "--out") && i + 1 < argc) { file = argv[++i]; }
        else if (a == "--threads" && i + 1 < argc) { threads = atoi(argv[++i]); }
        else if (a == "--full")                    { full = true; }
        else if (a == "--deep")                    { deep = true; }
        else if (cmd == "selftest" && file.empty()) { file = a; }
        else {
            fprintf(stderr, "error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (cmd == "selftest" && !file.empty()) {
        return cmd_selftest(file);
    }
    if (model.empty() || file.empty() || (cmd != "pack" && cmd != "stamp" && cmd != "check")) {
        fprintf(stderr, "usage: moe-gpupack pack  --model PLAIN.gguf --out FILE [--threads N]\n"
                        "       moe-gpupack stamp --model GGUF --file FILE [--full]\n"
                        "       moe-gpupack check --model GGUF --file FILE [--full] [--deep]\n"
                        "       moe-gpupack selftest DIR\n");
        return 2;
    }
    if (cmd == "pack") {
        return cmd_pack(model, file, threads);
    }
    if (cmd == "stamp") {
        return cmd_stamp(model, file, full);
    }
    return cmd_check(model, file, full, deep, threads);
}
