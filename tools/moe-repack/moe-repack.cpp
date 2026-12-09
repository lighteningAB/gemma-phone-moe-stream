// moe-repack: rewrite the routed-expert tensors of a GGUF file in the layout that the ggml CPU backend
// repacks them to on THIS CPU (e.g. Q4_0 -> 4 rows x 8 bytes interleaved with i8mm), so that the moe-flash
// engine reads an expert from flash ready to use.
//
//   moe-repack FILE.gguf           converts FILE in place
//   moe-repack --undo FILE.gguf    converts it back; the result is byte-identical to the file before
//   moe-repack --check FILE.gguf   says which state FILE is in and what would be converted; changes nothing
//
// A converted file carries the GGUF key moe_flash.expert_layout (MOE_FLASH_LAYOUT_KEY), which names the
// layout by a hash of what this CPU's repack does to a test pattern. The engine picks the mode from the key
// and refuses a file made for another layout; llama.cpp built with the engine refuses it without a slot pool.
// llama.cpp WITHOUT the engine does not know the key and would compute garbage from a converted file.
//
// The conversion is a permutation of bytes inside groups of 8 rows plus a fixed XOR (the tool measures both
// from the backend and converts only tensors where that holds, so every conversion can be undone). Tensor
// data keeps its size; the header grows by the key, so the data moves up by a few alignment units.
// Both directions work in place and need no extra disk space. While the tool runs the file has an invalid
// magic ("MOER"); if the tool is interrupted the file stays invalid and must be restored from a copy.
// The layout depends on the CPU features of the machine that runs the tool: run it on the device.

#include "moe-flash.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

static bool io_all(bool wr, int fd, uint8_t * p, size_t n, off_t offs) {
    size_t done = 0;
    while (done < n) {
        const ssize_t k = wr ? pwrite(fd, p + done, n - done, offs + (off_t) done) : pread(fd, p + done, n - done, offs + (off_t) done);
        if (k <= 0) {
            return false;
        }
        done += (size_t) k;
    }
    return true;
}

static void log_quiet(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

// The repack of one group of MOE_FLASH_REPACK_ROWS rows as a byte permutation and an XOR mask:
// repacked[j] = plain[src[j]] ^ mask[j]. ok = the backend's repack really is of that form for this row length.
struct layout {
    moe_flash_repack_probe probe = { nullptr, nullptr, nullptr };
    std::vector<uint32_t>  src;
    std::vector<uint8_t>   mask;
    bool                   ok = false;
};

static layout layout_measure(const ggml_tensor * w) {
    layout L;
    L.probe = moe_flash_repack_probe_init(w);
    const size_t n = (size_t) w->nb[1] * MOE_FLASH_REPACK_ROWS;
    const auto repacked = [&](std::vector<uint8_t> v) {
        moe_flash_repack_rows(L.probe.t, v.data(), 0, MOE_FLASH_REPACK_ROWS);
        return v;
    };
    L.mask = repacked(std::vector<uint8_t>(n, 0));
    L.src.assign(n, 0);
    std::vector<uint8_t> in(n);
    for (int k = 0; k < 4; ++k) { // the source index of every output byte, one base-256 digit per pass
        for (size_t i = 0; i < n; ++i) {
            in[i] = (uint8_t) (i >> (8 * k));
        }
        const std::vector<uint8_t> out = repacked(in);
        for (size_t j = 0; j < n; ++j) {
            L.src[j] |= (uint32_t) (uint8_t) (out[j] ^ L.mask[j]) << (8 * k);
        }
    }
    std::vector<uint8_t> seen(n, 0);
    for (size_t j = 0; j < n; ++j) {
        if (L.src[j] >= n || seen[L.src[j]]++) {
            return L; // not a permutation
        }
    }
    uint32_t x = 12345;
    for (int pass = 0; pass < 3; ++pass) { // and it must hold for arbitrary data
        for (uint8_t & b : in) {
            x = x * 1664525u + 1013904223u;
            b = (uint8_t) (x >> 24);
        }
        const std::vector<uint8_t> out = repacked(in);
        for (size_t j = 0; j < n; ++j) {
            if (out[j] != (uint8_t) (in[L.src[j]] ^ L.mask[j])) {
                return L;
            }
        }
    }
    L.ok = true;
    return L;
}

// rows: a whole number of groups, converted in place; tmp is scratch of one group
static void layout_apply(const layout & L, bool undo, uint8_t * data, int64_t n_groups, std::vector<uint8_t> & tmp) {
    const size_t n = L.src.size();
    tmp.resize(n);
    for (int64_t g = 0; g < n_groups; ++g) {
        uint8_t * p = data + (size_t) g * n;
        std::memcpy(tmp.data(), p, n);
        if (undo) {
            for (size_t j = 0; j < n; ++j) {
                p[L.src[j]] = tmp[j] ^ L.mask[j];
            }
        } else {
            for (size_t j = 0; j < n; ++j) {
                p[j] = tmp[L.src[j]] ^ L.mask[j];
            }
        }
    }
}

// moves [from, from + n) to [to, to + n) inside the file; the ranges may overlap
static bool move_range(int fd, off_t from, off_t to, size_t n) {
    const size_t step = 32u << 20;
    std::vector<uint8_t> buf(step);
    for (size_t done = 0; done < n;) {
        const size_t m = n - done < step ? n - done : step;
        const size_t a = to > from ? n - done - m : done; // moving up: last piece first
        if (!io_all(false, fd, buf.data(), m, from + (off_t) a) || !io_all(true, fd, buf.data(), m, to + (off_t) a)) {
            return false;
        }
        done += m;
    }
    return true;
}

static std::vector<uint8_t> meta_bytes(const gguf_context * g) {
    std::vector<uint8_t> v(gguf_get_meta_size(g));
    gguf_get_meta_data(g, v.data());
    return v;
}

int main(int argc, char ** argv) {
    ggml_log_set(log_quiet, nullptr); // the repack function logs every call at debug level
    const bool check = argc == 3 && strcmp(argv[1], "--check") == 0;
    const bool undo  = argc == 3 && strcmp(argv[1], "--undo") == 0;
    if (argc != 2 && !check && !undo) {
        fprintf(stderr, "usage: %s [--check | --undo] FILE.gguf   (works in place; keep a copy until it has finished)\n", argv[0]);
        return 2;
    }
    const char * path = argv[argc - 1];
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path, gp);
    if (!g) {
        fprintf(stderr, "cannot read %s (a file that starts with MOER was left by an interrupted moe-repack)\n", path);
        return 1;
    }
    const int fd = open(path, check ? O_RDONLY : O_RDWR);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        perror(path);
        return 1;
    }
    const size_t  data_offs = gguf_get_data_offset(g);
    const int64_t key       = gguf_find_key(g, MOE_FLASH_LAYOUT_KEY);
    const std::string in_file = key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_STRING ? gguf_get_val_str(g, key) : "";
    const bool converted = key >= 0;
    printf("state: %s%s\n", converted ? "converted, " : "plain", in_file.c_str());
    if (!check && converted != undo) {
        fprintf(stderr, undo ? "%s is not converted: nothing to undo\n" : "%s is already converted\n", path);
        return 1;
    }

    // the header must be one this code writes back byte for byte, or --undo could not restore the file
    {
        std::vector<uint8_t> want = meta_bytes(g), have(data_offs);
        if (want.size() != data_offs || !io_all(false, fd, have.data(), data_offs, 0) || want != have) {
            fprintf(stderr, "%s: the header is not in the form the GGUF writer produces; not touching it\n", path);
            return 1;
        }
    }

    struct job { std::string name; const ggml_tensor * w; size_t offs; const layout * L; };
    std::vector<job> jobs;
    std::map<std::pair<int, int64_t>, layout> layouts; // by type and row length
    std::map<int, std::string> ids;                    // types to list in the key
    size_t n_skip = 0, bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        if (name.find("_exps.weight") == std::string::npos) {
            continue;
        }
        const ggml_tensor * w = ggml_get_tensor(meta, name.c_str());
        const bool listed = w && !moe_flash_layout_find(in_file, w->type).empty();
        const char * why = nullptr;
        const layout * L = nullptr;
        if (!w || w->ne[2] <= 1) {
            why = "not a stack of experts";
        } else if (converted && !listed) {
            why = "stored plain";
        } else if (converted && moe_flash_layout_find(in_file, w->type) != moe_flash_layout_id(w->type)) {
            fprintf(stderr, "%s was converted for another CPU's layout (%s; here %s): undo it where it was made\n", path,
                    moe_flash_layout_find(in_file, w->type).c_str(), moe_flash_layout_id(w->type).c_str());
            return 1;
        } else if (!moe_flash_repackable(w)) {
            why = "no repacked layout on this CPU for this type and shape";
        } else {
            auto it = layouts.find({ (int) w->type, w->ne[0] });
            if (it == layouts.end()) {
                it = layouts.emplace(std::make_pair((int) w->type, w->ne[0]), layout_measure(w)).first;
            }
            if (!it->second.ok) {
                why = "its repack is not a byte permutation, so it could not be undone";
            } else {
                L = &it->second;
            }
        }
        if (!L) {
            n_skip++;
            printf("skip    %s (%s): %s\n", name.c_str(), w ? ggml_type_name(w->type) : "?", why);
            continue;
        }
        ids[(int) w->type] = moe_flash_layout_id(w->type);
        bytes += ggml_nbytes(w);
        jobs.push_back({ name, w, data_offs + gguf_get_tensor_offset(g, i), L });
        if (check) {
            printf("%s %s (%s, %zu bytes)\n", converted ? "stored repacked" : "convert", name.c_str(), ggml_type_name(w->type), ggml_nbytes(w));
        }
    }
    // a type is listed in the key as a whole: the engine takes every repackable tensor of a listed type as converted
    for (int64_t i = 0; !converted && i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        const ggml_tensor * w = ggml_get_tensor(meta, name.c_str());
        if (name.find("_exps.weight") != std::string::npos && w && ids.count((int) w->type) && moe_flash_repackable(w)) {
            bool found = false;
            for (const job & j : jobs) {
                found = found || j.w == w;
            }
            if (!found) {
                fprintf(stderr, "%s: only some %s expert tensors can be converted; not touching the file\n", path, ggml_type_name(w->type));
                return 1;
            }
        }
    }
    printf("metric: tensors_%s=%zu\nmetric: tensors_skipped=%zu\nmetric: bytes_converted=%zu\n",
            undo ? "restored" : "converted", jobs.size(), n_skip, bytes);
    if (check || jobs.empty()) {
        return 0;
    }

    // the new header and how far the tensor data moves (up for convert, down for undo)
    if (undo) {
        gguf_remove_key(g, MOE_FLASH_LAYOUT_KEY);
    } else {
        std::string value;
        for (const auto & id : ids) {
            value += (value.empty() ? "" : ",") + id.second;
        }
        gguf_set_val_str(g, MOE_FLASH_LAYOUT_KEY, value.c_str());
    }
    const std::vector<uint8_t> header = meta_bytes(g);
    const off_t  new_offs = (off_t) header.size();
    const size_t n_data   = (size_t) st.st_size - data_offs;

    uint8_t busy[4] = { 'M', 'O', 'E', 'R' };
    bool ok = io_all(true, fd, busy, 4, 0) && fsync(fd) == 0;
    if (ok && !undo) {
        ok = move_range(fd, (off_t) data_offs, new_offs, n_data);
    }
    const off_t shift = undo ? 0 : new_offs - (off_t) data_offs; // where the tensors are while they are converted
    std::vector<uint8_t> buf, tmp;
    for (size_t ji = 0; ok && ji < jobs.size(); ++ji) {
        const job & j = jobs[ji];
        const size_t  group  = (size_t) j.w->nb[1] * MOE_FLASH_REPACK_ROWS;
        const int64_t groups = j.w->ne[1] * j.w->ne[2] * j.w->ne[3] / MOE_FLASH_REPACK_ROWS;
        const int64_t step   = 64;
        buf.resize(step * group);
        for (int64_t r = 0; ok && r < groups; r += step) {
            const int64_t n = groups - r < step ? groups - r : step;
            const off_t   o = (off_t) j.offs + shift + (off_t) (r * group);
            ok = io_all(false, fd, buf.data(), (size_t) n * group, o);
            if (ok) {
                layout_apply(*j.L, undo, buf.data(), n, tmp);
                ok = io_all(true, fd, buf.data(), (size_t) n * group, o);
            }
        }
    }
    if (ok && undo) {
        ok = move_range(fd, (off_t) data_offs, new_offs, n_data) && ftruncate(fd, new_offs + (off_t) n_data) == 0;
    }
    ok = ok && fsync(fd) == 0;
    ok = ok && io_all(true, fd, const_cast<uint8_t *>(header.data()), header.size(), 0) && fsync(fd) == 0; // valid again, last
    if (!ok) {
        perror(path);
        fprintf(stderr, "%s: failed part way; the file is left invalid (magic MOER), restore it from a copy\n", path);
        return 1;
    }
    close(fd);
    printf("metric: data_moved_bytes=%lld\n", (long long) (new_offs - (off_t) data_offs));
    for (auto & l : layouts) {
        moe_flash_repack_probe_free(l.second.probe);
    }
    gguf_free(g);
    ggml_free(meta);
    return 0;
}
