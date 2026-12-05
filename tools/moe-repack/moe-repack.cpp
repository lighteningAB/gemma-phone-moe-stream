// moe-repack: rewrite the routed-expert tensors of a GGUF file in the layout that the ggml CPU backend
// repacks them to on THIS CPU (e.g. Q4_0 -> 4 rows x 8 bytes interleaved with i8mm), so that the moe-flash
// engine can read an expert from flash ready to use (MOE_FLASH_PREPACKED=1).
//
//   moe-repack FILE.gguf           converts FILE in place (same size, same offsets, header untouched)
//   moe-repack --check FILE.gguf   only lists what would be converted
//
// The conversion is a permutation of bytes inside groups of 8 rows plus a fixed XOR, so the file keeps its
// size. It is NOT marked in the file: a converted file gives garbage with stock llama.cpp and with the
// engine unless MOE_FLASH_PREPACKED=1 is set, and the layout depends on the CPU features of the machine
// that ran the tool (run it on the device, or on a CPU that picks the same layout). Work on a copy.
// Tensors without a repacked layout (e.g. Q3_K, Q4_1) are left alone. Running it twice corrupts the file.

#include "moe-flash.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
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

int main(int argc, char ** argv) {
    ggml_log_set(log_quiet, nullptr); // the repack function logs every call at debug level
    const bool check = argc == 3 && strcmp(argv[1], "--check") == 0;
    if (argc != 2 && !check) {
        fprintf(stderr, "usage: %s [--check] FILE.gguf   (converts in place; work on a copy)\n", argv[0]);
        return 2;
    }
    const char * path = argv[argc - 1];
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path, gp);
    if (!g) {
        fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }
    const int fd = open(path, check ? O_RDONLY : O_RDWR);
    if (fd < 0) {
        perror(path);
        return 1;
    }
    const size_t data_offs = gguf_get_data_offset(g);
    size_t n_conv = 0, n_skip = 0, bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        if (name.find("_exps.weight") == std::string::npos) {
            continue;
        }
        const ggml_tensor * w = ggml_get_tensor(meta, name.c_str());
        if (!w || w->ne[2] <= 1 || !moe_flash_repackable(w)) {
            n_skip++;
            printf("skip    %s (%s)\n", name.c_str(), w ? ggml_type_name(w->type) : "?");
            continue;
        }
        n_conv++;
        const size_t nb = ggml_nbytes(w);
        bytes += nb;
        if (check) {
            printf("convert %s (%s, %zu bytes)\n", name.c_str(), ggml_type_name(w->type), nb);
            continue;
        }
        moe_flash_repack_probe probe = moe_flash_repack_probe_init(w);
        const int64_t rows  = w->ne[1] * w->ne[2] * w->ne[3];
        const int64_t step  = 64 * MOE_FLASH_REPACK_ROWS;
        std::vector<uint8_t> buf(step * w->nb[1]);
        const off_t offs = (off_t) (data_offs + gguf_get_tensor_offset(g, i));
        for (int64_t r = 0; r < rows; r += step) {
            const int64_t n = (rows - r < step ? rows - r : step);
            const size_t  m = (size_t) n * w->nb[1];
            if (!io_all(false, fd, buf.data(), m, offs + (off_t) (r * w->nb[1]))) {
                fprintf(stderr, "read failed in %s\n", name.c_str());
                return 1;
            }
            moe_flash_repack_rows(probe.t, buf.data(), 0, n);
            if (!io_all(true, fd, buf.data(), m, offs + (off_t) (r * w->nb[1]))) {
                fprintf(stderr, "write failed in %s: the file is now partly converted\n", name.c_str());
                return 1;
            }
        }
        moe_flash_repack_probe_free(probe);
    }
    if (!check && fsync(fd) != 0) {
        perror("fsync");
        return 1;
    }
    close(fd);
    printf("metric: tensors_converted=%zu\nmetric: tensors_skipped=%zu\nmetric: bytes_converted=%zu\n", n_conv, n_skip, bytes);
    gguf_free(g);
    ggml_free(meta);
    return 0;
}
