#include "moe-flash-io.h"

#include "ggml.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static constexpr size_t DIRECT_ALIGN = 4096;
// Reads are split at file offsets that are multiples of CHUNK, so that one missing expert (3.3 MB on the
// 26B: 2.2 + 1.1 MB) still keeps several threads busy. On the Mac SSD 1-4 MiB pieces were equally fast
// with 4 threads and smaller ones slower with 1 thread. Override with MOE_FLASH_CHUNK_KIB (a multiple of 4).
static size_t chunk_size() {
    const char * env = getenv("MOE_FLASH_CHUNK_KIB");
    const size_t kib = env ? (size_t) atoi(env) : 2048;
    return std::max<size_t>(4, kib & ~(size_t) 3) << 10;
}
static const size_t CHUNK = chunk_size();

moe_flash_io::moe_flash_io(const std::string & path, bool direct, int n_threads) : direct(direct) {
    int flags = O_RDONLY;
#if defined(O_DIRECT)
    if (direct) {
        flags |= O_DIRECT;
    }
#endif
    // O_DIRECT needs the buffer, offset and size block aligned; GGUF aligns tensors to 32 bytes and a slot's
    // address is congruent to its expert's file offset only by chance, so direct reads go through a 4096-aligned
    // per-thread bounce buffer (zero-copy when all three happen to be aligned). F_NOCACHE has no alignment rules,
    // but unaligned F_NOCACHE reads were ~10% slower on the Mac, and this keeps the Mac on the Android code path.
    bounce_needed = direct;
    fd = open(path.c_str(), flags);
    if (fd < 0) {
        throw std::runtime_error("moe-flash: cannot open " + path + ": " + strerror(errno));
    }
#if defined(__APPLE__)
    if (direct && fcntl(fd, F_NOCACHE, 1) != 0) {
        throw std::runtime_error(std::string("moe-flash: F_NOCACHE failed: ") + strerror(errno));
    }
    if (!direct) {
        fcntl(fd, F_RDAHEAD, 0); // expert reads are random; readahead only pollutes the page cache
    }
#elif defined(POSIX_FADV_RANDOM)
    if (!direct) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
#endif
    n_threads = std::max(1, n_threads);
    for (int i = 0; i < n_threads; ++i) {
        threads.emplace_back(&moe_flash_io::worker, this, i);
    }
}

moe_flash_io::~moe_flash_io() {
    wait();
    {
        std::lock_guard<std::mutex> lock(m);
        stop = true;
    }
    cv_work.notify_all();
    for (auto & t : threads) {
        t.join();
    }
    close(fd);
}

int moe_flash_io::begin_fill(bool record) {
    std::lock_guard<std::mutex> lock(m);
    fills.push_back({ ggml_time_us(), 0, record });
    return (int) fills.size() - 1;
}

void moe_flash_io::read(int fill, void * dst, size_t offs, size_t size) {
    // pieces end at multiples of CHUNK, so a piece's aligned range fits a CHUNK-sized bounce buffer
    for (size_t a = offs; a < offs + size; ) {
        const size_t b = std::min(offs + size, (a / CHUNK + 1) * CHUNK);
        staged.push_back({ fill, (uint8_t *) dst + (a - offs), nullptr, a, b - a, nullptr });
        a = b;
    }
}

void moe_flash_io::copy(int fill, void * dst, const void * src, size_t size) {
    staged.push_back({ fill, (uint8_t *) dst, (const uint8_t *) src, 0, size, nullptr });
}

void moe_flash_io::call(int fill, std::function<void()> fn) {
    staged.push_back({ fill, nullptr, nullptr, 0, 0, std::move(fn) });
}

void moe_flash_io::submit() {
    if (staged.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m);
        if (pending == 0) {
            batch_t0 = ggml_time_us();
        }
        for (const job & j : staged) {
            fills[j.fill].remaining++;
            pending++;
            q.push_back(j);
        }
    }
    staged.clear();
    cv_work.notify_all();
}

int64_t moe_flash_io::wait() {
    submit();
    std::unique_lock<std::mutex> lock(m);
    if (pending == 0 && fills.empty()) {
        return 0;
    }
    const int64_t t0 = ggml_time_us();
    cv_done.wait(lock, [&] { return pending == 0; });
    const int64_t t1 = ggml_time_us();
    fills.clear();
    wait_ms += (t1 - t0) / 1000.0;
    return t1 - t0;
}

void moe_flash_io::worker(int ith) {
    (void) ith;
    uint8_t * bounce = nullptr;
    if (bounce_needed && posix_memalign((void **) &bounce, DIRECT_ALIGN, CHUNK) != 0) {
        GGML_ABORT("moe-flash: cannot allocate a bounce buffer");
    }
    std::unique_lock<std::mutex> lock(m);
    while (true) {
        cv_work.wait(lock, [&] { return stop || !q.empty(); });
        if (q.empty()) {
            break; // stop
        }
        const job j = q.front();
        q.pop_front();
        lock.unlock();

        const int64_t t0 = ggml_time_us();
        run(j, bounce);
        const int64_t t1 = ggml_time_us();

        lock.lock();
        busy_ms += (t1 - t0) / 1000.0;
        bytes   += j.src || j.fn ? 0 : j.size;
        fill_state & f = fills[j.fill];
        if (--f.remaining == 0 && f.record) {
            fill_ms.push_back((t1 - f.t0) / 1000.0f);
        }
        if (--pending == 0) {
            wall_ms += (t1 - batch_t0) / 1000.0;
            batch_t0 = -1;
            cv_done.notify_all();
        }
    }
    free(bounce);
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

void moe_flash_io::run(const job & j, uint8_t * bounce) {
    if (j.fn) {
        j.fn();
        return;
    }
    if (j.src) {
        std::memcpy(j.dst, j.src, j.size);
        return;
    }
    const bool aligned = (j.offs | j.size | (uintptr_t) j.dst) % DIRECT_ALIGN == 0;
    if (!bounce_needed || aligned) {
        pread_all(fd, j.dst, j.size, j.offs, j.size);
#if defined(POSIX_FADV_DONTNEED)
        if (!direct) {
            posix_fadvise(fd, (off_t) j.offs, (off_t) j.size, POSIX_FADV_DONTNEED); // the slot is the only copy we keep
        }
#endif
        return;
    }
    const size_t beg = j.offs & ~(DIRECT_ALIGN - 1);
    const size_t end = (j.offs + j.size + DIRECT_ALIGN - 1) & ~(DIRECT_ALIGN - 1);
    GGML_ASSERT(end - beg <= CHUNK);
    // the aligned range may run past the end of the file; only [offs, offs + size) must be read
    pread_all(fd, bounce, end - beg, beg, j.offs + j.size - beg);
    std::memcpy(j.dst, bounce + (j.offs - beg), j.size);
}
