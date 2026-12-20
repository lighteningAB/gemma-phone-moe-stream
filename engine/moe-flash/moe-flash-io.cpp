#include "moe-flash-io.h"

#include "ggml.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#if defined(__linux__)
#include <sched.h>
#endif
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
    {
        const off_t end = lseek(fd, 0, SEEK_END);
        file_size = end > 0 ? (size_t) end : 0;
    }
    n_threads = std::max(1, n_threads);
    for (int i = 0; i < n_threads; ++i) {
        threads.emplace_back(&moe_flash_io::worker, this, i);
    }
}

moe_flash_io::~moe_flash_io() {
    wait_all();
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

int moe_flash_io::begin_fill_gu() {
    std::lock_guard<std::mutex> lock(m);
    fills.push_back({ ggml_time_us(), 0, true, true });
    return (int) fills.size() - 1;
}

void moe_flash_io::read(int fill, void * dst, size_t offs, size_t size, size_t chunk) {
    // pieces end at multiples of the chunk (<= CHUNK, a multiple of 4096 smaller than it), so a piece's aligned
    // range fits a CHUNK-sized bounce buffer
    const size_t c = chunk && chunk < CHUNK ? std::max<size_t>(DIRECT_ALIGN, chunk & ~(DIRECT_ALIGN - 1)) : CHUNK;
    for (size_t a = offs; a < offs + size; ) {
        const size_t b = std::min(offs + size, (a / c + 1) * c);
        staged.push_back({ spec_busy ? -1 : fill, (uint8_t *) dst + (a - offs), nullptr, a, b - a, nullptr, spec_busy, 0, gate_busy, urgent && !spec_busy });
        if (gate_busy) {
            gate_busy->fetch_add(1);
        }
        a = b;
    }
}

void moe_flash_io::copy(int fill, void * dst, const void * src, size_t size) {
    staged.push_back({ fill, (uint8_t *) dst, (const uint8_t *) src, 0, size, nullptr, nullptr, 0, nullptr });
}

void moe_flash_io::call(int fill, std::function<void()> fn) {
    staged.push_back({ spec_busy ? -1 : fill, nullptr, nullptr, 0, 0, std::move(fn), spec_busy, 0, nullptr });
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
            if (j.spec) {
                pending_spec++;
                j.spec->fetch_add(1);
                q_spec.push_back(j);
                continue;
            }
            fills[j.fill].remaining++;
            pending++;
            (j.urgent ? q_urgent : q).push_back(j);
        }
    }
    staged.clear();
    cv_work.notify_all();
}

void moe_flash_io::load(char mode, size_t size, int spin_us) {
    for (size_t done = 0; done < size; ) {
        const size_t n = std::min(CHUNK, size - done);
        load_rng ^= load_rng << 13; load_rng ^= load_rng >> 7; load_rng ^= load_rng << 17;
        const size_t blocks = file_size > CHUNK ? (file_size - CHUNK) / DIRECT_ALIGN : 1;
        const size_t offs   = mode == 'D' ? (size_t) spin_us * n / CHUNK : (size_t) (load_rng % blocks) * DIRECT_ALIGN;
        staged.push_back({ -1, nullptr, nullptr, offs, n, nullptr, &load_busy, mode });
        done += n;
    }
    submit();
}

void moe_flash_io::wait_all() {
    wait();
    std::unique_lock<std::mutex> lock(m);
    cv_done.wait(lock, [&] { return pending == 0 && pending_spec == 0; });
}

void moe_flash_io::wait_any(const std::vector<std::atomic<int> *> & busy) {
    std::unique_lock<std::mutex> lock(m); // finish() notifies under m when a speculative counter reaches zero
    cv_done.wait(lock, [&] { return std::any_of(busy.begin(), busy.end(), [](const std::atomic<int> * c) { return c->load() == 0; }); });
}

int64_t moe_flash_io::wait(const std::vector<std::atomic<int> *> & also) {
    submit();
    std::unique_lock<std::mutex> lock(m);
    const auto done = [&] {
        for (const std::atomic<int> * c : also) {
            if (c->load() != 0) {
                return false;
            }
        }
        return pending == 0;
    };
    if (done() && fills.empty()) {
        return 0;
    }
    const int64_t t0 = ggml_time_us();
    cv_done.wait(lock, done);
    const int64_t t1 = ggml_time_us();
    fills.clear();
    wait_ms += (t1 - t0) / 1000.0;
    return t1 - t0;
}

void moe_flash_io::wait_gate(const std::atomic<int> & busy) {
    std::unique_lock<std::mutex> lock(m);
    gate_waiters++;
    cv_done.wait(lock, [&] { return busy.load() == 0; });
    gate_waiters--;
}

void moe_flash_io::worker(int ith) {
    (void) ith;
#if defined(__linux__)
    // MOE_FLASH_IO_CPUS=hex mask: keep the read threads (and their copies out of the bounce buffer) on
    // cores the compute threads do not use, e.g. 3 = the two small cores of the phone
    if (const char * env = getenv("MOE_FLASH_IO_CPUS")) {
        const unsigned long mask = strtoul(env, nullptr, 16);
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c = 0; c < 64; ++c) {
            if (mask >> c & 1) {
                CPU_SET(c, &set);
            }
        }
        if (mask) {
            sched_setaffinity(0, sizeof(set), &set);
        }
    }
#endif
    uint8_t * bounce = nullptr;
    if (bounce_needed && posix_memalign((void **) &bounce, DIRECT_ALIGN, CHUNK) != 0) {
        GGML_ABORT("moe-flash: cannot allocate a bounce buffer");
    }
    std::unique_lock<std::mutex> lock(m);
    while (true) {
        cv_work.wait(lock, [&] { return stop || !q_urgent.empty() || !q.empty() || !q_spec.empty(); });
        if (q_urgent.empty() && q.empty() && q_spec.empty()) {
            break; // stop
        }
        job j;
        if (!q_urgent.empty()) {
            j = q_urgent.front();
            q_urgent.pop_front();
        } else if (!q.empty()) {
            j = q.front();
            q.pop_front();
        } else {
            j = q_spec.back(); // newest first: the layer that comes next
            q_spec.pop_back();
        }
        lock.unlock();

        const int64_t t0 = ggml_time_us();
        run(j, bounce);
        const int64_t t1 = ggml_time_us();

        lock.lock();
        finish(j, t0, t1);
    }
    free(bounce);
}

void moe_flash_io::help() {
    struct buf { uint8_t * p = nullptr; ~buf() { free(p); } };
    static thread_local buf bounce;
    if (bounce_needed && !bounce.p && posix_memalign((void **) &bounce.p, DIRECT_ALIGN, CHUNK) != 0) {
        GGML_ABORT("moe-flash: cannot allocate a bounce buffer");
    }
    std::unique_lock<std::mutex> lock(m);
    while (!q_urgent.empty() || !q.empty()) {
        std::deque<job> & qq = !q_urgent.empty() ? q_urgent : q;
        const job j = qq.front();
        qq.pop_front();
        lock.unlock();
        const int64_t t0 = ggml_time_us();
        run(j, bounce.p);
        const int64_t t1 = ggml_time_us();
        lock.lock();
        finish(j, t0, t1);
    }
}

void moe_flash_io::finish(const job & j, int64_t t0, int64_t t1) {
    {
        busy_ms += (t1 - t0) / 1000.0;
        bytes   += j.src || j.fn || j.dbg ? 0 : j.size;
        // the piece's bytes are in place: this store publishes them to whoever then loads the counter;
        // m is held, so a thread in wait_gate() cannot miss the notification
        if (j.gate && j.gate->fetch_sub(1) == 1 && gate_waiters > 0) {
            cv_done.notify_all();
        }
        if (j.spec) {
            pending_spec--;
            if (j.spec->fetch_sub(1) == 1) {
                cv_done.notify_all();
            }
            return;
        }
        fill_state & f = fills[j.fill];
        if (--f.remaining == 0 && f.record) {
            (f.gu ? fill_gu_ms : fill_ms).push_back((t1 - f.t0) / 1000.0f);
        }
        if (--pending == 0) {
            wall_ms += (t1 - batch_t0) / 1000.0;
            batch_t0 = -1;
            cv_done.notify_all();
        }
    }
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
    if (j.dbg) {
        struct buf { uint8_t * p = nullptr; ~buf() { free(p); } };
        static thread_local buf scratch, src;
        for (buf * b : { &scratch, &src }) {
            if (!b->p && posix_memalign((void **) &b->p, DIRECT_ALIGN, CHUNK) != 0) {
                GGML_ABORT("moe-flash: cannot allocate a load buffer");
            }
        }
        uint8_t * rd = bounce ? bounce : src.p;
        const int64_t t0 = ggml_time_us();
        if (j.dbg == 'A' || j.dbg == 'B') {
            pread_all(fd, rd, (j.size + DIRECT_ALIGN - 1) & ~(DIRECT_ALIGN - 1), j.offs, 0); // O_DIRECT: whole blocks
        }
        if (j.dbg == 'B' || j.dbg == 'C') {
            std::memcpy(scratch.p, rd, j.size);
        }
        if (j.dbg == 'D') {
            while (ggml_time_us() - t0 < (int64_t) j.offs) {
            }
        }
        load_us += ggml_time_us() - t0;
        load_jobs++;
        return;
    }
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
        direct_bytes += j.size;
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
    const int64_t t0 = ggml_time_us();
    std::memcpy(j.dst, bounce + (j.offs - beg), j.size);
    copy_us      += ggml_time_us() - t0;
    bounce_bytes += j.size;
}
