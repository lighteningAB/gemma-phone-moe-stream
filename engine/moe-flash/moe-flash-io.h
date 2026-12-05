#pragma once

// Expert reads for moe-flash (docs/design.md, Read path): a small pool of
// threads doing blocking pread on the model file. A layer's fills are queued
// as one batch (kick) and waited for before its expert matmuls (join).
// Reads are split into chunks at fixed file offsets so that a single missing
// expert still keeps every thread busy.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class moe_flash_io {
public:
    // throws std::runtime_error if the file cannot be opened
    moe_flash_io(const std::string & path, bool direct, int n_threads);
    ~moe_flash_io();

    // starts a fill: returns its id for read() and copy(); if record, its latency (queued to done) goes into fill_ms
    int  begin_fill(bool record);
    // stages a read of file bytes [offs, offs + size) into dst
    void read(int fill, void * dst, size_t offs, size_t size);
    // stages a memcpy (an expert already resident in the pool)
    void copy(int fill, void * dst, const void * src, size_t size);
    // stages a function to run on an I/O thread (e.g. repacking a range of rows that a finished read brought in)
    void call(int fill, std::function<void()> fn);
    // hands the staged jobs to the threads (all at once, so a fill is only done when all its jobs are)
    void submit();
    // submits, then waits until every job is done; returns the time spent blocked, in microseconds
    int64_t wait();

    int n_threads() const { return (int) threads.size(); }

    // counters, read after wait()
    std::vector<float> fill_ms;      // per fill, queued to done
    double             busy_ms = 0;  // summed time threads spent in jobs
    double             wall_ms = 0;  // summed time from a batch's first job to its end
    double             wait_ms = 0;  // summed time wait() blocked
    uint64_t           bytes   = 0;  // bytes read from the file

private:
    struct job {
        int             fill;
        uint8_t *       dst;
        const uint8_t * src;  // memcpy source, or nullptr for a file read
        size_t          offs; // file offset of dst[0]
        size_t          size;
        std::function<void()> fn; // if set, the job only runs fn
    };
    struct fill_state {
        int64_t t0;
        int     remaining;
        bool    record;
    };

    void worker(int ith);
    void run(const job & j, uint8_t * bounce);

    int    fd     = -1;
    bool   direct = false;
    bool   bounce_needed = false; // O_DIRECT needs aligned buffers; F_NOCACHE does not

    std::mutex              m;
    std::condition_variable cv_work, cv_done;
    std::vector<job>        staged; // caller's thread only
    std::deque<job>         q;
    size_t                  pending = 0; // queued or running jobs
    bool                    stop    = false;
    int64_t                 batch_t0 = -1; // first job of the current batch
    std::vector<fill_state> fills;
    std::vector<std::thread> threads;
};
