#pragma once

// Expert reads for moe-flash (docs/design.md, Read path): a small pool of
// threads doing blocking pread on the model file. A layer's fills are queued
// as one batch (kick) and waited for before its expert matmuls (join).
// Reads are split into chunks at fixed file offsets so that a single missing
// expert still keeps every thread busy.

#include <atomic>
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
    // a fill whose latency goes into fill_gu_ms instead (the gate_up tensor of a blocking miss, l17)
    int  begin_fill_gu();
    // stages a read of file bytes [offs, offs + size) into dst
    // chunk = 0: CHUNK; else pieces end at multiples of chunk (a multiple of 4096, at most CHUNK)
    void read(int fill, void * dst, size_t offs, size_t size, size_t chunk = 0);
    // urgent: read() and call() staged now go to a queue served before every other (MOE_FLASH_GATE_FIRST)
    void set_urgent(bool u) { urgent = u; }
    bool speculative() const { return spec_busy != nullptr; }
    // stages a memcpy (an expert already resident in the pool)
    void copy(int fill, void * dst, const void * src, size_t size);
    // stages a function to run on an I/O thread (e.g. repacking a range of rows that a finished read brought in)
    void call(int fill, std::function<void()> fn);
    // hands the staged jobs to the threads (all at once, so a fill is only done when all its jobs are)
    void submit();
    // Speculative jobs (lookahead prefetch): read() and call() staged while a counter is set go to a second
    // queue that the threads only serve when the normal one is empty (newest first), and wait() does not wait
    // for them. *busy counts the jobs of that target that are queued or running; nullptr = normal again.
    void set_spec(std::atomic<int> * busy) { spec_busy = busy; }
    // Per-target readiness (hits first): every read() staged while a gate counter is set adds one to it per
    // piece, at once (so the count is complete before any piece can finish), and the thread that ran a piece
    // takes one off after its last byte has landed. Zero = no read into that target is queued or running, and
    // an atomic load that sees zero has every byte of the target published to it. nullptr = no counter.
    void set_gate(std::atomic<int> * busy) { gate_busy = busy; }
    // blocks (no spinning) until the gate counter is zero; the caller's jobs must have been submitted
    void wait_gate(const std::atomic<int> & busy);
    // submits, then waits until every normal job is done and every counter in `also` is zero;
    // returns the time spent blocked, in microseconds
    int64_t wait(const std::vector<std::atomic<int> *> & also = {});
    // also waits for all speculative jobs
    void wait_all();
    // blocks until one of the counters (speculative targets, see set_spec()) is zero; submits nothing
    void wait_any(const std::vector<std::atomic<int> *> & busy);
    // runs queued normal jobs on the calling thread until the normal queue is empty (compute threads in a join)
    void help();

    // Debug load (MOE_FLASH_LOADGEN, measurement only): queues `bytes` of background work as speculative jobs
    // in CHUNK pieces that touch nothing the model uses. mode 'A' = O_DIRECT pread of random file blocks into
    // the bounce buffer; 'B' = the same plus a copy to a scratch buffer; 'C' = the copy only; 'D' = spin for
    // spin_us per CHUNK bytes. Nobody waits for these jobs except wait_all().
    void load(char mode, size_t bytes, int spin_us);

    int n_threads() const { return (int) threads.size(); }

    // counters, read after wait()
    std::vector<float> fill_ms;
    std::vector<float> fill_gu_ms;   // begin_fill_gu() fills, queued to done      // per fill, queued to done
    double             busy_ms = 0;  // summed time threads spent in jobs
    double             wall_ms = 0;  // summed time from a batch's first job to its end
    double             wait_ms = 0;  // summed time wait() blocked
    uint64_t           bytes   = 0;  // bytes read from the file
    std::atomic<uint64_t> bounce_bytes{0}, direct_bytes{0}; // file reads via the bounce buffer / straight into dst
    std::atomic<int64_t>  copy_us{0};                       // time copying out of the bounce buffer
    std::atomic<uint64_t> load_jobs{0};                     // debug load pieces done
    std::atomic<int64_t>  load_us{0};                       // and the thread time they took

private:
    struct job {
        int             fill;
        uint8_t *       dst;
        const uint8_t * src;  // memcpy source, or nullptr for a file read
        size_t          offs; // file offset of dst[0]
        size_t          size;
        std::function<void()> fn; // if set, the job only runs fn
        std::atomic<int> * spec = nullptr; // speculative: its target's busy counter
        char               dbg  = 0;       // debug load mode (load()), 0 = a real job
        std::atomic<int> * gate = nullptr; // see set_gate()
        bool               urgent = false; // see set_urgent()
    };
    struct fill_state {
        int64_t t0;
        int     remaining;
        bool    record;
        bool    gu = false;
    };

    void worker(int ith);
    void finish(const job & j, int64_t t0, int64_t t1); // with m held
    void run(const job & j, uint8_t * bounce);

    int    fd     = -1;
    bool   direct = false;
    bool   bounce_needed = false; // O_DIRECT needs aligned buffers; F_NOCACHE does not

    std::mutex              m;
    std::condition_variable cv_work, cv_done;
    std::vector<job>        staged; // caller's thread only
    std::deque<job>         q;
    std::deque<job>         q_urgent;    // served before q
    bool                    urgent = false; // caller's thread only
    std::deque<job>         q_spec;      // speculative jobs, served when q is empty
    size_t                  pending = 0; // queued or running normal jobs
    size_t                  pending_spec = 0;
    std::atomic<int> *      spec_busy = nullptr; // caller's thread only
    std::atomic<int>        load_busy{0};        // the debug load's speculative counter
    size_t                  file_size = 0;
    uint64_t                load_rng  = 88172645463325252ull;
    std::atomic<int> *      gate_busy = nullptr; // caller's thread only
    int                     gate_waiters = 0;    // threads blocked in wait_gate()
    bool                    stop    = false;
    int64_t                 batch_t0 = -1; // first job of the current batch
    std::vector<fill_state> fills;
    std::vector<std::thread> threads;
};
