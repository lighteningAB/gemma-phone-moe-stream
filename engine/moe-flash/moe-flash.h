#pragma once

// Expert-streaming engine, owned by llama_context (see docs/design.md).
//
// build_route() inserts ops per MoE layer between the router's top-k and
// the expert matmuls. They can
//   - record the routing (--moe-trace),
//   - map real expert ids to slot ids of a per-layer slot pool, reading the
//     missing experts from the model file (--moe-flash-mib).
// With a pool there are two ops: kick (assign slots, queue the reads on the
// I/O threads) is put into the graph right after the top-k, join (wait for
// the reads) right before the expert matmuls, so the reads overlap whatever
// the graph computes in between (Gemma 4: the shared expert).
// Ubatches whose rows could need more experts than there are slots (prompt
// batches) keep the real ids and run on a staging copy of the layer's experts,
// into which kick reads every expert the ubatch selects.

#include "moe-flash-head.h"
#include "moe-flash-io.h"
#include "moe-flash-policy.h"
#include "moe-trace.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;
struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_backend_buffer_type;
struct ggml_mul_mat_id_gate;
struct llama_model;
struct llama_context_params;

// GPU staging (MOE_FLASH_GPU_STAGE, off by default): for batch graphs the staged expert tensors live in buffers of
// a device (OpenCL on the phone), written by the I/O threads through a mapping. The engine reaches the device
// through this interface, so it builds without OpenCL (moe-flash-model.cpp fills it in).
struct moe_stage_region { void * p = nullptr; size_t size = 0; };
struct moe_flash_stage_dev {
    void *                     ctx  = nullptr; // the backend
    ggml_backend_buffer_type * buft = nullptr; // staging tensors are allocated here, each in a buffer of its own
    // host pointers to the tensor's regions, write-only, valid until unmap; false = the device refuses the tensor.
    // Adreno layout: r[0] = scales, r[1] = quants (tools/moe-gpu-bench/moe-gpu-layout.h). plain: r[0] = the tensor.
    bool (*map)(void * ctx, ggml_tensor * t, moe_stage_region r[2]) = nullptr;
    void (*unmap)(void * ctx, ggml_tensor * t, moe_stage_region r[2]) = nullptr;
    bool plain = false; // host test device: staging in host memory in the model file's layout, read from the model file
};

struct moe_flash_params {
    std::string trace_path;            // --moe-trace FILE; empty = no trace
    std::string model_path;            // file the experts are read from; empty = no pool
    size_t      pool_bytes = 0;        // --moe-flash-mib; 0 = no pool
    std::string policy     = "lru";    // --moe-flash-policy
    bool        direct     = false;    // --moe-flash-direct
    int         io_threads = 4;        // --moe-flash-io-threads
    bool        overlap    = true;     // false (--moe-flash-no-overlap): kick, join and the expert matmuls run back to back
    bool        concurrent = false;    // --moe-flash-concurrent: with a GPU core, the expert matmuls run while the GPU computes the overlap
    bool        offload    = false;    // the context may offload host-weight ops to a device backend (op_offload): no staging ring
    std::string expert_layout;         // the file's MOE_FLASH_LAYOUT_KEY value; empty = experts stored in the plain layout
    // GPU staging: llama_context_params::moe_flash_gpu_stage, or MOE_FLASH_GPU_STAGE when that is NULL:
    // <expert file in the GPU layout> ("host" = the host test device), empty = off
    std::string         gpu_stage_path;
    int                 gpu_stage_sets = 1; // moe_flash_gpu_stage_sets / MOE_FLASH_GPU_STAGE_SETS: 2 = two staging sets, whole-layer fills one layer ahead
    moe_flash_stage_dev gpu_stage_dev;
    // llama_context_params::moe_flash_stage_only / MOE_FLASH_STAGE_ONLY=1 (with GPU staging): no slot pool, no CPU staging copy, no head screen / hits first /
    // lookahead; pool_bytes is ignored. For a context that only reads prompts in batches (the hybrid's prefill
    // context); a prepacked file is accepted, since no CPU kernel ever reads an expert.
    bool                stage_only = false;
};

// one expert tensor of a MoE layer, [ne0, ne1, n_expert]
struct moe_flash_tensor {
    ggml_tensor *      w;     // the model tensor (lazily mapped; the fallback path reads it)
    size_t             offs;  // file offset of its data
    std::vector<float> scale; // per-expert scale applied by mul_mat_id (n_expert values), empty = none
    ggml_tensor *      scale_t = nullptr; // the model's scale tensor (real expert order), for GPU staging
};

class moe_flash_engine {
public:
    // layers[il] lists the expert tensors of layer il (empty for layers without experts)
    // throws std::runtime_error if the trace or model file cannot be opened
    moe_flash_engine(const moe_flash_params & params, uint32_t n_expert, uint32_t n_expert_used,
                     std::vector<std::vector<moe_flash_tensor>> layers);
    ~moe_flash_engine(); // prints the metric lines

    // called by llama_context before each ubatch is computed
    // pos and output are the ubatch's arrays, n_tokens entries each (output may be null)
    // false: the engine has no path for this ubatch (stage only: fewer than 2 rows, or fewer than 2 output rows);
    // one line is logged and nothing was computed. The context then fails the decode call with an error.
    bool begin_ubatch(uint32_t n_tokens, const int32_t * pos, const int8_t * output);

    // called by build_moe_ffn for layer il with the selected experts
    // ids: I32 [n_expert_used, n_rows], weights: F32 [1, n_expert_used, n_rows] or [n_expert_used, n_rows]
    // returns the real ids for scales, biases and norms; *slots is set to the ids for the expert
    // matmuls on pool_of(w) when this layer runs from the pool or the staging copy, else nullptr
    // the kick op is added to gf here, so it runs as soon as the top-k is known
    ggml_tensor * build_route(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor ** slots);

    // t: compute that the next build_route() puts between its kick and join, so the reads overlap it
    // (the model's other FFN branch, e.g. Gemma 4's shared expert; it must not depend on the routed experts)
    // in: the routed experts' input; without overlap both go into the graph before kick, so kick, join and
    // the expert matmuls form one CPU island (one hop each way when the rest of the layer runs on a GPU)
    void set_overlap(ggml_tensor * t, ggml_tensor * in = nullptr) { overlap = t; overlap_in = in; }

    // Lookahead prefetch (MOE_FLASH_LOOKAHEAD=m, decode only): the model graph applies layer il+1's router to
    // layer il's router input and hands the logits [n_expert, n_rows] to the next build_route(il); its kick
    // then starts reading the m best-scored experts of layer il+1 that are not resident, one layer before
    // layer il+1's own router runs. Output is unchanged; only what is resident, and when, changes.
    // n_rows: rows of the graph being built; with GPU staging batch graphs get no lookahead router
    bool wants_lookahead(int il, int64_t n_rows = 1) const;
    // second-chance lookahead (MOE_FLASH_LOOKAHEAD_LATE): the graph builds the next layer's router on layer il's
    // output and calls build_late() with it right after the layer, so the op runs before layer il + 1 starts
    bool wants_late(int il, int64_t n_rows = 1) const;
    ggml_tensor * build_late(ggml_context * ctx, ggml_tensor * next_logits, int il_next);
    void set_lookahead(ggml_tensor * next_logits) { la_next = next_logits; }

    // Two-stage output head (MOE_FLASH_HEAD_SCREEN=n candidates, see moe-flash-head.h): the logits for hidden
    // states cur, or nullptr when it is off (the model graph then builds its usual head)
    ggml_tensor * build_head(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rows) { return head ? head->build(ctx, cur, rows) : nullptr; }
    void set_head(std::unique_ptr<moe_flash_head> h) { head = std::move(h); }
    // MOE_FLASH_LOOKAHEAD_Q8=1: the lookahead matmul (a guess only; real routing is untouched) uses a Q8_0 copy
    // of the next layer's router. routers[il] = that layer's ffn_gate_inp (F32) or nullptr.
    void build_la_routers(const std::vector<const ggml_tensor *> & routers);
    // the router the lookahead of layer il - 1 multiplies by: the Q8_0 copy if there is one, else def
    ggml_tensor * lookahead_router(int il, ggml_tensor * def) const {
        return il >= 0 && il < (int) la_router.size() && la_router[il] ? la_router[il] : def;
    }

    // the copy of model tensor w the last build_route() of its layer chose (slot pool or staging),
    // and its scales in matching order (nullptr if w is not pooled / has no scale)
    ggml_tensor * pool_of(const ggml_tensor * w) const;

    // flags for ggml_backend_sched_set_flags: hop timing with a pool, concurrent CPU splits with --moe-flash-concurrent
    int sched_flags() const;
    ggml_tensor * pool_scale_of(const ggml_tensor * w) const;

    // Hits first (MOE_FLASH_HITS_FIRST=1): the readiness gate for the matmul over pool_of(w) when the last
    // build_route() of its layer built a graph whose join does not wait (see hf_graph()), else nullptr.
    // The matmul then starts with the experts already in the pool and waits per slot for reads in flight.
    const ggml_mul_mat_id_gate * gate_of(const ggml_tensor * w) const;

    uint32_t n_slots() const { return n_slot; }
    int      lookahead_m() const { return lookahead; } // MOE_FLASH_LOOKAHEAD after the pool limit

    struct stats {
        uint64_t hits = 0, misses = 0, decode_hits = 0, decode_misses = 0;
        uint64_t bytes_read = 0, staged_ubatches = 0, staged_experts = 0;
        std::vector<float> read_ms; // one entry per pool fill (queued to done)
        double io_busy_ms   = 0; // summed thread time in reads and copies
        double io_wall_ms   = 0; // summed time from a layer's kick to its last read done
        double join_wait_ms = 0; // summed time the joins blocked compute
        double gap_ms       = 0; // summed compute time between kick and join (the most the reads can hide behind)
        uint64_t spec_reads = 0, spec_used = 0, spec_gated = 0, late_reads = 0, late_used = 0;
        uint64_t spec_no_room = 0, spec_drain_waits = 0, spec_drain_waits_decode = 0; // early reads skipped to keep n_used slots free; remaps that waited for early reads // lookahead (gated: skipped by MOE_FLASH_LOOKAHEAD_MIN_P): experts read early, and how many of them were then used
        // decode joins with at least one read: n, sums for the fit wait_ms = a + bytes / b (least squares)
        double jf_n = 0, jf_x = 0, jf_y = 0, jf_xx = 0, jf_xy = 0;
        // decode only, thread 0's time inside the ops: kick, joins of layers with no miss, joins with a miss
        uint64_t dk_n = 0, dj0_n = 0, dj1_n = 0;
        double   dk_ms = 0, dj0_ms = 0, dj1_ms = 0;
        double repack_ms    = 0; // part of join_wait_ms: repacking freshly read experts (MOE_FLASH_REPACK=1)
        // hits first, thread 0 only: joins that did not wait, per-slot waits in the expert matmuls that found
        // their slot not ready, how many of those went to sleep after spinning, and the time in them
        // (that time is also in join_wait_ms and in dj0_ms / dj1_ms, so those stay "time blocked on reads")
        uint64_t hf_joins = 0, hf_waits = 0, hf_sleeps = 0, hf_waits_decode = 0;
        // l15, decode only: blocking misses by why lookahead did not cover them, hits on early reads still running,
        // thread-0 gate waits by tensor and by slot kind, and all threads' time spinning in gates
        uint64_t mc_never = 0, mc_not_issued = 0, mc_evicted = 0, hit_spec_running = 0;
        double   gw_ms_t[4] = { 0, 0, 0, 0 }, gw_spec_ms = 0;
        uint64_t gw_n_t[4] = { 0, 0, 0, 0 }, gw_spec_n = 0;
        std::atomic<int64_t> spin_us_t[4] = { {0}, {0}, {0}, {0} };
        std::atomic<int64_t> sleep_us_t[4] = { {0}, {0}, {0}, {0} }; // l22: part of spin_us_t spent asleep
        double   hf_wait_ms = 0, hf_wait_decode_ms = 0;
        // GPU staging: layer fills, of them started one layer ahead, experts and bytes queued, time in map calls,
        // time compute waited for the fills (also in join_wait_ms)
        uint64_t gpu_fills = 0, gpu_fills_ahead = 0, gpu_experts = 0, gpu_bytes = 0;
        double   gpu_map_ms = 0, gpu_wait_ms = 0;
        // staging ring (MOE_FLASH_STAGE_RING): staged experts read through the ring, staged experts used in
        // place from the pool, thread 0's waits for a ring read inside the expert matmuls and the time in them
        // (that time is also in join_wait_ms)
        uint64_t ring_reads = 0, ring_pool = 0, ring_waits = 0;
        double   ring_wait_ms = 0;
    };
    const stats & get_stats(); // waits for pending reads

private:
    struct layer;
    struct gate_ctx { layer * L; uint32_t ti; };
    struct layer {
        moe_flash_engine *            engine = nullptr;
        uint32_t                      il     = 0;
        std::vector<moe_flash_tensor> tensors;
        std::vector<ggml_tensor *>    pool;       // per tensor: [ne0, ne1, n_slot]
        std::vector<ggml_tensor *>    pool_scale; // per tensor: [n_slot] or nullptr
        std::vector<ggml_tensor *>    stage;      // per tensor: [ne0, ne1, n_expert], shared memory for all layers
        std::vector<ggml_tensor *>    stage_scale;// per tensor: [n_expert] or nullptr
        std::vector<uint8_t>          rp;         // per tensor: pool and staging copy are in the repacked layout
        std::vector<uint8_t>          pre;        // per tensor: the file already stores it repacked (tools/moe-repack)
        bool                          staged = false; // the last built graph runs this layer on the staging copy
        bool                          ring   = false; // ... and streams it through the staging ring
        std::vector<gate_ctx>                            ring_ud;    // per tensor
        std::unique_ptr<ggml_mul_mat_id_gate[]>          ring_gates; // per tensor
        std::vector<int32_t>          slot_of;    // [n_expert], -1 = not resident
        std::vector<int32_t>          expert_of;  // [n_slot], -1 = free
        std::vector<uint32_t>         used_at;    // [n_slot], ubatch that last used the slot
        std::vector<uint32_t>         spec_at;    // [n_slot], ubatch in which the slot was filled by lookahead
        std::vector<uint32_t>         late_at;    // [n_slot], ubatch in which the slot was filled by the late predictor
        std::vector<uint32_t>         pred_at;    // [n_expert], ubatch in which lookahead had it in its top m (l15 counters)
        std::vector<uint32_t>         issued_at;  // [n_expert], ubatch in which lookahead started its early read
        std::unique_ptr<std::atomic<int>[]> spec_busy; // [n_slot], early-read jobs of the slot still queued or running
        // hits first: per tensor, [n_slot] pieces of reads into that tensor's slot still queued or running
        std::vector<std::unique_ptr<std::atomic<int>[]>> busy;
        std::vector<gate_ctx>                            gate_ud; // per tensor
        std::unique_ptr<ggml_mul_mat_id_gate[]>          gates;   // per tensor
        bool                          hf = false; // the last built graph runs this layer hits first
        bool                          gpu = false; // the last built graph runs this layer on a GPU staging set
        int                           gset = 0;    // which staging set
        int                           next = -1;   // the next layer with experts, -1 = none
        size_t                        goff[4] = { 0, 0, 0, 0 }; // GPU-layout file: offsets of gate_up d, q, down d, q
        std::unique_ptr<moe_flash_policy> policy;
    };

    static void route_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, int ith, int nth, void * userdata);
    static void kick_op(ggml_tensor * dst, const ggml_tensor * ids, int ith, int nth, void * userdata);
    static void kick_in_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * in, int ith, int nth, void * userdata);
    static void kick3_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, const ggml_tensor * in, int ith, int nth, void * userdata);
    static void kick_la_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * next_logits, int ith, int nth, void * userdata);
    void prefetch(layer & N, const ggml_tensor * next_logits, int m, bool late);
    static void late_op(ggml_tensor * dst, const ggml_tensor * next_logits, int ith, int nth, void * userdata);
    static void join_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);
    static bool gate_ready(void * userdata, int slot);
    static void gate_wait(void * userdata, int slot, int ith);
    bool hf_graph(int64_t n_rows) const; // whether a layer with n_rows rows runs hits first
    bool fits(int64_t n_rows) const; // whether a layer with n_rows rows runs from the pool
    void remap(layer & L, const ggml_tensor * ids, ggml_tensor * dst);
    void stage(layer & L, const ggml_tensor * ids, ggml_tensor * dst);
    // Staging ring (MOE_FLASH_STAGE_RING=n, docs/design.md): a staged layer's matmuls read each selected expert
    // where it is, through the gate's src0 hook: from its pool slot if resident, else from one of n ring slots
    // per expert tensor. The matmul takes the experts in ascending order; a missing expert's read is queued
    // once every compute thread has left the expert n misses before it (enter hook), into that one's slot.
    void stage_ring(layer & L, const ggml_tensor * ids, ggml_tensor * dst);
    void ring_issue(layer & L, uint32_t ti, int32_t q); // queues the read of miss q into its ring slot
    static bool         ring_ready(void * userdata, int id);
    static void         ring_wait(void * userdata, int id, int ith);
    static const void * ring_src0(void * userdata, int id);
    static void         ring_enter(void * userdata, int id, int ith, int nth);
    // GPU staging
    struct gset {
        // per expert tensor of a layer (the 26B: gate_up, down): [ne0, ne1, n_expert], shared by all layers
        std::vector<ggml_tensor *>         t;
        std::vector<ggml_context *>        ctx;
        std::vector<ggml_backend_buffer *> buf;
        struct regions { moe_stage_region r[2]; };
        std::vector<regions>               r;
        bool                  mapped = false;
        int                   layer  = -1;         // layer whose fill was queued last
        uint32_t              ubatch = UINT32_MAX; // and in which ubatch
    };
    void init_gpu_stage(const moe_flash_params & params);
    bool gpu_rows(int64_t n_rows) const { return !gsets.empty() && n_rows >= gpu_min_rows; }
    void gpu_map(gset & S);
    void gpu_unmap(gset & S);
    void gpu_fill(layer & L, gset & S, const uint8_t * want); // queues and submits the reads; want = nullptr: all experts
    void stage_gpu(layer & L, const ggml_tensor * ids, ggml_tensor * dst); // kick of a GPU-staged layer (one set)
    void stage_gpu_ahead(layer & L);                                       // the op of a GPU-staged layer (two sets)
    static void gstage_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);
    moe_flash_io & gpu_io() { return gio ? *gio : *io; }
    int  take_slot(layer & L);
    void fill_slot(layer & L, int slot, int expert);
    void trace_rows(uint32_t il, const ggml_tensor * ids, const ggml_tensor * weights);
    void queue_repacks(); // called by join after the reads: repack what they brought in, on the I/O threads

    uint32_t n_expert;
    uint32_t n_used;
    bool     flash  = false; // --moe-flash: print metrics
    uint32_t n_slot = 0;     // 0 = no pool
    bool          join_help = false;   // MOE_FLASH_JOIN_HELP: compute threads run queued reads in the join
    int           late      = 0;       // MOE_FLASH_LOOKAHEAD_LATE
    bool          gate_first = false;  // MOE_FLASH_GATE_FIRST
    size_t        gate_chunk = 0;      // MOE_FLASH_GATE_CHUNK_KIB, 0 = the I/O pool's chunk
    int           la_asked  = 0;       // MOE_FLASH_LOOKAHEAD / _LATE as set, before the pool limit
    int           late_asked = 0;
    int           lookahead = 0;       // MOE_FLASH_LOOKAHEAD: experts of the next layer to prefetch per token, 0 = off
    bool          hits_first = false;  // MOE_FLASH_HITS_FIRST: no wait in the join, per-slot waits in the expert matmuls
    int           gate_spin_us = -1;   // MOE_FLASH_GATE_SPIN_US: threads 1.. spin this long in a per-slot wait, then sleep; < 0 / inf = spin
    int           hf_spin_us = 100;    // MOE_FLASH_HITS_FIRST_SPIN_US: thread 0 spins this long in a per-slot wait, then sleeps; < 0 = spins
    std::unique_ptr<moe_flash_head> head;
    ggml_tensor * la_next   = nullptr; // set_lookahead(), consumed by the next build_route()
    std::vector<ggml_tensor *> la_router;         // build_la_routers()
    ggml_context *             la_ctx  = nullptr;
    ggml_backend_buffer *      la_buf  = nullptr;
    float                      la_min_p = 0.0f;   // MOE_FLASH_LOOKAHEAD_MIN_P: early-read only experts this likely
    std::vector<std::atomic<int> *> join_also; // early reads the current layer's join must wait for (experts it uses)

    std::vector<layer>                                 layers;
    std::unordered_map<const ggml_tensor *, std::pair<uint32_t, uint32_t>> pooled; // model tensor -> (layer, tensor index)
    ggml_context *                                     pool_ctx = nullptr;
    ggml_backend_buffer *                              pool_buf = nullptr;
    ggml_context *                                     scale_ctx = nullptr; // scales live in a plain CPU buffer
    ggml_backend_buffer *                              scale_buf = nullptr;
    ggml_context *                                     rpool_ctx = nullptr; // pool tensors kept in the CPU backend's repacked layout
    ggml_backend_buffer *                              rpool_buf = nullptr;
    ggml_backend_buffer *                              rstage_buf = nullptr; // their staging copies
    uint32_t                                           n_repacked = 0; // expert tensors kept repacked (MOE_FLASH_REPACK=1)
    uint32_t                                           n_prepacked = 0; // of those: stored repacked in the file (tools/moe-repack)
    struct repack_job { const ggml_tensor * t; uint8_t * data; };
    std::vector<repack_job>                            repacks; // experts read since the last join
    ggml_context *                                     stage_ctx = nullptr;
    ggml_backend_buffer *                              stage_buf = nullptr;
    // staging ring: 0 = the whole-layer staging copy. With a ring, stage_buf only reserves address space
    // (PROT_NONE, never touched) for the stage tensors the graph names; the bytes are in ring_buf.
    uint32_t                                           ring_n = 0;
    void *                                             stage_vm = nullptr;
    size_t                                             stage_vm_size = 0;
    ggml_backend_buffer *                              ring_buf = nullptr;
    std::vector<uint8_t *>                             ring_base; // per tensor index: ring_n slots of ring_nb bytes
    std::vector<size_t>                                ring_nb;
    std::mutex                                         ring_m;    // ring_issue() from compute threads
    // the staged layer whose matmuls run now (layers run one after another, so one set serves all)
    struct ring_tensor {
        std::vector<const uint8_t *>        ptr;     // [n_expert]: where the matmul reads expert e
        std::unique_ptr<std::atomic<int>[]> arrived; // [n_expert + 1]: threads that reached position k
        std::unique_ptr<std::atomic<int>[]> busy;    // [n_expert]: miss q not queued yet (+1) and its pieces in flight
    };
    std::vector<ring_tensor>                           ring_t;      // per tensor index
    std::vector<int32_t>                               ring_seq_of; // [n_expert]: position in the ubatch's ascending expert list, -1
    std::vector<int32_t>                               ring_miss;   // [n_expert]: per position, the miss number q, -1 = from the pool
    std::vector<int32_t>                               ring_miss_e; // [n_expert]: per miss q, the expert
    int32_t                                            ring_n_used = 0; // experts in the list
    int32_t                                            ring_n_miss = 0;
    std::unique_ptr<moe_trace_writer>                  trace;

    std::unique_ptr<moe_flash_io>                      io;

    // GPU staging (empty gsets = off)
    std::vector<gset>                                  gsets;
    moe_flash_stage_dev                                gdev;
    std::unique_ptr<moe_flash_io>                      gio;      // reads of the GPU-layout expert file (null: host test device)
    int64_t                                            gpu_min_rows = 2;
    bool                                               two_sets = false; // whole-layer fills one layer ahead
    bool                                               stage_only = false; // moe_flash_params::stage_only
    ggml_context *                                     gdummy_ctx = nullptr; // input of the two-set op: a constant
    ggml_backend_buffer *                              gdummy_buf = nullptr;
    ggml_tensor *                                      gdummy     = nullptr;

    // current ubatch
    uint32_t             ubatch = UINT32_MAX; // first begin_ubatch() makes it 0
    int64_t              kick_end_us = 0;
    uint64_t             kick_misses = 0; // decode misses queued by the last kick
    char                 load_mode = 0;   // MOE_FLASH_LOADGEN (measurement only)
    double               load_mb   = 0;
    int                  load_spin_us = 2500;
    bool                 overlap_on = true;  // moe_flash_params::overlap
    bool                 concurrent = false; // moe_flash_params::concurrent
    ggml_tensor *        overlap    = nullptr; // see set_overlap()
    ggml_tensor *        overlap_in = nullptr;
    std::vector<int32_t> pos;
    std::vector<int32_t> out_rows; // ubatch rows that produce output, in order

    stats st;
};

// Repacked expert layout (docs/notebook/05-expert-kernel.md), shared with tools/moe-repack.
// Rows are repacked in place in groups of MOE_FLASH_REPACK_ROWS; the result has the same size.
constexpr int64_t MOE_FLASH_REPACK_ROWS = 8;
// GGUF key written by tools/moe-repack: which expert tensor types the file stores repacked, and in which
// layout. Value: comma separated moe_flash_layout_id() strings. The engine refuses a file whose layout is
// not the one this CPU repacks to, and llama.cpp built with the engine refuses it without --moe-flash-mib.
constexpr const char * MOE_FLASH_LAYOUT_KEY = "moe_flash.expert_layout";
// "TYPE:HASH" for the layout the CPU backend repacks a weight of this ggml_type to on this CPU (the hash is
// of a fixed test pattern after repacking, so it names the byte layout itself); "" if it has none
std::string moe_flash_layout_id(int type);
// the entry for this ggml_type in a MOE_FLASH_LAYOUT_KEY value, "" if the type is not listed
std::string moe_flash_layout_find(const std::string & value, int type);
// whether the CPU backend has a repacked layout for a weight of this type and shape on this CPU
bool moe_flash_repackable(const ggml_tensor * w);
// repack_probe: a tensor of w's type and row length in a repack buffer, to pass to moe_flash_repack_rows
// when there is no pool tensor (the tool). Free with moe_flash_repack_probe_free.
struct moe_flash_repack_probe { ggml_context * ctx; ggml_backend_buffer * buf; ggml_tensor * t; };
moe_flash_repack_probe moe_flash_repack_probe_init(const ggml_tensor * w);
void moe_flash_repack_probe_free(moe_flash_repack_probe & p);
// repacks rows [row0, row1) (multiples of MOE_FLASH_REPACK_ROWS) of one expert stored at data in the model
// file's layout; t gives the type, row length and repack traits (a pool tensor or a probe's t)
void moe_flash_repack_rows(const ggml_tensor * t, uint8_t * data, int64_t row0, int64_t row1);

// creates the engine for a context (see moe-flash-model.cpp); nullptr when neither --moe-trace nor --moe-flash is on
// backends: the context's backends (GPU staging looks for the OpenCL one)
std::unique_ptr<moe_flash_engine> moe_flash_init(const llama_model & model, const llama_context_params & params,
                                                 ggml_backend ** backends = nullptr, size_t n_backends = 0);
