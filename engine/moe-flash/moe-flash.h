#pragma once

// Expert-streaming engine, owned by llama_context (see docs/design.md).
//
// build_route() inserts one op per MoE layer between the router's top-k and
// the expert matmuls. It can
//   - record the routing (--moe-trace),
//   - map real expert ids to slot ids of a per-layer slot pool, reading the
//     missing experts from the model file (--moe-flash-mib).
// Ubatches whose rows could need more experts than there are slots keep the
// real ids, so their expert matmuls read the lazily mapped model tensors.

#include "moe-flash-policy.h"
#include "moe-trace.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_backend_buffer;
struct llama_model;
struct llama_context_params;

struct moe_flash_params {
    std::string trace_path;            // --moe-trace FILE; empty = no trace
    std::string model_path;            // file the experts are read from; empty = no pool
    size_t      pool_bytes = 0;        // --moe-flash-mib; 0 = no pool
    std::string policy     = "lru";    // --moe-flash-policy
    bool        direct     = false;    // --moe-flash-direct
};

// one expert tensor of a MoE layer, [ne0, ne1, n_expert]
struct moe_flash_tensor {
    ggml_tensor *      w;     // the model tensor (lazily mapped; the fallback path reads it)
    size_t             offs;  // file offset of its data
    std::vector<float> scale; // per-expert scale applied by mul_mat_id (n_expert values), empty = none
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
    void begin_ubatch(uint32_t n_tokens, const int32_t * pos, const int8_t * output);

    // called by build_moe_ffn for layer il with the selected experts
    // ids: I32 [n_expert_used, n_rows], weights: F32 [1, n_expert_used, n_rows] or [n_expert_used, n_rows]
    // returns the real ids for scales, biases and norms; *slots is set to the slot ids
    // for the expert matmuls when this layer runs from the pool, else nullptr
    ggml_tensor * build_route(ggml_context * ctx, int il, ggml_tensor * ids, ggml_tensor * weights, ggml_tensor ** slots);

    // the pool copy of model tensor w and its slot-ordered scales (nullptr if w is not pooled / has no scale)
    ggml_tensor * pool_of(const ggml_tensor * w) const;
    ggml_tensor * pool_scale_of(const ggml_tensor * w) const;

    uint32_t n_slots() const { return n_slot; }

    struct stats {
        uint64_t hits = 0, misses = 0, decode_hits = 0, decode_misses = 0;
        uint64_t bytes_read = 0, fallback_ubatches = 0;
        std::vector<float> read_ms; // one entry per expert fill
    };
    const stats & get_stats() const { return st; }

private:
    struct layer {
        moe_flash_engine *            engine = nullptr;
        uint32_t                      il     = 0;
        std::vector<moe_flash_tensor> tensors;
        std::vector<ggml_tensor *>    pool;       // per tensor: [ne0, ne1, n_slot]
        std::vector<ggml_tensor *>    pool_scale; // per tensor: [n_slot] or nullptr
        std::vector<int32_t>          slot_of;    // [n_expert], -1 = not resident
        std::vector<int32_t>          expert_of;  // [n_slot], -1 = free
        std::vector<uint32_t>         used_at;    // [n_slot], ubatch that last used the slot
        std::unique_ptr<moe_flash_policy> policy;
    };

    static void route_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, int ith, int nth, void * userdata);
    bool fits(int64_t n_rows) const; // whether a layer with n_rows rows runs from the pool
    void remap(layer & L, const ggml_tensor * ids, ggml_tensor * dst);
    int  take_slot(layer & L);
    void fill_slot(layer & L, int slot, int expert);
    void read_exact(void * dst, size_t offs, size_t size);
    void drop_mapped_experts();
    void trace_rows(uint32_t il, const ggml_tensor * ids, const ggml_tensor * weights);

    uint32_t n_expert;
    uint32_t n_used;
    bool     flash  = false; // --moe-flash: print metrics
    uint32_t n_slot = 0;     // 0 = no pool

    std::vector<layer>                                 layers;
    std::unordered_map<const ggml_tensor *, std::pair<uint32_t, uint32_t>> pooled; // model tensor -> (layer, tensor index)
    ggml_context *                                     pool_ctx = nullptr;
    ggml_backend_buffer *                              pool_buf = nullptr;
    std::unique_ptr<moe_trace_writer>                  trace;

    // reads
    int                  fd     = -1;
    bool                 direct = false;
    uint8_t *            bounce = nullptr; // aligned buffer for direct reads
    size_t               bounce_size = 0;

    // current ubatch
    uint32_t             ubatch = UINT32_MAX; // first begin_ubatch() makes it 0
    bool                 fallback = false;    // the current ubatch reads (some) experts through the mmap
    std::vector<int32_t> pos;
    std::vector<int32_t> out_rows; // ubatch rows that produce output, in order

    stats st;
};

// creates the engine for a context (see moe-flash-model.cpp); nullptr when neither --moe-trace nor --moe-flash is on
std::unique_ptr<moe_flash_engine> moe_flash_init(const llama_model & model, const llama_context_params & params);
