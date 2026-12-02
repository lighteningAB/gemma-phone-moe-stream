#pragma once

// Expert-streaming engine, owned by llama_context (see docs/design.md).
//
// M1: tracing only. build_route() inserts an identity op between the
// router's top-k and the expert matmuls that records (ids, weights) per
// token row. Later milestones turn the same op into the slot remap.

#include "moe-trace.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

struct moe_flash_params {
    std::string trace_path; // --moe-trace FILE; empty = no trace
};

class moe_flash_engine {
public:
    moe_flash_engine(const moe_flash_params & params, uint32_t n_layer, uint32_t n_expert, uint32_t n_expert_used);

    // called by llama_context before each ubatch is computed
    // pos and output are the ubatch's arrays, n_tokens entries each (output may be null)
    void begin_ubatch(uint32_t n_tokens, const int32_t * pos, const int8_t * output);

    // called by build_moe_ffn for layer il with the selected experts
    // ids: I32 [n_expert_used, n_rows], weights: F32 [1, n_expert_used, n_rows] or [n_expert_used, n_rows]
    // returns the ids the expert matmuls should use
    ggml_tensor * build_route(ggml_context * ctx, int il, ggml_tensor * ids, ggml_tensor * weights);

private:
    // ggml op userdata: one entry per layer, so the pointers stay valid for the graph's lifetime
    struct layer_ref {
        moe_flash_engine * engine;
        uint32_t           il;
    };

    static void route_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, int ith, int nth, void * userdata);
    void trace_rows(uint32_t il, const ggml_tensor * ids, const ggml_tensor * weights);

    std::vector<layer_ref>            layers;
    std::unique_ptr<moe_trace_writer> trace;

    // current ubatch
    uint32_t             ubatch = UINT32_MAX; // first begin_ubatch() makes it 0
    std::vector<int32_t> pos;
    std::vector<int32_t> out_rows; // ubatch rows that produce output, in order
};
