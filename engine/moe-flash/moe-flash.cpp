#include "moe-flash.h"

#include "ggml.h"

#include <cstring>

moe_flash_engine::moe_flash_engine(const moe_flash_params & params, uint32_t n_layer, uint32_t n_expert, uint32_t n_expert_used) {
    layers.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        layers[il] = { this, il };
    }
    if (!params.trace_path.empty()) {
        trace = std::make_unique<moe_trace_writer>(params.trace_path, n_layer, n_expert, n_expert_used);
    }
}

void moe_flash_engine::begin_ubatch(uint32_t n_tokens, const int32_t * ubatch_pos, const int8_t * output) {
    if (trace) {
        trace->flush(); // previous ubatch is complete; keeps the file usable if the process is killed
    }
    ubatch++;
    pos.assign(ubatch_pos, ubatch_pos + n_tokens);
    out_rows.clear();
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (output && output[i]) {
            out_rows.push_back((int32_t) i);
        }
    }
}

ggml_tensor * moe_flash_engine::build_route(ggml_context * ctx, int il, ggml_tensor * ids, ggml_tensor * weights) {
    if (!trace || il < 0 || il >= (int) layers.size()) {
        return ids;
    }
    // ggml_map_custom2 allocates a new contiguous I32 tensor shaped like ids (which is usually a
    // strided view of the argsort). Custom ops only run on the CPU backend; the scheduler copies
    // ids and weights to host memory first when the router ran on a GPU.
    return ggml_map_custom2(ctx, ids, weights, route_op, 1, &layers[il]);
}

void moe_flash_engine::route_op(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * weights, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * ref = static_cast<const layer_ref *>(userdata);

    // identity: copy the strided ids into the contiguous output
    const int64_t n_used = ids->ne[0];
    const int64_t n_rows = ids->ne[1];
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t j = 0; j < n_used; ++j) {
            const char * src = (const char *) ids->data + j*ids->nb[0] + r*ids->nb[1];
            std::memcpy((char *) dst->data + j*dst->nb[0] + r*dst->nb[1], src, sizeof(int32_t));
        }
    }

    ref->engine->trace_rows(ref->il, ids, weights);
}

void moe_flash_engine::trace_rows(uint32_t il, const ggml_tensor * ids, const ggml_tensor * weights) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && weights->type == GGML_TYPE_F32);

    const int64_t n_used = ids->ne[0];
    const int64_t n_rows = ids->ne[1];

    // weights are [1, n_used, n_rows] (as built by build_moe_ffn) or [n_used, n_rows]
    const bool   w3d     = weights->ne[0] == 1;
    const size_t w_nb_j  = w3d ? weights->nb[1] : weights->nb[0];
    const size_t w_nb_r  = w3d ? weights->nb[2] : weights->nb[1];
    GGML_ASSERT((w3d ? weights->ne[1] : weights->ne[0]) == n_used);

    // The last layer of most models only computes the rows that produce output
    // (inp_out_ids), so its rows are the ubatch's output rows, not all rows.
    const bool all_rows = n_rows == (int64_t) pos.size();
    GGML_ASSERT(all_rows || n_rows == (int64_t) out_rows.size());

    std::vector<int32_t> id_row(n_used);
    std::vector<float>   w_row (n_used);

    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::memcpy(&id_row[j], (const char *) ids->data     + j*ids->nb[0] + r*ids->nb[1], sizeof(int32_t));
            std::memcpy(&w_row[j],  (const char *) weights->data + j*w_nb_j     + r*w_nb_r,     sizeof(float));
        }
        const uint32_t row = all_rows ? (uint32_t) r : (uint32_t) out_rows[r];

        moe_trace_record_head head = {};
        head.ubatch = ubatch;
        head.row    = row;
        head.n_rows = (uint32_t) pos.size();
        head.pos    = pos[row];
        head.layer  = il;
        trace->write(head, id_row.data(), w_row.data(), (uint32_t) n_used);
    }
}
