#include "moe-trace.h"

#include <cstring>
#include <stdexcept>
#include <vector>

moe_trace_writer::moe_trace_writer(const std::string & path, uint32_t n_layer, uint32_t n_expert, uint32_t n_expert_used)
    : n_expert_used(n_expert_used) {
    f = std::fopen(path.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("moe-trace: cannot open " + path);
    }
    std::setvbuf(f, nullptr, _IOFBF, 1 << 20);

    moe_trace_header h = {};
    std::memcpy(h.magic, MOE_TRACE_MAGIC, sizeof(h.magic));
    h.version       = MOE_TRACE_VERSION;
    h.n_layer       = n_layer;
    h.n_expert      = n_expert;
    h.n_expert_used = n_expert_used;
    h.record_size   = sizeof(moe_trace_record_head) + n_expert_used * (sizeof(int32_t) + sizeof(float));
    std::fwrite(&h, sizeof(h), 1, f);
}

moe_trace_writer::~moe_trace_writer() {
    if (f) {
        std::fclose(f);
    }
}

void moe_trace_writer::write(const moe_trace_record_head & head, const int32_t * ids, const float * weights, uint32_t n_used) {
    if (n_used > n_expert_used) {
        n_used = n_expert_used;
    }
    std::vector<int32_t> id_buf(n_expert_used, -1);
    std::vector<float>   w_buf (n_expert_used, 0.0f);
    std::memcpy(id_buf.data(), ids,     n_used * sizeof(int32_t));
    std::memcpy(w_buf.data(),  weights, n_used * sizeof(float));

    std::fwrite(&head,         sizeof(head),    1,             f);
    std::fwrite(id_buf.data(), sizeof(int32_t), n_expert_used, f);
    std::fwrite(w_buf.data(),  sizeof(float),   n_expert_used, f);
}

void moe_trace_writer::flush() {
    std::fflush(f);
}
