#pragma once

// Binary routing trace written by --moe-trace FILE. Little-endian.
//
//   header  : moe_trace_header (32 bytes)
//   records : moe_trace_record_head followed by
//             int32 ids[n_expert_used] and float weights[n_expert_used]
//
// One record per (ubatch, MoE layer, token row). Layers without experts
// produce no records. If a layer selects fewer than n_expert_used experts,
// the unused ids are -1 and their weights 0.
//
// A ubatch with n_rows > 1 is prompt processing (or several sequences
// decoding together, e.g. llama-server with parallel slots); n_rows == 1 is
// single-sequence generation. The common warmup decode (bos+eos) is
// recorded as ubatch 0 unless --no-warmup is given.
// tools/trace/read_trace.py reads this format.

#include <cstdint>
#include <cstdio>
#include <string>

constexpr char     MOE_TRACE_MAGIC[8] = {'M', 'O', 'E', 'T', 'R', 'A', 'C', 'E'};
constexpr uint32_t MOE_TRACE_VERSION  = 1;

struct moe_trace_header {
    char     magic[8];
    uint32_t version;
    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t record_size; // bytes per record, including ids and weights
    uint32_t reserved;
};
static_assert(sizeof(moe_trace_header) == 32, "trace header layout");

struct moe_trace_record_head {
    uint32_t ubatch; // index of the ubatch since the context was created
    uint32_t row;    // token row within the ubatch
    uint32_t n_rows; // tokens in the ubatch
    int32_t  pos;    // position of the token in its sequence
    uint32_t layer;
};
static_assert(sizeof(moe_trace_record_head) == 20, "trace record layout");

class moe_trace_writer {
public:
    // throws std::runtime_error if the file cannot be opened
    moe_trace_writer(const std::string & path, uint32_t n_layer, uint32_t n_expert, uint32_t n_expert_used);
    ~moe_trace_writer();

    // ids and weights hold n_used entries; n_used <= n_expert_used
    void write(const moe_trace_record_head & head, const int32_t * ids, const float * weights, uint32_t n_used);
    void flush();

private:
    FILE *   f = nullptr;
    uint32_t n_expert_used;
};
