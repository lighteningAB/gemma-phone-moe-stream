// moe-gpu-layout.h: the byte layout the Adreno MoE Q4_0 kernels read, a CPU converter to it, and the format of an
// expert file that holds layers in that layout ("GPU-layout expert file"). No GPU and no ggml needed.
//
// ---------------------------------------------------------------------------------------------------------------
// 1. Source: plain Q4_0 (GGUF)
// ---------------------------------------------------------------------------------------------------------------
// An expert tensor is [ne0, ne1, ne2] = [inputs, outputs, experts], stored expert by expert, row by row
// (row = one output), a row being ne0 / 32 blocks of 18 bytes:
//     struct block_q4_0 { ggml_half d; uint8_t qs[16]; };   // qs[j]: low nibble = element j, high = element j + 16
// Gemma 4 26B: ffn_gate_up_exps [2816, 1408, 128] (285,474,816 bytes), ffn_down_exps [704, 2816, 128] (142,737,408).
//
// ---------------------------------------------------------------------------------------------------------------
// 2. Destination: the layout of kernel_convert_block_q4_0_trans4_ns (ggml-opencl, "trans4_ns")
// ---------------------------------------------------------------------------------------------------------------
// Per tensor two regions. nb = ne0 / 32 (blocks per row), e = expert, r = row (output), b = block in the row.
//   scales region ("d"), ne2 * nb * ne1 halves (2 bytes each, the source d unchanged):
//       d[(e * nb + b) * ne1 + r]
//   quants region ("q"), ne2 * nb * ne1 * 4 uint32 (little-endian):
//       q[((e * nb + b) * 4 + j) * ne1 + r]      j = 0..3
//     word j of (e, b, r) holds elements 8j .. 8j+7 of the block in natural order, 4 bits each:
//       byte m of the word = element(8j + 2m) | element(8j + 2m + 1) << 4
//     (the 16 "natural order" bytes of a block are n[m] = (qs[2m] & 15) | (qs[2m+1] & 15) << 4 for m < 8 and
//      n[8 + m] = (qs[2m] >> 4) | (qs[2m+1] & 0xF0); word j = n[4j .. 4j+3])
// So the tensor is transposed (rows innermost) and each expert is one contiguous piece of each region:
//   gate_up: 247,808 bytes of scales (60.5 pages of 4,096) + 1,982,464 bytes of quants (484 pages) per expert
//   down:    123,904 bytes of scales (30.25 pages)         +   991,232 bytes of quants (242 pages) per expert
// Whole regions (128 experts) are whole pages: 31,719,424 / 253,755,392 / 15,859,712 / 126,877,696 bytes.
// The backend keeps the two regions as sub-buffers of the tensor's buffer: d at the tensor's offset, q right after
// it (both rounded up to CL_DEVICE_MEM_BASE_ADDR_ALIGN / 8), and reads q through a 1D image of uint32.
//
// ---------------------------------------------------------------------------------------------------------------
// 3. File format "MOEGPUX1" (little-endian; every region starts at a multiple of `align` = 4,096 bytes)
// ---------------------------------------------------------------------------------------------------------------
//   offset 0: file_header (64 bytes), then n_layers x layer_entry (88 bytes each), zero padding up to header_bytes
//   then per layer, in the order of the table, five regions, each padded with zeros to a multiple of `align`:
//       0 gate_up scales   1 gate_up quants   2 down scales   3 down quants   4 down per-expert scale (f32[n_expert],
//                                                                              blk.N.ffn_down_exps.scale; size 0 if absent)
//   Regions 0-3 are byte images of the GPU regions above, so a read of [off + x, off + x + n) can land directly at
//   (mapped region pointer + x). With O_DIRECT, x and n must be multiples of 4,096 and so must the destination address:
//   whole regions and whole quant experts satisfy that as they are; a single expert's scales do not (60.5 / 30.25 pages),
//   so a per-expert read of scales is widened to whole pages; the extra bytes it writes are the neighbouring experts'
//   own scales of the same layer, i.e. harmless.
//   Gemma 4 26B: 428,212,224 bytes of regions 0-3 + 4,096 for region 4 per layer; 30 layers = 12,846,493,696 bytes + header.
#pragma once

#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace moe_gpu_layout {

static const char     MAGIC[8]  = { 'M', 'O', 'E', 'G', 'P', 'U', 'X', '1' };
static const uint32_t VERSION   = 1;
static const uint32_t ALIGN     = 4096;
static const int      N_REGIONS = 5; // gu_d, gu_q, dn_d, dn_q, dn_scale

struct file_header {       // 64 bytes
    char     magic[8];     // "MOEGPUX1"
    uint32_t version;      // 1
    uint32_t header_bytes; // header + layer table, padded to align (data starts here)
    uint32_t align;        // 4096
    uint32_t n_layers;     // entries in the table
    uint32_t n_expert;     // 128
    uint32_t n_embd;       // 2816: inputs of gate_up, outputs of down
    uint32_t n_ff;         // 704: inputs of down; gate_up has 2 * n_ff outputs
    uint32_t src_type;     // 2 = GGML_TYPE_Q4_0
    uint64_t layer_bytes;  // bytes of one layer's regions including padding
    uint64_t file_bytes;   // total size
    uint64_t reserved;
};

struct layer_entry {       // 88 bytes
    uint32_t layer;        // block index N of blk.N
    uint32_t flags;        // bit 0: region 4 (down scale) present
    uint64_t off[N_REGIONS];  // file offset of each region
    uint64_t size[N_REGIONS]; // size in bytes without padding
};

static_assert(sizeof(file_header) == 64, "file_header");
static_assert(sizeof(layer_entry) == 88, "layer_entry");

inline size_t pad(size_t n) { return (n + ALIGN - 1) & ~(size_t) (ALIGN - 1); }
inline size_t d_bytes(int64_t ne0, int64_t ne1, int64_t ne2) { return (size_t) (ne0 / 32) * ne1 * ne2 * 2; }
inline size_t q_bytes(int64_t ne0, int64_t ne1, int64_t ne2) { return (size_t) (ne0 / 32) * ne1 * ne2 * 16; }

// Reference converter (plain C++): experts [e0, e1) of a plain Q4_0 tensor -> the two regions. src, dst_d and dst_q
// point at the start of the tensor / of the regions (expert 0).
inline void convert_scalar(const uint8_t * src, int64_t ne0, int64_t ne1, int e0, int e1, uint8_t * dst_d, uint8_t * dst_q) {
    const int64_t nb = ne0 / 32;
    for (int64_t e = e0; e < e1; ++e) {
        for (int64_t r = 0; r < ne1; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t * blk = src + ((e * ne1 + r) * nb + b) * 18;
                memcpy(dst_d + 2 * ((e * nb + b) * ne1 + r), blk, 2);
                const uint8_t * qs = blk + 2;
                uint8_t n[16];
                for (int m = 0; m < 8; ++m) {
                    n[m]     = (uint8_t) ((qs[2 * m] & 0x0F) | ((qs[2 * m + 1] & 0x0F) << 4));
                    n[8 + m] = (uint8_t) ((qs[2 * m] >> 4) | (qs[2 * m + 1] & 0xF0));
                }
                for (int j = 0; j < 4; ++j) {
                    memcpy(dst_q + 4 * (((e * nb + b) * 4 + j) * ne1 + r), n + 4 * j, 4);
                }
            }
        }
    }
}

// Same result, NEON, four rows at a time (ne1 must be a multiple of 4; falls back to the scalar code otherwise).
// It walks the source in file order (sequential reads) and writes nb * 5 slowly advancing output streams.
inline void convert(const uint8_t * src, int64_t ne0, int64_t ne1, int e0, int e1, uint8_t * dst_d, uint8_t * dst_q) {
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (ne1 % 4 != 0) {
        convert_scalar(src, ne0, ne1, e0, e1, dst_d, dst_q);
        return;
    }
    const int64_t nb = ne0 / 32;
    const size_t row_bytes = (size_t) nb * 18;
    const uint8x8_t m0f = vdup_n_u8(0x0F), mf0 = vdup_n_u8(0xF0);
    for (int64_t e = e0; e < e1; ++e) {
        for (int64_t r = 0; r < ne1; r += 4) {
            const uint8_t * s0 = src + (size_t) (e * ne1 + r) * row_bytes;
            __builtin_prefetch(s0 + 4 * row_bytes);
            __builtin_prefetch(s0 + 4 * row_bytes + 64);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t * blk[4] = { s0 + b * 18, s0 + row_bytes + b * 18, s0 + 2 * row_bytes + b * 18, s0 + 3 * row_bytes + b * 18 };
                uint16_t d[4];
                uint32x4_t o[4];
                for (int i = 0; i < 4; ++i) {
                    memcpy(&d[i], blk[i], 2);
                    const uint8x16_t v  = vld1q_u8(blk[i] + 2);
                    const uint8x8_t  x0 = vget_low_u8(vuzp1q_u8(v, v)); // qs[0], qs[2], ...
                    const uint8x8_t  x1 = vget_low_u8(vuzp2q_u8(v, v)); // qs[1], qs[3], ...
                    const uint8x8_t  lo = vorr_u8(vand_u8(x0, m0f), vshl_n_u8(x1, 4));
                    const uint8x8_t  hi = vorr_u8(vshr_n_u8(x0, 4), vand_u8(x1, mf0));
                    o[i] = vreinterpretq_u32_u8(vcombine_u8(lo, hi));
                }
                memcpy(dst_d + 2 * ((e * nb + b) * ne1 + r), d, 8);
                // 4 x 4 transpose: word j of rows r .. r+3 -> one 16-byte store per j
                const uint32x4_t t0 = vtrn1q_u32(o[0], o[1]), t1 = vtrn2q_u32(o[0], o[1]);
                const uint32x4_t t2 = vtrn1q_u32(o[2], o[3]), t3 = vtrn2q_u32(o[2], o[3]);
                uint8_t * q = dst_q + 4 * ((size_t) ((e * nb + b) * 4) * ne1 + r);
                const size_t plane = (size_t) ne1 * 4;
                vst1q_u8(q,             vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
                vst1q_u8(q + plane,     vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
                vst1q_u8(q + 2 * plane, vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
                vst1q_u8(q + 3 * plane, vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
            }
        }
    }
#else
    convert_scalar(src, ne0, ne1, e0, e1, dst_d, dst_q);
#endif
}

// Whole tensor on n_threads threads (experts are independent; each thread takes a contiguous range of experts).
inline void convert_mt(const uint8_t * src, int64_t ne0, int64_t ne1, int64_t ne2, uint8_t * dst_d, uint8_t * dst_q, int n_threads, bool scalar = false) {
    n_threads = n_threads < 1 ? 1 : n_threads;
    auto work = [=](int t) {
        const int e0 = (int) (ne2 * t / n_threads), e1 = (int) (ne2 * (t + 1) / n_threads);
        if (scalar) {
            convert_scalar(src, ne0, ne1, e0, e1, dst_d, dst_q);
        } else {
            convert(src, ne0, ne1, e0, e1, dst_d, dst_q);
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < n_threads; ++t) {
        th.emplace_back(work, t);
    }
    work(0);
    for (auto & x : th) {
        x.join();
    }
}

} // namespace moe_gpu_layout
