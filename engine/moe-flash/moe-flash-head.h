#pragma once

// Two-stage output head (docs/notebook/06-toward-the-limit.md). A model whose head is a large, finely
// quantized matrix (Gemma 4: the tied token embedding, 262,144 x 2,816 in Q6_K, 606 MB) reads all of it for
// every decoded token. Here a Q4_0 copy (repacked like the core weights) scores every token first; the best
// candidates are then scored again with the model's own head rows, with the same kernels as the stock
// matmul, so their logits are bit-identical to stock. All other tokens keep the Q4_0 logit.
// The argmax equals stock's whenever stock's top token is among the candidates.

#include <atomic>
#include <cstdint>
#include <memory>

struct ggml_context;
struct ggml_tensor;
struct ggml_backend_buffer;

class moe_flash_head {
public:
    // output: the model's head [n_embd, n_vocab] on the CPU; n_cand: candidates per output row (in total);
    // check: also score every token exactly and count the rows whose exact top token was not a candidate
    // type: the screen's quant type (default Q4_0; MOE_FLASH_HEAD_SCREEN_TYPE); returns nullptr if the head is not a
    // quantized type with larger rows than the screen's, or if the type cannot be quantized without an importance matrix;
    // cache: file to read the screen from if it holds one for this head and type, else to write it to
    // (MOE_FLASH_HEAD_SCREEN_CACHE; nullptr = always build)
    static std::unique_ptr<moe_flash_head> create(const ggml_tensor * output, int n_cand, bool check, int type = 2 /* GGML_TYPE_Q4_0 */,
                                                  const char * cache = nullptr);
    ~moe_flash_head(); // prints the metric lines

    // logits [n_vocab, n_rows] for hidden states cur [n_embd, n_rows]
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * output);
    // "read", "built" or "write failed"; nullptr = no cache file
    const char * cache_status() const { return cache_state; }

private:
    static void op(ggml_tensor * dst, const ggml_tensor * approx, const ggml_tensor * h, const ggml_tensor * w, int ith, int nth, void * userdata);

    ggml_context *        ctx    = nullptr;
    ggml_backend_buffer * buf    = nullptr;
    ggml_tensor *         screen = nullptr; // [n_embd, n_vocab], Q4_0 by default
    int                   n_cand = 0;
    bool                  check  = false;
    double                build_ms = 0;
    const char *          cache_state = nullptr; // "read", "built" or "write failed"; nullptr = no cache file
    std::atomic<uint64_t> rows{0}, checked{0}, missed{0};
};
