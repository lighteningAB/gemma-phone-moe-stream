// Builds the engine from a loaded llama_model: finds each MoE layer's expert
// tensors, their offsets in the GGUF file and their per-expert scales.

#include "moe-flash.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <stdexcept>

std::unique_ptr<moe_flash_engine> moe_flash_init(const llama_model & model, const llama_context_params & cp) {
    const auto & hp = model.hparams;
    // no_alloc: the memory-fit pass, which has no tensor data to read
    if (model.no_alloc()) {
        return nullptr;
    }
    if (!cp.moe_flash && model.gguf_kv.count(MOE_FLASH_LAYOUT_KEY)) {
        // the loader would hand the repacked bytes to kernels that expect the plain layout
        throw std::runtime_error("this model file stores its experts repacked (tools/moe-repack): use --moe-flash-mib, or moe-repack --undo");
    }
    if (!cp.moe_trace && !cp.moe_flash) {
        return nullptr;
    }
    if (hp.n_expert == 0) {
        LLAMA_LOG_WARN("%s: model has no experts, --moe-trace / --moe-flash ignored\n", __func__);
        return nullptr;
    }
    if (cp.moe_flash && cp.moe_cache_size > 0) {
        throw std::runtime_error("moe-flash cannot be combined with the MoE cache");
    }

    moe_flash_params p;
    if (cp.moe_trace) {
        p.trace_path = cp.moe_trace;
        LLAMA_LOG_INFO("%s: moe-trace writing %s\n", __func__, cp.moe_trace);
    }

    std::vector<std::vector<moe_flash_tensor>> layers(hp.n_layer_all);
    if (cp.moe_flash) {
        p.model_path = cp.moe_flash;
        p.pool_bytes = cp.moe_flash_size;
        p.policy     = cp.moe_flash_policy ? cp.moe_flash_policy : "lru";
        p.direct     = cp.moe_flash_direct;
        p.io_threads = cp.moe_flash_io_threads > 0 ? cp.moe_flash_io_threads : 4;
        p.overlap    = !cp.moe_flash_no_overlap;
        p.concurrent = cp.moe_flash_concurrent;

        gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(p.model_path.c_str(), gp);
        if (!g) {
            throw std::runtime_error("moe-flash: cannot read the GGUF header of " + p.model_path);
        }
        if (gguf_find_key(g, "split.count") >= 0) {
            gguf_free(g);
            throw std::runtime_error("moe-flash: split GGUF files are not supported");
        }
        if (const int64_t k = gguf_find_key(g, MOE_FLASH_LAYOUT_KEY); k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING) {
            p.expert_layout = gguf_get_val_str(g, k);
        }
        for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
            const llama_layer & l = model.layers[il];
            for (ggml_tensor * w : { l.ffn_gate_up_exps, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps }) {
                if (!w) {
                    continue;
                }
                const int64_t id = gguf_find_tensor(g, ggml_get_name(w));
                if (id < 0) {
                    gguf_free(g);
                    throw std::runtime_error(std::string("moe-flash: tensor not in file: ") + ggml_get_name(w));
                }
                moe_flash_tensor t = { w, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), {} };
                if (const ggml_tensor * s = model.w_scales.get(w)) {
                    // mul_mat_id indexes a per-expert scale by the matmul ids, so the pool keeps its own copy in slot order
                    std::vector<float> v(ggml_nelements(s));
                    if (s->type != GGML_TYPE_F32 || (v.size() != 1 && v.size() != hp.n_expert)) {
                        gguf_free(g);
                        throw std::runtime_error(std::string("moe-flash: unsupported scale shape for ") + ggml_get_name(w));
                    }
                    ggml_backend_tensor_get(s, v.data(), 0, ggml_nbytes(s));
                    t.scale = v.size() == 1 ? std::vector<float>(hp.n_expert, v[0]) : v;
                }
                layers[il].push_back(std::move(t));
            }
        }
        gguf_free(g);
    }

    auto engine = std::make_unique<moe_flash_engine>(p, hp.n_expert, hp.n_expert_used_max(), std::move(layers));
    if (const char * hs = getenv("MOE_FLASH_HEAD_SCREEN"); cp.moe_flash && hs && atoi(hs) > 0) {
        const char * chk = getenv("MOE_FLASH_HEAD_CHECK");
        // the exact rows come from the input embedding: the same matrix as a tied head, and kept in the file's
        // plain layout (the head itself may sit in a repacked buffer, which has no per-row access)
        const ggml_tensor * rows = model.tok_embd;
        if (rows && model.output && rows->type == model.output->type && rows->ne[0] == model.output->ne[0] && rows->ne[1] == model.output->ne[1] &&
                rows->buffer && std::string(ggml_backend_buffer_name(rows->buffer)).rfind("CPU", 0) == 0 &&
                std::string(ggml_backend_buffer_name(rows->buffer)).find("REPACK") == std::string::npos) {
            LLAMA_LOG_INFO("%s: moe-flash head screen: exact rows from %s in buffer %s\n", __func__, ggml_get_name(rows), ggml_backend_buffer_name(rows->buffer));
            engine->set_head(moe_flash_head::create(rows, atoi(hs), chk && atoi(chk) != 0));
        }
    }
    if (const char * q8 = getenv("MOE_FLASH_LOOKAHEAD_Q8"); cp.moe_flash && q8 && atoi(q8) != 0) {
        std::vector<const ggml_tensor *> routers(hp.n_layer_all, nullptr);
        for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
            routers[il] = model.layers[il].ffn_gate_inp;
        }
        engine->build_la_routers(routers);
    }
    if (cp.moe_flash) {
        LLAMA_LOG_INFO("%s: moe-flash %s: %u slots per layer, policy %s, %d I/O threads%s\n", __func__, p.model_path.c_str(),
                engine->n_slots(), p.policy.c_str(), p.io_threads, p.direct ? ", direct reads" : "");
    }
    return engine;
}
