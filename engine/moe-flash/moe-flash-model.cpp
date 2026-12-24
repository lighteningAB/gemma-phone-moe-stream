// Builds the engine from a loaded llama_model: finds each MoE layer's expert
// tensors, their offsets in the GGUF file and their per-expert scales.

#include "moe-flash.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <stdexcept>
#include <strings.h>

#ifdef MOE_FLASH_OPENCL
#include "ggml-opencl.h"

// GPU staging device: Q4_0 MoE weight tensors of the OpenCL backend, mapped in the Adreno kernels' layout
static bool cl_stage_map(void * ctx, ggml_tensor * t, moe_stage_region r[2]) {
    ggml_opencl_moe_q4_0_regions R;
    if (!ggml_backend_opencl_moe_q4_0_map((ggml_backend_t) ctx, t, &R)) {
        return false;
    }
    r[0] = { R.d, R.size_d };
    r[1] = { R.q, R.size_q };
    return true;
}

static void cl_stage_unmap(void * ctx, ggml_tensor * t, moe_stage_region r[2]) {
    ggml_opencl_moe_q4_0_regions R = { r[0].p, r[0].size, r[1].p, r[1].size };
    ggml_backend_opencl_moe_q4_0_unmap((ggml_backend_t) ctx, t, &R);
    r[0] = {};
    r[1] = {};
}
#endif

// host test device (MOE_FLASH_GPU_STAGE=host): staging tensors in host memory, in the model file's layout.
// It runs the same graph layout, ops and fills as the OpenCL device on a build without OpenCL (scripts/test-engine.sh).
static bool host_stage_map(void *, ggml_tensor * t, moe_stage_region r[2]) {
    r[0] = { t->data, ggml_nbytes(t) };
    r[1] = {};
    return true;
}

static void host_stage_unmap(void *, ggml_tensor *, moe_stage_region r[2]) {
    r[0] = {};
    r[1] = {};
}

std::unique_ptr<moe_flash_engine> moe_flash_init(const llama_model & model, const llama_context_params & cp,
                                                 ggml_backend ** backends, size_t n_backends) {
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
        // op offload: would a device backend take a big prompt batch's expert matmul? The scheduler would then copy
        // the staging tensors to it (the staging ring leaves their bytes elsewhere). Metal does; OpenCL never offloads.
        if (cp.op_offload && n_backends > 0) {
            ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
            ggml_context * pc = ggml_init(ip);
            ggml_tensor * as  = ggml_new_tensor_3d(pc, GGML_TYPE_Q4_0, 256, 256, hp.n_expert);
            ggml_tensor * b   = ggml_new_tensor_3d(pc, GGML_TYPE_F32, 256, 1, 4096);
            ggml_tensor * ids = ggml_new_tensor_2d(pc, GGML_TYPE_I32, hp.n_expert_used_max(), 4096);
            ggml_tensor * op  = ggml_mul_mat_id(pc, as, b, ids);
            for (size_t i = 0; i < n_backends; ++i) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
                p.offload |= dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && ggml_backend_dev_offload_op(dev, op);
            }
            ggml_free(pc);
        }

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
                if (ggml_tensor * s = model.w_scales.get(w)) {
                    t.scale_t = s;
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

        // GPU staging, off unless the context parameters or MOE_FLASH_GPU_STAGE name the expert file in the GPU layout
        // (or "host"). Parameters win: with moe_flash_gpu_stage set (also to ""), the environment is not read, so two
        // contexts of one process (the hybrid's prompt context and its decode context) do not share these switches.
        std::string gs;
        int         gs_sets = 1;
        if (cp.moe_flash_gpu_stage) {
            gs           = cp.moe_flash_gpu_stage;
            gs_sets      = cp.moe_flash_gpu_stage_sets;
            p.stage_only = cp.moe_flash_stage_only; // the engine refuses it without a staging file
        } else {
            if (const char * so = getenv("MOE_FLASH_STAGE_ONLY"); so && atoi(so) != 0) {
                p.stage_only = true;
            }
            if (const char * e = getenv("MOE_FLASH_GPU_STAGE")) {
                gs = e;
            }
            if (const char * n = getenv("MOE_FLASH_GPU_STAGE_SETS")) {
                gs_sets = atoi(n);
            }
        }
        if (!gs.empty() && (p.pool_bytes > 0 || p.stage_only)) {
            p.gpu_stage_path = gs;
            p.gpu_stage_sets = gs_sets;
            if (p.gpu_stage_path == "host") {
                p.gpu_stage_dev.buft  = ggml_backend_cpu_buffer_type();
                p.gpu_stage_dev.map   = host_stage_map;
                p.gpu_stage_dev.unmap = host_stage_unmap;
                p.gpu_stage_dev.plain = true;
            }
#ifdef MOE_FLASH_OPENCL
            for (size_t i = 0; i < n_backends && !p.gpu_stage_dev.map; ++i) {
                if (ggml_backend_is_opencl(backends[i])) {
                    p.gpu_stage_dev.ctx   = backends[i];
                    p.gpu_stage_dev.buft  = ggml_backend_get_default_buffer_type(backends[i]); // ggml_backend_opencl_buffer_type() is declared but not defined
                    p.gpu_stage_dev.map   = cl_stage_map;
                    p.gpu_stage_dev.unmap = cl_stage_unmap;
                    // the batched GEMM with int8 dot products (Gate 1: 30.5 ms against 120 ms per layer, 0.41% error);
                    // GGML_OPENCL_Q4_0_MOE_DP4A=0 in the environment still selects the fp16 kernel
                    ggml_backend_opencl_set_moe_q4_0_dp4a(backends[i], 1);
                }
            }
#else
            (void) backends;
            (void) n_backends;
#endif
            LLAMA_LOG_INFO("%s: moe-flash GPU staging from %s, %d set(s)\n", __func__, gs.c_str(), p.gpu_stage_sets == 2 ? 2 : 1);
        }
    }

    auto engine = std::make_unique<moe_flash_engine>(p, hp.n_expert, hp.n_expert_used_max(), std::move(layers));
    if (const char * hs = getenv("MOE_FLASH_HEAD_SCREEN"); cp.moe_flash && !p.stage_only && hs && atoi(hs) > 0) {
        const char * chk = getenv("MOE_FLASH_HEAD_CHECK");
        // the exact rows come from the input embedding: the same matrix as a tied head, and kept in the file's
        // plain layout (the head itself may sit in a repacked buffer, which has no per-row access)
        const ggml_tensor * rows = model.tok_embd;
        if (rows && model.output && rows->type == model.output->type && rows->ne[0] == model.output->ne[0] && rows->ne[1] == model.output->ne[1] &&
                rows->buffer && std::string(ggml_backend_buffer_name(rows->buffer)).rfind("CPU", 0) == 0 &&
                std::string(ggml_backend_buffer_name(rows->buffer)).find("REPACK") == std::string::npos) {
            LLAMA_LOG_INFO("%s: moe-flash head screen: exact rows from %s in buffer %s\n", __func__, ggml_get_name(rows), ggml_backend_buffer_name(rows->buffer));
            // MOE_FLASH_HEAD_SCREEN_TYPE: the screen's ggml type name (default q4_0; notebook 06, section 18)
            int type = GGML_TYPE_Q4_0;
            if (const char * ty = getenv("MOE_FLASH_HEAD_SCREEN_TYPE"); ty && *ty) {
                type = GGML_TYPE_COUNT;
                for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
                    const char * nm = ggml_type_name((ggml_type) i);
                    if (nm && strcasecmp(nm, ty) == 0) {
                        type = i;
                    }
                }
            }
            auto head = moe_flash_head::create(rows, atoi(hs), chk && atoi(chk) != 0, type, getenv("MOE_FLASH_HEAD_SCREEN_CACHE"));
            if (!head) {
                LLAMA_LOG_WARN("%s: moe-flash head screen: type %s not usable, screen off\n", __func__, getenv("MOE_FLASH_HEAD_SCREEN_TYPE") ? getenv("MOE_FLASH_HEAD_SCREEN_TYPE") : "q4_0");
            }
            engine->set_head(std::move(head));
        }
    }
    if (const char * q8 = getenv("MOE_FLASH_LOOKAHEAD_Q8"); cp.moe_flash && !p.stage_only && q8 && atoi(q8) != 0) {
        std::vector<const ggml_tensor *> routers(hp.n_layer_all, nullptr);
        for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
            routers[il] = model.layers[il].ffn_gate_inp;
        }
        engine->build_la_routers(routers);
    }
    if (cp.moe_flash) {
        LLAMA_LOG_INFO("%s: moe-flash %s: %u slots per layer, policy %s, %d I/O threads%s%s\n", __func__, p.model_path.c_str(),
                engine->n_slots(), p.policy.c_str(), p.io_threads, p.direct ? ", direct reads" : "", p.stage_only ? ", stage only (no pool)" : "");
    }
    return engine;
}
