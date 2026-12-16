// moe-gpu-bench: Gate 1 of "routed experts on the Adreno GPU during prefill".
//
// Reads ONE layer's ffn_gate_up_exps and ffn_down_exps (plain Q4_0) from the GGUF, builds the routed-expert part
// of the Gemma 4 graph for N prompt rows with k experts per row (as build_moe_ffn in src/llama-graph.cpp does:
// argsort top-k ids -> MUL_MAT_ID gate_up -> two views -> GEGLU split -> MUL_MAT_ID down -> MUL by the router
// weights -> k views -> k-1 adds), and times it on
//   (a) the OpenCL backend (Adreno), with a blocking finish after every compute,
//   (b) the CPU backend, plain Q4_0 and the repacked layout (CPU_REPACK buffer, what the engine's staging uses),
//   (c) ggml_backend_tensor_set of the two expert tensors into OpenCL memory (the "upload"),
//   (d) a plain memcpy of the same bytes.
// It compares the GPU output against the CPU plain-Q4_0 output and lists the OpenCL kernels that were enqueued.
//
//   moe-gpu-bench --model FILE.gguf [--ids IDS.bin] [--layer 14] [--n 512] [--k 8] [--reps 5] [--threads 6]
//                 [--spoof 830|none] [--phases memcpy,gpu,cpu,cpur] [--uploads 3] [--ids-mode topk|direct]
//                 [--wname real|as] [--verify-upload 0|1] [--fix-cvt 0|1] [--hostptr-mb MB]
//
// --ids: file from make_ids.py (one layer of a real routing trace). Without it: a skewed synthetic routing.
// --spoof 830: the backend classes the Adreno 825 as ADRENO_UNKNOWN, which turns its batched MoE kernels off
//   (ggml-opencl.cpp get_adreno_gpu_gen / use_adreno_moe_kernels). This tool defines clGetDeviceInfo itself and
//   rewrites "825" to the given number in CL_DEVICE_NAME and CL_DEVICE_VERSION, so that the backend takes the
//   A8X paths. Nothing in third_party is changed. "none" leaves the strings alone (generic MUL_MAT_ID kernel).
// --ids-mode topk (default): the ids come from ggml_argsort_top_k over a tensor named ffn_moe_probs, as in the
//   model graph (on OpenCL that argsort is what triggers the router re-sort for the MoE GEMM).
//   direct: the ids are an input tensor [n_expert, N] viewed as [k, N] (the test-backend-ops pattern).
// --wname real (default): weights are named blk.L.ffn_*_exps.weight; as: the name also contains "as", which
//   makes the backend re-sort the router on every MUL_MAT_ID call.
// --fix-cvt 1: replace the backend's Q4_0 MoE weight-conversion kernel by an alias-free copy at enqueue time (see
//   k_cvt_fixed_src: the stock kernel gives wrong weights on the Adreno 825's compiler).
// --hostptr-mb MB: OpenCL buffers of at least MB are created with CL_MEM_ALLOC_HOST_PTR (does the GEMM slow down when
//   the weights live in mappable memory?). Phase "map": time map + memcpy + unmap of such a buffer (zero-copy probe).
//   Phase "zc": refill the expert tensors through a mapping with bytes already in the kernels' layout, then compute.
// --verify-upload 1: read the uploaded expert tensors back from the GPU and compare them byte for byte.
//
// Gate 1.5 (moe-gpu-fill.h, layout and file format in moe-gpu-layout.h). Phases pack | cvt,fio,proof,partial,sustain:
//   --gpu-file PATH      the GPU-layout expert file (written by `--phases pack`, read by the others)
//   --pack-layers 13,14,15|all   --cvt-threads 6          (pack, cvt)
//   --ids-all FILE       ids of every layer (make_ids.py TRACE all OUT); without it every layer replays --ids
//   --io-threads 4  --chunk-kib 2048  --fill-path direct|bounce|buffered|memcpy
//   --fio-layers 13,14,15  --fio-reps 3  --fio-sweep 0|1    --proof-layers 13,15
//   --cycles 180  --overlap 0|1  --fill-mode full|used  --busy 0|1  --verify-every 6      (sustain)
//
// Backend patches (branch gpu-experts, patches 0015-0018). The two workarounds above (--spoof, --fix-cvt) are compiled
// in only with -DMOE_GPU_BENCH_WORKAROUNDS=ON (build.sh: WORKAROUNDS=1); without it this executable has no
// clGetDeviceInfo and no clSetKernelArg interposer and no replacement kernel, and --spoof / --fix-cvt are refused.
// The remaining interposers only observe (kernel names, write time, sub-buffer regions) or serve --hostptr-mb.
//   --dp4a 1|0|-1   ggml_backend_opencl_set_moe_q4_0_dp4a (instead of GGML_OPENCL_Q4_0_MOE_DP4A in the environment)
//   Phases "p3" (a) and "p3new" (b, c): ggml_backend_opencl_moe_q4_0_map / _unmap.
//     a. refill the uploaded tensors through the API with bytes from the CPU converter (moe-gpu-layout.h): time
//        (p3_refill_ms, against zc_refill_ms = the tool's own clEnqueueMapBuffer fill), output against the upload's;
//     b. fresh tensors that never saw ggml_backend_tensor_set, each in a buffer of its own, filled only through the
//        API: pointer alignment, time, output against the CPU and against the upload's;
//     c. re-sort flag: ids as a plain input tensor (no argsort on the GPU), rows N..2N-1 of the ids file. Without a
//        fill in between the backend keeps the router sort of the run before (p3stale: wrong output expected);
//        after an unmap the next MUL_MAT_ID sorts again (p3direct: must match the CPU).
// Output: `metric: name=value` lines (bench/run.py generic parser) plus `info:` lines.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "ggml-impl.h" // ggml_graph_view

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void); // ggml-cpu/repack.h (internal)

#ifdef MOE_GPU_BENCH_OPENCL
#include "ggml-opencl.h"
#include <CL/cl.h>
#include <dlfcn.h>
#endif
#include "moe-gpu-layout.h"

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double mem_kb(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    char line[256];
    double v = 0;
    const size_t n = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, n) == 0) {
            v = atof(line + n);
            break;
        }
    }
    fclose(f);
    return v;
}
static double avail_mb() { return mem_kb("/proc/meminfo", "MemAvailable:") / 1024; }
static double hwm_mb()   { return mem_kb("/proc/self/status", "VmHWM:") / 1024; }

static void stats(const char * name, std::vector<double> v) {
    if (v.empty()) {
        return;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        printf("info: %s rep%zu = %.2f ms\n", name, i, v[i]);
    }
    std::sort(v.begin(), v.end());
    const double med = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    printf("metric: %s_ms=%.2f\nmetric: %s_ms_min=%.2f\nmetric: %s_ms_max=%.2f\nmetric: %s_n=%zu\n", name, med, name, v.front(), name,
            v.back(), name, v.size());
    fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------
// OpenCL interposers (this executable links ggml-opencl statically, so its CL calls resolve to these)
// ---------------------------------------------------------------------------------------------------------
#ifdef MOE_GPU_BENCH_OPENCL
static std::string g_spoof_to;          // "" = no spoof
static int         g_spoof_hits = 0;
static bool        g_trace      = false; // count the kernels enqueued
static std::map<std::string, std::pair<int, std::string>> g_kernels; // name -> (count, last global size)
static double      g_write_ms    = 0;    // time inside blocking clEnqueueWriteBuffer
static double      g_write_bytes = 0;

static cl_command_queue g_queue = nullptr; // the backend's queue (seen in clEnqueueWriteBuffer)

// --fix-cvt: the backend's kernel_convert_block_q4_0_trans4_ns (AoS Q4_0 -> the MoE kernels' layout) reads the
// quants through `(global ushort8 *) &b->qs[0]` and re-packs them through uchar pointers into private vectors.
// On the Adreno 825's compiler that produces wrong weights (measured here). With --fix-cvt 1 this tool swaps in
// the kernel below at enqueue time: same arguments, same output layout, no pointer aliasing (vload16 + as_uint4).
static bool        g_fix_cvt       = false;
static int         g_fix_cvt_calls = 0;
#ifdef MOE_GPU_BENCH_WORKAROUNDS
static cl_kernel   g_cvt_kernel    = nullptr; // the backend's convert kernel, once seen
static cl_kernel   g_cvt_fixed     = nullptr; // ours
static std::map<cl_kernel, bool>                g_is_cvt;
static std::map<cl_uint, std::vector<uint8_t>>  g_cvt_args;
#endif
static size_t      g_hostptr_min = 0; // --hostptr-mb: buffers at least this big are created with CL_MEM_ALLOC_HOST_PTR
static int         g_hostptr_hits = 0;

#ifdef MOE_GPU_BENCH_WORKAROUNDS
static const char * k_cvt_fixed_src = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
struct block_q4_0 { half d; uchar qs[16]; };
kernel void moe_bench_convert_block_q4_0_trans4_ns(global struct block_q4_0 * src0, global uint * dst_q, global half * dst_d,
        uint ne00, uint ne01) {
    uint i00 = get_global_id(1);
    uint i01 = get_global_id(0);
    uint i02 = get_global_id(2);
    if (i01 >= ne01) {
        return;
    }
    uint ne00_blk = ne00 / 32;
    uint src_blk_offset = i00 + i01 * ne00_blk + i02 * ne00_blk * ne01;
    uint dst_blk_offset = i01 + i00 * ne01 + i02 * ne00_blk * ne01;
    global struct block_q4_0 * b = src0 + src_blk_offset;
    dst_d[dst_blk_offset] = b->d;
    // qs[j]: low nibble = element j, high nibble = element j + 16; output: elements 0..31 in order, 4 bits each
    uchar16 qs = vload16(0, b->qs);
    uchar8 x0 = qs.s02468ace;
    uchar8 x1 = qs.s13579bdf;
    uchar8 lo = (x0 & (uchar8)(0x0F)) | ((x1 & (uchar8)(0x0F)) << (uchar8)(4));
    uchar8 hi = ((x0 & (uchar8)(0xF0)) >> (uchar8)(4)) | (x1 & (uchar8)(0xF0));
    uint4 q_block = as_uint4((uchar16)(lo, hi));
    uint offset = i02 * ne00_blk * ne01 * 4 + i00 * ne01 * 4 + i01;
    dst_q[offset] = q_block.x;
    dst_q[offset + ne01] = q_block.y;
    dst_q[offset + ne01 * 2] = q_block.z;
    dst_q[offset + ne01 * 3] = q_block.w;
}
)CLC";
#endif // MOE_GPU_BENCH_WORKAROUNDS

static void * real_sym(const char * name, void * self) {
    static void * h = nullptr;
    if (!h) {
        h = dlopen("libOpenCL.so", RTLD_NOW);
    }
    void * p = h ? dlsym(h, name) : nullptr;
    if (!p || p == self) {
        fprintf(stderr, "moe-gpu-bench: cannot find the real %s (dlopen %p)\n", name, h);
        abort();
    }
    return p;
}

#ifdef MOE_GPU_BENCH_WORKAROUNDS
extern "C" CL_API_ENTRY cl_int CL_API_CALL clGetDeviceInfo(cl_device_id device, cl_device_info param_name, size_t param_value_size,
        void * param_value, size_t * param_value_size_ret) CL_API_SUFFIX__VERSION_1_0 {
    typedef cl_int (CL_API_CALL * fn_t)(cl_device_id, cl_device_info, size_t, void *, size_t *);
    static fn_t real = (fn_t) real_sym("clGetDeviceInfo", (void *) &clGetDeviceInfo);
    const cl_int rc = real(device, param_name, param_value_size, param_value, param_value_size_ret);
    if (rc == CL_SUCCESS && param_value && !g_spoof_to.empty() && (param_name == CL_DEVICE_NAME || param_name == CL_DEVICE_VERSION)) {
        char * s = (char *) param_value;
        if (char * p = strstr(s, "825")) {
            static int logged = 0;
            if (logged++ < 2) {
                fprintf(stderr, "info: clGetDeviceInfo(0x%x) real '%s'", (unsigned) param_name, s);
            }
            memcpy(p, g_spoof_to.c_str(), 3);
            if (logged <= 2) {
                fprintf(stderr, " -> reported as '%s'\n", s);
            }
            g_spoof_hits++;
        }
    }
    return rc;
}
#endif // MOE_GPU_BENCH_WORKAROUNDS

extern "C" CL_API_ENTRY cl_int CL_API_CALL clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel kernel, cl_uint work_dim, const size_t * gwo,
        const size_t * gws, const size_t * lws, cl_uint n_wait, const cl_event * wait, cl_event * evt) CL_API_SUFFIX__VERSION_1_0 {
    typedef cl_int (CL_API_CALL * fn_t)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint,
            const cl_event *, cl_event *);
    static fn_t real = (fn_t) real_sym("clEnqueueNDRangeKernel", (void *) &clEnqueueNDRangeKernel);
#ifdef MOE_GPU_BENCH_WORKAROUNDS
    if (g_fix_cvt && kernel == g_cvt_kernel && g_cvt_kernel) {
        if (!g_cvt_fixed) {
            cl_context ctx = nullptr;
            cl_device_id dev = nullptr;
            clGetKernelInfo(kernel, CL_KERNEL_CONTEXT, sizeof(ctx), &ctx, nullptr);
            clGetContextInfo(ctx, CL_CONTEXT_DEVICES, sizeof(dev), &dev, nullptr);
            cl_int err = 0;
            cl_program prog = clCreateProgramWithSource(ctx, 1, &k_cvt_fixed_src, nullptr, &err);
            err = clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", nullptr, nullptr);
            if (err != CL_SUCCESS) {
                char log[4096] = "";
                clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
                fprintf(stderr, "moe-gpu-bench: replacement convert kernel failed to build (%d):\n%s\n", err, log);
                abort();
            }
            g_cvt_fixed = clCreateKernel(prog, "moe_bench_convert_block_q4_0_trans4_ns", &err);
            if (err != CL_SUCCESS) {
                abort();
            }
        }
        for (const auto & a : g_cvt_args) {
            clSetKernelArg(g_cvt_fixed, a.first, a.second.size(), a.second.data());
        }
        g_fix_cvt_calls++;
        kernel = g_cvt_fixed;
    }
#endif // MOE_GPU_BENCH_WORKAROUNDS
    if (g_trace) {
        char name[256] = "?";
        clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name), name, nullptr);
        char dims[96] = "";
        int  n = 0;
        for (cl_uint i = 0; i < work_dim && i < 3; ++i) {
            n += snprintf(dims + n, sizeof(dims) - n, "%s%zu", i ? "x" : "", gws[i]);
        }
        auto & e = g_kernels[name];
        e.first++;
        e.second = dims;
    }
    return real(q, kernel, work_dim, gwo, gws, lws, n_wait, wait, evt);
}

extern "C" CL_API_ENTRY cl_int CL_API_CALL clEnqueueWriteBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking, size_t offset, size_t size,
        const void * ptr, cl_uint n_wait, const cl_event * wait, cl_event * evt) CL_API_SUFFIX__VERSION_1_0 {
    typedef cl_int (CL_API_CALL * fn_t)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
    static fn_t real = (fn_t) real_sym("clEnqueueWriteBuffer", (void *) &clEnqueueWriteBuffer);
    const double t0 = now_ms();
    const cl_int rc = real(q, buf, blocking, offset, size, ptr, n_wait, wait, evt);
    g_write_ms    += now_ms() - t0;
    g_write_bytes += (double) size;
    g_queue = q;
    return rc;
}

#ifdef MOE_GPU_BENCH_WORKAROUNDS
extern "C" CL_API_ENTRY cl_int CL_API_CALL clSetKernelArg(cl_kernel kernel, cl_uint arg_index, size_t arg_size, const void * arg_value)
        CL_API_SUFFIX__VERSION_1_0 {
    typedef cl_int (CL_API_CALL * fn_t)(cl_kernel, cl_uint, size_t, const void *);
    static fn_t real = (fn_t) real_sym("clSetKernelArg", (void *) &clSetKernelArg);
    if (g_fix_cvt && kernel != g_cvt_fixed) {
        auto it = g_is_cvt.find(kernel);
        if (it == g_is_cvt.end()) {
            char name[256] = "";
            clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name), name, nullptr);
            it = g_is_cvt.emplace(kernel, strcmp(name, "kernel_convert_block_q4_0_trans4_ns") == 0).first;
            if (it->second) {
                g_cvt_kernel = kernel;
            }
        }
        if (it->second && arg_value) {
            g_cvt_args[arg_index].assign((const uint8_t *) arg_value, (const uint8_t *) arg_value + arg_size);
        }
    }
    return real(kernel, arg_index, arg_size, arg_value);
}
#endif // MOE_GPU_BENCH_WORKAROUNDS

extern "C" CL_API_ENTRY cl_mem CL_API_CALL clCreateBuffer(cl_context context, cl_mem_flags flags, size_t size, void * host_ptr, cl_int * errcode_ret)
        CL_API_SUFFIX__VERSION_1_0 {
    typedef cl_mem (CL_API_CALL * fn_t)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    static fn_t real = (fn_t) real_sym("clCreateBuffer", (void *) &clCreateBuffer);
    if (g_hostptr_min && size >= g_hostptr_min && !host_ptr && !(flags & (CL_MEM_ALLOC_HOST_PTR | CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR))) {
        flags |= CL_MEM_ALLOC_HOST_PTR;
        g_hostptr_hits++;
    }
    return real(context, flags, size, host_ptr, errcode_ret);
}

struct sub_rec { cl_mem parent; size_t origin, size; cl_mem sub; };
static bool                 g_rec_sub = false;
static std::vector<sub_rec> g_subs;

extern "C" CL_API_ENTRY cl_mem CL_API_CALL clCreateSubBuffer(cl_mem buffer, cl_mem_flags flags, cl_buffer_create_type type, const void * info,
        cl_int * errcode_ret) CL_API_SUFFIX__VERSION_1_1 {
    typedef cl_mem (CL_API_CALL * fn_t)(cl_mem, cl_mem_flags, cl_buffer_create_type, const void *, cl_int *);
    static fn_t real = (fn_t) real_sym("clCreateSubBuffer", (void *) &clCreateSubBuffer);
    cl_mem sub = real(buffer, flags, type, info, errcode_ret);
    if (g_rec_sub && type == CL_BUFFER_CREATE_TYPE_REGION && info) {
        const cl_buffer_region * rg = (const cl_buffer_region *) info;
        g_subs.push_back({ buffer, rg->origin, rg->size, sub });
    }
    return sub;
}

// "option B" probe: a CL_MEM_ALLOC_HOST_PTR buffer of the layer's size, mapped for the CPU, filled with memcpy, unmapped.
// What it costs to hand 428 MB to the GPU without clEnqueueWriteBuffer (the conversion to the kernels' layout is not included).
static void map_probe(const void * gu, size_t nb_gu, const void * dn, size_t nb_dn) {
    if (!g_queue) {
        printf("info: map probe: no queue seen\n");
        return;
    }
    cl_context ctx = nullptr;
    clGetCommandQueueInfo(g_queue, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
    const size_t total = nb_gu + nb_dn;
    cl_int err = 0;
    const double ta = now_ms();
    cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, total, nullptr, &err);
    if (err != CL_SUCCESS) {
        printf("info: map probe: clCreateBuffer(ALLOC_HOST_PTR, %.0f MB) failed: %d\nmetric: map_probe_failed=1\n", total / 1e6, err);
        return;
    }
    printf("metric: map_alloc_ms=%.2f\n", now_ms() - ta);
    std::vector<double> v_map, v_copy, v_unmap, v_all;
    for (int i = 0; i < 4; ++i) {
        const double t0 = now_ms();
        void * p = clEnqueueMapBuffer(g_queue, buf, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, total, 0, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !p) {
            printf("info: map probe: clEnqueueMapBuffer failed: %d\nmetric: map_probe_failed=1\n", err);
            break;
        }
        const double t1 = now_ms();
        memcpy(p, gu, nb_gu);
        memcpy((char *) p + nb_gu, dn, nb_dn);
        const double t2 = now_ms();
        cl_event evt;
        clEnqueueUnmapMemObject(g_queue, buf, p, 0, nullptr, &evt);
        clWaitForEvents(1, &evt);
        clReleaseEvent(evt);
        const double t3 = now_ms();
        if (i == 0) {
            printf("metric: map_first_map_ms=%.2f\nmetric: map_first_copy_ms=%.2f\nmetric: map_first_unmap_ms=%.2f\n", t1 - t0, t2 - t1, t3 - t2);
        } else {
            v_map.push_back(t1 - t0); v_copy.push_back(t2 - t1); v_unmap.push_back(t3 - t2); v_all.push_back(t3 - t0);
        }
    }
    stats("map_map", v_map);
    stats("map_copy", v_copy);
    stats("map_unmap", v_unmap);
    stats("map_total", v_all);
    clReleaseMemObject(buf);
}
#endif

#ifdef MOE_GPU_BENCH_OPENCL
// limits and extensions of the GPU that the design depends on (read directly, the backend does not log them all)
static void device_facts() {
    cl_platform_id plat[4];
    cl_uint np = 0;
    if (clGetPlatformIDs(4, plat, &np) != CL_SUCCESS || np == 0) {
        return;
    }
    cl_device_id dev;
    cl_uint nd = 0;
    if (clGetDeviceIDs(plat[0], CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || nd == 0) {
        return;
    }
    const std::string keep = g_spoof_to;
    g_spoof_to.clear(); // real strings here
    char buf[512] = "";
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(buf), buf, nullptr);
    printf("info: real device name '%s'\n", buf);
    clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(buf), buf, nullptr);
    printf("info: driver version '%s'\n", buf);
    cl_ulong max_alloc = 0, global_mem = 0;
    size_t   max_img_buf = 0;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem), &global_mem, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof(max_img_buf), &max_img_buf, nullptr);
    printf("metric: cl_max_mem_alloc_mb=%.0f\nmetric: cl_global_mem_mb=%.0f\nmetric: cl_image_max_buffer_texels=%zu\n", max_alloc / 1048576.0,
            global_mem / 1048576.0, max_img_buf);
    size_t n = 0;
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, nullptr, &n);
    std::string ext(n + 1, '\0');
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, n, &ext[0], nullptr);
    for (const char * e : { "cl_khr_integer_dot_product", "cl_qcom_dot_product8", "cl_qcom_large_buffer", "cl_qcom_ext_host_ptr", "cl_qcom_ion_host_ptr",
                            "cl_qcom_dmabuf_host_ptr", "cl_qcom_android_ahardwarebuffer_host_ptr", "cl_qcom_android_native_buffer_host_ptr",
                            "cl_qcom_kernel_cooperative_matrix", "cl_qcom_subgroup_shuffle", "cl_khr_subgroups", "cl_qcom_extra_vector_types" }) {
        printf("metric: ext_%s=%d\n", e, (int) (ext.find(e) != std::string::npos));
    }
    g_spoof_to = keep;
}
#endif

// ---------------------------------------------------------------------------------------------------------
// inputs
// ---------------------------------------------------------------------------------------------------------
struct routing {
    int n_rows = 0, k = 0, n_expert = 128, layer = -1;
    std::vector<int32_t> ids; // [n_rows][k], descending weight
    std::vector<float>   w;   // [n_rows][k]
    bool from_trace = false;
};

static bool load_ids(const char * path, routing & r) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return false;
    }
    char magic[8];
    uint32_t h[4];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "MOEIDS01", 8) != 0 || fread(h, 4, 4, f) != 4) {
        fclose(f);
        return false;
    }
    r.n_rows = h[0]; r.k = h[1]; r.n_expert = h[2]; r.layer = h[3];
    r.ids.resize((size_t) r.n_rows * r.k);
    r.w.resize((size_t) r.n_rows * r.k);
    bool ok = true;
    for (int i = 0; i < r.n_rows && ok; ++i) {
        ok = fread(&r.ids[(size_t) i * r.k], 4, r.k, f) == (size_t) r.k && fread(&r.w[(size_t) i * r.k], 4, r.k, f) == (size_t) r.k;
    }
    fclose(f);
    r.from_trace = ok;
    return ok;
}

static uint32_t g_rng = 12345;
static float urand() { // [0, 1)
    g_rng = g_rng * 1664525u + 1013904223u;
    return (g_rng >> 8) / 16777216.0f;
}

// skewed synthetic routing: expert e is drawn with probability ~ 1 / (e + 4)
static void synth_ids(routing & r, int n_rows, int k) {
    r.n_rows = n_rows; r.k = k; r.n_expert = 128; r.layer = -1; r.from_trace = false;
    r.ids.assign((size_t) n_rows * k, 0);
    r.w.assign((size_t) n_rows * k, 0.0f);
    std::vector<float> cdf(r.n_expert);
    float s = 0;
    for (int e = 0; e < r.n_expert; ++e) { s += 1.0f / (e + 4); cdf[e] = s; }
    for (int i = 0; i < n_rows; ++i) {
        float ws = 0;
        for (int j = 0; j < k; ++j) {
            int e;
            bool dup;
            do {
                const float u = urand() * s;
                e = (int) (std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                e = std::min(e, r.n_expert - 1);
                dup = false;
                for (int jj = 0; jj < j; ++jj) dup |= r.ids[(size_t) i * k + jj] == e;
            } while (dup);
            r.ids[(size_t) i * k + j] = e;
            r.w[(size_t) i * k + j] = 1.0f / (j + 1.5f);
            ws += r.w[(size_t) i * k + j];
        }
        for (int j = 0; j < k; ++j) r.w[(size_t) i * k + j] /= ws;
    }
}

struct weights_file {
    std::string name_gu, name_dn;
    int64_t ne_gu[3] = { 0, 0, 0 }, ne_dn[3] = { 0, 0, 0 };
    size_t  nb_gu = 0, nb_dn = 0;
    void *  gu = nullptr;
    void *  dn = nullptr;
    float * dn_scale   = nullptr; // per-expert scale of down, if the file has one (64-byte aligned)
    size_t  n_dn_scale = 0;
};

static void * read_at(int fd, size_t off, size_t size) {
    void * p = nullptr;
    if (posix_memalign(&p, 4096, (size + 4095) & ~(size_t) 4095) != 0) {
        return nullptr;
    }
    size_t done = 0;
    while (done < size) {
        const ssize_t n = pread(fd, (char *) p + done, std::min(size - done, (size_t) 64 << 20), off + done);
        if (n <= 0) {
            free(p);
            return nullptr;
        }
        done += n;
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, off, size, POSIX_FADV_DONTNEED); // do not leave a second copy in the page cache
#endif
    return p;
}

static bool load_weights(const char * model, int layer, weights_file & W) {
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, &meta };
    gguf_context * g = gguf_init_from_file(model, gp);
    if (!g) {
        fprintf(stderr, "cannot open %s\n", model);
        return false;
    }
    const int fd = open(model, O_RDONLY);
    char name[128];
    auto one = [&](const char * what, std::string & nm, int64_t * ne, size_t & nb, void *& data) {
        snprintf(name, sizeof(name), "blk.%d.%s.weight", layer, what);
        const int64_t id = gguf_find_tensor(g, name);
        ggml_tensor * t = id < 0 ? nullptr : ggml_get_tensor(meta, name);
        if (!t || gguf_get_tensor_type(g, id) != GGML_TYPE_Q4_0) {
            fprintf(stderr, "%s: not found or not Q4_0\n", name);
            return false;
        }
        nm = name;
        for (int i = 0; i < 3; ++i) ne[i] = t->ne[i];
        nb = gguf_get_tensor_size(g, id);
        data = read_at(fd, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), nb);
        printf("info: %s Q4_0 [%lld, %lld, %lld] %.2f MB at file offset %zu\n", name, (long long) ne[0], (long long) ne[1], (long long) ne[2],
                nb / 1e6, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id));
        return data != nullptr;
    };
    const double t0 = now_ms();
    bool ok = one("ffn_gate_up_exps", W.name_gu, W.ne_gu, W.nb_gu, W.gu) && one("ffn_down_exps", W.name_dn, W.ne_dn, W.nb_dn, W.dn);
    const double t1 = now_ms();
    if (ok) {
        printf("metric: read_ms=%.1f\nmetric: read_gbps=%.2f\n", t1 - t0, (W.nb_gu + W.nb_dn) / 1e6 / (t1 - t0));
        snprintf(name, sizeof(name), "blk.%d.ffn_down_exps.scale", layer);
        const int64_t id = gguf_find_tensor(g, name);
        if (id >= 0 && gguf_get_tensor_type(g, id) == GGML_TYPE_F32) {
            W.n_dn_scale = gguf_get_tensor_size(g, id) / 4;
            W.dn_scale   = (float *) read_at(fd, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), W.n_dn_scale * 4);
            ok = W.dn_scale != nullptr;
            printf("info: %s F32 [%zu] present (applied through ggml_mul_mat_id_ext)\n", name, W.n_dn_scale);
        } else {
            printf("info: %s not in the file (no per-expert scale)\n", name);
        }
        printf("metric: down_scale_present=%d\n", (int) (W.dn_scale != nullptr));
    }
    close(fd);
    gguf_free(g);
    ggml_free(meta);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------
// graph
// ---------------------------------------------------------------------------------------------------------
struct moe_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;
    ggml_tensor *  x = nullptr, * probs = nullptr, * ids_in = nullptr, * w = nullptr;      // inputs
    ggml_tensor *  ids_full = nullptr, * gate_up = nullptr, * down = nullptr, * out = nullptr;
};

static moe_graph build_graph(ggml_tensor * gu, ggml_tensor * dn, ggml_tensor * dn_scale, int N, int k, bool topk, bool keep) {
    moe_graph G;
    ggml_init_params ip = { ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(256, false), nullptr, true };
    G.ctx = ggml_init(ip);
    ggml_context * ctx = G.ctx;
    G.gf = ggml_new_graph_custom(ctx, 256, false);
    const int64_t n_embd = gu->ne[0], n_expert = gu->ne[2];

    G.x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, N);
    ggml_set_name(G.x, "ffn_inp");
    ggml_set_input(G.x);
    G.w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, N);
    ggml_set_name(G.w, "ffn_moe_weights");
    ggml_set_input(G.w);

    ggml_tensor * ids;
    if (topk) {
        G.probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, N);
        ggml_set_name(G.probs, "ffn_moe_probs");
        ggml_set_input(G.probs);
        ids = ggml_argsort_top_k(ctx, G.probs, k); // view [k, N] of the argsort [n_expert, N]
        G.ids_full = ids->view_src;
        ggml_set_name(G.ids_full, "ffn_moe_argsort");
        ggml_set_output(G.ids_full);
    } else {
        G.ids_in = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, N);
        ggml_set_name(G.ids_in, "ids");
        ggml_set_input(G.ids_in);
        ids = ggml_view_2d(ctx, G.ids_in, k, N, G.ids_in->nb[1], 0);
        G.ids_full = G.ids_in;
    }
    ggml_set_name(ids, "ffn_moe_topk");

    ggml_tensor * cur = ggml_reshape_3d(ctx, G.x, n_embd, 1, N);
    ggml_tensor * gate_up = ggml_mul_mat_id(ctx, gu, cur, ids); // [2 * n_ff, k, N]
    ggml_set_name(gate_up, "ffn_moe_gate_up");
    const int64_t n_ff = gate_up->ne[0] / 2;
    ggml_tensor * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
    ggml_tensor * up   = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
    cur = ggml_geglu_split(ctx, gate, up);
    ggml_set_name(cur, "ffn_moe_geglu");
    ggml_tensor * experts = dn_scale ? ggml_mul_mat_id_ext(ctx, dn, cur, ids, dn_scale, nullptr) : ggml_mul_mat_id(ctx, dn, cur, ids);
    ggml_set_name(experts, "ffn_moe_down"); // [n_embd, k, N]
    G.gate_up = gate_up;
    G.down    = experts;
    if (keep) {
        ggml_set_output(gate_up);
        ggml_set_output(experts);
    }
    ggml_tensor * weighted = ggml_mul(ctx, experts, G.w);
    ggml_set_name(weighted, "ffn_moe_weighted");
    ggml_build_forward_expand(G.gf, weighted);
    ggml_tensor * moe_out = nullptr;
    std::vector<ggml_tensor *> views(k);
    for (int i = 0; i < k; ++i) {
        views[i] = ggml_view_2d(ctx, weighted, n_embd, N, weighted->nb[2], i * weighted->nb[1]);
        ggml_build_forward_expand(G.gf, views[i]);
    }
    moe_out = views[0];
    for (int i = 1; i < k; ++i) {
        moe_out = ggml_add(ctx, moe_out, views[i]);
        ggml_build_forward_expand(G.gf, moe_out);
    }
    ggml_set_name(moe_out, "ffn_moe_out");
    ggml_set_output(moe_out);
    G.out = moe_out;
    return G;
}

struct host_inputs {
    std::vector<float>   x, probs, w;
    std::vector<int32_t> ids; // [n_expert, N]: first k entries of a row are the ids
};

static host_inputs make_inputs(const routing & r, int N, int k, int n_embd, int n_expert) {
    host_inputs H;
    H.x.resize((size_t) n_embd * N);
    g_rng = 2026;
    for (float & v : H.x) { // roughly unit-variance, bell-shaped (sum of 4 uniforms)
        v = (urand() + urand() + urand() + urand() - 2.0f) * 1.7320508f;
    }
    H.probs.assign((size_t) n_expert * N, 0.0f);
    H.ids.assign((size_t) n_expert * N, 0);
    H.w.resize((size_t) k * N);
    for (int i = 0; i < N; ++i) {
        float ws = 0;
        std::vector<char> used(n_expert, 0);
        for (int j = 0; j < k; ++j) {
            const int e = r.ids[(size_t) i * r.k + j];
            H.probs[(size_t) i * n_expert + e] = 1.0f - 0.01f * j; // strictly descending: argsort returns the trace order
            H.ids[(size_t) i * n_expert + j]   = e;
            used[e] = 1;
            ws += r.w[(size_t) i * r.k + j];
        }
        for (int j = k, e = 0; j < n_expert; ++j) { // rest of the "argsort" row: the unused experts
            while (used[e]) ++e;
            H.ids[(size_t) i * n_expert + j] = e++;
        }
        for (int j = 0; j < k; ++j) {
            H.w[(size_t) i * k + j] = r.w[(size_t) i * r.k + j] / (ws > 0 ? ws : 1.0f); // weights renormalised over the k used
        }
    }
    return H;
}

static void set_inputs(const moe_graph & G, const host_inputs & H) {
    ggml_backend_tensor_set(G.x, H.x.data(), 0, ggml_nbytes(G.x));
    ggml_backend_tensor_set(G.w, H.w.data(), 0, ggml_nbytes(G.w));
    if (G.probs)  ggml_backend_tensor_set(G.probs, H.probs.data(), 0, ggml_nbytes(G.probs));
    if (G.ids_in) ggml_backend_tensor_set(G.ids_in, H.ids.data(), 0, ggml_nbytes(G.ids_in));
}

struct outputs {
    std::vector<float>   out, gate_up, down;
    std::vector<int32_t> ids;
};

static void compare(const char * tag, const std::vector<float> & a, const std::vector<float> & ref) {
    if (a.empty() || a.size() != ref.size()) {
        return;
    }
    double max_abs = 0, max_ref = 0, se = 0, sr = 0;
    size_t n_bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) {
            n_bad++;
            continue;
        }
        const double d = (double) a[i] - ref[i];
        max_abs = std::max(max_abs, std::fabs(d));
        max_ref = std::max(max_ref, (double) std::fabs(ref[i]));
        se += d * d;
        sr += (double) ref[i] * ref[i];
    }
    printf("info: %s first values %.6g %.6g %.6g (ref %.6g %.6g %.6g)\n", tag, a[0], a[1], a[2], ref[0], ref[1], ref[2]);
    printf("metric: %s_maxabs=%.6g\nmetric: %s_ref_maxabs=%.6g\nmetric: %s_rel_rms=%.6g\nmetric: %s_nonfinite=%zu\n", tag, max_abs, tag, max_ref,
            tag, sr > 0 ? std::sqrt(se / sr) : 0.0, tag, n_bad);
    fflush(stdout);
}

// where the error sits: per (row, slot) relative error of an [n_out, k, N] MUL_MAT_ID result, grouped by expert
static void breakdown(const char * tag, const std::vector<float> & a, const std::vector<float> & ref, int n_out, int k, int N, const routing & r) {
    if (a.empty() || a.size() != ref.size() || a.size() != (size_t) n_out * k * N) {
        return;
    }
    std::vector<int> cnt(r.n_expert, 0), bad_e(r.n_expert, 0);
    for (int i = 0; i < N; ++i) for (int j = 0; j < k; ++j) cnt[r.ids[(size_t) i * r.k + j]]++;
    int bad = 0, shown = 0;
    double worst = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < k; ++j) {
            const float * pa = &a[((size_t) i * k + j) * n_out], * pr = &ref[((size_t) i * k + j) * n_out];
            double se = 0, sr = 0;
            for (int c = 0; c < n_out; ++c) { const double d = (double) pa[c] - pr[c]; se += d * d; sr += (double) pr[c] * pr[c]; }
            const double rel = sr > 0 ? std::sqrt(se / sr) : 0;
            worst = std::max(worst, rel);
            if (rel > 0.02) {
                const int e = r.ids[(size_t) i * r.k + j];
                bad++;
                bad_e[e]++;
                if (shown++ < 6) {
                    printf("info: %s bad pair row %d slot %d expert %d (expert has %d rows): rel %.3f\n", tag, i, j, e, cnt[e], rel);
                }
            }
        }
    }
    int n_bad_e = 0, n_all_bad_e = 0, n_used = 0;
    for (int e = 0; e < r.n_expert; ++e) { n_used += cnt[e] > 0; n_bad_e += bad_e[e] > 0; n_all_bad_e += cnt[e] > 0 && bad_e[e] == cnt[e]; }
    printf("metric: %s_pairs=%d\nmetric: %s_bad_pairs=%d\nmetric: %s_worst_pair_rel=%.4g\nmetric: %s_experts_used=%d\n"
           "metric: %s_experts_with_bad=%d\nmetric: %s_experts_all_bad=%d\n", tag, N * k, tag, bad, tag, worst, tag, n_used, tag, n_bad_e, tag, n_all_bad_e);
    fflush(stdout);
}

struct run_opts {
    int  N = 512, k = 8, reps = 5, threads = 6;
    bool topk = true, keep = true;
};

// compute the graph on `backend`: warm-up, timed repeats, per-node stepping; returns the outputs
static outputs run_graph(const char * tag, ggml_backend_t backend, ggml_tensor * gu, ggml_tensor * dn, ggml_tensor * dn_scale,
        const host_inputs & H, const routing & r, const run_opts & o, bool is_gpu) {
    outputs O;
    moe_graph G = build_graph(gu, dn, dn_scale, o.N, o.k, o.topk, o.keep);
    const int n_nodes = ggml_graph_n_nodes(G.gf);
    int n_unsupported = 0;
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * t = ggml_graph_node(G.gf, i);
        if (!ggml_backend_supports_op(backend, t)) {
            printf("info: %s: op %s (%s) is NOT supported by this backend\n", tag, ggml_op_name(t->op), t->name);
            n_unsupported++;
        }
    }
    printf("metric: %s_nodes=%d\nmetric: %s_unsupported_ops=%d\n", tag, n_nodes, tag, n_unsupported);
    fflush(stdout);
    if (n_unsupported) {
        ggml_free(G.ctx);
        return O;
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(ga, G.gf)) {
        printf("info: %s: compute buffer allocation failed\n", tag);
        printf("metric: %s_alloc_failed=1\n", tag);
        ggml_gallocr_free(ga);
        ggml_free(G.ctx);
        return O;
    }
    printf("metric: %s_compute_buf_mb=%.1f\n", tag, ggml_gallocr_get_buffer_size(ga, 0) / 1e6);

    double t0 = now_ms();
    set_inputs(G, H);
    ggml_backend_synchronize(backend);
    printf("metric: %s_set_inputs_ms=%.2f\n", tag, now_ms() - t0);

    // the graph allocator reuses the memory of an input once its last consumer has run, so the inputs are written
    // again before every compute (not timed)
    auto compute = [&](ggml_cgraph * g) {
        if (g == G.gf) {
            set_inputs(G, H);
            ggml_backend_synchronize(backend);
        }
        const double t = now_ms();
        const ggml_status st = ggml_backend_graph_compute(backend, g);
        ggml_backend_synchronize(backend); // blocking: the GPU work is done when this returns
        if (st != GGML_STATUS_SUCCESS) {
            printf("info: %s: graph_compute returned %d\n", tag, (int) st);
        }
        return now_ms() - t;
    };
    char name[96];
    snprintf(name, sizeof(name), "%s_first", tag);
    printf("metric: %s_ms=%.2f\n", name, compute(G.gf)); // includes lazy allocations
    fflush(stdout);
    compute(G.gf); // second warm-up
    std::vector<double> v;
    for (int i = 0; i < o.reps; ++i) {
        v.push_back(compute(G.gf));
    }
    stats(tag, v);
    printf("metric: %s_memavail_mb=%.0f\n", tag, avail_mb());

    // per-node stepping (finish after every node): where the time goes; fused paths do not apply here
    std::map<std::string, double> by;
    double step_sum = 0;
    const int passes = 2;
    for (int p = 0; p < passes; ++p) {
        set_inputs(G, H);
        ggml_backend_synchronize(backend);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * t = ggml_graph_node(G.gf, i);
            ggml_cgraph gv = ggml_graph_view(G.gf, i, i + 1);
            const double ms = compute(&gv);
            const char * key = t == G.gate_up ? "mmid_gate_up" : t == G.down ? "mmid_down" : t->op == GGML_OP_ARGSORT ? "argsort" :
                t->op == GGML_OP_GLU ? "geglu" : "combine";
            by[key]  += ms / passes;
            step_sum += ms / passes;
        }
    }
    for (const auto & kv : by) {
        printf("metric: %s_step_%s_ms=%.2f\n", tag, kv.first.c_str(), kv.second);
    }
    printf("metric: %s_step_sum_ms=%.2f\n", tag, step_sum);
    fflush(stdout);

    // final full compute (so the outputs come from the unfused/fused whole-graph path), then read back
#ifdef MOE_GPU_BENCH_OPENCL
    if (is_gpu) {
        g_kernels.clear();
        g_trace = true;
    }
#endif
    compute(G.gf);
#ifdef MOE_GPU_BENCH_OPENCL
    if (is_gpu) {
        g_trace = false;
        for (const auto & kv : g_kernels) {
            printf("info: kernel %s x%d (last global size %s)\n", kv.first.c_str(), kv.second.first, kv.second.second.c_str());
        }
        const bool gemm = g_kernels.count("kernel_gemm_moe_q4_0_f32_ns") > 0, dp4a = g_kernels.count("kernel_gemm_moe_q4_0_q8_1_dp4a") > 0,
                   generic = g_kernels.count("kernel_mul_mv_id_q4_0_f32_8x_flat") > 0;
        // 1 = Adreno MoE GEMM (fp16 clc), 2 = Adreno MoE GEMM dp4a, 3 = generic per-token mat-vec, 0 = something else
        printf("metric: gpu_kernel_path=%d\n", gemm ? 1 : dp4a ? 2 : generic ? 3 : 0);
        printf("metric: gpu_router_sorts=%d\n", g_kernels.count("kernel_moe_histogram") ? g_kernels["kernel_moe_histogram"].first : 0);
    }
#else
    (void) is_gpu;
#endif
    O.out.resize(ggml_nelements(G.out));
    t0 = now_ms();
    ggml_backend_tensor_get(G.out, O.out.data(), 0, ggml_nbytes(G.out));
    printf("metric: %s_get_out_ms=%.2f\nmetric: %s_get_out_mb=%.2f\n", tag, now_ms() - t0, tag, ggml_nbytes(G.out) / 1e6);
    if (o.keep) {
        O.down.resize(ggml_nelements(G.down));
        t0 = now_ms();
        ggml_backend_tensor_get(G.down, O.down.data(), 0, ggml_nbytes(G.down));
        printf("metric: %s_get_down_ms=%.2f\nmetric: %s_get_down_mb=%.2f\n", tag, now_ms() - t0, tag, ggml_nbytes(G.down) / 1e6);
        O.gate_up.resize(ggml_nelements(G.gate_up));
        ggml_backend_tensor_get(G.gate_up, O.gate_up.data(), 0, ggml_nbytes(G.gate_up));
    }
    if (o.topk) { // the ids the backend's argsort produced, against the trace
        O.ids.resize(ggml_nelements(G.ids_full));
        ggml_backend_tensor_get(G.ids_full, O.ids.data(), 0, ggml_nbytes(G.ids_full));
        int bad = 0;
        const int ne = (int) G.ids_full->ne[0];
        for (int i = 0; i < o.N; ++i) {
            for (int j = 0; j < o.k; ++j) {
                bad += O.ids[(size_t) i * ne + j] != r.ids[(size_t) i * r.k + j];
            }
        }
        printf("metric: %s_ids_mismatch=%d\n", tag, bad);
    }
    fflush(stdout);
    ggml_gallocr_free(ga);
    ggml_free(G.ctx);
    return O;
}

static bool has(const std::string & list, const char * item) {
    return ("," + list + ",").find(std::string(",") + item + ",") != std::string::npos;
}

#include "moe-gpu-fill.h" // Gate 1.5: pack, cvt, fio, proof, partial, sustain

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef MOE_GPU_BENCH_WORKAROUNDS
    const bool workarounds = true;
#else
    const bool workarounds = false;
#endif
    std::string model, ids_path, spoof = workarounds ? "830" : "none", phases = "memcpy,gpu,cpu,cpur", ids_mode = "topk", wname = "real";
    int layer = 14, uploads = 3, dp4a = -1;
    bool verify_upload = false, fix_cvt = false;
    int  hostptr_mb = 0;
    run_opts o;
    fill_opts fo;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = argv[i + 1];
        if      (a == "--model")    model = v;
        else if (a == "--ids")      ids_path = v;
        else if (a == "--layer")    layer = atoi(v);
        else if (a == "--n")        o.N = atoi(v);
        else if (a == "--k")        o.k = atoi(v);
        else if (a == "--reps")     o.reps = atoi(v);
        else if (a == "--threads")  o.threads = atoi(v);
        else if (a == "--spoof")    spoof = v;
        else if (a == "--phases")   phases = v;
        else if (a == "--uploads")  uploads = atoi(v);
        else if (a == "--verify-upload") verify_upload = atoi(v) != 0;
        else if (a == "--fix-cvt")  fix_cvt = atoi(v) != 0;
        else if (a == "--hostptr-mb") hostptr_mb = atoi(v);
        else if (a == "--dp4a")     dp4a = atoi(v);
        else if (a == "--ids-mode") ids_mode = v;
        else if (a == "--wname")    wname = v;
        else if (a == "--gpu-file")     fo.gpu_file = v;
        else if (a == "--ids-all")      fo.ids_all = v;
        else if (a == "--pack-layers")  fo.pack_layers = v;
        else if (a == "--proof-layers") fo.proof_layers = v;
        else if (a == "--fio-layers")   fo.fio_layers = v;
        else if (a == "--fio-reps")     fo.fio_reps = atoi(v);
        else if (a == "--fio-sweep")    fo.fio_sweep = atoi(v);
        else if (a == "--io-threads")   fo.io_threads = atoi(v);
        else if (a == "--cvt-threads")  fo.cvt_threads = atoi(v);
        else if (a == "--chunk-kib")    fo.chunk = (size_t) std::max(4, atoi(v) & ~3) << 10;
        else if (a == "--fill-path")    fo.fill_path = v;
        else if (a == "--fill-mode")    fo.fill_mode = v;
        else if (a == "--cycles")       fo.cycles = atoi(v);
        else if (a == "--overlap")      fo.overlap = atoi(v);
        else if (a == "--busy")         fo.busy = atoi(v);
        else if (a == "--verify-every") fo.verify_every = atoi(v);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (model.empty()) {
        fprintf(stderr, "usage: moe-gpu-bench --model FILE.gguf [--ids IDS.bin] [--layer 14] [--n 512] [--k 8] ...\n");
        return 2;
    }
    if (!workarounds && (spoof != "none" || fix_cvt)) {
        fprintf(stderr, "this build has no workarounds (--spoof %s, --fix-cvt %d): rebuild with WORKAROUNDS=1\n", spoof.c_str(), (int) fix_cvt);
        return 2;
    }
    printf("metric: tool_workarounds=%d\n", (int) workarounds);
    o.topk = ids_mode == "topk";
    o.keep = o.N <= 1024; // keep gate_up and down for the comparison (more memory)
    if (has(phases, "pack")) { // CPU only: plain GGUF -> GPU-layout expert file
        return pack_main(model, fo.gpu_file, fo.pack_layers == "all" ? std::vector<int>() : parse_list(fo.pack_layers), fo.cvt_threads);
    }

    routing r;
    if (!ids_path.empty() && load_ids(ids_path.c_str(), r)) {
        if (r.layer != layer) {
            printf("info: ids are from layer %d, weights from layer %d\n", r.layer, layer);
        }
        if (o.N > r.n_rows || o.k > r.k) {
            fprintf(stderr, "ids file has %d rows, k=%d: too small for n=%d k=%d\n", r.n_rows, r.k, o.N, o.k);
            return 2;
        }
    } else {
        synth_ids(r, o.N, o.k);
    }
    printf("info: routing ids: %s\n", r.from_trace ? "replayed from a routing trace" : "SYNTHETIC skewed distribution");
    {
        std::vector<int> cnt(r.n_expert, 0);
        for (int i = 0; i < o.N; ++i) for (int j = 0; j < o.k; ++j) cnt[r.ids[(size_t) i * r.k + j]]++;
        int distinct = 0, tiles = 0, mx = 0;
        for (int c : cnt) { distinct += c > 0; tiles += (c + 31) / 32; mx = std::max(mx, c); }
        printf("metric: ids_from_trace=%d\nmetric: n_rows=%d\nmetric: k=%d\nmetric: layer=%d\nmetric: distinct_experts=%d\nmetric: tiles32=%d\n"
               "metric: rows_max_expert=%d\n", (int) r.from_trace, o.N, o.k, layer, distinct, tiles, mx);
    }
    printf("metric: memavail_start_mb=%.0f\n", avail_mb());
    if (has(phases, "cvt") || has(phases, "fio") || has(phases, "proof") || has(phases, "partial") || has(phases, "sustain")) {
        return fill_main(model, phases, spoof, fix_cvt, hostptr_mb, layer, o, r, wname, fo);
    }

    weights_file W;
    if (!load_weights(model.c_str(), layer, W)) {
        return 1;
    }
    const int n_embd = (int) W.ne_gu[0], n_expert = (int) W.ne_gu[2];
    const host_inputs H = make_inputs(r, o.N, o.k, n_embd, n_expert);
    const std::string nm_gu = W.name_gu + (wname == "as" ? ".as" : ""), nm_dn = W.name_dn + (wname == "as" ? ".as" : "");

    // (d) memcpy reference: one thread, same bytes; cold = fresh destination (page faults), warm = second pass
    if (has(phases, "memcpy")) {
        const size_t sizes[2] = { W.nb_gu, W.nb_dn };
        const void * srcs[2]  = { W.gu, W.dn };
        const char * names[2] = { "gate_up", "down" };
        double warm = 0;
        void * (* volatile copy)(void *, const void *, size_t) = memcpy; // through a volatile pointer: not optimised away
        unsigned sink = 0;
        for (int t = 0; t < 2; ++t) {
            void * dst = malloc(sizes[t]);
            double t0 = now_ms();
            copy(dst, srcs[t], sizes[t]);
            const double cold = now_ms() - t0;
            double best = 1e30;
            for (int p = 0; p < 3; ++p) {
                t0 = now_ms();
                copy(dst, srcs[t], sizes[t]);
                best = std::min(best, now_ms() - t0);
                sink += ((const unsigned char *) dst)[sizes[t] / 2 + p];
            }
            warm += best;
            printf("metric: memcpy_%s_cold_ms=%.2f\nmetric: memcpy_%s_ms=%.2f\n", names[t], cold, names[t], best);
            free(dst);
        }
        printf("metric: memcpy_total_ms=%.2f\nmetric: memcpy_gbps=%.2f\n", warm, (W.nb_gu + W.nb_dn) / 1e6 / warm);
        printf("info: memcpy check byte sum %u\n", sink);
    }

    outputs out_gpu, out_gpuzc, out_cpu, out_cpur, out_p3, out_p3new, out_p3stale, out_p3direct, out_cpu2;
    // phase p3c: the next N rows of the ids file, given to the GPU as a plain ids tensor
    routing r2;
    host_inputs H2;
    if (has(phases, "p3new") && r.n_rows >= 2 * o.N) {
        r2 = r;
        r2.n_rows = o.N;
        r2.ids.assign(r.ids.begin() + (size_t) o.N * r.k, r.ids.begin() + (size_t) 2 * o.N * r.k);
        r2.w.assign(r.w.begin() + (size_t) o.N * r.k, r.w.begin() + (size_t) 2 * o.N * r.k);
        H2 = make_inputs(r2, o.N, o.k, n_embd, n_expert);
    }

    // (a) + (c) OpenCL
    if (has(phases, "gpu")) {
#ifdef MOE_GPU_BENCH_OPENCL
        g_spoof_to = spoof == "none" ? "" : spoof;
        g_fix_cvt = fix_cvt;
        g_hostptr_min = (size_t) hostptr_mb << 20;
        double t0 = now_ms();
        ggml_backend_t gpu = ggml_backend_opencl_init();
        if (!gpu) {
            printf("info: ggml_backend_opencl_init failed\nmetric: gpu_init_failed=1\n");
        } else {
            ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
            ggml_context * wctx = ggml_init(ip);
            ggml_tensor * gu = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
            ggml_tensor * dn = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
            ggml_tensor * sc = !W.dn_scale ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W.n_dn_scale);
            ggml_set_name(gu, nm_gu.c_str());
            ggml_set_name(dn, nm_dn.c_str());
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu); // first call also compiles the kernels
            printf("metric: gpu_init_ms=%.1f\n", now_ms() - t0);
            if (dp4a >= 0) {
                ggml_backend_opencl_set_moe_q4_0_dp4a(gpu, dp4a);
            }
            printf("metric: gpu_dp4a_api=%d\nmetric: gpu_dp4a_env=%d\n", dp4a, getenv("GGML_OPENCL_Q4_0_MOE_DP4A") ? atoi(getenv("GGML_OPENCL_Q4_0_MOE_DP4A")) : -1);
            printf("info: device '%s', spoof '%s' (%d strings rewritten)\n", ggml_backend_dev_description(ggml_backend_get_device(gpu)),
                    g_spoof_to.empty() ? "none" : g_spoof_to.c_str(), g_spoof_hits);
            printf("metric: gpu_spoof=%d\nmetric: gpu_spoof_hits=%d\n", g_spoof_to.empty() ? 0 : atoi(g_spoof_to.c_str()), g_spoof_hits);
            device_facts();
            if (!wbuf) {
                printf("info: weight buffer allocation failed\nmetric: gpu_alloc_failed=1\n");
            } else {
                printf("metric: gpu_weight_buf_mb=%.1f\n", ggml_backend_buffer_get_size(wbuf) / 1e6);
                // (c) upload: whole-tensor set_tensor, repeated (a staging tensor is refilled per layer per ubatch)
                std::vector<double> up_gu, up_dn, up_all, wr;
                for (int u = 0; u < uploads; ++u) {
                    if (u > 0) { // set_tensor replaced tensor->extra by its own struct: reset it before the next upload
                        ggml_backend_buffer_init_tensor(wbuf, gu);
                        ggml_backend_buffer_init_tensor(wbuf, dn);
                    }
                    g_write_ms = 0;
                    g_subs.clear();
                    g_rec_sub = true;
                    t0 = now_ms();
                    ggml_backend_tensor_set(gu, W.gu, 0, W.nb_gu);
                    ggml_backend_synchronize(gpu);
                    const double t1 = now_ms();
                    ggml_backend_tensor_set(dn, W.dn, 0, W.nb_dn);
                    ggml_backend_synchronize(gpu);
                    const double t2 = now_ms();
                    g_rec_sub = false;
                    up_gu.push_back(t1 - t0);
                    up_dn.push_back(t2 - t1);
                    up_all.push_back(t2 - t0);
                    wr.push_back(g_write_ms);
                    if (u == 0) {
                        printf("metric: gpu_upload_first_ms=%.2f\nmetric: gpu_upload_memavail_mb=%.0f\n", t2 - t0, avail_mb());
                    }
                }
                stats("gpu_upload_gate_up", up_gu);
                stats("gpu_upload_down", up_dn);
                stats("gpu_upload", up_all);
                stats("gpu_upload_writebuffer", wr); // the part of the upload inside the blocking host -> GPU write
                if (!up_all.empty()) {
                    std::sort(up_all.begin(), up_all.end());
                    printf("metric: gpu_upload_gbps=%.2f\n", (W.nb_gu + W.nb_dn) / 1e6 / up_all[up_all.size() / 2]);
                }
                if (sc) {
                    ggml_backend_tensor_set(sc, W.dn_scale, 0, ggml_nbytes(sc));
                }
                if (verify_upload) { // read the converted weights back (the backend's restore kernel) and compare the bytes
                    const size_t sizes[2] = { W.nb_gu, W.nb_dn };
                    const void * srcs[2]  = { W.gu, W.dn };
                    ggml_tensor * ts[2]   = { gu, dn };
                    const char * names[2] = { "gate_up", "down" };
                    for (int t = 0; t < 2; ++t) {
                        std::vector<uint8_t> back(sizes[t]);
                        t0 = now_ms();
                        ggml_backend_tensor_get(ts[t], back.data(), 0, sizes[t]);
                        const double ms = now_ms() - t0;
                        size_t diff = 0, first = (size_t) -1;
                        const uint8_t * a = back.data(), * b = (const uint8_t *) srcs[t];
                        for (size_t i = 0; i < sizes[t]; ++i) {
                            if (a[i] != b[i]) { diff++; if (first == (size_t) -1) first = i; }
                        }
                        printf("metric: gpu_roundtrip_%s_diff_bytes=%zu\nmetric: gpu_roundtrip_%s_ms=%.1f\n", names[t], diff, names[t], ms);
                        if (diff) {
                            printf("info: round trip %s: first differing byte at %zu (block %zu, byte %zu of 18)\n", names[t], first, first / 18, first % 18);
                        }
                    }
                }
                printf("metric: gpu_fix_cvt=%d\nmetric: gpu_fix_cvt_calls=%d\nmetric: gpu_hostptr_mb=%d\nmetric: gpu_hostptr_buffers=%d\n", (int) g_fix_cvt,
                        g_fix_cvt_calls, hostptr_mb, g_hostptr_hits);
                out_gpu = run_graph("gpu", gpu, gu, dn, sc, H, r, o, true);
                // "zc": zero-copy refill of the expert tensors in the layout the MoE kernels read (what a file prepacked
                // for the GPU would hold). 1. save the converted d/q regions to host memory; 2. zero the GPU copy through a
                // mapping and compute (the output must change: proof that the kernels read the mapped memory); 3. refill:
                // map, memcpy the saved bytes, unmap (timed); 4. compute again and compare with the CPU.
                if (has(phases, "zc") && g_queue && g_subs.size() == 4 && g_subs[0].parent == g_subs[3].parent) {
                    cl_int err = 0;
                    cl_mem parent = g_subs[0].parent;
                    size_t parent_size = 0;
                    cl_mem_flags pflags = 0;
                    clGetMemObjectInfo(parent, CL_MEM_SIZE, sizeof(parent_size), &parent_size, nullptr);
                    clGetMemObjectInfo(parent, CL_MEM_FLAGS, sizeof(pflags), &pflags, nullptr);
                    printf("metric: zc_parent_mb=%.1f\nmetric: zc_parent_alloc_host_ptr=%d\n", parent_size / 1e6, (int) ((pflags & CL_MEM_ALLOC_HOST_PTR) != 0));
                    std::vector<std::vector<uint8_t>> packed(4);
                    size_t packed_bytes = 0;
                    for (int i = 0; i < 4; ++i) {
                        packed[i].resize(g_subs[i].size);
                        err |= clEnqueueReadBuffer(g_queue, parent, CL_TRUE, g_subs[i].origin, g_subs[i].size, packed[i].data(), 0, nullptr, nullptr);
                        packed_bytes += g_subs[i].size;
                        printf("info: zc region %d: origin %zu size %zu\n", i, g_subs[i].origin, g_subs[i].size);
                    }
                    printf("metric: zc_packed_mb=%.2f\nmetric: zc_read_err=%d\n", packed_bytes / 1e6, (int) err);
                    // map only the four d/q regions (the buffer also holds the per-expert scale of down)
                    double copy_ms = 0;
                    auto fill = [&](bool zero) {
                        copy_ms = 0;
                        for (int i = 0; i < 4 && err == CL_SUCCESS; ++i) {
                            void * p = clEnqueueMapBuffer(g_queue, parent, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, g_subs[i].origin, g_subs[i].size, 0,
                                    nullptr, nullptr, &err);
                            if (!p || err != CL_SUCCESS) {
                                err = err == CL_SUCCESS ? -1 : err;
                                break;
                            }
                            const double tc = now_ms();
                            if (zero) {
                                memset(p, 0, g_subs[i].size);
                            } else {
                                memcpy(p, packed[i].data(), g_subs[i].size);
                            }
                            copy_ms += now_ms() - tc;
                            cl_event evt;
                            clEnqueueUnmapMemObject(g_queue, parent, p, 0, nullptr, &evt);
                            clWaitForEvents(1, &evt);
                            clReleaseEvent(evt);
                        }
                    };
                    fill(true);
                    if (err != CL_SUCCESS) {
                        printf("info: zc: map failed (%d)\nmetric: zc_failed=1\n", (int) err);
                    } else {
                        run_opts oz = o;
                        oz.reps = 1;
                        const outputs zero = run_graph("gpuzero", gpu, gu, dn, sc, H, r, oz, false);
                        double mx = 0;
                        for (float v : zero.out) mx = std::max(mx, (double) std::fabs(v));
                        printf("metric: zc_zeroed_out_maxabs=%.6g\n", mx); // 0 expected: all block scales are zero
                        std::vector<double> v_refill, v_copy;
                        for (int it = 0; it < 4; ++it) {
                            const double t0z = now_ms();
                            fill(false);
                            const double t1z = now_ms();
                            if (it == 0) {
                                printf("metric: zc_refill_first_ms=%.2f\n", t1z - t0z);
                            } else {
                                v_refill.push_back(t1z - t0z);
                                v_copy.push_back(copy_ms);
                            }
                        }
                        printf("metric: zc_fill_err=%d\n", (int) err);
                        stats("zc_refill", v_refill);   // 4 x (map + memcpy on one thread + unmap), both tensors
                        stats("zc_refill_copy", v_copy); // the memcpy part (a read from flash into the mapping would replace it)
                        out_gpuzc = run_graph("gpuzc", gpu, gu, dn, sc, H, r, o, false);
                    }
                }
                if (has(phases, "p3") || has(phases, "p3new")) {
                    // bytes in the kernels' layout from the CPU converter: [0] gu d, [1] gu q, [2] dn d, [3] dn q
                    const size_t rs[4] = { mgl::d_bytes(W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]), mgl::q_bytes(W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]),
                                           mgl::d_bytes(W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]), mgl::q_bytes(W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]) };
                    std::vector<std::vector<uint8_t>> img(4);
                    for (int i = 0; i < 4; ++i) img[i].resize(rs[i]);
                    double tc = now_ms();
                    mgl::convert_mt((const uint8_t *) W.gu, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2], img[0].data(), img[1].data(), o.threads);
                    mgl::convert_mt((const uint8_t *) W.dn, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2], img[2].data(), img[3].data(), o.threads);
                    printf("metric: p3_cpu_convert_ms=%.1f\n", now_ms() - tc);
                    // what the backend's conversion kernel wrote at the upload, against the CPU converter (read through the
                    // sub-buffers that set_tensor created)
                    if (g_queue && g_subs.size() == 4) {
                        size_t diff = 0;
                        std::vector<uint8_t> back;
                        for (int i = 0; i < 4; ++i) {
                            back.resize(g_subs[i].size);
                            const cl_int e = clEnqueueReadBuffer(g_queue, g_subs[i].parent, CL_TRUE, g_subs[i].origin, g_subs[i].size, back.data(), 0, nullptr, nullptr);
                            if (e != CL_SUCCESS || g_subs[i].size != rs[i]) { diff += rs[i]; continue; }
                            for (size_t b = 0; b < rs[i]; ++b) diff += back[b] != img[i][b];
                        }
                        printf("metric: p3_upload_vs_cpu_convert_diff_bytes=%zu\n", diff);
                    }
                    // one fill through the API: map both tensors, memcpy on one thread, unmap, wait
                    double ms_map = 0, ms_copy = 0, ms_unmap = 0;
                    bool   p3_ok = true;
                    auto api_fill = [&](ggml_tensor * tg, ggml_tensor * td, const char * tag, bool report) {
                        ggml_opencl_moe_q4_0_regions R[2];
                        ggml_tensor * ts[2] = { tg, td };
                        const double t0f = now_ms();
                        for (int t = 0; t < 2; ++t) {
                            if (!ggml_backend_opencl_moe_q4_0_map(gpu, ts[t], &R[t]) || R[t].size_d != rs[2 * t] || R[t].size_q != rs[2 * t + 1]) {
                                printf("info: %s: map of %s failed (sizes %zu / %zu, expected %zu / %zu)\nmetric: %s_map_failed=1\n", tag, ts[t]->name,
                                        R[t].size_d, R[t].size_q, rs[2 * t], rs[2 * t + 1], tag);
                                p3_ok = false;
                                return;
                            }
                        }
                        const double t1f = now_ms();
                        if (report) {
                            for (int t = 0; t < 2; ++t) {
                                printf("info: %s %s: d %p (mod 4096: %zu) %zu bytes, q %p (mod 4096: %zu) %zu bytes\n", tag, ts[t]->name, R[t].d,
                                        (size_t) ((uintptr_t) R[t].d % 4096), R[t].size_d, R[t].q, (size_t) ((uintptr_t) R[t].q % 4096), R[t].size_q);
                                printf("metric: %s_ptr_mod4096_%s=%zu\n", tag, t ? "dn" : "gu", (size_t) (((uintptr_t) R[t].d % 4096) + ((uintptr_t) R[t].q % 4096)));
                            }
                        }
                        for (int t = 0; t < 2; ++t) {
                            memcpy(R[t].d, img[2 * t].data(), rs[2 * t]);
                            memcpy(R[t].q, img[2 * t + 1].data(), rs[2 * t + 1]);
                        }
                        const double t2f = now_ms();
                        for (int t = 0; t < 2; ++t) {
                            if (!ggml_backend_opencl_moe_q4_0_unmap(gpu, ts[t], &R[t]) || R[t].d != nullptr) {
                                printf("info: %s: unmap of %s failed\nmetric: %s_unmap_failed=1\n", tag, ts[t]->name, tag);
                                p3_ok = false;
                            }
                        }
                        ggml_backend_synchronize(gpu);
                        const double t3f = now_ms();
                        ms_map = t1f - t0f; ms_copy = t2f - t1f; ms_unmap = t3f - t2f;
                    };
                    auto timed_fills = [&](ggml_tensor * tg, ggml_tensor * td, const char * tag) {
                        std::vector<double> v_all, v_map, v_copy, v_unmap;
                        char nm[64];
                        for (int it = 0; it < 5 && p3_ok; ++it) {
                            api_fill(tg, td, tag, it == 0);
                            if (it == 0) {
                                printf("metric: %s_refill_first_ms=%.2f\n", tag, ms_map + ms_copy + ms_unmap);
                            } else {
                                v_all.push_back(ms_map + ms_copy + ms_unmap); v_map.push_back(ms_map); v_copy.push_back(ms_copy); v_unmap.push_back(ms_unmap);
                            }
                        }
                        snprintf(nm, sizeof(nm), "%s_refill", tag);       stats(nm, v_all);   // map + memcpy (1 thread) + unmap + wait, both tensors
                        snprintf(nm, sizeof(nm), "%s_refill_map", tag);   stats(nm, v_map);
                        snprintf(nm, sizeof(nm), "%s_refill_copy", tag);  stats(nm, v_copy);
                        snprintf(nm, sizeof(nm), "%s_refill_unmap", tag); stats(nm, v_unmap);
                    };
                    // negative checks of the contract: tensors the API must refuse
                    {
                        ggml_opencl_moe_q4_0_regions R;
                        const bool bad_type = sc ? ggml_backend_opencl_moe_q4_0_map(gpu, sc, &R) : false;
                        ggml_backend_t cpu_be = ggml_backend_cpu_init();
                        const bool bad_backend = ggml_backend_opencl_moe_q4_0_map(cpu_be, gu, &R);
                        ggml_backend_free(cpu_be);
                        printf("metric: p3_refused_wrong_type=%d\nmetric: p3_refused_wrong_backend=%d\n", (int) !bad_type, (int) !bad_backend);
                    }
                    // a. the tensors of the upload (regions created by set_tensor)
                    run_opts o1 = o;
                    o1.reps = 3;
                    if (has(phases, "p3")) {
                        timed_fills(gu, dn, "p3");
                        if (p3_ok) {
                            out_p3 = run_graph("gpup3", gpu, gu, dn, sc, H, r, o1, false);
                        }
                    }
                    // b. fresh tensors, one buffer each, never set: the API creates the regions
                    ggml_init_params ip1 = { ggml_tensor_overhead() * 4, nullptr, true };
                    ggml_context * nctx[2] = { ggml_init(ip1), ggml_init(ip1) };
                    ggml_tensor * ngu = ggml_new_tensor_3d(nctx[0], GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
                    ggml_tensor * ndn = ggml_new_tensor_3d(nctx[1], GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
                    ggml_set_name(ngu, nm_gu.c_str());
                    ggml_set_name(ndn, nm_dn.c_str());
                    ggml_backend_buffer_t nbuf[2] = { nullptr, nullptr };
                    if (has(phases, "p3new")) {
                        for (int t = 0; t < 2; ++t) nbuf[t] = ggml_backend_alloc_ctx_tensors(nctx[t], gpu);
                        printf("metric: p3new_alloc_ok=%d\nmetric: p3new_memavail_mb=%.0f\n", (int) (nbuf[0] && nbuf[1]), avail_mb());
                    }
                    if (p3_ok && nbuf[0] && nbuf[1]) {
                        timed_fills(ngu, ndn, "p3new");
                        if (p3_ok) {
                            out_p3new = run_graph("gpup3new", gpu, ngu, ndn, sc, H, r, o1, false);
                        }
                        // c. ids from the host (no GPU argsort), other rows than the run before
                        if (p3_ok && !H2.ids.empty()) {
                            run_opts od = o;
                            od.reps = 1;
                            od.topk = false;
                            out_p3stale = run_graph("gpup3stale", gpu, ngu, ndn, sc, H2, r2, od, false); // no fill since the last sort
                            api_fill(ngu, ndn, "p3direct", false);                                      // unmap sets the re-sort flag
                            if (p3_ok) {
                                out_p3direct = run_graph("gpup3direct", gpu, ngu, ndn, sc, H2, r2, od, false);
                            }
                        } else if (H2.ids.empty()) {
                            printf("info: p3c skipped: the ids file has fewer than 2 x n rows\n");
                        }
                    }
                    printf("metric: p3_ok=%d\n", (int) p3_ok);
                    for (int t = 0; t < 2; ++t) {
                        if (nbuf[t]) ggml_backend_buffer_free(nbuf[t]);
                        ggml_free(nctx[t]);
                    }
                }
                if (has(phases, "map")) {
                    const size_t keep_min = g_hostptr_min;
                    g_hostptr_min = 0;
                    map_probe(W.gu, W.nb_gu, W.dn, W.nb_dn);
                    g_hostptr_min = keep_min;
                }
                printf("metric: gpu_memavail_end_mb=%.0f\n", avail_mb());
                ggml_backend_buffer_free(wbuf);
            }
            ggml_free(wctx);
            ggml_backend_free(gpu);
        }
#else
        printf("info: built without OpenCL: gpu phase skipped\n");
#endif
    }

    // (b) CPU, plain Q4_0 (weights used in place from the read buffers)
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, o.threads);
    printf("metric: threads=%d\n", o.threads);
    if (has(phases, "cpu")) {
        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * wctx = ggml_init(ip);
        ggml_tensor * gu = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
        ggml_tensor * dn = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
        ggml_tensor * sc = !W.dn_scale ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W.n_dn_scale);
        ggml_set_name(gu, nm_gu.c_str());
        ggml_set_name(dn, nm_dn.c_str());
        ggml_backend_buffer_t b0 = ggml_backend_cpu_buffer_from_ptr(W.gu, W.nb_gu);
        ggml_backend_buffer_t b1 = ggml_backend_cpu_buffer_from_ptr(W.dn, W.nb_dn);
        ggml_backend_buffer_t b2 = sc ? ggml_backend_cpu_buffer_from_ptr(W.dn_scale, W.n_dn_scale * 4) : nullptr;
        ggml_backend_tensor_alloc(b0, gu, W.gu);
        ggml_backend_tensor_alloc(b1, dn, W.dn);
        if (sc) ggml_backend_tensor_alloc(b2, sc, W.dn_scale);
        out_cpu = run_graph("cpu", cpu, gu, dn, sc, H, r, o, false);
        ggml_backend_buffer_free(b0);
        ggml_backend_buffer_free(b1);
        if (b2) ggml_backend_buffer_free(b2);
        ggml_free(wctx);
    }

    if (has(phases, "cpu") && !H2.ids.empty() && !out_p3direct.out.empty()) { // reference for phase p3c (rows N..2N-1)
        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * wctx = ggml_init(ip);
        ggml_tensor * gu = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
        ggml_tensor * dn = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
        ggml_tensor * sc = !W.dn_scale ? nullptr : ggml_new_tensor_1d(wctx, GGML_TYPE_F32, W.n_dn_scale);
        ggml_set_name(gu, nm_gu.c_str());
        ggml_set_name(dn, nm_dn.c_str());
        ggml_backend_buffer_t b0 = ggml_backend_cpu_buffer_from_ptr(W.gu, W.nb_gu);
        ggml_backend_buffer_t b1 = ggml_backend_cpu_buffer_from_ptr(W.dn, W.nb_dn);
        ggml_backend_buffer_t b2 = sc ? ggml_backend_cpu_buffer_from_ptr(W.dn_scale, W.n_dn_scale * 4) : nullptr;
        ggml_backend_tensor_alloc(b0, gu, W.gu);
        ggml_backend_tensor_alloc(b1, dn, W.dn);
        if (sc) ggml_backend_tensor_alloc(b2, sc, W.dn_scale);
        run_opts o2 = o;
        o2.reps = 1;
        out_cpu2 = run_graph("cpu2", cpu, gu, dn, sc, H2, r2, o2, false);
        ggml_backend_buffer_free(b0);
        ggml_backend_buffer_free(b1);
        if (b2) ggml_backend_buffer_free(b2);
        ggml_free(wctx);
    }

    // (b') CPU, repacked layout (CPU_REPACK buffer: what the engine's prompt staging computes from)
    if (has(phases, "cpur")) {
        ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * wctx = ggml_init(ip);
        ggml_context * sctx = ggml_init(ip);
        ggml_tensor * gu = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_gu[0], W.ne_gu[1], W.ne_gu[2]);
        ggml_tensor * dn = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_0, W.ne_dn[0], W.ne_dn[1], W.ne_dn[2]);
        ggml_tensor * sc = !W.dn_scale ? nullptr : ggml_new_tensor_1d(sctx, GGML_TYPE_F32, W.n_dn_scale);
        ggml_set_name(gu, nm_gu.c_str());
        ggml_set_name(dn, nm_dn.c_str());
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_repack_buffer_type());
        ggml_backend_buffer_t b2 = sc ? ggml_backend_cpu_buffer_from_ptr(W.dn_scale, W.n_dn_scale * 4) : nullptr;
        if (sc) ggml_backend_tensor_alloc(b2, sc, W.dn_scale);
        printf("metric: cpur_repack_available=%d\n", (int) (wbuf && gu->extra != nullptr));
        if (wbuf && gu->extra && dn->extra) {
            const double t0 = now_ms();
            ggml_backend_tensor_set(gu, W.gu, 0, W.nb_gu);
            ggml_backend_tensor_set(dn, W.dn, 0, W.nb_dn);
            printf("metric: cpur_repack_ms=%.1f\n", now_ms() - t0); // one-thread repack of 428 MB (the prepacked file skips this)
            out_cpur = run_graph("cpur", cpu, gu, dn, sc, H, r, o, false);
        } else {
            printf("info: no repacked layout for these tensors in this build (needs dotprod/i8mm)\n");
        }
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (b2) ggml_backend_buffer_free(b2);
        ggml_free(wctx);
        ggml_free(sctx);
    }

    // GPU against the CPU plain-Q4_0 result (same data, same ids)
    compare("err_gpu_out", out_gpu.out, out_cpu.out);
    compare("err_gpu_gate_up", out_gpu.gate_up, out_cpu.gate_up);
    compare("err_gpu_down", out_gpu.down, out_cpu.down);
    compare("err_gpuzc_out", out_gpuzc.out, out_cpu.out);
    compare("err_gpuzc_gate_up", out_gpuzc.gate_up, out_cpu.gate_up);
    compare("err_gpuzc_down", out_gpuzc.down, out_cpu.down);
    compare("err_gpuzc_vs_gpu_out", out_gpuzc.out, out_gpu.out); // 0 expected: same weights, same kernels
    breakdown("gate_up", out_gpu.gate_up, out_cpu.gate_up, (int) W.ne_gu[1], o.k, o.N, r);
    // phase p3 (fills through ggml_backend_opencl_moe_q4_0_map)
    compare("err_p3_out", out_p3.out, out_cpu.out);
    compare("err_p3_vs_gpu_out", out_p3.out, out_gpu.out);             // 0 expected: same bytes as the upload produced
    compare("err_p3new_out", out_p3new.out, out_cpu.out);
    compare("err_p3new_gate_up", out_p3new.gate_up, out_cpu.gate_up);
    compare("err_p3new_vs_gpu_out", out_p3new.out, out_gpu.out);       // 0 expected
    compare("err_p3stale_out", out_p3stale.out, out_cpu2.out);         // large expected: router sort of other rows
    compare("err_p3direct_out", out_p3direct.out, out_cpu2.out);       // as err_gpu_out
    compare("err_cpur_out", out_cpur.out, out_cpu.out);
    compare("err_cpur_down", out_cpur.down, out_cpu.down);
    printf("metric: rss_hwm_mb=%.0f\nmetric: memavail_end_mb=%.0f\n", hwm_mb(), avail_mb());
    ggml_backend_free(cpu);
    free(W.gu);
    free(W.dn);
    free(W.dn_scale);
    return 0;
}
