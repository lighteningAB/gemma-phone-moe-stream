// Lazy OpenCL entry points for ggml-opencl (see opencl-loader.h). arm64 only.
// Each clXxx below is a 3-instruction trampoline that jumps through moeflash_clp_clXxx. The pointers start at stubs
// and are set by moeflash_opencl_load(). The trampolines do not depend on the function signatures (arguments stay in
// their registers), so no OpenCL header is needed here. A symbol ggml-opencl uses that is not listed fails the link
// (the NDK links shared libraries with --no-undefined).

#include "opencl-loader.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ANDROID__
#include <android/log.h>
#endif

#if !defined(__aarch64__)
#error "opencl-loader.c: arm64 only"
#endif

// every OpenCL function ggml-opencl references (llvm-nm -u of libggml-opencl.a, 36 symbols)
#define MOEFLASH_CL_FUNCS(X)                                                                                         \
    X(clBuildProgram) X(clCreateBuffer) X(clCreateBufferWithProperties) X(clCreateCommandQueue) X(clCreateContext)    \
    X(clCreateImage) X(clCreateKernel) X(clCreateProgramWithBinary) X(clCreateProgramWithSource)                     \
    X(clCreateSubBuffer) X(clEnqueueBarrierWithWaitList) X(clEnqueueCopyBuffer) X(clEnqueueFillBuffer)                \
    X(clEnqueueMapBuffer) X(clEnqueueMarkerWithWaitList) X(clEnqueueNDRangeKernel) X(clEnqueueReadBuffer)             \
    X(clEnqueueUnmapMemObject) X(clEnqueueWriteBuffer) X(clFinish) X(clFlush) X(clGetDeviceIDs) X(clGetDeviceInfo)     \
    X(clGetKernelSubGroupInfo) X(clGetKernelWorkGroupInfo) X(clGetMemObjectInfo) X(clGetPlatformIDs)                  \
    X(clGetPlatformInfo) X(clGetProgramBuildInfo) X(clGetProgramInfo) X(clReleaseEvent) X(clReleaseKernel)            \
    X(clReleaseMemObject) X(clReleaseProgram) X(clSetKernelArg) X(clWaitForEvents)

static void cl_missing(const char * name) {
#ifdef __ANDROID__
    __android_log_print(ANDROID_LOG_FATAL, "moeflash-jni", "OpenCL function %s called but OpenCL is not loaded", name);
#endif
    fprintf(stderr, "moeflash: OpenCL function %s called but OpenCL is not loaded\n", name);
    abort();
}

// no OpenCL: no platform (ggml-opencl then registers no device)
static int32_t cl_no_platform(uint32_t num_entries, void ** platforms, uint32_t * num_platforms) {
    (void) num_entries;
    (void) platforms;
    if (num_platforms) {
        *num_platforms = 0;
    }
    return -1001; // CL_PLATFORM_NOT_FOUND_KHR
}

#define MOEFLASH_STUB(n) \
    static void moeflash_stub_##n(void) { cl_missing(#n); }
MOEFLASH_CL_FUNCS(MOEFLASH_STUB)

#define MOEFLASH_PTR(n) \
    __attribute__((visibility("hidden"), used)) void * moeflash_clp_##n = (void *) moeflash_stub_##n;
MOEFLASH_CL_FUNCS(MOEFLASH_PTR)

#define MOEFLASH_TRAMP(n)                                    \
    __asm__(".text\n"                                        \
            ".globl " #n "\n"                                \
            ".hidden " #n "\n"                               \
            ".type " #n ", %function\n"                      \
            ".p2align 2\n" #n ":\n"                          \
            "  adrp x16, moeflash_clp_" #n "\n"              \
            "  ldr  x16, [x16, :lo12:moeflash_clp_" #n "]\n" \
            "  br   x16\n"                                   \
            ".size " #n ", . - " #n "\n");
MOEFLASH_CL_FUNCS(MOEFLASH_TRAMP)

typedef struct {
    const char * name;
    void **      ptr;
} cl_entry;

#define MOEFLASH_ENTRY(n) { #n, &moeflash_clp_##n },
static const cl_entry k_entries[] = { MOEFLASH_CL_FUNCS(MOEFLASH_ENTRY) };
#define N_ENTRIES ((int) (sizeof(k_entries) / sizeof(k_entries[0])))

int moeflash_opencl_load(char * msg, size_t msg_size) {
    static int done = 0, ok = 0;
    static char line[512];
    if (!done) {
        done = 1;
        moeflash_clp_clGetPlatformIDs = (void *) cl_no_platform;
        const char * env  = getenv("MOEFLASH_OPENCL_LIB");
        const char * name = env && *env ? env : "libOpenCL.so";
        void *       lib  = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            const char * e = dlerror();
            snprintf(line, sizeof(line), "OpenCL not loaded (%s: %s): CPU only", name, e ? e : "dlopen failed");
        } else {
            void * got[N_ENTRIES];
            char   missing[256] = "";
            int    n_missing    = 0;
            for (int i = 0; i < N_ENTRIES; i++) {
                got[i] = dlsym(lib, k_entries[i].name);
                if (!got[i]) {
                    n_missing++;
                    if (strlen(missing) + strlen(k_entries[i].name) + 2 < sizeof(missing)) {
                        strcat(missing, " ");
                        strcat(missing, k_entries[i].name);
                    }
                }
            }
            if (n_missing > 0) {
                snprintf(line, sizeof(line), "OpenCL not used: %s lacks %d of %d functions:%s; CPU only", name, n_missing, N_ENTRIES, missing);
                dlclose(lib);
            } else {
                for (int i = 0; i < N_ENTRIES; i++) {
                    *k_entries[i].ptr = got[i];
                }
                ok = 1;
                snprintf(line, sizeof(line), "OpenCL loaded from %s (%d functions)", name, N_ENTRIES);
            }
        }
    }
    if (msg && msg_size) {
        snprintf(msg, msg_size, "%s", line);
    }
    return ok;
}
