#pragma once
// Lazy OpenCL for the engine service: ggml-opencl is linked against the trampolines in opencl-loader.c instead of
// libOpenCL.so, so the JNI library has no DT_NEEDED entry for it and loads on a phone without OpenCL. Until
// moeflash_opencl_load() succeeds every trampoline points at a stub; clGetPlatformIDs then reports no platform, which
// ggml-opencl handles by registering no device (CPU only).

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// dlopen()s the vendor library ($MOEFLASH_OPENCL_LIB, else "libOpenCL.so"; an app needs
// <uses-native-library android:name="libOpenCL.so"> for it) and resolves every entry point ggml-opencl uses.
// All or nothing: one missing symbol keeps the stubs. Call once, before the first ggml backend call.
// Returns 1 when OpenCL is usable; msg (if not NULL) gets one line saying what happened.
int moeflash_opencl_load(char * msg, size_t msg_size);

#ifdef __cplusplus
}
#endif
