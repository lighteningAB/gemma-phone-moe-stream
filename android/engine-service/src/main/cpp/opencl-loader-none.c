// moeflash_opencl_load() for a build without the OpenCL backend (MOEFLASH_OPENCL=OFF): nothing to load.
#include "opencl-loader.h"

#include <stdio.h>

int moeflash_opencl_load(char * msg, size_t msg_size) {
    if (msg && msg_size) {
        snprintf(msg, msg_size, "built without OpenCL (MOEFLASH_OPENCL=OFF): CPU only");
    }
    return 0;
}
