# JNI library for the engine service: the patched llama.cpp (third_party/llama.cpp, with the
# engine/moe-flash sources wired in by the patch series) linked statically into one .so.
# OpenCL backend on (MOEFLASH_OPENCL, default ON), as scripts/build-android.sh opencl, except that ggml-opencl is
# linked against opencl-loader.c (dlopen at library load) instead of libOpenCL.so: the .so has no DT_NEEDED entry
# for OpenCL and runs CPU only on a phone without it. Built by android/build-native.sh.
# Hexagon (NPU) backend, CPU side (MOEFLASH_HEXAGON, default ON): ggml-hexagon opens libcdsprpc.so with dlopen itself
# (htp-drv.cpp), so the .so has no DT_NEEDED entry for it either. It builds against android/build/hexagon-sdk-min
# (SDK headers + pre-generated FastRPC stub, made by scripts/build-hexagon-skel.sh); the NPU-side skels
# (libggml-htp-v*.so) are built by that script too and packaged by build-native.sh, not here.
cmake_minimum_required(VERSION 3.22)
project(moeflash_jni C CXX)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../..")
set(LLAMA_DIR "${REPO_ROOT}/third_party/llama.cpp")
set(LLAMA_MOE_FLASH_DIR "${REPO_ROOT}/engine/moe-flash" CACHE PATH "moe-flash engine sources" FORCE)
option(MOEFLASH_OPENCL "OpenCL backend for the GPU prompt path (loaded at run time)" ON)
set(MOEFLASH_OPENCL_INCLUDE "${REPO_ROOT}/third_party/opencl/install/include" CACHE PATH "OpenCL headers (CL/cl.h)")
option(MOEFLASH_HEXAGON "Hexagon NPU backend, CPU side (libcdsprpc.so loaded at run time)" ON)
set(MOEFLASH_HEXAGON_SDK "${REPO_ROOT}/android/build/hexagon-sdk-min" CACHE PATH "minimal Hexagon SDK (scripts/build-hexagon-skel.sh)")

# same options as scripts/build-android.sh, minus the command-line tools
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(GGML_VULKAN          OFF CACHE BOOL "" FORCE)
if (MOEFLASH_OPENCL)
    if (NOT EXISTS "${MOEFLASH_OPENCL_INCLUDE}/CL/cl.h")
        message(FATAL_ERROR "OpenCL headers not found in ${MOEFLASH_OPENCL_INCLUDE} (run scripts/build-android.sh opencl once, or set MOEFLASH_OPENCL_INCLUDE)")
    endif ()
    # the trampolines stand in for libOpenCL.so: FindOpenCL accepts the target name as the library, and
    # ggml-opencl links ${OpenCL_LIBRARIES}
    add_library(moeflash_opencl_loader STATIC opencl-loader.c)
    target_link_libraries(moeflash_opencl_loader PRIVATE dl log)
    set(GGML_OPENCL        ON                         CACHE BOOL   "" FORCE)
    set(OpenCL_INCLUDE_DIR "${MOEFLASH_OPENCL_INCLUDE}" CACHE PATH   "" FORCE)
    set(OpenCL_LIBRARY     moeflash_opencl_loader     CACHE STRING "" FORCE)
else ()
    set(GGML_OPENCL        OFF CACHE BOOL "" FORCE)
endif ()

if (MOEFLASH_HEXAGON)
    if (NOT EXISTS "${MOEFLASH_HEXAGON_SDK}/gen/htp_iface_stub.c")
        message(FATAL_ERROR "minimal Hexagon SDK not found in ${MOEFLASH_HEXAGON_SDK} (run scripts/build-hexagon-skel.sh, or HEXAGON=0)")
    endif ()
    # ggml-hexagon's CMake also declares the skel builds (ExternalProject); EXCLUDE_FROM_ALL below keeps them unbuilt
    set(GGML_HEXAGON       ON                      CACHE BOOL "" FORCE)
    set(HEXAGON_SDK_ROOT   "${MOEFLASH_HEXAGON_SDK}" CACHE PATH "" FORCE)
    set(HEXAGON_TOOLS_ROOT "${MOEFLASH_HEXAGON_SDK}" CACHE PATH "" FORCE)
else ()
    set(GGML_HEXAGON       OFF CACHE BOOL "" FORCE)
endif ()

add_subdirectory("${LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)

# the engine core: shared by the JNI library and the shell test driver
add_library(moeflash_core STATIC moeflash-core.cpp)
set_target_properties(moeflash_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
# llama.cpp/src and the engine directory are private headers of the llama target; the core reads the engine's
# pool statistics through them (llama_context::get_cparams().moe_flash) and uses the hybrid session
target_include_directories(moeflash_core PUBLIC "${LLAMA_DIR}/src" "${LLAMA_MOE_FLASH_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(moeflash_core PUBLIC llama-common llama)
if (MOEFLASH_OPENCL)
    target_link_libraries(moeflash_core PUBLIC moeflash_opencl_loader)
    target_compile_definitions(moeflash_core PUBLIC MOEFLASH_OPENCL=1)
else ()
    # no backend uses the loader: a stub that says so
    add_library(moeflash_opencl_loader STATIC opencl-loader-none.c)
    target_link_libraries(moeflash_core PUBLIC moeflash_opencl_loader)
endif ()
if (MOEFLASH_HEXAGON)
    target_compile_definitions(moeflash_core PUBLIC MOEFLASH_HEXAGON=1)
endif ()

add_library(moeflash_jni SHARED moeflash_jni.cpp)
set_target_properties(moeflash_jni PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_libraries(moeflash_jni PRIVATE moeflash_core log)
target_link_options(moeflash_jni PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)

# shell test driver: the same core and OpenCL loader, run with adb shell (bench/configs/service-core.json)
add_executable(moeflash-core-test moeflash-core-test.cpp)
set_target_properties(moeflash-core-test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_libraries(moeflash-core-test PRIVATE moeflash_core)
if (NOT APPLE) # the Mac build (host tests) uses ld64, which has no --gc-sections
    target_link_options(moeflash-core-test PRIVATE -Wl,--gc-sections)
endif ()
