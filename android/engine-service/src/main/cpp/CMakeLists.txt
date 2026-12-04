# JNI library for the engine service: the patched llama.cpp (third_party/llama.cpp, with the
# engine/moe-flash sources wired in by the patch series) linked statically into one .so.
# CPU only: no OpenCL / Vulkan backend is configured. Built by android/build-native.sh.
cmake_minimum_required(VERSION 3.22)
project(moeflash_jni C CXX)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../..")
set(LLAMA_DIR "${REPO_ROOT}/third_party/llama.cpp")
set(LLAMA_MOE_FLASH_DIR "${REPO_ROOT}/engine/moe-flash" CACHE PATH "moe-flash engine sources" FORCE)

# same options as scripts/build-android.sh cpu, minus the command-line tools
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(GGML_OPENCL          OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN          OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)

add_library(moeflash_jni SHARED moeflash_jni.cpp)
set_target_properties(moeflash_jni PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# llama.cpp/src and the engine directory are private headers of the llama target; the JNI
# layer reads the engine's pool statistics through them (llama_context::get_cparams().moe_flash).
target_include_directories(moeflash_jni PRIVATE "${LLAMA_DIR}/src" "${LLAMA_MOE_FLASH_DIR}")
target_link_libraries(moeflash_jni PRIVATE llama-common llama log)
target_link_options(moeflash_jni PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
