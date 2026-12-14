# moe-gpu-bench: standalone project (the engine's cmake file is not touched). It builds its own copy of ggml
# from third_party/llama.cpp/ggml into this project's build directory. See build.sh.
cmake_minimum_required(VERSION 3.14)
project(moe-gpu-bench C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR}/ggml ggml)

# ON: compile the tool's own workarounds for an unpatched backend (clGetDeviceInfo interposer that reports the Adreno 825
# as another part, replacement of the Q4_0 MoE conversion kernel). OFF (default): the backend patches 0015-0018 do that.
option(MOE_GPU_BENCH_WORKAROUNDS "moe-gpu-bench: --spoof and --fix-cvt" OFF)

add_executable(moe-gpu-bench moe-gpu-bench.cpp)
if (MOE_GPU_BENCH_WORKAROUNDS)
    target_compile_definitions(moe-gpu-bench PRIVATE MOE_GPU_BENCH_WORKAROUNDS)
endif()
target_link_libraries(moe-gpu-bench PRIVATE ggml)
target_include_directories(moe-gpu-bench PRIVATE ${LLAMA_DIR}/ggml/src) # ggml-impl.h (ggml_graph_view)
if (GGML_OPENCL)
    target_compile_definitions(moe-gpu-bench PRIVATE MOE_GPU_BENCH_OPENCL CL_TARGET_OPENCL_VERSION=300)
    target_include_directories(moe-gpu-bench PRIVATE ${OpenCL_INCLUDE_DIR})
    target_link_libraries(moe-gpu-bench PRIVATE ${OpenCL_LIBRARY} dl)
endif()
