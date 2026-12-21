# Included from llama.cpp's src/CMakeLists.txt (see patches/) to build the
# engine into the llama library. LLAMA_MOE_FLASH_DIR points at this directory.
target_sources(llama PRIVATE
    ${LLAMA_MOE_FLASH_DIR}/moe-flash.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-flash-io.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-flash-head.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-flash-model.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-flash-policy.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-hybrid.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-hybrid-policy.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-trace.cpp
)
target_include_directories(llama PRIVATE ${LLAMA_MOE_FLASH_DIR})
# GPU staging (MOE_FLASH_GPU_STAGE) talks to the OpenCL backend's Q4_0 MoE map / unmap calls
if (GGML_OPENCL)
    target_compile_definitions(llama PRIVATE MOE_FLASH_OPENCL)
endif()

# slot remap unit test, built on request: scripts/test-engine.sh
add_executable(test-moe-flash-remap EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/tests/test-remap.cpp)
target_link_libraries(test-moe-flash-remap PRIVATE llama ggml)
target_include_directories(test-moe-flash-remap PRIVATE ${LLAMA_MOE_FLASH_DIR})

# two-stage output head unit test (screen types, exact top logit, screen cache): scripts/test-engine.sh
add_executable(test-moe-flash-head EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/tests/test-head.cpp)
target_link_libraries(test-moe-flash-head PRIVATE llama ggml)
target_include_directories(test-moe-flash-head PRIVATE ${LLAMA_MOE_FLASH_DIR})

# converts a GGUF's routed-expert tensors to the CPU backend's repacked layout (tools/moe-repack)
add_executable(moe-repack EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/moe-repack/moe-repack.cpp)
target_link_libraries(moe-repack PRIVATE llama ggml)
target_include_directories(moe-repack PRIVATE ${LLAMA_MOE_FLASH_DIR})

# offline feasibility check of a two-stage output head (tools/head-screen)
add_executable(head-screen EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/head-screen/head-screen.cpp)
target_link_libraries(head-screen PRIVATE llama ggml)
# cheaper screens: ggml quant types, greedy and sampling misses (tools/head-screen/head-screen-quant.cpp)
add_executable(head-screen-quant EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/head-screen/head-screen-quant.cpp)
target_link_libraries(head-screen-quant PRIVATE llama ggml)

# offline measurement: are a layer's experts predictable one layer early (tools/route-ahead)
add_executable(route-ahead EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/route-ahead/route-ahead.cpp)
target_link_libraries(route-ahead PRIVATE llama ggml)

# offline check of a low-rank head screen (tools/head-lowrank); macOS only, uses Accelerate
if (APPLE)
    add_executable(head-lowrank EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/head-lowrank/head-lowrank.cpp)
    target_compile_definitions(head-lowrank PRIVATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(head-lowrank PRIVATE llama ggml "-framework Accelerate")
endif()

# decode flash-attention microbenchmark at Gemma 4 26B's shapes (tools/fa-bench)
add_executable(fa-bench EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/fa-bench/fa-bench.cpp)
target_link_libraries(fa-bench PRIVATE ggml)

# hybrid driver: prompt on the GPU (stage-only context), decode on the CPU engine, in one process (tools/moe-hybrid)
add_executable(llama-moe-hybrid EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/moe-hybrid/moe-hybrid.cpp)
target_link_libraries(llama-moe-hybrid PRIVATE llama-common llama ggml ${CMAKE_THREAD_LIBS_INIT})

# hybrid session driver: routing policy, fallback, more than one chunk per process (tools/moe-hybrid/moe-session.cpp)
add_executable(llama-moe-session EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/moe-hybrid/moe-session.cpp)
target_link_libraries(llama-moe-session PRIVATE llama-common llama ggml ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(llama-moe-session PRIVATE ${LLAMA_MOE_FLASH_DIR})

# builds, stamps and checks the GPU-layout expert file (tools/moe-gpupack); CPU only
add_executable(moe-gpupack EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/../../tools/moe-gpupack/moe-gpupack.cpp)
target_link_libraries(moe-gpupack PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(moe-gpupack PRIVATE ${LLAMA_MOE_FLASH_DIR})

# routing policy unit test of the hybrid session, built on request: scripts/test-engine.sh
add_executable(test-moe-hybrid-policy EXCLUDE_FROM_ALL ${LLAMA_MOE_FLASH_DIR}/tests/test-hybrid-policy.cpp ${LLAMA_MOE_FLASH_DIR}/moe-hybrid-policy.cpp)
target_include_directories(test-moe-hybrid-policy PRIVATE ${LLAMA_MOE_FLASH_DIR})
