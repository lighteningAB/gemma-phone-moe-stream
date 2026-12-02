# Included from llama.cpp's src/CMakeLists.txt (see patches/) to build the
# engine into the llama library. LLAMA_MOE_FLASH_DIR points at this directory.
target_sources(llama PRIVATE
    ${LLAMA_MOE_FLASH_DIR}/moe-flash.cpp
    ${LLAMA_MOE_FLASH_DIR}/moe-trace.cpp
)
target_include_directories(llama PRIVATE ${LLAMA_MOE_FLASH_DIR})
