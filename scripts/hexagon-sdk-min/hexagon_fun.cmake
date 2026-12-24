# Stand-in for the Hexagon SDK's build/cmake/hexagon_fun.cmake, for the CPU side of ggml-hexagon only
# (android/build-native.sh). scripts/build-hexagon-skel.sh copies it into android/build/hexagon-sdk-min next to the
# SDK headers and the IDL stub it generated with the SDK's qaic, so the NDK build needs no SDK and no Docker.
# build_idl() copies those generated files instead of running qaic, and refuses a stub made from another .idl.
function(build_idl idlFile currentTarget)
    get_filename_component(name ${idlFile} NAME_WE)
    set(gen "${HEXAGON_SDK_ROOT}/gen")
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${idlFile}" idl_sum)
    file(READ "${gen}/${name}.idl.sha256" gen_sum)
    string(STRIP "${gen_sum}" gen_sum)
    if (NOT idl_sum STREQUAL gen_sum)
        message(FATAL_ERROR "${idlFile} changed since ${gen} was made: rerun scripts/build-hexagon-skel.sh")
    endif ()
    file(COPY "${gen}/${name}.h" "${gen}/${name}_stub.c" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
endfunction()
