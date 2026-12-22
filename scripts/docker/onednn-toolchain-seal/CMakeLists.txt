cmake_minimum_required(VERSION 3.18)
project(llaminar_toolchain_onednn LANGUAGES C CXX)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

include("${LLAMINAR_ONEDNN_CMAKE_DIR}/CPUInstructionSet.cmake")
llaminar_configure_cpu_instruction_set()
include("${LLAMINAR_ONEDNN_CMAKE_DIR}/OneDNNBuild.cmake")
llaminar_prepare_onednn(
    "${LLAMINAR_ONEDNN_SOURCE_DIR}"
    "${ONEDNN_GIT_REF}"
    _onednn_dir
    _onednn_lib)
message(STATUS "Toolchain authenticated OneDNN: ${_onednn_lib}")
