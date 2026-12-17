# @file CMakeLists.txt
# @brief Host-portable native codec inventory probe under its own declared CPU envelope.
#
# Cross-ISA x86 builds (such as compiling an AVX-512 test-runner on an AVX2
# cloud runner) cannot execute AVX-512 binaries during POST_BUILD. On x86-64
# this directory enters V2's secondary CPU envelope scope and compiles
# v2_native_fixed_head_pipeline_inventory under the coherent SCALAR envelope
# (-march=x86-64 with all optional LLAMINAR_COMPILED_WITH_* definitions = 0),
# registered with cpu_host_compile_contract.py. On AArch64, NEON is mandatory
# across every host, so the probe stays in the canonical build envelope.
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/V2CPUSecondaryEnvelope.cmake")

if(NOT LLAMINAR_CPU_DEFAULT_ISA STREQUAL "NEON")
    v2_enter_cpu_secondary_envelope_scope()
endif()

add_executable(v2_native_fixed_head_pipeline_inventory
    "${CMAKE_CURRENT_LIST_DIR}/../integration/transfer/NativeFixedHeadPipelineInventoryMain.cpp")
target_include_directories(v2_native_fixed_head_pipeline_inventory PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/..")
target_compile_features(v2_native_fixed_head_pipeline_inventory PRIVATE cxx_std_23)

if(NOT LLAMINAR_CPU_DEFAULT_ISA STREQUAL "NEON")
    v2_declare_cpu_secondary_envelope_target(v2_native_fixed_head_pipeline_inventory SCALAR)
endif()
