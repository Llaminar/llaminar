#[=[
@file V2ROCmRetainedQSAQ81Tests.cmake
@brief Register Stage 2A ROCm Decode QSA + blk.48 MTP Always-On Hadamard Q8_1 replay tests in production preflight.
]=]
include_guard(DIRECTORY)
if(NOT HAVE_ROCM)
    return()
endif()

add_executable(v2_integration_rocm_retained_qsa_q81_replay
    integration/kernels/rocm/Test__ROCmRetainedQSAQ81Replay.cpp)
if(NOT TARGET v2_integration_rocm_retained_qsa_q81_replay)
    return()
endif()
target_link_libraries(v2_integration_rocm_retained_qsa_q81_replay PRIVATE
    llaminar2_core v2_core_gtest_main hip::host)
v2_test_device_scope(v2_integration_rocm_retained_qsa_q81_replay FullInventory)

add_v2_test(V2_Integration_ROCmRetainedQSAQ81Replay
    COMMAND $<TARGET_FILE:v2_integration_rocm_retained_qsa_q81_replay>
    LABELS "V2;Integration;ProductionTestPreflight;ROCm;Attention;KVCache;GraphCapture;Replay;ByteExact;Regression;Devices1"
    MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
    ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=0")
if(TEST V2_Integration_ROCmRetainedQSAQ81Replay)
    list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_ROCmRetainedQSAQ81Replay)
endif()

add_executable(v2_integration_rocm_qwen4_35b_megakernel_replay
    integration/kernels/rocm/Test__ROCmQwen435BMegakernelReplay.cpp)
if(TARGET v2_integration_rocm_qwen4_35b_megakernel_replay)
    target_link_libraries(v2_integration_rocm_qwen4_35b_megakernel_replay PRIVATE
        llaminar2_core v2_core_gtest_main hip::host)
    v2_test_device_scope(v2_integration_rocm_qwen4_35b_megakernel_replay FullInventory)

    add_v2_test(V2_Integration_ROCmQwen435BMegakernelReplay
        COMMAND $<TARGET_FILE:v2_integration_rocm_qwen4_35b_megakernel_replay>
        LABELS "V2;Integration;ProductionTestPreflight;ROCm;Qwen4Exp;MoE;GDN;GraphCapture;Replay;ByteExact;Regression;Devices1"
        MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 180
        ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=0")
    if(TEST V2_Integration_ROCmQwen435BMegakernelReplay)
        list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_ROCmQwen435BMegakernelReplay)
    endif()
endif()
