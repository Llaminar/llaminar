#[=[
@file V2ROCmLMHeadShadowScreenTests.cmake
@brief Register Track 70 LMHead shadow-screen PMA admission unit test and ROCm captured-graph 0-ULP replay test.
]=]
include_guard(DIRECTORY)

add_executable(v2_unit_lmhead_shadow_admission
    unit/planning/Test__LMHeadShadowAdmission.cpp)
if(TARGET v2_unit_lmhead_shadow_admission)
    target_link_libraries(v2_unit_lmhead_shadow_admission
        PRIVATE llaminar2_core GTest::gtest GTest::gtest_main)
    add_v2_test(V2_Unit_LMHeadShadowAdmission
        COMMAND $<TARGET_FILE:v2_unit_lmhead_shadow_admission>
        LABELS "V2;Unit;ProductionTestPreflight;DeviceFree;Planning;Memory;LMHead;Regression"
        MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30
        ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=1")
    if(TEST V2_Unit_LMHeadShadowAdmission)
        list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Unit_LMHeadShadowAdmission)
    endif()
endif()

if(HAVE_ROCM)
    add_executable(v2_integration_rocm_lmhead_shadow_screen_replay
        integration/kernels/rocm/Test__ROCmLMHeadShadowScreenReplay.cpp)
    if(TARGET v2_integration_rocm_lmhead_shadow_screen_replay)
        target_link_libraries(v2_integration_rocm_lmhead_shadow_screen_replay
            PRIVATE llaminar2_core v2_core_gtest_main hip::host)
        target_include_directories(v2_integration_rocm_lmhead_shadow_screen_replay
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        v2_test_device_scope(v2_integration_rocm_lmhead_shadow_screen_replay FullInventory)
        add_v2_test(V2_Integration_ROCmLMHeadShadowScreenReplay
            COMMAND $<TARGET_FILE:v2_integration_rocm_lmhead_shadow_screen_replay>
            LABELS "V2;Integration;ProductionTestPreflight;ROCm;LMHead;NativeQuantised;Q8_0;Q6_K;GraphCapture;Replay;ByteExact;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 180
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=0;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_ROCmLMHeadShadowScreenReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_ROCmLMHeadShadowScreenReplay)
        endif()
    endif()
endif()
