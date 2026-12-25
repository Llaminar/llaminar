# Native architecture replay shares the existing grouped projection owner.
if(HAVE_CUDA AND TARGET v2_integration_cuda_gemm_parity)
    add_v2_test(V2_Integration_CUDAVerifierDispatchTableNativeReplay
        COMMAND $<TARGET_FILE:v2_integration_cuda_gemm_parity>
            --gtest_filter=Test__CUDAGemmParity.GroupedVerifierDispatchTableNativeReplay
        LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;GroupedVerifierRows;Regression"
        MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 60
        ENVIRONMENT "LLAMINAR_PERF_STATS_SUMMARY=1;LLAMINAR_SKIP_ROCM_STARTUP=1")
    list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDAVerifierDispatchTableNativeReplay)
endif()

if(HAVE_CUDA)
    add_executable(v2_unit_cuda_retained_gdn_codebook_dispatch
        unit/moe/Test__CUDARetainedGDNCodebookDispatch.cpp)
    if(TARGET v2_unit_cuda_retained_gdn_codebook_dispatch)
        target_link_libraries(v2_unit_cuda_retained_gdn_codebook_dispatch
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main)
        add_v2_test(V2_Unit_CUDARetainedGDNCodebookDispatch
            COMMAND $<TARGET_FILE:v2_unit_cuda_retained_gdn_codebook_dispatch>
            LABELS "V2;Unit;DeviceFree;CUDA;GDN;NativeQuantised;Prefill;Regression"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 15
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=1")
    endif()

    add_executable(v2_integration_cuda_retained_gdn_codebook_replay
        integration/kernels/cuda/Test__CUDARetainedGDNCodebookReplay.cpp)
    if(TARGET v2_integration_cuda_retained_gdn_codebook_replay)
        target_link_libraries(v2_integration_cuda_retained_gdn_codebook_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_retained_gdn_codebook_replay FullInventory)
        add_v2_test(V2_Integration_CUDARetainedGDNCodebookReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_retained_gdn_codebook_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;GDN;NativeQuantised;Prefill;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDARetainedGDNCodebookReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDARetainedGDNCodebookReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_retained_hcffn_router_and_codebook_replay
        integration/kernels/cuda/Test__CUDARetainedHCFFNRouterAndCodebookReplay.cpp)
    if(TARGET v2_integration_cuda_retained_hcffn_router_and_codebook_replay)
        target_link_libraries(v2_integration_cuda_retained_hcffn_router_and_codebook_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_retained_hcffn_router_and_codebook_replay FullInventory)
        add_v2_test(V2_Integration_CUDARetainedHCFFNRouterAndCodebookReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_retained_hcffn_router_and_codebook_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;MoE;NativeQuantised;Prefill;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDARetainedHCFFNRouterAndCodebookReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDARetainedHCFFNRouterAndCodebookReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_mapped_grouped_verifier_hcffn_replay
        integration/kernels/cuda/Test__CUDAMappedGroupedVerifierHCFFNReplay.cpp)
    if(TARGET v2_integration_cuda_mapped_grouped_verifier_hcffn_replay)
        target_link_libraries(v2_integration_cuda_mapped_grouped_verifier_hcffn_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_mapped_grouped_verifier_hcffn_replay FullInventory)
        add_v2_test(V2_Integration_CUDAMappedGroupedVerifierHCFFNReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_mapped_grouped_verifier_hcffn_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;MoE;NativeQuantised;MTP;GroupedVerifierRows;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDAMappedGroupedVerifierHCFFNReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDAMappedGroupedVerifierHCFFNReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_mapped_overlay_prefill_hcffn_replay
        integration/kernels/cuda/Test__CUDAMappedOverlayPrefillHCFFNReplay.cpp
        integration/kernels/deepseek4/DeepSeekV4NativeAttentionGridProbe.cu)
    if(TARGET v2_integration_cuda_mapped_overlay_prefill_hcffn_replay)
        target_link_libraries(v2_integration_cuda_mapped_overlay_prefill_hcffn_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_mapped_overlay_prefill_hcffn_replay FullInventory)
        add_v2_test(V2_Integration_CUDAMappedOverlayPrefillHCFFNReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_mapped_overlay_prefill_hcffn_replay>
                --gtest_filter=-Test__CUDAMappedOverlayPrefillHCFFNReplay.Region2DirectP2PBroadcastOverlapReplay
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;MoE;ExpertOverlay;NativeQuantised;Prefill;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDAMappedOverlayPrefillHCFFNReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDAMappedOverlayPrefillHCFFNReplay)
        endif()
        add_v2_test(V2_Integration_CUDAMappedOverlayPrefillHCFFNP2PReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_mapped_overlay_prefill_hcffn_replay>
                --gtest_filter=Test__CUDAMappedOverlayPrefillHCFFNReplay.Region2DirectP2PBroadcastOverlapReplay
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;MoE;ExpertOverlay;NativeQuantised;Prefill;Replay;Regression;HardwareOptional;Devices2;CompletePeerAccess"
            MPI_PROCS 1 NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDAMappedOverlayPrefillHCFFNP2PReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDAMappedOverlayPrefillHCFFNP2PReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_lmhead_shadow_screen_replay
        integration/kernels/cuda/Test__CUDALMHeadShadowScreenReplay.cpp)
    if(TARGET v2_integration_cuda_lmhead_shadow_screen_replay)
        target_link_libraries(v2_integration_cuda_lmhead_shadow_screen_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_lmhead_shadow_screen_replay FullInventory)
        add_v2_test(V2_Integration_CUDALMHeadShadowScreenReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_lmhead_shadow_screen_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;LMHead;NativeQuantised;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDALMHeadShadowScreenReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDALMHeadShadowScreenReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_retained_prefill_gdn_qsa_replay
        integration/kernels/cuda/Test__CUDARetainedPrefillGDNQSAReplay.cpp)
    if(TARGET v2_integration_cuda_retained_prefill_gdn_qsa_replay)
        target_link_libraries(v2_integration_cuda_retained_prefill_gdn_qsa_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_retained_prefill_gdn_qsa_replay FullInventory)
        add_v2_test(V2_Integration_CUDARetainedPrefillGDNQSAReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_retained_prefill_gdn_qsa_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;GDN;QSA;NativeQuantised;Prefill;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDARetainedPrefillGDNQSAReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDARetainedPrefillGDNQSAReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_grouped_verifier_hcffn_roofline_replay
        integration/kernels/cuda/Test__CUDAGroupedVerifierHCFFNRooflineReplay.cpp)
    if(TARGET v2_integration_cuda_grouped_verifier_hcffn_roofline_replay)
        target_link_libraries(v2_integration_cuda_grouped_verifier_hcffn_roofline_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_grouped_verifier_hcffn_roofline_replay FullInventory)
        add_v2_test(V2_Integration_CUDAGroupedVerifierHCFFNRooflineReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_grouped_verifier_hcffn_roofline_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;MoE;NativeQuantised;MTP;GroupedVerifierRows;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDAGroupedVerifierHCFFNRooflineReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDAGroupedVerifierHCFFNRooflineReplay)
        endif()
    endif()

    add_executable(v2_integration_cuda_float_mixed_and_compat_replay
        integration/kernels/cuda/Test__CUDAFloatMixedAndCompatReplay.cpp)
    if(TARGET v2_integration_cuda_float_mixed_and_compat_replay)
        target_link_libraries(v2_integration_cuda_float_mixed_and_compat_replay
            PRIVATE llaminar2_core GTest::gtest GTest::gtest_main CUDA::cudart)
        v2_test_device_scope(v2_integration_cuda_float_mixed_and_compat_replay FullInventory)
        add_v2_test(V2_Integration_CUDAFloatMixedAndCompatReplay
            COMMAND $<TARGET_FILE:v2_integration_cuda_float_mixed_and_compat_replay>
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;GraphCapture;QSA;MoE;NativeQuantised;MTP;GroupedVerifierRows;Prefill;Replay;Regression;Devices1"
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 120
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1;LLAMINAR_PERF_STATS_SUMMARY=1")
        if(TEST V2_Integration_CUDAFloatMixedAndCompatReplay)
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_CUDAFloatMixedAndCompatReplay)
        endif()
    endif()
endif()
