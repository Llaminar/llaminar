# @file V2PooledReaderNativeTests.cmake
# @brief Native mapped owner reads retain explicit transport, capacity and lifetime coverage.
# Empty and positive cache geometries use independent registered cases so every
# format retains the standard deadline and its original publication/reset oracle.
# Actual supported cross-vendor source/reader components; native peer guards remain.
if(HAVE_CUDA AND HAVE_ROCM)
    foreach(_pooled_read_direction CUDAConsumerROCmStorage ROCmConsumerCUDAStorage)
        foreach(_pooled_read_capacity C0 Positive)
            # One original CTest process per PooledFormatReplayGroup (Count = 25).
            foreach(_pooled_read_group RANGE 0 24)
                set(_pooled_read_test "V2_Integration_CrossVendor_PooledImmutable_${_pooled_read_direction}_${_pooled_read_capacity}_ReadAllFormatsReplayGroup${_pooled_read_group}")
                add_v2_test(${_pooled_read_test}
                    COMMAND $<TARGET_FILE:v2_test_qwen4exp_device_primitives>
                        --gtest_filter=FormatGroups/CrossVendorCapturedReadFormats.${_pooled_read_direction}${_pooled_read_capacity}/${_pooled_read_group}
                        --gtest_death_test_style=threadsafe
                    LABELS "V2;Integration;ProductionTestPreflight;CUDA;ROCm;CrossVendor;Ngram;Source;Ownership;TraceReplay;Capture;Component;AllFormats;ByteExact;Regression"
                    CUDA_DEVICES 1 ROCM_DEVICES 1
                    MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30 RESOURCE_LOCK "cuda_gpu_0;rocm_gpu_0"
                    ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=0")
                list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS ${_pooled_read_test})
            endforeach()
        endforeach()
    endforeach()
endif()

# Focused native first-error lifecycle uses the same original real-provider cohort.
if(HAVE_CUDA AND HAVE_ROCM AND TARGET v2_test_qwen4exp_device_primitives)
    foreach(_cold_direction CUDAConsumerROCmStorage ROCmConsumerCUDAStorage)
        set(_cold_gate "V2_Integration_CrossVendor_PooledImmutable_${_cold_direction}_ColdPrefillFirstErrorReplay")
        add_v2_test(${_cold_gate}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_cohort_original_cases.py
                $<TARGET_FILE:v2_test_qwen4exp_device_primitives>
                --gtest_filter=ColdPrefillCase/CrossVendorColdPrefillReplay.${_cold_direction}/*
            LABELS "V2;Integration;ProductionTestPreflight;CUDA;ROCm;CrossVendor;Ngram;Source;Ownership;TraceReplay;Capture;Component;ByteExact;Regression"
            CUDA_DEVICES 1 ROCM_DEVICES 1
            MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30 RESOURCE_LOCK "cuda_gpu_0;rocm_gpu_0"
            ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=0")
        list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS ${_cold_gate})
    endforeach()
endif()


# Each original reader and owner is a distinct physical endpoint. The same
# geometry supplies CTest's lock list and the qualification for all capacities.
if(HAVE_CUDA AND HAVE_ROCM)
    set(_pooled_readers CUDA CUDA ROCm)
    set(_pooled_owners ROCm ROCm CUDA)
    set(_pooled_widths 2 4 2)
    foreach(_reader _owner _width IN ZIP_LISTS _pooled_readers _pooled_owners _pooled_widths)
        set(_pooled_topology "${_reader}Consumer${_width}${_owner}Owners")
        string(TOLOWER "${_reader}" _reader_family)
        string(TOLOWER "${_owner}" _owner_family)
        set(_pooled_${_reader_family}_devices 1)
        set(_pooled_${_owner_family}_devices ${_width})
        set(_pooled_multi_locks "${_reader_family}_gpu_0")
        math(EXPR _last_owner "${_width} - 1")
        foreach(_ordinal RANGE ${_last_owner})
            list(APPEND _pooled_multi_locks "${_owner_family}_gpu_${_ordinal}")
        endforeach()
        foreach(_pooled_capacity Positive MixedC0 AllC0)
            set(_pooled_multi_test "V2_Integration_CrossVendor_PooledImmutable_${_pooled_topology}_${_pooled_capacity}_Replay")
            add_v2_test(${_pooled_multi_test}
                COMMAND $<TARGET_FILE:v2_test_qwen4exp_device_primitives>
                    --gtest_filter=PooledImmutableProviderSourceDevice.CrossVendor${_pooled_topology}${_pooled_capacity}Replay
                LABELS "V2;Integration;ProductionTestPreflight;CUDA;ROCm;CrossVendor;Ngram;Source;Ownership;TraceReplay;Capture;Component;MultiOwner;ByteExact;Regression"
                CUDA_DEVICES ${_pooled_cuda_devices} ROCM_DEVICES ${_pooled_rocm_devices}
                MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30
                RESOURCE_LOCK "${_pooled_multi_locks}"
                ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=0")
            list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS ${_pooled_multi_test})
        endforeach()
    endforeach()
endif()

# Explicit same-vendor NoPeer candidates: eligibility and native economy remain unqualified until run.
if(TARGET v2_test_qwen4exp_device_primitives)
    foreach(_nopeer_backend CUDA ROCm)
        if((_nopeer_backend STREQUAL "CUDA" AND HAVE_CUDA) OR (_nopeer_backend STREQUAL "ROCm" AND HAVE_ROCM))
            if(_nopeer_backend STREQUAL "CUDA")
                set(_nopeer_skip_cuda 0)
                set(_nopeer_skip_rocm 1)
                set(_nopeer_locks "cuda_gpu_0;cuda_gpu_1")
            else()
                set(_nopeer_skip_cuda 1)
                set(_nopeer_skip_rocm 0)
                set(_nopeer_locks "rocm_gpu_0;rocm_gpu_1")
            endif()
            foreach(_nopeer_capacity C0 Positive)
                add_v2_test(V2_Integration_NoPeer_PooledImmutable_${_nopeer_backend}2_${_nopeer_capacity}_ReadAllFormatsReplay
                    COMMAND $<TARGET_FILE:v2_test_qwen4exp_device_primitives>
                        --gtest_filter=PooledImmutableProviderSourceDevice.NoPeerCaptured${_nopeer_backend}Consumer${_nopeer_backend}Storage${_nopeer_capacity}ReadAllFormats
                    LABELS "V2;Integration;${_nopeer_backend};NoPeerCandidate;Ngram;Ownership;Capture;Component;AllFormats;ByteExact;Regression"
                    MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30
                    RESOURCE_LOCK "${_nopeer_locks}"
                    ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=${_nopeer_skip_cuda};LLAMINAR_SKIP_ROCM_STARTUP=${_nopeer_skip_rocm}")
            endforeach()
        endif()
    endforeach()
endif()

# Ordinary production PLE early demand: useful trunk retires before the SAME delayed source worker.
if(TARGET v2_test_qwen4exp_device_primitives)
    foreach(_causal_backend CUDA ROCm)
        if((_causal_backend STREQUAL "CUDA" AND HAVE_CUDA) OR (_causal_backend STREQUAL "ROCm" AND HAVE_ROCM))
            string(TOLOWER "${_causal_backend}" _causal_lock)
            if(_causal_backend STREQUAL "CUDA")
                set(_causal_env "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=0;LLAMINAR_SKIP_ROCM_STARTUP=1")
            else()
                set(_causal_env "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=0")
            endif()
            foreach(_causal_backing SSD RAM)
                set(_causal_name "V2_Integration_PooledEarlyCurrentCausal_${_causal_backend}_${_causal_backing}")
                add_v2_test(${_causal_name}
                    COMMAND $<TARGET_FILE:v2_test_qwen4exp_device_primitives>
                        --gtest_filter=PooledImmutableProviderSourceDevice.ProductionEarlyCurrent${_causal_backend}${_causal_backing}Causal
                    LABELS "V2;Integration;ProductionTestPreflight;${_causal_backend};Ngram;ReadAhead;Capture;Component;ByteExact;Lifecycle;Regression"
                    MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 90 RESOURCE_LOCK "${_causal_lock}_gpu_0"
                    ENVIRONMENT "${_causal_env}")
                list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS ${_causal_name})
            endforeach()
        endif()
    endforeach()
endif()

if(TARGET v2_test_qwen4exp_primitives)
    add_v2_test(V2_Integration_ImmutableLookupClosedWorkerGateLifecycle
        COMMAND $<TARGET_FILE:v2_test_qwen4exp_primitives>
            --gtest_filter=ImmutableLookupSubordinate.ClosedWorkerGatePreservesOriginalSourceTaskAndRetirement:ImmutableLookupSubordinate.ClosedOriginalGroupWorkerGatePreservesAdmissionAndWithdraws:ImmutableLookupSubordinate.ClosedOriginalWorkerDispatchFailureWithdrawsBorrow:ImmutableLookupSubordinate.ClosedOriginalGroupRequestFrontierRejectsStaleReadyEvidence
        LABELS "V2;Integration;ProductionTestPreflight;DeviceFree;CPU;Ngram;ReadAhead;Lifecycle;Regression"
        MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30
        ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=1")
    list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_ImmutableLookupClosedWorkerGateLifecycle)
endif()

# The actual closed compact query uses invocation bounds with unchanged bank storage.
if(TARGET v2_test_qwen4exp_primitives)
    add_v2_test(V2_Integration_PooledCompactCapturedQueryBoundReplay
        COMMAND $<TARGET_FILE:v2_test_qwen4exp_primitives>
            --gtest_filter=PooledImmutableCoordinator.CompactCapturedQueryBoundIsTightAndCaptureComplete:PooledImmutableCoordinator.LocalHotCompactMissesReuseOriginalUnionAndRejectForeignRosters
        LABELS "V2;Integration;ProductionTestPreflight;CPU;DeviceFree;Ngram;LiveExtent;Capture;TraceReplay;Regression"
        MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30
        ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=1")
    list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_PooledCompactCapturedQueryBoundReplay)
endif()

# Exact small union dispatch and the existing genuine original-source replay.
if(TARGET v2_test_qwen4exp_primitives)
    add_v2_test(V2_Integration_PooledCompactCooperativeUnionLaunchReplay
        COMMAND $<TARGET_FILE:v2_test_qwen4exp_primitives>
            --gtest_filter=PooledImmutableCoordinator.CooperativeUnionLaunchPolicyIsCaptureComplete
        LABELS "V2;Integration;ProductionTestPreflight;CPU;DeviceFree;Ngram;Capture;TraceReplay;Regression"
        MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 30
        ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=1;LLAMINAR_SKIP_CUDA_STARTUP=1;LLAMINAR_SKIP_ROCM_STARTUP=1")
    list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_PooledCompactCooperativeUnionLaunchReplay)
endif()
