# @file CMakeLists.txt
# @brief Llaminar V2 build, native toolchain and public target contracts.
# Backend dependencies, generated model resources, and public header usage
# requirements are owned here so serving tools compile independently of tests.
# Dependency phase owners distinguish resumable configured work from a proven
# installation; incomplete builds never authorize a different serving route.
cmake_minimum_required(VERSION 3.18)

# Define custom build types BEFORE project() so they're recognized.
# Define custom build type: Integration (Release + Snapshots + Debug symbols + Assertions)
# Usage: cmake -DCMAKE_BUILD_TYPE=Integration
# This enables optimized code with snapshot capture, backtraces for debugging, AND assertions.
# Note: NDEBUG is still set to get Release-like behavior from stdlib, but LLAMINAR_ENABLE_ASSERTIONS
# keeps our custom assertions active for integration testing.
set(CMAKE_CXX_FLAGS_INTEGRATION "-O3 -g -DNDEBUG -DLLAMINAR_ENABLE_ASSERTIONS" CACHE STRING "Flags for Integration builds (Release + debug symbols + assertions)")
set(CMAKE_C_FLAGS_INTEGRATION "-O3 -g -DNDEBUG -DLLAMINAR_ENABLE_ASSERTIONS" CACHE STRING "Flags for Integration builds (Release + debug symbols + assertions)")
if(NOT DEFINED CMAKE_CUDA_FLAGS_INTEGRATION OR CMAKE_CUDA_FLAGS_INTEGRATION STREQUAL "")
    set(CMAKE_CUDA_FLAGS_INTEGRATION "-O3 -g -DNDEBUG -DLLAMINAR_ENABLE_ASSERTIONS" CACHE STRING "CUDA flags for Integration builds (Release + debug symbols + assertions)" FORCE)
endif()
if(NOT DEFINED CMAKE_HIP_FLAGS_INTEGRATION OR CMAKE_HIP_FLAGS_INTEGRATION STREQUAL "")
    set(CMAKE_HIP_FLAGS_INTEGRATION "-O3 -g -DNDEBUG -DLLAMINAR_ENABLE_ASSERTIONS" CACHE STRING "HIP flags for Integration builds (Release + debug symbols + assertions)" FORCE)
endif()
set(CMAKE_EXE_LINKER_FLAGS_INTEGRATION "" CACHE STRING "Linker flags for Integration builds")
mark_as_advanced(
    CMAKE_CXX_FLAGS_INTEGRATION
    CMAKE_C_FLAGS_INTEGRATION
    CMAKE_CUDA_FLAGS_INTEGRATION
    CMAKE_HIP_FLAGS_INTEGRATION
    CMAKE_EXE_LINKER_FLAGS_INTEGRATION)

# Keep the supported configuration set closed. In particular, arbitrary
# single-config names must fail during configuration instead of silently
# inheriting empty compiler flags.
set(LLAMINAR_SUPPORTED_BUILD_TYPES Debug Release Integration)
set(CMAKE_CONFIGURATION_TYPES "${LLAMINAR_SUPPORTED_BUILD_TYPES}" CACHE STRING "" FORCE)
if(CMAKE_BUILD_TYPE AND NOT CMAKE_BUILD_TYPE IN_LIST LLAMINAR_SUPPORTED_BUILD_TYPES)
    message(FATAL_ERROR
        "Unsupported CMAKE_BUILD_TYPE='${CMAKE_BUILD_TYPE}'. "
        "Choose Debug, Release, or Integration.")
endif()

# Project declaration - MUST come after custom build type definitions
# The build type flags are picked up by the compiler setup during project()
project(llaminar2 LANGUAGES C CXX)

# Always export the complete compilation database so build-contract and SDK-binding
# tests audit every C/CXX/CUDA/HIP and secondary-envelope command reliably.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Repository checkout root: the single authority for repository-relative paths
# (external/ dependencies and test sources) in this directory and tests/v2, in
# every backend configuration.
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# Compile the same small semantic source identity into capture and offline replay.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MTPDepthReplayIdentity.cmake")

# =============================================================================
# Enable ccache if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    message(STATUS "V2: Found ccache: ${CCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    # Also cache nvcc and hipcc TUs — these are the slowest in the build
    # (multi-arch fatbin + ROCm headers). Ccache 4.0+ supports both.
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_HIP_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
else()
    message(STATUS "V2: ccache not found - using direct compilation")
endif()

# =============================================================================
# Code Coverage Support (Debug builds only)
# =============================================================================
# When coverage flags are detected in CMAKE_CXX_FLAGS_DEBUG, ensure gcov
# library is linked to all targets. This is required because --coverage
# generates profiling calls that need libgcov at link time.
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    if(CMAKE_CXX_FLAGS_DEBUG MATCHES "--coverage")
        message(STATUS "V2: Code coverage enabled - linking gcov library")
        link_libraries(gcov)
    endif()
endif()

# The target toolchain selects the compiler envelope; never inject x86 flags
# into an ARM compiler or silently reuse an incompatible cached ISA selection.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/CPUInstructionSet.cmake")
llaminar_configure_cpu_instruction_set()

# Backend options (Phase 6: Heterogeneous Multi-GPU)
# CUDA and ROCm CAN coexist - compiled in separate translation units
# Enable both for mixed NVIDIA + AMD GPU systems
# DEFAULT: ON - most development machines have at least one GPU type
option(HAVE_CUDA "Enable CUDA backend" ON)
option(HAVE_ROCM "Enable ROCm backend" ON)
option(HAVE_VULKAN "Enable Vulkan backend" OFF)
option(LLAMINAR_BUILD_TESTS "Configure and build Llaminar V2 tests" ON)
if(LLAMINAR_BUILD_TESTS AND CMAKE_VERSION VERSION_LESS 4.0)
    # Earlier CTest versions execute timeout signals but omit their actual
    # retirement properties from JSON. The mandatory ownership inventory must
    # observe those fields; do not build a test image that cannot certify them.
    message(FATAL_ERROR
        "Llaminar test builds require CMake/CTest >=4.0 for timeout-owner JSON metadata. "
        "Install the repository-pinned build tools; do not weaken MPI ownership checks.")
endif()

# Source-bound model policy: Automatic selects only the measured native owner
# operation. Explicit Serial/Four remain first-class; no serving/env override.
set(LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS "automatic" CACHE STRING
    "Physical-M1 owner gate/up policy: automatic|serial|four_worker_planes")
set_property(CACHE LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS PROPERTY STRINGS automatic serial four_worker_planes)
if(NOT LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS MATCHES "^(automatic|serial|four_worker_planes)$")
    message(FATAL_ERROR "Invalid LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS; use automatic, serial or four_worker_planes")
endif()
if(LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS STREQUAL "four_worker_planes" AND NOT HAVE_ROCM)
    message(FATAL_ERROR "Explicit owner partition planes require the ROCm backend")
endif()

set(LLAMINAR_SHARED_CORE_DEFAULT OFF)
if(HAVE_CUDA OR HAVE_ROCM)
    set(LLAMINAR_SHARED_CORE_DEFAULT ON)
endif()
option(LLAMINAR_SHARED_CORE
    "Build llaminar2_core as a shared library so GPU device links are paid once and tests link the core DSO"
    ${LLAMINAR_SHARED_CORE_DEFAULT})
if(LLAMINAR_SHARED_CORE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    message(STATUS "V2: Shared llaminar2_core enabled; GPU backend archives will be folded into the core link once")
endif()

# ML Heuristic auto-retraining option
# When enabled, automatically checks CSV hash and retrains ML model on every build
# Only retrains if benchmark data actually changed (hash-based, fast check)
# DEFAULT: OFF (run manually to avoid long builds)
option(AUTO_RETRAIN_ML_HEURISTIC "Automatically retrain ML heuristic if CSV changed" OFF)

# ONNX Runtime option for neural network heuristic
option(USE_ONNX_HEURISTIC "Enable ONNX Runtime for neural network heuristic" ON)

# OneDNN option for optimized INT8 GEMM
option(USE_ONEDNN "Enable OneDNN for INT8 GEMM acceleration" ON)

# Attention input dumping (for debugging JIT kernel issues)
# When enabled, dumps Q/K/V/mask inputs to disk for each JIT attention invocation
option(DUMP_ATTENTION_INPUTS "Dump attention kernel inputs to disk for debugging" OFF)

# =============================================================================
# Required Platform Dependencies
# =============================================================================
find_package(MPI REQUIRED COMPONENTS CXX)
# OpenMPI CPU-set arguments name hwloc logical cores, not Linux OS CPU IDs.
# Canonical cold CPU discovery publishes that conversion once; this explicit
# dependency does not enable the older optional HAVE_HWLOC NUMA detector.
find_package(PkgConfig REQUIRED)
pkg_check_modules(LLAMINAR_CPU_PLACEMENT_HWLOC REQUIRED IMPORTED_TARGET hwloc>=2.1)
find_package(OpenMP REQUIRED COMPONENTS CXX)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/OpenMPRuntimeBinding.cmake")
llaminar_openmp_runtime_soname(LLAMINAR_OPENMP_RUNTIME_SONAME)

if(NOT MPIEXEC_EXECUTABLE)
    message(FATAL_ERROR "Llaminar requires OpenMPI, but CMake did not find an MPI launcher")
endif()

execute_process(
    COMMAND "${MPIEXEC_EXECUTABLE}" --version
    RESULT_VARIABLE LLAMINAR_MPIEXEC_VERSION_RESULT
    OUTPUT_VARIABLE LLAMINAR_MPIEXEC_VERSION_OUTPUT
    ERROR_VARIABLE LLAMINAR_MPIEXEC_VERSION_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE)
set(LLAMINAR_MPIEXEC_VERSION_TEXT "${LLAMINAR_MPIEXEC_VERSION_OUTPUT}\n${LLAMINAR_MPIEXEC_VERSION_ERROR}")
if(NOT LLAMINAR_MPIEXEC_VERSION_RESULT EQUAL 0 OR
   NOT LLAMINAR_MPIEXEC_VERSION_TEXT MATCHES "Open MPI|OpenRTE")
    message(FATAL_ERROR
        "Llaminar requires OpenMPI. Found MPI launcher '${MPIEXEC_EXECUTABLE}', "
        "but '${MPIEXEC_EXECUTABLE} --version' did not report Open MPI.\n"
        "Output:\n${LLAMINAR_MPIEXEC_VERSION_TEXT}")
endif()
string(REGEX MATCH "^[^\n]+" LLAMINAR_OPENMPI_VERSION_LINE "${LLAMINAR_MPIEXEC_VERSION_TEXT}")
message(STATUS "V2: ${LLAMINAR_OPENMPI_VERSION_LINE}")

find_path(NUMA_INCLUDE_DIR NAMES numa.h)
find_library(NUMA_LIBRARY NAMES numa)
if(NOT NUMA_INCLUDE_DIR OR NOT NUMA_LIBRARY)
    if(APPLE)
        message(FATAL_ERROR
            "Native macOS inference is not implemented: the CPU memory/placement backend requires Linux libnuma. "
            "Do not substitute a NUMA stub. Focused native ARM primitive tests can be configured with "
            "cmake -S tests/v2/portability -B build_arm_portability -G Ninja.")
    endif()
    message(FATAL_ERROR
        "Llaminar requires libnuma headers and library. Install libnuma-dev/numactl-devel.")
endif()
message(STATUS "V2: Found libnuma include: ${NUMA_INCLUDE_DIR}")
message(STATUS "V2: Found libnuma library: ${NUMA_LIBRARY}")

# =============================================================================
# GPU Backend Configuration (Phase 6: Multi-GPU)
# =============================================================================
# CUDA and ROCm CAN coexist in the same binary when:
#   1. CUDA code is in separate .cu files (compiled by nvcc)
#   2. ROCm code is in separate .cpp files (compiled by hipcc)
#   3. Common code uses abstract IBackend interface (no GPU headers)
#
# This enables heterogeneous multi-GPU: NVIDIA + AMD in the same system
if(HAVE_CUDA AND HAVE_ROCM)
    message(STATUS "V2: Both CUDA and ROCm enabled (heterogeneous multi-GPU)")
    message(STATUS "V2: NVIDIA GPUs via CUDA, AMD GPUs via ROCm")
endif()

# =============================================================================
# Ninja Build Parallelism & Dependency Optimization
# =============================================================================
# Enforce the native_build RAM pool for ALL Ninja builds (including CPU-only
# AMX PR shards where HAVE_CUDA=OFF), otherwise Ninja launches processors+2
# concurrent -O3 C++ compilers and OOM-kills 16 GiB hosted runners.
# CMAKE_OPTIMIZE_DEPENDENCIES removes spurious order-only edges from test
# object compilations to libllaminar2_core.so (preserving custom-target edges
# like generated headers) so compile shards do not redundantly build core.
set(LLAMINAR_NVCC_THREADS 0)
if(CMAKE_GENERATOR MATCHES "Ninja")
    if(NOT HAVE_CUDA)
        set(CMAKE_OPTIMIZE_DEPENDENCIES ON)
    endif()
    include(ProcessorCount)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/CUDABuildParallelism.cmake")
    ProcessorCount(_build_processors)
    cmake_host_system_information(RESULT _build_memory_mib QUERY TOTAL_PHYSICAL_MEMORY)
    if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "/sys/fs/cgroup/memory.max")
        file(STRINGS "/sys/fs/cgroup/memory.max" _cgroup_memory_bytes LIMIT_COUNT 1)
        if(_cgroup_memory_bytes MATCHES "^[0-9]+$")
            math(EXPR _cgroup_memory_mib "${_cgroup_memory_bytes} / 1048576")
            if(_cgroup_memory_mib LESS _build_memory_mib)
                set(_build_memory_mib "${_cgroup_memory_mib}")
            endif()
        endif()
    endif()
    llaminar_configure_cuda_ninja_pools("${_build_memory_mib}" "${_build_processors}")
endif()

# =============================================================================
# CUDA Backend Configuration
# =============================================================================
if(HAVE_CUDA)
    # CMake initializes CMAKE_CUDA_ARCHITECTURES during enable_language(CUDA)
    # from CUDAARCHS or the compiler default. Seed our project default first so
    # a fresh configure targets sm_86 instead of nvcc's older fallback.
    if((NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
       AND NOT DEFINED ENV{CUDAARCHS})
        set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)
    endif()

    enable_language(CUDA)
    # CUDA 13 supports the C++20 device dialect used by the production kernels.
    # Set the project-wide floor here so standalone benchmarks and tools cannot
    # silently fall back to CMake's older compiler default.
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS ON)
    find_package(CUDAToolkit REQUIRED)
    
    message(STATUS "V2: CUDA enabled")
    message(STATUS "V2: CUDA Toolkit Version: ${CUDAToolkit_VERSION}")
    message(STATUS "V2: CUDA Include: ${CUDAToolkit_INCLUDE_DIRS}")
    message(STATUS "V2: nvcc: ${CMAKE_CUDA_COMPILER}")
    
    # ONNX Runtime for neural network heuristic
    if(USE_ONNX_HEURISTIC)
        # Look for ONNX Runtime in /opt/onnxruntime (manual install)
        set(ONNXRUNTIME_ROOT "/opt/onnxruntime")
        
        if(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
            message(STATUS "V2: ONNX Runtime found at ${ONNXRUNTIME_ROOT}")
            message(STATUS "V2: Neural network heuristic enabled (Test R²=0.96)")
            
            set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
            set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
            
            add_compile_definitions(HAVE_ONNX_RUNTIME)
        else()
            message(STATUS "V2: ONNX Runtime not found at ${ONNXRUNTIME_ROOT}")
            message(STATUS "V2: Neural network heuristic disabled")
            message(STATUS "V2: Download from: https://github.com/microsoft/onnxruntime/releases")
            message(STATUS "V2: Extract to: /opt/onnxruntime")
            set(USE_ONNX_HEURISTIC OFF)
        endif()
    endif()
    
    # CUDA compile flags. NativeQuantised prefill uses Ampere+ ldmatrix/mma.sync
    # instructions guarded by __CUDA_ARCH__ >= 800, so a CUDA build must include
    # at least one SM80+ target. A stale pre-Ampere-only cache compiles the kernel
    # body to no-ops and returns all-zero GEMM outputs.
    # Honor CMAKE_CUDA_ARCHITECTURES so release images can be built for a
    # specific fleet or a local smoke-test GPU without forcing a broad fatbin.
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)
    endif()
    set(LLAMINAR_HAS_AMPERE_CUDA_ARCH OFF)
    foreach(LLAMINAR_CUDA_ARCH IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(TOLOWER "${LLAMINAR_CUDA_ARCH}" LLAMINAR_CUDA_ARCH_LOWER)
        if(LLAMINAR_CUDA_ARCH_LOWER MATCHES "^(all|all-major|native)$")
            set(LLAMINAR_HAS_AMPERE_CUDA_ARCH ON)
        else()
            string(REGEX REPLACE "-.*$" "" LLAMINAR_CUDA_ARCH_NUMBER "${LLAMINAR_CUDA_ARCH_LOWER}")
            if(LLAMINAR_CUDA_ARCH_NUMBER MATCHES "^[0-9]+$" AND LLAMINAR_CUDA_ARCH_NUMBER GREATER_EQUAL 80)
                set(LLAMINAR_HAS_AMPERE_CUDA_ARCH ON)
            endif()
        endif()
    endforeach()
    if(NOT LLAMINAR_HAS_AMPERE_CUDA_ARCH)
        message(FATAL_ERROR
            "V2: CUDA NativeQuantised requires compiling at least one SM80+ architecture. "
            "Current CMAKE_CUDA_ARCHITECTURES='${CMAKE_CUDA_ARCHITECTURES}'. "
            "Reconfigure with a local SM80+ value such as "
            "-DCMAKE_CUDA_ARCHITECTURES=86.")
    endif()
    message(STATUS "V2: CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -t ${LLAMINAR_NVCC_THREADS}")
    
    # CUDA optimization flags for Release builds
    # --use_fast_math: Enable fast math intrinsics (~10-30% speedup, slight precision loss)
    # --ftz=true: Flush ordinary CUDA arithmetic; shared explicit cross-backend
    # FP32 primitives opt out where their byte contract preserves subnormals.
    # --prec-div=false: Fast division (slightly less accurate, negligible for inference)
    # --prec-sqrt=false: Fast sqrt (slightly less accurate)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math --ftz=true --prec-div=false --prec-sqrt=false")
endif()

# =============================================================================
# ROCm Backend Configuration
# =============================================================================
if(HAVE_ROCM)
    # All image roles expose the SDK selected by the shared installer. Honour
    # an explicit staged SDK for qualification; do not mix its headers/compiler
    # with libraries discovered independently from the legacy /opt/rocm tree.
    if(NOT DEFINED ROCM_PATH)
        if(DEFINED ENV{ROCM_PATH})
            set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "ROCm installation path")
        else()
            set(ROCM_PATH "/opt/rocm-sdk" CACHE PATH "ROCm installation path")
        endif()
    endif()
    
    # Resolve targets before HIP compiler discovery; never overwrite caller intent.
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/ROCmArchitectures.cmake")
    enable_language(HIP)
    # Compiler relocation discovers device bitcode relative to its executable,
    # but its implicit HIP header search may still name the legacy /opt/rocm.
    # CMake can then suppress the selected SDK's include as supposedly implicit.
    # Bind both compiler roots for every HIP target, including native fixtures,
    # and its link step. A staged qualification must not be a mixed-SDK build.
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:HIP>:--hip-path=${ROCM_PATH}>"
        "$<$<COMPILE_LANGUAGE:HIP>:--rocm-path=${ROCM_PATH}>")
    add_link_options(
        "$<$<LINK_LANGUAGE:HIP>:--hip-path=${ROCM_PATH}>"
        "$<$<LINK_LANGUAGE:HIP>:--rocm-path=${ROCM_PATH}>")
    # The pinned ROCm compiler supports C++20 in host and device compilation.
    # Individual targets may opt into C++23, but no HIP translation unit may
    # inherit the legacy C++17 default.
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_EXTENSIONS ON)
    
    # Find HIP
    list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    
    message(STATUS "V2: ROCm enabled")
    message(STATUS "V2: ROCm Path: ${ROCM_PATH}")
    message(STATUS "V2: HIP Version: ${hip_VERSION}")
    message(STATUS "V2: hipcc: ${HIP_HIPCC_EXECUTABLE}")
    
    # Note: hipcc's -parallel-jobs conflicts with CMake's --parallel, so we rely
    # on CMake's build parallelism instead (multiple hipcc processes in parallel)
endif()

# =============================================================================
# Backend Library Compilation (Phase 3)
# =============================================================================

# Find Python3 for code generation scripts (needed before backend compilation)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
message(STATUS "V2: Found Python3: ${Python3_EXECUTABLE}")

# Register allocation is a build invariant, including standalone test kernels.
# Install the policy before targets inherit their compiler launchers/options.
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/GpuSpillGuard.cmake)

# Only warnings whose code has no useful result are errors: a value-returning
# function that can reach its end (nvcc 940 in device code), and an `extern
# __device__` variable that a whole-program CUDA unit silently replaces by a
# private zero-filled copy (20044).
add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-Werror=return-type>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror=return-type>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--diag-error=940,20044>")
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/CanonicalCollective.cmake")

# CUDA backend (separate .cu compilation unit)
if(HAVE_CUDA)
    # JIT compilation architecture - no precompiled variants needed
    # Kernels compiled on-demand at runtime via NVRTC
    # Benefits:
    # - Build time: 25 minutes → 30 seconds (50× faster)
    # - Binary size: 1GB → 10MB (100× smaller)
    # - Unlimited dynamic configs (vs 37,380 fixed)
    # - GPU-adaptive (auto-compiles for target architecture)
    
    # CUDA kernels
    set(CUDA_KERNEL_SOURCES
        kernels/cuda/gemm/CuBLASGemmKernel.cu              # cuBLAS wrapper for FP32/FP16/BF16 dense GEMM
        kernels/cuda/gemm/CUDAQuantisedGemmKernel_CUTLASS.cu  # CUTLASS INT8 GEMM + TC weight repacking
        kernels/cuda/gemm/CUDANativeQuantisedIQTables.cu    # shared IQ lookup table symbol definitions for native-quantised decode
        # NativeQuantised decode/grouped GEMV is physically sharded by codebook pair.
        # Eight independent objects expose real Ninja parallelism; the dispatch
        # TU preserves the single public ABI and contains no device templates.
        kernels/cuda/gemm/CUDANativeQuantisedGemvDispatch.cu
        kernels/cuda/gemm/CUDALMHeadShadowScreen.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvDispatchHeuristic.cpp
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard0.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard1.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard2.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard3.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard4.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard5.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard6.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard7.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard8.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard9.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard10.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard11.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard12.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard13.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard14.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard15.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard16.cu
        kernels/cuda/gemm/CUDANativeQuantisedGemvShard17.cu
        kernels/cuda/gemm/CUDATinyFP32ProjectionKernels.cu  # deterministic tiny FP32 M<=4 verifier projections
        kernels/cuda/gemm/CUDAFixedKHalfProjection.cu  # fixed-K chunk-invariant half-RNE prefill projections
        kernels/cuda/gemm/CUDAFixedKScalarProjection.cu  # fixed-K chunk-invariant strict-FP32 prefill projections
        # NativeQuantised prefill is physically sharded by codebook pair, like
        # decode: eight complete, deterministic modules behind one host-only
        # dispatcher that owns the public ABI and the launch-policy state.
        kernels/cuda/gemm/CUDANativeQuantisedPrefillDispatch.cu
        kernels/cuda/gemm/CUDANativeQuantisedResidentBK64.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard0.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard1.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard2.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard3.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard4.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard5.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard6.cu
        kernels/cuda/gemm/CUDANativeQuantisedPrefillShard7.cu
        kernels/cuda/gemm/CUDAMoEGroupedPrefillKernels.cu   # device-planned byte-exact grouped MoE IMMA prefill
        kernels/cuda/gemm/CUDAResidentRoutedImma.cu         # live wide routed experts inside cooperative post
        kernels/cuda/moe/CUDAMoEGroupedIntermediateExchange.cu # lossless SwiGLU/scales exchange boundary
        # Ops kernels (split from monolithic CUDAOpsKernels.cu)
        kernels/cuda/ops/CUDARMSNormKernels.cu        # RMSNorm kernels (FP32, BF16, FP16)
        kernels/cuda/ops/CUDAResidualAddKernels.cu    # Residual Add kernels (FP32, BF16, FP16)
        kernels/cuda/ops/CUDASwiGLUKernels.cu         # SwiGLU kernels (FP32, BF16, FP16)
        kernels/cuda/ops/CUDAFusedOpsKernels.cu       # Fused ops: SwiGLU+Quant, ResidualAdd+RMSNorm
        kernels/cuda/ops/CUDARoPEKernels.cu           # RoPE kernels (FP32, BF16, FP16)
        kernels/cuda/ops/CUDAEmbeddingKernels.cu      # Embedding lookup kernel
        kernels/cuda/ops/CUDARowSelectKernels.cu      # Graph-capturable one-row hidden-state selection
        kernels/cuda/ops/CUDAVectorAddKernels.cu      # Vector add kernels (for collective reductions)
        kernels/cuda/ops/CUDATPRankOrderedReductionKernels.cu # Batch-invariant rank-ordered TP sums
        kernels/cuda/ops/CUDAPeerPushReductionKernels.cu # Register-resident CUDA direct P2P reductions & streaming broadcasts
        kernels/cuda/ops/CUDAPeerPushRowShardedKernels.cu # Row-sharded CUDA PeerPush RS/AG/LastRow for Sequence-Parallel HC
        kernels/cuda/ops/CUDAVocabDirectAllGatherKernels.cu # Track 25B direct row-major PeerPush vocabulary AllGather
        kernels/cuda/ops/CUDADistributedStochasticSamplerKernels.cu # Track 14A+11/14B Zero-AllGather distributed stochastic sampler & MTP reject
        kernels/cuda/ops/CUDAFullVocabularySampler.cu # One draw from a complete vocabulary row, for requests without top-k
        kernels/cuda/ops/CUDASamplingKernels.cu        # Argmax + Top-K + Logit penalty kernels for GPU-side sampling
        kernels/cuda/ops/CUDASamplingSpeculativeKernels.cu # Speculative verify + processed-logit sampling kernels
        kernels/cuda/ops/CUDASamplingGenerationControlKernels.cu # Device generation control, commit boundary, MTP penalties
        kernels/cuda/ops/CUDAPromptSuffixKernels.cu    # Device-resident H-14 prompt-suffix automaton & profitability gate
        kernels/cuda/ops/CUDACastKernels.cu            # FP32↔FP16 cast kernels for mixed-precision allreduce
        kernels/cuda/ops/CUDATPKVStateKernels.cu       # TP-local K/V state deinterleave for phase-split decode caches
        kernels/cuda/paged/CUDAPagedAttention.cu       # Append and attention over the serving page pool, every KV codec
        kernels/cuda/paged/CUDAPagedQwenSparseAttention.cu # Paged Qwen4Exp sparse attention (index pool, top-512, selected attention)
        kernels/cuda/serving/CUDAServingWindow.cu      # Control kernels of a captured serving window
        kernels/cuda/serving/CUDAServingSampler.cu     # Sampler with the settings of each request
        kernels/cuda/serving/CUDAServingDrafts.cu      # Hidden rows for the predictor, and the state behind the drafts that count
        kernels/cuda/serving/CUDAServingPLE.cu         # Qwen4Exp PLE n-gram hash, conv, and seat history commit/trace
        # Flash Attention 2 and Flash Decoding are physically sharded by family
        # and native KV type: seven complete, deterministic modules.
        kernels/cuda/attention/CUDAFlashAttentionShard0.cu
        kernels/cuda/attention/CUDAFlashAttentionShard0_HighPVW.cu
        kernels/cuda/attention/CUDAFlashAttentionShard1.cu
        kernels/cuda/attention/CUDAFlashAttentionShard1_HighPVW.cu
        kernels/cuda/attention/CUDAFlashAttentionShard2.cu
        kernels/cuda/attention/CUDAFlashAttentionShard2_HighPVW.cu
        kernels/cuda/attention/CUDAFlashAttentionShard3.cu
        kernels/cuda/attention/CUDAFlashAttentionShard3_PVW1.cu
        kernels/cuda/attention/CUDAFlashAttentionShard3_PVW2.cu
        kernels/cuda/attention/CUDAFlashAttentionShard3_PVW4.cu
        kernels/cuda/attention/CUDAFlashAttentionShard4.cu
        kernels/cuda/attention/CUDAFlashAttentionShard4_PVW1.cu
        kernels/cuda/attention/CUDAFlashAttentionShard4_PVW2.cu
        kernels/cuda/attention/CUDAFlashAttentionShard4_PVW4.cu
        kernels/cuda/attention/CUDAFlashAttentionShard5.cu
        kernels/cuda/attention/CUDAFlashAttentionShard5_PVW1.cu
        kernels/cuda/attention/CUDAFlashAttentionShard5_PVW2.cu
        kernels/cuda/attention/CUDAFlashAttentionShard5_PVW4.cu
        kernels/cuda/attention/CUDAFlashAttentionShard6.cu
        kernels/cuda/attention/CUDAQwenSparseAttention.cu # Flash Next selected-index attention
        kernels/cuda/kvcache/CUDARingKVCache.cu       # Ring buffer KV cache with O(1) eviction
        kernels/cuda/kvcache/CUDAAttentionKeyQ8Kernels.cu # Quadratic-companded attention-key cache codec
        kernels/cuda/kvcache/CUDATurboQuantKernels.cu  # TurboQuant quantize/dequant/RoPE GPU kernels
        kernels/cuda/kvcache/CUDARingKVCacheTQ.cu     # TurboQuant KV cache (TQ8-K/TQ4-V split)
        # GDN (Gated Delta Net) kernels for Qwen 3.5
        kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu  # GDN recurrence, conv1d, GatedRMSNorm, OutputGate
        kernels/cuda/gemm/CUDAQ8ResidualCorrection.cu # Explicit two-term native Q8 activation projection
        kernels/cuda/qwen4exp/CUDAQwen4ExpKernels.cu # Flash Next residual and PLE primitives
        kernels/cuda/deepseek4/CUDADeepSeekV4Kernels.cu # DeepSeek-V4 primitives, HC, DecodeOutput, DSpark suffix, NextN context
        kernels/cuda/deepseek4/CUDADeepSeekV4PreAttentionRowsFlow.cu # SM90 multi-row pre-attention dataflow
        kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.cu # Counted/decode attention, pre-sum, 1-row pre-attention flow
        kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.cu # Dense TP prefill grid-control selectors
        kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.cu # Fixed-row cooperative decode ingress
        kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.cu # Counted/draft/verifier prefill ingress
        kernels/cuda/deepseek4/CUDADeepSeekV4VerifierPreSum.cu # Verifier first-half persistent pre-sum
        kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttentionProgram.cu # Prefill post-attention & partial projection programs
        kernels/cuda/deepseek4/CUDADeepSeekV4ServingPostAttention.cu # Slim-SMEM multi-row serving exact post-attention
        kernels/cuda/deepseek4/CUDADeepSeekV4DraftPostAttention.cu # Static DSpark draft post-attention
        kernels/cuda/deepseek4/CUDADeepSeekV4DSparkMegakernel.cu # Single-launch persistent cooperative DSpark drafter (Track 113)
        kernels/cuda/deepseek4/CUDADeepSeekV4PackedDecodePostAttention.cu # Decode post-attention & multi-row post host binder
        kernels/cuda/deepseek4/CUDADeepSeekV4HeadIngress.cu # Last TP FFN publication through normalized head input
        kernels/cuda/deepseek4/CUDADSparkGreedyMarkov.cu # retained original W1/W2 proposal and confidence
        kernels/cuda/deepseek4/CUDADeepSeekV4CountedLaunches.cu # One control launch for a chain of counted kernels
        kernels/cuda/deepseek4/CUDADeepSeekV4DraftExit.cu # Streams, head mix and head norm of a split drafter in one launch
        kernels/cuda/deepseek4/CUDADeepSeekV4DraftHead.cu # Eight-bit copy of the vocabulary head for drafts
        kernels/cuda/deepseek4/CUDANextNStepEntry.cu # Token, normalized rows and joint projection of a NextN step in one launch
        kernels/cuda/deepseek4/CUDANextNSplitProposal.cu # NextN vocabulary head shared by the cards of a split drafter
        kernels/cuda/deepseek4/CUDADeepSeekV4DSparkCompactVerifier.cu # exact retained DSpark p/q comparison leaf
        kernels/cuda/deepseek4/CUDADeepSeekV4DSparkFullVerifier.cu # Proposals under a target law without top-k
        kernels/cuda/deepseek4/CUDADeepSeekV4VerifierUndo.cu # restore of what rejected verifier rows replaced
        kernels/cuda/deepseek4/CUDADeepSeekV4SpeculativeBankPublish.cu # tentative raw pack and accepted native bank publication
        kernels/cuda/deepseek4/CUDADeepSeekV4VisionTower.cu # DeepSeek-V4 device vision tower (BF16 tensor-core ViT + aligner)
        kernels/cuda/qwen4exp/CUDARetainedGDN.cu     # Cooperative CUDA Full GDN Attention megakernel
        # NemoChonk (Mistral 5 Nano/Flash) persistent cooperative megakernels
        kernels/cuda/nemochonk/CUDANemoChonkGDP.cu
        kernels/cuda/nemochonk/CUDANemoChonkMQADSA.cu
        kernels/cuda/nemochonk/CUDANemoChonkFFNMoE.cu
        kernels/cuda/nemochonk/CUDANemoChonkHeadMTP.cu
        kernels/cuda/qwen4exp/CUDARetainedQSA.cu     # Cooperative CUDA QSA Pre/Post Attention megakernels
        kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillGDNShard1.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillGDNShard2.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillGDNShard3.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillGDNShardFloat.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillGDNShardCompat.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillQSAShard1.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillQSAShard2.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillQSAShardFloat.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillQSAShardCompat.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShard1.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShard2.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShard3.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShard4.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShard5.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShardFloat.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFNShardCompat.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillSPHC.cu
        kernels/cuda/qwen4exp/CUDARetainedPrefillSPHCShardCompat.cu
        kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierGDNShard1.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierGDNShard2.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierGDNM1.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierGDNShardFloat.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierGDNShardCompat.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierQSAShard1.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierQSAShard2.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierQSAShardFloat.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierQSAShardCompat.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCHead.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierMTPInputMix.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShard1.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShard2.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShard3.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShard4.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShard5.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShardFloat.cu
        kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNShardCompat.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShard1.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShard2.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShard3.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShard4.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShard5.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShard6.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShardFloat.cu
        kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNShardCompat.cu
        kernels/cuda/qwen4exp/CUDADiagnosticSnapshotCopy.cu
        kernels/cuda/qwen4exp/CUDAImmutableLookupKernels.cu
        kernels/cuda/qwen4exp/CUDAImmutableFixedHeadLookupKernels.cu
        kernels/cuda/attention/CUDAQwenSparseReplay.cu
        kernels/cuda/attention/CUDAQwen4ExpStateIO.cu
        kernels/cuda/attention/CUDAQwen4ExpPLERetained.cu
        kernels/cuda/attention/CUDAQwen4ExpBranchConcat.cu
        # MoE (Mixture of Experts) kernels
        kernels/cuda/moe/CUDAMoEKernels.cu            # MoE grouped decode, floating MoE, rank bank, retained HC/FFN
        kernels/cuda/moe/CUDAMappedFollowerMoEShard0.cu      # Resident CUDA mapped follower megakernel (K-quants/legacy/Q8_0/bridge)
        kernels/cuda/moe/CUDAMappedFollowerMoEShard1.cu      # Resident CUDA mapped follower megakernel (IQ1/IQ2/IQ3/IQ4/mixed)
        kernels/cuda/moe/CUDAMappedFollowerMoEShardCompat.cu # Resident CUDA mapped follower megakernel (19-codebook compat)
        kernels/cuda/moe/CUDARetainedHCFFNSuffixShard0.cu # Sharded CUDA retained FFN suffix (K/legacy/ExpandedInt8Min)
        kernels/cuda/moe/CUDARetainedHCFFNSuffixShard1.cu # Sharded CUDA retained FFN suffix (IQ codebooks)
        kernels/cuda/moe/CUDAMoEGroupedPrefillLaunchKernels.cu # MoE grouped prefill launch kernels
        kernels/cuda/moe/CUDAMoERouterAndGatherKernels.cu # MoE router logits, softmax/top-k, gather/scatter, shared gate, swiglu
        kernels/cuda/moe/CUDAMoEGroupingKernels.cu    # MoE token grouping, compaction, prefill LLEP assignment
        kernels/cuda/moe/CUDAMoERebalancePlannerKernels.cu # MoE overlay rebalance planner & dynamic ownership controller
        kernels/cuda/moe/CUDAMoERebalanceProjectionKernels.cu # MoE overlay rebalance command projection & LLEP materialization
        kernels/cuda/moe/CUDAMoERebalanceApplyKernels.cu # MoE overlay rebalance payload pack/unpack & wave apply
        kernels/cuda/moe/CUDARouterQ8Prefill.cu       # Exact block32 INT8 tensor-core router prefill
        kernels/cuda/moe/CUDAMoEOverlayActivationPacketKernels.cu # Device-owned node-local sparse activation packets
        kernels/cuda/moe/CUDAMoEOverlayDeviceControllerKernels.cu # Node-local sole-controller lifecycle
        backends/cuda/PlanningGPUClockMarker.cu # Bounded startup fixed-clock timing
        kernels/cuda/moe/CUDAMoEOverlayEpochKernels.cu # Captured ExpertOverlay placement-epoch RCU
        # GPU repack kernels (GGUF → VNNI layout on device)
        kernels/cuda/repack/CUDAVnniRepackKernels.cu   # VNNI repack for all 18 quantization formats
        kernels/cuda/repack/CUDAVnniUnpackKernels.cu   # VNNI reverse repack (GPU separated → raw GGUF)
        kernels/cuda/repack/CUDAExpertTierWeightKernels.cu # ExpertOverlay GPU/CPU stream conversion
        # Profiling utilities
        utils/CUDAKernelProfiler.cu                   # CUDA event-based kernel profiling
    )

    
    # NOTE: CUDA kernel ITensorGemm adapters (CUDAFloatingPointGemmKernel.cpp, CUDAQuantisedGemmKernel.cpp)
    # are added to llaminar2_core with target_sources() below, compiled with regular C++ compiler (NOT nvcc)
    # because they include MPI headers which nvcc cannot process
    
    # CUDA backend library includes backend + kernels + enumeration + NCCLBackend
    # 
    # CRITICAL: NCCLBackend MUST be in cuda_backend (not llaminar2_core) to isolate
    # NCCL symbols from RCCL. Both NCCL and RCCL export identical symbols (ncclCommInitRank,
    # ncclAllReduce, etc.). If both are linked to llaminar2_core, whichever loads first
    # will shadow the other's symbols, causing AMD code to call NVIDIA's NCCL or vice versa.
    #
    # Note: NCCLBackendCUDA.cu isolates CUDA runtime calls from NCCLBackend.cpp
    # Note: HostBackendCUDA.cu isolates CUDA runtime calls from HostBackend.cpp
    # Note: CUDARingKVCacheTensorAdapter.cpp provides ITensor interface implementations for
    # CUDARingKVCache and must be in cuda_backend to satisfy template instantiation dependencies
    # Note: NvidiaContextFactory.cu registers the CUDA factory with GPUDeviceContextPool
    # Note: CUDAWorkerImpl.cu provides cuda_worker::initializeContext/cleanupContext for GPUDeviceWorker
    add_library(cuda_backend STATIC 
        backends/cuda/CUDADriverApi.cpp
        backends/cuda/CUDADiscoveryAdmission.cpp
        backends/cuda/CUDABackend.cu
        backends/cuda/CUDABackendSampling.cu
        backends/cuda/CUDAHardwareMetadata.cu
        backends/cuda/CUDATensorValidation.cu
        backends/cuda/NvidiaDeviceContext.cu
        backends/cuda/NvidiaContextFactory.cu
        backends/cuda/CUDAWorkerImpl.cu
        backends/cuda/CUDAGraphObjectGeometry.cpp
        backends/cuda/CUDAGraphCapture.cu
        backends/CUDAEnumeration.cu
        collective/backends/NCCLBackendCUDA.cu
        collective/backends/HostBackendCUDA.cu
        collective/coordinators/NCCLCoordinator.cu
        kernels/cuda/kvcache/CUDARingKVCacheTensorAdapter.cpp
        kernels/cuda/kvcache/CUDARingKVCacheBase.cpp
        ${CUDA_KERNEL_SOURCES}
    )
    # Pure tensor prefill exports only host native-function handles. It has
    # no cross-TU device calls, so compile its complete numerical code object.
    # Graph/conditional controllers still use cuda_backend's device link. The
    # directory-wide fatal spill guard and shipped architecture set apply to
    # this target exactly as to every other project-owned CUDA kernel.
    add_library(cuda_tensor_prefill OBJECT
        kernels/cuda/attention/CUDATensorPrefillKernels.cu)
    set_target_properties(cuda_tensor_prefill PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(cuda_tensor_prefill PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(cuda_tensor_prefill PRIVATE CUDA::cudart)
    target_sources(cuda_backend PRIVATE $<TARGET_OBJECTS:cuda_tensor_prefill>)

    # The DeepSeek-V4.1 grids call no device function of another unit either.
    add_library(cuda_deepseek41_grids OBJECT
        kernels/cuda/deepseek41/CUDADeepSeekV41ChunkSizing.cu
        kernels/cuda/deepseek41/CUDADeepSeekV41EngramExchange.cu
        kernels/cuda/deepseek41/CUDADeepSeekV41PreGridRelease.cu
        kernels/cuda/deepseek41/CUDADeepSeekV41PreGridTiny.cu
        kernels/cuda/deepseek41/CUDADeepSeekV41PostGridRelease.cu
        kernels/cuda/deepseek41/CUDADeepSeekV41PostGridTiny.cu)
    set_target_properties(cuda_deepseek41_grids PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON
        LLAMINAR_GPU_FORBID_PRIVATE_MEMORY ON)
    target_include_directories(cuda_deepseek41_grids PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(cuda_deepseek41_grids PRIVATE CUDA::cudart)
    target_sources(cuda_backend PRIVATE
        kernels/cuda/deepseek41/CUDADeepSeekV41Grids.cpp
        $<TARGET_OBJECTS:cuda_deepseek41_grids>)

    # Resolve CUDA device symbols at library build time so downstream executables
    # (500+ test binaries) don't each need their own nvcc device-link step.
    set_target_properties(cuda_backend PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS ON
    )
    if(CMAKE_GENERATOR MATCHES "Ninja")
        set_property(TARGET cuda_backend PROPERTY JOB_POOL_LINK "${LLAMINAR_CUDA_DEVICE_LINK_POOL}")
    endif()
    target_include_directories(cuda_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    
    # NCCLBackend.cpp must be compiled with g++ (not nvcc) because it includes MPI headers.
    # NCCLDynamicLoader.cpp must also be compiled with g++ as it uses dlopen/dlsym.
    # Add NCCLBackend sources as separate with regular C++ compilation.
    target_sources(cuda_backend PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/collective/backends/NCCLBackend.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/collective/backends/NCCLDynamicLoader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/collective/backends/CUDAPeerPushResources.cpp
    )
    # Set NCCLBackend source files to be compiled with C++ compiler, not nvcc
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/collective/backends/NCCLBackend.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/collective/backends/NCCLDynamicLoader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/collective/backends/CUDAPeerPushResources.cpp
        PROPERTIES LANGUAGE CXX
    )
    
    # Link CUDA libraries:
    # - cudart: CUDA Runtime API (for memory management, streams, etc.)
    # Driver API symbols are deferred by CUDADriverApi; CPU-only cluster members
    # load this same full binary without an NVIDIA driver or toolkit stub.
    # - cublas: cuBLAS library for dense GEMM (FP32/FP16/BF16)
    # - cublasLt: cuBLAS Light for fused GEMM+bias operations
    target_link_libraries(cuda_backend PUBLIC 
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        ${CMAKE_DL_LIBS}
    )
    
    # Link MPI for NCCLBackend.cpp (which uses MPI_Comm_rank for distributed communication)
    target_link_libraries(cuda_backend PUBLIC MPI::MPI_CXX)
    
    # Link ONNX Runtime if enabled
    if(USE_ONNX_HEURISTIC AND ONNXRUNTIME_INCLUDE_DIR)
        target_include_directories(cuda_backend PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
        target_link_libraries(cuda_backend PRIVATE ${ONNXRUNTIME_LIB})
        message(STATUS "V2: CUDA backend linked with ONNX Runtime")
    endif()
    
    # Hash-based automatic ML heuristic retraining
    # Checks if CSV changed and retrains model before building CUDA backend
    # Only retrains if benchmark data actually changed (hash-based, <1 sec overhead)
    # Disable with: cmake -DAUTO_RETRAIN_ML_HEURISTIC=OFF
    if(AUTO_RETRAIN_ML_HEURISTIC)
        message(STATUS "V2: Auto-retrain ML heuristic enabled (hash-based check on every build)")
        # Script path: go up 2 levels from src/v2 to workspace root
        set(WORKSPACE_ROOT "${PROJECT_SOURCE_DIR}/../..")
        add_custom_command(
            TARGET cuda_backend PRE_BUILD
            COMMAND ${CMAKE_COMMAND} -E echo "[Auto-Retrain] Checking CUDA GEMM heuristic..."
            COMMAND bash ${WORKSPACE_ROOT}/scripts/check_cuda_heuristic_needs_retrain.sh && 
                    ${CMAKE_COMMAND} -E echo "[Auto-Retrain] CSV hash changed, retraining ML model..." &&
                    bash ${WORKSPACE_ROOT}/scripts/train_cuda_heuristic.sh || 
                    ${CMAKE_COMMAND} -E echo "[Auto-Retrain] Heuristic weights up-to-date (hash unchanged)"
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            COMMENT "Auto-checking CUDA GEMM heuristic (hash-based)"
            VERBATIM
        )
    else()
        message(STATUS "V2: Auto-retrain ML heuristic disabled (manual training only)")
    endif()
    
    # Add CUTLASS support for Tensor Cores (Phase 2)
    if(DEFINED ENV{CUTLASS_DIR})
        set(CUTLASS_DIR $ENV{CUTLASS_DIR})
    else()
        set(CUTLASS_DIR "/opt/cutlass")
    endif()
    
    # Host adapters use the project's C++23 dialect whether or not CUTLASS is
    # present. CUDA translation units use the explicit C++20 device dialect
    # above, the common fully-supported level across the pinned CUDA and ROCm
    # toolchains.
    target_compile_features(cuda_backend PUBLIC cxx_std_23)

    if(EXISTS "${CUTLASS_DIR}/include")
        message(STATUS "V2: Found CUTLASS at ${CUTLASS_DIR}")
        set(LLAMINAR_HAVE_CUTLASS ON)
        target_include_directories(cuda_backend PUBLIC "${CUTLASS_DIR}/include")
        target_compile_definitions(cuda_backend PUBLIC HAVE_CUTLASS)
        
        message(STATUS "V2: CUTLASS Tensor Core support enabled (Phase 2)")
    else()
        message(WARNING "V2: CUTLASS not found at ${CUTLASS_DIR} - Tensor Core kernels disabled")
    endif()
    
    # Define HAVE_CUDA for MPIStager and other consumers
    add_compile_definitions(HAVE_CUDA)
    
    message(STATUS "V2: CUDA backend library configured with ${CMAKE_CURRENT_LIST_LENGTH} kernel(s)")
    
    # =========================================================================
    # NCCL Detection (NVIDIA Collective Communications Library)
    # =========================================================================
    # NCCL provides optimized multi-GPU and multi-node collective operations.
    # Used by NCCLBackend for AllReduce, AllGather, etc. in tensor parallelism.
    # The canonical installer publishes a private SONAME. An explicitly
    # relocated installation must supply the same producer evidence.
    find_library(LLAMINAR_NCCL_LIBRARY llaminar_nccl PATHS /usr/local/lib NO_DEFAULT_PATH)

    if(LLAMINAR_NCCL_LIBRARY)
        set(NCCL_LIBRARY "${LLAMINAR_NCCL_LIBRARY}")
        set(HAVE_NCCL ON CACHE BOOL "NCCL library found")
        # Resolve the configured DSO before locating its own build/install header;
        # a relocated lib-only symlink must not select an unrelated system ABI.
        get_filename_component(_nccl_abi_dso "${NCCL_LIBRARY}" REALPATH)
        get_filename_component(_nccl_abi_libdir "${_nccl_abi_dso}" DIRECTORY)
        llaminar_verify_collective(nccl "${NCCL_LIBRARY}"
            "${_nccl_abi_libdir}/../share/llaminar-nccl/gin-selection.json"
            "${_nccl_abi_libdir}/llaminar-nccl-build.txt")
        find_file(_nccl_abi_header NAMES llaminar-nccl/nccl.h nccl.h
            HINTS "${_nccl_abi_libdir}/../include" "${_nccl_abi_libdir}/include"
            NO_DEFAULT_PATH NO_CACHE)
        if(NOT _nccl_abi_header)
            message(FATAL_ERROR "Configured NCCL dependency has no associated nccl.h: ${_nccl_abi_dso}")
        endif()
        target_sources(cuda_backend PRIVATE collective/backends/NCCLHeaderABIContract.cpp)
        set_property(SOURCE collective/backends/NCCLHeaderABIContract.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS "LLAMINAR_NCCL_ABI_HEADER=\"${_nccl_abi_header}\"")
        add_compile_definitions(HAVE_NCCL)
        message(STATUS "V2: NCCL found")
        message(STATUS "V2:   Library: ${NCCL_LIBRARY}")
        
        # CRITICAL: NCCL is now loaded dynamically via dlopen() in NCCLDynamicLoader.cpp
        # to avoid symbol conflicts with RCCL, which exports identical symbol names.
        # NCCLDynamicLoader owns the isolated ABI declarations and loads NCCL
        # with RTLD_LOCAL. Only the isolated ABI contract TU includes nccl.h;
        # exporting the vendor's
        # include directory would leak its conflicting global names to RCCL.
        target_compile_definitions(cuda_backend PUBLIC HAVE_NCCL)
        # The runtime must consume the exact library authenticated by dependency
        # admission; a second SONAME search could select an older installation.
        set_property(SOURCE collective/backends/NCCLDynamicLoader.cpp APPEND
            PROPERTY COMPILE_DEFINITIONS "LLAMINAR_NCCL_LIBRARY_PATH=\"${NCCL_LIBRARY}\"")
        # Link dl for dlopen/dlsym
        target_link_libraries(cuda_backend PUBLIC ${CMAKE_DL_LIBS})
        message(STATUS "V2: NCCL will be loaded dynamically (dlopen) from cuda_backend for symbol isolation")
    else()
        message(FATAL_ERROR
            "V2: CUDA requires the capture-reentry NCCL dependency. "
            "Run sudo bash scripts/docker/install-nccl.sh, or rebuild the devcontainer. "
            "System libnccl is not an equivalent capture implementation.")
    endif()
endif()

# amdgpu DKMS Auto-Clone for P2P Fix — REMOVED
# =============================================================================
# Previously cloned dbsanfte/amdgpu@fix/pex-pcie-switch-p2p-enable into
# external/amdgpu so the host driver could be rebuilt with a P2P-through-
# PCIe-switch patch. The build never compiled or linked anything from that
# tree — kernel-driver rebuild is a host-side concern. The clone added
# ~1 minute and ~80 MB to every fresh build for no in-tree benefit.

# ROCm backend (separate .cpp compilation unit with HIP)
if(HAVE_ROCM)
    # ROCm kernels compiled with hipcc
    set(ROCM_KERNEL_SOURCES
        backends/rocm/HIPGraphTimelineKernels.hip            # Retained mapped-timeline system-release nodes
        kernels/rocm/gemm/ROCmQuantisedGemmKernel.hip           # Common INT8 GEMM utilities (quantization, scaling, memory)
        kernels/rocm/gemm/ROCmQuantisedGemmKernel_INT8_VNNI.hip # INT8 VNNI wide-tile V3+V7 kernels (gfx906)
        kernels/rocm/gemm/ROCmGemvKernel.hip               # GEMV kernel suite documentation index (split into files below)
        kernels/rocm/gemm/ROCmGemvKernel_INT8_VNNI.hip    # INT8 VNNI direct/blockwise/LDS/prefill GEMV/GEMM kernels (gfx906)
        kernels/rocm/gemm/ROCmGemvKernel_INT8_VNNI_fused.hip # INT8 VNNI fused/scatter/self-reduce/batched GEMV kernels (gfx906)
        kernels/rocm/gemm/ROCmGemvKernel_native_quantised.hip         # NativeQuantised M=1 GEMV + policy/IQ fanout
        kernels/rocm/gemm/ROCmLMHeadShadowScreen.hip                  # Track 70 Certified Q4_0_L2opt M=1 LMHead shadow screen (0-ULP)
        kernels/rocm/gemm/ROCmGemvKernel_native_quantised_small_m.hip # NativeQuantised small-M & batched verifier GEMV
        kernels/rocm/gemm/ROCmMoEGroupedDecodeKernels.hip             # NativeQuantised grouped MoE decode kernels
        kernels/rocm/gemm/ROCmResidentMoEFFNShard0.hip                # Resident MoE FFN shard 0 (groups 1..8)
        kernels/rocm/gemm/ROCmResidentMoEFFNShard1.hip                # Resident MoE FFN shard 1 (groups 9..15)
        kernels/rocm/gemm/ROCmPersistentHCRead.hip                    # PersistentHCRead & CTA-owned HC read
        kernels/rocm/gemm/ROCmNativeLayoutRouterFFNShard0.hip         # Native-layout router FFN shard 0 (groups 1..5)
        kernels/rocm/gemm/ROCmNativeLayoutRouterFFNShard1.hip         # Native-layout router FFN shard 1 (groups 6..10)
        kernels/rocm/gemm/ROCmNativeLayoutRouterFFNShard2.hip         # Native-layout router FFN shard 2 (groups 11..15)
        kernels/rocm/gemm/ROCmFullNativeHCFFNShard0.hip               # Full native HC/FFN shard 0 (groups 1..5)
        kernels/rocm/gemm/ROCmFullNativeHCFFNShard1.hip               # Full native HC/FFN shard 1 (groups 6..10)
        kernels/rocm/gemm/ROCmFullNativeHCFFNShard2.hip               # Full native HC/FFN shard 2 (groups 11..15)
        # NativeQuantised prefill is physically sharded by codebook pair so LLVM can
        # optimize all format families concurrently instead of serializing one
        # multi-minute translation unit.
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard0.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard1.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard2.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard3.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard4.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard5.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard6.hip
        kernels/rocm/gemm/ROCmNativeQuantisedGemmShard7.hip
        kernels/rocm/gemm/ROCmMoEGroupedPopulationProjection.hip
        kernels/rocm/gemm/ROCmMoEGroupedWmma.hip # Source-exact grouped gfx1100 matrix leaves
        kernels/rocm/gemm/ROCmNativeQuantisedVerifierWmma.hip # Native grouped verifier
        kernels/rocm/gemm/ROCmNativeQuantisedWmma.hip # Independent native gfx1100 WMMA compilation
        kernels/rocm/gemm/ROCmSmallNFP32ProjectionKernels.hip # Graph-capturable FP32 small-output projection kernels
        kernels/rocm/gemm/ROCmFixedKProjection.hip # fixed-K chunk-invariant explicit-operand prefill (gfx1100 WMMA, scalar FMA)
        kernels/rocm/gemm/ROCmMoEGroupedPrefillKernels.hip    # Grouped MoE prefill pipeline coordinator
        kernels/rocm/gemm/ROCmMoEGroupedPrefillShard0.hip     # Grouped MoE prefill shard 0 (Q4_0, IQ4_NL, IQ4_XS)
        kernels/rocm/gemm/ROCmMoEGroupedPrefillShard1.hip     # Grouped MoE prefill shard 1 (Q4_1, Q5_0, Q5_1)
        kernels/rocm/gemm/ROCmMoEGroupedPrefillShard2.hip     # Grouped MoE prefill shard 2 (Q6_K, Q3_K, Q2_K)
        kernels/rocm/gemm/ROCmMoEGroupedPrefillShard3.hip     # Grouped MoE prefill shard 3 (IQ3_S, IQ3_XXS, IQ2_S)
        kernels/rocm/gemm/ROCmMoEGroupedPrefillShard4.hip     # Grouped MoE prefill shard 4 (IQ2_XS, IQ2_XXS, IQ1_S)
        kernels/rocm/gemm/ROCmMoEGroupedPrefillShard5.hip     # Grouped MoE prefill shard 5 (IQ1_M, Q8_0, MXFP4, Q2_0)
        kernels/rocm/moe/ROCmMoEGroupedIntermediateExchange.hip # lossless SwiGLU/scales exchange boundary
        kernels/rocm/attention/ROCmFlashAttentionKernels.hip  # Flash Attention 2 + Flash Decoding for MI50
        kernels/rocm/attention/ROCmQwenSparseAttention.hip # Flash Next selected-index attention
        kernels/rocm/kvcache/ROCmRingKVCacheKernels.hip       # Ring buffer KV cache kernels
        kernels/rocm/kvcache/ROCmAttentionKeyQ8Kernels.hip    # Quadratic-companded attention-key cache codec
        kernels/rocm/kvcache/ROCmTurboQuantKernels.hip        # TurboQuant quantize/dequant/RoPE GPU kernels
        kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip            # TurboQuant KV cache (TQ8-K/TQ4-V split)
        kernels/rocm/ops/ROCmSwiGLUKernels.hip               # SwiGLU kernels (FP32, BF16, FP16)
        kernels/rocm/ops/ROCmRoPEKernels.hip                 # RoPE kernels (FP32, BF16, FP16)
        kernels/rocm/ops/ROCmRMSNormKernels.hip              # RMSNorm kernels (FP32, BF16, FP16)
        kernels/rocm/ops/ROCmEmbeddingKernels.hip            # Embedding kernels (FP32, BF16, FP16, Q8_1)
        kernels/rocm/ops/ROCmRowSelectKernels.hip            # Graph-capturable one-row hidden-state selection
        kernels/rocm/ops/ROCmResidualAddKernels.hip          # Residual Add kernels (FP32, BF16, FP16)
        kernels/rocm/ops/ROCmArgmaxKernels.hip               # Argmax kernel for GPU-side greedy sampling
        kernels/rocm/ops/ROCmSamplingKernels.hip              # Top-K + Logit penalty kernels for GPU-side sampling
        kernels/rocm/ops/ROCmSamplingSpeculativeKernels.hip   # Speculative verify + processed-logit sampling kernels
        kernels/rocm/ops/ROCmSamplingGenerationControlKernels.hip # Device generation control, commit boundary, rebalance tickets
        kernels/rocm/ops/ROCmPromptSuffixKernels.hip          # Device-resident H-14 prompt-suffix automaton & profitability gate
        kernels/rocm/ops/ROCmFusedOpsKernels.hip              # Fused Residual+RMSNorm, Fused SwiGLU+Quant kernels
        kernels/rocm/ops/ROCmCastKernels.hip                  # FP32↔FP16 cast kernels for mixed-precision allreduce
        kernels/rocm/ops/ROCmTPKVStateKernels.hip             # TP-local K/V state deinterleave for phase-split decode caches
        # GDN (Gated Delta Net) kernels for Qwen 3.5
        kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip        # GDN recurrence, conv1d, GatedRMSNorm, OutputGate
        kernels/rocm/gemm/ROCmQ8ResidualCorrection.hip # Explicit two-term native Q8 activation projection
        kernels/rocm/qwen4exp/ROCmQwen4ExpKernels.hip # Flash Next residual and PLE primitives
        kernels/rocm/qwen4exp/ROCmDiagnosticSnapshotCopy.hip
        kernels/rocm/qwen4exp/ROCmImmutableLookupKernels.hip
        kernels/rocm/qwen4exp/ROCmImmutableFixedHeadLookupKernels.hip
        kernels/rocm/attention/ROCmQwenSparseReplay.hip
        kernels/rocm/attention/ROCmQwen4ExpStateIO.hip
        kernels/rocm/attention/ROCmQwen4ExpPLERetained.hip
        kernels/rocm/attention/ROCmQwen4ExpBranchConcat.hip
        kernels/rocm/ops/ROCmPeerPushReductionKernels.hip # Lossless small-payload direct peer reduction
        kernels/rocm/ops/ROCmPeerPushRowShardedKernels.hip # Row-sharded ROCm PeerPush RS/AG/LastRow for Sequence-Parallel HC
        kernels/rocm/ops/ROCmVocabDirectAllGatherKernels.hip # Track 25B direct row-major PeerPush vocabulary AllGather
        kernels/rocm/ops/ROCmDistributedStochasticSamplerKernels.hip # Track 14A+11/14B Zero-AllGather distributed stochastic sampler & MTP reject
        kernels/rocm/ops/ROCmTPRankOrderedReductionKernels.hip # Batch-invariant rank-ordered TP sums
        # MoE (Mixture of Experts) kernels
        kernels/rocm/moe/ROCmRouterQ8Prefill.hip             # Native gfx1100 exact router tiles
        kernels/rocm/moe/ROCmMoEKernels.hip                  # MoE token grouping, prefill LLEP, floating MoE, pointer staging
        kernels/rocm/moe/ROCmMoEScoredRouter.hip             # sqrt(softplus) score/hash router transform and route scale
        kernels/rocm/ROCmResidentTeam.hip                    # Resident work-group team state reset
        kernels/rocm/moe/ROCmMoERouterAndGatherKernels.hip   # MoE router logits, softmax/top-k, gather/scatter, shared gate, swiglu
        kernels/rocm/moe/ROCmMoERebalancePlannerKernels.hip  # MoE overlay rebalance planner & dynamic ownership controller
        kernels/rocm/moe/ROCmMoERebalanceProjectionKernels.hip # MoE overlay rebalance command projection & LLEP materialization
        kernels/rocm/moe/ROCmMoERebalanceApplyKernels.hip    # MoE overlay rebalance payload pack/unpack & wave apply
        kernels/rocm/gemm/retained_hc_ffn/RetainedPreAttentionDevice.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.hip
        # NemoChonk (Mistral 5 Nano/Flash) persistent cooperative megakernels
        kernels/rocm/nemochonk/ROCmNemoChonkGDP.hip
        kernels/rocm/nemochonk/ROCmNemoChonkMQADSA.hip
        kernels/rocm/nemochonk/ROCmNemoChonkFFNMoE.hip
        kernels/rocm/nemochonk/ROCmNemoChonkHeadMTP.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardQ8.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardQ6.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardQ6Out.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardQ5.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardQ65.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardQ4.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardMix.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardFloat.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNShardGen.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNShardQ8.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNShardQ5.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNShardQ4.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNShardMix.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNShardFloat.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNShardGen.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierQSAShardFast.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierQSAShardMix.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierQSAShardFloat.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierQSAShardGen.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1SingleQwen4.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4FlexLow.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4FlexMidA.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4FlexMidB.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardQ40.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardQ45a.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardQ45b.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardQ6.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardIQa.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardIQb.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardIQc.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardFlexIQ12.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardFlexIQ23.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardFlexQ48.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardFloat.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNShardGen.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHeadShardFloat.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMix.hip
        kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMixShardFloat.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardQ8.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardQ6.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardQ5.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardQ4.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardMix.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardFloat.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardGen.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardQ45a.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardQ45b.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardIQa.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardIQb.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardIQc.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardQ6.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardIQd.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardIQ2.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardHomA1.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardHomA2.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardHomB1.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardHomB2.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardIQ1.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardFlexIQ12.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardFlexIQ23.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardFlexQ4.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardFlexQ58.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardFloat.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNShardGen.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHC.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCShardMix.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCShardFloat.hip
        kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCShardGen.hip
        kernels/rocm/qwen4exp/ROCmRetainedQSA.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShard0.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShard1a.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShard1b.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShardIQa.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShardIQb.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShardIQc.hip
        kernels/rocm/gemm/ROCmFastFullNativeHCFFNShard2.hip
        kernels/rocm/gemm/ROCmFastMappedHCFFNPrefix.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNShard0.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN1024.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN1024Qwen4.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNCompact8.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNCompact8Qwen4.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNShard1.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNShard2a.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNShard2b.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNShard3.hip
        kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFNShardFloat.hip
        kernels/rocm/moe/ROCmMappedFollowerMoEShard0.hip
        kernels/rocm/moe/ROCmMappedFollowerMoEShard1.hip
        kernels/rocm/moe/ROCmMappedFollowerMoEGroupedShard0.hip
        kernels/rocm/moe/ROCmMappedFollowerMoEGroupedShard1.hip
        kernels/rocm/moe/ROCmMappedOverlayReturnFoldGate.hip
        kernels/rocm/moe/ROCmMoEOverlayActivationPacketKernels.hip # Device-owned node-local sparse activation packets
        kernels/rocm/moe/ROCmMoEOverlayDeviceControllerKernels.hip # Node-local sole-controller lifecycle
        backends/rocm/PlanningGPUClockMarker.hip # Bounded startup fixed-clock timing
        kernels/rocm/moe/ROCmMoEOverlayEpochKernels.hip       # Captured ExpertOverlay placement-epoch RCU
        # GPU weight loading pipeline repack kernels
        kernels/rocm/repack/VnniRepackKernels.hip            # VNNI repack: Q4_0, IQ4_NL, Q4_K on-device
        kernels/rocm/repack/VnniUnpackKernels.hip            # VNNI reverse repack (GPU separated → raw GGUF)
        kernels/rocm/repack/ROCmExpertTierWeightKernels.hip  # ExpertOverlay GPU/CPU stream conversion
        # Profiling utilities
        utils/ROCmKernelProfiler.hip                         # ROCm/HIP event-based kernel profiling
        kernels/rocm/deepseek4/ROCmDeepSeekV4Kernels.hip     # DeepSeek-V4 native megakernel programs (HIP)
    )
    
    # ROCm enumeration and backend must be compiled with hipcc to use HIP runtime
    # CRITICAL: RCCLBackend MUST be in rocm_backend (not llaminar2_core) to isolate
    # RCCL symbols from NCCL. Both libraries export the same symbol names
    # (ncclCommInitRank, etc.). If both are linked to the same target, only one
    # set resolves, causing ROCm code to accidentally call NVIDIA NCCL.
    #
    # CRITICAL: RCCL is now loaded dynamically via dlopen() in RCCLDynamicLoader.cpp
    # to avoid symbol conflicts with NCCL, which exports identical symbol names.
    # RCCLBackendHIP.cpp isolates HIP runtime calls and uses the dynamic loader.
    # Note: AMDContextFactory.cpp registers the ROCm factory with GPUDeviceContextPool
    # Note: ROCmWorkerImpl.cpp provides rocm_worker::initializeContext/cleanupContext for GPUDeviceWorker
    add_library(rocm_backend STATIC 
        backends/rocm/ROCmRuntimeStartup.cpp
        backends/rocm/ROCmHardwareMetadata.cpp
        backends/rocm/ROCmBackend.cpp
        backends/rocm/ROCmBackendSampling.cpp
        backends/rocm/ROCmTensorValidation.cpp
        backends/rocm/AMDDeviceContext.cpp
        backends/rocm/AMDContextFactory.cpp
        backends/rocm/ROCmWorkerImpl.cpp
        backends/rocm/HipDeviceGuard.cpp
        backends/rocm/HIPGraphObjectGeometry.cpp
        backends/rocm/HIPGraphCapture.cpp
        backends/ROCmEnumeration.cpp
        collective/backends/HostBackendROCm.cpp              # HIP-specific host memory registration
        collective/backends/ROCmPeerPushResources.cpp        # PMA-owned small direct-peer collective storage
        collective/backends/RCCLBackend.cpp                  # RCCL backend (MUST be here, not in llaminar2_core)
        collective/backends/RCCLDynamicLoader.cpp            # Dynamic loader for RCCL (dlopen/dlsym)
        collective/backends/RCCLBackendHIP.cpp               # HIP runtime wrappers for RCCL backend
        collective/coordinators/RCCLCoordinator.cpp          # RCCL collective coordinator
        kernels/rocm/gemm/ROCmNativeQuantisedGemmDispatch.cpp     # Host-only public dispatcher for sharded NativeQuantised GEMM
        kernels/rocm/gemm/ROCmDenseProductionPrefillOverlay.cpp # Typed common-generated exact prefill policy
        ${ROCM_KERNEL_SOURCES}
    )
    # Resolve HIP device symbols at library build time (same rationale as cuda_backend).
    set_target_properties(rocm_backend PROPERTIES
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        HIP_STANDARD 20
        HIP_STANDARD_REQUIRED ON
        HIP_EXTENSIONS ON
    )
    target_compile_features(rocm_backend PUBLIC cxx_std_23)
    target_include_directories(rocm_backend PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ROCM_PATH}/include
        ${ROCM_PATH}/hip/include
        ${ROCM_PATH}/hipblas/include
        ${ROCM_PATH}/hipblaslt/include
    )
    target_link_libraries(rocm_backend PUBLIC
        hip::host                                # HIP runtime
        roc::hipblas                             # hipBLAS
        ${ROCM_PATH}/lib/libhipblaslt.so         # hipBLASLt for fused GEMM+bias
    )
    
    # HSA interop shares the selected HIP SDK's physical runtime. Resolve once
    # during configuration, not through ldconfig/LD_LIBRARY_PATH at execution.
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/ROCmHSARuntime.cmake")
    llaminar_find_rocm_hsa_runtime(ROCM_HSA_RUNTIME_LIBRARY)
    set_property(SOURCE backends/rocm/ROCmBackend.cpp APPEND
        PROPERTY COMPILE_DEFINITIONS "LLAMINAR_HSA_RUNTIME_LIBRARY_PATH=\"${ROCM_HSA_RUNTIME_LIBRARY}\"")

    # RCCLBackend.cpp needs MPI for MPIContext
    target_link_libraries(rocm_backend PUBLIC MPI::MPI_CXX)
    
    # Link dl for dlopen/dlsym (RCCLDynamicLoader uses dlopen to load RCCL dynamically)
    target_link_libraries(rocm_backend PUBLIC ${CMAKE_DL_LIBS})
    
    # CRITICAL: RCCL is now loaded dynamically via dlopen() instead of direct linking
    # This avoids symbol conflicts with NCCL - both libraries export identical symbol
    # names (ncclAllReduce, ncclCommInitRank, etc.). Dynamic loading with RTLD_LOCAL
    # keeps symbols in isolated namespaces.
    if(HAVE_RCCL)
        # Only need RCCL headers (if available) - library is loaded at runtime
        if(RCCL_INCLUDE_DIR)
            target_include_directories(rocm_backend PUBLIC ${RCCL_INCLUDE_DIR})
        endif()
        target_compile_definitions(rocm_backend PUBLIC HAVE_RCCL)
        message(STATUS "V2: RCCL will be loaded dynamically (dlopen) from rocm_backend for symbol isolation")
    endif()
    
    # Set HIP compiler for ROCm source files
    # NOTE: RCCLBackend.cpp, RCCLDynamicLoader.cpp, and RCCLBackendHIP.cpp are NOT
    # compiled with HIP because:
    # - RCCLBackend.cpp needs MPI headers which hipcc cannot process
    # - RCCLDynamicLoader.cpp uses dlopen/dlsym
    # - RCCLBackendHIP.cpp uses HIP runtime API via standard C++ includes, but
    #   is compiled with HIP to access hip/hip_runtime.h
    set_source_files_properties(
        backends/rocm/ROCmBackend.cpp
        backends/rocm/ROCmBackendSampling.cpp
        backends/rocm/ROCmTensorValidation.cpp
        backends/ROCmEnumeration.cpp
        collective/backends/HostBackendROCm.cpp
        collective/backends/RCCLBackendHIP.cpp
        ${ROCM_KERNEL_SOURCES}
        PROPERTIES LANGUAGE HIP
    )
    
    # RCCLBackend.cpp and RCCLDynamicLoader.cpp must be compiled with regular C++ compiler
    set_source_files_properties(
        collective/backends/RCCLBackend.cpp
        collective/backends/RCCLDynamicLoader.cpp
        PROPERTIES LANGUAGE CXX
    )
    
    # =============================================================================
    # CRITICAL: Force full optimization for ALL HIP GPU kernel code
    # =============================================================================
    # GPU kernels without -O3 are pathologically slow (100-30000× slower than optimized).
    # The optimizer is essential for:
    #   1. Inlining template call chains (especially CK's deep template metaprogramming)
    #   2. Eliminating dead code paths
    #   3. Constant folding tile sizes, loop bounds, and kernel parameters
    #   4. Register allocation and instruction scheduling for GPU wavefronts
    #
    # Debug builds: Host code remains debuggable, but GPU kernel code is optimized.
    # This is the standard pattern for CUDA/HIP - GPU code MUST be optimized to function.
    #
    # Measured impact (CK INT8 GEMM M=8, N=896, K=896):
    #   - Without -O3: ~1800-2600 ms  (unusable)
    #   - With -O3:    ~0.06 ms       (30,000× faster)
    set_source_files_properties(
        ${ROCM_KERNEL_SOURCES}
        PROPERTIES COMPILE_FLAGS "-O3 -DNDEBUG"
    )
    # WMMA owns an explicit wave64 fragment layout on gfx1100. Source options follow the
    # ordered backend's wave64 default; gfx906 retains its only native wave64
    # mode and emits no WMMA entry. Both targets retain the same spill guard.
    set_property(SOURCE kernels/rocm/gemm/ROCmNativeQuantisedWmma.hip
        kernels/rocm/gemm/ROCmNativeQuantisedVerifierWmma.hip
        kernels/rocm/moe/ROCmRouterQ8Prefill.hip
        kernels/rocm/gemm/ROCmMoEGroupedPopulationProjection.hip
        kernels/rocm/gemm/ROCmMoEGroupedWmma.hip
        kernels/rocm/attention/ROCmFlashAttentionKernels.hip
        APPEND PROPERTY COMPILE_OPTIONS "-mwavefrontsize64")
    
    # NOTE: ROCm kernel ITensorGemm adapters (ROCmFloatingPointGemmKernel.cpp)
    # are added to llaminar2_core with target_sources() below, compiled with regular C++ compiler (NOT hipcc)
    # because they include MPI headers which hipcc cannot process
    
    # Define HAVE_ROCM for MPIStager and other consumers
    add_compile_definitions(HAVE_ROCM)
    
    message(STATUS "V2: ROCm backend library configured with hipBLAS GEMM kernels")
    
    # =========================================================================
    # RCCL Auto-Clone and Build for ROCm Multi-GPU Support
    # =========================================================================
    # Developer builds may produce the same patched dependency as the shipping
    # image or consume its completed installation. ROCm always requires it.
    option(LLAMINAR_BUILD_RCCL_FROM_SOURCE "Build the canonical Llaminar RCCL dependency" OFF)

    # Discovery must know the local dependency location even when it is
    # already built and nested dependency compilation is disabled. Runtime
    # loading now honors this CMake selection exactly.
    set(RCCL_EXTERNAL_DIR "${REPO_ROOT}/external/rccl")
    set(RCCL_BUILD_DIR "${RCCL_EXTERNAL_DIR}/build")

    # Shared proof authority is published by the dependency owner, before any
    # test module/Release selection. Preserve explicit nonempty source builds.
    if(NOT DEFINED RCCL_PROTOCOL_BUILD_DIR OR RCCL_PROTOCOL_BUILD_DIR STREQUAL "")
        set(RCCL_PROTOCOL_BUILD_DIR "${RCCL_BUILD_DIR}" CACHE PATH
            "Completed canonical RCCL source build for source/DSO-bound proofs" FORCE)
    endif()
    # End shared RCCL proof authority.

    if(LLAMINAR_BUILD_RCCL_FROM_SOURCE)
        find_package(Git REQUIRED)
    
    set(RCCL_SOURCE_REF_FILE "${RCCL_EXTERNAL_DIR}/.llaminar-rccl-source-ref")
    set(RCCL_GIT_URL "https://github.com/ROCm/rccl.git")
    # Our collective source ABI includes live-row and host-storage extensions.
    # It is pinned independently, but always rebuilt against the active SDK.
    file(STRINGS "${REPO_ROOT}/scripts/docker/rocm-release.env" _rccl_pin_lines
        REGEX "^LLAMINAR_RCCL_GIT_(REF|COMMIT)=")
    foreach(_pin IN LISTS _rccl_pin_lines)
        if(_pin MATCHES "^LLAMINAR_RCCL_GIT_(REF|COMMIT)=([A-Za-z0-9.-]+)$")
            set(RCCL_GIT_${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
        endif()
    endforeach()
    if(NOT RCCL_GIT_REF OR NOT RCCL_GIT_COMMIT)
        message(FATAL_ERROR "The canonical RCCL upstream revision is missing")
    endif()
    set(RCCL_C_COMPILER "${ROCM_PATH}/bin/amdclang" CACHE FILEPATH
        "C compiler used for the nested RCCL source build")
    set(RCCL_CXX_COMPILER "${ROCM_PATH}/bin/hipcc" CACHE FILEPATH
        "C++ compiler used for the nested RCCL source build")
    file(READ "${REPO_ROOT}/scripts/docker/rccl-functions.txt" _rccl_shipping_functions)
    string(STRIP "${_rccl_shipping_functions}" _rccl_shipping_functions)
    
    if(NOT EXISTS "${REPO_ROOT}/external")
        file(MAKE_DIRECTORY "${REPO_ROOT}/external")
    endif()
    
    if(NOT EXISTS "${RCCL_EXTERNAL_DIR}")
        message(STATUS "V2: RCCL not found in external/, cloning ${RCCL_GIT_URL} (${RCCL_GIT_REF})...")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} clone --depth 1 --branch ${RCCL_GIT_REF}
                ${RCCL_GIT_URL}
                rccl
            WORKING_DIRECTORY "${REPO_ROOT}/external"
            RESULT_VARIABLE GIT_CLONE_RESULT
            OUTPUT_VARIABLE GIT_CLONE_OUTPUT
            ERROR_VARIABLE GIT_CLONE_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_STRIP_TRAILING_WHITESPACE
        )
        
        if(NOT GIT_CLONE_RESULT EQUAL 0)
            message(FATAL_ERROR "V2: Failed to clone RCCL: ${GIT_CLONE_ERROR}")
        endif()
        
        message(STATUS "V2: RCCL ${RCCL_GIT_REF} cloned successfully")
    else()
        message(STATUS "V2: RCCL already present at ${RCCL_EXTERNAL_DIR}; leaving existing checkout untouched")
    endif()
    
    # Get current source identity for cache validation. Docker release builds
    # unpack GitHub source archives instead of cloning, so they carry an
    # explicit ref marker rather than a .git directory.
    if(EXISTS "${RCCL_EXTERNAL_DIR}/.git")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
            WORKING_DIRECTORY "${RCCL_EXTERNAL_DIR}"
            RESULT_VARIABLE RCCL_REV_PARSE_RESULT
            OUTPUT_VARIABLE RCCL_COMMIT
            ERROR_VARIABLE RCCL_REV_PARSE_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_STRIP_TRAILING_WHITESPACE
        )
        if(NOT RCCL_REV_PARSE_RESULT EQUAL 0)
            message(FATAL_ERROR "V2: Failed to determine RCCL commit: ${RCCL_REV_PARSE_ERROR}")
        endif()
    elseif(EXISTS "${RCCL_SOURCE_REF_FILE}")
        file(READ "${RCCL_SOURCE_REF_FILE}" RCCL_COMMIT_RAW)
        string(STRIP "${RCCL_COMMIT_RAW}" RCCL_COMMIT)
    else()
        message(FATAL_ERROR "RCCL source has no pinned checkout or archive identity")
    endif()
    if(NOT RCCL_COMMIT STREQUAL RCCL_GIT_COMMIT)
        message(FATAL_ERROR "RCCL checkout ${RCCL_COMMIT} differs from the pinned ${RCCL_GIT_COMMIT}")
    endif()

    # A pinned upstream ref alone is not a complete runtime identity: the HIP
    # event-wait capture patch changes the source-built RCCL DSO. Apply it
    # idempotently and include its contents in the build cache key.
    set(RCCL_CAPTURE_PATCH_FILE
        "${REPO_ROOT}/scripts/docker/patches/rccl-hip-capture-event-wait.patch")
    execute_process(
        COMMAND bash "${REPO_ROOT}/scripts/docker/apply-rccl-capture-patch.sh"
            "${RCCL_EXTERNAL_DIR}"
        RESULT_VARIABLE RCCL_CAPTURE_PATCH_RESULT
        ERROR_VARIABLE RCCL_CAPTURE_PATCH_ERROR
    )
    if(NOT RCCL_CAPTURE_PATCH_RESULT EQUAL 0)
        message(FATAL_ERROR
            "V2: RCCL capture patch failed: ${RCCL_CAPTURE_PATCH_ERROR}")
    endif()
    file(SHA256 "${RCCL_CAPTURE_PATCH_FILE}" RCCL_CAPTURE_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-device-live-rows.patch" RCCL_ROWS_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-native-host-storage.patch" RCCL_HOST_STORAGE_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-partial-file-cleanup.patch" RCCL_SHM_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-created-thread-lifetime.patch" RCCL_THREAD_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-communicator-protocol-defaults.patch" RCCL_PROTOCOL_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-collective-selector-taxonomy.patch" RCCL_SELECTOR_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-small-allgather-ll-policy.patch" RCCL_SMALL_ALLGATHER_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-device-completed-broadcast.patch" RCCL_COMPLETED_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-sdk-legacy-smi.patch" RCCL_SMI_PATCH_HASH)
    file(SHA256 "${REPO_ROOT}/scripts/docker/patches/rccl-user-p2p-override.patch" RCCL_USER_P2P_PATCH_HASH)
    # This is a nested dependency/compiler contract, not an inference admission
    # policy. The fixed builder-owned linker preserves full parallel LTO and
    # emits final physical allocation records for every native partition.
    set(RCCL_LTO_ARTIFACT_SCRIPT "${REPO_ROOT}/scripts/docker/llvm-lto-linker/artifact.py")
    set(RCCL_LTO_CACHE "${RCCL_BUILD_DIR}/llaminar-final-link.cmake")
    set(RCCL_LTO_LINKER_PREFIX "" CACHE PATH
        "Explicit proved linker prefix; empty selects the canonical ROCm pin")
    set(RCCL_LTO_PREFIX_ARGS)
    if(RCCL_LTO_LINKER_PREFIX)
        list(APPEND RCCL_LTO_PREFIX_ARGS --linker-prefix "${RCCL_LTO_LINKER_PREFIX}")
    endif()
    execute_process(
        COMMAND ${Python3_EXECUTABLE} "${RCCL_LTO_ARTIFACT_SCRIPT}" configure
            --sdk "${ROCM_PATH}" --pins "${REPO_ROOT}/scripts/docker/rocm-release.env"
            --spill-guard "${REPO_ROOT}/scripts/build/gpu_spill_guard.py"
            --library "${RCCL_BUILD_DIR}/librccl.so.1.0"
            --architectures "${RCCL_GPU_TARGETS}" --write-cache "${RCCL_LTO_CACHE}"
            ${RCCL_LTO_PREFIX_ARGS}
        RESULT_VARIABLE RCCL_LTO_CONFIG_RESULT ERROR_VARIABLE RCCL_LTO_CONFIG_ERROR)
    if(NOT RCCL_LTO_CONFIG_RESULT EQUAL 0)
        message(FATAL_ERROR "RCCL final-link compiler contract failed: ${RCCL_LTO_CONFIG_ERROR}")
    endif()
    file(READ "${RCCL_BUILD_DIR}/llaminar-final-allocation/configuration.json" RCCL_LTO_CONFIGURATION)
    string(JSON RCCL_LTO_RECEIPT_HASH GET "${RCCL_LTO_CONFIGURATION}" linker_receipt_sha256)
    file(SHA256 "${RCCL_LTO_ARTIFACT_SCRIPT}" RCCL_LTO_PRODUCER_HASH)
    set(RCCL_BUILD_ID "${RCCL_COMMIT}-smi-${RCCL_SMI_PATCH_HASH}-completed-${RCCL_COMPLETED_PATCH_HASH}-capture-${RCCL_CAPTURE_PATCH_HASH}-rows-${RCCL_ROWS_PATCH_HASH}-storage-${RCCL_HOST_STORAGE_PATCH_HASH}-shm-${RCCL_SHM_PATCH_HASH}-selector-${RCCL_SELECTOR_PATCH_HASH}-thread-${RCCL_THREAD_PATCH_HASH}-protocol-${RCCL_PROTOCOL_PATCH_HASH}-smallag-${RCCL_SMALL_ALLGATHER_PATCH_HASH}")
    
    # The same patched source can generate different collective kernels. Bind
    # the effective generation inputs when the library leaves its build tree.
    string(SHA256 RCCL_TARGET_POLICY_HASH "${RCCL_GPU_TARGETS}\nOFF\n${_rccl_shipping_functions}")
    # Compiler metadata precedes the strict thread/protocol/smallAG repair suffix.
    string(PREPEND RCCL_BUILD_ID "targets-${RCCL_TARGET_POLICY_HASH}-llvm-lto-${RCCL_LTO_RECEIPT_HASH}-producer-${RCCL_LTO_PRODUCER_HASH}-")
    string(PREPEND RCCL_BUILD_ID "p2p-${RCCL_USER_P2P_PATCH_HASH}-")

    # Check if RCCL build is up-to-date
    set(RCCL_VERSION_FILE "${RCCL_BUILD_DIR}/.llaminar-rccl-commit")
    
    set(RCCL_BUILD_COMMIT "missing")
    if(EXISTS "${RCCL_VERSION_FILE}")
        file(READ "${RCCL_VERSION_FILE}" RCCL_BUILD_COMMIT_RAW)
        string(STRIP "${RCCL_BUILD_COMMIT_RAW}" RCCL_BUILD_COMMIT)
    endif()
    
    # A receipt mismatch requires a completed native build, not deletion of
    # every unchanged generated kernel object. Reconfigure the existing Ninja
    # graph; its source/header/command dependencies are the rebuild authority.
    set(RCCL_REBUILD_REQUIRED OFF)
    if(NOT RCCL_BUILD_COMMIT STREQUAL RCCL_BUILD_ID)
        message(STATUS "V2: RCCL receipt changed; reconfigure and rebuild incrementally")
        set(RCCL_REBUILD_REQUIRED ON)
    endif()
    
    if(EXISTS "${RCCL_BUILD_DIR}/CMakeCache.txt")
        load_cache("${RCCL_BUILD_DIR}" READ_WITH_PREFIX _built_rccl_ ONLY_FUNCS ENABLE_MSCCL_KERNEL)
        if(NOT _built_rccl_ONLY_FUNCS STREQUAL _rccl_shipping_functions OR
           NOT DEFINED _built_rccl_ENABLE_MSCCL_KERNEL OR _built_rccl_ENABLE_MSCCL_KERNEL)
            set(RCCL_REBUILD_REQUIRED ON)
        endif()
    endif()

    # Build RCCL if needed
    if(NOT EXISTS "${RCCL_BUILD_DIR}/librccl.so" OR RCCL_REBUILD_REQUIRED)
        message(STATUS "V2: Building RCCL (${RCCL_GIT_URL}@${RCCL_GIT_REF} @ ${RCCL_COMMIT}) from source...")
        message(STATUS "V2: RCCL GPU targets: ${RCCL_GPU_TARGETS}")
        message(STATUS "V2: NOTE: This may take 30-60+ minutes on first build")

        # Preserve the entire target list as one subprocess argument. HIP's
        # derived GPU_BUILD_TARGETS cache must change with GPU_TARGETS on reuse.
        string(REPLACE ";" "\\;" RCCL_GPU_TARGETS_ARGUMENT "${RCCL_GPU_TARGETS}")
        set(RCCL_CONFIG_ARGS
            -B "${RCCL_BUILD_DIR}"
            -S "${RCCL_EXTERNAL_DIR}"
            -G Ninja
            -C "${RCCL_LTO_CACHE}"
            -DCMAKE_MAKE_PROGRAM:FILEPATH=${CMAKE_MAKE_PROGRAM}
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
            -DCMAKE_C_COMPILER=${RCCL_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${RCCL_CXX_COMPILER}
            -DCMAKE_PREFIX_PATH=${ROCM_PATH}
            -DROCM_PATH=${ROCM_PATH}
            "-DGPU_TARGETS=${RCCL_GPU_TARGETS_ARGUMENT}"
            "-DGPU_BUILD_TARGETS=${RCCL_GPU_TARGETS_ARGUMENT}"
            -DBUILD_TESTS=OFF
            -DENABLE_MSCCL_KERNEL=OFF
            "-DONLY_FUNCS=${_rccl_shipping_functions}"
        )
        
        # Configure RCCL
        execute_process(
            COMMAND ${CMAKE_COMMAND} ${RCCL_CONFIG_ARGS}
            RESULT_VARIABLE RCCL_CONFIG_RESULT
            OUTPUT_VARIABLE RCCL_CONFIG_OUTPUT
            ERROR_VARIABLE RCCL_CONFIG_ERROR
        )
        
        if(NOT RCCL_CONFIG_RESULT EQUAL 0)
            message(FATAL_ERROR "V2: Failed to configure RCCL:\n${RCCL_CONFIG_OUTPUT}\n${RCCL_CONFIG_ERROR}")
        endif()
        
        # Build RCCL
        execute_process(
            COMMAND ${CMAKE_COMMAND} --build "${RCCL_BUILD_DIR}" --parallel
            RESULT_VARIABLE RCCL_BUILD_RESULT
            OUTPUT_VARIABLE RCCL_BUILD_OUTPUT
            ERROR_VARIABLE RCCL_BUILD_ERROR
        )
        
        if(NOT RCCL_BUILD_RESULT EQUAL 0)
            message(FATAL_ERROR "V2: Failed to build RCCL:\n${RCCL_BUILD_OUTPUT}\n${RCCL_BUILD_ERROR}")
        endif()
        
        # Write version file for cache validation
        # The final receipt denotes a fully audited artifact, not merely a
        # completed native linker process. Preserve any prior receipt on failure.
        file(WRITE "${RCCL_VERSION_FILE}.pending" "${RCCL_BUILD_ID}\n")
        execute_process(
            COMMAND ${Python3_EXECUTABLE} "${RCCL_LTO_ARTIFACT_SCRIPT}" compile
                --sdk "${ROCM_PATH}" --spec "${RCCL_BUILD_DIR}/llaminar-final-allocation/configuration.json"
                --report "${RCCL_BUILD_DIR}/llaminar-final-allocation.json" --receipt "${RCCL_VERSION_FILE}.pending"
            RESULT_VARIABLE RCCL_LTO_AUDIT_RESULT ERROR_VARIABLE RCCL_LTO_AUDIT_ERROR)
        if(NOT RCCL_LTO_AUDIT_RESULT EQUAL 0)
            message(FATAL_ERROR "RCCL final physical resource evidence failed: ${RCCL_LTO_AUDIT_ERROR}")
        endif()
        file(RENAME "${RCCL_VERSION_FILE}.pending" "${RCCL_VERSION_FILE}")
        
        message(STATUS "V2: RCCL built successfully in ${RCCL_BUILD_DIR}")
    else()
        message(STATUS "V2: RCCL already built in ${RCCL_BUILD_DIR}")
    endif()
    execute_process(
        COMMAND ${Python3_EXECUTABLE} "${RCCL_LTO_ARTIFACT_SCRIPT}" verify
            --report "${RCCL_BUILD_DIR}/llaminar-final-allocation.json"
            --library "${RCCL_BUILD_DIR}/librccl.so.1.0" --receipt "${RCCL_VERSION_FILE}"
            --spill-guard "${REPO_ROOT}/scripts/build/gpu_spill_guard.py"
            --architectures "${RCCL_GPU_TARGETS}"
        RESULT_VARIABLE RCCL_LTO_VERIFY_RESULT ERROR_VARIABLE RCCL_LTO_VERIFY_ERROR)
    if(NOT RCCL_LTO_VERIFY_RESULT EQUAL 0)
        message(FATAL_ERROR "RCCL build artifact has no current complete resource evidence: ${RCCL_LTO_VERIFY_ERROR}")
    endif()
    # A source-mode reconfigure owns all of these outputs. A discovery cache
    # from a previous SDK or installation must not displace the build just verified.
    set(RCCL_LIBRARY "${RCCL_BUILD_DIR}/librccl.so.1" CACHE FILEPATH "Canonical RCCL library" FORCE)
    set(RCCL_INCLUDE_DIR "${RCCL_BUILD_DIR}/include" CACHE PATH "Canonical RCCL headers" FORCE)
    set(RCCL_PROTOCOL_BUILD_DIR "${RCCL_BUILD_DIR}" CACHE PATH "Canonical RCCL protocol source build" FORCE)
    set(RCCL_FINAL_ALLOCATION_REPORT "${RCCL_BUILD_DIR}/llaminar-final-allocation.json"
        CACHE FILEPATH "Canonical RCCL build proof" FORCE)
    set(RCCL_FINAL_ALLOCATION_RECEIPT "${RCCL_VERSION_FILE}" CACHE FILEPATH "Canonical RCCL build receipt" FORCE)
    endif() # LLAMINAR_BUILD_RCCL_FROM_SOURCE
    
    # =========================================================================
    # RCCL Detection (ROCm Collective Communications Library)
    # =========================================================================
    # The stock ROCm SDK exports the same SONAME but lacks Llaminar's ABI.
    # Select only the two canonical installation layouts. Relocated builds
    # are accepted via an explicit path after authenticating the artifact.
    find_library(RCCL_LIBRARY rccl PATHS "${RCCL_BUILD_DIR}" /usr/local/lib NO_DEFAULT_PATH)
    if(RCCL_LIBRARY)
        get_filename_component(_rccl_abi_dso "${RCCL_LIBRARY}" REALPATH)
        get_filename_component(_rccl_abi_libdir "${_rccl_abi_dso}" DIRECTORY)
        find_path(RCCL_INCLUDE_DIR NAMES rccl/rccl.h rccl.h
            PATHS "${_rccl_abi_libdir}/include" "${_rccl_abi_libdir}/../include" NO_DEFAULT_PATH)
    endif()
    if(RCCL_INCLUDE_DIR AND RCCL_LIBRARY)
        set(HAVE_RCCL ON CACHE BOOL "Canonical RCCL library found" FORCE)
        if(NOT RCCL_FINAL_ALLOCATION_REPORT)
            if(EXISTS "${_rccl_abi_libdir}/llaminar-final-allocation.json")
                set(_rccl_proof_dir "${_rccl_abi_libdir}")
                set(RCCL_FINAL_ALLOCATION_REPORT "${_rccl_proof_dir}/llaminar-final-allocation.json")
                set(RCCL_FINAL_ALLOCATION_RECEIPT "${_rccl_proof_dir}/.llaminar-rccl-commit")
            else()
                set(_rccl_proof_dir "${_rccl_abi_libdir}/../share/llaminar-rccl")
                set(RCCL_FINAL_ALLOCATION_REPORT "${_rccl_proof_dir}/final-allocation.json")
                set(RCCL_FINAL_ALLOCATION_RECEIPT "${_rccl_proof_dir}/build.txt")
            endif()
        endif()
        llaminar_verify_collective(rccl "${RCCL_LIBRARY}"
            "${RCCL_FINAL_ALLOCATION_REPORT}" "${RCCL_FINAL_ALLOCATION_RECEIPT}")
        # This is the actual configured RCCL compilation header, not a runtime search.
        find_file(_rccl_abi_header NAMES rccl/rccl.h rccl.h
            HINTS "${RCCL_INCLUDE_DIR}" NO_DEFAULT_PATH NO_CACHE)
        if(NOT _rccl_abi_header)
            message(FATAL_ERROR "Configured RCCL dependency has no selected rccl.h: ${RCCL_INCLUDE_DIR}")
        endif()
        target_sources(rocm_backend PRIVATE collective/backends/RCCLHeaderABIContract.cpp)
        set_property(SOURCE collective/backends/RCCLHeaderABIContract.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS "LLAMINAR_RCCL_ABI_HEADER=\"${_rccl_abi_header}\"" "__HIP_PLATFORM_AMD__=1")
        add_compile_definitions(HAVE_RCCL)

        # Dynamic loading isolates RCCL's NCCL-named symbols, but must not
        # rediscover a different library at runtime. Compile the exact selected
        # dependency into only the loader TU; packaged images install it at the
        # same stable path in both their builder and runtime stages.
        set_property(SOURCE collective/backends/RCCLDynamicLoader.cpp APPEND
            PROPERTY COMPILE_DEFINITIONS "LLAMINAR_RCCL_LIBRARY_PATH=\"${RCCL_LIBRARY}\"")
        
        message(STATUS "V2: Canonical RCCL: ${RCCL_LIBRARY} (headers: ${RCCL_INCLUDE_DIR})")
    else()
        message(FATAL_ERROR "ROCm requires the canonical patched RCCL library and its headers. "
            "Set LLAMINAR_BUILD_RCCL_FROM_SOURCE=ON or select a completed canonical installation.")
    endif()
endif()

# HostBackendROCm belongs to the live collective backend, not an optional
# benchmark library. Preserve its HIP compilation when both vendors are built.
if(HAVE_ROCM AND HAVE_CUDA)
    set_source_files_properties(
        collective/backends/HostBackendROCm.cpp
        PROPERTIES LANGUAGE HIP
    )
endif()

# =============================================================================
# OneDNN Configuration for INT8/BF16 GEMM Acceleration
# =============================================================================
# OneDNN provides optimized matmul primitives for:
#   - INT8: s8s8s32 with post-ops (used by INT8PackedGemm)
#   - BF16: bf16bf16f32 (used by BF16GemmKernel)
#   - FP32: f32 matmul baseline
if(USE_ONEDNN)
    find_package(Git REQUIRED)

    # First, ensure OneDNN exists in external/ and is on the expected revision
    set(ONEDNN_EXTERNAL_DIR "${REPO_ROOT}/external/onednn")
    set(ONEDNN_SOURCE_REF_FILE "${ONEDNN_EXTERNAL_DIR}/.llaminar-onednn-source-ref")
    set(ONEDNN_GIT_URL "https://github.com/uxlfoundation/oneDNN.git")
    # Pinned to an upstream SemVer release tag for reproducible builds.
    # We previously tracked dbsanfte/oneDNN@main for "fused softmax matmul"
    # APIs, but that codepath is no longer used in llaminar. Bump this tag
    # when picking up new upstream features. Latest releases:
    # https://github.com/uxlfoundation/oneDNN/releases
    set(ONEDNN_GIT_REF "v3.11.3")

    if(NOT EXISTS "${REPO_ROOT}/external")
        file(MAKE_DIRECTORY ${REPO_ROOT}/external)
    endif()

    include("${REPO_ROOT}/cmake/OneDNNBuild.cmake")
    # A failed Git probe is not evidence of a different origin. Neither case
    # authorizes deleting an existing checkout (and its resumable build work).
    if(EXISTS "${ONEDNN_EXTERNAL_DIR}/.git")
        llaminar_require_onednn_origin("${GIT_EXECUTABLE}"
            "${ONEDNN_EXTERNAL_DIR}" "${ONEDNN_GIT_URL}")
    endif()

    if(NOT EXISTS "${ONEDNN_EXTERNAL_DIR}")
        message(STATUS "V2: OneDNN not found in external/, cloning ${ONEDNN_GIT_URL} (${ONEDNN_GIT_REF})...")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} clone --depth 1 --branch ${ONEDNN_GIT_REF}
                ${ONEDNN_GIT_URL}
                onednn
            WORKING_DIRECTORY ${REPO_ROOT}/external
            RESULT_VARIABLE GIT_CLONE_RESULT
            OUTPUT_VARIABLE GIT_CLONE_OUTPUT
            ERROR_VARIABLE GIT_CLONE_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_STRIP_TRAILING_WHITESPACE
        )

        if(NOT GIT_CLONE_RESULT EQUAL 0)
            message(FATAL_ERROR "V2: Failed to clone OneDNN: ${GIT_CLONE_ERROR}")
        endif()

        message(STATUS "V2: OneDNN ${ONEDNN_GIT_REF} cloned successfully")
    else()
        message(STATUS "V2: OneDNN already present at ${ONEDNN_EXTERNAL_DIR}; leaving existing checkout untouched")
    endif()

    # Docker release builds unpack GitHub source archives before CMake runs, so
    # archive trees are identified by an explicit ref marker instead of .git.
    if(EXISTS "${ONEDNN_EXTERNAL_DIR}/.git")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
            WORKING_DIRECTORY ${ONEDNN_EXTERNAL_DIR}
            RESULT_VARIABLE ONEDNN_REV_PARSE_RESULT
            OUTPUT_VARIABLE ONEDNN_COMMIT
            ERROR_VARIABLE ONEDNN_REV_PARSE_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_STRIP_TRAILING_WHITESPACE
        )
        if(NOT ONEDNN_REV_PARSE_RESULT EQUAL 0)
            message(FATAL_ERROR "V2: Failed to determine OneDNN commit: ${ONEDNN_REV_PARSE_ERROR}")
        endif()
    elseif(EXISTS "${ONEDNN_SOURCE_REF_FILE}")
        file(READ "${ONEDNN_SOURCE_REF_FILE}" ONEDNN_COMMIT_RAW)
        string(STRIP "${ONEDNN_COMMIT_RAW}" ONEDNN_COMMIT)
    else()
        message(FATAL_ERROR "V2: OneDNN source has neither Git identity nor the required archive ref marker: ${ONEDNN_EXTERNAL_DIR}")
    endif()

    # One owner separates configured-object reuse from completed installation.
    # Failed builds retain their authenticated objects; they never publish an
    # install receipt or silently substitute a system library/another route.
    llaminar_prepare_onednn("${ONEDNN_EXTERNAL_DIR}" "${ONEDNN_COMMIT}"
        ONEDNN_BUILD_DIR ONEDNN_LIB)
    set(ONEDNN_ROOT "${ONEDNN_BUILD_DIR}")
    set(ONEDNN_INCLUDE_DIR "${ONEDNN_BUILD_DIR}/include")
    # The owner returns an exact manifested library. A second name-based
    # search could otherwise select an unlisted lib/ shadow over lib64/.
    set(ONEDNN_FOUND TRUE)
    add_compile_definitions(HAVE_ONEDNN)
    message(STATUS "V2: Authenticated OneDNN library: ${ONEDNN_LIB}")
endif()

# Find Python3 for code generation scripts
find_package(Python3 COMPONENTS Interpreter REQUIRED)
message(STATUS "V2: Found Python3: ${Python3_EXECUTABLE}")

# Durable prefix-cache artifacts are content-addressed by the exact model file.
# OpenSSL EVP provides a maintained streaming SHA-256 implementation without
# materializing multi-gigabyte GGUF files in host memory.
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
message(STATUS "V2: Found OpenSSL Crypto for model content addressing")

# CPU BLAS backend: OneDNN for all GEMM (FP32, BF16, INT8)
message(STATUS "V2: BLAS backend: OneDNN")

# Define GEMM script path for microkernel generation
# =============================================================================
# GEMM v1, v2, and v3 have been removed - only gemm (OneDNN-based) remains
# All legacy GEMM microkernel generation and integer GEMM implementations are obsolete
# =============================================================================

# =============================================================================
# Vendored header-only libraries (cpp-httplib, nlohmann/json)
# =============================================================================
# These are header-only libraries vendored in external/vendor/.
# =============================================================================

# =============================================================================
# FTXUI Integration (for interactive chat UI)
# =============================================================================
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
# Pinned Unicode regex support for model-declared byte-BPE boundaries. Keep the
# dependency static and private to this small target: serving needs no new DSO,
# and PCRE2 headers/options must not leak into the inference core's compile ABI.
FetchContent_Declare(pcre2
    URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.49/pcre2-10.49.tar.gz
    URL_HASH SHA256=929f0b20e62879252a15886b06c89f1edef61a363cbd5826fb041080a5e557ae
)
FetchContent_Declare(utf8proc
    URL https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.11.3.tar.gz
    URL_HASH SHA256=abfed50b6d4da51345713661370290f4f4747263ee73dc90356299dfc7990c78
)
function(llaminar_configure_pre_tokenizer)
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_STATIC_LIBS ON)
    set(PCRE2_BUILD_PCRE2_8 ON)
    set(PCRE2_BUILD_PCRE2_16 OFF)
    set(PCRE2_BUILD_PCRE2_32 OFF)
    set(PCRE2_STATIC_PIC ON)
    set(PCRE2_SUPPORT_UNICODE ON)
    set(PCRE2_SUPPORT_JIT OFF)
    set(PCRE2_BUILD_PCRE2GREP OFF)
    set(PCRE2_BUILD_TESTS OFF)
    # pcre2 10.49 probes the compiler's __CET__ default (INTEL_CET_ENABLED) and
    # then appends -mshstk to its C flags. -mshstk only enables shadow-stack
    # intrinsics, which only its sljit JIT uses, and the JIT is disabled above.
    # Pre-answering the probe keeps pcre2 inside the canonical CPU envelope
    # (V2_Integration_CPUHostCompileContract). The compiler's own CET
    # instrumentation (-fcf-protection, __CET__) is unchanged.
    set(INTEL_CET_ENABLED OFF)
    FetchContent_MakeAvailable(pcre2)
    set(UTF8PROC_ENABLE_TESTING OFF CACHE BOOL "Disable utf8proc upstream test downloads" FORCE)
    set(UTF8PROC_INSTALL OFF CACHE BOOL "Keep utf8proc private to the tokenizer" FORCE)
    FetchContent_MakeAvailable(utf8proc)
    set_target_properties(utf8proc PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(llaminar2_text_pre_tokenizer STATIC utils/TextPreTokenizer.cpp)
    set_target_properties(llaminar2_text_pre_tokenizer PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_features(llaminar2_text_pre_tokenizer PRIVATE cxx_std_23)
    target_link_libraries(llaminar2_text_pre_tokenizer PRIVATE pcre2-8-static utf8proc)
endfunction()
llaminar_configure_pre_tokenizer()

FetchContent_Declare(ftxui
    GIT_REPOSITORY https://github.com/ArthurSonzogni/ftxui
    GIT_TAG v5.0.0
    GIT_SHALLOW TRUE
)

# Disable FTXUI examples and tests to speed up build
set(FTXUI_BUILD_DOCS OFF CACHE BOOL "Disable FTXUI docs" FORCE)
set(FTXUI_BUILD_EXAMPLES OFF CACHE BOOL "Disable FTXUI examples" FORCE)
set(FTXUI_BUILD_TESTS OFF CACHE BOOL "Disable FTXUI tests" FORCE)
set(FTXUI_ENABLE_INSTALL OFF CACHE BOOL "Disable FTXUI install" FORCE)

FetchContent_MakeAvailable(ftxui)
message(STATUS "V2: FTXUI v5.0.0 configured for interactive chat UI")

# =============================================================================
# libfort Integration (for formatted ASCII/Unicode tables in test output)
# =============================================================================
# Set policy compatibility for libfort's older CMakeLists.txt
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_Declare(libfort
    GIT_REPOSITORY https://github.com/seleznevae/libfort
    GIT_TAG v0.4.2
    GIT_SHALLOW TRUE
)

# Disable libfort tests and examples
set(FORT_ENABLE_TESTING OFF CACHE BOOL "Disable libfort tests" FORCE)

FetchContent_MakeAvailable(libfort)
# Reset policy version
unset(CMAKE_POLICY_VERSION_MINIMUM)
if(TARGET fort)
    target_compile_options(fort PRIVATE
        $<$<COMPILE_LANG_AND_ID:C,GNU>:-Wno-unused-parameter>
        $<$<COMPILE_LANG_AND_ID:C,Clang>:-Wno-unused-parameter>
    )
endif()
message(STATUS "V2: libfort v0.4.2 configured for formatted table output")

# Link fort to GPU backends (for CUDAKernelProfiler.h and ROCmKernelProfiler.h table output)
if(HAVE_CUDA)
    target_link_libraries(cuda_backend PUBLIC fort)
endif()
if(HAVE_ROCM)
    target_link_libraries(rocm_backend PUBLIC fort)
endif()

# =============================================================================
# Typed Register Enforcement (JIT Code Quality)
# =============================================================================
# V2 Core Library
set(LLAMINAR2_CORE_LIBRARY_TYPE STATIC)
if(LLAMINAR_SHARED_CORE)
    set(LLAMINAR2_CORE_LIBRARY_TYPE SHARED)
endif()
# The ordered-partition plan reporters are one object shared by the core and
# every core-free consumer of their header. Created here, beside the core, it
# inherits the core's complete compile flags; the core links it below.
set(LLAMINAR_NATIVE_PARTITION_PLAN_FLAGS_TARGET llaminar2_core)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/NativePartitionPlan.cmake")
# Base utilities (Logger + DebugEnv) compiled once and shared across core,
# GPU backends, and standalone core-free unit tests so headers do not drag
# heavy stdlib or env-parsing implementations into every translation unit.
add_library(llaminar2_base_utils STATIC
    collective/NativeCollectiveProcessMemory.cpp
    execution/config/RuntimeConfig.cpp
    tensors/CoherenceAuditLog.cpp
    utils/DebugEnv.cpp
    utils/LlaminarPaths.cpp
    utils/Logger.cpp
)
set_target_properties(llaminar2_base_utils PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(llaminar2_base_utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(llaminar2_base_utils PUBLIC cxx_std_20)

add_library(llaminar2_core ${LLAMINAR2_CORE_LIBRARY_TYPE}
    # Interfaces
    interfaces/IMPIContext.cpp
    backends/ComputeBackend.cpp
    backends/HostMemoryCapacity.cpp
    backends/HardwareInventory.cpp
    backends/CPUCacheInventory.cpp
    backends/CPUExecutionGeometry.cpp
    backends/NativeGraphDependencyReduction.cpp
    kernels/cpu/gemm/CPUProjectionWorkspaceContract.cpp
    kernels/cpu/gemm/CPUNativeX86PackedPrefill.cpp
    kernels/cpu/gemm/CPUNativeQuantisedDecodePolicyLookup.cpp
    kernels/cpu/gemm/CPUNativeQuantisedVerifierPolicyLookup.cpp
    kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.cpp
    kernels/cpu/gemm/CPUNativeQuantisedFastRepack.cpp
    kernels/cpu/gemm/CPUNativeQuantisedStandaloneMoE.cpp
    kernels/cpu/gemm/CPUNativeQuantisedGroupedMoE.cpp
    kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.cpp
    backends/InventoryPrinter.cpp
    backends/PCIeEnumeration.cpp
    backends/BackendManager.cpp
    backends/CPUBackend.cpp
    # GPUDeviceContextPool is backend-agnostic (uses factory functions registered by cuda_backend/rocm_backend)
    backends/GPUDeviceContextPool.cpp
    backends/PreparedGPUWorkerThread.cpp
    backends/NativeContextOpaqueContract.cpp
    backends/NativeContextPreparation.cpp
    backends/NativeContextRetirement.cpp
    backends/GPUDeviceProcessLifetime.cpp
    # GPUDeviceWorker is backend-agnostic (uses forward-declared cuda_worker/rocm_worker namespaces)
    backends/GPUDeviceWorker.cpp
    # Execution framework (hierarchical work distribution)
    execution/mpi_orchestration/WorkDistributor.cpp
    execution/local_execution/device/DeviceContext.cpp
    # ComputeStage base classes and factory in compute_stages/
    execution/compute_stages/ComputeStageBase.cpp
    execution/compute_stages/ComputeStageFactory.cpp
    # Individual stages in compute_stages/stages/
    execution/compute_stages/ProjectionRowWorkBinding.cpp
    execution/compute_stages/stages/GEMMStage.cpp
    execution/compute_stages/stages/FusedQKVGEMMStage.cpp
    execution/compute_stages/stages/FusedGateUpGEMMStage.cpp
    execution/compute_stages/stages/RMSNormStage.cpp
    execution/compute_stages/stages/QKNormStage.cpp
    execution/compute_stages/stages/RoPEStage.cpp
    execution/compute_stages/stages/ResidualAddStage.cpp
    execution/compute_stages/stages/FusedResidualNormStage.cpp
    execution/compute_stages/stages/AllreduceStage.cpp
    execution/compute_stages/stages/AllGatherStage.cpp
    execution/compute_stages/stages/SendActivationsStage.cpp
    execution/compute_stages/stages/ReceiveActivationsStage.cpp
    execution/compute_stages/stages/MoEExpertComputeStage.cpp
    execution/compute_stages/stages/MoEExpertComputeStagePrefill.cpp
    execution/compute_stages/stages/MoEExpertComputeStageOverlay.cpp
    execution/compute_stages/stages/MoEIntermediateShardPipeline.cpp
    execution/compute_stages/stages/MoECPUExpertShardRouteStage.cpp
    execution/compute_stages/stages/MoEOverlayPinnedRouteEvidenceViews.cpp
    execution/compute_stages/stages/MoEExpertDispatchStage.cpp
    execution/compute_stages/stages/MoEOverlayTicketPublishStage.cpp
    execution/compute_stages/stages/MoEOverlayTicketConsumeStage.cpp
    execution/compute_stages/stages/MoEOverlayActivationPacketStages.cpp
    execution/compute_stages/stages/MoELocalExpertStage.cpp
    execution/compute_stages/stages/MoESparseDispatchStage.cpp
    execution/compute_stages/stages/MoESparseReturnReduceStage.cpp
    execution/compute_stages/stages/MoERankBatchSparseStages.cpp
    execution/compute_stages/stages/MoEDeviceRebalanceStage.cpp
    execution/compute_stages/stages/MoEGPUCurrentBatchLLEPStage.cpp
    execution/compute_stages/stages/MoEDeviceDecodeCommitBoundaryStage.cpp
    execution/compute_stages/stages/MoECPUCurrentBatchLLEPStage.cpp
    execution/compute_stages/stages/MoERoutingStage.cpp
    execution/compute_stages/stages/AttentionOutputGateStage.cpp
    execution/compute_stages/stages/GatedRMSNormStage.cpp
    execution/compute_stages/stages/GDNProjectionStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedGDNPreAttentionStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillGDNStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierGDNStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierQSAStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierHCHeadStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierMTPInputMixStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillQSAStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCPUMegakernelStages.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCPUMTP0DraftStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCPUMTP0ShiftedKVMultiRow.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCPUGroupedVerifierStages.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCPUPrefillSPHCStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAGDNStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAQSAAttentionStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAPrefillGDNStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAPrefillQSAStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierGDNStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierQSAStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierHCHeadStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierMTPInputMixStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedCUDAMappedGroupedVerifierHCFFNStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedROCmQSAAttentionStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCStage.cpp
    execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCROCmBridge.cpp
    execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCCUDABridge.cpp
    execution/compute_stages/stages/qwen4exp/TPSequenceParallelHCCollectiveStages.cpp
    execution/compute_stages/stages/ShortConv1dStage.cpp
    execution/compute_stages/stages/GDNRecurrenceStage.cpp
    execution/compute_stages/stages/GDNLiveStateAllGatherStage.cpp
    execution/compute_stages/stages/TPKVCacheStateAllGatherStage.cpp
    execution/compute_stages/stages/NativeAllGatherStage.cpp
    execution/compute_stages/stages/NativeVocabularyAllGatherStage.cpp
    execution/compute_stages/stages/ShardLocalArgmaxStage.cpp
    execution/compute_stages/stages/TPColumnReduceScatterStage.cpp
    execution/compute_stages/stages/MoEProjectionPipeline.cpp
    execution/compute_stages/stages/MoERoutingPipeline.cpp
    kernels/common/CapturedVerifierExtent.cpp
    kernels/common/VerifierProjectionBundle.cpp
    kernels/common/VerifierGDNBundle.cpp
    kernels/common/ColumnShardAssemblyKernels.cpp
    kernels/common/SharedExpertColumnGateKernels.cpp
    execution/compute_stages/stages/QGateSplitStage.cpp
    execution/compute_stages/stages/MTPConcatStage.cpp
    execution/compute_stages/stages/MTPDraftTokenPublicationStage.cpp
    execution/compute_stages/stages/MoEOverlayEpochBoundaryStage.cpp
    execution/compute_stages/stages/MoEOverlayDeviceControllerStage.cpp
    execution/compute_stages/stages/MTPVerifierPreparationStage.cpp
    execution/compute_stages/stages/PrefillChunkMaterializationStage.cpp
    execution/compute_stages/stages/MTPVerifierOutcomeStage.cpp
    execution/compute_stages/stages/MTPStochasticOutcomeStage.cpp
    execution/compute_stages/stages/MTPStochasticTargetDistributionStage.cpp
    execution/compute_stages/stages/OrdinaryGenerationSamplingStage.cpp
    execution/compute_stages/stages/DecodePositionSnapshotStage.cpp
    execution/mtp/DeviceGenerationGraphProgram.cpp
    execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.cpp
    execution/moe/IMoERouter.cpp
    execution/moe/IMoEDispatcher.cpp
    execution/moe/IMoEExpertExecutor.cpp
    execution/moe/IMoECombiner.cpp
    execution/moe/ExpertPlacementMap.cpp
    execution/moe/ExpertWeightCache.cpp
    execution/moe/ExpertRebalancer.cpp
    execution/moe/DecodeExpertHistogram.cpp
    execution/moe/NativeMoEMovementArchive.cpp
    execution/moe/MoERoutedExpertPlacementPlanner.cpp
    execution/moe/MoERoutedExpertStartupSeeding.cpp
    execution/moe/MoEOverlayEconomyProfileComposer.cpp
    execution/moe/MoEOverlayEconomyCalibrationPlanner.cpp
    execution/moe/MoEOverlayCPUServiceMeasurement.cpp
    execution/moe/MoEOverlayEconomyCalibrationController.cpp
    execution/moe/MoEOverlayEconomyCertificationController.cpp
    execution/moe/MoEOverlayEconomyEvidenceExchange.cpp
    execution/moe/MoEOverlayMPIEconomyEvidenceExchange.cpp
    execution/moe/MoEOverlayInferenceInterferenceProbe.cpp
    execution/moe/MoEOverlayMigrationMeasurementLedger.cpp
    execution/moe/MoEOverlayMigrationMeasurementExchange.cpp
    execution/moe/MoEOverlayCapacityResolver.cpp
    execution/moe/MoEProjectionArenaGeometry.cpp
    execution/moe/MoEProjectionRuntimeBinding.cpp
    execution/moe/MoEOverlayCapacityAdmission.cpp
    execution/moe/MoEOverlayActivationChannelPlan.cpp
    execution/moe/MoEOverlayLocalCapacityPlanner.cpp
    execution/moe/MoEOverlayHostDemandMemoryPlan.cpp
    execution/moe/MoEExpertOverlayAuthorityPlan.cpp
    execution/moe/MoEOptimizationMovementEndpoint.cpp
    execution/moe/MoEOptimizationMovementTopology.cpp
    execution/moe/MoEOptimizationPipeline.cpp
    execution/moe/MoEExpertOwnerMap.cpp
    execution/moe/MoEOverlayDevicePlacementPolicy.cpp
    execution/moe/MoEOverlayDeviceControllerProtocol.cpp
    execution/moe/MoEOverlayDeviceTransportProtocol.cpp
    execution/moe/MoEOverlayDevicePhysicalMovement.cpp
    execution/moe/MoEOverlayDevicePhysicalSlotLedger.cpp
    execution/moe/MoEOverlayDevicePreparedArrivalInbox.cpp
    execution/moe/MoEOverlayDeviceControllerTopology.cpp
    execution/moe/MoEOverlayNodeLocalDeviceControllerFabric.cpp
    execution/moe/MoEOverlayServiceTelemetryPublication.cpp
    execution/moe/MoEOverlayDeviceServiceTelemetryPublisher.cpp
    execution/moe/MoEOverlayHostAuthorityDeviceBankPublisher.cpp
    execution/moe/MoEOverlayDeviceControllerGraphService.cpp
    execution/moe/MoEOverlayResidencyAuthority.cpp
    execution/moe/CpuRoutedExpertStorageCache.cpp
    execution/moe/MoEOverlayResidencyAuthorityPlanning.cpp
    execution/moe/MoEOverlayCPUHostMaintenance.cpp
    execution/moe/MoEOverlayResidencySetup.cpp
    execution/moe/MoEPipelinePreparedPlan.cpp
    execution/runner/PreparedWeightAuthorityIdentity.cpp
    execution/moe/MoEOverlayPipelineStageBinding.cpp
    execution/moe/DeviceMoEOverlayEpochArena.cpp
    execution/moe/MoEOverlayDeviceEpochProtocol.cpp
    execution/moe/MoEOverlayDistributedResidencyProtocol.cpp
    execution/moe/MoEOverlayRemoteProjectionProtocol.cpp
    execution/moe/MoEOverlayMPIRemoteProjectionTransport.cpp
    execution/moe/MoEOverlayGpuRemoteProjectionEndpoint.cpp
    execution/moe/MoEOverlayDistributedResidencyTransport.cpp
    execution/moe/MoEOverlayMPIResidencyConsensus.cpp
    execution/moe/MoEOverlayMPIResidencyProposalPublisher.cpp
    execution/moe/MoEOverlayResidencyMaintenanceService.cpp
    execution/moe/MoEOverlayTierMigrationTransport.cpp
    execution/moe/MoEOverlayParticipantMigration.cpp
    execution/moe/MoEOverlayPhysicalResidencyFabric.cpp
    execution/moe/MoEOverlayPhysicalResidencyFabricOperations.cpp
    execution/moe/CpuExpertSlotPool.cpp
    execution/moe/MoEOverlayPreparedWeightSource.cpp
    execution/moe/ExpertTierWeightStream.cpp
    execution/moe/ExpertTierWeightTransferLane.cpp
    execution/moe/ExpertTierGpuBlobTransferLane.cpp
    execution/moe/ExpertTierGpuPeerTransferLane.cpp
    execution/moe/ExpertTierMigrationOperations.cpp
    execution/moe/MoEExpertTokenRowTransfer.cpp
    execution/moe/MoEExpertOverlayExecutionPlan.cpp
    execution/moe/MoEGraphRoleRunner.cpp
    execution/moe/MoEOverlayParticipantGraphRunner.cpp
    execution/moe/MoEOverlayParticipantGraphRunnerExecution.cpp
    execution/moe/MoEExpertOverlayPreparationPlan.cpp
    execution/moe/ExpertShardSourceSelection.cpp
    execution/moe/MoEOverlayNoPeerResidency.cpp
    execution/moe/MoEExpertOverlayProfiler.cpp
    execution/moe/MoEExpertOverlayRuntimePlan.cpp
    execution/moe/MoEOverlayInferenceTransaction.cpp
    execution/moe/MoEOverlayInferenceTransactionService.cpp
    execution/moe/MoEOverlayActivationEpochProtocol.cpp
    execution/moe/CPUExpertShardRouteCompletion.cpp
    execution/moe/MoEOverlayRetainedActivationTransaction.cpp
    execution/moe/MoEOverlayRetainedParentComposer.cpp
    execution/moe/MoEOverlayRankBatchTransport.cpp
    execution/moe/MoEOverlayRankBatchPreparation.cpp
    execution/moe/MoEOverlayNodeLocalRankBatchTransport.cpp
    execution/moe/MoEOverlayNodeLocalRouteExchange.cpp
    execution/moe/MoEOverlaySparseCollective.cpp
    execution/moe/MoEOverlayHostedDispatchArena.cpp
    execution/moe/MoEOverlayParticipantResidency.cpp
    execution/moe/SocketAwareRebalancer.cpp
    execution/moe/MoERebalanceController.cpp
    execution/moe/MoERuntimeTable.cpp
    execution/moe/MoEIntermediateShardArenaGeometry.cpp
    execution/moe/MoEIntermediateShardRuntimeBinding.cpp
    execution/moe/DeviceMoERebalanceWorkspaceContract.cpp
    execution/moe/DeviceMoETransferSlotDirectory.cpp
    execution/moe/GpuExpertSlotPool.cpp
    execution/moe/GpuExpertTransferStagingPool.cpp
    execution/moe/MoEExpertWeightService.cpp
    execution/moe/ExpertWeightPayloadProvider.cpp
    execution/moe/GPUExpertTransfer.cpp
    execution/moe/GPUExpertTransferCUDA.cpp
    execution/moe/GPUExpertTransferROCm.cpp
    execution/moe/MoEPipeline.cpp
    execution/prefix_cache/BlockHash.cpp
    execution/prefix_cache/DeviceHotPrefixStorageBackend.cpp
    execution/prefix_cache/DiskPrefixStorageBackend.cpp
    execution/prefix_cache/PooledPages.cpp
    execution/prefix_cache/PooledPrefixCache.cpp
    execution/prefix_cache/PooledPrefixStore.cpp
    execution/prefix_cache/PrefixArchivePersistence.cpp
    execution/prefix_cache/RetentionOwner.cpp
    execution/PromptEmbeddingAdmission.cpp
    execution/prefix_cache/PrefixCacheCoordinator.cpp
    execution/prefix_cache/PrefixRestoreMetadata.cpp
    execution/prefix_cache/PrefixCacheFingerprint.cpp
    execution/prefix_cache/PrefixCacheKey.cpp
    execution/prefix_cache/PrefixPayloadLayout.cpp
    execution/prefix_cache/PrefixCacheStateProbe.cpp
    execution/prefix_cache/PrefixStateSnapshot.cpp
    execution/prefix_cache/PrefixStateCache.cpp
    execution/prefix_cache/PrefixCacheShutdown.cpp
    execution/prefix_cache/PrefixStorageBackend.cpp
    execution/prefix_cache/PrefixSlotIndex.cpp
    execution/prefix_cache/PrefixHostArena.cpp
    execution/prefix_cache/RamPrefixStorageBackend.cpp
    execution/mtp/MTPDecodeCatchup.cpp
    execution/mtp/MTPDepthController.cpp
    execution/mtp/MTPStateTransaction.cpp
    execution/mtp/MTPSpecRequestBatchOwner.cpp
    execution/mtp/MTPSpecRequestBatchScheduler.cpp
    execution/mtp/MTPSpecDecodeMetadata.cpp
    execution/mtp/MTPSpecKVPublisher.cpp
    execution/mtp/MTPSpecStateContract.cpp
    execution/mtp/MTPSpecStatePublisher.cpp
    execution/mtp/MTPSpecTransactionDriver.cpp
    execution/mtp/MTPSpecDecodeTransaction.cpp
    execution/mtp/MTPPromptSuffixAutomaton.cpp
    execution/mtp/MTPRejectionSampler.cpp
    execution/mtp/MTPWeightManifest.cpp
    execution/runner/MTPVerifierForwardExecutor.cpp
    execution/cache/HybridCacheManager.cpp
    execution/compute_stages/stages/KVCacheAppendStage.cpp
    execution/compute_stages/stages/PooledKVAppendStage.cpp
    execution/compute_stages/stages/PagedBodyStages.cpp
    kernels/common/PagedBodyRecorder.cpp
    execution/compute_stages/stages/PooledKVBlockForward.cpp
    execution/compute_stages/stages/KVCacheGatherStage.cpp
    execution/compute_stages/stages/AttentionComputeStage.cpp
    execution/compute_stages/stages/EmbeddingStage.cpp
    execution/compute_stages/stages/HiddenStateRowSelectStage.cpp
    execution/compute_stages/stages/HiddenStateRowsSelectStage.cpp
    execution/compute_stages/stages/CPULMHeadShadowScreen.cpp
    execution/compute_stages/stages/LMHeadStage.cpp
    execution/local_execution/graph/DeviceGraphCaptureController.cpp
    execution/local_execution/graph/DeviceGraphCaptureControllerPhases.cpp
    execution/local_execution/graph/ComputeGraph.cpp
    execution/local_execution/graph/GraphComposer.cpp
    execution/local_execution/graph/HeterogeneousOverlaySection.cpp
    execution/local_execution/graph/LocalMegakernelLowering.cpp
    execution/local_execution/graph/DeviceExecutionTimeline.cpp
    execution/local_execution/graph/StageVerifier.cpp
    execution/local_execution/graph/DeviceGraphExecutor.cpp
    execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp
    execution/local_execution/graph/RetainedParentTicketServiceWorker.cpp
    execution/local_execution/graph/RetainedHostServiceProgram.cpp
    execution/local_execution/graph/RetainedHostServiceDeclarations.cpp
    execution/moe/MoEOverlayHostServiceContract.cpp
    execution/local_execution/graph/StageTimeline.cpp
    execution/local_execution/device/DomainAwareBufferManager.cpp
    execution/local_execution/graph/GraphResolver.cpp
    execution/local_execution/graph/GraphBuilderRegistry.cpp
    execution/local_execution/graph/SchemaFactoryRegistry.cpp
    execution/local_execution/model/LayerExecutor.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorTopology.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorRebalance.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorDSparkCPU.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorDSparkCUDA.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorForward.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPGraph.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPShifted.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPCommit.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorLiveState.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorPrefixCache.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorPrefixRestore.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorPrefixSlots.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorSampling.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorDiagnostics.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorOverlay.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorRuntime.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorPLE.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorServingBodies.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorMovement.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorGeneration.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorServingGraphFamily.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorServingMTP.cpp
    execution/local_execution/orchestrators/MTPGraphPolicyScopes.cpp
    execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPPublication.cpp
    execution/local_execution/orchestrators/PipelineDeviceGeneration.cpp
    execution/local_execution/orchestrators/PipelineMTPDeviceGeneration.cpp
    execution/local_execution/orchestrators/PipelineForwardGraphEdges.cpp
    execution/local_execution/orchestrators/PipelineActivationExchange.cpp
    execution/local_execution/orchestrators/PipelineNativeByteChannel.cpp
    execution/local_execution/orchestrators/Qwen4ExpFixedHeadPipelinePort.cpp
    execution/local_execution/orchestrators/PipelineMaintenanceAdmission.cpp
    execution/local_execution/orchestrators/PipelineMetadataExchange.cpp
    execution/local_execution/orchestrators/LogitsGatherer.cpp
    execution/local_execution/orchestrators/DeviceSampler.cpp
    execution/sampling/DistributedStochasticSampler.cpp
    execution/local_execution/orchestrators/RankOrchestrator.cpp
    execution/local_execution/orchestrators/RankOrchestratorForward.cpp
    execution/local_execution/orchestrators/RankOrchestratorMTP.cpp
    execution/local_execution/orchestrators/RankOrchestratorOverlay.cpp
    execution/local_execution/orchestrators/RankOrchestratorMovement.cpp
    execution/local_execution/orchestrators/RankOrchestratorConfig.cpp
    execution/local_execution/coherence/CrossDomainTransfer.cpp
    execution/config/HybridPrecisionConfig.cpp
    execution/config/InferenceMode.cpp
    execution/config/ServingCapacity.cpp
    execution/config/ServingPoolMemoryDemand.cpp
    execution/local_execution/device/DeviceWorkspaceManager.cpp
    execution/local_execution/device/WorkspaceDescriptor.cpp
    kernels/common/Q8ResidualCorrectionWorkspace.cpp
    execution/local_execution/device/WorkspaceAllocator.cpp
    # Unified transfer engine (explicit coherence state machine + centralized data movement)
    transfer/TransferEngine.cpp
    transfer/TransferEnginePrefixArchiveCUDA.cpp
    transfer/PreparedDevicePeerCopy.cpp
    transfer/ImmutableNativeDeviceStorage.cpp
    transfer/CapturedTransferChannel.cpp
    transfer/MappedTransferProgressEpoch.cpp
    # Tensor parallelism configuration (proportional sharding for heterogeneous TP)
    config/TensorParallelConfig.cpp
    # Pipeline parallelism configuration (layer range assignment for PP)
    config/PipelineParallelConfig.cpp
    # Layer placement configuration (layer-to-device assignment for CPU pipeline stages)
    config/LayerPlacementConfig.cpp
    # TP Domain configuration (multi-domain tensor parallelism for hybrid systems)
    config/TPDomain.cpp
    # TP Domain Config (Phase 1.1 - Unified PP Graph Architecture)
    config/TPDomainConfig.cpp
    # PP Stage Config (Phase 1.2 - Unified PP Graph Architecture)
    config/PPStageConfig.cpp
    # Pipeline Config (Phase 1.3 - Unified PP Graph Architecture)
    config/PipelineConfig.cpp
    # Collective backend type (extracted to avoid circular dependency)
    config/CollectiveBackendType.cpp
    # Canonical execution-domain contract shared by named domains and MoE overlay domains
    config/ExecutionDomainDefinition.cpp
    # Orchestration configuration (Phase 0 - CLI/Config architecture for heterogeneous orchestration)
    config/OrchestrationConfig.cpp
    config/OrchestrationConfigParser.cpp
    config/OrchestrationConfigDocument.cpp
    config/OrchestrationStartupPolicy.cpp
    config/OrchestrationPlanningPolicy.cpp
    # Declarative config validation rule framework (device selection conflict detection)
    config/ConfigValidator.cpp
    # ParallelismTree parser (Phase 7 - CLI/YAML parser for ParallelismTree)
    config/ParallelismTreeParser.cpp
    # Backend selector (Part 2 - automatic backend selection for PP/TP)
    config/BackendSelector.cpp
    # Global device address (fully-qualified device identification across nodes)
    backends/GlobalDeviceAddress.cpp
    # Device registry and adapter (Phase 6 - GlobalDeviceAddress migration)
    backends/DeviceRegistry.cpp
    backends/DeviceAddressAdapter.cpp
    # Slab GEMM configuration (for chunked FP16 GEMM workspace management)
    kernels/SlabGemmConfig.cpp
    # Placement strategy (weight/compute distribution)
    execution/mpi_orchestration/PlacementPlan.cpp
    execution/mpi_orchestration/PlacementStrategy.cpp
    execution/mpi_orchestration/placement/HeterogeneousMultiDomainStrategy.cpp
    # Memory planning (pre-flight VRAM/RAM budget estimation)
    planning/ClusterInventoryGatherer.cpp
    planning/ModelMemoryProfile.cpp
    planning/PreparedWeightPhysicalUses.cpp
    planning/WeightMemoryEstimator.cpp
    planning/WeightShardGeometry.cpp
    planning/PlanningForwardWeightWork.cpp
    planning/PlanningImmutableLookupWork.cpp
    planning/PlanningForwardStateWork.cpp
    planning/KVCacheMemoryEstimator.cpp
    kernels/kvcache/KVStorageLayout.cpp
    kernels/cpu/attention/CPUFP32PagedKVTable.cpp
    planning/PersistentStateMemoryEstimator.cpp
    planning/ActivationMemoryEstimator.cpp
    planning/WorkspaceMemoryEstimator.cpp
    backends/NativeAuxiliaryResourceCatalog.cpp
    backends/NativeOrderingEventBudgetProjection.cpp
    backends/NativeOrderingEventGroup.cpp
    backends/ReadAheadNativeResourceFamily.cpp
    backends/ReadAheadNativeParentTerminal.cpp
    backends/PooledRemoteGraphProgram.cpp
    backends/GPUFlatGraphStructure.cpp
    backends/RetainedParticipantGraphExecutable.cpp
    planning/PhysicalMemoryAuthority.cpp
    planning/PagedKVPoolGeometry.cpp
    planning/PagedKVInstancePlan.cpp
    planning/ServingPoolAgreement.cpp
    planning/PagedKVInstance.cpp
    planning/PagedKVInstanceFactory.cpp
    planning/PhysicalPagePool.cpp
    planning/MemoryPlanner.cpp
    planning/ImmutableRowTablePlacementPlanner.cpp
    planning/ImmutableRowTableDescription.cpp
    planning/ImmutableRowTableAdmissionWire.cpp
    planning/PipelineTransferMemory.cpp
    planning/RankMemoryPlanInputs.cpp
    planning/GPUServingDeclaration.cpp
    planning/MoEOverlayPlanningInputs.cpp
    planning/MoEOverlayMemoryPlanInputs.cpp
    planning/MoEPipelineMemoryAdmission.cpp
    planning/OriginalRankCapacityExchange.cpp
    planning/PlanningModelMetadata.cpp
    planning/PlanningAdmissionPreparation.cpp
    planning/PlanningMemoryQuoteReuse.cpp
    planning/PlanningPublication.cpp
    collective/backends/CollectiveProviderPreload.cpp
    planning/PlanningHostServiceEvidence.cpp
    planning/PlanningNativeContextEvidence.cpp
    planning/PlanningCUDAPeerPush.cpp
    planning/ResolvedRankOrchestration.cpp
    planning/DeepSeekV41DenseTPAdmission.cpp
    planning/AutomaticOrchestrationCandidates.cpp
    planning/OrchestrationCandidateAdmission.cpp
    planning/AutomaticOrchestrationPlanner.cpp
    planning/AutomaticPlanningStartup.cpp
    planning/OrchestrationPerformanceEvidence.cpp
    planning/PlanningExecutionMeasurement.cpp
    planning/PlanningGPUClockBuffer.cpp
    planning/PlanningMemoryBandwidthMeasurement.cpp
    planning/PlanningStorageReadMeasurement.cpp
    planning/PlanningProjectionMeasurement.cpp
    planning/PlanningLocalTPMeasurement.cpp
    planning/PlanningInterconnectCostMatrix.cpp
    planning/PlanningPCIeCommunicationCost.cpp
    planning/PlanningCPUExpertMeasurement.cpp
    planning/PlanningGPUExpertMeasurement.cpp
    planning/PlanningGPUCohortServiceMeasurement.cpp
    planning/PlanningModelSample.cpp
    planning/PlanningExpertSample.cpp
    planning/PlanningMatrixSample.cpp
    planning/PlanningKernelServiceCatalog.cpp
    planning/PlanningCommunicationService.cpp
    planning/PlanningCommunicationCost.cpp
    planning/PlanningHostDeviceMeasurement.cpp
    planning/PlanningWeightServiceModel.cpp
    planning/PlanningRequestCostModel.cpp
    kernels/cpu/gemm/CPUWeightPreparationMemory.cpp
    kernels/cpu/gemm/CPUWeightPreparationGeometry.cpp
    kernels/cpu/gemm/CPUPreparedWeightWriter.cpp
    planning/PlanningMPITransferMeasurement.cpp
    planning/ExecutionRankMembership.cpp
    utils/MPIContext.cpp
    execution/mpi_orchestration/DeviceInventory.cpp
    # Execution plan builder (Phase 1 - Plan-to-Graph translation)
    execution/mpi_orchestration/ExecutionPlanBuilder.cpp
    # Pipeline parallel graph builder (Phase 3 - PP stage insertion)
    execution/local_execution/graph/PipelineParallelGraphBuilder.cpp
    # Inference dispatch (InferenceRunner decouples pipeline vs graph paths)
    execution/factory/InferenceRunnerFactory.cpp
    # App-level components (extracted from Main.cpp)
    app/AppLifecycle.cpp
    app/SubcommandRouter.cpp
    app/Splash.cpp
    app/StartupBanner.cpp
    app/BenchmarkSession.cpp
    app/InferenceRunnerAdapter.cpp
    app/ChatTemplateResolver.cpp
    app/MPIBootstrapPhase.cpp
    app/MPIShutdown.cpp
    collective/NativeCPUCollectiveProgram.cpp
    app/MPIProcessSession.cpp
    app/RuntimeInitPhase.cpp
    app/PromptImageEncoderFactory.cpp
    # Subcommands
    app/commands/CommandMPI.cpp
    app/commands/BenchmarkCommand.cpp
    app/commands/LegacyCommand.cpp
    app/commands/DescribeCommand.cpp
    app/commands/OneshotCommand.cpp
    app/commands/ServeCommand.cpp
    app/commands/PlanCommand.cpp
    # Execution modes (used by LegacyCommand)
    app/modes/InteractiveChatMode.cpp
    app/modes/SingleShotChatMode.cpp
    app/modes/BenchmarkMode.cpp
    app/modes/ServerMode.cpp
    app/modes/ChatCompletionHandler.cpp
    app/modes/HttpRuntimeStats.cpp
    app/modes/HttpProcessStats.cpp
    app/modes/HttpPrefixCacheStats.cpp
    app/modes/CompletionMode.cpp
    app/modes/LocalRequests.cpp
    loaders/DrafterDirectory.cpp
    loaders/ModelLoader.cpp
    loaders/ImmutableRowFileReader.cpp
    loaders/ModelFileScatter.cpp
    loaders/ImmutableRowTable.cpp
    loaders/CpuAdaptiveImmutableRowCache.cpp
    loaders/HostImmutableRowProvider.cpp
    loaders/ImmutableRowTablePolicy.cpp
    loaders/ImmutableRowTableExtent.cpp
    loaders/ImmutableRowTableLayoutGeometry.cpp
    loaders/ResolvedImmutableRowTablePlacement.cpp
    loaders/ResidentImmutableRowTable.cpp
    loaders/ModelContext.cpp
    models/ModelGenerationPolicy.cpp
    loaders/ModelContextConfig.cpp
    loaders/WeightManager.cpp
    loaders/WeightManagerPreloadAndShard.cpp
    loaders/PreparedOverlaySourceRetirement.cpp
    loaders/WeightSlicer.cpp
    loaders/WeightPlacementMap.cpp
    loaders/DeviceOrchestrator.cpp
    loaders/LayerWeightStreamer.cpp
    loaders/WeightStreamerFactory.cpp
    loaders/PreparedWeightIdentityContract.cpp
    loaders/PreparedWeightStore.cpp
    loaders/WeightLoadProgressAggregator.cpp
    loaders/WeightLifecycleTrace.cpp
    loaders/WeightPlan.cpp
    loaders/WeightIdentity.cpp
    loaders/WeightMetadataRegistry.cpp
    loaders/ExpertGemmRegistry.cpp
    # Partial weight loader (Phase 3 - PP partial weight loading)
    loaders/PartialWeightLoader.cpp
    # GPU weight loading pipeline (Phase 1 - Foundation)
    loaders/gpu_pipeline/WeightVRAMPool.cpp
    loaders/gpu_pipeline/PinnedRingBuffer.cpp
    loaders/gpu_pipeline/LoadOrchestrator.cpp
    loaders/gpu_pipeline/DeviceLoadPipeline.cpp
    # Layer device placement (Phase 2 - multi-device graph building)
    execution/local_execution/device/LayerDevicePlacement.cpp
    # Model registrations and neutral graph/config services
    models/GraphTypes.cpp
    models/GraphConfigBuilderRegistry.cpp
    models/common/MoERoutedFFNService.cpp
    models/common/MoERoutedFFNServiceFFN.cpp
    models/common/MoERoutedFFNServiceOverlay.cpp
    models/common/ParticipantGraphCore.cpp
    models/common/ParticipantGraphCoreCollectives.cpp
    models/common/ParticipantGraphCoreForward.cpp
    models/common/RankPlanGraphConfigProjector.cpp
    models/common/RoutedExpertActivation.cpp
    models/ModelRegistrations.cpp
    # Internal pre-contraction IR base classes inherited by Qwen4ExpGraph (not registered as serving models).
    models/qwen/QwenGraphBase.cpp
    models/qwen/QwenGraphBaseResidual.cpp
    models/qwen/QwenStandardGraphConfigBuilder.cpp
    models/qwen/Qwen2BufferSpec.cpp
    models/qwen35/Qwen35Graph.cpp
    models/qwen35/Qwen35GraphConfigBuilder.cpp
    models/qwen35moe/Qwen35MoEGraph.cpp
    models/qwen35moe/Qwen35MoEGraphConfigBuilder.cpp
    # Qwen3.8 Flash Next: authenticated geometry and native residual/PLE primitives.
    models/qwen4exp/Qwen4ExpConfig.cpp
    # NemoChonk (Mistral 5 Nano/Flash) architecture metadata, sidecar manifest, graph, stages, and CPU megakernels.
    models/nemochonk/NemoChonkConfig.cpp
    models/nemochonk/NemoChonkSidecarManifest.cpp
    models/nemochonk/NemoChonkBufferLayout.cpp
    models/nemochonk/NemoChonkGraphConfigBuilder.cpp
    models/nemochonk/NemoChonkGraph.cpp
    execution/compute_stages/stages/nemochonk/NemoChonkMegakernelStages.cpp
    kernels/cpu/nemochonk/CPUNemoChonkMegakernels.cpp
    models/qwen4exp/Qwen4ExpSidecarManifest.cpp
    models/qwen4exp/Qwen4ExpGraph.cpp
    models/qwen4exp/Qwen4ExpFixedHeadShards.cpp
    models/qwen4exp/Qwen4ExpReplicatedPLECohort.cpp
    models/qwen4exp/Qwen4ExpReplicatedPLEPrefixOrigin.cpp
    models/qwen4exp/Qwen4ExpPredictorGraph.cpp
    models/qwen4exp/Qwen4ExpGraphConfigBuilder.cpp
    models/qwen4exp/Qwen4ExpBufferLayout.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPLEBuilder.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpFixedHeadLookupStage.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPLERetainedStage.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpBranchConcatStage.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorResidualBinding.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorProjectionLayout.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorGlobalBindings.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorBuilder.cpp
    execution/compute_stages/stages/qwen4exp/PooledSparseAttentionStage.cpp
    execution/compute_stages/stages/qwen4exp/ServingRowHistoryStage.cpp
    execution/compute_stages/stages/qwen4exp/QwenSparseAttentionStage.cpp
    execution/compute_stages/stages/qwen4exp/ImmutableLookupStage.cpp
    execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.cpp
    execution/qwen4exp/ImmutableLookupProtocol.cpp
    execution/qwen4exp/ImmutableLookupService.cpp
    execution/qwen4exp/ImmutableLookupExecutionBoundary.cpp
    execution/qwen4exp/Qwen4ExpAuxiliaryState.cpp
    execution/qwen4exp/ImmutableVerifierPrior.cpp
    execution/prefix_cache/PrefixAuxiliaryStateIO.cpp
    kernels/qwen4exp/QwenSparseReplay.cpp
    kernels/qwen4exp/Qwen4ExpStateIO.cpp
    kernels/qwen4exp/Qwen4ExpPLERetained.cpp
    kernels/qwen4exp/Qwen4ExpBranchConcat.cpp
    kernels/qwen4exp/Qwen4ExpPLERetainedDispatch.cpp
    kernels/qwen4exp/Qwen4ExpKernels.cpp
    kernels/common/DiagnosticSnapshotCopy.cpp
    kernels/cpu/qwen4exp/CPUQwen4ExpKernels.cpp
    kernels/deepseek4/DeepSeekV4Kernels.cpp
    kernels/cpu/deepseek4/CPUDeepSeekV4Kernels.cpp
    kernels/cpu/deepseek4/CPUDeepSeekV4GroupedFast.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4VerifierBankStage.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeOutputLowering.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeIngressLowering.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4ROCmLowering.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4NativeAttentionLowering.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4PostAttentionLowering.cpp
    execution/compute_stages/stages/deepseek4/DeepSeekV4VerifierPreSumLowering.cpp
    models/deepseek4/DeepSeekV4Config.cpp
    kernels/cpu/deepseek41/CPUDeepSeekV41Kernels.cpp
    kernels/deepseek41/DeepSeekV41EngramExchange.cpp
    kernels/deepseek41/DeepSeekV41GridAdmission.cpp
    models/deepseek41/DeepSeekV41Config.cpp
    models/deepseek41/DeepSeekV41GraphConfigBuilder.cpp
    models/deepseek41/DeepSeekV41MemoryGeometry.cpp
    models/deepseek41/DeepSeekV41TensorParallel.cpp
    models/deepseek41/DeepSeekV41BufferLayout.cpp
    models/deepseek41/DeepSeekV41AuxiliaryState.cpp
    models/deepseek41/DeepSeekV41EngramLookup.cpp
    models/deepseek41/DeepSeekV41ImagePreprocess.cpp
    models/deepseek41/DeepSeekV41PromptImages.cpp
    models/deepseek41/DeepSeekV41Graph.cpp
    kernels/cpu/deepseek41/CPUDeepSeekV41PreAttention.cpp
    execution/compute_stages/stages/deepseek41/DeepSeekV41StageOperands.cpp
    execution/compute_stages/stages/deepseek41/DeepSeekV41PreAttentionStage.cpp
    execution/compute_stages/stages/deepseek41/DeepSeekV41StreamStage.cpp
    execution/compute_stages/stages/deepseek41/DeepSeekV41GridStage.cpp
    execution/compute_stages/stages/deepseek41/DeepSeekV41EngramExchangeStage.cpp
    execution/compute_stages/stages/deepseek41/DeepSeekV41SequenceFrontierStage.cpp
    models/deepseek4/DeepSeekV4DrafterManifest.cpp
    models/deepseek4/DeepSeekV4DSparkCUDADraftLayer.cpp
    models/deepseek4/DeepSeekV4DrafterHalfLoad.cpp
    models/deepseek4/DeepSeekV4DrafterWeightPlan.cpp
    models/deepseek4/DeepSeekV4PreparedDrafter.cpp
    models/deepseek4/DeepSeekV4DSparkCommittedContextGraph.cpp
    models/deepseek4/DeepSeekV4CUDACommittedProjection.cpp
    models/deepseek4/DeepSeekV4DSparkCUDACommittedContext.cpp
    models/deepseek4/DeepSeekV4DSparkCUDADraftIngress.cpp
    models/deepseek4/DeepSeekV4DSparkCUDABlockAttention.cpp
    models/deepseek4/DeepSeekV4DSparkCUDAQKVWave.cpp
    models/deepseek4/DeepSeekV4DSparkCUDADraftPost.cpp
    models/deepseek4/DeepSeekV4DSparkCUDADraftGraph.cpp
    models/deepseek4/DeepSeekV4DSparkCUDAMarkovStage.cpp
    models/deepseek4/DeepSeekV4DSparkCPUTargetCapture.cpp
    models/deepseek4/DeepSeekV4DSparkCPUExactTarget.cpp
    models/deepseek4/DeepSeekV4DSparkCPUAcceptedState.cpp
    models/deepseek4/DeepSeekV4DSparkCPUTargetSampler.cpp
    models/deepseek4/DeepSeekV4DSparkCPUCanonicalStorage.cpp
    models/deepseek4/DeepSeekV4DSparkCPUColdExecutionRequirements.cpp
    models/deepseek4/DeepSeekV4SpeculativeAdmission.cpp
    models/deepseek4/DeepSeekV4DSparkCPUGeneration.cpp
    models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.cpp
    models/deepseek4/DeepSeekV4NextNCUDAGraph.cpp
    models/deepseek4/DeepSeekV4DSparkCPUWorkspace.cpp
    models/deepseek4/DeepSeekV4DSparkDraftAttentionGraph.cpp
    models/deepseek4/DeepSeekV4DSparkDraftFFNGraph.cpp
    models/deepseek4/DeepSeekV4DSparkCPUProposalGraph.cpp
    models/deepseek4/DeepSeekV4NextNCPUGraph.cpp
    models/deepseek4/DeepSeekV4VerifierBankPublicationStage.cpp
    models/deepseek4/DeepSeekV4VerifierUndoStage.cpp
    models/deepseek4/DeepSeekV4ImagePreprocess.cpp
    models/deepseek4/DeepSeekV4VisionEncoder.cpp
    models/deepseek4/DeepSeekV4DeviceVisionTower.cpp
    models/deepseek4/DeepSeekV4PromptImages.cpp
    models/deepseek4/DeepSeekV4GraphConfigBuilder.cpp
    models/deepseek4/DeepSeekV4BufferLayout.cpp
    models/deepseek4/DeepSeekV4ServingSeats.cpp
    models/deepseek4/DeepSeekV4ServingRows.cpp
    models/deepseek4/DeepSeekV4TensorParallelGeometry.cpp
    models/deepseek4/DeepSeekV4Hyperconnection.cpp
    models/deepseek4/DeepSeekV4Graph.cpp
    models/deepseek4/DeepSeekV4AuxiliaryState.cpp
    models/nemochonk/NemoChonkAuxiliaryState.cpp
    models/nemochonk/NemoChonkStageResidency.cpp
    kernels/cpu/qwen4exp/CPUImmutableLookupKernels.cpp
    kernels/qwen4exp/ImmutableFixedHeadLookupKernels.cpp
    kernels/qwen4exp/QwenSparseAttention.cpp
    kernels/cpu/attention/CPUQwenSparseAttention.cpp
    kernels/cpu/attention/CPUTiledAttentionAMX.cpp
    tensors/PreparedCPUWeightTensor.cpp
    tensors/TensorBase.cpp
    tensors/FP32Tensor.cpp
    tensors/FP32ArenaReshape.cpp
    tensors/FP16Tensor.cpp
    tensors/BF16Tensor.cpp
    tensors/INT32Tensor.cpp
    tensors/INT8Tensor.cpp
    tensors/TensorFactory.cpp
    tensors/GPUTensorVerification.cpp
    tensors/IQ4_NLTensor.cpp
    tensors/MXFP4Tensor.cpp
    # Simple quantization formats (Q8_0, Q8_1, Q16_1, Q4_0, Q4_1, Q5_0, Q5_1)
    tensors/Q8_0Tensor.cpp
    tensors/Q8_1Tensor.cpp
    tensors/Q16_1Tensor.cpp
    tensors/Q4_0Tensor.cpp
    tensors/Q2_0Tensor.cpp
    tensors/Q4_1Tensor.cpp
    tensors/Q5_0Tensor.cpp
    tensors/Q5_1Tensor.cpp
    # K-quant formats (Q6_K, Q2_K, Q5_K, Q3_K, Q4_K, Q8_K)
    tensors/Q6_KTensor.cpp
    tensors/Q2_KTensor.cpp
    tensors/Q5_KTensor.cpp
    tensors/Q3_KTensor.cpp
    tensors/Q4_KTensor.cpp
    tensors/Q8_KTensor.cpp
    # IQ formats (IQ4_XS, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_S, IQ1_M)
    tensors/IQ4_XSTensor.cpp
    tensors/IQ2_XXSTensor.cpp
    tensors/IQ2_XSTensor.cpp
    tensors/IQ3_XXSTensor.cpp
    tensors/IQ2_STensor.cpp
    tensors/IQ3_STensor.cpp
    tensors/IQ1_STensor.cpp
    tensors/IQ1_MTensor.cpp
    # TurboQuant KV cache tensors
    tensors/TQ4Tensor.cpp
    tensors/TQ8Tensor.cpp
    tensors/AttentionKeyQ8Tensor.cpp
    # KV Cache implementation (moved from tensors/)
    kernels/cpu/CPURingKVCache.cpp
    # Vectorized primitives (ported from V1)
    kernels/cpu/primitives/RoPEPrimitives.cpp
    kernels/cpu/primitives/RoPEPrimitivesQ16.cpp
    kernels/cpu/primitives/RMSNormPrimitives.cpp
    kernels/cpu/primitives/SwiGLUPrimitives.cpp
    kernels/cpu/primitives/VectorPrimitives.cpp
    kernels/cpu/primitives/Q16HeadNormalization.cpp
    kernels/cpu/sampling/CPUSamplerPrimitives.cpp
    # CPU GEMM kernels and auto-tuning infrastructure
    # NOTE: Legacy GEMM implementations (v1/v2/v3) removed - only gemm (OneDNN) remains
    # All old GEMM kernels removed: GemmAutoTuner, SmartGemmSearch, QuantizedGemm,
    # BF16PackedGemm, FP16PackedGemm, Q8_1GemmKernelInit, VNNIGemmKernelInit
    kernels/cpu/ops/CPURoPEKernelT.cpp     # Typed RoPE with fused precision conversion (FP32/BF16/FP16/Q8_1)
    kernels/cpu/ops/CPURMSNormKernelT.cpp  # Typed RMSNorm with fused precision conversion (replaced CPURMSNormKernelT)
    kernels/cpu/ops/CPUSoftmaxKernelT.cpp  # Typed Softmax with native precision paths (FP32/BF16/FP16/Q8_1)
    kernels/cpu/ops/CPUSwiGLUKernelT.cpp   # Typed SwiGLU with native precision paths (FP32/BF16/FP16/Q8_1)
    kernels/cpu/ops/CPUEmbeddingKernelT.cpp    # Typed Embedding lookup with native precision paths (FP32/BF16/FP16/Q8_1)
    kernels/cpu/attention/CPUFlashAttentionKernelT.cpp # FlashAttention2-style tiled CPU attention (FP32 with fallbacks)
    # GDN kernel implementations (Gated Delta Net)
    kernels/cpu/gdn/CPUShortConvolution.cpp
    kernels/cpu/gdn/CPUGatedDeltaNet.cpp
    # MoE kernel implementations (routing, gather/scatter, SwiGLU fallback)
    kernels/IMoEKernel.cpp
    kernels/cpu/moe/CPUCanonicalRouteReducer.cpp
    kernels/cpu/moe/CPUCanonicalShardRouteRecords.cpp
    kernels/cpu/moe/CPUMoEKernel.cpp
    # Kernel dispatch factory (centralized device-aware kernel creation)
    kernels/KernelFactory.cpp
    kernels/KernelFactoryGPUWeights.cpp
    kernels/HybridKVCacheConfig.cpp
    kernels/common/PreparedEmbeddingWeights.cpp
    # Universal device kernel cache (hipBLAS, cuBLAS handles, etc.)
    kernels/DeviceKernelCache.cpp
    utils/BatchPaddingUtils.cpp
    utils/MPIBootstrap.cpp
    utils/NUMATopology.cpp
    utils/NodeTopology.cpp
    utils/MPITopology.cpp
    utils/NodeDetection.cpp
    utils/MPIStager.cpp
    utils/Tokenizer.cpp
    utils/Sampler.cpp
    utils/Sha256.cpp
    utils/ChatTemplate.cpp
    multimodal/ImageIO.cpp
    utils/DeepSeekV4ChatEncoding.cpp
    utils/DeepSeekV41ChatEncoding.cpp
    utils/DeepSeekV41ToolCallReader.cpp
    utils/PythonJson.cpp
    utils/ChatUI.cpp
    utils/ToolCallParser.cpp
    utils/PerfStatsCollector.cpp
    utils/BenchmarkRunner.cpp
    utils/BenchmarkCampaign.cpp
    # Collective communication infrastructure
    collective/DeviceGroup.cpp
    collective/BackendRouter.cpp
    collective/LocalTPCollectiveInventory.cpp
    collective/backends/HostBackend.cpp
    collective/backends/MPIBackend.cpp
    collective/backends/HeterogeneousBackend.cpp
    # NOTE: NCCLBackend.cpp is NOT here - it's in cuda_backend to isolate NCCL symbols
    # from RCCL. Both export the same symbols (ncclCommInitRank, etc.) and would conflict.
    # NOTE: RCCLBackend.cpp is NOT here - it's in rocm_backend to isolate RCCL symbols
    # from NCCL. Both export the same symbols (ncclCommInitRank, etc.) and would conflict.
    collective/backends/UPIBackend.cpp
    collective/backends/ShmemSpinBackend.cpp
    execution/local_execution/collective/CollectiveContext.cpp
    # NUMA-aware memory allocation
    memory/NUMAAllocator.cpp
    memory/FirstTouchBoundary.cpp
    # Buffer harmonization (Phase 1: BufferArena + CoherenceTracker)
    memory/BufferArena.cpp
    memory/CPUTensorStorageDeclaration.cpp
    memory/CPUGroupedMoEStorageBacking.cpp
    memory/GraphArenaStorageLayout.cpp
    memory/CoherenceTracker.cpp
    # LOCAL tensor parallelism (Phase 4: multi-device within single MPI rank)
    collective/LocalTPContext.cpp
    collective/DeviceCountedAllGather.cpp
    collective/LocalPPContext.cpp
    # GLOBAL tensor parallelism (cross-MPI-rank TP)
    collective/GlobalTPContext.cpp
    # TP context factory (Phase 3 Global TP Unified Interface)
    collective/TPContextFactory.cpp
    collective/PPStage.cpp
    loaders/LocalTPWeightSharder.cpp
    # TP allreduce stage (Phase 4: supports both LOCAL and GLOBAL TP)
    execution/compute_stages/stages/TPAllreduceStage.cpp
    execution/compute_stages/stages/TPLocalReduceOverlap.cpp
    execution/compute_stages/stages/LocalPPTransferStage.cpp
    # Global Pipeline Parallelism topology and planning
    execution/global_pp/GlobalPPTopology.cpp
    execution/global_pp/GlobalPPRankPlanBuilder.cpp
    # GlobalOrchestrator (Phase 1: cross-machine MPI cluster inference)
    execution/global/GlobalOrchestrator.cpp
    # DomainCommunicatorRegistry (Phase 3: per-domain MPI communicator creation)
    execution/global/DomainCommunicatorRegistry.cpp
    # StageRunnerFactory (Phase 3: per-domain stage runner construction)
    execution/global/StageRunnerFactory.cpp
    # Parallelism tree (recursive PP/TP composition)
    execution/parallelism_tree/ParallelismTree.cpp
    execution/parallelism_tree/TransferSpec.cpp
    execution/parallelism_tree/CompoundShardInfo.cpp
    execution/parallelism_tree/HierarchicalCommBuilder.cpp
    execution/parallelism_tree/PipelineRunner.cpp
    execution/parallelism_tree/TreeToRunnerCompiler.cpp
    # Orchestration runner (Phase 5: end-to-end integration)
    execution/runner/RankInitializationLifecycle.cpp
    execution/runner/ModelContextRetirement.cpp
    execution/runner/ContinuationRequestGroup.cpp
    execution/runner/OrchestrationRunner.cpp
    execution/serving/ServingRanks.cpp
    execution/serving/ServingSession.cpp
    execution/serving/SingleRequestSession.cpp
    execution/serving/ServingMTPWindow.cpp
    execution/serving/CPUServingRecurrentStateBank.cpp
    execution/serving/GPUServingRecurrentStateBank.cpp
    execution/serving/GPUServingSeatStates.cpp
    execution/serving/GPUServingCodecTables.cpp
    execution/serving/GPUServingGeometry.cpp
    execution/serving/GPUServingPages.cpp
    execution/serving/GPUServingPooledTier.cpp # RAM and disk below a GPU serving session
    execution/serving/GPUServingSession.cpp
    execution/serving/CPUServingStateBank.cpp
    execution/serving/JoinedServingSeatState.cpp
    execution/serving/CPUServingMTPState.cpp
    execution/serving/PooledServingSlotOwner.cpp
    execution/serving/PooledRecurrentCheckpoints.cpp
    execution/runner/OrchestrationRunnerPrefillAndBatch.cpp
    execution/runner/OrchestrationRunnerMTP.cpp
    execution/runner/OrchestrationRunnerMTPHelpers.cpp
    execution/runner/OrchestrationRunnerOverlay.cpp
    execution/runner/OrchestrationRunnerRuntime.cpp
    execution/runner/MTPStochasticVerificationOwner.cpp
    execution/runner/OrchestrationRunnerFactory.cpp
    execution/global/NamedDomainGraphBuilder.cpp
    # Snapshot capture (Phase 2: extracted from DeviceGraphOrchestrator)
    snapshots/SnapshotCapture.cpp
    # Forward execution engine (Phase 3: extracted from DeviceGraphOrchestrator)
    execution/local_execution/engine/ForwardExecutionEngine.cpp
    execution/local_execution/engine/ForwardExecutionEngineDecodeCache.cpp
    execution/local_execution/engine/PrefillBucketUtils.cpp
    # Prefill graph cache (Phase 4: persistent prefill graph capture/replay)
    execution/local_execution/engine/PrefillGraphCache.cpp
    # NOTE: Legacy GEMM microkernel and instantiation systems removed (gemm v1/v2/v3)
    # GemmMicroKernelInit.cpp, Q8_1/VNNI instantiation sources - REMOVED
    # Vendored jinja template engine (from llama.cpp, MIT license)
    vendor/jinja/caps.cpp
    vendor/jinja/lexer.cpp
    vendor/jinja/parser.cpp
    vendor/jinja/runtime.cpp
    vendor/jinja/string.cpp
    vendor/jinja/value.cpp
)

# ---------------------------------------------------------------------------
# Embed model-specific Jinja chat templates
#
# Each (jinja file -> generated header) pair lives under jinja/<family>/<ver>/.
# The generator script `cmake/EmbedJinjaTemplate.cmake` reads the .jinja file
# and wraps its contents in a C++ raw-string literal. Generated headers land
# in ${CMAKE_CURRENT_BINARY_DIR}/generated/jinja_templates/ so we add that to
# the include path.
# ---------------------------------------------------------------------------
set(LLAMINAR2_JINJA_EMBED_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/EmbedJinjaTemplate.cmake")
set(LLAMINAR2_JINJA_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/jinja_templates")
file(MAKE_DIRECTORY "${LLAMINAR2_JINJA_GEN_DIR}")

function(llaminar2_embed_jinja_template)
    cmake_parse_arguments(ARG "" "INPUT;OUTPUT;NAMESPACE;SYMBOL;SOURCE_URL;LICENSE" "" ${ARGN})
    if(NOT ARG_INPUT OR NOT ARG_OUTPUT OR NOT ARG_NAMESPACE OR NOT ARG_SYMBOL)
        message(FATAL_ERROR "llaminar2_embed_jinja_template: INPUT, OUTPUT, NAMESPACE, SYMBOL required")
    endif()
    if(NOT ARG_SOURCE_URL)
        set(ARG_SOURCE_URL "(not provided)")
    endif()
    if(NOT ARG_LICENSE)
        set(ARG_LICENSE "(not provided)")
    endif()
    add_custom_command(
        OUTPUT "${ARG_OUTPUT}"
        COMMAND ${CMAKE_COMMAND}
            -DJINJA_INPUT=${ARG_INPUT}
            -DHEADER_OUTPUT=${ARG_OUTPUT}
            -DNAMESPACE=${ARG_NAMESPACE}
            -DSYMBOL=${ARG_SYMBOL}
            -DSOURCE_URL=${ARG_SOURCE_URL}
            -DLICENSE=${ARG_LICENSE}
            -P "${LLAMINAR2_JINJA_EMBED_SCRIPT}"
        DEPENDS "${ARG_INPUT}" "${LLAMINAR2_JINJA_EMBED_SCRIPT}"
        COMMENT "Embedding Jinja template: ${ARG_INPUT}"
        VERBATIM
    )
endfunction()

# --- Qwen 3.5 community chat template (MIT) --------------------------------
set(QWEN35_JINJA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../jinja/qwen/qwen35/template.jinja")
set(QWEN35_JINJA_HDR "${LLAMINAR2_JINJA_GEN_DIR}/qwen/qwen35/Qwen35ChatTemplate.generated.h")
llaminar2_embed_jinja_template(
    INPUT       "${QWEN35_JINJA_SRC}"
    OUTPUT      "${QWEN35_JINJA_HDR}"
    NAMESPACE   "llaminar2::qwen35"
    SYMBOL      "kCommunityChatTemplate"
    SOURCE_URL  "https://huggingface.co/froggeric/Qwen3.5-35B-A3B-Uncensored-FernflowerAI-MLX-8bit/resolve/main/chat_template.jinja"
    LICENSE     "MIT"
)
# Keep template header generation in an independent zero-dependency custom target
# so CMake's Ninja generator does not attach llaminar2_core's link dependencies
# (libcuda_backend.a, librocm_backend.a) as order-only prerequisites of the header
# and serialize all C++ object compilation behind GPU backend builds.
add_custom_target(llaminar2_jinja_templates DEPENDS "${QWEN35_JINJA_HDR}")
add_dependencies(llaminar2_core llaminar2_jinja_templates)
target_include_directories(llaminar2_core PRIVATE "${LLAMINAR2_JINJA_GEN_DIR}")

target_include_directories(llaminar2_core PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Public request/statistics headers expose nlohmann::json. Consumers, including
# the image-bound native evidence decoder, inherit that header dependency from
# the core; test-directory include paths must not supply it accidentally.
target_include_directories(llaminar2_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../external/vendor
)
# The HTTP listener implementation alone uses cpp-httplib.
target_include_directories(llaminar2_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../external/vendor/cpp-httplib
)

# Enable pipeline snapshot capture (for parity testing and debugging)
# - Debug builds: Always enabled (development/debugging)
# - Integration builds: Always enabled (Release + debug symbols + snapshots)
# - Release builds: Disabled by default (performance), enable with -DENABLE_SNAPSHOTS=ON
# GPU opaque allowances use typed runtime/geometry classes, not application source fingerprints.
if(CMAKE_BUILD_TYPE MATCHES "Debug")
    target_compile_definitions(llaminar2_core PUBLIC ENABLE_PIPELINE_SNAPSHOTS)
    message(STATUS "V2: Pipeline snapshot capture enabled (Debug build)")
elseif(CMAKE_BUILD_TYPE MATCHES "Integration")
    target_compile_definitions(llaminar2_core PUBLIC ENABLE_PIPELINE_SNAPSHOTS)
    message(STATUS "V2: Pipeline snapshot capture enabled (Integration build - optimized with debug symbols and snapshots)")
else()
    option(ENABLE_SNAPSHOTS "Enable pipeline snapshot capture" OFF)
    if(ENABLE_SNAPSHOTS)
        target_compile_definitions(llaminar2_core PUBLIC ENABLE_PIPELINE_SNAPSHOTS)
        message(STATUS "V2: Pipeline snapshot capture enabled (explicit option)")
    else()
        message(STATUS "V2: Pipeline snapshot capture disabled (Release build, use -DENABLE_SNAPSHOTS=ON to enable)")
    endif()
endif()

# Attention input dumping for debugging
if(DUMP_ATTENTION_INPUTS)
    target_compile_definitions(llaminar2_core PUBLIC LLAMINAR_DUMP_ATTENTION_INPUTS)
    message(STATUS "V2: Attention input dumping ENABLED (will dump Q/K/V/mask to disk)")
endif()

# Compile features - C++23 for std::stacktrace (transfer diagnostics) and C++20 features
target_compile_features(llaminar2_core PUBLIC cxx_std_23)

# C++23 stacktrace library support
# GCC 13+ supports stacktrace with -lstdc++_libbacktrace, BUT when ROCm is enabled
# the linker is clang++ which can't link against this GCC-specific library.
# Therefore we disable stacktrace when ROCm is enabled.
if(HAVE_ROCM)
    message(STATUS "V2: C++23 stacktrace DISABLED (ROCm uses clang++ linker, incompatible with stdc++_libbacktrace)")
    target_compile_definitions(llaminar2_core PUBLIC LLAMINAR_DISABLE_STACKTRACE)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    # Check if the library exists
    find_library(STDCXX_LIBBACKTRACE stdc++_libbacktrace)
    if(STDCXX_LIBBACKTRACE)
        message(STATUS "V2: Found stdc++_libbacktrace for C++23 stacktrace support")
        target_link_libraries(llaminar2_core PUBLIC ${STDCXX_LIBBACKTRACE})
    else()
        message(STATUS "V2: stdc++_libbacktrace not found - stacktrace disabled")
        target_compile_definitions(llaminar2_core PUBLIC LLAMINAR_DISABLE_STACKTRACE)
    endif()
else()
    message(STATUS "V2: C++23 stacktrace disabled (requires GCC 13+)")
    target_compile_definitions(llaminar2_core PUBLIC LLAMINAR_DISABLE_STACKTRACE)
endif()

# Required dependencies
target_include_directories(llaminar2_core PUBLIC ${NUMA_INCLUDE_DIR})
target_link_libraries(llaminar2_core PRIVATE llaminar2_text_pre_tokenizer PkgConfig::LLAMINAR_CPU_PLACEMENT_HWLOC
    llaminar2_native_partition_plan)

target_link_libraries(llaminar2_core PUBLIC
    llaminar2_base_utils
    MPI::MPI_CXX
    OpenMP::OpenMP_CXX
    OpenSSL::Crypto
    ${NUMA_LIBRARY}
    ftxui::screen
    ftxui::dom
    ftxui::component
    fort
)

# OneDNN for INT8 GEMM acceleration
if(USE_ONEDNN AND ONEDNN_FOUND)
    target_include_directories(llaminar2_core PUBLIC ${ONEDNN_INCLUDE_DIR})
    target_link_libraries(llaminar2_core PUBLIC ${ONEDNN_LIB})
    message(STATUS "V2: Linked OneDNN library for INT8 GEMM")
endif()

# BLAS libraries are linked above in the backend selection section

# =============================================================================
# Link GPU Backend Libraries (Phase 3)
# =============================================================================
if(UNIX AND NOT APPLE)
    # The disk tier of the prefix cache recognises its files by the build ID of
    # the module that holds the core: the shared library, or with a static core
    # the program. Not every compiler asks the linker for one by default.
    target_link_options(llaminar2_core PUBLIC "LINKER:--build-id=sha1")
endif()

if((HAVE_CUDA OR HAVE_ROCM) AND LLAMINAR_SHARED_CORE AND UNIX AND NOT APPLE)
    set(LLAMINAR_FATBIN_LAYOUT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/llaminar-fatbin-layout.lds")
    target_link_options(llaminar2_core PRIVATE "LINKER:-T,${LLAMINAR_FATBIN_LAYOUT_SCRIPT}")
    set_property(TARGET llaminar2_core APPEND PROPERTY LINK_DEPENDS "${LLAMINAR_FATBIN_LAYOUT_SCRIPT}")
    message(STATUS "V2: Placing CUDA/ROCm fatbin sections after .bss via ${LLAMINAR_FATBIN_LAYOUT_SCRIPT}")
endif()

if(HAVE_CUDA)
    # CUTLASS 3.6 first provides CuTe's SM90::GMMA layouts and MMA types.
    # This requirement is specific to the split objects, not generic CUTLASS GEMM.
    set(_dsv4_cutlass_minimum "3.6.0")
    set(_dsv4_cutlass_version "unknown")
    if(LLAMINAR_HAVE_CUTLASS)
        set(_cutlass_version_header "${CUTLASS_DIR}/include/cutlass/version.h")
        if(EXISTS "${_cutlass_version_header}")
            file(STRINGS "${_cutlass_version_header}" _cutlass_version_lines
                REGEX "^[ \t]*#[ \t]*define[ \t]+CUTLASS_(MAJOR|MINOR|PATCH)[ \t]+[0-9]+")
            set(_cutlass_version_parts "")
            foreach(_part IN ITEMS MAJOR MINOR PATCH)
                if("${_cutlass_version_lines}" MATCHES "CUTLASS_${_part}[ \t]+([0-9]+)([ \t;]|$)")
                    list(APPEND _cutlass_version_parts "${CMAKE_MATCH_1}")
                endif()
            endforeach()
            list(LENGTH _cutlass_version_parts _cutlass_version_part_count)
            if(_cutlass_version_part_count EQUAL 3)
                list(JOIN _cutlass_version_parts "." _dsv4_cutlass_version)
            endif()
        endif()
    endif()
    set(_dsv4_hopper_toolchain OFF)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0" AND
       NOT _dsv4_cutlass_version STREQUAL "unknown" AND
       _dsv4_cutlass_version VERSION_GREATER_EQUAL _dsv4_cutlass_minimum)
        set(_dsv4_hopper_toolchain ON)
    endif()
    # The published DeepSeek-V4 Hopper policy includes the sm_90a members. A
    # build that targets sm_90 must contain them; omitting them would ship a
    # binary that cannot serve DeepSeek-V4 on H100. Builds without an sm_90
    # target still configure, and DeepSeek-V4 admission rejects capability
    # 9.0 devices (also reached through PTX JIT) when the members are absent.
    # scripts/docker/install-cutlass.sh installs the pinned CUTLASS (>= 3.6).
    set(_dsv4_targets_hopper OFF)
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)90a?(-real|-virtual)?(;|$)" OR
       CMAKE_CUDA_ARCHITECTURES MATCHES "^all(-major)?$")
        set(_dsv4_targets_hopper ON)
    endif()
    if(NOT _dsv4_hopper_toolchain)
        if(NOT LLAMINAR_HAVE_CUTLASS)
            set(_dsv4_cutlass_found "no CUTLASS headers at CUTLASS_DIR=${CUTLASS_DIR}")
        else()
            set(_dsv4_cutlass_found "CUTLASS ${_dsv4_cutlass_version} at CUTLASS_DIR=${CUTLASS_DIR}")
        endif()
        if(_dsv4_targets_hopper)
            message(FATAL_ERROR
                "V2: CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} targets sm_90, which requires "
                "CUDA >= 13.0 and CUTLASS >= ${_dsv4_cutlass_minimum} for the DeepSeek-V4 sm_90a members; "
                "found CUDA ${CUDAToolkit_VERSION} and ${_dsv4_cutlass_found}. Point the CUTLASS_DIR environment "
                "variable at CUTLASS >= ${_dsv4_cutlass_minimum} (scripts/docker/install-cutlass.sh) and "
                "use CUDA 13, or remove 90 from the architecture list.")
        endif()
        message(STATUS "V2: DeepSeek-V4 sm_90a members not built (no sm_90 target; CUDA ${CUDAToolkit_VERSION}, "
            "${_dsv4_cutlass_found}); DeepSeek-V4 admission rejects capability 9.0 devices")
    elseif(NOT _dsv4_targets_hopper)
        message(STATUS "V2: DeepSeek-V4 sm_90a members not built (CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} "
            "does not target sm_90); DeepSeek-V4 admission rejects capability 9.0 devices")
    endif()

    # Only the owning TU needs this compile-time capability. Host lowering and
    # admission query that object; no CLI knob or non-Hopper JIT substitutes it.
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0" AND
        CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)90(-real)?(;|$)")
        set(LLAMINAR_DSV4_DECODED_SPARSE_COMPILED ON)
        set_property(SOURCE kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.cu APPEND PROPERTY
            COMPILE_DEFINITIONS LLAMINAR_CUDA_DSV4_DECODED_SPARSE=1)
    endif()

    # The object set is the authority for the build's arithmetic family. Export
    # the same fact to host admission and public fingerprint/test consumers.
    if(_dsv4_hopper_toolchain AND _dsv4_targets_hopper)
        add_library(cuda_deepseek4_hopper_output OBJECT
            kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplit.cu
            kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopper.cu
            kernels/cuda/deepseek4/CUDADeepSeekV4IndexerFP8.cu
            kernels/cuda/deepseek4/CUDADeepSeekV4GroupedBF16Post.cu)
        set_target_properties(cuda_deepseek4_hopper_output PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS OFF
            CUDA_ARCHITECTURES "90a-real"
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS ON
            POSITION_INDEPENDENT_CODE ON)
        target_include_directories(cuda_deepseek4_hopper_output PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${MPI_CXX_INCLUDE_DIRS} "${CUTLASS_DIR}/include")
        target_compile_options(cuda_deepseek4_hopper_output PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
        target_link_libraries(cuda_deepseek4_hopper_output PRIVATE CUDA::cudart)
        target_sources(cuda_backend PRIVATE $<TARGET_OBJECTS:cuda_deepseek4_hopper_output>)
        target_compile_definitions(cuda_deepseek4_hopper_output PRIVATE LLAMINAR_CUDA_DSV4_HOPPER_SPLIT=1)

        # Close only the cold ingress member at 90a. Mixing these device
        # relocations into the fleet link would either omit the 90a body or
        # change the ordinary shard images. Host admission imports one handle.
        add_library(cuda_deepseek4_hopper_ingress_general STATIC
            kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopperGeneral.cu)

        add_library(cuda_deepseek4_hopper_shared_fp8 OBJECT
            kernels/cuda/deepseek4/CUDADeepSeekV4DecodeSharedFP8Hopper.cu)
        set_target_properties(cuda_deepseek4_hopper_shared_fp8 PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON CUDA_ARCHITECTURES "90a-real"
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS ON
            POSITION_INDEPENDENT_CODE ON)
        target_include_directories(cuda_deepseek4_hopper_shared_fp8 PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${MPI_CXX_INCLUDE_DIRS} "${CUTLASS_DIR}/include")
        target_compile_options(cuda_deepseek4_hopper_shared_fp8 PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
        target_compile_definitions(cuda_deepseek4_hopper_shared_fp8 PRIVATE LLAMINAR_CUDA_DSV4_HOPPER_SPLIT=1)
        target_sources(cuda_backend PRIVATE $<TARGET_OBJECTS:cuda_deepseek4_hopper_shared_fp8>)

        # Non-RDC owner for grouped post-attention megakernels (zero extern device calls -> no C7509 wgmma serialization).
        add_library(cuda_deepseek4_hopper_grouped_post OBJECT
            kernels/cuda/deepseek4/CUDADeepSeekV4PostAttentionGroupedHopper.cu)
        set_target_properties(cuda_deepseek4_hopper_grouped_post PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF CUDA_ARCHITECTURES "90a-real"
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS ON
            POSITION_INDEPENDENT_CODE ON)
        target_include_directories(cuda_deepseek4_hopper_grouped_post PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${MPI_CXX_INCLUDE_DIRS} "${CUTLASS_DIR}/include")
        target_compile_options(cuda_deepseek4_hopper_grouped_post PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
        target_compile_definitions(cuda_deepseek4_hopper_grouped_post PRIVATE LLAMINAR_CUDA_DSV4_HOPPER_SPLIT=1)
        target_sources(cuda_backend PRIVATE $<TARGET_OBJECTS:cuda_deepseek4_hopper_grouped_post>)
        set(_dsv4_link "${REPO_ROOT}/cmake/LinkHopperFP8.py")
        set_property(TARGET cuda_backend PROPERTY RULE_LAUNCH_LINK "\"${Python3_EXECUTABLE}\" \"${_dsv4_link}\"")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_dsv4_link}")
        foreach(shard RANGE 0 7)
            target_sources(cuda_deepseek4_hopper_ingress_general PRIVATE
                kernels/cuda/gemm/CUDANativeQuantisedResidentLeaf${shard}.cu)
        endforeach()
        set_target_properties(cuda_deepseek4_hopper_ingress_general PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
            CUDA_ARCHITECTURES "90a-real"
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS ON
            POSITION_INDEPENDENT_CODE ON)
        target_include_directories(cuda_deepseek4_hopper_ingress_general PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${MPI_CXX_INCLUDE_DIRS} "${CUTLASS_DIR}/include")
        target_compile_options(cuda_deepseek4_hopper_ingress_general PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
        target_compile_definitions(cuda_deepseek4_hopper_ingress_general PRIVATE LLAMINAR_CUDA_DSV4_HOPPER_SPLIT=1)
        target_link_libraries(cuda_deepseek4_hopper_ingress_general PRIVATE CUDA::cudart)
        target_link_libraries(cuda_backend PRIVATE cuda_deepseek4_hopper_ingress_general)

        target_compile_definitions(cuda_backend PRIVATE LLAMINAR_CUDA_DSV4_HOPPER_SPLIT=1)
        target_compile_definitions(llaminar2_core PUBLIC LLAMINAR_CUDA_DSV4_HOPPER_SPLIT=1)
        if(LLAMINAR_DSV4_DECODED_SPARSE_COMPILED)
            # The decoded member replaces its three-term Q/P policy; there is
            # no runtime knob. The same build fact is visible to prefix lookup.
            set_property(SOURCE
                kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.cu
                kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.cu APPEND PROPERTY
                COMPILE_DEFINITIONS LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16=1)
            set_property(SOURCE kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopper.cu
                kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopperGeneral.cu APPEND PROPERTY
                COMPILE_DEFINITIONS LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16=1)
            set(LLAMINAR_DSV4_DECODED_SPARSE_RN_BF16_COMPILED ON)
        endif()
    endif()
    if(LLAMINAR_SHARED_CORE)
        target_link_libraries(llaminar2_core PRIVATE
            -Wl,--whole-archive cuda_backend -Wl,--no-whole-archive
        )
    else()
        target_link_libraries(llaminar2_core PUBLIC cuda_backend)
    endif()
    
    # Add CUDA kernel C++ adapter files (compiled with C++ compiler, NOT nvcc)
    # These implement ITensorGemm interface and can include MPI headers
    # NOTE: CUDARingKVCacheTensorAdapter.cpp moved to cuda_backend to satisfy
    # template instantiation dependencies from CUDARingKVCache.cu
    target_sources(llaminar2_core PRIVATE
        kernels/cuda/gemm/CUDAFloatingPointGemmKernel.cpp
        kernels/cuda/gemm/CUDAWeightPacker.cpp
        kernels/cuda/gemm/CUDAQuantisedGemmKernel.cpp
        kernels/cuda/ops/CUDAOpsKernels.cpp           # RMSNorm, SwiGLU, RoPE, Embedding ITensor implementations
        kernels/cuda/paged/CUDAPagedBodyRecorder.cpp  # Append and attention of one captured serving body
        execution/compute_stages/stages/qwen4exp/CUDAPagedSparseAttentionStage.cpp # Paged CUDA QSA stage
        execution/compute_stages/stages/qwen4exp/CUDAServingPLEStage.cpp # Paged CUDA PLE hash/conv/history stages
        execution/serving/CUDAServingWindowDevice.cpp # Memory, capture and launch of a serving window
        execution/serving/CUDAServingWindowGroup.cpp  # The windows of several cards as one
        kernels/cuda/attention/CUDAFlashAttentionKernelT.cpp  # Flash Attention ITensor implementation
        kernels/cuda/moe/CUDAMoEKernel.cpp            # MoE kernel adapter (lifecycle, IQ tables, router gate cache)
        kernels/cuda/moe/CUDAMoEKernelRouting.cpp     # MoE kernel adapter (routing, rebalance, grouping, descriptors)
        kernels/cuda/moe/CUDAMoEKernelExecution.cpp   # MoE kernel adapter (grouped decode/prefill, floating, retained HC/FFN)
    )
    
    message(STATUS "V2: Linked CUDA backend library")
endif()

if(HAVE_ROCM)
    if(LLAMINAR_SHARED_CORE)
        target_link_libraries(llaminar2_core PRIVATE
            -Wl,--whole-archive rocm_backend -Wl,--no-whole-archive
        )
    else()
        target_link_libraries(llaminar2_core PUBLIC rocm_backend)
    endif()
    
    # Add ROCm kernel C++ adapter files (compiled with C++ compiler, NOT hipcc)
    # These implement ITensorGemm interface and can include MPI headers
    target_sources(llaminar2_core PRIVATE
        kernels/rocm/gemm/ROCmWeightPacker.cpp               # Weight packing utilities (native-quantised + INT8 conversion)
        kernels/rocm/gemm/ROCmFloatingPointGemmKernel.cpp
        kernels/rocm/gemm/ROCmQuantisedGemmKernel.cpp  # INT8/NativeQuantised GEMM lifecycle, conversion, verifier dispatch
        kernels/rocm/gemm/ROCmQuantisedGemmKernelDispatch.cpp # INT8/NativeQuantised GEMM single & fused-tensor dispatch
        kernels/rocm/gemm/HipBLASGemmKernel.cpp        # hipBLAS GEMM for FP32/FP16 (compiled with g++, linked with hipBLAS)
        kernels/rocm/attention/ROCmFlashAttentionKernelT.cpp  # Flash Attention ITensor implementation
        kernels/rocm/kvcache/ROCmRingKVCache.cpp              # Ring buffer KV cache implementation
        kernels/rocm/kvcache/ROCmRingKVCacheBase.cpp          # Shared base class for ring buffer KV caches
        kernels/rocm/kvcache/ROCmRingKVCacheFactory.cpp       # Factory for creating ROCm KV cache instances
        kernels/rocm/kvcache/ROCmHybridRingKVCacheFactory.cpp # Factory for creating ROCm Hybrid KV cache instances
        kernels/rocm/ops/ROCmSwiGLUKernelT.cpp                # SwiGLU ITensor implementation
        kernels/rocm/ops/ROCmRoPEKernelT.cpp                  # RoPE ITensor implementation
        kernels/rocm/ops/ROCmRMSNormKernelT.cpp               # RMSNorm ITensor implementation
        kernels/rocm/ops/ROCmEmbeddingKernelT.cpp             # Embedding ITensor implementation
        kernels/rocm/moe/ROCmMoEKernel.cpp                    # MoE kernel (core, policy, dispatch)
        kernels/rocm/moe/ROCmMoEKernelRouting.cpp             # MoE kernel (routing, topk, grouping, rebalance)
        kernels/rocm/moe/ROCmMoEKernelExecution.cpp           # MoE kernel (prefill/decode execution & overlay)
    )
    # Only this bridge consumes the compiled choice. Other stages call its
    # immutable function; flipping modes must not rebuild unrelated core TUs.
    if(LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS STREQUAL "four_worker_planes")
        set_property(SOURCE kernels/rocm/moe/ROCmMoEKernel.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS LLAMINAR_ROCM_MOE_M1_OWNER_PARTITION_PLANES=1)
    elseif(LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS STREQUAL "serial")
        set_property(SOURCE kernels/rocm/moe/ROCmMoEKernel.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS LLAMINAR_ROCM_MOE_M1_OWNER_PARTITION_PLANES=0)
    else()
        set_property(SOURCE kernels/rocm/moe/ROCmMoEKernel.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS LLAMINAR_ROCM_MOE_M1_OWNER_PARTITION_PLANES=2)
    endif()
    message(STATUS "V2: Compiled ROCm M1 owner partition policy: ${LLAMINAR_ROCM_MOE_M1_OWNER_PARTITIONS}")

    if(LLAMINAR_SHARED_CORE)
        target_include_directories(llaminar2_core PUBLIC
            ${ROCM_PATH}/include
            ${ROCM_PATH}/hip/include
            ${ROCM_PATH}/hipblas/include
            ${ROCM_PATH}/hipblaslt/include
        )
    endif()
    
    message(STATUS "V2: Linked ROCm backend library with hipBLAS GEMM")
endif()

if(HAVE_CUDA)
    target_compile_definitions(llaminar2_core PUBLIC HAVE_CUDA)
    if(LLAMINAR_HAVE_CUTLASS)
        target_compile_definitions(llaminar2_core PUBLIC HAVE_CUTLASS)
        target_include_directories(llaminar2_core PUBLIC "${CUTLASS_DIR}/include")
    endif()
    target_include_directories(llaminar2_core PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(llaminar2_core PUBLIC 
        CUDA::cudart 
        CUDA::cublas
        CUDA::cublasLt  # For fused GEMM+bias operations
    )
    message(STATUS "V2: Linked CUDA runtime, cuBLAS, and cuBLASLt")
    
    # NCCL is exclusively dlopened by cuda_backend; neither its global headers
    # nor a link dependency belong on llaminar2_core's public interface.
endif()

# =============================================================================
# Link ROCm backend if enabled
# =============================================================================
if(HAVE_ROCM)
    target_compile_definitions(llaminar2_core PUBLIC HAVE_ROCM __HIP_PLATFORM_AMD__=1)
    # Expose the cheap HIP host-runtime contract for consumers that include HIP
    # headers or call hipGetDeviceCount()/hipMemcpy() directly. The expensive
    # ROCm backend archive and device-symbol link remain consolidated in
    # rocm_backend and are folded into shared llaminar2_core once.
    target_link_libraries(llaminar2_core PUBLIC hip::host)
    message(STATUS "V2: ROCm host runtime exposed via llaminar2_core; backend archives remain folded once")
    
    # NOTE: RCCL is linked to rocm_backend (not llaminar2_core) to isolate symbols
    # from NCCL. Both libraries export the same symbols (ncclCommInitRank, etc.)
    # If HAVE_RCCL is set, rocm_backend already has RCCL linked via HAVE_RCCL check above
    if(HAVE_RCCL)
        target_compile_definitions(llaminar2_core PUBLIC HAVE_RCCL)
        target_include_directories(llaminar2_core PUBLIC ${RCCL_INCLUDE_DIR})
        # DO NOT link RCCL library here - it comes via rocm_backend to prevent symbol conflicts
        message(STATUS "V2: RCCL headers available (library linked via rocm_backend)")
    endif()
endif()

# The combined CUDA+HIP device images are referenced only through absolute
# 64-bit pointers (fatbin registration control structs), never through
# PC32-relative relocations, so the host linker may hoist them outside the
# host code<->data window. See cmake/CoreDeviceImageSections.ld; the
# post-link verifier prints the measured layout, the image segment flags
# and the host span, and fails on an executable image segment or a
# 1.9 GiB host span (cmake/CoreLinkLayout.py).
if(LLAMINAR_SHARED_CORE AND (HAVE_CUDA OR HAVE_ROCM))
    target_link_options(llaminar2_core PRIVATE
        "LINKER:-T,${REPO_ROOT}/cmake/CoreDeviceImageSections.ld")
    if(CMAKE_GENERATOR MATCHES "Ninja")
        set_property(TARGET llaminar2_core PROPERTY RULE_LAUNCH_LINK
            "\"${Python3_EXECUTABLE}\" \"${REPO_ROOT}/cmake/CoreLinkLayout.py\"")
    endif()
endif()

if(HAVE_VULKAN)
    target_compile_definitions(llaminar2_core PUBLIC HAVE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_link_libraries(llaminar2_core PUBLIC Vulkan::Vulkan)
endif()

# =============================================================================
# libmvec (GCC Vector Math Library for vectorized exp/log/sin/cos)
# =============================================================================
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # libmvec is part of glibc, link with -lmvec
    target_link_libraries(llaminar2_core PUBLIC mvec)
    message(STATUS "V2: Linked libmvec for vectorized math (exp, log, sin, cos)")
endif()

# =============================================================================
# OneDNN Configuration (INT8/BF16 optimization, replaces MKL)
# =============================================================================
# Link OneDNN if found
if(USE_ONEDNN AND ONEDNN_FOUND)
    target_include_directories(llaminar2_core PUBLIC ${ONEDNN_INCLUDE_DIR})
    target_link_libraries(llaminar2_core PUBLIC ${ONEDNN_LIB})
    message(STATUS "V2: Linked OneDNN for INT8/BF16 GEMM acceleration")
endif()

# MPI launch ownership is deliberately independent of model and device startup.
# The same small implementation owns production launcher and CTest lifetimes;
# its standalone frontend must never link the accelerator-bearing core.
find_package(Threads REQUIRED)
# The module extends the selected native MPI launch hook. Resolve both native
# libraries from that MPI closure, never an unrelated SDK or generic PATH.
set(LLAMINAR_NATIVE_MPI_LIBRARY_DIRS "")
foreach(LLAMINAR_MPI_LIBRARY IN LISTS MPI_CXX_LIBRARIES)
    if(IS_ABSOLUTE "${LLAMINAR_MPI_LIBRARY}")
        get_filename_component(LLAMINAR_MPI_LIBRARY_DIR "${LLAMINAR_MPI_LIBRARY}" DIRECTORY)
        get_filename_component(LLAMINAR_MPI_REAL_LIBRARY "${LLAMINAR_MPI_LIBRARY}" REALPATH)
        get_filename_component(LLAMINAR_MPI_REAL_LIBRARY_DIR "${LLAMINAR_MPI_REAL_LIBRARY}" DIRECTORY)
        list(APPEND LLAMINAR_NATIVE_MPI_LIBRARY_DIRS
            "${LLAMINAR_MPI_LIBRARY_DIR}" "${LLAMINAR_MPI_REAL_LIBRARY_DIR}")
    endif()
endforeach()
list(REMOVE_DUPLICATES LLAMINAR_NATIVE_MPI_LIBRARY_DIRS)
find_library(LLAMINAR_MPI_ORTE_LIBRARY NAMES open-rte
    PATHS ${LLAMINAR_NATIVE_MPI_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
find_library(LLAMINAR_MPI_OPAL_LIBRARY NAMES open-pal
    PATHS ${LLAMINAR_NATIVE_MPI_LIBRARY_DIRS} NO_DEFAULT_PATH REQUIRED)
# ORTE internal atomics belong to the genuine C adapter; C++ retains the
# single typed owned-environment policy through a narrow C ABI.
add_library(llaminar_mpi_schizo MODULE
    utils/NativeMPISessionSchizo.cpp utils/NativeMPISessionSchizoAdapter.c)
target_compile_features(llaminar_mpi_schizo PRIVATE c_std_11 cxx_std_17)
target_include_directories(llaminar_mpi_schizo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${MPI_CXX_INCLUDE_DIRS})
target_link_libraries(llaminar_mpi_schizo PRIVATE
    "${LLAMINAR_MPI_ORTE_LIBRARY}" "${LLAMINAR_MPI_OPAL_LIBRARY}")
set_target_properties(llaminar_mpi_schizo PROPERTIES
    PREFIX "" OUTPUT_NAME mca_schizo_llaminar
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/llaminar_mpi_components")
# Placement-receipt diagnostics are not part of the installed product.
# The helper has no OpenMP dependency: it prepares the diagnostic child's
# environment before that child's OpenMP runtime initializes.
if(LLAMINAR_BUILD_TESTS)
    add_library(llaminar_placement_topology STATIC planning/PlacementTopology.cpp)
    target_compile_features(llaminar_placement_topology PRIVATE cxx_std_20)
    target_include_directories(llaminar_placement_topology PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(llaminar_placement_topology PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    target_compile_options(llaminar_placement_topology PRIVATE -fno-openmp)

    add_executable(llaminar_placement_helper planning/PlacementHelper.cpp)
    target_compile_features(llaminar_placement_helper PRIVATE cxx_std_20)
    target_link_libraries(llaminar_placement_helper PRIVATE llaminar_placement_topology)
    target_compile_options(llaminar_placement_helper PRIVATE -fno-openmp)
endif()

add_library(llaminar_mpi_session_owner STATIC
    utils/MPISessionOwner.cpp utils/NativeCPUPlacement.cpp)
target_compile_features(llaminar_mpi_session_owner PRIVATE cxx_std_20)
set_target_properties(llaminar_mpi_session_owner PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(llaminar_mpi_session_owner PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# Process children inherit the configured OpenMP partition even when libgomp
# binds the frontend before main(). Keep the same runtime ABI as the core.
target_link_libraries(llaminar_mpi_session_owner PUBLIC
    Threads::Threads OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
target_link_libraries(llaminar2_core PRIVATE llaminar_mpi_session_owner)
add_executable(llaminar_mpi_session tools/MPISessionLauncher.cpp)
target_link_libraries(llaminar_mpi_session PRIVATE llaminar_mpi_session_owner)
add_dependencies(llaminar_mpi_session llaminar_mpi_schizo)
add_dependencies(llaminar2_core llaminar_mpi_session)
if(LLAMINAR_BUILD_TESTS)
    # Standalone test frontends enter the same owner before MPI initialization.
    # Keep the exact built helper beside those executables too; no PATH lookup
    # or copied implementation may select a different ownership policy.
    add_custom_command(TARGET llaminar_mpi_session POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/tests/v2"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:llaminar_mpi_session>"
            "${CMAKE_BINARY_DIR}/tests/v2/llaminar_mpi_session"
        BYPRODUCTS "${CMAKE_BINARY_DIR}/tests/v2/llaminar_mpi_session"
        VERBATIM)
    add_custom_command(TARGET llaminar_mpi_schizo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "${CMAKE_BINARY_DIR}/tests/v2/llaminar_mpi_components"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:llaminar_mpi_schizo>"
            "${CMAKE_BINARY_DIR}/tests/v2/llaminar_mpi_components/$<TARGET_FILE_NAME:llaminar_mpi_schizo>"
        BYPRODUCTS "${CMAKE_BINARY_DIR}/tests/v2/llaminar_mpi_components/mca_schizo_llaminar.so"
        VERBATIM)
endif()

# Main executable
add_executable(llaminar2 Main.cpp)
target_link_libraries(llaminar2 llaminar2_core)
add_dependencies(llaminar2 llaminar_mpi_session)

# Metadata-only decoding belongs to the same runtime image as the server under
# test. It authenticates OpenCode output without model execution or another
# independently linked parser implementation.
add_executable(llaminar_native_tool_evidence_decoder tools/NativeToolEvidenceDecoder.cpp)
target_link_libraries(llaminar_native_tool_evidence_decoder PRIVATE llaminar2_core)
add_executable(llaminar_model_kld_canary tools/ModelKLDCanary.cpp)
target_link_libraries(llaminar_model_kld_canary PRIVATE llaminar2_core)
# The numerical observer must use the same shipped core as serving; no SDK or
# local rebuild is needed in the master PR model gate.
add_dependencies(llaminar2 llaminar_native_tool_evidence_decoder llaminar_model_kld_canary)

# GEMM tile-config sweep benchmark (CUDA only, optional)
if(HAVE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../benchmarks/v2/gemm_sweep_main.cu")
    add_executable(gemm_sweep ../../benchmarks/v2/gemm_sweep_main.cu)
    target_link_libraries(gemm_sweep PRIVATE llaminar2_core)
    target_include_directories(gemm_sweep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(gemm_sweep PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()

# Enable testing for V2.
if(LLAMINAR_BUILD_TESTS)
    # Release builds only include performance tests; all other builds include everything.
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        set(V2_PERF_TESTS_ONLY ON)
    else()
        set(V2_PERF_TESTS_ONLY OFF)
    endif()

    enable_testing()

    # V2 Tests
    # Include test subdirectory (unit, integration, e2e, pytorch_parity, performance)
    # Note: The source tree is at ../../tests/v2 relative to src/v2
    # In Release mode, V2_PERF_TESTS_ONLY=ON skips non-perf targets.
    add_subdirectory(../../tests/v2 ${CMAKE_BINARY_DIR}/tests/v2)
endif()

# TODO: GPU backends (CUDA, ROCm, Vulkan) - not yet implemented
# TODO: Intel MKL backend - not yet implemented

# Install targets
install(TARGETS llaminar_mpi_schizo LIBRARY DESTINATION bin/llaminar_mpi_components)
install(TARGETS llaminar2 llaminar2_core llaminar_mpi_session llaminar_native_tool_evidence_decoder llaminar_model_kld_canary
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES
    utils/MPIContext.h
    DESTINATION include/llaminar2/utils
)

install(FILES
    backends/ComputeBackend.h
    DESTINATION include/llaminar2/backends
)

install(FILES
    tensors/Tensors.h
    tensors/TensorKernels.h
    DESTINATION include/llaminar2/tensors
)

install(FILES
    models/QwenPipeline.h
    DESTINATION include/llaminar2/models
)

# =============================================================================
# CUDA GEMM Retraining Pipeline
# =============================================================================
if(HAVE_CUDA AND USE_ONNX_HEURISTIC)
    # Path relative to workspace root (CMAKE_SOURCE_DIR points to src/v2)
    set(PIPELINE_FILE "${CMAKE_SOURCE_DIR}/../../cmake/CudaGemmPipeline.cmake")
    if(EXISTS "${PIPELINE_FILE}")
        include("${PIPELINE_FILE}")
    else()
        message(WARNING "CUDA GEMM Pipeline file not found: ${PIPELINE_FILE}")
    endif()
endif()

# Source-owned pooled physical protocol only; no runtime mode or transport capability.
target_sources(llaminar2_core PRIVATE kernels/qwen4exp/PooledImmutablePhysicalOwnerGeometry.cpp)

# One source-owned shared policy/coalescing protocol; no serving selector or native transport.
target_sources(llaminar2_core PRIVATE kernels/qwen4exp/PooledImmutableCoordinatorGeometry.cpp)
target_sources(llaminar2_core PRIVATE kernels/qwen4exp/PooledImmutableLocalHotGeometry.cpp)

# Original-source local hot roots and checked stateless native phase adapters.
target_sources(llaminar2_core PRIVATE
    kernels/qwen4exp/PooledImmutableLocalHotNativePlan.cpp
    kernels/qwen4exp/PooledImmutableLocalHotPreparedStorage.cpp
    kernels/qwen4exp/PooledImmutableLocalHotOperands.cpp
    kernels/qwen4exp/PooledImmutableLocalHotKernels.cpp)
if(TARGET cuda_backend)
    target_sources(cuda_backend PRIVATE kernels/cuda/qwen4exp/CUDAPooledImmutableLocalHotKernels.cu)
endif()
if(TARGET rocm_backend)
    set_source_files_properties(kernels/rocm/qwen4exp/ROCmPooledImmutableLocalHotKernels.hip PROPERTIES LANGUAGE HIP)
    target_sources(rocm_backend PRIVATE kernels/rocm/qwen4exp/ROCmPooledImmutableLocalHotKernels.hip)
endif()


# Native pooled phases remain participant-local prerequisites; this adds no serving mode.
target_sources(llaminar2_core PRIVATE
    kernels/qwen4exp/PooledImmutableNativePlan.cpp
    kernels/qwen4exp/PooledImmutableNativeStorage.cpp
    kernels/qwen4exp/PooledImmutableNativeOperands.cpp
    kernels/qwen4exp/PooledImmutableNativeKernels.cpp
    execution/compute_stages/stages/qwen4exp/PooledImmutableNativePhaseStage.cpp)
target_sources(llaminar2_core PRIVATE
    execution/compute_stages/stages/qwen4exp/PooledImmutableLocalHotPhaseStage.cpp)
if(HAVE_CUDA)
    target_sources(cuda_backend PRIVATE kernels/cuda/qwen4exp/CUDAPooledImmutableNativeKernels.cu)
endif()
if(HAVE_ROCM)
    set_source_files_properties(kernels/rocm/qwen4exp/ROCmPooledImmutableNativeKernels.hip PROPERTIES LANGUAGE HIP)
    target_sources(rocm_backend PRIVATE kernels/rocm/qwen4exp/ROCmPooledImmutableNativeKernels.hip)
endif()

# Real pooled source storage stays in the existing retained service/boundary ownership.
target_sources(llaminar2_core PRIVATE
    kernels/qwen4exp/PooledImmutableSourceGeometry.cpp
    kernels/qwen4exp/PooledImmutableLocalHotReadyRoot.cpp
    kernels/qwen4exp/PooledImmutableSourcePreparedStorage.cpp
    kernels/qwen4exp/PooledImmutableSourceKernels.cpp
    execution/compute_stages/stages/qwen4exp/PooledImmutableSourcePhaseStage.cpp
    execution/qwen4exp/PooledImmutableLocalLookupGraph.cpp
    execution/qwen4exp/PooledImmutableLocalHotGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantPinGraph.cpp
    execution/qwen4exp/PooledImmutableDirectedTransport.cpp
    execution/qwen4exp/PooledImmutableNativeTransfer.cpp
    execution/qwen4exp/PooledImmutableTransferBinding.cpp
    execution/qwen4exp/PooledImmutableParticipantFreeGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantVictimGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantLocalGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantSourceGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantPublicationGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantReadGraph.cpp
    execution/qwen4exp/PooledImmutableParticipantRetirementGraph.cpp)
if(HAVE_CUDA)
    target_sources(cuda_backend PRIVATE kernels/cuda/qwen4exp/CUDAPooledImmutableSourceKernels.cu)
endif()
if(HAVE_ROCM)
    set_source_files_properties(kernels/rocm/qwen4exp/ROCmPooledImmutableSourceKernels.hip PROPERTIES LANGUAGE HIP)
    target_sources(rocm_backend PRIVATE kernels/rocm/qwen4exp/ROCmPooledImmutableSourceKernels.hip)
endif()

# Startup-only original shared-file publication; the process owner library stays MPI-free.
target_sources(llaminar2_core PRIVATE
    utils/MPISessionSharedDirectory.cpp
    execution/moe/MoEOverlaySharedBackingStartup.cpp)

# Closed source-authored remote plans and the actual participant-local builder.
target_sources(llaminar2_core PRIVATE
    execution/qwen4exp/PooledImmutableDirectedOwnerProgram.cpp
    execution/qwen4exp/PooledImmutableDirectedLookupGraph.cpp
    execution/qwen4exp/PooledImmutableReplicatedReaderGraph.cpp
    execution/qwen4exp/PooledImmutableRetainedParticipants.cpp)
