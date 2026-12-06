# GPU memory-spill and kernel .text bloat contract for all project-owned compiled kernels.
# Apply before creating backend/test targets. Dependencies built in independent
# projects and prebuilt vendor libraries are outside this compilation authority.
include_guard(GLOBAL)

get_filename_component(LLAMINAR_SPILL_GUARD_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(LLAMINAR_GPU_SPILL_GUARD "${LLAMINAR_SPILL_GUARD_ROOT}/scripts/build/gpu_spill_guard.py")
set(LLAMINAR_GPU_TEXT_GUARD "${LLAMINAR_SPILL_GUARD_ROOT}/scripts/build/gpu_text_guard.py")
set(LLAMINAR_GPU_TEXT_BUDGETS "${LLAMINAR_SPILL_GUARD_ROOT}/cmake/gpu_kernel_text_budgets.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${LLAMINAR_GPU_SPILL_GUARD}"
    "${LLAMINAR_GPU_TEXT_GUARD}"
    "${LLAMINAR_GPU_TEXT_BUDGETS}")
file(SHA256 "${LLAMINAR_GPU_SPILL_GUARD}" LLAMINAR_GPU_SPILL_GUARD_ID)
file(SHA256 "${LLAMINAR_GPU_TEXT_GUARD}" _llaminar_gpu_text_guard_hash)
file(SHA256 "${LLAMINAR_GPU_TEXT_BUDGETS}" _llaminar_gpu_text_budgets_hash)
string(SHA256 LLAMINAR_GPU_TEXT_GUARD_ID
    "${_llaminar_gpu_text_guard_hash}:${_llaminar_gpu_text_budgets_hash}")

define_property(TARGET PROPERTY LLAMINAR_GPU_MAX_KERNEL_TEXT_BYTES
    BRIEF_DOCS "Optional per-target hard GPU kernel .text byte ceiling enforced in Release/Integration."
    FULL_DOCS "Overrides the default per-backend kernel .text ceiling from cmake/gpu_kernel_text_budgets.json for this target.")
define_property(TARGET PROPERTY LLAMINAR_GPU_FORBID_PRIVATE_MEMORY
    BRIEF_DOCS "Optional per-target zero private/local GPU memory gate enforced in Release/Integration."
    FULL_DOCS "When true, rejects nonzero AMDGPU private_segment_fixed_size or CUDA STACK/LOCAL bytes in Release/Integration.")

# ptxas distinguishes register spills from intentional local memory. Promote its
# spill warning, not the broader local-memory warning, to a compilation error.
# Keep Debug usable for unoptimized source-level debugging.
add_compile_options(
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:Release>,$<CONFIG:Integration>>>:-Xptxas=--warn-on-spills,--warning-as-error>"
    # HIP -g otherwise manufactures scratch saves for frame-unwinding even in
    # register-light leaf helpers. Integration measures optimized production
    # code with symbols/snapshots; reserve those intrusive CFI saves for Debug.
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Integration>>:SHELL:-Xarch_device -mllvm=-amdgpu-spill-cfi-saved-regs=false>"
    # Final stack layouts classify spills versus explicit private variables,
    # including device callees. stdout is cached by ccache; no sidecar is needed.
    # '-' inherits stdout's file descriptor instead of reopening /dev/stdout and
    # potentially overwriting another target's remarks or compiler diagnostics.
    # The new HIP driver performs final codegen in a device LTO link. Clang
    # suffixes its frontend filename '-' as '-.opt.ld.yaml' there; send the
    # actual final linker's last filename option directly to stdout instead.
    # Keeping both boundaries retains the original direct-cc1 evidence path.
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<OR:$<CONFIG:Release>,$<CONFIG:Integration>>>:SHELL:-Xarch_device -fsave-optimization-record=yaml -Xarch_device -foptimization-record-passes=stack-frame-layout -Xarch_device -foptimization-record-file=- -Xarch_device -Rpass-analysis=stack-frame-layout -Xoffload-linker -plugin-opt=opt-remarks-filename=->")

if(CMAKE_CUDA_COMPILER)
    get_filename_component(LLAMINAR_CUDA_TOOL_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    if(NOT EXISTS "${LLAMINAR_CUDA_TOOL_BIN}/cuobjdump")
        get_filename_component(_llaminar_cuda_compiler_real "${CMAKE_CUDA_COMPILER}" REALPATH)
        get_filename_component(LLAMINAR_CUDA_TOOL_BIN "${_llaminar_cuda_compiler_real}" DIRECTORY)
    endif()
    if(NOT EXISTS "${LLAMINAR_CUDA_TOOL_BIN}/cuobjdump")
        message(FATAL_ERROR "CUDA kernel text enforcement requires ${LLAMINAR_CUDA_TOOL_BIN}/cuobjdump")
    endif()
    set(CMAKE_CUDA_COMPILER_LAUNCHER
        "${Python3_EXECUTABLE};${LLAMINAR_GPU_TEXT_GUARD};--language;cuda;--tool-bin;${LLAMINAR_CUDA_TOOL_BIN};--config;$<CONFIG>;--policy-id;${LLAMINAR_GPU_TEXT_GUARD_ID};--budgets;${LLAMINAR_GPU_TEXT_BUDGETS};--max-kernel-text-bytes;$<IF:$<BOOL:$<TARGET_PROPERTY:LLAMINAR_GPU_MAX_KERNEL_TEXT_BYTES>>,$<TARGET_PROPERTY:LLAMINAR_GPU_MAX_KERNEL_TEXT_BYTES>,0>;--forbid-private-memory;$<BOOL:$<TARGET_PROPERTY:LLAMINAR_GPU_FORBID_PRIVATE_MEMORY>>;--;${CMAKE_CUDA_COMPILER_LAUNCHER}")
endif()

if(CMAKE_HIP_COMPILER)
    get_filename_component(LLAMINAR_HIP_LLVM_BIN "${CMAKE_HIP_COMPILER}" DIRECTORY)
    foreach(LLAMINAR_SPILL_TOOL llvm-readelf llvm-readobj llvm-objcopy clang-offload-bundler)
        if(NOT EXISTS "${LLAMINAR_HIP_LLVM_BIN}/${LLAMINAR_SPILL_TOOL}")
            message(FATAL_ERROR "HIP spill enforcement requires ${LLAMINAR_HIP_LLVM_BIN}/${LLAMINAR_SPILL_TOOL}")
        endif()
    endforeach()
    # Preserve the existing launcher (normally ccache) and keep gpu_spill_guard.py
    # as the inner immutable spill/device-input authority while gpu_text_guard.py
    # audits final per-architecture kernel .text sizes on both misses and hits.
    set(CMAKE_HIP_COMPILER_LAUNCHER
        "${Python3_EXECUTABLE};${LLAMINAR_GPU_TEXT_GUARD};--language;hip;--tool-bin;${LLAMINAR_HIP_LLVM_BIN};--config;$<CONFIG>;--policy-id;${LLAMINAR_GPU_TEXT_GUARD_ID};--budgets;${LLAMINAR_GPU_TEXT_BUDGETS};--max-kernel-text-bytes;$<IF:$<BOOL:$<TARGET_PROPERTY:LLAMINAR_GPU_MAX_KERNEL_TEXT_BYTES>>,$<TARGET_PROPERTY:LLAMINAR_GPU_MAX_KERNEL_TEXT_BYTES>,0>;--forbid-private-memory;$<BOOL:$<TARGET_PROPERTY:LLAMINAR_GPU_FORBID_PRIVATE_MEMORY>>;--;${Python3_EXECUTABLE};${LLAMINAR_GPU_SPILL_GUARD};--llvm-bin;${LLAMINAR_HIP_LLVM_BIN};--config;$<CONFIG>;--policy-id;${LLAMINAR_GPU_SPILL_GUARD_ID};--;${CMAKE_HIP_COMPILER_LAUNCHER}")
endif()
