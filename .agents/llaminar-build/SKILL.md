---
name: llaminar-build
description: Configure, compile, and troubleshoot Llaminar V2 builds (Debug, Release, Integration, CPU-only, ARM64), enforce the zero-spill GPU build guard, pin Ninja/ROCm/OpenMP/CUDA toolchains, manage canonical RCCL/NCCL/HIP graph runtime dependencies, and handle the optional corpora submodule boundary. Use whenever building Llaminar, updating CMake/toolchain configs, diagnosing spill-guard failures, or working with GPU SDK/runtime closures.
---

# Llaminar Build & Toolchain Guide

This skill owns build configuration, compiler/SDK binding, GPU spill enforcement, canonical GPU runtime/collective dependencies, and the optional corpus submodule boundary for Llaminar V2 (`src/v2/`).

## Build Types and Configure Commands

Supported build types are `Debug`, `Release`, and `Integration`:
- `Debug`: assertions and snapshots, no optimization (not a performance gate; retains full intrusive device call-frame unwinding).
- `Release`: production and performance measurements (`-O3`, release snapshots opt-in via CMake).
- `Integration`: `-O3`, symbols, assertions, and snapshots (disables HIP's debug-unwind-only register saves so register allocation matches Release).

CUDA and ROCm are both enabled by default; disable unavailable toolchains explicitly (`-DHAVE_CUDA=OFF`, `-DHAVE_ROCM=OFF`). Core targets are `llaminar2_core` (library) and `llaminar2` (application). Inspect `src/v2/CMakeLists.txt` as the canonical source of CMake options.

Always use an out-of-tree Ninja build with unrestricted parallelism (`--parallel`). Resolve the active `ninja` binary once when configuring, record it in `CMAKE_MAKE_PROGRAM`, and invoke builds through `cmake --build`. Never alternate Ninja executables on one build tree (incompatible command-log hashes dirty every object); reconfigure once with the active devcontainer path if an existing tree names another executable.

```bash
LLAMINAR_NINJA_BIN="$(command -v ninja)"

# Debug: assertions/snapshots, no optimization
cmake -B build_v2 -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2 --parallel

# Release: production and performance measurements
cmake -B build_v2_release -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2_release --parallel

# Integration: -O3, symbols, assertions, and snapshots
cmake -B build_v2_integration -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Integration \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
cmake --build build_v2_integration --parallel

# CPU-only Integration build
cmake -B build_v2_cpu -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Integration -DHAVE_CUDA=OFF -DHAVE_ROCM=OFF \
  -DCMAKE_MAKE_PROGRAM:FILEPATH="${LLAMINAR_NINJA_BIN}"
```

## GPU Spill Guard, Kernel `.text` Bloat Guard & Deterministic Compilation

Optimized `Release` and `Integration` builds reject memory spills and oversized machine-code (`.text`) bloat in all project-owned CUDA/HIP kernels, including generated specializations and test targets. `cmake/GpuSpillGuard.cmake` owns both policies:

- **CUDA**: fatal `ptxas` spill warnings, plus `scripts/build/gpu_text_guard.py` auditing extracted cubin ELF64 `.text.<kernel>` sizes (and optional `STACK`/`LOCAL` zero-private-memory budgets via `cuobjdump`) after compilation and `ccache` hits.
- **HIP**: `scripts/build/gpu_spill_guard.py` audits final per-architecture code-object spill counts and LLVM's final per-function stack-slot classifications (reporting proven scalar-to-vector register-lane moves without rejecting them), wrapped by `scripts/build/gpu_text_guard.py` auditing every final AMDGPU kernel and device-helper `STT_FUNC` byte size (and optional zero-private-memory budgets) on both misses and `ccache` hits. Incomplete allocation or symbol evidence fails closed.
- **Code-owned `.text` budgets (`cmake/gpu_kernel_text_budgets.json`)**: enforces tiered per-backend and per-source machine-code ceilings (`512 KB` default on HIP/CUDA, `832 KB` scoped ceiling for universal `*ShardGen.hip` multi-codebook shards, stricter L1I-fitted ceilings and optional zero-private-memory gates on hot compact TUs, plus `128 KB` L1I advisory notes). Targets may also declare strict `LLAMINAR_GPU_MAX_KERNEL_TEXT_BYTES` and `LLAMINAR_GPU_FORBID_PRIVATE_MEMORY` CMake properties. Keep `scripts/build/gpu_spill_guard.py` untouched when updating text budgets (its SHA-256 is pinned in prebuilt RCCL LTO artifact receipts).
- **Never disable the guard or add kernel allowlists.** Fix register pressure and I-cache bloat (via persistent TU sharding, loop-rolled codegen, or compact specializations) while retaining numerical correctness and measured performance. Intentional private storage and diagnostic call frames are distinct from register spills unless a hot TU explicitly enables `forbid_private_memory`.
- **Compile the complete shipping architecture set.** Spill and `.text` results are architecture-specific; before publishing GPU kernel or compiler-resource changes, compile the full target set declared by the canonical image build, not only the locally installed GPU's target, and record the target set with validation evidence.
- **No nondeterministic `nvcc --split-compile`.** It partitions modules nondeterministically and can flip spill verdicts; it is forbidden on every project target. Use persistent translation-unit shards instead (and keep every compiled TU under `src/v2/` under 7,000 lines).
- **Warnings that are errors (`cmake/CompilerDiagnostics.cmake`)**: a value-returning function that can reach its end (`-Werror=return-type`, nvcc 940), and an `extern __device__` variable in a whole-program CUDA unit (nvcc 20044), which would become a private zero-filled copy. The IQ grid tables therefore exist only in `-rdc=true` units; an IQ lookup in any other unit does not compile.
- **Preflight proofs**:
  - `GPUSpillCompilation` build dependencies prove spilling kernels/helpers, oversized `.text` kernels, and forbidden-private-memory kernels fail while register-only moves and deliberate-local-memory kernels pass across both fresh compiles and `ccache` rebuilds; preflight verifies the complete source/compiler/architecture-bound proof without requiring an SDK on installed test runners.
  - `V2_Integration_GPUKernelTextGuard` exercises device-free ELF64, AMDGPU symbol/note, CUDA cubin/resource, budget-rule resolution, and failed-object retirement contracts.
  - `V2_Integration_DeterministicGPUCompilation` verifies every CMake declaration and the build's actual device compile commands.

## SDK, OpenMP, CUDA Driver & ARM64 Rules

- **OpenMP Runtime ABI**: The CPU compiler's `OpenMP::OpenMP_CXX` selection owns its runtime ABI. Keep GPU compiler-private library directories out of inference `RPATH` and `LD_LIBRARY_PATH` (an SDK's `libgomp.so.1` alias may actually contain LLVM `libomp`, silently replacing GNU `libgomp`). `V2_Integration_OpenMPRuntimeBinding` in `ProductionTestPreflight` authenticates the loader closure against the configured ELF SONAME; never use a benchmark-only preload to paper over a misbound binary.
- **ROCm SDK Binding**: User-space package/source pins and the stable SDK alias live only in `scripts/docker/rocm-release.env`, installed via `scripts/docker/install-rocm.sh` (never modify the host kernel driver). `ROCM_PATH` owns headers, device bitcode, and dependency discovery: every HIP compile/link binds `--hip-path` and `--rocm-path` to that exact SDK, and optional component headers use `cmake/ROCmSDKHeaders.cmake` (never borrow cached CK/component headers from `/opt/rocm` or system includes). Guarded by `V2_Integration_ROCmSDKCompilerBinding` and `V2_Integration_ROCmSDKHeaderDiscovery`.
- **ROCm Profiler-Base Closure (Test/Tuning Builds)**: Installed via `scripts/docker/install-rocm-test-deps.sh` in the compiler builder and installed test runner (full dev SDK already includes it). Require the CMake imported target; never hard-code an unchecked library filename or add the profiler toolchain to production serving images.
- **ROCm `gfx906` rocBLAS/Tensile Closure**: `scripts/docker/install-rocblas-gfx906.sh` builds matching rocBLAS + Tensile with the full floating-format kernel inventory. Host DSO, device code objects, and dispatch metadata form one authenticated runtime closure copied into both CPU ISA images (`V2_Integration_ROCmBLASKernelPackaging`). Never graft another release's kernel pack into a newer DSO.
- **DeepSeek-V4 Hopper Objects (`sm_90`)**: The DeepSeek-V4 Hopper prefill members (`CUDADeepSeekV4PrefillOutputSplit/IngressHopper/IndexerFP8/GroupedBF16Post.cu`), the shared-expert FP8 decode entry, and a second copy of `CUDANativeQuantisedResidentLeaf0..7.cu` for the general ingress member are compiled at `90a-real` only, when CUDA >= 13.0 and CUTLASS >= 3.6 (CuTe `SM90::GMMA`; version read from `${CUTLASS_DIR}/include/cutlass/version.h`). The object set defines `LLAMINAR_CUDA_DSV4_HOPPER_SPLIT`, which host admission and the prefix-cache fingerprint read, so a build without it would run a different DeepSeek-V4 arithmetic family on H100. Configure therefore fails when `CMAKE_CUDA_ARCHITECTURES` targets sm_90 (`90`, `90a`, `-real`/`-virtual`, `all`, `all-major`) without CUDA >= 13.0 and CUTLASS >= 3.6 (set the `CUTLASS_DIR` environment variable; CMake reads it from the environment). A binary without the members (no sm_90 target) still builds, and DeepSeek-V4 admission and automatic planning reject capability 9.0 devices (`ModelCapabilities::admitsCUDACapability`), including H100s that would be reached through PTX JIT. The release and development images install the pinned `CUTLASS_VERSION` tarball (`scripts/docker/install-cutlass.sh`; Ubuntu 24.04's `libcutlass-dev` is 3.1.0, too old). `cmake/LinkHopperFP8.py` is the `cuda_backend` link launcher: it runs the ordinary device link without the FP8 decode object, links the full set at `sm_90a`, and merges the per-architecture cubins into one fatbinary (it fails on a duplicate architecture or an unexpected image). Expect the 90a ResidentLeaf objects in every CUDA build targeting `sm_90`; they are not a duplicate target to remove. CUDA 13 also gates `LLAMINAR_CUDA_DSV4_DECODED_SPARSE` when the architecture list contains `90`.
- **CUDA Driver API**: Full-backend binaries also run on CPU-only cluster members. Keep CUDA Driver API dynamic binding inside `CUDADriverApi` (prepared before CUDA graph recording); do not restore a public `CUDA::cuda_driver` link dependency or inject toolkit stubs into test discovery.
- **ARM64 Portability**: `cmake/CPUInstructionSet.cmake` owns the architecture/ISA compiler envelope; `src/v2/utils/ARMCPUFeatures.h` owns native optional-instruction observations. The core-free `tests/v2/portability` project runs CPU architecture regressions, and the native Linux ARM64 PR gate exercises production CPU paths and CUDA+CPU release image startup.

## Canonical GPU Runtime & Collectives (RCCL, NCCL, HIP Graph Runtime)

For detailed dependency build instructions, patch chains, parallel full-LTO RCCL linker setup, HIP graph runtime repairs, `ROCmRuntimeStartup` host-memory ABI contracts, and the complete `ProductionTestPreflight` proof inventory, read [GPU Runtime and Collectives Reference](references/gpu-runtime-and-collectives.md).

Quick pointers:
- **CUDA NCCL**: `scripts/docker/install-nccl.sh` (capture-reentry NCCL with distinct SONAME).
- **ROCm RCCL**: `LLAMINAR_BUILD_RCCL_FROM_SOURCE=ON` (or `LLAMINAR_PUBLISHED_COLLECTIVE_IMAGE` with immutable GHCR digest), patched via `scripts/docker/apply-rccl-capture-patch.sh`, linked with the fixed parallel-LTO linker from `scripts/docker/install-rocm-lto-linker.sh`.
- **ROCm HIP Graph Runtime**: `scripts/docker/install-hip-graph-runtime.sh` (authenticated SONAME + versioned artifact; remove unpatched stock candidates so `ldconfig` cannot restore them).

## Optional Corpus Submodule Boundary

All published corpus families live in `https://github.com/Llaminar/corpora`, pinned by the top-level `corpora/` gitlink. Ordinary checkouts, builds, container builds, and Unit/preflight gates must **not** initialize `corpora/` or download LFS objects.

When corpus work is explicitly requested:

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init -- corpora
git -C corpora lfs pull --include '<family>/<selected-generation>/**' --exclude ''
```

Publish the corpus commit and LFS objects in `Llaminar/corpora` first, then commit the updated source gitlink. Never restore an in-source corpus root or commit local results.
