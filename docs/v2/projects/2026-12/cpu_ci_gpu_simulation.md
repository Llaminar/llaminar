# CPU-Hosted GPU Megakernel CI via PantheonSim and AMD rocjitsu

## Overview

Llaminar's PR CI previously ran all GPU preflight tests on a single self-hosted
`llaminar-develop-avx2` machine (`1× RTX 3080 sm_86` + `1× MI50 gfx906`),
causing hardware contention and forcing PRs to skip `NativeISA-sm_90` (Hopper),
`NativeISA-gfx1100` (RDNA3), and multi-GPU (`Devices2+`) megakernel suites.

Because Llaminar's remaining GPU paths (`qwen4exp`, `deepseek4`, `nemochonk`)
are persistent cooperative megakernels using inline PTX (`mma.sync`, `cp.async`,
`wgmma`, `ldmatrix`), RDNA3/CDNA assembly (`v_dot4`, `s_waitcnt`, LDS barriers),
and CUDA/HIP graphs, host-only mock stubs (such as FakeCuda) cannot execute the
compiled device code or detect warp/LDS/barrier hazards.

Instead, CPU-hosted GPU CI uses two complementary ISA-executing simulators on
standard GitHub-hosted `ubuntu-24.04` runners:

| Lane | Simulator | Simulated Hardware | Coverage Unlocked on CPU Runners |
|---|---|---|---|
| `pantheonsim-cuda-sm86` | [PantheonSim](https://pantheonsim.com) (`pantheongpu/pantheonsim@v0.2.3`) | `1× nvidia/rtx-a6000` (`sm_86`, 48 GB) | Single-GPU CUDA megakernel replay & primitive suites + optional `--race` detector |
| `pantheonsim-cuda-sm90` | PantheonSim (`vgpu run --preload`) | `1× nvidia/h100` (`sm_90`/`sm_90a`) | Hopper `NativeISA-sm_90` DeepSeek-V4 & Qwen4Exp megakernel suites (previously skipped on `sm_86`) |
| `pantheonsim-cuda-sm90-2gpu` | PantheonSim (`vgpu run --preload` + ROCm lib isolation) | `2× nvidia/h100` (`sm_90`) | Single-process 2-GPU CUDA multi-device event, context, storage & expert-tier suites (previously skipped on 1-GPU runner) |
| `rocjitsu-rocm-gfx1100` | [AMD rocjitsu](https://github.com/ROCm/rocm-systems/tree/develop/emulation/rocjitsu) | `1× gfx1100` (RDNA3 KFD emulation) | `NativeISA-gfx1100` ROCm megakernel suites over Llaminar's ROCm runtime + optional `--plugin race` (`s_waitcnt`/LDS/VGPR hazards) |

## Two-Tier Split (CPU Simulation vs. Physical Hardware)

`scripts/ci/run_simulated_gpu_tests.py` reads CTest's canonical JSON inventory
(`ctest --show-only=json-v1`) and partitions every GPU test deterministically:

- **Simulated CPU CI tier** (`.github/workflows/pr-gpu-simulated.yml` on free-tier
  `ubuntu-24.04`): single- and 2-GPU CUDA megakernel suites on `sm_86`/`sm_90`
  and single-GPU ROCm `gfx1100` suites. On CUDA lanes, the adapter isolates
  dual-backend (`FullDeviceInventory`) binaries from PantheonSim's bundled AMD
  HIP shim by placing `/opt/rocm-sdk/lib` ahead of `shim/` so `hipGetDeviceCount`
  cleanly reports `hipErrorNoDevice`.
- **Physical-hardware-only tier** (excluded with explicit typed reasons in
  `simulation-plan.json`, including version-pinned exact-name simulator gaps in
  `scripts/ci/simulated_gpu_exclusions.json`, never silently skipped):
  - `rocm_gfx906_unsimulated`: MI50 (`gfx906` / Vega 20) ISA tests, including tests calling `findQFNMI50ReplayDevice()` / `nativeMI50()` or requiring physical MI50 cooperative Q8 capture without an explicit `NativeISA-gfx906` label (not modeled by `rocjitsu` or PantheonSim).
  - `rocm_kernel_driver_sysfs_required`: ROCm tests probing Linux `/sys/module/amdgpu/srcversion` (`AMDGPUModuleIdentity`), hardware KFD VRAM capacity (`ClusterInventoryGatherer`), or physical memory BOM resources unavailable in `rocjitsu`.
  - `rocm_sdma_unsimulated`: Hardware HIP SDMA event-publication tests (`HIPSDMA*`; `rocjitsu` runs with `HSA_ENABLE_SDMA=0`).
  - `simulator_emulation_time_budget`: Parameterized full-quantization-format or full-tile GEMM/LM-head/WMMA/sparse-attention verifier sweeps exceeding the 300s per-test CPU ISA emulation budget on free-tier 4-vCPU runners.
  - `cuda_conditional_or_device_graph_node`: CUDA 12.4+/13.0 device-side conditional/device-launch graph suites (`cudaGraphInstantiate` unsupported nodes, `appendCUDADeviceSizedKernels`, `CUDAServingWindow*`, `ContinuousBatchingCUDAQwen4Exp*`). Pass `--include-experimental` to probe these as PantheonSim expands CUDA 13 graph support.
  - `cuda_cooperative_graph_node_reflection`: Suites invoking Driver API `cuGraphKernelNodeGetParams` / `graph->inspectKernelNodes()` or asserting `cudaKernelNodeAttributeCooperative == 1` on captured CUDA graphs, not yet populated by PantheonSim `v0.2.3`.
  - `cuda_stream_mem_op_unsimulated`: Suites invoking Driver API `cuStreamWaitValue32`/`cuStreamWaitValue64` timeline stream memory operations (`GPURamPrefixArena_CUDA`, `Prefix*Ownership_CUDA`, `Pipeline*Stream_CUDA`).
  - `cuda_custom_nccl_protocol`: Multi-GPU, pipeline, and planning-calibration tests (`PlanningCommunicationService::collect()`, `AutomaticPlanningNativeContextHandoff_CUDA`, `MoEPipeline*`, `Pipeline*`, `MTP*GraphReuse`) initializing Llaminar's custom-ABI `/usr/local/lib/libllaminar_nccl.so` (`llaminarNcclCompletedProtocolVersion`), which cannot be satisfied by stock/simulated `libnccl.so.2`.
  - `cuda_cross_process_ipc`: Multi-rank (`mpirun -np >= 2`) CUDA tests sharing device memory across OS processes via CUDA IPC handles (PantheonSim virtual GPU memory is process-local).
  - `physical_topology_numa_or_no_p2p`: Tests requiring physical non-P2P PCIe/NUMA topology (`CUDANoPeerGPUExpertBlobTransfer`).
  - `host_kernel_or_seccomp_required`: Tests requiring host NUMA `mbind` syscalls blocked by default container seccomp, `/proc/self/pagemap` physical pinned flags, or non-interposed `libcuda.so` loader checks (`OriginalPreparedSourceLifecycle`).
  - `concurrent_host_device_spinwait`: Live host-polling mapped-memory suites (`MappedHost`, `HostCallbacks`, `MappedFollowerMoE`, `PooledImmutable`, `TicketAckRace`, `CachedGraphReplayExecution`, `CUDA_FiniteStorage_Live*`, and async `ExpertTierWeightTransferLane` host-promotion races under slow emulation).
  - `simulator_runtime_or_isa_gap`: Narrow empirical PantheonSim `v0.2.3` SASS/BF16/pointer bugs or `rocjitsu` WMMA/HIP-graph introspection mismatches tracked in `scripts/ci/simulated_gpu_exclusions.json` for re-probing on simulator upgrades via `--include-experimental`.
  - `mixed_vendor_topology` (`CUDA` + `ROCm` combined) and `multi_gpu_above_sim_limit` (`>2` GPUs).
  - `requires_real_model_files` and `benchmark_or_perf_timing` (including `*TimingReplay` / `*StageTiming` loops; simulators verify functional behavior, not hardware timings or roofline throughput).

## Running on a PR with Free-Tier GitHub Actions Runners

1. Open a PR targeting `master` (or trigger **Actions → PR — Simulated GPU megakernel tests (CPU CI) → Run workflow**).
2. `adapter-unit-tests` runs `tests/v2/unit/scripts/test_simulated_gpu_ci.py` on `ubuntu-24.04` (including automated guards verifying `scripts/ci/simulated_gpu_exclusions.json` and ensuring all 6 workflow jobs strictly use free-tier `ubuntu-24.04`).
3. `prepare-rocjitsu` runs in parallel on `ubuntu-24.04`: restores cached AMD `rocjitsu` from `ROCm/rocm-systems` (`emulation/rocjitsu` + `runtimes/api-headers`), compiles once on cache miss, verifies `librocjitsu.so` and the `gfx1100` config, and uploads a single tarball artifact for all ROCm shards.
4. `wait-for-staged-image` inspects `ghcr.io/llaminar/llaminar:pr-<N>-staging-avx2` via GHCR v2 metadata; if only harness/manifest/doc files changed since the staged image's `org.llaminar.source_tree`, it immediately pins that immutable `@sha256:...` digest, otherwise it waits for `PR — Unit and preflight tests` to stage a fresh image.
5. `pantheonsim-cuda` fans out **6 free-tier shards** (`sm86-0..3` across 4 shards with `--jobs 2`, `sm90-0` with `--jobs 2`, `sm90-2gpu-0` with `--jobs 1`), installing prebuilt PantheonSim `v0.2.3` and running all empirically verified CUDA megakernel tests (**322 CUDA tests**, ~12–15 min wall time) with `--max-test-timeout 300`, `docker run --init`, and vendor-shim isolation.
6. `rocjitsu-rocm-gfx1100` fans out **8 free-tier shards** (`0/8..7/8`, `--jobs 2`), extracting the prepared `rocjitsu` tarball and running all empirically verified `gfx1100` ROCm megakernel tests (**284 ROCm tests**, ~14–18 min wall time) inside the pinned PR image (`HSA_ENABLE_SDMA=0`, `docker run --init`).
7. `summarize-results` aggregates every shard's `simulation-report.json` via `run_simulated_gpu_tests.py summarize` into the workflow Step Summary and a `full-simulation-summary.json` artifact (lane totals, shard wall-clock min/max, p50/p95/max latencies, top slowest tests, and non-passing diagnostics). Total fan-out is **14 free-tier shards** (`14 + 4` AVX2 host shards = `18 <= 20` public free-tier concurrency cap). Use `workflow_dispatch` with `mode=smoke` (`max_tests_per_lane=6`) for bounded spot checks or `enable_race_detector=true` for race-checked sweeps.
