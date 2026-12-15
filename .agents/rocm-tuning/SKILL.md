---
name: rocm-tuning
description: Profile and tune Llaminar V2 ROCm/HIP kernels across native AMD GPU targets, including persistent megakernels, INT8 VNNI GEMM/GEMV, sampling, grouped verification, and graph-captured inference. Use rocprofv3 per-dispatch tracing/counters, temporary in-kernel s_memrealtime/wall_clock64() subphase X-Ray, and LLVM ISA analysis to diagnose occupancy, vectorization, VGPR/SGPR pressure, spills, s_waitcnt stalls, L1I/UTCL2 cliffs, divergence, LDS conflicts, and throughput while retaining byte-exact production behavior.
---

# ROCm / HIP Kernel Profiling & Tuning (Llaminar V2)

## Purpose

A repeatable workflow for tuning Llaminar V2 HIP kernels across native AMD GPU
targets. The labeled gfx906 sections retain measured MI50/MI60 NativeQuantised/CK
reference evidence; their occupancy limits and winning launch geometry do not
qualify another architecture. Use the actual device and loaded code object for
each candidate.

It combines five evidence sources:

1. **PerfStats GPU event timing** — production-graph replay timing and structured route/host counters.
2. **`rocprofv3` (ROCProfiler-SDK)** — per-dispatch GPU timing, HIP graph/API/copy traces, live-attach profiling, and hardware counters.
3. **In-kernel `s_memrealtime` / `wall_clock64()` subphase X-Ray** ([`references/in-kernel-xray.md`](references/in-kernel-xray.md)) — temporary lane-0 fixed-clock probes inside captured persistent megakernels to isolate subphases, `grid.sync()` straggler waits, and per-rank skew (dumped *before* `hipDeviceReset()`, then reverted cleanly).
4. **LLVM ISA toolchain** (`llvm-objcopy` / `clang-offload-bundler` / `llvm-readelf` / `llvm-objdump`) — extract `.hip_fatbin` code
   objects, read VGPR/SGPR/LDS/spill/text-size metadata, disassemble, and audit `s_waitcnt vmcnt(N)` progression.
5. **Focused replay harnesses & parity gates** — balanced `AB+BA` variants and 0-ULP / KLD correctness validation.

Keep canonical collection free of observed competing inference, profiler and
compiler work. Process observers must recognize the actual executable names
(including `llaminar2`), retain enough original observations to audit their
classification, and reject observer failures or incomplete snapshots. An empty
match list from an incomplete classifier is not isolation evidence. Preserve
invalidated observations separately and recollect affected qualifications before
installing a policy; do not relabel historical records as uncontested.

Keep timing scopes explicit. Unprofiled production request times establish the
user-visible result; captured native-event microbenchmarks isolate kernel
economics; `rocprofv3` attributes work and resource use. Host launch-loop timing
cannot isolate an asynchronous kernel, while profiler overhead and overlapping
kernel intervals cannot be substituted for end-to-end throughput. Measure
communication and overlap instead of assuming a fixed fraction of either.

For isolated kernel work, follow the shared
[production kernel replay procedure](../llaminar-testing/references/kernel-replay.md).
It is the canonical correctness/timing method: retain the production graph and
inputs, prove dirty reuse, then collect events and separate profiler evidence.
Use the ROCm procedures below for exact-dispatch tracing, counters, and ISA inspection.

## Native target and program admission

Use the SDK selected by `ROCM_PATH` and the complete architecture set owned by
`cmake/ROCmArchitectures.cmake` and `scripts/docker/rocm-release.env`. Do not
infer shipping targets from the locally visible card. Remove
`HSA_OVERRIDE_GFX_VERSION` from the environment before discovery, profiling or
qualification; ISA spoofing cannot qualify another card's implementation.
Authenticate device UUID/PCI, exact native ISA, selected SDK and loaded code
object with each record. Select profiler tools and metrics for that actual
architecture instead of applying gfx906 counter groups or occupancy formulas.

`ROCmHardwareMetadata` owns immutable visible-device facts admitted once at
explicit ROCm startup. Physical native-wave preference is distinct from the
compiled kernel wave contract. Existing ordered kernels require actual wave64
compilation; compiler feature predicates choose exact native instructions.
Bind launch variants from cached CU/LDS/thread limits during preparation, with
no property queries or host variant decisions during captured replay. Keep
loaded function resources keyed by program/runtime generation rather than
refreshing physical metadata on reset. Legacy precision booleans do not qualify
an MMA implementation. See
[targets and dispatch](../../docs/v2/projects/2026-10/ROCM_KERNEL_TARGETS_AND_DISPATCH.md)
for the installed ownership and future prefill variant contracts.

Compile the full declared target set with the mandatory spill guard, then run
native retained replay and the applicable all-format/parity gates on each
available architecture. Hardware that is absent stays explicitly unqualified.
New wave policies or MMA prefill require their own implemented precision,
layout, shape, resource, capture and numerical contracts before installation.

The HIP compiler launcher also authenticates each target's device-preprocessed
inputs in ccache identity and publishes the complete device dependency closure
to Ninja. Host-only HIP preprocessing cannot qualify device-conditional edits.
Keep this authority enabled during tuning, including response-file builds and
cache hits. The compiler-owned `HIPDeviceInputIdentityCompilation` preflight
proof covers changed headers, warm cache reuse, native resource changes and
failed-input retirement without requiring an accelerator.

## Production hot-path invariants

ROCm kernel tuning must preserve the production execution architecture, not
trade architecture for an isolated microbenchmark win:

- **Prefer register-resident work.** Keep per-thread reusable operands,
  accumulators and intermediate results in registers through their consumers.
  Evaluate layouts, tiling and producer/consumer fusion that remove unnecessary
  LDS/global-memory staging, reloads and barriers. LDS remains appropriate for
  measured cooperative reuse and required synchronization. Shorten live ranges
  and recycle dead registers while preserving independent arithmetic chains
  and the numerical contract. Inspect final ISA for the actual fused entry and
  its helpers; qualify VGPR/SGPR pressure, spills, shuffle traffic and wave
  occupancy on each target. Promote measured production wins under the existing
  zero-spill policy; increased register residency alone is not a performance result.
- **No dynamic allocation or deallocation.** Hot-path kernels and launch
  bridges consume persistent workspace bindings. `hipMalloc`,
  `hipMallocAsync`, `hipFree`, container growth, or hidden scratch allocation
  belongs in explicit initialization/workspace infrastructure only.
- **No host transfer.** Do not insert H2D/D2H copies, host-visible mirrors, or
  host polling into execution. Deliberate RAM/disk KV-cache tier movement is a
  transfer-service operation at an explicit lifecycle boundary, not kernel
  plumbing.
- **No stream or device synchronization.** `hipStreamSynchronize`,
  `hipDeviceSynchronize`, blocking copies, and event synchronization on the
  host are forbidden in the hot path. They are permitted only in explicitly
  scoped test/profiler result collection or terminal result surfacing.
- **No order-dependent atomics in batch-invariant paths.** Grouped verifier,
  deterministic decode, and batch-invariant prefill kernels must give every
  output a unique deterministic writer. An atomic is acceptable only when its
  value is provably independent of inter-thread order, bitwise equivalence is
  covered by the all-format/M-totality sweep, and profiling proves it is
  economical.
- **Use explicit producer/consumer events.** A producer launches on an explicit
  non-null stream and publishes completion by recording an event on that exact
  stream. A consumer on another stream waits for that event before reading.
  Never publish a write on a guessed/default stream, transition coherence
  manually after a blocking sync, or replace the dependency with a global
  barrier.
- **Remain graph-capturable end to end.** Persistent buffers, launches, event
  record/wait edges, and collectives must be capturable. Homogeneous GPU
  inference requires one complete captured graph; segmented execution is not a
  tuning fallback.
- **Treat reusable scratch as dirty.** Use `WorkspaceOverwriteContract.h` for
  checked consumed extents and successful producer-before-reader/publication
  submission on the exact stream. Dense/shared projections and routed MoE must
  overwrite every consumed slot; inactive public contributions are explicit
  zeros, while unowned intermediate capacity stays unspecified. Preserve
  initialization for atomic/read-modify-write accumulation, recurrent state and
  routing/protocol sentinels. Poison quantization, activation and partial banks
  across retained large/small/empty graphs, compare serial output bytes, and
  prove actual native clear removal separately from correctness. Qualify an
  installed change with all-format gates and matched Release HTTP/model runs.

The full reference write-up lives at
`src/v2/kernels/rocm/gemm/README.vnni-gemm-tuning.md` (and the companion
`README.native-quantised-isa-analysis.md` for GEMV). Read those for the V1-V7 history and the
CK ISA census; this skill is the operational checklist.

For whole-model diagnosis, first measure the production captured graph:

```bash
LLAMINAR_PERF_STATS_JSON=/tmp/rocm-profile.json \
LLAMINAR_PERF_STATS_SUMMARY=1 \
LLAMINAR_PERF_STATS_GPU_STAGE_TIMING=1 \
./build_v2_release/llaminar2 benchmark -m <model>.gguf -d rocm:0
```

The `stage_gpu` graph-replay rows are GPU-event measurements around the real
captured graph. They do not fabricate per-stage attribution inside a monolithic
graph; use `rocprofv3` for that dispatch-level view. `LLAMINAR_PROFILING=1` is
deprecated and exists only as a warning compatibility alias to these PerfStats
requests. It must never disable graph capture or select eager execution.

The named captured-stage report described by the
[CUDA native-event workflow](../cuda-tuning/references/native-graph-events.md#captured-model-stage-timing)
currently has a CUDA observer. Its shared setup annotation ABI can name ROCm
stages, but that metadata alone does not implement HIP event observation; do
not load the CUDA DSO into a ROCm process or claim HIP stage measurements from
it. A HIP implementation must prove exact-stream event ownership, retained
capture/replay bytes and paired token/MTP/prefix work before reporting stage
intervals. Keep overlap, empty scopes and opaque conditional bodies explicit,
and retain unprofiled Release timing as the throughput authority.

---

## Profiler attachment and evidence rules

### gfx1100 counter collection

gfx1100 (RDNA 3) needs a stable profiling power state to collect meaningful
hardware counters. In AUTO mode, perfmon clocks can be gated off: rocprofv3 may
exit successfully and emit real dispatch timestamps while reporting zero
activity. A successful tool exit is therefore insufficient qualification. See
the SDK's [stable-power requirement](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-10.1.0/what-is-rocprofiler-sdk.html)
and the procedure below.

1. Resolve the actual gfx1100 participant by native ISA and UUID/PCI identity.
   Select that physical card in both HIP visibility and AMD SMI; their integer
   ordinals are not interchangeable. Verify the card has no competing work.
2. Use `amd-smi` from the same `ROCM_PATH` as the profiler. Record the current
   mode with `amd-smi metric --gpu <PCI-BDF> --perf-level --json`. Use the API/CLI
   for state queries; a direct idle-device sysfs read can return `EBUSY`.
3. Enter `amd-smi set --gpu <PCI-BDF> --perf-level STABLE_STD` with the required
   privilege, and query the state again to prove it took effect. Scope this
   change with unconditional cleanup. Restore the recorded mode on success,
   failure or interruption, and verify restoration. Preserve pre-existing
   manual clock policy; do not replace an unknown policy with a guessed default.
4. Profile one exact candidate through its retained production graph using
   `--selected-regions --kernel-trace --marker-trace`, with ROCTx resume/pause
   around the collected replay. Keep setup, oracle, warmups and dirty checks
   outside the selected region. Set `HSA_TOOLS_ROCPROFILER_V1_TOOLS=0` before
   launch, as required by the immutable runtime-environment contract below.
   Native dense-prefill requests require the exact executable and loaded core
   from their original timing corpus before and after collection. A stable tile
   name does not authenticate changed wave policy or code generation; recollect
   unprofiled timings after a rebuild before generating new profile requests.
5. Start with separate `--pmc` passes for `GPUBusy`, `MemUnitBusy`, `L2CacheHit`,
   `FETCH_SIZE`, `Wavefronts`, `LDSBankConflict` and `VALUInsts`. These spellings
   are declared by the selected SDK's gfx1100 → gfx11 → common metric closure.
   Revalidate that closure when changing SDK versions; do not transplant gfx906
   groups. In this closure, `VALUBusy`, `SALUBusy`, `MemUnitStalled`,
   `VALUUtilization`, `FlatVMemInsts` and `WriteSize` are unavailable.
6. Require positive GPU activity and wave counts for each nonempty collected
   dispatch. Zero LDS conflicts can be valid; all-zero activity counters are
   unusable evidence. Preserve raw diagnostics and report unavailable metrics
   explicitly. Never relabel `GPU_UTIL`, dependency waits or issue waits as
   VALU utilization or compute throughput.
7. Restore the original power state before canonical unprofiled timings. A
   counter run's stable clock and profiler serialization must not supply a
   timing label. Retain the before/during/after power-state receipt beside the
   exact binary, source, device and counter evidence.

The common NativeQuantised collector owns this scope for authenticated gfx1100
requests. Use `--sudo-rocm-power-control` when only AMD SMI mutations require
privilege; `rocprofv3` and the trainer keep their original user environment.
`--sudo-tool` separately elevates the profiler. PAM can inject variables from
`/etc/environment` after an outer `env -u`, so elevated ROCm launches must clear
`HSA_OVERRIDE_GFX_VERSION` after sudo as the common collector does. Authenticate
the loaded SDK/runtime and native participant in the launched process. A skipped
trainer or empty selected region is failed evidence, even with a zero exit code.
Power restoration failure stops collection; do not launch another request under
an unverified power state.

Inspect the final gfx1100 kernel descriptor as well as resource metadata.
Logical `.vgpr_count` / HIP function register usage can be smaller than the
physical allocation encoded by `COMPUTE_PGM_RSRC1`; rocprofiler can report the
latter. Record both instead of treating the difference as instrumentation or
silently choosing the smaller value. Interpret the descriptor using its actual
compiled wave32/wave64 contract, and use the loaded function's occupancy query
and spill audit. Keep logical LDS bytes distinct from physical allocation:
gfx1100 rounds the dispatch's group-segment bytes to 512-byte units. The
`GRANULATED_LDS_SIZE` unit is 128 **DWORDs**, not 128 bytes; see the
[LLVM kernel-descriptor definition](https://rocm.docs.amd.com/projects/llvm-project/en/docs-6.2.4/LLVM/llvm/html/AMDGPUUsage.html#amdgpu-amdhsa-compute-pgm-rsrc2-gfx6-gfx11).
Match compiler and symbol metadata exactly, include any dynamic LDS from the
dispatch, then check the profiler's allocated size using that granularity.
Use a non-aligned size in reader regressions: 5968 logical bytes allocate 6144,
while 3664 allocate 4096. Aligned examples can conceal a DWORD/byte error.
Native wave64 WMMA is supported, even though some WMMA builtin
guides describe only wave32; [AMD's WMMA reference](https://gpuopen.com/learn/wmma_on_rdna3/)
documents both wave sizes and the dense INT8 rate of 512 operations/CU/clock.
Use actual CU count and the declared clock denominator for peak comparisons,
with useful `2*M*N*K` work and complete projection costs kept visible.
Authenticate the compute-unit granularity as well as the count. HIP's
`hipDeviceAttributeMultiprocessorCount` reports CUs in CU mode and WGPs in
WGP mode; one WGP contains two CUs. Retain the raw HIP count and the physical
CU count from same-SDK AMD SMI ASIC metadata, then apply a per-CU or per-WGP
operation rate consistently. Mixing a WGP count with a per-CU rate halves the
denominator and falsely doubles utilization. Record the native peak-clock
authority separately from instantaneous clocks and profiling power policy.

For a captured-graph or collective stall, use
[passive HIP/HSA stall inspection](references/hip-captured-stall-inspection.md).
Preserve the failed production process before adding instrumentation: a rank
waiting in a collective is not evidence that the collective caused the stall.
The reference covers exact-runtime provenance, CPU queue/signal metadata,
ROCgdb dispatch snapshots and fresh-lifetime validation.

- **Prefer `rocprofv3 --attach` for live multi-rank / `llaminar2` profiling.**
  Start `llaminar2` normally (with its native MPI/NUMA bootstrap, saved plan,
  and `ROCP_TOOL_ATTACH=1` in the target's environment so `rocprofiler-register`
  spawns the `rocp-bg-attach` listener thread), wait for steady-state
  decode/prefill, and attach to the target execution rank PID so startup, weight
  prep, and warmup are excluded without altering MPI binding:
  ```bash
  # Launch target with ROCP_TOOL_ATTACH=1, then attach to the worker rank PID:
  env -u HSA_OVERRIDE_GFX_VERSION "${ROCM_PATH}/bin/rocprofv3" \
    --attach <rank-pid> --attach-duration-msec 2500 --attach-children=false \
    --attach-sync-output --kernel-trace --stats --output-format csv \
    --output-directory /tmp/rocm-attach --output-file rank1
  ```
  `rocprofv3` emits `<prefix>_kernel_stats.csv` and `<prefix>_kernel_trace.csv`
  (or a `rocpd` SQLite DB convertible via `rocpd2csv` / `rocpd2summary`). On
  large captured graphs, profiler callback flushes introduce periodic inter-node
  gaps in `kernel_trace.csv`; sum of kernel durations in `kernel_stats.csv`
  attributes pure GPU kernel time, while unprofiled Release runs remain the sole
  wall-clock throughput authority.
- **Launch-time profiling (`rocprofv3 ... -- <cmd>`).** Resolve `rocprofv3`
  from `${ROCM_PATH}/bin/rocprofv3` (never legacy `/usr/bin/rocprof`), always
  include the `--` separator before the executable, clear
  `HSA_OVERRIDE_GFX_VERSION`, and set `HSA_TOOLS_ROCPROFILER_V1_TOOLS=0`.
  - For MPI jobs launched under `mpirun`, place `rocprofv3` inside `mpirun` and
    filter ranks with `--profile-mpi-ranks <spec>` (e.g. `--profile-mpi-ranks 0`).
  - Pass `--no-mpi-bootstrap` only when wrapping a single-rank `llaminar2`
    process directly under `rocprofv3`; never use it for production or canonical
    benchmark timing, and never pass it to standalone test/perf binaries.
  - Set `LLAMINAR_PROFILER_NORMAL_EXIT=1` when launch-profiling the `llaminar2`
    CLI so `_exit` does not discard profiler finalizers.
- Preserve `LLAMINAR_*`, `HSA_*`, and `ROCR_*` variables with `sudo -E` only on
  hosts that require privilege escalation (ordinary `sudo` strips them, and PAM
  can re-inject `HSA_OVERRIDE_GFX_VERSION` from `/etc/environment`, so clear it
  *after* `sudo`).
- Write `rocprofv3` databases, CSVs, traces, extracted code objects, and
  disassembly under an explicit result directory outside the repository.
- Use one exact kernel/ISA/shape/M candidate per profiler launch. Treat
  `rocprofv3` timing and counters as diagnostic evidence beside the unprofiled
  canonical timing corpus; never train dispatch on profiler overhead or replay
  duration.

For a planned MPI deployment, follow the shared
[execution-rank attachment procedure](../cuda-tuning/SKILL.md#profiling-an-automatically-planned-mpi-topology):
save an unprofiled plan, map its domain `owner_rank` through
`execution_rank_selection`, and attach to that **discovery** process. Launch
rank, log rank, socket and continuation/follower role are not interchangeable.
An incorrectly selected process can expose ROCm startup probes and no inference
kernels, even though retained HIP graph tracing works. Keep the production MPI
binding and apply the saved plan for profiling; never let profiler overhead
alter automatic topology selection.

For native API/copy attribution without additional Llaminar GPU timing events,
omit `stage_gpu` and `mtp_stage_gpu` from `LLAMINAR_PERF_STATS_FILTER` as well
as leaving the GPU timing switches off. A stage-family filter independently
opts into timing; `LLAMINAR_PERF_STATS_GPU_STAGE_TIMING=0` does not negate it.
Confirm the export has no GPU-stage timing rows. Otherwise profiling-event
waits can change the apparent host submission and prefix-harvest critical path.
Use `--hip-runtime-trace --memory-copy-trace` alongside `--kernel-trace` to
distinguish native submission, DMA, and compute intervals; never add their
overlapping totals or substitute instrumented throughput for canonical timing.

For launch-time whole-model tracing inside a resolved rank:

```bash
env -u HSA_OVERRIDE_GFX_VERSION HSA_TOOLS_ROCPROFILER_V1_TOOLS=0 \
  LLAMINAR_PROFILER_NORMAL_EXIT=1 \
  "${ROCM_PATH}/bin/rocprofv3" --kernel-trace --stats \
    --output-format rocpd csv --output-directory <result-dir> \
    -- ./build_v2_release/llaminar2 benchmark --config <plan.json> \
      --no-mpi-bootstrap <exact-workload>
```

Check the resulting dispatch records for real inference kernels on the intended
agents, not merely startup probes. Direct `csv` output is convenient for quick
inspection while `rocpd` SQLite is the primary native format (convertible via
`rocpd2csv` / `rocpd2summary` / `rocpd2pftrace`). Database/report generation
after device shutdown is profiler overhead, not model loading or inference.
Persistent waits and summed parallel-agent durations are not a critical-path
measurement.

Setting `HSA_TOOLS_ROCPROFILER_V1_TOOLS=0` before launch keeps the runtime
environment immutable across metadata discovery (otherwise ROCProfiler-SDK sets
it lazily on HSA table registration); modern `rocprofv3` tracing remains
enabled. Do not weaken the runtime environment guard to accommodate a late
profiler mutation. Run `v2_perf_native_context_source_probe --device rocm:N --key-only`
under `rocprofv3` to verify this boundary without loading model weights.

Captured auxiliary-stream kernels can be attributed to the parent replay's
stream ID in the dispatch trace. A shared `stream_id` therefore does not prove
serialization. Establish overlap from same-agent start/end intervals and the
captured event DAG; verify the producer, independent work, and final join all
belong to the same retained executable. Report the intersecting intervals
separately from whole-request throughput, and keep profiler runs out of timing
comparisons.

---

## Step 0: Measured gfx906 MI50 reference

This reference describes the measured MI50 configuration. Read actual CU/LDS
limits from the immutable hardware inventory and compiler resource metadata;
do not transplant these counts or occupancy thresholds to RDNA or other cards.

| Parameter | Value | Why it matters |
|-----------|-------|----------------|
| CUs | 60 | Grid sizing across CUs |
| SIMDs/CU | 4 | One wavefront (64 lanes) per SIMD |
| VGPRs/SIMD | 256 | **Determines occupancy** (waves/SIMD = floor(256/VGPRs-per-wave)) |
| LDS/CU | 64 KB | Shared across workgroups on a CU |
| L1 I-cache | 16 KB/CU | **Constrains loop-body ISA size** (branch bloat hurts) |
| L2 | 4 MB shared | Caches the A tile (128×K fits for K≤8192) |
| Wavefront | 64 threads | One instruction = 64 lanes |
| `v_dot4_i32_i8` | 1/cycle/lane | gfx906's VNNI (`vpdpbusd` equivalent) |

**Measured gfx906 occupancy ladder:** 1-64 VGPRs → 4 waves; 65-84 → 3; 85-128 → **2 (the sweet spot for
M128×N128 INT8 GEMM, matches CK)**; 129-256 → 1 (catastrophic — no latency hiding).
Below 2 waves nothing else matters; going from 2 waves to "perfect scheduling" gave
**zero** measurable gain on this workload.

---

## Step 1: Build the dispatch-comparison benchmark

```bash
unset HSA_OVERRIDE_GFX_VERSION
cmake -B build_v2_release -S src/v2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DHAVE_ROCM=ON -DROCM_PATH=/opt/rocm-sdk \
  -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
cmake --build build_v2_release --target v2_perf_rocm_prefill_dispatch_comparison --parallel
```

The gfx906 reference benchmark instantiates **native variants (V1-V7) and CK in one executable**, which
is exactly what makes comparative disassembly and A/B benchmarking fast.

---

## Step 2: Get the truth with `rocprofv3` (NOT wallclock)

```bash
RESULT=/tmp/rocm-dispatch-profile
rm -rf "$RESULT"

env -u HSA_OVERRIDE_GFX_VERSION HSA_TOOLS_ROCPROFILER_V1_TOOLS=0 \
  "${ROCM_PATH:-/opt/rocm-sdk}/bin/rocprofv3" \
    --kernel-trace --stats --output-format csv \
    --output-directory "$RESULT" --output-file dispatch \
    -- ./build_v2_release/tests/v2/v2_perf_rocm_prefill_dispatch_comparison \
      --gtest_filter="*WideTileVariantComparison*"

# Aggregate per-kernel GPU time (per-dispatch rows are in dispatch_kernel_trace.csv)
column -t -s, < "$RESULT/dispatch_kernel_stats.csv"
```

`dispatch_kernel_stats.csv` gives the real GPU kernel time, excluding host
overhead and PCIe. Rank kernels by per-dispatch GPU time; that is your
optimization target list. To list supported counters for the current GPU and
SDK, run `"${ROCM_PATH:-/opt/rocm-sdk}/bin/rocprofv3" --list-avail` (or
`rocprofv3-avail`).

> ⚠️ If two variants have nearly identical wallclock but you suspect a kernel
> difference, trust `rocprofv3`. Wallclock convergence on PCIe-bound harnesses
> can mask real kernel deltas.

Force a specific variant with env vars when isolating:

| Variable | Effect |
|----------|--------|
| `LLAMINAR_ROCM_WIDE_TILE_V7=1` | Force V7 |
| `LLAMINAR_ROCM_WIDE_TILE_V6=1` … `_V2=1` | Force V6 … V2 |

### Subphase X-Ray inside persistent megakernels

When tuning monolithic cooperative megakernels where `rocprofv3` reports only
the outer dispatch duration (or when direct `rocprofv3` launch wrapping conflicts
with `NativeCPUPlacement` or injects captured-graph callback gaps), use the
temporary in-kernel **`s_memrealtime` / `wall_clock64()` X-Ray** workflow in
[`references/in-kernel-xray.md`](references/in-kernel-xray.md):

- Sample `__builtin_amdgcn_s_memrealtime()` (fixed-frequency wall clock — never
  `clock64()` / `s_memtime`) on lane 0 of selected representative CTAs outside
  inner K-loops, bracketing both compute phases and `grid.sync()` waits across
  all TP ranks (`device_id 0..N-1`).
- Convert ticks to microseconds using `hipDeviceAttributeWallClockRate` (e.g.,
  `25 MHz` = `40 ns/tick` on `gfx906`, `100 MHz` = `10 ns/tick` on `gfx1100`).
- **Dump before `hipDeviceReset()`** (never in `std::atexit()`, which executes
  after Llaminar's exclusive runtime teardown wipes `__device__` globals), then
  immediately revert every temporary probe and dump hook before benchmarking or
  committing.

### Isolate one production-shaped launch

Whole-graph PerfStats identifies the expensive captured fragment. Attribute
individual kernels with `rocprofv3 --attach` on a live production run or with a
standalone performance harness that invokes the same backend entrypoint,
geometry, persistent scratch contract, and tensor format as production. Never
disable graph capture or select eager inference merely to make a profiler
attach: that measures a different engine.

Keep canonical timing unprofiled, then gather timing, counters, and ISA in a
separate deterministic `rocprofv3` invocation for that exact candidate. Read
[`references/rocprof-isolated-kernel.md`](references/rocprof-isolated-kernel.md)
for the tested counter passes, `--kernel-include-regex` /
`--kernel-iteration-range` selection, `--hip-graph-trace` record association,
metric interpretation, wave64 vectorization checks, and `.hip_fatbin`
code-object extraction. Authenticate each graph launch's dispatch count before
excluding preparation or oracle work from attribution.

For ROCm FlashAttention2, build
`v2_perf_rocm_flash_attention_prefill` and use its exact-candidate test so one
profiler invocation contains one captured transaction and no unrelated model
work. Select the production geometry explicitly: `qwen7_tp1` exercises the
packed device-direct branch, `qwen27_tp4` exercises long-context partition
publication/reduction, and `qwen35_tp8` exercises replicated GQA. For example:

```bash
env -u HSA_OVERRIDE_GFX_VERSION HSA_TOOLS_ROCPROFILER_V1_TOOLS=0 \
  LLAMINAR_ROCM_FA2_PROFILE_GEOMETRY=qwen7_tp1 \
  LLAMINAR_ROCM_FA2_PROFILE_M=128 \
  LLAMINAR_ROCM_FA2_PROFILE_KV=8192 \
  LLAMINAR_ROCM_FA2_PROFILE_CAPACITY=131072 \
  LLAMINAR_ROCM_FA2_PROFILE_FORMAT=FP16 \
  LLAMINAR_ROCM_FA2_PROFILE_MODE=context \
  "${ROCM_PATH:-/opt/rocm-sdk}/bin/rocprofv3" \
    --kernel-trace --stats --output-format csv \
    --output-directory /tmp/rocm-fa2-qwen7 \
    -- ./build_v2_release/tests/v2/v2_perf_rocm_flash_attention_prefill \
      --gtest_filter=ROCmFlashAttentionContextParallelPerf.ExactCandidateProfilerLaunch
```

Use `LLAMINAR_ROCM_FA2_PROFILE_PHASE_BLOCKS`,
`LLAMINAR_ROCM_FA2_PROFILE_SLOTS`,
`LLAMINAR_ROCM_FA2_PROFILE_REDUCER_WAVEFRONTS`, and
`LLAMINAR_ROCM_FA2_PROFILE_REDUCER_BLOCKS` only to isolate a measured tournament
candidate. Leave them unset to profile the installed capture-time policy.

---

## Step 3: ISA deep-dive (occupancy + scheduling)

`rocprofv3` tells you *which* kernel is slow; the ROCm LLVM toolchain tells you
*why*. HIP binaries and `.hip.o` objects store multi-arch device bundles in
`.hip_fatbin`. Extract the actual native target's code object and verify its
target, wave width, and resource/spill metadata. Pass a distinct positional host
output (`/dev/null`) to `llvm-objcopy --dump-section` so LLVM never rewrites the
input ELF or replaces a symlink.

```bash
LLVM="${ROCM_PATH:-/opt/rocm-sdk}/llvm/bin"
BINARY=build_v2_release/tests/v2/v2_perf_rocm_prefill_dispatch_comparison
ARCH=gfx906   # replace with actual target from --list below (e.g. gfx1100)

# 1. Extract .hip_fatbin and list / unbundle the exact target code object
"$LLVM/llvm-objcopy" --dump-section=.hip_fatbin=/tmp/fatbin.bin "$BINARY" /dev/null
"$LLVM/clang-offload-bundler" --list --type=o --input=/tmp/fatbin.bin
"$LLVM/clang-offload-bundler" --unbundle --type=o \
  --targets="hipv4-amdgcn-amd-amdhsa--${ARCH}" \
  --input=/tmp/fatbin.bin --output=/tmp/co.elf

# 2. Read per-kernel resource & spill metadata (VGPR / SGPR / spills / LDS)
"$LLVM/llvm-readelf" --notes /tmp/co.elf 2>/dev/null | awk '
  /\.name:/{name=$2} /\.vgpr_count:/{vgpr=$2} /\.vgpr_spill_count:/{vsp=$2}
  /\.sgpr_count:/{sgpr=$2} /\.sgpr_spill_count:/{ssp=$2}
  /\.group_segment_fixed_size:/{lds=$2} /\.private_segment_fixed_size:/{priv=$2}
  /\.wavefront_size:/{printf "%-60s VGPR=%-3s(sp=%s) SGPR=%-3s(sp=%s) LDS=%-6s PRIV=%s\n",substr(name,1,60),vgpr,vsp,sgpr,ssp,lds,priv}'

# 3. Full disassembly (or pass --disassemble-symbols='<mangled-name>')
"$LLVM/llvm-objdump" -d --mcpu="$ARCH" /tmp/co.elf > /tmp/disasm.txt

# 4. Locate kernels
grep -n '<_Z' /tmp/disasm.txt | head -40
```

The unprofiled benchmark, `rocprofv3` evidence, and static ISA must always
describe the same compiled candidate. For RDC/multi-note DSO audits and
`rocpd` code-object URI extraction, see
[`references/rocprof-isolated-kernel.md`](references/rocprof-isolated-kernel.md#code-object-extraction-hip_fatbin).

### Read the metadata FIRST

For the gfx906 reference, inspect VGPR/SGPR/LDS before reading instructions.
These thresholds are target-specific; use the other target's actual allocation
and occupancy evidence rather than this table:

| Symptom in metadata | Diagnosis | Fix |
|---------------------|-----------|-----|
| VGPR ≥ 129 (1 wave) | register explosion (e.g. V4: 256 VGPRs + 118 spills) | add `__launch_bounds__(256, 2)`; stop full-unrolling the inner loop |
| VGPR 85-128 (2 waves) | the gfx906 sweet spot — good | only algorithmic/structural wins left |
| Spills > 0 | inner loop unrolled with too many live accumulators | `#pragma clang loop unroll(disable)` or `unroll_count(2)` |
| LDS > 32 KB | limits workgroups/CU | shrink KT or move A to L2 instead of LDS |

### Locate a kernel by distinctive symbol fragment

| Grep pattern | Kernel |
|--------------|--------|
| `qgemm_int8_vnni_wide_tile_v5` | native V5 |
| `Li256E.*Lb1ELb0E.*PassThrough` | CK 128×128, HasMainK=true, no padding (hot path) |
| `Li64E` / `Li32E` | CK 64×64 / 32×32 (medium / decode) |

### Instruction census within a kernel's line range

```bash
START=18369; END=22092  # from the grep above
for pat in v_dot4_i32_i8 ds_read_b128 ds_read_b32 ds_write s_barrier \
           s_waitcnt s_nop s_cbranch buffer_load s_swappc; do
  printf "%s: " "$pat"
  awk "NR>=$START && NR<=$END" /tmp/disasm.txt | grep -c "$pat"
done
```

What to read for:
- `s_barrier` count → loop structure. Double-buffered (CK, V3-V7) ≈ 3 barriers;
  single-buffered (V1) = 2 per iteration.
- `s_cbranch` count → boundary-check bloat. High branch count in the hot loop wastes
  the 16 KB L1 I-cache (V5 had 15 fast-path + 84 boundary-path = 99 branches/iter).
- `s_nop` → wasted cycles (fewer is better; CK had 2 in the entire kernel).
- `s_swappc` → subroutine calls (only V1; inline everything in the hot loop).
- `s_waitcnt lgkmcnt(N)` with N>0 between `ds_read`/`v_dot4` → **progressive waits =
  good pipelining** (CK keeps ~5 LDS reads in flight at all times).

---

## Step 4: gfx906 reference tuning sequence

Use these measured gfx906 techniques as candidate hypotheses. Qualify launch
bounds, buffering and occupancy independently on each new target.

1. **Target-appropriate launch bounds.** Inspect the selected compiler's final
   allocation and actual occupancy. In the gfx906 reference, unbounded V4 used
   256 VGPRs plus spills, leaving one wave and losing to V1. Do not assume that
   the same bound or register threshold is economical on another architecture.
2. **LDS double-buffering.** Ping-pong even/odd buffers: compute buf[cur] while loading
   buf[nxt], one `__syncthreads()` between. Kills the serial load→barrier→compute cycle.
3. **Inner-loop unroll control.** `#pragma unroll` → VGPR explosion (V4). Prefer
   `unroll(disable)` (V5: clean 117 VGPRs) or `unroll_count(2)` (V6). On gfx906 these two
   gave **identical** performance — don't over-invest here once you have 2 waves.
4. **Progressive `s_waitcnt`** — let the compiler keep 5-6 LDS reads in flight; don't force
   `lgkmcnt(0)`.
5. **Register recycling** — reuse a `v_dot4` source VGPR as an accumulator/load target once
   dead; this is how CK fits 64 accumulators in 128 VGPRs.
6. **16-byte vectorized load/store** — `uint4` reinterpret_cast → `global_load_dwordx4` /
   `ds_write_b128` / `ds_read_b128`. 4× scalar throughput.
7. **Safe-tile split (the V7 winner)** — split the tile loop into a *safe* phase (loads
   provably in-bounds → unconditional vectorized loads, zero branches) and a *boundary*
   phase (full checks + scalar fallback, runs 0-2 tiles or never for aligned shapes). For
   aligned LLM shapes (e.g. N=18944 % 128 == 0) the boundary loop is dead code and the hot
   loop's ISA is maximally tight in the 16 KB I-cache. This was the structural change that
   closed the last 6.6% — **where you branch matters more than how you compute.**

---

## Step 5: Validate (correctness + the right benchmark)

```bash
# Re-run the dispatch comparison and confirm rocprofv3 GPU time improved
env -u HSA_OVERRIDE_GFX_VERSION HSA_TOOLS_ROCPROFILER_V1_TOOLS=0 \
  "${ROCM_PATH:-/opt/rocm-sdk}/bin/rocprofv3" \
    --kernel-trace --stats --output-format csv \
    --output-directory /tmp/rocm-dispatch-check --output-file dispatch \
    -- ./build_v2_release/tests/v2/v2_perf_rocm_prefill_dispatch_comparison \
      --gtest_filter="*WideTileVariantComparison*"
column -t -s, < /tmp/rocm-dispatch-check/dispatch_kernel_stats.csv

# Run ROCm replay regressions, ProductionTestPreflight, and static policies
env -u HSA_OVERRIDE_GFX_VERSION ctest --test-dir build_v2_integration \
  -L ProductionTestPreflight --output-on-failure
```

Accept a change only if **`rocprofv3` per-dispatch GPU time** (or subphase X-Ray
on persistent megakernels) and unprofiled Release end-to-end timing improve
beyond noise AND all correctness gates pass (0-ULP replay tests,
`ProductionTestPreflight`, and the frozen-history PyTorch/HF KLD accuracy panel
— see `.agents/llaminar-testing/SKILL.md`). A wallclock-only improvement on a
PCIe-bound rig is not evidence. On GPUs with `auto` DPM clock floors, verify
end-to-end deltas via **balanced back-to-back `AB` + `BA` `libllaminar2_core.so`
swaps** on warm GPUs (see
[`references/in-kernel-xray.md`](references/in-kernel-xray.md#2-defeating-auto-dpm-clock-drift-ab--ba-paired-so-swap))
so SCLK drift cannot fabricate or hide a real delta.

Remember shape-dependence: V7/KT16 wins N-heavy shapes (FFN_Up, Gate, LM_Head), but
K-heavy shapes (FFN_Down, AttnOut) still favor V1/V3's simpler/tall-K geometry. Tune and
select per shape; don't assume one kernel wins everywhere.

---

## Step 6: Refresh NativeQuantised exact overlays

Use [NativeQuantised exact-overlay tuning](../nativequantised-gemm-tuning/SKILL.md).
Generic fitting is retired. The shared inventory owns every model, physical
TP-shard and applicable source-format obligation. Preserve the installed
runtime generic program and unrelated exact rows when adding measured winners.
Do not let an emitter append unmeasured generic codebook supplements.

Keep all runtime discriminators, observed producer families and source aliases
in evidence. ROCm Q8 blockwise INT8 and low-bit NativeQuantised launches have different
candidate controls. An Auto streaming family is not automatically a forceable
cooperative candidate. MTP grouped rows inherit the staged M1 arithmetic and
must match serial output bytes at every required M.

The canonical transaction records whether Auto uses a frozen installed base or
explicitly excludes generated lookup; do not mix those timing meanings. Native
FP32 cosine is only a health diagnostic for packed low-bit sources. Source byte
contracts, model parity and matched Release throughput gate promotion.

Collect profiler evidence outside canonical timing. Bracket one selected launch
with request-local ROCTx identity and retain ordered pipeline dispatches. On
gfx906 use compatible counter passes; do not combine TCC traffic metrics into
an unsupported PMC set. Authenticate raw reports and exact resource identity,
including VGPR/SGPR, LDS and private memory, before accepting a candidate.

Use the existing dense/MoE resumable prefill transactions and common exact
emitters. Run their validators, generated-codebook regressions, captured/eager
all-format kernels and grouped byte-equivalence tests. A partial or filtered
refresh remains explicitly partial until every declared cell is qualified.

### MTP verifier dispatch mode

ROCm grouped verifier kernels can be fast only if their generated small-M policy
also matches rowwise serial decode. The shared convention is
`ITensorGemm::beginVerifierDecodeEquivalentScope()`: stages keep the returned
RAII scope alive while running serial verifier replay or grouped verifier
publication. ROCm implements the scope by selecting the M=1 decode-equivalent
NativeQuantised policy. Do not call ROCm mode toggles directly from stage code, and
do not hide unsupported verifier modes behind quiet rowwise fallbacks.
For shared-expert MoE verifier rows, compare grouped publication against the
canonical M=1 GEMM/SwiGLU/down replay oracle unless a grouped decode shortcut
has already passed the same strict all-codebook gates.

After updating checked-in tables, run the affected ROCm GEMM/GEMV and
all-format verifier regressions, then the matched real-model performance and
numerical gates. Use the canonical exact transaction help for current CLI
arguments rather than the retired generic-training examples.

---

## gfx906 reference findings

1. **Profile before optimizing.** Per-dispatch `rocprofv3` attribution separates
   real GPU kernel gaps from PCIe/host overhead — without it you optimize the
   wrong phase.
2. **Occupancy is table stakes, not a differentiator.** Below 2 waves nothing matters;
   above it, scheduling perfection bought nothing here.
3. **The compiler is very good, but audit the ISA.** Check for LLVM hoisting
   `v_cvt_f32_f16` / scale conversions before barriers (inserting pre-barrier
   `s_waitcnt vmcnt(0)`), dynamic branches or unhoisted metadata inside
   2-in-flight loops forcing `SIInsertWaitcnts` back to `s_waitcnt vmcnt(0)`,
   register-copy prefetch stalls (`w0 = w1`), 16-entry VMEM FIFO saturation
   (8+ concurrent wide loads/SIMD), and `.text` bloat past MI50's L1 I-cache
   cliff (`~32 KB` on persistent decode megakernels).
4. **Compile-time specialization wins hot loops.** Safe-tile splitting and
   compact fast paths remove boundary branches and SGPR spills from the hot path.
5. **Match cache policy and VA layout to Vega20 memory hierarchy.** Power-of-two
   16B/32B streaming weight blocks (`Q8_0`, `Q4_K`, `Q5_K`, `IQ4_XS`, `IQ3_XXS`)
   benefit from non-temporal (`glc slc`) loads to preserve hot activations and
   KV cache in MI50's 4 MB L2, while 24B blocks (`Q6_K`) straddle 64B cache
   lines and prefer L2-cached loads. Multi-slab weights colliding modulo `4 GB`
   exceed Vega20's 4-way `UTCL2` (2 MB page TLB) and show up immediately in
   per-(layer, rank) X-Ray against `(VA >> 28) & 0xF` (see
   [`references/in-kernel-xray.md`](references/in-kernel-xray.md)).
6. **Wallclock on PCIe-bottlenecked systems is misleading** — always attribute
   kernels with `rocprofv3` / in-kernel X-Ray and confirm end-to-end gains with
   balanced `AB+BA` unprofiled Release runs.

---

## Quick reference — one-liners

```bash
ROCM="${ROCM_PATH:-/opt/rocm-sdk}"
LLVM="$ROCM/llvm/bin"

# 1. Per-dispatch GPU kernel time on an isolated harness
env -u HSA_OVERRIDE_GFX_VERSION HSA_TOOLS_ROCPROFILER_V1_TOOLS=0 \
  "$ROCM/bin/rocprofv3" --kernel-trace --stats --output-format csv \
    --output-directory /tmp/rocm-prof --output-file run \
    -- ./build_v2_release/tests/v2/v2_perf_rocm_prefill_dispatch_comparison \
      --gtest_filter="*WideTileVariantComparison*" && \
  column -t -s, < /tmp/rocm-prof/run_kernel_stats.csv

# 2. Live-attach to a steady-state llaminar2 rank (start target with ROCP_TOOL_ATTACH=1)
env -u HSA_OVERRIDE_GFX_VERSION \
  "$ROCM/bin/rocprofv3" --attach <rank-pid> --attach-duration-msec 2500 \
    --attach-children=false --attach-sync-output \
    --kernel-trace --stats --output-format csv \
    --output-directory /tmp/rocm-attach --output-file rank

# 3. Hardware counters for one kernel family / iteration (separate memory groups on gfx906)
env -u HSA_OVERRIDE_GFX_VERSION HSA_TOOLS_ROCPROFILER_V1_TOOLS=0 \
  "$ROCM/bin/rocprofv3" --kernel-trace --output-format csv \
    --kernel-include-regex '<demangled-kernel-regex>' --kernel-iteration-range 2 \
    --pmc Wavefronts VALUUtilization VALUBusy SALUBusy LDSInsts LDSBankConflict \
    --output-directory /tmp/rocm-pmc --output-file pmc \
    -- ./build_v2_release/tests/v2/<isolated-perf-binary> --gtest_filter='<ExactTest>'

# 4. Extract .hip_fatbin code object, resource/spill metadata, and ISA (replace gfx906 as needed)
BINARY=build_v2_release/tests/v2/v2_perf_rocm_prefill_dispatch_comparison
ARCH=gfx906
"$LLVM/llvm-objcopy" --dump-section=.hip_fatbin=/tmp/fatbin.bin "$BINARY" /dev/null
"$LLVM/clang-offload-bundler" --unbundle --type=o \
  --targets="hipv4-amdgcn-amd-amdhsa--${ARCH}" --input=/tmp/fatbin.bin --output=/tmp/co.elf
"$LLVM/llvm-readelf" --notes /tmp/co.elf 2>/dev/null | awk '
  /\.name:/{n=$2}/\.vgpr_count:/{v=$2}/\.vgpr_spill_count:/{vs=$2}
  /\.sgpr_count:/{s=$2}/\.sgpr_spill_count:/{ss=$2}/\.group_segment_fixed_size:/{l=$2}
  /\.wavefront_size:/{printf "%-60s VGPR=%-3s(sp=%s) SGPR=%-3s(sp=%s) LDS=%s\n",substr(n,1,60),v,vs,s,ss,l}'
"$LLVM/llvm-objdump" -d --mcpu="$ARCH" /tmp/co.elf > /tmp/disasm.txt

# 5. Preflight & replay verification
env -u HSA_OVERRIDE_GFX_VERSION ctest --test-dir build_v2_integration \
  -L ProductionTestPreflight --output-on-failure
```
