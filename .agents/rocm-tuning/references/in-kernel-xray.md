# In-Kernel Subphase X-Ray for ROCm Persistent Megakernels

## When to Use In-Kernel X-Ray

Use temporary in-kernel `s_memrealtime` / `wall_clock64()` X-Ray instrumentation when:

1. **Attribution is needed *inside* a persistent cooperative megakernel.** `PerfStats` (`stage_gpu`) times whole captured graphs and `rocprofv3` times whole kernel dispatches, but neither splits a monolithic megakernel into subphases (e.g., `HC_Norm`, `HC_Down`, `HC_Up`, `Router`, `TopK`, `GateUp`, `Down`, `SharedDown`, `GDN_QKVZ`, `GDN_Rec`, `GDN_Out`, `QSA_Pre`, `QSA_Post`) or separates compute time from `grid.sync()` straggler wait time.
2. **Per-CTA or cross-rank skew must be exposed.** Comparing timestamps across representative CTAs (`bid == 0`, cohort boundaries, idle/prefetch CTAs, `bid == gridDim.x - 1`) and across all TP ranks (`device_id 0..N-1`) immediately exposes CTA stragglers, premature L2 prefetch starvation, and per-rank hardware anomalies (such as TLB aliasing).
3. **`rocprofv3` launch-time wrapping is blocked or perturbs captured-graph gaps.** Direct `rocprofv3 -- llaminar2` wrapping can conflict with `NativeCPUPlacement` worker-thread checks or inject periodic callback flushes between captured-graph nodes. In-kernel X-Ray runs inside the unmodified production captured HIP graph with near-zero perturbation.

> **Diagnostic-only invariant:** In-kernel X-Ray is strictly a temporary measurement probe. Always revert all X-Ray edits before canonical benchmarking, replay certification, or committing (`git diff` must contain zero X-Ray buffers, symbols, or dump hooks). Unprofiled Release runs remain the sole wall-clock throughput authority.

---

## Clock Source & Frequency Calibration

- **Use the fixed-frequency real-time GPU wall clock**: `__builtin_amdgcn_s_memrealtime()` (or HIP `wall_clock64()`). It ticks at a constant board/crystal frequency independent of dynamic shader clock (`SCLK`) DPM scaling, making durations comparable across CUs, ranks, and runs.
- **Do not use `clock64()` (`s_memtime`) for wall-time attribution**: shader clocks shift across discrete DPM states and are not synchronized across GPUs.
- **Always calibrate ticks-to-microseconds from device metadata**: query `hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device_id)` (never hardcode one card's frequency across architectures):
  - `microseconds = static_cast<double>(ticks) * 1000.0 / static_cast<double>(wall_clock_khz)`
  - Measured examples: `25,000 kHz` (`25 MHz` = `40 ns/tick`, `ticks / 25.0 = us`) on Vega20 (`gfx906` MI50/MI60); `100,000 kHz` (`100 MHz` = `10 ns/tick`, `ticks / 100.0 = us`) on RDNA3 (`gfx1100`).

---

## Capture-Safe, Low-Distortion Probe Pattern

### 1. Device-Side Storage (Zero Allocation, Zero Host Traffic)

Declare small fixed `__device__` accumulator arrays (e.g., `[kMaxLayers][kMaxSlots]`) in the diagnostic TU or a temporary header included by the target megakernel:

```cpp
// TEMPORARY DIAGNOSTIC PROBE ONLY — REVERT BEFORE COMMITTING
struct XRaySlot {
  unsigned long long ticks;
  unsigned long long count;
};
__device__ XRaySlot g_xray_slots[64][32];
```

Rules for zero distortion inside captured graphs:
- **Zero dynamic allocation and zero host transfers** during capture or replay.
- **Record on lane 0 (`threadIdx.x == 0`) of selected representative CTAs only** (e.g., `bid == 0`, one representative CTA per phase/cohort, the straggler boundary CTA, and `bid == gridDim.x - 1`), so probe writes never contend on HBM2/L2 or bloat inner compute loops.
- **Place probes strictly outside inner K-loops** — never inside a quantized dot-product loop where an extra 64-bit live value increases VGPR count, triggers register spills, or pushes a kernel over the L1 I-cache cliff.
- **Separate compute from barrier wait**: bracket each phase *and* each `grid.sync()` / `workgroupJoin()` individually:
  ```cpp
  unsigned long long t0 = 0, t1 = 0, t2 = 0;
  const bool probe = (threadIdx.x == 0 && (blockIdx.x == 0 || blockIdx.x == straggler_bid));
  if (probe) t0 = __builtin_amdgcn_s_memrealtime();
  runPhaseCompute(...);
  if (probe) t1 = __builtin_amdgcn_s_memrealtime();
  grid.sync();
  if (probe) {
    t2 = __builtin_amdgcn_s_memrealtime();
    // Phase compute = (t1 - t0); barrier wait / straggler skew = (t2 - t1).
    atomicAdd(&g_xray_slots[layer_idx][slot_compute].ticks, t1 - t0);
    atomicAdd(&g_xray_slots[layer_idx][slot_barrier].ticks, t2 - t1);
    atomicAdd(&g_xray_slots[layer_idx][slot_compute].count, 1ULL);
  }
  ```
- **Skip warmup tokens** (or run a fixed steady-state `-n 64` / `-n 128` decode and divide `total_ticks` by `count`) so graph capture and cold first-step effects do not skew per-token averages.
- **Audit VA / geometry alongside ticks when hunting per-(layer, rank) skew**: record compact per-layer metadata (such as `reinterpret_cast<uintptr_t>(weight_ptr) >> 28` for 256 MB / `mod 4 GB` bucket attribution, live `M`, or active expert counts) once per layer alongside ticks.

### 2. Critical Lifecycle Trap — Dump *Before* `hipDeviceReset()`

**Do not use `std::atexit()` to read `__device__` X-Ray symbols.** Llaminar V2's exclusive runtime retirement (`TransferEngine` / `GPUDeviceContextPool` / `ROCmBackend`) calls `hipDeviceReset()` during clean teardown *before* process exit, zeroing all `__device__` globals. An `atexit()` handler will either read all zeros or fail with an invalidated context.

Instead, during the temporary diagnostic run:
1. Hook a small host dump function **immediately before `hipDeviceReset()`** inside the ROCm device teardown path (iterating over the active device or gating on each rank's `device_id`).
2. Inside the dump hook (after the benchmark completes and streams are quiescent):
   - Query `hipDeviceAttributeWallClockRate` for exact tick conversion.
   - `hipMemcpyFromSymbol` the fixed `g_xray_slots` array to host stack/vector memory.
   - Print a structured per-layer and summed per-subphase table (`us/layer`, `ms/tok`, `barrier_wait_us`, and per-rank `min/mean/max`) to `stderr` or a dedicated `/tmp/...` log file.
3. **Immediately revert** both the kernel probes and the pre-`hipDeviceReset()` dump hook (`git checkout -- <probed files>`) once the log is captured.

---

## Interpreting the X-Ray Against Roofline

Sum each subphase across all layers (`sum_layers(avg_ticks / wall_clock_mhz) / 1000.0` = `ms/tok`) and compare against three numbers:

1. **Measured end-to-end unprofiled `p50` token latency**:
   - `unaccounted_ms = total_e2e_ms - sum(megakernel_ms) - sum(collective_ms) - sum(standalone_stage_ms)`
   - Large `unaccounted_ms` points to HIP graph inter-node dispatch overhead, excessive graph node count, or hidden host/scheduler gaps.
2. **Calibrated codebook-aware bandwidth roof for each subphase**:
   - Compute `effective_bw_gbs = subphase_weight_bytes / (subphase_ms * 1e6)`.
   - Compare against a proven HBM2-saturated kernel on the exact same GPU (e.g., `LMHead` `Q8_0` GEMV). If `LMHead` achieves `~730 GB/s` on MI50 while `HC_Up` or `GDN_QKVZ` achieves `~350–450 GB/s`, the gap is a memory-level-parallelism, coalescing, cache-policy, or stall bug — not a hardware limit.
3. **Barrier wait (`t2 - t1`) & cross-rank skew (`max_rank - min_rank`)**:
   - High `t2 - t1` on non-straggler CTAs means a small subset of CTAs is starving the rest of the grid (fix: rebalance CTA counts, move independent work like `SharedGateUp` / `Injection` / `SSMOut` prefetch onto idle CTAs before the barrier, or eliminate redundant `grid.sync()` calls).
   - High `max_rank - min_rank` inside a uniform TP-sharded layer points to a rank-specific stall such as `UTCL2` TLB aliasing, PCIe switch asymmetry, or uneven expert/tile ownership.

---

## Fast-Iteration Discipline Paired with X-Ray

### 1. One-Second Single-Object ISA Gate Before Linking or GPU Runs

Before rebuilding `llaminar2` or launching multi-GPU benchmarks, compile **only** the edited `.hip.o` translation unit and inspect the exact native target code object:

```bash
ninja -C <build-dir> src/v2/CMakeFiles/rocm_backend.dir/<path/to/Kernel.hip.o>

LLVM="${ROCM_PATH}/llvm/bin"
ARCH=gfx906   # or gfx1100
"$LLVM/llvm-objcopy" --dump-section=.hip_fatbin=/tmp/fb.o <Kernel.hip.o> /dev/null
"$LLVM/clang-offload-bundler" --unbundle --type=o \
  --targets="hipv4-amdgcn-amd-amdhsa--${ARCH}" --input=/tmp/fb.o --output=/tmp/co.elf

# Check .text size (KB), VGPR, SGPR, LDS, and private spills (must be 0B)
"$LLVM/llvm-readelf" -s /tmp/co.elf | awk '$4=="FUNC" && $3>0 && $8 !~ /\.kd$/ {printf "text=%6d B (%4.1f KB)  %s\n", $3, $3/1024.0, $8}' | sort -k2 -nr | head -n 12
"$LLVM/llvm-readelf" --notes /tmp/co.elf | awk '
  /\.name:/{n=$2} /\.vgpr_count:/{v=$2} /\.sgpr_count:/{s=$2}
  /\.private_segment_fixed_size:/{p=$2} /\.group_segment_fixed_size:/{l=$2}
  /\.kernarg_segment_size:/{printf "VGPR=%2d SGPR=%3d LDS=%5d PRIV=%dB  %s\n", v, s, l, p, substr(n,1,90)}'
```

Then disassemble the inner loop with `llvm-objdump -d --mcpu=$ARCH --disassemble-symbols='<sym>' /tmp/co.elf` and check:
- **`s_waitcnt vmcnt(N)` progression**: dynamic branches or unhoisted metadata loads inside a 2-in-flight software-pipelined loop cause LLVM's `SIInsertWaitcnts` pass to fall back to `s_waitcnt vmcnt(0)`, silently serializing the loop. Hoisting wave-uniform predicates and peeling steady-state pairs restores `vmcnt(2..6)`.
- **L1 I-cache budget**: avoid duplicating large helper bodies across compile-time paths.
- **Zero memory spills (`PRIV=0B`)** across every declared shipping target (`cmake/ROCmArchitectures.cmake`).

### 2. Defeating `auto` DPM Clock Drift (`AB` + `BA` Paired `.so` Swap)

AMD GPUs in `auto` DPM mode shift between discrete SCLK floors across minutes/hours (e.g., `~0.10–0.16 ms/tok` variance on MI50 pods), easily masking or fabricating a `0.05–0.15 ms/tok` delta if you compare against an earlier baseline run.

- Save the previous verified shared core (`cp <build>/src/v2/libllaminar2_core.so /tmp/lib_prev.so`) and the candidate (`lib_cand.so`).
- Run **back-to-back forward (`A -> B`) and reverse (`B -> A`)** Release benchmarks on warm GPUs by swapping `libllaminar2_core.so` in place, comparing the balanced `AB+BA` mean of `p50` and `mean` decode latency.
- Keep large multi-part GGUF models in local-NUMA `/dev/shm` tmpfs (when host RAM allows) during screening to eliminate NVMe and cross-socket UPI load jitter.
- Verify bit-exact deterministic token IDs and zero compatibility-layer dispatches (`compat == 0`) on every candidate before committing.

---

## Vega20 (`gfx906`) Hardware Cliffs Frequently Exposed by X-Ray

Validate these empirically on each target architecture; do not transplant thresholds blindly to RDNA:

1. **32 KB L1 I-cache cliff on persistent megakernels**: monolithic decode kernels crossing `32.0 KB` `.text` (e.g., `31.6 KB -> 32.9 KB` on MI50) can suffer immediate `+0.15–0.25 ms/tok` instruction-fetch regressions even at identical occupancy.
2. **16-entry VMEM FIFO saturation**: issuing 8+ concurrent wide global loads per SIMD in a tight quantized loop overflows MI50's VMEM issue queue and regresses; `2`-in-flight (`vmcnt(2..6)`) is typically the sweet spot.
3. **GFX9 `slc`-only (`aux=2`) vs `glc|slc` (`aux=3`) cache law**:
   - Use **raw buffer `slc`-only (`__builtin_amdgcn_raw_buffer_load_*(..., aux=2)`, NO `glc`)** (`SlcBufferView`) for quantized weights with intra-wave or cache-line reuse (straddling 24B `Q6_K`, `Q5_K`, `IQ3_XXS`, `Q8_0` blocks, and quantized scales): it keeps the 16 KB CU L1 TCP **enabled** (eliminating `2×` L1-bypassed overfetch on straddling/narrow loads; e.g., `Q5_K 553 -> 847 GB/s`, `Q6_K 624 -> 793 GB/s`) while keeping MI50's 4 MB L2 **100% bypassed** so hot activations and KV state stay resident in L2.
   - Keep **16B-aligned zero-reuse wide streams** (`HC_Up`, `HC_Down`, `Router`, and large streaming state buffers like GDN `recurrence_state`, `55 MB/tok`) on **non-temporal `glc|slc` (`aux=3` / `global_load/store_dwordx4 glc slc`)** so 16 waves do not thrash the 16 KB L1 TCP *or* the 4 MB L2. Never apply L1-cached `slc`-only to high-concurrency zero-reuse FP16/FP32 weight streams (`HC_Prefix` regresses when L1-cached).
4. **4-way `UTCL2` `mod 4 GB` 2 MB-page TLB aliasing**: when large weight slabs (e.g., `> 16 GB` MoE weights + `1.4 GB` dense weights) overlap modulo `4 GB` (`0x1_0000_0000`) within the same layer, active 2 MB-page ways exceed Vega20's 4-way L2 TLB, causing `+4–8 µs/layer` spikes on the colliding ranks. Plot per-(layer, rank) X-Ray latency against `(VA >> 28) & 0xF` to catch it immediately.
5. **Pre-barrier idle-CTA L2 flooding**: issuing megabytes of L2-cached weight prefetches on idle CTAs *before* a low-CTA reduction phase completes can queue the reduction CTAs' small hot reads behind the bulk prefetch burst. Keep small hot reads at the front of the queue (or use NT streaming / post-reduction prefetch).
6. **1-cycle GFX906 DPP vs `ds_bpermute`**: replacing multi-cycle `__shfl` / `__shfl_xor` (`ds_bpermute` + `lgkmcnt(0)`) reductions with single-cycle `gfx906` DPP primitives (`row_shl`, `row_shr`, `quad_perm`, XOR-1) cuts reduction latency and LDS traffic while keeping fixed-order 0-ULP determinism.
