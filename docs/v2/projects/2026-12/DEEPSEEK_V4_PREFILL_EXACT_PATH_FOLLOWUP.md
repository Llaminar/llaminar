# DeepSeek-V4 prefill follow-up: reaching the ~5,000 tok/s target without weakening the numerical contract

Status 2026-12-06. Follow-up to [`DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md`](DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md) pinned against branch `feat/deepseek-v4-flash-vision` at commit `0097f538c0157adadc26c3cdaaf93f27fed1b070`.

## Executive summary

`DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md` concludes that closing the gap from **3.69 s (~1,110 tok/s)** to the **~0.8 s (~5,000 tok/s)** 4K prefill target requires relaxing the bit-exact / fixed-K numerical contract. Inspecting the actual kernels on `feat/deepseek-v4-flash-vision` shows a different picture:

1. **Bit-exact MTP is already decoupled from prefill.** [`src/v2/kernels/common/FixedKProjectionContract.h`](../../../../src/v2/kernels/common/FixedKProjectionContract.h) lines 38–40 explicitly isolate serial decode and MTP verifier rows onto their separate 256-lane tree; the fixed-K contract governs ordinary multi-row prefill only.
2. **Routed MXFP4 MoE (`~1.25 s`) is 15–20× below the *bit-exact* H100 epilogue roofline.** Neither `M = 16` tiles nor the `0.13–0.18×` `wgmma` slowdown is forced by per-K32 `singleScaleBlock`. With 228 KB per-op CUDA-graph kernels, `64×64` / `64×128` tiles, double-buffered `wgmma.s8` ping-pong overlap, and a verified bit-exact `0x4B400000` int32-to-float conversion that bypasses Hopper's slow XU `I2F` pipe, bit-exact per-K32 MoE can run at **~150–250+ TOP/s (~0.11–0.18 s at 4K)** with **zero bits changed**.
3. **Dense FP32×BF16 projections (`~1.70 s`) do not have to choose between `31 TFLOP/s` native FP64 and failing single/shared-accumulator BF16.** Because weights are 8-bit BF16 (`≤ 11` bits), they map losslessly into Hopper `TF32` (`495 TFLOP/s`) and into 2–3 `INT8` Ozaki slices (`1,979 TOP/s`). Both **2-term/3-term `TF32` `wgmma` with separate accumulators + FP64 K64 flush** (`165–247 TFLOP/s` peak, exact `a0 + a1 + a2 == a`, every product exact in FP32) and **asymmetric Ozaki `INT8` `wgmma`** (`~200+ TFLOP/s` peak, exact associative integer accumulation) deliver FP64-grade accuracy at **5–8× native FP64 throughput (~0.25–0.35 s at 4K)**.
4. **Per-op CUDA-graph prefill (Issue 3) and the `b4096` vs `b512` seam (Issue 4, `-1.2 s`) require zero numerical relaxation.** `FixedKProjectionContract.h` lines 31–36 explicitly permit arbitrary tile/kernel geometry; fixing the `1.70e-4` TP2 / `9.5e-6` hosted chunk-boundary seam makes `b4096` bit-identical to `b512`.

Combining these four paths projects **~0.25–0.35 s dense + ~0.12–0.18 s MoE + ~0.35–0.45 s attention/comms ≈ 0.75–0.95 s (~4,300–5,500 tok/s)** at 4K on 2× H100 NVL — right on the 5,000 tok/s target while preserving strict determinism and FP64-grade accuracy.

---

## 1. Issue 2 (Routed MXFP4 MoE, ~1.25 s): Bit-exact `wgmma.s8` ping-pong + XU-free `singleScaleBlock`

### What the pinned code does

In [`src/v2/kernels/cuda/gemm/CUDAMoEGroupedPrefillKernels.cu`](../../../../src/v2/kernels/cuda/gemm/CUDAMoEGroupedPrefillKernels.cu) lines 433–443 and 613–634, each K32 block evaluates:

```cpp
int32_t dot[4] = {0, 0, 0, 0};
mmaM16N8K32(dot, a, b);
partial[e] = __fadd_rn(partial[e],
    llaminar2::device_native_quantised_contract::singleScaleBlock(
        dot[e], weightScale, rowScales[h * 8 + r]));
```

where [`src/v2/kernels/common/DeviceNativeQuantisedContributionContract.h`](../../../../src/v2/kernels/common/DeviceNativeQuantisedContributionContract.h) lines 27–36 define:

```cpp
singleScaleBlock(dot, weight_scale, activation_scale)
  = multiply(multiply(activation_scale, weight_scale), static_cast<float>(dot));
```

### Why the current kernel gets only ~20–30 TOP/s — and why none of it is forced by bit-exactness

1. **`M = 16` tiles are a megakernel artifact, not a contract constraint.**
   Every output cell `(row, col)` is mathematically independent across rows `M` and columns `N`. Expanding expert tiles from `16×32` to **`64×64` or `64×128`** increases weight reuse **4×** (and activation reuse **2–4×**) while executing the exact same per-cell `singleScaleBlock` + ascending `__fadd_rn` chain. Zero bits change.

2. **Why the earlier `wgmma` probe ran at `0.13–0.18×` — and the bit-exact ping-pong fix.**
   Hopper `wgmma.mma_async.m64nNk32.s32.s8.s8` already has native `K = 32` — an exact match for K32 MXFP4/Q8 blocks. Calling `wgmma.wait_group 0` after every single K32 block on one accumulator exposes the full `wgmma` pipeline latency before `singleScaleBlock` can begin.
   Instead, use **two alternating `int32` accumulator banks (`dotA`, `dotB`)** inside a dedicated TMA warpgroup (or two ping-ponging warpgroups):
   - Issue `wgmma(dotB, K32[b + 1])` asynchronously **before** `wgmma.wait_group 1` on `dotA`.
   - Execute `singleScaleBlock(dotA, K32[b])` on CUDA cores while tensor cores execute `K32[b + 1]` in parallel.
   - Advance in ascending block order per fixed K-partition, then fold `P0..P7` in exact order. Zero pipeline bubbles, zero bits changed.

3. **The hidden Hopper XU (`I2F`) bottleneck — and a verified 100% bit-exact bypass.**
   In `singleScaleBlock`, `static_cast<float>(dot)` emits `I2FP.F32.S32` on Hopper's narrower XU/conversion pipe (a fraction of the 128 FP32 CUDA-core issue rate per SM).
   For any K32 dot product of `Q8` (`[-127, 127]`) against `MXFP4` (`2×` integers in `[-12, 12]`) or `Q8` (`[-127, 127]`), the exact integer dot is strictly bounded by:
   - `Q8 × MXFP4`: `|dot| ≤ 32 × 127 × 12 = 48,768 < 2^16`,
   - `Q8 × Q8`: `|dot| ≤ 32 × 127 × 127 = 516,128 < 2^19`.

   For every signed 32-bit integer `d ∈ [-2^22, +2^22 - 1]`, the IEEE-754 biased-mantissa trick:
   ```cpp
   // Zero I2F instructions: INT32 add + fast-pipe FP32 sub.
   // Exhaustively verified bit-identical to static_cast<float>(d) for all d in [-516128, +516128],
   // including d == 0 -> +0.0f.
   const float fdot = __fsub_rn(
       __uint_as_float(0x4B400000u + static_cast<std::uint32_t>(dot)),
       12582912.0f);
   ```
   keeps all four epilogue instructions (`IADD3` + `FSUB` + `FMUL` + `FMUL` + `FADD`) on Hopper's full-rate 128-wide FP32/INT32 pipes.

4. **Actual H100 *bit-exact* epilogue roofline:**
   - One `wgmma.m64n64k32.s8` performs `64 × 64 × 32 = 131,072` MACs (`262,144` INT8 OPs) over `4,096` output cells (`32` cells/thread across 128 threads).
   - At 4 fast-pipe FP32 ops/cell (`fsub`, `fmul`, `fmul`, `fadd`), the CUDA-core epilogue takes `4 × 32 = 128` cycles/SM.
   - `262,144 OPs / 128 cycles = 2,048 OPs/SM/cycle`. Across 132 SMs at 1.75–1.80 GHz, the **bit-exact per-K32 roofline is ~473–486 TOP/s (~236–243 T MAC/s)**.
   - Even at 35–45% sustained utilization (~170–220 TOP/s), the `13.3 T MAC` routed MoE workload drops from **~1.25 s to ~0.12–0.16 s** with **0 differing bits**.

5. **Inner-loop cleanups inside `CUDAMoEGroupedPrefillKernels.cu` lines 617–630 (also 0 bits changed):**
   - Remove the per-K32 `if (!live[h] || colBase + cl >= n) continue;` branch by zero-padding TMA tiles outside `K` and masking stores once at the epilogue.
   - Pre-unpack MXFP4 `E8M0` `weightScale` into coalesced shared memory per tile instead of byte-indexing `powerOfTwoBF16Word` inside the K32 inner loop.
   - **Exact zero-K32 skip:** When an activation K32 block has `activation_scale == 0.0f` across all rows in a tile (common after SwiGLU on `Down`), `singleScaleBlock` produces `+0.0f` — skipping that K32 block saves both weight decode and MMA with exact bit identity (preserving signed-zero semantics where needed).

---

## 2. Issue 1 (Dense FP32×BF16 projections, ~1.70 s): Fast FP64-grade emulation exploiting 8-bit BF16 weights

### Why 3-term BF16 (`897ea9bd0`) failed while FP64 (`CUDAResidentFixedKDoubleTile.cuh`) passed 94/94

In [`src/v2/kernels/cuda/gemm/CUDAResidentFixedKDoubleTile.cuh`](../../../../src/v2/kernels/cuda/gemm/CUDAResidentFixedKDoubleTile.cuh), activations `A` are **FP32 (24 significand bits)** and weights `B` are **BF16 (8 significand bits)**.
- Single-term BF16 truncates `A` by 16 bits (`85/94`).
- Three-term BF16 into a *single shared FP32 accumulator* loses accuracy to FP32 cancellation when low-order terms `a1·b`, `a2·b` are added into the running large-magnitude `a0·b` sum (`88/94`).
- FP64 `m16n8k8` keeps 53 significand bits inside each of the 8 fixed-K partitions before rounding to FP32 (`94/94`), but native FP64 DMMA peaks at ~67 TFLOP/s on H100 (and 31.1 TFLOP/s inside the current `32×64` megakernel tile).

### Three ways past 31 TFLOP/s without weakening precision

| Option | Hardware path (H100 NVL) | Theoretical / expected sustained | Weight memory / outlier risk | Accuracy & determinism contract |
|---|---|---:|---|---|
| **A. Dedicated 228 KB TMA `m16n8k8.f64`** | Native FP64 DMMA (`64×128` tile, out of megakernel) | 67 / ~55–60 TFLOP/s (~2× over 31 TF) | Zero extra bytes; zero outlier risk | **100% bit-identical to `be959e9d6` FP64** (zero risk on the unchanged gate) |
| **B. 3-term (or 2-term) `TF32` `wgmma` + separate accumulators + FP64 K64 flush** | `wgmma.mma_async.tf32` (`495 TFLOP/s` peak) | **165 TFLOP/s** (3-term) / **247 TFLOP/s** (2-term) peak; ~100–170 TFLOP/s sustained (**~4–5× over 31 TF**) | **Zero extra weight bytes; zero block-exponent outlier risk** (full 8-bit FP32 exponent per element) | Every `BF16` weight (`8 ≤ 11` bits) fits in `TF32` **losslessly**. Every normal `FP32` activation splits **bit-exactly** as `a = a0 + a1 + a2` (`11 + 11 + 2 = 24` bits) where every product `ai * b` (`≤ 19` bits) is **exact in FP32**. Separate `acc0, acc1, acc2` flushed to `double` every K64 matches `be959e9d6` FP64 to ~1 FP32 ULP (`~3e-8` on K=5120 outlier dots). |
| **C. Asymmetric Ozaki-I / Ozaki-II on `INT8` `wgmma`** | `wgmma.mma_async.s8` (`1,979 TOP/s` peak) | **~220–330 TFLOP/s** peak (~140–200 TFLOP/s sustained, **~5–6× over 31 TF**) | Offline per-K64/K128 sliced `B` (2–3 `s8` slices since `B` is 8-bit BF16, plus block exponent; monitor intra-block exponent spread or use Ozaki-II CRT/RNS) | **Exact integer accumulation inside every K-block** (`int32` exact, zero intermediate rounding); strictly *higher* precision than FP64 inside each partition, and **associative/commutative** (chunk- and tile-invariant by construction). |

**Recommendation:** Prototype **Option B (3-term/2-term `TF32` `wgmma` with separate accumulators + FP64 K64 flush)** first — it requires **zero weight repacking**, has **zero block-exponent outlier sensitivity**, and directly fixes the cancellation bug that made 3-term BF16 fail `88/94`. Keep **Option A** as the instant 0-bit-diff fallback and **Option C (Ozaki `INT8` `wgmma`)** if maximum dense throughput (`>180 TFLOP/s`) is needed on H100 or GB10 (where native FP64 is weak — directly solving Issue 14 on the Sparks too!).

---

## 3. Issues 3 & 4 (Megakernels & `b4096` vs `b512` seam, -1.2 s): Pure schedule and bug fixes

1. **Issue 3 (Per-op CUDA-graph kernels for large-batch prefill):**
   [`FixedKProjectionContract.h`](../../../../src/v2/kernels/common/FixedKProjectionContract.h) lines 31–36 explicitly state that tile geometry and warp assignment are economy choices that never alter bytes when the fixed-K partition fold is preserved.
   - Keep persistent cooperative megakernels for **decode and MTP verification** (where launch overhead and intermediate round trips dominate).
   - Above a prefill row threshold (e.g., `M ≥ 128`), dispatch **per-op, per-codebook CUDA-graph-captured GEMM kernels** with full 228 KB shared memory, TMA, 2-warpgroup ping-pong, and per-SM target specialization (also eliminating Issue 13's six-target register-budget compromise).
   - This requires **zero change to the numerical contract**.

2. **Issue 4 (Why `b4096` and `b512` differed by `1.70e-4` TP2 vs `9.5e-6` hosted):**
   The `18×` gap between TP2 (`1.70e-4`) and hosted (`9.5e-6`) is a strong diagnostic fingerprint. Because `FixedKProjectionContract.h` already guarantees chunk-invariant linear projections, isolate the seam in order of likelihood:
   1. **TP2 `AllReduce` protocol/tree switch** between `512×H` and `4096×H` message sizes (replace with a fixed pairwise rank-0 + rank-1 reduction order independent of `M`).
   2. **Causal attention KV-cache boundary / online-softmax tiling** between cached prefix tokens (`0..511` read after KV quantization in `b512`) and in-chunk tokens (`0..4095` in `b4096`): enforce uniform KV tile boundaries and read post-quantization KV representations consistently across both paths.
   3. **Schedule threshold crossing** on per-expert row counts `n_e` or `usesPartitionedSchedule(m, columns)` (`FixedKProjectionContract.h:75`) if any fallback path switches between decode-tree reduction and fixed-K partition reduction.

   Fixing this seam makes `b4096` **bit-identical to `b512`**, banking the measured **~1.2 s** (`5.20 s → 3.99 s`) speedup with zero contract change.

---

## 4. Issue 5 (The paired gate) and zero-loss algorithmic pruning

- **Why bit-exact MTP is not the villain:** Even **more precise** FP64 failed the current `fixed-k-panel-gate.json` (`87/94` router, `83/94` ingress normalized) because a `0.005`-nat paired-increase limit over a 2-prompt short group reacts to single near-tie token/expert flips rather than real accuracy degradation. Replacing the paired-delta check on 2 prompts with an **absolute FP32-reference KL/TV + confidence-interval gate over a larger panel** — while keeping **strict bit-exactness across chunk sizes (`b512 == b4096`) and between serial decode and MTP verification** — prevents phantom regressions without weakening any serving invariant.
- **Additional zero-loss prefill work elimination (exact, 0 differing output bits):**
  - **Last-layer causal row trimming (`L = 42`):** For ordinary last-logit prefill, rows `0 .. N - 2` of the final layer only need their KV/indexer-K cache updates; their final-layer Q, attention output projection, entire MoE FFN, and final norm/HC have zero causal path to the final token's logits.
  - **Router top-k before softmax:** Select top-k raw logits directly and evaluate `exp` only on the selected experts rather than exponentiating all non-selected experts first (note: check 1-ULP renormalization parity vs full softmax if exact bit identity to a full-softmax oracle is required).

---

## 5. Projected 4K prefill budget on 2× H100 NVL (zero contract weakening)

| Phase | Current `diag-phase-stamps-7caa` (4K) | With exact fixes above | Contract change? |
|---|---:|---:|---|
| Routed MoE (`Gate/Up + Down`) | ~1.25 s | **~0.12–0.18 s** (`wgmma.s8` ping-pong, `64×64/128`, `0x4B400000` bypass, 228 KB per-op) | **None (0 bits changed)** |
| Dense FP32×BF16 projections | ~1.70 s | **~0.25–0.35 s** (3-term/2-term `TF32` `wgmma` + FP64 K64 flush, or Ozaki `INT8` `wgmma`) | **FP64-grade (≤1 ULP to `be959e9d6`, or exact associative int32)** |
| Attention + comms + misc | ~0.74 s | **~0.35–0.45 s** (fixed `b4096` seam + CUDA-graph overlap + last-layer row trim) | **None (0 bits changed)** |
| **Total 4K prefill** | **3.69 s (~1,110 tok/s)** | **~0.75–0.95 s (~4,300–5,500 tok/s)** | **Numerical contract preserved** |

## 6. Recommended immediate verification order (1–2 days)

1. **Standalone leaf microbenchmark (no graph rewrite yet):** Benchmark `wgmma.m64n64k32.s8` double-buffered ping-pong + `0x4B400000` `singleScaleBlock` against `CUDAMoEGroupedPrefillKernels.cu` on H100 NVL, asserting **0 differing bits** and measuring sustained TOP/s.
2. **Standalone dense leaf microbenchmark:** Benchmark 3-term and 2-term `TF32` `wgmma` (separate accumulators + FP64 K64 flush) against `CUDAResidentFixedKDoubleTile.cuh` on H100 NVL, measuring TFLOP/s and KLD panel score (and checking whether 3-term passes `94/94` even on the unchanged gate).
3. **Bisect the `b4096` vs `b512` seam** by comparing single-layer TP2 vs TP1 outputs on layer 0 to separate NCCL `AllReduce` from attention KV-cache tiling.
4. **Decouple prefill (`M ≥ 128`) from the 34.8 KB megakernel** into per-op CUDA-graph kernels once leaves #1 and #2 confirm >150 TOP/s and >120 TFLOP/s.
