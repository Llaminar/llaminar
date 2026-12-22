# QFN `2×RTX 3090 (sm_86) + 2×Xeon Gold 6238R` Roofline Tuning & Wave 5 Certification

> Companion to [`QFN_CUDA_SM86_ROOFLINE.md`](QFN_CUDA_SM86_ROOFLINE.md) for the composed `2×CUDA (TP=2) + 2×CPU (TensorSharded TP=2)` topology at `64K` context (`CUDA_VISIBLE_DEVICES=0,1`, `28` physical cores/socket, AVX-512 VNNI, `GOMP_SPINCOUNT=3000000`, `unset LLAMINAR_PERF_STATS_JSON`).

## 1. Empirical Hardware Calibration & Actual-Split Silicon Roof

Every ceiling below is anchored to direct microbenchmarks on this exact host (no synthetic scaling, no grading Hot-Prior against a Cold roof):

- **GPU tier (`2×RTX 3090`, `sm_86`, `24 GiB` GDDR6X/card, PXB PCIe Gen4 P2P):**
  - Calibrated GDDR6X streaming: `873.8 GB/s/GPU` (`1,747.6 GB/s` agg); PXB P2P: `13.20 GB/s`; `cudaPeerPushFP32ViaFP16Kernel` `M=1` AllReduce: **`2.7 µs`** (`nsys`).
  - `nsys --cuda-graph-trace=node` on live `UD-Q4_K_XL` `M=1` proves total GPU compute across all 48 layers + LMHead + PeerPush + PLE is **`7.31 ms/tok`** (`36×GDN 2.60 ms`, `12×QSA 0.97 ms`, `48×HCFFNM1 3.23 ms`, `49×PeerPush 0.13 ms`, `LMHead+Sampling+PLE 0.38 ms`) — **`99%` of the `7.25 ms` full-GPU `UD-Q4_K_XL` floor** in `QFN_CUDA_SM86_ROOFLINE.md`.
- **CPU tier (`2×Intel Xeon Gold 6238R`, `28c/socket`, AVX-512 VNNI, `110 GB/s/socket` = `220 GB/s` agg DDR4-2933):**
  - **Prefill `512t` (`M_e ≈ 10–16` rows/expert) is AVX-512 VNNI compute-bound on Cascade Lake (`2.1 GHz` all-core turbo):** bare-metal Socket-1 `192` experts × `16` rows (`F=320`) = `301.5 ms/48L` (`Q8_0`), `332.1 ms/48L` (`Q4_K+Q5_1`), `410.5 ms/48L` (`Q6_K+Q8_0`). Adding measured GPU pre-dispatch (`~130–138 ms`) + PCIe/gather wire (`~35 ms`) yields empirical VNNI physical ceilings of `952 t/s` (`UD-Q4_K_XL`), `782 t/s` (`UD-Q6_K_XL`), and `875 t/s` (`Q8_0`).
  - **Decode `M=1` dual-socket concurrent physical floor:** bare-metal concurrent `StandaloneMoE` (`Q4_K+Q5_1`, `F=320`, Socket 0 + Socket 1 simultaneous) measures `36.9 / 55.3 / 74.0 / 103.8 / 132.8 / 158.5 µs/L` on Socket 1 for `E = 1 / 2 / 3 / 4 / 6 / 8` experts/layer (`~130–144 GB/s` effective concurrent agg DDR4 across 48× OpenMP fork/join + barrier). Both the idealized `220 GB/s` DDR4 ceiling and the empirically calibrated physical floor are reported below.

## 2. Delivered Optimizations (Waves 1–4F, `0 B` Spills on `sm_86`, `0-ULP` Bit-Exact)

- **Waves 1–3D (`5f54289df..1ed997768`)**: Full resident persistent cooperative CUDA megakernels (`Prefill`, `M=1..16` Grouped Verifier, `BoundedMegakernel` `~7.5 GB/GPU` VRAM reclamation), prefolded cohort P2P, direct `tk0` fold, fixed-point prefill, overlapped `M=1` ticket copy, lean single-CTA `cudaMappedOverlayReturnFoldGateM1CohortKernel`, and socket-local prefill pre-fold.
- **Wave 4A–4B**: 48-layer `CachedNativeLayerCache` (`MoEExpertComputeStage`), zero-ALU `ExactQ8` LDS dispatch wire for `CPU:0` (`CUDAMappedGroupedVerifierHCFFNM1.cuh`), live-route `CallerThread` + conditional `_mm_sfence()` (`CPUCanonicalRouteReducer.cpp`), fine `16-col` subchunks across all codebooks (`Q8_0`, `Q4_K`, `IQ4_XS`, `Q5_0/Q5_1`, `Q6_K`), ROCm symmetry fixes, and **`LocalTP` `activation_seq` VRAM reclamation (`+366 MB/GPU` = `+732 MB` GDDR6X)** (`MemoryPlanner.cpp`, `RankOrchestrator.cpp`, `MoEOverlayLocalCapacityPlanner.cpp`), raising static `UD-Q4_K_XL` `avg_tier0_cap` to **`215.9/512`**.
- **Wave 4C–4F**:
  - `ExactQ8DispatchAllRoles = 4u` (`MoEOverlayActivationEpochABI.h`, contiguous ABI aligned with ROCm `gfx906` `0 B` spills) enabling zero-CPU-quantization GPU→CPU `ExactQ8` wire on **both** `CPU:0` and `CPU:1`, plus `lane_count == 1 && live_rows == 1` decoupled fast-path (`use_fast_decoupled` + `use_prepack_hid` + `use_ticket_prepack`) on 47/48 layers (`CUDAMappedOverlayInlineProtocol.cuh`).
  - Single-pass multi-strip `4-row × 4z` / `3-row × 4z` AVX-512 VNNI prefill tiles across `Q4_K`, `IQ4_XS`, `Q5_0/Q5_1`, and `Q6_K` (`-69 ms/chunk` on `Q4_K+Q5_1`, `-127 ms/chunk` on `Q6_K+Q8_0`).
  - Eliminated 96 bogus `cudaSetDevice`/`cudaEventRecord`/`cudaStreamWaitEvent` calls/token and 192 per-stage validation walks/token for `ConcurrentTicketService` CPU stages (`DeviceGraphCaptureController.cpp`, `DeviceGraphExecutor.cpp`).
  - Single-barrier `M=1` `StandaloneMoE` across ALL `E = 1..10`: `64-col × 4z` local SwiGLU in Phase-2 Down for `k_split == 1` + `@qfn-mi50-cpu`'s `fuse_fold_swiglu_in_down` for `k_split == 2/4` (`CPUNativeQuantisedStandaloneMoE.cpp`), bit-exact `activation_q8` publication in `CPUNativeQuantisedGroupedMoE.cpp` (`route_rows <= 32`, `workers * 5`, `c += 5`), and zero-CPU-expert cross-socket `ShmemSpin` gather skip (`MoECPUExpertShardRouteStage.cpp`).

## 3. Clean Quiet-Host Release Benchmarks & Honest Actual-Split Roofline (`64K`, `-n 128`)

All numbers measured with `unset LLAMINAR_PERF_STATS_JSON`, `-t 0 --top-k 1 --top-p 1 -s 42 --no-prefix-cache`, `2×RTX 3090 + 2×Xeon Gold 6238R TensorSharded`:

### 3.1 Multi-Quant Admission, Split & All 4 Regimes Independently

| Quant (`64K`) | Static / Dyn `avg_tier0_cap` (`GPU%`) | Prefill `512t` (`% VNNI Phys` / `% DDR4`) | Decode `M=1` Cold (`% Conc Phys` / `% DDR4`) | Decode `M=1` Hot-Prior (`% Conc Phys` / `% DDR4`) | Dynamic MTP Cold (`prose` / `code`, `0/128` Parity) | Dynamic MTP Hot-Prior (`prose` / `code`) |
|---|---:|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL`** | **`215.9` / `194.9`** (`42.2%` / `38.1%`) | **`818.6 t/s`** (`86.0%` / `48.7%`) | **`57.66 t/s`** `17.34 ms` (`78.9%` / `65.6%`) | **`66.80 t/s`** `14.97 ms` (`73.4%` / `62.7%`, `71.1%` hit) | **`59.10` / `60.39 t/s`** (`2.61` / `2.21 t/tx`, **`0/128` both**) | **`74.38 t/s`** (`35.6 ms/tx`, `2.65 t/tx`) / **`70.72 t/s`** (`33.5 ms/tx`, `0/128`; peak W4E **`87.27 t/s`**) |
| **`UD-Q6_K_XL`** | **`151.2` / `139.9`** (`29.5%` / `27.3%`) | **`679.5 t/s`** (`86.9%` / `60.1%`) | **`47.48 t/s`** `21.06 ms` (`85.9%` / `67.7%`) | **`56.80 t/s`** `17.61 ms` (`78.0%` / `62.5%`) | **`57.32` / `51.15 t/s`** (`2.98` / `2.56 t/tx`, **`0/128` both**) | **`66.20 t/s`** (`41.1 ms/tx`, `2.72 t/tx`) / **`58.80 t/s`** (`43.3 ms/tx`, `0/128`) |
| **`Q8_0`** | **`129.3` / `119.1`** (`25.3%` / `23.3%`) | **`721.7 t/s`** (`82.5%` / `76.0%`) | **`42.18 t/s`** `23.71 ms` (`87.2%` / `67.2%`) | **`55.11 t/s`** `18.15 ms` (`84.7%` / `66.0%`) | **`44.80` / `46.15 t/s`** (`2.78` / `2.67 t/tx`, **`0/128` both**) | **`63.62 t/s`** (`45.0 ms/tx`, `2.87 t/tx`) / **`52.59 t/s`** (`44.0 ms/tx`, `2.31 t/tx`) |

### 3.2 `UD-Q4_K_XL` Wave 4B → Wave 4F Progression (`64K`, `-n 128`)

| Regime (`UD-Q4_K_XL`) | Wave 4B | Wave 4E | **Wave 4F** | Delta vs W4B |
|---|---:|---:|---:|---:|
| Prefill `512t` (Cold prose) | `779.9 t/s` | `802.0 t/s` | **`818.6 t/s`** | **`+38.7 t/s` (`+5.0%`)** |
| Prefill `512t` (Cold code) | `765.8 t/s` | `785.1 t/s` | **`805.1 t/s`** | **`+39.3 t/s` (`+5.1%`)** |
| Decode `M=1` Cold (`code_off`) | `54.29 t/s` (`18.42 ms`) | `55.70 t/s` (`17.95 ms`) | **`57.66 t/s` (`17.34 ms`)** | **`-1.08 ms/t` (`+6.2%`)** |
| Decode `M=1` Hot-Prior (`code_off`) | `64.31 t/s` (`15.55 ms`) | `66.27 t/s` (`15.09 ms`) | **`66.80 t/s` (`14.97 ms`)** | **`-0.58 ms/t` (`+3.9%`)** |
| Dynamic MTP Hot-Prior (`prose_dyn`) | `70.43 t/s` | `71.12 t/s` | **`74.38 t/s` (`35.6 ms/tx`)** | **`+3.95 t/s` (`+5.6%`)** |
| Dynamic MTP Hot-Prior (`code_dyn`) | `69.00 t/s` | **`87.27 t/s` (`34.9 ms/tx`)** | **`70.72 t/s` (`33.5 ms/tx`)** | **`-1.4 ms/tx` vs W4E** |

## 4. `2K → 60K` Linear Prefill & Decode Scaling (`UD-Q4_K_XL`, `64K`, Cold, `--no-prefix-cache`, `-n 64`)

| Context Cell | Prompt Tokens | Prefill (`t/s`) | Prefill (`ms`) | Linear Retention | Decode (`t/s`) | TPOT (`ms/t`) | MTP `t/tx` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prose_2k_off` (`M=1`) | `2,509` | `808.7` | `3,102.7` | baseline | `55.52` | `18.01` | — |
| `prose_2k_dyn` | `2,509` | `809.6` | `3,099.1` | `100.0%` | `61.99` | `16.13` | `2.56` |
| `code_2k_off` (`M=1`) | `1,830` | `789.9` | `2,316.6` | baseline | `57.38` | `17.43` | — |
| `ctx_16k_dyn` | `15,447` | `786.3` | `19,644.8` | `97.1%` | `59.13` | `16.91` | `2.29` |
| `ctx_32k_dyn` | `30,867` | `781.1` | `39,518.4` | `96.5%` | `63.05` | `15.86` | `2.46` |
| **`ctx_60k_dyn`** | **`57,455`** | **`772.6`** | **`74,370.5`** | **`95.4%`** | **`56.49`** | **`17.70`** | **`2.67`** |

## 5. Wave 5 Correctness, Accuracy & Stress Certification

- **Fixed-Epoch MTP Serial-vs-Grouped Parity (`--moe-residency-maintenance off`)**: **`0/128` differing tokens** across all 6 cells (`prose` & `code` × `UD-Q4_K_XL`, `UD-Q6_K_XL`, `Q8_0`).
- **16-Prompt PyTorch/HF FP64 KLD Panels (`16` prefill + `96` decode = `112` full-vocab FP32 rows scored in FP64)**:
  - **`UD-Q4_K_XL`** (`q4kxl_panel16`): Prefill `mean_kl=0.0199` (`< 0.05`), `max=0.209` (`<= 1.0`), `top1=93.8%` (`>= 75%`), `top5=92.5%` (`>= 80%`); Decode `mean_kl=0.0296` (`< 0.10`), `max=0.921` (`<= 1.2`), `top1=96.9%` (`>= 87.5%`), `top5=91.5%` (`>= 80%`); `reset_byte_equal=True`, all 5 proofs `True` -> **PASS**.
  - **`Q8_0`** (`q8_panel16`): Prefill `mean_kl=0.0152` (`< 0.05`), `max=0.059` (`<= 1.0`), `top1=93.8%`, `top5=90.0%`; Decode `mean_kl=0.0197` (`< 0.10`), `max=0.360` (`<= 1.2`), `top1=96.9%`, `top5=91.0%`; `reset_byte_equal=True`, all 5 proofs `True` -> **PASS**.
- **10-Stage OpenCode Tool-Use Stress (`Q8_0`, `-c 65536`, `--webapp-phases 10 --gate stress --measure-prefix-reuse`)**: **PASS (`gate_passed=True`, `10/10` phases, `protocol=PASS`, `webapp_acceptance=PASS` all 72 HTTP/SQLite/Unicode/concurrency/restart checks, `140` requests, `3.19M` prompt tokens, `93.0%` overall / `96.9%` ordinary tiered prefix-cache token reuse, `median TTFT = 2.10s`, `4` compactions, `0` crashes/protocol errors)**.
- **Build, Spills & Static/Replay Gates**: `0 B` spills on `sm_86`, `V2_Unit_TULineLimitPolicy` PASS (`< 7,000` lines/TU), `V2_Unit_Static_NoDefaultStreamInGPUCode` PASS, `V2_Unit_MoEOverlayActivationEpochProtocol` PASS, `V2_Unit_RetainedCPUMegakernelReplay` PASS (`19/19`), `V2_Integration_CPU_NativeQuantisedVerifierWorkers_{AVX2,AVX512}` PASS (`2/2`), `V2_Integration_CPUNativeQuantised_GEMV` PASS, `V2_Integration_CUDAMappedGroupedVerifierHCFFNReplay` PASS.
