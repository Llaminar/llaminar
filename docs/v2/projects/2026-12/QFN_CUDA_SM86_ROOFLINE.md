# Qwen3.8-Flash-Next (QFN) `2× RTX 3090 (sm_86)` Codebook-Aware Roofline & Kernel Audit

> Companion to [`QFN_CODEBOOK_AWARE_ROOFLINE.md`](QFN_CODEBOOK_AWARE_ROOFLINE.md) for the CUDA `sm_86` (`2× NVIDIA GeForce RTX 3090`, TP=2, NUMA-0 pinned) lane. Every hardware ceiling below was empirically measured on both local RTX 3090 cards (`CUDA_VISIBLE_DEVICES=0,1`) before kernel tuning.

## 1. Empirical `sm_86` Hardware Calibration (RTX 3090, GA102)

Measured via standalone `nvcc -O3 -arch=sm_86` microbenchmarks on both local cards (`82 SMs`, `6.0 MB L2`, `384-bit GDDR6X @ 9751 MHz = 936.1 GB/s` theoretical, `390 W TDP`, `PXB` PCIe Gen4 P2P with `CanAccessPeer=1`, no native peer atomics):

| Metric | GPU 0 | GPU 1 | Calibrated Floor (Model Input) | Notes |
|---|---:|---:|---:|---|
| GDDR6X RO streaming (`256 MB`, default) | `876.7 GB/s` | `873.8 GB/s` | **`873.8 GB/s`** | `93.3%` of peak |
| GDDR6X RO streaming (`256 MB`, `.cs`) | `876.1 GB/s` | `874.5 GB/s` | **`875.3 GB/s`** | `93.5%` of peak (`st/ld.global.cs`) |
| GDDR6X simultaneous R+W (`64+64 MB`) | `799.2 GB/s` | `804.1 GB/s` | **`801.7 GB/s`** | `85.6%` of peak |
| GDDR6X 4-stream `P1_Norm` R+W+Q8 (`512t`) | `792.4 GB/s` | — | **`792.4 GB/s`** | `86.0 µs` bare-metal floor |
| Sustained all-SM clock (`82 SMs`) | `1.776 GHz` | — | **`1.776 GHz`** | `37.3 TFLOP/s` FP32 FMA; `77.5 TOPS` INT8 `dp4a` |
| Tensor Core IMMA (`m16n8k32.s8`) | `327.6 TOPS` | — | **`327.6 TOPS`** | Sustained all-SM INT8 Tensor Core ceiling |
| Tensor Core HMMA (`m16n8k16.f32acc`) | `164.1 TFLOP/s` | — | **`164.1 TFLOP/s`** | FP16 Tensor Core ceiling |
| Tensor Core BMMA (`m16n8k16.bf16`) | `162.9 TFLOP/s` | — | **`162.9 TFLOP/s`** | BF16 Tensor Core ceiling |
| Cooperative `grid.sync()` (`296 CTAs`) | `0.842 µs` | — | **`0.842 µs/sync`** | `74 SMs × 4 CTAs/SM` (`0.952 µs` at `328 CTAs`) |
| PXB P2P `cudaMemcpyPeerAsync` (`16 MB`) | `13.20 GB/s` | — | **`13.20 GB/s`** | PCIe Gen4 ×16 PXB |
| PXB P2P AllReduce M1 FP16 (`5 KB`) | **LL64 `10.24 µs`** | Bulk128 `11.26 µs` | **`10.24 µs`** | LL64 wins for `M=1` |
| PXB P2P AllReduce M1 FP32 (`10 KB`) | **LL64 `11.26 µs`** | Bulk128 `12.29 µs` | **`11.26 µs`** | LL64 wins for `M=1` |
| PXB P2P AllReduce M8 FP16 (`40 KB`) | LL64 `17.41 µs` | **Bulk128 `16.38 µs`** | **`16.38 µs`** | Bulk128 wins (`1.06×`) |
| PXB P2P AllReduce M8 FP32 (`80 KB`) | LL64 `23.55 µs` | **Bulk128 `20.48 µs`** | **`20.48 µs`** | Bulk128 wins (`1.15×`) |
| PXB P2P AllReduce PF512 FP16 (`2.6 MB`) | LL64 `415.74 µs` | **Bulk128 `220.16 µs`** | **`220.16 µs`** | **`1.89×` speedup** (`11.91` vs `6.31 GB/s`) |
| PXB P2P AllReduce PF512 FP32 (`5.2 MB`) | LL64 `832.51 µs` | **Bulk128 `431.10 µs`** | **`431.10 µs`** | **`1.93×` speedup** (`12.16` vs `6.30 GB/s`) |

## 2. Calibrated `2× RTX 3090 (sm_86, TP=2)` 85% Roofline Targets — All 14 Unsloth QFN Mixes

Geometry: `48L = 36 GDN + 12 QSA`, `H = 2560`, `R_HC = 320`, `E = 512`, `TopK = 10`, `F_routed = F_shared = 320`, `GDN QKV=5120 / Z=3072 / OutK=3072`, `QSA Q=6144 / KV=512 / Idx=640 / OutK=3072`, `LMHead = 124,160`. Prefill prompt = `595t` (`512 + 83`). `85%` gate = `Roof / 0.85`.

| Unsloth Quant Mix | PF595 Roof | **PF595 85%** | PF Lim | M1 Roof | **M1 85%** | **M1 85% tok/s** | M1 Lim | M8 Roof | **M8 85%** | M16 Roof | **M16 85%** |
|---|---:|---:|:---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `BF16` | `314.5 ms` | **`370.0 ms`** | BMMA | `12.50 ms` | **`14.71 ms`** | `68.0` | FP32 | `30.85 ms` | **`36.30 ms`** | `47.45 ms` | **`55.82 ms`** |
| `Q8_0` | `199.9 ms` | **`235.2 ms`** | GDDR | `7.93 ms` | **`9.33 ms`** | `107.2` | GDDR | `18.86 ms` | **`22.19 ms`** | `28.89 ms` | **`33.99 ms`** |
| `UD-Q6_K_XL` | `182.8 ms` | **`215.1 ms`** | GDDR | `7.68 ms` | **`9.04 ms`** | `110.6` | GDDR | `17.34 ms` | **`20.41 ms`** | `26.26 ms` | **`30.89 ms`** |
| `UD-Q5_K_XL` | `173.1 ms` | **`203.6 ms`** | GDDR | `7.54 ms` | **`8.87 ms`** | `112.7` | GDDR | `16.48 ms` | **`19.39 ms`** | `24.76 ms` | **`29.13 ms`** |
| `UD-Q4_K_XL` | `154.0 ms` | **`181.2 ms`** | GDDR | `7.25 ms` | **`8.53 ms`** | `117.2` | GDDR | `14.78 ms` | **`17.39 ms`** | `21.81 ms` | **`25.66 ms`** |
| `IQ4_NL` (local) | `145.3 ms` | **`170.9 ms`** | GDDR | `6.92 ms` | **`8.14 ms`** | `122.9` | GDDR | `13.85 ms` | **`16.30 ms`** | `20.36 ms` | **`23.95 ms`** |
| `UD-IQ4_XS` | `143.9 ms` | **`169.3 ms`** | GDDR | `6.62 ms` | **`7.79 ms`** | `128.4` | MIX | `13.01 ms` | **`15.31 ms`** | `19.08 ms` | **`22.45 ms`** |
| `UD-Q3_K_XL` | `140.2 ms` | **`164.9 ms`** | GDDR | `6.58 ms` | **`7.75 ms`** | `129.0` | MIX | `12.68 ms` | **`14.91 ms`** | `18.50 ms` | **`21.77 ms`** |
| `UD-IQ3_XXS` | `136.5 ms` | **`160.5 ms`** | GDDR | `6.45 ms` | **`7.58 ms`** | `131.9` | MIX | `12.12 ms` | **`14.26 ms`** | `17.61 ms` | **`20.71 ms`** |
| `UD-Q2_K_XL` | `131.2 ms` | **`154.4 ms`** | GDDR | `6.53 ms` | **`7.68 ms`** | `130.2` | MIX | `11.92 ms` | **`14.03 ms`** | `17.18 ms` | **`20.21 ms`** |
| `UD-Q2_0` | `121.3 ms` | **`142.7 ms`** | GDDR | `6.34 ms` | **`7.46 ms`** | `134.0` | ALU | `11.16 ms` | **`13.13 ms`** | `15.95 ms` | **`18.76 ms`** |
| `UD-IQ2_XS` | `128.0 ms` | **`150.6 ms`** | GDDR | `6.50 ms` | **`7.65 ms`** | `130.7` | MIX | `11.64 ms` | **`13.69 ms`** | `16.69 ms` | **`19.63 ms`** |
| `UD-IQ1_M` | `119.2 ms` | **`140.3 ms`** | GDDR | `6.33 ms` | **`7.45 ms`** | `134.3` | ALU | `10.98 ms` | **`12.91 ms`** | `15.62 ms` | **`18.38 ms`** |
| `UD-IQ1_S` | `117.4 ms` | **`138.2 ms`** | GDDR | `6.16 ms` | **`7.25 ms`** | `138.0` | ALU | `10.71 ms` | **`12.60 ms`** | `15.29 ms` | **`17.98 ms`** |

### Component Breakdown (Key Mixes, `2× RTX 3090 TP=2`, Roofline Floor)

| Mix | PF595 Breakdown (`ms`) | M1 Breakdown (`ms`) | M8 Breakdown (`ms`) | M16 Breakdown (`ms`) |
|---|---|---|---|---|
| `UD-Q4_K_XL` | `hc_dn=3.2 hc_up=4.1 gdn=6.1 qsa=2.0 rt=2.5 sh=1.2 moe_gu=41.6 moe_dn=30.4 ng=62.7` | `dense=3.42 moe=1.03 lm=0.46 fixed=2.34` | `dense=3.39 moe=6.20 lm=0.45 fixed=4.75` | `dense=3.40 moe=10.77 lm=0.44 fixed=7.20` |
| `UD-IQ4_XS` | `hc_dn=3.2 hc_up=4.1 gdn=9.3 qsa=3.4 rt=2.5 sh=1.4 moe_gu=32.0 moe_dn=25.2 ng=62.7` | `dense=3.05 moe=0.87 lm=0.36 fixed=2.34` | `dense=3.03 moe=4.88 lm=0.35 fixed=4.75` | `dense=3.06 moe=8.48 lm=0.34 fixed=7.20` |
| `UD-IQ1_M` | `hc_dn=3.2 hc_up=4.1 gdn=6.6 qsa=3.4 rt=2.5 sh=1.2 moe_gu=21.5 moe_dn=13.9 ng=62.7` | `dense=2.96 moe=0.68 lm=0.36 fixed=2.34` | `dense=2.94 moe=2.94 lm=0.35 fixed=4.75` | `dense=2.97 moe=5.11 lm=0.34 fixed=7.20` |
| `UD-IQ1_S` | `hc_dn=3.2 hc_up=4.1 gdn=6.6 qsa=2.9 rt=2.5 sh=1.2 moe_gu=20.7 moe_dn=13.5 ng=62.7` | `dense=2.80 moe=0.67 lm=0.36 fixed=2.34` | `dense=2.78 moe=2.83 lm=0.35 fixed=4.75` | `dense=2.82 moe=4.93 lm=0.34 fixed=7.20` |

> **VRAM fit note**: `UD-IQ1_S` (`35.0 GiB` GPU weights, ~`19.0 GiB/card`) and `UD-IQ1_M` (`36.5 GiB` GPU weights, ~`19.8 GiB/card`) fit **100% GPU-resident on `2× RTX 3090`** (`--only-backends cuda`) with host-resident PLE (`26.8 GiB` on NUMA 0). Larger mixes (`UD-Q4_K_XL`, `UD-IQ4_XS`) run GPU+CPU hybrid (`2×CUDA+CPU`) or `2×CUDA+4×ROCm`.

## 3. Baseline `sm_86` Kernel Resource & Spill Audit (`cuobjdump`, `HEAD=515c4deea`)

| Kernel Family | Instances | Regs (`min..max`) | Static SHM (`B`) | Spills (`STK`/`LOC`) | Key Finding |
|---|---:|---:|---:|---:|---|
| `cudaRetainedGDNKernel` | 4 | `64` (`Q8`) / `86` (`Gen`) | `12,096` | `0` | Non-`Q8_0` projections drop 4->2 CTAs/SM & disable `Q8_0` HC fast path! |
| `cudaRetainedQSAPreAttentionKernel` | 2 | `64` (`Q8`) / `89` (`Gen`) | `11,264` | `0` | Same `all_q8` gate drops 12/12 QSA layers in 10/14 mixes to 2 CTAs/SM! |
| `cudaRetainedQSAPostAttentionKernel` | 4 | `61–62` (`Q8`) / `75–78` (`Gen`) | `8,960` | `0` | Same `all_q8` gate + missing 2-block pipelining in Q8 sub-tiles |
| `retainedQFNM1SuffixGateUp` | 19 | `55–72` | `2,560` | `0` | `shared_gu_q8` trap forces 47/48L of `UD-IQ4_XS`/`Q3_K`/`IQ3_XXS` to `0xFF`; `80`-CTA low occupancy; misses `VerifierWideGrid` |
| `retainedQFNM1SuffixDown` | 19 | `53–85` | `1,024` | `0` | Passes `PartitionPartial`, bypassing **all** fast `sm_86` decoders (`Q5_0`/`Q6_K`/`Q3_K`/`Q2_K`/`Q2_0`/`IQ*`)! |
| `retainedQFNGrouped*` | 126 | `34–194` | `0–4,096` | `0` | `retainedQFNGroupedDown` uses uncoalesced 1-thread/col serial K-loop |
| `cudaPeerPush*Kernel` | 5 | `33–48` | `0` | `0` | LL64-only even on 2.6–5.2 MB prefill (**2× wire traffic**) + serial pass polling |
| `moeGroupedPrefill*` | 670 | `16–116` | `0–16,448` | **1** (`STK=24`) | `decodeMmaWeightFragment` uses `lane < 8` (**75% warp idle**) on 14/18 codebooks; `grouped_prefill_scatter_weighted_kernel` has `STK=24` |
| `nativeQuantisedGemvTensorCoreSmallM` | 38 | `40–64` | `3,072` | `0` | `lane < 8` (**75% warp idle**) weight decode; `Q8TensorCorePublish` missing `Q6_K` LMHead (8/14 mixes!) |
| `q8Residual*NativeGrouped` | 73 | `28–128` | `0–15,488` | `0` | Single-buffered, half-CTA load (`tid < 128`), no `cp.async`, `Rows=64` tile over-sized for `M=2..16` |
| `selectedAttention*` | 102 | `55–143` | `3,076–21,248` | `0` | `selectedAttentionFP16Tiles`: 7 barriers/tile, no `cp.async` K/V overlap |

## 4. Wave 1 Pure-CUDA Optimization Plan (`src/v2/kernels/cuda/**` ONLY)

| Commit | Target Files (`src/v2/kernels/cuda/**`) | Lane & Impact |
|---|---|---|
| **1** | `CUDAMoEKernels.cu`, `CUDARetainedHCFFNSuffix.cuh`, `CUDAMoENativeQuantisedDecodeHelpers.cuh` | Fix `Q6_K` `shared_gu` fallback trap; wire fast `sm_86` `VerifierWideGrid` + `Q5_0`/`Q6_K`/`Q3_K`/`Q2_K`/`Q2_0` decoders into Suffix GateUp & Down; tune Suffix GateUp SM occupancy |
| **2** | `CUDARetainedGDN.cu`, `CUDARetainedQSA.cu` | Decouple `Q8_0` HC Prefix from projection codebooks; add spill-free 4-CTA/SM coalesced `Q6_K` & `Q5_K` specializations + 2-block software pipelining for `Q8_0` sub-tiles |
| **3** | `CUDAPeerPushReductionKernels.cu` | Overlap multi-pass LL64 writes before polling (M1 win); add Bulk128 (`v4.u32` + release/acquire flag) above threshold (`1.89–1.93×` on Prefill, `1.06–1.15×` on M8) |
| **4** | `CUDAMoEGroupedPrefillKernels.cu`, `CUDAMoEGroupedPrefillLaunchKernels.cu` | 32-lane cooperative weight decode (eliminating 75% idle warp) for all 14 Unsloth codebooks + staged metadata + eliminate `STK=24` in scatter kernel |
| **5** | `CUDANativeQuantisedGemvShardImpl.cu.inc`, `CUDARetainedGroupedFFNBody.cu.inc`, `CUDAQ8ResidualGrouped.cuh`, `CUDAQwenSparseFP16Attention.cuh` | 32-lane decode in `SmallM` + `Q6_K` LMHead verifier; cooperative K-split in `GroupedDown`; 256T `cp.async` compact-M `Q8ResidualGrouped`; 7->3 barrier reduction in `SparseAttn` |
| **6** | `src/v2/kernels/cuda/qwen4exp/CUDARetainedPrefill{GDN,QSA,HCFFN}.cuh` | Pre-author spill-free `sm_86` Tensor-Core persistent prefill megakernel headers ready for minimal Wave 2 wiring |

## 5. Wave 2 External-File Blockers (Outside `src/v2/kernels/cuda/**`)

1. **1,024-Node Prefill Graph Budget (`Qwen4ExpGraph.cpp`, `CMakeLists.txt`, `src/v2/execution/compute_stages/**`)**: `prefill_bucket_512` records `3,291` CUDA kernel nodes (`> 1024` hard limit in `GPUGraphComputeNodeBudget.h`) because `Qwen4ExpGraph.cpp:86-105` only lowers persistent prefill megakernels for ROCm. Wiring Commit 6's `CUDARetainedPrefill*` headers in Wave 2 unlocks full-model CUDA E2E benchmarks across all 14 mixes.
2. **`UD-IQ1_S` Layer 18 Heterogeneous `gate != up` (`NativeQuantisedFormatInfo.h:75`)**: Layer 18 has `gate=IQ2_S, up=IQ2_XXS, down=Q2_0`. `areNativeQuantisedGateUpCodebooksCompatible` currently rejects heterogeneous `gate != up` outside `IQ4_NL/IQ4_XS`, blocking `llaminar2 plan` on `UD-IQ1_S` (`UD-IQ1_M` has `gate == up` on all 48L and is unaffected).
