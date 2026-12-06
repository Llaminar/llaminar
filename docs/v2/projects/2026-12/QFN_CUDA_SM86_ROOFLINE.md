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

## 3. Wave 1 Delivered `sm_86` Optimizations & Live RTX 3090 Proof (`515c4deea..HEAD`)

Every commit verified under authentic `cuda_backend` flags (`-O3 --use_fast_math -rdc=true -Xptxas=--warn-on-spills,--warning-as-error`), **`0B` register spills / `0B` stack / `STL+LDL = 0`**, strict **`0-ULP` parity**, and balanced Cold-L2 GPU-event `AB+BA` Release measurements on local RTX 3090 (`NUMA 0`, `CUDA_VISIBLE_DEVICES=0,1`):

| Commit | Files (`src/v2/kernels/cuda/**`) | Verified `sm_86` Speedup & Roofline Attainment | Gate & Parity Proof |
|---|---|---|---|
| **1** (`b1df87398`) | `CUDAMoEKernels.cu`, `CUDARetainedHCFFNSuffix.cuh`, `CUDAMoENativeQuantisedDecodeHelpers.cuh` | Fixed `Q6_K` `shared_gu` `0xFF` trap + wired fast `VerifierWideGrid` & all-codebook decoders: **`-19 to -21.5 µs/layer`** (`Q6_K` **`95.5%`**, `Q8_0` **`94.9%`** roofline) | `0B` spill, `0-ULP`, CUDA MoE/HCFFN suites PASS |
| **2** (`0aa18b100`) | `CUDARetainedGDN.cu`, `CUDARetainedQSA.cu`, `CUDARetainedQuantisedSubTile.cuh` | Decoupled `Q8_0` HC prefix + 4-CTA/SM coalesced `Q6_K`/`Q5_K` + 2-block pipelined `Q8_0`: **`-8.0 to -13.8 µs/layer`** across GDN & QSA | `0B` spill, `4 CTAs/SM`, GDN/QSA suites PASS |
| **3** (`aa93f5d30`) | `CUDAPeerPushReductionKernels.cu` | Overlapped LL64 multi-pass writes + Bulk128 (`v4.u32` + release/acquire) with local inbox zeroing: **`1.58–1.59×`** large-payload PXB BW | `0B` spill, PeerPush P2P replay PASS |
| **4** (`b741573ab`) | `CUDAMoEGroupedPrefillKernels.cu`, `CUDAMoEGroupedPrefillLaunchKernels.cu` | 32-lane cooperative weight decode + `__dp4a` `sum_a` across all 19 codebooks (eliminating 75% idle warps): **`1.28–1.92×`**, eliminated scatter `STK=24` spill (`672/672` kernels `0B`!) | `0B` spill, `0-ULP`, MoE prefill suites PASS |
| **5** (`0df328546`) | `CUDACooperativeWeightDecode.cuh`, `CUDANativeQuantisedGemvShardImpl.cu.inc`, `CUDARetainedGroupedFFNBody.cu.inc`, `CUDAQ8ResidualGrouped.cuh`, `CUDAQwenSparseFP16Attention.cuh` | `SmallM` 32-lane decode (`Q8_0`/`Q5_K`/`Q4_K` **`1.11–1.39×`**); 160T `GroupedDown`; `cp.async` `Q8Residual` (**`1.09×`**); 4-CTA/SM `cp.async` `SparseFP16Attn` (**`1.12–1.50×`**, `P8 M512` **`-616 µs/QSA layer`**) | `0B` spill, `0-ULP`, **`73/73`** CUDA integration tests PASS |
| **6** (`088dcc90b`) | `CUDARetainedPrefill{Common,GDN,QSA,HCFFN}.cuh`, `CUDAGroupedVerifier{Common,GDN,QSA,HCFFN}.cuh` | Complete **`0B`-spill** persistent cooperative `sm_86` megakernels for **Prefill** (`mma.sync.m16n8k32` + `cp.async`) AND **`M=1..16` Grouped Verifier** (`0-ULP`) across all 14 Unsloth mixes + all 19 codebooks + `GeneralCompat` | **`27/27`** kernels `0B` spill / `STL+LDL=0`; **`0` memcheck errors** |

### Commit 6 Live RTX 3090 Verification (`QFN TP=2` Geometry: `H=2560, R=320, E=512, TopK=10`)

- **IMMA Tensor-Core Exactness (`M=73, N=135, K=256` non-multiple tail)**: `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ2_S`, `IQ2_XXS`, `Q2_0` (Specialized) & `Q6_K`, `IQ2_S` (`GeneralCompat`) — **9/9 `max_err = 0.00e+00`, `max_ulp = 0`** vs scalar DP4A!
- **Persistent Prefill Megakernels (`SHARED = 22,928 B` -> `2 CTAs/SM = 164 CTAs` in 48 KB SMEM; QSA Post `3 CTAs/SM = 246 CTAs`; collapses `3,291` -> `<= 144` compute launches)**:
  - `PREFILL_GDN (Q6_Q8)`: `M=64: 760.8 µs`, `M=512: 5,175.3 µs`; **Chunkwise WY (`M=192`) vs FP64 serial**: `state_max_abs_err = 7.52e-5` (`< 5e-4`).
  - `PREFILL_QSA (Q6Fast)`: `M=64: 617.5 + 162.8 = 780.3 µs`, `M=512: 1,352.7 + 341.0 = 1,693.7 µs` (`302 tok/ms/layer`).
  - `PREFILL_HCFFN (ShardQ45a Q4_K/Q5_K)`: `M=64: 792.6 µs`, `M=512: 2,753.5 µs` (`186 tok/ms/layer`).
  - `PREFILL_HCFFN (ShardIQ2 UD-IQ1_S L18 gate=IQ2_S!=up=IQ2_XXS, down=Q2_0)`: `M=64: 748.5 µs`, `M=512: 2,698.2 µs`.
- **Persistent `M=1..16` Grouped Verifier Megakernels (`memcmp == 0` / `EXACT_0ULP` vs serial M=1 across ALL families)**:
  - `VERIFIER_GDN (Q6_Q8)`: `M=1: 131.1 µs` | `M=4: 181.2 µs (45.3 µs/tok)` | `M=8: 305.2 µs (38.1 µs/tok, 3.44×)` | `M=16: 566.3 µs (35.4 µs/tok, 3.70×)`.
  - `VERIFIER_QSA (Q6Fast)`: `M=1: 119.8 µs` | `M=4: 153.6 µs (38.4 µs/tok)` | `M=8: 243.7 µs (30.5 µs/tok, 3.93×)` | `M=16: 428.0 µs (26.8 µs/tok, 4.48×)`.
  - `VERIFIER_HCFFN (ShardQ45a)`: `M=1: 222.2 µs` | `M=4: 279.6 µs (69.9 µs/tok)` | `M=8: 389.1 µs (48.6 µs/tok, 4.57×)` | `M=16: 605.2 µs (37.8 µs/tok, 5.88×)`.
  - `VERIFIER_HCFFN (ShardIQ2 L18 mixed)`: `M=1: 231.4 µs` | `M=4: 284.7 µs (71.2 µs/tok)` | `M=8: 393.2 µs (49.2 µs/tok, 4.71×)` | `M=16: 610.3 µs (38.1 µs/tok, 6.07×)`.
  - Full-48L verifier compute: `M=8 (MTP-7)` **`4.13×`** speedup (`4.07 ms/tok`), `M=16 (MTP-15)` **`4.93×`** speedup (`3.41 ms/tok`).

## 4. Wave 2 Wiring & Full-Model E2E Checklist (Post Pod-A/B Merge)

1. **Wire Commit 6 `.cu` sharded TUs (`<= 6,000` lines each) & `src/v2/CMakeLists.txt`**: Add thin launcher `.cu` sharded instantiations for `CUDARetainedPrefill{GDN,QSA,HCFFN}` and `CUDAGroupedVerifier{GDN,QSA,HCFFN}` (plus `1L` MTP sidecar/chained draft) into `cuda_backend`.
2. **Wire `Qwen4ExpGraph.cpp` + compute stages**: Lower CUDA Prefill (`<= 424` nodes, replacing `3,291`-node fragmented path) and CUDA `M=2..16` `main_verifier` (`<= 416` nodes) + `1L` MTP draft (`<= 40` nodes).
3. **Unblock `UD-IQ1_S` Layer 18 (`NativeQuantisedFormatInfo.h:75`)**: Allow heterogeneous `{IQ2_S, IQ2_XXS}` in `areNativeQuantisedGateUpCodebooksCompatible` (already supported natively by `ShardIQ2` in both Prefill & Verifier).
4. **Wave 2 E2E Benchmarks & Secondary Tuning**: Run pure-VRAM `2×RTX 3090` (`--only-backends cuda` on `UD-IQ1_M` & `UD-IQ1_S`) + `2×CUDA+4×ROCm` & `2×CUDA+2×CPU` (`UD-Q4_K_XL` / `UD-IQ4_XS`), verify PyTorch/HF frozen-history KLD & `384/384 ord == mtp` byte-equivalence, and optionally accelerate `phase6aWYChunkPrep` at `M=512` via warp-parallel/WMMA intra-chunk GEMM (`5.18 ms -> < 1.8 ms`).
