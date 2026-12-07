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
| Tensor Core IMMA (`m16n8k32.s8`) | `306.1–327.6 TOPS` | — | **`327.6 TOPS`** | `16.3 cyc/TC-MMA`; `cuBLAS 4096³ = 235.9 TOPS` (`2.0×` HMMA) |
| Tensor Core HMMA (`m16n8k16.f32acc`) | `152.4–164.1 TFLOP/s` | — | **`164.1 TFLOP/s`** | `16.3 cyc/TC-MMA`; `cuBLAS 4096³ = 121.3 TFLOP/s` (`f16acc = 131.7`) |
| Tensor Core BMMA (`m16n8k16.bf16`) | `152.7–162.9 TFLOP/s` | — | **`162.9 TFLOP/s`** | `16.3 cyc/TC-MMA`; `cuBLAS 4096³ = 127.6 TFLOP/s` |
| Tensor Core TF32 (`m16n8k8.f32.tf32`) | `76.9 TFLOP/s` | — | **`76.9 TFLOP/s`** | `16.3 cyc/TC-MMA`; `cuBLAS 4096³ = 65.8 TFLOP/s` (`0.5×` HMMA) |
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

## 3. Wave 1 Delivered `sm_86` Kernel Foundations (`b1df87398..088dcc90b`)

All 6 Wave 1 commits verified under `cuda_backend` flags (`-O3 --use_fast_math -rdc=true -Xptxas=--warn-on-spills,--warning-as-error`), `0B` spills / `STL+LDL=0`, `0-ULP` parity, and `73/73` CUDA integration tests PASS:

- **1 (`b1df87398`)**: Fixed `Q6_K` `shared_gu` trap + wired `VerifierWideGrid` (`-19 to -21.5 µs/L`, `Q6_K` `95.5%` / `Q8_0` `94.9%` roofline).
- **2 (`0aa18b100`)**: Decoupled `Q8_0` HC prefix + 4-CTA/SM coalesced `Q6_K`/`Q5_K` + 2-block pipelined `Q8_0` (`-8.0 to -13.8 µs/L` GDN & QSA).
- **3 (`aa93f5d30`)**: Overlapped LL64 & Bulk128 `CUDAPeerPushReductionKernels` (`1.58–1.59×` large-payload PXB BW).
- **4 (`b741573ab`)**: 32-lane cooperative weight decode + `__dp4a` `sum_a` across all 19 codebooks (`1.28–1.92×`, `672/672` kernels `0B` spills).
- **5 (`0df328546`)**: `SmallM` 32-lane decode (`1.11–1.39×`), `cp.async` `Q8Residual` (`1.09×`), 4-CTA/SM `cp.async` `SparseFP16Attn` (`1.12–1.50×`).
- **6 (`088dcc90b`)**: Initial `0B`-spill persistent cooperative `sm_86` Prefill (`mma.sync.m16n8k32` + `cp.async`) & `M=1..16` Grouped Verifier megakernels (`27/27` kernels `0B` spills, `0` memcheck errors, `9/9` IMMA `max_ulp=0`).

## 4. Wave 2 Delivered `sm_86` E2E Wiring & Roofline Results (`1f9fe561c..1816452ef`)

All 7 Wave 2 commits (`0B` spills across `141/141` kernels in Release & Integration, `compat == 0`, strict `0-ULP` bit-identity, `PF = 325–409` graph nodes, `main_decode = 340` nodes, `0` validation failures/rollbacks):

- **Commit 1 (`1f9fe561c`)**: Full-model persistent prefill & `M=1..16` grouped verifier wiring + `UD-IQ1_S` L18 heterogeneous `{IQ2_S, IQ2_XXS}` gate/up unblock (`PF595 = 771.93 ms` initial baseline).
- **Commit 2 (`40836b542`)**: Persistent `M=1..16` grouped verifier megakernels, tree contracts, 0-ULP leaf-store elimination (`384/384 ord == f7 == f15 == dyn`).
- **Commit 3 (`880910600`)**: PLE BF16 2-term TF32 prefill + 0-ULP multi-row decode + LMHead DirectPublish.
- **Commit 4a/4b/4c (`978e220a3`, `f4cf959ce`, `7d74da67c`)**: Prefill `HMMA`/`IMMA` (`m16n8k32.s8`) megakernels, resident LUTs, 5-warp PRMT `NoBpIQ15`, `64×64` Router, GDN `3×` GQA Shared-K WY dedup + `cp.async` double-buffered `phase6b` (`PF595: 771.93 -> 189.6 ms` = **`4.07×`** on `UD-IQ1_S`, **`0/7,176,192`** FP32 bit diffs!).
- **Commit 5 (`1816452ef`)**: `M=1..16` grouped verifier & LMHead redesign — hoisted metadata + `ld.global.cs`, `TransposedMmaTile16` (`Q5_K`/`Q8_0`), 1-pass `M16` `Q6_K`, 1-pass `r0+=4` 256-col Down, Wave-4 overlapped GDN `Alpha/Beta` (`-0.26/-0.36 ms`), concurrent QSA `Key||Query`, `Top-K||SharedGU` & `Compaction||SharedDown`, and **`128`-col SMEM-broadcast DP4A `Q6_K` LMHead** (`617 -> 359 µs` M8 = `1.72×`, `660 -> 395 µs` M16 = `1.67×`, `725 GB/s`).

### Live `2× RTX 3090 (sm_86, TP=2)` Pure-VRAM Release Certification (`-n 384`, 4-Cell Campaign)

| Model (`384/384` exact `ord==f7==f15==dyn`) | `PF595` (`85%` gate) | `M1` (`85%` gate) | `M8` `48L+LM` / E2E (`85%` 48L gate) | `M16` `48L+LM` / E2E (`85%` 48L gate) | `dyn15` tok/s |
|---|---:|---:|---:|---:|---:|
| **`UD-IQ1_S`** (`-n 384`, `-n 64` in parens) | **`191.1 ms`** (`189.6`, gate `138.2`) | **`8.36 ms`** (`8.25`, `121.2 t/s`, gate `7.25`) | **`15.63 ms`** / `21.80 ms` (`183.9 t/s` @64, `167.7` @384; gate `12.60`) | **`23.30 ms`** / `36.00 ms` (`120.3 t/s` @64, `112.3` @384; gate `17.98`) | **`189.1 tok/s`** (`70.7%` acc) |
| **`UD-IQ1_M`** (`-n 384`) | **`238.2 ms`** (`2,498 t/s`, gate `140.3`) | **`8.73 ms`** (`114.6 t/s`, gate `7.45`) | **`22.15 ms` E2E** (`208.9 t/s`, `51.8%` acc; gate `12.91`) | **`36.30 ms` E2E** (`151.1 t/s`, `29.9%` acc; gate `18.38`) | **`190.0 tok/s`** (`71.3%` acc) |

### Exact `nsys` Remaining Deltas for Wave 3 (`UD-IQ1_S`, `2× RTX 3090`)

- **`PF595` (`188.5 ms` GPU span -> `138.2 ms` gate, `-50.3 ms` gap)**: `HCFFN` `85.4 ms` (`61.0` S7 + `24.4` S4, already on `306 TOPS` IMMA), `GDN` `50.2 ms` (`~32 ms` TF32 WY recurrence + `~18 ms` QKV/Z/Out HMMA), `PeerPush` `26.9 ms` (PCIe Gen4 PXB `13.2 GB/s` floor), `QSA` `18.8 ms` (`9.8` Pre + `5.1` Attn + `3.9` Post), `PLE/Misc` `7.2 ms`. Wave 3 levers: Track 31B L47 continuation lightcone (`594/595`), GDN `M83` short-chunk + fused SMEM `L_inv` WY, IQ2/Q2_0 IMMA dequant-ALU compression, and `Q5_K`/`Q6_K` IMMA lift on dense prefill tiles.
- **`M1` (`8.25 ms` -> `7.25 ms` gate, `-1.00 ms` gap)**: `HCFFN` `3.84 ms` (`80 µs/L`), `M1_GDN` `2.30 ms`, `M1_QSA` `0.89 ms`, `Comm` `0.78 ms`, `LMHead` `0.31 ms` (`850 GB/s` HBM ceiling!), `Attn` `0.21 ms`. Wave 3 lever: HC Prefix `WriteNorm+Down+Up+ReadNorm` fusion & `IQ2` dequant-ALU reduction.
- **`M8` (`15.63 ms` `48L+LM` -> `12.60 ms` gate, `-3.03 ms` gap; E2E `21.80 ms` includes `6.17 ms` `7×` 1L MTP chain)**: `48L`: `HCFFN` `7.35 ms` (`50%`, `IQ2` dequant-ALU bound), `GDN` `4.14 ms`, `Comm` `1.35 ms`, `QSA` `1.38 ms`, `LMHead` `0.36 ms` (`725 GB/s`!), `PLE/Attn` `0.69 ms`. Note `1L MTP` E2E carries a `7×` / `15×` `306 µs` (`2.14 / 4.59 ms`) `Q6_K` LMHead HBM floor (`260.4 MB / 850 GB/s`).
- **`M16` (`23.30 ms` `48L+LM` -> `17.98 ms` gate, `-5.32 ms` gap; E2E `36.00 ms` includes `12.70 ms` `15×` 1L MTP chain)**: `48L`: `HCFFN` `11.5 ms`, `GDN` `5.67 ms`, `Comm` `2.15 ms`, `QSA` `1.93 ms`, `LMHead` `0.40 ms` (`659 GB/s`!), `PLE/Attn` `1.05 ms`. Wave 3 lever: high-`r_cnt` (`r_cnt >= 5`) grouped `IMMA` MoE Gate/Up + `GDN` recurrence/prefix fusion.
