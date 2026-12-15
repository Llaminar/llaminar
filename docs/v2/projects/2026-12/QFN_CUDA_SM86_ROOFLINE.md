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

## 4. Wave 2 Summary (`1f9fe561c..1816452ef`)

Wave 2 installed full-model persistent prefill & `M=1..16` grouped verifier megakernels, BF16 PLE TF32 prefill, `128`-col SMEM-broadcast `Q6_K` LMHead (`725 GB/s`), and `UD-IQ1_S` L18 heterogeneous gate/up support (`PF595: 771.93 -> 191.1 ms` on `UD-IQ1_S`, `238.2 ms` on `UD-IQ1_M`; `M1: 8.36 / 8.73 ms`; `dyn15: 189.1 / 190.0 t/s`).

## 5. Wave 3 & Wave 4 Summary (`a1d475795..Wave 4`)

Wave 3 delivered bit-exact CUDA codebook decode (`Tracks 34–37`), canonical `Q8_0 IMMA128` `PF_GDN`/`PF_QSA`, Track 31B Layer-47 lightcone, `-706 MB/GPU` GDN full-bank trim (`512+83`), `PeerPush` Attention AllReduce + `ShardLocalArgmax`, `4×8` BF16 PLE, and 64K CUDA QSA (`__dp4a` Phase 2A + Track 56 + `Sparse1RowTC`, `1.96×` at 64K M=512).

Wave 4 (5-arch `sm_80;86;89;90;121` `0B` spills, unmodified `gpu_kernel_text_budgets.json`, strict `0` differing output bits `off == f7 == f15 == dyn15`, `compat == 0`):
- **Regime B `dyn15` fix (`SamplingMath.h`)**: Eliminated prompt-suffix bypass window leak (`error=10` `InvalidDepthPolicy`) with replay coverage in `V2_Integration_MTPDynamicPolicy2`.
- **Prefill (`CUDARetainedPrefill{HCFFN,MoeKernels,Router}.cuh`)**: FP32 router `overlap_sg` (`SharedGateDotOnly`), `64`-row Phase 8b `Q2_0` strip balance, interleaved FP32 router TC, SMEM `s_sgn8` + double-buffered `s_w9` `NoBpIQ9B<13>` (`-80` barriers/tile, `lop3.b32`), warp-private SMEM broadcast in `RoutedDownQ20Grouped` (`118 -> 105` regs).
- **Grouped Verifier (`CUDASamplingKernels.cu`, `CUDAGroupedVerifierHCFFN{,Roofline}.cuh`)**: Parallelized `cuda_pack_shard_top2_confidence_from_partials_kernel` (`47.0 -> 2.95 µs`, `-0.66 ms/tx` `UD-IQ1_M f15`), 1024-thread `float4` top-2 pack, `lr_up <= 16` overlaid SMEM `gvFastHCUpReadQ8Fused80`, and `2× gvMmaM16N8K16Zero` + hoisted superblock cache + 1-ahead streaming in `gvIq2NineByte18Ldg128LdmTmma32Dyn`.

### Certified Wave 4 `2× RTX 3090 (sm_86, TP=2)` Release Results (`compat=0`, `0` diff bits)

| Quant (`--only-backends cuda`) | `PF595` (`512+83`, `--no-prefix-cache`) | `M=1` (`85%` gate) | `f7 (M=8)` | `f15 (M=16)` | `dyn15` (Dynamic MTP 2.0) |
|---|---:|---:|---:|---:|---:|
| **`UD-IQ1_S`** | **`159.35 ms`** (`99.94%` GPU busy) | **`6.68 ms` / `149.6 t/s`** (`7.25`, **GREEN `92.2%`**) | `14.53 ms/tx` (`284.2 t/s`) | **`22.07 ms/tx`** (`223.1 t/s`) | **`13.04 ms/tx` (`288.8 t/s`)** |
| **`UD-IQ1_M`** | **`160.57 ms`** (`-1.43 ms` vs base) | **`6.84 ms` / `146.1 t/s`** (`7.45`, **GREEN `92.5%`**) | **`14.78 ms/tx`** (`279.4 t/s`) | **`22.47 ms/tx`** (`211.0 t/s`) | **`14.27 ms/tx` (`309.2 t/s`)** |

> **Silicon-proven `0-ULP` physical-ceiling audit (`nsys --cuda-graph-trace=node`)**:
> - **`PF595` (`159.35 ms`, `0.09 ms` idle)**: `PeerPush (194×)` = `24.91 ms` (`92.4%` PXB wire), `PLE+FA2+Embed/LMHead` = `8.42 ms`, `HCFFN (48L)` = `68.4 ms` (`P9_Fold` `97%` GDDR6X, `P8 Q2_0` `87%` mixed R+W, `P6 IQ2` `97%` 1-issue/clk saturated at `2,280/2,352` cyc under non-FMA `device_fp32_contract::add`), `GDN+QSA (48L)` = `57.2 ms` (`96L` HC prefix `26.8 ms` @ `95%` GDDR6X, Block-WY `10.6 ms`, and per-`BK=32` exact `I2FP+FMUL+FADD` physically capping `sm_86` at `54–96 TOPS` vs idealized `328 TOPS`). Reaching `~140 ms` requires explicit user authorization for KLD-certified `<= 1e-4` prefill (`fmaf` + FP16 `HMMA`).
> - **`f15` (`22.07 / 22.47 ms/tx`)**: Section 2's analytic `fixed=7.20 ms` omitted the 15× draft chain (`15× LMHead` `3.55–4.67 ms` @ `88–96%` GDDR6X + `15× blk.48` `2.94 ms`) + `173× PeerPush` (`1.65 ms` @ `92%` PXB) + `QSA/FA/GDNRestore/LMHead` (`2.43 ms`) = `10.6–11.6 ms` fixed floor, plus `36L GDN` (`3.32 ms`) and `48L HCFFN` (`7.72 ms`, `ShardIQ2 = 477.88/480 KB`). Live `dyn15` already delivers **`288.8 / 309.2 t/s`** (`2.0–2.1×` `M=1`).

### Certified `sm_86` Long-Context CUDA QSA (`TP2 12Q/1KV`, `64K`, Captured, `memcmp == 0`)

| Shape | FP32 Indexer | Phase 2A `__dp4a` + Track 56 | Speedup | Sparse FA2 (`Sparse1RowTC` @512) | Total QSA | Track 56 Telemetry (`M=512, b=32`) |
|---|---:|---:|---:|---:|---:|---|
| `64K M=1` | `71.7 µs` | **`37.1 µs`** | **`1.93×`** | `13.7 µs` | **`50.8 µs`** | `16K`: `|U|=58.6K (u=0.923)`, `H=471K (a=0.232)`, `S_32=8.04×` |
| `64K M=8` | `125.6 µs` | **`54.7 µs`** | **`2.30×`** | `50.0 µs` | **`104.6 µs`** | `32K`: `|U|=100.7K (u=0.781)`, `H=535K (a=0.130)`, `S_32=5.31×` |
| `64K M=16` | `128.1 µs` | **`71.1 µs`** | **`1.80×`** | `84.0 µs` | **`155.1 µs`** | `64K`: `|U|=155.4K (u=0.598)`, `H=592K (a=0.071)`, `S_32=3.81×` |
| `64K M=512` | `2,037.0 µs` | **`1,041.4 µs`** | **`1.96×`** | **`730.1 µs`** | **`1,771.5 µs`** | Exact `0`-diff-bit active-row sparse refinement |
