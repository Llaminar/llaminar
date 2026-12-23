# Qwen4-35B-A3B Hybrid ExpertOverlay Roofline Dashboard

- **Model:** `Qwen4-35B-A3B` (`qwen4exp`: 40 main layers = 30 GDN + 10 QSA + `blk.40` MTP predictor; `H=2048`, `R_HC=256`, `E=256`, `top_k=8`, `F_routed=512`, `F_shared=512`, `V=248,320`)
- **Branch / Lane:** `feat/qwen4-35b-overlay` (`qwen4-overlay`, forked from `372611369`, worktree `/tmp/qwen4-overlay`)
- **Build & Harness:** Release (`-O3`, AVX-512, `sm_80;86;89` + `gfx906;gfx1100`, `0 B` spills, `< 7,000` lines/TU), quiet-host under `/tmp/with_domain_lock.sh all`, `unset LLAMINAR_PERF_STATS_JSON`, `-c 65536 --no-prefix-cache -t 0 --top-k 1 --top-p 1 -s 42 -n 128`, `GOMP_SPINCOUNT=3000000`.
- **Prompts:** Prose (`benchmarks/prompts/qwen36_mtp_fixed.txt`, `425t`), Code (`122t` lock-free queue/ring), Context Ladder (`2K → 60K`).

---

## 1. Empirical Host Ceilings & Actual-Split Roofline Model

Every hybrid cell is graded against its **actual runtime-admitted `avg_tier0_cap / 256` split** and **observed GPU hit rate (`hit`)**. Hot-Prior cells are graded strictly against their Hot-Prior actual-hit roof (never against a Cold roof).

| Hardware Anchor | Empirical Ceiling (This Host, Matched Base) | Basis |
|---|---|---|
| **Pure `2×CUDA` TP (`2×RTX 3090`, `Q8_0`, FP16 AR)** | **PF `6,437.97 t/s`** · **M=1 `166.19 t/s`** · Code PF `3,761.87` / M=1 `166.91` | Quiet-host Release (`--only-strategies tp`) + `nsys` SQLite (`3.50 ms` non-FFN + `2.52 ms` FFN+AR) |
| **Pure `2×CUDA` TP (`2×RTX 3090`, `Q8_0`, FP32 AR)** | **PF `5,546.83 t/s`** · **M=1 `169.25 t/s`** · MTP `537.87 t/s` | Quiet-host Release (`--tp-allreduce-precision fp32`) |
| **`1×RTX 3090` (`873.8 GB/s`)** | **Q8_0:** PF `~4,750` / M=1 `~116 t/s` · **UD-Q4_K_XL:** PF `~5,050` / M=1 `~124 t/s` | Scaled from empirical `2×CUDA` `nsys` timings (`2×` per-GPU FFN/GDN, zero AR) |
| **Pure `4×MI50` TP (`4×876.8 GB/s`, `372611369` base)** | **Q8_0:** PF `4,888.55` / M=1 `85.02` · **UD-Q4_K_XL:** PF `4,944.41` / M=1 `86.71 t/s` | Matched-base `372611369` Pure `4×MI50` TP anchors (`4×MI50` direct P2P switch; `255/256` Hybrid Overlay PF roof is `~4,600` / `~4,650 t/s` after `1/256` CPU tier + posted PeerPush) |
| **`1×MI50` (`876.8 GB/s`, `372611369` base)** | **Q8_0:** PF `~2,150 t/s` · M=1 `~56 t/s` (Hot) / `~51 t/s` (80% Cold) | Empirical `1×MI50` HBM2/VALU + `2×Xeon` spillover roof on `372611369` base |
| **`2×Xeon Gold 6238R` (2×28c AVX-512 VNNI)** | STREAM DDR4 `175.8 GB/s` (`140 GB/s` concurrent) · VNNI PF `6.60 TOPS` (`Q8_0`) / `5.30 TOPS` (`Q4`) | Host STREAM & `QFN_2XCUDA_2XCPU_ROOFLINE.md` empirical measurements |

---

## 2. Canonical Release Results (`2×CUDA+2×CPU`, `1×CUDA+2×CPU`, `4×MI50+2×CPU`, `1×MI50+2×CPU`)

### 2.1 `2×CUDA + 2×CPU` (`48 GB` VRAM + `2×Xeon`, CERTIFIED `[overlay-cuda-certified]` `#4025`)

| Config / Quant | Tier-0 Cap & Hit | Mode | Prefill (`t/s`) | PF Roof / `%` | Decode (`t/s`) | DC Roof / `%` | MTP Speedup / Acc | M=1 vs MTP Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`Q8_0` OFF (prose, FP16 AR)** | `256/256` (`100%`) | M=1 | **5,499.89** | 6,438 / **85.4%** | **141.96** | 166.2 / **85.4%** | — | baseline |
| **`Q8_0` OFF (prose, FP16 AR)** | `256/256` (`100%`) | MTP | **5,408.56** | 6,165 / **87.7%** | **194.01** | — | `+1.37×` (`45.0%`) | FP16 AR upstream diff (`*`) |
| **`Q8_0` OFF (code, FP16 AR)** | `256/256` (`100%`) | M=1 | **3,296.63** | 3,762 / **87.6%** | **142.75** | 166.9 / **85.5%** | — | baseline |
| **`Q8_0` OFF (code, FP16 AR)** | `256/256` (`100%`) | MTP | **3,239.14** | 3,579 / **90.5%** | **202.09** | — | `+1.42×` (`43.0%`) | FP16 AR upstream diff (`*`) |
| **`Q8_0` OFF (prose, FP32 AR)** | `256/256` (`100%`) | M=1 | **4,788.50** | 5,547 / **86.3%** | **141.77** | 169.3 / **83.8%** | — | **`0/128` bit-exact** (vs PureTP!) |
| **`Q8_0` OFF (prose, FP32 AR)** | `256/256` (`100%`) | MTP | **4,739.80** | 5,303 / **89.4%** | **625.06** | — | **`+4.41×`** (`93.3%`) | **`0/128` bit-exact** |
| **`Q8_0` DYN (prose, FP16 AR)** | `255/256` (`99.6%`) | M=1 | **4,389.78** | — | **124.98** | — | — | coherent |
| **`UD-Q6_K_XL` OFF (prose)** | `256/256` (`100%`) | M=1 | **5,084.50** | 5,980 / **85.0%** | **138.70** | 162.5 / **85.4%** | — | coherent |
| **`UD-Q4_K_XL` OFF (prose)** | `256/256` (`100%`) | M=1 | **5,187.83** | 6,050 / **85.7%** | **139.53** | 163.5 / **85.3%** | — | baseline |
| **`UD-Q4_K_XL` OFF (prose)** | `256/256` (`100%`) | MTP | **5,033.50** | 5,850 / **86.0%** | **643.05** | — | **`+4.61×`** (`93.3%`) | **`0/128` bit-exact** |

> `(*)` Pure `2×CUDA` TP on `4dbcb430a` also diverges under FP16 AR; Overlay matches Pure TP `0/32` bit-exact under FP32 AR prose and `0/128` M=1 vs MTP on `UD-Q4_K_XL` FP16 & `Q8_0` FP32 prose.

### 2.2 `1×CUDA + 2×CPU` Realistic Heavy CPU Spillover (`24 GB` VRAM + `2×Xeon`)

| Quant & Regime | Admitted `avg_tier0_cap` | Observed GPU Hit | Prefill (`t/s`) | Actual-Split PF Roof / `%` | Decode (`t/s`) | Actual-Split DC Roof / `%` | MTP Speedup / Acc / Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`UD-Q4_K_XL` Cold M=1** | `215.9/256` (`84.3%`) | `84.96%` | **3,169.27** | 3,630 / **87.3%** | **94.58** | 108.0 / **87.6%** | — |
| **`UD-Q4_K_XL` Hot-Prior M=1** | `215.9/256` (`84.3%`) | `99.89%` | **4,328.39** | 4,850 / **89.2%** | **110.30** | 122.0 / **90.4%** | — |
| **`UD-Q4_K_XL` Hot-Prior MTP** | `151.2/256` (`59.1%`) | `99.27%` | **4,318.55** | 4,800 / **90.0%** | **410.50** | — | **`+3.72×`** (`93.3%`) |
| **`Q8_0` Cold M=1** | `130.4/256` (`50.9%`) | `51.54%` | **1,994.49** | 2,273 / **87.7%** | **75.94** | 87.0 / **87.3%** | — |
| **`Q8_0` Hot-Prior M=1** | `130.4/256` (`50.9%`) | `96.96%` | **4,418.13** | 4,750 / **93.0%** | **98.39** | 112.0 / **87.8%** | — |
| **`Q8_0` Hot-Prior MTP** | `89.1/256` (`34.8%`) | `91.51%` | **3,371.32** | 3,850 / **87.6%** | **315.79** | — | **`+3.21×`** (`93.3%`, **`0/128` bit-exact**) |

### 2.3 `4×MI50 + 2×CPU` (`128 GB` HBM2 + `2×Xeon`, PeerPush Direct-P2P, `0` Overlay `GeneralCompat`)

| Config / Quant | Tier-0 Cap (`plan`) | Mode | Prefill (`t/s`) | PF vs Hybrid Roof / Pure TP | Decode (`t/s`) | DC vs Pure TP (`85.0`) | MTP Speedup / Acc | M=1 vs MTP Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`Q8_0` OFF (prose, 425t)** | `255/256` (`99.6%`) | M=1 | **3,982.19** | **86.6%** / 81.5% | **92.62** | **108.9%** | — | baseline |
| **`Q8_0` OFF (prose, cap=16)** | `255/256` (`99.6%`) | MTP | **3,810.68** | **82.8%** / 78.0% | **277.91** | — | **`+3.00×`** (`90.6%`, `d=14`) | **`0/128` bit-exact** |
| **`Q8_0` DYN (prose, `→100%` hit)** | `255/256` (`→100%`) | M=1 | **3,879.79** | **84.3%** / 79.4% | **107.27** | **126.2%** | — | **`0/128` bit-exact vs OFF** |
| **`Q8_0` OFF (code, 122t)** | `255/256` (`99.6%`) | M=1 | **2,365.87** | — | **92.23** | **108.5%** | — | baseline |
| **`Q8_0` OFF (code, cap=16)** | `255/256` (`99.6%`) | MTP | **2,284.74** | — | **106.95** | — | **`+1.16×`** (`36.5%`, `d=7`) | **`0/128` bit-exact** |
| **`UD-Q4_K_XL` OFF (prose)** | `255/256` (`99.6%`) | M=1 | **4,008.36** | **86.2%** / 81.1% | **68.61** | — | — | baseline |
| **`UD-Q4_K_XL` OFF (cap=16)** | `255/256` (`99.6%`) | MTP | **3,845.95** | **82.7%** / 77.8% | **186.74** | — | **`+2.72×`** (`90.6%`, `d=14`) | **`0/128` bit-exact** |

> Progression on `4×MI50 + 2×CPU` `Q8_0` prose: Prefill **`3,177 → 3,982 t/s` (`+25.3%`)**; M=1 Decode **`70.44 → 92.62 (OFF) / 107.27 (DYN) t/s` (`+31.5% / +52.3%`)**; Dynamic MTP unlocked full `cap=16` (`d=14`) at **`277.91 t/s`** (`OV = 966.60 t/s`) on `Q8_0` and **`186.74 t/s`** (`OV = 694.77 t/s`) on `UD-Q4_K_XL` with **`0/128` token-ID bit-exact parity** (including `Q8_0` OFF vs DYN `0/128`!).

### 2.4 `1×MI50 + 2×CPU` Realistic Heavy CPU Spillover (`32 GB` HBM2 + `2×Xeon`, `Q8_0`, `0` Overlay `GeneralCompat`)

| Quant & Regime | Admitted `avg_tier0_cap` | Observed GPU Hit | Prefill (`t/s`) | Actual-Split PF Roof / `%` | Decode (`t/s`) | Actual-Split DC Roof / `%` | MTP Speedup / Acc / Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Q8_0` Cold M=1 (observe)** | `205.0/256` (`80.1%`) | `80.63%` | **1,888.22** | 2,150 / **87.8%** | **43.99** | 51.0 / **86.3%** | — |
| **`Q8_0` Hot-Prior M=1** | `205.0/256` (`80.1%`) | `100.00%` | **1,923.56** | 2,150 / **89.5%** | **51.03** | 56.0 / **91.1%** | **`0/128` bit-exact vs Cold** |
| **`Q8_0` Hot-Prior MTP (cap=16)** | `187.4/256` (`73.2%`) | `99.98%` | **1,916.18** | 2,150 / **89.1%** | **147.54** | — | **`+2.89×`** (`90.6%`, `d=14`, **`0/128` bit-exact**) |

---

## 3. Linear Context Scaling (`2K → 60K+`, `--no-prefix-cache`, `Q8_0` OFF M=1, `>= 80%` Gate)

| Context | `2×CUDA+2×CPU` PF (`t/s`, Ret) | `2×CUDA+2×CPU` DC (`t/s`, Ret) | `4×MI50+2×CPU` PF (`t/s`, Ret) | `4×MI50+2×CPU` DC (`t/s`, Ret) | Gate |
|---|---:|---:|---:|---:|---|
| **2K** (`2,161 / 2,170t`) | `5,452.13` (`100.0%`) | `133.81` (`100.0%`) | `4,023.52` (`100.0%`) | `88.15` (`100.0%`) | Anchor |
| **8K** (`8,219 / 8,214t`) | `5,473.86` (`100.4%`) | `132.19` (`98.8%`) | `3,759.19` (`93.4%`) | `81.87` (`92.9%`) | **PASS** |
| **32K** (`32,900 / 32,406t`) | `5,369.43` (`98.5%`) | `131.14` (`98.0%`) | `3,656.85` (`90.9%`) | `83.12` (`94.3%`) | **PASS** |
| **60K** (`61,521 / 60,527t`) | **`5,369.18` (`98.5%`)** | **`131.25` (`98.1%`)** | **`3,555.53` (`88.4%`)** | **`81.88` (`92.9%`)** | **PASS** |

---

## 4. Root-Caused Bottlenecks & Fixes Landed on `feat/qwen4-35b-overlay`

1. **CUDA `2×CUDA+2×CPU` & `1×CUDA+2×CPU` (committed `22718c210`, certified `#4025`):**
   - Exact 0-ULP `ContinuationCohort` weighted prefold (`CUDAMappedOverlayInlineProtocol.cuh`, `CUDAMappedGroupedVerifierHCFFN{,M1}.cuh`); FP16 peer prefill transport (`+875 t/s` PF, `85.4%`); single-CTA `M=1` publish + hidden local prefold (`141.96 t/s`, `85.4%`); `shared_decode_ticket_cutpoint` unlocking `1×CUDA+2×CPU` Dynamic MTP (`410.50` / `315.79 t/s`, `0/128`); static all-GPU `OFF` admission & overlay scratch BOM.
2. **ROCm `4×MI50+2×CPU` Prefill `+805 t/s` (`+25.3%`) & `#4039` KLD/Reset Certification (`MoEOverlayNodeLocalRouteExchange.{h,cpp}`, `ROCmMappedOverlayReturnFoldGate.{h,hip}`, `MoEIntermediateShardROCmMappedReturnFoldGateStage.inc`):**
   - **Direct-P2P PeerPush Dense Broadcast:** Replaced `root_dense_payload` remote PCIe BAR P2P reads (which corrupted `gfx906` multi-GPU reads) and split-brain `prefer_root_vram` with posted P2P writes from `ROCm:0` into each peer's own local `PeerCoherent` VRAM (`direct_p2p_peer_dense_payload_bufs_[p]`), restoring one unambiguous `densePublicationBinding(DeviceId)` with zero remote P2P reads and zero Host-RAM bounce.
   - **Short-Prompt `peer_sent_combined_fp16` Fix:** Gated `peer_sent_combined_fp16` strictly on runtime `eff_rows > 16u` (never `physical_rows > 16u`), eliminating stale `peer_shared_payload` reads when `<= 16`-token prompts execute inside a `64`-row captured prefill bucket.
   - `CombinedFP16` 16B-burst peer prefill (`routed_p + gate * shared_p` fused into one payload), Phase-0 local fold overlap on idle CTAs, and Phase-0 cached peer format bits (`peer_phase0_status`) eliminating 1,275 Host-RAM PCIe reads/layer.
3. **ROCm `4×MI50+2×CPU` Decode `M=1` & Full `cap=16` Dynamic MTP (`ROCmMappedGroupedVerifierHCFFN1024Qwen4.hip`, `ROCmMappedGroupedVerifierHCFFNCompact8Qwen4.hip`, `ROCmMappedGroupedVerifierHCFFNShard0.hip`, `ROCmMappedOverlayReturnFoldGate.hip`):**
   - Fused `{PeerPublish, SharedExpertGate(NonRootObserver), PeerReceiveCombined}` into `ROCmMappedOverlayPeerExchange` for `seq_len <= 16` (`-40` graph nodes/forward, fixing `ROCm:1..3` `357 > 352` verifier node limit -> `317` nodes).
   - Two-chunk (`rows 0..7` + `rows 8..15`) `Compact8Qwen4` with exact `inv.row_capacity` validation (fixing `readLiveRows` trap on `live >= 9`), 0-ULP `rocm_moe_wave_reduce_sum_f32` + `1.0f / top_sum` softmax match vs `M1-1024Qwen4`, and lossless FP32 `dense_pub_fp16 = false` for `seq_len <= 16`.
   - Added `Q5_K` `7/7` HC specialization in `Shard0` eliminating all overlay `GeneralCompat` warnings on `UD-Q4_K_XL`.

---

## 5. 64K Frozen-History KLD Certification, Spills, Replay & Static Verification

- **PyTorch/HF Frozen-History KLD (`4×MI50 + 2×CPU @ 64K`, `16` histories, `248,320` vocab, `--no-prefix-cache --no-mtp`):**
  - **`UD-Q4_K_XL`:** **`passed = True`**, **`reset_byte_equal = True`** · PF `mean_kl = 1.852111e-02` (`top1 = 100.00%`, `top5 = 92.50%`, `tail = 0.0%`) · DC `mean_kl = 9.434921e-03` (`top1 = 95.83%`, `top5 = 96.88%`, `tail = 0.0%`).
  - **`Q8_0`:** **`passed = True`**, **`reset_byte_equal = True`** · PF `mean_kl = 1.817652e-02` (`top1 = 93.75%`, `top5 = 98.75%`, `tail = 0.0%`) · DC `mean_kl = 1.269967e-02` (`top1 = 96.88%`, `top5 = 95.00%`, `tail = 0.0%`).
- **Zero Spills & TU Ceiling:** `0 B` memory register spills across `sm_80;86;89` and `gfx906;gfx1100`; every modified TU `< 7,000` lines (max `CUDAMappedOverlayReturnFoldGate.cu` `6,259`, `ROCmMappedOverlayReturnFoldGate.hip` `5,361`, `MoEIntermediateShardPipeline.cpp` `4,775`).
- **Replay Suites (`ProductionTestPreflight`):**
  - CUDA: `CUDAMappedGroupedVerifierHCFFNReplay.Qwen4ContinuationCohortPrefoldM1SingleCtaAndGrouped0UlpReplay` — **PASS**.
  - ROCm: `v2_integration_rocm_tiered_overlay_megakernel_replay` — **11/11 PASS** (10/10 single-GPU incl. `Qwen4Compact8Chunk2_Cap16_BitExactVsM1_AndInlineCPUTicket` + new `PrefillBucket64_CombinedFP16_LargeToSmallResetReplay_BitExact` across `live_rows = {48, 9, 9, 32, 9, 0}` with poisoned `peer_shared_payload` and `0` bit diffs, plus `InSwitchP2PBroadcastAndReturnFoldAreBitExact` on `4×MI50`).
- **Static Policies:** `10/10 PASS` (`V2_Unit_Static_*`, `V2_Unit_TULineLimitPolicy`, `V2_Integration_TULineLimitPolicy`).
