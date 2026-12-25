# Qwen4-35B-A3B CUDA Roofline Tuning Dashboard (`2×CUDA TP=2` & `1×CUDA 24 GB`)

> Companion to [`QFN_CUDA_SM86_ROOFLINE.md`](QFN_CUDA_SM86_ROOFLINE.md) and [`QFN_CODEBOOK_AWARE_ROOFLINE.md`](QFN_CODEBOOK_AWARE_ROOFLINE.md) for the **Qwen4-35B-A3B (`qwen4exp`)** CUDA `sm_86` (`RTX 3090`, 24 GB, NUMA-0 pinned) lane. Reproducible analytical roofline reference: `/tmp/qwen4_35b_roofline.py` (both raw GDDR6X-bytes and calibrated codebook-aware `sm_86` models).

## 1. Quiet-Host Canonical Release Signoff (`64K` Context, `--no-prefix-cache`, `-t 0 --top-k 1 --top-p 1 -s 42 -n 128`)

Measured under `/tmp/with_domain_lock.sh all` with `unset LLAMINAR_PERF_STATS_JSON`, Release `llaminar2` (`-O3`), **zero `GeneralCompat` across all 40/40 trunk layers** on all 5 models (`2x_q8` & `2x_q6xl` also have zero `GeneralCompat` on `blk.40`).

### Prose (`benchmarks/prompts/qwen36_mtp_fixed.txt`, `425t`)

| Config / Quant (`64K`) | Baseline PF | **Final PF** | `%Raw / %Cal Roof` | **M=1 Decode** | `%Raw / %Cal Roof` | **Dyn MTP** (`Spd`, `Acc%`) | `off==dyn` Parity |
|---|---:|---:|:---:|---:|:---:|---:|:---:|
| **`2×CUDA TP=2` `Q8_0`** | — | **`6,564.8 t/s`** | **`96.0% / 99.1%`** | **`192.6 t/s`** | `81.3% / 90.2%` | **`264.0 t/s`** (`1.37×`, `41.7%`) | **`0/128`** ✅ |
| **`2×CUDA TP=2` `UD-Q6_K_XL`** | — | **`6,026.6 t/s`** | `81.3% / 84.2%` | **`192.4 t/s`** | `78.1% / 86.9%` | **`221.2 t/s`** (`1.15×`, `33.7%`) | **`0/128`** ✅ |
| **`2×CUDA TP=2` `UD-Q4_K_XL`** | `6,120` | **`6,086.3 t/s`** | `77.7% / 80.5%` | **`195.1 t/s`** | `75.5% / 84.4%` | **`1,023.6 t/s`** (**`5.25×`**, `86.8%`) | **`0/128`** ✅ |
| **`1×CUDA 24G` `UD-IQ3_S`** | `607` | **`4,334.5 t/s`** (**`7.14×`**) | `59.9% / 69.6%` | **`152.8 t/s`** | `58.7% / 71.3%` | **`153.1 t/s`** (`1.00×`, `37.2%`) | **`0/128`** ✅ |
| **`1×CUDA 24G` `UD-Q3_K_XL`** | `873` *(OOM @ 64K)* | **`4,958.1 t/s`** (**`5.68×`**) | `64.9% / 76.0%` | **`153.9 t/s`** | `70.0% / 82.1%` | **`189.7 t/s`** (`1.23×`, `31.8%`) | **`0/128`** ✅ |

### Code (`450t` C++20/CUDA Megakernel Prompt)

| Config / Quant (`64K`) | **PF (`off`)** | **M=1 Decode** | **Dyn MTP** (`Spd`, `Acc%`) | `off==dyn` Parity |
|---|---:|---:|---:|:---:|
| **`2×CUDA TP=2` `Q8_0`** | `5,833.6 t/s` | `192.7 t/s` | **`821.8 t/s`** (**`4.27×`**, `86.4%`) | **`0/128`** ✅ |
| **`2×CUDA TP=2` `UD-Q6_K_XL`** | `5,331.5 t/s` | `192.6 t/s` | **`243.9 t/s`** (`1.27×`, `42.1%`) | **`0/128`** ✅ |
| **`2×CUDA TP=2` `UD-Q4_K_XL`** | `5,377.8 t/s` | `194.6 t/s` | **`222.6 t/s`** (`1.14×`, `33.5%`) | **`0/128`** ✅ |
| **`1×CUDA 24G` `UD-IQ3_S`** | `3,661.8 t/s` | `152.6 t/s` | **`335.6 t/s`** (**`2.20×`**, `71.4%`) | **`0/128`** ✅ |
| **`1×CUDA 24G` `UD-Q3_K_XL`** | `4,218.2 t/s` | `153.7 t/s` | **`176.9 t/s`** (`1.15×`, `34.1%`) | **`0/128`** ✅ |

- **Zero `dyn < off` regressions** across all 10/10 prose + code runs (`1.00×`–`5.25×`).
- **`oneshot` `off == dyn` byte-exact parity**: `2×CUDA UD-Q4_K_XL` `EXACT (3,367/3,367 B)`, `1×CUDA UD-IQ3_S` `EXACT (3,518/3,518 B)`.

## 2. `2K → 64K` Linear Context Scaling (`-c 65536 --no-prefix-cache -n 16`, Gate `>= 80%`)

| Config / Quant | `2K PF` (`2,125t`) | `8K PF` (`8,075t`) | `32K PF` (`31,875t`) | `64K PF` (`61,200t`) | **PF Retention** | `2K DC` | `64K DC` | **DC Retention** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`2×CUDA` `Q8_0`** | `6,588.9` | `6,709.0` | `6,632.9` | `6,511.9` | **`98.8%`** ✅ | `185.3` | `180.5` | **`97.4%`** ✅ |
| **`2×CUDA` `UD-Q6_K_XL`** | `6,024.8` | `6,088.3` | `5,995.4` | `5,917.5` | **`98.2%`** ✅ | `185.5` | `178.5` | **`96.2%`** ✅ |
| **`2×CUDA` `UD-Q4_K_XL`** | `6,076.0` | `6,149.5` | `6,049.1` | `5,962.3` | **`98.1%`** ✅ | `186.8` | `180.1` | **`96.4%`** ✅ |
| **`1×CUDA` `UD-IQ3_S`** | `4,056.3` | `4,039.6` | `3,952.6` | `3,897.2` | **`96.1%`** ✅ | `148.9` | `143.8` | **`96.6%`** ✅ |
| **`1×CUDA` `UD-Q3_K_XL`** | `4,728.4` | `4,651.0` | `4,564.3` | `4,501.2` | **`95.2%`** ✅ | `150.6` | `144.7` | **`96.1%`** ✅ |

## 3. Golden PyTorch/HF Frozen-History KLD Canary & QFN `0`-Regression Proof

- **`2×CUDA TP=2` `UD-Q4_K_XL`** (`16` histories, `248,320` vocab, `--no-prefix-cache --no-mtp`): **`passed = True`, `reset_byte_equal = True`** · PF `mean_kl = 1.821e-02` (`top1 = 100.00%`, `top5 = 93.75%`, `tail = 0.0%`) · DC `mean_kl = 1.168e-02` (`top1 = 92.71%`, `top5 = 94.58%`, `tail = 0.0%`).
- **`1×CUDA` `UD-IQ3_S`** (`16` histories, `248,320` vocab, `--no-prefix-cache --no-mtp`): **`passed = True`, `reset_byte_equal = True`** · PF `mean_kl = 1.044e-02` (`top1 = 100.00%`, `top5 = 97.50%`, `tail = 0.0%`) · DC `mean_kl = 6.908e-03` (`top1 = 93.75%`, `top5 = 94.17%`, `tail = 0.0%`).
- **QFN `2×CUDA` `UD-IQ1_S` `0`-Regression Check** (`qwen36_mtp_fixed.txt`, `--no-prefix-cache --no-mtp`): PF **`3,968.8 t/s`** (`107.08 ms` @ `425t` ≈ `149.9 ms` @ `595t`, beating Wave 4 `159.35 ms`), M=1 **`145.4 t/s`** (`6.88 ms/t`).

## 4. Calibrated `sm_86` Roofline Audit (`M_pf = 437t`, `M_dec = 1`)

Calibrated from [`QFN_CUDA_SM86_ROOFLINE.md`](QFN_CUDA_SM86_ROOFLINE.md) (`82 SMs`, `1.776 GHz`, `873.8 GB/s` RO GDDR6X, `0-ULP` per-`BK=32` `I2FP+FMUL+FADD`, per-`m_tile` codebook unpack/SMEM-LUT, `fixed_m1 = 1.95 ms` TP=2 / `1.30 ms` TP=1):

- **`2×CUDA` `Q8_0` (`99.1%` PF / `90.2%` M=1)** & **`UD-Q6_K_XL` (`84.2%` PF / `86.9%` M=1)** & **`UD-Q4_K_XL` (`80.5%` PF / `84.4%` M=1)** sit directly against the `0-ULP` per-`BK=32` dequant + `PXB` PCIe4 AllReduce (`11.4 ms` PF / `0.82 ms` M=1) physical floor.
- **`1×CUDA` `UD-IQ3_S` (`69.6%` PF / `71.3%` M=1)** & **`UD-Q3_K_XL` (`76.0%` PF / `82.1%` M=1)** achieved **`7.14×`** and **`5.68×`** PF speedups via `ShardIQ3S` / `ShardQ3X` + `Q5_Q5_HC6` GDN (`V2Imma64x64BK64`) + `Q6_Q6_HC6` QSA; remaining `UD-IQ3_S` gap reflects `30L` `Q5_K` GDN (`32.1 ms` in `nsys`) + `40L` `IQ3_XXS`/`IQ3_S`/`IQ4_XS` SMEM-LUT decode (`51.7 ms`) under strict `0-ULP` arithmetic.

## 5. Key Architectural & Kernel Deliverables

1. **Deterministic `2×CUDA` `off == dyn` Parity Fix (`src/v2/models/qwen35/Qwen35Graph.cpp`)**: Aligned `original_k`/`original_v` output slices on TP=2 `SparseAttention` layers when MTP graph capacity is retained, eliminating the deterministic `off` vs `dyn` token divergence (`0/128` across all 10/10 runs).
2. **`1×CUDA @ 64K` BOM Reclamation (`src/v2/planning/{MemoryPlanner,RankMemoryPlanInputs}.cpp`, `Qwen4ExpPredictorGraph.cpp`)**: Enabled `cuda_qfn_persistent_megakernels` for single-GPU CUDA `qwen4exp`, pricing main forwards as `BoundedMegakernel` and 1L MTP sidecars as `BoundedFlatHelper` (`> 1.5 GiB` reclaimed, admitting `UD-Q3_K_XL` and `UD-IQ3_S` at `64K` on 24 GB).
3. **Specialized Prefill & Verifier Shards (`ShardQ6`, `ShardQ3X`, `ShardIQ3S`, `GDNShard3`, `QSAShard2`)**:
   - Eliminated all trunk `GeneralCompat` dispatches across `Q8_0`, `UD-Q6_K_XL`, `UD-Q4_K_XL`, `UD-Q3_K_XL`, and `UD-IQ3_S` (`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`), keeping `CUDARetainedPrefillHCFFNShard3.cu` unchanged (`622.50/624 KB`) and all text-budget limits unmodified.
   - Added resident `IQ3_S` (`2 KB`) & `IQ3_XXS` (`1 KB`) SMEM LUTs, `BN64` stride-72 bank-conflict-free `y64[2][32][72]` epilogue, `kUnrollMc` Hopper/Ampere tuning, and value-copied `warp32` descriptors (`STACK:0 LOCAL:0`).
4. **`M=1` & Grouped Verifier Generalizations (`CUDAGroupedVerifier{HCHead,GDNM1,QSA,HCFFNM1,HCFFNRoofline}.*`)**:
   - Generalized `H=2048` / `R=256` / `Fs=512` (`sh_bps=2` `shared_down` support) fast paths, `use_kv16` (`384→320` exact 1.0 wave on `2×CUDA` QSA), `m1DualTile32Fast` for `IQ3_S`/`IQ3_XXS`/`IQ4_XS`, `m1DirectDownCoalesced128<5>` 1-ahead prefetch (`+3.2 t/s` on `1×CUDA UD-Q3_K_XL`), and `ExecutionPlanBuilder` Qwen4-35B MTP depth-controller admission.

## 6. Verification & Build Hygiene Summary

- **4-Arch Shipping CUDA Verification (`sm_80;sm_86;sm_89;sm_90`)**: **34/34** Qwen4Exp CUDA TUs compiled with **`0 B` spills**, **`STACK:0 LOCAL:0`**, **`gpu_text_guard.py` PASS** (zero budget increases), and **`nvlink` PASS on all 4 archs (`sm_80`, `sm_86`, `sm_89`, `sm_90`)**.
- **`ProductionTestPreflight` CUDA Replay Suites**: `V2_Integration_CUDARetainedPrefillGDNQSAReplay` + `V2_Integration_CUDAGroupedVerifierHCFFNRooflineReplay` (expanded with `ShardQ6`, `ShardQ3X` `sh_bps=2`, `ShardIQ3S` `hc_up=Q6_K` at Qwen4-35B geometry) **`2/2 PASS`** (`0-ULP` `memcmp == 0`).
- **Planning Unit Tests**: `v2_test_memory_planner` (`RankMemoryPlanInputs.*:Test__MemoryPlanner.CapturedServing*`, including new `SingleGPUCUDAPersistentMegakernelBOMForQwen4Exp`) **`43/43 PASS`**.
- **Static & TU Policies**: **`48/48` script-based `StaticAnalysis|SourcePolicy` tests PASS** (`NoDefaultStreamInGPUCode`, `TULineLimitPolicy`, `GPUBlockingSynchronizationPolicy`, `GeneralCompatDispatchWarningsPolicy`, `HeaderBloatHygienePolicy`, `NativeStoragePreparationSourcePolicy`); all edited TUs strictly `< 7,000` lines.

## 7. All-23 Unsloth Quant Sweep (`R5a–c`, `46/46` Cells) & 10-Stage OpenCode Signoff

- **Remediation (`7c8259130` + `0cde84485`, `0 B` spills `sm_80;86;89;90`, unmodified `.text` budgets):** Fixed P0 `hd_slots3` OOB write-write race in `CUDAGroupedVerifierQSA` and Phase 1c cross-CTA RAW race (`33/33` 10-reset stress PASS), added `FloatMixed` megakernels (`UD-Q8_K_XL` `2×CUDA` **`5.10×` PF `920 → 4,711 t/s`, `M1=144.4`, `MTP=169.8`, `GC=0`**) + 2-CTA/SM `GeneralCompat` (`2.26–2.78×` PF across `IQ1`/`IQ2`/`Q2_K_XL`/`IQ3_XXS`), unlocked **`1×CUDA` `UD-IQ4_XS` (`29.8 GiB`, `2,767/110.0/139.8`)**, and added `Test__CUDAFloatMixedAndCompatReplay` (`4/4` PASS) + `PredictorGlobalBindings` (`14/14` PASS).
- **`1×CUDA 24 GB` (`23/23`):** `11/11` ADMIT (`0/64, rst=T`, `UD-IQ1_S` `1,623/95.9` through `UD-Q3_K_XL` `4,943/158.2` & `UD-IQ4_XS` `2,767/110.0`) + `12` clean PMA VRAM rejects (`UD-IQ4_NL`–`BF16`).
- **`2×CUDA TP=2` (`23/23`):** `22/22` ADMIT (`0/64, rst=T`, `UD-IQ1_S` `2,213/131.8` through `Q8_0` `6,399/194.1` & `UD-Q8_K_XL` `4,711/144.4/169.8`) + `BF16` (`105.1 GiB`) clean PMA reject.
- **10-Stage OpenCode Stress (`64K`, `protocol=PASS`, `task=PASS`, `78/78` webapp checks, `0` errors):** `2×CUDA TP=2` `Q8_0` (`125` reqs / `147` tools / `863s`, KLD PF `1.991e-2` / DC `1.497e-2`); `1×CUDA 24G` `UD-Q3_K_XL` (`134` reqs / `180` tools / `1,457s`, KLD PF `1.444e-2` / DC `9.419e-3`).

```json roofline-scorecard
{
  "model": "Qwen4-35B-A3B",
  "topology": "2xCUDA TP=2 (RTX 3090)",
  "denominator_type": "strict_hardware",
  "punted_blockers": [],
  "quants": [
    {
      "quant": "Q8_0",
      "prefill": {"off": {"measured_tps": 6564.8, "strict_hardware_roof_tps": 6838.0}},
      "decode_m1": {"cold": {"measured_tps": 192.6, "strict_hardware_roof_tps": 213.5}},
      "dynamic_mtp": {
        "prose": {"measured_tps": 264.0, "ref_m1_tps": 192.6, "parity_diffs": 0},
        "code": {"measured_tps": 821.8, "ref_m1_tps": 192.7, "parity_diffs": 0}
      },
      "scaling_64k": {"prefill_retention_pct": 98.8},
      "kld": {"passed": true, "reset_byte_equal": true}
    }
  ],
  "opencode": {"protocol": "PASS", "task": "PASS", "phases_passed": 10, "phases_total": 10}
}
```
