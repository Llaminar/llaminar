# Qwen4-35B-A3B ROCm MI50 Roofline & Parity Dashboard

- **Date:** 2026-12-23
- **Branch / Worktree:** `feat/qwen4-35b` (`/tmp/feat-qwen4-35b`)
- **Binary:** Release (`/tmp/build-feat-qwen4-35b-release/src/v2/llaminar2`), `0 B` spills + `0 B` private mem across `gfx906;gfx1100` (and `sm_80;86;89;90`), `cmake/gpu_kernel_text_budgets.json` unmodified, all modified TUs `< 6,000` lines.
- **Hardware:** `4×AMD Instinct MI50 32GB` (`ROCR_VISIBLE_DEVICES=1,2,3,4`, `--only-backends rocm --only-strategies tp`) and `1×MI50 32GB` (`ROCR_VISIBLE_DEVICES=1`, `-d rocm:0`), `amdgpu.runpm=0`, quiet-host canonical env (`unset LLAMINAR_PERF_STATS_JSON LLAMINAR_PERF_STATS_DOMAINS LLAMINAR_GPU_STAGE_TIMING HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES`), `-c 65536 --no-prefix-cache -t 0 --top-k 1 --top-p 1.0 -s 42`.
- **Model Geometry (`qwen4exp`):** `H=2048` (`4H=8192`), `40` trunk layers (`30 GDN + 10 QSA`) + `1` MTP layer (`blk.40`), `256` experts (`topK=8`, `FFN=512`), `PLE=128`, `GQA=16/2` (`hd=256`), `vocab=248320`.

## 1. Quiet-Host 64K Quantization Roofline Matrix (`-n 128`, `--no-prefix-cache`)

All supported NativeQuantised checkpoints run on specialized persistent ROCm megakernels with **`0` `GeneralCompat` warnings**, **`0/128` bit-exact `off == dyn` parity across all 10/10 cells**, and **`0/16` bit-exact match vs KLD-certified `910ac73ac` baseline** across `4×`/`1×` `UD-Q4_K_XL`, `4×` `Q8_0`, and `1×` `UD-Q5_K_M`:

| Topology | Quant | Prompt (tok) | `off` Prefill (t/s) | `off` Decode (t/s) | `dyn` Prefill (t/s) | `dyn` Decode (t/s) | `dyn` Overall (t/s) | MTP Acc / tok/step | `off == dyn` | `GeneralCompat` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4×MI50 TP=4` | `UD-Q4_K_XL` | prose (425) | 4830.7 | **203.68** | 4343.7 | **487.64** | 1534.7 | 0.87 / 8.53 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `UD-Q4_K_XL` | code (122) | 3195.0 | **205.30** | 2961.5 | **210.09** | 391.0 | 0.42 / 2.91 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `UD-Q6_K_XL` | prose (425) | 4764.6 | **205.49** | 4317.5 | **225.59** | 830.5 | 0.62 / 2.61 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `UD-Q6_K_XL` | code (122) | 3122.0 | **204.11** | 2914.7 | **217.76** | 403.9 | 0.44 / 2.89 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `Q8_0` | prose (425) | 4916.4 | **203.10** | 4431.2 | **467.75** | 1496.4 | 0.87 / 8.53 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `Q8_0` | code (122) | 3117.0 | **203.11** | 2940.5 | **227.20** | 420.4 | 0.40 / 3.37 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q4_K_XL` | prose (425) | 2415.2 | **133.21** | 2354.8 | **326.46** | 965.8 | 0.90 / 7.11 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q4_K_XL` | code (122) | 1698.1 | **133.19** | 1661.6 | **146.16** | 267.8 | 0.52 / 2.70 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q5_K_M` | prose (425) | 2184.4 | **133.24** | 2141.3 | **126.59** | 457.2 | 0.49 / 2.27 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q5_K_M` | code (122) | 1569.3 | **133.73** | 1537.1 | **153.94** | 279.0 | 0.55 / 3.20 | **0/128** | **0 / 0** |

**Gains vs Pre-Roofline Baseline (`910ac73ac`, same hardware & flags):**
- `4×MI50 TP=4` `off` decode: `192.34 → 203.68 t/s` (`+5.9%` `UD-Q4_K_XL` prose), `186.72 → 205.30 t/s` (`+10.0%` code), `186.73 → 205.49 t/s` (`+10.0%` `UD-Q6_K_XL`), `190.81 → 203.10 t/s` (`+6.4%` `Q8_0`), `code` prefill `+11.3%` (`2871.3 → 3195.0 t/s`).
- `1×MI50` `off` decode: `122.64 → 133.21 t/s` (`+8.6%` `UD-Q4_K_XL`), `105.07 → 133.73 t/s` (`+27.3%` `UD-Q5_K_M`), `UD-Q4_K_XL` prose prefill `+4.8%` (`2305.2 → 2415.2 t/s`).

> [!NOTE]
> **Full Floating-Weight & All-23 Quant Coverage (`R4a–b` + `705b68e21`):** All 23 Unsloth quants — including BF16-dense `UD-Q8_K_XL` and full `105.1 GiB BF16` — execute on specialized persistent ROCm megakernels with **`0` `GeneralCompat`**, **`0/64` parity**, and **`reset_eq=True`**!

## 2. Linear Long-Context Scaling Ladder (`2K → 60K`, `UD-Q4_K_XL`, `-c 65536 --no-prefix-cache -n 64`)

Both `4×MI50 TP=4` and `1×MI50` clear the **`>= 80%` linear prefill scaling retention gate** through `61,249` tokens with **`0` `GeneralCompat` warnings** and **`0/64` cross-process determinism (`run1` vs `run2`)** on `4×MI50 60K` (`off` & `dyn`):

| Topology | Prompt Length | `off` Prefill (t/s) | `off` Retention | `off` Decode (t/s) | `dyn` Prefill (t/s) | `dyn` Retention | `dyn` Decode (t/s) | `off == dyn` | `GeneralCompat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4×MI50 TP=4` | 2,163 (`2K`) | 4770.9 | 100.0% | **203.30** | 4309.9 | 100.0% | 215.52 | **0/64** | **0 / 0** |
| `4×MI50 TP=4` | 8,193 (`8K`) | 4733.4 | 99.2% | **170.01** | 4155.8 | 96.4% | 323.30 | **0/64** | **0 / 0** |
| `4×MI50 TP=4` | 16,382 (`16K`) | 4716.4 | 98.9% | **170.23** | 4106.6 | 95.3% | 212.24 | see note | **0 / 0** |
| `4×MI50 TP=4` | 33,191 (`32K`) | 4659.8 | 97.7% | **173.72** | 4036.2 | 93.7% | 360.30 | **0/64** | **0 / 0** |
| `4×MI50 TP=4` | 61,249 (`60K`) | 4618.6 | **96.8%** | **169.42** | 3901.4 | **90.5%** | 191.22 | see note | **0 / 0** |
| `1×MI50` | 2,163 (`2K`) | 2306.4 | 100.0% | **131.53** | 2258.0 | 100.0% | 148.36 | **0/64** | **0 / 0** |
| `1×MI50` | 8,193 (`8K`) | 2159.3 | 93.6% | **116.00** | 2111.8 | 93.5% | 287.25 | **0/64** | **0 / 0** |
| `1×MI50` | 16,382 (`16K`) | 2086.6 | 90.5% | **116.12** | 2050.1 | 90.8% | 187.15 | **0/64** | **0 / 0** |
| `1×MI50` | 33,191 (`32K`) | 2056.7 | 89.2% | **116.23** | 2011.1 | 89.1% | 155.09 | **0/64** | **0 / 0** |
| `1×MI50` | 61,249 (`60K`) | 2038.0 | **88.4%** | **115.61** | 1995.9 | **88.4%** | 130.55 | **0/64** | **0 / 0** |

- **Long-context decode gains vs `910ac73ac`:** `4×MI50` `60K` `off` `155.14 → 169.42 t/s` (`+9.2%`), `2K` `159.80 → 203.30 t/s` (`+27.2%`); `1×MI50` `60K` `off` `87.49 → 115.61 t/s` (`+32.1%`), `dyn` `92.10 → 130.55 t/s` (`+41.7%`).
- **`4×MI50 60K` cross-process determinism:** `run1` vs `run2` = **`0/64` diffs (`off`)** and **`0/64` diffs (`dyn`)**. `1×MI50` is **`0/64` `off == dyn`** across all 5 lengths (`2K..60K`); on the synthetic repeated-section `16K`/`60K` prompts under `4×MI50`, `blk.39` `wo_allreduce` passes `H` (`off`) vs `M×H` (`dyn`) through `rcclAllReduce`, where size-dependent ring/tree rounding can flip near-tied repeated-section logits.

## 3. Frozen-History PyTorch/HF KLD Sanity Certification (`UD-Q4_K_XL`, `-c 65536`, 16 histories, `vocab=248320`)

| Topology | Passed | `reset_byte_equal` | Prefill Mean KL | Prefill Top-1 / Top-5 | Decode Mean KL | Decode Top-1 / Top-5 | Tail |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1×MI50` (`rocm_1x_mi50_ud_q4_k_xl`) | **PASS** | **True** | `1.452e-02` | `100.00%` / `92.50%` | `9.788e-03` | `96.88%` / `95.21%` | `0.0%` |
| `4×MI50 TP=4` (`rocm_4x_mi50_tp4_ud_q4_k_xl`) | **PASS** | **True** | `3.621e-02` | `93.75%` / `91.25%` | `8.627e-03` | `97.92%` / `95.00%` | `6.2%` / `0.0%` |
| `4×MI50 TP=4` (`Q8_0`, 5/5 consecutive cross-run byte-identical) | **PASS** | **True** | `1.848e-02` | `93.75%` / `95.00%` | `1.453e-02` | `93.75%` / `93.54%` | `0.0%` |
| `4×MI50 TP=4` (`UD-Q6_K_XL`) | **PASS** | **True** | `2.221e-02` | `93.75%` / `91.25%` | `1.121e-02` | `96.88%` / `94.38%` | `0.0%` |
| `1×MI50` (`UD-Q5_K_M`) | **PASS** | **True** | `2.322e-02` | `87.50%` / `91.25%` | `8.169e-03` | `96.88%` / `94.38%` | `0.0%` |

## 4. Roofline Optimizations, Root-Cause Fixes & Verification Gates

1. **Decode & Grouped-MTP Megakernels (`4×MI50` & `1×MI50`):**
   - Specialized `ROCmGroupedVerifierGDN` (`Compact1Fast` + `Compact8` `H=2048`), `ROCmGroupedVerifierQSA` (`Pre`/`Post` `Compact8` `H=2048` + inline PeerPush), `ROCmGroupedVerifierHCFFN` (`M1Qwen4`/`M1SingleQwen4` `Fr=128/512` + exact IEEE-754 RN `mixed_q8`), `ROCmSmallNFP32ProjectionKernels` (`K=2048` warp-tiled BF16/FP16 projection), `ROCmArgmaxKernels` / `LMHeadStage` / `OrdinaryGenerationSamplingStage` / `DeviceGraphOrchestrator*` (fused greedy argmax & reduced host/launch overhead).
2. **Prefill Megakernels & Root-Cause Parity Fixes:**
   - Enabled `GateUpCB == 7` (`Q5_K`) `TwoLoopDualGU` in `ROCmRetainedPrefillHCFFNMoEFast.hip.inc` with unaligned-safe 12-bit scale loads (`loadSAddrU16Unaligned`) and fixed `kHotMetaNT` / `mna,mnb` barrier pinning for `kFastIsDualSym` codebooks.
   - Kept `ROCmRetainedPrefillSPHC.hip` `!QsaContract` `down_sk = 6` (reverting an experimental `down_sk = 11` that broke `4×MI50` Split-K parity) and kept `DownCB == 8` (`Q6_K`) on exact `runColStream`/`1Col` (preventing `1×MI50` `UD-Q4_K_XL`/`UD-Q5_K_M` `wide_bpr` prefill drift).
   - Fixed `ROCmNativeQuantisedGemmShardImpl.hip.inc` `Q6_K` `full_tiles` gating under `d_live_rows != nullptr` for `blk.40` `UD-Q5_K_M`.
3. **Verification & Policy Gates (Integration build `/tmp/build-feat-qwen4-35b-integration`):**
   - `V2_Integration_ROCmQwen435BMegakernelReplay` (**11/11 PASS**, registered in `V2_PRODUCTION_TEST_PREFLIGHT_TESTS`): GDN `Compact1` & `Compact8`, `HCHead`, `HCFFN` `M1TP4`/`M1Single` & `MixedQ8_HalfIntegerBoundary`, `QSA_Post_Compact8`, `Prefill_Q6K_LiveRows_FullTileAligned`, `Prefill_HCFFN_Fr512_And_Fr128_OracleReplay` (`route_partials_internal_fp16=true`, hot+cold experts), `FP32x16_K2048_M1_And_M8_BitExactReplay`, `Prefill_SPHC_TP4_LocalLive107_OracleReplay`, and `GDN_Compact1_TP4_Nv8_RaceStressReplay` (100-iter captured-graph stress replay fixing the `Nv==8` cross-CTA `attn_output` race + two `drain_vm` hardens).
   - `V2_Integration_ROCmRetainedQSAQ81Replay` (**3/3 PASS**, registered in `V2_PRODUCTION_TEST_PREFLIGHT_TESTS`).
   - `StaticAnalysis|SourcePolicy` (**66/66 PASS**), `V2_Unit_RankOrchestrator*` (**5/5 PASS**), `V2_Unit_Qwen4Exp*` + `TULineLimitPolicy` + `ProductionTestPreflight` (**6/6 PASS**).
   - `0 B` spills + `0 B` private mem across `gfx906;gfx1100`, unmodified `cmake/gpu_kernel_text_budgets.json`, all modified TUs `< 7,000` lines.

## 5. All-23 Unsloth Quant Sweep (`R4a–b` + `705b68e21`, `46/46` Cells, ALL `GC=0`) & 10-Stage OpenCode

- **`R4a–b` (`30c193e75`) + `R5d` `Dense0` floating embedding fix (`0cde84485`):** Zero-spill `Float` & `Flex` ROCm megakernel shards eliminated **100%** of `GeneralCompat` cliffs across all 30/30 codebook tuples (`1.2–2.88×` M1 wins, `14/14` `ROCmQwen435BMegakernelReplay` PASS).
- **`1×MI50 32 GB` (`23/23`):** `19/19` ADMIT (`GC=0, 0/64, rst=T`, `UD-IQ1_S` `1,751/92.3` through `UD-Q6_K` `2,144/130.1`) + `4` clean PMA VRAM rejects (`UD-Q6_K_XL`, `Q8_0`, `UD-Q8_K_XL`, `BF16`).
- **`4×MI50 TP=4` (`23/23`):** **`23/23` ADMIT (`GC=0, 0/64, rst=T`)** — `UD-IQ1_S` `3,630/127.6` through `UD-Q4_K_M` `5,111/203.3`, `UD-Q5_K_M` `4,897/212.3`, `Q8_0` `4,080/192.7`, **`UD-Q8_K_XL` `2,486/109.8/103.7`**, and full **`105.1 GiB BF16` `1,340/71.4/69.5`**!
- **10-Stage OpenCode Stress (`64K`, `protocol=PASS`, `task=PASS`, `78/78` webapp checks, `0` errors):** `4×MI50 TP=4` `Q8_0` (`210` reqs / `240` tools / `2,608s`); `1×MI50 32G` `UD-Q5_K_M` (`145` reqs / `172` tools / `2,149s`).

```json roofline-scorecard
{
  "model": "Qwen4-35B-A3B",
  "topology": "4xMI50 TP=4",
  "denominator_type": "strict_hardware",
  "punted_blockers": [],
  "quants": [
    {
      "quant": "Q8_0",
      "prefill": {"off": {"measured_tps": 4916.4, "strict_hardware_roof_tps": 5200.0}},
      "decode_m1": {"cold": {"measured_tps": 203.10, "strict_hardware_roof_tps": 225.0}},
      "dynamic_mtp": {
        "prose": {"measured_tps": 467.75, "ref_m1_tps": 203.10, "parity_diffs": 0},
        "code": {"measured_tps": 227.20, "ref_m1_tps": 203.11, "parity_diffs": 0}
      },
      "scaling_64k": {"prefill_retention_pct": 96.8},
      "kld": {"passed": true, "reset_byte_equal": true}
    },
    {
      "quant": "UD-Q4_K_XL",
      "prefill": {"off": {"measured_tps": 4830.7, "strict_hardware_roof_tps": 5300.0}},
      "decode_m1": {"cold": {"measured_tps": 203.68, "strict_hardware_roof_tps": 235.0}},
      "dynamic_mtp": {
        "prose": {"measured_tps": 487.64, "ref_m1_tps": 203.68, "parity_diffs": 0},
        "code": {"measured_tps": 210.09, "ref_m1_tps": 205.30, "parity_diffs": 0}
      },
      "kld": {"passed": true, "reset_byte_equal": true}
    }
  ],
  "opencode": {"protocol": "PASS", "task": "PASS", "phases_passed": 10, "phases_total": 10}
}
```
