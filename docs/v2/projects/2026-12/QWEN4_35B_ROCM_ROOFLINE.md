# Qwen4-35B-A3B ROCm MI50 Roofline & Parity Dashboard

- **Date:** 2026-12-22
- **Branch / Worktree:** `feat/qwen4-35b` (`/tmp/feat-qwen4-35b`)
- **Binary:** Release (`/tmp/build-feat-qwen4-35b-release/src/v2/llaminar2`), `0 B` spills + `0 B` private mem across `gfx906;gfx1100` (and `sm_80;86;89;90`), `cmake/gpu_kernel_text_budgets.json` unmodified.
- **Hardware:** `4×AMD Instinct MI50 32GB` (`ROCR_VISIBLE_DEVICES=1,2,3,4`, `--only-backends rocm --only-strategies tp`) and `1×MI50 32GB` (`ROCR_VISIBLE_DEVICES=1`, `--only-backends rocm`), `amdgpu.runpm=0`, quiet-host canonical env (`unset LLAMINAR_PERF_STATS_JSON LLAMINAR_PERF_STATS_DOMAINS HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES`), `--context-length 65536 --no-prefix-cache -t 0 --top-k 1 --top-p 1 -s 42`.
- **Model Geometry (`qwen4exp`):** `H=2048` (`4H=8192`), `40` trunk layers (`30 GDN + 10 QSA`) + `1` MTP layer (`blk.40`), `256` experts (`topK=8`, `FFN=512`), `PLE=128`, `GQA=16/2` (`hd=256`), `vocab=248320`.

## 1. 64K Quantization Roofline Matrix (`-n 128`, `--no-prefix-cache`)

All supported NativeQuantised checkpoints execute on specialized persistent ROCm megakernels with **`0` `GeneralCompat` warnings** and **`0/128` bit-exact `off == dyn` (and `off == fix1 == dyn` on `1×MI50` code) parity**:

| Topology | Quant | Prompt (tok) | `off` Prefill (t/s) | `off` Decode (t/s) | `dyn` Prefill (t/s) | `dyn` Decode (t/s) | `dyn` Overall (t/s) | MTP Acc / tok/step | `off == dyn` | `GeneralCompat` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4×MI50 TP=4` | `UD-Q4_K_XL` | prose (425) | 4876.4 | **192.34** | 4505.8 | **555.64** | 1703.2 | 0.91 / 10.67 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `UD-Q4_K_XL` | code (122) | 2871.3 | **186.72** | 2668.3 | **332.13** | 579.9 | 0.65 / 5.57 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `UD-Q6_K_XL` | prose (425) | 4725.0 | **186.73** | 4380.0 | **219.18** | 812.0 | 0.55 / 2.84 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `UD-Q6_K_XL` | code (122) | 2798.4 | **188.09** | 2645.3 | **217.77** | 394.4 | 0.38 / 3.28 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `Q8_0` | prose (425) | 4936.8 | **190.81** | 4274.2 | **516.56** | 1592.6 | 0.91 / 10.67 | **0/128** | **0 / 0** |
| `4×MI50 TP=4` | `Q8_0` | code (122) | 2912.0 | **189.20** | 2742.1 | **179.92** | 330.7 | 0.33 / 2.72 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q4_K_XL` | prose (425) | 2305.2 | **122.64** | 2244.7 | **363.76** | 1021.8 | 0.91 / 10.67 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q4_K_XL` | code (122) | 1616.2 | **122.05** | 1580.7 | **207.83** | 360.7 | 0.65 / 5.57 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q5_K_M` | prose (425) | 2154.7 | **104.96** | 2110.2 | **106.85** | 395.2 | 0.35 / 2.54 | **0/128** | **0 / 0** |
| `1×MI50` | `UD-Q5_K_M` | code (122) | 1535.7 | **105.07** | 1502.3 | **86.81** | 160.7 | 0.24 / 2.29 | **0/128** | **0 / 0** |

> [!NOTE]
> **`UD-Q8_K_XL` (BF16-dense + Q8_0-MoE) Scope Boundary:** Unsloth's `UD-Q8_K_XL` leaves all dense trunk projections (`attn_q/k/v/o`, `attn_qkv_gate`, `ssm_out`, `hc_*_up`, `ffn_*_shexp`) in `BF16` rather than `NativeQuantised`. Existing `qwen4exp` prefill/decode megakernels on both ROCm and CUDA require `NativeQuantised` dense weights (`allow_float = false`), so `UD-Q8_K_XL` fails the hard 1,024-compute-node megakernel gate during `prefill_bucket_512` (`1859 > 1024`, vs `278` for `Q8_0`). `Q8_0` and `UD-Q6_K_XL` provide full 8-bit / 6.5-bit precision on the real persistent megakernel path.

## 2. Linear Long-Context Scaling Ladder (`2K → 60K`, `UD-Q4_K_XL`, `-c 65536 --no-prefix-cache -n 64`)

Both `4×MI50 TP=4` and `1×MI50` exceed the **`>= 80%` linear prefill scaling retention target** all the way to `61,249` tokens with **`0` `GeneralCompat` warnings**:

| Topology | Prompt Length | `off` Prefill (t/s) | `off` Retention | `off` Decode (t/s) | `dyn` Prefill (t/s) | `dyn` Retention | `dyn` Decode (t/s) | `off == dyn` | `GeneralCompat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4×MI50 TP=4` | 2,163 (`2K`) | 4763.5 | 100.0% | 159.80 | 4405.8 | 100.0% | 154.47 | **0/64** | **0 / 0** |
| `4×MI50 TP=4` | 8,193 (`8K`) | 4566.6 | 95.9% | 157.31 | 4157.8 | 94.4% | 146.58 | **0/64** | **0 / 0** |
| `4×MI50 TP=4` | 16,382 (`16K`) | 4709.3 | 98.9% | 157.49 | 4111.2 | 93.3% | 257.51 | see note | **0 / 0** |
| `4×MI50 TP=4` | 33,191 (`32K`) | 4651.8 | 97.7% | 153.81 | 3967.1 | 90.0% | 172.44 | see note | **0 / 0** |
| `4×MI50 TP=4` | 61,249 (`60K`) | 4578.0 | **96.1%** | 155.14 | 3869.1 | **87.8%** | 189.66 | see note | **0 / 0** |
| `1×MI50` | 2,163 (`2K`) | 2169.1 | 100.0% | 109.41 | 2117.5 | 100.0% | 102.37 | **0/64** | **0 / 0** |
| `1×MI50` | 8,193 (`8K`) | 2078.9 | 95.8% | 107.64 | 2035.3 | 96.1% | 81.12 | **0/64** | **0 / 0** |
| `1×MI50` | 16,382 (`16K`) | 2027.6 | 93.5% | 107.32 | 1990.2 | 94.0% | 101.22 | **0/64** | **0 / 0** |
| `1×MI50` | 33,191 (`32K`) | 1979.5 | 91.3% | 102.42 | 1941.3 | 91.7% | 100.81 | **0/64** | **0 / 0** |
| `1×MI50` | 61,249 (`60K`) | 1957.9 | **90.3%** | 87.49 | 1917.8 | **90.6%** | 92.10 | **0/64** | **0 / 0** |

> [!NOTE]
> **`1×MI50` vs `4×MI50` Repeated-Section Long-Context Note:** `1×MI50` (zero RCCL) is **`0/64` bit-exact `off == dyn` across all 5 lengths (`2K`, `8K`, `16K`, `32K`, `60K`)**, proving all ROCm prefill/decode megakernels and QSA screening/sparse-attention paths are 0-ULP bit-exact through 61K tokens. On `4×MI50 TP=4`, every run is `0/64` self-deterministic across all 3 iterations; on the synthetic 38×–142× repeated-section prompt at `16K+`, `blk.39` `wo_allreduce` submits `H=2048` elements (`terminal_row_only=true` under `off`) vs `M×H` elements (`dyn`) through `rcclAllReduce`, where RCCL's size-dependent reduction tree/ring selection introduces a 1-ULP rank-sum difference that flips near-tied logits on repeated sections (confirmed by switching `LLAMINAR_ALLREDUCE_PRECISION=fp32` shifting divergence to token 0 on `16K`).

## 3. Root-Cause Fixes Landed & Verification Gates

1. **`ROCmGroupedVerifierHCFFNM1Qwen4Common.hip.inc` (`1×MI50` Token-20 Parity Fix):**
   - Replaced approximate `1.0f / scale` (`v_rcp_f32`) + `quantizeQ8` in Phase 4a `mixed_q8` quantization with exact IEEE-754 RN `device_fp32_contract::reciprocalPositive(scale)` + `device_q8_activation_contract::quantizePreparedInverse` matching `HCFFN1024` (`quantizeBlock32MoE1024`), closing the 1-ULP half-integer `rintf` rounding drift on `M1SingleQwen4` (`Fr=512`) and `M1Qwen4` (`Fr=128`).
   - Passed `init_acc` directly into `q4m1Dot4BlocksPerBlockCold` so non-superblock `Q4_1`/`Q5_1` retains exact 0-ULP sequential block accumulation at `Fr=512`.
2. **`ROCmNativeQuantisedGemmShardImpl.hip.inc` (`UD-Q5_K_M` `blk.40` `Q6_K` Prefill Capture Fix):**
   - Gated Q6_K `full_tiles` on `d_live_rows == nullptr` and guarded `launch_config` under `d_live_rows != nullptr` so full-tile-aligned `Q6_K` projections (`M=512, N=256, K=8192` on `MTP0_hc_attn_read_down`) never route into the rejected `Q6_CHECKED_SPILLS` (`128×32 MB=2 checked`) slot during live-row prefill capture.
3. **Captured HIP-Graph Replay & Policy Gates (`tests/v2/integration/kernels/rocm/Test__ROCmQwen435BMegakernelReplay.cpp`):**
   - `V2_Integration_ROCmQwen435BMegakernelReplay` (5/5 tests, registered in `V2_PRODUCTION_TEST_PREFLIGHT_TESTS`): GDN `Compact1` (`TP=4` & `1×`), `HCHead` (`Q8_0`/`Q5_K`), `HCFFN` (`M1TP4` & `M1Single`), `HCFFN_MixedQ8_HalfIntegerBoundary` (`Q4_K/Q5_K`, `Q5_K/Q6_K`, `Q4_1/Q5_1`), and `Prefill_Q6K_LiveRows_FullTileAligned` (`M=512, N=256, K=8192`, `live=512` & `live=17`).
   - `V2_Integration_ROCmRetainedQSAQ81Replay` (3/3 tests, registered in `V2_PRODUCTION_TEST_PREFLIGHT_TESTS`).
   - `0 B` spills + `0 B` private mem across `gfx906;gfx1100`, unmodified `cmake/gpu_kernel_text_budgets.json`, all modified TUs `< 7,000` lines, and all CTest static/policy/TU/preflight + unit suites green.
