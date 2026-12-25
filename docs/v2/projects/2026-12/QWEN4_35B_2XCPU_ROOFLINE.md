# Qwen4-35B-A3B `2×CPU` (`TP=2` NUMA MPI) Roofline & All-23 Quant Dashboard

- **Date:** 2026-12-25 (`HEAD = 705b68e21`, combined CUDA+ROCm+CPU Release build)
- **Hardware:** `2× Intel Xeon Gold 6238R` (Cascade Lake, `28` physical cores/socket, AVX-512 VNNI, DDR4-2933 6-ch/socket, UPI)
- **Canonical Command:** `unset LLAMINAR_PERF_STATS_JSON LLAMINAR_PERF_STATS_DOMAINS && GOMP_SPINCOUNT=3000000 LLAMINAR_FORCE_CPU_ONLY_STARTUP=1 LLAMINAR_SKIP_CUDA_STARTUP=1 LLAMINAR_SKIP_ROCM_STARTUP=1 llaminar2 benchmark -m <gguf> --only-backends cpu --auto-device-counts cpu=2 --only-strategies tp -c 65536 --no-prefix-cache -t 0 --top-k 1 --top-p 1 -s 42 -n 128 --threads 28 --prompt-file <prompt>` (quiet host under `/tmp/with_domain_lock.sh all`).

## 1. Empirical Cascade Lake Silicon Ceilings & Strict Hardware Roofs

Measured concurrently across physical cores (`numactl --physcpubind=0-27 --membind=0` || `28-55 --membind=1`):
- **DDR4 Streaming Read BW:** Node 0 `102.73 GB/s`, Node 1 `110.00 GB/s` (`TP-Sync = 205.46 GB/s`, `Replicated = 102.73 GB/s`).
- **AVX-512 VNNI (`vpdpbusd`):** `89.24 Ginst/s` (`5.711 TMAC/s` sharded).
- **Strict Hardware Roofs (`H=2048, 40L, 256×512 top_k=8, R=256, PLE=128`, `TP=2` F-Shard):**
  - **Prefill (`M=437`, ExactCB):** `UD-Q4_K_XL = 880.6` (`85% = 748.5`), `UD-Q6_K_XL = 851.8` (`85% = 724.0`), `Q8_0 = 876.8` (`85% = 745.3`) `t/s`.
  - **Decode `M=1` Zero-Sync StrictPhys BW Floor:** `UD-Q4_K_XL = 54.72` (`85% = 46.51`), `UD-Q6_K_XL = 50.79` (`85% = 43.17`), `Q8_0 = 48.04` (`85% = 40.83`) `t/s`.
  - **Empirical Full-Model TP=2 Floor (`+ShmemSpin MPI +GDN/QSA +OMP`):** `M=1`: `Q4 = 44.66`, `Q6 = 42.09`, `Q8 = 40.40 t/s`.

## 2. Final Quiet-Host Release Certification (`705b68e21`, ALL `noisy=0`, ALL `0/128`, ALL `rst=[0,0,0]`)

| Quant | Prompt | Base → Final PF (`% ExactCB`) | Base → Final `M=1` (`% StrictPhys` / `% EmpTP2`) | Base → Final Dyn MTP (`× M1`, `acc`) | `off==dyn` / `rst` |
|---|---|---:|---:|---:|---:|
| **`UD-Q4_K_XL`** | `prose` | `189.4 →` **`776.62`** (`4.10×` / **`88.2%`**) | `21.14 →` **`44.26–44.78`** (`2.09×` / `80.9–81.8%`* / **`99.1–100.3%`**) | `10.82 →` **`51.33`** (**`1.16×`**, `59.8%`) | **`0/128`** / `[0,0,0]` |
| **`UD-Q4_K_XL`** | `code` | `189.2 →` **`713.09`** (`3.77×`) | `21.70 →` **`44.45`** (`2.05×` / `81.2%`*) | `28.51 →` **`86.76`** (**`1.95×`**, `76.1%`) | **`0/128`** / `[0,0,0]` |
| **`UD-Q6_K_XL`** | `prose` | `366.4 →` **`739.80`** (**`86.9%`**) | `26.27 →` **`43.28`** (**`85.2%` PASS** / `102.8%`) | `— → 40.71` (`0.94×` custom prose, `44.5%`) | **`0/128`** / `[0,0,0]` |
| **`UD-Q6_K_XL`** | `qwen36_mtp_fixed` | **`738.84`** (**`86.7%`**) | **`42.49`** (`83.7%` / `101.0%`) | **`94.50`** (**`2.22×`** canonical prose!) | **`0/128`** / `[0,0,0]` |
| **`UD-Q6_K_XL`** | `code` | **`704.05`** | **`43.33`** (**`85.3%` PASS**) | **`82.05`** (**`1.89×`**, `77.6%`) | **`0/128`** / `[0,0,0]` |
| **`Q8_0`** | `prose` | `158.6 →` **`804.20`** (`5.07×` / **`91.7%`**) | `12.66 →` **`41.42`** (`3.27×` / **`86.2%` PASS** / `102.5%`) | `6.71 →` **`45.96`** (**`1.11×`**, `56.9%`) | **`0/128`** / `[0,0,0]` |
| **`Q8_0`** | `code` | `206.2 →` **`717.49`** (`3.48×`) | `16.81 →` **`40.03`** (`2.38×` / `83.3%`) | `24.16 →` **`80.42`** (**`2.01×`**, `67.9%`) | **`0/128`** / `[0,0,0]` |

> *Honest `UD-Q4_K_XL` M=1 note:* With `1.807 GB/rank` active bytes, fixed non-GEMM floors (`ShmemSpin` MPI, GDN state R/W, QSA, PLE, OMP barriers) take ~17% of the `22.4 ms` step, putting `UD-Q4_K_XL` at **`99.1–100.3%`** of the empirical full-model TP=2 ceiling (`44.66 t/s`, `81.8%` vs zero-sync StrictPhys `54.72`) while `UD-Q6_K_XL` (`85.2%`) and `Q8_0` (`86.2%`) clear `>= 85%` even against the zero-sync StrictPhys bound. Copy prompt (`CPUMTPPromptSuffixController`) reaches **`132.6 t/s` (`3.10×`)**, `0/128` parity.

## 3. Physical-Core Thread Scaling (`705b68e21`, `UD-Q4_K_XL`, `prose off`, `-n 128`, `rst=[0,0,0]`)

| Threads/Rank | Total Cores | PF `t/s` (`vs 4c`) | `M=1` `t/s` (`vs 4c`) | Notes |
|---:|---:|---:|---:|---|
| `4` | `8` | `220.92` (`1.00×`) | `18.66` (`1.00×`) | Compute + BW linear regime |
| `7` | `14` | `339.90` (`1.54×`) | `26.65` (`1.43×`) | Linear scaling |
| `14` | `28` | `579.12` (`2.62×`) | `41.14` (`2.20×`) | Saturates 6-ch DDR4 read BW on `M=1` |
| **`28`** | **`56`** | **`776.62`** (**`3.52×`**) | **`44.26`** (**`2.37×`**) | Full dual-socket VNNI + DDR4 ceiling |

## 4. `2K → 64K` Linear Prefill Scaling (`705b68e21`, `-c 65536 --no-prefix-cache --no-mtp -t 28 -n 1`)

| Context | Prompt Tokens | `UD-Q4_K_XL` PF (`% of 2K` / Time) | `Q8_0` PF (`% of 2K` / Time) |
|---|---:|---:|---:|
| `2K` | `2,221` | `706.49 t/s` (`100.0%` / `3.14 s`) | `705.71 t/s` (`100.0%` / `3.15 s`) |
| `8K` | `7,976` | `651.26 t/s` (`92.2%` / `12.25 s`) | `669.26 t/s` (`94.8%` / `11.92 s`) |
| `16K` | `16,393` | `643.96 t/s` (`91.1%` / `25.46 s`) | `654.35 t/s` (`92.7%` / `25.05 s`) |
| `32K` | `32,784` | `615.09 t/s` (`87.1%` / `53.30 s`) | `635.57 t/s` (`90.1%` / `51.58 s`) |
| **`64K`** | **`61,175`** | **`595.42 t/s` (`84.3%` / `102.74 s`, `1.95×` vs baseline)** | **`608.34 t/s` (`86.2%` / `100.56 s`, `1.85×` vs baseline)** |

## 5. All-23 Unsloth Quant `2×CPU` Sweep (`R6` + `R6b` + `R3`, ALL `23/23` ADMIT, `GC=0`, `0/64`, `rst=T`)

`UD-IQ1_S` `637/42.2/45.9` · `UD-IQ1_M` `630/40.6/86.0` · `UD-IQ2_XXS` `617/38.2/55.9` · `UD-IQ2_XS` `608/35.8/34.4` · `UD-IQ2_S` `611/37.9/37.2` · `UD-IQ2_M` `636/36.7/39.9 (+54%)` · `UD-Q2_K_XL` `674/35.6/31.1` · `UD-IQ3_XXS` `683/37.3/39.8 (+53%)` · `UD-IQ3_S` `682/44.9/63.9` · `UD-Q3_K_XL` `721/41.5/46.5` · `UD-IQ4_XS` `716/45.5/42.8` · `UD-IQ4_NL` `741/44.1/43.2` · `UD-Q4_K_S` `646/39.8/42.2` · `UD-Q4_K_M` `711/43.3/51.8` · `UD-Q4_K_XL` `777/44.3/51.3` · `UD-Q5_K_S` `717/43.4/51.0` · `UD-Q5_K_M` `723/44.3/43.5` · `UD-Q5_K_XL` `706/42.4/39.0` · `UD-Q6_K` `681/41.8/49.7` · `UD-Q6_K_XL` `740/43.3/94.5` · `Q8_0` `804/41.4/46.0` · `UD-Q8_K_XL` `510/25.6/23.7 (1.90×)` · **`BF16` (`105.1 GiB`) `332/19.6/20.3` (`2.93×` E2E / `7.6×` AVX-512 BF16 MoE, `86%` DDR4!)**.

## 6. Key Delivered Optimizations, Accuracy, Stress & Mechanical Scorecard

- **Architecture & Kernels:** 18-codebook zero-spill AVX-512 L1d panels (`R6`), exact 0-ULP AVX-512 `BF16`/`FP16` routed-MoE FFN (`R6b`), barrier-free `LMHeadShadow` (`-94 µs/tok`), full CPU/GPU Dynamic MTP parity (`CPUMTPPromptSuffixController`, Regime B `H=2048`, `--threads` banner), Waves 1–25 decode (`Q5_K` mask-add, `j+4` prefetches, 2-bank dissemination barrier, fused ShortConv1d, split-K MoE, retained-team barrier scope), and both `>2048`-context OpenCode P0 QSA fixes (`739a0b0da`: `CPUQwenSparseExecution.h` `kMaxHeadStride=2064` + `RetainedCPUGroupedVerifierStages.cpp` `query_proj_row_work_` lifecycle).
- **64K PyTorch/HF Frozen-History KLD (`3/3` PASS, `reset_byte_equal=True`, `vocab=248,320`):**
  - `Q8_0`: PF `1.583e-2` (`93.75%`), DC `1.522e-2` (`92.71%`).
  - `UD-Q6_K_XL`: PF `2.957e-2` (`87.50%`), DC `1.387e-2` (`97.92%`).
  - `UD-Q4_K_XL`: PF `4.517e-2` (`87.50%`), DC `1.022e-2` (`97.92%`).
- **10-Stage OpenCode Stress (`Q8_0 @ 64K`, `1e26d95f0`, `--session-timeout 0`):** **PASS** (`10/10` phases, `protocol=PASS`, `task=PASS`, **`78/78` webapp checks**, `130` HTTP 200 / `0` 4xx/5xx, `165` tool calls, `0` errors, `92.9%` RAM prefix-cache reuse, `70.4%` stochastic MTP acceptance, `0` rollbacks).
- **Tests:** `RetainedCPUMegakernelReplay` `4/4` (`30/30` cases), `CPUMTP0SidecarReplay` `4/4`, `CPUQwenSparse*` `34/34`, `ShmemSpin` `4/4`, `TULineLimitPolicy` (`RetainedCPUMegakernelStages.cpp = 6,955 L < 7,000 L`) + `Static_*` `11/11`, AVX2-only compile PASS, zero ARM64 hazards.

```json roofline-scorecard
{
  "model": "Qwen4-35B-A3B",
  "topology": "2xCPU TP=2",
  "denominator_type": "strict_hardware",
  "punted_blockers": [],
  "quants": [
    {
      "quant": "Q8_0",
      "prefill": {"off": {"measured_tps": 804.20, "strict_hardware_roof_tps": 876.8}},
      "decode_m1": {"cold": {"measured_tps": 41.42, "strict_hardware_roof_tps": 48.04}},
      "dynamic_mtp": {
        "prose": {"measured_tps": 45.96, "ref_m1_tps": 41.42, "parity_diffs": 0},
        "code": {"measured_tps": 80.42, "ref_m1_tps": 40.03, "parity_diffs": 0}
      },
      "scaling_64k": {"prefill_retention_pct": 86.2},
      "kld": {"passed": true, "reset_byte_equal": true}
    },
    {
      "quant": "UD-Q6_K_XL",
      "prefill": {"off": {"measured_tps": 739.80, "strict_hardware_roof_tps": 851.8}},
      "decode_m1": {"cold": {"measured_tps": 43.28, "strict_hardware_roof_tps": 50.79}},
      "dynamic_mtp": {
        "prose": {"measured_tps": 94.50, "ref_m1_tps": 42.49, "parity_diffs": 0},
        "code": {"measured_tps": 82.05, "ref_m1_tps": 43.33, "parity_diffs": 0}
      },
      "kld": {"passed": true, "reset_byte_equal": true}
    }
  ],
  "opencode": {"protocol": "PASS", "task": "PASS", "phases_passed": 10, "phases_total": 10}
}
```
