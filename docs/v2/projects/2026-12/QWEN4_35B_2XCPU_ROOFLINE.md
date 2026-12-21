# Qwen4-35B-A3B `2×CPU` (`TP=2` NUMA MPI) Empirical Roofline & Tuning Dashboard

- **Date:** 2026-12-21
- **Branch / Worktree:** `feat/qwen4-35b-cpu` (`/tmp/qwen4-cpu`, forked from `372611369` + PR `#121`/`#124` CPU port `89f5d3504`)
- **Hardware:** `2× Intel Xeon Gold 6238R` (Cascade Lake, `28` physical cores/socket, AVX-512 VNNI, DDR4-2933 6-ch/socket, UPI interconnect)
- **Canonical Command:** `unset LLAMINAR_PERF_STATS_JSON LLAMINAR_PERF_STATS_DOMAINS && GOMP_SPINCOUNT=3000000 llaminar2 benchmark -m <gguf> --only-backends cpu --auto-device-counts cpu=2 --only-strategies tp -c 65536 --no-prefix-cache -t 0 --top-k 1 --top-p 1 -s 42 -n 128 --prompt-file <prose|code>` (Release build, `-DLLAMINAR_CPU_ISA=AVX512`, quiet host under `/tmp/with_domain_lock.sh all`).

## 1. Empirical Cascade Lake Silicon Ceilings (Concurrent Dual-Socket)

Measured concurrently across physical cores (`numactl --physcpubind=0-27 --membind=0` || `--physcpubind=28-55 --membind=1`, `page_placement=local`):

| Metric | Node 0 (`0-27`) | Node 1 (`28-55`) | TP-Sync (`2×min`) | Replicated (`min`) |
|---|---:|---:|---:|---:|
| DDR4 Streaming Read BW | `99.22 GB/s` | `101.29 GB/s` | **`198.44 GB/s`** | `99.22 GB/s` |
| AVX-512 VNNI (`vpdpbusd`) | `38.60 Ginst/s` | `38.66 Ginst/s` | **`77.20 Ginst/s` (`4.941 TMAC/s`)** | `38.60 Ginst/s` |

## 2. GGUF-Exact Qwen4-35B-A3B Roofline (`H=2048, 40L, 256×512 top_k=8, R=256, PLE=128`)

Admitted `2×CPU` topology uses `TP=2` dense + `EP=2 Apportioned` routed MoE (`E[max(Binomial(8, 0.5))] = 5.094` active experts/rank). Both roofs are reported honestly:
- **Strict Ideal Floor:** GEMM DRAM/VNNI floor + optimistic `7.1 ms` M1 (`3.5 ms` MPI + `1.6 ms` GDN/QSA + `2.0 ms` OMP) / `260 ms` PF (`140 ms` MPI/EP + `120 ms` GDN/QSA).
- **Measured `EP=2` Topology Roof:** GEMM floor + quiet-host `PerfStats`-measured `10.85 ms` M1 (`6.5 ms` MPI+EP2 overlay + `2.35 ms` GDN/QSA + `2.0 ms` OMP) / `293.5 ms` PF (`155.4 ms` MPI+EP2 + `138.1 ms` GDN/QSA).

| Quant | Active GB/tok/rank (`sharded` + `rep`) | Strict M1 Roof | Measured EP=2 M1 Roof | Strict PF Roof (`M=437`) | Measured EP=2 PF Roof (`M=437`) |
|---|---:|---:|---:|---:|---:|
| `UD-Q4_K_XL` | `1.899 GB` (`1.383 + 0.516`) | `38.12 tok/s` (`26.23 ms`) | **`33.36 tok/s`** (`29.98 ms`) | `485.6 tok/s` | **`468.2 tok/s`** |
| `UD-Q6_K_XL` | `2.060 GB` (`1.544 + 0.516`) | `35.89 tok/s` (`27.86 ms`) | **`31.64 tok/s`** (`31.61 ms`) | `473.2 tok/s` | **`456.6 tok/s`** |
| `Q8_0` | `2.196 GB` (`1.700 + 0.496`) | `34.21 tok/s` (`29.23 ms`) | **`30.32 tok/s`** (`32.98 ms`) | `491.0 tok/s` | **`473.2 tok/s`** |

## 3. Baseline → Tuned Progression (Quiet-Host Release, `0/128` Parity Verified)

| Quant / Case | Baseline PF | Tuned PF (`% Meas. Roof`) | Gain | Baseline DC | Tuned DC (`% Meas. Roof`) | TPOT p50 | Parity (`off` vs `dyn`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UD-Q4_K_XL` `off_prose` | `189.4` | **`373.42`** (`79.8%`) | `1.97×` | `21.14` | **`26.18–27.44`** (`78.5–82.3%`) | `36.38–38.52 ms` | ref |
| `UD-Q4_K_XL` `off_code` | — | **`363.08`** (`77.5%`) | — | — | **`27.10`** (`81.2%`) | `36.70 ms` | ref |
| `UD-Q4_K_XL` `dyn_code` | — | `353.68` | — | — | **`31.54`** (`+16.4%` vs M1, `acc=87.0%`, `d/v=3.27`) | `29.15 ms` | **`0/128`** |
| `UD-Q4_K_XL` `dyn_prose` | — | **`390.63`** (`83.4%`) | `2.06×` | `10.82` | `15.25` (`acc=22.9%`, `d/v=8.95`; `--max-draft 3`: `21.20`) | `51.60 ms` | **`0/128`** |
| `UD-Q6_K_XL` `off_prose` | — | **`366.39`** (`80.2%`) | — | — | **`26.27`** (`83.0%`) | `38.16 ms` | ref |
| `UD-Q6_K_XL` `dyn_code` | — | `356.66` | — | — | **`30.26`** (`+15.2%` vs M1, `acc=88.7%`, `d/v=3.12`) | `30.81 ms` | **`0/128`** |
| `Q8_0` `off_prose` | `158.6` | **`386.04`** (`81.6%`) | `2.43×` | `12.66` | **`26.72`** (**`88.1%`**) | `37.20 ms` | ref |
| `Q8_0` `off_code` | — | `366.78` (`77.5%`) | — | — | **`26.57`** (**`87.6%`**) | `37.39 ms` | ref |
| `Q8_0` `dyn_code` | — | `370.96` | — | — | **`30.24`** (`+13.8%` vs M1, `acc=91.3%`, `d/v=3.03`) | `31.53 ms` | **`0/128`** |
| `Q8_0` `dyn_prose` | — | **`403.08`** (**`85.2%`**) | `2.54×` | — | `12.67` (`acc=17.6%`, `d/v=10.49`) | `70.44 ms` | **`0/128`** |
| `UD-Q8_K_XL` `off_prose` (BF16 dense, 1-iter cold) | — | `134.05` | — | — | `19.23` | `48.80 ms` | — |

## 4. `2K → 64K` Linear Scaling Ladder (`-c 65536 --no-prefix-cache --no-mtp -n 32`, `WARMUP=0 ITER=1`)

| Context | Prompt Tokens | `UD-Q4_K_XL` PF (`tok/s`) | `UD-Q4_K_XL` DC p50 | `Q8_0` PF (`tok/s`) | `Q8_0` DC p50 |
|---|---:|---:|---:|---:|---:|
| `2K` | `2,221` | `343.77` (`6.46 s`) | `38.68 ms` | `333.98` (`6.65 s`) | `40.49 ms` |
| `8K` | `7,976` | `321.51` (`24.81 s`) | `40.59 ms` | `349.40` (`22.83 s`) | `40.67 ms` |
| `16K` | `16,393` | `310.21` (`52.84 s`) | `42.18 ms` | `343.91` (`47.67 s`) | `40.89 ms` |
| `32K` | `32,784` | `321.94` (`101.83 s`) | `39.34 ms` | `337.26` (`97.21 s`) | `41.00 ms` |
| `64K` | `61,175` | **`304.71`** (`200.76 s`, `88.6%` of 2K / `94.8%` of 8K) | `42.27 ms` (`+3.59 ms`) | **`329.22`** (`185.82 s`, `98.6%` of 2K / `94.2%` of 8K) | `41.68 ms` (`+1.19 ms`) |

## 5. Installed CPU Optimizations (Wave 1–5 + PR `#121`/`#124` Port)

1. **BF16/FP16 16×16 L1d-blocked AVX-512 GEMM** ([FloatingPointGemmKernel.h](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/FloatingPointGemmKernel.h)): eliminated `517 ms` scalar BF16 `ple_key`/`ple_value`/`indexer.{q,k}_proj` prefill bottleneck & `2.5 ms/tok` M1 overhead.
2. **4×2 AVX-512/AVX2/Scalar FP32 Router** ([VectorPrimitives.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/primitives/VectorPrimitives.cpp), [CPUMoEKernel.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/moe/CPUMoEKernel.cpp)): L2-blocked 8-expert FP32 router for `seq_len >= 4`.
3. **GDN Prefill Value-Slice L1d Width** ([CPUGatedDeltaNet.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gdn/CPUGatedDeltaNet.cpp)): `cols_per_slice = 32` (`64` L1d-hot slices across 28 cores; `4.05 -> 3.10 ms/L`), keeping single-barrier 8-ZMM `M=1` path (`32.8 us/L`).
4. **Decode-Once L1d Strip Panels for MoE Prefill** ([CPUNativeX86PackedPrefill.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/CPUNativeX86PackedPrefill.cpp), [CPUNativeQuantisedGroupedMoE.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/CPUNativeQuantisedGroupedMoE.cpp)): `projectIndexedStripChunk` (`Q4_K`/`Q5_K`/`IQ4_NL`/`Q5_0`/`IQ3_S`), `runQ6KStripChunkPanelAVX512` (`Q6_K`), and `gemm_6row_unsigned_int8_2z` (`Q8_0`) with `wholeExpertStripRows = 32` cap.
5. **Q8_0 6-Row Direct Prefill & L2-Resident K-Par Order** ([CPUNativeQuantisedGemv.h](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/CPUNativeQuantisedGemv.h), [CPUNativeQuantisedGemmKernel.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.cpp)): `gemm_6row_unsigned_int8_2z_direct`, `(chunk, kt, row_tile)` L2-resident loop order, and partial-N tail skip (`hc_down N=260`).
6. **Coalesced Chunk-Major Static Worksharing & Fused HC Q8 Inject / Shared SwiGLU** ([CPUQ8ResidualCorrection.h](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/CPUQ8ResidualCorrection.h), [RetainedCPUMegakernelStages.cpp](file:///tmp/qwen4-cpu/src/v2/execution/compute_stages/stages/qwen4exp/RetainedCPUMegakernelStages.cpp)): `4`-ZMM full chunk -> `2`-ZMM halfchunk -> `1`-ZMM edge subchunk; enabled `fused_middle_done` for Q8_0 `hc_inject` on all 80 HC blocks/tok (`-160` barriers/tok); fused `router_q8` + `shared_in_q8` into `PostReadQuant`; eliminated 40 `ffn_4_shared_sep` SwiGLU barriers/tok.
7. **Single-Barrier Split-K + Coalesced Subchunk Down for `M=1` EP=2 MoE** ([CPUNativeQuantisedStandaloneMoE.cpp](file:///tmp/qwen4-cpu/src/v2/kernels/cpu/gemm/CPUNativeQuantisedStandaloneMoE.cpp)): ported `fuse_fold_swiglu_in_down` + `fuse_local_swiglu_in_down` into `executePreparedStandaloneMoEOneRowInTeam` (`-40` barriers/tok) + coalesced chunk-major `Down` subchunking across `Q8_0`/`Q6_K`/`Q4_K`/`IQ4_XS`/`Q5_0` (`compute_submission`: `188.5 -> 163.5 us/L`, `-1.0 ms/tok`).

## 6. Verification & Honest Remaining Follow-Ups (Outside Exclusive CPU Lane)

- **Unit & Replay Parity (`78/78` PASS):** `v2_test_retained_cpu_megakernel_replay` (`22/22`) and `v2_integration_cpu_floating_skinny` (`4/4`) pass identically across `AVX512`, `AVX2`, and `Scalar` (including 3 new Qwen4 Wave 1–5 replay tests at `0-ULP`).
- **TU Line Hygiene:** Max modified TU is `5,136` lines (`< 7,000` ceiling); `check_tu_line_limit_policy.py` passes.
- **Cross-Lane Follow-Ups (not edited due to lane ownership boundaries):**
  1. `EP=2` overlay non-compute (`gn_sparse_dispatch` + `gn_return_reduce` + `canonical_publication` + `ALLREDUCE` ≈ `6.5 ms/tok` M1, `155 ms` PF) and `--moe-routed-expert-compute tensor-sharded` admission (`MoEOverlayLocalCapacityPlanner.cpp:432`) are owned by `@qwen4-overlay`.
  2. `dyn_prose` slowdown (`15.25 tok/s`, `d/v = 8.95`) stems from stale CPU `case 8/9` constants in shared `src/v2/execution/mtp/MTPDynamicPolicy2Generated.inc` (`draft_hop_us = 49,500 us`, `verifier_m1 = 96,700 us`) and missing `lambda >= 1 / verifier_m1` floor (`Test__MTPDynamicPolicy2.cpp` asserts host/device bit-exact parity); `dyn_code` delivers `+13.8%` to `+16.4%` net speedup with `0/128` parity across all 3 quants.
