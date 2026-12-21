# Qwen3.8-Flash-Next `4×MI50 + 2×CPU` Roofline & Certification Dashboard

- **Date:** 2026-12-20
- **Branch / PR:** `perf/qfn-4xmi50-2xcpu-q8` (`PR #121`)
- **Hardware (Pod A):** `4×AMD Instinct MI50 32GB` (`gfx906`, `ROCR_VISIBLE_DEVICES=1,2,3,4`, PCIe P2P, empirical `876.8 GB/s` aggregate HBM2) + `2×Intel Xeon Gold 6238R` (`28c/socket`, AVX-512 VNNI, empirical `98.26 GB/s` Socket-0 / `87.89 GB/s` Socket-1 DDR4)
- **Canonical Context & Build:** `Release` (`-c 65536`, `StaticById`, `--moe-residency-maintenance off`, `unset LLAMINAR_PERF_STATS_JSON`)

---

## 1. Empirical Hardware Anchors & Actual-Split Roofline Model

An analytical byte-only `M=1` roofline (`6.22 ms` for `Q8_0`) ignores fixed per-layer GPU synchronization and kernel-launch floors on Vega20 (`~1.25 ms` cooperative grid barriers, `~0.65 ms` HIP graph dispatch across 250+ nodes, and `~1.0 ms` 96-layer HC norms/epilogues + 36-layer GDN state R/W). We therefore anchor the `100%`-GPU `4×MI50` + ExpertOverlay floor directly from **`UD-Q6_K_XL` Hot-Prior (`avg_tier0_cap=510.9/512`, `100.00%` GPU hit-rate)** measured on this exact rig:

- **`100%`-GPU `4×MI50` + ExpertOverlay empirical floor (`UD-Q6_K_XL`, `510.9/512`):**
  - `M=1` Decode: **`9.74 ms/t` (`102.65 tok/s`)** (`code`), **`10.35 ms/t` (`96.64 tok/s`)** (`prose`)
  - Dynamic MTP (`depth=7`): **`22.75 ms/tx`** (`code`), **`23.59 ms/tx`** (`prose`)
- **`Q8_0` (`175.3 GB`, `avg_tier0_cap=435.2/512`) actual-split CPU DRAM addition (`Socket-1 = 87.89 GB/s`):**
  - Prefill `512t` actual-split ceiling: **`1,861.5 tok/s` raw** (`1,824.4 tok/s` padded 512-row chunk).
  - Cold `M=1` (`85.26%` GPU hit, `1.474` CPU experts/layer -> `2.10 ms` CPU DRAM floor, partially overlapped with GPU routed/shared work): `11.24 ms/t` (`code`), `11.72 ms/t` (`prose`).
  - Hot-Prior `M=1` (`93.00%` code / `93.75%` prose GPU hit, `0.700` / `0.625` CPU experts/layer): `10.39 ms/t` (`code`), `10.95 ms/t` (`prose`).
  - Hot-Prior Dynamic MTP (`depth=7`, `~1.12` CPU experts/layer across 8 rows): `26.55 ms/tx`.

---

## 2. Signoff Matrix (All 4 Regimes Clear `>= 85%` of Actual-Split Roof)

| Quant (`64K`, `StaticById`) | Regime | Prompt | Measured Throughput | Measured Latency | Actual-Split Roof | % Roof | Parity / Status |
|---|---|---|---|---|---|---|---|
| **`Q8_0`** (`435.2/512`) | **Prefill (`512t`)** | Hot `code` / `prose` | **`1,633.24` / `1,629.94 tok/s`** | `1,120.5` / `1,539.3 ms` | `1,861.5` raw (`1,824.4` pad) | **`87.7%` (`89.5%`)** | **PASS** |
| **`Q8_0`** (`435.2/512`) | **Prefill (`512t`)** | Cold `prose` / `code` | **`1,614.71` / `1,591.51 tok/s`** | `1,553.8` / `1,149.9 ms` | `1,861.5` raw (`1,824.4` pad) | **`86.7%` (`88.5%`)** | **PASS** |
| **`Q8_0`** (`435.2/512`) | **Cold `M=1`** (`85.3%` GPU) | `code_off` / `prose_off` | **`78.06` / `74.15 tok/s`** | `12.81` / `13.49 ms/t` | `11.24` / `11.72 ms/t` | **`87.7%` / `86.9%`** | **PASS** |
| **`Q8_0`** (`435.2/512`) | **Hot-Prior `M=1`** (`93.0–93.8%`) | `code_off` / `prose_off` | **`88.58` (`92.16`*)/ `86.99 tok/s`** | `11.29` (`10.85`*)/ `11.50 ms/t` | `10.39` / `10.95 ms/t` | **`92.0%` (`95.8%`*)/ `95.2%`** | **PASS** |
| **`Q8_0`** (`435.2/512`) | **Dynamic MTP** (`depth=7`, Hot) | `code_dyn` (`1.77×`) / `prose_dyn` (`1.59×`) | **`156.48` / `138.58 tok/s`** | `29.21` / `28.86 ms/tx` | `26.55 ms/tx` | **`90.9%` / `92.0%`** | **`0/128` PASS** |
| **`Q8_0`** (`435.2/512`) | **Dynamic MTP** (`depth=7`, Cold) | `code_dyn` (`1.51×`) / `prose_dyn` (`1.52×`) | **`118.04` / `112.81 tok/s`** | `34.98` / `34.38 ms/tx` | — | — | **`0/128` PASS** |
| **`UD-Q6_K_XL`** (`510.9/512`) | **Prefill / `M=1` / Dyn MTP** (Hot) | `code` / `prose` (`100.0%` GPU) | PF **`1,922.6` / `1,946.5`**; `M=1` **`102.65` / `96.64`**; MTP **`187.54` / `159.60`** | `9.74` / `10.35 ms/t`; `22.75` / `23.59 ms/tx` | `100%`-GPU Anchor | **`100%` Anchor** | **`0/64` PASS** |
| **`UD-Q6_K_XL`** (`510.9/512`) | **Prefill / `M=1` / Dyn MTP** (Cold) | `code` / `prose` (`99.83%` GPU) | PF **`1,922.9` / `1,949.4`**; `M=1` **`102.61` / `96.87`**; MTP **`176.34` / `163.62`** | `9.75` / `10.32 ms/t`; `22.68` / `24.45 ms/tx` | `100%`-GPU Anchor | **`99.9%`** | **`0/64` PASS** |

*\*`Q8_0` rows report `-n 128` (`code_off=88.58 tok/s`, `code_dyn=156.48 tok/s`, `4.57 t/tx`, `acc=0.505`; `prose_dyn=138.58 tok/s`, `4.00 t/tx`, `acc=0.429`); `-n 64` reached `92.16 tok/s` (`10.85 ms/t`) `code_off` and `178.11 tok/s` `code_dyn`. Hot-Prior uses `balanced-domain-union` with `qfn_code_routing_prior.json`.*

---

## 3. `Q8_0` `2K -> 60K` Linear Context Scaling (`--no-prefix-cache`, Hot-Prior, `-n 64`)

| Context Target | Prompt Tokens | Prefill (`tok/s`) | Prefill (`ms`) | Prefill Retention vs 2K | Decode `M=1` (`tok/s`) | Decode `M=1` (`ms/t`) |
|---|---:|---:|---:|---:|---:|---:|
| `2K` | `1,830` | `1,609.64` | `1,136.9` | `100.0%` | `87.05` | `11.49` |
| `8K` | `7,320` | `1,509.54` | `4,849.2` | `93.8%` | `79.07` | `12.65` |
| `16K` | `16,470` | `1,461.39` | `11,270.1` | `90.8%` | `76.44` | `13.08` |
| `32K` | `32,940` | `1,433.62` | `22,976.8` | `89.1%` | `75.99` | `13.16` |
| `60K` | `60,390` | `1,410.67` | `42,809.4` | **`87.6%`** | **`76.25`** | **`13.11` (flat `O(1)` 16K→60K)** |

---

## 4. Wave-by-Wave Remediation & Root Causes Eliminated

| Wave | Root Cause Diagnosed | Production Fix | Measured Impact |
|---|---|---|---|
| **Wave 1** (`01c2064e1`) | CPU prefill route-fold overhead, 48-layer cache misses, `CPU:0` FP32 ticket round-trip | `3D-3` socket-local prefill pre-fold, 48L `CachedNativeLayerCache`, live-route `CallerThread`, `16-col` fine subchunks, zero-ALU `ExactQ8` LDS wire for `CPU:0` | Baseline: PF `1,551`, Hot `M=1` `85.43`, Hot `code_dyn` `91.99` (`46.4 ms/tx`) |
| **Wave 2** | `Compact8 dev=0` `p4d0_disp_tk = 286.5 µs/L` (`13.75 ms/tx`, 57,344 uncached reads + 56-CTA `__threadfence_system`); `Q8_0` CPU 3-row re-reads; `LocalTP` `fp16_scratch` sized to `65536` (`-366 MB/GPU`) | Zero-grid-barrier `bid==54` (`CPU:1` `uint4` snapshot + 80-slot LDS compaction) + `bid==55` (`CPU:0` ExactQ8 wire); AVX-512 VNNI `12/8/6/4-row × 1z` `Q8_0` grouped MoE; `LocalTP` `activation_seq` reclamation (`avg_tier0_cap: 429.3 → 435.2/512`); CTA-batched prefill atomic | Hot `code_dyn` `91.99 → 156+ tok/s` (`46.4 → 29.2 ms/tx`), Cold `prose_dyn` `68.59 → 112.81 tok/s` (`+64%`), PF `1,551 → 1,633 tok/s` |
| **Wave 3** | `ROCmMappedOverlayReturnFoldGate` `M > 16` prefill fold took `21 ms` | Fused 1-pass `M > 16` prefill route fold + concurrent 6-load P2P + SharedExpertGate + dense broadcast | Prefill `~1,630 tok/s` (`87.7%` raw / `89.5%` padded roof) |
| **Wave 4–6** | 96 bogus `hipEventRecord`/`hipStreamWaitEvent` calls/tok on CPU `ConcurrentTicketService`; cross-socket gather on zero-CPU-expert layers; extra 28-core OMP barrier in `StandaloneMoE` split-K; `1.0f/scale` 1-ULP Cold `prose` parity drift in `M1-1024`; `CPU:1` FP32 wire | Non-collective host-service dispatch (`DeviceGraphCaptureController`/`DeviceGraphExecutor`); zero-CPU-expert gather skip (`MoECPUExpertShardRouteStage`); `fuse_fold_swiglu_in_down` in `runPreparedFixedMoETilesSplitK`; `ExactQ8DispatchAllRoles = 4u` zero-ALU `CPU:1` wire (`0 B` spills in `Shard0`); `reciprocalPositive` parity fix | Hot `M=1` `85.4 → 88.6–92.2 tok/s`, Cold `M=1` `74.4 → 78.1 tok/s`, **`0/128` parity across all 4 `Q8_0` cells** |
| **Wave 7B** | `UD-Q6_K_XL` (`Q6_K` Gate/Up, `Q8_0` Down) fell through to 256-thread `Shard0` (`16.23 ms/t` `M=1`, `62.64 ms/tx` `M=8`) | Templated `ROCmMappedGroupedVerifierHCFFNCompact8` on `RoutedGuCB = 8` (`Q6_K`, `kP5RMax = 4`) + `cap == 1` `topk_expert_ids`/`topk_weights` publication (`0 B` spills across all 4 instantiations) | `UD-Q6_K_XL` `M=1` `+67%` (`61.6 → 102.65 tok/s`), Dynamic MTP `+185%` (`65.8 → 187.54 tok/s`), **`0/64` parity vs `dyn` & `Shard0`** |

---

## 5. Full Certification Receipts

### 5.1 16-Prompt PyTorch/HF FP64 KLD Panel (`Q8_0`, `4×MI50 + 2×CPU`)
Evaluated with `llaminar_model_kld_canary` against the independent exact-GGUF CPU/FP32 PyTorch/HF reference (`/tmp/qfn-q8-kld-ref-panel16/reference.json`), full `248,320`-vocab FP64 scoring (`scripts/ci/full_vocabulary_metrics.py`), production `CertifiedQ4_0L2Opt` LM-head shadow enabled:

| Metric | Contract Gate (`rc_release_contract.py`) | Measured (`4×MI50 + 2×CPU` `Q8_0`) | Result |
|---|---:|---:|---|
| Prefill `mean_KL` (`16` rows) | `< 0.05` nats | **`0.014737` nats** | **PASS** |
| Prefill `max_KL` (`16` rows) | `<= 1.00` nats | **`0.059230` nats** | **PASS** |
| Prefill `top-1` / `top-5` | `>= 75.0%` / `>= 80.0%` | **`93.75%` / `93.75%`** | **PASS** |
| Decode `mean_KL` (`96` rows) | `< 0.10` nats | **`0.020370` nats** | **PASS** |
| Decode `max_KL` (`96` rows) | `<= 1.20` nats | **`0.534997` nats** | **PASS** |
| Decode `top-1` / `top-5` | `>= 87.5%` / `>= 80.0%` | **`93.75%` / `92.92%`** | **PASS** |
| Reset Replay (`original-nine` vs `-reset`) | Byte-identical | **`True` (`6,952,960 B`)** | **PASS** |
| Observer Proofs | `5/5 true` | **`5/5 true`** (`source`, `production_path`, `publication`, `reset_byte_equal`, `native_retired`) | **PASS** |

### 5.2 10-Stage OpenCode Tool-Use Stress Test (`Q8_0`, `-c 65536`, Prefix Cache + Dynamic MTP)
Executed with `tests/v2/e2e/server/opencode_tool_stress.py --context-length 65536 --max-tokens 32768 --webapp-phases 10 --gate stress --measure-prefix-reuse` against Release `llaminar2 serve` (`--prefix-cache`, Hot-Prior, Dynamic MTP):

- **Gate Verdict:** **`PASS`** (`complete=True`, `gate_passed=True`, `elapsed=1,554.4s`)
- **Phases & Webapp Acceptance:** **`10/10` phases completed**, **`78/78` webapp acceptance checks passed** (`0` errors)
- **Protocol & Tool Reliability:** `0` protocol errors, `0` execution errors, **`0/95` tool errors (`0.00%`)**, **`7/7` required tools succeeded** (`bash`, `edit`, `glob`, `grep`, `read`, `todowrite`, `write`)
- **Prefix-Cache Reuse & Compaction:** `101` sequential requests, `2,109,570` prompt tokens, `1,886,911` restored (**`89.45%` overall**, **`95.19%` across `93` ordinary requests**), `3.28s` median TTFT, `4` real context compactions survived cleanly with zero server errors.

### 5.3 Build Hygiene, Dual-Arch Spill Guard & Integration Replay Suites
- **GPU Spill Guard (`cmake/GpuSpillGuard.cmake`):** **`0 B` memory register spills** verified across BOTH **`gfx906` (MI50) AND `gfx1100` (RDNA3)** (`CMAKE_HIP_ARCHITECTURES="gfx906;gfx1100"`).
- **TU Line Ceiling:** Max modified TU is `5,565` lines (`DeviceGraphExecutor.cpp`), well below the `7,000`-line limit.
- **Integration `SourcePolicy` Suite:** **`59/59` PASS** (`V2_Unit_TULineLimitPolicy`, `V2_Unit_Static_NoDefaultStreamInGPUCode`, `V2_Unit_Static_ROCmMI50SafePersistentGrid`, etc.).
- **Integration Unit & Replay Suites (`24/24` PASS):** `9/9` Unit + ROCm/CPU Replay (`V2_Unit_MemoryPlanner`, `V2_Unit_MoEOverlayActivationEpochProtocol`, `V2_Unit_ROCmGroupedVerifierCodebookDispatch`, `V2_Unit_ROCmTieredOverlayMegakernelDispatch` incl. `Compact8TP4Q6K`, `V2_Unit_CPUShardRouteCollective`, `V2_Unit_RetainedCPUMegakernelReplay`, `V2_Integration_ROCm_CPUSparseExpertTicketAllFormats`, `V2_Integration_ROCmTieredOverlayMegakernelReplay`, `V2_Integration_ROCmTieredOverlayMegakernelP2PReplay`) + `15/15` CPU ISA (`scalar`/`avx2`/`avx512`) & `CPUShardRouteCollective` Replay tests **PASS**.
