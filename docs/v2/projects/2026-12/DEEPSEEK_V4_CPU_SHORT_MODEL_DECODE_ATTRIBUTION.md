# Where CPU decode time goes: 6-layer DeepSeek-V4 TEST model

Measurement note, milestone D1 of the ds-4 session (2026-12-08). Question: on `--device cpu:0` with 32
threads (`taskset -c 0-31`), which stages and functions take the per-token decode time, how it depends on
context length, and what that predicts for 43 layers. Receipts and the full host-local report stay in
the session ledger (`ds-4/d1/`, `REPORT.md`); this file publishes the results.

## Test-model caveat (read first)

Everything below is a measurement on the TEST model `/models/dsv4-real-first6.gguf` (24,379,339,840 bytes,
SHA-256 `9f1959f55ad070d5659a6e98edad359d51767b237fc5a58d9a92549a4da1bbb6`): the first 6 real main layers
plus the real embedding and head of DeepSeek-V4-Flash-Vision-Exp-UD-Q8_K_XL, sliced by a host-local tool
(no GPU on this pod; memory node 0 only). Its logits are **not** the released model's and its timings are
**not** the released model's. No number here is real-model performance. The pod is shared; single
timings are good to about 10 % (repeat spread 5.7 %).

Engine build `cpu-fit/build-release-d98b63db1` (source commit `d98b63db1`), one measured iteration per
run, no warm-up. All runs: `--device cpu:0 --threads 32 --no-mtp --no-prefix-cache --temperature 0
--seed 42`, `taskset -c 0-31`, `LLAMINAR_BENCHMARK_WARMUP_ITERATIONS=0 LLAMINAR_BENCHMARK_ITERATIONS=1`,
`LLAMINAR_PERF_STATS_JSON=<out>/perf.json` and `LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1`. Every timed run
went through `cpu-lock.sh timing`; host state (load, node-0 MemFree, free 2 MiB blocks) and cgroup
`cpu.stat` throttling counters were recorded before and after (host-local receipts; throttling present in
every run, 5-18 % of runner wall, plus co-tenant activity). Source line references are to the ds-4
worktree head `38ac35751ddebdd6f11a9ebeefc2a2081cf3d01e`; the binary was built from `d98b63db1` (the
cited functions are identical in both).

## Decode time per token (256 emitted tokens)

The first decode step of a process samples from the prefill logits and runs no forward, so PerfStats
stage counts cover 255 forwards; all per-token stage numbers are total/255.

| Metric | 882 ctx (`-c 2048`) | 6,467 ctx (`-c 8192`) |
|---|---|---|
| mean | **89.81 ms** | **111.05 ms** |
| median (p50) | 89.59 ms | 108.53 ms |
| p90 | 99.59 ms | 125.05 ms |
| first emitted token (sampling only) | **0.211 ms** | **0.158 ms** |
| tokens 1..255 mean | 90.17 ms | 111.48 ms |
| decode wall (256 tokens) | 22.99 s | 28.43 s |
| tokens/s | 11.14 | 9.01 |

The first token was measured separately in two dedicated `-n 1` runs: 0.21 ms / 0.16 ms, the argmax of
the already-computed logits. "Time to first token" is dominated by prefill, which reads 42-54 s (short,
`-c 2048`) or 236-239 s (long). **The prefill times above used `-c 2048` and are not comparable with the
published `-c 1024` baseline** (32-36 s short, 198-224 s long).

Repeat spread T-short vs T-short-repeat: 5.7 % on the mean (89.81 vs 84.88 ms), 6.9 % on p50, 7.9 % on
p90.

## Stage table per token (PerfStats `stage_cpu`; wall attribution)

Short: wall 22,990.4 ms, attributed 22,731.8 ms → coverage **98.9 %**. Long: 28,427.6 / 28,164.3 →
**99.1 %**. The ~1 % gap is decode-loop bookkeeping between stages.

| stage_type | ms/token short | share short | ms/token long | share long | per-layer or fixed |
|---|---|---|---|---|---|
| GEMM (dense projections) | 29.64 | 32.9 % | 30.09 | 27.0 % | per-layer (×6) |
| LM_HEAD | 29.52 | 32.8 % | 29.70 | 26.6 % | fixed |
| DEEPSEEK_V4_INDEXER_TOPK | 3.35 | 3.7 % | 20.80 | 18.7 % | 2 layers (2, 4) |
| MOE_SHARED_EXPERT_FFN | 9.33 | 10.4 % | 9.34 | 8.4 % | per-layer |
| DEEPSEEK_V4_GROUPED_PROJECTION (wo_a) | 8.33 | 9.2 % | 8.23 | 7.4 % | per-layer |
| MOE_EXPERT_FFN (routed) | 3.60 | 4.0 % | 5.53 | 5.0 % | per-layer |
| DEEPSEEK_V4_SPARSE_ATTENTION | 2.71 | 3.0 % | 3.97 | 3.6 % | per-layer |
| HC_WRITE / HC_READ | 1.10 / 0.61 | 1.9 % | 1.22 / 0.62 | 1.9 % | per-layer |
| MOE_ROUTER / HEAD_NORM_ROPE | 0.31 / 0.31 | 0.6 % | 0.34 / 0.31 | 0.6 % | per-layer |
| compressor pool/store, raw store, residual add, embedding, HC expand | 0.34 | 0.4 % | 0.35 | 0.4 % | mixed |

Invocations per token: GEMM 53, LM_HEAD 1, shared expert 6, grouped projection 6, routed experts 6,
indexer top-k 2, sparse attention 6, HC write/read 12/13, head norm+rope 20. Per-stage-name detail is in
the table dumps (`ds-4/d1/short-stage-table.tsv`, `long-stage-table.tsv`).

## The five largest stages: kernel, shape, chains

### LM_HEAD — 29.5 ms/token (fixed, 1 invocation)

`LMHeadStage::execute` (`src/v2/execution/compute_stages/stages/LMHeadStage.cpp:147`) →
`FloatingPointGemmKernel::multiply_tensor` (`src/v2/kernels/cpu/gemm/FloatingPointGemmKernel.h:3996`,
BF16 branch :4149, dispatch :4183) → `run_fp32xbf16_skinny_matmul` (:1022) →
`run_fp32x16_skinny_matmul` (:922). Shape M=1, N=129,280, K=4,096; weight BF16 (1.06 GB read per token).
**One accumulation chain per thread**: `#pragma omp for collapse(2)` (:962) gives each thread ~4,040
consecutive columns; inside, a serial `for kk … std::fma` (:973-984), no vectorization. ≈ 7 cycles per
K element at 3.9 GHz; ~36 GB/s aggregate read.

### GEMM (dense projections) — 29.6/30.1 ms/token (53 invocations)

`GEMMStage::execute` (`GEMMStage.cpp:1137`) → `multiply_tensor` → same `run_fp32xbf16_skinny_matmul`
body. Bundles attention/compressor/indexer/HC projections; e.g. per token `q_b` 6×2.02 ms, `wo_b`
6×1.98 ms, `q_a` 6×0.27 ms, `kv` 6×0.14 ms, `idx_q` 2×0.52 ms, compressor gate/kv ~1.7 ms, HC mixes
~0.24 ms. Shapes (M=1): `q_b` N=32,768 K=1,024; `wo_b` N=4,096 K=8,192; `q_a` N=1,024 K=4,096; `kv`
N=512 K=4,096; `idx_q` N=8,192 K=1,024 — all BF16 (the FP32 HC mixes take the FP32 path of the same
function). **One chain per thread** for every BF16 member; only the tiny fixed-tree FP32 members
(`dotFP32Fixed16LaneRange`, :301, used when `usesFixedTreeSkinnyFP32`) carry 16 lanes, ~1 % of total.
~32 GB/s per stage.

### INDEXER_TOPK — 3.35 ms short → 20.80 ms long (2 invocations)

`CPUDeepSeekV4Kernels::indexerTopK` (`src/v2/kernels/cpu/deepseek4/CPUDeepSeekV4Kernels.cpp:534`); layers
2 and 4 only. M=1: `forTasks(rows, …)` (:545) creates **one task**, so the whole stage runs on one
thread. Visible pool blocks = (position+1)/ratio (ratio 4): 221 blocks at 882 tokens → 1,617 at 6,467
(7.3×); per block E2M1 FP4 key decode + 64 heads × 128-dim dot, then `partial_sort` + republish. **One
chain per head at a time, and one thread total — 31 workers wait.**

### MOE_SHARED_EXPERT_FFN — 9.33/9.34 ms/token (6 invocations)

`SharedExpertFFNStage::execute` (`MoEExpertComputeStageOverlay.cpp:763`) →
`multiply_fused_tensor` (`FloatingPointGemmKernel.h:4865`) → same `run_fp32xbf16_skinny_matmul` body
(confirmed by gdb stack). Per layer gate/up N=2,048 K=4,096 (×2) + down N=4,096 K=2,048, BF16, ~50 MB →
302 MB/token. **One chain per thread**; ~32 GB/s.

### GROUPED_PROJECTION (wo_a) — 8.33/8.23 ms/token (6 invocations)

`CPUDeepSeekV4Kernels::groupedProjection` (`CPUDeepSeekV4Kernels.cpp:659`, BF16 at :683). M=1; outputs =
8 groups × 1,024 = 8,192; weight [8, 1024, 4096] BF16 = 67 MB/layer. `forTasks(rows × outputs)` = 8,192
tasks (~264/thread). **One scalar chain per output**; 402 MB/8.33 ms ≈ 48 GB/s.

### Routed experts (6th) — 3.60 ms short / 5.52 long

`MoEExpertComputeStage` → `CPUNativeQuantisedGemmKernel::tryExecuteStandaloneMoEOneRow`
(`CPUNativeQuantisedGemmKernel.h:458`) / `runPreparedFixedMoETiles` (:778) →
`gemv_native_avx512_ordered_partitions` (`CPUNativeQuantisedGemv.h:1892`) →
`gemv_native_quantised_avx512_chunk_native` (:1701). 6 routed experts (256, top-6); per expert gate/up
(4096, 2048) + down (2048, 4096), **IQ4_NL_4_4** ≈ 4.7 MB/direction/expert → ~57 MB/token. The only
vectorized large path: the M=1 chunk microkernel advances **64 independent accumulation chains** (4 ZMM
integer `dpbusd` + 4 ZMM FP32 corrections, 16 lanes each). The short↔long difference (0.60 → 0.92
ms/layer) is **content-dependent** (which experts a token routes to), not context length.

All five were identified from source and confirmed by the gdb stacks of the census run; nothing was
undeterminable.

## Sampling census (never-timed run: prompt-short, `-c 2048`, `-n 1024`)

165 snapshots at 1.0 s cadence during decode only (decode start detected from the engine's INFO marker),
gdb attach to the compute rank (34 threads; launcher/MPI guardian excluded by largest thread count),
165/165 OK. A stopped process skews shares; the run's time is never reported. Totals: 31 libgomp workers
× 165 = 5,115 samples — 2,707 busy (52.9 %), 2,386 waiting (46.7 %).

Worker innermost function (busy samples): `run_fp32x16_skinny_matmul` (the `run_fp32xbf16_skinny_matmul`
body, FloatingPointGemmKernel.h:922/1022) 2,352 (86.9 % of busy, 46.0 % of all worker samples);
`groupedProjection` 313; routed MoE (`runPreparedFixedMoETiles`/`ordered_partitions`) 119;
`sparseAttention` 51; rest ~2. Waits: 1,520 finished-early inside an active stage (dense GEMM 1,069,
grouped 152, indexer 124, sparse 113), 156 master-serial, 764 region-boundary/unclassified. Master
census: 78 % region-kernel (LMHead 55, GEMM 32, grouped 14, SharedExpert 11, indexerTopK 4, sparse 4,
MoE 6, other 8), 19 % region barrier, 2 % serial. **IndexerTopK appears only on the master with all 31
workers waiting**, matching the one-task `forTasks(rows)`.

**Agreement with the stage table**: yes on identity and rank — the floating BF16 GEMV family under
LMHead/GEMM/SharedExpert is the largest (65 % of short decode wall; 87 % of busy worker samples). The
census adds two things the stage walls hide: 46.7 % of worker time is barrier/idle, and indexer top-k is
one-thread.

## What grows with context (per token, 6,467 vs 882)

| stage_type | 882 ctx | 6,467 ctx | ratio |
|---|---|---|---|
| LM_HEAD | 29.52 | 29.70 | 1.01 |
| GEMM (dense) | 29.64 | 30.09 | 1.02 |
| MOE_SHARED_EXPERT_FFN | 9.33 | 9.34 | 1.00 |
| GROUPED_PROJECTION (wo_a) | 8.33 | 8.23 | 0.99 |
| DEEPSEEK_V4_INDEXER_TOPK | 3.35 | 20.80 | **6.21** |
| DEEPSEEK_V4_SPARSE_ATTENTION | 2.71 | 3.97 | 1.47 |
| MOE_EXPERT_FFN | 3.60 | 5.53 | 1.53 (content, not context) |
| HC/compressor/norms/banks/embedding | 2.87 | 3.25 | 1.13 |
| **total** | **89.81** | **111.05** | **1.24** |

Everything except indexer top-k (linear in position), the ratio-128 pool attention and the
content-dependent expert mix is **context-independent**: decode re-reads the fixed BF16 weights every
token (head 1.06 GB + ~340 MB/layer ≈ 3.1 GB/token at 6 layers) at 32-36 GB/s. At 32K context the two
indexer top-ks alone would be ~5× their 6.5K value (≈ 100 ms/token on this 6-layer slice) — the largest
context-dependent term (milestone D4's lane).

## Estimate for 43 layers (arithmetic, not measured)

The real model cannot load on this pod (≈ 157 GiB on node 0 alone vs ≈ 146 GiB admitted), so no 43-layer
run was possible. Per-layer decode (short) = 89.81 − 29.70 (head) ≈ 60.1 ms at 6 layers; scaling
linearly, 43 layers → 60.1 × 43/6 = 430.7 ms + head 29.7 → **≈ 460-620 ms/token at 0.9k-6.5k context
(≈ 1.6-2.2 tokens/s)**. A bandwidth cross-check (≈ 15.7 GB of per-layer weights + 1.06 GB head per token
at the measured 32-36 GB/s → 465-520 ms) is the same arithmetic on the same measured rate and is **not an
independent confirmation**; the honest range is 460-620 ms. On the real model the head falls to <7 % of
decode and per-layer dense projections dominate.

## Three candidate experiments (ranked)

1. **Multi-chain/vectorized M=1 BF16 GEMV for the dense projections and head.** What changes: the
   per-column serial-FMA body of `run_fp32x16_skinny_matmul` (:962-984), which LMHeadStage, GEMMStage and
   SharedExpertFFNStage all funnel into (73-85 % of decode). Byte-exact: yes by construction if each
   output column's serial K order is kept and only the task interleave changes (each thread takes 2-4
   columns in flight). The fixed 16-lane tree (:301) is the FP32-family byte-exact form and is **not** the
   BF16 serial order — not byte-exact without re-certification. Upper bound on the gain: **not
   determined**. The measured 32-36 GB/s is the rate of one dependent FMA chain per thread (~7 cycles per
   element), not a known memory limit; this socket has eight DDR5 channels, and no memory-bandwidth
   ceiling was measured. The bound is measured in D2, not claimed here. This is ds-3's lane
   (`run_fp32xbf16_skinny_matmul`, M7); per the roadmap it was not benchmarked or rewritten here.
2. **Parallelize indexerTopK** (one thread today; 20.8 ms/token at 6.5K context = 18.7 % of long decode).
   What changes: split the (position+1)/ratio pool blocks over the 31 workers with a merged partial
   sort instead of `forTasks(rows)` = 1 task (CPUDeepSeekV4Kernels.cpp:534/545). Byte-exact: yes for the
   selected set and published order — block scores use the same dot order and the tie-break is total;
   needs a merge with the same tie-break and a serial-vs-grouped equality gate (top-k selection is
   order-independent). Upper bound: ~16 % of long-context decode (top-k ~10 ms while 31 threads idle),
   ~3 ms at 0.9K.
3. **One OpenMP team per decode forward instead of 157 parallel regions per token** (46.7 % worker
   wait; per token 157 stage/region launches; the observed GEMM/head/shared stages still fork per
   stage). Byte-exact: yes (arithmetic per stage unchanged; only region boundaries and schedules).
   Upper bound: single-digit percent of decode (the ~1 % unattributed wall plus the region-boundary
   share of waits) and makes the imbalance visible. Engine change, review-gated.

Not proposed: converting the BF16 dense weights to Q8 for decode (numerics change; would fail the
KLD/reference gates), any routed-MoE nibble change (already vectorized, 5 % share), any prefill-side
change.

## What was not measured

No CPU performance counters (`perf` not yet available at measurement time): no IPC, DRAM bandwidth
ceiling, L2/L3 miss evidence; the 32-36 GB/s and 7-cycles/element figures derive from stage walls and
bytes. Thus the memory-bound vs latency-bound split of candidate 1 is unanswered (D2 measures it). No
43-layer/real-model run (cannot be admitted). No AVX2 runtime dispatch sub-run (AVX-512-only build), no
8/16/24-thread width sweep (D5), no second context point beyond 882/6,467 (32K top-k is arithmetic only).
No 64K+ decode, no MTP, no prefix cache, no serving/multi-request, no GPU. No clean isolation of the
one-time workspace/materialize cold cost (milestone D3). No separate head-vs-dense A/B (same kernel
function; split is by stage walls). No per-token distribution beyond mean/p50/p90 (per-token vector not
exported). No byte-exactness check of the sampled run itself.
