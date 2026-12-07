# CPU prefill attribution on the DeepSeek-V4 SHORT (test) model

**Test-model caveat first.** Everything below was measured on the six-layer TEST model
`dsv4-real-first6.gguf` (24,379,339,840 bytes, SHA-256 `9f1959f5…a1bbb6`), sliced from the real
DeepSeek-V4 checkpoint: the first 6 real layers plus the real embedding and head. Its outputs are
**not** the released model's, and none of these numbers are real-model performance. The pod has no
GPU; CPU only (`--device cpu:0`, 32 threads). All timings are good to about 10 % (loads before the runs: 5.5, 13.7, 24.5; node-0 MemFree
85–95 GiB; node-0 free 2 MiB blocks 0, 0, 2 from `/proc/buddyinfo`).

Milestone M5: CPU prefill attribution; nothing under `src/` changed.

## What ran

| Run | Prompt (tokens) | Contract | Prefill | Source |
|---|---|---|---|---|
| A short | 882 (`ds-3/m2/prompt-short.txt`) | -c 1024 | 34.727 s | this note |
| A long | 6,467 (`ds-3/m2/prompt-long.txt`) | -c 8192 | 197.933 s | this note |
| B | 6,467 (same long prompt) | -c 8192, -n 1 | time not reported | this note |

Engine: `build-release-d98b63db1` (`d98b63db1`; llaminar2 `d0c402ec…`, core `4b592e5e…`),
runner `ds-3/m5/run-m5-a.sh` (per M2's `run-benchmark.sh`, one measured iteration, no warm-up),
PerfStats via `LLAMINAR_PERF_STATS_JSON` plus
`LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1` for Method A. Receipts: `ds-3/m5/{a-short,a-long}/`
(perf.json, result.json, benchmark.log, memory.tsv, peak.txt, host-before.txt). The M2 baseline
(no stage timing) was 32.0/35.7 s (882) and 206.8/223.9 s (6,467) — the instrumentation did not
move A out of that band.

## Method A: PerfStats stage walls (CPU `stage_cpu` family)

Per-stage wall clocks exist on the CPU path (`DeviceGraphExecutor.cpp`:
`stage_cpu`/`stage_cpu_detail`, attribution `cpu_wall`). They are **off by default**; they require
`LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1` (or a `stage_cpu`/`stage_cpu_detail` filter). Without it
the CPU export publishes only counters with no times — that is exactly what M3 saw (all prefill
records `total_ms = 0`).

Coverage (attributed stage time / measured prefill): **65.2 % (882, 22.64 s of 34.73 s)** and
**72.7 % (6,467, 143.98 s of 197.93 s)**. The remaining 27–35 % of the prefill wall is not covered
by stage clocks (see "A and B" below).

Ranked table for 6,467 tokens (stage time; share of attributed; share of measured wall), with
882-token values in brackets:

| Phase (stage type) | 6,467 stage time | share of attributed | share of wall | 882 stage time |
|---|---|---|---|---|
| GEMM | 51.34 s | 35.7 % | 25.9 % | 9.94 s (43.9 %) |
| DEEPSEEK_V4_GROUPED_PROJECTION | 50.11 s | 34.8 % | 25.3 % | 7.04 s (31.1 %) |
| DEEPSEEK_V4_SPARSE_ATTENTION | 19.70 s | 13.7 % | 10.0 % | 1.55 s (6.9 %) |
| MOE_SHARED_EXPERT_FFN | 16.21 s | 11.3 % | 8.2 % | 3.20 s (14.2 %) |
| DEEPSEEK_V4_INDEXER_TOPK | 3.21 s | 2.2 % | 1.6 % | 0.07 s (0.3 %) |
| MOE_EXPERT_FFN | 2.57 s | 1.8 % | 1.3 % | 0.65 s (2.9 %) |
| everything else (head, norms/rope, HC, router, embedding, banks) | 0.83 s | 0.6 % | 0.4 % | 0.17 s (0.8 %) |

Per layer (6,467 tokens): every layer is dominated by the same pair —
GROUPED_PROJECTION 8.33–8.36 s and GEMM 7.88–9.83 s per layer; SHARED_EXPERT_FFN 2.57–3.22 s;
SPARSE_ATTENTION 1.16–1.66 s on layers 0, 1, 3, 5 but **6.89–7.18 s on layers 2 and 4** (the
indexer layers, same at 882 tokens: 0.44 s on layers 2/4 vs 0.16–0.17 s elsewhere). Stage kind
grouping into the milestone's phase names: "norms and projections" ≈ GEMM + GROUPED_PROJECTION +
HEAD_NORM_ROPE + HC_* (about 71 % of attributed time); "attention" ≈ SPARSE_ATTENTION + INDEXER_TOPK
+ banks (~16 %); "shared expert" 11.3 %; "router" 0.1 %; "routed experts" (MOE_EXPERT_FFN) 1.8 %;
"head" (LM_HEAD) 0.03 %. Note that the GEMM type bundles attention Q/K/V/compressor/indexer
projections too (stage names `q_a, q_b, kv, comp_*, idx_*, wo_b`), so the "projections" bucket
contains attention-projection compute; the per-stage-name data is in `a-long/perf.json`.

## Method B: gdb all-thread stack samples

`gdb` (from `/mnt/agent/tools/envs/llaminar/bin`, attach allowed, ptrace_scope=0) attached to the
compute rank during the prefill of a **separate** run (that run's timing is not reported).
**380 snapshots** taken, `thread apply all bt 12` each, all inside the prefill window (the
sampler ran between the "Running 1 benchmark iterations…" log line and "Benchmark complete";
decode is one token). 31 libgomp worker threads per snapshot → **11,780 worker samples**.

First attempt attached to the MPI guardian process (one thread, poll()) and produced no useful
samples; the target was corrected to the compute rank (35 threads) mid-run, after which 380
samples of the rank were taken at a fixed cadence (2.0 s then 0.5 s / 0.1 s; the interval was
shortened to fit the remaining prefill). The 380 used snapshots are `rescue-snap-*.txt` in
`ds-3/m5/b-long/` (the discarded guardian snapshots are `snap-*`); census in
`ds-3/m5/b-census.json`. The run completed normally (`result.json` exists); its timing is not
reported. No host setting was changed (attach was permitted).

Innermost project function per worker thread (count, share):

1. `llaminar2::gemm::run_fp32xbf16_skinny_matmul` — 5,792 → **49.2 %**
   (`src/v2/kernels/cpu/gemm/FloatingPointGemmKernel.h:1022`, entry from 4183/4421/4615;
   parallel loops `#pragma omp for schedule(static)` at 474, 512, 595, 627, 753)
2. `deepseek4::CPUDeepSeekV4Kernels::groupedProjection` — 3,069 → **26.1 %**
   (`src/v2/kernels/cpu/deepseek4/CPUDeepSeekV4Kernels.cpp:659`; the `wo_a` stage is wired at
   `src/v2/models/deepseek4/DeepSeekV4Graph.cpp:1001`)
3. `<idle or waiting>` — 1,968 → **16.7 %**
4. `CPUDeepSeekV4Kernels::sparseAttention` — 494 → **4.2 %**
   (`src/v2/kernels/cpu/deepseek4/CPUDeepSeekV4Kernels.cpp:595`)
5. `cpu::native_quantised::groupedMXFP4RowsAVX512` — 323 → **2.7 %**
   (`src/v2/kernels/cpu/gemm/CPUNativeMXFP4GroupedAVX512.h:26`, selected in
   `src/v2/kernels/cpu/gemm/CPUNativeQuantisedGroupedMoE.cpp:535`)
6. everything else (MoE grouped FFN 0.3 %, `hcWrite`, `dot_gpu_aligned_expert_4x4_avx512`,
   `decodeKVEntry`, `headNormRope`, tails) — 1.1 %

There were **zero all-idle snapshots**: 74 of 380 snapshots mix busy and idle workers,
always with some workers still in `run_fp32xbf16_skinny_matmul` or `sparseAttention`. So the idle
is intra-stage load imbalance (workers in the same parallel region finishing early), not
inter-stage barrier idle.

## Do A and B agree on the largest phase?

Yes on the identity, with a documented difference in the split:

- Both make the **projection family** the largest: A 70.5 % of attributed stage time (GEMM
  35.7 % + GROUPED_PROJECTION 34.8 %); B 78.0 % of worker samples (skinny matmul 49.2 % +
  groupedProjection 26.1 % + MXFP4 grouped rows 2.7 %). The single largest phase is the same:
  dense GEMM/projections (`run_fp32xbf16_skinny_matmul`), then the grouped `wo_a` projection.
- They disagree on the relative weights and on attention: A gives sparse attention 13.7 % of
  stage time; B only 4.2 % of worker busy time. Both differences are explained by the idle:
  B sees 16.7 % idle that A counts inside stage walls (the wall includes the barrier wait), and
  the attention stages carry most of it; B also counts part of the GEMM-family busy time that A's
  stage clocks do not cover (the 27.3 % unattributed at 6,467 tokens: A sees 143.98 s of stage
  time, B sees 164.9 s of busy worker time — B's count is larger exactly because part of the
  GEMM-family execution happens outside the timed `runStage` windows). A and B therefore agree
  on *which* phase dominates but not on *how much*; the honest statement is that 70–80 % of
  accounted time is the projection pair, and 15–17 % of worker time is waiting.

## Per-token cost at both lengths, and superlinear pieces

- 882 tokens: 34.73 s → **39.4 ms/token** (M2 canonical 32.0–35.7 s → 36.3–40.5 ms/token).
- 6,467 tokens: 197.93 s → **30.6 ms/token** (M2 canonical 206.8–223.9 s → 32.0–34.6 ms/token).
- 7.33 × tokens → 5.70 × prefill time: the total is **sub-linear** in tokens.
- Items growing **faster than linear** (7.33 × tokens; A stage walls): sparse attention 12.7 ×
  (1.55 → 19.70 s) and indexer top-k 46 × (0.070 → 3.21 s) on the indexer layers (2, 4).
  Everything else is at or below linear (GEMM 5.2 ×, grouped projection 7.1 ×, shared expert
  5.1 ×, routed expert 3.9 ×). So the long-context growth is concentrated in the sparse-attention
  and indexer machinery, while the dense projection cost stays linear per token.

## Where the single M-row decision lives, and whether --prefill-max-bucket-size applies

CPU prefill runs the whole prompt as one M-row graph because the CPU activation/bucket ladder
always ends at the full context:

1. `src/v2/planning/ActivationBufferSizing.h:20-23` — `resolveActivationBufferSeqLen` returns
   `max_seq_len` for CPU ("CPU keeps the historical full-context arena because there is no GPU
   graph bucket pressure there"); used at `src/v2/planning/RankMemoryPlanInputs.cpp:480`.
2. `src/v2/execution/runner/OrchestrationRunner.cpp:2957-2962` — a CPU-only placement has no
   resident-graph participant, so `plan_.runtime.resident_graph_rows = activation_seq_len`
   (= the full context, e.g. 8192).
3. `src/v2/execution/local_execution/engine/PrefillBucketUtils.cpp:140-152` — the bucket ladder is
   capped at `resident_graph_rows` and that value is appended as the largest bucket.
4. `src/v2/execution/runner/OrchestrationRunnerPrefillAndBatch.cpp:117-127` — chunked prefill
   (`long_bucketed_prefill`) is entered only when `token_count > buckets.back()`; with the full
   context in the ladder that is false for every prompt that fits; the plain path then forwards
   all rows in one call (`execution_rows = token_count`, line 287-290;
   `runner_->forwardPrefill(tokens, token_count)`, line 333).
5. `src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorRebalance.cpp:2906-2914`
   → `forwardImpl(..., seq_len, ...)` and
   `src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorForward.cpp:469-477`
   build position rows for all `seq_len` rows; one M-row graph (`executeForward`, line 1030).

`--prefill-max-bucket-size` is parsed and published on CPU too
(`src/v2/config/OrchestrationStartupPolicy.cpp:63-71`, parser `OrchestrationConfigParser.cpp:1452`)
but it cannot chunk a plain CPU placement: the CPU ladder is derived from the full activation
arena, not from the cap, so `token_count > buckets.back()` stays false for every prompt that fits
the context. Observed in both M3 arms (with `--prefill-max-bucket-size 512/1024/4096` and `-c 8192`)
and in the runs here (`result.json`: `prefill_chunks = 0`, probe `bucket_seq_len = 6467/882`; no
`host_eager_prefill_chunk_transactions` counter). The CPU chunk scheduler does exist and would
execute live-row chunks if the condition ever fired
(`DeviceGraphOrchestratorForward.cpp:1351-1371` supports CPU,
`1685-1832` runs real-row chunks). A prompt longer than `-c` is rejected, so on a plain CPU
placement the flag has no effect on execution geometry.

## The one byte-exact improvement worth making

**Selection-aware, balanced static row partition in the dense GEMM-family parallel regions**, i.e.
the `#pragma omp for schedule(static)` row loops of
`run_fp32xbf16_skinny_matmul` (`FloatingPointGemmKernel.h:474, 512, 595, 627, 753`) whose body
skips inactive rows with `if (selection && !selection->hostRowIsActive(row)) continue;`.
What changes: only the task-to-row assignment (distribute the *active* rows evenly, e.g. per-worker
strided active-row index over a `FloatingProjectionRows` selection, and align the tail strip).
Nothing else.

Why the bytes cannot change: every task computes one output element with its own accumulator and
the K loop in unchanged ascending order at an unchanged fixed 4x16/16-lane reduction tree
(`dotFP32Fixed16LaneRange`, `completeSkinnyMatmulValue`, `FloatingPointGemmKernel.h:214-341`);
there are no cross-task accumulators, no atomics, and no sum re-parenthesization — only which
thread executes which element changes. Route/selection order and output addresses are untouched.
Byte-equivalence with today needs proof, but the arithmetic order is identical by construction.

Bounded gain: the measured idle is 16.7 % of all worker samples (≈33 s of the 197.9 s prefill),
all sampled *inside* stages (zero all-idle snapshots). Upper bound: ≤ 16.7 % of prefill if all of
it were recoverable; realistic expectation is single-digit percent only, because part of that idle
is the memory-latency tail of the last strip and the barrier release, and a stride-changed
partition can add C-write false sharing. No gain can be claimed before measurement — this pod has no `perf`.

Proving test: (1) the existing serial-row byte-equality gates for the touched kernels — grouped
verifier rows byte-identical to serial M=1 decode on AVX-512 **and** forced-AVX2 runtime, all
formats/positive thread counts (`V2_Integration_CPU_NativeQuantised_*` gates and the deepseek4
frozen-history KLD panel on the 6-layer test model); (2) a replay of the two M5 prompts: both
prefill `.f32` banks byte-equal to the pre-change build; (3) repeat the M2 benchmark (4 runs,
2 per prompt) beyond the 10% noise band; re-run this A/B attribution to confirm the idle share fell.

Risk: the partition change interacts with the retained CPU megakernel wrappers
(`RetainedCPUMegakernelStages.cpp` encloses these kernels) whose OpenMP context uses nested-safe
worksharing; the stride change can cause C-write false sharing and lose more than it gains; AVX2
and AVX-512 partitions must be qualified separately; and the gain cannot be profiled on this pod
(no counters), so the acceptance would rest on end-to-end repeat timing. If measurements show the
idle is memory-bound rather than partition-bound, the change is simply reverted — the proposal
changes no arithmetic, so it can also be verified and abandoned byte-safely.

## What was not measured

- No `perf`/hardware counters on this pod (none may be installed): no IPC, cache-miss, DRAM
  traffic, or spill evidence; the memory-bound vs partition-bound question is open.
- No GPU placement of any kind (no GPU on the pod); one-rank/multi-rank GPU reasoning is out of
  scope for this milestone.
- No real-model measurements (test model only, see the first paragraph).
- No AVX2 build/run comparison (build is `LLAMINAR_CPU_ISA=AVX512` only).
- Method B sampled only the 6,467-token prefill (not the 882-token one; the budget allows at most
  two long-prompt runs, and the B run was one of them).
- No per-kernel instruction census (no `objdump` annotation).
- The decode phase (7-8 tokens) and the load phase (~3 min) are outside this note's prefill
  scope, as is the ~27-35 % of the prefill wall that the stage clocks do not attribute.
