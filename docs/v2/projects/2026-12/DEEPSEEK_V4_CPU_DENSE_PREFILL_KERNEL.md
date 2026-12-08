# CPU dense prefill on the 6-layer DeepSeek-V4 TEST model

TEST MODEL CAVEAT: everything below is measured on `cpu-fit/short-model/dsv4-real-first6.gguf`, a TEST
model (24,379,339,840 bytes, SHA-256 `9f1959f5…a1bbb6`; first 6 real layers plus the real embedding and
head of DeepSeek-V4, cut from the release file by the host-local slicer). Its logits and timings are NOT
the released model's; nothing here is real-model performance. This is the roadmap-2 note: section
"Idle worker time" answers M6, "Dense kernel candidates" keeps M7's benchmark, and "Production plan for
the packed dense CPU kernel" is the M9b plan (approved by the orchestrator 2026-12-08; docs only,
nothing in it is started). Single measurements here are good to ~10 %.

## Idle worker time (M6)

M5 found workers idle in 16.7 % of samples during prefill of the 6,467-token prompt and did not sample
the master. What were they waiting for?

M6's answer, with its evidence: **waiting workers wait for the MASTER in one-time serial code at the
start of the first prefill** — 69.2 % of the waiting samples. The master materializes the full-row-capacity
grouped-MoE scratch: `CPUStoragePlacement::materialize` (`src/v2/memory/CPUStorageRoot.h:86`; 89 of 101
master-serial samples in `materialize<float>`, 12 in `materialize<Q8_1Block>`), from the
`CPUGroupedMoEStorageBacking` ctor (`src/v2/memory/CPUGroupedMoEStorageBacking.cpp:15`, eight FP32/Q8_1
roots), via `DeviceWorkspaceManager::allocateSerialFamily` (`DeviceWorkspaceManager.cpp:732`),
`WorkspaceAllocator::allocateForGraphFamily` (`WorkspaceAllocator.cpp:1316`),
`ensureDeviceWorkspaceAllocated` (`DeviceGraphOrchestratorRebalance.cpp:1333`), first forward
`executeCacheMiss` (`ForwardExecutionEngine.cpp:1345`).

Conditions (fixed, recorded; `ds-3/m6/engine/`): M5 build `cpu-fit/build-release-d98b63db1`, long prompt
`ds-3/m2/prompt-long.txt` (6,467 tokens), `--device cpu:0 --threads 32`, `taskset -c 0-31`, one profiling
run NEVER timed; before it: governor `performance`, cpu0 3.94 GHz, `/proc/cpuinfo` 2,100–3,922 MHz,
quota 32 cores; gdb from `/mnt/agent/tools/envs/llaminar/bin` attached to the compute rank (35 threads;
launcher and MPI guardian had 1 thread, excluded); 363 snapshots at a 1.0 s fixed cadence covering
1.4 s–363.4 s of the 363.9 s prefill; peak RSS 36.5 GiB (60 GiB guard never fired). Classification of
all 363 snapshots incl. the master; 11,253 worker samples = 363 x 31 (`engine/census.json`):

| Idle share split (waiting workers) | samples | share of waits | of all worker |
|---|---|---|---|
| (a) master in serial code | 3,131 | 69.2 % | 27.8 % |
| (b) workers finished early, kernel still running | 683 | 15.1 % | 6.1 % |
| (c) other: region boundaries, nobody running | 714 | 15.8 % | 6.3 % |
| total waiting | 4,528 | 100 % | 40.2 % |
| workers busy in a kernel | 6,725 | - | 59.8 % |

(a) was one contiguous phase at the start of prefill (banner +1.4 s to +101.4 s; in all 101 master-serial
samples all 31 workers wait at the libgomp team barrier). (b) by current loop: `run_fp32xbf16_skinny_matmul`
672 (`FloatingPointGemmKernel.h:1022`; task loops 474/512/595/627/753), `sparseAttention` 7
(`CPUDeepSeekV4Kernels.cpp:595`), a forTasks region 4; master region-kernel samples: dense GEMM 108,
groupedProjection 80, sparseAttention 7, groupedMXFP4 3. (c) 714 samples: master at a region barrier
(`region-wait` 64 master samples), no kernel running — stage-to-stage exchange time.

Throttling (pod cpu.stat; cgroup = pod scope, shared with the session's other processes):
`nr_periods` +5,685; `nr_throttled` +1,029; `throttled_time` +26.02 s (20.33 s in the compute phase —
7.7 % of its wall; 1.53 s in the materialize phase; rest during load/teardown). Throttling happened, but a
throttled cgroup pauses all threads together: it cannot create the one-sided worker-waiting and is not the
cause of (a).

Sampler overhead: median attach 0.459 s (mean 0.538, p10 0.425, p90 0.581, max 4.96); total attach wall
195.4 s vs the 363.9 s prefill (53.7 %); median run between stops 0.534 s. No-op control (32-thread
balanced static loop, known answer "all busy"): 167/167 OK, 99.42 % busy, master in region 166/167,
median attach 0.082 s — the cadence does not fabricate idle. With this attach duty all shares are
estimates; phase ordering and classification stand. PerfStats `omp` domain as a second source: no —
`ds-3/m5/a-long/perf.json` has 315 `omp` records that carry only fork counters, zero times
(`src/v2/utils/OpenMPTeamForkEvidence.h:39-41,86-97,101-116`; gated on
`LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1` + `omp` family + CPU).

Does the M5 row-rebalancing proposal address the largest part? **NO.** It rebalances the static row
partition in `run_fp32xbf16_skinny_matmul` — exactly shape (b): 683 of 4,528 waiting samples (15.1 %;
6.1 % of all worker samples). The largest part is (a): 3,131 of 4,528 (69.2 %; 27.8 % of all worker
samples; ~101 s of the sampled 363.9 s prefill) — the master's one-time serial grouped-MoE workspace
materialization; row rebalancing cannot remove or parallelize that phase. Cross-check: M5-a (timed) left
27.3 % of its prefill wall unattributed by stage times (53.9 s of 197.9 s) — the same one-time phase;
M5-b (re-censused, 380 snapshots, master included) never observed the master in serial code — its idle
split was finished-early GEMM 1,256 (61 % of its 2,048 waiting samples) / boundaries 738. The runs
disagree on the split because the one-time phase landed or was missed differently relative to the
windows; unresolved.

Not measured: a clean uninterrupted timing of the one-time phase (no perf may be installed; its sampled
wall is distorted by the 54 % attach duty); whether the 101 s phase is inflated by the sampler's page
path; throttling within periods; GPU; the real model; AVX2; decode/load. Receipts `ds-3/m6/`.

## Dense kernel candidates (M7)

Question: how much faster can `run_fp32xbf16_skinny_matmul` produce the SAME bytes? Everything below is a
test-only benchmark (`tests/v2/performance/kernels/cpu/gemm/Perf__DSV4DenseSkinnyByteExactCandidates.cpp`,
target `v2_perf_dsv4_dense_skinny_candidates`; long cases are DISABLED_ tests run explicitly; the default
run is the equality set plus the M=882/M=1 32-thread timings, a few minutes). Nothing under `src/`
changed; nothing is selected in production; no engine run was made. Build: test-enabled M4-style configure
(`ds-3/m7/build-m7-tests.sh`), `cpu-fit/build-tests-af788b3b1`, Integration, AVX-512 codegen,
`taskset -c 0-31`; one untimed warm-up call on the same buffers before every timing, best of 5 plus
spread; every timing row shows the REAL byte comparison of the timed kernel's output against production's
(`memcmp`, full output plus guards). All timings under the shared pod timing lock; the numbers below use
FINITE ordinary data.

Negative finding first (found in review): the first data set (1e30-scale operands, kept as the labelled
`OverflowDataCensusSuperseded` test) overflowed EVERY output word — census of the production output on
q_b M=7: 229,376 words, 0 finite, 229,376 inf; memcmp of infinities checks the sign of an overflow, not
rounding or chain order, so its "PASSED" proved nothing and its timings are superseded (1-thread M=6467
prod/C1 also exceeded the 10-minute budget and was dropped from the revision). The current set is
certified: the test censuses the production output and fails unless >= 99 % of the words are finite and
non-zero (measured 100.00 % everywhere); signed zeros, denormals, tiny and large magnitudes and exact
cancellation pairs are kept; scales are activations within +-4 and BF16 weights within +-0.25 (B rounded
through the real `fp32_to_bf16` RNE), so K sums stay finite.

Shape table (real evidence: `ds-3/m5/a-long/perf.json` stage_cpu_detail times + `DeepSeekV4Graph.cpp`
node wiring + the test-model GGUF tensor shapes). Prefill M=6467, effective transpose_B=true,
alpha=1.0f, beta=0.0f, no bias, no row selection on this path (plain `multiply_tensor`):

| call | M | N | K | calls/layer | s/layer | total s | % of 197.93 s prefill |
|---|---|---|---|---|---|---|---|
| `layerN_q_b` (GEMMStage, blk.L.attn_q_b.weight) | 6467 | 32768 | 1024 | 1 (x6) | 3.39-3.86 | 21.01 | 10.6 % |
| `layerN_wo_b` (GEMMStage, blk.L.attn_output_b.weight) | 6467 | 4096 | 8192 | 1 (x6) | 3.34-3.53 | 20.57 | 10.4 % |
| shared expert ffn (gate/up/down, BF16 via fused SwiGLU) | 6467 | 2048/2048/4096 | 4096/4096/2048 | 1 (x6) | 2.57-3.22 (stage) | 16.21 | 8.2 % |
| `layerN_q_a` | 6467 | 1024 | 4096 | 1 (x6) | 0.43-0.59 | 2.95 | 1.5 % |
| `layerN_kv` | 6467 | 512 | 4096 | 1 (x6) | 0.21-0.33 | 1.62 | 0.8 % |
| compressors/indexer (comp_kv, comp_gate, idx_q/kv/gate/w) | 6467 | 64-8192 | 1024-4096 | per layer | small | ~5.6 | 2.8 % |
| `output.weight` (decode head, M=1) | 1 | 129280 | 4096 | 1 | - | - | - |

Largest dense stage NOT in this function: `wo_a` runs the separate `groupedProjection` kernel
(8.33-8.36 s/layer, 50.11 s total = 25.3 %); MoE expert FFN (native quantised) 2.57 s, sparse attention
19.7 s, HC mixes (FP32 oneDNN) ~0.06 s. The two shapes with the largest total time reaching
`run_fp32xbf16_skinny_matmul` are `q_b` and `wo_b` (41.6 s = 21.0 % of the cold prefill wall).

Result table (best of 5, ms; ratio vs production best at the same thread count; every candidate row was
memcmp-verified against production — all "yes"):

| kernel | shape | threads | M | prod | C1 (4x4 scalar) | C2 (16-row gather) | C3 (packed 16-col AVX-512) |
|---|---|---|---|---|---|---|---|
| | q_b | 32 | 6467 | 6709.5 | 7519.2 (0.89x) | 5245.7 (1.28x) | 408.6 (16.4x) |
| | wo_b | 32 | 6467 | 6971.4 | 7161.2 (0.97x) | 5457.0 (1.28x) | 394.9 (17.7x) |
| | q_b | 8 | 6467 | 17518.8 | 20534.9 (0.85x) | 13997.2 (1.25x) | 1156.7 (15.1x) |
| | wo_b | 8 | 6467 | 17569.0 | 20191.1 (0.87x) | 15832.0 (1.11x) | 1107.2 (15.9x) |
| | q_b | 32 | 882 | 968.7 | 1118.0 (0.87x) | 777.6 (1.25x) | 64.6 (15.0x) |
| | wo_b | 32 | 882 | 994.9 | 1066.0 (0.93x) | 796.4 (1.25x) | 63.6 (15.6x) |
| | q_b | 8 | 882 | 2489.3 | 2679.0 (0.93x) | 1892.6 (1.32x) | 157.6 (15.8x) |
| | wo_b | 8 | 882 | 2319.5 | 2657.4 (0.87x) | 1972.9 (1.18x) | 146.1 (15.9x) |
| | q_b | 1 | 882 | 18729.6 | 21807.0 (0.86x) | 15359.1 (1.22x) | 1219.5 (15.4x) |
| | wo_b | 1 | 882 | 18761.5 | 21547.4 (0.87x) | 15935.6 (1.18x) | 1176.1 (16.0x) |
| | q_b | 32 | 1 | 2.447 | 1.083 (2.26x) | 2.647 (0.92x) | 0.158 (15.5x) |
| | wo_b | 32 | 1 | 2.853 | 1.203 (2.37x) | 2.854 (1.00x) | 0.164 (17.4x) |
| | head | 32 | 1 | 40.259 | 17.271 (2.33x) | 40.391 (1.00x) | 5.015 (8.0x) |
| | head | 8 | 1 | 114.8 | 35.8 (3.2x) | 89.9 (1.3x) | 12.9 (8.9x) |

Decode-shape caveat: q_b/wo_b M=1 read 64 MiB of weights, which stays in the last-level cache across
repetitions; only the head M=1 (1.06 GiB weights, 1010 MiB pack) is a memory-realistic one-row figure.

C3 pack time (one pack per weight matrix, separate from kernel time): q_b 3.0 ms, wo_b 3.2 ms at
32 threads; 10.4-10.6 ms at 1 thread; head 13.9 ms (32T) / 25.0 ms (8T) for 1010 MiB; footprint =
N*K*2 bytes, the same size as today's BF16 [N][K] matrix but in a k-major 16-column layout. C2 needs
gathers either way (A rows are K-strided) and is reported at every measured thread count: 0.92-1.32x. C1
(more scalar chains) gains only where production runs ONE chain per thread (M=1: 2.3x), and is slower or
neutral at M >= 882 (0.85-0.97x) at every thread count; the cause is left open — the numbers rule out a
general scalar-ILP win for prefill, while the vector form is the big one (C3 8-17.7x).

Byte equality: the whole reported set is byte-equal to production — both production shapes, M in
{1,2,3,4,5,7,882}, 1/8/32 threads, plus two N-nudged column-tail shapes (N=32767, N=4099) and the decode
head (M=1, 5), memcmp of the full output including row/column tails plus guard words; 0 NOT_EQUAL and the
census 100 % finite non-zero. Why the bytes are equal: every output element keeps ONE FMA chain in
ascending k with the same decode (`simd::bf16_to_fp32` = bits << 16; C3's `vpmovzxwd`+`vpslld` is
bit-identical), the same `completeSkinnyMatmulValue` epilogue, and independent chains never touch each
other, so the compiler is not allowed to reassociate (a single loop-carried dependency per chain; no
fast-math flags) and FMA contraction is explicit (`std::fma`; vector FMA lanes round like scalar FMA).
Test-side bug found while building this (negative finding): my first tail implementation ran production
with the narrowed N directly into the full-matrix C pointer; production then wrote with the tail's row
stride, corrupting rows >= 1 (sign-flipped infinities in the N-nudged shapes). Fixed by running the tail
into a scratch [M x tail] buffer and copying it into the real N-stride layout; the production kernel is
untouched.

End-to-end estimate (not a claim): q_b + wo_b = 41.6 s of the 197.93 s cold prefill wall (21.0 %). With
the measured 32-thread C3 ratios (16.4x, 17.7x) that becomes ~2.4 s, saving ~39 s ~ 20 % of that wall.
The one-time grouped-MoE materialization (M6) and every other stage are untouched, and cold figures on
this pod are additionally confounded by the huge-page first-touch stall in ds-4's
`DEEPSEEK_V4_CPU_WORKSPACE_SETUP.md`; the benchmark's synthetic production times (6.7-7.0 s per shape at
M=6467 vs the engine's 3.86/3.53 s) differ from the engine's, so only the ratio is used.

Not measured / limits: AVX2 and ARM builds; the engine decode/verifier paths; perf counters; the
1-thread M=6467 benchmarks were dropped (they broke the 10-minute budget; superseded figures not
reported); the 8-thread runs show pod-disturbance spread (up to 3.4 s max on q_b M=882, best used).
Receipts `ds-3/m7/`; lock evidence in `prefill-lane/cpu-lock.log` (M7 v2 timing windows exclusive,
05:20:50Z-06:16:59Z, serialized with ds-4's runs by the same lock).

## Production plan for the packed dense CPU kernel (M9b)

One plan for the orchestrator, docs only, approved 2026-12-08. It extends this file; nothing in it is
started, no production code, no dispatch or allocator change, no new benchmark. Every statement below is
either cited to source with file and line or rests on a measurement named here. Where the source does not
answer a question, the answer is "not determined" with what would determine it. The kernel forms below are
called the "packed kernel"; the layout is the M7 C3 layout (k-major, 16-column groups of BF16; the
benchmark code is `Perf__DSV4DenseSkinnyByteExactCandidates.cpp`).

### 1. Call sites that reach `run_fp32xbf16_skinny_matmul` / `run_fp32x16_skinny_matmul`

The two functions: `run_fp32x16_skinny_matmul` is the body (`FloatingPointGemmKernel.h:922`),
`run_fp32xbf16_skinny_matmul` forwards to it with the BF16 decode (`:1022`, `:1035`; decode = bits<<16,
`simd::bf16_to_fp32`). All callers below are FP32-activation x BF16-weight (the `mixed_fp32_activation`
branch of each entry point). Everything here is the 6-layer TEST-model path (`--device cpu:0`,
32 threads); the same functions serve GPU projects only through the CPU-side definitions.

| # | Stage entry (file:line) | Kernel entry point | Matrix (test-model GGUF shape, [N,K]) | transpose/alpha/beta | Role |
|---|---|---|---|---|---|
| 1 | `GEMMStage::execute` `GEMMStage.cpp:1435` (plain `multiply_tensor`) | `multiply_tensor` BF16 mixed branch `FloatingPointGemmKernel.h:4183` | `attn_q_a` [1024,4096], `attn_q_b` [32768,1024], `attn_kv` [512,4096], `attn_output_b` [4096,8192], `attn_compressor_kv/gate` [1024,4096] on the ratio-4 layers (slice: 2,4; real model: 21 layers) / [512,4096] on the other ratio>0 layers (slice: 3,5) — layers with ratio 0 (slice: 0,1) have NO compressor tensors, `DeepSeekV4Config.cpp:200` `if (policy.ratio != 0)` and the tensor table, `indexer.attn_q_b` [8192,1024], `indexer.proj` [64,4096], `indexer_compressor_kv/gate` [256,4096] (all on the same ratio-4 layers) | transpose_B=true, alpha=1.0, beta=0.0, no bias, no row selection on this path (plain prefill) | per-layer dense + compressor + indexer projections (wiring `DeepSeekV4Graph.cpp:861-944`; shapes `DeepSeekV4Config.cpp:197-213` and the model tensor table) |
| 2 | `LMHeadStage::execute` `LMHeadStage.cpp:246` (explicit-dims `multiply_tensor`) | explicit-dims BF16 mixed branch `FloatingPointGemmKernel.h:4421` | `output.weight` [129280,4096] | transpose_B=true, alpha=1.0, beta=0.0, bias passed only for FP32 weights (BF16 branch rejects bias, `:4398`) | LM head; prefill computes only the last row (`lm_m=1` when `seq_len>1` and `compute_all_positions` false, `LMHeadStage.cpp:212-222`); decode M=1 |
| 3 | `SharedExpertFFNStage::execute` `MoEExpertComputeStageOverlay.cpp:765` | `multiply_tensor_with_fused_swiglu` BF16 `:4615` (down) and `multiply_fused_tensor` BF16 mixed `:5088` (gate/up at `:873`) | `ffn_gate_shexp` [2048,4096], `ffn_up_shexp` [2048,4096], `ffn_down_shexp` [4096,2048] | transpose_B=true, alpha=1.0, beta=0.0 | shared expert (one per layer) |
| 4 | grouped verifier rows (MTP-candidate batches; reached only when the verifier/grouped route is active, none of the M1-M8 runs used it — all `--no-mtp`) | `GEMMStage.cpp:1492` → `multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent` `:4644` (BF16 `:4779`); `GEMMStage.cpp:1507` → `multiply_fused_verifier_rows_decode_equivalent` `:5177` (BF16 `:5445`); `LMHeadStage.cpp:315` (same, head); `MoEExpertComputeStageOverlay.cpp:582` (gate/up) and `:610` (SwiGLU down) | same matrices as 1-3, M = runtime grouped rows (M=1 is also a valid verifier extent, `:5200`) | alpha=1.0, beta=0.0 enforced (`GEMMStage.cpp:1464`; `:4669`) | serial-row byte-equality target (part 5) |

Not in scope and NOT reaching these functions on DeepSeek-V4: `wo_a` (groupedProjection,
`CPUDeepSeekV4Kernels.cpp:659`, wired `DeepSeekV4Graph.cpp:1001`), routed-expert gate/up
(`MoEExpertComputeStage.cpp:4828-4834` — on the test model the routed experts are IQ4_NL_4_4
native-quantised (D1) and run `CPUNativeQuantisedGemmKernel`; it would reach the floating skinny kernels
only for FP16/BF16 expert weights, which this model does not have), the HC mixes (FP32 fixed-tree or
oneDNN path, `dotFP32Fixed16LaneRange` `:268`, `usesFixedTreeSkinnyFP32`), and GDN/FusedQKV stages
(other models' wiring, `GDNProjectionStage.cpp`/`FusedQKVGEMMStage.cpp` — not DeepSeek-V4).
`GEMMStage`'s own fused-SwiGLU branch (`GEMMStage.cpp:1408`) is generic machinery: `DeepSeekV4Graph.cpp`
wires no `gate_input` stage, so on this model it is not a caller.

Wall shares BY PHASE — all TEST-model shares, confounded on this pod where cold:
- Prefill (M5 method A, 6,467 tokens, 197.93 s cold wall): q_b 21.01 s (10.6 %), wo_b 20.57 s (10.4 %),
  shared-expert stage 16.21 s (8.2 %), q_a 2.95 s (1.5 %), kv 1.62 s (0.8 %), compressor/indexer family
  ~5.6 s (2.8 %), head stage 0.03 %; the whole GEMM stage_type is 51.34 s = 25.9 % of wall / 35.7 % of
  attributed (`DEEPSEEK_V4_CPU_SHORT_MODEL_PREFILL_ATTRIBUTION.md`; per-stage-name numbers in
  `ds-3/m5/a-long/perf.json`). The two largest = 21.0 % of wall.
- Decode (ds-4's D1 note, 256-token runs): GEMM 29.64 ms/token short (32.9 %) / 30.09 (27.0 %) long;
  LM_HEAD 29.52 (32.8 %) / 29.70 (26.6 %); MOE_SHARED_EXPERT_FFN 9.33 (10.4 %) / 9.34 (8.4 %);
  per token 53 GEMM invocations + 1 head + 6 shared-expert. D1 summarizes the family as the largest:
  "65 % of short decode wall; 87 % of busy worker samples" (census) and "73-85 % of decode" (candidate 1)
  — the stage-table sum of the three stage types is 76.3 % short / 62.3 % long; the three D1 numbers
  differ in inclusion (fixed-tree FP32 members, sampling-only first token) and are quoted as D1 wrote
  them (`DEEPSEEK_V4_CPU_SHORT_MODEL_DECODE_ATTRIBUTION.md`). M=1 shapes per token: q_b 32768x1024 6x,
  wo_b 4096x8192 6x, q_a 1024x4096 6x, kv 512x4096 6x, idx_q 8192x1024 2x, compressor gate/kv ~1.7 ms,
  shared 2048x4096 x2 + 4096x2048 per layer, head 129280x4096 1x.
- Real-model (arithmetic, not measured): D1's 43-layer estimate is 460-620 ms/token at 0.9k-6.5k context;
  on the real model the head falls to <7 % of decode and per-layer dense projections dominate.

Scope beyond DeepSeek-V4 (the six entry points are model-agnostic `ITensorGemm` routes; the packed
kind must be selected PER BINDING, never per function): the STAGES call the kernel (GEMMStage, LMHeadStage,
SharedExpertFFNStage, the fused/verifier entries) and the GRAPHS wire the stages. Verified graph builders
in-tree that wire these stage types (grep over src/v2/models for the stage types; one wiring cite per
builder): DeepSeek-V4's own family — `DeepSeekV4Graph.cpp:810` (GEMMStage::Params) and the DSpark graphs
`DeepSeekV4DSparkCPUProposalGraph.cpp:309`, `DeepSeekV4DSparkCommittedContextGraph.cpp:121`,
`DeepSeekV4DSparkDraftAttentionGraph.cpp:182` (each wraps `DSparkCPUExactProjectionStage` over a
`GEMMStage::Params`), `DeepSeekV4DSparkCUDADraftGraph.cpp:39-50` (`DraftVocabularyStage` derives GEMMStage),
`DeepSeekV4DSparkDraftFFNGraph.cpp:164,:204` (SharedExpertFFNStage). The DSpark graphs are DeepSeek-V4's
own MTP/draft machinery and were NEVER run in M1-M9b (every run used `--no-mtp` and the plain
prefill/decode path), so their bindings are in-family and unmeasured. The qwen family —
`QwenGraphBase.cpp` (LMHead/GEMM stage wiring, e.g. :248-330), `QwenGraphBaseResidual.cpp:613`
(GEMMStage::Params), `QwenStandardGraph.cpp:99,:116` (FusedQKVGEMMStage, which calls
`multiply_fused_tensor` at `FusedQKVGEMMStage.cpp:430`), `Qwen35Graph.cpp:1378` (GDNProjectionStage, which
calls `multiply_fused_tensor` at `GDNProjectionStage.cpp:794,:865`) and :1049/:1736-1739 (GEMMStage
gated-norm wiring), `Qwen35MoEGraph.cpp:2716,:3041` (SharedExpertFFNStage). `qwen3` has no builder wiring
these stage types in-tree (only `Qwen3Schema.h` matches). Which of these bindings are actually BF16 x
FP32, and which byte gates each family runs today: not determined — determine it by enumerating every
family's graph-builder weight types and gate suite before the implementation milestone. The `qwen4exp`
family's retained CPU megakernel stages (`Qwen4ExpGraph.cpp:114-115`) carry their own serial twin of this
arithmetic, `dotFP32xBF16SerialFMA` (`RetainedCPUMegakernelStages.cpp:218-224`, docstring "matching
FloatingPointGemmKernel::run_fp32xbf16_skinny_matmul", used at `:713` and `:826-830`; those stages also
call `multiply_tensor` directly for their exotic floating engines at `:733`). Selection rule (proposal):
the packed kind is declared on the `WeightBinding` (exact canonical name + device, `PreparedWeightStore`
entry key `(binding_id, device)`), and prepared only where the model's prepared path requests it — the
existing `resolveGemmPreparationKind` AUTO precedent selects `FLOATING_POINT` vs `CPU_PACKED` by tensor
type (`KernelFactory.cpp:3026-3060`); the new kind is an additional explicit first-class kind, so every
binding that does not declare it keeps today's floating kernel, byte-identical by construction. Open
question for the owner, NOT decided here: this plan develops a leaf kernel of
`FloatingPointGemmKernel`, while AGENTS.md's persistent-megakernel architecture says new kernel
development goes into per-layer megakernels and that replaced fragmented paths are retired — whether the
packed form becomes the megakernels' dense-projection body (one shared arithmetic body for the megakernel
twin and the standalone leaf, one authority) or stays a standalone leaf form explicitly scoped by the
owner; both are possible and the plan does not choose.

### 2. Ownership of the packed representation

Who builds and owns it (planned): `PreparedWeightStore` (`PreparedWeightStore.h:51`), exactly where every
prepared GEMM already lives: `prepareGemm(binding, memory_owner)` (`PreparedWeightStore.cpp:203-300`)
resolves the final CPU placement through `CPUWeightStoragePlacement::accounted` (`:239-246`) and publishes
the store entry `{binding, ref, owned_handle, memory_owner}` (`:292-299`; entry type `PreparedWeightStore.h:441-465`).
The packed kernel would be a new `GemmPreparationKind` (precedent: `CPU_PACKED` for native-quantised
weights, `KernelFactory.cpp:3028-3049`) produced at preparation time and owned by the store entry's
`owned_handle` (`PreparedWeightStore.h:449`); the C3 benchmark's layout constants are k-major 16-column
groups of BF16 bytes, footprint N*K*2 (identical to today's [N][K]) (`Perf__DSV4DenseSkinnyByteExactCandidates.cpp:340-357,88`).

Admission and release (planned, using the existing typed path only): the packed memory is allocated with
`CPUWeightStoragePlacement::accounted(authority, DeviceId::cpu(), PhysicalMemoryOwner::PrimaryModelWeights, placement).allocate<T>()`
(`CPUWeightStoragePlacement.h:50-93`) → `CPUStorageRoot<T>::allocate` → `CPUStoragePlacement::materialize`
(`CPUStorageRoot.h:86-108`): `claimNewAllocation(allocator, owner, bytes)` lease (`:96`),
`retainAllocationLifetime` (`:102`), exact-node page mapping, NUMA first-touch certification
`prepareExternalReceiveRangeOnNode` before the first producer write (`:104`). Release follows the lease
(`PhysicalMemoryAuthority.h:475` `release`; owner-level ledger `:357-400`, `totalMaterializedNewBytes`
`:394`); the store releases all of it at `releaseAllPreparedState` (`PreparedWeightStore.h:391`,
`PreparedWeightStore.cpp:1149-1151`). No second ledger, no informal shadow (the PMA is the only one —
AGENTS.md maxim 2).

NUMA first touch and sharding: the same placement object as today's final weights — `local()` for the
single-rank CPU pod (all M1-M8 runs), `onNode(member.address.numa_node)` for joint-source overlays
(`PreparedWeightStore.cpp:223-237`); the packed layout is first-touched on the same node as the weights
it replaces. Real 43-layer/multi-rank NUMA sharding: not measured (this pod: memory node 0 only).

Aliasing rules (planned): the packed buffer is the kernel's only weight view, borrowed by the engine the
way the floating kernel borrows `weight_tensor_` today (`FloatingPointGemmKernel.h:3799-3812`; today the
dense kernel uses the ORIGINAL final tensor in place, no second copy — `KernelFactory.cpp:3054-3064`
`createGemm` → `FloatingPointGemmKernel(tensor)`; `PreparedWeightStore.cpp:263` `owned->tensor=binding.tensor`).
No per-call repack, no per-call allocation, no host shadow; the M7 extra-roadmap rule (never count a pack
production would repeat per call as free) is satisfied by construction (one pack per weight family at
prepare time).

Retirement: store entry destruction and `releaseAllPreparedState` (model unload), same lifetime as every
prepared handle today. Coexistence question (whether the original [N][K] BF16 matrix coexists with the
packed one): the plan proposes REPLACE on the CPU-only lane — one execution representation per matrix,
the same discipline the native-quantised packer documents ("one execution representation; source-order
bytes are temporary setup storage", `CPUNativeQuantisedWeightPacker.h:74-100`); the original BF16 tensor
is then retired once no other consumer holds it. Consumers outside the store (weight export, scalar
diagnostics, `exportContiguousFloatingPointWeights`, GPU device entries keyed `(binding_id, device)`,
`PreparedWeightStore.h:463-469`) that would force coexistence: not determined which ones the load keeps;
the implementation milestone must audit them before the replace decision. On a mixed CPU+GPU deployment
the stored entries already coexist per device by design — the plan does NOT propose touching that.

Peak bytes (arithmetic on the model tensor tables, in-scope BF16 matrices only; every in-scope tensor
below is type 30 = BF16 in both models): per main layer q_a 8 + q_b 64 + kv 4 + wo_b 64 + shared
gate/up/down 16+16+16 = 188 MiB; compressor kv+gate 8 MiB on the ratio>0 non-indexer layers (slice:
layers 3,5) or 16 MiB on the ratio-4 indexer layers (slice: 2,4); indexer layers add idx_q 16 +
idx_w 0.5 + idx_comp kv/gate 4 = 20.5 MiB; head 1010 MiB (129280x4096x2). Test-model total =
6x188 + 2x8 + 2x16 + 2x20.5 + 1010 = **2,227 MiB (2.17 GiB)** — layers 0 and 1 have no compressor
tensors, so they are exactly 188 MiB each. Packed footprint is the same (N*K*2), so: replace-mode
steady = 2.17 GiB (identical to today's bytes for these matrices); coexist-mode steady = 4.35 GiB;
sequential per-matrix pack peak (source + packed for one matrix at a time) = 2.17 + max(1010 MiB head)
= 3.16 GiB. 43-layer arithmetic (exact, from the released file's tensor tables read header-only
across the five shards — not scaled from the slice): in-scope layer sum 9,010.5 MiB with the
distribution **188.0 MiB x 2 layers (0,1, no compressor), 196.0 MiB x 20 layers (ratio>0, [512,4096]
compressors), 224.5 MiB x 21 layers (ratio-4 indexer layers: +16 MiB compressor, +16.0 idx_q,
+0.5 idx_w, +4 idx_comp)**; total = 9,010.5 + 1,010.0 = **10,020.5 MiB = 9.79 GiB** (replace mode;
the slice's 2/6 indexer mix is NOT representative — the real model has 21 indexer layers of 43).
Coexist: 19.57 GiB; sequential-pack peak: 10.77 GiB. Both cases: replace = today's bytes for these
matrices (2.17 GiB test / 9.79 GiB at 43 layers), coexist 2x (4.35 / 19.57 GiB), sequential-pack peak
+1.01 GiB. Context: the real model needs ~157 GiB vs ~146 GiB admitted on this pod (D1) — the plan
is memory-neutral in replace mode and +9.79 GiB in coexist mode; not the binding constraint, but the
decision must be stated before admission.

### 3. Cost of packing and the reuse break-even

Measured (M7, one pack per matrix, benchmark): q_b 3.0 ms, wo_b 3.2 ms at 32 threads; 10.4-10.6 ms at
1 thread; head 13.9 ms (32T) / 25.0 ms (8T) for 1010 MiB. That is ~21 GiB/s for the 64 MiB matrices
(64 MiB / 3.0 ms) and ~73 GiB/s for the head at 32 threads (parallelism over 8,080 16-column groups vs
256 for q_b; the pack loop is `#pragma omp for schedule(static)` over groups, `:340-357`).

Total at load (test model): measured 20.1 ms for the three measured matrices; the remaining in-scope
bytes (2,227 - 64 - 64 - 1010 = 1,089 MiB) at the measured ~21 GiB/s → ~51 ms; total ≈ 0.07 s.
That is arithmetic on the measured rate, not a measurement (pack only measured for q_b/wo_b/head).
Context: D3b setup was 74-562 s (advice dropped vs shipped) and the M6 one-time phase is at least
53.9 s of the M5-a wall (that run was unsampled, so the 53.9 s is unattributed wall, not a proven
attribution) or ~101 s in the sampled run (whose wall is stretched by the 54 % attach duty) — so the
pack is negligible at load, but it is a real one-time cost on the model's first load, and it is paid
even if the model is loaded and never used. D3b gives a likely cause for the cold first-touch cost on
this pod (the engine's own `MADV_HUGEPAGE` request under `defrag=madvise`) but did not remeasure this
exact phase.

Reuse break-even (arithmetic on the measured leaf times; pack at the 32-thread load cost):
- q_b: 32T M=6467 saving 6709.5-408.6 = 6,300.9 ms vs pack 3.0 ms → ≈3.1 rows; 8T M=6467
  (16,362.1 ms) → ≈1.2 rows; 32T M=882 (904.1 ms) → ≈2.9 rows; 1T M=882 (17,510.1 ms) → <1 row.
- wo_b: 32T M=6467 (6,576.5 ms) → ≈3.1 rows; 8T (16,461.8) → ≈1.3 rows; 32T M=882 (931.3) → ≈3.0 rows.
- M=1 (cache-hot caveat; 64 MiB stays in LLC across repetitions — the M=1 ratio is NOT a decode promise):
  q_b 2.289 ms saving per invocation vs 3.0 ms pack → 2 invocations; wo_b 2.689 vs 3.2 → 2 invocations.
- head (memory-realistic, 1.01 GiB per token): 32T saving 40.259-5.015 = 35.244 ms vs pack 13.9 ms →
  1 invocation/token; 8T 101.9 vs 25.0 → 1. So the head pays for itself on the FIRST decode token.
- Conclusion: every prefill call with ≥4 rows pays per use for q_b/wo_b; decode pays for the head every
  token and for q_b/wo_b after ~2 tokens (cache-hot lower bound; real decode reads are slower, so the
  break-even is no worse). The remaining engine-level decode question (memory-bound vs latency-bound,
  i.e. how fast the M=1 form reads a cold 64 MiB) is not answered by any leaf figure here; the proposed
  end-to-end milestone (part 6) measures it.

### 4. Kernel dispatch

Current production state: the skinny function has NO ISA-specific path (one scalar C++ body, one chain
per thread, no vectorization — `FloatingPointGemmKernel.h:922-1000`; D1 "no vectorization"); the binary
is compiled for ONE envelope chosen at configure time (cmake/CPUInstructionSet.cmake:56-78: AVX512 or
AVX2 on x86 with `LLAMINAR_COMPILED_WITH_*`, NEON/NEON_DOTPROD/NEON_I8MM on AArch64) and the runtime
level is resolved once (`CPUFeatures.h:167-256`: `ISALevel` Scalar/AVX2/AVX512/NEON/NEONDotProd;
`activeISALevel()`/`resolveCPUISALevel()` with the `LLAMINAR_ISA_LEVEL` diagnostic override and
`isNativeCPUExecutionISAPair` compile/runtime provenance check at `:230`). The only ISALevel-dispatched piece on
this family is the narrow FP32 fixed-tree helper (`:260-310`), which is NOT this BF16 path.

Planned forms (proposal): AVX-512 (16 FP32 lanes per vector step, 4 row accumulators of `__m512`, one
`__m256` load per 16-BF16 group — the measured C3 form, `Perf__DSV4DenseSkinnyByteExactCandidates.cpp:359-410`);
AVX2 (8 lanes, 2x`__m256` per 16-column group, same broadcast scheme); ARM NEON (4 lanes per `fmla`,
4 vector steps per 16-column group; NEON_I8MM is for integer codebooks and is not used for BF16). Each
form is first-class: bound to its `ISALevel`, selected by the same resolved active level, and tested at
that level; NO automatic fallback — a build selects exactly the compiled-for forms and a request for an
unavailable level fails via the provenance pair as it does today (`CPUFeatures.h:230,256`).

One layout or one per ISA (proposal): ONE 16-column k-major layout for all three ISAs. A 16-column group
is exactly one AVX-512 vector step, two AVX2 m256 steps and four NEON 128-bit steps, so the layout is
ISA-independent and the store needs one packing form and one footprint; a per-ISA layout (8 or 4 columns)
would buy nothing (same bytes, two pack forms) and double the pack surface. Not determined: whether the
AVX2/NEON forms reach the measured speed-up factor (nothing measured outside AVX-512); and whether a
wider 4-row x 16-col tile with multiple row tiles in flight (the C3 benchmark's `kRowTile=4`) is optimal
for AVX2/NEON (no measurement).

Thread partition and tails: production partitions `#pragma omp for collapse(2) schedule(static)` over
(4-row tile, output column) (`FloatingPointGemmKernel.h:962`; `OMP_WORKSHARE_REGION` `OpenMPUtils.h:247`);
the C3 measured form partitions the same way over (4-row tile, 16-column group) with the row tail
`min()` inside the tile (`Perf__DSV4DenseSkinnyByteExactCandidates.cpp:371-396`) and the column tail
N%16 executed through the production function into a scratch [M x tail] and copied (`:403-410`).
Production decision: the column tail must be allocation-free (no per-call scratch — no hot-path
allocation rule); candidates are (a) a persistent bound workspace reserved with the pack, (b) an
in-kernel tail path over the last group's masked lanes, (c) N%16==0-padded groups (rejected candidate:
changes footprint and needs a different pack). Not determined: which tail form, and whether the bounded
workspace admission should live in the store entry or the invocation workspace; the benchmark's scratch
approach is test-only and explicitly not the production answer.

### 5. Exactness contract

Per-output arithmetic (must be preserved bit-for-bit): one independent accumulator per output element;
K walked ascending 0..K-1 inside one loop-carried dependency (`for kk`, `FloatingPointGemmKernel.h:972-984`);
BF16 decode exact (`simd::bf16_to_fp32` = bits<<16, `:1039`; C3 uses `vpmovzxwd`+`vpslld`, bit-identical,
benchmark `:383-385`); epilogue `completeSkinnyMatmulValue` (`:214-233`: `alpha*dot` as one multiply,
bias add separated by an asm barrier, beta as one explicit `std::fma`; alpha=1, beta=0 on all measured
paths and alpha=1/beta=0 is enforced on every grouped verifier entry). The candidate forms keep one chain
per output and change only how many independent chains run per thread; C1/C2/C3 all qualify as
"independent chains side by side", never reassociation (M7 reasoning in the section above).

M=1 decode: production decode reaches the SAME body through GEMMStage/LMHeadStage/SharedExpert with M=1
(D1: one chain per thread; the M=1 benchmark rows including the head are byte-equal — M7 table all "yes").
The packed M=1 form must remain byte-equal (measured for the benchmark; the engine path itself was NOT
rerun — no engine runs in M7/M9b).

Grouped verifier rows vs serial-row byte gates: the verifier entry points
`multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent` (`:4644`, BF16 `:4779`) and
`multiply_fused_verifier_rows_decode_equivalent` (`:5177`, BF16 `:5445`) execute the same per-row K
order with `decode_equivalent=true`; they are "grouped, but not a hidden row replay" (`:4644-4653`).
The gates that certify them: `tests/v2/integration/kernels/cpu/native_quantised/Test__CPUFloatingSkinny.cpp`
("Certify narrow floating verifier projections against serial decode"; `NarrowAndWideRowsAreSerialByteExact`
`:68-150` memcmp grouped-vs-serial for FP32/FP16/BF16, transposed and untransposed; `:42` epilogue test),
the deepseek4 frozen-history engine panel (per M5's proving-test list: the 10-row frozen-history observer
byte-compared to the pinned baseline — `ab/check-exact.sh`), and the engine-level serial-vs-grouped KLD/
parity panels (`scripts/ci/release_accuracy_panels.py`, `tests/v2/integration/parity/AccuracyPanelHistory.h`).
The plan: those gates are rerun UNCHANGED and must pass before the packed kernel is a candidate — M7's
benchmark could not rerun them (no engine run) and CPU MTP was never measured (all runs `--no-mtp`).

ISA and floating-point environment: (1) rounding mode — the engine never changes it on the compute path
(the only `fesetround` is `ImageIO.cpp:170-172`, which sets FE_TONEAREST and restores the saved mode), so
FE_TONEAREST is in force; on ARM the FPCR is the counterpart register: the engine never writes FPCR either
(no source touch), so the FPCR defaults apply — round-to-nearest, FZ=0, DN=0; the plan requires the
implementation to read MXCSR (x86) and FPCR (ARM) once at prepare and assert the default (values at
runtime were never sampled, so "not determined" as an observed fact); (2) flush-to-zero/denormals-are-zero
— no source writes MXCSR or the FTZ/DAZ bits on x86, no source writes FPCR on ARM (grep over src/v2:
none), so the OS/architecture defaults apply; (3) hardware FMA is guaranteed by the build envelope on
x86 — `cmake/CPUInstructionSet.cmake:57-78` compiles both x86 envelopes with `-mfma` (and `-mavx`
`-mavx2`; AVX-512 appends `-mavx512f/bw/dq/vl/vnni`), so vector FMA has one IEEE rounding per FMA,
just like scalar `std::fma`; (4) no fast-math — no -ffast-math/-Ofast/-ffp-contract flags in the build
(`src/v2/CMakeLists.txt:15`; cmake/CPUInstructionSet.cmake sets ISA -m flags only); the GCC default
`-ffp-contract=fast` is noted and is why the epilogue carries explicit asm barriers (`:218-227`) and the
accumulation is an explicit `std::fma` — contraction cannot reorder what the source already writes as
one FMA. The equivalent ARM note: the plan's NEON form widens BF16 by bit shifts (exact, no FP16
conversion) and uses FP32 `fmla` — the same one-rounding-per-FMA property, default FPCR.

Domain of the byte contract — NaN payload bits are OUTSIDE it. The M7 contract proves byte equality on
FINITE data (the certified set, census 100.00 % finite non-zero) and, as the negative control, on
every-word-infinity data (the superseded set: 0 finite, 229,376 inf — the sign of an overflow, which
memcmp does check); NaN INPUTS were never tested. NaN payload and sign bits of an IEEE FMA result
depend on the operand form the compiler picks (132/213/231 NaN propagation, scalar and vector alike),
so "same K order" does NOT imply same NaN payload bits, and the M7 reasoning does not extend to NaN.
The plan therefore states: the packed kernel's byte contract covers finite and infinity inputs with
the same census discipline; NaN-payload bit equality is not claimed, not guaranteed, and would need
a separate NaN-domain specification (which NaN form each ISA must produce) before any claim —
not determined, explicitly out of scope of this plan.

Non-trivial inputs with a census (the M7 round-1 lesson): the certified finite set — activations ±4 with
signed zeros, denormals, tiny/large magnitudes at mixed scales and exact cancellation pairs; BF16 weights
±0.25 through the real `fp32_to_bf16` RNE (`Perf__DSV4DenseSkinnyByteExactCandidates.cpp:157-205`);
the test censuses the PRODUCTION output and FAILS unless ≥99 % finite non-zero (`:515-535`; measured
100.00 %); and the 1e30 set is kept as the labelled `OverflowDataCensusSuperseded` negative test
(`:668-690`: 0 finite, 229,376 inf). Any new production form carries the same census discipline; a test
set that cannot fail proves nothing.

### 6. One proposed milestone: matched Release end-to-end measurement (proposal only)

A future milestone (e.g. M10), separate from leaf timing, after the packed kernel exists. It stays on the
6-layer TEST model (the real model cannot be admitted here, D1: ~157 GiB vs ~146 GiB) and uses the shared
tools' fixed protocol (`ab/ab-run.py` and `ab/check-exact.sh`; every launch counts against the budget).

Arms: A = current production commit, Release build (`build-cpu.sh <worktree> release llaminar2`),
B = the same tree plus the packed kernel selected and nothing else (one commit, A/B differ only in the
kernel path). Same model, `--device cpu:0 --threads 32`, `taskset -c 0-31`, `--no-mtp --no-prefix-cache
--temperature 0 --seed 42`, fresh output dir per run; PerfStats JSON + `LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1`.

Matched and stated THP policy on both arms: read and record `/sys/kernel/mm/transparent_hugepage/enabled`
and `defrag` (and `khugepaged/defrag`) before every comparison. The primary comparisons run BOTH arms
with the engine's `MADV_HUGEPAGE` advice exactly as shipped (the D3b production default). Reason: D3b
measured that the advice alone changes setup 369→74 s and prefill 237→157 s (long) on this pod, so an
advice mismatch between arms would measure the wrong thing; identical advice makes the arms matched, and
the D3b "no-hint" arms are a separate, OPTIONAL sensitivity pair (`ab-run.py` with the shim on both arms)
that the milestone proposes only if the budget allows. Either way the THP state and the advice mode are
stated in the report.

Run count (per `ab-run.py` protocol: 1 warm-up A + 1 warm-up B discarded, then 2 rounds A B B A, every
run under the exclusive timing lock, host state + throttling counters before/after each run):
- P-long (prompt-long 6,467 tokens, `-c 8192`, `-n 1`): metric `timing_ms.prefill`; 6 launches.
- P-short (prompt-short 882, `-c 1024`, `-n 1`): 6 launches.
- D-short (`-c 2048`, `-n 256`): metric `decode_latency_ms.mean`; 6 launches.
Total 18 engine launches, plus the exactness gates first: `ab/check-exact.sh` on the A build and on the
B build (2 launches; ~2 min and ~25 GiB each; check-exact takes the shared lock itself; 10
frozen-history rows byte-compared to the pinned 2026-12-07 baseline) — the plan proposes 20 engine
launches in total and escalates to ds-perf if the budget is set lower.

Startup through retirement (all phases, both arms): setup wall from the engine log (first log timestamp →
"Running 1 benchmark iterations", the D3b phase method), prefill from `result.json`, decode from
`decode_windows`, and retirement = clean process exit (rc 0) with the post-exit host memory evidence
(node-0 MemFree and free 2 MiB blocks reread after exit, plus the run's peak RSS) that the packed store's
`releaseAllPreparedState` released its bytes; a precise in-process PMA counter readout after teardown is
"not determined" (the implementation may add a WeightLifecycleTrace/PerfStats lifetime record; the
milestone does not require new instrumentation).

Verdict rule: `ab-run.py`'s fixed rule — speed-up = median(A)/median(B); B FASTER only if
speed-up > 1 + max(floor 0.10, noise), SLOWER below the reciprocal, else NO MEASURABLE DIFFERENCE;
runs throttled >2 % of wall are flagged and never silently accepted. Exactness gate FIRST: both builds
EXACT on `check-exact.sh` AND the serial-row gates green (Test__CPUFloatingSkinny + frozen-history
panel); if not exact, the timing comparison is void and the report says so. The M7 leaf estimate (~20 % of
the cold prefill wall, q_b+wo_b) and D1's decode shares set the expectation; the milestone decides the
real numbers. Nothing of this milestone is started or measured here.

### 7. Risks and what is not known

- Cold-prefill figures are confounded on this pod (D3b: the engine's `MADV_HUGEPAGE` + `defrag=madvise`
  stalls anonymous first touch: setup 369→74 s, prefill 237→157 s long; advice dropped vs shipped). The
  M7 ~20 % estimate sits on a confounded wall; only leaf ratios are used for the estimate, and the E2E
  proposal matches THP policy on both arms. Recommendations from the note: option A (drop the advice on
  CPU roots) is the owner's decision and is NOT part of this plan.
- M=1 q_b/wo_b benchmark figures are cache-hot (64 MiB fits LLC across repetitions); the 15-17x M=1 ratio
  is not a decode promise. The engine-level decode bound (memory-bound vs latency-bound; the 32-36 GB/s
  measured is one dependent chain per thread with no memory-bandwidth ceiling) is not answered by any
  leaf figure — the proposed end-to-end milestone (part 6) measures it; the head (1010 MiB,
  memory-realistic, 8.0x at 32T) is the one solid one-row figure.
- AVX2 and ARM forms unmeasured (speed-ups not determined; the plan requires each form's own leaf
  qualification and the serial-row gates per ISA/thread-count as M5's proving-test list prescribes).
- One 16-column layout for all ISAs is a proposal, not measured under AVX2/NEON; a per-ISA layout would
  double pack forms at equal bytes and is not preferred.
- The column-tail production form (allocation-free) is not designed; the benchmark's scratch+copy is
  test-only and must not become a per-call allocation.
- Whether the original BF16 tensor can be retired after packing is not determined (consumers outside the
  store: export, diagnostics, per-device entries); coexist-mode costs +2.17 GiB test / +9.79 GiB
  at 43 layers and must be admitted before the decision.
- Grouped verifier / CPU MTP: never measured here (all runs `--no-mtp`); the serial-row gates were not
  rerun by M7; the packed kernel changes only the datapath of the SAME per-row K order, but the proof
  requires the gates, not an argument.
- Packing is a real one-time load cost (~0.07 s estimated, ~20 ms measured for the three big matrices)
  paid even if the model is never used, and warm model reloads (D3b-style setups) re-run it unless the
  store's packed state carries across reloads — cache-across-reloads behavior not determined.
- 43-layer numbers are exact arithmetic on the released file's tensor tables (header only, five
  shards), not a slice scaling: 9,010.5 MiB of layers (188.0 x 2 / 196.0 x 20 / 224.5 x 21) + 1,010 MiB
  head = 9.79 GiB; no real-model run possible on this pod (D1: ~157 GiB vs ~146 GiB admitted).
- C1/C2 negative findings (0.85-1.32x) are published and NOT production candidates.
- The M6 one-time phase (at least 53.9 s of unattributed M5-a wall — that run unsampled; ~101 s in the
  sampled run, whose wall is stretched by the 54 % attach duty; 69.2 % of waits) is untouched by this
  plan and dominates the cold prefill wall more than the kernel even at the measured C3 speed-up; D3b's
  huge-page-advice finding is a likely cause for the cold first-touch cost on this pod but did not
  remeasure this exact phase; the E2E milestone measures both, and the M7 estimate's status is
  "estimate", not "claim".
