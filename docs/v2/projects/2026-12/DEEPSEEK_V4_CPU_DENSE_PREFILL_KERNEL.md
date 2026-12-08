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
repetitions; only the head M=1 (1,010 MiB (0.99 GiB) weights, same 1,010 MiB pack) is a memory-realistic one-row figure.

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
| 1 | `GEMMStage::execute` `GEMMStage.cpp:1435` (plain `multiply_tensor`) | `multiply_tensor` BF16 mixed branch `FloatingPointGemmKernel.h:4183` | `attn_q_a` [1024,4096], `attn_q_b` [32768,1024], `attn_kv` [512,4096], `attn_output_b` [4096,8192], `attn_compressor_kv/gate` [1024,4096] on the ratio-4 layers (slice: 2,4; real model: 21 layers) / [512,4096] on the other ratio>0 layers (slice: 3,5) — layers with ratio 0 (slice: 0,1) have NO compressor tensors, `DeepSeekV4Config.cpp:198` `if (policy.ratio != 0)` (compressor shapes `:200-202`, indexer shapes `:204-206`) and the tensor table, `indexer.attn_q_b` [8192,1024], `indexer.proj` [64,4096], `indexer_compressor_kv/gate` [256,4096] (all on the same ratio-4 layers) | transpose_B=true, alpha=1.0, beta=0.0, no bias, no row selection on this path (plain prefill) | per-layer dense + compressor + indexer projections (wiring `DeepSeekV4Graph.cpp:861-944`; shapes `DeepSeekV4Config.cpp:197-213` and the model tensor table) |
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
wires no `gate_input` stage, so on this model it is not a caller. Groups of these call sites (equivalent
bindings, per-binding traces, dtype/stride and the verdict per group): section 8 (M10 audit).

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
way the floating kernel borrows `weight_tensor_` today (`FloatingPointGemmKernel.h:3674-3684`; today the
dense kernel uses the ORIGINAL final tensor in place, no second copy). The M10 audit (section 8.1)
determined the live form of that: the normal load path materializes ONE anonymous final tensor through
the store's CPU preparation (CPUPreparedWeightStore.inc:22-98) and the kernel RETAINS that same tensor
(`fromFinalCPUStorage`, `FloatingPointGemmKernel.h:3821-3826`, `CPUPreparedWeightWriter.cpp:356`), so the
kernel view and the store entry alias one allocation; the older borrowed form
(`PreparedWeightStore::prepareGemm` → `FloatingPointGemmKernel(tensor)`,
`KernelFactory.cpp:3202-3230/:555`) is a fallback that also aliases the same tensor without a copy.
No per-call repack, no per-call allocation, no host shadow; the M7 extra-roadmap rule (never count a pack
production would repeat per call as free) is satisfied by construction (one pack per weight family at
prepare time).

Retirement: store entry destruction and `releaseAllPreparedState` (model unload), same lifetime as every
prepared handle today. Coexistence question (whether the original [N][K] BF16 matrix coexists with the
packed one): the plan proposes REPLACE on the CPU-only lane — one execution representation per matrix,
the same discipline the native-quantised packer documents ("one execution representation; source-order
bytes are temporary setup storage", `CPUNativeQuantisedWeightPacker.h:74-100`); the original BF16 tensor
is then retired once no other consumer holds it. The M10 audit (section 8.2-8.3) resolved the open
consumer question for the CPU-only lane: no in-tree original-layout reader exists for the dense BF16
bindings other than the kernel itself (every `exportContiguousFloatingPointWeights` caller is a
GPU-lowering, expert-slot, qwen-family or qwen4exp-retained path), and the one cross-graph reader (the
DSpark CPU proposal graph reusing the head) reads through the same prepared kernel, so packing is
transparent to it — the only remnant is the export-interface semantics, an OWNER decision (section 8.6,
B1). On a mixed CPU+GPU deployment the stored entries already coexist per device by design — the plan
does NOT propose touching that (direction (b): no forced repack or release of other devices' weights).

Peak bytes (arithmetic on the model tensor tables, in-scope BF16 matrices only; every in-scope tensor
below is type 30 = BF16 in both models): per main layer q_a 8 + q_b 64 + kv 4 + wo_b 64 + shared
gate/up/down 16+16+16 = 188 MiB; compressor kv+gate 8 MiB on the ratio>0 non-indexer layers (slice:
layers 3,5) or 16 MiB on the ratio-4 indexer layers (slice: 2,4); indexer layers add idx_q 16 +
idx_w 0.5 + idx_comp kv/gate 4 = 20.5 MiB; head 1010 MiB (129280x4096x2). Test-model total =
6x188 + 2x8 + 2x16 + 2x20.5 + 1010 = **2,227 MiB (2.17 GiB)** — layers 0 and 1 have no compressor
tensors, so they are exactly 188 MiB each. Packed footprint is the same (N*K*2), so: replace-mode
steady = 2.17 GiB (identical to today's bytes for these matrices); coexist-mode steady = 4.35 GiB;
per-matrix pack peak while the source [N][K] is still live (coexist mode, or a pack-by-whole-matrix
copy) = 2.17 + max(1010 MiB head) = 3.16 GiB. The M10 audit (section 8.6, B6) refines the replace
mode: the pack is a direct per-element scatter into the final packed tensor (the analogue of the
writer's `destinationIndex`, `CPUPreparedWeightWriter.cpp:182-184`), so two quantities are kept
separate: (1) the **final resident PACK PAYLOAD** (= the packed tensor, same N*K*2 bytes):
2,227 MiB = 2.17 GiB on the test model, 10,020.5 MiB = 9.79 GiB on the real model; (2) the
loading **TRANSACTION PEAK** = the pack payload PLUS the source windows the load admits while
packing (the file-backed windows the load admits — `ModelLoader.cpp:2146-2152`
  (`readNativeWeightSourceWindow`, the window read), `:928-929` (mmap policy: demand-paged, NUMA
  node); a multi-row window must start at column 0 and span the full stripe width,
  `CPUPreparedWeightWriter.cpp:186-196,:195`, while a single-row window may be a partial-width
  column range; the loader's bounded window/staging budget in
bytes: NOT DETERMINED — no source line states its value). The pack PAYLOAD is below both old
  figures (2.17 < 3.16 GiB, 9.79 < 10.77 GiB); the TRANSACTION PEAK relative to them is NOT
  DETERMINED. The 3.16/10.77 GiB figures now apply only to
the rejected pack-by-copy variant and to coexist mode. 43-layer arithmetic (exact, from the released
file's tensor tables read header-only
across the five shards — not scaled from the slice): in-scope layer sum 9,010.5 MiB with the
distribution **188.0 MiB x 2 layers (0,1, no compressor), 196.0 MiB x 20 layers (ratio>0, [512,4096]
compressors), 224.5 MiB x 21 layers (ratio-4 indexer layers: +16 MiB compressor, +16.0 idx_q,
+0.5 idx_w, +4 idx_comp)**; total = 9,010.5 + 1,010.0 = **10,020.5 MiB = 9.79 GiB** (replace mode;
the slice's 2/6 indexer mix is NOT representative — the real model has 21 indexer layers of 43).
Coexist: 19.57 GiB; per-matrix peak holding both source and packed copies: 10.77 GiB (in replace
mode the TRANSACTION PEAK stays the resident 9.79 GiB pack payload plus the admitted source-window
budget, section 8.6 B6). Both
cases: replace = today's bytes for these
matrices (2.17 GiB test / 9.79 GiB at 43 layers), coexist 2x (4.35 / 19.57 GiB), sequential-pack peak
+1,010 MiB (0.99 GiB). Context: the real model needs ~157 GiB vs ~146 GiB admitted on this pod (D1) — the plan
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
- head (memory-realistic, 1,010 MiB (0.99 GiB) per token): 32T saving 40.259-5.015 = 35.244 ms vs pack 13.9 ms →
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
in-kernel tail path over the last group's masked lanes, (c) ceil-to-16 packed groups whose slots
beyond N are zero-filled, used with full-width loads and masked/scalar stores limited to the real
lanes — the M10 audit (section 8.5) examined the options against the callers' row strides and
recommended (c) as ONE layout for all ISAs with zero per-call allocation and no second form; the
M7 benchmark's scratch approach is test-only and explicitly not the production answer. Not
determined: the exact store/declaration of the per-binding packed kind beyond the AUTO precedent
(selection per binding, section 8); whether a bounded workspace variant is still needed for
the grouped-verifier rows (MTP path, never measured — decisions B2/B3 in section 8.6).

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
- The column-tail production form is designed by the M10 audit (section 8.5): ceil-to-16 packed
groups with zero-filled slots, full-width loads, masked/scalar stores to the real N stride — no
per-call allocation, no second layout; the benchmark's scratch+copy is test-only and must not
become a per-call allocation (it is no longer the proposed answer).
- Whether the original BF16 tensor can be retired after packing is resolved for the CPU-only lane by
the M10 audit (section 8.2-8.3): no original-layout reader of the dense BF16 bindings besides the
kernel itself; the export-view semantics remain an OWNER decision (section 8.6, B1), and coexist-mode
still costs +2.17 GiB test / +9.79 GiB at 43 layers if any binder is ever left unpacked alongside.
- The head is reused by the DSpark CPU proposal graph (section 8.2 G3) and the grouped verifier rows
share the same bindings: both paths never ran (MTP off in all runs), so packed head/verifier usage
stays default-OFF under MTP until their own gates exist (section 8.6, B2/B3).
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

### 8. Consumer and binding audit (M10) — source audit at commit a24ccda00d767297a7c39c25a77b87141d6d709f

(M10, docs only. Method: source reading only, no run, no benchmark, no model read; every statement
below is a file:line citation or an arithmetic on the already-published M9b tensor-table figures.
Orchestrator's directions, binding and NOT re-opened: (a) ONE shared ordered arithmetic body callable
by the actual prepared stage and by the applicable retained kernels — not a second production
dispatcher, not a wholesale megakernel rewrite, first integration on explicitly VERIFIED bindings,
unrelated Qwen/speculative paths not migrated just because they share a stage type; (b) replacement
per eligible CPU binding ONLY when the last original-layout reader/owner and the lifetime prove it
safe — no unconditional duplicate of about 9.79 GiB, no forced repack or release of other devices'
weights.)

#### 8.1 The load-to-kernel chain (one chain, two preparation entries)

For every dense BF16 GEMM binding of the 6-layer test model the live load path is:

1. `WeightManager` plan loop materializes every CPU requirement
   (`WeightManager.cpp:2500-2526`, `materializeCPURequirement` `:2030`); for dense floating bindings it
   reaches `prepareCPUWeightSource` (`:1911`) → `PreparedWeightStore::beginCPUPreparation`
   (`CPUPreparedWeightStore.inc:22-54`, placement resolved `CPUWeightStoragePlacement::accounted(memory,
   device, owner, placement)` `:50`) → `CPUPreparedWeightWriter` creates the single final allocation:
   BF16 case `placement.allocate<uint16_t>(elements)` → `BF16Tensor` (`CPUPreparedWeightWriter.cpp:163`;
   shape `[final_rows, final_columns]` `:151-160`), filled from GGUF source windows
   (`readDirect` `:331-342` via `loader_.readNativeWeightSourceWindow`, `ModelLoader.cpp:2146-2152`;
   source pages are file-backed — mmap demand-paged or read-fd windows
   (`ModelLoader.cpp:928-929`, the mmap demand-paged NUMA policy) — never the execution bytes).
2. `finish()` publishes `result.final_tensor` and `FloatingPointGemmKernel::fromFinalCPUStorage(final_tensor,
   BackendNative, operand)` (`CPUPreparedWeightWriter.cpp:355-357`): the RetainedFinal constructor keeps
   the SAME tensor (`weight_tensor_lifetime_` alias, `FloatingPointGemmKernel.h:3674-3684`, `weight_tensor_`
   view `:3680`) and validates it is a live owning CPU matrix, not a view/mmap/mapped root
   (`:3630-3660`).
3. `finishCPUPreparation` publishes the store entry: `binding.tensor_owner=result.final_tensor`,
   `binding.tensor=...get()`, kind `FLOATING_POINT` because `canReleaseSourceWeightTensor()` is false for
   RetainedFinal (`CPUPreparedWeightStore.inc:68`, `:87-91`; `FloatingPointGemmKernel.h:3952-3959`), `publishGemmEntry` `:97`.
4. The graph wires `GEMMStage::Params{.B=weight->tensor, .n=shape[0], .k=shape[1], .prepared_ref=...,
   .prepared_store=...}` (`DeepSeekV4Graph.cpp:806-828` gemm helper; preparedRefForGraphWeight resolves
   the load-published ref); the stage resolves `gemmKernel(ref)` once and caches it
   (`GEMMStage.cpp:104-131`, `:552`; `PreparedWeightStore::gemmKernel` `:659-669` returns
   `handle->prepared_weights->kernel`).

A second, fallback preparation entry exists: `WeightManager::prepareWeightsForDevice`
(`WeightManager.cpp:4014`) iterates frozen bindings and calls `store->prepareGemm(binding, owner)` only
when the store has no published ref (`:4130-4142`); that path (`PreparedWeightStore::prepareGemm`
`:218-301` → `KernelFactory::prepareGemmHandleLocal` `:3202-3230` → `createPreparedKernelForDevice`
`:3026-3086` → `createGemm` `:491-617`, floating CPU branch `FloatingPointGemmKernel(tensor)` `:555`,
BorrowedSource ctor
`FloatingPointGemmKernel.h:3778-3790`) borrows an already-materialized tensor instead of retaining it.
Both paths end in one store entry whose `binding.tensor_owner` is the lifetime root; both are ALIASES,
neither copies the bytes. The packing integration must sit at the single store preparation boundary
(step 2/3), so both paths are covered by one implementation.

Sharding on the audited lane: every M1-M9b run was one CPU rank, TP=1, PP=1 on memory node 0, so each
binding is the complete source matrix (no TP slice); the requirement-level CPU TP projection exists
(`projectCPUDenseTPRequirement`, `WeightManager.cpp:2519`) and joint-source/NUMA placement is preserved
(`PreparedWeightStore.cpp:223-237`), but no CPU TP (or multi-NUMA) receipt exists — the packed form is
only defined for the TP=1 whole-matrix binding (B4).

#### 8.2-a. `exportContiguousFloatingPointWeights` — full in-tree classification (43 sites outside the CPU kernel class)

`grep -rn exportContiguousFloatingPointWeights src/v2` (all extensions) gives 43 hits outside
`FloatingPointGemmKernel.h`; each is classified below by what bindings it can receive, on which
lane/device it runs, and whether it can see a G1a-G4 binding on the CPU-only lane (the M1-M9b
deployment) or on a mixed CUDA+CPU lane:

| # | Site (file:line) | Can receive (group) | Lane / device | Sees G1a-G4? CPU-only | Mixed CUDA+CPU | Reason |
|---|---|---|---|---|---|---|
| 1 | `tensors/TensorKernels.h:1003` | (interface declaration, not a reader) | — | no | no | virtual on `ITensorKernel` |
| 2 | `kernels/cuda/gemm/CUDAFloatingPointGemmKernel.cpp:221` | own GPU weight bytes | CUDA kernel impl | no | no | GPU class implementation, reads its own device bytes |
| 3 | `kernels/rocm/gemm/ROCmFloatingPointGemmKernel.cpp:216` | own GPU weight bytes | ROCm kernel impl | no | no | same |
| 4-5 | `kernels/rocm/gemm/ROCmQuantisedGemmKernel.cpp:1906,:3649` | own GPU quant bytes | ROCm kernel impl | no | no | same |
| 6 | `compute_stages/stages/deepseek4/DeepSeekV4DecodeOutputLowering.cpp:223` | wo_b-type dense binding of the same CUDA device | CUDA lowering (guarded `HAVE_CUDA`; requires "original cold CUDA worker", `:206-210`) | no | no | resolves `b_.prepared_ref` on the CUDA device (`:214`); cannot hold the CPU device's entry |
| 7 | `stages/deepseek4/DeepSeekV4DecodeIngressLowering.cpp:587` | same (CUDA device entry) | CUDA lowering | no | no | same |
| 8 | `stages/deepseek4/DeepSeekV4PostAttentionLowering.cpp:124` | same (CUDA device entry) | CUDA lowering | no | no | same |
| 9-11 | `models/deepseek4/DeepSeekV4DSparkCUDAQKVWave.cpp:92`, `DeepSeekV4DSparkCUDAMarkovStage.cpp:192`, `DeepSeekV4DSparkCUDADraftPost.cpp:125` | DSpark CUDA draft bindings (G6) | CUDA | no | no | draft-model CUDA engines |
| 12 | `execution/moe/MoEExpertWeightService.cpp:224` | routed-expert engines (per-expert) | CPU+GPU expert service | no | no | expert bindings only; this model IQ4 → native export branch |
| 13 | `execution/moe/MoEOverlayParticipantResidency.cpp:379` | routed-expert engines | CPU+GPU expert overlay | no | no | same |
| 14-15 | `execution/moe/MoEOverlayPhysicalResidencyFabric.cpp:1338,:1627` | routed-expert engines | CPU+GPU overlay fabric | no | no | same |
| 16 | `execution/moe/MoEOverlayPreparedWeightSource.cpp:200` | routed-expert engines | CPU+GPU prepared expert source | no | no | same |
| 17 | `execution/moe/CpuExpertSlotPool.cpp:388` | routed-expert engines | CPU expert slot pool | no | no | same |
| 18-22 | `execution/moe/DeviceMoEExpertDescriptorBuilder.h:128,:259,:316-318` (5 sites) | G4-style shared expert triple, but only as the GPU entry's own engines | GPU descriptor build | no | no | called from GPU grouped-decode descriptor paths (`MoEExpertComputeStageOverlay.cpp~:303`), which resolve per-device GPU refs; the CPU device keeps its own separate entry |
| 23-24 | `loaders/ExpertGemmRegistry.cpp:217,:265` | routed-expert engines | CPU+GPU registry | no | no | expert bindings only |
| 25 | `stages/MoEIntermediateShardROCmPrefillHCFFNStage.inc:66` | expert/HC engines of the ROCm lane | ROCm | no | no | ROCm-only stage |
| 26 | `models/qwen35moe/Qwen35MoEGraphInternal.h:2030` | routed-expert projection triples (transfer-slot directory) | CPU source -> GPU transfer slots | no | no | expert triples; native branch on this model (`:2043-2062`) |
| 27-28 | `stages/GDNProjectionStage.cpp:103,:106` | qwen-family GDN dense bindings | CPU+GPU (other models) | no | no | qwen GDN only; not DeepSeek-V4 |
| 29 | `stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.cpp:852` | qwen4exp HC bindings | CPU+GPU (other model) | no | no | qwen4exp only |
| 30-31 | `execution/diagnostics/PreparedGDNIsolationAdapter.h:111,:313` | qwen GDN bindings (diagnostics) | diagnostics, other model | no | no | qwen GDN only |
| 32 | `stages/qwen4exp/RetainedCPUMegakernelStages.cpp:539` | qwen4exp bindings (G8) | CPU retained megakernel | no | no | qwen4exp bindings only; this is the retained view that keeps ITS bindings undeclared |
| 33-40 | `stages/qwen4exp/Retained{CUDA,ROCm}*` stages (`RetainedCUDAGDNStage.cpp:315`, `RetainedCUDAQSAAttentionStage.cpp:126`, `RetainedGDNPreAttentionStage.cpp:335`, `RetainedROCmPrefillGDNStage.cpp:115,:621`, `RetainedROCmPrefillQSAStage.cpp:126,:177`, `RetainedROCmQSAAttentionStage.cpp:128`) | qwen4exp bindings | CUDA/ROCm retained stages | no | no | other backends, other model |
| 41-43 | `stages/qwen4exp/Qwen4ExpPersistentHCReadStage.inc:521,:694,:706` | qwen4exp HC read/injection bindings (requires CUDA/ROCm, `:52`) | CUDA/ROCm only | no | no | qwen4exp; GPU backends only |

Verdict from the table: on the CPU-only lane NO site can receive a G1a-G4 binding (every caller is a
GPU/ROCm kernel or lowering, the routed-expert machinery, a qwen-family/qwen4exp path, or the
interface/implementation surface of another backend). On a mixed CUDA+CPU lane the same holds for
the CPU device's packed entry: the only CPU-lane callers would be qwen-family stages operating on
their own bindings, and the mixed-lane GPU paths resolve per-device refs (the store keeps
`(binding_id, device)` entries, `PreparedWeightStore.h:478-491`), so a CPU packed engine is never
handed to a GPU lowering. The remaining interface question is therefore only "what must a packed
kernel's export do if it is ever called" (blocker B1), and the per-group ELIGIBLE verdicts below
rest on this table plus the direct-reader audit (8.2-b).

#### 8.2-b. Direct readers of the published tensor and the kernel's other raw-view accessors

The graph passes the raw pointer (`GEMMStage::Params{.B=weight->tensor,...}`, `DeepSeekV4Graph.cpp:816-822`)
and the store publishes `binding.tensor`/`tensor_owner` (`CPUPreparedWeightStore.inc:68`). Audited
direct uses of that tensor in the three stage classes:

- `GEMMStage`: `params_.B` is used only for pointer-identity checks
  (`GEMMStage.cpp:363,:417,:452,:590,:681,:776`), `native_type()` checks
  (`:267,:277,:337-338,:356,:418,:469,:523`), one `[N,K]` shape contract check guarded by the
  M-invariant-fixed-order policy (`:371-376`; that policy is not the audited CPU lane's — the
  default is `PrefillProjectionArithmetic::Ordinary`, `GEMMStage.h:193`), and one
  `dynamic_cast<const TensorBase*>` (`:525`). **No byte read of B anywhere in the file** (no
  `->data()`/`raw_data()`/`typed_data()` on B — grep); bytes are read only inside the resolved kernel.
- `LMHeadStage`: `lm_head_weight` is read for `native_type()` (`LMHeadStage.cpp:64`), shape
  (`:195`) and `toBufferTensorType` (`:428`) — no byte read outside the kernel.
- `SharedExpertFFNStage` (overlay): `gate_w/up_w/down_w` are used for null/pointer checks
  (`MoEExpertComputeStageOverlay.cpp:202,:223-227`), `dtype_name()` logs
  (`:330-334,:408-412`) and pointer mixing in the capture signature (`:116`) — no byte read
  outside the kernels; the graph builder reads only `rows()` (`Qwen35MoEGraph.cpp:3079`).
- Other raw-view accessors of `FloatingPointGemmKernel`:
  `exportContiguousFloatingPointWeights` (view; classified in 8.2-a),
  `exportRetiredCPUFloatingPointStorage` (mutable byte span — its only caller is expert-slot
  recycling for floating ROUTED experts, `MoEOverlayPhysicalResidencyFabricInternal.h:3430`,
  not G1a-G4), `retainedFinalWeightTensor` (shared_ptr accessor; no external caller),
  `packedWeightBytes`/`owned_weight_bytes` (size only), `get_n`/`get_k` (shape),
  `weights_converted`/`canReleaseSourceWeightTensor` (bool).
- The one cross-graph consumer on the DSpark CPU lane holds the head as a LIFETIME PIN only
  (`DraftIngress` ctor `DeepSeekV4DSparkCPUProposalGraph.cpp:62-65`; its `execute` reads only
  ids/positions `:75-85`); the DSpark target-head projection goes through the same prepared
  kernel (`:307-311`). The DSpark confidence matrix is a raw-byte reader
  (`DraftPublication` `require(confidenceWeight_.raw_data())`, `:146`) — a G6 binding, not G1a-G4.

So: on the audited stages NO reader touches B's bytes — the readers use B for pointer identity,
dtype, shape and one (M-invariant path) shape contract, and that is exactly the list of sites a
packed binding affects: `GEMMStage.cpp:363,:417,:452,:590,:681,:776` (identity/device),
`:267,:277,:337-338,:356,:418,:469,:523` (dtype), `:371-376` (M-invariant `[N,K]` shape contract),
`:525` (dynamic_cast); `LMHeadStage.cpp:64,:195,:428`; the overlay's `:202,:223-227,:330-334,
:408-412` and signature `:116`; and the graph-time shape reads (`DeepSeekV4Graph.cpp:816-817`
`.n/.k` from `weight->tensor->shape()`, `Qwen35MoEGraph.cpp:3079` `rows()`). It is NOT a finding
that a packed binding can keep "the same BF16 [N][K] tensor with packed bytes": that would be the
informal misleading state AGENTS.md maxims 2 and 3 forbid (one authority per byte; invalid states
unrepresentable), it is not even constructible when N is not a multiple of 16 (the packed extent
`ceil(N/16)*16*K*2` differs from `N*K*2`, so `size_bytes()` lies for the trailing group), and it
would hand a wrong-layout tensor to any type-trusting reader — including the TransferEngine
device-storage sites that today take `*binding.tensor` (`DeepSeekV4DecodeOutputLowering.cpp:213,:216`,
`DeepSeekV4DecodeIngressLowering.cpp:296-298`, `CapturedTransferChannel.cpp:760,:798,:845`). The
typed representation of the packed binding is therefore its OWN design question — blocker B8.

#### 8.2 Distinct paths (groups), per-group trace, bytes, aliasing, dtype/stride, gates

**G1a — per-layer dense attention projections (BF16)**: `attn_q_a` [1024,4096], `attn_q_b`
[32768,1024], `attn_kv` [512,4096], `attn_output_b` [4096,8192] — one binding per layer, each wired to
exactly one `GEMMStage` (`DeepSeekV4Graph.cpp:842` q_a, `:846` q_b, `:851` kv, `:1004` wo_b;
source names from the graph config binder, `DeepSeekV4GraphConfigBuilder.cpp`). Readers of each binding:
the stage's own kernel (`multiply_tensor` plain, `GEMMStage.cpp:1435`; grouped-verifier rows
`:1492/:1507` use the same kernel with `beginVerifierDecodeEquivalentScope`/`request_rows`, same
weight view). No other in-tree CPU reader of the byte content: the export-interface readers are
classified site-by-site in 8.2-a (GPU/ROCm lowerings, routed-expert machinery, qwen-family and
qwen4exp paths only — none can receive a G1a binding), and the stage classes' direct uses of
`params_.B`/weight tensors are shape/type/pointer-only (8.2-b). The `originalOutputSlice` API
explicitly rejects floating weights (`PreparedWeightStore.cpp:645-658`).

Bytes (each layer): q_a 8 MiB + q_b 64 + kv 4 + wo_b 64 = 140 MiB, steady = final tensor
(N*K*2, one anonymous allocation per binding, `CPUPreparedWeightWriter.cpp:163`); kernel view, store
handle and export view all alias that ONE allocation (no second copy; the only copies in the codebase
are DetachedCopy expert engines, `FloatingPointGemmKernel.h:3860-3900`, which G1a never uses).
Dtype/stride: BF16 [N][K] row-major, row stride K, contiguous (validated final storage, plus
`effectiveTransposeBForWeight` `GEMMStage.cpp:194-226` returns transpose_B=true when shape==[n,k]).
Gates: kernel-level `Test__CPUFloatingSkinny.cpp:68-150` (FP32/FP16/BF16, serial-vs-grouped memcmp,
M=2..31 × N 1..129 × K 0/17/128 — NOT the model shapes; M=1 exercised only as the serial side per
row); M7 benchmark (q_b/wo_b byte-exact at model shapes M=6467/882/1 with the finite census and the
1e30 all-inf control — `Perf__DSV4DenseSkinnyByteExactCandidates.cpp`); engine-level frozen-history
panel/`check-exact.sh` (10 panel rows, prefill+decode) and KLD panels
(`scripts/ci/deepseek4_frozen_panel.py`, `scripts/ci/release_accuracy_panels.py`, M9b part 6). Gaps:
leaf-level byte equality for q_a [1024,4096]/kv [512,4096] shapes was NOT in the M7 kShapes set.

**G1b — compressor kv/gate (BF16, ratio>0 layers only)**: [512,4096] on plain ratio>0 layers,
[1024,4096] on ratio-4 layers (slice 3,5 vs 2,4; NONE on ratio-0 layers 0,1 — `DeepSeekV4Config.cpp:198`
guards `DeepSeekV4Graph.cpp:893` `if (policy.ratio != 0)`). Two bindings per such layer
(`:901-902` comp_kv/comp_gate); each to one GEMMStage. Same chain/aliasing/dtype/gates as G1a; engine-level
panel covers them as part of the model, leaf-level shapes not in the M7 set. Verdict: eligible per
binding, but per-binding ONLY — ratio-0 layers have no such binding at all.

**G2 — indexer dense projections (BF16, ratio-4 layers only)**: `indexer.attn_q_b` [8192,1024],
`indexer.proj` [64,4096], `indexer_compressor_kv/gate` [256,4096]
(`DeepSeekV4Graph.cpp:927-933`); each to one GEMMStage; same chain/aliasing/dtype; 20.5 MiB per
indexer layer. Gates same as G1a (panel covers; leaf-level shapes not in the M7 set; N=64/256/8192 all
N%16==0). Verdict: eligible (shape-class identical; small N uses the same 16-column groups with few
groups).

**G3 — output head (BF16)**: `output.weight` [129280,4096], one `PreparedWeightRef` at
`WeightRole::LMHead`, wired `LMHeadStage` (`LMHeadStage.cpp:212-222` lm_m, `:246` ordinary
`multiply_tensor`, `:315` grouped verifier rows — same kernel/weight). This binding is SHARED WITH A
SECOND GRAPH: the DSpark CPU proposal graph takes the target model's head (`DeepSeekV4DSparkCPUProposalGraph.cpp:274-275`
`original(G::TargetOutput, WeightRole::LMHead)` — validates the store binding, same tensor_owner/type)
and projects with it (`:333-338`); so the head has two graph consumers on the CPU when DSpark/MTP is
enabled. Bytes: 1,010 MiB one allocation (aliases as G1a). It is a SEPARATE tensor from
`token_embd.weight` on this model (head is a `Source` requirement, not TiedAlias, because the model
has `output.weight`, `InferenceRunnerFactory.cpp:2135-2150`; the TiedAlias branch `:2154-2166` applies
only to models without it). Gates: engine-level panel/check-exact (M=1 decode head is the panel row
path), M7 head rows byte-equal at M=1 (benchmark head shape; memory-realistic). Verdict: eligible on
the CPU-only lane; the DSpark consumer reads the same kernel (packed-transparent) but its own
exactness evidence has never run (MTP off in every M1-M9b run) — see blocker B2.

**G4 — shared expert gate/up/down (BF16)**: `ffn_gate_shexp` [2048,4096], `ffn_up_shexp`
[2048,4096], `ffn_down_shexp` [4096,2048] per layer (`DeepSeekV4GraphConfigBuilder.cpp:81-83`); wired
on the CPU lane by the inherited `Qwen35MoEGraph` shared-expert builder
(`Qwen35MoEGraph.cpp:3041-3062` — `SharedExpertFFNStage::Params` with three prepared refs; the stage
resolves and caches the three engines `MoEExpertComputeStageOverlay.cpp:235-264`). Readers: gate/up
kernels (`multiply_fused_tensor` `:873`; grouped verifier `:582`), down kernel
(`multiply_tensor_with_fused_swiglu` `:765`; verifier `:610`). No other CPU reader; GPU descriptor
export (`MoEExpertComputeStageOverlay.cpp:279-330` `DeviceMoEExpertDescriptorBuilder.h:128,:259,
:316-318`) is GPU-side only. 48 MiB/layer, one allocation per binding (aliases, no copies). Gates:
engine-level panel (shared expert in the model path); leaf-level shapes NOT in the M7 kShapes set.
Verdict: eligible per binding; leaf-level byte coverage must be added for these shapes before packing.

**G5 — routed experts (IQ4_NL)**: NOT a floating path (this model's routed experts are
native-quantised, `CPUNativeQuantisedGemmKernel`; the floating expert branch
`MoEExpertComputeStage.cpp:4828-4834` handles FP16/BF16 expert weights only). Out of scope; the
packed BF16 form is never selected on these bindings (their prepared kind stays native).

**G6 — DSpark draft/Markov bindings (MTP only)**: `MarkovInput`/`MarkovOutput`
(`DeepSeekV4DSparkCPUProposalGraph.cpp:276`, projected `:333-338`) and the draft FFN shared-expert
bindings (`DeepSeekV4DSparkDraftFFNGraph.cpp:164,:181,:204`), plus the DSpark confidence matrix
(raw-byte reader, `:146`). Same store/GEMMStage machinery
(`:307-311`) but they belong to the DSpark draft model; never run in M1-M9b (all runs `--no-mtp`).
Their dtypes/shapes and per-binding gates: NOT DETERMINED — the reason is that their dtype is a
property of the DSpark model FILES, which are not on this host (only the 6-layer main-model slice
and its receipts are present); it would be determined by reading a DSpark GGUF header (read-only)
or its graph-config binder on a host that has one. Per
direction (a) they are speculative and stay out of the first integration.

**G7 — qwen-family builders (model-agnostic stages)**: `QwenGraphBase.cpp`, `QwenGraphBaseResidual.cpp:613`,
`QwenStandardGraph.cpp:99,:116`, `Qwen35Graph.cpp:1049,:1378,:1736-1739`, `Qwen35MoEGraph.cpp:2716,:3041`
wire the same stage types. Per direction (a): NOT migrated. Which of their bindings are BF16 x FP32
and which byte gates each runs: NOT DETERMINED (would be determined by enumerating each bonder's
weight types and gate suite). They keep the FLOATING_POINT kind (no declaration) — byte-identical by
construction.

**G8 — retained CPU megakernel twins (qwen4exp)**: `Qwen4ExpGraph.cpp:114-115` selects
`RetainedCPUMegakernelStages`; its `CPUProjectionHandle::bindFromGEMMParams` (`:536-560`) resolves the
store kernel per stage and `resolvePreparedFloatingView` (`:532-535`) takes `fp_weight_data` as a RAW
VIEW of the engine's original-layout bytes via `exportContiguousFloatingPointWeights`; the megakernel
then runs its own `dotFP32xBF16SerialFMA` (`:218-224`; used `:713`, `:826-830`) over that view
(`col*K` strides — [N][K] layout assumed), falling back to `engine->multiply_tensor` (`:733`) for
non-BF16/exotic entries. This is the retained kernel direction (a) names: the ONE shared ordered
arithmetic body is exactly this K-chain (identical to the production skinny K chain,
`FloatingPointGemmKernel.h:972-984`); the megakernel's LAYOUT view stays original-layout because
qwen4exp bindings will not declare the packed kind. Sharing the BODY is layout-independent; sharing
the LAYOUT is not required for the first integration.

Existing byte gates for that body: `tests/v2/cmake/V2RetainedCPUMegakernelTests.cmake` registers
`V2_Unit_RetainedCPUMegakernelReplay` plus per-ISA
`V2_Integration_RetainedCPUMegakernelReplay_<isa>` (ProductionTestPreflight, DeviceFree, NO_MODELS)
and the grouped-strip replay; `tests/v2/unit/execution/qwen4exp/Test__RetainedCPUMegakernelReplay.cpp`
has 18 tests, byte-exact (`memcmp`) against scalar oracles across FP16/BF16/FP32 for
`dot_gpu_aligned_expert_one_row` (M=1, BF16 at `:230-238`), MoE all-codebook replays, shared expert,
GDN slice, clamp and tails. It does NOT name `dotFP32xBF16SerialFMA` or `runFloatGemvInTeam`
(grep over tests/v2: zero hits), and the suite is model-free (`NO_MODELS`), so the megakernel's OWN
float-projection rows (`:713`, `:826-830`) are not covered by a named or a model-driven byte test —
not determined whether some other stage-level test reaches them transitively. Consequence for the
slice (8.4): the body refactor is NOT included unless a dedicated byte test is added with it.

#### 8.3 Verdicts

| Group | Bindings (members) | Verdict | Determining reader / gate |
|---|---|---|---|
| G1a | q_a, q_b, kv, wo_b (per layer) | **ELIGIBLE** (CPU-only lane) | no original-layout reader besides the kernel itself; M7+panel gates exist |
| G1b | compressor kv/gate (ratio>0 layers) | **ELIGIBLE** per binding (ratio-0 layers have none) | same; panel coverage |
| G2 | indexer q_b, proj, idx_comp kv/gate (ratio-4 layers) | **ELIGIBLE** (small N) | same; leaf shapes not in M7 set — add to slice tests |
| G3 | output.weight | **ELIGIBLE** with condition | DSpark CPU proposal graph reuses the binding (same kernel); its own gates never run — B2 |
| G4 | shared gate/up/down | **ELIGIBLE** per binding | leaf shapes not in M7 set — add to slice tests |
| G5 | routed experts | NOT A FLOATING PATH | IQ4_NL native; floating branch unreachable for this model |
| G6 | DSpark Markov/draft | NOT DETERMINED | dtypes/gates need enumeration; speculative, out of slice |
| G7 | qwen-family | NOT MIGRATED (per direction a) | weight types/gates not enumerated (would determine eligibility) |
| G8 | qwen4exp retained | BODY SHARED, LAYOUT NOT PACKED | the megakernel's raw layout view via export |

No group NEEDS BOTH LAYOUTS on the CPU-only lane: every original-layout reader of G1a-G4 is either
the kernel itself (replaced), the store's internal checks (no raw reads, 8.2-b), or an export/raw-view
caller classified in 8.2-a/8.2-b as GPU/ROCm, routed-expert, qwen-family or qwen4exp-only (none can
receive a G1a-G4 engine). The one cross-graph reader (DSpark on the head) reads the
SAME kernel, so packing is transparent to it — but its own evidence is the open item B2. These
verdicts are about LAYOUT COEXISTENCE (original [N][K] bytes vs packed bytes); the TYPED
REPRESENTATION of a packed binding is a separate design question (B8) and is not decided here.

#### 8.4 The smallest real integration slice

- **Binding**: `attn_q_b` (one layer of one binding; [32768,1024] BF16, N%16==0, M7-covered shape,
  the largest M5 share 10.6 %).
- **Stage**: `GEMMStage` ordinary `execute` path only (`GEMMStage.cpp:1435`), both prefill M>1 and
  M=1 decode for that binding — the two phases are the same stage/body (row counts differ).
- **Gates**: (1) leaf: M7-style byte equality of the packed form vs production on q_b at M=6467/882/1
  with the finite census + all-inf control (M7 method, `Perf__DSV4DenseSkinnyByteExactCandidates.cpp`);
  (2) leaf: `Test__CPUFloatingSkinny` serial-row and epilogue tests UNCHANGED; (3) engine: the
  10-row frozen-history byte baseline (`ab/check-exact.sh` on the 6-layer TEST model vs the pinned
  baseline) — the only certified engine-level byte gate that exists for this test model; (4) the
  existing serial-vs-grouped verifier gates are NOT part of the slice (MTP disabled). NOT in the
  slice: the release KLD/parity panels (`scripts/ci/release_accuracy_panels.py`,
  `tests/v2/integration/parity/AccuracyPanelHistory.h`) are certified for the REAL model on GPU
  topologies and cannot run on this pod/test model — list them as a GAP of the slice (no
  test-model certified KLD panel exists); chunk-invariance is NOT applicable on a plain CPU
  placement — M3 recorded that no arm published verified `chunk_geometry` (failure receipts; all
  three ran the same unsegmented 6,467-row CPU prefill despite the requested caps), and per the
  diagnostic's own rule arms with the same submitted geometry are not a comparison
  (`DEEPSEEK_V4_CPU_SHORT_MODEL_BASELINE.md:238-253`).
- **Untouched**: every other binding (no declaration → FLOATING_POINT, byte-identical by construction);
  the other stage types (LMHeadStage, SharedExpertFFNStage stay unmodified); the verifier/grouped rows
  in this stage (activated only by MTP — the slice runs `--no-mtp`); DSpark/qwen/qwen4exp graphs; the
  export interface; the store's publish contract (the packed kind is an ADDITIONAL explicit
  `GemmPreparationKind` declared on the binding, resolved like the AUTO precedent
  `KernelFactory.cpp:3026-3060`); no GPU path. NOT untouched — part of the slice's design question:
  the packed binding's TYPED tensor representation (B8): the slice must pick the representation and
  with it the set of 8.2-b reader sites that change, so "everything else untouched" holds only for
  the non-packed bindings and for the stage classes' kernel-side byte paths.
- **Why smallest**: one binding keeps the per-binding selection provable (one declaration), the pack
  path one matrix at load, the packed kernel one shape class, and every other group byte-identical.
- **Shared body (direction a)**: the ONE ordered K-chain function (the per-output
  `acc=fma(a[kk], bf16_to_fp32(b[kk]), acc)` loop) as a single named inline used by the packed
  form's per-lane chain AND by `dotFP32xBF16SerialFMA` (`RetainedCPUMegakernelStages.cpp:218-224`)
  — a byte-neutral refactor (identical expression, same K order, same BF16 decode). Whether it
  belongs in the slice is decided by the audit's gate inventory (8.2 G8): the retained suite
  (`Test__RetainedCPUMegakernelReplay.cpp`, `V2RetainedCPUMegakernelTests.cmake`) does NOT cover
  `dotFP32xBF16SerialFMA`/`runFloatGemvInTeam` and is model-free (`NO_MODELS`), so the refactor has
  no existing byte gate — it is therefore NOT part of the smallest slice; the slice defines the
  packed form's per-lane chain as the body's first user only (inside the packed kernel), and the
  retained-megakernel adoption of the shared function is a separate follow-up that must land with a
  NEW direct byte test for the body (deterministic finite/overflow data at model K widths vs the
  current function).

#### 8.5 Allocation-free column-tail strategy (N not a multiple of 16)

Caller row strides (all readers): A rows contiguous K (`FloatingPointGemmKernel.h:4286`
`row_offset=...*k`; GEMMStage passes arena rows, `activation_row_offset`), B rows contiguous K
(`[N][K]` validated final storage), C rows contiguous N (`C[m][n]` per caller buffer; e.g.
`LMHeadStage` logits row stride = vocab_size). The packed form therefore has exactly ONE ragged
boundary: the last 16-column group of N; C must never be written past its real N (a padded write
would corrupt the next row's first columns or overrun the last row).

Options examined: (i) production-function tail into a scratch [M x tail] then copy — the M7
benchmark's method (`Perf__DSV4DenseSkinnyByteExactCandidates.cpp:401-410,:450-459`): per-invocation
heap allocation, REJECTED for production (and the CPU floating kernel currently ignores workspace,
`FloatingPointGemmKernel.h:4008` `(void)workspace` — there is no bound workspace contract to
tie); (ii) persistent bound workspace reserved with the pack: possible but requires a NEW workspace
contract on the CPU floating kernel and leaves the tail on a second path — not chosen; (iii)
masked/scalar in-kernel tail over the last group's lanes: works, but forces per-lane masked loads
for the last group under AVX2/NEON (group-format divergence); (iv) ceil-to-16 packed groups with
zero-filled slots (the pack reads only the real source columns; slots beyond N are 0) + full-width
loads every group + masked (AVX-512 `maskstore`/scalar) or scalar-lane (AVX2/NEON: fixed 16-float
stack tile) stores limited to the real lanes — RECOMMENDED; (v) padded C (buffer N rounded to 16):
REJECTED — changes every caller's row stride; (vi) per-ISA layouts: rejected (same bytes, two forms).

Recommended (iv): one layout, one pack form for all ISAs; the last group's arithmetic on slots
beyond N is dead (never stored; the lanes are independent chains, so no other lane observes it), so
the byte contract holds on the valid lanes by construction, and the M7 `kTailShapes` (32767/4099)
cases become production-representative checks of the packed tail WITHOUT any scratch. Note on the
dead lanes: they still execute the same FMAs (w=0), so with a finite activation they contribute 0
and raise no exception, but an infinity in an activation would give 0 x inf = NaN in the dead lane
and can set the sticky invalid/overflow floating-point status flags. Grep over src/v2 for reads of
those flags (`fetestexcept`/`fegetenv`/`fegetexcept`/`_mm_getcsr`/FPCR reads): none reads the sticky
exception state — the only floating-point control reads are the AArch64 FPCR profile reads for the
FMLAL leaf (`FloatingPointGemmKernel.h:128-132`, `:1866`), which inspect FZ/FZ16/RMode bits, not
sticky flags. So no production code observes the dead lanes' status effects; the packed kernel must
nonetheless keep dead lanes out of any stored output (masked/scalar stores) and remains within the
certified finite/infinity domain of part 5 (NaN payload bits are outside the contract).
Cost: pack size +≤15 columns x K x 2 B per matrix (q_b 30 KiB, wo_b 240 KiB, head 120 KiB —
≤0.19 % of the smallest member, and 0 on every test-model binding since all N%16==0), ≤1 extra
16-column group iteration per 4-row tile (≤+6.25 % of group-loop work when ragged, 0 when aligned;
the last group is one iteration of the same collapsed loop), and ≤15 scalar stores per 4-row tile
(only for the ragged last group).

#### 8.6 Blockers and decisions still needed

- **B8 (OWNER decision)** — the typed representation of a packed binding. NOT decided here; the
audit only names the options and their consequences:
  - (i) a distinct typed owner for the packed storage, with `binding.tensor` absent/null for
    packed bindings (the store entry holds the packed owner; the listed identity/dtype/shape
    readers take their facts from the binding or the resolved kernel instead): changes every site
    in the 8.2-b list that dereferences `binding.tensor`/`params_.B` — GEMMStage's identity
    (`:363,:417,:452,:590,:681,:776`), dtype (`:267,:277,:337-338,:356,:418,:469,:523`), M-invariant
    shape contract (`:371-376`) and cast (`:525`); LMHeadStage (`:64,:195,:428`); the overlay
    (`:202,:223-227,:330-334,:408-412,:116`); the graph-time `.n/.k` reads
    (`DeepSeekV4Graph.cpp:816-817`, `Qwen35MoEGraph.cpp:3079`); the TransferEngine sites become
    provably unreachable for packed bindings (no tensor to pass) and need no change.
  - (ii) a distinct tensor type or layout tag (e.g. a `PackedBF16` kind checked by readers): the
    same reader list must check the tag before trusting shape/dtype/contiguity, and every
    type-dispatching creation site (`KernelFactory` create/`resolveGemmPreparationKind`, the
    graph's `preparedRefForGraphWeight`) must carry the tag.
  - REJECTED: "same BF16 `[N][K]` tensor type, packed bytes" — for the two reasons stated in 8.2-b
    (AGENTS.md maxims 2 and 3; `size_bytes()` mismatch for N%16 != 0), and because it would feed a
    wrong-layout tensor to the type-trusting readers and TransferEngine device-storage sites
    listed above.

- **B1 (OWNER decision)** — export semantics under packing: `exportContiguousFloatingPointWeights`
  returns a raw VIEW of the live bytes (`FloatingPointGemmKernel.h:3899-3910`); a packed kernel cannot
  return a [N][K] view without a second buffer. The audit found NO CPU-lane caller for G1a-G4 (all
  in-tree callers are GPU-lowering/DSpark (`DeepSeekV4Graph.cpp:1034,:1049`), expert-slot
  (`CpuExpertSlotPool.cpp:388`), qwen-family (`GDNProjectionStage.cpp:103-106`,
  `Qwen4ExpHyperconnectionBuilder.cpp:852`) or qwen4exp (`RetainedCPUMegakernelStages.cpp:539`) paths).
  Decision: packed bindings fail a hard guard if export is requested (recommended) vs. kept
  original-adjacent for export-only (the 9.79 GiB duplicate direction (b) forbids).
- **B2 (OWNER decision)** — head shared with the DSpark CPU proposal graph
  (`DeepSeekV4DSparkCPUProposalGraph.cpp:274-275,:333-338`): same kernel → packed-transparent, but the
  DSpark path's byte gates never ran (all M1-M9b runs `--no-mtp`). Decision: packed head allowed only
  while MTP/DSpark is off (simplest: the packed kind is declared by a runtime switch that the MTP
  path forbids), or gate the DSpark path first.
- **B3** — grouped verifier rows on G1a-G4 use the same bindings (`GEMMStage.cpp:1492,:1507`),
  `LMHeadStage.cpp:315`, `MoEExpertComputeStageOverlay.cpp:582,:610`): the grouped path's byte gates
  were never executed on CPU (no MTP run). Same decision shape as B2 (default OFF under MTP).
- **B4** — `createGemmSlicedLocal` (`KernelFactory.cpp:3243-3299`) returns only a
  native-quantised kernel; CPU TP row-sliced FLOATING GEMM has no factory path. Whether planning can
  admit CPU dense TP: NOT DETERMINED (determinable from `AutomaticPlanningStartup` admissions + any
  TP>1 CPU receipt; none exists in M1-M8, all runs TP=1). A packed row-slice view is therefore also
  not designed; the slice is TP=1 only.
- **B5** — the L2 fallback preparation entry (`PreparedWeightStore::prepareGemm` BorrowedSource
  kernel, `KernelFactory.cpp:3202-3230`): the packing integration must apply at BOTH preparation
  boundaries (L1 writer `CPUPreparedWeightStore.inc:22-98`, L2 `PreparedWeightStore.cpp:218-301`) so
  that a binding can never be prepared unpacked through one path and packed through the other; a
  per-binding declaration consumed only at the store boundary guarantees this.
- **B6** — pack order vs source windows (re-derived): the loader's BF16 windows follow the writer
  rule — a multi-row window must start at column 0 and span the full stripe width
  (`CPUPreparedWeightWriter.cpp:186-196`, `:195`), while a single-row
  window may be a partial-width column range; nothing constrains a window to
a multiple of 16 rows), so the pack cannot assume aligned windows. The pack is therefore a direct
  PER-ELEMENT SCATTER into the final packed tensor, the exact analogue of the writer's
  `destinationIndex` (`:182-184`): each source element `(row, col)` maps to packed slot
  `((row/16)*K + col)*16 + (row%16)` regardless of window alignment — no 16-row alignment, no
  window scratch, no whole-matrix [N][K] staging. Two quantities are stated separately: the final
  resident PACK PAYLOAD (the final packed tensor, N*K*2 bytes: 2,227 MiB = 2.17 GiB test,
  10,020.5 MiB = 9.79 GiB real) and the loading TRANSACTION PEAK (the pack payload plus the
  source windows the load admits while packing — the file-backed windows admitted by
  the load (`ModelLoader.cpp:2146-2152`, `readNativeWeightSourceWindow`, the window read;
  `:928-929`, mmap demand-paged NUMA policy; a multi-row window must start at column 0 and span
  the full stripe width, `CPUPreparedWeightWriter.cpp:186-196,:195`, while a single-row window
  may be a partial-width column range; the loader's window/staging budget IN BYTES: NOT
  DETERMINED — no source line states its value). The pack PAYLOAD is below the old figures
  (2.17 < 3.16 GiB, 9.79 < 10.77 GiB); the TRANSACTION PEAK relative to them is NOT DETERMINED.
  The old 3.16/10.77 GiB figures now apply only
to the rejected pack-by-whole-matrix-copy variant and to coexist mode. Who zero-fills the padded
  slots of the last group when N is not a multiple of 16: the PACK itself — the scatter writes only
  the rows it has, so the pack must zero `N%16` slots of the last group before/after scattering
  (one extra `memset` of ≤15xKx2 bytes at prepare time; this is part of the pack, NOT a per-call
  operation).
- **B7** — the megakernel-rule open question (AGENTS.md persistent-megakernel vs a standalone leaf)
  remains an OWNER question stated in part 1; direction (a) narrows the architecture answer to "one
  shared body, one authority" but does NOT decide the leaf-vs-megakernel placement — the audit only
  confirms the body is the shared seam (8.2 G8) and does not decide it either.

### 9. M11: attempted, not delivered

Milestone M11 (a test-only byte contract extending the M7 harness, same source file) was
attempted and is NOT DELIVERED. The attempt was closed as not delivered under the orchestrator's
launch rule (an invalid final launch closes the attempt; no further launch). The attempted test code
and all receipts stay host-local under `~/ds-perf-findings/prefill-lane/ds-3/m11/`
(`attempted-Perf__DSV4DenseSkinnyByteExactCandidates.cpp`, its patch
`attempted-test-file.patch`, `RECEIPTS.txt`, the launch logs and evidence records).

Launches (all recorded; builds: 2 — attempt 1 was a compile error in a test fixture, fixed;
attempt 2 built the target clean):

1. `08:02:41Z` — rc 125, **0 tests executed**: the launch omitted
   `LLAMINAR_MPI_PROCESS_IDENTITY=proc-directory` (the M7 receipts' convention), so the binary's
   MPI session-ownership handshake aborted before any test ran. Not a test failure.
2. `08:05:03Z` — rc 0, **0 tests executed**: the `--gtest_filter='-*Timing*'` argument carried
   literal single quotes (the command was built as one string and word-split), so the filter
   matched no test. Not a test failure.
3. `08:06:23Z` (the approved final launch, correct environment, filter as one argv) — `exit 134`
   (SIGABRT): of the seven selected tests, four passed (`ByteEqualityFullTestSet`,
   `OverflowDataCensusSuperseded`, `M11PackedTailByteEquality`, `M11ShapeAndEpilogueFamilies`);
   two failed BEFORE ANY comparison ran (`M11RetainedCPUMegakernelBF16AgainstProductionSkinny` —
   its fixture prepared a `PreparedWeightStore` without an admitted `PhysicalMemoryAuthority`
   (`PreparedWeightStore.cpp:251` threw); `M11SharedExpertSwiGLUEpilogue` — its workspace
   allocation requested memory node 1, which this pod's cpuset does not allow
   (`CPUBackend.cpp:194`, `DeviceWorkspaceManager.cpp:1424`)), and `M11SpecialValuesObservational`
   aborted: the allocator detected heap corruption (`malloc(): invalid size (unsorted)`); the
   origin and the time of the corruption are UNKNOWN.

CONSEQUENCE: no arithmetic, tail-safety or parity qualification follows from that process,
including for the cases that printed "equal" within it. The retained-implementation comparison
(the milestone's first priority, `dotFP32xBF16SerialFMA` through the retained CPU megakernel)
produced NO evidence. The historical M7 run and its results are not relabelled or changed by
this. If M11 is revisited: a new decision is required, fixture ownership reviewed before any
build, and memory-safety diagnostics first; nothing is authorized now (no further launch, build,
sanitizer job, replacement goal or production change).
