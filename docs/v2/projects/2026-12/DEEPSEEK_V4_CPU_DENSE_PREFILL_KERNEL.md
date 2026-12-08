# CPU dense prefill on the 6-layer DeepSeek-V4 TEST model

TEST MODEL CAVEAT: everything below is measured on `cpu-fit/short-model/dsv4-real-first6.gguf`,
a TEST model (first 6 real layers plus the real embedding and head of DeepSeek-V4, cut from the
release file by the host-local slicer). Its logits and timings are NOT the released model's;
nothing here is real-model performance. This is the roadmap-2 note (M7 extends it); single measurements here are good to ~10 %.

## Idle worker time (M6)

M5 found workers idle in 16.7 % of samples during prefill of the 6,467-token prompt and did
not sample the master. What were they waiting for?

Conditions (fixed, recorded; `ds-3/m6/engine/`): M5 build `cpu-fit/build-release-d98b63db1`, long
prompt `ds-3/m2/prompt-long.txt` (6,467 tokens), `--device cpu:0 --threads 32`, `taskset -c
0-31`, one profiling run NEVER timed; before it: governor `performance`, cpu0 3.94 GHz,
`/proc/cpuinfo` 2,100-3,922 MHz, quota 32 cores; gdb from `/mnt/agent/tools/envs/llaminar/bin`
attached to the compute rank (35 threads; launcher and MPI guardian had 1 thread, excluded);
363 snapshots at a 1.0 s fixed cadence covering 1.4 s-363.4 s of the 363.9 s prefill; one run
at a time; peak RSS 36.5 GiB (60 GiB guard never fired).

Classification (all 363 snapshots incl. the master; 11,253 worker samples = 363 x 31;
`engine/census.json`):

| Idle share split (waiting workers) | samples | share of waits | of all worker |
|---|---|---|---|
| (a) master in serial code | 3,131 | 69.2 % | 27.8 % |
| (b) workers finished early, kernel still running | 683 | 15.1 % | 6.1 % |
| (c) other: region boundaries, nobody running | 714 | 15.8 % | 6.3 % |
| total waiting | 4,528 | 100 % | 40.2 % |
| workers busy in a kernel | 6,725 | - | 59.8 % |

(a) by function (101 of 363 master samples; one contiguous phase at the start of prefill,
banner +1.4 s to +101.4 s): `CPUStoragePlacement::materialize<float>` 89, `materialize<Q8_1Block>`
12 (`src/v2/memory/CPUStorageRoot.h:86`), from the `CPUGroupedMoEStorageBacking` ctor
(`src/v2/memory/CPUGroupedMoEStorageBacking.cpp:15`, eight FP32/Q8_1 roots), via `DeviceWorkspaceManager::allocateSerialFamily`
(`DeviceWorkspaceManager.cpp:732`), `WorkspaceAllocator::allocateForGraphFamily`
(`WorkspaceAllocator.cpp:1316`), `ensureDeviceWorkspaceAllocated`
(`DeviceGraphOrchestratorRebalance.cpp:1333`), first forward `executeCacheMiss`
(`ForwardExecutionEngine.cpp:1345`). In all 101 samples all 31 workers wait at the libgomp team
barrier (3,131/3,131) for the master's one-time serial materialization of the full 6,467-row
grouped-MoE workspace.

(b) by current loop: `run_fp32xbf16_skinny_matmul` 672 (`FloatingPointGemmKernel.h:1022`; task
loops 474/512/595/627/753), `sparseAttention` 7 (`CPUDeepSeekV4Kernels.cpp:595`), a forTasks
region 4 - at the region-end barrier while the kernel still runs (master region-kernel samples:
dense GEMM 108, groupedProjection 80, sparseAttention 7, groupedMXFP4 3).

(c) 714 samples: master at a region barrier (`region-wait` 64 master samples), no kernel
running - stage-to-stage exchange time.

Throttling (pod cpu.stat; the cgroup is the pod scope, shared with the session's other
processes): `nr_periods` +5,685; `nr_throttled` +1,029;
`throttled_time` +26.02 s (20.33 s in the compute phase - 7.7 % of its wall; 1.53 s in the
materialize phase; rest during load/teardown). Throttling happened, but a throttled cgroup
pauses all threads together: it cannot create the one-sided worker-waiting and is not the cause
of (a).

Sampler overhead: median attach 0.459 s (mean 0.538, p10 0.425, p90 0.581, max 4.96); total
attach wall 195.4 s vs the 363.9 s prefill (53.7 %); median run between stops 0.534 s. No-op
control (32-thread balanced static loop, known answer "all busy"): 167/167 OK, 99.42 % busy,
master in region 166/167, median attach 0.082 s - the cadence does not fabricate idle. With
this attach duty all shares are estimates; phase ordering and classification stand.

PerfStats omp domain as a second source: `ds-3/m5/a-long/perf.json` has 315 `omp` records -
`openmp_team_forks_stage` (per stage; tags `stage`/`stage_type`/`index`,
`attribution=retained_or_standalone_fork_count`; value = fork count) and
`openmp_team_forks_decode_step` (per cached decode step). Every record is `kind=counter` with
`total_ns/total_ms/avg_us/min_us/max_us = 0` (`src/v2/utils/OpenMPTeamForkEvidence.h:39-41,
86-97, 101-116`; gated on `LLAMINAR_PERF_STATS_CPU_STAGE_TIMING=1` + `omp` family + CPU). They
carry no times, no busy/idle/barrier counts - only fork counters - so no second source.

Does the M5 proposal address the largest part? NO. It rebalances the static row partition in
`run_fp32xbf16_skinny_matmul` - exactly shape (b): 683 of 4,528 waiting samples (15.1 %; 6.1 %
of all worker samples). The largest part is (a): 3,131 of 4,528 (69.2 %; 27.8 % of all worker
samples; ~101 s of the sampled 363.9 s prefill), workers waiting for the master's one-time
serial grouped-MoE workspace materialization at the start of the first prefill; row rebalancing
cannot remove or parallelize that phase. Cross-checks:
M5-a (timed) left 27.3 % of its prefill wall unattributed by stage times (53.9 s of 197.9 s)
- the same one-time phase; M5-b (re-censused here, 380 snapshots, master included) never
observed the master in serial code - its idle split was finished-early GEMM 1,256 (61 % of its
2,048 waiting samples) / boundaries 738 - so the runs disagree on the split because the
one-time phase landed or was missed differently relative to the windows; unresolved.

Not measured: a clean uninterrupted timing of the one-time phase (no perf may be installed; its
sampled wall is distorted by the 54 % attach duty); whether the 101 s phase is inflated by the
sampler's page path; throttling within periods; GPU; the real model; AVX2; decode/load.

Receipts: `ds-3/m6/{control,engine}/` (valid) and three `engine-*` dirs (defective, kept);
`analyze-m6.py`, `run-m6*.sh`, `omp_control.c`.

## Dense kernel candidates (M7)

Question: how much faster can `run_fp32xbf16_skinny_matmul` produce the SAME bytes?
Everything below is a test-only benchmark (`tests/v2/performance/kernels/cpu/gemm/Perf__DSV4DenseSkinnyByteExactCandidates.cpp`,
target `v2_perf_dsv4_dense_skinny_candidates`; long cases are DISABLED_ tests run explicitly, the
default run is the equality set plus the M=882/M=1 32-thread timings, a few minutes). Nothing under
`src/` changed; nothing is selected in production; no engine run was made. Build: test-enabled M4-style
configure (`ds-3/m7/build-m7-tests.sh`), `cpu-fit/build-tests-af788b3b1`, Integration, AVX-512 codegen,
`taskset -c 0-31`; one untimed warm-up call on the same buffers before every timing, best of 5 plus
spread; every timing row shows the REAL byte comparison of the timed kernel's output against
production's (`memcmp`, full output plus guards). All timings under the shared pod timing lock after
ds-perf's `CPU FREE`; the numbers in this section use FINITE ordinary data.

Negative finding first (found in review): the first data set (1e30-scale operands, kept as the labelled
`OverflowDataCensusSuperseded` test) overflowed EVERY output word - census of the production output on
q_b M=7: 229,376 words, 0 finite, 229,376 inf; memcmp of infinities checks the sign of an overflow,
not rounding or chain order, so its "PASSED" proved nothing and its timings are superseded (1-thread
M=6467 prod/C1 also exceeded the 10-minute budget by construction and was dropped from this revision).
The current set is certified: the test censuses the production output and fails unless >= 99 % of the
words are finite and non-zero; measured 100.00 % everywhere (signed zeros, denormals, tiny and large
magnitudes and exact cancellation pairs are kept, scales are activations within +-4 and BF16 weights
within +-0.25, so K sums stay finite).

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

Result table (best of 5, ms; ratio vs production best at the same thread count; every candidate row
was memcmp-verified against production - all "yes"):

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
gathers either way (A rows are K-strided; a 16-column B would be equally strided) and is reported at
every measured thread count: 0.92-1.32x, i.e. gathers pay a little at best here. C1 (more scalar
chains) gains only where production runs ONE chain per thread (M=1: 2.3x), and is slower or neutral
at M >= 882 (0.85-0.97x) at every thread count; the cause is left open here - the numbers rule out a
general scalar-ILP win for prefill, while the vector form is the big one (C3 8-17.7x).

Byte equality: the whole reported set is byte-equal to production - both production shapes, M in
{1,2,3,4,5,7,882}, 1/8/32 threads, plus two N-nudged column-tail shapes (N=32767, N=4099) and the
decode head (M=1, 5), memcmp of the full output including row/column tails plus guard words; the run
printed 0 NOT_EQUAL and the census 100 % finite non-zero. Why the bytes are equal: every output
element keeps ONE FMA chain in ascending k with the same decode (`simd::bf16_to_fp32` = bits << 16;
C3's `vpmovzxwd`+`vpslld` is bit-identical), the same `completeSkinnyMatmulValue` epilogue, and
independent chains never touch each other, so the compiler is not allowed to reassociate (a single
loop-carried dependency per chain; no fast-math flags) and FMA contraction is explicit (`std::fma`;
vector FMA lanes round like scalar FMA). Test-side bug found while building this (negative finding):
my first tail implementation ran production with the narrowed N directly into the full-matrix C
pointer; production then wrote with the tail's row stride, corrupting rows >= 1 (sign-flipped
infinities in the N-nudged shapes). Fixed in the test by running the tail into a scratch [M x tail]
buffer and copying it into the real N-stride layout; the production kernel is untouched.

What a production C3 would need: the k-major 16-column layout owned by `PreparedWeightStore` (packed
once per weight family at prepare time; ~3-25 ms per matrix here, parallelizable), an AVX-512 kernel
selected for BF16 weights with FP32 activations, AVX2 and ARM counterparts, and the existing
serial-row byte-equality gates (decode M=1 and grouped verifier) rerun - M=1 is byte-equal here and
the K order is unchanged, but the engine decode/verifier paths were not rerun (no engine runs this
milestone). Callers sharing the function: GEMMStage prefill (q_a, q_b, kv, wo_b, compressors,
indexer), shared-expert SwiGLU, decode M=1, verifier grouped rows.

End-to-end estimate (not a claim): q_b + wo_b = 41.6 s of the 197.93 s cold prefill wall (21.0 %).
With the measured 32-thread C3 ratios (16.4x, 17.7x) that becomes ~2.4 s, saving ~39 s ~ 20 % of that
wall. The one-time grouped-MoE materialization (M6) and every other stage are untouched, and cold
figures on this pod are additionally confounded by the huge-page first-touch stall in ds-4's
`DEEPSEEK_V4_CPU_WORKSPACE_SETUP.md`; the benchmark's synthetic production times (6.7-7.0 s per shape
at M=6467 vs the engine's 3.86/3.53 s) differ from the engine's, so only the ratio is used.

Not measured / limits: AVX2 and ARM builds; the engine decode/verifier paths; perf counters; the
1-thread M=6467 benchmarks were dropped (they broke the 10-minute budget; superseded figures not
reported); the 8-thread runs show pod-disturbance spread (up to 3.4 s max on q_b M=882, best used).
Receipts `ds-3/m7/` (build10.log, run-byteeq-finite.log, v2-timing-*.log, run-timings-v2.sh,
build-m7-tests.sh); lock evidence in `prefill-lane/cpu-lock.log` (M7 v2 timing windows exclusive,
05:20:50Z-06:16:59Z, serialized with ds-4's runs by the same lock).
