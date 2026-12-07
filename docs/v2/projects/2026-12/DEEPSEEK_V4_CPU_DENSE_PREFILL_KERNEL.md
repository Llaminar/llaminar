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
