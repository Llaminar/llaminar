# Plan: make expert movement pay for itself (issue #171)

- **Issue:** [#171](https://github.com/Llaminar/llaminar/issues/171)
- **Model:** DeepSeek-V4-Flash-Vision-Exp, UD-Q8_K_XL, text only. Two H100 NVL and two sockets Xeon Gold 6530
- **Current `master`:** `1dfb6f407` (2027-01-02, contains #148, #157, #161 and #162), merged into the branch of #173. Without step 1a it cannot start this placement (fact 9)
- **Measured so far on:** `4d2014614`, the last commit before #162, built with AMX
- **Status:** steps 0, 1 and 1a done, step 5 decided (not built), steps 2 to 4 built and in their last measurements. Nothing is merged into `master` yet

| Branch | Worktree | Content |
|---|---|---|
| `perf/moe-movement-economy` (PR #173) | `~/llaminar-171` | All of #171: plan, driver, step 1a, steps 2 to 4 |
| `perf/dsv4-prefill-handover` | none | Step 1a, merged into the branch of #173 |
| `feat/dsv4-serve-cpu-experts` (own PR) | `~/llaminar-172`, after step 1a | #172, on top of #173 |

## 1. Goal

On DeepSeek-V4 with two H100 and two CPU sockets, a run with moving experts is faster than the same run with
fixed experts, in every registered pair of each workload we claim, counting everything from the first request to process exit.
Output tokens stay identical.

**Out of scope:** DSpark, DeepSeek-V4.1 (another session), the SSD tier (#76), other model families.
Shared code changes still cover CPU, CUDA and ROCm.

## 2. What is true today

Checked in the code, and checked again on `e8fa8551d`. Rows marked *run* were also run on the two H100: fact 1 with a build of
`b21fb0d78` (Dec 31), fact 2 with `4d2014614`, fact 9 with `de96817e7`.

| # | Fact | Consequence |
|---|---|---|
| 1 | *Run:* `serve` refuses DeepSeek-V4 with experts on CPUs, after loading the whole model (`ServerMode.cpp:947`) | The HTTP test of PR #101 cannot be repeated on `master` |
| 2 | *Run:* `benchmark` accepts the same placement with `--moe-residency-maintenance dynamic` | Measuring can start now, one request at a time |
| 3 | The sessions for several requests exclude expert-tier plans (`OrchestrationRunner.cpp:3228`) or need one tier that holds every expert (`ResolvedRankOrchestration.cpp:919`) | Movement with several requests cannot be tested end to end |
| 4 | Transfers already use the lowest stream priority (`NvidiaDeviceContext.cu:762`) | That proposal of the issue is done. It does not control the copy engines |
| 5 | Calibration runs without inference beside it. The slowdown is then assumed to be transfer time / 12, plus 3.5 ms per publication (`MoEOverlayAsyncContentionPolicy.h`) | The price of a move is a guess, tuned on RTX 3090 and MI50 |
| 6 | The time per token comes from expert service costs, at least 1 ms, not from observed speed (`MoEOverlayEconomyCertificationController.cpp:831`) | At that 1 ms minimum and the default horizon of 256 tokens, a move that takes 256 ms or more is always rejected |
| 7 | Demand is already recorded separately for prefill, decode and grouped verification (`ExpertHistogramSource.h`) | No new tagging is needed |
| 8 | Layer quotas are fixed before the routing prior is read. The prior only picks which experts fill them (`MoERoutedExpertStartupSeeding.cpp`) | Quotas that follow demand need the prior earlier |
| 9 | *Run:* `de96817e7` stops at startup with this placement: the prefill graphs have 829 and 398 kernel nodes, and the limit is 376. PR #162 removed the exception that allowed 1,024. V4 on two GPUs without CPU experts still runs | No gain can ship before step 1a |

### The old losses point at the test host first

PR #101 measured 48 pairs (`docs/v2/projects/2026-12/DEEPSEEK_V4.md`, "Expert movement on mixed placement").

- **HTTP time: 3 losses** (-394.6 s, -13.8 s, -5.2 s). In all three, other builds were running on the host.
- **First request to exit: 6 losses.** Those three, and three more that won on HTTP time. These come from campaigns
  that wrote a statistics file before exit: 2.5 to 5.2 s in dynamic runs, at most 1.5 s in fixed ones. That explains
  part of these losses, not all of them.
- **Typical gain:** median 1.4 to 10.5 s per workload, on runs of 94 to 121 s.
- **Blind spot:** at most 16 output tokens per request, so decode was hardly tested.

Step 1 has since shown that movement does have a cost of its own in decode, which these short answers could not show.

### Open pull requests

- **#148** was merged on 2027-01-02 (`1dfb6f407`) and merged into the branch of #173 without conflicts (`b32c6fb3d`).
  Everything measured on that merge is marked as such. Older results are from before it.
- **#160** (DeepSeek-V4.1) is an open draft. It changes `MoEOverlayCapacityResolver.cpp`, one more reason not to build step 5
  here, and `ResolvedRankOrchestration.cpp`, which #172 also needs.

If `master` moves again, merge it and repeat only what it affects.

## 3. Results so far

Seconds from the first request to process exit. All tokens identical in all runs.

**Possible gain** (pilot, one pair per cell, default placement against one from a recording of the same workload):

| Workload | `4d2014614` | #148 |
|---|---|---|
| Stable | 99.8 to 64.5 | 97.6 to 64.6 |
| Changing | 90.7 to 65.8 | 88.8 to 65.8 |
| Decode-heavy | 103.7 to 95.2 | 103.5 to 92.5 |

**Step 1** (`4d2014614`, median change over three rounds):

| Workload | Moving experts (B) | Placement from the recording (C) |
|---|---|---|
| Stable | 7% less | 36% less |
| Changing | 1% less | 28% less |
| Decode-heavy | **8% more** | 11% less |

**Decode, seconds per request of 1,024 tokens** (single runs, to find causes):

| Setting | Moves | Decode |
|---|---|---|
| Movement off, or only recording usage | 0 | 23.2 |
| Dynamic, every move rejected (payoff horizon 1) | 0 | 24.0 |
| Dynamic, default | 258 | 24.6 to 24.8 |
| Dynamic, horizon 8,192 tokens and 32 transfer slots | 4,352 | 27.4 to 28.9 |
| Placement from the recording | 0 | 20.9 |

**Stable workload with the same many-moves setting** (single run, 1,744 moves): 86.0 s from first request to exit, against
100.6 s fixed, 93.0 s with the default and 64.4 s from the recording. Prefill falls with every request: 15.8, 13.8, 13.5, 12.8 s
(fixed: 18.0, from the recording: 11.0).


What this says:

1. **Checking for moves costs about 0.8 ms per token, even when nothing moves.** That run made 84 empty proposals, about one every
   1.5 s.
2. **Moving itself is expensive in decode.** With many moves decode gets 18 to 25% slower, and it stays slow after more swaps
   than the best placement needs. So more moves alone do not help decode, and pacing (step 3) is needed.
   In long prefill they do help: the gain on the stable workload doubles, from 7% to 15%.
3. **That policy never settles.** It moves 64 experts in every wave until the end.
4. **The default moves too little.** By an estimate from the recordings, the best placement needs about 2,070 swaps, and a run makes
   80 to 270. The estimate assumes that the default start holds experts 0 to 191 of each layer. Not verified.

## 4. Steps

### Steps 0 and 1: measure (done)

- **Driver:** `scripts/benchmarks/expert_movement_campaign.py`. Fresh process per run, changing order, same prompts.
- **Workloads:** **stable** (4 prompts of 32,000 tokens), **changing** (code, prose and Japanese, 8,000 to 32,000 tokens) and
  **decode-heavy** (4 prompts of 1,000 tokens with 1,024 output tokens).
- **Arms:** A = default start, fixed. B = default start, moving. C = start from a recording of the same workload, fixed.
- **Repeat rule:** if a compiler or a computing `llaminar2` run of another session overlaps a run, the whole round is repeated.
  The driver detects this by process, never by the measured time. Nothing else may be replaced.
- **Libraries:** each binary gets its own copy of oneDNN, because a later build replaces the one in the worktree.
- **Not done:** a timeline per wave. Step 2 needs it to split the cost of a move.

### Step 1a: make `master` run this placement again

**Done.** This placement starts on `master` without an exception to the limit, and every graph fits. Kernels in the largest
prefill graph and in decode, from the kernel inventory of a real start:

| Movement | First GPU, prefill | First GPU, decode | Second GPU, prefill | Second GPU, decode |
|---|---|---|---|---|
| off | 356 | 354 | 312 | 224 |
| dynamic | 359 | 357 | 315 | 227 |

- **Speed, movement off, against `4d2014614`:** `stable` in two interleaved pairs, 99.5 and 99.6 s against 100.2 and 100.4 s.
  Decode and `changing` in one run each, before the last fix below: 103.4 s (step 1: 103.7 to 104.0) and 91.1 s (step 1: 90.7 to 91.6).
- **Tokens:** identical in every run. **Spills:** none, the build fails on any spill.
- **Tests:** 25 image, 27 planning, 8 hand-over and 133 counted kernel replay tests pass.
- **One fix after the first timing:** the fused kernel released both CPUs only after all data was written, so the local CPU
  started later. Prefill was 0.9% slower in all three pairs. Now the local ticket is released first, inside the same kernel.
- **Not covered:** the new graph contractions have no test of their own at graph level. They throw when a layer does not match.
  The ROCm kernels whose shared code changed were not compiled, because this host has no ROCm.

The rest of this section is the analysis that led to the change.

The limit is 32 + 8 kernel nodes per layer, 376 for 43 layers. Recorded on `4d2014614` with the kernel inventory
(`LLAMINAR_GPU_GRAPH_KERNEL_INVENTORY`):

| Graph | First GPU | Second GPU |
|---|---|---|
| Prefill, 8 to 4,096 rows | **829** | **398** |
| Prefill, 2 and 4 rows | **528** | **398** |
| Prefill, 1 row | **442** | **398** |
| Decode | 354 | 224 |

Only prefill is over the limit. Kernels per layer in the largest prefill graph:

| Kernels | First GPU | Second GPU |
|---|---|---|
| Model: grid control, pre-attention, post-attention | 3 | 3 |
| Sum across both GPUs (NCCL) | 2 | 2 |
| Pack and publish the work for the CPU (`packDispatchMetadata`, `packSharedDispatchUnion`) | 2 | |
| Canonical route ticket: await, materialize, acknowledge | 3 | |
| Mapped host copies (`mappedHostCopyVector` x4, `mappedHostCopyByte` x1) | 5 | |
| Publish with system release | 2 | |
| Fold the returned CPU results | 2 | |
| Publish the route inside the node: begin, select, publish, finish | | 4 |
| **Total** | **19** | **9** |

- **The model kernels are already fused. The hand-over to the CPU is not.** Outside the layers each graph has 11 or 12
  more kernels, so a layer may have at most 8. That leaves 3 for the hand-over, down from 14 on the first GPU and 4 on
  the second.
- **Decode shows the way.** It already does the hand-over in 4 kernels on the first GPU and 1 on the second, for
  example `materializeAndAcknowledgeSingleRow...`, `mappedHostCopyBatchPublish` and `publishSingleRowSparseRoute`.
  Prefill needs the same for many rows.
- **The cuts:** take the CPU results inside the fold kernel (first GPU, 5 to 2), merge the route publication (second
  GPU, 4 to 2), and publish all work for the CPU from one kernel (first GPU, 9 to 1). That gives 8 and 7 per layer.
- **Too much is sent today:** the local ticket copies the whole hidden buffer, 64 MiB per layer at 4,096 rows, however many
  rows are live. The new kernel copies only live rows that a CPU expert needs.
- **Hard part:** the kernels to fuse have different grids (1, 24, 32, 256 and 4,096 blocks), and the grid must follow
  the live rows.
- **Do not bring the exception back.** #162 removed it on purpose, and the project rules forbid fallbacks. Measurements
  do not need it, because they use `4d2014614`.
- **Tests:** identical tokens and logits against `4d2014614`, zero spills, and a test that fails when a graph of this
  placement exceeds the limit.

**Done when** this placement starts on `master` with every graph within the limit, returns the same tokens as
`4d2014614`, and is not slower.

Fusing changes the speed of the fixed arm too. Steps 2 to 6 therefore compare on the fused build. One round of arms A, B and C
on it is the new reference.

### Step 2: make movement cheap, then price it with measurements

**State:** built and working. The final numbers come from step 6.

**What was wrong, in order of weight**

| Finding | Before | After | Change |
|---|---|---|---|
| A wave of 64 moves was slow, on one CPU thread | 2.0 s | 0.6 s | |
| - payloads to the second rank were hashed byte by byte (FNV-1a) | 850 ms | 125 ms | XXH64, 32 bytes per step |
| - planning built the complete placement once per tried swap | 750 ms | 95 ms | Trials use only the edges, the placement is built once |
| The idle transfer service slowed decode by 3.4%, without any move | 23.9 s per 1,024 tokens | 23.4 s (off: 23.3 s, same binary) | It reads one doorbell word, and leaves a decode graph that has nothing to transfer |
| One decode step per wave stalled, up to 190 ms instead of 21 ms | almost the whole cost of a wave in decode | measured in step 6 | A transfer pass outside the graph now leaves when inference starts, and takes one processor instead of four |
| The price of a move was a guess | see below | measured | `MoEOverlayMovementPace.h` |

Ruled out as the cause of the idle cost: checks and empty proposals, the reserved GPU block, and the limit of 64 CPUs. Ruled
out as the cause of the cost while moving: sharing cores with the compute threads (30 instead of 32 threads save 4% of the decode time and 1% of the whole run).

**How the stall was found:** a run with constant movement logged every decode step and every stage of its 224 waves (on the
merge of #148). Steps in the first stage of a wave, while the experts are copied, took 68 ms on average instead of 21. Steps
during preparation, publication and after the wave took 23 to 25 ms. Copies start between two tokens as a
pass of their own. That pass held its processors until everything was copied, while the next step already ran its own transfer
service, and the decode kernels need all processors but one. The cause was read from the code. That the fix removes the stall
still has to be measured.

**How a move is priced now**

- **Gain:** the prediction of the service model, times two measured factors.
  - *How much of it is real.* The model overstates savings by a factor of about 10 to 30, because most of a step does not
    depend on the placement. The planner relates its predictions to measured step times, separately for prefill and decode.
  - *How long the demand has lasted.* The gain counts for the calls that the move has missed so far, minus two standard
    deviations. A changed topic starts anew, alternating topics never add up, and a lucky short window counts for nothing.
- **Cost:** the extra time of steps beside a wave, compared with undisturbed steps of the same size and phase. Until the first
  measurement, the complete calibrated transfer time counts. After eight disturbed steps of a size, movement waits for an
  undisturbed one.
- **Gone from the host planner:** "transfer / 12", 3.5 ms per publication, the derived time per token with its 1 ms
  minimum, and the fixed horizon of 256 tokens. `--moe-migration-payoff-horizon-tokens` still sets a fixed horizon.
- **Limit:** the GPU-resident controllers of placements without CPU experts keep these constants. They see no step times,
  and this host cannot test them.

**Why waves are not more frequent in prefill:** a placement may change only between graph runs, and a prefill chunk is one
graph. So one wave per chunk is the maximum.

**Tests:** `V2_Integration_MoEOverlayMovementPaceReplay` and `V2_Integration_MoEMeasuredMovementPricingReplay`, both in
`ProductionTestPreflight`, as is `V2_Integration_MappedTransferFinitePassGivesWay_CUDA`, which interrupts a copy and checks every
byte. The first two replay recorded step times and demand windows for 1, 4 and 8 requests: lasting demand moves its
experts sooner with more requests and then settles, a fitting placement stays, and mixed topics are not swapped back and forth.

**Done when** dynamic movement without moves is as fast as movement off (done), B is no worse than A on every workload, and the
predicted cost matches the measured cost.

### Step 3: pacing (part of the pricing)

No separate limit was needed. A move in decode costs about as much as in prefill but gains far less per token, so the price
alone makes waves rare in decode and frequent in prefill.

### Step 4: several requests

- **Planner: done.** A step is compared only with steps of the same token count, so eight requests in one step are not
  mistaken for a slowdown. More requests bring the same demand faster, so the same move pays sooner. No separate factor for
  the number of requests. Replay tests for 1, 4 and 8 requests are registered (step 2).
- **End to end: in #172** (PR #175, on top of this one), because the server could not run this placement before.

### Step 5: layer quotas that follow demand (not built)

**Decision: no-go.** The rule was to build this only if the share of expert calls answered by the GPUs rises by at least
2 points on texts that the placement has not seen. Estimated from the step 1 recordings, with the same number of experts
on the GPUs (192 per layer on average, script `quotas.py`):

| Placement from | Judged on | Even quotas | Quotas by demand | Change |
|---|---|---|---|---|
| stable | changing | 80.3% | 81.2% | +1.0 |
| stable | decode | 68.0% | 68.6% | +0.6 |
| changing | stable | 94.2% | 95.1% | +0.8 |
| changing | decode | 92.7% | 93.2% | +0.5 |
| decode | stable | 79.4% | 78.1% | -1.3 |
| decode | changing | 86.8% | 86.7% | -0.1 |

The best case is +1.0 point (changes are computed before rounding), and two of six cases get worse. The estimate counts
calls and does not measure time. It would also have to wait for #160, which is open and changes the
capacity resolver.

### Step 6: final proof

Moving is plain `--moe-residency-maintenance dynamic`, as a user gets it. Binary of `a9184a3ef`, which contains `master`
`1dfb6f407`. Seconds from the first request to process exit, in fresh processes with alternating order.

**Rules, fixed on 2027-01-02 before the first counted run**

- A pair counts when other programs used at most 10 CPUs on average during both runs. Otherwise it is repeated, whoever won.
- A workload is claimed after three counted pairs won with identical tokens. It ends with its first counted pair lost.
- The other sessions on this machine pause their builds and tests while a block of pairs runs.

**First attempt, not counted.** Three other sessions compiled and tested on the same 64 CPUs. Every pair, including the lost ones:

| Workload | Fixed | Moving | Won | What disturbed it |
|---|---|---|---|---|
| stable | 97.7 | 115.8 | no | 32 compilers beside the moving run |
| stable | 101.5 | 86.5 | yes | one compiler beside both |
| stable | 98.2 | 100.2 | no | not recorded; single prompt chunks took 4 s instead of 1.7 s |
| changing | 92.3 | 96.6 | no | 899 s of CPU time withheld by the quota, usually 65 to 120 s |
| decode | 127.0 | 118.4 | yes | both runs far above the usual 104 s |

**Also needed**

- Kernel inventory and zero spills of the same binary, on `master` plus our changes.
- Byte-identical logits after reset and replay.
- Two-GPU runs without CPU experts are unchanged.
- Unit tests and `ProductionTestPreflight` tests of everything touched, and a ROCm build in CI.

## 5. Pull requests

| PR | Content | Shared files with open work |
|---|---|---|
| #173 | Everything for #171, one commit series per step | none known |
| #172 | Serving, on top of #173 | `ResolvedRankOrchestration.cpp` with #160 |

- **One PR for #171**, because its steps build on each other and are measured together.
- **#173 can be merged after step 1a already**, if `master` should run this placement again before the rest is done. The
  remaining steps then continue in a new PR.
- **#172 stays separate.** It is larger, has its own proof, and must not hold up #171.
- **Step 5** is not built (see its estimate).

## 6. Cost and risks

- **GPU time:** a run takes 3 to 4 minutes with startup. Step 6 (18 runs) needs about 1 to 1.5 hours of both H100, without
  repeats. Other sessions use the same cards through the same lease.
- **Step 1a may need too many registers** or start the CPU later. Only a build and a timed run can tell.
- **A quiet host is the main risk.** Other sessions compile here. Without quiet windows the repeat rule can make a
  campaign much longer.
- **`benchmark` is not `serve`.** The result holds for one request at a time and not for HTTP serving until the
  separate serving issue is done.
- **Decode may end without a gain.** Moves cost time there, and the best placement saves only 11%. Not claiming it is a valid result.
