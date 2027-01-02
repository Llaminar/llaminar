# Plan: make expert movement pay for itself (issue #171)

- **Issue:** [#171](https://github.com/Llaminar/llaminar/issues/171)
- **Baseline:** `master` at `de96817e7`, 2027-01-01. It cannot start this placement (fact 9), so steps 0 and 1 measure
  its parent `4d2014614`
- **Branch:** `perf/moe-movement-economy`
- **Status:** plan, no engine code changed

## 1. Goal

On DeepSeek-V4 with two H100 and two CPU sockets, a run with moving experts is faster than the same run with
fixed experts, in every registered pair, counting everything from the first request to process exit.
Output tokens stay identical.

**Out of scope:** DSpark, DeepSeek-V4.1 (another session), the SSD tier (#76), other model families.
Shared code changes still cover CPU, CUDA and ROCm.

## 2. What is true today

Checked in the code. Rows marked *run* were also run on the two H100 with an existing Release build of
`b21fb0d78` (Dec 31). That build is older than the baseline, so step 0 repeats them.

| # | Fact | Consequence |
|---|---|---|
| 1 | *Run:* `serve` refuses DeepSeek-V4 with experts on CPUs, after loading the whole model (`ServerMode.cpp:947`) | The HTTP test of PR #101 cannot be repeated on `master` |
| 2 | *Run:* `benchmark` accepts the same placement with `--moe-residency-maintenance dynamic` | Measuring can start now, one request at a time |
| 3 | The sessions for several requests exclude expert-tier plans (`OrchestrationRunner.cpp:3230`, `:3304`) or need one tier that holds every expert (`ResolvedRankOrchestration.cpp:919`) | Movement with several requests cannot be tested end to end |
| 4 | Transfers already use the lowest stream priority (`TransferEngine.cpp:1799`, `MappedTransferProgressEpoch.cpp:77`) | That proposal of the issue is done. It does not control the copy engines |
| 5 | Calibration runs without inference beside it. The slowdown is then assumed to be transfer time / 12, plus 3.5 ms per publication (`MoEOverlayAsyncContentionPolicy.h`) | The price of a move is a guess, tuned on RTX 3090 and MI50 |
| 6 | The time per token comes from expert service costs, at least 1 ms, not from observed speed (`MoEOverlayEconomyCertificationController.cpp:804`) | At that 1 ms minimum and the default horizon of 256 tokens, a move that takes 256 ms or more is always rejected |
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

This does not prove that movement itself is free. It means pacing (issue part 2) needs evidence before code.

### PR #148 changes what we measure

[PR #148](https://github.com/Llaminar/llaminar/pull/148), checked at `df607e040`, is open and conflicts with `master`
in three files.

- **It retunes the CPU kernels, including MXFP4, the format of the experts in this test.** Faster CPU experts make a
  move to the GPU worth less. Results from before #148 may not hold after it.
- **It does not lift fact 1.** `serve` would still refuse this placement.
- **It hardly touches the code of step 2.** Pricing, calibration, maintenance and transfer files are unchanged. It
  changes one scope check in `MoEOverlayResidencyAuthorityInternal.h` and the capacity resolver (step 5).

**Decision: branch from `master`, measure with both.** #148 has about 61,000 added lines, belongs to someone else and can
still change in review. Building on it would tie this work to its merge date. Steps 0 and 1 only drive a binary, so
they can test both versions without sharing code.

`df607e040` does not contain #162 and still has the old exception. It will probably hit fact 9 once it does.

| When #148 merges | What to do |
|---|---|
| Before the pilot | Rebase, and measure only the new `master` |
| During the pilot or step 1 | Finish the current run, rebase, and restart step 1 on the new `master` |
| During steps 2 to 4 | Rebase, then repeat arms A, B and C once before continuing |
| Not before step 6 | Finish on `master`, and repeat step 6 after #148 before claiming a gain for it |

## 3. Steps

### Step 0: a test that can be trusted

No engine change.

- Build `4d2014614` and the head of #148 in Release with `LLAMINAR_CPU_ISA=AMX`. The Xeon Gold 6530 here has AMX, and the
  build used for the facts above only had AVX-512. Slow CPU experts would overstate the gain.
- Repeat facts 1 and 2 with both builds.
- Give each binary its own copy of oneDNN. Both builds otherwise share one library in the worktree, and the later
  build replaces it.
- Drive `benchmark --benchmark-campaign` in fresh processes, order A B B A, same prompts and starting placement.
  First confirm that placement carries over between the requests of one campaign.
- Three workloads: **stable** (one domain, long prompts), **changing** (code, prose, Japanese), and
  **decode-heavy** (short prompts, long answers).
- Both GPUs under the lease. Record host load and compiler processes throughout.
- No statistics file in timed runs. Counters come from separate proof runs.
- **Rule fixed in advance:** if a compiler ran during any run of a pair or round, all of its runs are repeated. Nothing
  else may be replaced.
- **Rule widened during step 1** (2027-01-01, 22:25 UTC): a computing `llaminar2` run of another session counts like a
  compiler. Such a run overlapped round 1 of the stable workload from 22:13 to 22:26 UTC, and its session reported it.
  The driver now detects this by process, never by the measured time.

**Done when** two fixed-placement runs of the same workload agree closely enough to see a 2% difference.

### Step 1: find out where the time goes

Three arms per workload, three runs each, using flags that already exist:

| Arm | Placement | Movement |
|---|---|---|
| A | Even start | off |
| B | Even start | dynamic |
| C | Start from a routing prior exported from the same workload | off |

- **A - C** estimates what better placement can gain. C has one fixed placement, so on the changing workload it is a
  reference, not an upper limit.
- **B - C** estimates what movement loses by starting late and by its own cost.

Separate proof runs then record, per wave: start, transfer, publication, retirement, and the decode or prefill
steps that overlapped it. This splits the cost into slower GPU steps, CPU contention, waiting at publication, and
moves that were not worth it.

**Pilot first:** arms A and C once per workload on both builds (12 runs). If A - C differs clearly between them, run the
full step 1 on #148 as well and decide step 2 on those numbers.

**Decision:**

| Result | Next |
|---|---|
| A - C is below 2% on a workload | Stop there. Make no speed claim for it |
| B loses mainly because moves start late or are wrongly rejected | Step 2 |
| Steps that overlap a transfer are measurably slower | Step 2, then step 3 |

### Step 1a: make `master` run this placement again

Independent of the result of step 1: without it, DeepSeek-V4 with CPU experts is unusable on `master`.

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
- **Planned cuts:** take the CPU results inside the fold kernel (first GPU, 5 to 2), merge the route publication (second
  GPU, 4 to 2), and publish all work for the CPU from one kernel (first GPU, 9 to 1). That gives 8 and 7 per layer.
- **Too much is sent today:** the local ticket copies the whole hidden buffer, 64 MiB per layer at 4,096 rows, however many
  rows are live. The new kernel copies live rows only.
- **Hard part:** the kernels to fuse have different grids (1, 24, 32, 256 and 4,096 blocks), and the grid must follow
  the live rows.
- **Do not bring the exception back.** #162 removed it on purpose, and the project rules forbid fallbacks. Measurements
  do not need it, because they use `4d2014614`.
- **Tests:** identical tokens and logits against `4d2014614`, zero spills, and a test that fails when a graph of this
  placement exceeds the limit.

**Done when** this placement starts on `master` with every graph within the limit, returns the same tokens as
`4d2014614`, and is not slower.

Fusing changes the speed of the fixed arm too. Steps 2 to 6 therefore compare on the fused build, and arms A, B and C are
repeated once on it before step 2 is decided.

### Step 2: price moves with measurements

- Replace "transfer / 12" with the slowdown seen on real steps that overlap a transfer.
  `MoEOverlayInferenceInterferenceProbe` was built for this, with a baseline and a concurrent mode, but I found no
  production code that arms it.
- Replace the derived time per token with the observed one: elapsed time divided by all routed tokens completed, per
  phase.
- Use one shared calculation for the host and device authorities, and delete the replaced constants.
- Before enough samples exist, use the calibrated transfer cost and say so in the status output.

**Tests:** replay of recorded windows through the production policy, covering accept, reject, reset, and a change of
speed. Registered in `ProductionTestPreflight`.

**Done when** B is no worse than before on every workload and the predicted cost matches the measured cost.

### Step 3: pacing, only if step 1 asks for it

- Limit the bytes of a wave so that it slows an overlapping step by at most 2% (proposed limit).
- Build on the existing limit of cycles per wave. No second scheduler.
- If step 1 finds no measurable slowdown, record that in the issue and close this part without code.

### Step 4: several requests

- The observed time per token from step 2 already covers this: with more requests, tokens arrive faster, so a move
  has less time per token to pay off. No separate factor for the number of requests.
- Add replay tests for 1, 4 and 8 requests: same domain converges, mixed domains do not swap back and forth.
- **The end-to-end test is blocked by fact 3.** Serving DeepSeek-V4 with CPU experts through the paged session is its
  own project: the existing hosted kernel (`postAttentionHostedRowsFlowKernel`) is for one GPU with whole experts, and the
  serving loop on the GPU refuses CPU work. It is issue #172 and gets its own PR after step 1a, because both change the CPU hand-over.

### Step 5: layer quotas that follow demand

- **Estimate first, without a GPU:** use the DeepSeek-V4 prior from step 1 and the same GPU bytes. Compare the
  expected hit rate of even quotas with quotas filled by the most-used experts across all layers. Judge it on texts
  that were not used for the prior.
- **Go** only if the hit rate on those texts rises by at least 2 points.
- Then read the prior before quotas are resolved and pass plain per-layer demand to `MoEOverlayCapacityResolver`.
  No model names in `execution/moe/`.
- **Wait for the V4.1 branch and PR #148.** Both change the capacity resolver. This step should also replace the fixed
  2:1 split of the V4.1 branch, agreed with that session.

### Step 6: final proof

- Three pairs for each of the three workloads, with the rules of step 0 and the final binary, on a `master` that contains
  #148 if it has merged.
- **Pass:** all three pairs positive, for each workload we claim. Report the others as not claimed. Six pairs were planned.
  Three are enough, because in step 1 the three runs of each fixed arm differed by at most 1%.
- Identical output tokens in every pair, and byte-identical logits after reset and replay.
- Two-GPU runs without CPU experts are unchanged.
- Unit tests, `ProductionTestPreflight`, zero spills if a kernel changed, and a ROCm build in CI.

## 4. Pull requests

| PR | Content | Shared files with open work |
|---|---|---|
| 1 | Steps 0 and 1: campaign driver, wave timeline, results | None expected |
| 2 | Step 1a: kernels of the mixed placement within the limit | `MoERoutedFFNService.cpp` with #148 |
| 3 | Steps 2 and 4: measured prices, replay tests | `MoEOverlayResidencyAuthorityInternal.h` with #148, if touched |
| 4 | Step 3, only if needed | None expected |
| 5 | Step 5 | Capacity resolver, with V4.1 and #148 |

## 5. Cost and risks

- **GPU time:** in PR #101 one fixed-placement run took about 3 to 4.5 minutes with startup. At that rate, without
  repeats, both H100 are needed for up to 1 hour for the pilot (12 runs), about 1.5 to 2 hours for step 1 (27 runs), and
  about 1 to 1.5 hours for step 6 (18 runs). The repeat after step 1a comes on top. The V4.1 session uses the same cards
  through the same lease.
- **Step 1a is real kernel work.** The hand-over on the first GPU must go from 14 prefill kernels per layer to 3.
- **A quiet host is the main risk.** Other sessions compile here. Without quiet windows the repeat rule can make a
  campaign much longer.
- **`benchmark` is not `serve`.** The result holds for one request at a time and not for HTTP serving until the
  separate serving issue is done.
- **The gain may be small.** Step 1 can end the work early, and that is a valid result.
