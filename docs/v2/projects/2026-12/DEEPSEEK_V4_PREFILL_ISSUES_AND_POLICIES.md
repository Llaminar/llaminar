# DeepSeek-V4 prefill: status, engineering backlog and open decisions

## Status (Dec 9)

The [Dec 10 dashboard](DEEPSEEK_V4_PREFILL_DEC10_DASHBOARD.md) carries the six published exact prefill
commits with their real-request results, the knockout attribution, the private dense builds and the
accuracy-instrument status.

Dated measurements live in the [Dec 9 dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md). The kernel-level
plan of record is the follow-up,
[`DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md`](DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md): it projects
about 0.75–0.95 s at 4K with the numerical contract kept. Its issue numbers are the ones used here.

**Where prefill stands** (TP2, 2× H100 NVL, uncached, published engine `da70b7ff0`, one prompt per length):

| Chunk rows | 4K prompt | 32K prompt | Sampled peak per GPU |
|---:|---:|---:|---:|
| 512 (default) | 5.13 s | 44.56 s | 81,777 MiB |
| 4,096 | 4.33 s | 38.60 s | 85,389 MiB |

Terminal logits were identical between the two chunk sizes on both prompts. Stage order at 4,096 rows:
post-FFN first (about 2.06 s at 4K, 16.5 s at 32K per GPU), then ingress, then attention, which grows to
second place late in a 32K prompt. The targets of section 1 (about 0.8 s at 4K, 90% of roofline) are not
reached: the 4K request is about five times the target. The vLLM reference of section 2a is about ten times
faster, but it is a client first-token time on a different model format, not a matched run.

**Status of the Dec 6 order of work (section 6).**

| Step | Status |
|---|---|
| 1. Chunk seam | Not reproduced on the published engine: 0 of 129,280 terminal words differ at 4K and at 32K. The first unequal intermediate on the historical build is still unknown. 4,096-row chunks are measured, not the default. |
| 2. Larger panel | Partly. Scorer, gate and interval report are in the repository (`d3e1283fa`, `c84653fee`). More long prompts are prepared host-locally. Reference logits for long prompts could not be produced on the 32-CPU host. |
| 3a. Routed leaf benchmark | One shape only: an exact two-bank `wgmma` Down leaf was bit-exact and 2.2% slower than its control. Larger tiles with weight reuse, the integer-to-float bypass and pre-unpacked scales are not measured. |
| 3b. Dense options A, B, B′ against the FP64 tile | Not run. |
| 4. Megakernel against per-op kernel on one phase | Not run. |
| 5, 6. Build and certify; hosted plan; movement payback | Not started. |

Work done between Dec 7 and Dec 9 instead: exact vector staging in the ingress megakernel (published as
`e9627d738` and `da70b7ff0`), private exact candidates (two measured at 1–3% of a real request, one at 7% of
the post-FFN stage on fixtures; see the dashboard), and the CPU lane notes. None of it addresses steps 3 and 4,
which carry the factor.

**Reading this document.** Sections 1 to 6 are the Dec 6 analysis (revision 4). Its rankings and projected
savings are planning estimates, not current measurements. Receipt names refer to host-local evidence. The
old ~18× seam inference in Issue 4 is invalid, as noted there. The follow-up was written against revision 1;
revision 2 reclassified the issues from policy to engineering and revision 3 corrected two of the follow-up's
statements (Issues 1 and 2).

---

## 1. Where we stand

Matched Release A/B/B/A timing, one uncached request per arm, default 512-row chunks, same prompts. Values are
the mean of the two arms (`b2-queryDevice-be95/timing-*/verdict.json`):

| Lane | Prompt | `f924bd935` | `be959e9d6` (published) | Speedup |
|---|---:|---:|---:|---:|
| TP2 (2× H100 NVL) | 4,096 | 27.06 s (151 tok/s) | 6.13 s (669 tok/s) | 4.42× |
| TP2 | 32,768 | 219.1 s (150 tok/s) | 52.5 s (624 tok/s) | 4.17× |
| Mixed CUDA+CPU ("hosted") | 4,096 | 107.5 s (38 tok/s) | 83.2 s (49 tok/s) | 1.29× |
| Hosted | 32,768 | 871.5 s (38 tok/s) | 662.7 s (49 tok/s) | 1.32× |

One hosted 32K control arm (874.2 s) ran while other CPU work used the same CPU quota. The undisturbed pair gives
1.31×. The arm was not rerun.

- Every accuracy and exactness rule was unchanged for this result: 94/94 on the KLD panel, zero spills on six GPU
  targets, 24/24 native replays.
- The hosted lane gains less because it keeps the original FP32 shared expert and ingress query, and because CPU
  expert service dominates its time.
- Instrumented diagnostics of a local stack that also contains the unpublished FP64 parts: 5.20 s at 512-row
  chunks and 3.69 s at 4,096-row chunks (4K prompt). These are attribution runs, not sealed timings.
- Targets: about 5,000 tok/s at 4K (about 0.8 s), and at least 90% of an end-to-end hardware roofline. Neither
  is reached.

Time per 4,096-row chunk per layer in the 3.69 s diagnostic (`diag-phase-stamps-7caa`):

| Phase | ms | × 43 layers |
|---|---:|---:|
| routed experts Gate/Up | 15.6 | 0.67 s |
| routed experts Down | 13.6 | 0.58 s |
| ingress query projection | 8.4 | 0.36 s |
| ingress normalized projections | 5.2 | 0.22 s |
| shared expert | 5.1 | 0.22 s |

Bracket totals in the same run: post-attention about 1.71 s, ingress 0.84 s, output 0.88 s, attention 0.50 s.

## 2a. External reference: vLLM on the same hardware

Historical PCAI vLLM 0.33 deployment reference, Nov 4–5; the serving owner inspected the original results.
See the [dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md#external-reference) for the time boundary,
reported model format, and archived configuration versus what was observed. This was not a new run.

| Actual input tokens | Client streaming TTFT | Reported cached tokens |
|---:|---:|---:|
| 4,325 | 0.414 s | 0 |
| 17,177 | 1.228 s | 0 |
| 68,687 | 4.687 s | 0 |

There is no measured 32K point. These are not matched to Llaminar's prefill or full-response timings.
The historical 217 tok/s DSpark decode figure (27 input, 1,024 output) was a separate test, not the shape
of the TTFT rows.

## 2. The five issues, reclassified

| # | Issue | Revision 1 said | Revision 2 |
|---|---|---|---|
| 1 | Dense projections off the fast tensor cores | policy (accuracy gate) | engineering first; a decision only if the exact options fall short |
| 2 | Routed experts at 2–3% of INT8 rate | policy (byte-exact scale order) | engineering; the contract does not force it |
| 3 | Megakernel fit for large-batch prefill | policy (AGENTS.md rule) | one measurement, then an AGENTS.md update if confirmed |
| 4 | 512-row chunks | policy (cross-chunk byte identity) | defect against the stated contract |
| 5 | Accuracy gate | policy (too strict) | measurement design; limits can stay |

Why revision 1 was wrong in general: the 4.4× above came with no rule changed. The old code was slow because it
ran dense math as one FP32 multiply-add per thread at about 1.3 TFLOP/s. No rule required that.

### Issue 1 — Dense projections

**Measured.**
- Before: FP32 `fmaf` on CUDA cores, 1.3–1.4 TFLOP/s per card (`STRUCTURAL-GAP.md` in the lane notes).
- cuBLAS BF16 on the same cards: all dense projections of one 512-row chunk in 8.6 ms, about 410 TFLOP/s
  (`torch-dense-reference`).
- FP64 tensor cores (`m16n8k8`, fixed-K, rounded once to FP32): 31 TFLOP/s in the leaf, against a 59 TFLOP/s
  issue rate. Published for the output projections on all topologies, and for the shared expert and ingress
  query on device-only topologies.

**Panel results of arithmetic variants.**

| Variant | Panel | Note |
|---|---|---|
| Single-term BF16 `e74ad5770` | 85/94 | 1.35× at 4K |
| Three-term BF16 `897ea9bd0` | 88/94 | all six failures on hosted rows; never timed; never retried device-only; see the note below |
| Compensated K64 `d552eab5c` | 85/94 | |
| FP64 output (`d747fdd6c`) | 94/94 | published |
| FP64 shared expert, query | 94/94 device-only | published; fail when also enabled on hosted |
| FP64 ingress normalized, router | 83/94, 87/94 | fail on TP2 too; near-tie route and token flips |

So three arithmetic changes did pass the unchanged gate. Revision 1 said the gate blocks nearly all of them.

**Why three-term BF16 differs from FP64 (correction to the follow-up).** The follow-up says the three terms
shared one FP32 accumulator. They did not:
- `897ea9bd0` already keeps three independent chains per partition and folds them once, as
  high + (middle + tail), before the partition fold (`CUDAResidentFixedKBFloatProjection.cuh` in that commit).
- Each chain accumulates in FP32 across a whole partition, which is one eighth of K. The high chain's
  accumulated rounding error is of the same size as the lower terms' contributions, so they cannot repair it.
- The FP64 tile carries 53 bits across the same span. That is the difference.

So the missing piece is not chain separation. It is a wider carry between blocks, for example a flush of each
chain to FP64 every 64 elements. Within one 64-element block the tensor core still adds in FP32, so the result
is closer to FP64 but not equal to it. How close is not measured.

**Options that keep the contract** (from the follow-up; none is measured yet):

| Option | Bytes | Assessment |
|---|---|---|
| A. FP64 `m16n8k8` in a dedicated large tile outside the megakernel | identical to `be959e9d6` | Lowest risk. At most about 2× (31 → 59 TFLOP/s issue rate). |
| B. 3-term TF32 `wgmma`, separate accumulators, FP64 flush per K64 | new | BF16 weights fit TF32 exactly and each split product is exact in FP32. The sum of 64 products inside the tensor core still rounds in FP32, so "FP64-grade" must be measured, and new bytes must pass the panel. The 2-term form covers only 22 of the 24 significand bits, so it is not an exact split. |
| B′. The same flush with three BF16 terms | new | Three 8-bit terms also split an FP32 value exactly, and each product with an 8-bit weight is exact. BF16 tensor cores issue at about twice the TF32 rate by datasheet (measured here: about 410 TFLOP/s in cuBLAS). The `897ea9bd0` code is the starting point. BF16 exponent and subnormal limits apply. |
| C. Integer-sliced (Ozaki) INT8 `wgmma` | new | Exact integer accumulation, order-independent by construction. Needs a slice and block-exponent design. Also suits GB10, where FP64 is weak. |
| D. Retry three-term BF16 device-only, unchanged | new | Code exists. Its failures were hosted-only, and device-only gating shipped twice. A cheap first check before B′. |

**Benefit (estimate).** Dense phases are about 1.7 s of the 3.69 s diagnostic. Option A alone would take roughly
0.5 s off. The follow-up projects 0.25–0.35 s total dense for B or C.

**Limit of all new-byte options.** "As accurate as FP64" does not mean "passes the panel". FP64 itself fails
for normalized ingress and the router on TP2, and for the shared expert and query on the hosted lane. Under the
current panel, B, B′, C and D can therefore only replace the phases where FP64 already passes. The follow-up's
dense budget assumes every dense phase converts, so it depends on Issue 5.

**Decision, only if A–D fall short:** admit BF16/FP8 dense arithmetic or an FP8-weight model format as a
separately certified mode. All three BF16 variants tried so far failed the panel.

### Issue 2 — Routed MoE experts

**Measured.** Gate/Up plus Down take about 29 ms per 4,096-row layer-chunk, 1.25 s at 4K, which is 2–3% of the
INT8 tensor-core issue rate.

**Correction.** Revision 1 said the byte-exact per-block scale order causes this. It does not:
- INT8 `mma` partial sums are integers, so they are exact for any tile shape or order.
- Only the FP32 `singleScaleBlock` accumulation per output cell has a fixed order, and a larger tile can keep
  that order per cell.
- `FixedKProjectionContract.h` states that tile geometry is an economy choice that never changes bytes.

**What was tried.** An exact `wgmma` probe ran at 0.13–0.18× of the production kernel
(`roofline-h100-exact-leaf-economy`; source `prefill-mxfp4-wgmma-k32-probe.cu` in the lane notes). Revision 1
cited it as evidence that the per-block scale forbids `wgmma`. The probe does not support that. Per K32 block it:
- decoded and staged both operands into shared memory one byte per thread iteration;
- ran two block-wide barriers;
- cleared the accumulator, issued one `wgmma` and waited for it before doing anything else;
- used a 64×32 tile with a single accumulator bank.

That measures an unpipelined design only. No pipelined exact `wgmma` design has been measured. Streamed Gate/Up
with `mma.sync` was also slower in production (15.6 → 24.4 ms), which is a separate result.

**Proposals from the follow-up** (assessment, not measured):
- Two alternating int32 accumulator banks, so the scale epilogue of block *b* overlaps the `wgmma` of block
  *b+1*.
- Integer-to-float by the `0x4B400000` bias trick. The range argument holds (|dot| ≤ 516,128 < 2^22), so it is
  bit-identical. Whether the conversion instruction is a real bottleneck on H100 is not measured.
- 64×64 or 64×128 tiles in a per-op kernel with full shared memory.

**A dependency.** 64-row expert tiles only fill with large chunks. With top-6 of 256 experts, a 512-row chunk
gives 12 rows per expert on average and a 4,096-row chunk gives 96. Issue 4 therefore comes first.

**Open cost in the follow-up's roofline.** Its bound of about 480 TOP/s counts only the scale epilogue.
`wgmma` reads operands from shared memory, so the 4-bit weights must be decoded and staged there first. That cost
is not in the bound, and the 35–45% utilization figure is an assumption.

**Benefit.** The follow-up projects 0.12–0.18 s against 1.25 s. That needs a leaf benchmark with a
zero-differing-bits check before it is planned on.

### Issue 3 — Persistent megakernel for large-batch prefill

**Measured.**
- The megakernel runs 1 CTA per SM with 34.8 KB shared memory and 190–244 registers.
- Launch overhead is negligible for prefill: 8 launches per chunk.
- The wide FP64 tile, the 3-stage copy ring and `m16n8k8` all fit inside it and are part of the 4.4×.

**Not measured.** A matched comparison of the megakernel against a per-operation, graph-captured kernel at equal
arithmetic. Revision 1 called the megakernel a poor fit without this.

**Proposal.**
- Build one per-op kernel for one phase (routed Down or the dense output projection), with full shared memory,
  and compare it at identical bytes.
- If it wins clearly, prefill above a row threshold moves to per-op graph-captured kernels, and decode and MTP
  verification keep the megakernel. That changes the AGENTS.md megakernel rule for prefill, so AGENTS.md and the
  skills must be updated in the same change.

The follow-up already recommends this split. The numerical contract is not affected either way.

### Issue 4 — Prefill chunk size

**Measured.**
- 4,096-row chunks are about 1.2 s faster at 4K on the same build: 5.20 s → 3.99 s (`diag-phase-stamps-6ba6`).
- Historical terminal prefill differences: up to 1.70e-4 for TP2 **b512 vs b4096** on `f924bd93`;
  up to 9.54e-6 for hosted **b512 vs b1024** on `304c4142`. Both saved teacher decode rows were equal
  within each pair. The two comparisons do not control for topology.
- The parameter exists: `--prefill-max-bucket-size`, `--moe-overlay-prefill-segment-rows`.

**Correction.** `FixedKProjectionContract.h` promises that prompt bytes are independent of chunking and bucket
size. The difference is therefore a defect, not a rule to relax. Its cause is not located.

**Where to look** (candidates from the follow-up; none confirmed):
1. the TP2 all-reduce path changing with message size;
2. the attention KV boundary between cached and in-chunk tokens;
3. a schedule threshold that switches reduction order with row count.

**Dec 9 correction.** The old ~18× comparison of maxima was not a topology control and does not implicate
NCCL. The historical mismatch is real, but the first unequal intermediate is unknown. On stock M17, the
4096-A and 32768-A CUDA TP2 tapes did not reproduce a terminal mismatch across the two bucket sizes; see
[R24/R31 in the dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md#stock-m17-bucket-measurements).

**Separate hosted concern.** The old ~2.6 MB headroom was a model estimate, not a b4096 hosted run or a
current fit guarantee.

### Issue 5 — Accuracy gate

**Measured.**
- The gate compares each build's distance to the FP32 PyTorch reference with the current build's distance.
  Limits: group mean KL +0.005, row KL +0.025, TV +0.03, top-5 overlap −0.1.
- It scores 10 rows per topology, from prompts of 15, 33 and 127 tokens. It never scores a long prefill.
- On one row the accepted control scores KL 0.155 on TP2 and 0.021 hosted. Two accepted configurations differ on
  that row by more than the row limit.
- FP64, which is more precise than FP32, fails for the router and normalized ingress through near-tie flips.

**Correction.** The weakness is statistical power, not strictness. A few near-tie rows decide the verdict.

**Proposal.** Keep the limits and the byte-identity rules (across chunk sizes, and serial decode against MTP
verification). Change the instrument:
- more prompts, including long ones at 4K and 32K;
- absolute distance to the reference with confidence intervals, next to the paired comparison.

This is test engineering, but the project owner owns the gate, so it needs approval.

**Started (reporting only; no limit or verdict changed).**
- `d3e1283fa` publishes the panel's scorer, gate and policy, with a test that replays the nine batch-2 verdicts
  byte for byte. Until then the panel ran from a local commit and host scripts. Reference collection is still
  host-local; see [`DEEPSEEK_V4_FROZEN_PANEL_PROVENANCE.md`](DEEPSEEK_V4_FROZEN_PANEL_PROVENANCE.md).
- `c84653fee` adds a shared prompt-level interval report. Applied to the real receipts: the panel has 3 prompts
  and 10 scored rows per topology. Of 54 group-mean checks, 30 rest on one prompt and at most 2 per variant are
  resolved either way. The rejected normalized-ingress variant failed a mean-KL check at +0.0064 against 0.005;
  its 95% interval is −0.108 to +0.121.
- Eighteen top-5 checks sit exactly at the limit and pass by one rounding step.
- The reference bank was computed in layer-major order. Its equality with the standard incremental path is
  proven only on a tiny synthetic model.

**Why this is on the critical path.** Dense phases that cannot change arithmetic under the current panel:

| Dense phase | FP64 on TP2 | FP64 on hosted | Failed checks (TP2 / hosted) |
|---|---|---|---|
| output projections | passes | passes | 0 / 0 |
| shared expert | passes | fails | 0 / 1 |
| ingress query | passes | fails | 0 / 3 |
| ingress normalized | fails | fails | 2 / 9 |
| router | fails | fails | 1 / 6 |

Counts are out of 94 checks per variant, from the `b2-*` panel receipts.

Every faster dense option changes bytes at least as much as FP64 does. Until the panel can tell a near-tie flip
from a real accuracy loss, the failing cells stay on FP32 CUDA cores, whatever the kernel speed.

## 3. Further issues

| # | Issue | Evidence / status | Suggested action |
|---|---|---|---|
| 6 | Expert movement between tiers is not profitable yet | −2.76 s and −4.98 s net after ready (24 moves) | Decide whether movement is required in the prefill lane. If kept, prove payback on held-out tapes first. |
| 7 | Hosted lane is the binding accuracy constraint | Most arithmetic changes fail only on hosted rows | Per-topology certification, as used for `adb825d29` and `be959e9d6`. |
| 8 | Hosted CPU width, startup and admission | cgroup v1 quota of 32 CPUs. Width A/B failed twice (cgroup path, then a 420 s startup deadline). After the TP2 runs, hosted admission failed twice: NUMA0 offered 46 GB and then 69 GB against a need of about 75 GB, because clean model file cache counted as unavailable. It passed after that cache was released (`b2-queryDevice-be95/hosted-cache-hint`). | Fix the CPU budget and startup deadline. Decide how admission should treat reclaimable file cache. |
| 9 | GPU profiling counters blocked | `RmProfilingAdminOnly: 1`, no `CAP_SYS_ADMIN` | Admin sets `NVreg_RestrictProfilingToAdminUsers=0`. |
| 10 | Slow certification loop | 20–30 min builds plus about 15 min GPU tests per variant | Parallel panel runners, incremental builds, screening subsets. |
| 11 | No matched vLLM run | Section 2a is historical, with a different model format | One same-prompt run of both engines. |
| 12 | Roofline target not fully defined | Denominator incomplete (per-expert visits, causal overlap) | Agree the denominator. |
| 13 | Six-target zero-spill rule on shared megakernels | H100-only paths compile as traps elsewhere | Fine as is; per-op kernels (Issue 3) would remove the shared register budget. |
| 14 | GB10 (Spark) as development platform | Model is 151 GB against 128 GB per Spark; FP64 is weak; ARM CPU | Use for MoE kernels, integer-sliced dense (option C), the ARM lane and single-layer replays. Certify on H100. |
| 15 | Attention and collectives (Dec 6 open) | Dec 9 traces separated their envelopes on TP2; see the dashboard. | Qualify long-context attention changes; do not compare a phase directly with vLLM TTFT. |
| 16 | Hosted lane is the larger absolute gap | 83 s at 4K on `be959e9d6` against 6.13 s on TP2 | Needs its own plan; CPU expert service dominates. |

## 4. Odds, cost and benefit

**Dec 6 planning estimates, not current targets.** Values are for a 4K prompt on TP2 and are estimates
unless marked measured on the historical build. Do not combine them with the Dec 9 timings.

| Step | Benefit | Cost | Odds | Rule change |
|---|---|---|---|---|
| Locate and fix the chunk seam; default 2K–4K chunks (4) | ~1.2 s (measured on a diagnostic build) | days | medium-high | none |
| Leaf benchmark of ping-pong `wgmma` MoE with bit check (2) | decides up to ~1.1 s | 1–2 days | medium; no pipelined design measured yet, weight staging cost open | none |
| Megakernel against per-op kernel, one phase (3) | decides Issues 1A and 2 | days | unknown | AGENTS.md, only if it wins |
| FP64 large tile, option A (1) | ~0.5 s | days after Issue 3 | high | none |
| Three-term BF16 device-only, option D (1) | unknown, never timed | days | medium | none |
| Three-term BF16 or TF32 with FP64 flush, or integer-sliced dense: options B, B′ and C (1) | ~1.3 s (projection), only with the larger panel; less on the phases that pass today | 1–3 weeks | medium; new bytes must pass the panel | none |
| Larger panel with intervals (5) | no speed by itself; required for normalized ingress, router and every hosted dense phase except output | days, plus slow CPU reference runs | high | owner approval |
| Attention attribution (15) | up to ~0.3 s | days | unknown | none |
| BF16/FP8 dense or FP8 model format (1) | ~1.6 s minus what A–D deliver | weeks | low on the current panel | yes |

The Dec 6 plan combined a seam fix, a hypothetical routed speedup and option A. Those were proposed levers,
not additive measured savings; neither that projection nor the follow-up’s aggregate estimate is a current
request forecast.

## 5. Decisions requested from the project owner

1. **Panel design (Issue 5).** Approve a larger panel with absolute targets and confidence intervals, limits
   unchanged.
2. **Prefill kernel architecture (Issue 3).** Approve the one-phase comparison, and the AGENTS.md change if
   per-op kernels win.
3. **Expert movement (Issue 6).** Hard requirement for the prefill lane, or serving only?
4. **Hosted admission and CPU budget (Issue 8).** Should reclaimable file cache count as usable memory?
5. **Infrastructure (Issue 9).** Profiling counter access.
6. **Targets (Issues 11, 12).** Adopt the PCAI vLLM deployment as reference and approve a same-prompt run.
7. **Deferred: dense arithmetic (Issue 1).** Only if options A–D fall short.

## 6. Suggested order of work (Dec 6)

Status of each step: see [Status (Dec 9)](#status-dec-9) at the top.

1. Bisect the chunk seam, TP2 first.
2. Start the larger panel in parallel. The CPU reference runs are slow, and step 5 needs the panel for most
   dense phases.
3. Two leaf benchmarks: ping-pong `wgmma` MoE with a bit check, and dense options A, B and B′ against the
   current FP64 tile.
4. Megakernel against per-op kernel on one phase.
5. Build what steps 1, 3 and 4 confirm; certify per topology.
6. Hosted lane plan; movement payback study.

## 7. Arithmetic identities (moved)

The prefix-cache arithmetic-identity audit and its repair are now in
[`DEEPSEEK_V4_PREFILL_ARITHMETIC_IDENTITY.md`](DEEPSEEK_V4_PREFILL_ARITHMETIC_IDENTITY.md), with the same
section numbers 7.1–7.9.

## 8. References

- Follow-up with kernel-level proposals: [`DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md`](DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md)
- Fixed-K contract: `src/v2/kernels/common/FixedKProjectionContract.h`
- Host-local historical notes and receipts: `PREFILL-HANDOFF-2026-12-06.md`,
  `STRUCTURAL-GAP.md`, `FIXED-K-OUTPUT-DESIGN.md`, `PREFILL-ROOFLINE-GOAL.md`, `HOSTED-PREFILL-EVIDENCE.md`,
  `fixed-k-panel-gate.json`
- Published commits on `feat/deepseek-v4-flash-vision`: `fa47965ee`, `adb825d29`, `be959e9d6`
