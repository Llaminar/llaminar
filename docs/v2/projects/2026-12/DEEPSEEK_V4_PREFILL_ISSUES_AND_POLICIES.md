# DeepSeek-V4 prefill: status, engineering backlog and open decisions

## Dec 9 measured update

**Use the [Dec 9 measurement dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md) for current evidence and priorities.**
On stock M17 Release (`da70b7ff0`), explicit 4,096-row buckets and segments cut engine prefill from about
5.13 to 4.34 s on the 4K-A ABBA and from 44.56 to 38.60 s in one 32K-A pair, at **+3,614 MiB sampled
request peak per GPU**. Both stock bucket pairs matched all 129,280 terminal FP32 words on their respective
fixed tapes. This does not qualify a default change or hosted use. The old **~18× seam inference is invalid**:
historical TP2 compared b512/b4096 on `f924bd93`; hosted compared b512/b1024 on `304c4142`.

Prioritize the resident **post-FFN**, then **ingress**, and track **long-context attention** as its late-chunk
cost rises. Private router and shortlist candidates now have narrow real-request results, not shipping
changes or fleet qualification. The owner-attested vLLM reference is client streaming TTFT, not Llaminar
engine prefill; no matched cross-engine run or vLLM 32K point exists in this record.

---

**Historical record follows:** Dec 6, 2026, revision 4 (PCAI host, 2× H100 NVL, 2× Xeon Gold 6530), with later
arithmetic-identity notes in §7. Old rankings, proposals and projected savings in §§1–6 are retained for
context, not current measurements or a work order. Receipt names refer to host-local evidence, not repository files.

**What changed in revision 2.**
- Revision 1 (commit `0097f538c`) concluded that the prefill gap is mainly caused by project policy. That
  conclusion was overstated. Section 2 reclassifies every issue.
- It adds the sealed timing of the published build `be959e9d6` (section 1).
- It takes in [`DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md`](DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md), which was
  written against revision 1 and reaches the same correction from the kernel side. Issue numbers are unchanged,
  so its references still resolve.

**What changed in revision 4.**
- Final sealed timings of `be959e9d6` on both lanes (section 1). The TP2 values are now the `prefill_seconds`
  of the verdict; revision 3 quoted client wall time (27.08 s and 6.14 s).
- The panel instrument work that Issue 5 asks for has started: the paired panel is reproducible from the
  repository and reports prompt-level uncertainty.

**What changed in revision 3.** Three corrections after checking the follow-up against the lane's own code:
- the three-term BF16 failure has a different cause than the follow-up states (Issue 1);
- the earlier exact `wgmma` probe was too weak to count as evidence against that approach (Issue 2);
- the larger panel is on the critical path for the dense speedup, not a side task (Issue 5, sections 4 to 6).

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

For current priorities use the [Dec 9 dashboard](DEEPSEEK_V4_PREFILL_DEC09_DASHBOARD.md#issue-disposition-and-next-gates).

1. Bisect the chunk seam, TP2 first.
2. Start the larger panel in parallel. The CPU reference runs are slow, and step 5 needs the panel for most
   dense phases.
3. Two leaf benchmarks: ping-pong `wgmma` MoE with a bit check, and dense options A, B and B′ against the
   current FP64 tile.
4. Megakernel against per-op kernel on one phase.
5. Build what steps 1, 3 and 4 confirm; certify per topology.
6. Hosted lane plan; movement payback study.

## 7. Durable prefill-arithmetic identities versus actual selection (A3 source audit)

A3 option (b). Pinned commit `5abcc279700d010febb09d4e98100397f8807f2d` (rebased onto `0f5fb3f8e`;
src/ and Dockerfile byte-identical between the two — verified; all file:line read there). Docs only:
nothing built or run; nothing cross-device qualified.

### 7.1 The matrix

Producer (all three fields), `DeviceGraphOrchestratorPrefixCache.cpp:4467-4478`, inside
`if (graph_builder_->architectureName() == "deepseek4" && state_.device_id.is_cuda())`: constant strings
pushed into `material.runtime` — `"counted-hopper-bf16-fixed-k64-fp64-partitions-v1"` (output `:4469`),
`"counted-hopper-bf16-fixed-k64-fp64-device-only-v1"` (shared `:4471`, query `:4473`). Inputs: architecture
name and `is_cuda()` only.

The material is not finished there. `PrefixCache.cpp:4673-4674` runs
`graph_builder_->appendPrefixCacheFingerprintMaterial(material)`: `DeepSeekV4Graph.cpp:667-676` calls the
base (`:669`) and adds `dsv4.prompt_image_publication=rooted_broadcast` only for dense TP with prompt
images; `Qwen35MoEGraph.cpp:889-926` adds `material.moe` graph fields (num_experts/top_k/
portable_runtime_version/owner_order/owner_participant_index/owner_participant_count, `:890-897`), then
either `expert_overlay.plan.enabled=false` (`:901-903`) or `appendExpertOverlayPlanFingerprintFields`
(`Qwen35MoEGraphInternal.h:1473-1550`: enabled/topology/continuation_domain/effective_base_model_domain/
shared_expert_domain/residency_policy/owner_order/continuation_spec.*/dense_domain.*/expert_domain.*/
routed_tier.*/placement.*; per domain backend, compute+assignment policies, owner_rank, participant
addresses (`appendAddressVectorFields`, `:1407-1415`), ranks, weights), and either
`expert_overlay.runtime.enabled=false` or `appendExpertOverlayRuntimeFingerprintFields` (`:1552-1617`:
current_world_rank; per domain backend/policies/primary_participant(+device/world_rank(_known))/owner_rank/
primary_is_local/primary_owned_by_current_rank/local_reachable_for_mvp; per participant address/
participant_index/world_rank(_known)/owned_by_current_rank/locally_addressable/local_device; routed_tier.*). Head-mix from a typed config value
(`:4481-4482`). Fields are sorted by (name, value) and FNV-hashed into `parts.runtime`
(`PrefixCacheFingerprint.cpp:161-180,215-225`) under `"prefix-cache-v19"` (`:277-299`); overlay fields hash
in `parts.moe`.

**Row 1 — `deepseek4_prefill_output_arithmetic`** (prefill attention output: low-rank stripe `wo_a` +
full-width `wo_b`, `CUDADeepSeekV4PrefillOutputTiles.cuh`).
(a) Binds "counted Hopper BF16 fixed-K64 FP64 partitions v1". (b) Selection `:101-108`: `countedHopper =
owner.count && sm_major == 9 && sm_minor == 0`; `if (countedHopper && a.format == WeightFormat::BF16)` sets
the stripe reader `CountedFixedKDouble` (`:102-104`); `fullReader = countedHopper && kind == BF16 ?
CountedFixedKDouble : Original` (`:108`). Inputs: device-counted authority presence (`DeviceRowRange.h:71-79`), runtime sm
(`CUDAHardwareMetadata.cu:73,87`), prepared weight kind per projection (`CUDAResidentProjectionWave.cuh:304-317`).
(c) CAN DISAGREE (SM and weight-kind axes, 7.2 ii/iii): non-Hopper — both readers original FP32 while the
key says `counted-hopper`; Hopper + Q8_0 stripe — `PipelinedQ8` (`CUDADeepSeekV4PrefillQ8OutputTile.cuh:30-36`).
Concrete case: device-only counted prefill, A100 vs H100 — identical key (no SM field; the
single-participant key has only `"device"="CUDA:0"`, `PrefixCache.cpp:4528-4529`), A100 original FP32, H100
counted FP64.

**Row 2 — `deepseek4_prefill_shared_arithmetic`** (dense shared expert Gate/Up and Down of prefill
post-attention).
(a) Binds "counted Hopper BF16 fixed-K64 FP64, device-only". (b) Selection
`CUDADeepSeekV4PrefillPostAttentionProgram.inc:556-559`: `fixedKDouble` argument =
`!std::holds_alternative<ColocatedCPUPostAttention>(b.boundary)`; inside `:335-337`: `hopper = sm_major == 9
&& sm_minor == 0; gateUp.fixedKDouble = hopper && !gateUp.packs; down.fixedKDouble = hopper && !down.packs;`.
Inputs: boundary role, sm, per-wave `packs` (`CUDAResidentProjectionWave.cuh:317`).
(c) CAN DISAGREE on (i) SM (as Row 1); (ii) weight kind — any packed Q8 member sets the whole wave; (iii)
un-hashed hosted setup facts (7.2 i): `debugEnv().moe_expert_overlay.dense_transfer`
(`Qwen35MoEGraph.cpp:1589-1590`) — sparse: `ColocatedCPUPostAttention` boundary, FP32 chain; dense:
`hostedTopology` nullopt → device-only boundary, counted FP64 on Hopper-BF16 — same key.
Standard hosted families are key-fixed (7.1). Draft/verifier: factory members, never the
archive writer (7.2 iv). Concrete case: one CPU-tier plan, DebugEnv sparse vs
dense — sparse archives FP32 shared bytes, dense runs counted FP64, key identical.

**Row 3 — `deepseek4_prefill_query_arithmetic`** (ingress Q_B projection wave, `CUDADeepSeekV4PrefillIngress.inc`).
(a) Same device-only literal. (b) Two-step. Graph owner sets the typed enum only for non-hosted counted
prefill (`DeepSeekV4Graph.cpp:875-876`): `if (prefill_rows && !hostedDispatchTopologyForForward(device).has_value())
prefill_rows->queryArithmetic = ...CountedHopperFixedKDouble;` (default `OriginalFP32`,
`...PrefillIngress.h:29`). Launch admission (`...Ingress.inc:333-341`): `if (extent.count && !draftMixer &&
queryArithmetic == CountedHopperFixedKDouble) { ... query.fixedKDouble = sm_major == 9 && sm_minor == 0; }`.
Inputs: `ExactPrefillIngressRows::from` (`DeepSeekV4DecodeIngressLowering.cpp:37-50`); hosted topology
(`Qwen35MoEGraph.cpp:1581-1593`, incl. `dense_transfer` `:1589-1590`); sm; counted finish admission
`counted_query::admits` (`...Ingress.inc:292`; `CUDADeepSeekV4PrefillQueryNormRope.cuh:15-18`) — else the
seal throws.
(c) CAN DISAGREE on the same axes as Row 2; concrete case: sparse vs dense under one plan — same key,
actual query FP32 vs counted.

Coverage:

- Heterogeneity inside one phase: stripe/full independent (Row 1); gate/up one wave one flag (Row 2);
  query projection vs counted-warp vs fixed-CTA finish (Ingress:139-146, `:303`).
- Shape/count restrictions: counted authority (pointer presence); Q8_0/alignment predicate (Row 1);
  `counted_query::admits` (Row 3, throw); routed experts switch engine at `rows <= maximum_verifier_rows`
  (`CUDAMoEBatchInvariantPolicy.h:55,109-113`; used `CUDAMoEKernelExecution.cpp:1122-1129` and draft
  `CUDADeepSeekV4DraftPostAttention.inc:242`) — no field covers the routed path.
- Fixed draft / DSpark families: draft = fullyActive + `false` shared + `!draftMixer` (above); verifier
  exact-program constraints `...Program.inc:135-143`; specializations `CaptureTape/ExactVerifier`
  (`CUDADeepSeekV4PrefillPostAttentionProgram.cuh:170`) share the same projection leaves; MTP geometry is
  hashed when a DSpark endpoint exists (7.2 iv).
- Hosted vs device-only: shared gates on the boundary (Row 2), query in the graph owner (Row 3); output
  does not gate on hosted (`DeepSeekV4Graph.cpp:1034`),
  consistent with "FP64 output published on all topologies" (Issue 1).
- SM90 vs non-Hopper trap branches: host flips `fixedKDouble`; device sides trap —
  `CUDADeepSeekV4PrefillOutputTiles.cuh:193-196,225-229` (`__CUDA_ARCH__ != 900 ... __trap()`),
  `CUDAResidentFixedKDoubleTile.cuh:31-33`.

### 7.2 Family contract versus single path — per axis

All three literals are versioned (`-v1`) and two carry a rule in the name (`device-only`); the comments at
`:4470` and `:4472` name the hosted member ("hosted keeps FP32"). Per axis:

(i) **Hosted vs device-only** — standard families: MEMBER FIXED BY KEY FACTS. No-overlay
device-only: `expert_overlay.plan.enabled=false` + `runtime.enabled=false` (`Qwen35MoEGraph.cpp:901-903,
918-920`), and the selector's first gate is the same plan absence (`:1584-1586`); overlay-with-CPU-tier:
the plan/domain/runtime fields (7.1) hash the CPU member, StaticOwner policies, single-participant
continuation, rank 0/current_world_rank and the continuation domain (`hostedTopology` gates,
`DeepSeekV4ResidentAdmission.h:72-88`). Residual, NOT IN THE KEY: `dense_transfer`
(`Qwen35MoEGraph.cpp:1589-1590`); `OrdinaryResidentRequest::from` (`DeepSeekV4ResidentAdmission.h:33-36`:
`request_capacity != 1 || retainsMTPGraphCapacity(mtp)`, `RuntimeConfig.h:1066`:
`mtp.enabled || mtp.graph_capacity_draft_tokens > 0` — `max_request_count` and
`graph_capacity_draft_tokens` are not hashed, `mtp.enabled` is); the overlay MPI world size (rank is
hashed, world size is not). These sub-axes assert one path but can run the other under one key. The FP32 "hosted" member is selected by the serial colocated-ticket predicate — world 1, rank 0,
SparseTokenRows, capacity 1 without retained MTP graph, single-participant StaticOwner continuation
(`DeepSeekV4ResidentAdmission.h:33-36,72-88`; `Qwen35MoEGraph.cpp:1584-1593`) — NOT by "a CPU expert tier
exists"; other CPU-tier setups take the device-only member (counted FP64 shared/query on Hopper BF16). The panel's two-topology coverage of those setups is NOT DETERMINED (outside this audit).
(ii) **SM family** — NOT IN THE KEY, asserted single path ("hopper"). Only device fields: `"device"="CUDA:0"`
(`PrefixCache.cpp:4528-4529`; `DeviceId.h:159-171` — backend + ordinal only) and overlay
`primary_device`/`local_device` (same toString); nothing hashes `sm_major`/`sm_minor` or compiled arch.
(iii) **Prepared weight kind** — NOT IN THE KEY, fixed at archive scope: model artifact identity
(`sha256FileSetIdentityHex`, `PrefixRestore.cpp:500-518`) names the archive (`<identity>.kvcache`,
`DiskPrefixStorageBackend.cpp:1041-1049`); the key's model part carries
architecture/shape only (`material.model`, `PrefixCache.cpp:4444-4451`). One model ⇒ one member per
archive; another quantization ⇒ another archive (no key collision). Legitimate at archive scope; the three
fields alone do not express it.
(iv) **Row authority (fixed draft / exact verifier)** — their outputs do not write the archived prefix
state; MTP family geometry is hashed when a DSpark endpoint exists (`material.mtp` :4557-4590).
The draft/verifier FP32 memberships are factory constants that the fields never name: NOT DETERMINED whether a durable identity must name them (determiner: an
MTP-vs-serial gate on archived state). Routed-expert arithmetic is covered by no field (Coverage).

### 7.3 When the facts are known

Setup-time, BEFORE prefix lookup (first build `DeviceGraphOrchestratorPrefixRestore.cpp:285-318`; identity
cached model-lifetime while the MoE epoch is unchanged, `:302-315`) and BEFORE graph capture: arch +
`is_cuda`; head-mix policy (`DeepSeekV4Graph.cpp:89-92`); sm (`CUDAHardwareMetadata.cu:111-115`); weight
kinds (PreparedWeightStore); overlay plan+MPI context (setup); request capacity+MTP policy (config);
DebugEnv (sealed at startup; `dense_transfer` `Qwen35MoEGraph.cpp:1589-1590`); compile-time `CUDART_VERSION >= 13000` gates
`__CUDA_ARCH__` per cubin. Per-forward EVALUATION only (graph build): `hostedDispatchTopologyForForward`
reads `forward_input_construction_` and re-checks `OrdinaryResidentRequest::admits`
(`Qwen35MoEGraph.cpp:1585-1587`; `DeepSeekV4ResidentAdmission.h:49-53`) — constants of the admitted family: the hosted outcome is fixed per setup, evaluated during capture,
never after lookup. `prefill_rows`/`b.boundary`/shared-vs-verifier presence and captured routed-engine rows
(`CUDAMoEKernelExecution.cpp:1122`) are capture-time. A truthful identity can use the setup-time
facts.

Compiled support: image default `ARG LLAMINAR_CUDA_ARCHS="80;86;89;90"` (`Dockerfile:52`), exported as
`CUDAARCHS` (`:82`) and passed as `-DCMAKE_CUDA_ARCHITECTURES` (`:544`) — the default image includes an
sm_90 target; a bare local configure defaults to `86` (`src/v2/CMakeLists.txt:216-218`; `:262-277` requires
at least one SM80+ target, no sm_90 requirement). Which arch list a deployed image was built with is NOT DETERMINED here; without sm_90 the host-side flip is a
guaranteed `__trap()`, never a silent change.

### 7.4 The repaired head-mix contract as control (nonregression reference; no change)

One typed policy value, frozen once before graph build from the default device (`DeepSeekV4Graph.cpp:89-92`). One hashing authority: `appendDeepSeekV4HeadMixArithmeticFingerprintField`
rejects invalid or duplicate policies (`PrefixCacheFingerprint.cpp:97-110`) and records the stable name
(`prefillProjectionArithmeticName`, `PrefillProjectionArithmetic.h:31-40`); a legacy pre-contract material
therefore hashes differently and is never restored. The selector
consumes the same frozen value through `headMixStageArithmetic(family, rows, device)`
(`DeepSeekV4HeadMixArithmetic.h:37-55`): M>1 returns the family contract, M=1 keeps the Ordinary selector
; an ownership mismatch throws instead of trusting two predicates; the consumer
validates the typed declaration (`GEMMStage.cpp:266-273`). The identity is family-level, never keyed on the last executed M (`GraphTypes.h:151-152`). This is the
pattern the three fields do not follow.

### 7.5 Planned-change key table (per-family byte identity; no global flush)

| Family | Field today | Truthful member | Bytes | Old key on restore |
|---|---|---|---|---|
| H100 device-only counted, all-BF16, no overlay | `counted-hopper-...v1` (all three) | same | CHANGED (SM-family member fact, §7.8) | wrong hit possible TODAY across SM; after fix: miss |
| H100 hosted (CPU-tier plan) | `...device-only-v1` shared/query | SAME (family name; member resolved from key-visible plan facts) | SAME | unaffected |
| Non-Hopper CUDA | `counted-hopper-...v1` | original FP32 members | CHANGED (all three) | wrong hit possible TODAY across SM; after fix: miss |
| CPU deepseek4 | no fields | no fields | SAME | unaffected |
| Q8_0-stripe / FP32-full model (per archive) | `counted-hopper-bf16-...v1` | pipelined-Q8 / original members | CHANGED in that archive | miss; no cross-model collision today (7.2 iii) |
| Same plan, dense vs sparse / capacity ≠ 1 / MTP graph retention / world ≠ 1 | `...v1` literals | member per setup fact | CHANGED for divergent setup | wrong hit possible TODAY (same key); after fix: miss |

One name per member (an explicit hosted literal) would change those bytes; not required. History: the fields
came with the 2026-12-06 counted commits (`15c7fc596`, `adb825d29`, `be959e9d6`); earlier keys miss.

### 7.6 Planned tests (named)

- Producer, device-free, hook covered: `V2_Unit_DeepSeekV4PrefillIdentityMemberFacts` — a fixture (arch, is_cuda, plan absent/CPU-tier/GPU-only, dense/sparse) runs
  through `appendPrefixCacheFingerprintMaterial` (7.1): material carries the hosted-determining fields, identity bytes == member facts.
- Golden bytes, device-free: `V2_Unit_PrefixCacheFingerprintDeepSeekV4GoldenBytes` — the unaffected family
  hashes to a recorded byte-identical key before and after the change.
- Producer/consumer, real path: `V2_Integration_DeepSeekV4PrefillArithmeticIdentityH100` — per admitted
  topology (device-only counted, hosted, Q8-mixed): identity members == admitted kernels; needs real H100 +
  model (PCAI host).
- Consumer, device-free: `V2_Unit_DeepSeekV4PrefillSelectionPredicates` — the predicates over (sm,
  counted/fullyActive, weight kinds, boundary, dense/sparse).
- Restore, device-free: `V2_Unit_PrefixCacheFingerprintDeepSeekV4LegacyMiss` — with vs without the three
  fields (and head-mix): different keys (old-key miss, no flush).
- Restore, real path: `V2_Integration_DeepSeekV4PrefillArithmeticRestoreCrossFamily` — changed-member
  archives (hosted shared/query, non-Hopper) restore as misses, cross-SM and dense/sparse wrong-hit
  candidates proven or disproven; needs H100 + non-Hopper (or a sanctioned fixture).
- UNKNOWN: which arch list a deployed image was built with (release record); whether TP2 denseGrid/sharded
  lanes (`DeepSeekV4Graph.cpp:1025`, `DeepSeekV4PostAttentionLowering.cpp:1121-1126`) select the same members
  in every lane (TP wiring trace); whether a durable identity names draft/verifier arithmetic (7.2 iv).
### 7.7 Recommendation

The audit supports resolving each field as a versioned family contract from setup-time facts, following the
head-mix control (7.4). Per family this preserves bytes where the truth matches: the H100 device-only
counted no-overlay family gains an SM-family member fact (bytes change, old keys miss, §7.8); CPU
keeps its bytes exactly. The standard hosted family also keeps bytes: its key is already distinct
(plan/domain fields) and its member is resolved from key-visible facts, so the literal stays the family
name (one name per member would change those bytes; not required). New key material is needed only for the un-hashed setup axes — `dense_transfer`, request capacity /
MTP retained-graph capacity, overlay world size — the only today wrong-hit candidates on the hosted axis,
and for SM/compiled arch (a missing sm_90 cubin is a crash by trap design) and weight-kind members of
models whose mix is not all-BF16. No global
flush: old keys miss where the truthful member moves, unaffected families keep bytes. No dispatch or
arithmetic change is proposed.

### 7.8 Reachability and restore directions (M14)

Source + retained receipts only; nothing built or run; nothing cross-device is qualified. Pinned commit
`ecc5c0420ec9a040c2fc558fa18e871206402f16` (fetched; worktree clean). Receipts read in place under `receipts/`; file/field names and hash prefixes only. Keys:
`P`=.../orchestrators/DeviceGraphOrchestratorPrefixCache.cpp; `D`=models/deepseek4/DeepSeekV4Graph.cpp;
`A`=models/deepseek4/DeepSeekV4ResidentAdmission.h; `Q`=models/qwen35moe/Qwen35MoEGraph.cpp; `RC`=execution/config/RuntimeConfig.h; `FFN`=models/qwen35moe/Qwen35MoEGraphFFN.cpp;
`PPr`=kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttentionProgram.inc; `In`=kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.inc;
`Lo`=stages/deepseek4/DeepSeekV4PostAttentionLowering.cpp; `MS`=stages/MoEExpertComputeStageOverlay.cpp; `DD`=models/deepseek4/DeepSeekV4DenseCUDADomain.h;
`HA`=moe/MoEOverlayHostedDispatchArena.cpp; `I`=models/qwen35moe/Qwen35MoEGraphInternal.h; `WS`=loaders/PreparedWeightStore.cpp; `PL`=execution/prefix_cache/PrefixPayloadLayout.cpp;
`R`=.../orchestrators/DeviceGraphOrchestratorPrefixRestore.cpp; `K`=execution/prefix_cache/DiskPrefixStorageBackend.cpp.

#### Part A: per-participant reachability

| Row | Status | Evidence class | Deciding fact (file:line, quoted) | Computed by |
|---|---|---|---|
| A1 serial colocated ticket (control) | PANEL-OBSERVED (topology/path/outputs; member inferred) | OBSERVED: path+topology receipts + bank comparison (below); member: CODE-BASED INFERENCE (FP32); DIRECTLY OBSERVED: NONE | gates pass: `A:33-36`, `A:60-62` `if (world_size != 1 \\|\\| rank != 0 \\|\\| transfer != ...SparseTokenRows) return std::nullopt;`, `A:72-88` StaticOwner single-participant continuation, `Q:1581-1593` | `Lo:980-984` `hosted_ ? ColocatedCPUPostAttention{...}`; shared FP32: `PPr:556-559` `!holds_alternative<ColocatedCPUPostAttention>`; query `OriginalFP32` (`D:875-876`/`In:333-341` not entered) |
| A2 request capacity > 1 | REJECTED AT ADMISSION | observed: none | `D:714-717` `if (batch_size != 1) throw ... "exactly one request per graph"`; capacity == batch (`InferenceRunnerFactory.cpp:3291`, `OrchestrationRunnerOverlay.cpp:4337` `std::max(1, batch_size)`) | no graph, no archive writer |
| A3a dense TP (TP2) + MTP/retained capacity | REJECTED AT ADMISSION | observed: none | `D:728-738` gate has `!request \\|\\| ...` → throw "sharded attention requires an ordinary full-depth captured CUDA continuation"; `from` nullopt (`A:33-36`, `RC:1063-1070`) | no TP2 graph under MTP |
| A3b non-TP + MTP/retained capacity | POSSIBLE / UNPROVED | observed: none | `D:1126-1128` `if (!hosted && !resident && !cuda_prefill_tape_) return;` reachable; missing: runner acceptance evidence/receipt for an MTP-enabled DSV4 prefill family (panel receipts MTP-free) | if reached: base-FFN note; verifier lane resident (`D:1066-1070`) → native packed triplet (`Lo:1024-1046`); tape `D:1138` throws |
| A4 overlay world>1 / rank!=0 | POSSIBLE / UNPROVED | observed: none | `A:60-62` world/rank gate → not hosted; no admission/execution evidence or receipt for a DSV4 overlay family with a CPU capacity domain on another rank (receipts are world 1) | if reached: base-FFN note + overlay protocol (`FFN:505-508` ParticipantAssigned) |
| A5 dense transfer | POSSIBLE / UNPROVED | observed: none | `A:60-62` `transfer != SparseTokenRows` → nullopt (`Q:1589-1590`); no dense-family receipt/startup evidence | if reached: base-FFN note + dense overlay channels |
| A6 GPU-only overlay (no CPU tier) | POSSIBLE / UNPROVED | observed: none | `HA:48-51` `if (topology.cpu_members.empty()) return std::nullopt;` → not hosted; no receipt for a GPU-only overlay family | if reached: base-FFN note + singleton-overlay native lowering (`FFN:447-497`) or ParticipantAssigned |
| A7 TP2 device-only (control) | PANEL-OBSERVED (topology/path/outputs; member inferred) | OBSERVED: path+topology receipts (both participants, per-device `ffn_sum`/`wo_b_sum` tags) + bank comparison (below); member: CODE-BASED INFERENCE (counted FP64); DIRECTLY OBSERVED: NONE | `D:1102-1123` `hasDenseAttentionTP()` → `lowerPackedPostAttention(... LocalIntermediateShard)`; `D:728-738` `from()`+`admits`; `DD:40-43` one-domain check passes | per participant (both evidenced): `Lo:1121-1126` `LocalIntermediateShard`; `DeviceOnly` (`Lo:980-984`) → shared/query counted FP64 (`PPr:335-337`, `In:333-341`) |
| A8 TP2 + CPU tier | REJECTED AT ADMISSION | observed: none | `DD:40-43` `if (!plan.usesExpertOverlayAuthority() \\|\\| plan.domains.size() != 1 \\|\\| ...)` throw "requires one unified full-depth tensor-parallel CUDA continuation and expert tier" — a CPU capacity domain is a second domain; also enforced at planning (`TPPPValidator.h:253,324`) | no such graph; not a panel topology |

Base-FFN note (A3b-A6): shared = the stage's three prepared GEMM kernels via `gemmKernel`
(`MS:248-250`→`WS:659-668` "Phase 8: Direct kernel resolution"), i.e. whichever engine was built for the
binding's weight kind on that device; no fixed-K FP64 flag on this path (general chain below). Query
counted FP64 (`D:875-876`→`In:333-341`).

**Evidence, in place** (`b2-queryDevice-be95/frozen-panel/`): `*.path.json` fields `topology`, `captured_cuda_participants` (2 / 1), `cpu_routed_entries` (0 / 23863), `loaded_expert_tiers` (1 / 2); `*.perf.json` — tp2 `full_graph_capture_stage_types` + `stages` tags `layerN_wo_b_sum`/`layerN_local_ffn/ffn_sum` on both CUDA devices; hosted `segmented_graph_capture_stage_types`, `cpu_native_quantised_grouped_moe_fused_ffn_calls` (cpu), `moe_routed_grouped_decode_equivalent_prefill_rows`; `*.log` — "NVIDIA H100 NVL" x2 / x1.

**Bank evidence** (sha256 of the three bank `.f32` files in order, first 12 hex):
HOSTED — 5944e7405716 at fa47, adb8, be95 (identical across pins); d8ee (FP64 shared on all) 04313aff5ba0;
e6b4 (FP64 query on all) 3f978f743b6d. TP2 — fa47 ac7ada8b2c31; adb8 efa4f5f760e5 (= d8ee TP2 efa4f5f760e5);
be95 d821ac880a60. The hosted banks byte-identical at the three pins and the TP2 banks changing at each FP64 commit are
CONSISTENT WITH and support the attribution; they do not by themselves prove an internal member executed
(identical bytes could in principle come from two members agreeing; a change shows that something on the
path changed between two pins differing only in that commit). Isolation: fa47965ee→adb825d29 is ONE commit touching only the shared gate (5 files, +77/−10: prefix key
field, shared-expert/wave/post-program, draft; `git show --stat`), adb825d29→be959e9d6 likewise only the
query selection (8 files, +85/−1, all ingress/query files + the query key field). Not shown: any other setup; identification by comparison, not by a counter (no fixedKDouble/FP64
PerfStats counter); `logits_sha256` is not a bank hash — it is the observer
`logits.json` digest (`verify-fixed-k-native.py:59`), differing between adb8/be95 hosted while the banks
are identical; `timing-*.driver.log` empty (exit 2).

**Priority-1 answer** (statuses): FP64 query/shared with CPU-hosted routed experts — A4
POSSIBLE/UNPROVED, A5 POSSIBLE/UNPROVED, A3b with a CPU tier POSSIBLE/UNPROVED (query FP64 + shared general chain; CPU tier remote / dense / MTP family); A8: no (REJECTED). Device-only, non-panel: A6 POSSIBLE/UNPROVED (query FP64, shared general; no CPU tier), A3b without a CPU tier
POSSIBLE/UNPROVED (same). Panel-observed — A1: FP32 shared+query with the CPU-hosted service; A7: counted
FP64 shared+query, no CPU tier. The general chain is not merely "no fixed-K" (base-FFN note): BF16 shared weights → `FLOATING_POINT`
preparation kind (`resolveGemmPreparationKind`, KernelFactory.cpp:3182-3186), CUDA resolution via
`PhaseCGemmDeviceEngine::resolveKernel` (KernelFactory.cpp:3081-3114; engine via `getOrCreateGemmEngine` :3126-3166); engine class + accumulation NOT DETERMINED (Unknowns).

#### Part B: legacy-key restore directions

Namespaces (`R:496-511,517-522`; `K:1041-1049`, reopen `K:1313-1315`): archive = `disk_dir/(sha256(model
artifact paths)).kvcache` — model file-set identity only, no host/device/build/SM binding; a disk
directory can be shared or moved across hosts and device types (plain path, advisory lock `K:2162-2165`).
RAM tier: process-local only (`R` rebase `ram_entries`; no cross-process sharing) — one process = one
topology, cannot host two writers. Discriminator: record metadata stores `device_type`/`device_ordinal`
(`K:390-391`) but restore lookup `K:2181-2186` + `PL:268-...` compare KV geometry/precision only — device
fields are never checked and no arithmetic/SM stamp exists anywhere (record fields enumerated: KV/MTP
geometry+precision, hybrid, dspark `kWireVersion`).

| Writer family → reader family | Restore possible? | Excluding check |
|---|---|---|
| non-Hopper (original FP32) → Hopper (counted FP64), same model artifact | YES — wrong hit TODAY | none: key identical (`P:4467-4478` constants, `P:4528` `"device"=CUDA:N` = backend+ordinal only, `DeviceId.h:159-171`; TP `P:4516-4522` no device field), layout match device-blind |
| Hopper → non-Hopper | YES — wrong hit TODAY | none (symmetric) |
| dense(sparse key) → sparse reader | YES — wrong hit TODAY | none (`dense_transfer` not in key; plan fields equal) |
| capacity>1 writer | no writer (A2) | - |
| world>1 / rank!=0 → world 1 | MISS | key differs (participants/world ranks hashed, `I:1473-1550,1552-1617`) |
| MTP → non-MTP | MISS | `P:4557-4563` mtp enabled hashed; different key |
| GPU-only overlay (A6) → TP2 device-only | NOT DETERMINED | A6/A7 plan-byte equality unproven |
| CPU | unaffected | CUDA fields absent; no SM axis |

Verdict: no discriminator excludes the incompatible legacy writers → VERSIONED MISS for the SM axis
(including SM90 device-only: an A100 writes under the same key) and for the dense axis; old keys miss; no
global flush; key bytes change for those families only. SM members are provably different arithmetic
(`PPr:335-337`, `In:333-341`) — an arithmetic axis, not an identity-vs-compiled-support confusion;
compiled-support facts (7.3) remain separate.

#### Part C: options, tests, unknowns

Options (smallest first): (1) new key material — SM-family and dense member facts in the three fields' next version, from
setup-time facts (7.3); (2) admission check that uncertified combinations write no archive;
(3) narrower selectors — restrict the FP64 selectors (`PPr:335-337`, `In:333-341`) to the panel-observed
families (no-peer device-only / TP2 one-domain / serial-hosted). Nothing implemented.

Tests: every POSSIBLE/UNPROVED row is decided by the admission predicates (header-only pure functions — `OrdinaryResidentRequest::from/admits/hostedTopology` (`A:33-36,49-53,60-88`) and `DenseCUDADomain::bind`
(`DD:40-77`, also `TPPPValidator.h:253,324`) → one device-free unit `V2_Unit_DeepSeekV4ResidentAdmissionPredicates`
over fixtures (capacity, MTP config, world size, rank, transfer, plan domains) == host/not-hosted and
dense-TP one-domain accept/reject; plans are plain config data. Existing fixtures: NOT DETERMINED; graph construction for these setups needs a device (CUDA backend +
hardware metadata) — not device-free today. Key-side device-free tests from 7.6 stand (`...IdentityMemberFacts` with SM90/A100/dense fixtures, `...LegacyMiss`, `...GoldenBytes`); device later: `...RestoreCrossFamily` (H100↔non-Hopper) and one run per POSSIBLE family.

Unknowns: whether A6 plan bytes equal A7's; whether A3b/A4/A5 base-path runs ever wrote
archives (no execution records); which engine serves BF16 shared weights on CUDA here, and its
accumulation order/precision (kernel class resolved by `PhaseCGemmDeviceEngine::resolveKernel`, KernelFactory.cpp:3081-3114; NOT DETERMINED).
### 7.9 Identity repair (M15)

What the identity IS: the three values are resolved from pre-lookup
builder facts (boundary family, SM, row authority, ordered TP roster) through
the SAME pure rule functions the selector sites call; no hardware run has
observed the selected member. ONE authority: the resolver calls the same pure
rule functions
(`kernels/deepseek4/DeepSeekV4PrefillArithmetic.h`: counted-Hopper predicate,
output/shared/query rules, query policy function) composed over three mutually
exclusive config-level family predicates (dense TP / hosted / resident, split
out of `hostedDispatchTopologyForForward` and
`declaresResidentLocalWholeExperts`). The resolver header is compiled by CUDADeepSeekV4Kernels.cu and pulls
<span>/<string>/<vector>/<optional> + inline std::string functions: host-only,
no device-instantiation change expected (six targets, unchanged spill guard). The three constant strings are gone; the builder hook gathers roster facts and
composes the resolved values. Old -> new (every CUDA DSV4 family; no
grandfathering):

| Role | Old | New value (family) |
|---|---|---|
| output | ...partitions-v1 | counted-...-partitions-v2 (sm90); original-fp32-family-v2 (else) |
| shared | ...device-only-v1 | counted-...-device-only-v2 (S0 sm90); original-fp32-colocated-cpu-family-v2 (S1); original-fp32-family-v2 (S0 non-sm90); prepared-general-family-v2 (S2); exact-verifier-native-triplet-family-v2 (S3b) |
| query | ...device-only-v1 | counted-...-fp64-v2 (S0/S2 sm90, arithmetic name); original-fp32-colocated-cpu-family-v2 (S1); original-fp32-family-v2 (else; S3b) |

S3a (main MTP config) resolves like S2; MTP-ness/verifier-ness stay hashed in
`material.mtp`. Draft lanes NOT DETERMINED as a separate family: no builder
config field identifies a draft-only config (the draft role is the per-launch
`!draftMixer` gate, Ingress.inc:333; `cuda_prefill_tape_`/
`config_.deepseek_v4_verifier` are verifier family), so a draft-capable config
emits its main-lane contract and never claims the draft lane counted; draft
rows are continuation rows, never archived (7.2 iv). The class comment
`DeepSeekV4Graph.h:16-17` is NOT edited (not provably stale); a draft family
must be added if the draft lane ever writes archives (NOT DETERMINED). A
dense-TP roster hashes the ORDERED contract: unanimous name, or `mixed-v2:` +
per-participant values in roster order (never ordinals; `tp_participant`
retained). Weight kind stays archive-scope. Tests: `DeepSeekV4Prefill*` in the three existing prefix fixtures (truth
tables; T1 one-legacy-key vs distinct families; T2/T3 miss/hit/miss;
roster/order/stability; CPU+QFN no-op).

OMISSIONS: native cross-family restore + actual-path proof on H100/non-Hopper
(PENDING; no hardware run); the four POSSIBLE/UNPROVED
admission rows stay unqualified (7.8); BF16 shared engine NOT DETERMINED
(native vs floating; 7.8); draft lanes only via the config-level
contract (7.2 iv); CTest not run here; compile-checked for six targets with the
unchanged spill guard; no native run. The fact-gathering hook (roster facts, three family predicates, SM read,
forRank roster) is executed by NO device-free test - only the pure composition.
A mixed-SM TP roster is HASHED, not rejected. Legacy v1 entries stay unreachable
(no purge) until eviction. Unanimous-sm90 dense TP == single resident sm90 in
these values (separated by topology fields). The predicate can throw from the
fingerprint path before a forward exists. The hook is called only from the generic prefix-key path
(PrefixCache.cpp:4673, guarded by `graph_builder_`), via
PrefixRestore.cpp:318/:419/:634; a verifier-config graph
(makeCUDAExactVerifier, Graph.cpp:355-366) therefore computes the verifier
contract through that path. Admitted-with-prefix-caching: NOT DETERMINED.

## 8. References

- Follow-up with kernel-level proposals: [`DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md`](DEEPSEEK_V4_PREFILL_EXACT_PATH_FOLLOWUP.md)
- Fixed-K contract: `src/v2/kernels/common/FixedKProjectionContract.h`
- Host-local historical notes and receipts: `PREFILL-HANDOFF-2026-12-06.md`,
  `STRUCTURAL-GAP.md`, `FIXED-K-OUTPUT-DESIGN.md`, `PREFILL-ROOFLINE-GOAL.md`, `HOSTED-PREFILL-EVIDENCE.md`,
  `fixed-k-panel-gate.json`
- Published commits on `feat/deepseek-v4-flash-vision`: `fa47965ee`, `adb825d29`, `be959e9d6`
