# DeepSeek-V4 prefill: issues and policy decisions for the project owner

Status 2026-12-06. Written by the ds-perf session (PCAI host, 2× H100 NVL, 2× Xeon Gold 6530). Measurements
cite receipts under `~/ds-perf-findings/prefill-lane/receipts/` on the PCAI host; those receipts and the lane notes
named in section 6 are host-local evidence, not repository files. Estimates are labeled as such.

## 1. Where we stand

| Build (TP2, uncached 4K prompt, one request) | Prefill | tokens/s | Evidence type |
|---|---:|---:|---|
| `f924` control (before this weekend) | 27.06 s | 151 | sealed A/B timing |
| `d747` FP64 output projections | 21.70 s | 189 | sealed A/B timing |
| Published branch tip `be959e9d6` | not yet timed | — | — |
| Full local stack, 512-row chunks | 5.20 s | ~790 | instrumented diagnostic |
| Full local stack, 4096-row chunks | 3.69 s | ~1,110 | instrumented diagnostic |

The full local stack is the published commits plus parts that failed the accuracy panel and stay unpublished.

- Target discussed with the operator: about 5,000 tokens/s at 4K, i.e. about 0.8 s.
- External reference (section 2a): the PCAI vLLM deployment reaches first token on a cold 4,325-token prompt
  in 0.414 s on the same two H100 NVL cards.
- Goal stated for this lane: at least 90% of an end-to-end hardware roofline. Neither is reached.
- The gap is structural, not a tuning gap. Below is why, and which policies decide whether it can close.

Remaining time per 4,096-row chunk per layer (instrumented, `diag-phase-stamps-7caa`):

| Phase | ms |
|---|---:|
| routed experts Gate/Up | 15.6 |
| routed experts Down | 13.6 |
| ingress query projection | 8.4 |
| ingress normalized projections | 5.2 |
| shared expert | 5.1 |

Totals across all 43 layers:

| Bracket | ms |
|---|---:|
| post-attention | ~1,714 |
| ingress | ~837 |
| output | ~880 |
| attention | ~495 |

## 2a. External reference: vLLM on the same hardware

Historical PCAI serving reference, supplied by the PCAI LLM serving session (receipts in `pcai-llm-serving`
`.state/vision-vram/results/prodcombo/bench.json`). This is no new run.

**Setup**
- vLLM 0.33 "prodcombo", Nov 4–5, on 2× H100 NVL with TP2.
- Native DeepSeek-V4-Flash-Vision-Exp safetensors, **FP8 weights**, MXFP4 routed experts, block-FP8 MoE
  activations.
- 4,096-token batch budget with chunked prefill. FP8 MLA KV cache. CUDA graphs (FULL_AND_PIECEWISE). FP8
  indexer.
- DSpark speculative decoding.
- No routed-expert CPU offload.

**Requests.** Sequential, one request at a time. Warmed process, cold unique prefixes, so 0 tokens came from the
prefix cache.

| Input tokens | vLLM TTFT | ≈ input tok/s (input / TTFT) |
|---:|---:|---:|
| 4,325 | 0.414 s | ~10,400 |
| 17,177 | 1.228 s | ~14,000 |
| 68,687 | 4.687 s | ~14,700 |

Decode is 217 tok/s with DSpark, on a 27-token prompt with 1,024 output tokens.

**Caveats.** These are not an engine-only speed ratio:
- the model representation differs: FP8 weights versus our BF16 dense GGUF;
- speculation differs;
- the harness differs;
- expert residency differs;
- TTFT includes HTTP and first-token overhead;
- there is no measured 32K point.

Even so, the order of magnitude is clear:
- At ~4K, vLLM delivers the first token in ~0.4 s.
- Llaminar's newest diagnostic is ~3.7 s for 4K prefill (~9× slower).
- The previously sealed build is 27 s (~65× slower).

The contrasts that matter most map directly onto the issues below:
- FP8 tensor-core weights → Issue 1;
- an FP8/MXFP4 MoE path with block-FP8 activations → Issue 2;
- per-op kernels with CUDA graphs → Issue 3;
- a 4,096-token prefill budget → Issue 4;
- no byte-identity requirement → Issue 5.

## 2. The root causes

### Issue 1 — Dense projections do not use BF16/FP16 tensor cores

**What.** The dense BF16 projections were plain FP32 `fmaf` on CUDA cores, run in the serial decode reduction
order. That ran at 1.3–1.4 TFLOP/s per H100 (`STRUCTURAL-GAP.md`).

On the same cards, cuBLAS BF16 runs all dense projections of one 512-row chunk in 8.6 ms, about 410 TFLOP/s
(`receipts/torch-dense-reference`). That is a ~300× arithmetic-rate gap on the dense part.

**What was tried.** The earlier operator direction was to move dense prefill onto the repository's tensor-core
fixed-K contract (`kernels/common/FixedKProjectionContract.h`). Results on the real KLD panel:

| Variant | Panel | Result |
|---|---|---|
| Single-term BF16 tensor-core `wo_a`/`wo_b` (`e74ad5770`) | 85/94 | 1.35× faster at 4K, failed |
| Three-term BF16 split (`897ea9bd0`) | 88/94 | failed |
| Compensated K64 (`d552eab5c`) | 85/94 | failed |
| FP64 tensor cores (`m8n8k4`, later `m16n8k8`) | 94/94 for output and, device-only, shared expert and query | passed |

The FP64 version is about 31 TFLOP/s in the leaf, against ~2 TFLOP/s before. That is still well under 10% of
BF16 tensor-core rate.

**Which policy causes it.** The accuracy gate (Issue 5) and the byte-exact contract, not the hardware. BF16
operands and accumulation round differently from the FP32 chain, and the gate counts any increase against the
current build.

**Options.**
1. Keep the FP64 fixed-K path. It is safe but caps dense at about 30–60 TFLOP/s.
2. Admit BF16 (or FP8) tensor-core dense arithmetic as a certified first-class policy. Certify it against an
   absolute accuracy standard, not "change versus the current build" (see Issue 5).
3. Make it per topology. Device-only lanes take the fast policy; the hosted CPU+GPU lane keeps FP32 until its own
   certification. This is already the pattern of the published `adb825d29`/`be959e9d6`.

**Estimate.** Dense projections take ~1.7 s of the 3.7 s diagnostic. At even half of cuBLAS rate they would take
on the order of 0.1 s at 4K.

### Issue 2 — Routed MoE experts use only a few percent of the tensor cores

**What.** Routed Gate/Up+Down take ~29 ms per 4,096-row layer-chunk, roughly 2–3% of the INT8 tensor-core issue
rate. Three causes:
- **Per-block scaling on CUDA cores.** MXFP4 weights and Q8 activations go through INT8 `mma.sync m16n8k32`.
  Then, for every K32 block of every output cell, the FP32 scale multiply-add (`singleScaleBlock`) runs on CUDA
  cores in a fixed order. This scalar epilogue, not the MMA, dominates.
- **Small tiles.** Expert tiles are 16 rows, so each weight block is reused by only 16 tokens.
- **No Hopper asynchronous MMA path.** There is no `wgmma`/TMA path. An exact `wgmma` attempt ran 0.13–0.18× of
  the current kernel (`receipts/roofline-h100-exact-leaf-economy`), because the per-block scale forces a readout
  every K32 step.

**Policy link.** The fixed per-block FP32 order exists to stay byte-exact with the decode/serial arithmetic.
Applying scales per group of blocks, or in hardware, would change bytes and need certification.

**On the DGX Sparks (GB10, sm_121).** Blackwell exposes block-scaled MMA for MX formats (`kind::mxf4` /
`mxf8f6f4` with scale vectors). The hardware applies the MXFP4 block scale inside the tensor core, which removes
this epilogue entirely. This must be verified on GB10.

What carries over from Spark work to H100:
- tile shape, expert grouping and the restructured scale contract carry over;
- the instruction-level code does not, because H100 has no block-scaled MMA and needs `wgmma` with a group-scale
  epilogue.

Kernel work does not need the full 151 GB model on the Spark: the native replay tests run single layers.

**Estimate.** Routed useful work is 13.3 trillion MAC per GPU at 4K. At even 100 TOP/s effective that is about
0.13 s, against ~1.25 s now.

### Issue 3 — Persistent per-layer megakernels are a poor fit for large-batch prefill

**What.** Each layer is one cooperative kernel at 1 CTA/SM, with 34.8 KB shared memory, 190–244 registers and many
grid-wide barriers between phases.

That design removes launch overhead and intermediate round trips, which matters for decode and small models (the
QFN result). For multi-thousand-row prefill it costs throughput:
- Launch overhead was never the problem: 8 launches per chunk, measured negligible (`STRUCTURAL-GAP.md`).
- 34.8 KB of shared memory and a register budget sized for *every* codebook (the "complete codebook coverage" rule)
  prevent the large, deeply pipelined tiles that Hopper GEMMs need. Those need ~100–228 KB shared memory,
  warp-specialized producers and 2+ CTAs or warpgroups per SM.
- Every grid barrier idles all SMs until the slowest finishes. Load imbalance across experts makes this worse in
  the MoE phase.
- One kernel must compile zero-spill on six GPU targets (SM80…SM121). Today this forced H100-only schedules to be
  compiled out on other targets.

**Policy link.** AGENTS.md makes persistent cooperative megakernels mandatory for prefill *and* decode, with
complete codebook coverage and a 1 CTA/SM residency model.

**Options.**
- Keep megakernels for decode and MTP verification, where they were proven.
- Allow prefill above a row threshold to use per-operation tuned GEMM kernels, still captured in one CUDA graph,
  device-resident and deterministic. Examples: CUTLASS or own `wgmma` grouped GEMM for MoE, BF16 GEMM for dense.
- Or keep the megakernel but specialize it per codebook pair and phase, so the hot path gets large tiles and full
  shared memory.

**Not yet measured:** a matched megakernel versus per-op kernel comparison on DeepSeek prefill shapes. This should
be the first experiment before any rewrite.

### Issue 4 — Prefill chunk size (512 rows) is effectively locked

**What.** The parameter exists: `--prefill-max-bucket-size` and `--moe-overlay-prefill-segment-rows`
(`src/v2/config/OrchestrationConfigParser.cpp`).

4,096-row chunks are about 1.2 s faster at 4K: 5.20 s → 3.99 s on the same build (`diag-phase-stamps-6ba6`).
vLLM-style schedulers typically budget 2K–8K tokens per prefill step.

**Why it is not used.**
1. **Byte identity across chunk sizes.** b4096 and b512 produce slightly different final long-prefill rows: max
   difference 1.70e-4 TP2 and 9.5e-6 hosted (`roofline-exact-service-3ab/bucket-native-b4096`). The current rule
   treats any difference as a failure.
2. **Memory admission.** At b4096 the hosted lane has only ~2.6 MB of modeled headroom, and the two hosted
   policies admitted different routed weight footprints.

**Options.**
- Make chunk size a first-class tuned parameter. Default 2K–4K on GPU-only topologies.
- Certify each chunk size against the KLD panel instead of requiring byte identity between chunk sizes. Keep byte
  identity only for replay of the *same* configuration.
- Or fix the seam difference so different sizes become byte-identical. This needs investigation first; the cause
  is not yet located.

### Issue 5 — The accuracy gate blocks nearly every arithmetic change, including more precise ones

**What.** The release gate (`fixed-k-panel-gate.json`) is a *paired change* test: each candidate's KL/TV/top-k
distance to the FP32 PyTorch reference minus the *current build's* distance. Limits:
- group mean KL increase ≤ 0.005 nats;
- row KL increase ≤ 0.025;
- TV increase ≤ 0.03;
- top-5 overlap decrease ≤ 0.1.

It is measured on about 10 scored rows per topology. The "short" group is 2 prompts.

**Observed behaviour today.**
- The published build already sits at the top-5 limit on the hosted short-prompt rows. One near-tie token swap
  fails a group.
- FP64 arithmetic is *more* precise than FP32, yet it failed for the router (87/94), ingress normalized (83/94)
  and several hosted-lane splits. Changing which near-tie tokens or experts win moves a few rows, and the gate
  counts that against the build.
- Candidate and control per-row KL vary a lot (for example TP2 decode row: control 0.155 vs candidate 0.041).
  So a 0.005-nat mean limit on 2 prompts has very low statistical power. It mostly detects "is anything
  different".

**Consequence.** Only bit-identical schedules reliably pass. That forbids the tensor-core arithmetic that Issues 1
and 2 need.

**Options to weigh.**
1. **Absolute accuracy targets** against the FP32 reference: maximum mean KL, minimum top-1/top-5 agreement. Do
   not use increase versus the current build.
2. **A larger panel** with statistically sound limits: many prompts, long and short, plus decode steps, with
   confidence intervals.
3. **Per-topology certification.** Already used for `adb825d29`/`be959e9d6`.
4. **An explicit "throughput arithmetic" mode** as a first-class, separately certified implementation. This is
   allowed by AGENTS.md: "every user-selectable mode is first-class". It sits next to the exact mode, and the
   default is chosen per topology after measurement.

Without a change here, Issues 1, 2 and 4 cannot be addressed beyond what has been done.

## 3. Further issues

| # | Issue | Evidence / status | Suggested action |
|---|---|---|---|
| 6 | Dynamic expert movement between tiers is not profitable yet | Discovery runs: −2.76 s and −4.98 s net after ready (24 moves) | Decide whether movement is required in the prefill lane at all, or only for long-running serving. If kept, prove payback with counterbalanced held-out tapes before tuning. |
| 7 | The mixed CUDA+CPU (hosted) lane is the binding accuracy constraint | Almost every arithmetic change fails only or mainly on hosted rows | Certify the hosted lane separately. Its CPU expert arithmetic (AVX-512/AMX) differs from GPU, so a shared gate is too tight. |
| 8 | Hosted CPU service width and throttling | cgroup v1 quota of 32 CPUs. Width A/B failed twice: a cgroup path issue, then a 420 s startup deadline at 2 threads under heavy throttling. 24 vs 2 cores gives 8–9× CPU service speed. | Fix the cgroup/CPU budget for the host lane and the startup deadline policy, then measure. |
| 9 | GPU profiling counters blocked | `RmProfilingAdminOnly: 1`, no `CAP_SYS_ADMIN`; `ncu`/`nsys` installed but cannot read counters | An admin sets `NVreg_RestrictProfilingToAdminUsers=0` or grants the capability. In-kernel timers are the current workaround. |
| 10 | Slow certification loop | Each variant needs ~20–30 min of builds plus ~15 min of GPU tests and panel | Parallel/persistent panel runners; incremental builds per variant; panel subsets for screening. |
| 11 | No *matched* vLLM baseline yet | Historical PCAI vLLM reference exists (section 2a: ~0.41 s TTFT at 4.3K tokens, FP8 weights, 4K chunked prefill), but with a different model representation, speculation and harness | Run vLLM and Llaminar on the same prompts and comparable quantization in one harness (AGENTS.md maxim 23) to turn the ~9× order-of-magnitude gap into a per-phase target. |
| 12 | Roofline target not fully defined | Denominator incomplete: GPU per-expert visits, causal overlap. 90% of roofline is unrealistic under the exact contract. | Agree the denominator, then decide whether the 90% target applies to exact mode, throughput mode, or both. |
| 13 | Six-target zero-spill rule on shared megakernels | H100-only paths had to be compiled out on SM80/SM12x to pass | Fine as is, but it supports per-target specialization (Issue 3). |
| 14 | GB10 (Spark) as development platform | Model is 151 GB vs 128 GB per Spark. GB10 FP64 is weak (FP64 path useless there). Grace is ARM (no AMX). Unified memory changes the "tier movement" question. | Use Sparks for MoE kernel restructuring (block-scaled FP4 MMA), the ARM CPU lane and single-layer replays. Keep H100 certification and roofline work on H100. |

## 4. Decisions requested from the project owner

1. **Accuracy contract (Issue 5).** Absolute vs paired gate, panel size, and whether a certified "throughput
   arithmetic" mode is acceptable. This unlocks everything else.
2. **Dense arithmetic (Issue 1).** May dense prefill use BF16/FP8 tensor cores under that contract, per topology?
3. **Prefill kernel architecture (Issue 3).** Approve a measured comparison of megakernel vs per-op graph-captured
   GEMMs for prefill above a row threshold, and accept the outcome. This may mean relaxing the "megakernel for
   prefill" rule.
4. **Chunk size (Issue 4).** Replace byte identity across chunk sizes with per-size certification. Set the default
   prefill chunk (proposal: 2K–4K on GPU-only topologies).
5. **MoE scale contract (Issue 2).** Allow group-wise or hardware block-scaled accumulation for MXFP4 experts,
   certified per backend.
6. **Expert movement (Issue 6).** Keep it as a hard requirement for the prefill lane, or move it to serving?
7. **Infrastructure (Issues 8, 9).** Profiling counter access; host CPU budget for the hosted lane.
8. **Baseline (Issue 11).** Adopt the PCAI vLLM deployment as the external reference (section 2a). Approve a
   matched same-prompt run.

## 5. Suggested order of work once decided

1. Matched same-prompt run against the PCAI vLLM deployment, plus a megakernel-vs-per-op measurement on DeepSeek
   prefill shapes. This takes days, not weeks, and grounds every target.
2. New accuracy contract and enlarged panel.
3. Dense BF16 tensor-core projections (device-only first). Larger default chunk.
4. MoE expert kernels:
   - block-scaled FP4 MMA on GB10;
   - `wgmma` with group-scale epilogue and ≥64-row tiles on H100.
5. Hosted lane certification and CPU width. Expert movement payback study.

## 6. References

- Handoff and per-variant results: `PREFILL-HANDOFF-2026-12-06.md`
- Arithmetic-budget analysis: `STRUCTURAL-GAP.md`
- Fixed-K design and failed BF16 variants: `FIXED-K-OUTPUT-DESIGN.md`, `PREFILL-ROOFLINE-GOAL.md`
- Hosted lane evidence: `HOSTED-PREFILL-EVIDENCE.md`
- Gate definition: `fixed-k-panel-gate.json`
- Published commits on `feat/deepseek-v4-flash-vision`: `fa47965ee`, `adb825d29`, `be959e9d6`
