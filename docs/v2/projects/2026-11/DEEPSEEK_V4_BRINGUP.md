# DeepSeek-V4-Flash(-Vision) bring-up

Dated project plan for adding the `deepseek4` GGUF architecture
(DeepSeek-V4-Flash-Vision-Exp, HF revision
`6821d6ad3681a4b137b066b76094fa82ebd0a380`). The work started on the QFN
stack (`feat/qfn-ngram-continuation`); PR #71 is now stacked on PR #73
(`feat/native-quantised-file-density-storage`). Stable architecture belongs
in the architecture instruction once installed; this file records scope,
decisions and progress.

The [current status](#current-status-2026-12-01) section describes the
rebased head. Later sections are dated records. Where they disagree with the
current status, the current status wins; the affected passages carry a
*Superseded* note instead of being rewritten.

## Current status (2026-12-01)

Head `2365f1c76` on PR #73 `de3c12083`: the 45 DeepSeek-V4 commits of the
rebase (`875931aac`) plus the fixes and lane merges below. The validation
tables were measured on `3b0c2e4f1` unless a row names a later commit; the
integrated-head results are in *Validation on the integrated head*.

### Implemented

- Text decoder on CPU and CUDA: single participant and ExpertOverlay
  (CUDA continuation with a CPU expert tier, static or dynamic residency).
  Hyper-connections with Sinkhorn mixing, compressed sparse MQA with the
  lightning indexer, sqrt-softplus and hash routing, and the model SwiGLU
  clamp on every expert format and activation owner.
- Model-owned compact KV banks: no generic KV payload, 584 B `fp8_ds_mla`
  records and 68 B MXFP4 indexer keys with the official QAT rounding.
- Native DeepSeek-V4 chat encoding (`reasoning_effort`, DSML tool calls);
  there is no Jinja fallback renderer.
- Vision tower on the CUDA continuation device for `--device cuda:0`
  (BF16 weights on device, tensor-core GEMMs, output written directly into
  the participant's image bank during request admission); CPU continuations
  keep the host tower. ROCm is rejected. The GPU tower never falls back to
  the host tower. OpenAI `image_url` data URLs and `--image`.
- Prefix-cache archive and restore of the model-owned attention banks
  (packed per-layer auxiliary blocks, disk format v6, model-state frontiers),
  plus content-hashed prefix keys for image rows.
- Weights at GGUF file density through PR #73, including CPU expert tiers.
  GPU MXFP4 uses the native 17 B per 32 values.
- CUDA prefill economy: the grouped output projection is row-tiled, sparse
  attention scores run on tensor cores (16 heads per block), and indexer
  block dots are integer tensor-core multiplies, bit-identical to the CPU.

### Rejected at admission (fail closed)

The messages below are the current source strings.

- ROCm: `DeepSeek V4: ROCm unimplemented`. ROCm supports the MXFP4 tensor
  type itself (PR #38); the DeepSeek-V4 kernels and scored routing are
  missing.
- MTP/DSpark: `DeepSeek V4: MTP/DSpark speculative decoding unimplemented`.
- Dense TP: `DeepSeek V4: dense tensor parallelism unimplemented; the
  continuation domain must have exactly one participant (place routed experts
  on other devices with --expert-tier)`. This covers every form of a
  multi-participant dense owner, including `--tp-devices` and compact tiers
  after their canonicalization into a single-domain ExpertOverlay.
- PP: `DeepSeek V4: pipeline parallelism unimplemented; run every layer on one
  continuation device (place routed experts on other devices with
  --expert-tier)`, for authored, local and cross-rank pipelines.
- Automatic planning proposes only single devices and ExpertOverlays with a
  one-device continuation for DeepSeek-V4; expert tiers may be wider. See
  [Dense TP admission and design](#dense-tp-admission-and-design-2026-12-02).
- Image rows on multi-rank placements: `Multimodal prompt rows are not
  implemented for multi-rank placements`. A GPU vision tower is only
  admitted on the exact rank that owns the CUDA continuation.
- Activations are FP32 only, as for every model.

One request per graph is not a DeepSeek-V4 restriction. It is the current
serving model for all architectures until continuous batching (PR #67)
lands. The bank layout already has a sequence axis.

### Defects found and fixed on this head

After the rebase, every CUDA+CPU ExpertOverlay startup failed with
`CUDA ExpertOverlay graph builder 'deepseek4' has no native arrival-site
declaration for physical-memory admission`. #73 `2c85ac398` made the
builder's arrival declaration mandatory for CUDA ExpertOverlay admission,
after the last #73 merge that the pre-rebase branch had validated.
`3b0c2e4f1` registers the inherited Qwen35MoE declaration for `deepseek4`.
`MoEOverlayMemoryPlanInputs.CUDAArrivalAdmissionCoversEveryRoutedMoEBuilder`
classifies every built-in architecture. Without the fix it reproduces the
rejection. It runs in the existing preflight entry
`V2_Integration_CUDAArrivalOwnerMemoryAdmission`.

`34481b171` bounds the CUDA indexer-score grid. The kernel launched one CTA
per 256 pool blocks of the context capacity (1,024 CTAs per row and CSA
layer at 1M context), and every CTA staged the 32 KiB query before testing
visibility. The grid is now at most 256 CTAs per row, which grid-stride
over the visible blocks and exit before staging when none are visible. The
32K geometry is unchanged (32 CTAs). Scores stay bit-identical to the CPU.
`IndexerScoreGridIsBoundedAndSweepsVisibleBlocksExactly` captures the
launch, asserts the submitted grid and compares empty, single, multi-CTA
and multi-sweep rows against the CPU; it runs in
`V2_Integration_CUDA_DeepSeekV4CompactKV`. The translation unit compiles
without spills under the production spill-as-error flags for `sm_80`,
`sm_86`, `sm_89`, `sm_90`, `sm_120` and `sm_121`.

`3520a5919` fixes the participant's persistent image map. It was cleared
only up to the last *staged* request, so an image request that failed after
staging but before its request-admission H2D hid the longer *published* map
from later requests. Those requests could then merge stale image rows at
sentinel positions. `PromptEmbeddingStaging` now owns the map lifecycle for
CPU and GPU participants and clears to the last published extent. The new
preflight entry `V2_Integration_PromptEmbeddingMapLifecycle` covers image →
text → image, shorter after longer, rejected rows and randomized request
streams with failed admissions. Its failed-admission and randomized tests
fail against the previous extent rule.

`3f1ba72e0` fixes the first HIP build of the clamp change. On `josh`, the
ROCm 10.1 Integration build of `e172257fe` (gfx906 and gfx1100) failed the
production spill guard: `fullNativeHCFFNKernel<51118065>` certified one
16-byte spill slot, while the same instantiation was spill-free on #73. That
kernel fuses the Qwen4Exp low-rank hyper-connection mixer with its FFN
suffix. No model using that mixer declares an operand limit, and DeepSeek-V4
(Sinkhorn mixing) is ROCm-unimplemented. The suffix body is back to its #73
form, and `prepareFullNativeHCFFN` rejects a positive routed or shared limit,
so a clamped expert cannot run there unclamped.

`c5c8ff6c1` installs prefix-cache archive and restore of the model-owned
attention banks: `DeepSeekV4AuxiliaryState` attaches to the frontier-only
cache through `IKVCache::importModelStateFrontier`, and `DeepSeekV4ArchiveGeometry`
derives every block and endpoint extent from immutable coordinates. `fe8576a4a`
keys image prefix blocks on row content (FNV-1a over the sentinel plus the
row bytes) instead of the shared image sentinel ids, and `767ace02c` moves
the disk archive test expectation to v6. The archive regression
`V2_Integration_DeepSeekV4PrefixArchive` restores a scrambled bank set from
its block and endpoint archive and requires continuation to equal
uninterrupted inference byte for byte at nine frontier classes.

`a5d7c0259` fixes the planner/runtime disagreement that the first
prefix-cache-capable build exposed: `has_prefix_main_state` counted neither
KV nor GDN layers for DeepSeek-V4, so admission priced zero bytes for every
prefix tier while the runtime reserved the default 4 GiB RAM tier, and
serving with the default prefix cache failed with `Physical memory
reservation exceeds admitted prefix_host_tier bytes … admitted=0
requested=4294967296`. Model-owned layers now count as restorable state,
and the fixed-slot size comes from one authority shared with the live owner
(`deepSeekV4PrefixCapacityLayout` over `deepSeekV4ArchiveGeometry`).
Regressions in `V2_Integration_DeepSeekV4ArenaAdmission` prove planned and
live extents byte-identical across contexts and block sizes, and that CUDA
and CPU plans price the RAM tier and whole device-hot slots.

`2365f1c76` fixes `V2_Integration_HTTPPrefixArchiveCurrentNativeWriter`,
which the v6 record bump broke: the metadata-only OpenCode archive audit
pinned the disk wire version at 5. It now expects v6 and its fixtures
reject the retired v5 header and record.

### Lane work merged into this head

Three parallel lanes (each in `~/repo/llaminar-cb-evidence/dsv4-lanes/`) were
merged into #71 on top of `fe8576a4a`:

- **Dense TP** (`feat/deepseek-v4-dense-tp2` → `6c7f64a81`, `ec6adee6a`,
  `146a07bb8`, `173e2f2dd`, `38017d551`): closes the admission hole below
  (a multi-participant dense owner or pipeline split reached graph
  construction with silently replicated attention), fixes the generic
  expert-only-tier head-divisibility bug, and adds the group-aligned
  partition geometry plus participant arena BOM (not wired into the graph).
  Report: `dsv4-tp2-REPORT.md`; design and remaining plan in the
  [dense TP section](#dense-tp-admission-and-design-2026-12-02).
- **GPU vision tower** (`feat/deepseek-v4-gpu-vision-tower` → `76406ca49`,
  `59221b479`, `bb17c23f0`, `785e3cfae`): the CUDA tower above, typed
  `VisionDeviceTower` admission owner, `PromptEmbeddingRows` with exactly one
  typed source. Workspace is sized for one maximum-resolution image at a
  time (images are serialized on the admission stream), not eight.
  Report: `dsv4-vision-gpu-REPORT.md`.
- **CUDA prefill economy** (`feat/deepseek-v4-cuda-prefill-economy` →
  `456cbeaf8`, `a1108d84e`, `1e37f7181`): tensor-core sparse attention and
  indexer scores above, zero spills on `sm_80/86/89/90/120/121`; production
  spill guard green. Decode-row sparse attention is ~7% slower (one row now
  gets 4 blocks instead of 64); that is about 1% of decode. 512-row prefill
  sparse attention is about 8x faster (51.6 → 6.55 ms at 32K, 81.6 → 9.41 ms
  at 1M); the indexer 512-row call at 1M drops from 603 to 137 ms.
  Report: `dsv4-prefill-REPORT.md`.

### Validation on this head

The GB10 runs below used the canonical NEON toolchain for these sources
(toolchain fingerprint `8a204407…`, image
`sha256:6f444ac5766e…`). The build was Integration for the tests and
Release for the model cells: NEON, CUDA `sm_121`, ROCm off.

A full ARM `v2_unit_gate` and `ProductionTestPreflight` run on `.79`
(`run_production_prerequisites.py`) registered 4,757 tests. Of the 3,618
preflight tests, 3,455 were hardware-eligible. The other 163 need two GPUs
or ROCm and remain unqualified.

- CUDA-socket lane: 272/272 passed. ROCm-socket lane: 4/4 device-free tests
  passed.
- All 24 DeepSeek-V4, clamp and overlay-admission registrations passed.
  They include the CUDA compact KV, wide plain norm and scored owned-row
  router tests, the clamp sweep at limits 7 and 10, the 22-format CPU/CUDA
  overlay arithmetic, UD variant density, the vision and chat protocol
  regressions, and `V2_Integration_CUDAArrivalOwnerMemoryAdmission`.
- The toolchain image has no Python test dependencies on arm64: the
  `requirements.txt` install is skipped there, and the ARM PR gate runs only
  the `ARM64PR` scope. 95 tests failed for that reason or one other.
  Rerun with `requirements.txt` installed on the same build, 94 of 95
  passed.
- The remaining failure is `V2_Integration_PlanningCPUScratchSingleOwner`
  (`CPU_PreparedExpertSamples`). PMA rejects the prepared-service invocation
  workspace: admitted 118,400 B, claimed 94,848 B, requested 28,672 B. The
  #73 base fails identically; see *Open* below.

Real UD-IQ3_XXS weights on GB10, Release, 32,768 context, the 67-ID request
from [Reproduction and scope](#reproduction-and-scope), greedy, 768 tokens:

| Cell | Completion IDs (SHA-256, int32 LE) | Prefill / decode tok/s | Movement | New NVIDIA findings |
|---|---|---:|---|---:|
| A: `--device cuda:0` | `6323bd09…7805a2e5f` | 16,764.95 / 13.07 | n/a | 0 |
| C: static CUDA (192 experts/layer) + CPU | `6323bd09…7805a2e5f` | 30.96 / 5.30 | 0 | 1 |
| B: dynamic, 64-row windows | `6323bd09…7805a2e5f` | 32.03 / 5.86 | 120 moves (60 up, 60 down), 12 waves, 1,057,357,824 B in the HTTP summary | 1 |

A, B and C return identical IDs, and that ID array also equals the
post-clamp-fix `.79` Integration result recorded below. (*Record of
`3b0c2e4f1` arithmetic; the integrated-head reference is `b6ea3bda…`, see
[Validation on the integrated head](#validation-on-the-integrated-head).*)
The single-request
rates are diagnostics, not benchmarks. The B movement total is the HTTP
summary before retirement. The shared `MovementLedgerObserver`
(`scripts/ci/generation_movement_ledger.py`) validates B's
`runtime_summary.expert_movement` as a required-movement cell: 120 edges,
12 transactions, 60 promotions and 60 demotions, none blocking inference.
It validates C as a forbidden-movement cell with no edges. Each edge's
`estimated_weight_bytes` is 100,663,296 B, the FP32 size of one expert. The
#73 planner never assigns `routed_quant_type`, so the estimate is about 11
times the completed transfer; this was reported to the #73 owner.
The single `NV_ERR_NO_MEMORY` finding in B and C has the signature
described in [Single NVIDIA warning at 32K](#single-nvidia-warning-at-32k).
An earlier A lifetime on the pre-fix binary, which was the first run after
the build, recorded two such findings and the same IDs.

Additional cells on the same build:

- A-image (`mmproj-BF16.gguf`, `docs/assets/llaminar-bot.png`, 128 tokens):
  208 prompt IDs. The completion SHA was
  `be73b144…` both before and after the fix, the driver window was clean,
  and decode ran at 9.44 tok/s. The answer describes a flat vector llama
  head with a cyborg theme.
- UD-IQ1_M, 128 tokens, `--device cuda:0` at 32K: 12.19 decode tok/s.
- UD-IQ1_M CPU-only (`--device cpu:0`): at 32K, admission rejected the plan
  (127.2 GB demanded, 109.3 GB available, with 34.4 GB of CPU activations).
  At 4,096 context it ran at 6.4 prefill / 0.45 decode tok/s. The text is
  coherent; tokens first differ from the CUDA run at index 12. This is a
  different graph family, so it is not an equality contract.

Evidence (commands, server logs, responses, `/stats`, kernel log windows and
CTest logs and JUnit) is under `~/dsv4-pr71/` on `.79` (tests) and `.80`
(model cells). The `~/dsv4-validation/logs/` directories cited by older
sections are no longer present on either Spark.

On `3520a5919`: the A cell reproduced the same 768 IDs on `.80`. The
focused DeepSeek-V4 CPU, CUDA compact-KV and both prompt-row lifecycle
registrations passed on `.79`.

Not run on this head: x86 AVX2/AVX-512, model parity panels. The x86 host
session declined the request. The ROCm rebuild of `3f1ba72e0` with gfx906
execution is in progress on `josh` (round 3, no result yet).

### Validation on the integrated head

A/B/C at 32K on `.80` with `767ace02c` (before `a5d7c0259`) all return the
same 768 IDs `b6ea3bda…`, and text stays coherent through 16 field-guide
entries. AIMg with the GPU vision tower works: 208 prompt / 128 completion
IDs, `39bdf04a…`, answer starts "Based on the image, here…".

The completion IDs changed relative to `6323bd09…` and diverge at token 8:
`**Why the sky is blue:**` became `**Why the sky is blue**` plus a line
break. The 4K GPU-vs-CPU oracle resolved this: old GPU and CPU agree exactly
through token 13, while the tensor-core sparse attention flips a near-tie at
token 8 (11490 → 666) at both 4K and 32K; both streams converge again at
token 11. The reference implementations (HF `DeepseekV4IndexerScorer`,
DeepSeek's official `inference/model.py`, vLLM's tilelang/flashinfer path)
all score the FP4 indexer keys with FP32 matmul (cuBLAS/tensor-core),
whose reduction order is implementation-defined, and promise no bitwise
identity. The engine's own kernel contract for sparse attention is the CPU
tolerance (products exact, sums FP32 tensor-core accumulations), and the
indexer's IMMA path remains bit-identical (exhaustive integer proof). The
near-tie flip is therefore within contract, `b6ea3bda…` is the current GPU
cell reference and `6323bd09…` is the pre-tensor-core arithmetic: not an
oracle, like the pre-clamp IDs. Distributional parity remains the RC KLD
panel gate.

Prefix-cache equivalence now passes on `.80` with `a5d7c0259` for both the
GPU-only A and the static C placement: `PREFIX_EQUIVALENCE PASS`. This was
broken for DeepSeek-V4 before `a5d7c0259` because the planner priced zero
prefix-tier bytes for model-owned state while the runtime reserved the
4 GiB RAM tier (see *Defects found and fixed*).

1M long prompt (279,880 prompt tokens, 200k words, CUDA-only Release,
`-c 1048576`): the needle `48213` is recalled exactly, the server exits
cleanly, no OOM. Request wall time 2,643 s. Prefill dominates; this is the
main remaining performance item.

Whole-request prefill on `767ace02c` (Release server timestamps in
`pad-measure-m1.log`): 256 tokens 1,976 ms, 257 tokens 2,034 ms,
384 tokens 2,758 ms. The earlier nsys numbers (4,838/4,953/7,216 ms)
were on the pre-tiling binary; the tiled grouped projection and tensor-core
attention together make the same forms about 2.4x faster, with the
256→257 padding cost still about 3%.

Full gate on `.79` with `600cc3c49` (the current head): 4,764 registered,
1 failed — `V2_Integration_PlanningCPUScratchSingleOwner` only (the #73
NEON defect; fails byte-identically on #73 `de3c12083`). Unit 1139/1139,
preflight 3624/3625: CUDA-socket 272/272, host 2,848/2,849, exclusive
336/336, ROCm-socket 4/4. Every DeepSeek-V4, vision, prefix-archive,
indexer, dense-TP-admission and clamp registration passed, including all
regressions added by the three merged lanes. The earlier `b24abdc5d` run
failed 3 (the v6 audit fix and the harness oneDNN probe then; the #73
defect always); the intermediate `132a6fe10` focused re-run left only the
#73 defect.

### Post-milestone validation (2026-12-02)

- **Decode sparse attention split**: a decode row now launches
  head-groups x 4 key-chunk CTAs (16 on the 64-head model) plus one combine
  CTA per group; partial online-softmax states live in the newly admitted
  `DSV4_ATTN_PARTIAL` buffer (localHeads x chunks x (2+headDim), priced
  through the shared declaration inventory). The monolithic kernel is kept
  byte-identical (adding split logic to it perturbed nvcc fast-math codegen
  by ~7e-5, beyond the validated 2e-5 CPU tolerance); the split path is
  selected only when `SparseAttentionArgs::keyChunks > 1` (production decode
  graphs). Only chunk 0 seeds the sink so the merged denominator counts it
  once; chunk order is fixed. `V2_Integration_CUDA_DeepSeekV4CompactKV` adds
  `SparseAttentionSplitDecodeMatchesCPU` (pos 64 / window 64 / top-7, 2 head
  groups: monolith and split within CPU tolerance, captured launch = exactly
  chunked 2x4 + combine 2 grids). Compile proof on .79: both new kernels
  compile with 0 spills under `--warn-on-spills,--warning-as-error` on
  sm_80/86/89/90/120/121; the full CUDA compact-KV suite is green. Perf A/B
  and the real-model cells on this change are pending .80.
- **Vision tower validation**: ExpertOverlay C + mmproj works end to end (both
  towers admitted: `vision_device_tower` 890 MiB weights + 338 MiB workspace
  on CUDA:0, host request/load bound 1.3 GiB); image request 208 prompt /
  96 completion ids. Server-side attribution is not yet qualified. Spark's
  Nsight Systems 2025.3.2 rejects `nsys attach`; the attempted launch wrapper
  introduced threads before native CPU placement. Prove a profiling setup on
  a short CUDA request, without weakening CPU placement, before spending another
  long-context run on collection.
- **Prefix-cache image flows — new defect #29**: image prompt (208 ids, GPU
  tower, prefix cache on): same-image re-ask is exact (cached=208,
  completion identical), a mirrored image misses (cached=0), cached replays
  are exact (r2_again full hit at 318/372), but a follow-up extension (r2 =
  image + answer + next question) has identical 318-token prompts (208 tokens
  restored) and diverges cold-vs-cached at generated index 9 (the tenth token;
  24 vs 19 total), deterministically. Text-only controls at 141 and 261
  prompt ids: cold == cached exactly. The host-side archive test is byte
  exact at nine frontier classes. Device frontier import/publication and
  image-span chunk scheduling are hypotheses, not established root causes.
  Regression and root cause are tracked (#29).
- **ROCm round 3 (josh)**: `bcfadfe90` joined setup publications before the
  static clamped expert capture; gfx906 + gfx1100 build clean (0 spills,
  production guard), 64/66 tests pass. The two failures
  (`V2_Integration_ROCm_MoEClampedExpertArithmetic_Limit7Group2`,
  `Limit10Group2`; Q8_1/Q8_K rows=1) are captured-graph-only: eager is
  byte-exact (max_delta=0), the recorded graph output is wrong — a
  kernel-owner follow-up (route-owned/tiled family selection for Q8_1/Q8_K
  or serial-M1 k-partition capture in ROCmMoEGroupedPrefillKernels.hip).
- **DSpark scoping (deepseek-2)**: the drafter is in the Vision-Exp
  checkpoint (mtp.0..2, 4,708 tensors, 3-stage 256-expert MoE block drafter,
  k=5, noise 128799, target layers [40,41,42], Markov rank 256, confidence
  head; ~19.8 B params, shares embeddings/head). GGUF is not blocked:
  llama.cpp `--dspark` exports a dflash-arch draft GGUF; the published UD
  GGUFs merely drop mtp.* (our tiny generator suppresses it deliberately:
  nextn=0 + dspark_* keys removed). Reports at
  `~/repo/llaminar-cb-evidence/dsv4-dspark-scoping/`; the M0 tiny-fixture
  design note (generator extension + Python oracle + G0-G2 gates) is written.

### Parallel milestone ownership (2026-12-02)

| Owner | Spark | Milestone and acceptance evidence |
|---|---|---|
| `deepseek` | `.80` | PR #71 integration; cold-versus-cached multimodal extension regression and fix; matched decode A/B; short-request profiler proof before vision and 1M profiling. |
| `deepseek-2` | `.79` | DSpark M0 in the `feat/deepseek-v4-dspark` lane: tiny fixture and export, oracle, and focused device-free preflight/replay. Push to the lane for integration into #71, not a separate PR. |
| Josh | ROCm host | ROCm kernel follow-up; no Spark dependency. |

Each Spark has one DeepSeek workload submitter. Serialize GPU-consuming jobs on
that host while continuing implementation. Run builds and tests at coherent
milestones with source-bound logs and read-only `monitor` observers for build,
test, and exit results; do not block waiting or infer a pass from an exit marker
alone. The integration milestone combines the accepted lane changes and reruns
focused regressions and the canonical gates on the integrated SHA.

1. On `.80`, fix the image-prefix extension and qualify split decode. Prove
   profiler collection on a short request before rerunning long prefill; use
   the resulting measurements to guide live-row grid work. Carry the CUDA
   FFN-norm recheck into this qualification milestone.
2. In parallel on `.79`, finish DSpark M0. Then implement the native drafter and
   grouped verifier, prove byte-equivalence for greedy and seeded sampling,
   and qualify dynamic depth, prefix lifecycle, and real-weight economy.
3. Wire dense TP before PP and qualify on a host with multiple actual GPUs;
   the one-GPU Sparks cannot certify that topology. Keep full ROCm model
   execution separate from the shared clamp regressions Josh owns.
4. Add per-sequence DeepSeek state and execution after #67, and qualify
   multi-rank vision and the eight-image workspace. Track exact vLLM
   deployment parity separately from functional support.

All accepted work integrates into #71. Re-run the exact-head Unit, preflight
and real-model checks after integration; the x86 PR gates and release
qualification remain separate.

### Open

- **`V2_Integration_PlanningCPUScratchSingleOwner` on NEON.** This defect
  belongs to #73, not to DeepSeek-V4. An exact #73 `de3c12083` build on the
  same host fails with byte-identical numbers. It is outside the `ARM64PR`
  scope, so the ARM PR check does not run it. It was reported to the #73
  owner.
- **`V2_Unit_OneDNNBuildLifecycle` under root containers.** The test
  expects a non-destructive origin probe (`not a git repository`) but the
  Spark harness previously re-owned only part of `/src`, so the probe hit
  git's dubious-ownership check (128). The harness now re-owns all of
  `/src`. CI is unaffected.
- **Prefill launch geometry.** The pool-capacity grid of the indexer is
  fixed (above). Row-parallel primitives still launch over the captured
  prefill bucket (`extent.rows`) and return for `r >= liveRows(extent)`, and
  a zero-live replay still launches. The same pattern is used by 26 other
  engine kernels (for example Qwen4Exp). Decode has one row, so the
  surplus is prefill padding only. The only device-sized launch in the
  engine is the MoE rebalance unpack (CUDA 13 device-updatable child graph);
  converting DeepSeek-V4 would add about 650 deferred launch sites per
  prefill executable. Per the owner, the padding cost is measured first
  (256 versus 257 prompt rows under nsys node tracing) before choosing the
  remedy.
- **GPU-cell reference.** `b6ea3bda…` (token-8 near-tie flip from the
  tensor-core sparse attention) is the current reference; see the oracle
  note above. `6323bd09…` is pre-tensor-core and no oracle.
- **Nonfinite FFN-norm words in layers 39–42.** Earlier snapshot
  diagnostics observed them; byte identity between placements does not
  clear them. The checkpoint harness that produced them is no longer on
  the Sparks. The `LLAMINAR_SNAPSHOT_TENSOR_DUMP` variables are parsed but
  no code reads them: an Integration A server with layers 0 and 39–42
  selected returned the expected IDs and wrote no files. Stage dumps
  (`LLAMINAR_STAGE_DUMP_*`) run only outside captured graphs, so a captured
  CUDA run writes nothing. On the CPU, an Integration UD-IQ1_M run (4K,
  four tokens) dumped 342 FP32 outputs of layers 0 and 39–42, including the
  `ffn_norm` output for the 67 prefill rows and every decode row, and none
  contains a nonfinite value. An eager CUDA recheck of UD-IQ3_XXS is in
  progress.
- **Single recovered NVIDIA allocation finding** during persistent-weight
  materialization (see below). No allocator workaround.
- **CPU-only economy.** Real-weight CPU decode is 0.45 tok/s, and CPU
  activations at 32K are 34.4 GB. Neither has been profiled.
- **Prefill economics at 1M.** The 1M needle run takes 2,643 s wall and
  prefill dominates; the row-padding surplus (~3%) and decode-row sparse
  attention (~1% of decode) are understood, but no profile of the 1M
  hot path was taken yet.
- **Future scope.** DSpark, dense TP2 execution (design, geometry layer and
  remaining plan in [Dense TP admission and design](#dense-tp-admission-and-design-2026-12-02)),
  multi-rank images, batched sequences and an 8-image GPU-tower workspace.
  The GPU indexer score pass is single-threaded per row and re-decodes
  keys after the tensor-core change; tune it only after a profile.
- **Historical B/C IDs.** IDs from runs before the clamp correction are not
  an oracle.

## Dense TP admission and design (2026-12-02)

### Admission defect (fixed)

The original rule rejected only `tp_degree > 1 || pp_degree > 1`. A MoE
request is canonicalized into a single-domain ExpertOverlay before
`validateTPPPConfiguration`, and that installation retires the simple TP
selectors (`tp_degree` becomes 1, the devices move into the overlay's
continuation domain). Every multi-device DeepSeek-V4 form therefore passed
admission and reached graph construction with a multi-participant
continuation whose attention was silently replicated (the schema replicates
every attention operand and the graph emits no attention collective), an
execution mode that was never implemented or validated:

- `--tp-devices` over CUDA devices or CPU NUMA endpoints;
- a compact `--expert-tier` continuation with more than one participant;
- authored local pipelines (`--pp-stage` without `--pp`) and cross-rank
  pipelines, whose projected stage configs no longer carry the stage list;
  these failed only late, in `DeepSeekV4GraphConfigBuilder`;
- automatic planning, which proposed multi-device continuations and
  pipeline splits for DeepSeek-V4 without consulting validation.

`DeepSeekV4TopologySupport.h` owns the contract (one dense owner, no stage
split; routed-expert tiers of any width) and both diagnostics.
`TPPPValidator` measures the widest dense owner over the simple selectors,
the overlay's continuation/base/shared roles and pipeline-stage domains;
`validateResolvedGlobalStageTP` rejects a cross-rank stage split; automatic
candidate construction never proposes a multi-participant DeepSeek-V4 dense
pool or a pipeline. `V2_Integration_DeepSeekV4DenseTopologyAdmission`
(preflight, device-free) runs the real parser, compiler and candidate search
for each form, proves with a negative control that the original rule accepted
the canonical configuration, and keeps the supported overlays (one
continuation device plus GPU or multi-NUMA CPU expert tiers) admitted.

The same fixtures exposed a generic over-rejection: installation copies every
overlay tier into `domain_definitions`, and `validateNamedDomains` applied
the uniform dense-TP head rules (`n_kv_heads` and `n_heads` divisible by the
width) to expert-only tiers, which own no heads. DeepSeek-V4 (`n_kv_heads` =
1) with a CPU tier over two NUMA ranks, or a two-KV-head Qwen MoE with a
three-NUMA tier, was rejected although automatic planning proposed it. The
rule now skips tiers the typed overlay plan declares expert-only (not a
continuation, base or shared role and not a pipeline stage);
`V2_Integration_ExpertOnlyTierHeadGeometryAdmission` covers both models, a
dense multi-rank continuation that must still fail, and auto/validation
agreement.

### Design: head-sharded dense TP

Target: the vLLM `--tensor-parallel-size=2` deployment, generalized to
rank-local dense TP over N homogeneous CUDA participants and node-local CPU
TP over NUMA endpoints, reusing the Qwen35MoE LocalTP machinery (per-device
symmetric graphs, graph-visible collectives, one TensorParallelConfig
authority, per-participant arenas). The native source and weight BOM use the
geometry below. Execution admission still rejects every multi-participant
continuation; pricing and preparing a weight rectangle are not graph support.

**Partition** (`DeepSeekV4TensorParallelGeometry`).
wo_a reads H/G = 8 consecutive heads per group, so each participant owns a
contiguous run of complete groups and exactly their heads, and its local
attention output is already wo_a's local input. Groups split equally with the
remainder on the earliest participants: N = 2 gives 32/32 heads, N = 3
gives 24/24/16 (`TensorParallelConfig::equalSplit` would give 22/21/21 and
cut a group), N = 4 gives 16 each, up to N = G = 8.

| Original `blk.<layer>.` operand | TP form | Original-axis start; extent (Flash) |
|---|---|---|
| `attn_q_b.weight` | column-parallel (output rows) | `head_start*512`; `head_count*512` |
| `attn_sinks.weight` | per-head FP32 vector | `head_start`; `head_count` |
| `attn_output_a.weight` (grouped) | output rows by group | `group_start*1024`; `group_count*1024` |
| `attn_output_b.weight` | input-parallel (K), then one TP sum of `ATTN_PROJ` | `group_start*1024`; `group_count*1024` |
| `attn_q_a`, `attn_kv`, norms, compressors, `indexer.attn_q_b` and other indexer operands, HC mixers | replicated | full |

**Native weight milestone.** `bindParticipants` projects ordered membership
into the existing `TensorParallelConfig`, with the original latent replicated.
Both `WeightManager` and `WeightShardGeometryResolver` authenticate the selected
rank against the whole-group partition and resolve the same original native
weight window. The existing GPU load ring reads `q_b`/`wo_b` directly from
those original rectangles, without owning compact CPU matrix copies. `wo_a`
and sinks retain exact native slices for the ordinary TransferEngine upload;
their device allocations hold independent PMA claims through retirement.
Preparing a K shard never dequantizes or rounds an original block boundary.
The weight BOM prices each replica on each consuming allocator and uses the
existing prepared-pool layout for the local matrix.
None of those bytes represent attention collective traffic. The future `wo_b`
TP sum consumes one hidden-width partial per *live* row per participant.

The focused model-free gates are `V2_Integration_DeepSeekV4TensorParallelWeights`
and `V2_Integration_CUDA_DeepSeekV4ShardReplay`. The CUDA test builds a sparse
GGUF with Flash-width projection operands and freezes three logical source
windows (24/24/16 heads). Only one participant at a time binds the physical
CUDA device; independent original-coordinate Q8 dots guard the projection
outputs. It verifies repeated native captures and participant-ordered reduction
of `wo_b` partials, not NCCL or multi-device inference. There is no full-model
memory, throughput or quality claim from this fixture.

State banks are replicated: every head of every participant reads the one
shared 512-wide latent (K == V), so each participant keeps the full raw
window ring, compressor state and compressed/indexer pools (3,514 B/token at
release geometry, plus the fixed rings). This is the simplest correct choice;
splitting the latent would need a collective inside every attention read.
The lightning indexer is replicated: its per-block score sums 64 heads in one
fixed FMA order, so a head-sharded indexer with a cross-participant reduction
would change float order and can flip near-tie selections. Replication keeps
selection bit-identical to single-device (exact top-k, lower id on ties).
The exact economical alternative is vLLM's row split
(`indexer_tp_shard_min_rows`): each participant scores all heads for a slice
of query rows and an allgather publishes the selected ids (rows x 512 x 4 B).

The participant arena BOM (`deepSeekV4ParticipantArenaExtensionBytes`) is the
single-device declaration inventory with only `DSV4_Q`, `DSV4_ATTN` (rows x
local heads x 512) and `DSV4_OA` (rows x local groups x 1024) sized to the
participant; banks, indexer scratch and the widened trunk are paid in full
by every participant. `V2_Integration_DeepSeekV4TensorParallelGeometry`
proves it exact for N = 1..4.

N is bounded by G. Beyond it a participant would own part of a group. Because
wo_a and wo_b are both linear, that is representable with column-sliced wo_a
inputs and overlapping wo_b columns under the same single TP sum, but it is
not implemented; `partition()` rejects it explicitly.

**Numerical contract.** The same as the existing Qwen dense TP paths: TP
output is not byte-identical to single-device. Per-head work (q_b rows, head
norm/RoPE, sparse attention with sinks, wo_a groups) is the same arithmetic
per head, except that the q_b GEMM runs with a smaller N and may select a
different kernel tiling. wo_b's K-sum is split into participant partials and
combined by the graph-owned TP sum (`addWoAllreduce` ->
`createTPAllreduceStage`: NCCL on rank-local CUDA, MPI on CPU), which is
deterministic for a fixed topology across replays. The indexer and its
selection are exact. Acceptance: tiny-model greedy tokens equal single-device
or differ only at documented near-ties, stage cosine per layer >= 0.9999
against single-device, and byte-identical replays of the same TP topology.

**Remaining plan**, in dependency order:

1. One TP assignment authority with DeepSeek-V4 query granularity H/G and
   one replicated KV head, used wherever the continuation's
   `TensorParallelConfig` is built: `InferenceRunnerFactory::applyLocalTPAssignment`
   (`fromLocalTPContext` ignores granularity), `RankOrchestrator` (QFN branch
   near the TP declaration), `MoEOverlayLocalCapacityPlanner`,
   `RankMemoryPlanInputs`, `preservesModelShardOwnership` and
   `TPPPValidator`, mirroring the QFN `TensorParallelAssignmentDeclaration`
   path. These serving entrypoints must consume the native source milestone's
   `DeepSeekV4TensorParallelGeometry::bindParticipants` rather than independently
   recomputing query intervals.
2. Weight schema, native loader and per-participant weight sizing are independent
   of distributed execution. The focused fixtures include exact FP32 vector reads,
   original native matrix/codebook blocks and prepared ownership.
3. Graph: `DeepSeekV4Graph::buildAttentionGraph` uses the shard's heads in
   `q_norm_rope`, `SparseAttention` and the sink binding, its groups in
   `GroupedProjection`, local K for `wo_b`, then `addWoAllreduce`. The
   indexer, compressor, banks and the frontier stage are unchanged.
4. Arena: `getResolverConfig`/`applyDeepSeekV4BufferGeometry` and
   `ActivationMemoryEstimator::declareSchemaStorage` take the shard;
   extend `AdmittedRootsEqualTheActualGraphInventory` to N = 2, 3, 4.
5. Compose the native participant weight BOM with the graph's exact workspace,
   arena, replicated state and runtime collective roots in the complete rank plan.
6. MoE on the TP continuation: sqrt-softplus and hash routing (token ids),
   `exp_probs_b` bias, clamped SwiGLU and the ungated shared expert on the
   continuation's expert paths (GateUpOwnedDownColumns is the homogeneous
   CUDA default; TensorSharded shared expert; Apportioned on CPU).
   `InferenceRunnerFactory` overrides expert sharding modes only for
   qwen35moe/qwen4exp and must include deepseek4. Run the clamp sweep for
   those policies.
7. Embedding and vocabulary head as in Qwen TP, with the HC trunk expansion
   after the embedding collective and the HC terminal read before the
   column-parallel head. The image bank is replicated per participant.
8. Prefix cache: every participant holds identical replicated banks; decide
   whether `DeepSeekV4AuxiliaryState` archives once and restores to all
   participants or each participant archives its own copy.
9. Admission: relax the contract to a homogeneous continuation of at most G
   participants, let auto propose it, keep PP rejected.
10. Gates: CPU TP N = 2 and 3 on a multi-NUMA host, CUDA TP2 on a two-GPU
    host, captured replay with full/partial/zero live rows and request
    reset, PerfStats proving one attention TP sum per layer per forward.

**Hardware.** Each DGX Spark (GB10) has one GPU and one NUMA node, so neither
rank-local CUDA TP2 nor CPU TP can run there; two Sparks would form a
cross-rank (global) GPU domain, which is not the vLLM rank-local form. The
CUDA TP2 cell needs the two-GPU (2x RTX 3090) Xeon host; CPU TP needs its two
sockets.

## Model summary

43 main layers, d=4096, 64 query heads of 512 (MQA: one 512-wide latent with
K == V), RoPE on the last 64 dims, q LoRA 1024, grouped low-rank output
(8 groups x 1024), sliding window 128, per-layer compression ratios
`[0, 0, (4, 128) x 20, 4]`, lightning indexer (64 heads x 128, top-512) on
ratio-4 layers, attention sinks, 4-way hyper-connections with 20 Sinkhorn
iterations, 256 routed experts top-6 with sqrt(softplus) scores, selection
bias, route scale 1.5 and token-id hash routing on the first 3 layers, one
shared expert, SwiGLU clamped at 10, YaRN (factor 16, original 64k) on
compressed layers only. Vision: 32-layer ViT (1024 wide, 2D RoPE) + 3x3 unfold
aligner; image spans attend bidirectionally and use `exp_probs_b_vl`.

Mathematical oracle: `python/reference/deepseek4.py` (full-recompute FP32,
official QAT rounding on by default, `qat=False` for the pre-QAT formulation),
validated against llama.cpp b12079 with `scripts/deepseek4/`. Without QAT,
prefill stage cosine >= 0.9999 on non-indexer stages; indexer top-k differs
only on near-ties caused by llama.cpp's Q8 activation quantization. llama.cpp
skips the QAT rounding, so it is no longer the token oracle.

## Reuse map (QFN primitives)

| DSV4 concept | QFN component | Relation |
|---|---|---|
| hc x d residual stream | QFN trunk (`residualWidth()`, embedding trunk expansion, branch read/write/head hooks in `QwenGraphBase`) | Reused plumbing. DSV4 adds a Sinkhorn read/write/head mixer selected by a typed residual-mixer policy next to Qwen4Exp's low-rank GR mixer. |
| Compressed KV pools, raw window, compressor partial state | Model-owned arena banks (`AttentionStateOwner::ModelBanks`); the canonical cache is a frontier-only hybrid of `model_state` layers | Installed: see "KV cache architecture". An `ICacheAuxiliaryState` owner is still needed for prefix archive/restore and MTP rollback. |
| Lightning indexer scoring + top-k | `QwenSparseAttention` indexer (relu(q.k) head sum, bounded top-k with stable lower-id ties) | Partly reusable: DSV4 adds learned per-token head weights and selects compressed entries, not token blocks. |
| Sparse attention | `QwenSparseAttentionStage` (selected raw tokens, GQA, gated) | Different: DSV4 attends window raw entries plus selected/all compressed entries directly, MQA K==V, sinks, inverse RoPE on output. New stage. |
| MoE pipeline | `Qwen35MoEGraph` routing/dispatch/grouped experts | Reused with extensions: sqrt(softplus) scoring, selection bias, route scale, hash routing, clamped SwiGLU, ungated shared expert. |

## Phases

1. Single participant, existing quant types (Q8_0/BF16/F32 and the unsloth
   K/IQ expert mixes), CPU + CUDA. ROCm fails with
   `DeepSeek V4: ROCm unimplemented`. Prefix cache, MTP/DSpark and dense
   TP/PP are rejected explicitly for `deepseek4` until implemented;
   ExpertOverlay (`--expert-tier`, GPU + CPU tiers) is supported.
2. MXFP4 tensor type (E8M0 scale + E2M1 LUT; IQ4_NL-shaped kernels).
3. Multi-GPU for the 144 GiB MXFP4 GGUF (2x H100): TP2 or PP2.
4. Vision tower/aligner, image-token routing, OpenAI image content arrays.
5. DSpark drafter (optional).

*Superseded status (2026-12-01):* phases 1, 2 (#38) and 4 are implemented.
Phase 3 dense TP/PP and phase 5 are open; multi-GPU placement uses
ExpertOverlay.

## Local validation constraints

The release model (>= 81 GiB) cannot run on the development host; tiny random
checkpoints built by `scripts/deepseek4/make_tiny_checkpoint.py` carry every
structural feature and are converted with stock llama.cpp.

## Progress (2026-11-04)

- Phase 1 text graph runs on CPU and CUDA (RTX 3090) and under ExpertOverlay
  (cuda:0 + cpu:0 tiers, token-identical to pure CUDA).
- Tiny-model evidence: CPU stage cosine >= 0.99 against the FP32 reference
  for every stage/layer (457-token prompt and decode); CPU greedy tokens equal
  llama.cpp for 9 tokens; CUDA follows the FP32 reference except at near-ties.
- SwiGLU clamp implemented in every CPU/CUDA MoE path; a binding clamp (1.0)
  gives CPU == CUDA tokens and 7/8 equal to llama.cpp.
- Unsloth UD recipes (IQ2_XS/IQ2_XXS/IQ3_XXS experts, Q5_K/Q6_K shared,
  Q4_K embed/output) reproduced on a 256-wide tiny model and run on CPU/CUDA.
- Planner BOM on header-only sparse copies (unsloth rev `87ce1581`): one
  device needs 115.9 GiB (UD-IQ1_M) / 117.5 GiB (UD-IQ2_XXS) at 32K context
  because CUDA packs IQ2_XS experts at about 1.41x their GGUF size. A single
  H100 (93 GiB) therefore needs a CPU expert tier, or two GPUs.
  *Superseded:* with #73 every Spark-fitting UD variant is admitted at GGUF
  file density on CUDA (`V2_Integration_DeepSeekV4UDVariantWeightDensity`).

## MXFP4 (2026-11-04)

- Official routed experts are FP4 E2M1 + E8M0/32, bit-identical to GGUF
  MXFP4 (`scripts/deepseek4/verify_gguf_exactness.py`). unsloth `UD-Q8_K_XL`
  (MXFP4 experts, BF16 elsewhere) reproduces every sampled official tensor
  exactly; ggml-org `MXFP4` stores the FP8 projections as Q8_0 (~0.5% error).
- `TensorType::MXFP4` / codebook 25: the sixteen code bytes keep IQ4_NL's
  nibble order and payload; the E8M0 exponent becomes the exact FP16 scale
  2^(e-128). Only the 16-entry lookup differs from IQ4_NL, which supplies the
  arithmetic policy and certified schedules. Exponents without an exact FP16
  scale are rejected at preparation (real checkpoint exponents span 2^-9..2^-5).
- CPU (AVX2/AVX-512 nibble LUT), CUDA (GEMV, dense prefill, grouped MoE
  prefill/decode incl. IMMA, expert-tier movement) and embeddings support it;
  ROCm rejects codebook 25 and RepackFormat::MXFP4 explicitly.
  *Superseded:* ROCm MXFP4 shipped with #38; only the DeepSeek-V4 graph is
  ROCm-unimplemented.
- GPU bytes: 18 per 32 values (1.06x the GGUF). UD-Q8_K_XL needs 158.8 GiB of
  weights (MXFP4 experts 137.1 -> 145.1 GiB), 163.9 GiB at 32K context.
  A 17-byte layout would need a codebook-specific scale plane in every
  NativeVNNI kernel; not done.
  *Superseded:* #73 stores GPU MXFP4 at the native 17 B per 32 values (see
  [Native-layout weight storage](#native-layout-weight-storage)); the
  18-byte figures here and in the planner BOMs below are historical.

## KV cache architecture (2026-11-04)

DeepSeek-V4 attention state is owned by the model, not the generic KV cache.
`GraphConfig::attention_state_owner = ModelBanks` (single authority
`models/AttentionStateOwner.h`) makes `DeviceGraphOrchestrator` build the
zero-payload hybrid cache: every layer is a typed `model_state`
`HybridLayerKind`, with no FA slab and no GDN bank. The cache still owns the
sequence frontier (device head/count rows, request reset). On GPU the terminal
layer's `AdvanceSequenceFrontier` stage publishes the forward's real rows once
(`advanceRecurrentSequenceState`, the all-GDN slice contract). CPU positions
remain orchestrator-owned. The frontier stage consumes the same row
extent (device live-row count when bound) as every bank kernel, so a padded or
zero-live chunk cannot advance it past the banks. `addKVCacheAppend`, the duplicate `kv_v` GEMM and
`kv_norm_rope_v` are gone. The planner classifies the layers as
`LayerStateKind::ModelOwned`, which gives 0 KV bytes.

Official QAT (`inference/kernel.py`, `scale_fmt=ue8m0`), shared CPU/CUDA code in
`kernels/deepseek4/DeepSeekV4KVFormat.h`:

- Window kv and main compressor output: nope channels pass through FP8 E4M3 in
  blocks of 64, with scale `2^ceil(log2(max(amax,1e-4)*fl(1/448)))`. The rope
  channels are BF16.
- Indexer q (after RoPE) and indexer compressor output: Hadamard
  (Sylvester order, scaled by d^-0.5), then FP4 E2M1 in blocks of 32, with
  scale `2^ceil(log2(max(amax,6*2^-126)*fl(1/6)))`.
- Rounding is RNE throughout, and the scale bit formulas match `fast_round_scale`.

`HeadNormRope` applies the QAT as a post-operation, so `K_PROJ` holds exactly
the stored window values.

Persistent banks are arena roots in INT32 words carrying packed records,
laid out `[layer region][sequence][rows][record]` (one sequence today):

| Bank | Record | Rows per sequence | Per-token cost (release) |
|---|---|---|---|
| raw window ring | 584 B fp8_ds_mla (448 E4M3 + 64 BF16 + 7 UE8M0 + pad) | `window` (128) | fixed 3.2 MB |
| main compressed pool (CSA/HCA) | 584 B | ctx/4, ctx/128 | 21*146 + 20*4.56 B |
| indexer pool (CSA) | 68 B MXFP4 (64 B nibbles + 4 E8M0) | ctx/4 | 21*17 B |
| compressor kv/score state | FP32, as official | 2*ratio | fixed 22 MB |
| indexer score scratch | FP32 | min(rows, 64 MiB / (4*ctx/4)) | <= 64 MiB |

Each chunk reads its own window keys from `K_PROJ` and its own compressor
projections from scratch. Earlier positions come from the ring/state, which
are overwritten only after their readers (`raw_store` after `attention`,
`comp_store` after `comp_pool`). Blocks that straddle chunks are therefore
exact for any chunking, and nothing in the window ring or compressor state
scales with the prefill chunk. The carried banks are zeroed and published once
at setup (`DeepSeekV4Graph::initializeCacheAuxiliaryState`). Readers decode
records on the fly. The lightning-indexer per-32-block FP4 dot products are
exact in FP32, and heads accumulate with fused multiply-add in a fixed order,
so CPU and CUDA scores are bit-identical. The QAT, Hadamard, record and score
arithmetic uses explicit non-FTZ `.rn` operations on CUDA (the TU is compiled
with `--use_fast_math --ftz=true`), so IEEE subnormal results such as FP4 0.5
at the E8M0 floor (2^-127) match the CPU; norm/RoPE/softmax arithmetic is not
part of this byte contract. GPU indexer scoring runs in passes of
`deepSeekV4IndexerScoreRows` rows (`kDeepSeekV4IndexerScoreBudgetBytes` =
64 MiB), with an exact top-k and an unchanged tie rule (score descending, block
id ascending).

Admission charges these banks exactly once. The GPU arena is priced from the
same schema resolution the orchestrator registers, and is cross-checked
fatally against `deepSeekV4ArenaExtensionBytes` (a unit test proves extension
bytes equal the resolved declarations). This fixed two defects:

- The GPU activation estimate returned before the DSV4 extension, so no DSV4
  bank was ever charged on GPU.
- Caches without attention layers no longer reserve full-context FP32
  conversion scratch (`CUDARingKVCache`/`ROCmRingKVCache` with `n_layers_==0`),
  which had cost ~4 GiB at 1M.

Planner dry-run (UD-Q8_K_XL header, `--device cuda:0 --no-prefix-cache`):

| Context | KV old -> new | DSV4 pools | Indexer scratch | Workspace old -> new | Total old -> new |
|---|---|---|---|---|---|
| 32K | 2.7 GB -> 0 | 115 MB (0.107 GiB) | 2 MiB at 64 rows | 1.4 -> 1.3 GB | 163.9 -> 161.3 GB |
| 1M | 86.0 GB -> 0 | 3.68 GB (3.43 GiB) | 64 MiB | 5.3 -> 1.3 GB | 251.1 -> 164.7 GB |

Context-proportional state: 3,514 B/token. vLLM uses 3.4-3.8 KB with an FP8
indexer; the MXFP4 indexer here is lossless because of the FP4 QAT.

Validation (tiny models, 457-token prompt, greedy):

| Model / path | Tokens vs `deepseek4.py` (QAT) |
|---|---|
| dsv4-vision-tiny-ff256-bf16, CPU | 8/8 equal (prefill bucket 512 and 100) |
| dsv4-vision-tiny-ff256-bf16, CUDA | 8/8 equal, == CPU |
| dsv4-tiny-q8kxl-layout-bf16exps (UD-Q8_K_XL analogue), CPU and CUDA | 8/8 equal, CPU == CUDA |
| dsv4-vision-tiny-q8, CUDA | 6/6 equal (bucket 512, 64, 100); ExpertOverlay cuda:0 (8 experts) + cpu:0 identical |
| dsv4-vision-tiny-q8, CPU | first 3 equal; step 3 picks '070', ref rank 4 (top-1 4.271, rank-4 4.035: 0.24 logits; QAT ref top-1/top-2 margin 0.16). Pre-QAT baseline (old binary): CPU diverged from the reference at step 4 and from CUDA at step 4 |

- `serve` with deterministic chat completions A, B, A gives identical A
  outputs on CPU and CUDA (request reset).
- Given Llaminar's own dumped inputs, the indexer pool equals the official
  compressor output exactly, and the selection equals exact top-k.
- Stage cosines against the QAT oracle (bf16 model, CPU prefill) are >= 0.997
  except attention at the CSA layers (0.980 / 0.973). This is near-tie
  amplification, not an arithmetic error: Llaminar's activations differ from
  the FP32 oracle by about 1% RMS, and the FP4 QAT turns that into flipped
  E2M1 codes (about 5% of indexer q values) and different top-k sets on
  near-ties. The official BF16 path has the same sensitivity.

Kernel resources (ptxas, sm_86 and sm_90, `--warn-on-spills` fatal): every
DSV4 kernel has 0 spill bytes on both architectures, and
`CUDARingKVCache.cu` is also spill-free on sm_90. Notable registers at sm_90:

- `sparseAttentionKernel`: 130 registers and 16 KB smem. At 256 threads that
  is one CTA/SM, which is the occupancy limiter to tune.
- `indexerScoreKernel`: 39 registers.
- `compressorPoolKernel` and `headNormRopeKernel`: 37 registers and 3 KB smem.
- `rawStoreKernel`: 30 registers.

`ncu` is not available inside the dev container, so occupancy and throughput
profiling is still open.

Regressions:

- `V2_Unit_DeepSeekV4CPUKernels`
- `V2_Integration_DeepSeekV4CompactKVContracts` (preflight, device-free): QAT
  hand values, codecs, 584/68 B records, chunk-straddling compressor/window
  state, bounded scratch, and the single admission inventory.
- `V2_Integration_CUDA_DeepSeekV4CompactKV` (preflight): byte-exact CUDA vs
  CPU QAT and packing, device chunking invariance, bit-identical indexer
  scores, and bounded passes == one pass.
- `Test__HybridKVCache` model_state map/cache.
- `V2_Integration_DeepSeekV4ArenaAdmission` (preflight, device-free):
  - the GPU arena prices every registered root once (cross-checked against
    the declared inventory), and only the pools and the bounded scratch scale
    with context;
  - the canonical cache charges no KV payload;
  - no K/V conversion scratch exists without attention layers, with a dense
    control.
- The CUDA suite also proves:
  - the frontier-only CUDA cache publishes no conversion scratch and advances
    its device frontier once per forward, including across reset/replay;
  - every indexer score is the same binary32 word on CPU and CUDA;
  - normal inputs with subnormal QAT/decode/score results survive CUDA FTZ
    (negative control: a plain multiply in the Hadamard scale fails it);
  - captured production stages (pool, store, attention, raw store, frontier)
    replayed over padded chunks with full, partial and zero live rows leave
    rows beyond the live count untouched, make zero-live replays a no-op,
    advance the frontier by exactly the live rows, equal one eager
    whole-prompt execution byte for byte, and reproduce after request reset.
- `DeepSeekV4Admission.AdmittedRootsEqualTheActualGraphInventory` compares the
  admitted roots with the actual `DeepSeekV4Graph` schema/resolver inventory,
  root by root, for CPU and GPU allocators and several row envelopes.

Open:

- Prefix archive/restore of the banks: needs an `ICacheAuxiliaryState` owner,
  and the prefix gate keys on `ModelBanks`.
- Per-sequence banks for 8-way batching: the layout already has the sequence
  axis.
- The GPU indexer selection still emits the selected ids from one thread, and
  scores re-decode each key per head. Profile and tune both at 1M before
  production.

## Official-weight exactness evidence

`scripts/deepseek4/verify_gguf_exactness.py --json` compares one row of each of
twelve tensors (three routed-expert rows across layers 0/21/42, attention
q_a/q_b/kv/wo_b, shared expert, indexer, router, embedding, head) against
`deepseek-ai/DeepSeek-V4-Flash-Vision-Exp@6821d6ad`. The exact tensors, rows
and every compared byte range (URL, offset, length) on both sides are recorded
in:

- `dsv4-gguf-exactness-ud-q8kxl.json`: unsloth `UD-Q8_K_XL@87ce1581`, all 12 samples bit-identical.
- `dsv4-gguf-exactness-ggml-mxfp4.json`: ggml-org `MXFP4@45ddc483`, experts and router
  bit-identical; the FP8 projections, embedding and head are Q8_0 (relative L2 about 5e-3).

This is sampled evidence: it is not exhaustive checkpoint equality. It shows that
the converters keep the official FP4/E8M0 expert bytes and map FP8 (128x128
E8M0 block scales) and BF16 exactly to BF16 for the sampled tensors.

## Native-layout weight storage

PR #73 replaces the expanded/per-block-scale IQ preparation used by the
old CPU expert tier and migration path (roughly 2.4x GGUF at the IQ3 model
mix, or about 247 GB for a 103 GB file). CPU coded units and GPU superblock
metadata retain the source code and scale bits; charge the live resident
experts, staging, and shadow slots separately. The real GB10 observations
below distinguish a source-byte estimate, a materialized tier, and a
published transfer. A compact allocation or a passing byte-accounting test
is not evidence that a live migration took place.

GPU MXFP4 uses the native 17 B per 32 values (16 code bytes and an E8M0 byte
scale plane). The earlier 18 B figures in the historical MXFP4 design and
vLLM comparison describe the retired FP16-scale layout.

## Cluster run requirements (pending owner decision; no GPU window authorized)

Target: compare Llaminar on UD-Q8_K_XL (official-quality weights) with the
production deployment. The earlier image `ghcr.io/fank/llaminar:dsv4-fe3d60304bbb`
(sha256:013075b4...) predates MXFP4 and is superseded for this plan; it only
loads the lossy UD-IQ* files.

- Image: rebuild the sm_90 Release image from a commit that includes MXFP4
  (398ad5150 or later), CUDA archs `86;90`, ROCm off; push to GHCR (private,
  needs a pull secret) and record the digest.
- GGUF: `unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF@87ce15810931a270f165e5e50439cd446f6b4ba5`,
  `UD-Q8_K_XL/*-0000{1..5}-of-00005.gguf` (150.75 GiB) in one read-only directory;
  point `-m` at shard 1. Text only: content arrays are not supported yet.
  *Superseded:* image content arrays are implemented (see Vision); a cluster
  run would add `--mmproj`. The memory figures in this section predate the
  17-byte MXFP4 layout.
- Command: `llaminar2 serve -m <shard1> --expert-tier 'gpu=cuda:0,cuda:1;priority=0'
  -c 32768 --no-prefix-cache --no-mpi-bootstrap --host 0.0.0.0 --port 8080`,
  env `HOME=/tmp OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close`.
  Health: `GET /health`. No `--mtp`, TP/PP flags or CPU expert tier (the pod's
  default seccomp/no SYS_NICE blocks the CPU expert pool's NUMA calls).
- Memory: the planner's single-device BOM is 161.3 GiB at 32K (weights 158.8,
  of which MXFP4 experts 145.1; KV 0; DeepSeek-V4 arena incl. 0.1 GiB pools
  0.26; workspace 1.3; graphs 0.1). Before the compact KV it was 163.9 GiB.
  The 2-GPU split is NOT certified: dense/shared weights (~13.7 GiB), KV and the
  continuation workspace live on cuda:0, so an even expert split would put about
  90 GiB on cuda:0 against 93.09 GiB usable. A topology-aware per-device BOM
  (planner `--dry-run --explain-placement` on the 2-GPU topology, or a
  synthetic 2xH100 inventory) must show both devices fitting before declaring
  the plan feasible. Llaminar fails closed at startup if they do not fit.
- Oracle: llama.cpp b12079 (`71efc559a`) CUDA build with
  `-DCMAKE_CUDA_ARCHITECTURES=90`, `llama-server -m <shard1> -ngl 999 -c 32768
  -np 1 --jinja` on the same GPUs (llama.cpp keeps the GGUF at file size).

## Production vLLM parity matrix (target of the 1:1 comparison)

Reference deployment: PCAI P0 evaluation boot of 2026-11-03 (`vision-vram-p0`,
image `vllm-pcai@sha256:a679f68d…`, exact production arguments), on the
official safetensors checkpoint `6821d6ad`. Its measured results are the
baseline; the comparison reruns the same client suite against Llaminar and
needs no new vLLM boot.

vLLM arguments and the corresponding Llaminar state (rows updated
2026-12-01 where the implementation changed):

| vLLM setting | Value | Llaminar today | Needed for 1:1 |
|---|---|---|---|
| Checkpoint | official FP8 + MXFP4 safetensors | UD-Q8_K_XL GGUF: same values, FP8 tensors widened to BF16 | FP8 E4M3 128x128 block weight type, rebuilt exactly from the BF16 copy (-4.6 GiB) |
| Expert weights on GPU | MXFP4, 17 B/32 | done (#73): native 17 B/32 | - |
| `--tensor-parallel-size=2` | heads and experts split across both GPUs | DSV4 rejects TP/PP; only ExpertOverlay (dense on cuda:0) | dense TP2 for DSV4 attention/shared (balanced 2-GPU memory) |
| `--max-model-len=1048576` | 1M | done: no generic KV; 3,514 B/token packed pools (3.43 GiB at 1M) | - |
| `--kv-cache-dtype=fp8`, `--block-size=256` | `fp8_ds_mla` 584 B/entry, FP8 indexer 132 B | done: 584 B fp8_ds_mla + 68 B MXFP4 indexer (lossless under QAT), official QAT rounding | paged blocks with the prefix cache |
| `--max-num-seqs=8`, `--max-num-batched-tokens=4096` | 8 concurrent, 4096-token chunks | exactly one request per graph | per-sequence pools, batched DSV4 graph |
| prefix caching (default) + `SimpleCPUOffloadConnector` 192 GiB | GPU + host tier | done: DSV4 ring/pool bank archive + restore (disk v6, `DeepSeekV4ArchiveGeometry`); RAM tier admitted | - |
| `--speculative-config` DSpark k=5, per-batch [[1,2,5],[3,4,3],[5,8,2]] | drafter in checkpoint | MTP rejected; DSpark absent | DSpark drafter (GGUF `dspark` tensors) + dynamic depth |
| `--moe-backend=humming` | FP8 MoE activations | int8 (Q8) activations on NativeVNNI | none required for function; numerics differ |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` | indexer scratch cap | done: row passes bounded by 64 MiB (`kDeepSeekV4IndexerScoreBudgetBytes`) | - |
| `--offload-backend=uva --cpu-offload-params vision aligner embed_tokens` | 0.93 GiB/GPU freed | host vision tower (BF16, PMA-admitted); embedding on GPU | optional host embedding |
| `--compilation-config FULL_AND_PIECEWISE`, async scheduling | full graphs | full captured graphs | equivalent |
| `--reasoning-parser/--tool-call-parser deepseek_v4`, thinking `high` default | official DSV4 encoding | done: native DSV4 encoder, `reasoning_effort`, DSML tool calls | - |
| `--enable-prompt-tokens-details` | cached-token usage | — | report prefix-cache hits in usage |
| `--attention-config indexer_tp_shard_min_rows` (idxshard candidate) | TP split of indexer prefill rows | n/a without TP | row-sharded indexer once dense TP exists |

Measured vLLM baseline (P0): weights + DSpark 78.61 GiB/GPU, CUDA graphs
0.92 GiB, KV 6.76 GiB -> 1,129,474 tokens (1.08x of 1M), nvidia-smi
~94.4 GiB used of 95.8 per GPU. Decode 1 request 206-218 tok/s; 8 concurrent
943 tok/s total (130 per request); cold 68.7K prompt 4.8 s; cold 273K 25.7 s;
warm 273K re-ask 0.81 s; host-tier 252K reload 0.74-0.93 s; quality 51/60.

## Vision (DeepSeek-V4-Flash-Vision-Exp image input)

Authorities: official `inference/{image_processor,vision,model}.py`; prompt
layout of production vLLM (`vllm/models/deepseek_v4/common/mm_preprocess.py`,
in-vocab sentinels `129257 + type`, `3 - start % 4` IMAGE_PAD prefix);
weights from the llama.cpp `deepseek4v` mmproj (`--mmproj`, unsloth
`mmproj-BF16.gguf` / `mmproj-F16.gguf`).

Done:
- Reference `python/reference/deepseek4_vision.py`: ViT + aligner equal the
  official `vision.py` to 1e-6; end to end on exact-size images greedy tokens
  equal llama.cpp mtmd (6/6, 6/6, 4/6).
- Host admission `multimodal/ImageIO` + `DeepSeekV4ImagePreprocess`: Pillow-
  exact decode (PNG), resize and pad, BF16 patches, blocks, expansion
  (`V2_Unit_DeepSeekV4ImagePreprocess`). JPEG decodes with stb (may differ from
  libjpeg-turbo by a few code values).

Runtime (implemented, CPU and CUDA):
- `--mmproj <gguf>` loads the llama.cpp `deepseek4v` projector into a host
  FP32 tower (`DeepSeekV4VisionEncoder`, oneDNN sgemm) after checking from
  GGUF metadata that the text model is a vision checkpoint
  (`exp_probs_b_vl` on every layer, `DeepSeekV4Config::visionCapable`).
  `app/PromptImageEncoderFactory` owns this; production vLLM likewise keeps the
  tower off the GPU (UVA offload). A GPU tower is later performance work.
- Request side (`multimodal/PromptImageEncoder`, DSV4 implementation
  `DeepSeekV4PromptImages`): OpenAI `image_url` parts with `data:` URLs in user
  messages render as `<｜deepseek_image｜>` content parts (vLLM's
  `flatten_content_blocks`), the conversation is encoded, then each
  placeholder expands to its padded sentinel block. The result is an immutable
  `PromptEmbeddingRows`: bank rows (one learned row per sentinel type at its
  type index, then every image's aligner rows in block order), a per-position
  map, and the atomic `[START, END]` spans. Remote URLs, images outside user
  messages, more than 8 images, undecodable data and forged sentinel text are
  400s; a server without `--mmproj` answers 400 instead of dropping images.
  Single-shot chat accepts `--image <file>` (repeatable) for diagnostics.
- Admission: `IOrchestrationRunner::setNextPromptEmbeddingRows` attaches the
  rows to exactly one `prefill()`, which requires position 0 and a single
  rank and stages them on every participant
  (`IInferenceRunner::stagePromptEmbeddingRows`). The participant's graph
  exposes its arena roots (`IGraphBuilder::promptEmbeddingBank`:
  `DSV4_IMAGE_BANK [5 + 8 x max slots, d_model]`, `DSV4_IMAGE_ROW_MAP [ctx]`).
  CPU writes them on the host; GPU uploads them in the canonical
  request-input admission transaction (same stream, before its readiness
  event), clearing the previous request's map prefix. Text requests stage
  null. Both roots are priced by the DSV4 arena BOM; a text checkpoint
  declares one element each.
- Graph: `DeepSeekV4PrimitiveStage::ImageMerge` overwrites sentinel rows of
  the embedding before the hyper-connection expansion; `SparseAttention`
  takes the chunk token ids and widens the raw window of span rows to the
  whole span in both directions (`imageSpanExtent` = `get_image_visible`);
  the MoE router selects image-sentinel rows by `s + exp_probs_b_vl` on every
  layer, hash layers included (CPU router, CUDA legacy and owned-row router).
- Prefill chunking never splits a span: `PrefillChunkSchedulerPolicy::
  atomic_spans` ends a chunk before a span that would straddle it; a span
  longer than the largest admitted bucket fails planning (block <= 381 rows,
  so a 384/512-row bucket is required on GPU).

Vision validation (tiny `dsv4-vision-tiny-ff256-bf16` + its f32 mmproj,
greedy, prompt `[image] Describe the picture.`, thinking high):
- Stage dumps vs `deepseek4.py` with image rows (CPU): merged embedding equal
  to 2.6e-6; per-row attention and layer-output errors of image rows are at
  the text rows' level (Q8_0 attention weights with quantized activations
  give ~1% per-projection differences vs the float reference on both); router
  ids of image rows at the hash layers 0-2 match the vl-bias selection for
  98.5/93/93% of rows (remaining flips are score near-ties), text rows 100%.
- Tokens: 616x266 image: CUDA 4/6 equal to the reference, CPU 2/6; 588x588:
  CPU == CUDA byte-identical, diverging from the reference at a 0.009-logit
  near-tie at step 1, then following the reference's next choice.
- HTTP server (CPU and CUDA): image, text, image requests in sequence give
  the oneshot tokens each time (the map reset between requests holds).
- Note: short BOS-prefixed chat prompts on these tiny models diverge from the
  float reference after the first token for text-only requests too (old
  image `dsv4-2190fcad1895` identical); the 457-token prompt below stays
  equal. This is the Q8 activation precision of the tiny random model, not a
  vision defect.

Not yet: GPU vision tower, multi-rank image requests, prefix caching of image
prompts (prefix cache is rejected for DSV4), image-content-aware prefix keys.

## Single-GB10 real-weight result (PR #71 + #73)

Release `99319c088da99739cde0d7ab3608e31114e7336f` includes #73
`3a34136b3f205228f6a5766a93dffb73326ed122`. One CUDA `sm_121` GB10 with NEON
per run; the same Release executable and core DSO ran on both Sparks. The
four real UD-IQ3_XXS shards total **102,999,936,000 B**. Their headers describe
**102,994,586,972 B** of tensor payload, including **95,613,353,984 B** of
routed experts. The 192/256 GPU cap leaves 64 experts per layer on CPU:
**23,903,338,496 B** of source data. This is the expected CPU live weight
payload, not a claim about the size of the entire CPU process. No whole-file
hash or end-to-end raw-weight byte comparison was performed.

### Greedy, 32,768-token context before the clamp correction (.80)

All text requests had the same 67 prompt IDs, seed 42, temperature 0,
thinking off, no prefix cache, and a 768-token limit. Rates below are the
HTTP `/stats` handler's prefill/decode rates. In A the device-owned request
can defer prefill work into generation, so its handler prefill rate is not
an isolated GPU prefill measurement. This is not the canonical benchmark.

| Cell | Weights observed (bytes) | Working storage | Movement | Prefill / decode (tok/s) | IDs |
|---|---|---|---|---:|---|
| A: CUDA only | 102,989,464,892 B PMA weight admission (99.990% of shard length); 101,354,585,856 B attested in the prepared pool | 734,455,124 B CUDA activation arena incl. state; 1,274,450,200 B allocated CUDA workspace; 0 generic KV payload | Not applicable | 15,306.43 / 12.68 | 768; identical to A at 1M |
| B: dynamic CUDA+CPU (Release, #71 `2d333ba6c`, `.80`) | 23,903,338,496 B CPU and 71,710,037,504 B CUDA materialized routed weights | PMA and `ServerReady` pass after both startup fixes | 130 committed live moves; 1,116,078,080 B of coded wire payload at retirement | 22.27 / 4.12 | 768; exact match to both static C runs |
| C: static CUDA+CPU | 79,090,331,452 B CUDA admission; 77,451,247,360 B attested in the CUDA prepared pools. CPU live weights: **23,903,338,496 B** planned and materialized, exactly **1.000x** source bytes | Same 734,455,124 B primary CUDA activation arena; 1.274 GB CUDA workspace; 39,321,600 B CPU kernel workspace and 317,214,848 B CPU expert arena; 0 generic KV payload | Host ledger empty; 0 windows, transactions, commands and bytes | 30.70 / 5.31 | **Differs from A at index 5** |

`generation_tokens.compare_tokens` reports the first differing completion ID
at zero-based index **5** (sixth token): A **12709**, C **27510**. Both finish
with `length`. Completion-ID SHA-256 (signed int32 little-endian):

- A: `05ecbdea493d6ac6acf45564b62d9f87c40eb2bdaff345a5974ca0e589538c76`
- C: `05b1bf59bcc0fe700b4f2afc2ee2673b2296c2c4f5fd0bcbaf5c1146b4c902dc`

A begins “**Why the sky is blue:** Sunlight contains all colors, but air
molecules scatter blue light more than red because blue has a shorter
wavelength.” C begins “**Why the Sky is Blue**” and then “Sunlight contains
all colors, but air molecules scatter blue light more than red because blue
travels in shorter, wavier waves.” Full text and token IDs are in the
retained responses. CPU routed projections are prepared as `GPUAlignedExpert`,
not `BackendNative`. The numerical contract makes the same expert program
byte-identical for matched projection inputs and source weights across CPU,
CUDA and ROCm (`V2_Integration_CUDA_MoEOverlayCPUArithmeticAllFormats`). It
does not establish whole-model equality between different execution graph
families. The drift remains a failed equality check, not an explanation of
its cause.

A production-graph snapshot diagnostic on `.80` reproduced the same sixth-ID
split in an eight-token request with the same 67 prompt IDs (A `[19,16,2619,11687,270,12709,344,8295]`,
C `[19,16,2619,11687,270,27510,344,14817]`). The captured
prefill embedding, layer 0 FFN input, and layer 0 routing IDs and weights are
byte-identical. The first unequal published checkpoint is the **layer 0 routed
expert output, prefill row 0** (the BOS token). Only that row differs at this
checkpoint: 4,095 of 4,096 values differ, with max absolute error `0.1627693`.
The route IDs for row 0 are `[222, 245, 35, 53, 254, 200]`. The assembled
output differs immediately and the layer 1 FFN norm differs in all 67 rows.
The final prefill logit vector differs (max absolute error `1.738716`, RMSE
`0.3110376`). Each run also published 4,096 nonfinite elements at the FFN-norm
checkpoint in each of layers 39–42; that observation is not a parity pass.
The diagnostic published no intermediate decode checkpoints. A targeted
layer 0 replay on `.79` captured C's preweighted route bank at the rooted
reducer. All six BOS slots are populated: four arrive from CPU and two
are identical to the continuation's local CUDA slots. A left-to-right FP32
sum reconstructs C's routed output exactly for all 67 rows. A second control
kept the overlay graph but put all 256 experts on CUDA. Its layer 0 output
and eight-token response exactly match A. Against C, **401 of 402** weighted
route rows match byte-for-byte. Only BOS route slot 0 (expert **222**) differs,
by 4,095 lanes with max absolute error `0.1627693` and RMSE `0.03750190`.
This rules out C's final route sum and shared-expert combine as the source.

The same original GGUF gate/up IQ2_S and down IQ3_XXS projections and the four
captured input rows for expert 222 were replayed through `GPUAlignedExpert`
on old #71 (`5b3404439`, before the #73 merge) and `2d333ba6c`. Hidden Q8,
gate, up, SwiGLU Q8, down, and weighted output match byte-for-byte across the
CPU revisions, with the same prepared plane sizes. Both reproduce C's four
weighted rows exactly at the GGUF clamp of `10.0`. Two pre-clamp BOS
operands exceeded that limit (`gate max=10.0262651`, `up max=10.1084375`).
A diagnostic replay changing only the clamp to zero exactly reproduces the
four live CUDA rows. `launchGroupedImmaPairedGateUpTable` in
`CUDAMoEGroupedPrefillKernels.cu` instantiates the clamped variant only for
MXFP4; IQ2_S uses the unclamped variant despite the
positive layer limit. The CPU representation is not the cause of the first
divergence. The clamp defect was introduced on #71 by `91b902f0e`; the pinned
`develop` `63b053401` contains the ordinary paired IMMA program and MXFP4
weights, but no GPT-OSS expert clamp or format-based limit. The test limit
`7.0` exercises the same operand clipping rule; it does not claim GPT-OSS
model support.

The correction selects the paired IMMA activation epilogue by the model's
policy, not by codebook. The naive clamped specialization spilled for IQ2_S
and IQ4_XS on sm_121. Staging the finished gate/up values in the now-dead MMA
shared memory fixes that compile failure without changing the unclamped
program. In the matched post-fix eight-token Integration probes, all 217
published prefill checkpoints compare byte-for-byte, including layer 0's
routed and combined values and the final prefill logits. A and C return the
same eight IDs. The common nonfinite FFN-norm words in layers 39–42 remain;
byte identity does not clear those observations. The previous B/C IDs are
**not** a post-fix oracle:
the CUDA-owned routes in those cells also used the defective prefill epilogue.
The matched post-fix 32K Integration diagnostic on `.79` returned exactly
identical IDs for **A, B and C**: 67 prompt IDs and 768 completion IDs, with
completion-ID SHA-256 `6323bd09d22555bebfcabb5b1dad7f869799c0b39b0a08b11e12d4e7805a2e5f`.
*Superseded (2026-12-01, integrated head):* these IDs are pre-tensor-core
sparse-attention arithmetic and are not an oracle; the current reference is
`b6ea3bda…` (see Current status → Validation on the integrated head).
The uninstrumented A rerun from fix commit `e2cfb4558` independently
matched both saved B/C ID arrays with the identical request and retired
normally with a clean driver window. The earlier post-fix A/B/C windows
had one new NVIDIA `NV_ERR_NO_MEMORY` finding each and are not E2E passes.
Evidence: `.79:~/dsv4-validation/logs/pr71-e2cfb455-A-32768-integration-final`
and `pr71-2d333ba6-{A,B,C}-32768-integration-clamp-pass2`, plus
`.80:~/dsv4-validation/logs/pr71-snapshot2-{A,C}` and
`.79:~/dsv4-validation/logs/{pr71-layer0-A,pr71-layer0-A2,pr71-layer0-C,pr71-expert222,pr71-clamp-stages-A,pr71-clamp-stages-C}`.

### Expert activation policy audit

For a nonzero limit, the policy clips the gate only from above and the up
operand symmetrically, before SwiGLU and before any Q8 quantization. The
model authenticates routed `swiglu_clamp_exp` and independent shared
`swiglu_clamp_shexp` (falling back to the routed metadata only when absent).
None of these choices depend on coded vs per-block storage or the codebook.

| Activation owner | Before the correction | Corrected path |
|---|---|---|
| CUDA one-row decode: descriptor-table, runtime-bank, explicit packet, split GEMV, floating | Grouped down accepted the layer limit for all formats; split fused-down paths preclamped gate/up | Consume the typed policy at the stage/kernel boundary; clip before fused down or inside the grouped producer |
| CUDA grouped prefill and small-row verifier | Ordered split-K, separate SwiGLU/Q8, floating and parallel IMMA applied the limit for all formats; paired IMMA clipped only MXFP4 | Paired IMMA selects plain/clamped epilogue from the policy; all formats share the clipping rule |
| CUDA LLEP / current-batch / runtime-placement grouped prefill | Assignment and copies own no activation; grouped producer inherited the same paired-IMMA omission | Same clamped grouped production owner, independently of which residents serve the routes |
| Shared expert, CUDA and CPU, including grouped verifier | Shared policy supplied independently; prepared fused-down path clamps materialized operands, grouped path uses its grouped kernel | Policy remains independent of the routed limit and of floating/native storage |
| ROCm one-row decode, explicit packets and shared experts | Main stage rejected nonzero limits; split, ordinary grouped, prequantizing and last-producer epilogues were unclamped | Native and floating decode consume the limit at the actual activation; standalone fused-down stages clamp materialized operands |
| ROCm grouped prefill, LLEP / current-batch, verifier/MTP | gfx906 and WMMA produced gate/up for a common unclamped SwiGLU/Q8 publisher | The common publisher now takes the policy; grouped floating execution clips at its own epilogue |
| Intermediate-shard FFN / ROCm retained variants | Fragment producer bypassed the ordinary activation policy; resident ordinary/persistent, native-layout, HC suffix and grouped frontier computed plain SwiGLU | Fragment and retained graph owners carry the limit separately for routed and shared FFN; the final sum/collective does not evaluate an activation. *Superseded for the full native HC/FFN suffix:* it stays unclamped and rejects a positive limit at preparation (`3f1ba72e0`) |
| CPU serial, grouped prefill/verifier, CPU packet/overlay | Native `GPUAlignedExpert` applied limits before second Q8 quantization; floating fused-down clamped materialized operands | Same arithmetic; reads the model policy through the typed stage declaration |

Focused native regression selectors for the 22-source-format sweep, each with
nonvacuous limit-7 and limit-10 CPU/accelerator comparisons:

- CUDA: `^V2_Integration_CUDA_MoEClampedExpertArithmetic_Limit(7|10)$`
- ROCm: `^V2_Integration_ROCm_MoEClampedExpertArithmetic_Limit(7|10)Group[0-2]$`
  (run on both gfx906 and WMMA hardware with the production spill guard).

Spark `.79` rebuilt fix commit `e2cfb4558` and passed all nine selected
Integration/Unit CTest registrations without skips. They include the CUDA
limit-7, limit-10 and unclamped arithmetic sweeps and the DeepSeek CPU kernel,
compact-KV, CUDA wide-norm, arena-admission and UD weight-density checks.
The changed paired IMMA translation unit separately compiled under the
production spill-as-error flags for sm_80, sm_86, sm_89, sm_90 and sm_121.
The component sweep covers
resident static and published runtime prefill, small-row grouped verifier,
captured M=1 route/packet decode, and CPU packet execution. It is not a
separate all-format certification of every LLEP, shared/floating, or retained
fused topology. Host-only `g++-14 -fsyntax-only` with the ROCm 7.2 headers
passed for the ROCm bridge, three production call-site TUs and the two
cross-tier fixture TUs. This does not compile HIP device code or check the
linker, spills or native execution on gfx906/gfx1100. Focused receipts:
`.79:~/dsv4-validation/logs/clamp-e2cfb455/{source.txt,build.log,focused.xml,hip-host-syntax.log}`.

The exact old #71 (`5b3404439`) cap-192 control was rejected before
inference: 123,846,400,836 B demanded versus 115,389,833,216 B in the shared
pool. With a matched cap of 128, old #71 passed dry-run but failed in
`buildComputeGraph`: live CPU expert allocation 2,686,976 B exceeded its
remaining 1,376,256 B owner budget. New #71 at cap 128 returned the eight-token
probe, but old #71 never produced a comparable stream. The pre/post-
representation question therefore remains unmeasured. A separate smaller
Qwen3.6-35B-A3B UD-IQ3_S control on the source-pinned develop ARM64 image
`63b053401` could not compare tokens either: develop rejects GB10's
`GPU NUMA=-1` before execution, including in the GPU-only control.

A's 32K retirement repeat on .80 reproduced all IDs and exited zero via
HTTP shutdown. PerfStats shows two full-graph `main_decode` materializations
(2,270 native nodes each), one `single_async_native_while_launch` at draft
depth 0, and a single terminal response bridge for all 768 IDs (two
terminal D2H operations, one event wait, no stream synchronization).
The semantic GPU host-transfer validator found no intermediate D2H; there
were no segmented executions. The generic decode-replay matcher did not
recognize the native while launch as a context-matched decode replay.

C's 32K retirement repeat on .79 also exited zero and reproduced C's IDs.
Its PMA ready attestation proves no inflation on the CPU tier (the old 2.4x
ratio would have used roughly 57.4 GB for those same experts); summed CPU
and CUDA weight admission was 102,993,669,948 B, 99.994% of shard length.
PerfStats confirms the CPU expert service and captured heterogeneous parent
(766 `main_decode` replays), `maintenance_not_started=1`,
`static_no_movement_checks=1`, and `committed_expert_migrations=0`. The
terminal ledger is empty. The semantic transfer helper did not qualify C's
768 observed 52-byte scheduler tickets. Each retirement repeat still had
one new `NV_ERR_NO_MEMORY` kernel warning. These lifetimes are diagnostic
observations, not passing end-to-end gates.

### Dynamic live wire evidence

Release B's HTTP response retains **120 live moves in 12 waves**
(**1,030,225,920 B**). Normal retirement captures one additional wave:
**130 live moves in 13 waves**, 65 promotions and 65 demotions, **390
transfer pieces** and **1,116,078,080 B**. Each moved expert used exactly
**8,585,216 B**, the original GGUF size of gate and up at 2,686,976 B
each (IQ2_S, `4096 × 2048 / 256 × 82 B`) and down at 3,211,264 B
(IQ3_XXS, `2048 × 4096 / 256 × 98 B`). The shared validator joined HTTP and
retirement ledgers to completed physical transfers and owner publications.
Release C on the same binary and host completed all 768 IDs exactly like B
and recorded zero moves. B measured **22.27 prefill / 4.12 decode tok/s**
versus C's **31.13 / 4.24**. These single requests show no measured Release
payoff. B exited zero but had one new `NV_ERR_NO_MEMORY` driver warning;
C exited zero and its driver window was clean.

The separate Integration pair on `.79` also matched all IDs. Its B run
selected different experts: 112 moves of 8,585,216 B and 18 of 11,665,408 B
(**1,171,521,536 B** in 390 pieces), all exact matches to the GGUF sizes
for those layers. Both runs validate completed byte lengths, not contents,
planner estimates or aligned allocation sizes. `completed_decision_windows`
reported zero in both B HTTP summaries despite the typed movement proof;
that scalar does not prove window coverage. The Integration drivers each
reported one NVIDIA warning. Evidence: `.80:~/dsv4-validation/logs/pr71-2d333ba6-{B,C}-32768-retire`
and `.79:~/dsv4-validation/logs/pr71-2d333ba6-{B,C}-32768-integration-adoption`.
With the clamp correction, B on `.79` again retained 130 live moves in 13
waves. All 390 pieces matched their individual GGUF projection sizes:
122 experts at 8,585,216 B and eight at 11,665,408 B (two 3,604,480 B IQ3_S
projections and a 4,456,448 B MXFP4 down projection), totaling 1,140,719,616 B.

### Maximum context and vision

- A on .80 admitted the model maximum **1,048,576** context and generated
  768 tokens at 12.49 decode tok/s. Generic KV payload was zero. Packed
  compressor + indexer pools used 3,684,958,208 B within the 4,370,842,964 B
  CUDA activation arena; the workspace was 1,274,450,200 B. This admission
  does not test a 1M-token prompt. The original lifetime had 48 new NVIDIA
  driver findings (`NV_ERR_NO_MEMORY`) and no clean terminal PerfStats export.
- A-image on .80 also admitted 1,048,576 context, using `mmproj-BF16.gguf`
  and `docs/assets/llaminar-bot.png` (“Describe this image.”). It returned
  128 tokens from 208 prompt IDs, at 9.26 decode tok/s. Answer excerpt:
  “The image is a flat, vector-style illustration of a stylized animal head,
  resembling a fluffy creature like a llama, alpaca, or sheep. It is designed
  with a ‘cyborg’ or robotic theme, featuring a dark visor instead of normal
  eyes.” Its driver window had one new NVIDIA warning.
- Dynamic B originally rejected at `overlay-candidate.fixed-bom` on old and
  merged #71. The PMA builder correctly rejected a `Dedicated` quote for
  CUDA streams/events against the main graph's `RankHostPool` observation.
  The same omission exists in develop `63b053401`. `165569ef0` makes every
  auxiliary consumer reuse the sealed allocator observation (caps and full
  joint backing unchanged). `V2_Integration_MoEOverlayHostDemandAdmission`
  reproduces the original rejection model-free and passes after the fix.
  The port `9349a8210` on #73 passed all five focused Spark admission tests.
  The next startup blocker was the initial IQ3_XXS down projection's coded
  header (`allocation_has_mins=1`), which adoption compared against the
  legacy `has_mins=0` descriptor. #73 `7b9206f59` makes initial adoption and
  reusable slot construction derive the coded layout and phase from the
  same projection family, with no change to PMA checks. The new device-free
  `V2_Integration_MoEInitialGpuSlotAdoption` passed on `.79` alongside three
  admission/residency tests. It checks all 13 coded formats (including a
  nonzero phase), all per-block formats, and FP16/BF16/FP32 resident descriptors.
  Both fixes are in #71 (`2d333ba6c`). The post-fix 32K Integration run on
  `.79` reached `ServerReady` and returned all 768 requested IDs. It used the
  same request and GPU cap as C, with 64-row base/max maintenance windows
  and a 65,536-token payoff horizon. On a same-binary Integration comparison
  on `.79`, B and C matched all 67 prompt and 768 completion IDs. B measured
  28.39 prefill / 5.49 decode tok/s versus C's 26.75 / 4.25. Each server
  retired normally, but each driver window had one new NVIDIA warning.
  These single-request rates are diagnostic, not canonical benchmarks.
- C on .79 (1M) was killed by the host OOM killer while preparing the
  retained prefill family and had new NVIDIA page-table allocation warnings.
  It did not reach `ServerReady` at that context. Kernel log on .79:
  `NVRM: failed to allocate page table!` and the Linux OOM kill at 10:32:43
  local time. On .80, the A 1M driver findings are
  `Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from _memdescAllocInternal(pMemDesc) @ mem_desc.c:1359`;
  46 of 48 occurred at 10:31:23–25 during GPU graph setup, with the other
  two at 10:30:27 and 10:30:43 during weight setup/load. The same warning
  appeared singly in the A-image, A-32K and C-32K windows, as well as in
  the repaired B load (10:57:53) and the new C cap-128 load (11:00:48).
  The 1M failures and the recovered single warning at 32K are different
  observations; do not infer that they share a failing allocation.

### Single NVIDIA warning at 32K

On `.79`, the kernel journal and VRAM BOM place the single recovered
`NV_ERR_NO_MEMORY` during synchronous allocation of CUDA's persistent
weight region: **100,920,205,056 B** in A and **71,710,037,504 B** for the
routed weight region in B/C. For example, the uninstrumented A run logged
the kernel finding at 12:34:07.844 UTC; the successful weight allocation and
512 MiB staging receipt followed at 12:34:15.730 and 12:34:15.760, and
`ServerReady` at 12:34:46.515. The workspace/arena and model-owned KV backing
were already logged before the weight allocation. B/C had also allocated
their independent non-routed weight pool; the warning preceded the
routed-pool completion, not that earlier pool's staging. This rules out
later graph instantiate/upload and does not implicate a graph pool or
`cudaMallocAsync` in the startup warning.

The weight-pool owner makes one `cudaMalloc` through `CUDABackend::allocate`;
a CUDA failure would log an error and return failure, not retry. CUPTI
traces and a separate runtime API interposer observed the same A weight
request complete in one successful synchronous allocation, with graph
instantiation about 31 seconds later. Neither API trace nor the final
commit's kernel-stack-only observation reproduced this OOM. The evidence
supports a recovered driver-internal allocation during persistent-weight
materialization on the shared memory pool, not a failed-and-retried
application allocation. It does not establish a page-table failure or say
which internal descriptor allocation failed. No allocator code or driver
observer was changed. Evidence: `.79:~/dsv4-validation/logs/`,
`pr71-699a60b0-A-32768-integration-{final,alloc-cache,alloc-preload}` and
`clamp-e2cfb455/{kernel-journal.jsonl,kernel-stack.txt}`.

### Reproduction and scope

The Spark Integration build ran `ctest -R
'DeepSeek|NativeQuantisedFileDensity|CPUCodedCompactUnits|ExpertTierWeightStream'
--output-on-failure`; the original merge passed 19 of 20, no skips,
including all DeepSeek and density correctness checks. The remaining
`V2_Perf_CUDA_ExpertTierWeightStreaming` failure reproduced on exact #73
`26789300a`: the fixture supplied legacy per-block metadata for coded
formats. Fixture-only fix `85103a6ec` prepares from the original tensor and
checks all coded GPU metadata planes and the CPU wire before timing. The
registered CUDA gate passed on its exact rebased head. After merge
`496c9b2c3`, the Spark focused suite including the original pattern, the
UMA host-demand regression, and the projection/capacity tests passed
23/23 without skips. An additional unregistered rectangle diagnostic
validated all 88 byte-check rows, but 75 missed the existing economy floors
on GB10; those floors were unchanged.

Use the GB10 `mxfp4-validation:gb10` image, `/src` mount for oneDNN, and
NEON/CUDA Release build. The exact Docker commands, image request bytes,
`/stats`, logs, driver intervals, raw responses and available PerfStats are
retained under `~/dsv4-validation/logs/pr71-99319c08-<cell>-<context>[-retire]/`
on the Spark that ran each cell. The initial harness sent a POST without a
`Content-Length` on shutdown; subsequent `-retire` runs send an explicit
empty body for normal retirement. The runtime command (one `placement`
variant per fresh lifetime):

```bash
model=/models/UD-IQ3_XXS/DeepSeek-V4-Flash-Vision-Exp-UD-IQ3_XXS-00001-of-00004.gguf
context=32768  # 1048576 for the maximum-context trials
placement=(--device cuda:0)  # A; add --mmproj /models/mmproj-BF16.gguf for A-image
# B and C instead:
# placement=(--expert-tier 'accelerator=cuda:0;priority=0;max-experts-per-layer=192'
#            --expert-tier 'capacity=cpu:0;priority=10')
# B: placement+=(--moe-residency-maintenance dynamic --moe-residency-maintenance-window 64
#                --moe-residency-maintenance-max-window 64 --moe-migration-payoff-horizon-tokens 65536)
# C: placement+=(--moe-residency-maintenance off)
/build/release-pr71/llaminar2 serve -m "$model" "${placement[@]}" \
    -c "$context" --no-prefix-cache --host 127.0.0.1 --port 18571
curl --fail-with-body -H 'Content-Type: application/json' --data-binary @request.json \
    http://127.0.0.1:18571/v1/chat/completions
```

`request.json` contains `stream:false`, `temperature:0`, `seed:42`,
`enable_thinking:false`, `max_tokens:768`, `return_token_ids:true`,
`return_runtime_summary:true`, and one user message:

> Write a numbered field guide with 100 distinct, two-sentence entries about
> common natural phenomena. Start with why the sky is blue, why clouds look
> white, and how a rainbow forms. For each entry, explain the physical cause in
> plain English. Start immediately at entry 1; do not add a preamble.

These are focused diagnostics, not a frozen-history panel or a Release
certificate. A/C exact output equality failed; B never published a stream
or moved weights. The native driver findings remain red.

*Superseded:* the previous paragraph describes the state before the clamp
correction and the two startup fixes. After them, A, B and C returned
identical IDs and B moved weights (see
[Greedy, 32,768-token context](#greedy-32768-token-context-before-the-clamp-correction-80)
and the current status). The single recovered driver finding remains an
observation.
