# DeepSeek-V4 prefill: durable arithmetic identities versus actual selection

Source audit of the prefix-cache arithmetic identity (milestones A3, M14, M15), moved unchanged out of
[`DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md`](DEEPSEEK_V4_PREFILL_ISSUES_AND_POLICIES.md), where it was
section 7. Section numbers are kept so earlier references to 7.1–7.9 still resolve. The repair itself is
commit `4c17c3c51`; section 7.9 describes it.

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
(no purge) until eviction. At v2, unanimous-sm90 dense TP and single resident
sm90 had equal arithmetic values (separated by topology fields). The
predicate can throw from the fingerprint path before a forward exists. The
hook is called only from the generic prefix-key path
(PrefixCache.cpp:4673, guarded by `graph_builder_`), via
PrefixRestore.cpp:318/:419/:634; a verifier-config graph
(makeCUDAExactVerifier, Graph.cpp:355-366) therefore computes the verifier
contract through that path. Admitted-with-prefix-caching: NOT DETERMINED.

#### Counted dense TP Hopper arithmetic (D18)

The counted BF16 Wo pair before the local TP sum selects
`counted-hopper-output-bf16-rn-whole-k-fp32-v4`. The existing query field
names the whole TP ingress program:
`counted-hopper-ingress-bf16-rn-hc-bf16-rn-whole-k-fp32-v4`.
Both replace the v3 three-term member; prefix pages cannot alias either
prior v3 field. FP32 activation operands round once to BF16 (nearest,
ties to even), including Wo_B's input after Wo_A publishes FP32. HC's
original FP32 mix weights also round once; already-BF16 weights are read
unchanged. Each tile maintains one FP32 accumulator across ascending K64
stages, with no intermediate flush. The original FP32 publications, TP
sum and HC write order are unchanged.

The build, local TP sum and SM facts govern admission, ownership and
prefix identity. Counted standalone Wo with no TP sum uses the existing
fixed-K member (v2 key and no split bank); it no longer selects v3. Non-BF16
weight readers, embedded Wo, non-Hopper arithmetic, verifier, draft, and
decode do not select the new member. Without the `sm_90a` objects (CUDA 13
and CUTLASS), Hopper TP retains the existing fixed-K v2 members and reserves
no split banks. An invalid binding fails admission, not a runtime switch.

Wo retains the 64×256×64 tile. Both nodes use 80 KiB of dynamic shared
memory for their peak two-slot A/B ring and retain the one-CTA-per-available-SM
work ceiling. Smaller phases overlay that ring. Both Wo roles reuse a single
BF16 activation plane in the participant workspace; ingress
overlays one activation plane across its waves and owns a separate rounded HC
weight plane. At TP2/B4096 the typed ingress/Wo banks are 135,266,304 and
134,217,728 B/card, respectively, saving 538,968,064 B/card versus v3.

#### Counted local TP Hopper post tiles

The counted, device-only local-intermediate-shard program after the explicit
FP32 TP attention sum uses one rounded BF16 router and keeps the original
shared-expert arithmetic. Cold admission and pre-lookup identity share the
SM 9.0, row-authority and ownership rule; requests cannot switch arithmetic.
Standalone, reduced complete replicas, hosted, base-FFN, tape, verifier,
non-Hopper and no-CUTLASS families retain their existing members.

Only rosters selecting the rounded router emit `deepseek4_prefill_router_arithmetic`;
its member value is `counted-hopper-tp-mma-router-bf16-rn-whole-k-fp32-v1`.
Mixed CUDA rosters preserve participant order; the shared-expert field is
unchanged. Router top-six IDs may change even though the score transform,
bias/hash, tie break, normalization and scaled publication are unchanged.

The router converts each live normalized FP32 activation word once to BF16
(ties to even) in a named prefill-only PMA bank (33,554,432 bytes per card at
4096 rows by 4096 hidden). Its original BF16 weights feed ascending K16 steps
with FP32 accumulation. CTA staging overlays the routed bank for packed work
and the phase union for floating work. Shared and routed experts never borrow
the rounded input plane.
