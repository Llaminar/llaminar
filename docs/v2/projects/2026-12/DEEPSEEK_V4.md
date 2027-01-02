# DeepSeek-V4-Flash and Flash-Vision-Exp support

Current state of the `deepseek4` GGUF architecture (DeepSeek-V4-Flash-Vision-Exp,
Hugging Face revision `6821d6ad3681a4b137b066b76094fa82ebd0a380`) on branch
`feat/deepseek-v4-flash-vision`. Companion documents:

- [`DEEPSEEK_V4_PREFILL.md`](DEEPSEEK_V4_PREFILL.md): CUDA prefill arithmetic, measurements and open work.
- [`DEEPSEEK_V4_DECODE.md`](DEEPSEEK_V4_DECODE.md): fixed-row CUDA programs, replay coverage and timing.
- [`DEEPSEEK_V4_ACCURACY.md`](DEEPSEEK_V4_ACCURACY.md): frozen-history panel, reference provenance and results.
- [`DEEPSEEK_V4_CPU.md`](DEEPSEEK_V4_CPU.md): CPU path findings on the six-layer test model.
- [`DEEPSEEK_V4_SPECULATIVE.md`](DEEPSEEK_V4_SPECULATIVE.md): speculative decoding with DSpark and learned NextN;
  [tests and measurements](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md).

Statements about admission and behaviour describe the source at this branch's tip. Measurements name the
commit or date they were taken on; "last checked" marks findings that were not re-verified since.

## Model

43 main layers, hidden size 4096, 64 query heads of 512 (MQA: one 512-wide latent with K == V), RoPE on the
last 64 dimensions, query LoRA rank 1024, grouped low-rank output projection (8 groups × 1024), sliding
window 128. Per-layer compression ratios `[0, 0, (4, 128) × 20, 4]`: two window-only layers, 21 ratio-4 (CSA)
layers with the lightning indexer (64 heads × 128, top-512) and 20 ratio-128 (HCA) layers that attend all
eligible compressed entries. Attention sinks. Four-way hyper-connections with 20 Sinkhorn iterations.
256 routed experts, top-6, `sqrt(softplus)` scores, selection bias, route scale 1.5, token-id hash routing on
the first three layers, one ungated shared expert, SwiGLU clamped at 10. YaRN (factor 16, original 64K) on
compressed layers only. Vision: a 32-layer ViT (width 1024, 2D RoPE) plus a 3×3 unfold aligner; image spans
attend bidirectionally and route with `exp_probs_b_vl`.

Mathematical oracle: `python/reference/deepseek4.py` (full-recompute FP32 with the official QAT rounding on
by default; `qat=False` gives the pre-QAT formulation). During bring-up it was validated against llama.cpp
b12079: without QAT, prefill stage cosine ≥ 0.9999 on non-indexer stages, with indexer top-k differences only
at near-ties caused by llama.cpp's Q8 activation quantization. llama.cpp skips the QAT rounding, so it is not
the token oracle. The vision reference `python/reference/deepseek4_vision.py`
matches the official `vision.py` to 1e-6.

The release model (≥ 81 GiB) does not fit development hosts; `scripts/deepseek4/make_tiny_checkpoint.py`
builds tiny random checkpoints that carry every structural feature, and
`scripts/deepseek4/slice_gguf_layers.py` cuts a layer prefix from the released file (see the CPU note).

## Supported execution

| Placement | Status |
|---|---|
| One CPU participant (`--device cpu:0`) | Supported. |
| One CUDA participant (`--device cuda:N`) | Supported. On H100 (capability 9.0) the binary must contain the sm_90a members (sm_90 target, CUDA >= 13, CUTLASS >= 3.6); otherwise admission rejects the device: `DeepSeek V4: compute capability 9.0 needs the sm_90a Hopper prefill members, which this binary lacks; …`. Configure fails for an sm_90 target without CUDA >= 13 and CUTLASS >= 3.6, so every sm_90 build, including the official Docker image (CUTLASS 4.2.1 via `scripts/docker/install-cutlass.sh`), contains them. |
| ExpertOverlay: one dense continuation (CPU or CUDA) plus routed-expert tiers on GPUs and/or CPU, static or dynamic residency | Supported. Expert-only tiers may span any number of participants, for example two NUMA endpoints. |
| Dense tensor parallelism | Rank-local NCCL TP over the complete original CUDA continuation only. Requires one request, FP32 collectives (declared by the model and set automatically; any other explicit `--tp-allreduce-precision` is rejected), no predictor, captured decode graphs and device-counted prefill buckets. Routed experts can be tensor-sharded on these GPUs alone or distributed between this cohort and an aligned, same-host CPU expert tier (below). `--mmproj` is admitted; the tower is owned by the first member and image rows are broadcast from it. CPU dense TP is not implemented. |
| Pipeline parallelism (authored, local or cross-rank) | Rejected: `DeepSeek V4: pipeline parallelism unimplemented; …`. |
| One ROCm participant (`--device rocm:N`) | Experimental. Text on one GPU that holds the whole model, `UD-Q8_K_XL` only: the resident programs need floating-point dense weights and one quantised codebook per layer. Every other published quant has quantised dense weights and is rejected while the graph is built. Each layer records three resident programs (before attention, attention, after attention) plus the shortlist: 158 prefill nodes per bucket for 43 layers. An executable forward without its row owner is an error; there is no unfused path. Any split with another device, a ROCm expert tier or hosted experts is rejected at plan admission: `DeepSeek V4: ROCm runs the whole model on one GPU; …`. `--mmproj` and drafters are rejected or unavailable on ROCm. |
| Speculative decoding | One CPU participant, with either drafter: DSpark (Vision-Exp) or learned NextN (V4-Flash). An embedded drafter is used automatically; on every other placement the target runs without it and a warning says why, and an explicit `--mtp` or `--mtp-model` is a startup error. Methods, export and evidence: [speculative decoding](DEEPSEEK_V4_SPECULATIVE.md). |
| More than one request per graph | CPU server: any `--parallel`, also with image prompts. Compressed rows and index keys live in the pages of the shared pool, the raw window and the compressor carry in the seat of each request. With several requests a drafter is not used. CUDA server whose one or several cards hold every expert: seats of a paged session. Two CUDA cards that share the experts with CPU shards on the same host: the same session, for `--parallel` 1 to 8, text only and without a drafter. With any other expert placement `serve` is refused before loading. Elsewhere rejected (`exactly one request per graph`). |
| Image rows on multi-rank placements | Rejected (`Multimodal prompt rows are not implemented for multi-rank placements`). |

Generic code reads these rules from one typed record, `src/v2/models/ModelCapabilities.h`
(`modelCapabilitiesOf()`), never from the architecture name: attention-state owner, chat-template source,
planning geometry, compute backends (the ROCm flag), pipeline support, the dense TP contract with FP32
collectives, drafter pairing and the backends each drafter method is admitted on, and the continuation backends with
image prompts. The dense TP contract is backend-neutral: its FP32
sums run on the participants' own collective (NCCL on CUDA, RCCL on ROCm). Enabling a backend for
DeepSeek-V4 is a one-line flag change there once that backend is qualified (`rocm_whole_model_only` for ROCm
splits, `prompt_images.rocm` for a ROCm vision tower, `dspark.*` or `nextn.*` for a drafter method). Automatic
planning never substitutes another backend for an unimplemented one: naming it in `--only-backends`,
`--prefer-backend` or `--auto-device-counts` fails with the model's message, excluded endpoints are logged, and
planning fails when nothing else remains.

Two-GPU dense TP on one rank (both GPUs on the rank's NUMA node):

```bash
llaminar2 serve -m DeepSeek-V4-Flash-Vision-Exp-UD-Q8_K_XL-00001-of-00005.gguf --no-mtp \
  --expert-tier "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded" \
  --moe-continuation-dense-policy tensor-parallel --moe-residency-maintenance off
```

Two CUDA participants with two CPU expert shards (tested text configuration). `benchmark` and `serve` run
on this placement; `oneshot` and a drafter are refused. `serve` takes the same options plus `--parallel N`, at most 8, and no
`--mmproj` ([#172](https://github.com/Llaminar/llaminar/issues/172)). With CPU experts the GPUs plan, sample and commit each step,
and the host launches it. On the first six layers the greedy tokens of 1 to 8 requests equal those of the one-request path, with
movement off and dynamic. The complete model starts with `--parallel 8 -c 16384`, and eight requests together get the answers
that each gets alone (movement off). Its speed is not measured. If a card or a rank fails, the server process ends within about
two seconds, and its clients lose their connection.

```bash
llaminar2 benchmark -m DeepSeek-V4-Flash-Vision-Exp-UD-Q8_K_XL-00001-of-00005.gguf \
  -c 33024 --threads 32 --no-mtp --no-prefix-cache --tp-allreduce-precision fp32 \
  --prefill-max-bucket-size 4096 --moe-overlay-prefill-segment-rows 4096 \
  --expert-tier 'main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded;max-experts-per-layer=192' \
  --expert-tier 'capacity=cpu:0,cpu:1;priority=10;scope=node_local;expert_compute=tensor-sharded' \
  --moe-continuation-dense-policy tensor-parallel --moe-routed-expert-residency rebalanced \
  --moe-residency-maintenance dynamic --moe-residency-maintenance-window 64 \
  --moe-residency-maintenance-max-window 64
```

Use `--moe-residency-maintenance off` for the static control. The CUDA group retains all dense layers,
attention and the shared expert. Each CPU shard needs a distinct observed NUMA endpoint on the same host.
Cohorts must have equal width and identical source-aligned Down cuts. Only whole routed experts move.
The return collective authenticates CPU tickets and sums raw CUDA fragments in participant order into
the original FP32 slots. CPU returns already include their weight. The next pre-attention grid (or the
terminal head grid) applies the GPU weights once, folds in slot order and broadcasts the routed FP32
columns inside the grid. Each participant adds its shared-expert sum before writing the HC trunk.
The broadcast uses the admitted TP peer-push endpoints or the mapped bank when peer push is disabled.
Counted prefill retains its own row authority even for a one-row tail. Empty chunks still acknowledge
the sparse return epoch, without publishing any dense rows. The 1,024-node ceiling is unchanged;
the [mixed execution audit](#evidence234-mixed-execution-audit-dec-21) covers this placement.

Automatic planning considers full-depth, rank-local CUDA dense TP alongside single-device
continuations and their expert overlays. Each TP candidate uses one `main` NCCL tier with
tensor-sharded routed and shared experts. Whole output groups are balanced, not necessarily
equal: 8 groups on 3 GPUs split 3/3/2. The original source cuts must also fit. PMA checks
capacity before the request cost model ranks candidates; TP is not preferred unconditionally.
The two-tier mapped CUDA/CPU dense example above still requires authored placement.

For #100, device-free selection with the original 43-layer GGUF directory and synthetic
SM90 services matched authored TP2 documents and required memory at 33,024 and 1,048,576
positions, maintenance off and dynamic. The **two-H100 Peer236 run** used
33,024 context, a 4,096 bucket and segment, no MTP or prefix restore, maintenance off,
FP32 sums, one local MPI process and no backend, device-count or strategy filter.
`plan` and direct automatic startup both chose TP: three of six proposals fit. The
ranking horizon was 4,096 prefill + 1,024 generated tokens, not a timing trial.

- **Admission:** Stripe227 priced only the 4-byte NCCL control. Peer236 samples the CUDA
  program's resident block limit on each original calibration worker before retirement.
  The selected subgroup's directed clique, minimum residency and owner policy now feed
  the same quote as live NCCL. Each GPU adds 4,194,304 B of inboxes, 32,768 B of flags
  and 32 B of endpoints: **4,227,108 B** including control. CPU `local_collective` rose by
  two 65,536 B metadata bounds to 16,916,480 B. Those bounds are commitments, not measured
  live usage. All plan owners agreed with the 108 initialized owner attestations in each
  of three independent runs: authored, direct auto and `--config` replay. Admission was
  86,981,611,216 B per GPU and 755,121,664 B host.
- **Placement:** All three matched on actual and prepared rank plans, loaded tiers and every
  FP32 logit and reset. Direct auto records `[0]` instead of implicit all ranks; replay also
  records the config path. The saved request is not a verbatim post-load dump. Startup
  resolves the continuation name, 43 live counts and every layer's 256 tier assignments.
  The observer accepts explicit `[0]` only for a one-process discovery world.
- **Direct comparison to #84:** The prepared rank plan, actual rank plan and loaded expert
  tiers in all three runs match the archived authored run exactly. Configuration differences
  are the path to the same five GGUF files, explicit one-process launch instead of discovery,
  `Apply` instead of inferred placement, and the membership and file provenance above.
  The archived TC2 and Peer236 observers also parsed the saved plan identically. That last
  check tests parsing, not execution on TC2. Comparison `257f473bccf9c02d`.
- **The #84 byte gate failed.** All three reproduced Stripe227 but changed all 1,292,800
  FP32 words against #84 across the ten rows, maximum absolute difference 5.18443. All
  winners agreed. Switching planners cannot explain this. SHA-256 prefixes: Release core
  `80f0f899b3f2c5b1`, plan `0a41ee9951a9d42b`, authored `caabd9b73cef1746`, direct auto
  `feb57471fc0c5b7e`, saved `51dd0585be7c1f87`, comparison `68be2012e6e71081`.

**Execution control for #100.** Rebuilt the #84 revision named in #100 (`2bc28054f`)
with only the observer's single-process membership check above. The compute sources were unchanged. On the
same two H100s, both authored TP2 and the **unaltered Peer236 plan file** reproduced
all 1,292,800 historical FP32 words and their resets. Both matched Peer236's actual
and prepared rank plans and loaded tiers. The corresponding Peer236 runs still differ
from #84 in every word. This rules out plan serialization and placement as the cause
without identifying a single arithmetic change. It does not qualify Peer236 against
#84 or demonstrate automatic discovery on #84. SHA-256 prefixes: rebuilt core
`ba20a7758c120307`, plan file `50ab6fc948fd41ab`, authored and applied comparisons
`feb39f3cfaf3b9fe` and `70de1728066418d8`.

**Historical arithmetic check, not current-build qualification.** Re-read the three short
[panel](DEEPSEEK_V4_ACCURACY.md) banks and resets at 4,096 rows (descriptor SHA-256 prefix
`2371b998749c3506`). TC1 and TC2 defaults reproduced #84 exactly. On the same TC2 Release
core (`030e3d5efeb9`), the historical combination of FP8 indexing, FP8 shared expert,
grouped BF16 routing and compensated HC changed 1,292,798 of 1,292,800 FP32 words across
all ten rows. All winners still matched. TC3, TC4 and TC5 defaults reproduced those changed
banks. The rank plans and configurations matched after resolving the two paths to the same
five GGUF files. This comparison removes bucket size as an explanation for that difference;
it does not isolate a single arithmetic operation. `a160cec45` changed the admitted Hopper
TP arithmetic before #100. None of these archived runs tested automatic TP selection.

The topology contract is `src/v2/models/deepseek4/DeepSeekV4TopologySupport.h`,
`DeepSeekV4DenseCUDADomain.h` and `DeepSeekV4MappedShardDomain.h`; `TPPPValidator` applies it to the canonical ExpertOverlay membership (a MoE
request is canonicalized into a single-domain overlay before TP/PP validation, which retires the scalar TP
selectors), and automatic planning never proposes a rejected placement. Expert-only tiers are exempt from
the dense head-divisibility rule. Activations are FP32, as for every model.

Every multi-device form must name the topology explicitly; there is no silent replication of attention.

## Attention state

Attention state is owned by the model, not by the generic KV cache.
`GraphConfig::attention_state_owner = ModelBanks` (`models/AttentionStateOwner.h`) makes
`DeviceGraphOrchestrator` build a zero-payload hybrid cache: every layer is a `model_state` layer with no
attention slab, and the planner classifies them as `LayerStateKind::ModelOwned` (0 KV bytes). The cache still
owns the sequence frontier; on GPU the terminal layer's `AdvanceSequenceFrontier` stage publishes the
forward's live rows once, using the same row extent as every bank kernel, so padded or zero-live chunks
cannot advance it. CPU positions remain orchestrator-owned.

Official QAT (`inference/kernel.py`, `scale_fmt=ue8m0`) is implemented once for CPU and CUDA in
`kernels/deepseek4/DeepSeekV4KVFormat.h`:

- Window KV and main compressor output: nope channels pass through FP8 E4M3 in blocks of 64 with scale
  `2^ceil(log2(max(amax, 1e-4) · fl(1/448)))`; the RoPE channels are BF16.
- Original indexer compressor output and queries (after RoPE): Hadamard (Sylvester order, scaled by d^-0.5),
  then FP4 E2M1 in blocks of 32 with scale `2^ceil(log2(max(amax, 6·2^-126) · fl(1/6)))`.
  The [grouped Hopper TP family](DEEPSEEK_V4_PREFILL.md#cohort-admission) instead rounds Hadamard
  queries and keys to BF16 before computing the E4M3 scale above over all 128 channels. Both prefill
  and decode consume the same keys. Decode applies the query and key scales after four K32 MMA issues.
- Rounding is round-to-nearest-even; the scale formulas match `fast_round_scale`.

`HeadNormRope` applies the QAT as a post-operation, so `K_PROJ` holds exactly the stored window values.

Persistent banks are arena roots of packed records, laid out `[layer][sequence][rows][record]`:

| Bank | Record | Rows per sequence | Size (release geometry) |
|---|---|---|---|
| Raw window ring | 584 B `fp8_ds_mla` (448 E4M3 + 64 BF16 + 7 UE8M0 + pad) | window (128) | 3.2 MB fixed |
| Main compressed pool (CSA/HCA) | 584 B | ctx/4, ctx/128 | 21 × 146 + 20 × 4.56 B per token |
| Indexer pool (CSA) | 68 B MXFP4 (64 B nibbles + 4 E8M0) or 132 B Hopper (128 E4M3 + FP32 scale) | ctx/4 | 21 × 17 or 21 × 33 B per token |
| Compressor KV/score state | FP32, as official | 2 × ratio | 22 MB fixed |
| Indexer score scratch | FP32 | min(rows, 64 MiB / (4 · ctx/4)) | ≤ 64 MiB |

Context-proportional state is about 3,514 B/token with MXFP4 keys or 3,850 B/token with E4M3 keys.
With 1,048,576 positions, E4M3 adds 336 MiB per participant before prefix and workspace accounting.

Each chunk reads its own window keys and compressor projections from scratch; earlier positions come from the
ring and state, which are overwritten only after their readers. Blocks that straddle chunks are therefore
exact for any chunking. The banks are zeroed and published once at setup. In the original indexer, per-32-block FP4
dot products are exact in FP32 and heads accumulate with FMA in a fixed order, so CPU and CUDA scores are
bit-identical; the CUDA QAT, Hadamard, record and score arithmetic uses explicit non-FTZ `.rn` operations
(the TU builds with `--use_fast_math --ftz=true`), so subnormal results such as FP4 0.5 at the E8M0 floor
match the CPU. E4M3 indexer scoring, norm, RoPE and softmax are outside this byte contract. GPU indexer scoring runs
in passes bounded by `kDeepSeekV4IndexerScoreBudgetBytes` (64 MiB) with an exact top-k (score descending,
block id ascending). Decode rows use a split sparse-attention kernel (head groups × 4 key chunks plus a
combine; only chunk 0 seeds the sink).

Admission charges every bank once: the GPU arena is priced from the same schema resolution the orchestrator
registers and cross-checked fatally against `deepSeekV4ArenaExtensionBytes`. Caches without attention layers
reserve no K/V conversion scratch.

Under dense TP the banks, indexer and compressor are replicated on every participant (every head reads the
one shared latent; a head-sharded indexer would change the fixed FMA order and could flip near-tie
selections). Only `DSV4_Q`, `DSV4_ATTN` and `DSV4_OA` are sized to the participant
(`deepSeekV4ParticipantArenaExtensionBytes`).

## Dense tensor-parallel partition

`DeepSeekV4TensorParallelGeometry` gives each participant a contiguous run of complete output groups
(wo_a reads 8 consecutive heads per group): N = 2 → 32/32 heads, N = 3 → 24/24/16, N = 4 → 16 each, up to
N = 8. Beyond the group count a participant would own part of a group; `partition()` rejects it.

| Original `blk.<layer>.` operand | TP form | Original-axis start; extent |
|---|---|---|
| `attn_q_b.weight` | column-parallel | `head_start*512`; `head_count*512` |
| `attn_sinks.weight` | per-head FP32 vector | `head_start`; `head_count` |
| `attn_output_a.weight` (grouped) | output rows by group | `group_start*1024`; `group_count*1024` |
| `attn_output_b.weight` | K-parallel, then one TP sum | `group_start*1024`; `group_count*1024` |
| `attn_q_a`, `attn_kv`, norms, compressors, indexer operands, HC mixers | replicated | full |

`WeightManager` and `WeightShardGeometryResolver` resolve the same original native weight window; preparing
a K shard never dequantizes or rounds an original block boundary. The `wo_b` TP sum carries one hidden-width
partial per live row per participant. TP output is not byte-identical to single-device output; TP replays
of one topology are deterministic. The arithmetic selected on Hopper TP is described in the prefill note.

For **counted CUDA TP prefill**, each layer requires a single cooperative pre-sum through Wo
and a cooperative post grid after the sum. The two mutable kernel handles share one selector.
The embedded CSA scorer has no independent handle. With embedding and final publication, 43 layers
therefore require 88 mutable handles, or 131 with one mapped slot transfer per layer. These counts
price DeepSeek-specific work definitions, not the total graph or measured kernel visits.
See [the prefill reader layouts](DEEPSEEK_V4_PREFILL.md#kernel-architecture-and-limits).
The TP output owner lends its Wo operands and raw-ring publication to the pre-sum. It has no
independent work handle. `V2_Integration_CUDA_DeepSeekV4ScratchCaptureIdentityReplay` checks
that relocating its split bank changes capture identity and retirement invalidates the cut.
The private Wo-A BF16 stripe still writes the original `DSV4_ATTN` scratch. Contraction
removes its external read, not the arena preparation or event publication. Removing the
write left the first 16K bucket without storage on both H100s; the isolated projection
fixture already had storage. `DeepSeekV4PrefillImages.ColdFusedWoRetainsSparseWrite`
checks the contracted frontier without a prebound output.

For a diagnostic run only, enable `LLAMINAR_GPU_GRAPH_KERNEL_INVENTORY=1` and export both
PerfStats domains. `gpu_graph_inventory` describes definitions: `prefill:<bucket>/…` after
native work-handle validation, every registered conditional branch and one copy of each loop
body. The device timeline keys definitions by `prefill_bucket/seq:<rows>/batch:<batch>/epoch:<placement>/full/…`.
A retained sparse parent has a separate `/retained_parent` inventory; never add its source
fragments to that total. Untaken branches and disabled nodes are not executions.

The shared graph cache is not proof of segmentation. Check `prefill_device_timeline_graph`,
`prefill_retained_sparse_parent_graph` or `prefill_heterogeneous_segmented_graph` against the
sealed policy, successful submissions and `prefill_graph_phase` sequence. A
`prefill_graph_materialized_without_launch` record is setup only.

`gpu_graph_execution` reports actual visits from block zero of the ordinary dense TP grids,
including mapped CUDA participants. Each phase has an ordered cursor in the participant's
existing generation controller. These model-specific words are disjoint from the QSA and
learner state and never used by a lookup model at the same time. A non-cooperative grid,
unexpected layer or region, inconsistent row count, incomplete sweep or overflow fails
terminal validation. Decode sweeps must match published ordinary state commits. The
terminal copy has unchanged size; the benchmark discards warmup visits but keeps definitions.
`DeepSeekV4GridVisitReplay` and `DeepSeekV4TerminalGridObservation` check this protocol on the
host. To prove two grids per layer, reconcile uncached rows, nonempty chunks and commits on
**each** device, and account for every other kernel in the inventory. The cursor alone cannot
exclude uninstrumented launches. See the [audit procedure](../../../../.agents/cuda-tuning/references/native-graph-events.md#compiler-resources-without-attachment).

For ordinary **fixed-row CUDA TP decode**, graph construction chooses one cooperative program up to
that sum. `decodeAttentionLayout` rejects incomplete group or score banks before choosing either
the Hopper BF16 specialization or the general program. Both own the prior FFN residual, HC, original
projections, compact state, shortlist, sparse attention, raw-ring retirement and both Wo projections.
The communication edge still consumes an FP32 partial, and the post grid starts after the sum.
A failed binding never selects another kernel. This is a source contract, not a measured launch count.

The general program keeps the original floating and K32 schedules. Its grid is bounded by the largest
compulsory projection wave and loaded cooperative capacity after auxiliary reservations. The position
controls work *within* the grid: no mutable sparse node or selector is required. The split attention
bank remains separate from the sparse output and low-rank stripe; Wo-B can reuse the ingress pack
planes only after the last reader. Counted chunks, even at capacity one, do not use this fixed-row rule.

## Weights

- Official routed experts are FP4 E2M1 with E8M0/32 scales, bit-identical to GGUF MXFP4.
  `TensorType::MXFP4` (codebook 25) keeps IQ4_NL's nibble order and payload with a 16-entry E2M1 lookup;
  exponents without an exact FP16 scale are rejected at preparation. CPU (AVX2/AVX-512), CUDA (GEMV, dense
  prefill, grouped MoE prefill/decode, expert-tier movement) and embeddings support it.
- Weights load at GGUF file density (PR #73), including CPU expert tiers: GPU MXFP4 is 17 B per 32 values
  (16 code bytes plus an E8M0 scale plane); CPU coded units and GPU superblock metadata keep the source code
  and scale bits.
- `unsloth/DeepSeek-V4-Flash-Vision-Exp-GGUF` `UD-Q8_K_XL` (MXFP4 experts, BF16 elsewhere) reproduces every
  sampled official tensor exactly. ggml-org `MXFP4` stores the FP8 projections, embedding and head as Q8_0
  (relative L2 about 5e-3). Evidence: `scripts/deepseek4/verify_gguf_exactness.py --json`, one row of each of
  twelve tensors per file, recorded in [`dsv4-gguf-exactness-ud-q8kxl.json`](dsv4-gguf-exactness-ud-q8kxl.json)
  (`UD-Q8_K_XL@87ce1581`, 12/12 bit-identical) and
  [`dsv4-gguf-exactness-ggml-mxfp4.json`](dsv4-gguf-exactness-ggml-mxfp4.json) (`MXFP4@45ddc483`). This is
  sampled evidence, not exhaustive checkpoint equality.
- On SM90 with BF16 dense weights, CUDA keeps FP8 planes of the shared experts and of the attention
  projections (q_a, q_b, kv, Wo-A, Wo-B, indexer q_b): E4M3 codes with one power of two per 128 × 128 block,
  packed from the BF16 tensors at load. Packing is lossless or the load fails
  (`SharedFP8WeightEncoding::packLosslessly`), so a plane never changes a product. Prefill already used the
  shared-expert and q_b planes; decode reads all projection planes since Dec 23
  ([measurements](DEEPSEEK_V4_DECODE.md#decode-dataflows-with-exact-fp8-projections-dec-23)). The four
  decode-only planes cost 1.71 GB per card and about 10 s of load time. A BF16 file whose projections are not
  exactly FP8 is therefore refused on SM90. No such file is known: the official checkpoint holds these
  matrices in FP8.
- The SwiGLU clamp applies on every expert format and activation owner, chosen by the model's typed
  activation policy, never by codebook: the gate is clipped from above and the up operand symmetrically,
  before SwiGLU and before any Q8 quantization. Routed (`swiglu_clamp_exp`) and shared
  (`swiglu_clamp_shexp`) limits are independent. The fused ROCm native HC/FFN suffix and the ROCm mapped
  follower do not implement the clamp and refuse a positive limit at preparation.

## Vision and chat

Authorities: official `inference/{image_processor,vision,model}.py`; the production vLLM prompt layout
(in-vocab sentinels `129257 + type`, a `3 - start % 4` IMAGE_PAD prefix); weights from the llama.cpp
`deepseek4v` mmproj (`--mmproj`, e.g. unsloth `mmproj-BF16.gguf`).

- Host preprocessing (`multimodal/ImageIO`, `DeepSeekV4ImagePreprocess`): Pillow-exact PNG decode, resize and
  pad, BF16 patches, blocks and expansion. JPEG decodes with stb and may differ from libjpeg-turbo by a few
  code values.
- Vision tower: on the CUDA continuation device for CUDA placements (BF16 weights, tensor-core GEMMs, output
  written into the participant's image bank during request admission; one maximum-resolution image at a
  time); CPU continuations keep a host FP32 tower. The GPU tower never falls back to the host tower.
- Requests: OpenAI `image_url` parts with `data:` URLs in user messages, and `--image <file>` (repeatable) in
  single-shot chat. Remote URLs, images outside user messages, more than 8 images, undecodable data and
  forged sentinel text are HTTP 400; a server without `--mmproj` answers 400 instead of dropping images.
- Prompt rows are an immutable `PromptEmbeddingRows` attached to exactly one `prefill()` at position 0.
  `PromptEmbeddingStaging` owns the per-participant image map and clears it to the last published extent.
- Graph: `ImageMerge` overwrites sentinel rows before hyper-connection expansion; sparse attention widens the
  window of span rows to the whole span in both directions; the router uses `s + exp_probs_b_vl` on image
  rows on every layer, hash layers included.
- Prefill chunking never splits an image span; a span longer than the largest admitted bucket fails planning
  (a block is at most 381 rows, so a 384- or 512-row bucket is required on GPU).
- Chat: native DeepSeek-V4 encoding with `reasoning_effort` and DSML tool calls; there is no Jinja fallback.

## Prefix cache

Archive and restore of the model-owned banks run through `DeepSeekV4AuxiliaryState`, attached to the
frontier-only cache through `IKVCache::importModelStateFrontier`. `DeepSeekV4ArchiveGeometry` derives every
block and endpoint extent from immutable coordinates; the disk record is version 6. Image prefix blocks are
keyed on row content (FNV-1a over the sentinel and the row bytes), not on the shared sentinel ids. Admission
prices model-owned state as restorable through one capacity authority shared with the live owner
(`deepSeekV4PrefixCapacityLayout`). Prefill arithmetic families enter the prefix key (prefill note).

Limits: frontier state is stored only on the last block of an entry, so a sibling prompt that diverges inside
a cached stem reuses nothing of it. Image follow-up requests after a prefix restore are unqualified: an
image + answer + next-question extension diverged cold-versus-cached at the tenth generated token on GB10
(last checked 2026-12-02), while text-only controls and same-image re-asks were exact.

## Validation

### TP2 candidate comparisons (Dec 21)

**Diagnostic results only.** These services exported PerfStats JSON. The
[benchmark contract and signoff matrix](DEEPSEEK_V4_BENCHMARK.md) separate clean
Release timing from execution proof and the 512-token onboarding ladder from the
original 32K acceptance test. Do not compare clean timings against this table.

**Neither phase reaches 90%.** On the published Peer236 core `80f0f899b3f2c5b1`, the
mirrored control in the head comparison reached **28.19% prefill and 26.07% decode**
using the [sustained calibration](DEEPSEEK_V4_ROOFLINE.md#the-same-resources-held-for-1530-s).
The useful work and rates are unchanged. Reaching 90% still requires removing **1,374.8 ms**
from a cold 32K prefill and **7.652 ms** from each ordinary forward (3.19× and 3.45×).
No candidate below is a new default or a mixed-topology result.

Each row is a separate [exclusive Release comparison](DEEPSEEK_V4_DECODE.md#exclusive-release-timing)
on both H100 NVLs, at 1M capacity without MTP. Values are arm medians in milliseconds,
A → B. The first request uses 32,768 uncached tokens and six completion IDs. The decode
slope is for 128 marginal ordinary forwards after full prefix restore. The last column
counts B wins in four adjacent pairs, in the same order as the metrics. Compare **within**
a row: the control was restarted and remeasured, not copied from the preceding trial.

| A → B | Cold prefill | Decode per forward | First non-streaming TTFT | Wins |
|---|---:|---:|---:|---:|
| Peer236 → Exchange239 | 2,000.831 → 1,995.944 | 10.76990 → 10.74173 | 2,094.350 → 2,089.118 | 4 / 4 / 4 |
| Exchange239 → Reuse243 | 1,994.202 → 1,994.782 | 10.74260 → 10.77558 | 2,086.651 → 2,088.629 | 2 / 0 / 2 |
| Peer236 mirrored → vocabulary-sharded (Head244) | 2,001.910 → 2,002.442 | 10.77211 → 10.56205 | 2,096.807 → 2,184.902 | 3 / 4 / 0 |
| Reuse243 → HC251 | 1,995.688 → 1,995.518 | 10.77331 → 10.76864 | 2,089.824 → 2,089.359 | 2 / 3 / 2 |

- **Exchange239** (`efb4c00a5286ef95`) rearranged paired Gate/Up values in the
  prefill tile's shared operand bank for SwiGLU. The cold median fell 0.24%. The small
  decode difference does not establish a decode mechanism. This is not a comparison
  with Window191. Recount `572e06dcc5cd7229`.
- **Reuse243** (`29f140419d4e5b05`) staged paired decode projection inputs once
  per CTA on top of Exchange239. Fewer logical input loads did not translate to
  better latency: decode slowed 0.31%, including losses in all four pairs on the
  separate 255-forward narrative. Reject. Recount `163ed5f79dccbf8b`.
- **Head244** changed only the terminal-head policy on Peer236. Dropping the extra
  mirrored weights saved 1,059,061,760 admitted bytes per GPU. Decode improved 1.95%
  and the narrative improved 1.99%, but first TTFT regressed 4.20%. Reject as tested.
  Recount `e531369c32ba1748`.
- **HC251** (`00ac484a2cf95b8a`) reused prefill hyper-connection mixing results
  from the RMS pass. The 0.17 ms difference is smaller than the variation between
  pairs (−4.87 to +7.03 ms), with split wins. No demonstrated gain. This trial
  measures only the increment over Reuse243. Recount `f531269e53cd29fa`.

All 576 requests across 32 services matched prompt and completion IDs. Each GPU
committed 25,792 ordinary forwards. Separate checks matched all 104 TC8 full-vocabulary
FP32 rows including reset on each tested image and policy. Each new CUDA image passed
43 hardware-selected replays; the portable non-Hopper case remains unqualified. A
compiler-local symbol change interrupted HC251's offline inventory audit. The exact
post specialization, linked 320,256-byte body (`56ae422b5cdcb137`) and resources
matched Reuse243. Recounting the original cold and restored runs then reproduced
both devices' grid totals and graph definitions (`bb883f9fb4cb11da`). These checks
are not the 1,152-answer evaluation or the #84 byte comparison.

**First-response diagnosis.** The sharded arm built two 183-node decode graphs per GPU
before readiness and a separate 185-node graph **after readiness, before the first
response**, in all four services. The mirrored arm built two 182-node graphs before
readiness and none afterward. First-request decode rose from 67.780 to 154.901 ms;
median time outside prefill and decode was 26.069 vs 26.367 ms. These are request
telemetry and capture order, not a direct measurement of capture duration. Recount
`796b53ac4f2e9190`. A startup capture must keep the full-logit family, account for the
extra executable, submit no setup inference, and charge startup and shutdown rather
than claim success by moving time outside the request.

**Head258: moving capture to startup did not clear the latency gate.** In a separate
four-pair diagnostic, all eight services captured their decode graphs before readiness
on both GPUs. Mirrored retained 182/182 nodes; sharded retained 183/183/185, including
the compact greedy graph alongside the full-logit family. Sharding saved 1,059,061,760
weight bytes and added 23,068,672 graph-executable bytes per GPU. Both policies matched
the 104-row FP32 panel including reset. On five additional histories from 2K through
64K at 1M capacity with 16K chunks, both matched the published control across all 330
full-vocabulary rows including reset. These checks do not qualify other weight formats.

Across 144 requests and 6,448 ordinary forwards per GPU, mirrored → sharded medians
were 10.773 → 10.563 ms per restored forward (four wins), but 1,999.028 → 2,002.704 ms
for cold prefill and 2,092.915 → 2,100.151 ms for first non-streaming response (both
zero wins). First-request decode was 67.621 → 71.776 ms. Startup improved in only one
pair, median shutdown rose 5.00%, and total service time improved in two pairs.
**Rejected:** no default change or speed credit. Recounts `3d1b6254e4e6d983`
(requests), `0e11ec1291c448df` (capture order), `e268c4f995f6e63b` (ownership).

### Evidence234: mixed execution audit (Dec 21)

Release `ac8773b5e87869b2`, two H100 NVLs and two CPU shards, dynamic 192/64 placement,
33,024 context, no MTP or prefix reuse. Ran the 32,768 → 307 sequence twice with exact
prompt and completion IDs. Both CPU ranks reported the same active route counts on every
layer (3,425,293 each). The follower's dispatch ledger matched its serviced entries.
Each GPU independently reported the following totals from its cooperative work kernels:

| Phase, four requests | Live rows | Forwards | Pre-sum / post grids | Pre-sum / post CTAs |
|---|---:|---:|---:|---:|
| Prefill | 66,150 | 26 | 1,118 / 1,118 | 292,916 / 143,448 |
| Ordinary decode | 20 | 20 | 860 / 860 | 337,980 / 112,660 |

Each long request issued eight 4,096-row prefill replays. Each short request issued
256 + 32 + 16 + 2 + 1 rows. Each issued five ordinary state commits. The per-request
sequences, nonblocking submission receipts, retained parents and remote epochs agree.
The 13 prefill buckets (powers of two through 4,096) and two decode materializations per
participant each composed 44 graph-only sources into **one** executable. The two decode
definitions share a label. All 45 symbols across the sources and parents were resolved.
Each parent adds only two wake-state kernels and one transfer service to its sources.

| Peak compute nodes per retained parent | CUDA:0 root | CUDA:1 peer |
|---|---:|---:|
| Prefill 8–4,096 | 833 | 402 |
| Prefill 2–4 | 532 | 402 |
| Prefill 1 | 446 | 402 |
| Decode | 358 | 228 |

At 4,096 each side has 43 pre-sums (21 selected + 22 unindexed), 43 posts, 87 TP sums,
45 sizing selectors, one chunk setup, four model-edge kernels and seven protocol/service
kernels. The root adds 172 ticket packing/release, 215 copies, 129 ticket receipt and
87 slot-return nodes. The peer adds 172 sparse publication nodes. Decode drops the 45
selectors, uses one geometry setup, and has 173 root or 43 peer communication nodes beyond
the common set. `cudaMappedOverlayReturnFoldGateKernel` is the ticket/collective here:
`ReturnRegion::TicketCohort` requires the ungated return, reduces participant contributions
into original slots and sets dense fold work to zero. The following ingress or terminal
head weights and folds them. The generic kernel name alone does not establish that distinction.

The first mixed setup failed when a cold capture signature tried to resolve unprepared root
slots. Discovery now hashes the declaration. After launch preparation the signature also
covers the leased slot address and transport endpoints, revalidated on replay. The corrected
build passed the two cold regressions and 43 selected CUDA cases (`316fe25a80f81710`).
The TP2 1M cold and full-hit sequence also matched the counts below (`23a75b5e17c3c4f4`).
Movement retired 95 promotions and 95 demotions in 16 waves: 1,140 unique pieces,
2,540,175,360 B, half cross-rank. **Not a profitability or speed result.** SHA-256 prefixes:
dynamic history `bbecdbe7a8420946`, grid audit `f8b5940e86207d91`, classification `36e748b9bd07ae16`.

Separate frozen-history diagnostics on the same core matched TC8 byte-for-byte across the
full FP32 vocabulary, including reset: **104 TP2 rows** (`81baefd925cbcb73`, short, stripe
edges and long) and **38 static mixed rows** (`bae72676da3e3fe5`, short and long). The
mixed observer coordinated both MPI ranks and verified both retirements. These are not
#84 comparisons, dynamic-placement logit checks or a new answer-panel qualification.

### Evidence233: H100 device timelines (Dec 21)

Release `4a93517475469202` passed 43 hardware-selected CUDA cases without skips
(`d605ea6ed257c398`); non-Hopper remains unqualified. The separate TP2 cold and full
prefix-restore run (`ac5600ba721393d6`) reproduced the Stripe227 live rows, ordered
pre-sum/post grid counts and CTA counts below on **both** GPUs. For each of 128, 256,
512, 1,024, 2,048, 4,096 and 16,384 rows the separate full-graph inventory resolved
182 roots and 227 kernel definitions, including 43 pre-sums and 43 posts. Each bucket's
symbol tally matched one seventh of the previous aggregate. Only 16,384 submitted:
two full timeline replays, no retained sparse parent and no segmentation. The 64-row
and decode inventories were unchanged (`0a6dba359241a012`). No timing credit.

### Stripe227: H100 TP2 execution audit (Dec 21)

Release `3bda6eee6c2174c5`, UD-Q8_K_XL, 1,048,576 positions, no MTP, maintenance off,
32,768 identical input IDs twice, 16,384-row maximum and tiered prefix storage. Each request
returned the same six completion IDs. The second restored every input token. Admission
required 98,294,497,040 B/GPU. Separate short, stripe-edge and long frozen-history panels
matched TC8 on 104 full-vocabulary FP32 rows including resets (`af500c24b2abc717`).
The inventory run is **not** a timing trial or a full-logit comparison. SHA-256 prefixes: service
`5d29c2c4473c67f9`, execution census `4dbd7fcc84cb07ae`, classification `04d4551ac55b8c5e`.

| On each original CUDA participant | Forwards | Live rows | Pre-sum / post grids | Pre-sum / post CTAs |
|---|---:|---:|---:|---:|
| Cold prefill | 2 | 32,768 | 86 / 86 | 22,704 / 11,352 |
| Full prefix hit | 0 | 0 | 0 / 0 | 0 / 0 |
| Decode, each request | 5 | 5 | 215 / 215 | 85,140 / 55,470 |

Both controller sequences matched the two chunk ranges and ten ordinary state commits,
including order and zero visits after restore. Each sweep traversed 43 ordered pairs.
The independent inventory resolved all 32 symbols. The prefill tally covers seven full
single-executable device-timeline definitions together (1,589 kernels, peak 227), plus
one separately keyed 64-row graph (227). The seven share a fragment label; do not infer
per-bucket dispatch from that aggregate. The executed 16K bucket had one compilation unit,
one native executable, no service stages and 182 roots. Its legacy replay counter said
`heterogeneous_segments` despite the full capture. Use the actual setup and replay receipts.

- Across eight prefill graphs: 344 pre-sums (168 selected, 176 unindexed), 344 posts,
  696 NCCL sums, 360 sizing selectors, eight chunk preparations and eight sets of the
  model-edge and protocol work below. No separate layer projection or indexer entry.
- The final ordinary parent had four roots, 192 kernel definitions and peak 186, not
  the sum of the forward templates and parent. It included 21 CSA and 22 window/HCA
  pre-sums, 43 packed posts, 87 peer sums, one position snapshot, four loop/branch
  controls and two three-kernel sampling paths. Each forward template had 182 definitions.
- Each forward also had embedding lookup, HC expansion, terminal HC ingress and vocabulary
  projection outside the layers, plus projection pointer setup, epoch acquire/release and
  KV sequence advance. These are not free work. No extrapolation to mixed TP or other models.

Parent226 and Stripe227 each passed **43 focused replay cases** from 39 CTest registrations
on the H100 pair (`5730102ae16032a7`, `4a96a16b9c8e1c56`, no skips or driver findings).
The non-Hopper portable case remains hardware-unqualified. The separate oracle now checks
lowered bindings after instantiation, not after recording. Peer CSA initializes MPI before
WORLD discovery and retains it through communicator retirement. The graph test inspects
the composed native parent, including guarded work inside its WHILE body. Neither the
replay count nor the number of captured definitions measures executed model grids.

Focused regressions (all registered in `tests/v2/CMakeLists.txt`):

| Area | Tests |
|---|---|
| CPU kernels and compact KV | `V2_Unit_DeepSeekV4CPUKernels`, `V2_Integration_DeepSeekV4CompactKVContracts` (QAT hand values, codecs, 584/68 B records, chunk-straddling state, bounded scratch, single admission inventory) |
| CUDA compact KV | `V2_Integration_CUDA_DeepSeekV4CompactKV`: byte-exact QAT and packing against the CPU, chunking invariance, bit-identical indexer scores (including subnormal results under FTZ), bounded score grid, split decode attention, frontier advance once per forward, captured replays over full, partial and zero live rows equal to one eager execution, reset |
| Admission | `V2_Integration_DeepSeekV4ArenaAdmission` (planned and live extents byte-identical, roots equal the actual graph inventory), `V2_Integration_DeepSeekV4DenseTopologyAdmission`, `V2_Integration_ExpertOnlyTierHeadGeometryAdmission`, `V2_Integration_CUDAArrivalOwnerMemoryAdmission`, `V2_Integration_MoEOverlayHostDemandAdmission`, `V2_Integration_MoEInitialGpuSlotAdoption`, `V2_Integration_DeepSeekV4UDVariantWeightDensity` |
| Dense TP | `V2_Integration_DeepSeekV4TensorParallelGeometry`, `V2_Integration_DeepSeekV4TensorParallelWeights`, `V2_Integration_CUDA_DeepSeekV4ShardReplay` |
| Counted TP prefill with original weights | `V2_Integration_CUDA_DeepSeekV4PortablePreSumReplay` (non-Hopper codebooks and compact keys), `V2_Integration_CUDA_DeepSeekV4CountedGeneralWindowReplay` (Hopper packed HC), `…CountedGeneralHCAReplay` (IQ2_XS Q-A), `…CountedGeneralCSAReplay` (FP16 raw KV). `…CountedNativeWo{Window,HCA,CSA}Replay` crosses hot and general ingress with direct and pipelined Wo-A, including FP32 stripes, fixed-K BF16, IQ3_S, FP16 and FP32 Wo-B. `…CountedGroupedWo{Window,HCA,CSA}Replay` checks both readers with a grouped residual, local E4M3 selection on CSA and FP32 Wo sums. `…CountedVariable{Window,HCA,CSA}Replay` covers 320-channel heads, split and original Wo and a 32×64 top-257 index. Each compares joined and separate CUDA programs, then checks the selector’s submitted grids in a private capture. All listed Hopper cases passed on H100. |
| Fixed-row TP decode | `V2_Integration_DeepSeekV4DecodePreSumContract` (device-free selection), `V2_Integration_CUDA_DeepSeekV4GeneralPreSumReplay` (original codebooks, shared K32 views and floating projections), `V2_Integration_CUDA_DeepSeekV4GeneralCompressedPreSumReplay` (1M carry and score history), `V2_Integration_CUDA_DeepSeekV4HopperPreSumReplay` (Hopper strip). Both general replays and the Hopper strip passed on H100. |
| Prefix cache | `V2_Integration_DeepSeekV4PrefixArchive` (scrambled-bank restore equals uninterrupted inference at nine frontier classes), `V2_Integration_HTTPPrefixArchiveCurrentNativeWriter`, `V2_Integration_PrefixCacheDeepSeekV4PrefillArithmeticFamily` |
| Vision | `V2_Unit_DeepSeekV4ImagePreprocess`, `V2_Integration_PromptEmbeddingMapLifecycle` |
| Expert clamp | `V2_Integration_CUDA_MoEClampedExpertArithmetic_Limit{7,10}`, `V2_Integration_ROCm_MoEClampedExpertArithmetic_Limit{7,10}Group{0,1,2}` (22 source formats), `V2_Integration_CUDA_MoEOverlayCPUArithmeticAllFormats` |
| CUDA prefill kernels | Window191 passed `CountedWindowReplay` and `CountedHCAReplay`. Compact210 adds indexed CSA, peer exchange, terminal CSA and exact pre-sums. Grouped212 adds terminal window/HCA and interior K16 HCA/CSA. Cohort213 adds the interior mixed shared/routed FP32 sum to ingress. Head214 adds the final HC write, optional selection, mixer and normalized read in one separate head grid. Fold215 moves mixed slot weighting and rooted publication into these consumers. `HeadIngressReplay`, `CountedPeerCSAReplay` and `CUDAMappedOverlayPrefillHCFFNReplay` cover the new endpoints and transfer. These endpoint replays passed on H100 ([scope](DEEPSEEK_V4_PREFILL.md#kernel-architecture-and-limits)). Also `V2_Integration_DeepSeek4GroupedBarrierLifetime`. |
| CUDA DSpark (model-free, preflight) | `V2_Integration_CUDA_DeepSeekV4DSparkGreedyMarkovReplay`, `…DSparkHCTapeReplay`, the draft ingress, QKV, block-attention and post replays, committed and counted context, compact verifier, verifier bank publication and `…VerifierPreSumReplay` |
| CUDA speculation (real-model lane) | `V2_Integration_CUDA_DeepSeekV4Speculation_*` on the [generated fixture](DEEPSEEK_V4_SPECULATIVE.md#tiny-fixtures): both drafters, fixed and adaptive depth, top-1 and seeded top-4 sampling, each across a reset. Passed on one H100 NVL on December 23 ([scope](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md#gpu-runs-december-23)) |
| Speculation, device-free (preflight) | `V2_Integration_DeepSeekV4NextNReplay`, `V2_Integration_DeepSeekV4DSpark{Sampler,BlockAttention,Verification}Replay`, `V2_Integration_DeepSeek4ExportDrafterGguf` |
| Speculation, CPU programs | `V2_Integration_DeepSeekV4CPUSpeculation_{dspark,nextn}_*` on the [generated fixture](DEEPSEEK_V4_SPECULATIVE.md#tiny-fixtures), `V2_Integration_DeepSeekV4RealDrafterCPU_*` on real checkpoints |
| Accuracy tooling | `V2_Unit_DeepSeek4FrozenPanelReplay`, `V2_Integration_DeepSeek4FrozenPanelReplay`, `V2_Integration_ModelKLDCanaryDeepSeek4Rejection` |

Last real-weight end-to-end cells on one GB10 (UD-IQ3_XXS, Release, 32,768 context, greedy, 768 tokens,
the field-guide request below; commit `767ace02c`/`a5d7c0259`, 2026-12-01/02):

- A `--device cuda:0`, B dynamic CUDA (192 experts/layer) + CPU tier, and C static CUDA + CPU returned the same
  768 completion IDs (SHA-256 prefix `b6ea3bda`). B moved 130 experts in 13 waves (65 promotions,
  65 demotions, 390 pieces), each piece exactly its GGUF projection size; C moved none. PrefixEquivalence
  passed for A and C.
- A at 1,048,576 context recalled a needle exactly in a 279,880-token prompt (2,643 s wall, prefill-dominated).
- A with `mmproj-BF16.gguf` and `docs/assets/llaminar-bot.png`: 208 prompt / 128 completion IDs, a correct
  description of the image.
- The tensor-core sparse attention flipped a near-tie at completion token 8 relative to the earlier
  CUDA-core arithmetic; the reference implementations (HF, official `inference/model.py`, vLLM) all score with
  implementation-defined FP32 matmul order, so this is within contract. Distributional parity is judged by
  the accuracy panels, not by token IDs.

Request used for those cells: `stream:false`, `temperature:0`, `seed:42`, `enable_thinking:false`,
`max_tokens:768`, one user message:

> Write a numbered field guide with 100 distinct, two-sentence entries about common natural phenomena. Start
> with why the sky is blue, why clouds look white, and how a rainbow forms. For each entry, explain the
> physical cause in plain English. Start immediately at entry 1; do not add a preamble.

The two-H100 TP2 lane is covered in the prefill and accuracy notes. On Dec 19, the mixed command
above and its static control each served 32,768 → 307 → 32,768 → 307 uncached prompt tokens. All eight
responses returned the expected six IDs. Both CPU shards served all 43 layers. Static 32K prefills took
23.62/23.44 s; dynamic 23.11/20.97 s. Dynamic maintenance committed 17 waves (96 promotions and 96
demotions, 2,566,914,048 B of migration payload). This is a correctness and movement check, **not**
a controlled estimate of net savings or a comparison to GPU-only throughput.

### Terminal head of a decode row (2026-12-24)

An event trace (diagnostic image, never timed) shows what lies between two tokens, about 300 µs:

| Span | Time | Remark |
|---|---:|---|
| Last layer grid to vocabulary projection | 97 to 104 µs | of which the terminal head ingress 87 µs |
| Vocabulary projection, 529.5 MB per card | 152 µs | 3.48 TB/s, at its limit |
| Projection to the next token | 48 to 50 µs | about 14 small kernels |

The ingress ran its four mixers of 16,384 inputs (69 µs) and the hidden row (16 µs) on one block each.
`83ca6ec3f` spreads the summation chains of a fixed decode row over 32 blocks. Chains and folds keep
their order, so results do not change. Prefill rows, packed mixers, route cohorts and the DSpark tape
stay on the general program. It is one kernel as before; the two megakernels per layer are untouched.

Two rounds with four services each, exclusive cards, no compiler running, the second in reversed
order. The two builds overlap in the first round and not in the second, so all eight are pooled:

| Build | Decode ms/step | Mean |
|---|---|---:|
| Before (`0013d60df`) | 4.629, 4.746, 4.739, 4.747 | 4.715 |
| 32 blocks (`83ca6ec3f`) | 4.581, 4.640, 4.658, 4.652 | 4.633 (−1.75%) |

TTFT is not higher (2,051 to 2,057 ms for six IDs, before 2,054 to 2,064). The head replay now
covers the width of the model and is bit-identical there. All 330 full-vocabulary rows including
resets equal the previous build bit for bit, the other decode and verifier replays pass, and
2 CUDA + 2 CPU (static and dynamic) return the same 56 IDs each.

### Decode bound with dependencies (2026-12-24)

Useful reads alone need 1.99 ms per step at the sustained memory rate. Do the dependencies inside a
layer justify more? A model of the 43 layers says: hardly. Each stage waits for the result of the
one before; weights stream ahead of their use; routed expert weights can be requested only when the
routes are known. Inputs are primitives measured in isolation on these two cards.

| Assumptions | ms/step | 4.633 ms reaches |
|---|---:|---:|
| Memory alone, 3,166 MB/ms | 1.985 | 42.8% |
| Dependencies, 0.65 µs per hand-over, 29.8 MB held on the chip | 1.985 | 42.8% |
| Two grids per layer, 1.02 µs per boundary, nothing held across it | 2.074 | 44.8% |
| The same with 1.26 µs per hand-over | 2.124 | 45.8% |

Arithmetic, address generation, imbalance and activation traffic are free in the model, so real
programs are slower. It is a bound, not a forecast. The headline keeps the stricter memory bound.
**The gap is therefore mostly a property of the program**, not of the dependencies.

**Rows of held panels, `0013d60df`.** Every block of a panel loads the same row of 4,096 FP32 inputs.
Thread t needs inputs 16t to 16t + 15, and the compiler fetched them one by one, so the 32 threads
of a warp touched 32 places 64 bytes apart. One isolated product, both cards alike:

| Until | Before, µs | Input encoded once by its producer, µs |
|---|---:|---:|
| Row loaded | 3.25 | 0.80 |
| Encoded as two E4M3 limbs | 3.82 | n/a |
| Multiplied | 5.42 | 2.29 |
| Folded | 5.66 | 2.48 |

The right column is an experiment and not in the branch. It showed that loading, not encoding, was
the cost. The branch keeps the arithmetic and loads aligned rows as 16-byte vectors; other rows
keep single loads. Round r12, order new, old, old, new, exclusive cards, no compiler running:

| Build | Decode ms/step | TTFT for 6 / 130 / 256 IDs, ms |
|---|---:|---|
| 4-byte loads (`d42e1887e`) | 4.897, 4.879 (mean 4.888) | 2,067 / 2,660 / 3,316 and 2,058 / 2,662 / 3,321 |
| 16-byte loads (`0013d60df`) | 4.723, 4.741 (mean 4.732, −3.20%) | 2,059 / 2,650 / 3,309 and 2,057 / 2,635 / 3,289 |

All 330 full-vocabulary rows including resets equal the previous build bit for bit. The kernel and
multi-row verifier replays pass, and 2 CUDA + 2 CPU (static and dynamic) return the same 56 IDs each.

**Rejected on the way:**

- *Programmatic launch of the decode grids.* An isolated chain of grids saves 0.5 to 0.8 µs per
  boundary. In the server it cost 5.3% (5.142 against 4.885 ms, two services each): the grids
  themselves became 3 to 5 µs longer. The cause is open. It is not the placement of blocks on SMs: in an isolated
  chain (Dec 26, both cards, equal and staggered block ends), every block lands where the schedule expects it. The chain also
  shows that a cooperative grid starts only after the last block of its predecessor has left, so the grids never overlap.
- *Requesting all kernel arguments at once.* The trace still shows 3.2 to 3.7 µs from the end of one
  grid until the next one has read its launch number. In that experimental image, 1.8 to 2.2 µs of
  it pass before the first instruction. An isolated chain needs 1.0 µs for this part, and 1.5 to
  1.8 µs once its kernels have the arguments, registers, code size and cold caches of the real
  grids. At most about 0.5 µs per boundary (0.04 ms per step) then stays unexplained. The other 1 to
  2 µs are spent inside the starting grid; the published image has no stamp that splits them.

### Idle blocks take work off the critical path (2026-12-24)

Layers without a shortlist (20 HCA, 2 window) now place two pieces of work differently:

- *State of the compressors.* The 96 row blocks projected it on the SMs where query B was being
  computed, which the attention waits for. Now 123 output blocks do it after query B, while they would
  wait for the merged heads. CSA layers keep their order: their scores need the head weights.
- *Results for later kernels.* One output block wrote them before its share of the low-rank row. The
  trace shows it last in all 60 recorded HCA launches per card once the state had moved, about 3 µs
  behind the others. An idle row block does it now.

Traced on card 0 / card 1, an HCA pre-attention grid takes 53.4 / 53.7 µs instead of 55.1 / 55.5. The
window layers became 0.3 to 0.7 µs slower.

Eight rounds, 16 services per build, alternating order, exclusive cards. The build (`c36ae0bdc`)
also contains the first three trials of the next section:

| Build | Decode ms/step | TTFT for 6 / 130 / 256 IDs, ms |
|---|---:|---|
| Before (`83ca6ec3f`) | 4.659 (4.563 to 4.724) | 2,055 / 2,628 / 3,262 |
| Now (`c36ae0bdc`) | 4.595 (4.504 to 4.716), −1.37% | 2,052 / 2,616 / 3,242 |

The difference is 0.064 ms with a standard error of 0.015 ms. The rule fixed before the run asked for more
than two standard errors. How much each change contributes was not timed separately. Results do not
change: all 330 full-vocabulary rows including resets equal the previous build bit for bit, the
kernel and verifier replays pass, and 2 CUDA + 2 CPU (static and dynamic) return the same 56 IDs each.

### Decode metric

Dec 26. Until now decode time per step was (time of the 130-ID requests − time of the two-ID requests) / 128.
Both times include restoring the 32K prompt from RAM. The restore takes 60 to 280 ms, depends on other CPU
load and does not cancel: under foreign load two servers reported 3.77 and 4.99 ms while their decode loops
both took 4.62 ms. The metric is now the engine's decode time of the 130-ID requests / 129. The stored raw
data of the earlier rounds, evaluated again (standard error in brackets):

| Builds | Services per build | Old formula, ms | Decode only, ms |
|---|---:|---:|---:|
| `d42e1887e` → 16-byte row loads | 2 | −0.156 (0.013) | −0.159 (0.001) |
| 16-byte row loads → terminal head on 32 blocks | 4 | −0.083 (0.034) | −0.080 (0.001) |
| Terminal head → idle blocks (`c36ae0bdc`) | 16 | −0.064 (0.015) | −0.062 (0.001) |
| Terminal head → first trial below | 4 | +0.001 (0.038) | −0.028 (0.001) |
| Terminal head → second trial below | 8 | −0.003 (0.024) | −0.024 (0.001) |
| Terminal head → third trial below | 16 | −0.012 (0.017) | −0.024 (0.001) |
| Idle blocks → last trial below | 16 | +0.008 (0.019) | −0.006 (0.001) |

The published gains stand. The first three trials were small real gains; they are in the branch. The last
one stays out: builds that only change prefill differ by up to 0.011 ms in decode as well, which the
standard error does not show. A decode change now has to exceed 0.015 ms and two standard errors.
This metric was chosen after seeing disturbed rounds, not before.

*Rejected with it:* key and value blocks of layers without a shortlist run their arithmetic once in advance
while they wait for the scores. Results are identical (12 replay cases, 19 replies), decode is 4.618 against
4.614 ms (4 services per build).

### Weights in the order of their use

`972970f6d`, Dec 26. All blocks of a pre-attention grid used to ask for their weights at once, also the holders
of the query panels, which need them only after query A. The few requests of the residual streams, which the
whole chain waits for, competed with them. The holders now start when the streams have arrived. Query A and
the raw row still load at once.

An earlier trial had made all blocks wait. Its trace showed the hidden row 2.3 µs earlier in both layer kinds
and query A 1 to 2 µs later, because its own panels had waited too. The grids became slower. Only the
order was wrong.

Two rounds in alternating order, four services per build, decode only:

| Build | Decode ms/step | Engine prefill of the three prompts, ms |
|---|---:|---|
| Before (`75c3087b4`) | 4.614 | 1,668.4 / 2,233.2 / 2,816.0 |
| Now (`972970f6d`) | 4.560, −1.17% | 1,664.8 / 2,224.7 / 2,797.9 |

The difference is 0.054 ms with a standard error of 0.0025 ms, and no service of one build overlaps the other.
The rule fixed before the run asked for 0.015 ms and two standard errors. The prefill kernels did not change.
Results do not change: all 330 full-vocabulary rows including resets equal the previous build bit for bit (2K to 64K
prompts), 12 kernel replay cases and 19 replies pass, and 2 CUDA + 2 CPU (static and dynamic) return the same
56 IDs with 172 / 172 pre and post nodes in decode and 1,118 / 1,118 in prefill per card.

The trace of this build shows what limits the gain. The hidden row is complete 1.6 to 2.0 µs earlier, query A only 0.5 to
1.1 µs. The panels of query A are loaded long before, but the delayed loads of the holders now cross the hand-over
to query A, where the blocks react more slowly (1.0 to 1.6 instead of 0.8 to 0.9 µs).

Two variants were rejected. Both are correct (12 replay cases, 19 replies); two rounds, four services per build:

| Variant | Decode against this build, ms |
|---|---|
| Post grid: the blocks of the shared expert wait for the residual streams, too | 4.564 against 4.557, +0.007 (standard error 0.001) |
| Pre grid: the holders wait until the streams are requested, not until they have arrived | 4.580 against 4.559, +0.021 (standard error 0.010, one outlier) |

### One block tests the arguments of a grid

`3c741a19b`, Dec 26. Nothing runs for about 3.2 µs between two decode grids, 86 times per token. Stamps at the first
instruction of a block split this time (both cards alike, µs):

| Boundary | Last block has left → first instruction | → first argument read | → all arguments tested | → launch number requested |
|---|---:|---:|---:|---:|
| Pre to post grid | 2.1 | 0.2 | 1.2 to 1.25 | 1.3 |
| Post to pre grid | 1.8 | 0.1 | 1.25 to 1.3 | 1.5 |

The last three columns count from the first instruction. So about 1.1 µs per grid went into testing arguments that
are the same for all 396 blocks. Now the last block tests them, and a trap there still ends the grid. The other
blocks only pass the tested facts on to the compiler, so the generated programs keep their size. Both kernels keep 80 registers
without spills.

Two rounds in alternating order, four services per build, decode only:

| Build | Decode ms/step | Engine prefill of the three prompts, ms |
|---|---:|---|
| Before (`972970f6d`) | 4.560 | 1,670.8 / 2,229.7 / 2,808.4 |
| One testing block (`3c741a19b`) | 4.490, −1.53% | 1,669.7 / 2,218.5 / 2,783.1 |

The difference is 0.070 ms with a standard error of 0.0014 ms, without overlap between the services. The rule was the same as
above. Results do not change: 330 full-vocabulary rows equal the previous build bit for bit, 12 kernel replay cases and
19 replies pass, and 2 CUDA + 2 CPU (static and dynamic) return the same 56 IDs with 172 / 172 and 1,118 / 1,118 nodes.

With one testing block, the others would already compute on wrong assumptions before a trap ends the grid. `dcc84e5fa`
therefore lets the host evaluate the same functions on the same arguments whenever it records a launch, and it throws
if one fails. The machine code of the three kernels is identical with and without that commit.

### Warm code for the softmax of the values

`cb7016809`, Dec 26. In layers without a shortlist, the softmax of the value sums took 3.9 µs for 384 keys. With a
shortlist it takes 1.6 µs for 640 keys, because those blocks run their program once in advance while they wait. A trace with a
rehearsal confirmed the cause: the code was cold.

- **All arithmetic rehearsed:** the softmax takes 1.6 to 1.7 µs, but the rehearsal is cold itself and ends 4 µs after the
  scores have arrived. The grids end 1.1 to 1.3 µs later. An earlier timing of this variant showed no gain (+0.003 ms).
- **Only the softmax rehearsed in the value blocks:** the value sums arrive 1.3 to 1.6 µs earlier, the grids end only 0.8 to
  0.9 µs earlier. On card 0, one output block was the last at the low-rank row in 92% of these launches: it also stores the
  compressor state.

The published version rehearses the softmax only and lets a key block that merges no heads store the state after the
attention. Every 128th step, which completes a compressed entry, keeps the old order, because it reads that entry at once.
The combination itself was timed, but not traced.

Two rounds in alternating order, four services per build, decode only:

| Build | Decode ms/step | Engine prefill of the three prompts, ms |
|---|---:|---|
| Before (`3c741a19b`) | 4.492 | 1,663.2 / 2,211.9 / 2,780.8 |
| Now (`cb7016809`) | 4.464, −0.61% | 1,666.0 / 2,211.7 / 2,775.4 |

The difference is 0.028 ms with a standard error of 0.0027 ms, without overlap between the services. The rule was the same as
above. The softmax-only rehearsal alone had missed the bar set for its trace (1 µs); this was the one further attempt.
Results do not change: 330 full-vocabulary rows equal the previous build bit for bit, 12 kernel replay cases and 19 replies
pass, and 2 CUDA + 2 CPU (static and dynamic) return the same 56 IDs with 172 / 172 and 1,118 / 1,118 nodes.

### Naming the experts before the attention (rejected, 2026-12-26)

The post grid waits for memory once the routed experts are known, and the memory is mostly idle before. So the router
could run early, on the residual streams without the contribution of the attention, only to read weights into the L2
cache ahead of time. Results cannot change, because the real choice is still made at its usual place.

The prediction is good. In 1,920 recorded choices (40 scored layers, 48 decode steps), it names 4.35 of the six
experts; its first three are right 2.62 times. The choice of the previous token repeats only 2.28 of six. As a check, the same
program on the streams after the attention reproduced 99.9% of the real choices completely.

Using it costs more than it saves. Two prototypes, two rounds and four services per build each, decode only:

| Prototype | Decode, ms | Difference (standard error) |
|---|---|---|
| Five experts, read by the post grid | 5.035 against 4.559 | +0.476 (0.0015) |
| Three experts, read by waiting blocks of the pre grid; ranking in a tree | 4.972 against 4.557 | +0.415 (0.0018) |

Both returned the same 19 replies. The kernel replays also pass, but do not run the prediction. A trace of the
first prototype shows two causes. The block that ranks the experts finished at 52 µs in layers without a shortlist and
held back the output projection, so these grids ended at 64 instead of 48 µs. In the post grid, a routed tile took
4.4 instead of 7.7 µs, but the reads delayed the shared expert by 6.6 µs, and the grid ended no earlier. The second
prototype was meant to remove both causes. It was not traced, so the reason for its loss is not established.

### Decode trials without a proven gain of their own (2026-12-24)

The first three are in the branch since `c36ae0bdc`, as part of the build above. All three equal the
build before them bit for bit on 330 full-vocabulary rows; the traced one passed the kernel replays only.

| Trial | Evidence | Result |
|---|---|---|
| The block that selects the CSA shortlist takes the last key tile | 4 services per build | 4.627 against 4.627 ms, +0.01% |
| The same, and one pass less over the scores in the selection | 8 services per build | 4.635 against 4.638 ms, −0.07% (standard error 0.024 ms) |
| Both, no value block beside the selecting one, and the terminal head receives the last FFN sum itself | 16 services per build | 4.640 against 4.652 ms, −0.26% (standard error 0.017 ms) |
| The selecting block rehearses while it waits | event trace only | CSA grid 79.2 µs instead of 77.6 |
| Attention blocks read weights ahead | event trace only | CSA grid 76.6 / 77.3 µs, before 76.4 / 76.9 (card 0 / 1) |
| The scorers report the bound from which the selection counts | event trace only | CSA grid 77.7 / 76.9 µs, before 76.4 / 76.9 |
| The selection starts to count at a key from the layer's previous token | event trace only | CSA grid 77.6 / 76.4 µs, before 76.4 / 76.9 |
| The selection counts scores instead of their bits, and all its threads send | event trace only | CSA grid 76.0 / 76.1 µs, before 76.4 / 76.9 |
| Key blocks instead of value blocks on both SMs of the selecting block's TPC | event trace only | CSA grid 77.3 / 76.8 µs, before 76.4 / 76.9 |
| Both of these | event trace only | CSA grid 76.2 / 76.4 µs, before 76.4 / 76.9 |
| Output projections share one copy of the product, run once with zeros in advance | event trace only | HCA grid 57.8 / 58.0 µs, before 53.4 / 53.7; CSA 79.0 / 78.9, before 76.4 / 76.9 |
| The same, and query panels run once in advance | event trace only | HCA grid 59.3 / 59.3 µs, CSA 79.4 / 78.8 |
| Output blocks project the entry state in CSA layers, and idle blocks read three probable experts into the L2 | 16 services per build | 4.600 against 4.593 ms, +0.16% (standard error 0.019 ms) |

The rule for the second and third timed trial was fixed before each run: publish only if the pooled
mean is lower by more than one standard error. The last trial needed two. All three missed. In the
traces its two parts had shortened the CSA grid by about 1 µs and the post grid by about 0.7 µs. Alone on a card the published selection takes 10.0 to 10.5 µs on nine real score rows of a 32K prompt. Earlier isolated
figures of 6 to 7 µs came from random scores: real rows put up to 250 keys into the last counter, and
about a third of the recent ones need a second round. Counting the scores themselves instead of their bits, with all
threads sending, takes 7.2 µs on the same rows and gives the same identifiers in 137 cases on both cards.

Inside the CSA grid this form still takes about 10.3 µs. One step, which only touches shared memory,
takes 4.4 to 4.6 µs there against 1.9 alone. Why is open. The compiler emits practically the same loops
in both places. Large programs on the other SM of the TPC slow the selection down in a benchmark (6.7 to
8.3 / 9.0 µs), but in the grid the step stays as slow when all blocks on both SMs wait.

Code that its SM has not run lately is another candidate. In a benchmark with hot data the selection takes
13.3 instead of 7.2 µs after an L2 sweep and 256 KB of other code on the same SM. The same code run before
on another SM does not help, a run on the same SM does. In the grid, however, running the output and query products once in advance
made every pre-attention grid slower: blocks with a side job came late, and in CSA layers the first output product was
no faster after it.

**Experts of the previous token.** On a 32K prompt a layer chooses 2.28 of its six experts again for the
next token (7,582 pairs; chance alone would give 0.14). The expert of rank one returns in 53% of the
cases, that of rank six in 23%. This is too little to load whole expert tiles before the choice is known.

**Clock during a run** (`nvidia-smi` every 20 ms, one service of `c36ae0bdc`). Decode runs at 1,785 MHz
without a power limit, at about 280 to 335 W. Cold prefill is at the 400 W limit in about 90% of the
samples, with a mean of 1,500 to 1,560 MHz. Samples this far apart cannot show the clock inside a grid. The
cycle counters of the SMs do: in the decode grids of a traced run the median block ran at 1,664 to 1,691 MHz.

**What runs between two tokens.** A diagnostic image stamps the small kernels after the vocabulary
projection. Two gaps per card; the image contains the first two trials and the value-block change:

| Card 0 / card 1 | µs |
|---|---:|
| Projection done to the first layer grid of the next token | 50 / 51 |
| Inside the 11 stamped small kernels | 21 / 22 |
| Between them, including one kernel without a stamp | 29 / 28 |
| Longest of them, the publication of the sampled token | 4.3 / 4.4 |

More than half of that time passes between the kernels. Merging the arg-max kernels would save an
estimated 9 µs (0.2%) and touch code shared with speculative decoding, so it was not built.

### Decode projections on tensor cores (2026-12-24)

`d42e1887e` changes the arithmetic of ordinary decode for the first time since the qualified baseline. The
attention projections q_a, q_b, index query, Wo-A and Wo-B are stored as E4M3 codes with one power of
two per block. The input row becomes a sum of two E4M3 values per element with one common power of
two; weights are not rounded. Tensor cores multiply held 64 KB panels and add in FP32 in a fixed order.
Matrices that exist only as BF16 keep their FP32 chains. Prefill is untouched.

**Speed.** Order new, old, old, new; fresh exclusive services, UD-Q8_K_XL, TP2, 1M positions, MTP off:

| Build | Decode ms/step | TTFT for 6 / 130 / 256 IDs, ms |
|---|---:|---|
| Scalar projections | 5.137, 5.072 (mean 5.104) | 2,052 / 2,669 / 3,351 and 2,048 / 2,671 / 3,360 |
| Tensor cores | 5.021, 4.906 (mean 4.964, −2.75%) | 2,049 / 2,657 / 3,349 and 2,057 / 2,655 / 3,343 |

The cards were exclusive, but another session compiled on the host during the round. `d42e1887e` also
lets the idle half of each residual worker issue the mixer copies (same results). That part was not
in this round; in one traced step it saved about 1%.

**Accuracy, frozen 1,152-answer panel** (cold 32K prompts, greedy, one pass, rule fixed before):
469 correct; the scalar build has 469, the three vLLM passes 475, 467 and 477. Paired difference
−0.35 points, one-sided 95% lower bound −1.39, limit −2: **not inferior by the agreed rule**. The panel
ran before the timing round, although the plan had the opposite order.

**The panel can hardly see a decode change.** The median answer has 5 characters, and its first token
comes from prefill, which did not change. 42 of 1,152 texts differ from the scalar build, and all 42
are graded wrong in both builds. None of the 87 answers over 30 characters is graded correct.

**Forced decode rows** (160 rows after five prompts of 2K to 64K; rows of one prompt are related, so
this sample is small) test decode directly:

| Compared | Mean KL | Top-1 equal |
|---|---:|---:|
| Scalar and two limbs (published) | 0.0155 | 95.0% |
| Scalar and eight limbs (projection error 2e-7) | 0.0123 | 95.0% |
| Eight limbs and two limbs | 0.0152 | 94.4% |

- A nearly exact projection moves the logits almost as far: FP8 and FP4 activation steps, top-6
  routing and the attention shortlist amplify any change of the last bits. The excess of two limbs is
  +0.003 (95% interval −0.002 to +0.009).
- The loss on the given continuation does not rise: 1.531 against 1.550 nats per token, difference
  −0.019 (95% interval −0.052 to +0.015).
- Prefill rows and every reset are byte-identical. In the 19-request check, 18 replies are the same
  tokens as before; one 256-token reply differs from the third token on.
- The published build gives the same vocabulary rows, bit for bit, as the build that ran the panel.
  Kernel replays, the multi-row verifier replays and 2 CUDA + 2 CPU (static and dynamic, 56 completion
  IDs each, equal to before; 172 / 172 pre and post nodes in decode, 1,118 / 1,118 in prefill) pass.
- Not measured: quality of long generated texts, and any other model file.

### Expert movement on mixed placement, timed (2026-12-23)

**Dynamic placement saved time in most pairs, but never passed the test set in advance.** Over four
campaigns it shortened the HTTP time in 45 of 48 pairs and the time from the first request to
process exit in 42 of 48. The pre-registered test asked for all six pairs of each workload on the
second measure. In every campaign at least one workload missed it: both in the first, the changing
one in the second, the stable one in the third and fourth. No campaign ran on an idle host. The
first three also contained a cost of the test harness that only the dynamic servers paid (see
"Statistics file" below); the fourth ran without it. No further campaign is planned.

Setup: `72141030a`, two H100 for the dense layers and 192 experts per layer, two CPU ranks for the
other 64, context 33,024, no prefix cache, no MTP. Each service is a fresh Release process under an
exclusive two-card lease. A service answers either four uncached 32,768-token prompts (stable) or
32,768 / 307 / 32,768 / 32,768 / 307 / 32,768 tokens with three different long prompts (changing),
at most 16 output tokens each. Static = `--moe-residency-maintenance off`. The order alternates
(A B B A). All 24 services returned the expected token IDs; every dynamic service moved experts
and no static one did.

Static minus dynamic in seconds; positive means that movement saved time:

| Workload | Measure | Pairs 0 to 5 | Positive | Median |
|---|---|---|---:|---:|
| Stable | First request to exit | −9.25, −1.45, +6.01, +7.18, +19.12, +4.06 | 4 of 6 | +5.04 |
| Stable | HTTP requests only | +0.31, +3.01, +9.12, +10.78, +21.07, +7.61 | 6 of 6 | +8.36 |
| Changing | First request to exit | +5.40, +2.55, −401.13, +5.63, +1.12, +3.61 | 5 of 6 | +3.08 |
| Changing | HTTP requests only | +7.75, +6.51, −394.61, +8.49, +5.08, +6.92 | 5 of 6 | +6.71 |

A static service takes 94 to 121 s from the first request to exit.

A second, separate campaign of the same 24 services on the same binary, not pooled with the first:

| Workload | Measure | Pairs 0 to 5 | Positive | Median |
|---|---|---|---:|---:|
| Stable | First request to exit | +0.74, +9.41, +4.15, +21.45, +57.53, +11.59 | 6 of 6 | +10.50 |
| Stable | HTTP requests only | +4.60, +13.00, +7.40, +25.31, +59.65, +15.40 | 6 of 6 | +14.20 |
| Changing | First request to exit | +0.51, +6.20, +1.34, +1.45, +2.33, −17.73 | 5 of 6 | +1.39 |
| Changing | HTTP requests only | +3.72, +9.81, +5.30, +4.95, +5.78, −13.84 | 5 of 6 | +5.12 |

Pairs 3 to 5 of this campaign ran beside a 28-job build of this session on the same host: three
static services took 119 to 148 s instead of 93 to 99 s, and the last dynamic one 116 s. Their
large savings and the one large loss are therefore load on the CPU expert ranks, not movement.
The three undisturbed pairs saved 0.7 to 9.4 s (stable) and 0.5 to 6.2 s (changing).

A third campaign, with its test and one more rule stated before it started (no build of this
session beside it; host load and compiler processes recorded every 10 s):

| Workload | Measure | Pairs 0 to 5 | Positive | Median |
|---|---|---|---:|---:|
| Stable | First request to exit | +4.28, +10.46, +7.52, +5.98, +5.67, −2.55 | 5 of 6 | +5.83 |
| Stable | HTTP requests only | +7.59, +14.22, +10.68, +9.14, +9.43, +2.61 | 6 of 6 | +9.28 |
| Changing | First request to exit | +23.71, +8.17, +2.47, +2.09, +20.91, +5.23 | 6 of 6 | +6.70 |
| Changing | HTTP requests only | +27.48, +11.53, +5.31, +5.90, +24.01, +9.64 | 6 of 6 | +10.59 |

Another session compiled during half of it (compiler processes in 287 of 575 samples). The one
loss, stable pair 5, had a compiler process in one sample of twenty per service, so load does not
explain it. Its dynamic service gained only in the last of four requests (22.4, 22.3, 22.8,
18.9 s against 22.0 to 22.6 s static): when the placement takes effect differs between runs.

A fourth campaign with the same test, but servers that write no statistics file:

| Workload | Measure | Pairs 0 to 5 | Positive | Median |
|---|---|---|---:|---:|
| Stable | First request to exit | +11.52, +15.02, +8.59, −5.49, +31.33, +9.42 | 5 of 6 | +10.47 |
| Stable | HTTP requests only | +11.72, +14.94, +8.64, −5.23, +31.70, +9.17 | 5 of 6 | +10.44 |
| Changing | First request to exit | +6.13, +5.61, +14.12, +5.58, +6.67, +8.29 | 6 of 6 | +6.40 |
| Changing | HTTP requests only | +6.33, +5.76, +13.90, +5.53, +7.03, +8.36 | 6 of 6 | +6.68 |

Builds of both sessions ran beside most of it: every pair had compiler processes in at least one
of its two services (577 of 955 samples, which include waits between services). In the one losing
pair, stable pair 3, up to 50 compiler processes ran during the dynamic service and 2 to 11
during the static one. That may explain the loss but does not prove it, and the pair counts. The
load can also have enlarged some of the savings.

- **Statistics file: a cost of the harness inside the measure.** A dynamic server needs 8.2 to
  14.7 s between its last answer and its exit, a static one 4.7 to 6.9 s. The difference is not
  shutdown work. All services ran with `LLAMINAR_PERF_STATS_JSON`, and the file is written after
  the server has shut down, before the process exits. With movement it holds 458,475 records
  (344 to 415 MB) instead of 51,164 (33 to 71 MB), because the residency counters
  `economy_cycle_service_before_ns` and `..._after_ns` add one record per scored cycle. Writing
  takes 2.5 to 5.2 s in a dynamic server and up to 1.5 s in a static one. From the shutdown
  request to the last runtime log line both need the same time (3.8 to 5.8 s static, 4.0 to 7.3 s
  dynamic). This applies to the first three campaigns.
- **Without that file, read afterwards from the same logs (not the registered measure):** time
  from the first request to the last runtime log line was shorter with movement in 4 and 5 of 6
  pairs in the first campaign, 6 and 5 in the second, 6 and 6 in the third.
- **Pair 2 of the changing workload is not a movement result.** Every request of its dynamic
  service ran four to five times slower, including the 307-token prompts (18 s instead of 0.9 s).
  Another session compiled on the host at that time, and the CPU expert ranks held no CPU
  reservation. The pair stays in the table because the test allowed no replacement.
- **Other noise:** server start took 82 to 142 s depending on the page cache, which is why process
  lifetime is not used as a measure here.
- **Not measured:** longer services, more than six requests, other prompt lengths, a host without
  other load.

### ROCm, one whole-model GPU (2026-12-23)

Radeon 8065S (gfx1151 running gfx1100 code, 40 CUs, 160 GiB VRAM), `UD-Q8_K_XL`, 65,536 context, 64 generated tokens, no
prefix cache, no drafter, ROCm-only Integration build of `358cba3f1`. Average of three rounds, two from 32K up:

| Prompt | Prefill | Decode |
|---|---:|---:|
| 2,048 tokens | 207 tok/s | 11.4 tok/s (87.9 ms/token) |
| 8,192 tokens | 200 tok/s | 11.4 tok/s (88.0 ms/token) |
| 16,384 tokens | 191 tok/s | 11.3 tok/s (88.4 ms/token) |
| 32,768 tokens | 194 tok/s | 11.2 tok/s (89.2 ms/token) |
| 62,000 tokens | 188 tok/s | 11.1 tok/s (90.1 ms/token) |

At 62K prefill keeps 91% of its 2K rate and decode 98%. An earlier Release build of `ffd02727e` gave the same speeds as the
Integration build of that code; the current code has not been measured in Release.

A decode token reads 18.1 GB of weights: 17.1 GB in the layers and 1.06 GB in the output head. At 87.9 ms per token that
is 206 GB/s, **75% of the 273 GB/s memory limit** (256 bit, LPDDR5X-8533) and below the 85% onboarding gate. The dense
decode tile alone streams about 215 GB/s, 79%. No bound was established for prefill.

**Matrix instructions.** Dense prefill uses FP32 arithmetic, not WMMA. Isolated BF16-weight projections of 512 random rows
(4096×8192, 32768×1024 and 2048×4096 columns×reduction, best of eight launches):

| Arithmetic | Speed against FP32 | Relative error |
|---|---:|---:|
| FP32, production | 2.9 / 4.5 / 5.2 TMAC/s | 2e-7 |
| WMMA, activations rounded to F16 | 1.55× / 1.56× / 1.07× | 2e-4 |
| WMMA, activations rounded to BF16 | 1.83× / 1.44× / 1.45× | 1.6e-3 |
| WMMA, activations as two BF16 terms | 0.82× / 0.70× / 0.62× | up to 4e-5 |

Only the rounding variants are faster. They would also end the bit equality of decode and prefill unless decode used the
same instructions. The INT8 expert tiles use dot4, whose peak rate equals INT8 WMMA. This is kernel evidence, not a
full-model comparison.

**Launch size, known exception.** HIP has no device-side grid update, and the engine does not resize recorded nodes before
replay.
Surplus groups leave at once or stay idle. By the grid formulas and release shapes this happens in two cases: in the
64-row bucket (attention with 1–14 live rows, pre-attention with up to 32, post-attention with one), and in the shortlist
while no key needs a score, below about 2,051 tokens. In attention and post-attention the surplus cost nothing measurable;
pre-attention is faster with the smaller team. `hipGraphExecKernelNodeSetParams` did resize recorded nodes
in a test (3–14 µs per launch), so a host-side update in the shared HIP capture code is possible later.

**Accuracy.** Full 43-layer model against the FP32 PyTorch reference (layer-major, 14 threads), scored with the shared
full-vocabulary metrics. Six authored histories, eight decode rows each. This is not the canonical panel, whose prompts are
not in the repository, and it certifies nothing for release:

| History | Prompt tokens | Top-1 | Mean KL | Maximum KL |
|---|---:|---:|---:|---:|
| German | 17 | 9/9 | 1.0e-2 | 3.2e-2 |
| Prose | 67 | 9/9 | 2.5e-3 | 7.1e-3 |
| Reasoning | 70 | 9/9 | 1.2e-3 | 7.4e-3 |
| Code | 600 | 9/9 | 1.7e-3 | 1.2e-2 |
| Code | 1,200 | 9/9 | 1.3e-5 | 9.2e-5 |
| README | 1,500 | 9/9 | 7.7e-3 | 5.4e-2 |
| All (54 rows) | | 54/54 | 3.9e-3 | 5.4e-2 |

Prefill mean KL is 4.2e-3, decode 3.8e-3, top-5 overlap 0.967, and reset replay is byte-identical. The reference ran with a
compact expert store that reproduced an earlier reference bank byte for byte on the first eight layers. No reference exists
beyond 1,500 tokens. The shortlist starts scoring at about 2,051 tokens; there its selection equals the CPU kernel exactly in
the kernel test, and decode rows of the eight-layer slice equal a prefill of the same tokens at 2,600 and 5,003 tokens.

`V2_Integration_ROCm_DeepSeekV4ResidentLayerReplay` compares each layer program with single-row replay and an
independent host model. A server run with the default prefix cache gave identical 48-token answers cold, after a full
1,862-token cache hit, and streamed. Not run: partial cache hits, the 10-stage OpenCode stress and gfx906 hardware (the
kernels compile for it without spills).

## Open items

- Speculation beyond one CPU participant ([#94](https://github.com/Llaminar/llaminar/issues/94)): DSpark and NextN are
  implemented on one CUDA device, on CUDA TP and on 2 CUDA + 2 CPU. Qualify them on GPUs, then admit them
  ([placement support](DEEPSEEK_V4_SPECULATIVE.md#placement-support)).
- CUDA DSpark controller replay (with #94): a model-free preflight replay of the recorded transactions (proposal ids,
  verifier rows, accept counts, committed tokens and bank state, then reset) through the CUDA
  accept/commit/bank-publication path. The window API used by the real-model test runs the captured
  parent including its forward graphs, so no seam drives the controller alone yet. The observable record
  (5 transactions, 7 accepted rows, tokens, logs) was taken on H100 on 2026-12-15 and is retained on the
  measuring host.
- DSpark committed-Q8 projection ownership remains with #94 in `CUDANativeQuantisedPrefillShard7.cu`.
  The [standalone graph](DEEPSEEK_V4_ROOFLINE.md#graph-integration-check) no longer inherits from Qwen.
- [Automatic dense TP](https://github.com/Llaminar/llaminar/issues/100): resolve the
  #84 byte mismatch above. Matching the current
  authored run does not satisfy the historical arithmetic gate.
- ROCm tensor parallelism, expert tiers, drafters and vision tower, PP, CPU dense TP, per-sequence state and batching, multi-rank image requests and an
  eight-image GPU-tower workspace.
- Image follow-ups after prefix restore (above) and partial-stem prefix reuse.
- Nonfinite FFN-norm snapshot words in layers 39–42 were seen in an early CUDA checkpoint diagnostic; a CPU
  stage dump of the same layers found none. Not re-checked on CUDA (last checked 2026-12-02).
- A single recovered `NV_ERR_NO_MEMORY` driver warning appears during persistent-weight allocation on GB10
  and as big-page retry messages on H100; the application allocation succeeds in one call. No allocator
  workaround is applied.
- Real-weight CPU-only decode was 0.45 tok/s (UD-IQ1_M, 4K context, GB10); CPU activations at 32K were
  34.4 GB. See the CPU note.
- Production vLLM features without an equivalent: paged per-sequence pools on GPU, 8 concurrent sequences on GPU, an FP8 E4M3 block weight type rebuilt from the BF16 copy, cached-token usage reporting, and
  a row-sharded indexer under TP (`indexer_tp_shard_min_rows`).
