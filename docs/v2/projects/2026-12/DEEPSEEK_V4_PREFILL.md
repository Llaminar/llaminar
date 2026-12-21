# DeepSeek-V4 CUDA prefill

Current state of DeepSeek-V4 prefill on CUDA, mainly the two-H100 NVL dense TP2 lane. Model and topology
support: [`DEEPSEEK_V4.md`](DEEPSEEK_V4.md). Numerical evidence: [`DEEPSEEK_V4_ACCURACY.md`](DEEPSEEK_V4_ACCURACY.md).

## Current target

The [independent cold 32K roofline](DEEPSEEK_V4_ROOFLINE.md) requires **≤482.027 ms**
at 90%. Join188 (HCA only) reached 21.72% in 1,997.342 ms. Window191 added the
window layers and passed GPU checks. Compact210 through Fold215 have only
offline checks. No matched timing after Join188.

## Historical vLLM comparison

Cold, uncached 32,768-token prefill on two H100 NVL with TP2 in **≤ 2.032868296 s**, with answer quality
at least that of the vLLM deployment. Compare the same cards, IDs and 1,048,576 context, not identical
weights or clocks: vLLM uses safetensors and measures scheduled request to first token; Llaminar uses
`UD-Q8_K_XL` GGUF and measures engine prefill including prefix harvest. Neither includes tokenization.

## Measured status

### Dec 19: CUDA TP2 Release core `c00ec1f2bbb3…`

| Engine | Cold prefill (s) | Median (s) |
|---|---|---:|
| vLLM, three one-token requests | 2.108121 / 2.027074 / 2.032868 | 2.032868 |
| Llaminar, six output IDs | 1.991927 / 1.997595 / 2.003905 / 2.008481 / 2.004427 / 2.003114 | 2.003509 |

**29.36 ms below vLLM's median for prefill only.** Same IDs, first token, 256-token blocks and zero
restored tokens. Native: two 16,384-row chunks, no MTP, profiling or stage timing. Exclusive CPU/GPU
window, all six orders of three builds, fresh server per sample. Medians:

| Native build | Prefill (s) | TTFT (s) | Six-ID decode (ms) | Restored step (ms) |
|---|---:|---:|---:|---:|
| Dec 18 control, 12,288 rows / 64-token blocks | 3.892013 | 4.032716 | 113.476 | 19.856 |
| Mapped tiers, before Down panel | 2.003475 | 2.143170 | 114.965 | 19.880 |
| Mapped tiers and Down panel | 2.003509 | 2.143512 | 114.721 | 19.805 |

Restored step = (median six-ID decode − median two-ID decode) / 4 after full prefix hits. This is
not a sustained long-generation rate. Cold decode still costs 1.25 ms more than the Dec 18 control.
Admission is 98,804,104,720 B/card including 897,635,840 B of query planes, leaving 593,297,904 B.

**The timed Release binary reproduced all 1,152 unstripped responses byte-for-byte** at 16,384 rows
and 256-token blocks. The separate key-free run verified each cold 32K prompt echo and the complete
response digest `60277c52e14e…` against the blinded predecessor (12,288 rows, 64-token blocks).
That gate scored 469 exact answers vs vLLM 475/467/477, difference −0.347 percentage points, paired
one-sided 95% lower bound −1.389 above the −2.0 margin. This establishes non-inferiority within the
specified margin, not superiority. Neither the speed nor the answer result covers mixed CPU/GPU service.

### Dec 17–18: failed answer gates

At 12,288 rows, the original automatic Hopper TP2 arithmetic (`1bd314fd3ecd…`) took
3.913 s cold and 4.053 s TTFT. The E4M3 indexer (`640b3ba6f0c0…`) took 3.897 s and
4.036 s. Both passed 32 CUDA replays; the latter also passed 94 paired checks.
**Neither passed the blinded answer gates.** Small replays cannot transfer answer quality.

### Earlier controls

At 4,096 rows `b136fe90f` took 7.20–7.25 s. `c39fafd07` and `0fecf3e1e` reached 4.372 and 4.343 s
but failed the numerical gate. At 12,288 rows `df0162638480…` reached 3.913 s with compensated HC;
47/47 short TP2 checks passed but blinded answers failed (27/72 vs 31/72).

## Arithmetic

Prefill arithmetic is a typed per-role, per-topology policy. `kernels/deepseek4/DeepSeekV4PrefillArithmetic.h`
holds the pure selection rules that both the selector sites and the prefix-key resolver call; kernels never
infer a member from hardware or capacity alone. Each role's member enters the prefix key, and an ordered TP
roster hashes one unanimous value or `mixed-v2:` plus the per-participant values in roster order (device
ordinals never enter the bytes). Changing a member makes old keys miss; unaffected families keep their key
bytes. Covered by `V2_Integration_PrefixCacheDeepSeekV4PrefillArithmeticFamily` and the DeepSeek-V4 cases in
the prefix-cache unit suites.

An `sm_90` target requires CUDA ≥ 13 and CUTLASS ≥ 3.6 at configure time. It builds the decoded sparse
path and `sm_90a` objects (`cuda_deepseek4_hopper_output`: split output, split ingress, FP8 indexer,
grouped BF16 post). Builds without an `sm_90` target omit these objects and reject DeepSeek-V4 on
capability 9.0 devices. Non-Hopper devices keep the original FP32 members. An invalid binding fails
admission; there is no runtime switch between forms.

Historical Dec 18 Hopper TP2 fields (counted main prefill, local intermediate shard). **Do not infer
current physical operand widths from these names.** See the resident arithmetic changes below.

| Prefix key field | Member | Arithmetic |
|---|---|---|
| `deepseek4_prefill_query_arithmetic` | `counted-hopper-ingress-bf16-rn-hc-bf16-rn-whole-k-fp32-v4` | All dense ingress roles: FP32 activations round once to BF16 (RNE); HC's FP32 mix weights round once; one FP32 accumulator over ascending K64 stages. |
| `deepseek4_prefill_output_arithmetic` | `counted-hopper-output-bf16-rn-whole-k-fp32-v4` | Wo_A/Wo_B pair before the TP sum, same rounding rule (Wo_B's input rounds after Wo_A publishes FP32). |
| `deepseek4_prefill_router_arithmetic` | `counted-hopper-tp-mma-router-bf16-rn-whole-k-fp32-v1` | Live normalized activations round once to BF16 into a 32 MiB/card bank; BF16 weights, ascending K16, FP32 accumulation. Top-6 IDs may change; score transform, bias, hash, ties and normalization are unchanged. |
| `deepseek4_shared_diagnostic` (retained key spelling) | `fp8-prefill-n64-decode-n8-k128-v2` | Prepared FP8 shared triplet for prefill and decode. |
| `deepseek4_prefill_routed_arithmetic` | `counted-hopper-tp-mxfp4-grouped-bf16-wgmma-ordered-f32-v1` | Grouped BF16 WGMMA with ordered FP32 route fold. Routed decode is unchanged. |
| `deepseek4_prefill_indexer_arithmetic` | `e4m3-hadamard-query-key-bf16-ue8-k128-v2` | Hadamard queries and keys round to BF16 then E4M3 with one power-of-two scale per head. The 132-byte keys also serve decode. |
| `deepseek4_prefill_sparse_arithmetic` | `counted-hopper-tp-compressed-rn-bf16-qp-ordered-f32-v1` | Decoded compressed KV rounded to BF16 for QK/PV, ordered FP32 accumulation. Other rows use `sparse-three-term-qp-ordered-f32-v1`. |

Other families: standalone counted single-participant Hopper uses `counted-hopper-bf16-fixed-k64-fp64-*-v2`
(FP64 `m16n8k8` fixed-K tiles rounded once to FP32); the serial colocated-CPU ticket uses
`original-fp32-colocated-cpu-family-v2`; the base-FFN prepared chain `prepared-general-family-v2`; the exact
verifier `exact-verifier-native-triplet-family-v2`; non-Hopper `original-fp32-family-v2`. The router BF16
member and split ingress/output members are not selected by standalone, hosted, base-FFN, tape, verifier,
draft, decode, non-Hopper or no-CUTLASS families.

Known identity gaps: no builder field identifies a draft-only configuration, so draft lanes are covered only by
the main-lane contract (draft rows are never archived); a mixed-SM TP roster is hashed, not rejected; weight
kind is fixed at archive scope (archive names carry the model file-set identity), not in the fields; native
cross-family restore on H100 versus non-Hopper hardware has not been run.

### Cohort admission

`MoEOverlayLocalCapacityPlanner` selects one family before pricing the shared weight triplet and
routed workspace. Grouped execution requires no retained verifier, local CUDA TP with native Hopper shards,
1,024 local routed and shared columns, H4096, HC4, top-6 of 256 experts, supported index geometry
and all original source encodings in `DeepSeekV4GroupedRoutedSource.h`. The compensated HC mixer
(`grouped_hopper_bf16_compensated_k8_v1`) accumulates high×high, high×residual and residual×high
per K16, folding eight FP32 partials in order. Other placements use the original shared weights,
exact-Q8 routed arithmetic and ordered mixer. There is no independent tuning override or retry.

### Resident arithmetic changes

The grouped family versions `deepseek4_prefill_routed_arithmetic` as a unit. The ordered roster now
emits `counted-hopper-tp-q-e4m3-k128-sparse-bf16-hc-bf16-mxfp4-e4m3-down-bf16-ordered-f32-fused-wo-interior-ffn-native-bf16-sum-terminal-fp32-v2`
for the grouped member. Exact-only rosters still omit that field. The loader retains original BF16 decode
weights and separately charges K128-scaled E4M3 main and index query planes. Normalized BF16
projections reuse a weight panel across two 64-row groups. Compressed attention with 32 local heads
uses transposed BF16 queries. The interior residual and fused Wo/FFN sums use BF16; these are native
counted SUMs of already packed values, not conversions of FP32 buffers. Embedding, terminal sums
and decode retain the original precision.

The routed post quantizes each token once, then uses a stable inverse permutation to fan it out to
six experts. A ticket covers up to three 64-row tiles. MXFP4 blocks with nonzero magnitudes require
E8M0 bytes 117–128 for exact expansion into scaled E4M3. Other consumers retain the native MXFP4
contract. Down publishes BF16; the ordered FP32 fold reads those words. These changes are **not**
byte-equivalent to the Dec 18 arithmetic.

## Chunk size

Set `--prefill-max-bucket-size` and `--moe-overlay-prefill-segment-rows` together. Check both
admitted values in `/stats`; a request is not proof of actual geometry. Wider chunks cost VRAM.
The default cap stays 512 (`src/v2/utils/PrefillGraphBucketDefaults.h`).

## Kernel architecture and limits

On eligible Hopper shards a cooperative grid reads the prior FFN publication, runs
ingress, reuses its 110 KiB shared slab for attention, retires raw KV and runs both
Wo stages before the original TP sum. Empty chunks submit no compute. Even one row
has 98,304 mixer `float4` loads vs 264 × 256 resident threads on H100.

- Grouped: windows retain K16/term order. Interior HCA and CSA use transposed BF16
  queries at 32 heads, otherwise FP32 heads and decoded K16, with packed BF16 sums.
  Standalone terminal layers use FP32 queries and sums. The surviving Wo node retires
  Q before head reuse. CSA scores E4M3 queries in bounded two-warpgroup passes.
- Exact: eligible mapped shards retain the FP32 residual and sum. Selected attention
  uses MXFP4 keys, transposed integer MMA and the original ordered FP32 head fold.
  Wo maps bound each group to physical rows, not an M64-rounded allocation.

Fold215: peers publish live GPU slots. The root assigns tiles by GPU slot ordinal;
CPU-only chunks use protocol CTAs. After tickets and participant-ordered reduction,
the next HC write weights GPU slots, folds with preweighted CPU slots, broadcasts
and adds the shared sum. The
separate head grid performs this last write for every live row before selection,
mixing and normalization. No query copy. CUDA replays **not run**: separate grid
probes check submission shapes; full graphs check bytes, epochs and dirty tails.
Eight linked SM90a pre-sums: 127–128 registers/thread, ≤560,128 B text, zero
stack/local. The peer payload uses 39 registers, the return grid 73.

The historical ingress and post grids did not include all attention and projection work.
Counting those two owners does not prove only two compute grids executed.
A separate instrumented build **before** the Down change recorded 43 ordered pairs per GPU per chunk
and decode step: 301 pairs on TP2, 1,978 on each mixed run (static and dynamic). These are actual
owner grids, not graph nodes or total launches. The grouped post needs 200,704 B dynamic shared
memory per CTA. No kernel may spill or use local memory.

For device-local K1024 Down, the decode post stages six routes per pair of CTA barriers, retaining
16 ordered FP32 partials per column. It skips a grid join only when there are no separate Down tiles.
The CUDA panel replay exercises top-k 2/6/7/13, including partial and repeated panels.

Cards are capped at 400 W. Attribution uses events and isolated changes, not hardware counters.

CSA stripes only when all ranks read rank-major IDs. It assigns complete 64-row groups per rank. With
peer push, the grid exchanges only 512 IDs per assigned row through retired query
storage on the original communicator. Ranks compute the ragged suffix locally.

## Ordered FFN HC mixer delivery

On original-weight owners, `hc_ffn_fn` (K = 16,384, N = 24) keeps the FP32 arithmetic of `originalBlockDot`: 256 ascending-K chains, one FFMA.FTZ per term from +0, then the original
128/64/32 pairing, shuffle tree. `CUDAResidentPositionMajorFloatingTile.cuh` delivers it position-major:
thread t holds chain t of every cell of a row pass in registers, and the tree folds 24 cells per round through
the 24 KiB `ResidentProjectionScratch` member. Exact, inline and paired-shared posts (255 registers) use 4-row
passes with lookahead 2 (8-row passes spill); shared-FP8 and grouped BF16 posts use 8 rows, lookahead 1. The exact
owners' mixer loop drops from 376 instructions (64 FFMA, 64 LDS, 2 BAR) per step to 160 (64 FFMA), zero spills.
Floating-tile replay passed on H100. This path is not used by the compensated mixer.

## Routed MXFP4 power-of-two fold

Most issue slots of the wide MXFP4 routed body (`CUDAResidentRoutedImmaMXFP4Wide.cuh`) go to its exact K32
fold `fadd(total, mul.rn(mul.rn(as, ws), float(d)))` (static SASS). An MXFP4 scale ws is +0 or a power of two, so
while `as·ws` is normal and finite `__fmaf_rn(mul.rn(as, float(d)), ws, total)` rounds the same exact sum with
the same flush policy with one FMUL fewer. Each warp proves the domain per staged K128 chunk (E8M0 byte
0 or 26–223, activation scale +0 or in [2^-24, 65504]); other chunks keep the canonical fold, so bytes never
depend on the choice. Per IMMA, Gate/Up drops from 28.4 to 24.4 instructions and paired-shared
Down 31.5 to ~24.5, zero spills. `PackedPrefillRoutedMXFP4ShapeReplay` adds an edge-exponent copy mixing
both forms; passed on H100. This is not the grouped BF16 owner.

## Historical controls

An earlier `grouped-fp8` member failed the TP2 paired gate (mixer off 1/47, mixer on 6/47) and was removed.

Earlier exact-owner changes through `175f087bc` regressed a repeated-token synthetic TP2 benchmark by
1.07%. On `14befeff9`, the twice-rounded indexer alone passed 47/47; shared FP8 alone and with that
indexer passed 42/47; grouped BF16 alone passed 45/47. These combinations are no longer selectable.

## Open work

- Mixed root weighting still runs separately. Fuse it, account for the head grid,
  count launches and time both phases on both topologies.
- Recheck dynamic vs static service including migration and retirement costs on the final optimized build.
  See the [mixed example and correctness results](DEEPSEEK_V4.md).
