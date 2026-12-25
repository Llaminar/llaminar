# DeepSeek-V4 CUDA prefill

Current state of DeepSeek-V4 prefill on CUDA, mainly the two-H100 NVL dense TP2 lane. Model and topology
support: [`DEEPSEEK_V4.md`](DEEPSEEK_V4.md). Numerical evidence: [`DEEPSEEK_V4_ACCURACY.md`](DEEPSEEK_V4_ACCURACY.md).

## Current target

The [independent cold 32K roofline](DEEPSEEK_V4_ROOFLINE.md) requires **≤482.027 ms**
at 90%. **Current: 1,809.5 ms, 23.97% of burst and 31.19% of sustained rates** (Dec 25, core
`e5e17b96fe20`, code `c9c220acb`; mean of two exclusive services, 1,806.4 / 1,812.6 ms).
Stripe227 took 2,000.0 ms. The last step moved the two window-only layers from the scalar
FP32 reader to the transposed tensor-core reader:

| Exclusive Release, two services each | Before | After |
|---|---:|---:|
| Engine prefill | 1,835.9 ms | 1,809.5 ms |
| TTFT | 1,864.8 ms | 1,839.0 ms |
| Ordinary decode per token | 4.608 ms | 4.607 ms |

The sums associate differently, so output bits change. One pass of the frozen 1,152-answer
panel scored 469 (earlier baseline 469; vLLM 475/467/477): difference −0.347 points, one-sided
95% lower bound −1.360 above the −2.0 margin; 919 texts equal the baseline's. Not superiority,
and not a test of mixed CPU/GPU service. The prefix identity advanced to v3 after that run;
it changes keys only. `CountedTransposedWindowReplay` checks the reader against an FP64 host
reference (relative error 0.0019, limit 0.01).

Largest phases of the pre-attention grid before this step, one instrumented run, ms per prefill:
sparse attention 279, Wo 217, query and index heads 143, normalized projections 112, HC write,
mixer and read 110, shortlist scoring 84.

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
emits `counted-hopper-tp-q-e4m3-k128-sparse-bf16-hc-bf16-mxfp4-e4m3-down-bf16-ordered-f32-fused-wo-interior-ffn-native-bf16-sum-terminal-fp32-window-transposed-v3`
for the grouped member. Exact-only rosters still omit that field. The loader retains original BF16 decode
weights and separately charges K128-scaled E4M3 main and index query planes. Normalized BF16
projections reuse a weight panel across two 64-row groups. Interior residuals, FFN sums and
split Wo sums use packed BF16. Native Wo sums, embedding, terminal sums and decode retain FP32
edges. The collective consumes the producer's layout without converting it.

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

Hopper dense TP joins the prior FFN write, ingress, attention, raw KV retirement
and both Wo stages before the sum. Empty chunks submit no compute.

- Grouped: interior split Wo uses transposed BF16 queries at 32 heads in window,
  HCA and CSA layers. Other compressed layers read FP32 heads and decoded K16;
  other windows retain K16/term order. Wo retires Q before head reuse.
- Exact: FP32 residual and sum. The fixed split BF16 reader uses two CTAs per
  SM, transposed integer MMA and an ordered FP32 head fold. Wo maps bound each
  group to physical rows, not an M64-rounded allocation.
- Geometry222: variable heads share the normalized/query projection loop. The
  original MXFP4 query finish does RoPE and K32 butterflies in registers, then
  parks each lane's cross-plane operands in the retired slab. One rolled loop
  replaces five width specializations. The scorer uses the admitted tile and
  first competitive position. General weights share the loop with HC and size
  their grid from live pack work. Device-linked entries use one CTA per SM;
  `ptxas` warns of WGMMA serialization around external calls.
- Native Wo retains the FP32 attention image. Separate pipelined Q8 and direct
  Wo-A readers fit the 704 KiB limit; Wo-B borrows IQ tables by reference.
  Grouped CSA scores E4M3 queries locally on aligned storage; radix selection
  starts at the unshifted base. Post sizing is independent of Wo precision.

Portable218: on non-Hopper dense TP, one grid owns HC through the FP32 Wo
partial. It shares K32 scratch across projections and reads compact keys directly.
SM80 stages all three Q terms after the key rows; SM86/89/121 keep Q in registers.
`PortablePreSumReplay` requires a non-Hopper ordinal zero. The SM90 pair is
unqualified: capability 9.0 selects split arithmetic, not this grid.
SM80/86/89/90/121: 247/241/241/255/254 registers, no spills, ≤911,616 B text
against a 917,504 B limit. One CTA per SM is a performance risk.

Fold215: peers send live GPU slots. After tickets and participant-ordered reduction,
the next HC write weights GPU slots, folds with preweighted CPU slots, broadcasts
and adds the shared sum. The head grid owns the last write before selection.
CPU-only chunks use protocol CTAs. Eight linked SM90a pre-sums: 127–128 registers,
≤560,128 B text, zero stack/local.

[Stripe227](DEEPSEEK_V4.md#stripe227-h100-tp2-execution-audit-dec-21): each GPU
issued 86 pre-sums and 86 posts over two 16K chunks, none on full prefix restore.
Grouped post uses 200,704 B dynamic shared per CTA.

Cards are capped at 400 W. Attribution uses events and isolated changes, not hardware counters.

Local217: joined E4M3 CSA skips index Q-B until position 2,051. Peer push exchanges
512 IDs per assigned row through retired queries only when all ranks can read IDs
and a complete M64 group fits per rank. The tail stays local. Without that channel,
each rank scores its own shortlist inside the grid. No separate gather or route-ID
counter. At 2 × 16K rows, 21 CSA layers issue 339,200 index projection tile-rows per
rank with peer push, 645,120 without. Extra work earns no roofline credit.

## Ordered FFN HC mixer delivery

`CUDAResidentPositionMajorFloatingTile.cuh` keeps `hc_ffn_fn` (K16384, N24) in 256
ascending-K FFMA.FTZ chains with the original 128/64/32 reduction and shuffle tree.
Exact, inline and paired-shared posts use four-row passes with lookahead two; shared-FP8
and grouped BF16 posts use eight rows, lookahead one. The exact mixer loop dropped
from 376 to 160 instructions per step, zero spills. Floating-tile replay passed on H100.
This path is not used by the compensated mixer.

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

Removed variants: `grouped-fp8` failed the TP2 paired gate (mixer off 1/47, on 6/47).
On `14befeff9` the twice-rounded indexer passed 47/47; shared FP8 alone and with
that indexer passed 42/47; grouped BF16 alone passed 45/47.

## Open work

- Replay the variable-width readers, mixed weighting and head grid. Measure
  actual launches and time both phases on both topologies.
- Recheck dynamic vs static service including migration and retirement costs on the final optimized build.
  See the [mixed example and correctness results](DEEPSEEK_V4.md).
