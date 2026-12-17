# DeepSeek-V4 CUDA prefill

Current state of DeepSeek-V4 prefill on CUDA, mainly the two-H100 NVL dense TP2 lane. Model and topology
support: [`DEEPSEEK_V4.md`](DEEPSEEK_V4.md). Numerical evidence: [`DEEPSEEK_V4_ACCURACY.md`](DEEPSEEK_V4_ACCURACY.md).

## Target

Cold, uncached 32,768-token prefill on two H100 NVL with TP2 in **≤ 4.000 s**, with answer quality at
least that of the production vLLM deployment. The stretch comparator is 2.033 s: vLLM 0.34 prefill
on the same cards and IDs, zero hits, three one-token requests (2.108 / 2.027 / 2.033 s). Its native
safetensors checkpoint and timer boundaries differ from Llaminar's.

## Measured status

**Dec 17, Release `df0162638480…` (core SHA-256): 3.913 s median engine prefill.** Two H100 NVL,
explicit tensor-sharded NCCL TP2, FP32 reductions, `UD-Q8_K_XL`, MTP off, 1,048,576 context. Use the first
four switches below with `1`, `1`, `grouped-bf16`, `compensated`, respectively, and both row limits
at 12,288. This is opt-in. The 47 short TP2 checks passed. See the accuracy note for scope.

Fresh servers; same 32,768 prompt IDs and six output IDs, zero restored tokens. Each rank replayed
12,288 + 12,288 + 8,192 live rows. Exclusive A/X/A brackets (seconds), A = `14befeff9` with the
single-term mixer and otherwise the same profile and width, X = this build with compensated HC:

| A | X | A |
|---:|---:|---:|
| 4.009216 | 3.912819 | 4.001986 |
| 4.005515 | 3.925999 | 4.005651 |
| 4.011721 | 3.911934 | 4.007908 |

Median savings against the faster bracketing control: 2.23%. X median TTFT **4.058 s**, decode
0.116 s (A: 0.115 s). The 4,096-row X screen took 4.246 s. Wider chunks reduce admission headroom
from 8.15 to 1.32 GB/card; check both limits in `/stats`. The full improvement is not a kernel-only gain.

### Historical 4,096-row comparisons (same GPUs, topology and model)

| Configuration | 32K cold prefill | Build |
|---|---:|---|
| Default arithmetic (no diagnostic switches) | 7.20–7.25 s (three runs) | `b136fe90f`; later commits change only opt-in paths |
| Diagnostic profile: FP8 indexer, shared FP8, grouped BF16 routed prefill, BF16 HC mixer | **4.367–4.384 s, median 4.372 s** (five runs) | `c39fafd07` (tip `8072d29a8` has identical `src/`) |
| Same profile plus R4 K64 sparse attention | 4.343 s median of four (4.338–4.361 s) | `0fecf3e1e`, before HC quad and shared-panel publication |

Both diagnostic profiles fail the paired numerical gate (2/47 and 7/47 TP2 checks); see the accuracy note.
Those results do not describe the compensated profile.

Per-stage attribution of the diagnostic profile (without K64) on CUDA:0 from captured-graph events,
4,387.5 ms total, measured just before HC quad and shared-panel publication (which removed about 0.11 s):

| Stage | ms |
|---|---:|
| Post-attention (router, routed and shared experts, fold) | 2,306.2 |
| Attention and output (raw window 45.8, R4 763.2, R128 279.5) | 1,088.5 |
| Remaining dense GEMM (ingress) | 740.0 |
| TP reductions | 245.4 |
| Other captured | 7.5 |
| Outside the captured graphs | 108.4 |

Event timing adds about 15 ms. Both ranks replay overlapping graphs (4,392 / 4,397 ms); stages are not an
additive critical path. Halving every compute band would still leave about 2.43 s.

## Arithmetic

Prefill arithmetic is a typed per-role, per-topology policy. `kernels/deepseek4/DeepSeekV4PrefillArithmetic.h`
holds the pure selection rules that both the selector sites and the prefix-key resolver call; kernels never
infer a member from hardware or capacity alone. Each role's member enters the prefix key, and an ordered TP
roster hashes one unanimous value or `mixed-v2:` plus the per-participant values in roster order (device
ordinals never enter the bytes). Changing a member makes old keys miss; unaffected families keep their key
bytes. Covered by `V2_Integration_PrefixCacheDeepSeekV4PrefillArithmeticFamily` and the DeepSeek-V4 cases in
the prefix-cache unit suites.

Build capability: CUDA ≥ 13 with an `sm_90` target compiles the decoded sparse path; CUTLASS at or above the
project minimum additionally builds the `sm_90a` objects (`cuda_deepseek4_hopper_output`: split output, K64,
split ingress, FP8 indexer, grouped BF16 post). Without them, admission refuses DeepSeek-V4 on capability
9.0 devices (the Docker image until #96; see `DEEPSEEK_V4.md`). Non-Hopper devices keep the original FP32 members. An invalid binding
fails admission; there is no runtime switch between forms.

Roles on the default Hopper TP2 path (counted main prefill, local intermediate shard):

| Prefix key field | Member | Arithmetic |
|---|---|---|
| `deepseek4_prefill_query_arithmetic` | `counted-hopper-ingress-bf16-rn-hc-bf16-rn-whole-k-fp32-v4` | All dense ingress roles: FP32 activations round once to BF16 (RNE); HC's FP32 mix weights round once; one FP32 accumulator over ascending K64 stages. |
| `deepseek4_prefill_output_arithmetic` | `counted-hopper-output-bf16-rn-whole-k-fp32-v4` | Wo_A/Wo_B pair before the TP sum, same rounding rule (Wo_B's input rounds after Wo_A publishes FP32). |
| `deepseek4_prefill_router_arithmetic` | `counted-hopper-tp-mma-router-bf16-rn-whole-k-fp32-v1` | Live normalized activations round once to BF16 into a 32 MiB/card bank; BF16 weights, ascending K16, FP32 accumulation. Top-6 IDs may change; score transform, bias, hash, ties and normalization are unchanged. |
| `deepseek4_prefill_shared_arithmetic` | fixed-K FP64 family | Shared expert unchanged by the TP members. |
| `deepseek4_prefill_routed_arithmetic` | `counted-hopper-tp-exact-q8-k32-routed-v1` | Routed experts: exact Q8 × MXFP4 integer blocks with the ordered FP32 `singleScaleBlock` fold. |
| `deepseek4_prefill_sparse_arithmetic` | `counted-hopper-tp-compressed-rn-bf16-qp-ordered-f32-v1` | Decoded compressed KV rounded to BF16 for QK/PV, ordered FP32 accumulation. Other rows use `sparse-three-term-qp-ordered-f32-v1`. |

Other families: standalone counted single-participant Hopper uses `counted-hopper-bf16-fixed-k64-fp64-*-v2`
(FP64 `m16n8k8` fixed-K tiles rounded once to FP32); the serial colocated-CPU ticket uses
`original-fp32-colocated-cpu-family-v2`; the base-FFN prepared chain `prepared-general-family-v2`; the exact
verifier `exact-verifier-native-triplet-family-v2`; non-Hopper `original-fp32-family-v2`. The router BF16
member and split ingress/output members are not selected by standalone, hosted, base-FFN, tape, verifier,
draft, decode, non-Hopper or no-CUTLASS families. TP banks at B4096: ingress 135,266,304 B/card, Wo
134,217,728 B/card; both nodes use 80 KiB dynamic shared memory per CTA.

Known identity gaps: no builder field identifies a draft-only configuration, so draft lanes are covered only by
the main-lane contract (draft rows are never archived); a mixed-SM TP roster is hashed, not rejected; weight
kind is fixed at archive scope (archive names carry the model file-set identity), not in the fields; native
cross-family restore on H100 versus non-Hopper hardware has not been run.

### Diagnostic switches

Process-fixed environment switches, read once in `config/DeepSeekV4FastArithmeticAdmission.h`; all default to
the arithmetic above and all participate in graph and prefix identity. Any of them with a CPU participant is
rejected (`fast arithmetic requires a GPU-only topology`).

| Variable | Values | Effect |
|---|---|---|
| `LLAMINAR_DSV4_FP8_INDEXER` | `0` (default), `1` | E4M3 WGMMA K128 indexer scorer (`e4m3-wgmma-k128-v1`) instead of the exact IMMA FP4 scorer. Rejected at admission unless the plan has a rank-local CUDA TP continuation. |
| `LLAMINAR_DSV4_DIAGNOSTIC_SHARED_FP8` | `0`, `1` | Shared expert in FP8 on Hopper, including decode. |
| `LLAMINAR_DSV4_DIAGNOSTIC_ROUTED_PREFILL` | `exact-q8` (default), `grouped-bf16` | Grouped routed prefill: BF16 WGMMA with ordered FP32 fold. Routed decode is unchanged. |
| `LLAMINAR_DSV4_DIAGNOSTIC_HC_MIXER_BF16` | `0`, `1`, `compensated` | Ordered FP32, single-term BF16 or three-product BF16. Both BF16 policies require `grouped-bf16` and shared FP8. |
| `LLAMINAR_DSV4_PREFILL_R4_K64` | `0`, `1` | K64 sparse attention on eligible fused R4 layers (not the standalone terminal layer); requires `LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES=4096` and `--moe-overlay-prefill-segment-rows 4096` without `--prefill-max-bucket-size`. Fixed physical 4,096-row geometry only. |

The historical 4.372 s profile uses mixer `1` (`grouped_hopper_bf16_k8_v1`). `compensated`
(`grouped_hopper_bf16_compensated_k8_v1`) accumulates high×high, high×residual and residual×high
per K16, folding eight FP32 partials in order. This changes arithmetic, not the default.

## Chunk size

Set `--prefill-max-bucket-size` and `--moe-overlay-prefill-segment-rows` together. Check both
admitted values in `/stats`; a request is not proof of actual geometry. Wider chunks cost VRAM.
The default cap stays 512 (`src/v2/utils/PrefillGraphBucketDefaults.h`).

## Kernel architecture and limits

Prefill uses the project's two persistent cooperative megakernels per layer (pre-attention and
post-attention with routed experts inside) around explicit attention/KV and collective stages; a per-op
prefill split is not pursued. Limits as used: one 256-thread cooperative block per SM by default, ≤ 255
registers, zero spills on every shipping target, static shared memory ≤ 49,152 B, dynamic shared memory up
to 227 KB on `sm_90`. Two blocks per SM need ≤ 128 registers; sparse attention uses that on `sm_90` only.
`src/v2/backends/GPUGraphComputeNodeBudget.h` limits each card and bucket to 376 recursive compute nodes;
the TP2 4,096-row prefill uses 296.

Hardware rates on these cards: BF16 about 440 TFLOP/s sustained under the 400 W cap (cuBLAS), INT8 tensor
669–894 TOP/s, FP64 DMMA 59 TFLOP/s, memory 3.6 TB/s, NVLink 263 GB/s. Hardware performance counters are
unavailable (`ERR_NVGPUCTRPERM`), so attribution is by events and knockouts. Tensor-issue lower bounds per
GPU for 32K at measured rates (Dec 10, two operations per multiply-add): 2.0 s with one BF16 term on the
1.15e14 dense multiply-adds, 1.8 s with one term in sparse attention too. These are bounds, not kernels.
Both TP participants compute the replicated ingress roles and score all 64 indexer heads for every row
(about 0.9 s per card at 32K on the Dec 10 build); row striping with an ID exchange could recover about half
and needs a new collective.

Findings that shaped the current kernels: the matrix instructions were fast but badly fed — the measured
gains came from staging, tiling, operand reuse and occupancy, not arithmetic changes. Measured dead ends:
exponent-add scaling in the routed fold, removing or batching the sparse kernel's joins, block-wide KV
gather, `ldmatrix` for QK and P operands, a compact key index, a dynamic shared-memory overlay for the Q
terms, and an issue-ahead L1 hint of the next compressed key tile.

## Ordered FFN HC mixer delivery

With the mixer switch off, `hc_ffn_fn` (K = 16,384, N = 24) keeps the FP32 arithmetic of `originalBlockDot`: 256 ascending-K chains, one FFMA.FTZ per term from +0, then the original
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

## Private candidates (host-local, not published)

Measured single-layer fixtures on one H100 (layer 20, TP0, 4,096 rows, whole post-attention megakernel);
exact against their controls, not TP2 or end-to-end results, and not additive:

- Packed MXFP4 GU and Down K1024 slabs, grouped FP8, HC mixer off: 6.442 → 5.793 ms (−10.1%).
- Ordered FP32 HC mixer in position-major form, same arithmetic: native M64 owner 8.414 → 7.946 ms;
  inside the packed slab owner 5.789 → 5.389 ms (−6.8%); production form above.
- Grouped FP8 routed prefill on TP2 failed the paired gate (mixer off 1/47, mixer on 6/47); the `grouped-fp8`
  member was removed.
- A flattened original K16 sparse attention owner was exact but 3–6% slower on R128 layers; rejected.

## Default policy for the merge

With no diagnostic switch set, H100 TP2 runs the published default: the original indexer scorer, shared
expert and exact-Q8 routed prefill, the ordered FP32 HC mixer, the original sparse recipe and FP32 TP
sums, together with the Hopper BF16-RN role families listed under Arithmetic. It is not an all-FP32
implementation and is not exact. `Test__PrefixCacheFingerprint.DeepSeekV4NoSwitchProcessSelectsPublishedTP2Policy`
pins that a no-switch process resolves to it.

The default reproduced `14befeff9` short and long banks. Earlier exact-owner changes through `175f087bc`
regressed a repeated-token synthetic TP2 benchmark by 1.07%; do not infer default gains from the opt-in
result. On `14befeff9`, indexer alone passed 47/47; shared FP8 alone and with the indexer passed 42/47;
grouped BF16 alone passed 45/47. Do not promote these diagnostics or restore grouped FP8 routed prefill.

## Open work

- The 2.033 s stretch comparator remains faster. Profile post and attention before further changes.
- Qualify any byte-changing step against both the paired gate and a cumulative accuracy budget for the tip,
  and establish independently graded answer quality against vLLM.
- K64 is not admitted on the ordinary bucket ladder (fixed 4,096 rows only).
- Expert movement between tiers has not shown payback in the prefill lane.
- Hosted (CUDA + CPU expert tier) prefill: CPU expert service dominates; admission counted clean model file
  cache as unavailable memory.
