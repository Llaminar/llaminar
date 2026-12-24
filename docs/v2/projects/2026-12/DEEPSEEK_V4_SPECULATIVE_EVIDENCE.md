# DeepSeek-V4 speculative decoding: evidence

Tests and measurements behind [`DEEPSEEK_V4_SPECULATIVE.md`](DEEPSEEK_V4_SPECULATIVE.md), which describes the methods, their
placements and the file formats.

## Correctness on the CPU

The CPU results are from one NUMA node (32 cores, AVX-512).

Published weights with their embedded drafters: V4-Flash `60d8d707` with NextN, Vision-Exp UD-Q8_K_XL with DSpark. Greedy
`oneshot` gives the same 48 tokens with and without `--no-mtp`.

`V2_Integration_DeepSeekV4RealDrafterCPU_*` on these weights at `152a4c8b7`: cold, fully cached and partly cached
requests return the tokens and prompt logits of the target-only run, and a seeded top-4 request repeats itself after a
cache hit. Six requests of 24 tokens each, seven with a picture:

| Test | Transactions | Proposals accepted | Transactions with a rejection |
|---|---|---|---|
| `DSPARK_Text`, Vision-Exp | 70 | 74 of 82 | 8 |
| `DSPARK_Vision`, Vision-Exp with a picture | 103 | 63 of 76 | 13 |
| `NEXTN_Text`, V4-Flash | 78 | 64 of 76 | 10 |

`V2_Integration_DeepSeekV4FrozenVerifier_{DSPARK,NEXTN}` passed at `152a4c8b7` on the three histories of the accuracy
panel: for every width from one to three rows and every number of committed rows, the grouped logits over the whole
vocabulary and all committed banks equal serial decode bit for bit. Against CPU/FP32 PyTorch on the same GGUF, their
prompt-balanced prefill / decode KL is 0.0159 / 0.0129 nats for Vision-Exp and 0.0250 / 0.0206 for V4-Flash, with the
same top token on 9 of 10 rows each.

Tiny fixtures, both methods (`V2_Integration_DeepSeekV4CPUSpeculation_*`): grouped target logits and all committed
banks equal serial decode bit for bit at the same history, for every width from one to six rows and every number of
committed rows, across a wrap of the target and drafter windows; public generation equals ordinary decode; RAM and SSD
prefixes restore to cold results, and a prefix saved with one drafter is not used with the other or with none; planning,
admission and the prepared program charge and retire the drafter exactly. `V2_Integration_DeepSeekV4NextNReplay` and
`V2_Integration_DeepSeekV4DSparkVerificationReplay` are in `ProductionTestPreflight`.

`V2_Integration_DeepSeekV4CPUSpeculation_*_PublicServer` compares complete and streamed HTTP answers with ordinary
decoding: five output limits, a stop string, a seeded request and a request after a disconnect. `*_PublicServerImages`
does the same with pictures: another picture of the same size, text after a picture and the first picture again. The grouped
comparison also runs on the BF16 target for both methods, and the picture test for DSpark.

The `RealDrafter` checks also run on the tiny `public/` targets within seconds: `V2_Integration_DeepSeekV4TinyDrafter_cpu_*`
passes. For the GPU placements there are `V2_Integration_CUDA_DeepSeekV4{Real,Tiny}Drafter_{cuda,cuda_tp2,cuda_tp2_cpu2}_*`. They
fail until `ModelCapabilities.h` admits the placement. The mixed cases skip the prefix requests.

Device-free, in `ProductionTestPreflight`: `V2_Integration_DeepSeekV4SpeculativeDomainReplay` (members run together and
must agree) and `V2_Integration_DeepSeekV4SpeculativeTicketReplay` (every accepted and rejected ticket sequence).

## Cost of a transaction on the CPU

Time of all stages of one transaction at each fixed depth, December 23: Release build of `09b47316b`, 32 cores of one Xeon Gold 6530, one
greedy request of 192 tokens per run and no other job of this project beside it. Six real layers, which cover every layer type, were
measured and scaled to the 43 layers of the target. Of two runs the faster counts, stage by stage. These are not times of whole models.

| Proposals verified | Vision-Exp with DSpark | in ordinary tokens | V4-Flash with NextN | in ordinary tokens |
|---:|---:|---:|---:|---:|
| none, speculation off | 103 ms | 1 | 79 ms | 1 |
| 0 (drafted, then declined) | 136 ms | 1.31 | 100 ms | 1.27 |
| 1 | 148 ms | 1.43 | 113 ms | 1.43 |
| 2 | 167 ms | 1.61 | 145 ms | 1.83 |
| 3 | 182 ms | 1.76 | 165 ms | 2.09 |
| 4 | 217 ms | 2.10 | 199 ms | 2.52 |
| 5 | 231 ms | 2.23 | 220 ms | 2.78 |

The two targets are not stored alike: Vision-Exp has BF16 attention and shared experts, V4-Flash has most of them in Q8_0. DSpark's whole
block costs about 21 ms once, a NextN proposal about 8 ms each. The step to four proposals, the fifth target row,
is the largest; the matrix kernels work in tiles of four rows, which probably explains it.

`DeepSeekV4SpeculativePrice.h` holds these costs relative to the transaction without a verified proposal. Beyond five proposals, which no
published drafter was measured with, it continues the straight line through the measured costs.

A simulation with these costs and invented confidences compared rules for the adaptive depth. Looking beyond the next proposal gained at most
2.1%, so the simple rule stays. Against the best fixed depth for each case, the adaptive one was between 0.3% slower and 16% faster for
DSpark, and between 7% slower and 17% faster for NextN, which has already paid for the proposal that it declines.

## GPU runs, December 24

Two H100 NVL cards, TP2, sources of `672586056` (DSpark) and `16330b4f9` (NextN) with the GPU placements switched on for the test, cards exclusive, CPU shared with other jobs.
**Both methods return the text of ordinary decode, but neither is clearly faster yet, so the placements stay off.**

Release server, Vision-Exp `UD-Q8_K_XL` with its BF16 drafter, seven prompts in three rounds, up to 1,024 greedy tokens, first round left out of the medians:

| Prompt | Off | DSpark, 5 proposals | Ratio |
|---|---:|---:|---:|
| Coding: game / parser / cache | 217.0 / 216.8 / 216.9 tok/s | 226.0 / 213.2 / 191.7 tok/s | 1.04 / 0.98 / 0.88 |
| General: code / explain / story / facts | 216.8 / 216.8 / 217.0 / 230.7 tok/s | 202.8 / 134.0 / 103.3 / 174.6 tok/s | 0.94 / 0.62 / 0.48 / 0.76 |
| **Median, coding** | **216.9 tok/s** | **213.2 tok/s** | 0.98 |
| **Median, general** | **216.9 tok/s** | **154.3 tok/s** | 0.71 |

All 21 texts equal those without a drafter. A transaction takes 20.5 ms and yields 3.4 tokens on average. Each card holds 12 GiB more than without a drafter
(82,985 → 95,025 MiB), because it still keeps whole drafter experts, of which it computes one half.

The same prompts and rounds with V4-Flash `UD-Q8_K_XL` and its own NextN weights in BF16, all rows from one session. All 63 texts equal those without a drafter:

| NextN proposals | Median, coding | Median, general | Time per transaction | Tokens per transaction | Memory per card |
|---:|---:|---:|---:|---:|---:|
| off | 216.7 tok/s | 216.8 tok/s | n/a | n/a | 82,985 MiB |
| 1 | 216.6 tok/s | 207.9 tok/s | 9.1 ms | 1.9 | 87,687 MiB |
| 2 | **227.3 tok/s** | 206.9 tok/s | 12.1 ms | 2.5 | 87,689 MiB |
| 3 | 206.0 tok/s | 175.5 tok/s | 15.0 ms | 2.7 | 87,693 MiB |

With Q8_0 drafter matrices and the sources of `672586056` the same three rows gave 172.4 / 165.5, 175.1 / 160.3 and 156.5 / 133.4 tok/s. Two changes made
the difference, by GPU clock readings of a diagnostic build with three proposals on one prompt:

| Part of a transaction | Before | After |
|---|---:|---:|
| Three draft steps: each now runs on the two decode grids, split over the cards (`42baa63f9`) | 5.84 ms | 1.86 ms |
| Update of the drafter's context: one warp per mixer output (`16330b4f9`) | 1.35 ms | 0.28 ms |
| Verifier with four rows, unchanged | 13.2 ms | 13.2 ms |

DSpark: GPU clock readings in a separate diagnostic build, one prompt of 128 tokens, five proposals:

| Part | Drafter whole on each card (Q8_0) | Drafter split over the cards (BF16) |
|---|---:|---:|
| Drafter | 7.23 ms | 2.86 ms |
| Verifier, first grid of all 43 layers, six rows | 9.70 ms | 9.74 ms |
| Verifier, second grid of all 43 layers, six rows | 6.67 ms | 6.67 ms |
| Target head | 1.09 ms | 1.09 ms |

Before the first grid computed all rows in one launch, it took 17.7 ms (`8c1f7f31d`). One, three and five proposals give the same text as ordinary decode in
these runs. On V4-Flash `UD-Q8_K_XL`, NextN with one, two and three proposals does too (one prompt of 128 tokens, sources of `6b2d72756`).

**A launch failure (Xid 43)** ended the first run of the split drafter at `0595d577e`. Each card had put its own half of the FFN output into its residual streams, so the
two cards drafted different tokens. `6038dc612` fixes that, and the runs above came after it. That this caused the failure is likely, not proven.

## GPU runs, December 23

Two H100 NVL cards, product sources of `c9dde6f16` with the GPU placements switched on for the test, Q8_0 drafters, fixed
depth 3 unless noted. **Speculation is correct on two cards but much slower than ordinary decode, so the placements stay off.**

Published weights, `V2_Integration_CUDA_DeepSeekV4RealDrafter_cuda_tp2_*` with the test of `49910dfb4`: cold, fully cached and partly
cached greedy requests return the tokens and prompt logits of the target-only run, and a seeded top-4 request repeats
itself after a cache hit. The target-only run uses the exact routed prefill, as speculation does. Each request has 24 tokens:

| Test | Requests | Transactions | Proposals accepted | Transactions with a rejection |
|---|---|---|---|---|
| `DSPARK_Text`, Vision-Exp | 6 | 64 | 78 of 180 | 44 |
| `DSPARK_Vision`, Vision-Exp with a picture | 7 | 77 | 87 of 222 | 60 |
| `NEXTN_Text`, V4-Flash | 6 | 70 | 72 of 196 | 56 |

Speed of the Release server, four prompts of 128 output tokens per row, mean; both `off` and `3` were run twice with equal results:

| Target and method | Proposals | Greedy | Top-k sampling | First token, greedy | Memory per card |
|---|---:|---:|---:|---:|---:|
| Vision-Exp | off | 128.6 tok/s | 119.8 tok/s | 0.20 s | 79.4 GiB |
| with DSpark | 1 | 16.9 tok/s | 15.9 tok/s | 1.12 s | 90.3 GiB |
| with DSpark | 3 | 22.0 tok/s | 19.7 tok/s | 0.69 s | 90.3 GiB |
| V4-Flash | off | 38.9 tok/s | 38.1 tok/s | 0.65 s | 76.6 GiB |
| with NextN | 1 | 27.8 tok/s | 27.7 tok/s | 0.82 s | 81.0 GiB |
| with NextN | 3 | 29.1 tok/s | 26.4 tok/s | 0.68 s | 81.0 GiB |

Another CPU job ran beside the DSpark row with one proposal; it was not repeated. In these runs NextN's greedy text equals ordinary
decode for all four prompts. DSpark's differs for all four. The likely reason is that `off` used the default prefill here, which computes
Vision-Exp differently from the exact one; these four prompts were not repeated with the exact prefill.

GPU clock readings between the stages of a separate diagnostic build show where a transaction with three proposals spends its time:

| Part | Vision-Exp with DSpark | V4-Flash with NextN |
|---|---:|---:|
| Verifier, first grid of all 43 layers | 72.8 ms | 38.3 ms |
| Verifier, second grid of all 43 layers | 35.8 ms | 39.2 ms |
| Proposals | 17.7 ms | 16.1 ms |
| One ordinary token, for comparison | 7.8 ms | 25.7 ms |

The verifier used the general projection tiles in these runs. Ordinary decode has faster ones for BF16 matrices and one row.

Tiny models: `VerifierPreSumReplay`, `DSparkParentReplay`, `DSparkCompactVerifierReplay`, `ExactVerifierPublishedSharedReplay` and
`PackedPrefillPostAttentionReplay` passed, as did all 13 one-card cases of `V2_Integration_CUDA_DeepSeekV4Speculation_*`.

**Two cards with two CPU ranks: failed.** No mixed run with a drafter has passed. In the last one, on tiny models at
`9eab0de7b`, both target-only controls passed, and both cases with a drafter (DSpark and NextN) ended with a driver fault (Xid 43). From reading the code, the verifier's second grid stopped the device on every route owned by a CPU expert.
`20fee58bb` lets it skip those routes. A device-free test covers the route rule; `V2_Integration_CUDA_DeepSeekV4MappedVerifierPostReplay`
covers the kernel and passed on one H100 at `cee5ebe92`. The mixed run itself has not been repeated, so the fix is not confirmed there.

**Changed after these runs, never run on a GPU:** `e6a17b881` and `4e1ac6610` give the verifier's BF16 projections in both grids a tile that
shares each weight read between up to four rows and needs no block join per step. An emulation of the tile on the CPU matches serial
decode's sum in all 81,144 cells, and the kernels compile for sm_80, 86, 89, 90, 120 and 121 without spills. The gain is unknown.
The correctness and speed results above do not cover these two commits.

## GPU runs, December 22

All on H100 NVL cards with Q8_0 drafters, fixed depth 3 unless noted. No run has qualified a placement.

- **One card, tiny models (`73cae250c` without its prefill-chunk fix):** 9 of 9 `V2_Integration_CUDA_DeepSeekV4Speculation_*` cases passed.
  Fixed and adaptive greedy output, and the sampled program restricted to one token, equal serial decode for both drafters.
- **Two cards, V4-Flash with NextN (`73cae250c`):** 96 readable tokens in 30 transactions, 65 of 90 proposals
  accepted. The same request with `--no-mtp` was not run, so equality with ordinary decode is unproven.
- **Two cards, Vision-Exp with DSpark:** no output yet. The verifier rejected the target's BF16 shared experts. It now
  evaluates BF16, FP16 and FP32 shared experts with the arithmetic of serial decode. The kernel replay of BF16 and FP32
  passed on an H100 at a small shape (`V2_Integration_CUDA_DeepSeekV4PackedPrefillPostAttentionReplay`); no model has run it.
- **Compute nodes:** the retained verifier widths are branches of one native SWITCH, of which one runs. A width had 606 nodes,
  the NextN draft 48 and its context append 20, against the limit of 1024 per graph scope.
- Pinning host memory failed during the two-card runs, so they give no load or first-token times.

Since then a verifier layer records two persistent grids on every CUDA placement, like ordinary decode. The one before the
attention sum (`deepSeekV4VerifierPreSum`) joins ingress, key packing, compression, index selection, attention and output
projection, which were 6 launches on a window layer, 8 on a ratio-128 layer and 14 on a ratio-4 layer. It compiles for
sm_80, 86, 89, 90, 120 and 121 without spills.

Open: whole-model speed against `--no-mtp` on the CPU. On GPUs a faster verifier and drafter, a cost table for the adaptive depth and the
mixed placement.
