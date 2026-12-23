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
fail until `ModelCapabilities.h` admits the placement, and none has run. The mixed cases skip the prefix requests.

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

Compiled, not yet run on a GPU: that grid with its replay against serial decode (`V2_Integration_CUDA_DeepSeekV4VerifierPreSumReplay`),
`V2_Integration_CUDA_DeepSeekV4DSparkParentReplay` (every loop iteration selects its own verifier width),
`V2_Integration_CUDA_DeepSeekV4ExactVerifierPublishedSharedReplay` (BF16, FP16 and FP32 shared experts at the published two-card
shape) and the `ShortPrefillChunk` and `NarrowPrefillChunks` cases of the tiny models.

Open: the speed of whole models against `--no-mtp` on every backend. On GPUs also a cost table for the adaptive depth, equality on two
cards and the mixed placement.
