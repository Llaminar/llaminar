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

## GPU runs, December 26

Two H100 NVL cards, TP2, `UD-Q8_K_XL` targets with their own BF16 drafters, sources as named. The sources enable CUDA speculation
since `bee8ea9f1`. The builds of earlier commits switched it on in `ModelCapabilities.h` and changed nothing else.

Release server, `ba257e8a0` (contains #133), automatic depth, cards exclusive, no compiler on the machine, seven prompts of 23 to 37 tokens in three rounds, first round left out
of the medians, greedy. All 42 texts equal those without a drafter:

| | Median, coding | Median, general | First token | Accepted of drafted | Memory per card |
|---|---:|---:|---:|---:|---:|
| Off, both models | 226 tok/s | 226 tok/s | 0.13 s | n/a | 82,981 MiB |
| DSpark, Vision-Exp | 419.2 tok/s (1.85x) | 334.2 tok/s (1.48x) | 0.10 s | 75% | 90,425 MiB |
| NextN, V4-Flash | 360.1 tok/s (1.59x) | 335.8 tok/s (1.48x) | 0.11 s | 76% | 86,367 MiB |
| vLLM 0.34 with DSpark, same session | 428.3 tok/s | 272.4 tok/s | 0.03 s | n/a | 92,109 MiB |

NextN misses the target of 1.5x on general prompts. #133 made ordinary decode 4% faster; before it (`db49d8c8a`) the factors were 1.90x / 1.56x for DSpark and 1.70x / 1.55x for NextN.
Coding is about level with vLLM, whose sessions varied between 402 and 428 tok/s. vLLM ran with five greedy proposals and without `enable_adaptive_verification`, which the
model card recommends; that form is not measured. Other requests, same build, coding / general in tok/s; the 24 long texts equal those without a drafter:

| | Vision-Exp, off | DSpark | V4-Flash, off | NextN | vLLM |
|---|---:|---:|---:|---:|---:|
| Temperature 1 | 214.8 / 215.0 | 405.1 / 333.1 | 214.7 / 214.9 | 351.8 / 315.3 | 409.3 / 253.0 |
| Temperature 1, top-p 0.95 | 206.4 / 204.9 | 404.6 / 326.5 | 208.0 / 206.4 | 350.5 / 308.4 | not run |
| Greedy, prompts of 10,000 to 12,000 tokens | 221.8 / 221.8 | 387.2 / 321.8 | 222.0 / 222.5 | 335.3 / 298.5 | not run |

Stage times at every fixed depth, `60e728664`, diagnostic build with a stage clock, one prompt of 128 tokens per model. They are the source of the CUDA table in
`DeepSeekV4SpeculativePrice.h`. All texts equal ordinary decode:

| Rows verified | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Verifier with DSpark | n/a | 6.00 ms | 6.93 ms | 8.04 ms | 9.38 ms | 10.34 ms |
| Verifier with NextN | 5.39 ms (one pass) | 5.97 ms | 6.92 ms | 8.01 ms | n/a | n/a |

The DSpark draft takes 0.77 ms for five proposals, a NextN step 0.25 ms. A simulation on recorded rounds finds no difference in speed beyond 0.3% between this table
and the one before it, and a third NextN step about 6% slower on general prompts.

**State and logits**, published weights, `1608bcd9e`, `V2_Integration_CUDA_DeepSeekV4RealDrafter_cuda_tp2_*`: an opt-in probe hashes the committed state and every
verifier row over the whole vocabulary on each card. At each compared position both equal ordinary decode byte for byte:

| Depth | 1 | 3 | 5 | automatic |
|---|---:|---:|---:|---:|
| Logit rows, DSpark / NextN | 198 / 197 | 194 / 190 | 190 / n/a | 192 / 193 |
| State positions, DSpark / NextN | 104 / 103 | 66 / 62 | 54 / n/a | 67 / 73 |

Rejections after every number of accepted proposals occur, as do complete rounds, a wrapped window, stop tokens inside a transaction and sampled frequencies within chance.

**PyTorch**, `ba257e8a0`: ordinary decode on two cards against CPU/FP32 PyTorch on the same `UD-Q8_K_XL` file, the three histories of the accuracy panel, whole vocabulary. The logits
of the verifier are those of ordinary decode, as shown above:

| | Mean KL, prefill | Mean KL, decode | Worst row | Same top token |
|---|---:|---:|---:|---:|
| Vision-Exp | 0.0080 nats | 0.0095 nats | 0.0258 | 9 of 10 |
| V4-Flash | 0.0157 nats | 0.0099 nats | 0.0319 | 10 of 10 |

**Public commands**, tiny models, `d669e5296`: `V2_Integration_CUDA_DeepSeekV4TinyPublic_*_cuda_tp2_*` holds `serve` (complete, streamed, stop string, seeded, after a
disconnect, after a restart, with pictures), `oneshot` and a server started from `plan` to ordinary decode. All 5 pass. These drafters have no measured cost, so the depth is fixed.

**Sampling without top-k**: one draw needs one block of the card. Its token and its accept or reject decision equal an independent host calculation in 23,040 cases of
a separate test program, and in `V2_Integration_CompleteVocabularySampling_CUDA` and `V2_Integration_CUDA_DeepSeekV4DSparkCompactVerifierReplay`, the latter also with
penalties. On one card, on synthetic rows, a draw takes 0.21 to 0.24 ms without top-p. With top-p 0.95 it takes 0.55 ms on a peaked row and 1.4 ms on a flat one. Requests
without sampling fields pass the tiny server test at depth 1 and 3 (`a60fb9dd7`): complete and streamed texts are the same.

**Penalties**, greedy, two cards, fixed depth 3, compared with ordinary decode. Tiny models accept no proposals on these prompts; published weights do:

| | Source | Equal texts | Texts changed by the penalty | Accepted of drafted |
|---|---|---:|---:|---:|
| Tiny DSpark and NextN, rewards for repetition | `a60fb9dd7` | 24 of 24 | 20 | 0 of 2,736 |
| Vision-Exp, DSpark | `b2f7a949c` | 8 of 8 | 4 | 682 of 1,166 |
| V4-Flash, NextN | `a60fb9dd7` | 8 of 8 | 3 | 577 of 1,224 |

**Published weights** with BF16 drafters, `ba257e8a0`: on two cards `serve`, `oneshot` and a server started from `plan` equal ordinary decode for both methods at automatic
depth, 1 and 3, and pictures through `serve` with DSpark at automatic depth and 3. Both drafters turn on without any option. Drafters in separate files give the same
texts, too. On two cards with two CPU ranks `serve` and the `*_Text` tests pass at fixed depth 1 and 3 and at 3; without options nothing is drafted there, and pictures are not tested.

**Complete gates**, `298dce322`: 16 of 1,164 unit tests fail, 14 known and two intermittent. `ProductionTestPreflight` without cards: 26 of 3,053 fail, none new. With cards: 805
of 824 pass; 12 failures need more cards or cards without peer access, and seven fail in the same cases on `master` (`19648df11`). 133 cases for other GPUs were not run.

## GPU runs, December 24

Two H100 NVL cards, TP2, GPU placements switched on for the test. These runs are superseded by those of December 26 and show where the speed came from. Texts equalled
ordinary decode throughout. Release medians for coding / general prompts were 216.9 / 216.9 tok/s without a drafter, 213.2 / 154.3 with DSpark at five proposals (`672586056`, 20.5 ms
per transaction) and at best 227.3 / 206.9 with NextN at two (`16330b4f9`, 12.1 ms). GPU clock readings of diagnostic builds, one prompt:

| Change | Before | After |
|---|---:|---:|
| NextN, three draft steps on the two decode grids, split over the cards (`42baa63f9`) | 5.84 ms | 1.86 ms |
| NextN, update of the drafter's context with one warp per mixer output (`16330b4f9`) | 1.35 ms | 0.28 ms |
| DSpark, drafter split over the cards (BF16) instead of whole on each (Q8_0) | 7.23 ms | 2.86 ms |
| DSpark verifier, first grid with all six rows in one launch (`8c1f7f31d` before) | 17.7 ms | 9.7 ms |

**A launch failure (Xid 43)** ended the first run of the split drafter at `0595d577e`. Each card had put its own half of the FFN output into its residual streams, so the
two cards drafted different tokens. `6038dc612` fixes that, and later runs were clean. That this caused the failure is likely, not proven.

### Published weights, public requests

`V2_Integration_CUDA_DeepSeekV4RealDrafter_*_Text` compares the tokens and the prompt logits, bit for bit, with a run of the target alone. Fixed depth 3, 24 tokens per
request, sources of `0497d2f66` (`b172d2f19` for the mixed placement with Q8_0 drafters):

| Placement and requests | DSpark on Vision-Exp `UD-Q8_K_XL` | NextN on V4-Flash |
|---|---|---|
| Two cards; cold, cached, partly cached, sampled | BF16 and Q8_0 drafter: equal | BF16 (`UD-Q8_K_XL`) and Q8_0 (Q8_0 target): equal |
| Two cards with two CPU ranks, at most 192 experts per layer on the cards; cold, repeated, sampled | BF16 and Q8_0 drafter: equal | BF16 and Q8_0: equal |
| Two cards with a picture | BF16: equal. Q8_0: refused, too little memory | No vision tower |

- **Fixed by `0497d2f66`:** on two cards, `UD-Q8_K_XL` targets had other prompt logits with a drafter than without: up to 0.27, KL up to 1.5e-4, same first token.
  With a drafter the last prefill layer summed its attention output in BF16 instead of FP32.
- **Pictures** run with the BF16 drafter at `14818b6b3`. With the Q8_0 drafter the plan refuses them at startup, because it now keeps 256 MiB per card free.
  On several ranks the target itself refuses pictures.

## GPU runs, December 23

Two H100 NVL cards, product sources of `c9dde6f16` with the GPU placements switched on, Q8_0 drafters, fixed depth 3 unless noted.
Speculation was correct, but still much slower than ordinary decode.

Published weights, `V2_Integration_CUDA_DeepSeekV4RealDrafter_cuda_tp2_*` with the test of `49910dfb4`: cold, fully cached and partly
cached greedy requests return the tokens and prompt logits of the target-only run, and a seeded top-4 request repeats
itself after a cache hit. The target-only run uses the exact routed prefill, as speculation does.

Tiny models: `VerifierPreSumReplay`, `DSparkParentReplay`, `DSparkCompactVerifierReplay`, `ExactVerifierPublishedSharedReplay` and
`PackedPrefillPostAttentionReplay` passed, as did all 13 one-card cases of `V2_Integration_CUDA_DeepSeekV4Speculation_*`.

**Two cards with two CPU ranks** ended with a driver fault (Xid 43) at `9eab0de7b`: the verifier's second grid stopped the device on every route owned by a
CPU expert. `20fee58bb` lets it skip those routes; `V2_Integration_CUDA_DeepSeekV4MappedVerifierPostReplay` covers it.

Open: whole-model speed against `--no-mtp` on the CPU.
