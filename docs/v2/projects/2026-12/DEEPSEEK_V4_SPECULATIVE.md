# DeepSeek-V4 speculative decoding

Two drafters exist for DeepSeek-V4. They are separate methods, and neither is ever read as the other.

| | DSpark | Learned NextN |
|---|---|---|
| Checkpoint | Vision-Exp, `mtp.0`–`mtp.2` (`dspark_*` config keys) | V4-Flash, `mtp.0` with `e_proj` and `h_proj` |
| Input from the target | Mean residual streams after layers 40, 41 and 42 | Full residual streams after the last layer |
| One transaction | One forward proposes the whole block | One forward per proposal, each fed by the one before |
| Confidence for the adaptive depth | Learned head | Log-odds of the drafter's own top token |
| Shared with the target | Token embedding and output head | Token embedding and output head |

The published `UD-Q8_K_XL` GGUF of Vision-Exp contains the target only. Export a drafter once, as below.

## Placement support

`src/v2/models/ModelCapabilities.h` holds one record per method (`dspark`, `nextn`).

| Placement | DSpark | NextN |
|---|---|---|
| One CPU participant | Admitted | Admitted |
| One CUDA participant | Implemented, not admitted: tiny models pass on one H100 | Implemented, not admitted: tiny models pass on one H100 |
| One local CUDA tensor-parallel domain | Implemented, not admitted: no output with published weights yet | Implemented, not admitted: published weights generate text, not compared with ordinary decode |
| That domain with one CPU expert shard per GPU (2 CUDA + 2 CPU) | Implemented, not admitted: never run on a GPU | Implemented, not admitted: never run on a GPU |
| Other ExpertOverlay placements, such as one GPU with CPU experts | Not implemented | Not implemented |
| ROCm, pipeline parallelism, more than one request | Not implemented | Not implemented |

An embedded drafter is used automatically where its method is admitted. Elsewhere the target runs without it and
one warning says why. `--mtp`, `--mtp-model FILE` or an enabled configuration makes the same reason a startup
error. `--no-mtp` turns speculation off and loads no drafter weight.

`llaminar2 plan` and automatic placement read the same descriptor. Each candidate placement resolves the drafter for
itself and charges its memory; the ranking still compares the target's own speed. With `--mtp`, placements that cannot
run the drafter are left out of the search. The saved plan keeps the request, so `serve --config` resolves it again.

CUDA loads the drafter from the mapped model file, so `--no-mmap` rules it out there.

### What fits on two H100 NVL cards

Largest prefill chunk in rows that the planner admits, with 95,320 MiB free per card, fixed depth 3 and no prefix cache.
Each card holds the whole drafter: 10.1 GiB for DSpark, 3.4 GiB for NextN. No GPU run has confirmed these figures.

| Context | Vision-Exp | with DSpark | V4-Flash | with NextN |
|---|---|---|---|---|
| 32,768 | 16,384 | 4,096 | 16,384 | 8,192 |
| 262,144 | 16,384 | 3,072 | 16,384 | 8,192 |
| 1,048,576 | 8,192 | does not fit | 8,192 | 8,192 |

The chunk is set with `--prefill-max-bucket-size` and `--moe-overlay-prefill-segment-rows`; without them it is 512, and
DSpark then fits up to a context of 524,288. Ask for 8,192 by that number: when a requested maximum does not fit, the
planner falls back to its standard sizes, of which 4,096 is the largest. Smaller chunks make a long prompt slower, which belongs to the price of DSpark
on two cards.

## Export

```bash
# Standalone drafter, used with --mtp-model
python3 scripts/deepseek4/export_drafter_gguf.py --source HF_DIR --target TARGET-00001-of-N.gguf --external drafter.gguf
# Target with the drafter packed inside
python3 scripts/deepseek4/export_drafter_gguf.py --source HF_DIR --target TARGET-00001-of-N.gguf --embed OUT_DIR
```

A packed drafter is a second GGUF directory in the same file: every key and tensor name carries the prefix
`drafter.`, and the target's own directory does not change. An external file replaces an embedded drafter as a
whole; the two are never mixed. Both carry a manifest with the method, the borrowed target tensors, the source
revision and a digest of sampled embedding and head rows. The exporter and the loader compare that digest with the
target, so a drafter from another checkpoint with equal shapes is rejected.

Weights keep their exact values by default (FP4 experts as MXFP4, FP8 matrices as BF16). `--dense q8_0` quantizes
the FP8 matrices. The CUDA programs require that form, because their device-counted context append exists for Q8_0
only.

## Tensor parallelism

Each member holds the whole drafter, all target banks and whole vocabulary tables, so proposals, depth and acceptance
need no collective. The target verifies K + 1 rows on its shards: every member contributes its attention heads and
expert columns, and the two sums per layer use the FP32 rank order of ordinary decode. A sharded layer completes its
residual in the next layer's ingress, or in the head for the last layer. DSpark observes it there.

`RankOrchestrator` runs all members at once, because their captured parents meet in those sums. It then compares
tokens, counts and frontiers, and any difference is fatal. A speculative service keeps the exact Q8 arithmetic: the
grouped BF16 prefill of two H100s writes index keys that the verifier cannot read. Vision-Exp without speculation does
use grouped BF16 there, so its text can differ although neither is wrong. For a byte comparison run the control with
`LLAMINAR_DSV4_EXACT_ROUTED_PREFILL=1`; for speed compare with the ordinary default. The experts must stay in place
(`--moe-residency-maintenance off`).

**With CPU experts** the host has to arm the expert service before each target forward, so the request cannot run as one
captured loop. Each member instead runs one transaction per device ticket:

1. A captured proposal selects the width of the next target forward.
2. The host reads that width and the request counters, checks them (`DeepSeekV4SpeculativeTicket.h`), arms the CPU
   ranks and launches the retained forward of that width.
3. The captured commit follows on the same stream. It accepts, publishes and already proposes the next transaction, so
   there is one ticket per transaction and not one per token.

The CPU ranks serve one row as ordinary decode and more rows as a grouped verifier. They own no drafter and no plan of
it, only the widest row count (`RankExecutionPlan::speculative_target_rows`).

## Transaction

1. The drafter proposes up to K tokens from committed state only. Proposal keys live in separate storage.
2. The target evaluates the anchor and the proposals in one grouped forward of K + 1 rows. Its new cache records
   stay pending.
3. Each row is accepted, corrected or sampled under the request's law. Draws are keyed by position and purpose, never
   by how many were made before.
4. The accepted rows are published to the target banks and the drafter context, and only then does the frontier
   move. The rejected suffix is never written.

There is no serial verifier replay. A correction or bonus becomes the next anchor and is emitted once.

The adaptive depth (`--mtp-depth-policy dynamic`, the default) takes the K with the most expected progress per cost.
It stops at the first proposal that does not improve the ratio. A search over the whole block would let a proposal's
value decide whether it is tested, which changes the sampled distribution. Costs are a fixed table in
`DeepSeekV4SpeculativePrice.h`, never a startup measurement, so repeating a seeded request repeats its text. **The CPU
table is provisional.** CUDA has no table yet, so planning asks for `--mtp-depth-policy fixed` there.

A streamed response is published in windows of at most 16 tokens. A window that cannot hold another whole transaction
ends early, so a seeded request gives the same text with and without `stream`. Only the request's own limit shortens a
transaction.

NextN pairs the residual at position p with the token at p + 1. The last committed residual is therefore carried
until its token is known, and prefix-cache endpoints store it with the context ring.

Sampling on the CPU supports the ordinary sampler's complete law, including penalties. The CUDA program supports
greedy and top-k (up to 256) with top-p, without penalties.

## Tiny fixtures

The byte-equivalence tests use generated checkpoints: one target, both drafters, and one recorded prompt. The
drafters are authored to follow the target's greedy continuation with one wrong link, which gives fully accepted,
partly accepted and corrected transactions. One script rebuilds all files and checks them byte for byte:

```bash
scripts/deepseek4/make_drafter_fixtures.sh REF LLAMA_CPP DIR
cmake ... -DLLAMINAR_DSV4_DRAFTER_FIXTURE_DIRECTORY=DIR
```

`REF` holds the `config.json`, `generation_config.json` and tokenizer files of DeepSeek-V4-Flash, `LLAMA_CPP` is
llama.cpp at `15fcfc7357f8de73671d39e7d8c594e1beb3052d`, and the weights are draws of Torch 2.15.0+cpu.

| Files | Use |
|---|---|
| `target.gguf`, `dspark.gguf`, `nextn.gguf`, `packed-*/` | Q8_0 target with external and packed drafters, on the CPU |
| `dspark-q8.gguf`, `nextn-q8.gguf` | CUDA: Q8_0 drafters that follow CUDA serial decode, which leaves the CPU's at the eleventh token |
| `bf16/` | The same with BF16 matrices, the storage of the published Vision-Exp target |
| `public/` | Packed targets for the public test, laid out like the directories of published weights |

`python/reference/deepseek4_nextn.py` is the independent PyTorch reference of the NextN method.

## Evidence

The CPU results are from one NUMA node (32 cores, AVX-512).

Published weights, greedy, 48 tokens after "Binary search on a sorted array works by", adaptive depth:

| Target and drafter | Output with and without `--no-mtp` | Transactions | Proposals accepted |
|---|---|---|---|
| V4-Flash `60d8d707` with its embedded NextN layer | Identical | 20 | 28 of 28 |
| Vision-Exp UD-Q8_K_XL with its embedded DSpark stages | Identical | 22 | 26 of 26 |

That is one easy prompt per model, without a rejection. It is no estimate of the usual acceptance rate.

`V2_Integration_DeepSeekV4RealDrafterCPU_*` on the same weights at `152a4c8b7`: cold, fully cached and partly cached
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

### GPU runs, December 22

All on H100 NVL cards with Q8_0 drafters, fixed depth 3 unless noted. No run has qualified a placement.

- **One card, tiny models (`73cae250c` without its prefill-chunk fix):** 9 of 9 `V2_Integration_CUDA_DeepSeekV4Speculation_*` cases passed.
  Fixed and adaptive greedy output, and the sampled program restricted to one token, equal serial decode for both drafters.
- **Two cards, V4-Flash with NextN (`73cae250c`):** 96 readable tokens in 30 transactions, 65 of 90 proposals
  accepted. The same request with `--no-mtp` was not run, so equality with ordinary decode is unproven.
- **Two cards, Vision-Exp with DSpark:** no output yet. The verifier rejected the target's BF16 shared experts. It now
  evaluates BF16, FP16 and FP32 shared experts with the arithmetic of serial decode. The kernel replay of BF16 and FP32
  passed on an H100 at a small shape (`V2_Integration_CUDA_DeepSeekV4PackedPrefillPostAttentionReplay`); no model has run it.
- **Compute nodes:** the retained verifier widths are branches of one native SWITCH, of which one runs. A width has 606 nodes,
  the NextN draft 48 and its context append 20, against the limit of 1024 per graph scope.
- Pinning host memory failed during the two-card runs, so they give no load or first-token times.

Compiled, not yet run on a GPU: `V2_Integration_CUDA_DeepSeekV4DSparkParentReplay` (every loop iteration selects its own
verifier width), `V2_Integration_CUDA_DeepSeekV4ExactVerifierPublishedSharedReplay` (BF16, FP16 and FP32 shared experts at
the published two-card shape) and the `ShortPrefillChunk` and `NarrowPrefillChunks` cases of the tiny models.

Open: speed against `--no-mtp`, the CPU cost table, equality on two GPUs, the mixed placement, and one grid for the first half
of a verifier layer. Ordinary decode runs one persistent grid before the attention sum and one after it. The verifier has the
second one, but before the sum it launches ingress, key packing, compression, index selection, attention and output
separately: 6 launches on a window layer, 8 on a ratio-128 layer and 14 on a ratio-4 layer.
