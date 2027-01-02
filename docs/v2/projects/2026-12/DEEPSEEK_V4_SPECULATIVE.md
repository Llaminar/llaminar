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
| One CUDA card | Refused: only tiny models have passed | Refused: only tiny models have passed |
| Two CUDA cards of one rank that share every layer | Admitted: text, committed state and logits equal ordinary decode, [1.85x as fast on code, 1.48x on other text](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md#gpu-runs-december-26); pictures need the BF16 drafter | Admitted: same equality, [1.70x as fast on code, 1.55x on other text](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md#gpu-runs-december-26) |
| Those two cards with one CPU expert shard each (2 CUDA + 2 CPU) | At present no command runs it: on GPUs the drafter needs a serving session, and a session with CPU experts does not draft ([#172](https://github.com/Llaminar/llaminar/issues/172)). Before that it was admitted with a fixed depth: [text requests equal ordinary decode](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md#gpu-runs-december-26); no speed measured, no pictures | Admitted with a fixed depth: same |
| Three or more CUDA cards | Refused: never run | Refused: never run |
| Other ExpertOverlay placements, such as one GPU with CPU experts | Not implemented | Not implemented |
| ROCm, pipeline parallelism, more than one request | Not implemented | Not implemented |

The [DSpark paper](https://arxiv.org/abs/2607.05147) also schedules verification across all active requests by load. That part
is not implemented: the depth is chosen for one request.

An embedded drafter is used automatically where its method is admitted and the automatic depth has a measured cost: on the
CPU, and on two Hopper cards with a BF16 drafter. Other admitted placements need `--mtp-depth-policy fixed`. Where the drafter is not used, the target runs without it and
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
the FP8 matrices. The CUDA programs take both forms; only BF16 can be split over two cards, which is faster.

## Tensor parallelism

Each member holds all target banks and whole vocabulary tables, so depth and acceptance need no collective. A Q8_0 drafter runs
whole on every member. Two members on Hopper cards split a drafter with BF16 matrices: each computes one half of the heads, of the
shared expert and of every routed expert on the two decode grids, and the layers sum the halves like the target. A NextN step is an ordinary decode row there and stores its key in the private ring. The target verifies K + 1 rows on its shards: every member contributes its attention heads and
expert columns, and the two sums per layer use the FP32 rank order of ordinary decode. A sharded layer completes its
residual in the next layer's ingress, or in the head for the last layer. DSpark observes it there.

`RankOrchestrator` runs all members at once, because their captured parents meet in those sums. It then compares
tokens, counts and frontiers, and any difference is fatal. A speculative service runs in the arithmetic family that
planning resolves for ordinary serving, so a request without speculation is its control and no setting selects another
family. Where that is grouped BF16 (Vision-Exp on two H100s), prefill writes E4M3 index keys and ordinary decode runs
its dataflow programs. The verifier rows are then ordinary decode rows at positions frontier + r on the committed attention state. Each of the
two grids of a layer computes all rows in one launch, with the results of serial decode. Before the first row a layer saves the
ring entry and the compressor carries that each row will replace, and after the decision one launch restores them for
the rows that the transaction does not commit (`DeepSeekV4VerifierUndo.h`). Everywhere else (exact Q8, for example
V4-Flash with Q8_0 shared experts, and every other card) the rows read tentative banks beside the committed ones and
the accepted prefix is published afterwards. The experts must stay in place.
Where each card holds a shard of every expert none can move, so speculation turns the default maintenance off itself. With CPU experts it needs
`--moe-residency-maintenance off`.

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
`DeepSeekV4SpeculativePrice.h`, never a startup measurement, so repeating a seeded request repeats its text. The CPU
table is [measured](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md#cost-of-a-transaction-on-the-cpu), and so is the one for
[two Hopper cards that share the drafter](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md#gpu-runs-december-26). Other CUDA placements
have no table, so planning asks for `--mtp-depth-policy fixed` there. NextN drafts at most two steps on that pair of cards.

On the CPU the first token comes straight from the prompt's logits and every later step publishes one transaction. CUDA
publishes windows of at most 16 tokens; one that cannot hold another whole transaction ends early. So a seeded request
gives the same text with and without `stream`, and only the request's own limit shortens a transaction.

NextN pairs the residual at position p with the token at p + 1. The last committed residual is therefore carried
until its token is known, and prefix-cache endpoints store it with the context ring.

Sampling on the CPU supports the ordinary sampler's complete law. The CUDA program supports greedy requests, and sampled
ones with top-p and a top-k of up to 256 or none, all with presence, frequency and repetition penalties. DRY is refused,
as in ordinary decode on GPUs. A request without sampling fields uses the model's own law: temperature 1 without top-k.

On CUDA both drafters propose their most likely token, also for sampled requests, and the target accepts it with its own
probability. The paper draws the proposals from the drafter's distribution. Both give exactly the target's law. An
offline comparison on 5,472 recorded DSpark rounds at temperature 1 estimated 3.17 tokens per round for drawn proposals
and 3.10 for the most likely ones, so the simpler method stays.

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

Tests, measurements and what is still open are in [`DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md`](DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md).
