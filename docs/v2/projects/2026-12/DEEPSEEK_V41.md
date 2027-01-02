# DeepSeek-V4.1-Flash: two megakernels per layer

Design for GGUF architecture `deepseek41`, target `2xCUDA + 2xCPU`. ROCm is out of scope for now, but shared
contracts stay backend neutral. **Status: one CPU participant runs one request through the production graph, shown with a tiny model and with the first 10 layers of the real weights. One CUDA card runs both, prefill and decode, with two grids per layer, and is open to users when it holds the whole model. One card may leave routed experts to the CPUs of its own and of other ranks. Two cards of one rank compute the dense layers together and share the experts that they hold, also with CPUs beside them. The complete model runs with 2 cards and 2 CPUs, agrees with the oracle and writes sensible text. Conversations continue from saved states on the cards.**

Authority: `inference/{model,kernel,engram}.py` of `deepseek-ai/DeepSeek-V4.1-Flash-1214`. Test model:
`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`, `Q8_0`. Oracle: `python/reference/deepseek41.py`.

## What is established

| Fact | Evidence |
|---|---|
| Our reading of the architecture is right at short context | The oracle runs all 40 layers of the original weights on a 25-token chat prompt: "The capital of France is" -> " Paris", then end of turn; mean NLL of the 7 answer tokens 0.096 |
| The shortlist works on real weights | 2,900 tokens: each of the 8 selecting layers takes 512 of 1,450 or 2,900 visible entries; mean NLL 0.89-1.55 in every 500-token span. The candidate filter needs more than 16,384 entries to exclude anything and is covered by the tiny model only |
| Prefill may stop early in layers 20-39 | Real weights, 2,900 tokens, rounding of stored state off: bounded against full recompute KL 4.6e-12, largest logit difference 1.1e-5. A suffix 127 rows too short: 1.4 |
| With rounding on, equivalent runs of the reference differ | Bounded, bounded plus 37 or 300 spare rows, and full: KL 2.0e-4 to 1.2e-3, logits up to 0.40, same top token. Batch-shape noise of 1e-7 flips E4M3/E2M1 steps. A KLD panel cannot resolve less than this against a reference with free summation order |
| The CPU primitives meet the byte rule | A complete tiny decoder over them: logits within 3e-6 of the reference, and identical bytes for every chunking, for decode, for bounded prefill followed by decode, and for 1, 3 and 8 threads |
| The production engine meets it too | The tiny model as a GGUF through loader, planner and executor: logits within 2e-4 of the reference; bounded prefill in chunks of 1 to 64 rows, decode, request order and 1, 3 or 8 threads give identical bytes for FP32, BF16 and Q8_0 dense weights. The release shapes of every dense projection give a row the same bytes alone and in a chunk |
| Real weights, first 10 layers, against the reference | With the engine's own inputs every stage of a prefill and one decode step closes to about 1e-6 or to values on a rounding boundary, for 17 and 1,600 tokens. No shortlist pick differs. End to end the engine is as far from 8-12 seeded runs of the reference as these are from each other (KL about 2e-2 to 5e-2) once the reference rounds expert activations to Q8 like every quantized expert of the engine |
| Two small arithmetic differences act in every layer | One FP32 chain over the mixer's 20,480 products is 20x less accurate than partial sums, and `base^-e` instead of `1 / base^e` shifts rotary angles by up to 0.015 rad at 1M tokens. The V4.1 primitives avoid both; the GPU kernels must too |
| The CUDA decode grids compute the CPU's rows | Tiny model, each of 61 rows from the CPU's own state, BF16 and Q8_0 dense weights: 59 and 60 rows agree in every stage to 1.2e-6; in the others one value falls to the other side of a rounding boundary. Release shapes: records, index scores, shortlists, mixer products, stream writes and routed experts have the CPU's bytes |
| The grids are right on the real weights, first 10 layers | One decoded row behind 17 and 1,600 prompt tokens, every stage from the card's own input: within 2.3e-7 of FP64, no other route or shortlist entry, 2 of 655,360 attention values on another rounding step. KL to seeded runs of the reference is close to that of the CPU engine |
| First decode step, not tuned | H100 NVL, 10 layers and head: 4.7 ms at a few hundred tokens, 5.5 ms at 1,500. Reading the 6.2 GB of weights once takes 1.6 ms |
| The place of an expert changes no byte | One card with `cpu:0`, `cpu:1` or both: tiny model with BF16, Q8_0 and acting SwiGLU limits, 1 or 3 of 6 experts on the card; real weights, first 10 layers, 200 or 20 of 384 on the card with both sockets. Logits equal the all-on-card run. Two cards with both CPUs, 383, 200 or 20 experts per layer on the cards: real weights, first 10 layers, same result. Layers with none or all of their experts on the cards beside other layers: tiny model only. Needs `--moe-residency-maintenance off` or `observe` |
| Two cards compute what one computes | Real weights, first 10 layers, all experts on the cards: every stage of 26 traced rows from the cards' own inputs within 6e-7 of FP64, no other route or shortlist entry. Everything but the partial sums has the same bytes on both cards, and another assignment of experts to cards gives the same logits. Seeded noise of 1e-7 in the engine moves the KL to the reference equally for one and two cards |
| The complete model computes what the oracle computes | 38 rows behind prompts of 17, 2,700 and 2,880 tokens, 216 of 384 experts per layer on the cards, n-gram table mapped from the file or spread over the RAM of both nodes, with equal logits: top token equal in 35, mean KL of decoded rows 2e-3 to 6e-3. The largest KL, 0.17 in one row with a flat distribution, lies inside the spread of oracle runs with seeded noise of 1e-7. Five prompts were answered sensibly and ended by themselves |
| Each rank holds what its plan says | Complete model, chunks of 2,048 rows: 262.7 GiB in the reading rank against 261.7 planned, 61.5 in the other one against 61.7, while loading too. The rest is the code of CUDA and NCCL for two cards. First 10 layers, 512 rows: 0.8 GiB above the plan. The 8 GiB that earlier runs held beyond it were heap copies of the dense weights; cards now read BF16 matrices and scattered experts straight from the file |
| Speed of the complete model | Release, 2 H100 NVL and 2 sockets, n-gram table in RAM, chunks of 2,048 rows, 224 of 384 experts per layer on the cards on average, experts chosen by the routing prior. Decode 16.3 to 18.0 ms per token. Prefill 320 ms for 300 tokens, 0.95 s for 1,600, 3.35 s for 8,000 (2,390 tokens/s), 12.4 s for 32,000 (2,590 tokens/s). Same logits as with every other placement and chunk size. Loading takes about 300 s |
| Everything fits without disk reads | Table below, from the GGUF directory |
| Engram cannot be served from the model volume (NFS) | 54-61K random reads/s. A 32K prompt needs 36 (docs prose) or 19 (C++) distinct pages per token after reuse, 48 without: about 1,500-3,000 tok/s |
| A node-local disk can serve it | 330-370K random reads/s over 96 GiB with other jobs running: about 9,000-17,000 tok/s. One token's 48 reads together: 0.13 ms mean. No gain from more queue depth, and 512 B reads are no faster than 4 KiB |
| V4's FP8 planes do not fit these weights | 21 sampled dense matrices plus `engram_kv`: 11-99% of 128x128 blocks are exact E4M3 with one power of two, 100% of 32x32 blocks |

## Model

40 layers, width 5120, 64 heads x 512 (MQA, K == V), query rank 1280, output 8 groups x 1024, 384 experts
(F = 2304), top-6, one shared expert, four residual streams. Differences that shape the kernels:

| | V4 | V4.1 |
|---|---|---|
| Compressed KV | every layer owns its own | four owners: 2, 8, 14 (ratio 2) and 20 (ratio 1); others read the latest |
| Shortlist | every CSA layer | computed at 2, 8, 14, 20, 24, 28, 32, 36; reused in between |
| Two-level selection | no | layer 20 keeps 2048 blocks of 8; layers 24-36 score only those |
| Compressor | overlapping, ratio 4 / 128, `ape` | disjoint, softmax gate at ratio 2, plain projection at ratio 1 |
| Hyper-connections | a sublayer uses its own `pre` | a mixer gives its own `post`/`comb` and the `pre` of the **next** sublayer |
| Compressed record | 584 B | 288 B: 512 x E2M1 + 32 E4M3 scales (blocks of 16, rotary channels included) |
| Window record | FP8 blocks of 64 + BF16 rotary | 528 B: E4M3 blocks of 32 over all 512 channels |
| Index key | Hadamard, 68 B or 132 B | 68 B, no Hadamard, 32 heads |
| Engram | none | 24 table rows per token before each of layers 1 and 14 |
| Removed | | per-head query norm, hash routing, output-head mixer, bidirectional image window |

Context-proportional state is 890 B/token: 0.87 GiB at 1M positions, per card (replicated).

## Placement

| GiB | Total | Per card (TP2) |
|---|---:|---:|
| Dense, sharded (`q_b`, `output_a/b`, shared expert, indexer `q_b`/`proj`, embedding, head) | 13.93 | 6.96 |
| Dense, replicated | 1.75 | 1.75 |
| Routed experts, 15,360 x 17.93 MiB | 268.95 | see below |
| Engram table, 768,022,850 rows x 272 B | 194.56 | host only |

A card has 93.58 GiB. Leaving 12 GiB for workspace and runtime admits 200 of 384 experts per layer on the GPUs;
8 GiB admits 216. Host need is then 323 or 312 GiB of the 352 GiB limit, **Engram included**. `PhysicalMemoryAuthority`
makes the real decision.

**Which experts.** The layers before the last KV source (0-19) get twice the experts of the later ones, about 298 and 150: they compute every
row of a prompt, the later ones only the rows that the last logits need. `max-experts-per-layer=N` in the tier of the cards gives the even
split back, when N is the average that this start can place: the log names it as `avg_tier0_cap` when a routing prior is used. On two
H100 NVL it is 224 with chunks of 2,048 rows and 230 to 232 with 512. A smaller N moves experts to host memory, a larger one leaves the split uneven. Inside a layer the experts with the lowest numbers go to the cards unless a routing prior ranks them:
`--moe-routing-prior docs/v2/projects/2026-12/deepseek-v4.1-flash-1214.moe-routing-prior.json`. This file holds the mean share of every expert over 25
texts (prose, documentation, chat and maths, 8 natural and 8 programming languages). `--moe-startup-seeding off` or leaving the file out restores
the order by number. No placement changes a byte of the logits.

**A prior from real requests.** `--moe-residency-maintenance observe` counts which experts the requests use; experts still never move, so `dynamic` is
refused. Without a tier `dynamic` has nothing to do; the start logs that and goes on. `--moe-routing-prior-export FILE --moe-routing-prior-domain NAME` writes the counts when the process ends, and with
`--moe-routing-prior-export-interval-seconds N` also between requests. Exports under other names add up in one file, and the next start takes it with
`--moe-routing-prior FILE`. With `--moe-startup-seeding pooled-weighted-mixture` the order is the weighted mean of the shares in all of them.

- The card that serves the experts counts in its placement table, inside the post grid. Nobody reads the counts while a request runs, and
  the tickets to the CPUs do not count again. The other card chooses the same routes and counts nothing.
- Prompt rows count like decoded ones, as for V4, but only rows that a layer computes: behind layer 20 these are the last rows of a prompt.
  Counts of different layers therefore have different sums; the order inside a layer does not depend on that.
- Without `observe` the grids have the same instructions as before. With it, a decode step on the first 10 layers takes 0.1% longer, which is
  less than two runs differ. The counters of the card exist in both modes; each rank keeps 5 MB of sums in host memory, outside the plan.
- First 10 layers, 3 texts, one and two cards with both CPUs: every exported count equals the number of rows whose grid chose that expert. A
  start with the exported file ranks the experts by exactly these shares. The tool behind the shipped file rounds shares to 1e-5; its
  file swaps 2 of 2,240 experts of nearly equal use.
- Complete model, 5 requests, one with 6,797 prompt tokens, n-gram table mapped from the file: the exports between the requests and the last one
  held exactly the computed rows, 8,487 in layers 0-19 and 1,500 in layer 39. The cards took 84.6% of these routes with the shipped prior;
  with the exported one they take 96.6% of the same routes. The start with it gave the same answers. Other requests will gain less.

| Complete model, chunks of 2,048 rows, ms | By number, even | Prior, even | Prior, 298 / 150 | Prior, 384 / 64 |
|---|---:|---:|---:|---:|
| Prompt of 300 tokens | 543 | 293 | 329 | 413 |
| 8,000 | 4,954 | 3,775 | 3,399 | 3,065 |
| 32,000 | 18,060 | 14,660 | 12,374 | 10,120 |
| Decode step behind 300 tokens | 24.4 | 21.5 | 22.0 | 22.9 |

These runs used the grids before their decode waves were tuned, and a prior from 16 of the texts. On the 9 others the cards then took 73.5% of
the routes in decode, against 58.7% by number: 55% for Japanese, where the prior does not help, and 88% for TypeScript. The indexer `q_b`/`proj` row counts as sharded here but will be replicated, as in V4, to
keep one fixed score order; that costs about 0.05 GiB per card.

Engram rows live in one host-owned immutable table. A CPU participant hashes (integer exact) and gathers its rows itself. **A card
hashes too**, so the sampled token never leaves it: one launch hashes the token with its three predecessors, publishes the 48 row ids
over the retained lookup lane of Qwen4 and keeps the token for later positions; a CPU worker copies the 48 rows, 13 KB; a second launch,
before layer 1, waits for them. Layer 14 finds its rows on the card. These two launches are the one exception to device residency. The
rows are decoded inside the pre grid. The token map (0.5 MB) is a constant of the card's arena. Prefill will gather a chunk ahead.
RAM is the default. Beside the experts no node of the target host holds the table, so its end may lie on the nodes of other ranks: the plan cuts
it so that all nodes keep the same free memory, each rank claims the part on its node, and the reading rank maps all parts as one range. The
plan of all ranks of a host, with 1.5 GiB per rank for the code and the runtimes that no plan contains, must also fit the memory limit of its control group; ranks with
separate limits are counted as if they shared one.

**Table on a local disk.** `--ngram-storage mmap` is an explicit mode, never entered automatically, and the NFS volume is not a supported source for it. It leaves the
rows in the file and reads them when a chunk or a token asks (`ImmutableRowFileReader`). Nothing is mapped any more; the option kept its name. A thread tries a row
without waiting, asks the kernel for its page when it is missing, goes on with the next ones and reads the missing row when 64 of them are on their
way. A prompt chunk is shared with three helper threads that sleep between chunks; a decoded token is read by the lookup thread alone. The rows pass through
the page cache, which the system can drop at any time, so the table needs no memory of the plan. A disk error or a cut file ends the request with the
name of the file. Sorting the rows and reading each page once was tried and is not faster: the page cache already reads a page once.

| One row of 272 bytes, 2,048 tokens together | From the disk | In the page cache |
|---|---:|---:|
| One thread, one row after the other | 66 us | 3 to 15 us through the 1,024 mapped windows of before |
| One thread that asks ahead | 3.3 us | 1.4 us |
| Four threads that ask ahead (this reader) | 1.5 to 2.0 us | 0.4 to 0.5 us |
| 32 threads that only read | 2.2 us | 0.3 us |

Two cards ask for the same rows at the same time, so a server sees about twice the work. Only the first chunk of a prompt waits for its rows: the card asks for those of a later chunk
while an earlier one computes. First 10 layers with all rows of the whole table, two cards and both CPUs, chunks of 2,048 rows, median of 7; these layers use 24 rows
per token instead of 48. The logits have the same bytes in all three columns.

| ms | From the disk | In the page cache | Table in RAM |
|---|---:|---:|---:|
| Prompt of 300 tokens | 79.6 | 69.7 | 70.4 |
| 1,600 | 322 | 265 | 265 |
| 8,000, varied text | 1,347 | 1,294 | 1,291 |
| Decode step behind 1,600 tokens | 4.75 | 4.73 | 4.81 |

Complete model, 48 rows per token, Release server with five prefix slots, median of 3 requests without reuse. The server streams tokens in groups of 16, so the first token was
timed with requests for one token. For the disk and the page cache the same group was subtracted from streamed answers of another start.

| | From the disk | In the page cache | Table in RAM |
|---|---:|---:|---:|
| First token, prompt of 330 tokens, three texts | 0.35 to 0.42 s | 0.34 to 0.40 s | 0.34 to 0.39 s |
| 1,630 tokens, two texts | 1.04 to 1.05 s | 0.97 to 0.99 s | 0.92 to 0.95 s |
| 8,083 tokens, varied text | 3.06 s | 2.95 s | 2.90 s |
| Decode per token, all six | 16.6 to 18.8 ms | 16.5 to 18.7 ms | 16.7 to 18.6 ms |

**First token of a stream.** The server asks the cards for 16 tokens at a time. These times were measured before a stream asked for its first token alone, so its
first text came 15 decode steps late. Now it comes at once, then groups of 16 as before. First 10 layers, old and new server asked in turns, 120 pairs of
130 tokens, greedy and sampled: first text 76 to 134 ms earlier, equal texts, no new graph captures, and +0.005 ms per token with a standard error of 0.03.
The machine was loaded. It was not measured on the complete model.

A prompt of 8,000 varied tokens reads 1.3 GiB. With the mapped windows it took 46 s from the disk and 14 s from the page cache. The server holds 131 GiB of host memory with the table on
the disk and 325 GiB with the table in RAM. Over NFS a row takes 17 us with the same reader, so a chunk waits longer for its rows than it computes.

**Host memory outside or above the plan.** One rank with two cards and its CPU (`cards=cuda:0,cuda:1` with `cpu:0`) plans the workspace of
its CPU experts twice: 1.19 GiB too much with chunks of 512 rows, 4.75 GiB with 2,048. The complete model may be refused there although
it fits; two ranks plan it once. `--no-mmap` is accepted, but the cards then copy their dense weights, 4.6 GiB for 10 layers, and no plan
contains these copies. Leave mapping on for this model.

**File cache of other models.** Admission counts the free memory of a node, its inactive file cache, and the clean active one without the mapped pages
and what the node keeps for itself: the low watermark of every zone, and the free pages of the lower zones that ordinary allocations may not use (`protection`), 1.0 GiB on
the first node here (`/proc/zoneinfo`; half of the active cache when that file cannot be read). Before, it counted half, and the table was refused after
another large model had been read. Measured on Linux 4.18 with 3 GiB free, 64 GiB inactive and 132 GiB active cache: a bound allocation of 157 GiB, 23 GiB more
than the old rule allowed, took no swap, and 102 GiB of the active cache went. Reclaiming costs about 0.1 s per GiB. The last 41 GiB below the new limit were
not touched. `--ngram-storage mmap` starts with less memory.

## The two grids

One layer is `pre grid -> TP sum -> post grid`, in prefill and in decode. Nothing else computes.

**Pre-attention grid.** In order, inside one cooperative launch:

1. Finish the previous FFN: weight and fold routed slots, add the shared expert, write the four streams.
2. Engram (layers 1, 14): dequantize rows, `engram_kv`, gate per stream, add into the streams.
3. Read: `x = norm(sum pre_ffn[i] * h[i])`, using the coefficients the previous mixer already published.
   Concurrently, the attention mixer: RMS, 20480 x 24 product, Sinkhorn. **No dependency between the two**,
   unlike V4, so the mixer no longer sits on the critical path to Q and KV.
4. `q_a`, norm, `q_b`, rotation; window KV with its E4M3 record.
5. By layer kind, one compile-time specialization each:

| Kind | Layers | Extra work |
|---|---|---|
| Window | 0, 1 | none |
| Source | 2, 8, 14, 20 | compressor, KV record, index key, score, shortlist; layer 20 also publishes candidate blocks |
| Select | 24, 28, 32, 36 | score inside the candidates, shortlist |
| Reuse | the other 30 | none: reads the published shortlist |

6. Sparse attention over window + shortlist, inverse rotation, E4M3 rounding of the output, `output_a`, `output_b` partial.

**Post-attention grid**, after the FP32 sum: stream write with `post`/`comb`; read with the **attention** mixer's
`pre`; FFN mixer (publishes `pre` for the next layer); router with text or image bias; top-6; routed and shared
experts; hosted dispatch to the CPU tier through the existing ExpertOverlay tickets.

**Two cards.** A card computes whole output groups of the attention with their heads, and half of the shared expert; `attn_output_b` and
`ffn_down_shexp` are cut along their inputs, so each card has an FP32 part of the sum. Mixers, compressor, index queries and scores are
computed by both. The sum has no launch of its own: a grid stores its part, and the slots of the routes that it computed, straight into the
memory of the other card (`PeerPushBank`), and the next grid there adds the two parts. Only live rows and real routes cross the link. The
bank protocol has one receive bank per card, so more than two cards are refused. Quantized matrices must be cut between blocks, or the
plan is refused with the name of the tensor; the released BF16 matrices have no blocks.

**Experts on CPUs.** One card, the logical root, serves the CPUs for both: it sends their rows and hands their outputs on to the other card.
That one records the same capture units without tickets. Once any layer has an expert on a CPU, every layer sends a packet to every CPU,
empty where it has no work, because both protocols count layers. A route that nobody serves, or a missing output, stops the grid, as its
slot would otherwise keep an older output. When another rank gives up, the grid ends without its outputs and the epoch is marked as failed.

KV, index keys, shortlist and candidate bitmap are arena roots with one writer and several reader layers. Capture
identity must include the writer layer. V4 has no such cross-layer edge.

### Bounded suffix in prefill

Behind layer 20 a query sees earlier positions only through the 128-row window. The last logits therefore need
`1 + 127 * (40 - L)` inputs of layer L > 20: 2,414 rows at layer 21, 128 at layer 39. Layer 20 still compresses and indexes every
row. At 32K tokens this leaves 679,510 of 1,310,720 layer-rows (**52%**), and the share falls towards 50%.

- Each chunk carries two device-owned extents, one for layers 0-19 and one that shrinks per layer behind 20.
  Grids are sized to the live extent; an empty suffix launches no compute grid.
- Raw rings of layers 21-39 are valid only at the end of the prompt. A prefix may be *resumed* only where its rings were saved, see "Prefix cache".
- All-position logits (KLD panel) disable it: every layer computes every row. They exist only for a prompt of one chunk (512 tokens by
  default); a longer prompt is refused, because the logits of earlier chunks are not kept. The panel then does not cover the shipped
  path, so a separate terminal-row comparison is a mandatory gate.

### Arithmetic rules

- Results must not depend on rows per chunk. Every sum feeding a stored record has one fixed order. The engine can
  then require bounded and full prefill to be **byte identical**, which the reference itself cannot reach.
- On CUDA a chunk computes BF16 dense products, attention logits and values on the tensor cores: each FP32 value is split into three BF16 pieces,
  and the parts are added in a fixed order. Rows per chunk change no byte. A decode step computes the dense products with FP32 instructions,
  which take 13-32% less time per grid for one row. **A BF16 dense row of decode may therefore differ from prefill, by less than 1e-6 of its
  largest value per product.** Routed experts, scores, FP32 and Q8_0 weights give equal bytes in both.
- **The vocabulary head comes from the shared code.** Since #161 a BF16 head with at least 16,384 outputs uses the tensor cores, in prefill and in decode. This
  changed the logits of V4.1, and nothing before them: with the old head the first 10 layers still give the earlier bytes. Against FP64, over 26
  rows with the same inputs, the largest error of a logit went from 2.4e-6 to 3.8e-4 and the root mean square error from 3.4e-7 to 5.2e-5, about 150
  times more, at logits up to 16. Over 8 rows the KL between both heads is 1e-9 to 2e-9, far below the noise of equivalent reference runs, and the top token
  was the same. The byte rules hold with it on the real weights: chunks of 64 to 2,048 rows, bounded prefill against single rows, continued
  prompts, repetition in another order, one card and two cards, 20 to 224 experts per layer on the cards, `observe` and `off`, and a row alone or
  beside 39 others in one head call. The tiny model never reaches this head, so only the tests with a slice of the real weights cover it.
- Exact score ties occur (all heads rectified to zero). Order: higher score, then lower position.
- Q8_0 matrices round activations to Q8. The dense projections and the shared expert use the dense rule of the CPU engines (codes from
  `127 / max`), the routed experts the expert contract. The two give different codes, so a kernel must not mix them.
- Floating matrices take FP32 activations: in the released file all dense projections and the shared experts (BF16) and the mixers (FP32).
  Routed experts (MXFP4) round theirs to Q8, by the project contract (`MoEProjectionNumericalContract`, the same on CPU, CUDA and ROCm).
  Stored KV, index keys and queries, and the attention output get the
  official rounding, as in the oracle. The official per-linear FP8 activation rounding is a separate, later comparison.

### Weight formats

All NativeQuantised and floating encodings go through the general program. On SM90, exact FP8 planes need a
**32x32** scale grid. V4's 128x128 packer refuses this file at load, and must not be relaxed to a lossy one.

## Chat and tool calls

Authority: `encoding/encoding.py` of the model repository. Golden texts: `scripts/deepseek41/make_chat_encoding_golden.py`.

- **Prompts come from a native encoder** (`DeepSeekV41ChatEncoding.h`), not from the template inside the GGUF. That template differs from the
  official encoder: 100.0 becomes 100 in schemas and arguments, text parts are joined by one line break instead of a blank line, and tool
  arguments that are no JSON object make it fail. The encoder also tells the tokenizer which control tokens it wrote, so `</think>` or
  `<｜DSML｜` in a file or a tool result stays text. 64 golden prompts have the official bytes and, with the real vocabulary, the official token IDs.
- **Tool calls** have a reader of their own (`DeepSeekV41ToolCallReader.h`, which holds the grammar): tag names begin with a space and the section is
  `<｜DSML｜ calls>` behind a blank line. What the official parser refuses is no call here either, with one difference: it refuses the whole
  answer, and we keep the good calls of the first section.
- **Nothing of an answer is lost.** Text between the calls, text behind them, a second section and a bad call beside a good one are returned as
  content, and the log names each with its error. A second section never runs, also when its calls are good. The model does not get these
  errors: a tool result needs a call that the client has seen, and the server keeps no state between requests.
- **Repair.** When an answer holds no good call, a rejected one goes back to the model with the error, at most twice. The model sees its own
  answer token for token. The client never sees the bad call, but the two paths differ in the text before it: a response has the reasoning and
  the content of the last attempt only; a stream has sent those of the earlier attempts already, so its message joins them.
- **Structure is recognized by token.** Only the token `</think>` ends the reasoning, and only a tag with the token `｜DSML｜` is a tool tag. The
  complete model writes both with ordinary tokens when it quotes them: in 24 of 24 answers about a file with a tool section. By spelling
  alone, a repeated section ran as a call and a written file ended at the first tag in it. The official parser does not know the tokens. Here a
  tag token inside a value shows that the parameter is not closed; neither this call nor what the value swallowed runs. A tag token outside
  of a section, or in a reasoning without an answer behind it, is a mistake too and starts the repair.
- `reasoning_effort` takes the OpenAI names or a number from 1 to 100. `minimal` and `low` mean 50, `medium`, `high` and `xhigh` 75, `max` 100, `none` turns
  thinking off.
- `developer` counts as `system`, its older name. Tools may have a `namespace`; the response then carries it beside `function`. `tool_choice` takes it
  beside or inside `function`, or as `space::name`. A bare name that fits several tools is refused with their names.
- `max_completion_tokens` is read as the newer name of `max_tokens`. `parallel_tool_calls: false` ends the answer with its first good call; the model is
  not told. When the output limit cuts a second call, `finish_reason` is `tool_calls`.
- Not implemented: images, `task` tokens, a thinking budget. `stop` and a `response_format` other than text are refused with HTTP 400.

## Prefix cache

**A prompt that continues a saved one gives the logits of the same prompt read from the start, byte for byte.**

- **A slot is one whole copy of the state behind a prompt:** the live rows of both pools (890 B per token), the 40 rings (2.6 MiB), the open compressor
  groups, the last tokens for the n-grams, and one row of logits. It lies in the arena of every participant that computes dense layers
  (`DSV41_PREFIX_SLOTS`), so the plan prices it. Copies run on the card, on the stream of the request, and move live rows only.
- **The place is the end of a prompt, never the end of an answer.** Decode computes BF16 dense rows with other instructions than prefill, so the state behind an
  answer is not the one that a full read gives. The next round reads the answer again, as prompt. A single new row runs as a prompt chunk, too.
- **A slot serves the prompts that begin with all of its tokens.** They are compared one by one; there is no hash (`PrefixSlotIndex`).
- **Which slot is given up:** an empty one, then an earlier state of a conversation that went on, then the conversation used longest ago. The choice depends on
  the requests only, so two cards agree without asking each other.
- **The system message is the one place inside a prompt that is saved**, when it has at least 2,048 tokens and there are three or more slots. The server names the token that
  ends it, `<｜User｜>`. The prompt is then read in two parts, and layers 21-39 compute up to 2,414 more rows at the border: the work of about 600 rows,
  once per system message. One slot keeps it, and only another system message takes its place.
- Options: `--prefix-cache-slots` (default 5; 0 is off, whatever else is set) and `--no-prefix-cache`. The storage tiers of the other models are refused: they find a prompt by its blocks and
  pass every entry through the host, and here no block can be resumed.
- **Cost:** 31 MiB per slot and card at 32,704 tokens, so 154 MiB for five. In the plan of `2xCUDA + 2xCPU` that is 224.0 instead of 224.4 experts per layer on
  the cards. Fewer slots take less. A saved prompt of 8,000 tokens is back after 0.5 ms, its logits read by the host included. Requests without reuse keep
  their bytes and, within noise, their speed.
- **Complete model, 31 rounds of three coding tasks, n-gram table in RAM.** Each round was asked as the next of its conversation and then with no saved state. Every answer
  had the same tokens as with the table on a local disk, in two other starts.

  | Task | Rounds | Prompt tokens | Reused | Seconds for the prompts, saved states | without | Seconds for the answers |
  |---|---:|---:|---:|---:|---:|---:|
  | Python | 11 | 103,533 | 90,197 | 8.9 | 41.8 | 54.0 |
  | C++ | 14 | 294,099 | 265,726 | 18.1 | 108.5 | 105.0 |
  | New file | 6 | 23,371 | 14,610 | 5.9 | 11.5 | 93.1 |

  So the prompts take 33 s instead of 162 s, and the three tasks 285 s instead of 414 s. The last round of the C++ task has its first token after 0.36 s instead of 10.3 s.
  With the table on a local disk the prompts take 34 s and 164 s.
- A second conversation behind a system message of 5,597 tokens took 1.4 s with its 64 new tokens, and 7.0 s when everything was read, both with the slower table reads of before. What saving the point costs
  the first conversation is an estimate (0.25 s), not a measurement.
- Limits: the slots end with the process, and a format without tools drops old reasoning, which changes the last token of the saved prompt.

## Reuse

| Shared as is | New |
|---|---|
| ExpertOverlay, tickets, residency, peer sums, grid visits, admission, MXFP4, tokenizer class, chat server | chat encoder, tool-call reader, config, schema, graph, banks and records, four pre kinds, single-pass HC order, candidate selection, Engram stage, bounded suffix, 32x32 planes, and the CUDA kernels with their HC, projection, router, expert and Wo tiles |

`deepseek41` gets its own `src/v2/models/deepseek41/`, with no inheritance from `DeepSeekV4Graph`, and its own CUDA kernels in
`src/v2/kernels/cuda/deepseek41/`. V4's tiles fix H = 4096, F = 1024 and E = 256 as constants; they stay as they are and are not
turned into templates.

## Order of work

Each step ends with its own proof; later steps do not start on a red one.

1. Oracle: long-context run (> 2,541 tokens) so the shortlist and the suffix act on real weights; freeze banks.
2. Config, schema, records, Engram hash and table: device-free tests against the oracle.
3. CPU graph on a layer slice, then the CPU expert tier. This is the second oracle for CUDA.
4. CUDA tiles for the V4.1 geometry in `kernels/cuda/deepseek41/`, replayed one by one against the CPU primitives.
5. Decode and prefill grids (four kinds + post) with the bounded suffix: done for one card.
6. Experts on CPUs beside one card, two cards, and mixed `2xCUDA + 2xCPU`, and the prefix cache on the cards: done.
7. Verification on the full model: KLD panel, terminal-row comparison, grid census (exactly 40 pre + 40 post per
   forward on each card), reset replay, zero spills, then Release timing against a measured roofline.

Not planned here: DSpark, image prompts, several requests per graph, ROCm. All fail admission with a message until built.

## Open

- Decode, serving card, ms per token behind 300 tokens (17.4 with the records on): pre grids 6.2, post grids 5.8, waiting for the CPU of its rank 2.8, then for
  the other rank 1.2, for the other card 0.5, start of the forward with the vocabulary head 0.9. `LLAMINAR_DEEPSEEK41_GRID_RECORDS=1` makes the decode
  grids record this; the timing test prints it. The dense products of the grids read their weights at about 2 TB/s, the n-gram
  projection at 2.7.
- The CPU's bare memory bandwidth is unmeasured.
