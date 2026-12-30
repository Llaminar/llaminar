# Continuous batching on a paged, tiered KV cache: design

**Written 2026-12-01 for PR #67.** This file replaces design revisions 1–5 and
the working drafts that had accumulated beside them. Those files are in git
history; their last commit is `b10bf9693`.

How to read it:

- It describes the finished system. It makes no claim about what is
  implemented. Status, owners and the work sequence are in the
  [plan](plan_continuous_batching_20261201.md).
- Every operator decision behind it is listed, with its date, in the
  [decision log](decisions_continuous_batching_20261201.md).
- Points that are not decided are collected in [§17](#17-open-decisions) and
  marked "(open)" where they appear.
- Code names are given as they exist at `b10bf9693` so readers can find things.
  They are not required names.
- To change the design, edit the text in place and add a line to the decision
  log. Do not append revision or amendment blocks.

The project maxims in `AGENTS.md` apply unchanged. This design repeats a maxim
only where it needs to say how the maxim applies here.

## 1. Goal

The operator's statement of the target:

> SGLang-like cache-aware serving, vLLM-like pooled block ownership, explicit
> resource pricing informed by TensorFold—and a retain/restore-first hierarchy
> across GPU, RAM and SSD.

| Phrase | What it means here |
|---|---|
| Cache-aware serving | One prefix index covers all KV in the instance. A request reuses the longest compatible prefix that already exists, whether it belongs to an idle entry or to a request that is still running, without copying it. What stays cached follows use and value. |
| Pooled block ownership | All KV lives in one pool of fixed-size pages per participant. Requests and cached prefixes hold references to pages. A page shared by several holders exists once. No request has a private full-context partition. |
| Explicit resource pricing | Every byte is admitted through `PhysicalMemoryAuthority` before serving starts. Capacity the machine cannot provide is refused at startup with the reason. It is never clamped silently and never discovered as an out-of-memory error during a response. |
| Retain/restore-first hierarchy | Under pressure, valuable state moves down a tier and is restored later. It is not recomputed, and a running request is never destroyed to make room. |

### 1.1 One system

PR #67 replaces the serving of requests. After it merges there is one serving
system. Every front end (`serve`, `oneshot`, the chat modes and `benchmark`)
runs requests through the same session, with one or many requests at a time,
on the same paged KV pool. A server that runs one request at a time uses the
same code as one that runs sixteen.

These are deleted in the same PR, each by the step that replaces it (§16):

- the ring KV caches, which give every request a full-context partition;
- prefix storage that keeps its own copies of KV (the RAM, device-hot and disk
  backends of today's prefix cache) and restores a hit by copying;
- `SerializedInferenceExecutor` and the scalar `prefill`/`decodeStep` request
  path;
- the fixed-cohort batch API (`prefillBatch`, `decodeStepBatch`).

### 1.2 Nothing is lost

Every case that works on develop works on the new system when the PR merges:

- front ends: HTTP chat completions (streaming and not, tools, reasoning,
  `/stats`), `oneshot`, single-shot and interactive chat, `benchmark`;
- backends: CPU (AVX2, AVX-512, NEON), CUDA, ROCm;
- model families in the tree: dense, hybrid (recurrent layers), routed experts
  (MoE), and Qwen4exp with its sparse attention;
- MTP on and off;
- topologies: one participant, tensor-parallel, pipeline-parallel, their
  compositions, ExpertOverlay tiers, more than one MPI rank and host;
- every KV codec a user can select (§6);
- prefix caching, including entries on disk that survive a restart (§7.6);
- sampling features, penalties, seeds and thinking budgets.

A case that develop refuses stays refused in the same way. No case moves to
"refused" in order to merge sooner.

### 1.3 Built as if from zero

The new system is shaped by this design, not by the wish to keep old code, old
callers or old tests working.

- What is preserved is observable behaviour: the API, and equal tokens and
  logits on supported cases under the same policy. That is the test oracle.
- Internal structure is not preserved: interfaces, code paths, layouts, and
  tests that assert an old layout.
- No configuration value selects between implementations.
- No production code exists only for a test, and no shim keeps a replaced
  caller compiling.

### 1.4 Out of scope

- Attention over pages that are not resident. A request's whole history must be
  on its execution device while it runs (§4.6).
- Transcoding KV between codecs (§6).
- Recomputing state as the answer to memory pressure.
- Changing pool or tier sizes while the server runs.
- Continuing a running request after a process restart.
- Reordering requests. Admission is first in, first out (§3).

## 2. The system on one page

```text
front ends: serve (HTTP), oneshot, chat, benchmark
   |  prepared request (immutable), response lease, cancel
   v
ServingSession          one per runner, owned by OrchestrationRunner
   |  running and waiting requests, FIFO queue, step order
   v
participant-local graphs <--- read and write pages ---> KV page pool
   |                                                    one per participant
   |  committed output                                     ^          |
   v                                                       |          | TransferEngine
response publications -> writers (SSE, JSON)          prefix index    v
                                                              RAM tier, disk tier
```

Each thing has one owner:

| Thing | Owner |
|---|---|
| Physical memory: admission, reservation, release | `PhysicalMemoryAuthority` (PMA) |
| Pages inside a pool: grants, references, retirement | The page pool, a suballocator owned by PMA. It has no byte budget of its own. |
| Running and waiting requests, their lifecycle, step order | `ServingSession`, owned by `OrchestrationRunner` |
| Which pages form a reusable prefix, and what stays cached | The prefix index |
| Moving bytes between GPU, RAM and disk, and the order of readers and writers around a move | `TransferEngine` |
| Disk space | The disk store, one per instance |
| On GPU: sampling, MTP verification, stop decisions, page tables, live lengths | The device |
| Response bytes until the client has them | The response lease |

Terms:

- **Participant:** one CPU NUMA endpoint or one GPU that executes a
  participant-local graph.
- **Running request:** one of the at most N requests that execute at the
  same time (§3). It has a small fixed record and no memory partition.
- **Page:** the KV of a fixed number of consecutive tokens. **Frame:** the
  storage in the pool that holds one page.
- **History:** the ordered list of pages of one request.
- **Prefix entry:** an index record that names an immutable run of pages
  starting at token zero.
- **Idle:** referenced by no running request.
- **Tier:** where KV can be: the participant's own memory (GPU memory for a
  GPU, RAM for a CPU), host RAM under a GPU, or disk.

## 3. Capacity and admission order

One number describes a server: how many requests run in parallel.

| Flag | Values | Default | Meaning |
|---|---|---|---|
| `--parallel` | integer N ≥ 1 | 1 | Requests that execute at the same time, including ones that are suspended (§8.6) |

- N is exact. If the system cannot provide it, startup fails. It is never
  reduced silently.
- Running requests share the pool; none has a partition of it. What each
  needs for itself is small and fixed: its sampler state, one row of logits
  and its response buffer. PMA prices that for N requests at startup, which is
  why N is a number and not "unlimited".
- A request beyond N waits, in arrival order.
- Waiting is bounded by a limit in the code, not by a flag. Besides the N
  running requests the server holds at most 32 that wait or whose response is
  still being delivered. Beyond that it answers HTTP 503. A waiting request
  holds an HTTP worker and its parsed prompt, so the limit cannot be absent.
  Develop accepts 32 requests including the one that runs.
- A request stops counting as running when it has finished generating, also
  while its client is still reading. A slow client therefore never holds one
  of the N.

A request has one of three outcomes when it arrives:

1. **Run:** it becomes one of the N running requests. The session holds its
   record, its response lease, the resources of its next step and a valid
   completion plan for all running requests (§9).
2. **Wait:** it takes a place in the queue and bounded storage for its input
   and response. It is promised no pages.
3. **Refuse:** the waiting limit is reached (HTTP 503), or the request can
   never run, for example because its prompt exceeds the context. The two
   reasons are reported differently.

**Admission is first in, first out.** Requests start in arrival order.
Cache hits, size and TTLs never reorder the queue. The request at
the head of the queue waits for as long as it cannot start; no later request
overtakes it. Fewer than N running requests alone does not mean the head
request can start: it also needs the pages of its first step and a valid
completion plan.

Cancellation names the response, not a position among the running requests.
It is idempotent, it works before the request runs and after its record was
reused, and it never frees storage by itself (§5.5).

Preparing a request (rendering, tokenising, merging defaults) uses an
immutable snapshot of model policy and changes no runner state. A request that
cannot be served is rejected, and the storage of one that can is acquired,
before its input is copied and before a streaming response reports success.

## 4. Memory, budgets and tiers

### 4.1 Everything is priced before serving starts

For each participant, PMA admits the complete bill of everything that is not
the pool: weights, activations, graphs, workspaces, recurrent, sampler and MTP
state, page metadata, communication buffers, tier staging, and the response
pool. Then it resolves the pool. Pool metadata that depends on the pool size is
part of the same calculation.

The pool, its metadata and all tier buffers are allocated before the first
request and before graph capture. Taking a page later allocates nothing and
rebinds nothing. Sizes do not change while the server runs.

No component keeps its own capacity arithmetic. The session, the pool and the
prefix index ask PMA or the pool; they do not subtract. Frames that become
free stay charged pool memory. They are not memory returned to the system.

### 4.2 Budgets

Each budget is the upper limit for **all** KV in its tier: the KV of running
requests and idle cached prefixes together.

| Flag | What it limits | Default |
|---|---|---|
| `--prefix-cache-vram-budget-mb` | The pool of a GPU participant | Everything left on the device after the rest of the bill |
| `--prefix-cache-ram-budget-mb` | The pool of a CPU participant; under a GPU participant, its RAM tier | 4096 MB, adapting (below) |
| `--prefix-cache-disk-budget-mb` | The disk tier | 32768 MB |

- RAM and disk always have a finite limit. Only the GPU default is "all that
  is left".
- A value given on the command line or in a config is exact. One that the
  machine cannot admit is refused at startup. It is not clamped.
- The RAM default adapts when no value is given. It starts at 4096 MB. If one
  request at the full context needs more, the pool of a CPU participant grows
  to that, as develop reserves a full context of KV for a request. If the
  machine can admit less than 4096 MB, the pool or RAM tier shrinks to what
  can be admitted. Startup reports the size it chose.
- Startup refuses, naming the flag, when not even one request at the full
  context fits in the memory the machine has.
- A budget is a limit on bytes, not a promise of usable payload: alignment and
  metadata come out of it. Startup reports the requested and the effective
  size of every tier.
- The VRAM and RAM budgets apply to each participant, as they do on develop.
  The disk budget applies to the disk store (§7.6), once for the whole
  server.

The flag names are historical. They now bound more than the prefix cache.

### 4.3 Tiers

`--prefix-cache-storage` names the tiers an instance uses:

| Value | Discrete GPU | Unified memory | CPU |
|---|---|---|---|
| `device` (default) | GPU only | GPU only | RAM only |
| `ram` | GPU + RAM | same as `device` | RAM only |
| `disk` | GPU + disk | GPU + disk | RAM + disk |
| `tiered` | GPU + RAM + disk | same as `disk` | RAM + disk |

- By default a GPU keeps its KV on the GPU and a CPU keeps it in RAM. Other
  tiers are opt-in.
- `--prefix-cache` and `--no-prefix-cache` switch prefix reuse on and off.
  `disabled` is not a storage value; passing it is refused with a pointer to
  `--no-prefix-cache`.
- With `--no-prefix-cache` no prefix is indexed or kept after its request ends.
  The pool still holds the KV of running requests, and the lower tiers can
  still hold suspended requests.
- The disk tier is in `--prefix-cache-disk-dir` (default
  `$HOME/.llaminar/kvcache`).
- A combination that cannot be provided is refused at startup with the reason.
  It never switches caching off or substitutes other tiers.

### 4.4 Moving between tiers

- KV moves down only under real pressure in the tier it is in. Free space in a
  lower tier is not a reason to move.
- Only the deficit moves, rounded up to whole pages or disk extents. A lower
  tier cascades into the next one only when it overflows itself. Content is
  discarded only from the lowest enabled tier.
- The destination is charged before the copy. The source is released only
  after the copy is preserved and every reader of the source has retired.
- A lower tier that already holds a valid, unchanged copy is not written
  again.
- Every copy belongs to one content version. A stale copy never replaces
  newer state, and content, checkpoint and terminal state move as one unit.
- Not everything passes through every tier. An idle prefix of low value can be
  dropped.
- Buffers needed for disk I/O are real, charged memory, also when the RAM tier
  is off.
- A move blocks only the work that depends on it. Other requests keep running.

### 4.5 Unified memory

Where CPU and GPU share one physical memory, there is one budget. GPU and CPU
allocations draw from the same PMA domain, a RAM tier would be a second copy
in the same memory and is omitted, and disk is the only lower tier.

This needs the physical memory domain to be observed, not guessed from a
device name. Where it cannot be observed, the configuration is reported as
unqualified; capacity is never admitted twice.

### 4.6 What one request needs

The whole history a request attends over, and the peak of its next step, must
fit on its execution device. Lower tiers hold state that is not being
executed. They do not extend the context a request can use.

## 5. Pages

### 5.1 What a page holds

A page covers a fixed number of consecutive tokens, the page size. Its frame
holds, for those
tokens, the keys and values of every attention layer that one participant owns
for one role, in the instance's codec (§6). A request therefore has one page
list per role, not one per layer.

- "The layers one participant owns" is all attention layers on a single
  participant, the participant's shard of each layer under tensor parallelism,
  and the stage's layer interval under pipeline parallelism.
- Roles are separate page classes: the main history and the shifted history of
  the MTP predictor. State that a model defines for itself and that grows with
  the context is a further section of the same page (§6.6).
- State that does not grow with the context is not paged. Recurrent state and
  other fixed-size model state are snapshots owned by the request. A
  participant with only recurrent layers has no pages.
- Frame size comes from the codec's native layout, never from an assumed
  element width.
- The last page of a history can be partly filled. Unwritten positions and
  padding cannot be read through any view.

Two settings give the token sizes. Both are existing flags.

| Setting | Flag | Default | What it controls |
|---|---|---|---|
| Page size | `--prefix-cache-block-size` | 64 | The unit of KV the pool hands out and shares, and the boundary at which a prefix hit can end. One block of the prefix index is one page. |
| Prefill chunk | `--prefill-max-bucket-size` | 512 | How many prompt tokens one request processes in a step before the other running requests get a turn (§8.1). |

- The chunk is a whole number of pages. A pair that does not align is refused
  at startup; work is never rounded up to fit.
- A larger chunk loads a long prompt faster and pauses the other running
  responses longer.
- The defaults are today's values of the two flags and stand until measured:
  16 against 64 for the page at equal useful capacity, and the chunk against
  the delay it causes to running responses, with a 2048-token long-prefill
  point.
- The values actually used are checked against the configured ones at run
  time.
- There is no separate page-size setting and no code-only chunk setting.

### 5.2 History and published views

A history is an append-only list of page references, a count of visible rows
and a content serial. A published view is a prefix of that list plus a row
count. Because history only grows, an older view stays valid when new tokens
are appended: nothing is copied per token. A new list is created only when a
history is truncated or diverges, and then only the tail page is copied.

Metadata is sized from what can exist at once (N × pages per request, plus
the views that readers can still hold), not from the number of tokens a server
will ever produce. When the metadata for a new view or reader is used up, the
work waits before it is submitted. Nothing is allocated in the hot path.

Repacking the rows of a batch never moves a request's identity and never
copies a history.

### 5.3 Identities

Requests, frames, content versions and published views are identified by
64-bit serials that only increase and are never reused. No capacity is derived
from a serial. A stale handle fails before it touches storage. A late
completion can never attach to a newer frame, view or request.

### 5.4 Who owns a frame

For each participant and page class, with P frames in the pool:

- O frames are assigned (private, tentative, shared, cached, being copied or
  waiting to retire);
- G is the number of frames promised to operations in flight but not assigned
  yet, and T the same for short-lived transients;
- F = P − O frames are unassigned.

The pool keeps `G + T ≤ F`. References are aliases; they do not add to O.

| Step | Rule |
|---|---|
| Promise frames to an operation | Raise G or T only if every class and resource it needs fits. Nothing is readable yet. |
| Assign a frame | Turn one promise into one assigned frame with a fresh serial. |
| Share a page | O does not change. The holder takes a reference. |
| Copy on write, restore, snapshot | The destination is a new assigned frame. The source stays assigned until its last reader retires. |
| Commit tentative content | The frame changes class. No second frame is charged. |
| Truncate, reject, cancel | Visibility is withdrawn and unused promises are released. Frames with readers stay assigned. |
| Last reference and last reader gone | Only now does O fall. The frame returns once, and never to a request that has since reused the record. |
| Abort before publishing | Only the new, unpublished resources are returned. Issued serials are not reused. |

Example: pages of 16 tokens. One sealed page holds nine tokens and an exporter
is reading it. Two requests must each write beyond token nine, so each needs a
private copy of that page. Granting both at once takes three frames (O=1, G=2,
then O=2, G=1, then O=3, G=0). A pool of two frames refuses that plan before
anything is published. Cancelling a writer whose frame still has a reader
leaves O unchanged until the reader retires.

### 5.5 Three states of content

Owning a frame and being allowed to read its content are different things.

1. **Write plan:** exclusive permission to write an exact range. Nothing new is
   readable.
2. **Readable by one operation:** an immutable view with the exact producer
   order and per-query visibility. An MTP verifier can read tentative tokens
   this way without their becoming history.
3. **Committed:** accepted history with its visible length and, for hybrid
   models, the matching recurrent and terminal checkpoint. Ordinary work and
   prefix lookup see only this.

- A reader is registered before its work is enqueued and counts as a reader
  from that moment. Closing a view and registering a reader are atomic against
  each other.
- A frame is reused only after its last reference is dropped **and** its last
  registered reader has finished. Cancelling or finishing a request stops new
  work; it does not free anything that submitted work still reads.
- If it cannot be known whether work was submitted, the resources are sealed.
  They are never returned as free.

### 5.6 Sharing and copy on write

A page is immutable from the moment a second holder can reach it. A writer
that needs to extend a partly filled shared page first obtains a frame for its
own copy and a valid completion plan (§9), copies the valid bytes unchanged in
the instance's codec, and then publishes its new view. The other holders keep
the original.

Before a partly filled private page becomes shared, every request that will
still write to it gets the frame for its copy. If that does not fit, the page
is not shared yet.

## 6. KV codecs

### 6.1 One codec per instance

The KV codec is resolved once at startup into the sealed plan. It is part of
the identity of every prefix entry, archive and suspended request. Every move
between GPU, RAM and disk copies the native bytes unchanged. No tier stores a
different representation and nothing transcodes: lossy transcoding is not
idempotent, so it would break both prefix identity and the equivalence of a
restored request. A mismatch is refused before any payload is read. An exact
physical encoding that reproduces the same native bytes, such as compression
on disk, is allowed.

### 6.2 The codec set

Every KV codec a user can select on develop is supported on the new system, on
every backend and model family that supports it on develop:

| `--kv-cache-precision` | Develop supports it on |
|---|---|
| `fp32`, `fp16` | CPU, CUDA, ROCm |
| `q16_1` | CPU only |
| `q8_1` | CPU, CUDA, ROCm |
| `tq4`, `tq` | CPU, CUDA, ROCm, for attention-only models (hybrid models refuse it) |
| `auto` | `q16_1` on CPU, `fp16` on GPU |

`KVStorageLayout` is the code-owned source for this set and carries the same
rules as develop's KV estimator; the table is a summary. The pool admits
exactly what `KVStorageLayout` admits, no less.

A format a model defines for its own state is fixed by the model and carried
unchanged in its own page section. §6.6 gives the rules for such models.

The `auto` default does not change in this PR. After all codecs are
implemented, a production evaluation per platform may change it, and only for
the platform and topology cases it qualifies.

### 6.3 What a codec needs in the pool

For every codec, on every backend that has it today:

- a page layout taken from its native layout;
- append and attention that read and write pages natively (§10 for GPU);
- partly filled tail pages, copy on write, truncation and rollback;
- moves between tiers, archive sections on disk, and restore;
- the MTP roles where the model has MTP.

An adapter that works for one format does not qualify another. Arithmetic
order is the same whatever the order of frames in memory, the row a request
occupies, or the batch it runs in. CPU kernels keep their vectorisation and
scale across physical cores.

On CPU, attention reads each KV block once per KV head, or once per token row,
chosen by geometry. It never re-reads a block once per query head of a grouped
query.

The attention and codec kernels this work rewrites fix their own arithmetic
order: explicit fused operations, or the per-function attribute develop uses
for its exact kernels (`optimize("fp-contract=off", "no-associative-math")`).
Develop leaves contraction to the compiler in these kernels, so GCC decides
where a multiply and an add are fused, and that changes with inlining, with
the instantiation and with unrelated edits in the same file. With a fixed
order the bytes depend only on the source: not on inlining, the worker count,
the chunking, or contiguous against paged operands. Tests pin that inside the
build.

Fixing the order changes develop's attention results once, in the last bits,
where the compiler had chosen another order. The plan (step 3) names the cases
measured so far.
For these kernels the comparison against develop is therefore an accuracy
bound, not byte equality: KLD against the `fp32` reference no worse than
develop's for the same codec, and no loss of throughput. Byte equality is
required inside the new system. Bytes are not promised across compilers for
kernels outside this set; the version of the numerical boundary in prefix
identity (§7.1) changes with the order, so entries stored before it are not
reused.

Acceptance is on real models. The quality of a codec against the `fp32`
reference is judged by KLD.

### 6.4 Codecs that need more than the page bytes

Some codecs cannot decode a page from its bytes alone.

- **Request basis.** `q8_1` on CPU and on attention-only GPU caches, and `tq4`
  and `tq`, encode keys against a basis that is fixed by the first key of the
  request, per layer and head, and never changes afterwards
  (`KVKeyBasisScope::RequestFirstSerialKey`). In every page, each layer starts
  with a copy of that basis, so a page can be read, shared, moved and stored
  alone. The copy is 3 to 4 % of a page of 64 tokens. A prefix always starts at
  token zero, so a request that reuses a prefix reuses its basis with it. A new
  or empty page never selects a new basis: it gets the one of the page before
  it. Copy on write and tier moves copy bytes under the same basis.
- **Instance-wide data.** Whatever a codec needs that is the same for every
  request, such as constant tables, belongs to the sealed plan and to prefix
  and archive identity.

Both are named in the codec's layout and priced by PMA like the pages.

### 6.5 Not adopted

- CPU attention that reads pages held in the RAM tier under a GPU.
- Compression on disk, until it can be measured on real KV data.
- New Q16_1 features beyond what develop has.

### 6.6 Models that keep their own attention state

Some models do not use plain K and V per token. Qwen4exp keeps index keys
beside its K and V. DeepSeek-V4 and NemoChonk keep all of their attention state
themselves. The rules below hold for any such model.

1. **The model fixes the format.** `--kv-cache-precision` does not apply to
   it. The format is part of prefix and archive identity and moves between
   tiers unchanged (§6.1). DeepSeek-V4 is trained with its storage formats, so
   its records are exact: a 584-byte KV record (FP8 values, BF16 rotary
   channels, scale bytes) and a 68-byte MXFP4 indexer key.
2. **State that grows with the context is paged, each kind in its own section
   of the page.** A row of a section can stand for several tokens. DeepSeek-V4
   has compressed pools with one row per 4 tokens and one row per 128 tokens,
   and an indexer pool with one key per 4 tokens; Qwen4exp has one index row
   per 4 tokens after the K and V of each sparse layer. All sections of a page
   cover the same tokens, so a prefix, a suspension and a disk slot stay one
   unit. The page size is the configured one, rounded up until a page ends with
   a whole row in every section: 128 tokens for DeepSeek-V4.
3. **State that does not grow is a snapshot owned by the request** (§5.1),
   like recurrent state. For DeepSeek-V4 that is the sliding window of raw KV
   records and the carry state of each compressor; for NemoChonk the recurrent
   state; for Qwen4exp that and the keys of an unfinished index row and the
   n-gram histories. It stays in the seat of a suspended request and is saved
   with every prefix checkpoint.
4. **A prefix can end only where the snapshots of item 3 were checkpointed**
   (§7.2). A boundary that falls inside a compression block is usable only
   with the compressor carry saved there. The sliding window is overwritten as
   the request advances, so it is never shared as pages; a hit restores a copy
   of the checkpoint.
5. **Prompt content that is not tokens belongs to prefix identity.** For a
   vision model the image behind a placeholder token is part of what must be
   equal (§7.1). An image is computed in one prompt chunk, no saved boundary
   lies inside it, and its rows are visible only to the step that computes them.
6. **Everything is declared to PMA by the model's own layout** and priced with
   the pool. No bank is sized as requests × full context.
7. **The model declares this state once** (`ModelServingState`,
   `SparseServingState`). Memory planning, pages and graph read the same
   declaration. No request gets a private partition for the full context.

## 7. Prefix reuse and retention

### 7.1 One index

There is one prefix index per instance. It keeps the contract of today's
prefix cache (fixed-size token blocks, chained fingerprints of their ancestry,
longest-prefix lookup, clamping to a usable boundary), but its entries
reference pool pages and disk extents instead of owning copies.

Two requests may share a prefix only if all of this is equal: the exact token
ancestry, the content behind placeholder tokens such as images, model and
weights, graph policy, positions, cache family, layout and
codec, the version of the numerical boundary that produced the KV, the
placement history it depends on, the checkpoint semantics, and the trust
domain.

- A hash speeds up lookup. Sharing needs the exact ancestry or an equivalent
  proof against collisions.
- The trust domain comes from the server's authentication or isolation policy,
  never from a value the caller chooses.
- Equal tokens alone do not prove equal KV when the two were produced across
  different prefill or restore boundaries.
- The number of namespaces and entries is bounded and priced. There is no
  unbounded key map.

### 7.2 Hits

- A hit on resident pages attaches those pages. Nothing is copied.
- A hit on a lower tier imports the content into exclusive pages and publishes
  it before any dependent read. Concurrent imports of the same content join
  one import.
- A hit always starts at token zero. If the tail of a prefix was moved down,
  the resident head is attached and the tail imported.
- A hybrid model can use a boundary only where a coherent recurrent and
  terminal checkpoint exists. Recurrent state is never rewound and missing
  history is never replayed to invent a checkpoint.
- A request can reuse committed pages of a request that is still running.
  Requests that need the same missing prefix do not each compute it: the
  later one attaches what the earlier one has committed.
- A lookup made while a request waits is provisional. It holds nothing for
  long and is checked again when the request attaches.
- A new request builds its own sampler state, seed, penalties and depth
  learner. It adopts KV and the checkpoint it needs, never another request's
  sampled state. Resuming the same request is a different operation (§8.6).
- With `--prefix-cache-terminal-state on` (the default), an entry carries the
  logits (and with MTP the hidden state) of its last token, so a prompt that
  is cached in full needs no forward pass before the first sample. `off` saves
  that storage, one logits row per cached prompt end.

A prefix entry covers the prompt, as on develop. The KV a request wrote while
generating its answer may also back a later request's prefix, so that the next
turn of a conversation hits the previous answer, but only where it is proved
that generation and a prompt pass write identical bytes for those tokens. The
proof is per backend and codec, by a test. Without it the answer is computed
again, and a hit still gives the same result as no cache. Answer reuse is not
required for the merge.

### 7.3 What the client can ask for

Clients express retention only through standard fields of the OpenAI Chat
Completions API, which Llaminar serves. No header, extension or private
endpoint is added.

A client can give a cached prefix a TTL. A TTL is a priority that lasts that
long. It is not an expiry.

- Time never removes a cached prefix. A prefix leaves a tier only when the
  tier is full (§7.4).
- While its TTL runs, a prefix outranks prefixes with a shorter TTL or none,
  so it stays in the faster tier longer. An agent session that waits on a long
  tool call finds its cache still hot, and one-shot requests give way first.
- Every use renews the TTL (§7.5). It is measured in wall-clock time from the
  start of the request that wrote or last used the prefix.
- When a TTL runs out unused, the prefix stays cached and ranks like one
  without a TTL.
- A TTL is not a lock. It adds no capacity, and running requests always come
  first.

| Field | Value | TTL |
|---|---|---|
| `prompt_cache_options.ttl` | `30m` | 30 minutes |
| `prompt_cache_options.ttl` | `12h` | 12 hours |
| `prompt_cache_retention` | `24h` | 24 hours |
| `prompt_cache_retention` | `in_memory` | none |
| neither field | | none |

- `prompt_cache_options.ttl` is the main field. `prompt_cache_retention` is
  the older one, which OpenAI marks as deprecated; clients still send it.
- OpenAI's own endpoint accepts `12h` at request level only on its Responses
  API. Llaminar accepts it here.
- If a request carries both fields, the longer TTL applies. `30m` with `24h`
  gives 24 hours.
- Any other value of these fields fails the request with
  `invalid_request_error`. It is never mapped to another TTL.
- `prompt_cache_key` names a group of requests, typically one session, for
  accounting. It never blocks reuse: requests in the same trust domain share
  identical prefixes whatever their keys. It never makes incompatible content
  shareable and never crosses a trust domain.
- Not read: `prompt_cache_breakpoint` and `prompt_cache_options.mode`, which
  say where a cache point ends and are later work, and Anthropic-style
  `cache_control` markers, which are not part of the OpenAI API.
- The server does not limit the TTL a client may ask for. A TTL costs no
  capacity; it only orders idle prefixes.
- The engine reports reuse in `usage.prompt_tokens_details.cached_tokens`.
- Writing a prefix without sampling (a prewarm) is offered only through an API
  that defines it. Chat Completions does not. A prewarm is an ordinary request
  with no priority.

### 7.4 What leaves a tier first

Within one tier, idle pages are ranked. Pressure takes the lowest-ranked first.

1. A prefix whose TTL is running ranks above one whose TTL has run out or
   that has none, and a longer TTL above a shorter one.
2. Then value decides: recency, frequency, likelihood of reuse, compute saved,
   size, and the measured cost of restoring. An unknown cost is reported as
   unknown, not assumed.
3. Then the more recent use ranks above the older one, as a stable tie-break.

- A page referenced by several entries has the longest running TTL among them
  and moves once.
- A prefix leaves tail first: its leading pages stay in the faster tier.
- Movement follows §4.4.
- The KV of running requests and of suspended requests is never a candidate.

Example with `--prefix-cache-storage tiered`. Units are tokens; GPU pool 1.1M,
RAM 2M, disk 50M. Each prefix is idle once its request has finished, and all
TTLs are still running.

| Arrival | Needs on GPU | Moves | GPU | RAM | Disk |
|---|---|---|---|---|---|
| A, 30m | 1.0M | none | A 1.0 | — | — |
| B, 12h | 1.0M | A tail 0.9 → RAM | A 0.1, B 1.0 | A 0.9 | — |
| C, 30m | 1.0M | A head 0.1, then B tail 0.9 → RAM | B 0.1, C 1.0 | A 1.0, B 0.9 | — |
| D, none | 1.0M | C → RAM; RAM is over by 0.9, so A tail 0.9 → disk | B 0.1, D 1.0 | A 0.1, B 0.9, C 1.0 | A 0.9 |

B outlasts C on the GPU although it is older, because its TTL is longer. A
and C have the same TTL, so value decides, and A was used less recently.
Only 0.9 of A moves to disk because that is the RAM deficit.

### 7.5 What counts as use

An entry is "used" when a request successfully attaches it, not when it is
looked up. The use is bound to the exact content and copy, applied in order,
and applied before the next eviction decision. A hit that copies nothing still
refreshes the entry and renews its TTL (§7.3). Duplicate reports are harmless
and a late report cannot refresh a different entry under the same key. Until a
use is recorded, the entry is held against eviction; afterwards ordinary
ranking applies. Nothing
is pinned permanently.

### 7.6 The disk store

- One store owns the disk tier of an instance. Its quota is finite and counts
  metadata, rounding, writes in flight and old extents that still have
  readers.
- The store works inside a subdirectory of `--prefix-cache-disk-dir` that it
  creates when missing. There is one subdirectory per combination of what
  makes content compatible: model, codec, page geometry and the participant's
  share of the model. A restarted server finds its entries there again.
- Servers that run the same combination share that subdirectory and
  coordinate through a lock, as develop's disk cache does. Servers with
  another model or codec never see each other's files.
- Each server writes its own file and reads those of the others. The server
  that wrote a prompt decides when it leaves. Another one that comes too late
  for it looks for the next match; that is a cache miss, not a failed read.
- A file without a running server is taken over by the next one that starts.
  Until then it counts against the quota of the running servers and goes
  before any prompt of theirs.
- The store never counts or deletes a file outside its subdirectory.
- The directory and the quota are validated before the server reports ready.
  Another location is never substituted.
- The file is divided once into fixed slots of one page each, so it can never
  outgrow the quota. A prompt occupies whole slots for its pages, logits,
  recurrent states and manifest. Slots are counted by reference: a page that
  several prompts share is stored once.
- Content becomes visible only after it is durable: the content and its
  manifest are written and synced, then one sector of the entry table names
  them. A removed entry is synced before its slots are used again, so a crash
  leaves a complete prompt or none.
- Program, codec, geometry and layer map are validated before any content is
  read. Lengths and boundaries are validated when a prompt is found, and every
  read checks the digest of what it returns. The store never carries instance
  state such as expert placement.
- Entries on disk survive a restart and are usable again by an instance with
  the same identity (§7.1). A normal shutdown first writes the entries that are
  only in RAM, highest rank first. Running requests are not continued after a
  restart.
- Disk I/O does not run on the thread that executes model work. It moves bytes
  directly between page frames and the file, so it needs no staging memory.
- A failed read or write is reported as a failure. It is never presented as a
  cache miss, and it never triggers another tier or a recompute.

### 7.7 What a request reports

The actual lookup, the usable boundary chosen, tokens matched and restored,
the tiers they came from, and why a prefix was bypassed or dropped. These come
from what happened, not from a count inferred afterwards.

## 8. Request lifecycle

```text
Queued -> Running -> ExecutionDone -> Delivering -> Released
             |
             +-> Suspending -> Suspended -> Restoring -> Running
```

Execution and delivery end separately: a request can stop running while its
response is still being written (§12).

### 8.1 Steps

The session advances work in complete steps. A step is one prefill chunk of
one request, or one decode window for all requests that are ready to decode.
Prefill chunks alternate with decode windows, so a long prompt does not stop
responses that are already generating. At most one model step is in flight
per request and per execution domain.

- Work that only admits, cancels or retires requests is its own kind of step.
  It is never an empty decode.
- The session is idle only when no work is eligible or when it waits for a
  concrete event.
- Prefilling several requests in one step is a separate optimisation with its
  own qualification.

### 8.2 Fixed geometry

The prefill chunk grid and the output window W (a positive number of tokens)
belong to the request and the configuration. Load, pressure and the other
requests can delay a step. They never shorten a chunk, resize a window, lower
an authored MTP depth or cut short what the depth learner observes.

### 8.3 Same result alone or in company

For the same policy, resolved seed, prefix boundary, control trace and
placement history, a request commits the same bytes whether it runs alone or
with others. Which frames it gets, which record or batch row it occupies and
when it was queued do not change its arithmetic, its random draws or its
learner.

- The random key is (resolved seed, logical output position, purpose of the
  draw). A zero seed is resolved once per request.
- Sampler settings are per-request data. They are not a reason to split
  requests into separate batches.
- A hit against a cold prefill with different boundaries is a separate
  numerical question and is proved separately.
- Changes of expert placement and cancellations take effect at defined
  logical positions. Choosing among expert replicas for a batch is done per
  request, or the replicas are proved byte-equivalent.

### 8.4 What state belongs to what

| Kind | Examples | Lives as long as |
|---|---|---|
| Request | Sampler and penalty history, stop and think matcher, recurrent state, MTP learner, last logits and hidden state, pending correction | The request and anything still reading it |
| Shared, immutable | Committed pages, compatible checkpoints | Its last reference and last reader |
| Step | Work rows, speculative chain, scratch, collective operands | The submitted step |
| Instance | Prepared weights, expert placement, expert demand observations, communicators, maintenance | The instance. Never restored from a request or a prefix. |

The logits and hidden state at the end of prefill belong to the request and
survive the steps of other requests that run in between.

### 8.5 MTP

MTP uses the main and the shifted page roles. How positions of the shifted
role map to the main history is defined by the model
(`MTPShiftedCacheOrigin`); it is not always "main minus one".

- A proposal reserves tentative pages before it runs.
- Accepted tokens and their visible length commit together. A rejected suffix
  retires after its readers.
- Copy on write protects shared prefixes during speculation.
- A correction updates KV, history and output once.
- Depth, seed, sampler and learner stay per request inside one grouped
  verification, and grouped verification is byte-identical to verifying each
  row alone. All requests of a step share one verifier, also with different
  numbers of drafts: it is one list of rows, those of one request after those
  of the other, and rows are never padded to a common width. Where a model lays
  out the state of its seats itself (Qwen4exp, NemoChonk, DeepSeek-V4), only
  requests with the same number of drafts share one.
- The main page and the shifted page of the same tokens are kept, shared,
  moved and dropped as one. On disk they share one slot.
- The last pair of a shifted history needs the token that follows it. The
  hidden state of the last token waits for that token, and a kept prompt end
  carries it beside the logits. So a prompt that continues exactly where a
  cached one ended reuses all of it. Any other shared prefix ends one token
  before the first difference.
- Recurrent layers of a hybrid model leave their live state unchanged during
  verification. The state after the last accepted row becomes live when the
  round settles, so a rejected draft leaves nothing behind.

Reasoning phases and thinking budgets have one authority, in execution. Text
parsing in a front end never forces model tokens. A change to today's
reasoning or window behaviour is versioned and qualified. It is never
rebaselined silently.

### 8.6 Suspending and restoring a request

Suspension stops a running request and moves its state to a lower tier as far
as others need the frames. It still counts as one of the N running requests,
keeps its record and its response lease, and it is not a new admission. State
that does not compete for frames, such as the sampler, the logits row and the
recurrent state of a seat, stays where it is.

- It starts only between complete steps, with no speculative work unresolved.
- Its manifest holds everything needed to continue: committed KV and auxiliary
  history with the codec's basis, recurrent state and its checkpoint, MTP
  history, learner and pending handoff, random position, sampler, penalty and
  stop state, output already committed, and outstanding grants.
- All destination resources are obtained before anything is frozen. Frames are
  freed only after the copy is preserved and the old readers have retired. An
  unchanged copy that already exists below is reused.
- Restore brings back the full working set and the peak of the next step
  before any model work runs. The request continues with the same random
  position and learner. It does not sample its last logits twice and repeats
  no output.
- A request that was moved any number of times produces the same result as one
  that never moved.

### 8.7 Order around an overwrite

```text
stop admitting readers of the old view
  -> every registered reader and writer of it finishes
  -> exclusive destination
  -> restore, copy or overwrite on the transfer stream
  -> publish the new content with its completion event
  -> later readers wait on that event, on their own streams
```

Both edges are required. A copy stream's own order says nothing about a reader
queued on another stream, and slow storage is not synchronisation.

## 9. Pressure

### 9.1 What admission promises

Running requests may together be able to grow beyond the pool. Physical
allocations are never overcommitted; only future growth is. The promise to a
running request is that it can finish, not that all requests can be at their
maximum at once. Output estimates may guide ranking; they are never a safety
argument. An unspecified output limit means the remaining context.

### 9.2 The completion plan

Before a request is admitted, and before any step that grows state, the pool
authority must hold a concrete plan by which every running request can finish
without losing state. Checking only the next token is not enough.

A plan is a finite sequence of: let submitted work retire, drop or move idle
pages, suspend chosen requests into space that is actually reserved, restore
one request, let it run to its declared bound, release what it frees, and
repeat. For every phase the plan checks what is occupied at once, including
copies in progress, speculative outcomes and staging.

- It counts only space that is really reclaimable, and a shared page once.
- A resource needed to move a request out cannot depend on moving that same
  request out.
- Future arrivals, hoped-for cache hits, early stop tokens and unreserved disk
  space are not resources.
- The planner is bounded and deterministic. It produces a plan or the request
  waits. A ranking score is not a plan.
- Before a step runs, its worst outcome is checked against the plan and all
  frames it needs are obtained together. If the step would break the plan, a
  step of the plan runs first.
- Tier moves that the plan needs have reserved control capacity. They do not
  wait for output storage.
- Waiting work is woken by the completion it waits for, not by retrying.
- The plan is a constraint on what may run. It is not a schedule: normal
  execution stays grouped.

Two cases, in tokens and without sharing: with a 32K pool, two requests that
may each reach 32K and hold 1K each cannot both be admitted without a lower
tier, because each needs 31K more and 30K is free. With a 40K pool and 4K
each, 32K is free, one request needs 28K, finishes and releases, and the other
follows; that plan exists.

### 9.3 What happens under pressure

Idle state gives way first, running requests last.

1. Idle pages leave the tier by the ranking in §7.4. They move down where a
   lower tier is enabled and are dropped otherwise. A page that already has a
   valid copy below is simply released.
2. Only when that is not enough is a running request suspended (§8.6), and
   only if a lower tier can hold it. Its pages leave as those of an idle
   prompt do: the missing ones only, last page first.

The youngest request yields, and the oldest suspended one returns first, before
any new request starts. The oldest running request never yields, so there is
always one that finishes. A suspended request returns when its rows and the
next pages of every running request fit, or when it is the oldest. Space in the
lower tier is set aside before the plan counts on it, for the pages the younger
requests hold at that moment. Cached prompts give it up. Pages that a running
request still reads stay where they are, and a request that returns shares
again what is in the faster tier.

With no lower tier, or with every tier full, new requests wait or are refused
before the pool is exhausted, and the running ones keep their plan. Normal
operation never ends a response with an out-of-memory error.

### 9.4 Failures

A missing event, corrupt content, a lost sole copy of a running request, or
work whose submission cannot be determined is a fatal error for the affected
request or session, reported precisely. It is not a reason to recompute, to
try another backend, to shrink the context or to switch MTP off.

## 10. GPU rules

### 10.1 What stays on the device

After admission the device owns which requests run, page grants and page
tables, live lengths, sampling, MTP verification, stop and think decisions,
and which state moves between tiers. The host owns preparing requests,
external cancel intents, the storage behind output windows, and delivery. The
host keeps no copy of device state and decides nothing from one.

These are all the exchanges between host and device:

| Exchange | Direction | Content |
|---|---|---|
| Admission | host → device | Immutable prompt, request identity, policy, admitted bounds. The device may defer it under pressure. |
| Cancellation | host → device | An intent for one request. It frees nothing by itself. |
| Window grant | host → device | Permission for one output window, backed by reserved response storage. No positions, counts, depths or row choices. |
| Window result | device → host | The committed output of the window, accounting, outcomes and ownership receipts |
| Scheduler ticket (HIP) | device → host | A fixed-size authenticated name of one retained complete transaction. The host submits exactly that. |
| Tier I/O | through `TransferEngine` | Storage commands and identity-bound completions. Not a way to read model state. |
| Immutable table rows (Qwen4 n-gram table outside the GPU) | device → host → device | Row numbers of the live rows, and those rows. The table never changes, and the host decides nothing. |

These exchanges are within the host-boundary rule of `AGENTS.md` as it
stands. The rule keeps decisions on the device after admission and names "one
small terminal result" as the ordinary boundary, with initial and final I/O
and the HIP ticket as exceptions.

- Admission is a request's initial I/O.
- Develop already runs streaming on GPU in windows of 16 tokens. Each window
  is a complete captured step, admitted by the host with a token budget, and
  returns its own result. A non-streaming request on develop runs its whole
  budget in one step; here it runs in windows too.
- Cancellation is the one exchange the rule does not name. It sends nothing
  back to the host and reads no device state.
- All exchanges happen between captured steps, never during one, with one
  exception: the rows of an immutable table that does not fit on the GPU. The
  tokens that need them are drawn inside the step. `master` has this exchange
  in its captured graphs already.
- The prefix index lives on the device. Three things that a lookup needs exist
  only on the host: which blocks of a prompt the disk store holds, the wall
  clock for TTLs, and the trust domain and image identity of a request. The
  admission carries them. The host owns that catalogue, so it is no copy of
  device state.
- The admission also carries the prompt with the chained hash of each page. The
  device compares the tokens as well; a hash alone never shares a page.

One clarifying sentence goes into `AGENTS.md` and the architecture instruction
together with the GPU serving code: a result is per output window, and
admission, cancellation and window grants are host inputs between steps. A
source check for the closed list of exchanges lands in the same change;
develop has none for the host boundary.

### 10.2 Captured execution

- Execution stays a complete captured transaction. A backend with conditional
  graph nodes keeps selection and the selected work in one parent. HIP has no
  conditional nodes: a selector runs after ingress and publishes a ticket, and
  the host submits the named retained transaction. A ticket is bound to one
  operation and is refused if replayed.
- Graph identity covers pool and table addresses, devices, generations,
  formats, page geometry, schema and every embedded policy value. Page
  numbers, lengths, sampler settings and table contents are device data. A
  change of requests never causes a recapture.
- Every launch covers the live rows, pages, tiles or experts of that step.
  Live work also changes inside a step: one row reaches its end while another
  continues, the verifier width changes, routed expert work is known only
  after routing. No grid is sized to capacity and no host readback of live
  counts exists.
- No allocation, transfer to or from the host, stream or device
  synchronisation, or rebinding happens during captured execution.

#### Pages and tables on a GPU

- A frame has the bytes of §5.1 unchanged, so tiers copy them as they are. A
  section table gives each section its offset, lead bytes, row bytes and tokens
  per row. Sections start at multiples of 256 bytes. Rows inside a section are
  not padded, and some are not multiples of 16 bytes, so no kernel may assume
  that they are.
- Each page class has one table, with one 32-bit entry per request and page.
  All layers use it. An entry says where the page is (absent, resident, in
  transfer, RAM, disk) and names it there. Zeroed memory means absent, so an
  entry that was never written cannot be read as frame 0.
- A frame record holds the number of holders. Requests share whole pages only, and
  the prefix index keeps only full pages of a prompt, so the page under an append
  belongs to one request and a GPU window never copies a page. An append that
  finds a second holder is refused, and the window ends as failed (decision 83).
  The host reads and writes pages only between two windows, on the stream of the
  window, and names a request and a range of rows. So no reader outlives a step,
  and the record needs neither a serial nor a count of readers.
- An index entry also names its recurrent checkpoint and its terminal state.
  Their banks are priced by PMA beside the pool.
- The rules of a step (who runs, which frames, when a request ends) are written once
  and run in the control kernels and in host tests.

#### The captured window

- A launch is one window: apply the commands of the host, then up to W steps, then one
  report. A step decodes one token for every request that may produce one and computes
  one chunk of the oldest prompt that is not complete.
- One body of the model is captured for each exact number of rows: decode for 1 to N
  requests, and pieces of a prompt of 2, 4 and so on rows up to the chunk size. A chunk
  runs as the largest pieces that fit. Where it is cut depends on where its computation
  starts and on its length, never on other requests. No body has padded rows.
  Pieces of at most 16 rows run on the kernels for several decode rows.
- On CUDA the bodies are the cases of one `SWITCH` in a `WHILE`, so the kernel limit
  counts the largest one. The kernels around a body give it its tokens, positions and
  attention work, draw with the settings of each request, and commit.
- A row finds its KV through the table of its request and its recurrent state through a
  list of seats. Both are device data, so a body does not know its requests.
- Pages are granted only if afterwards some order exists in which every request that
  holds pages can finish. Prompts start in the order of their requests.
- The first output of a prompt is drawn with its last piece. Without a permission the
  request keeps it and waits; clients ask for output after they know that the prompt is
  ready. Outputs that a client chooses stand in the token list before the step and
  replace what is drawn.
- When a prompt is complete, its full pages stay in the prefix index. The index has one
  entry per frame: the tokens, the trust domain and the page before it, which a lookup
  compares; hashes only find candidates. Kept pages count as free. When a request needs
  one, the prefix used longest ago gives up its last page first.
- A model with recurrent state can start a prompt only where a complete state was saved:
  after the last full page, and at 4,096 rows and its doublings, as in the CPU pool. The
  slots for these states take at most a quarter of the memory left for pages, and at most 64
  exist. The window copies a state into a slot and back.
- Between two windows the host admits, permits, forces, cancels and releases, and clears
  the states of a seat before a new request uses it, all in the order of the same stream.
  The report has the seats and the new outputs. The host keeps no lengths, pages or
  sampling state of its own.

#### Lower tiers

- RAM and disk under a GPU are the prefix cache of the CPU pool (§7): the same index,
  ranking, TTL, prompt ends, disk store and suspended requests. Its frames hold GPU pages.
  A page has the same rows in both; only the places of its sections in a frame differ.
- Pages go down between two windows. When a prompt is complete, or a request must yield, a
  kernel gathers its pages through its table into bounded staging memory, and the host
  copies them to RAM before the next window starts. The host names a request and a range of
  rows, never frames. Because a finished prompt is copied at once, the device can drop an
  idle page without asking.
- A window ends with the step that completes a prompt. The recurrent state and the logits
  behind the prompt are there only then. After they are stored the request may go on, and a
  window of one step delivers its first output.
- Pages come back as one more body of the window. The host stages the rows that the device
  lacks, and the device plans them like a chunk of the prompt: it grants the pages and
  commits the rows, but copies them, and the recurrent state behind them, instead of
  computing them. A prefix longer than the staging memory takes several windows.
- The admission says how many rows the lower tier has. The device takes what its own index
  has, and its report asks for the rest from the first row that is missing. The host keeps no
  list of what the device has.
- The staging memory exists once in each direction. The oldest request that asks gets it, also
  when a younger one still waits to use its rows; that one asks again.
- The device chooses who yields: the youngest request, when an older one needs a page and
  neither a free nor an idle one is left. A suspended request keeps its seat with its tokens,
  settings and penalties. Its pages and its recurrent state leave, and it returns by the
  rule of §9.3.
- A repeated prompt starts with its stored logits, so its first token needs no body of the
  model.

#### Live work and grids

- Attention arithmetic is defined per part of a history: one summary for each
  part, in key order, then a left fold in the same order. A part has 32 keys in a
  short history and doubles with it, up to 512, so that a row has at most 64 parts
  until 32K tokens. The size depends only on the position of the row, and the
  result not on the grid, the batch or the hardware.
- Q8_1 and TurboQuant pages hold rotated vectors. Attention rotates its queries
  and its finished sums, never the history.
- A GPU page is a whole number of 16-row tiles. Another page size is refused.
- Work is cut into units that are never empty. For a few rows (decode) a unit is
  a head group, a row and one part. Its summaries are stored and folded by a
  second kernel; their bank is priced for N rows at the full context.
  For more rows than that (prefill) a unit is a head and a tile of 16 rows. One
  block walks the whole history of its unit and stores nothing. Both give the same
  bytes, so the crossover changes only speed.
- For routed experts a unit is up to k routes of one expert. The number of
  distinct experts is known only after routing, but n rows with `top_k` routes
  make at least ceil(n × top_k / k) units.
- A grid is never larger than the number of units. Blocks take units until none
  are left.
- CUDA sets every grid on the device inside the graph. HIP retains one graph per
  pair of classes: the live rows, and the attention units. Each class is the
  largest that is not above the live number. For decode, rows are 1, 2, 4, 8
  or 16; for prefill, and for units everywhere, 1, 4, 16, 64 or 256. This
  needs at most 40 graphs for up to 16 parallel requests with a context of 256K,
  without MTP.
- A HIP ticket names one token step. An output window is a permission for up to W
  steps, not one graph.

### 10.3 Kernels and movement

- Attention and append use page indirection inside the optimised kernels,
  with tensor cores for prefill as project policy requires. Gathering a whole
  history into a contiguous buffer is not an implementation. Bounded tile
  staging inside a kernel is allowed when it is admitted and sized to live
  work.
- Moves use device page tables and bounded staging. The host sees
  identity-bound staging extents, never a list of live frames.
- Each backend has its own evidence. A CPU model or the other vendor proves
  nothing about a backend.

### 10.4 Prove feasibility before the layout is final

Before the page, table and catalogue layouts are treated as final, a small
native path on **both** CUDA and ROCm shows: grants and live shape chosen on
the device, attention and append over frames in arbitrary order, overwrite
ordering against a registered reader, reuse of a captured graph from a large
to a small batch, live work that changes inside a step, and a storage
completion that wakes only the work that depends on it. It records the
launches submitted, the size of the retained catalogue and every receipt.

## 11. More than one participant

- Each participant has its own pool, on its own memory, and its own graph.
  Page numbers need not match between participants. MPI rank and NUMA
  ownership are preserved; a rank uses only its own GPUs.
- One logical decision per operation covers all participants: prepare the
  resources on each without exposing them, agree on the common usable prefix
  and terminal boundary, then commit everywhere or abort everything
  unpublished. Matching epoch numbers or local "it fits" answers do not prove
  compatible state. No model work runs while a participant can still refuse.
- This applies to attaching a prefix, growing, accepting or rejecting
  speculative tokens, moving between tiers, suspending and restoring.
- A failure after publication, or one whose outcome is unknown, seals the
  session. A local retry cannot undo what another participant consumed.
- Only live rows and required protocol data are communicated, never capacity
  or padding. Expert-only and all-recurrent participants take part in the
  protocol and hold no dummy KV.
- Pipeline parallelism has an explicit schedule of what runs at once and
  exclusive arenas for it.
- Nothing assumes two ranks, two sockets or two stages.

### 11.1 Ranks that share every request

With tensor parallelism all ranks hold the same tokens, each with its own part of
the heads. With pipeline stages they do too, each with its own layers. Preparing
and committing by messages is then not needed: ranks that know the same take the
same decision.

- **One session.** The rank that answers HTTP runs it. Each of its operations
  on seats or model goes to all ranks before any of them carries it out, with the
  time at which it happens. Page numbers never cross between ranks.
- **One shape.** All pools have the same number of pages, cached prompts, kept
  logits and saved states. Each rank plans its own, and all take the smallest.
- **Compared before use.** After every operation that decides something the ranks
  compare one 64-bit digest of the decision and of the pool. The last comparison
  before a forward follows the plan of that step. A difference, or a rank that
  fails after an operation was sent, ends all ranks.
- **Disks.** Only they can tell the ranks different things. The session's rank
  says which transfers to install, in which order; the others wait for theirs. A
  transfer that failed on one rank has failed on all. At the start the ranks keep
  only prompts that all of them have. Each rank has a directory of its own, and
  a server of several ranks does not read the files of other servers.
- **MTP.** The session's rank chooses each draft and sends it to the others,
  which feed it to their part of the predictor.
- **Pipeline stages.** One stage per rank, or one stage shared by several ranks.
  The session runs on the rank that has the logits. A forward takes the same rows
  through all stages in order, and only the activations of live rows go from one
  stage to the next. One forward is under way at a time, so a stage waits while
  another one computes. A stage without attention layers has no pages and is
  refused, as are MTP and the disk tier with stages.
- What is sent: the arguments of the operation, eight bytes per rank and
  comparison, eight bytes per draft. Logits stay on the ranks that computed them.

## 12. Responses

Response delivery is independent of execution.

```text
window result -> ordered transfer -> host demux -> per-request publications
   -> framer -> socket or result
```

- A response lease holds the bytes of a response from admission
  until the last writer has finished with them, also after the producer
  thread has exited and while a write is blocked. It can outlive the
  request's execution. There is one lease per accepted request (§3).
- One window grant per request is outstanding at most. It reserves storage
  for the largest complete window before the work runs. Returning the storage
  allows a new grant; it never writes device state.
- The reserved storage covers everything that exists at once: producer,
  queue and consumer copies, framing and escaping, retained partial UTF-8,
  reasoning and tool state, and accumulation for a non-streaming response.
- Request bodies are bounded before they are parsed or copied. A non-streaming
  response has an admitted maximum or a checked cap with a defined failure.
  Every channel is bounded, also when it is empty.
- Cancel, shutdown and retirement make progress when every client has stopped
  reading. A delivery deadline resolves an abandoned client; it does not by
  itself free storage that a write still uses.
- The execution outcome and the delivery outcome are separate. The first
  execution end wins; a later disconnect changes only delivery.
- A failure in shared execution state seals the session. Health and inference
  then fail until the server is restarted.

## 13. Flags

One parser owns every flag and YAML key. A saved plan carries them losslessly.
Impossible combinations are refused, never normalised. README, help text and
tests change in the same commit as the code.

| Flag | Values | Default | State |
|---|---|---|---|
| `--parallel` | integer ≥ 1 | 1 | Decided (§3) |
| `--kv-cache-precision` | `auto`, `fp32`, `fp16`, `q8_1`, `q16_1`, `tq4`, `tq` | `auto` | Unchanged |
| `--prefix-cache`, `--no-prefix-cache` | — | on | Unchanged |
| `--prefix-cache-storage` | `device`, `ram`, `disk`, `tiered` | `device` | Decided (§4.3) |
| `--prefix-cache-vram-budget-mb` | megabytes | all that is left | Decided (§4.2) |
| `--prefix-cache-ram-budget-mb` | megabytes | 4096, adapting (§4.2) | Decided (§4.2) |
| `--prefix-cache-disk-budget-mb` | megabytes | 32768 | Decided (§4.2) |
| `--prefix-cache-disk-dir` | path | `$HOME/.llaminar/kvcache` | Unchanged |
| `--prefix-cache-block-size` | tokens | 64 | Decided: the page size (§5.1) |
| `--prefill-max-bucket-size` | tokens, a multiple of the page size | 512 | Decided: the prefill chunk (§5.1) |
| `--prefix-cache-terminal-state` | `on`, `off` | `on` | Decided. `auto` and `always` are refused with a pointer to the new values. |
| `--prefix-cache-moe-policy` | `disabled`, `placement-fingerprint`, `invalidate-on-rebalance` | `placement-fingerprint` | Unchanged |

Removed, with their YAML keys and without aliases: `--paged-kv-pool-mode`,
`--paged-kv-pool-cap-mb`, `--paged-kv-pool-cap-bytes`, `--paged-kv-host-tier`,
`--paged-kv-host-cap-mb`, `--paged-kv-disk`, `--paged-kv-disk-cap-mb`,
`--paged-kv-disk-dir`, `--paged-kv-disk-journal`,
`--paged-kv-retention-ceiling`, `--serving-resident-slots`,
`--serving-queue-capacity`, `--serving-response-leases`. No `--paged-kv-*` or
`--serving-*` flag remains. `--parallel` replaces the three serving flags. The
budgets in §4.2 bound the pool, `--prefix-cache-storage` names the tiers, the
pool uses the prefix-cache disk directory and budget, the engine derives the
size of the disk index, and client TTLs are not capped (§7.3).

Removed at cutover, also without aliases: `--batch-size` and
`--mtp-max-request-batch`. They size the fixed-group request path, which is
deleted. `--parallel` is the number of concurrent requests for every front
end, with or without MTP. Passing either old flag is a startup error that
names `--parallel`.

## 14. What the system reports

- Pool bytes and metadata bytes, separately from frames in use and frames
  promised.
- Frames by owner class, with reference counts kept apart so that sharing does
  not look like more memory.
- Per tier: valid, dirty and retiring copies; running, suspended and idle
  state; what is actually reclaimable; high-water marks of staging and disk.
- Admission outcomes and their reasons, completion-plan outcomes, suspensions
  and restores.
- Per request: §7.7, prefill avoided, output committed, MTP work, time
  suspended, execution and delivery outcome.
- Launch sizes, transfer and collective sizes, graph reuse, and counters for
  forbidden paths.

Reports are immutable observations. They never probe a device, synchronise it
or act as a second ledger. Shared time and bytes are not charged in full to
every request. Resetting statistics clears no cache and cancels no request.

## 15. Evidence that closes a case

A case (front end × backend × model family × MTP × topology × codec) is done
when all of this holds for it at one commit:

1. The complete Unit suite and the complete `ProductionTestPreflight` label
   pass. A selection of tests is not a gate.
2. Recorded inputs and initial state replay through the real controller and
   kernels with the recorded decisions and outputs. Constructed examples are
   contract or lifecycle tests, and are named so.
3. A real model runs the composed path: more than one layer, `--parallel` 1
   and several, a prompt longer than one chunk, more distinct prompts than N,
   prefix hits that end on a page boundary, inside a page and inside the
   first page, and pool pressure that ends in a clean wait or refusal. First
   logits and decisions equal a cold run under the same policy and seed.
4. Canonical frozen-history final-logit panels pass, and byte equality holds
   where §8.3 requires it.
5. On GPU: native capture and replay, exact launch sizes, both vendors, every
   shipping architecture compiled under the spill guard, and each new kernel
   profiled.
6. Release measurements on a dedicated host show useful throughput and latency
   together (§15.2).

The old path of a case is deleted in the change that closes it (§16).

### 15.1 What the tests must attack

| Area | Cases that must be covered |
|---|---|
| Sizing | Largest pool after the full bill; explicit budgets and alignment; a budget the machine cannot admit; every tier combination of §4.3; restart with changed capacity |
| Unified memory, NUMA | One charge for shared memory, real second copies charged, no RAM tier on unified memory, staging with the RAM tier off |
| Frame ownership | Every step of §5.4 through shared tails, copy on write, speculation, cancellation and late retirement; exact-fit refusals |
| Content states | Unwritten, tentative and committed; readers registered but not enqueued; late readers refused; rollback and re-append in one frame |
| Completion plan | All requests need to grow; tiers off and full; shortage of staging or metadata; no circular dependency |
| Admission | Pressure while fewer than N run; the waiting limit reached; cancel before a request runs; a slow client that does not hold one of the N; strict arrival order under mixed hits and sizes |
| Sharing | Identical frames, diverging tails, surviving references, joined imports, the key basis of every page, refusal of incompatible, foreign-domain or corrupt content before payload access |
| Arithmetic | Frames out of order, partial pages, every codec, live M/N/K, CPU ISA and thread counts, ordinary and MTP paths |
| Continuation | Full state through suspend and restore, same-request restore against new-request attach, corrections exactly once, repeated moves without repeated output |
| Tier order | Every route of §4.3 end to end, not its halves separately; reader → overwrite → reader edges with the edge removed as a negative control; cancelled and failed I/O; use ordering under forced eviction |
| Disk | Directory and quota, rounding and replacement peaks, full or missing disk, partial and corrupt writes, restart, files of other owners |
| Retention | The example in §7.4 through the real authority; TTLs that run out and are renewed, by a hit in memory and by a restore; both TTL fields; shared pages under mixed TTLs; tail-first hits; unsupported values; different keys sharing a prefix inside a trust domain and never across |
| Capture | Both vendors; large-to-small replay; exact grids and traffic; no recapture, no readback, no host copy of state |
| Responses | Oversized event behind a slow reader, blocked last write after the producer exits, the response limit refilling, rejected parses, a client that stops reading, non-streaming caps |
| Topology | Incompatible but locally valid proposals; failure before and after commit; empty and expert-only participants; one, odd and larger counts; unequal widths; more than two stages; CPU and GPU together |

### 15.2 Economy

Measure with Release builds, production defaults, and one identified change at
a time: `--parallel` 1 and many, long and short contexts, shared and distinct
prefixes, bursts and sustained load, streaming and not, slow clients,
cancellation, pressure, hits that copy nothing, and real restores from RAM and
disk.

Report useful output tokens per second and the share of requests that met
their latency target, together with queue-inclusive time to first token,
inter-token gaps, tail latency, unfinished work and starvation. A busy GPU, a
large batch or a percentile over completed requests alone is not a result.
Restoring is compared with the prefill it avoids on the same model, codec,
hardware and context. No advantage over another engine is assumed.

## 16. Deleting the old system

- A change that introduces a replacement removes what it replaces in the same
  change, including the tests that asserted the old layout. Behavioural and
  numerical oracles are rewritten against the new system.
- Production code is added together with its first production caller.
- The plan keeps a deletion ledger: every old or transitional piece, what
  still uses it, and the step that deletes it.
- A source-policy test lists the deleted files and symbols so that they cannot
  return, and checks that every production file added by this work has a
  caller outside the tests.
- The PR merges when the ledger is empty. It does not merge with two systems.

## 17. Open decisions

Add new ones here as they come up, and move them to the decision log when
they are settled.

Raised by the MoE implementer of plan step 4. None of them affects one CPU
participant, which holds every expert; they have to be settled before step 6.

- **Where a change of expert placement takes effect (§8.3).** Requests in one
  step are at different positions, so the only boundary they share is the
  step. Recommended: a new placement is published only between complete
  steps. A request's result then depends on the instance's placement history
  wherever two placements do not compute identical bytes (a CPU tier and a
  GPU tier, for example), as it does on develop; §8.3 already makes the
  alone-or-in-company rule conditional on that history. The alternative,
  proving all placements byte-equivalent, would forbid movement between
  unlike tiers.
- **Least-loaded assignment with several requests (§8.3).** Choosing a replica
  by the load of the current batch makes one request's arithmetic depend on
  its companions. Recommended: with `--parallel` above 1 it is allowed only
  where the replicas are proved byte-equivalent, and refused at startup
  otherwise, naming `static-owner`.
- **What the maintenance windows count.** The windows and payoff horizons of
  dynamic residency are in tokens and were tuned with one request.
  Recommended: they count the tokens of all requests together, because
  movement pays off against the instance's work; the defaults are re-measured
  in step 9.
