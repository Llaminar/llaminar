# Pooled slab redesign — D1–D5 decisions and slice plan (PR #67)

**Date:** 2026-11-29 · **Status:** decisions + implementation slices; no code yet.
**Review lineage:** architecture review (§1–§2, 227ab5930) and Fable review (§D, §I:
"B4/B5/B6/B9 all come from per-layer frames plus a table copy per token — stop
patching the layout; D3/D4 first" + review-owner seq 11/12: composed 24-layer
gate is the acceptance, table bytes priced at equal useful capacity).

## Decisions (review-approved direction, operator 2026-11-26: complexity is not
a veto; FIFO *admission* stands; page/chunk typed+configurable with measured
defaults; demotion only under real pressure)

- **D1 — ONE logical prefix index of immutable content.** The existing typed
  `PrefixStateCache` block/ancestry contract is the one logical authority for
  *content reuse*; the pooled slab provides typed *backing* (immutable frames)
  for those blocks. No second whole-prompt hash content authority survives: the
  pooled flow keeps byte-identity + trust/ancestry for the *extent/archive*
  layer (provenance), while *attachment* goes through the block index's
  fingerprint ancestry (collision-resolving). Whole-prompt hash remains only as
  an optional measured accelerator, never the semantic key.
- **D2 — page size and chunk are the typed configurable pair** (already
  implemented, R55d: `ServingGeometryConfig`, aligned-or-reject, emitted==
  configured assertion). The default 8/64 is a measured starting point only;
  A/B with 16/16 vs 16/64 after the geometry-emission assertion; the 2,048
  long-prefill comparison is separate (operator facts recorded in plan §2).
- **D3 — one frame per (request, block) holding ALL layers.** The frame = the
  block's `page_tokens` × 2 × kv_heads × head_dim × 4 × layers bytes, laid out
  layer-major contiguously. A request has ONE page list; per-layer descriptors
  and per-layer frame allocations disappear (B5 grant exhaustion, per-layer
  banks, per-layer max-pages pricing all tied to this). The attention operand
  views each frame's layer slice (the page stays a pointer+stride view with a
  layer offset — no gathered contiguous history).
- **D4 — append-only chunked publication roots; versions are NUMBERS.**
  Each publication root = (append-only chunk page-list, visible rows, u64
  content serial); unchanged frames are shared by reference; new roots exist
  only on truncate/divergence (COW of the tail chunk only). The per-token
  full-page-map copy is gone: no bank-per-version, no "share every prior page
  into a new bank" O(context/pages × layers) work per token. The pool's live
  frame set sizes against ACTUAL simultaneous live publications/readers
  (capacity × per-request pages + reader horizon), never the lifetime token
  count (B4/B6 metadata: at S4/L24/C1024 the old layout priced 2,045,964,288
  bytes of descriptors vs the 1 GiB cap; the new layout prices table metadata
  at capacity × pages per request, L-independent).
- **D5 — u64 issuance identity, not a small budget.** `next_version_` is a
  monotonic u64 serial; admission/retirement never derives capacity from it
  (the B4 "server never runs out of requests" bug disappears structurally).
- **Bid to the actual device authority:** the pool's admitted BOM is the
  composed instance's `PhysicalMemoryAuthority` claim (already); the runner
  does NOT add an unadmitted 1 GiB ask (B1 fixed by the exact-seat + the
  admission from the runner's own KV line — the composed instance IS the KV
  claim; the ring allocation is replaced in the pooled configuration, never
  duplicated — the DGO's pooled path skips the ring claim).

## Slice plan (each slice: device-free tests + the composed gate once green)

1. **S1 pool/planner geometry** — frame = all-layer (`page_tokens × 2 × heads ×
   dim × 4 × layers`), planner pricing with the real complete BOM (already
   exact-seat), the policy/bank algebra = capacity × per-request pages +
   reader horizon (no L factor), `max_pages_per_request` = context/pages + 4
   (already), table metadata = one descriptor set per (publication, block).
   Device-free: planner probe S4/L24/C1024 inside 1 GiB at equal KV payload.
2. **S2 pool offset-write API** — the grant's write planning supports a
   layer-offset span within one frame (AppendPlan offset), so a (block, layer)
   page writes into its frame slice without a per-layer frame.
3. **S3 binding single page-list model** — one cell per publication; the
   per-layer views derive from the frame slices; truncate/import/COW operate on
   blocks (never per layer); the R52a continued-prefill + R56a P-1 terminal
   semantics preserved byte-exactly.
4. **S4 table publication roots** — append-only chunk lists, u64 serials, the
   retained-snapshot invariant (old roots remain readable until the last
   borrower), the bounded grant/reader model from concurrency not lifetime.
5. **S5 kernels/views** — noncontiguous view over the block frames' layer
   slices; the paged attention kernel's per-row page arithmetic with the layer
   slice (measures: equal-or-better vs the current single-layer kernel path;
   the Fable §D7 4–32% decode penalty is a target, not a baseline).
6. **S6 composed 24-layer gate** (the review-owner acceptance): S=1 and S=3,
   prompt longer than the configured chunk, >S distinct replacements, aligned
   + short + partial warm vs independent cold FIRST LOGITS + decisions (same
   policy/seed), actual append positions, bounded event-driven pressure
   defer/retry (or precise infeasibility refusal — no exception escape), on the
   model hosts (WSL/pcai/spark), with the serial head/base evidence.
7. **S7 disk flow on blocks** — demotion/store on the block granularity (the
   archive sections stay per-layer provenance-verified; the extent identity
   gains the layer ordinal — Fable B10's collision control flow replaced by
   typed keys); deficit-only movement; restore-on-demand.

**Acceptance (per review owner):** the composed 24-layer gate passes with
first-logit/decision byte equality against cold; table + pool peak bytes
priced at equal useful KV capacity (no cap raise to seat the fixture); B4/B5/
B6/B9 each explicitly disposed with new evidence; serial head/base + the
canonical gates unchanged.
