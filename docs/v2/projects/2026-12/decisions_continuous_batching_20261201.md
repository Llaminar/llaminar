# Continuous batching: decision log

One line per decision that shapes the
[design](design_continuous_batching_20261201.md) of PR #67. A decision is the
operator's unless the line says otherwise. The design states the result; this
file records when it was decided, where that is recorded, and what it
replaced.

To add a decision: append a line, change the design text in place, and mark
any line it replaces. Do not edit the wording of an old line.

"Previous design" and "previous plan" are
`docs/v2/projects/2026-11/design_continuous_batching_20261105.md` and
`plan_continuous_batching_implementation_20261125.md` at commit `b10bf9693`,
the last commit that has them.

| # | Date | Decision | Recorded in | Design |
|---|---|---|---|---|
| 1 | 2026-11-05 | For GPU serving, document a narrow host boundary: typed admission, cancel and window-grant ingress, and one result per bounded output window. The rules in `AGENTS.md` stay unchanged and runtime work waits for formal adoption. | Review record §7.1 | §10.1 |
| 2 | 2026-11-19 | The boundary of line 1 is recorded as adopted. | Previous plan §2. No primary record is in the tree, and `AGENTS.md` is unchanged. | §10.1; open in §17 |
| 3 | 2026-11-25 | Direction: one KV page pool shared by running requests and idle prefixes; the largest pool memory admission allows; RAM and disk tiers; one budget on unified memory; retain and restore before recompute; suspension of running requests in the main path; admission by a completion plan instead of a full-context reservation per request. Approved as a direction, not as an implemented capability. | Previous design, header and §1; previous plan §2 | §1, §4, §8.6, §9 |
| 4 | 2026-11-26 | Clients express retention only through standard request fields. A class is a minimum lifetime, not a pin. Within a tier an unexpired class outranks value. Demotion is tail first and moves only the deficit. | Previous design §8.4 | §7.3, §7.4 |
| 5 | 2026-11-26 | Admission is strict first in, first out. Demotion happens only under real pressure. Page size and prefill chunk size are typed and configurable, with defaults from measurement. Complexity is not a reason to reject a design. | `pooled_slab_redesign_20261129.md` at `b10bf9693`, header | §3, §4.4, §5.1. Replaces the lookahead, aging and bypass of the previous design §13.1. |
| 6 | 2026-11-29 | Page layout, adopted after review rather than decided by the operator: one prefix index; one frame per page for all layers; append-only page lists; 64-bit serials. | `pooled_slab_redesign_20261129.md` at `b10bf9693`, D1–D5 | §5, §7.1 |
| 7 | 2026-11-30 | One KV codec per instance. It is never transcoded and is part of prefix and archive identity. | Previous design §7.1 | §6.1 |
| 8 | 2026-11-30 | The `auto` KV codec stays `q16_1` on CPU and `fp16` on GPU until a production evaluation per platform, run after all codecs are implemented. Harness results are input only. | Previous design §7.1; previous plan P9 | §6.2; plan step 9 |
| 9 | 2026-11-30 | Codec work is accepted by real-model first-logit and KLD. CPU attention reads each KV block once per KV head or token row, byte-identical. Q16_1 gets no new features. CPU attention over the RAM tier is not adopted. Disk compression waits for real KV data. | Previous design §7 and §7.1. The acceptance rule was relayed by the session that wrote those sections. | §6.3, §6.5 |
| 10 | 2026-11-30 | TurboQuant, anchored Q8 and Q8_1 are not extended to the pool and are refused there. | Previous design §7.1 | **Replaced by line 19** |
| 11 | by 2026-11-30 | Replacement standard. The PR replaces request handling: nothing old is left behind and no unused code is added. The new system is written as if from zero. Observable behaviour is the oracle. No configuration value selects between implementations. | Operator to the docs writer | §1.3, §16 |
| 12 | 2026-11-30 | All nine `--prefix-cache*` flags stay. | Previous design §4.3 | §13 |
| 13 | 2026-11-30 | Removed without aliases: `--paged-kv-pool-mode`, `--paged-kv-pool-cap-mb`, `--paged-kv-pool-cap-bytes`, `--paged-kv-host-tier`, `--paged-kv-host-cap-mb`, `--paged-kv-disk`, `--paged-kv-disk-cap-mb`, `--paged-kv-disk-dir`, `--paged-kv-disk-journal`. The pool uses the prefix-cache disk budget and directory. | Previous design §4.3 | §13 |
| 14 | 2026-11-30 | `--prefix-cache-storage` takes `device`, `ram`, `disk`, `tiered`. `disabled` is removed. The default is `device`: a GPU keeps its KV on the GPU, a CPU keeps it in RAM, other tiers are opt-in. An unsupported combination refuses at startup. | Previous design §4.3 | §4.3 |
| 15 | 2026-11-30 | Each budget is the upper limit of all KV in its tier, running and idle. VRAM defaults to everything left. RAM and disk always have a finite limit. A value the machine cannot admit is refused. | Previous design §4.3 | §4.2 |
| 16 | 2026-11-30 | Nothing is added to the old ring path. It is replaced in this PR. | Previous design §4.3 | Plan step 1 |
| 17 | 2026-12-01 | The RAM and disk budget defaults stay at 4096 MB and 32768 MB. | Operator to the docs writer | §4.2 |
| 18 | 2026-12-01 | PR #67 is a full replacement of serving by one concurrent system on a paged KV cache across tiers. The documents are rewritten first, by the docs writer. | Operator to the docs writer | §1.1 |
| 19 | 2026-12-01 | No KV codec is lost. `q8_1`, `tq4` and `tq` stay supported on the new system. | Operator to the docs writer | §6.2, §6.4. Replaces line 10. |
| 20 | 2026-12-01 | The GPU pool is drafted on the PCAI host. The operator provides CUDA and ROCm hosts when it is time to test. | Operator to the docs writer | Plan step 5 |
| 21 | 2026-12-01 | Interim default, decided by the docs writer at the operator's request: `tiered` stays the default until cutover, and the pool refuses `q16_1` with a disk tier, naming `--prefix-cache-storage ram`. | Docs writer | Plan §3 |
| 22 | 2026-12-01 | Prefix entries on disk survive a restart, as on develop. | Operator to the docs writer | §7.6 |
| 23 | 2026-12-01 | The PR merges only when every case that works on develop works on the new system. No case is switched to "refused" in order to merge sooner. | Operator to the docs writer | §1.2 |
| 24 | 2026-12-01 | The VRAM and RAM budgets apply to each participant, as on develop. The disk budget applies once, to the whole server. | Operator to the docs writer | §4.2 |
| 25 | 2026-12-01 | A frame holds the attention layers that one participant owns, for one role. | Operator to the docs writer | §5.1. Makes line 6 precise. |
| 26 | 2026-12-01 | The disk store keeps one subdirectory per combination of model, codec, page geometry and participant share, creates it itself, and shares it under a lock between servers that run the same combination. | Operator to the docs writer | §7.6 |
| 27 | 2026-12-01 | Client TTLs. A TTL is a priority that lasts that long, not an expiry: time never removes a cached prefix, a longer TTL ranks hotter, every use renews it, and it runs in wall-clock time. It is read from `prompt_cache_options.ttl` (`30m`, `12h`) and from `prompt_cache_retention` (`24h`; `in_memory` counts as none). `prompt_cache_key` groups requests for accounting and never blocks reuse inside a trust domain. `cache_control` markers are not accepted, and `prompt_cache_breakpoint` is later work. | Operator to the docs writer | §7.3–7.5. Makes line 4 precise. |
| 28 | 2026-12-01 | `--paged-kv-retention-ceiling` is removed. The server does not cap the TTL a client may ask for. | Operator to the docs writer | §7.3, §13. Completes line 13: no `--paged-kv-*` flag remains. |
| 29 | 2026-12-01 | One number describes a server: `--parallel N` (default 1), the requests that run at the same time. There are no "slots": running requests share the pool. `--serving-resident-slots`, `--serving-queue-capacity` and `--serving-response-leases` are removed. Requests beyond N wait in arrival order. The waiting limit is fixed in the code at 32, with HTTP 503 beyond it. | Operator to the docs writer | §3, §13 |
| 30 | 2026-12-01 | `--prefix-cache-terminal-state` takes `on` (default) and `off`. `auto` and `always`, which did the same thing, are removed. | Operator to the docs writer | §7.2, §13 |
| 31 | 2026-12-01 | Two token sizes, both existing flags and no new one. The page size is `--prefix-cache-block-size` (64), so one block of the prefix index is one page. The prefill chunk is `--prefill-max-bucket-size` (512) and must be a multiple of the page size. Defaults stand until measured. | Operator to the docs writer | §5.1, §13. Settles how line 5 exposes page and chunk size. |
| 32 | 2026-12-01 | `--batch-size` and `--mtp-max-request-batch` are removed at cutover, without aliases. `--parallel` is the number of concurrent requests for every front end. | Operator to the docs writer | §13; plan step 7 |
| 33 | 2026-12-01 | The RAM budget default adapts when no value is given: the CPU pool grows to what one full-context request needs and shrinks to what the machine can admit, and startup reports the size. An explicit value stays exact or refused. Startup refuses when not even one full-context request fits. | Operator to the docs writer | §4.2. Refines line 17. |
| 34 | 2026-12-01 | The exchanges between host and GPU in design §10.1 (admission, cancellation, window grant, one result per output window) are within the host-boundary rule of `AGENTS.md` as it stands; no rule change is needed to proceed. One clarifying sentence goes into `AGENTS.md` and the architecture instruction together with the GPU serving code. | Operator to the docs writer | §10.1; plan step 5.1. Settles lines 1 and 2. |
| 35 | 2026-12-01 | The KV of a generated answer may back a later request's prefix only where it is proved, per backend and codec, that generation and a prompt pass write identical bytes. Otherwise prefix entries cover the prompt only, as on develop. Not required for the merge. | Operator to the docs writer | §7.2; plan step 9 |
| 36 | 2026-12-01 | If a request carries both TTL fields, the longer TTL applies. | Operator to the docs writer | §7.3 |
| 37 | 2026-12-01 | "Nothing is lost" is measured against what is on develop. Models that are coming, DeepSeek-V4 first, are considered in the design now, so that they fit the pool when they arrive. | Operator to the docs writer | §6.6; plan, "Coming: DeepSeek-V4" |
| 38 | 2026-12-01 | The CPU attention and codec kernels this PR rewrites fix their own arithmetic order, so bytes no longer depend on compiler choices. Develop's attention results change once in the last bits; against develop these kernels are judged by KLD and throughput, and byte equality is required inside the new system. No global contraction flag. | Operator to the docs writer, on a question from plan step 3.1 | §6.3; plan step 3.1b |
| 39 | 2026-12-01 | Intended merge order: `feat/native-quantised-file-density-storage`, then `qfn-megakernels`, then `feat/deepseek-v4-flash-vision` redone on it, then this PR. This PR is rebased after each. The plan's steps do not change, only how they are worked through. | Operator to the docs writer | Plan, "Merge order and rebases". With line 23, DeepSeek-V4 has to run on the new system before this PR merges. |
| 40 | 2026-12-01 | batch-inference-eval reviews and coordinates the implementation of this PR and no longer implements; a review covers only what an implementer has landed. There are two implementers: the serving implementer (Mac) for steps 1 and 2, and the kernel and codec implementer (PCAI) for step 3 and for hybrid and MTP in step 4. | Operator, relayed by batch-inference-eval | Plan §4 |
| 41 | 2026-12-01 | Two more implementers work on the PCAI host, in parallel with the kernel and codec implementer: one for step 4 slice M1 (MTP on dense models, CPU), one for MoE on CPU without Qwen4exp. The kernel and codec implementer keeps step 3, H2 and H3. M2 (MTP with hybrid models) goes to the M1 implementer after M1, because every real MTP checkpoint is hybrid. Qwen4exp stays unassigned. | Operator, relayed by batch-inference-eval | Plan §4. Changes the step 4 owners of line 40. |

Points that are still open, if any, are in the design, §17.
