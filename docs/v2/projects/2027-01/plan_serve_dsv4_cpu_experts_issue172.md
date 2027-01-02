# Plan: serve DeepSeek-V4 with experts on CPUs (issue #172)

- **Issue:** [#172](https://github.com/Llaminar/llaminar/issues/172)
- **Model:** DeepSeek-V4-Flash-Vision-Exp, UD-Q8_K_XL, text only
- **Baseline:** `master` at `e8fa8551d`. The facts below were read there; nothing of this plan is built or run
- **Order:** after step 1a of #171, which brings this placement back within the kernel limit
- **Branch and PR:** `feat/dsv4-serve-cpu-experts`, own PR on top of #173. Worktree `~/llaminar-172`, once step 1a has left it
- **Status:** A, B and C are implemented. Checked on the first six layers with real weights, two H100 and two CPU sockets. The
  complete model and the speed are open, see [Result](#result). The tables below describe the state before the change

## Goal

`llaminar2 serve` answers on two H100 (tensor parallel) plus two CPU sockets, for 1, 4 and 8 parallel requests, with
expert movement off and dynamic. Tokens are identical to the one-request path. DSpark and DeepSeek-V4.1 are out of scope.

## What blocks it

| # | Fact | Where |
|---|---|---|
| 1 | A session is admitted only with one rank, one tier and one domain | `planning/ResolvedRankOrchestration.cpp:919` |
| 2 | The decode kernel for hosted rows is for whole experts on one GPU. Here both GPUs split each expert, and the code rejects hosted tickets for that | `DeepSeekV4PostAttentionLowering.cpp:794`, `CUDADeepSeekV4PackedDecodePostAttention.inc:697` |
| 3 | Several rows cannot run on a layer with this split (`flowShape()` excludes `mapped_`) | `DeepSeekV4PostAttentionLowering.cpp:1171` |
| 4 | A serving window is one loop on the GPU, and that loop refuses work served by the host | `DeviceGraphExecutor_GraphCapture.cpp:683` |
| 5 | The outbound ticket publishes the value 1 once per launch, so a second step in a launch would reuse an old signal | `MoEOverlaySparseCollective.cpp:436`, `:618` |
| 6 | The other CPU rank learns about work from one ticket per launch. It has no serving command | `OrchestrationRunnerRuntime.cpp:2137` |
| 7 | GPU sessions return before expert maintenance runs | `OrchestrationRunnerRuntime.cpp:3128` |

**No fact blocks the start except the order.** #148 and #160 are open and both change `ResolvedRankOrchestration.cpp`, so expect a
small conflict in admission. They do not change what has to be built.

## Design

**One step per launch for this placement.** The GPU plans the step, the host starts the matching body with its CPU
service, and the GPU samples and commits. `beginHostedWindowGraphSequence()` was written for this and has no caller. Placements
without CPU experts keep the loop on the GPU.

The cost is one host turn per step, where the GPU loop runs up to 8 steps per launch. Measure it at `--parallel 1` against
`benchmark` before going further. If it is too slow, the tickets must count up on the device.

### A. Decode, up to 8 requests

1. Several rows on a layer with split experts: write raw fragments and the shared part per row, without the local fold.
2. Size tickets and CPU shapes by seats, not by `batch_size` or `speculative_target_rows`.
3. Split the window into plan, body and finish for this placement.
4. Let the one-request launch carry M requests with one row each.
5. Add a serving command for the other rank. An idle server sends nothing.
6. Run expert maintenance after each window, with the tokens of all requests counted together.
7. Price the CPU tickets and the additional bodies in the memory plan.

### B. Prompt chunks

Reuse the prefill hand-over of step 1a. Chunk sizes must match the CPU schedule (`overlay_prefill_schedule.bucket_rows`), and the
coordinator must accept prompt chunks between decode steps.

### C. Admission

Open the session for this placement last, because decode alone cannot answer a real prompt.

**First change of the PR, independent of the rest:** refuse unsupported placements **before** loading the model, and correct the
`serve` example in `DEEPSEEK_V4.md`.

## Proof

- M rows equal M serial rows byte for byte, for M from 1 to 8, including steps without CPU experts.
- An epoch change between windows, cancel, abort of one rank, and replay after reset.
- `serve` tokens equal `benchmark` tokens for 1, 4 and 8 requests, with movement off and dynamic.
- Speed with dynamic movement is measured only on a build with the fixes of #171: today movement slows decode by 6%.

## Risks

- **Hangs:** both GPUs must run the same body. If one fails while the CPU waits, the GPU exchange, both tickets and the MPI
  command must all be aborted.
- **Kernel limit:** the kernel count of a serving body with CPU hand-over is unknown.

## Result

| Proof | State |
|---|---|
| 1 to 8 requests together, one cancelled, and a new session, against each request alone: tokens and logits | 0 of 51 requests differ, movement off and dynamic (placements 1 to 32) |
| Tokens of the session against the one-request path | identical for 8 prompts of 1 to 700 tokens, 48 tokens each |
| `serve` over HTTP, dynamic movement: 8 requests at once, a client that leaves, cached prefixes | all answers equal those given alone |
| A refused body, or a card that does not launch (small test model) | the session ends at once, the other card is released, and the abort for the other ranks is called once |
| A failure while real CPU ranks wait | open |
| Logits of the session against the one-request path | not compared |
| Complete model of 43 layers, `--parallel` 1, 4 and 8 | open |
| Speed at `--parallel 1` against `benchmark` | open. It decides whether one host turn for each step is good enough |

**What the plan did not foresee**

- **A prompt piece of one row needs its own body.** Its arithmetic is that of a prefill, not of a decode.
- **The kernel limit holds,** but only because the hand-over kernel of #173 also takes decode rows, and because history and output
  of the attention share one launch. That joined kernel has no replay of its own yet; it is covered by the runs above.
- **Planning has side effects.** The host loop first planned once more behind the last step of a window. That lost staged rows, and
  with few pages suspended requests waited for ever. `next()` now leaves a complete window alone, and the rule tests check it.
- **Movement runs between windows,** not between the steps of one.
