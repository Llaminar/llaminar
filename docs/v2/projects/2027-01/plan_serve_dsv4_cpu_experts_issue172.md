# Plan: serve DeepSeek-V4 with experts on CPUs (issue #172)

- **Issue:** [#172](https://github.com/Llaminar/llaminar/issues/172)
- **Model:** DeepSeek-V4-Flash-Vision-Exp, UD-Q8_K_XL, text only
- **Baseline:** `master` at `e8fa8551d`. The facts below were read there; nothing of this plan is built or run
- **Order:** after step 1a of #171, which brings this placement back within the kernel limit
- **Branch and PR:** `feat/dsv4-serve-cpu-experts`, own PR on top of #173. Worktree `~/llaminar-172`, once step 1a has left it
- **Status:** A, B and C are implemented and checked on two H100 and two CPU sockets: on the first six layers in detail, and
  the complete model with movement off. Its speed is open, see [Result](#result). The tables below describe the state before the change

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
| `serve` over HTTP on six layers, dynamic movement: 8 requests at once, a client that leaves, cached prefixes | all answers equal those given alone |
| Complete model of 43 layers, `--parallel 8 -c 16384`, movement off, over HTTP | starts, and 8 requests at once get the answers they get alone, in three rounds |
| A card that does not launch, with two real ranks | the process ends after 1.6 s (card 1) and 2.0 s (card 0) |
| The rank with the other CPU experts is killed | the process ends after 1.8 s |
| Logits of the session against the one-request path | not compared |
| Complete model with dynamic movement, or with other context lengths | open |
| Speed at `--parallel 1` against `benchmark` | open. It decides whether one host turn for each step is good enough |

**Kernels of each body.** The limit is 32 + 8 for each layer, 376 for 43 layers. No body depends on its number of rows.

| Body | Card | For each layer | Besides, movement off / dynamic | 43 layers, off / dynamic |
|---|---|---:|---:|---:|
| 1 to 8 decode rows | 0 | 8 | 9 / 12 | 353 / 356 |
| 1 to 8 decode rows | 1 | 6 | 8 / 11 | 266 / 269 |
| Prompt pieces of 1 to 4,096 rows | 0 | 8 | 10 / 13 | 354 / 357 |
| Prompt pieces of 1 to 4,096 rows | 1 | 7 | 9 / 12 | 310 / 313 |

A session checks the eight for every single layer when it starts, so a few layers fail whenever the complete model would.

**What a failure costs.** It always ends the server. A failing card first releases the other one: the sums between the cards, and the
host's wait for the next CPU ticket. Without that the wait took its deadline of 30 s. Then the open command is aborted, and that ends
all ranks. A fault that no rank notices still ends at a deadline: 30 s for a ticket, 60 s for a turn.

**What the plan did not foresee**

- **A prompt piece of one row needs its own body.** Its arithmetic is that of a prefill, not of a decode.
- **Eight kernels for each layer leave no room.** The hand-over kernel of #173 also takes decode rows, and history and output of the
  attention share one launch. From six rows on a layer has more than 32 routes, and the CPU return and the route publication of the
  second card then took three kernels instead of one. Six layers hid that and 43 did not start. Both have a form for 64 routes now.
- **Planning has side effects.** The host loop first planned once more behind the last step of a window. That lost staged rows, and
  with few pages suspended requests waited for ever. `next()` now leaves a complete window alone, and the rule tests check it.
- **Movement runs between windows,** not between the steps of one.
- **Ctrl-C gives exit code 1.** The server ends in order, but `mpirun` returns 1 for every interrupted run, on all placements.

**Replay on the slice:** `V2_Integration_CUDA_DeepSeekV4ServingCPUExpertsReplay_{off,dynamic}` exist when CMake gets
`-DLLAMINAR_DSV4_SERVING_SLICE=<file>`; `scripts/deepseek4/slice_gguf_layers.py` writes the file.
