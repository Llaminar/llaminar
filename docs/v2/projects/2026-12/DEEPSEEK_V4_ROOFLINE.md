# DeepSeek-V4 CUDA performance targets — Dec 20

Two H100 NVLs, local TP2, `UD-Q8_K_XL`, text only, 1,048,576 positions, no MTP.
The [prefill](DEEPSEEK_V4_PREFILL.md) and [ordinary decode](DEEPSEEK_V4_DECODE.md)
targets are independent. For each phase divide the useful resource time by the matched,
exclusive Release wall time. Neither phase is at 90%.

| Phase | Useful time | 90% requires | Historical measurement | Fraction |
|---|---:|---:|---:|---:|
| Cold 32,768 IDs, two 16,384-row chunks | 433.824 ms | ≤482.027 ms | TC8 2,003.509 ms | 21.65% |
| Sustained ordinary decode, 128 marginal forwards | 2.47777 ms/step | ≤2.75308 ms/step | Pre110 10.69640 ms/step | 23.16% |

These are different builds, **not** a qualification of the branch head. The reference prefill
includes cache harvest, not tokenization. The decode slope uses restored 32K prompts, not
speculative throughput or a short-generation average. See the linked reports for trial order,
endpoints and HTTP TTFT. No application profiling in the timing runs.

## Isolated calibration

Both cards submitted, fixed host reservation, no clock or power changes. Discard warmups;
use the best median across grids for each device. Streaming 8 GiB reads, FP32 and DP4A:
nine samples per grid (2, 4, 8, 16 CTAs/SM). Tensor products: fifteen 8192³ multiplies
with FP32 accumulation per precision, counting an FMA as two operations. Opposing peer
copies: eleven samples at each of 128 MiB and 1 GiB. Separate latency proxy: half the
dependent word round trip, including polling, with directions reversed.

| Sustained rate | CUDA:0 | CUDA:1 |
|---|---:|---:|
| HBM GB/s | 3,588.373 | 3,589.141 |
| BF16 TFLOP/s | 801.262 | 791.152 |
| E4M3 TFLOP/s | 1,555.091 | 1,541.625 |
| Scalar FP32 TFLOP/s | 54.672 | 54.612 |
| DP4A TOP/s | 120.019 | 119.768 |
| Peer GB/s per direction | 264.963 | 264.928 |
| One exchange, ns | 690.828 | 690.844 |

## Cold prefill: tensor engines limit useful work

Sum work over two window layers, 21 ratio-4 layers with selection and 20 exhaustive
ratio-128 layers. Count `2 × live rows × K × N` for each matrix result. Each rank owns
32 × 512 query channels and four output groups. Count the replicated normalized and
compressed state projections required by this topology. Count only six useful router
logits on each of the first three hash layers, 256 otherwise. Count three products per
expert with local width 1,024, one shared and six routed. Do not count extra rounding
terms, padded rows, re-reads or inactive routes.

- At zero-based position `p`, QK and PV together cost `4 × 32 × 512` FLOPs per visible
  key. Count `min(p+1, 128)` raw keys, plus `floor((p+1)/128)` exhaustive keys or
  `min(512, floor((p+1)/4))` selected keys as applicable.
- Selection is competitive from position 2,051. Charge the index query and its weight
  projection only for competitive rows, and score each visible key against 64 × 128
  channels. Across TP2 there are 645,057 distinct competitive queries and 2,807,368,704
  query/key pairs. Split useful work equally. The actual 64-row stripe map duplicates
  125 tail rows in the first chunk; 20 layers exchange IDs, layer 42 stays local. Neither
  redundant score work nor duplicated projection results raise the useful-work target.

| Per rank, TFLOP | BF16 | E4M3 |
|---|---:|---:|
| Ingress HC, normalized projections, index weights | 38.935 | — |
| Q-B, index query and score | — | 75.688 |
| Sparse QK/PV and both Wo | 134.199 | — |
| Post HC and router | 3.862 | — |
| Shared and routed Gate/Up/Down | — | 248.215 |
| **Total** | **176.996** | **323.903** |

BF16 and E4M3 compete for the same tensor engines. Add their service times on each card,
then take the slower card: 267.934 ms pre-sum and 165.890 ms post-sum. Parameter reads
alone, even one pass over all experts, cost about 22.1 ms at streaming bandwidth. That is
a sensitivity, not a count of active experts or physical HBM transactions.

The 84 BF16 and three FP32 dense reductions (embedding and both terminal sums in FP32)
require `32768 × 4096 × (84 × 2 + 3 × 4)` bytes per direction, 91.192 ms. Exchanging
15,296 rows of 512 int32 IDs per card on 20 layers costs another 2.365 ms at peak link
rate. This exchange is specific to striped selection; do not credit it as mandatory.
These are live payloads, not protocol or wire counters.

The Wo sum precedes its dependent post and the FFN sum precedes the next ingress. At
whole-chunk boundaries, serialized matrix and dense wire service alone total 525.016 ms.
Even at peak, **42.989 ms** must overlap independent work or be eliminated. Keep the
optimistic maximum across independent resources as the target rather than rewarding
serialization. Scalar work, terminal processing, synchronization and cache costs remain
in measured time. Decode instead has a provisional streaming bound of 8.891 GB per rank
per forward; the [decode ledger](DEEPSEEK_V4_DECODE.md) details its operands and gaps.

These are lower-bound models, not measured application occupancy or traffic. The profiler
safety stop remains in force. Evidence SHA-256 prefixes: cold ledger `e6ef7d9acc207ac3`,
86 layer/chunk rows `79950b7ec0c4fc9f`, independent UBSan stripe check `52ad00045d233b01`,
sustained ledger `8ba1d0ee7ea4475e`.
