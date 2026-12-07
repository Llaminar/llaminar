# DeepSeek-V4 bring-up tooling

DeepSeek-V4 (Flash / Flash-Vision-Exp) bring-up and regression tools. The
optional generators produce the tiny checkpoint and oracle dumps used by the
parity tests. The real-image regression requires an admitted CUDA device,
explicit checkpoint and original fixture.

| File | Purpose |
|---|---|
| `make_tiny_checkpoint.py` | Writes a tiny random checkpoint in DeepSeek's original layout (FP8 e4m3 128x128 blocks + UE8M0 scales, MXFP4 routed experts, BF16/F32 small tensors, vision tower + aligner) with the real tokenizer, from the production `config.json`. |
| `slice_gguf_layers.py` | Writes a single-file GGUF holding the first N main layers of a (split) DeepSeek-V4 GGUF, keeping every kept tensor byte for byte; used to produce small runnable test models on hosts that cannot admit the full checkpoint. |
| `llamacpp_dump.cpp` | llama.cpp oracle: prefill + greedy decode, writing selected graph tensors (regex on ggml node names) and last-row logits as `.npy`. |
| `compare_reference_llamacpp.py` | Compares `python/reference/deepseek4.py` against a llama.cpp dump (per-step logits, per-layer prefill stages). |
| `gguf_remote_types.py` | Lists tensor types of remote GGUF shards with HTTP range reads only (no download). |

## Real CUDA image-prefix extension regression

Run this focused test with the normal CUDA Release runtime on a GPU that can
admit the four-shard `UD-IQ3_XXS` checkpoint. Use the `final-messages.json` and
`mirror.png` files from the PR #71 Vision extension evidence (their exact
hashes, the checkpoint shards and the BF16 projector are pinned by the test).
The test verifies those inputs locally; it does not fetch models or fixtures.

```bash
python3 scripts/deepseek4/test_vision_prefix_extension.py \
  --runtime /build/Release/llaminar2 \
  --model /models/UD-IQ3_XXS/DeepSeek-V4-Flash-Vision-Exp-UD-IQ3_XXS-00001-of-00004.gguf \
  --mmproj /models/mmproj-BF16.gguf \
  --messages /fixture/final-messages.json --mirror /fixture/mirror.png \
  --device 0 --ports 18871 18872 --output /fresh/vision-extension
```

Use a reserved CUDA endpoint and two distinct loopback ports. The two
sequential servers have independent, fresh persistence roots beneath the
output directory. They compare cold 318-token prefill with a 208-token device-hot restore
and 110-token extension, including exact greedy choices past the previously
observed tenth-token divergence. The warm lifetime also checks a repeated
same-image hit and a mirrored-image miss. Both servers must retire physical
CUDA allocations to zero. This explicit real-model test is not a model-free
preflight check, logits comparison, or RAM/disk qualification.

## Layer slice tool

`slice_gguf_layers.py` writes one single-file GGUF holding the first N main
layers of a (split) DeepSeek-V4 GGUF:

```bash
python scripts/deepseek4/slice_gguf_layers.py \
  /models/...-00001-of-00005.gguf dsv4-first6.gguf 6
```

Kept tensors are copied byte for byte with their original name, shape and
type; `<arch>.block_count` and the per-layer arrays are cut to N and every
`split.*` key is dropped, so the result no longer declares shard siblings. A
receipt JSON next to the output records the source, N and the SHA-256.

**The result is a TEST model, not the released model.** It holds real layer
shapes and real layer weights, but the output head follows layer N-1 instead
of the final layer, so its logits are not the released model's and results on
it must never be presented as real-model accuracy.

## Tiny model recipe

```bash
# Inputs: config.json, tokenizer.json, tokenizer_config.json and
# generation_config.json from deepseek-ai/DeepSeek-V4-Flash-Vision-Exp.
python scripts/deepseek4/make_tiny_checkpoint.py --ref <hf-dir> --out <tiny-hf>
python <llama.cpp>/convert_hf_to_gguf.py <tiny-hf> --outfile dsv4-tiny-mxfp4.gguf
python <llama.cpp>/convert_hf_to_gguf.py <tiny-hf> --mmproj --outtype f32 \
    --outfile mmproj-dsv4-tiny-f32.gguf
```

The tiny geometry keeps every structural feature of the release model:
6 layers with compress ratios `[0, 0, 4, 128, 4, 128]`, 3 hash-routed layers,
`hc_mult=4`, 16 experts (top-6), a 16-token window and `index_topk=8` so a few
hundred prompt tokens exercise both the CSA indexer selection and HCA blocks.
`head_dim` (256) must differ from `index_head_dim` (128): llama.cpp b12079
divides by zero in its KV-cache rotation setup when they are equal.
`vision_n_layers` must be at least 3 because the converter maps `aligner.w{bid}`
only for `bid < vision_n_layers`.

## Tiny DSpark draft and CPU oracle

DSpark weights are part of Vision-Exp's `mtp.0..2` checkpoint namespace.
Generate the tiny pair from the same directory with llama.cpp revision
[`15fcfc7357f8de73671d39e7d8c594e1beb3052d`](https://github.com/ggml-org/llama.cpp/tree/15fcfc7357f8de73671d39e7d8c594e1beb3052d).
This pin accepts the native `*.scale` FP8 layout: the generic FP8 admission
added in llama.cpp #28898 rejects that spelling before V4 dequantization.
Do not rename the source tensors or disable that validation to export this fixture.

```bash
python scripts/deepseek4/make_tiny_checkpoint.py --dspark --ref <hf-dir> --out <tiny-hf>
python <llama.cpp>/convert_hf_to_gguf.py <tiny-hf> --no-nextn --outfile target.gguf
python <llama.cpp>/convert_hf_to_gguf.py <tiny-hf> --dspark \
    --target-model-dir <tiny-hf> --outfile draft.gguf
```

The `--dspark` generator option preserves the text and vision tensor draws.
The converter writes `general.architecture=dflash`, `dflash.block_count=3`,
`dflash.block_size=5`, `dflash.target_layers=[4,5,6]` (one-based boundaries
of zero-based target outputs `[3,4,5]`), and `tokenizer.ggml.mask_token_id=128799`.
The pinned V4 exporter does not write `dflash.sample_from_anchor` or
`dflash.has_confidence_head`: anchor sampling is the V4 runtime default and
`conf_proj.weight` carries the confidence projection. The rank is 64 from
`markov_w1.weight`, not a GGUF key. The draft uses the target embeddings and
output weights; neither is written to the draft.

The oracle emits versioned JSON with the greedy and seeded streams, draft and
verifier rows, accept/consume counts, and raw confidence scores. `--dump` also
exports intermediate arrays. The embedded preflight trace is the concatenation
of the greedy/seeded reports from the commands below (generator seed 1234,
request seed 42, three transactions, Torch 2.11.0+cpu). The two prompts are on
opposite sides of the 16-row window boundary.

```bash
python -m python.reference.deepseek4_dspark --main target.gguf --draft draft.gguf \
    --out trace-short.json --tokens 11 23 42 97
python -m python.reference.deepseek4_dspark --main target.gguf --draft draft.gguf \
    --out trace-wrapped.json --tokens 11 23 42 97 1 4 7 11 21 41 61 81 101 121 141 161 181
```

`V2_Integration_DeepSeekV4DSparkSamplerReplay` replays the embedded compact
rows through the production CPU sampling and serial-equivalent verifier
primitives. It checks token draws, accepted/consumed counts, commitment and the
reported serial output. The oracle recomputes from committed history for
independence; it is not an engine execution path. Neither the oracle nor the
sampler replay qualifies native DSpark model forward, production grouped
projection arithmetic, or bitwise logits across Torch GEMM shapes.

**Later economy work.** In vLLM
[`683e390ccc35`](https://github.com/vllm-project/vllm/tree/683e390ccc35d53b5b6f96f8ed7fd6bb394e4fe4),
`vllm/v1/spec_decode/dynamic/utils.py` reads inclusive `(start, end, K)` ranges,
rejects overlap, carries the previous K into gaps and the final K through the
admitted tail, and caps K at the configured maximum. Thus `[[1,2,5],[3,4,3],[5,8,2]]`
uses K=2 above 8; an explicit K=0 range is needed to turn drafting off. In that
revision the GPU model runner passes K to `DFlashSpeculator.propose` (inherited
by DSpark); positive K retains the configured-width proposal forward, while
K=0 skips that query pass and still publishes context KV. The model runner
limits published proposals to K. Recheck these semantics for the pinned
integration revision before selecting Llaminar's own M2 policy; this fixture
always proposes and verifies five rows and does not implement a schedule.

## Oracle dump

```bash
g++ -O2 -std=c++17 scripts/deepseek4/llamacpp_dump.cpp \
    -I<llama.cpp>/include -I<llama.cpp>/ggml/include \
    -L<llama.cpp>/build/bin -lllama -lggml -lggml-base \
    -Wl,-rpath,<llama.cpp>/build/bin -o dsv4_dump
./dsv4_dump -m dsv4-tiny-mxfp4.gguf -o dump_dir -f prompt.txt -n 8 \
    -r '(result_output|hc_attn_pre-[0-9]+|attn_out-[0-9]+|ffn_out-[0-9]+|lid_top_k-[0-9]+|.*compress.*)'
python scripts/deepseek4/compare_reference_llamacpp.py --gguf dsv4-tiny-mxfp4.gguf --dump dump_dir
```

The lightning-indexer top-k is a discrete selection. llama.cpp quantizes
activations for Q8_0 matmuls and stores indexer keys in F16, so near-tied
candidates can be selected differently from an FP32 evaluation. Compare
selections with a near-tie tolerance, not exact set equality.
