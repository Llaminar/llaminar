# Fixture provenance

Two numeric fixtures live in this directory as frozen inputs for the focused
M=256/768 arithmetic replay. Neither is a corpus payload; both are small
focused regression fixtures (320 KB total).

## Source model

- General name: `DeepSeek V4 Flash Vision Exp`
- Base model organization: `Deepseek Ai`
- Base model repo: `https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`
- Quantization: unsloth (`UD-IQ3_XXS`), repo metadata `general.repo_url=https://huggingface.co/unsloth`
- License: the originating model repository's `LICENSE` file is the MIT
  license text with the verbatim notice `Copyright (c) 2023 DeepSeek`
  (fetched from
  `https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/raw/main/LICENSE`).
  The redistributed copy in `LICENSES/` is the identical text. The GGUF
  `general.license=mit` metadata agrees.

## Files

- `output_hc_fn_weight.f32` — 4×16,384 little-endian FP32 values = the
  `output_hc_fn.weight` tensor of that model (DSV4 terminal head-mix matrix
  `[4, 16384]`), read from shard 2 of the GGUF. Original model weight slice,
  redistributed together with the verbatim originating MIT notice in
  `LICENSES/DeepSeek-V4-Flash-Vision-Exp-MIT.txt` (the MIT condition requires
  the copyright + permission notice to accompany copies). sha256
  `95041712a501c5321d67139289c05fd783a20e8294d95a82ae3f03f422df4e8a`.

- `hc_headmix_synthetic_row.f32` — 16,384 little-endian FP32 values generated
  by a documented deterministic SplitMix64 tape (seed `0x5EEDA1`, 24-bit
  mantissa extended to the same `[-2,2]` range as the qualified head-mix
  activations). **Not** derived from model weights or from any private
  serving tape. The original A1 saved activation row (logical row 12977 of
  the frozen 12,978-ID prompt) was intentionally NOT committed: it derives
  from a private serving tape whose prompt-content clearance is uncertain,
  and prompt IDs must not be published. The M-invariance property under test
  (byte-identical rows across M, fp64-oracle envelope) is independent of the
  activation values; the qualified real-operand replay evidence from .80
  remains in the evidence tree
  (`raw/qfn-a1-fix-minvariant-195e70c7/`), outside this repository. sha256
  `9c34113c4106d07804661172340b97231399acd51224c41ce4853b40aa0853ad`.

## Redistribution clearance

The committed prompt-tape-derived activation was removed and replaced by the
clean reproducible fixture; no prompt text or prompt IDs are published in
this repository. Model-derived numeric slices are limited to the MIT-licensed
weight tensor with its MIT notice. If broader redistribution is ever needed,
the model license and the local serving-tape policy must be re-checked
separately.
