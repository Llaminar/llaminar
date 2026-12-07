# Fixture provenance

Both binary fixtures were extracted from the qualification run of the model
`DeepSeek-V4-Flash-Vision-Exp-UD-IQ3_XXS-00001-of-00004.gguf` on Spark .80
(GB10/SM121) and are used only as frozen numeric inputs for the focused
M=256/768 arithmetic replay.

## Source model

- General name: `DeepSeek V4 Flash Vision Exp`
- Base model organization: `Deepseek Ai`
- Base model repo: `https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`
- Quantization: unsloth (`UD-IQ3_XXS`), repo metadata `general.repo_url=https://huggingface.co/unsloth`
- License (GGUF `general.license`): **mit**

MIT licensed; small extracted numeric slices are redistributable under the
same license terms. No proprietary or otherwise restricted content is
included.

## Files

- `hc_headmix_row12977.f32` — 16,384 little-endian FP32 values = the saved
  logical row 12977 (final live prompt row) of the layer-42 FFN residual
  trunk, captured from
  `arms/bucket-512/boundary/boundary-layer42_FFN_RESIDUAL.f32` (row 12977)
  in the A1 boundary-run evidence
  (`raw/qfn-a1-boundary-rows-628e0887/`). Activation data computed from the
  model, not an original weight.
- `output_hc_fn_weight.f32` — 4×16,384 little-endian FP32 values = the
  `output_hc_fn.weight` tensor of that model (DSV4 terminal head-mix matrix
  `[4, 16384]`), read from shard 2 of the GGUF. Original model weight slice.

SHA256SUMS in this directory record the exact committed bytes. Neither file
is a corpus payload; they are focused numeric regression fixtures (320 KB
total) replayed through the production fixed-order projection body.
