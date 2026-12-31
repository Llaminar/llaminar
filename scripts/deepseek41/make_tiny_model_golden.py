"""Regenerate deepseek41_tiny_model_golden.inc: logits and shortlists of a tiny model from the Python reference.

The weights come from tiny_model.py, so the fixture holds expectations only.

Stored state is rounded coarsely. A value that lies on a rounding boundary makes the expectation depend on the last
bit of a sum, so two correct implementations may disagree visibly. tiny_model.SALT therefore names a model for which the
reference takes the same rounding, selection and routing decisions in FP32, in FP64 and under small weight noise.
The search uses the reference only, never the engine under test, and generation fails if SALT stops qualifying.

Usage: make_tiny_model_golden.py <output> [--search]
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import reference.deepseek41 as reference  # noqa: E402
from reference.deepseek41 import DeepSeekV41Config, DeepSeekV41Reference, DictWeights  # noqa: E402

import tiny_model as m  # noqa: E402

SALT = m.SALT
LENGTH = 61  # Tokens of the byte-identity tests.
CHECKED = 14  # Leading rows compared with the reference; the last two have four candidate blocks and keep three.


def tiny():
    """The model of tiny_model.py for the reference."""
    config = DeepSeekV41Config(
        n_layer=m.LAYERS, n_embd=m.HIDDEN, n_head=m.HEADS, head_dim=m.HEAD_DIM, rope_dim=m.ROPE_DIM, o_groups=m.OUTPUT_GROUPS,
        o_lora_rank=m.OUTPUT_RANK, window=m.WINDOW, ratios=m.RATIOS, kv_sources=m.KV_SOURCES, index_sources=m.INDEX_SOURCES,
        index_heads=m.INDEX_HEADS, index_dim=m.INDEX_DIM, index_topk=m.INDEX_TOP_K, candidate_source=m.CANDIDATE_SOURCE,
        candidate_blocks=m.CANDIDATE_BLOCKS, candidate_size=m.CANDIDATE_SIZE, n_expert=m.EXPERTS, n_expert_used=m.EXPERTS_USED,
        route_scale=m.ROUTE_SCALE, swiglu=[m.SWIGLU_LIMIT] * m.LAYERS, swiglu_shared=[m.SWIGLU_LIMIT] * m.LAYERS, hc=m.STREAMS,
        sinkhorn=m.SINKHORN, hc_eps=m.HC_EPS, norm_eps=m.NORM_EPS, rope_base=m.ROPE_BASE, compress_base=m.COMPRESS_ROPE_BASE,
        rope_factor=m.ROPE_FACTOR, rope_context=m.CONTEXT, beta_fast=m.BETA_FAST, beta_slow=m.BETA_SLOW,
        engram_layers=m.ENGRAM_LAYERS, engram_ngram=m.ENGRAM_ORDER, engram_heads=m.ENGRAM_HEADS,
        engram_multipliers=m.ENGRAM_MULTIPLIERS, engram_offsets=m.ENGRAM_OFFSETS, engram_primes=m.ENGRAM_PRIMES,
        engram_pad=m.ENGRAM_PAD, engram_map=m.ENGRAM_MAP)
    return config, DictWeights({t.name: torch.tensor(t.values(SALT)).reshape(t.shape) for t in m.tensors()})


def decisions(config, weights, tokens, dtype, noise=0.0, seed=1):
    """Every discrete choice of one forward, and its logits."""
    generator = torch.Generator().manual_seed(seed)
    cast = {k: v.to(dtype) * (1 + noise * (2 * torch.rand(v.shape, generator=generator, dtype=torch.float64) - 1)).to(dtype)
            for k, v in weights.tensors.items()}
    made, picks = [], {}
    originals = reference.quant_e4m3, reference.quant_e2m1

    def record(quantize):
        def wrapped(x, *args):
            y = quantize(x, *args)
            made.append(y.double())
            return y
        return wrapped

    def capture(name, value):
        if name.endswith(("shortlist", "experts")):
            made.append(value.sort(-1).values.double() if name.endswith("experts") else value.double())
        if name.endswith("shortlist"):
            picks[name] = value

    reference.quant_e4m3, reference.quant_e2m1 = map(record, originals)
    try:
        logits = DeepSeekV41Reference(config, DictWeights(cast), capture=capture).forward(tokens)
    finally:
        reference.quant_e4m3, reference.quant_e2m1 = originals
    return made, picks, logits


def evaluate():
    """Expectation of the current SALT, or None when a decision depends on the arithmetic."""
    config, weights = tiny()
    tokens = [int((v + 1) * 0.5 * m.VOCAB) for v in m.uniform("tokens", LENGTH, SALT)]
    made, picks, logits = decisions(config, weights, tokens[:CHECKED], torch.float32)
    # Serial FP32 sums over 256 terms differ from torch by several units in the last place.
    for dtype, noise, seed in ((torch.float64, 0.0, 0), (torch.float64, 7e-7, 1), (torch.float64, 7e-7, 2), (torch.float64, 7e-7, 3)):
        other = decisions(config, weights, tokens[:CHECKED], dtype, noise, seed)[0]
        if any((a - b).abs().max() > 1e-6 for a, b in zip(made, other)):
            return None
    return config, tokens, picks, logits.numpy()


def qualifies(salt):
    global SALT
    SALT = salt
    return evaluate() is not None


def main():
    if "--search" in sys.argv:
        found = next(salt for salt in range(1 << 20) if qualifies(salt))
        raise SystemExit(f"set SALT = {found} in tiny_model.py")
    result = evaluate()
    if result is None:
        raise SystemExit("SALT does not name a model with stable rounding; run with --search")
    config, tokens, picks, logits = result
    selected = []
    for layer in config.index_sources:
        for row in picks[f"L{layer}.shortlist"]:
            ids = row.nonzero().flatten().tolist()
            selected += ids + [-1] * (config.index_topk - len(ids))
    out = ["// Generated by scripts/deepseek41/make_tiny_model_golden.py. Do not edit.",
           f"constexpr int kSalt = {SALT};",
           f"constexpr int kTokens[] = {{{','.join(map(str, tokens))}}};",
           f"constexpr int kSelected[] = {{{','.join(map(str, selected))}}}; // [index layer][row][top-k]",
           f"constexpr float kLogits[] = {{{','.join(f'{v:.9g}f' if '.' in f'{v:.9g}' or 'e' in f'{v:.9g}' else f'{v:.9g}.f' for v in logits.reshape(-1).tolist())}}};"]
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
