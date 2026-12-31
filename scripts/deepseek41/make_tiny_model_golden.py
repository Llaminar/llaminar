"""Regenerate deepseek41_tiny_model_golden.inc: logits and shortlists of a tiny model from the Python reference.

The weights are a pure function of tensor name and index, implemented here and in the C++ test, so the fixture
holds expectations only.

Stored state is rounded coarsely. A value that lies on a rounding boundary makes the expectation depend on the last
bit of a sum, so two correct implementations may disagree visibly. SALT therefore names a model for which the
reference takes the same rounding, selection and routing decisions in FP32, in FP64 and under small weight noise.
The search uses the reference only, never the engine under test, and generation fails if SALT stops qualifying.

Usage: make_tiny_model_golden.py <output> [--search]
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import reference.deepseek41 as reference  # noqa: E402
from reference.deepseek41 import DeepSeekV41Config, DeepSeekV41Reference, DictWeights  # noqa: E402

VOCAB = 50
LENGTH = 61  # Tokens of the byte-identity tests.
CHECKED = 14  # Leading rows compared with the reference; the last two have four candidate blocks and keep three.
SALT = 3
MASK = (1 << 64) - 1


def uniform(name, count):
    """SplitMix64 over FNV-1a(name) + index, mapped to [-1, 1) with 24 bits."""
    seed = 0xCBF29CE484222325
    for byte in f"{SALT}:{name}".encode():
        seed = (seed ^ byte) * 0x100000001B3 & MASK
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + (np.arange(count, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(40)).astype(np.float32) * np.float32(2.0**-23) - np.float32(1)


def tiny():
    layers = 8
    c = DeepSeekV41Config(
        n_layer=layers, n_embd=64, n_head=4, head_dim=64, rope_dim=16, o_groups=2, o_lora_rank=16, window=4,
        ratios=[0, 2, 2, 2, 1, 1, 1, 1], kv_sources=[1, 3, 4], index_sources=[1, 3, 4, 6], index_heads=4, index_dim=32,
        index_topk=5, candidate_source=4, candidate_blocks=3, candidate_size=4, n_expert=6, n_expert_used=2,
        route_scale=1.5, swiglu=[10.0] * layers, swiglu_shared=[10.0] * layers, hc=4, sinkhorn=20, hc_eps=1e-6,
        norm_eps=1e-20, rope_base=1e4, compress_base=1.6e5, rope_factor=16.0, rope_context=64, beta_fast=32.0,
        beta_slow=1.0, engram_layers=[0, 2], engram_ngram=3, engram_heads=2,
        engram_multipliers=[12345677, 7654321, 1111111, 9999991, 3333333, 5555555],
        engram_offsets=[0, 11, 24, 41, 60, 83, 112, 143], engram_primes=[11, 13, 17, 19, 23, 29, 31, 37], engram_pad=2,
        engram_map=[t // 2 for t in range(VOCAB)])
    t = {}

    def matrix(name, *shape):
        scale = np.float32(1.75) / np.float32(np.sqrt(np.float32(shape[-1])))
        t[name] = torch.from_numpy((uniform(name, int(np.prod(shape))) * scale).reshape(shape))

    def gain(name, *shape):
        t[name] = torch.from_numpy((uniform(name, int(np.prod(shape))) * np.float32(0.25) + np.float32(1)).reshape(shape))

    def bias(name, *shape):
        t[name] = torch.from_numpy(uniform(name, int(np.prod(shape))).reshape(shape))

    d, hd, rank = c.n_embd, c.head_dim, 32
    matrix("token_embd.weight", VOCAB, d), matrix("output.weight", VOCAB, d), gain("output_norm.weight", d)
    matrix("per_layer_token_embd.weight", 180, 8)
    for i in range(layers):
        p = f"blk.{i}."
        for part in ("attn", "ffn"):
            matrix(p + f"hc_{part}_fn.weight", 24, 4 * d), bias(p + f"hc_{part}_base.weight", 24)
            gain(p + f"hc_{part}_scale.weight", 3), gain(p + f"{part}_norm.weight", d)
        matrix(p + "attn_q_a.weight", rank, d), gain(p + "attn_q_a_norm.weight", rank)
        matrix(p + "attn_q_b.weight", c.n_head * hd, rank)
        matrix(p + "attn_kv.weight", hd, d), gain(p + "attn_kv_a_norm.weight", hd), bias(p + "attn_sinks.weight", c.n_head)
        matrix(p + "attn_output_a.weight", 32, c.n_head * hd // 2), matrix(p + "attn_output_b.weight", d, 32)
        if i in c.kv_sources:
            matrix(p + "attn_compressor_kv.weight", hd, d), matrix(p + "attn_compressor_gate.weight", hd, d)
            gain(p + "attn_compressor_norm.weight", hd), gain(p + "indexer.k_norm.weight", c.index_dim)
            matrix(p + "indexer.attn_k.weight", c.index_dim, hd)
        if i in c.index_sources:
            matrix(p + "indexer.attn_q_b.weight", c.index_heads * c.index_dim, rank)
            matrix(p + "indexer.proj.weight", c.index_heads, d)
        if i in c.engram_layers:
            matrix(p + "engram_kv.weight", 5 * d, 32), gain(p + "engram_gate.weight", 4, d)
        matrix(p + "ffn_gate_inp.weight", c.n_expert, d), bias(p + "exp_probs_b.bias", c.n_expert)
        for role, shape in (("gate", (48, d)), ("up", (48, d)), ("down", (d, 48))):
            matrix(p + f"ffn_{role}_exps.weight", c.n_expert, *shape), matrix(p + f"ffn_{role}_shexp.weight", *shape)
    return c, DictWeights(t)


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
    tokens = ((uniform("tokens", LENGTH) + 1) * 0.5 * VOCAB).astype(int).tolist()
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
        raise SystemExit(f"set SALT = {found}")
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
