"""Structural checks of the DeepSeek-V4.1 reference on a tiny random model (CPU, no GGUF)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "python"))
from reference.deepseek41 import DeepSeekV41Config, DeepSeekV41Reference, DictWeights, quant_e2m1, quant_e4m3  # noqa: E402

VOCAB = 50


def tiny(window=4, layers=8):
    """Every structural feature: ratios 0/2/1, shared KV, shortlist reuse, candidates, Engram."""
    config = DeepSeekV41Config(
        n_layer=layers, n_embd=64, n_head=4, head_dim=64, rope_dim=16, o_groups=2, o_lora_rank=16, window=window,
        ratios=[0, 2, 2, 2, 1, 1, 1, 1], kv_sources=[1, 3, 4], index_sources=[1, 3, 4, 6], index_heads=4, index_dim=32,
        index_topk=5, candidate_source=4, candidate_blocks=3, candidate_size=4, n_expert=6, n_expert_used=2,
        route_scale=1.5, swiglu=[10.0] * layers, swiglu_shared=[10.0] * layers, hc=4, sinkhorn=20, hc_eps=1e-6,
        norm_eps=1e-20, rope_base=1e4, compress_base=1.6e5, rope_factor=16.0, rope_context=64, beta_fast=32.0,
        beta_slow=1.0, engram_layers=[0, 2], engram_ngram=3, engram_heads=2,
        engram_multipliers=[12345677, 7654321, 1111111, 9999991, 3333333, 5555555],
        engram_offsets=[0, 11, 24, 41, 60, 83, 112, 143], engram_primes=[11, 13, 17, 19, 23, 29, 31, 37], engram_pad=2,
        engram_map=[t // 2 for t in range(VOCAB)])
    c, g, t = config, torch.Generator().manual_seed(7), {}

    def rand(*shape):
        return torch.randn(*shape, generator=g) / math.sqrt(shape[-1])

    d, hd, rank = c.n_embd, c.head_dim, 32
    t["token_embd.weight"], t["output.weight"] = rand(VOCAB, d), rand(VOCAB, d)
    t["output_norm.weight"] = torch.ones(d)
    t["per_layer_token_embd.weight"] = rand(180, 8)
    for i in range(layers):
        p = f"blk.{i}."
        for part in ("attn", "ffn"):
            t[p + f"hc_{part}_fn.weight"] = rand(24, 4 * d)
            t[p + f"hc_{part}_base.weight"] = torch.randn(24, generator=g)
            t[p + f"hc_{part}_scale.weight"] = torch.ones(3)
            t[p + f"{part}_norm.weight"] = torch.ones(d)
        t[p + "attn_q_a.weight"], t[p + "attn_q_b.weight"] = rand(rank, d), rand(c.n_head * hd, rank)
        t[p + "attn_q_a_norm.weight"], t[p + "attn_kv_a_norm.weight"] = torch.ones(rank), torch.ones(hd)
        t[p + "attn_kv.weight"], t[p + "attn_sinks.weight"] = rand(hd, d), torch.zeros(c.n_head)
        t[p + "attn_output_a.weight"] = rand(c.o_groups * c.o_lora_rank, c.n_head * hd // c.o_groups)
        t[p + "attn_output_b.weight"] = rand(d, c.o_groups * c.o_lora_rank)
        if i in c.kv_sources:
            t[p + "attn_compressor_kv.weight"], t[p + "attn_compressor_gate.weight"] = rand(hd, d), rand(hd, d)
            t[p + "attn_compressor_norm.weight"], t[p + "indexer.k_norm.weight"] = torch.ones(hd), torch.ones(c.index_dim)
            t[p + "indexer.attn_k.weight"] = rand(c.index_dim, hd)
        if i in c.index_sources:
            t[p + "indexer.attn_q_b.weight"] = rand(c.index_heads * c.index_dim, rank)
            t[p + "indexer.proj.weight"] = rand(c.index_heads, d)
        if i in c.engram_layers:
            t[p + "engram_kv.weight"], t[p + "engram_gate.weight"] = rand(5 * d, 4 * 8), torch.ones(4, d)
        t[p + "ffn_gate_inp.weight"], t[p + "exp_probs_b.bias"] = rand(c.n_expert, d), torch.zeros(c.n_expert)
        for role, shape in (("gate", (48, d)), ("up", (48, d)), ("down", (d, 48))):
            t[p + f"ffn_{role}_exps.weight"] = rand(c.n_expert, *shape)
            t[p + f"ffn_{role}_shexp.weight"] = rand(*shape)
    return config, DictWeights(t)


class DeepSeekV41ReferenceTest(unittest.TestCase):
    TOKENS = [int(v) for v in np.random.default_rng(3).integers(0, VOCAB, 61)]

    def test_prefix_is_causal(self):
        """A longer prompt must not change earlier rows; incremental inference depends on it.

        Stored-KV rounding is off: it turns 1e-6 of batch-size dependent matmul noise into a full
        E4M3 step at a rounding boundary, which is a property of torch here and not of the model.
        """
        model = DeepSeekV41Reference(*tiny(), qat=False)
        whole = model.forward(self.TOKENS)
        for length in range(1, len(self.TOKENS)):
            torch.testing.assert_close(model.forward(self.TOKENS[:length])[-1], whole[length - 1], rtol=0, atol=2e-5)

    def test_bounded_suffix_equals_full_recompute(self):
        config, weights = tiny()
        for length in (1, 3, 17, 60, 61):
            full = DeepSeekV41Reference(config, weights)
            expected = full.forward(self.TOKENS[:length])[-1:]
            bounded = DeepSeekV41Reference(config, weights)
            torch.testing.assert_close(bounded.forward(self.TOKENS[:length], bounded=True), expected, rtol=0, atol=2e-5)
        self.assertEqual(bounded.layer_rows, [61, 61, 61, 61, 10, 7, 4, 1])

    def test_bounded_suffix_cannot_be_shorter(self):
        """One row less than the stated bound changes the answer, so the bound is tight."""
        config, weights = tiny()
        expected = DeepSeekV41Reference(config, weights).forward(self.TOKENS)[-1:]
        original = config.suffix_inputs
        config.suffix_inputs = lambda layer, length: max(1, original(layer, length) - (layer == 5))
        short = DeepSeekV41Reference(config, weights).forward(self.TOKENS, bounded=True)
        self.assertGreater((short - expected).abs().max().item(), 1e-4)

    def test_quantizers(self):
        x = torch.zeros(1, 32)
        x[0, 0], x[0, 1], x[0, 2] = 6.0, 1.25, 2.5
        self.assertEqual(quant_e2m1(x, 32, False)[0, :3].tolist(), [6.0, 1.0, 2.0])
        self.assertEqual(quant_e2m1(torch.zeros(1, 16), 16, True).abs().max().item(), 0.0)
        y = torch.randn(3, 64)
        self.assertTrue(torch.equal(quant_e4m3(quant_e4m3(y)), quant_e4m3(y)))
        self.assertLess(((quant_e4m3(y) - y).abs() / y.abs().amax()).max().item(), 0.07)


if __name__ == "__main__":
    unittest.main()
