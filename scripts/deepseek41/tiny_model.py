"""The tiny DeepSeek-V4.1 model of the tests: its geometry and its weights.

Weights are a pure function of tensor name and index, so no weight file is stored. make_tiny_model_golden.py computes the
expected logits from them, write_tiny_model_gguf.py writes them for the engine, and Test__DeepSeekV41CPUKernels.cpp
computes them again. Only the standard library is used, because the build runs the writer.
"""

import math
from array import array
from dataclasses import dataclass
from struct import pack, unpack

# SALT names a model without a rounding decision that depends on the last bits; make_tiny_model_golden.py finds and checks it.
SALT = 3
MASK = (1 << 64) - 1

LAYERS, VOCAB, HIDDEN, HEADS, HEAD_DIM, ROPE_DIM, Q_RANK = 8, 50, 64, 4, 64, 16, 32
OUTPUT_GROUPS, OUTPUT_RANK, WINDOW, STREAMS = 2, 16, 4, 4
INDEX_HEADS, INDEX_DIM, INDEX_TOP_K, CANDIDATE_BLOCKS, CANDIDATE_SIZE = 4, 32, 5, 3, 4
EXPERTS, EXPERTS_USED, EXPERT_WIDTH, CONTEXT = 6, 2, 48, 64
RATIOS = [0, 2, 2, 2, 1, 1, 1, 1]
KV_SOURCES, INDEX_SOURCES, CANDIDATE_SOURCE = [1, 3, 4], [1, 3, 4, 6], 4
ENGRAM_LAYERS, ENGRAM_ORDER, ENGRAM_HEADS, ENGRAM_WIDTH, ENGRAM_PAD = [0, 2], 3, 2, 8, 2
ENGRAM_MULTIPLIERS = [12345677, 7654321, 1111111, 9999991, 3333333, 5555555]
ENGRAM_PRIMES = [11, 13, 17, 19, 23, 29, 31, 37]
ENGRAM_OFFSETS = [0, 11, 24, 41, 60, 83, 112, 143]
ENGRAM_MAP = [token // 2 for token in range(VOCAB)]
ROUTE_SCALE, SWIGLU_LIMIT, SINKHORN, HC_EPS, NORM_EPS = 1.5, 10.0, 20, 1e-6, 1e-20
ROPE_BASE, COMPRESS_ROPE_BASE, ROPE_FACTOR, BETA_FAST, BETA_SLOW = 1e4, 1.6e5, 16.0, 32.0, 1.0


def fp32(value):
    return unpack("<f", pack("<f", value))[0]


def uniform(name, count, salt=SALT):
    """SplitMix64 over FNV-1a(name) + index, mapped to [-1, 1) with 24 bits. Every value is an exact FP32 number."""
    seed = 0xCBF29CE484222325
    for byte in f"{salt}:{name}".encode():
        seed = (seed ^ byte) * 0x100000001B3 & MASK
    out = array("f", bytes(4 * count))
    for i in range(count):
        z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & MASK
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & MASK
        out[i] = ((z ^ (z >> 31)) >> 40) * 2.0**-23 - 1.0
    return out


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple  # Slowest dimension first.
    kind: str     # matrix, gain or bias

    @property
    def count(self):
        return math.prod(self.shape)

    def values(self, salt=SALT):
        # FP32 products and sums of FP32 operands are exact in FP64, so storing them rounds once, like FP32 arithmetic.
        raw = uniform(self.name, self.count, salt)
        if self.kind == "matrix":
            scale = fp32(1.75 / fp32(math.sqrt(self.shape[-1])))
            return array("f", (v * scale for v in raw))
        if self.kind == "gain":
            return array("f", (fp32(v * 0.25) + 1.0 for v in raw))
        return raw


def tensors(expert_width=EXPERT_WIDTH):
    """Every tensor of the model. Another expert width gives a model without expected logits."""
    out = []

    def add(kind, name, *shape):
        out.append(Tensor(name, shape, kind))

    add("matrix", "token_embd.weight", VOCAB, HIDDEN)
    add("matrix", "output.weight", VOCAB, HIDDEN)
    add("gain", "output_norm.weight", HIDDEN)
    add("matrix", "per_layer_token_embd.weight", sum(ENGRAM_PRIMES), ENGRAM_WIDTH)
    low = OUTPUT_GROUPS * OUTPUT_RANK
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        for part in ("attn", "ffn"):
            add("matrix", p + f"hc_{part}_fn.weight", 24, STREAMS * HIDDEN)
            add("bias", p + f"hc_{part}_base.weight", 24)
            add("gain", p + f"hc_{part}_scale.weight", 3)
            add("gain", p + f"{part}_norm.weight", HIDDEN)
        add("matrix", p + "attn_q_a.weight", Q_RANK, HIDDEN)
        add("gain", p + "attn_q_a_norm.weight", Q_RANK)
        add("matrix", p + "attn_q_b.weight", HEADS * HEAD_DIM, Q_RANK)
        add("matrix", p + "attn_kv.weight", HEAD_DIM, HIDDEN)
        add("gain", p + "attn_kv_a_norm.weight", HEAD_DIM)
        add("bias", p + "attn_sinks.weight", HEADS)
        add("matrix", p + "attn_output_a.weight", low, HEADS * HEAD_DIM // OUTPUT_GROUPS)
        add("matrix", p + "attn_output_b.weight", HIDDEN, low)
        if layer in KV_SOURCES:
            add("matrix", p + "attn_compressor_kv.weight", HEAD_DIM, HIDDEN)
            add("matrix", p + "attn_compressor_gate.weight", HEAD_DIM, HIDDEN)
            add("gain", p + "attn_compressor_norm.weight", HEAD_DIM)
            add("gain", p + "indexer.k_norm.weight", INDEX_DIM)
            add("matrix", p + "indexer.attn_k.weight", INDEX_DIM, HEAD_DIM)
        if layer in INDEX_SOURCES:
            add("matrix", p + "indexer.attn_q_b.weight", INDEX_HEADS * INDEX_DIM, Q_RANK)
            add("matrix", p + "indexer.proj.weight", INDEX_HEADS, HIDDEN)
        if layer in ENGRAM_LAYERS:
            add("matrix", p + "engram_kv.weight", (STREAMS + 1) * HIDDEN, (ENGRAM_ORDER - 1) * ENGRAM_HEADS * ENGRAM_WIDTH)
            add("gain", p + "engram_gate.weight", STREAMS, HIDDEN)
        add("matrix", p + "ffn_gate_inp.weight", EXPERTS, HIDDEN)
        add("bias", p + "exp_probs_b.bias", EXPERTS)
        for role, shape in (("gate", (expert_width, HIDDEN)), ("up", (expert_width, HIDDEN)), ("down", (HIDDEN, expert_width))):
            add("matrix", p + f"ffn_{role}_exps.weight", EXPERTS, *shape)
            add("matrix", p + f"ffn_{role}_shexp.weight", *shape)
    return out
