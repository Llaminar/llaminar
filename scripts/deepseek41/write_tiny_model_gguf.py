"""Write the tiny DeepSeek-V4.1 model of tiny_model.py as one GGUF file.

Usage: write_tiny_model_gguf.py <output> [--dense f32|bf16|q8_0] [--experts f32|bf16|q8_0|mxfp4] [--swiglu-limit X] [--output-b KIND]

Without options every tensor is FP32 and the file is the model of the expected logits. The other encodings change the
weights, so such a file only serves comparisons of the engine with itself. They widen the experts from 48 to 64, because a
quantized row needs whole blocks of 32.

The FFN operands of this model stay near 1, so its own SwiGLU limit of 10 never acts. --swiglu-limit X gives layer i the
limit X * (1 + i / 8); with X = 0.5 a participant that misses the limit, or takes the one of another layer, computes other bytes.

Two cards take one of the two output groups each, so they cut attn_output_b after 16 inputs. --output-b bf16 makes that possible in a model
whose other matrices are quantized in blocks of 32.
"""

import argparse
import math
import struct
from array import array
from pathlib import Path

import tiny_model as m

F32, Q8_0, BF16, MXFP4 = 0, 8, 30, 39
KINDS = {"f32": F32, "bf16": BF16, "q8_0": Q8_0, "mxfp4": MXFP4}
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def encode(values, kind):
    if kind == F32:
        return values.tobytes()
    if kind == BF16:
        bits = array("I", values.tobytes())
        # Round to nearest even; the weights are far from overflow.
        return array("H", (min((b + 0x7FFF + ((b >> 16) & 1)) >> 16, 0xFFFF) for b in bits)).tobytes()
    out = bytearray()
    for at in range(0, len(values), 32):
        block = values[at:at + 32]
        largest = max(abs(v) for v in block)
        if kind == Q8_0:
            half = struct.pack("<e", largest / 127)
            scale = struct.unpack("<e", half)[0] or 1.0
            out += half + struct.pack("<32b", *(max(-127, min(127, round(v / scale))) for v in block))
        else:
            exponent = math.ceil(math.log2(largest / 6)) if largest else 0
            codes = [min(range(8), key=lambda c: abs(abs(v) / 2.0**exponent - E2M1[c])) | (8 if v < 0 else 0) for v in block]
            out.append(exponent + 127)
            out += bytes(codes[i] | codes[i + 16] << 4 for i in range(16))  # Low nibbles hold the first half of a block.
    return bytes(out)


def text(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


class Metadata:
    def __init__(self):
        self.data, self.count = b"", 0

    def _put(self, key, kind, raw):
        self.data += text(key) + struct.pack("<I", kind) + raw
        self.count += 1

    def string(self, key, value):
        self._put(key, 8, text(value))

    def u32(self, **values):
        for key, value in values.items():
            self._put("deepseek41." + key.replace("__", "."), 4, struct.pack("<I", value))

    def f32(self, **values):
        for key, value in values.items():
            self._put("deepseek41." + key.replace("__", "."), 6, struct.pack("<f", value))

    def boolean(self, key, value):
        self._put(key, 7, struct.pack("<?", value))

    def items(self, key, code, values):
        kind = {"i": 5, "f": 6, "q": 11}[code]
        self._put("deepseek41." + key, 9, struct.pack(f"<IQ{len(values)}{code}", kind, len(values), *values))


def metadata(expert_width, swiglu_limits):
    out = Metadata()
    out.string("general.architecture", "deepseek41")
    out._put("tokenizer.ggml.token_count", 4, struct.pack("<I", m.VOCAB))
    out.u32(
        block_count=m.LAYERS, context_length=4096, embedding_length=m.HIDDEN, attention__head_count=m.HEADS,
        attention__head_count_kv=1, attention__key_length=m.HEAD_DIM, attention__value_length=m.HEAD_DIM,
        rope__dimension_count=m.ROPE_DIM, attention__q_lora_rank=m.Q_RANK, attention__output_group_count=m.OUTPUT_GROUPS,
        attention__output_lora_rank=m.OUTPUT_RANK, attention__sliding_window=m.WINDOW, expert_count=m.EXPERTS,
        expert_used_count=m.EXPERTS_USED, expert_feed_forward_length=expert_width, expert_shared_count=1, hash_layer_count=0,
        expert_gating_func=4, attention__indexer__head_count=m.INDEX_HEADS, attention__indexer__key_length=m.INDEX_DIM,
        attention__indexer__top_k=m.INDEX_TOP_K, attention__indexer__candidate_source_layer=m.CANDIDATE_SOURCE,
        attention__indexer__candidate_top_k_blocks=m.CANDIDATE_BLOCKS, attention__indexer__candidate_block_size=m.CANDIDATE_SIZE,
        hyper_connection__count=m.STREAMS, hyper_connection__sinkhorn_iterations=m.SINKHORN,
        rope__scaling__original_context_length=m.CONTEXT, ple__ngram_size=m.ENGRAM_ORDER, ple__heads_per_ngram=m.ENGRAM_HEADS,
        embedding_length_per_layer_input=m.ENGRAM_WIDTH, engram__compressed_vocab_size=max(m.ENGRAM_MAP) + 1,
        engram__pad_token_id=m.ENGRAM_PAD)
    out.f32(
        expert_weights_scale=m.ROUTE_SCALE, hyper_connection__epsilon=m.HC_EPS, attention__layer_norm_rms_epsilon=m.NORM_EPS,
        rope__freq_base=m.ROPE_BASE, attention__compress_rope_freq_base=m.COMPRESS_ROPE_BASE, rope__scaling__factor=m.ROPE_FACTOR,
        rope__scaling__yarn_beta_fast=m.BETA_FAST, rope__scaling__yarn_beta_slow=m.BETA_SLOW)
    out.boolean("deepseek41.expert_weights_norm", True)
    for key, code, values in (
            ("swiglu_clamp_exp", "f", swiglu_limits), ("swiglu_clamp_shexp", "f", swiglu_limits),
            ("attention.compress_ratios", "i", m.RATIOS), ("attention.kv_source_layers", "i", m.KV_SOURCES),
            ("attention.indexer.source_layers", "i", m.INDEX_SOURCES), ("ple.layers", "i", m.ENGRAM_LAYERS),
            ("ple.layer_multipliers", "q", m.ENGRAM_MULTIPLIERS), ("ple.head_vocab_sizes", "q", m.ENGRAM_PRIMES),
            ("ple.head_offsets", "q", m.ENGRAM_OFFSETS), ("engram.token_map", "i", m.ENGRAM_MAP)):
        out.items(key, code, values)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--dense", choices=("f32", "bf16", "q8_0"), default="f32")
    parser.add_argument("--experts", choices=tuple(KINDS), default="f32")
    parser.add_argument("--swiglu-limit", type=float)
    parser.add_argument("--output-b", choices=("f32", "bf16", "q8_0"))
    options = parser.parse_args()
    dense, experts = KINDS[options.dense], KINDS[options.experts]
    width = m.EXPERT_WIDTH if (dense, experts) == (F32, F32) else 64

    directory, data, inventory = b"", bytearray(), m.tensors(width)
    for tensor in inventory:
        kind = F32
        if tensor.kind == "matrix":
            kind = experts if tensor.name.endswith("_exps.weight") else dense
        if options.output_b and tensor.name.endswith("attn_output_b.weight"):
            kind = KINDS[options.output_b]
        # As in the released file, the router and the mixers stay FP32. The n-gram rows are too narrow for a block.
        if tensor.name.endswith(("_fn.weight", "ffn_gate_inp.weight", "per_layer_token_embd.weight")):
            kind = F32
        directory += text(tensor.name) + struct.pack(f"<I{len(tensor.shape)}QIQ", len(tensor.shape), *reversed(tensor.shape), kind, len(data))
        data += encode(tensor.values(), kind)
        data += bytes(-len(data) % 32)
    limit = options.swiglu_limit
    keys = metadata(width, [m.SWIGLU_LIMIT if limit is None else limit * (1 + layer / 8) for layer in range(m.LAYERS)])
    head = b"GGUF" + struct.pack("<IQQ", 3, len(inventory), keys.count) + keys.data + directory
    partial = options.output.with_name(options.output.name + ".partial")
    partial.write_bytes(head + bytes(-len(head) % 32) + data)
    partial.replace(options.output)


if __name__ == "__main__":
    main()
