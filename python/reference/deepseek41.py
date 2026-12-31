"""
DeepSeek-V4.1-Flash PyTorch reference implementation (text decoder).

Mathematical oracle for the ``deepseek41`` GGUF architecture. The source of
truth is DeepSeek's ``inference/model.py`` / ``kernel.py`` / ``engram.py``
(deepseek-ai/DeepSeek-V4.1-Flash-1214). Weights are streamed one layer at a
time from the original GGUF shards and only routed experts that a token selects
are dequantized, so the published 515 GB model runs on a CPU host.

Every quantity at position p depends on tokens [0, p] only. The reference
recomputes the whole sequence, which makes it an independent check of
incremental ring, compressor, indexer and n-gram state.

What differs from DeepSeek-V4 (``deepseek4.py``):
  - Hyper-connections are single pass: the mixer of a sublayer yields its own
    post/comb weights and the *pre* weights of the NEXT sublayer.
  - Compressed KV is shared. Only ``kv_source_layers`` own a compressor and index
    keys; ``index_source_layers`` own a shortlist; other layers reuse the latest.
  - Compressor groups do not overlap (ratio 2 pools with a softmax gate, ratio 1
    is a projection). There is no Hadamard rotation in the indexer.
  - Layers after ``candidate_source_layer`` select inside its candidate blocks.
  - Window KV is E4M3 in blocks of 32 over the full head, rotary channels
    included. Compressed KV is E2M1 in blocks of 16 with an E4M3 scale.
  - Engram n-gram lookups are added to the residual streams before two layers.
  - No per-head query norm, no hash routing, no output-head hyper-connection.

Bounded suffix (``bounded=True``): layers behind the last KV source read earlier
positions only through a ``window``-wide raw ring, so an output at the last
position needs only ``1 + (window-1) * (n_layer-L)`` trailing inputs of layer L.
The last KV source itself still projects its compressor and index keys for every
position. The result must equal the full recompute.
"""

from __future__ import annotations

import math
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_F32, _Q8_0, _BF16, _MXFP4 = 0, 8, 30, 39
_BLOCK = {_F32: (1, 4), _BF16: (1, 2), _Q8_0: (32, 34), _MXFP4: (32, 17)}  # values, bytes
_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


# --------------------------------------------------------------------------- weights


class GGUFShards:
    """Zero-copy directory over all shards of one split GGUF."""

    def __init__(self, first: str | Path):
        first = Path(first)
        stem = first.name.split("-00001-of-")
        paths = sorted(first.parent.glob(stem[0] + "-*-of-*.gguf")) if len(stem) == 2 else [first]
        self.metadata: Dict[str, object] = {}
        self.tensors: Dict[str, Tuple[mmap.mmap, int, List[int], int]] = {}
        for i, path in enumerate(paths):
            with open(path, "rb") as handle:
                view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse(view, keep_metadata=i == 0)
        expected = self.metadata.get("split.tensors.count")
        if expected is not None and expected != len(self.tensors):
            raise ValueError(f"incomplete split: {len(self.tensors)} of {expected} tensors")

    def _parse(self, view: mmap.mmap, keep_metadata: bool) -> None:
        at = 0

        def read(code: str):
            nonlocal at
            value = struct.unpack_from("<" + code, view, at)[0]
            at += struct.calcsize("<" + code)
            return value

        def text() -> str:
            nonlocal at
            size = read("Q")
            value = view[at:at + size].decode("utf-8", "replace")
            at += size
            return value

        def item(kind: int):
            nonlocal at
            if kind == 8:
                return text()
            if kind == 9:
                element, count = read("I"), read("Q")
                if element in _SCALAR:
                    fmt = f"<{count}{_SCALAR[element]}"
                    values = list(struct.unpack_from(fmt, view, at))
                    at += struct.calcsize(fmt)
                    return values
                return [item(element) for _ in range(count)]
            return read(_SCALAR[kind])

        if view[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        at = 4
        read("I")
        tensors, keys = read("Q"), read("Q")
        metadata = {}
        for _ in range(keys):
            key = text()
            metadata[key] = item(read("I"))
        if keep_metadata:
            self.metadata = metadata
        entries = []
        for _ in range(tensors):
            name = text()
            dims = [read("Q") for _ in range(read("I"))]
            entries.append((name, dims, read("I"), read("Q")))
        alignment = int(metadata.get("general.alignment", 32))
        base = (at + alignment - 1) // alignment * alignment
        for name, dims, kind, offset in entries:
            self.tensors[name] = (view, base + offset, dims, kind)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def rows(self, name: str, rows: Optional[np.ndarray] = None, expert: Optional[int] = None) -> torch.Tensor:
        """Dequantize a tensor to FP32; optionally only some rows, or one expert of a 3D stack."""
        view, offset, dims, kind = self.tensors[name]
        values, size = _BLOCK[kind]
        width, count = dims[0], (dims[1] if len(dims) > 1 else 1)
        stride = width // values * size
        if expert is not None:
            offset += expert * count * stride
        if rows is None:
            raw = np.frombuffer(view, np.uint8, count * stride, offset).reshape(count, stride)
        else:
            raw = np.stack([np.frombuffer(view, np.uint8, stride, offset + int(r) * stride) for r in rows])
        n = raw.shape[0]
        if kind == _F32:
            out = np.ascontiguousarray(raw).view(np.float32).copy()
        elif kind == _BF16:
            out = (np.ascontiguousarray(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif kind == _Q8_0:
            block = raw.reshape(n, -1, 34)
            scale = np.ascontiguousarray(block[..., :2]).view(np.float16).astype(np.float32)
            out = (block[..., 2:].view(np.int8).astype(np.float32) * scale).reshape(n, width)
        else:
            block = raw.reshape(n, -1, 17)
            scale = np.ldexp(np.float32(1), block[..., :1].astype(np.int32) - 127).astype(np.float32)
            packed = torch.from_numpy(np.ascontiguousarray(block[..., 1:]))
            codes = torch.cat([packed & 15, packed >> 4], -1).int()
            return (torch.from_numpy(_E2M1)[codes] * torch.from_numpy(scale)).reshape(n, width)
        tensor = torch.from_numpy(out.reshape(n, width))
        return tensor[0] if len(dims) == 1 else tensor


class DictWeights:
    """In-memory FP32 weights under GGUF names, for structural tests."""

    def __init__(self, tensors: Dict[str, torch.Tensor]):
        self.tensors = tensors

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def rows(self, name: str, rows: Optional[np.ndarray] = None, expert: Optional[int] = None) -> torch.Tensor:
        tensor = self.tensors[name]
        if expert is not None:
            tensor = tensor[expert]
        return tensor if rows is None else tensor[torch.as_tensor(np.asarray(rows), dtype=torch.long)]


# --------------------------------------------------------------------------- geometry


@dataclass
class DeepSeekV41Config:
    n_layer: int
    n_embd: int
    n_head: int
    head_dim: int
    rope_dim: int
    o_groups: int
    o_lora_rank: int
    window: int
    ratios: List[int]
    kv_sources: List[int]
    index_sources: List[int]
    index_heads: int
    index_dim: int
    index_topk: int
    candidate_source: int
    candidate_blocks: int
    candidate_size: int
    n_expert: int
    n_expert_used: int
    route_scale: float
    swiglu: List[float]
    swiglu_shared: List[float]
    hc: int
    sinkhorn: int
    hc_eps: float
    norm_eps: float
    rope_base: float
    compress_base: float
    rope_factor: float
    rope_context: int
    beta_fast: float
    beta_slow: float
    engram_layers: List[int]
    engram_ngram: int
    engram_heads: int
    engram_multipliers: List[int]
    engram_offsets: List[int]
    engram_primes: List[int]
    engram_pad: int
    engram_map: Sequence[int]

    @staticmethod
    def from_metadata(md: Dict[str, object]) -> "DeepSeekV41Config":
        def get(key: str):
            return md["deepseek41." + key]

        layers = int(get("block_count"))
        if int(get("expert_gating_func")) != 4 or not get("expert_weights_norm"):
            raise ValueError("deepseek41 requires normalized sqrt-softplus routing")
        return DeepSeekV41Config(
            n_layer=layers, n_embd=int(get("embedding_length")), n_head=int(get("attention.head_count")),
            head_dim=int(get("attention.key_length")), rope_dim=int(get("rope.dimension_count")),
            o_groups=int(get("attention.output_group_count")), o_lora_rank=int(get("attention.output_lora_rank")),
            window=int(get("attention.sliding_window")), ratios=list(get("attention.compress_ratios"))[:layers],
            kv_sources=list(get("attention.kv_source_layers")),
            index_sources=list(get("attention.indexer.source_layers")),
            index_heads=int(get("attention.indexer.head_count")), index_dim=int(get("attention.indexer.key_length")),
            index_topk=int(get("attention.indexer.top_k")),
            candidate_source=int(get("attention.indexer.candidate_source_layer")),
            candidate_blocks=int(get("attention.indexer.candidate_top_k_blocks")),
            candidate_size=int(get("attention.indexer.candidate_block_size")),
            n_expert=int(get("expert_count")), n_expert_used=int(get("expert_used_count")),
            route_scale=float(get("expert_weights_scale")), swiglu=list(get("swiglu_clamp_exp")),
            swiglu_shared=list(get("swiglu_clamp_shexp")), hc=int(get("hyper_connection.count")),
            sinkhorn=int(get("hyper_connection.sinkhorn_iterations")), hc_eps=float(get("hyper_connection.epsilon")),
            norm_eps=float(get("attention.layer_norm_rms_epsilon")), rope_base=float(get("rope.freq_base")),
            compress_base=float(get("attention.compress_rope_freq_base")),
            rope_factor=float(get("rope.scaling.factor")),
            rope_context=int(get("rope.scaling.original_context_length")),
            beta_fast=float(get("rope.scaling.yarn_beta_fast")), beta_slow=float(get("rope.scaling.yarn_beta_slow")),
            engram_layers=list(get("ple.layers")), engram_ngram=int(get("ple.ngram_size")),
            engram_heads=int(get("ple.heads_per_ngram")), engram_multipliers=list(get("ple.layer_multipliers")),
            engram_offsets=list(get("ple.head_offsets")), engram_primes=list(get("ple.head_vocab_sizes")),
            engram_pad=int(get("engram.pad_token_id")), engram_map=get("engram.token_map"))

    def suffix_inputs(self, layer: int, length: int) -> int:
        """Trailing input rows of @p layer that the last position's logits depend on."""
        if layer <= self.kv_sources[-1]:  # the source compresses every position
            return length
        return min(length, 1 + (self.window - 1) * (self.n_layer - layer))


# --------------------------------------------------------------------------- arithmetic


def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).to(exponent.dtype))


def _to_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn).float()


def quant_e4m3(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """kernel.py act_quant(inplace): power-of-two scale per block."""
    y = x.unflatten(-1, (-1, block))
    scale = _pow2_ceil(y.abs().amax(-1, keepdim=True).clamp_min(1e-4) * (1 / 448))
    return (_to_e4m3((y / scale).clamp(-448, 448)) * scale).flatten(-2)


def quant_e2m1(x: torch.Tensor, block: int, e4m3_scale: bool) -> torch.Tensor:
    """kernel.py fp4_act_quant(inplace): E4M3 or power-of-two scale per block, ties to even."""
    y = x.unflatten(-1, (-1, block))
    amax = y.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        scale = _to_e4m3(amax.clamp_min(6 * 2.0**-9) / 6)
    else:
        scale = _pow2_ceil(amax.clamp_min(6 * 2.0**-126) * (1 / 6))
    v = (y / scale).clamp(-6, 6)
    a = v.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return (torch.copysign(torch.round(a / step) * step, v) * scale).flatten(-2)


def quant_expert_q8(x: torch.Tensor) -> torch.Tensor:
    """Not official: the activation rounding of llaminar's quantized experts (MoEProjectionNumericalContract).

    Codes come from the reciprocal of the FP16 scale. Only comparisons that isolate this difference use it.
    """
    y = x.unflatten(-1, (-1, 32))
    amax = y.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax * float.fromhex("0x1.020408p-7"), 1.0).clamp(2.0**-24, 65504.0).half().float()
    return (torch.round((y * (1 / scale)).clamp(-127, 127)) * scale).flatten(-2)


def rope_frequencies(c: DeepSeekV41Config, compressed: bool) -> torch.Tensor:
    base = c.compress_base if compressed else c.rope_base
    dim = c.rope_dim
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if compressed and c.rope_context > 0:
        def corrected(rotations: float) -> float:
            return dim * math.log(c.rope_context / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected(c.beta_fast)), 0)
        high = min(math.ceil(corrected(c.beta_slow)), dim - 1)
        smooth = 1 - ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        freqs = freqs / c.rope_factor * (1 - smooth) + freqs * smooth
    return freqs


def rotate(x: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate the trailing rotary channels; x is [S, D] or [S, H, D]."""
    dim = freqs.numel() * 2
    angle = torch.outer(positions.float(), freqs)
    cos, sin = angle.cos(), -angle.sin() if inverse else angle.sin()
    if x.dim() == 3:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    a, b = x[..., -dim::2], x[..., -dim + 1::2]
    tail = torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)
    return torch.cat([x[..., :-dim], tail], -1)


def split_sinkhorn(mix: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, iterations: int, eps: float):
    pre = torch.sigmoid(mix[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mix[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mix[:, 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


# --------------------------------------------------------------------------- model


class DeepSeekV41Reference:
    """Full-sequence forward. ``qat`` applies the official stored-KV and index rounding.

    ``expert_activation`` rounds the input of every routed expert projection; the official code does not."""

    def __init__(self, config: DeepSeekV41Config, weights, *, qat: bool = True,
                 expert_activation: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
                 capture: Optional[Callable[[str, torch.Tensor], None]] = None):
        self.c, self.w, self.qat, self.expert_activation = config, weights, qat, expert_activation
        self.capture = capture or (lambda name, value: None)
        self.layer_rows: List[int] = []  # sublayer rows evaluated per layer, for work accounting

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self.w.rows(name) * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.c.norm_eps))

    def _lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, self.w.rows(name))

    # ---- engram

    def engram_rows(self, tokens: Sequence[int]) -> np.ndarray:
        """Global table rows, [S, engram layer, (n-1) * heads]. Integer-exact with engram.py."""
        c = self.c
        n, layers = c.engram_ngram, len(c.engram_layers)
        ids = np.asarray([c.engram_map[t] for t in tokens], dtype=np.int64)
        pad = c.engram_map[c.engram_pad]
        history = np.stack([np.concatenate([np.full(min(s, len(ids)), pad), ids[:max(len(ids) - s, 0)]])
                            for s in range(n)], -1).astype(np.int64)
        multipliers = np.asarray(c.engram_multipliers, np.int64).reshape(layers, n)
        primes = np.asarray(c.engram_primes, np.int64).reshape(layers, n - 1, c.engram_heads)
        offsets = np.asarray(c.engram_offsets, np.int64).reshape(layers, n - 1, c.engram_heads)
        products = history[:, None, :] * multipliers[None]
        rolling, out = products[..., 0], []
        for i in range(1, n):
            rolling = rolling ^ products[..., i]
            out.append(rolling[..., None] % primes[None, :, i - 1] + offsets[None, :, i - 1])
        return np.concatenate(out, -1)

    def _engram(self, h: torch.Tensor, layer: int, rows: np.ndarray) -> torch.Tensor:
        c, p = self.c, f"blk.{layer}."
        embedded = self.w.rows("per_layer_token_embd.weight", rows.reshape(-1)).reshape(len(rows), -1)
        key, value = self._lin(embedded, p + "engram_kv.weight").split([c.hc * c.n_embd, c.n_embd], -1)
        key = key.unflatten(-1, (c.hc, c.n_embd))
        weight = self.w.rows(p + "engram_gate.weight")
        norm = torch.rsqrt(h.square().mean(-1) + c.norm_eps) * torch.rsqrt(key.square().mean(-1) + c.norm_eps)
        dot = (h * weight * key).sum(-1) * norm * c.n_embd**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        self.capture(f"L{layer}.engram_gate", gate)
        return h + gate.unsqueeze(-1) * value.unsqueeze(-2)

    # ---- attention

    def _compress(self, x: torch.Tensor, layer: int, freqs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Shared compressed KV and index keys of one KV source, from every position."""
        c, p, ratio = self.c, f"blk.{layer}.", self.c.ratios[layer]
        groups = x.shape[0] // ratio
        latent = self._lin(x[:groups * ratio], p + "attn_compressor_kv.weight")
        if ratio > 1:
            score = self._lin(x[:groups * ratio], p + "attn_compressor_gate.weight")
            latent = (latent.unflatten(0, (groups, ratio)) *
                      score.unflatten(0, (groups, ratio)).softmax(1)).sum(1)
        latent = self._norm(latent, p + "attn_compressor_norm.weight")
        positions = torch.arange(groups) * ratio
        key = self._norm(self._lin(latent, p + "indexer.attn_k.weight"), p + "indexer.k_norm.weight")
        key, latent = rotate(key, positions, freqs), rotate(latent, positions, freqs)
        if self.qat:
            key, latent = quant_e2m1(key, 32, False), quant_e2m1(latent, 16, True)
        return latent, key

    def _shortlist(self, x, qr, layer, positions, freqs, shared) -> torch.Tensor:
        """Boolean [S, groups] mask of the compressed entries each query attends."""
        c, p, ratio = self.c, f"blk.{layer}.", self.c.ratios[layer]
        q = self._lin(qr, p + "indexer.attn_q_b.weight").unflatten(-1, (c.index_heads, c.index_dim))
        q = rotate(q, positions, freqs)
        if self.qat:
            q = quant_e2m1(q, 32, False)
        weights = self._lin(x, p + "indexer.proj.weight") * (c.index_dim**-0.5 * c.index_heads**-0.5)
        score = (torch.einsum("shd,td->sht", q, shared["key"]).relu() * weights.unsqueeze(-1)).sum(1)
        groups = score.shape[-1]
        visible = (positions + 1) // ratio
        reachable = torch.arange(groups) < visible.unsqueeze(-1)
        score = score.masked_fill(~reachable, -torch.inf)
        if layer == c.candidate_source:
            padded = F.pad(score, (0, -groups % c.candidate_size), value=-torch.inf)
            block = padded.unflatten(-1, (-1, c.candidate_size)).amax(-1)
            newest = torch.arange(block.shape[-1]) == ((visible - 1) // c.candidate_size).unsqueeze(-1)
            block = block.masked_fill(newest, torch.inf)
            values, indices = block.sort(dim=-1, descending=True, stable=True)
            values, indices = values[..., :c.candidate_blocks], indices[..., :c.candidate_blocks]
            keep = torch.zeros_like(block, dtype=torch.bool).scatter_(-1, indices, values > -torch.inf)
            shared["candidates"] = keep.repeat_interleave(c.candidate_size, -1)[..., :groups]
        elif 0 <= c.candidate_source < layer:
            score = score.masked_fill(~shared["candidates"][-len(x):], -torch.inf)
        # Exact ties happen (every head rectified to zero). torch.topk breaks them by tensor size,
        # so the reference fixes the engine's order: higher score, then lower position.
        picks = score.sort(dim=-1, descending=True, stable=True).indices[..., :c.index_topk]
        # The official code keeps a pick whenever its position is reachable.
        return torch.zeros_like(reachable).scatter_(-1, picks, True) & reachable

    def _attention(self, x, layer, positions, outputs, shared) -> torch.Tensor:
        """x carries every input row of the layer; only the last ``outputs`` rows are queries."""
        c, p, ratio = self.c, f"blk.{layer}.", self.c.ratios[layer]
        freqs = rope_frequencies(c, ratio != 0)
        if layer in c.kv_sources:
            shared["kv"], shared["key"] = self._compress(x, layer, freqs)
        inputs = min(len(x), outputs + c.window - 1)
        x, positions = x[-inputs:], positions[-inputs:]
        kv = rotate(self._norm(self._lin(x, p + "attn_kv.weight"), p + "attn_kv_a_norm.weight"), positions, freqs)
        if self.qat:
            kv = quant_e4m3(kv)
        x, query_positions = x[-outputs:], positions[-outputs:]
        qr = self._norm(self._lin(x, p + "attn_q_a.weight"), p + "attn_q_a_norm.weight")
        q = self._lin(qr, p + "attn_q_b.weight").unflatten(-1, (c.n_head, c.head_dim))
        q = rotate(q, query_positions, freqs)
        age = query_positions.unsqueeze(-1) - positions
        allowed = (age >= 0) & (age < c.window)
        if ratio:
            if layer in c.index_sources:
                shared["picks"] = self._shortlist(x, qr, layer, query_positions, freqs, shared)
                self.capture(f"L{layer}.shortlist", shared["picks"])
            kv = torch.cat([kv, shared["kv"]])
            allowed = torch.cat([allowed, shared["picks"][-outputs:]], -1)
        score = torch.einsum("shd,td->hst", q, kv) * c.head_dim**-0.5
        score = score.masked_fill(~allowed, -torch.inf)
        sink = self.w.rows(p + "attn_sinks.weight").view(-1, 1, 1).expand(-1, outputs, 1)
        weight = torch.cat([score, sink], -1).softmax(-1)[..., :-1]
        o = rotate(torch.einsum("hst,td->shd", weight, kv), query_positions, freqs, inverse=True)
        o = o.reshape(outputs, c.o_groups, -1)
        if self.qat:
            o = quant_e4m3(o)
        down = self.w.rows(p + "attn_output_a.weight").unflatten(0, (c.o_groups, c.o_lora_rank))
        return self._lin(torch.einsum("sgd,grd->sgr", o, down).flatten(1), p + "attn_output_b.weight")

    # ---- experts

    @staticmethod
    def _swiglu(x, gate, up, down, limit, activation=lambda x: x):
        x = activation(x)
        g, u = F.linear(x, gate), F.linear(x, up)
        if limit > 0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        return F.linear(activation(F.silu(g) * u), down)

    def _moe(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        c, p = self.c, f"blk.{layer}."
        score = F.softplus(self._lin(x, p + "ffn_gate_inp.weight")).sqrt()
        picks = (score + self.w.rows(p + "exp_probs_b.bias")).topk(c.n_expert_used, -1).indices
        self.capture(f"L{layer}.experts", picks)
        weight = score.gather(-1, picks)
        weight = weight / (weight.sum(-1, keepdim=True) + 1e-20) * c.route_scale
        y = self._swiglu(x, *(self.w.rows(p + f"ffn_{r}_shexp.weight") for r in ("gate", "up", "down")),
                         c.swiglu_shared[layer])
        for expert in picks.unique().tolist():
            row, slot = torch.where(picks == expert)
            y[row] += weight[row, slot, None] * self._swiglu(
                x[row], *(self.w.rows(p + f"ffn_{r}_exps.weight", expert=expert) for r in ("gate", "up", "down")),
                c.swiglu[layer], self.expert_activation)
        return y

    # ---- layers

    def _mix(self, h, layer, part):
        flat = h.flatten(1)
        mix = self._lin(flat, f"blk.{layer}.hc_{part}_fn.weight")
        mix = mix * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.c.norm_eps)
        return split_sinkhorn(mix, self.w.rows(f"blk.{layer}.hc_{part}_scale.weight"),
                              self.w.rows(f"blk.{layer}.hc_{part}_base.weight"), self.c.hc, self.c.sinkhorn, self.c.hc_eps)

    @staticmethod
    def _write(y, h, post, comb):
        # comb is indexed [residual copy, output copy]; the sum runs over the residual copies.
        return post.unsqueeze(-1) * y.unsqueeze(-2) + torch.einsum("sij,sid->sjd", comb, h)

    @torch.inference_mode()
    def start(self, tokens: Sequence[int]) -> Dict[str, object]:
        """State before layer 0. ``step`` returns a new state, so a caller may branch between layers."""
        c = self.c
        h = self.w.rows("token_embd.weight", np.asarray(tokens)).unsqueeze(1).repeat(1, c.hc, 1)
        pre = torch.zeros(len(tokens), c.hc)
        pre[:, 0] = 1
        return {"h": h, "pre": pre, "positions": torch.arange(len(tokens)), "shared": {},
                "engram": self.engram_rows(tokens) if c.engram_layers else None}

    @torch.inference_mode()
    def step(self, state: Dict[str, object], layer: int, outputs: int) -> Dict[str, object]:
        """Run one layer for its last ``outputs`` rows; the state must hold every input row they need."""
        c, h, pre, shared = self.c, state["h"], state["pre"], dict(state["shared"])
        if layer in c.engram_layers:
            h = self._engram(h, layer, state["engram"][-len(h):, c.engram_layers.index(layer)])
        x = self._norm((pre.unsqueeze(-1) * h).sum(1), f"blk.{layer}.attn_norm.weight")
        h, positions = h[-outputs:], state["positions"][-len(x):]
        pre, post, comb = self._mix(h, layer, "attn")
        h = self._write(self._attention(x, layer, positions, outputs, shared), h, post, comb)
        y = self._norm((pre.unsqueeze(-1) * h).sum(1), f"blk.{layer}.ffn_norm.weight")
        pre, post, comb = self._mix(h, layer, "ffn")
        h = self._write(self._moe(y, layer), h, post, comb)
        self.capture(f"L{layer}.out", h)
        return {**state, "h": h, "pre": pre, "shared": shared}

    @torch.inference_mode()
    def finish(self, state: Dict[str, object]) -> torch.Tensor:
        """Logits of every row the state holds."""
        x = (state["pre"].unsqueeze(-1) * state["h"]).sum(1)
        return self._lin(self._norm(x, "output_norm.weight"), "output.weight")

    def outputs(self, layer: int, length: int, bounded: bool) -> int:
        """Rows layer @p layer must produce."""
        if not bounded:
            return length
        return 1 if layer + 1 == self.c.n_layer else self.c.suffix_inputs(layer + 1, length)

    def forward(self, tokens: Sequence[int], *, bounded: bool = False) -> torch.Tensor:
        """Logits of every evaluated output row (the last row only when ``bounded``)."""
        state = self.start(tokens)
        self.layer_rows = [self.outputs(layer, len(tokens), bounded) for layer in range(self.c.n_layer)]
        for layer, rows in enumerate(self.layer_rows):
            state = self.step(state, layer, rows)
        return self.finish(state)
