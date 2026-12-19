"""
DeepSeek-V4 (Flash / Flash-Vision-Exp) PyTorch Reference Implementation

A dependency-light, full-precision reference of the DeepSeek-V4 text decoder
that reads weights directly from a llama.cpp ``deepseek4`` GGUF. It is the
mathematical oracle for Llaminar stage parity: every stage that Llaminar
publishes as a snapshot has a named capture here.

Mathematical source of truth is DeepSeek's reference ``inference/model.py``
(deepseek-ai/DeepSeek-V4-Flash-Vision-Exp @ 6821d6ad). The model is
quantization-aware trained, and ``qat=True`` (the default) reproduces its
activation rounding points bit-for-bit (kernel.py act_quant / fp4_act_quant
with ``inplace=True`` and power-of-two scales):

  - window kv and main compressor output: FP8 E4M3 on the leading
    ``head_dim - rope_dim`` channels in blocks of 64 with scale
    2^ceil(log2(max(amax, 1e-4) / 448)); the rope channels are BF16 (the
    official activation dtype, and the BF16 field of Llaminar's packed record);
  - indexer q (after RoPE) and indexer compressor output: Hadamard rotation
    scaled by d^-0.5, then FP4 E2M1 in blocks of 32 with scale
    2^ceil(log2(max(amax, 6 * 2^-126) / 6)).

Llaminar stores exactly these values in its compact persistent banks, so this
is the parity oracle for its stage dumps. Remaining deliberate deviation: the
official path also rounds every other activation to BF16 (default dtype); like
Llaminar (FP32 activations only), this reference keeps them in FP32, so a
QAT block whose amax sits on a power-of-two boundary can round differently.
``qat=False`` gives the pre-QAT formulation that llama.cpp evaluates; there the
Hadamard rotation is omitted because it is orthogonal.

Architecture summary (per main layer):
  - Hyper-connections: the residual stream is ``hc`` (=4) copies [S, hc, D].
    ``hc_pre`` mixes copies into one input using sigmoid "pre" weights computed
    from RMS-normalized flattened copies; ``hc_post`` writes the block output
    back with sigmoid "post" weights plus a Sinkhorn-normalized ``hc x hc``
    combination of the previous copies.
  - Attention: MQA with one 512-dim latent (K == V), low-rank Q
    (wq_a -> RMSNorm -> wq_b -> per-head RMS), RoPE on the last 64 dims,
    a raw sliding window, optional compressed KV blocks (ratio 4 "CSA" with
    overlapping gated pooling + lightning-indexer top-k, ratio 128 "HCA" with
    plain gated pooling, all complete blocks visible), per-head attention sinks,
    inverse RoPE on the output and a grouped low-rank output projection.
  - MoE: sqrt(softplus) scores, bias-shifted top-k (or token-id hash routing
    for the first ``hash_layer_count`` layers), normalized weights * scale,
    clamped SwiGLU experts plus one always-on shared expert.

The decode reference deliberately recomputes the full causal sequence: every
DeepSeek-V4 quantity at position p is a function of tokens [0, p] only, so the
last row of a full recompute is the exact value an incremental implementation
must produce. This makes the reference an independent check of incremental
compressor/indexer state machines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .loaders.dequantize import dequantize
from .loaders.gguf_parser import GGUFParser, GGUFTensorInfo


@dataclass
class DeepSeekV4Config:
    """Hyperparameters read from ``deepseek4.*`` GGUF metadata."""

    n_layer: int
    n_embd: int
    n_head: int
    head_dim: int
    rope_dim: int
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    window: int
    compress_ratios: List[int]
    n_expert: int
    n_expert_used: int
    n_hash_layers: int
    route_scale: float
    swiglu_limit: List[float]
    swiglu_limit_shexp: List[float]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    norm_eps: float
    rope_theta: float
    compress_rope_theta: float
    rope_factor: float
    rope_orig_ctx: int
    beta_fast: float
    beta_slow: float
    vocab_size: int

    @staticmethod
    def from_metadata(md: Dict[str, object], *, architecture: str = "deepseek4") -> "DeepSeekV4Config":
        """Read V4 backbone geometry from a target or V4 DSpark GGUF."""
        a = architecture + "."
        n_layer = int(md[a + "block_count"])
        return DeepSeekV4Config(
            n_layer=n_layer,
            n_embd=int(md[a + "embedding_length"]),
            n_head=int(md[a + "attention.head_count"]),
            head_dim=int(md[a + "attention.key_length"]),
            rope_dim=int(md[a + "rope.dimension_count"]),
            q_lora_rank=int(md[a + "attention.q_lora_rank"]),
            o_groups=int(md[a + "attention.output_group_count"]),
            o_lora_rank=int(md[a + "attention.output_lora_rank"]),
            window=int(md[a + "attention.sliding_window"]),
            compress_ratios=[int(r) for r in md[a + "attention.compress_ratios"]][:n_layer],
            n_expert=int(md[a + "expert_count"]),
            n_expert_used=int(md[a + "expert_used_count"]),
            n_hash_layers=int(md[a + "hash_layer_count"]),
            route_scale=float(md[a + "expert_weights_scale"]),
            swiglu_limit=[float(x) for x in md[a + "swiglu_clamp_exp"]],
            swiglu_limit_shexp=[float(x) for x in md.get(a + "swiglu_clamp_shexp", md[a + "swiglu_clamp_exp"])],
            index_n_heads=int(md[a + "attention.indexer.head_count"]),
            index_head_dim=int(md[a + "attention.indexer.key_length"]),
            index_topk=int(md[a + "attention.indexer.top_k"]),
            hc_mult=int(md[a + "hyper_connection.count"]),
            hc_sinkhorn_iters=int(md[a + "hyper_connection.sinkhorn_iterations"]),
            hc_eps=float(md[a + "hyper_connection.epsilon"]),
            norm_eps=float(md[a + "attention.layer_norm_rms_epsilon"]),
            rope_theta=float(md[a + "rope.freq_base"]),
            compress_rope_theta=float(md[a + "attention.compress_rope_freq_base"]),
            rope_factor=float(md.get(a + "rope.scaling.factor", 1.0)),
            rope_orig_ctx=int(md.get(a + "rope.scaling.original_context_length", 0)),
            beta_fast=float(md.get(a + "rope.scaling.yarn_beta_fast", 32.0)),
            beta_slow=float(md.get(a + "rope.scaling.yarn_beta_slow", 1.0)),
            vocab_size=0,
        )


def load_gguf_tensors(path: str | Path) -> tuple[Dict[str, object], Dict[str, torch.Tensor]]:
    """Read metadata and dequantize every tensor to FP32 numpy-backed torch tensors."""
    parser = GGUFParser(path)
    parser.open()
    parser.parse()
    tensors: Dict[str, torch.Tensor] = {}
    for info in parser.tensors:
        view = parser.read_tensor_data(info)
        raw = bytes(view)
        view.release()  # drop the mmap export so the parser can close
        arr = dequantize(raw, info.type, info.shape)
        tensors[info.name] = torch.from_numpy(np.array(arr, dtype=np.float32))
    md = dict(parser.metadata)
    parser.close()
    return md, tensors


def yarn_inv_freq(dim: int, base: float, orig_ctx: int, factor: float, beta_fast: float, beta_slow: float) -> torch.Tensor:
    """DeepSeek ``precompute_freqs_cis`` inverse frequencies (YaRN ramp when orig_ctx > 0).

    DeepSeek-V4 applies no YaRN magnitude (mscale) correction; llama.cpp cancels
    ggml's built-in correction with ``dsv4_rope_attn_factor``.
    """
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    if orig_ctx > 0:
        def corr_dim(n_rot: float) -> float:
            return dim * math.log(orig_ctx / (n_rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr_dim(beta_fast)), 0)
        high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
        if low == high:
            high += 0.001
        ramp = ((torch.arange(dim // 2, dtype=torch.float64) - low) / (high - low)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs


def apply_rope_tail(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, rope_dim: int, inverse: bool = False) -> torch.Tensor:
    """Rotate adjacent (even, odd) pairs of the last ``rope_dim`` dims of ``x``.

    x: [..., S, ..., d] where the position axis is given by broadcasting ``pos``
    against ``x[..., 0]``; callers pass ``pos`` already shaped for broadcasting.
    """
    ang = pos.to(torch.float64)[..., None] * inv_freq  # [..., rope_dim/2]
    cos, sin = torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)
    if inverse:
        sin = -sin
    head, tail = x[..., :-rope_dim], x[..., -rope_dim:]
    t = tail.unflatten(-1, (-1, 2))
    x0, x1 = t[..., 0], t[..., 1]
    r = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2)
    return torch.cat([head, r], dim=-1)


def _ceil_log2(t: torch.Tensor) -> torch.Tensor:
    """kernel.py fast_log2_ceil of positive normal FP32 values (bit manipulation)."""
    bits = t.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    return exponent - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)


def _exp2i(k: torch.Tensor) -> torch.Tensor:
    """Exact FP32 2^k for integer k in the normal range."""
    return ((k + 127).to(torch.int32) << 23).view(torch.float32)


def fp8_qat(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    """act_quant(x, block, 'ue8m0', inplace=True) in FP32: E4M3 round trip with UE8M0 scales."""
    xb = x.float().unflatten(-1, (-1, block))
    amax = xb.abs().amax(-1, keepdim=True).clamp_min(torch.tensor(1e-4, dtype=torch.float32))
    k = _ceil_log2(amax * torch.tensor(1.0 / 448.0, dtype=torch.float32))
    q = (xb * _exp2i(-k)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * _exp2i(k)).flatten(-2)


def _e2m1_round(v: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even onto {0, 0.5, 1, 1.5, 2, 3, 4, 6} (satfinite), keeping the sign."""
    a = v.abs().clamp(max=6.0)
    q = torch.where(a < 2.0, torch.round(a * 2.0) * 0.5,
                    torch.where(a < 4.0, torch.round(a), torch.round(a * 0.5) * 2.0))
    return torch.copysign(q, v)


def fp4_qat(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """fp4_act_quant(x, block, inplace=True) in FP32: E2M1 round trip with E8M0 scales."""
    xb = x.float().unflatten(-1, (-1, block))
    amax = xb.abs().amax(-1, keepdim=True).clamp_min(torch.tensor(6.0 * 2.0 ** -126, dtype=torch.float32))
    k = _ceil_log2(amax * torch.tensor(1.0 / 6.0, dtype=torch.float32))
    return (_e2m1_round(xb * _exp2i(-k)) * _exp2i(k)).flatten(-2)


def hadamard(x: torch.Tensor) -> torch.Tensor:
    """rotate_activation: Sylvester-order Walsh-Hadamard over the last dim, then * n^-0.5 (FP32 butterflies)."""
    n = x.shape[-1]
    y = x.float().clone()
    h = 1
    while h < n:
        v = y.unflatten(-1, (-1, 2, h))
        a, b = v[..., 0, :].clone(), v[..., 1, :].clone()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        y = v.flatten(-3)
        h *= 2
    return y * torch.tensor(n ** -0.5, dtype=torch.float32)


def kv_qat(x: torch.Tensor, rope_dim: int) -> torch.Tensor:
    """Window kv / main compressor QAT: FP8 nope blocks of 64 + BF16 rope channels."""
    return torch.cat([fp8_qat(x[..., :-rope_dim], 64), x[..., -rope_dim:].to(torch.bfloat16).float()], dim=-1)


def indexer_qat(x: torch.Tensor) -> torch.Tensor:
    """Indexer q / compressor QAT: Hadamard rotation then FP4 blocks of 32."""
    return fp4_qat(hadamard(x), 32)


def rms(x: torch.Tensor, eps: float, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y * weight if weight is not None else y


class StreamedDeepSeekV4Weights:
    """Original split-GGUF tensors, decoded into a bounded one-layer working set."""

    def __init__(self, path: str | Path, dtype: torch.dtype):
        self.parser = GGUFParser(path)
        self.parser.open()
        try:
            self.parser.parse()
            self.tensors = {info.name: info for info in self.parser.tensors}
            if len(self.tensors) != len(self.parser.tensors):
                raise ValueError("duplicate DeepSeek-V4 tensor identities")
        except BaseException:
            self.parser.close()
            raise
        self.dtype = dtype
        self.layer: str | None = None
        self.cache: dict[tuple[str, int | None], torch.Tensor] = {}

    def get(self, name: str, expert: int | None = None) -> torch.Tensor:
        owner = name.split('.')[1] if name.startswith('blk.') else name
        if owner != self.layer:
            self.cache.clear()
            self.layer = owner
        key = (name, expert)
        if key not in self.cache:
            info = self.tensors[name]
            shape = info.shape
            if expert is not None:
                if len(shape) != 3 or not 0 <= expert < shape[0]:
                    raise ValueError(f"invalid expert stripe for {name}: {expert}")
                shape = shape[1:]
                # Ask the canonical loader for the native byte extent of exactly one expert.
                stripe = GGUFTensorInfo(info.name, list(shape), info.type, info.offset, info._source_parser)
                size = self.parser._calculate_tensor_size(stripe)
                if size * info.shape[0] != self.parser._calculate_tensor_size(info):
                    raise ValueError(f"noncontiguous GGUF expert stripe: {name}")
                stripe.offset += expert * size
                info = stripe
            with self.parser.read_tensor_data(info) as raw:
                values = np.array(dequantize(raw, info.type, shape), dtype=np.float32)
            self.cache[key] = torch.from_numpy(values).to(self.dtype)
        return self.cache[key]

    def close(self) -> None:
        self.cache.clear()
        self.parser.close()


@dataclass
class DeepSeekV4CompressorHistory:
    """Independent projected input and published complete-block history for one compressor."""

    kv: Optional[torch.Tensor] = None
    gate: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None


@dataclass
class DeepSeekV4LayerHistory:
    raw: Optional[torch.Tensor] = None
    compressor: DeepSeekV4CompressorHistory = field(default_factory=DeepSeekV4CompressorHistory)
    indexer: DeepSeekV4CompressorHistory = field(default_factory=DeepSeekV4CompressorHistory)


@dataclass
class DeepSeekV4TextHistory:
    """One text request's independent KV, compressor and indexer state."""

    layers: List[DeepSeekV4LayerHistory]
    position: int = 0


@dataclass
class DeepSeekV4Reference:
    """Independent DeepSeek-V4 text reference over a GGUF checkpoint."""

    gguf_path: str
    dtype: torch.dtype = torch.float32
    qat: bool = True  # official QAT rounding of stored kv / indexer q and k (see module docstring)
    stream_weights: bool = False
    cfg: DeepSeekV4Config = field(init=False)
    w: Dict[str, torch.Tensor] = field(init=False)
    _stream: StreamedDeepSeekV4Weights | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.stream_weights:
            self._stream = StreamedDeepSeekV4Weights(self.gguf_path, self.dtype)
            md, tensors = self._stream.parser.metadata, {}
        else:
            md, tensors = load_gguf_tensors(self.gguf_path)
        try:
            if md.get("general.architecture") != "deepseek4":
                raise ValueError(f"not a deepseek4 GGUF: {md.get('general.architecture')}")
            self.cfg = DeepSeekV4Config.from_metadata(md)
            self.w = {k: v.to(self.dtype) for k, v in tensors.items()}
            self.cfg.vocab_size = (self._stream.tensors["token_embd.weight"].shape[0]
                                   if self._stream else self.w["token_embd.weight"].shape[0])
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._stream:
            self._stream.close()
            self._stream = None
        self.w = {}

    # ------------------------------------------------------------------ helpers
    def _t(self, name: str) -> torch.Tensor:
        return self._stream.get(name) if self._stream else self.w[name]

    def _expert(self, name: str, expert: int) -> torch.Tensor:
        return self._stream.get(name, expert) if self._stream else self.w[name][expert]

    def _layer_rope(self, il: int) -> torch.Tensor:
        c = self.cfg
        if c.compress_ratios[il]:
            return yarn_inv_freq(c.rope_dim, c.compress_rope_theta, c.rope_orig_ctx, c.rope_factor, c.beta_fast, c.beta_slow)
        return yarn_inv_freq(c.rope_dim, c.rope_theta, 0, 1.0, c.beta_fast, c.beta_slow)

    def hc_mix(self, h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
        """Return (pre [S,hc], post [S,hc], comb [S,hc(src),hc(dst)]) for one HC site."""
        c = self.cfg
        S, hc = h.shape[0], c.hc_mult
        flat = h.reshape(S, -1)
        mixes = rms(flat, c.norm_eps) @ fn.T
        pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + c.hc_eps
        post = 2 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
        comb = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(S, hc, hc)
        comb = comb.softmax(-1) + c.hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + c.hc_eps)
        for _ in range(c.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + c.hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + c.hc_eps)
        return pre, post, comb

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        # out[k] = post[k] * x + sum_j comb[j, k] * residual[j]
        return post[:, :, None] * x[:, None, :] + torch.einsum("sjk,sjd->skd", comb, residual)

    def compress(self, x: torch.Tensor, il: int, prefix: str, head_dim: int, ratio: int, inv_freq: torch.Tensor,
                 history: Optional[DeepSeekV4CompressorHistory] = None) -> torch.Tensor:
        """Project only new rows and pool only newly complete blocks when replaying cached decode."""
        c = self.cfg
        offset = history.kv.shape[0] if history is not None and history.kv is not None else 0
        if history is None and x.shape[0] < ratio:
            return x.new_zeros(0, head_dim)
        kv = x @ self._t(f"blk.{il}.{prefix}_kv.weight").T
        sc = x @ self._t(f"blk.{il}.{prefix}_gate.weight").T
        ape = self._t(f"blk.{il}.{prefix}_ape.weight")  # [ratio, coff*hd]
        sc = sc + ape[(offset + torch.arange(x.shape[0])) % ratio]
        first = offset // ratio
        if history is not None:
            if history.kv is not None:
                kv, sc = torch.cat([history.kv, kv]), torch.cat([history.gate, sc])
            history.kv, history.gate = kv, sc
        nb = kv.shape[0] // ratio
        if nb == first:
            return history.output if history is not None and history.output is not None else x.new_zeros(0, head_dim)
        values = kv[first * ratio:nb * ratio].view(nb - first, ratio, -1)
        gates = sc[first * ratio:nb * ratio].view(nb - first, ratio, -1)
        if ratio == 4:  # overlapping: previous block's first half + this block's second half
            d = head_dim
            if first:
                prev_kv = kv[(first - 1) * ratio:(nb - 1) * ratio, :d].reshape(nb - first, ratio, d)
                prev_sc = sc[(first - 1) * ratio:(nb - 1) * ratio, :d].reshape(nb - first, ratio, d)
            else:
                prev_kv = torch.cat([kv.new_zeros(1, ratio, d), values[:-1, :, :d]], 0)
                prev_sc = torch.cat([sc.new_full((1, ratio, d), float("-inf")), gates[:-1, :, :d]], 0)
            values = torch.cat([prev_kv, values[:, :, d:]], 1)
            gates = torch.cat([prev_sc, gates[:, :, d:]], 1)
        comp = (values * gates.softmax(dim=1)).sum(1)
        comp = rms(comp, c.norm_eps, self._t(f"blk.{il}.{prefix}_norm.weight"))
        comp = apply_rope_tail(comp, torch.arange(first, nb) * ratio, inv_freq, c.rope_dim)
        if self.qat:
            comp = indexer_qat(comp) if prefix == "indexer_compressor" else kv_qat(comp, c.rope_dim)
        if history is not None:
            comp = comp if history.output is None else torch.cat([history.output, comp])
            history.output = comp
        return comp

    def attention_queries(self, x: torch.Tensor, il: int, pos: torch.Tensor,
                          inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project normalized, rotated query heads and the indexer's low-rank query input."""
        c, p = self.cfg, f"blk.{il}."
        qr = rms(x @ self._t(p + "attn_q_a.weight").T, c.norm_eps, self._t(p + "attn_q_a_norm.weight"))
        q = (qr @ self._t(p + "attn_q_b.weight").T).view(x.shape[0], c.n_head, c.head_dim)
        return apply_rope_tail(rms(q, c.norm_eps), pos[:, None], inv_freq, c.rope_dim), qr

    def attention_latent(self, x: torch.Tensor, il: int, pos: torch.Tensor,
                         inv_freq: torch.Tensor) -> torch.Tensor:
        """Project the shared key/value latent at the supplied logical positions."""
        c, p = self.cfg, f"blk.{il}."
        kv = rms(x @ self._t(p + "attn_kv.weight").T, c.norm_eps, self._t(p + "attn_kv_a_norm.weight"))
        kv = apply_rope_tail(kv, pos, inv_freq, c.rope_dim)
        return kv_qat(kv, c.rope_dim) if self.qat else kv

    def attention(self, x: torch.Tensor, tokens: torch.Tensor, il: int, cap: Callable[[str, torch.Tensor], None],
                  history: Optional[DeepSeekV4LayerHistory] = None) -> torch.Tensor:
        c = self.cfg
        S, hd, rd = x.shape[0], c.head_dim, c.rope_dim
        p = f"blk.{il}."
        inv_freq = self._layer_rope(il)
        offset = history.raw.shape[0] if history is not None and history.raw is not None else 0
        pos = offset + torch.arange(S)
        q, qr = self.attention_queries(x, il, pos, inv_freq)
        kv = self.attention_latent(x, il, pos, inv_freq)
        cap("q", q.reshape(S, -1))
        cap("kv", kv)

        # key-visibility mask over [raw S | compressed nb]; image spans widen the raw window
        if history is None:
            from .deepseek4_vision import raw_window_visibility
            raw_vis = raw_window_visibility(tokens, c.window)
        else:
            kv = kv if history.raw is None else torch.cat([history.raw, kv])
            history.raw = kv
            distance = pos[:, None] - torch.arange(kv.shape[0])[None, :]
            raw_vis = (distance >= 0) & (distance < c.window)
        keys, vis = kv, raw_vis
        ratio = c.compress_ratios[il]
        if ratio:
            comp = self.compress(x, il, "attn_compressor", hd, ratio, inv_freq,
                                 history.compressor if history is not None else None)
            nb = comp.shape[0]
            cap("compressed_kv", comp)
            b = torch.arange(nb)
            comp_vis = b[None, :] < ((pos[:, None] + 1) // ratio)
            if ratio == 4:
                ik = self.compress(x, il, "indexer_compressor", c.index_head_dim, ratio, inv_freq,
                                   history.indexer if history is not None else None)
            if ratio == 4 and nb > 0:
                IH, ihd = c.index_n_heads, c.index_head_dim
                iq = (qr @ self._t(p + "indexer.attn_q_b.weight").T).view(S, IH, ihd)
                iq = apply_rope_tail(iq, pos[:, None], inv_freq, rd)
                if self.qat:
                    iq = indexer_qat(iq)
                cap("indexer_q", iq.reshape(S, -1))
                cap("indexer_k", ik)
                iw = (x @ self._t(p + "indexer.proj.weight").T) * (ihd ** -0.5 * IH ** -0.5)
                score = torch.einsum("shd,bd->shb", iq, ik).relu()
                score = (score * iw[:, :, None]).sum(1)
                score = score.masked_fill(~comp_vis, float("-inf"))
                cap("indexer_score", score)
                k = min(c.index_topk, nb)
                top = score.topk(k, dim=-1).indices
                sel = torch.zeros_like(comp_vis)
                sel.scatter_(1, top, True)
                comp_vis = comp_vis & sel
                cap("indexer_selected", comp_vis.to(x.dtype))
            keys = torch.cat([kv, comp], 0)
            vis = torch.cat([raw_vis, comp_vis], 1)

        return self.attention_output(q, keys, il, pos, inv_freq, cap, visibility=vis)

    def attention_output(self, q: torch.Tensor, keys: torch.Tensor, il: int, pos: torch.Tensor,
                         inv_freq: torch.Tensor, cap: Callable[[str, torch.Tensor], None], *,
                         visibility: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Evaluate sink-normalized attention and the grouped output projection."""
        c, p, S = self.cfg, f"blk.{il}.", q.shape[0]
        logits = torch.einsum("shd,td->sht", q, keys) * c.head_dim ** -0.5
        if visibility is not None:
            logits = logits.masked_fill(~visibility[:, None, :], float("-inf"))
        sink = self._t(p + "attn_sinks.weight")  # [H]
        m = torch.maximum(logits.amax(-1), sink[None, :])
        e = torch.exp(logits - m[..., None])
        den = e.sum(-1) + torch.exp(sink[None, :] - m)
        o = torch.einsum("sht,td->shd", e / den[..., None], keys)
        o = apply_rope_tail(o, pos[:, None], inv_freq, c.rope_dim, inverse=True)
        cap("attn_core", o.reshape(S, -1))

        G, R = c.o_groups, c.o_lora_rank
        wo_a = self._t(p + "attn_output_a.weight").view(G, R, -1)
        oa = torch.einsum("sgd,grd->sgr", o.reshape(S, G, -1), wo_a)
        out = oa.reshape(S, -1) @ self._t(p + "attn_output_b.weight").T
        return out

    def moe(self, x: torch.Tensor, tokens: torch.Tensor, il: int, cap: Callable[[str, torch.Tensor], None]) -> torch.Tensor:
        c = self.cfg
        p = f"blk.{il}."
        scores = F.softplus(x @ self._t(p + "ffn_gate_inp.weight").T).sqrt()
        cap("router_scores", scores)
        from .deepseek4_vision import is_sentinel
        image = is_sentinel(tokens)
        if il < c.n_hash_layers:
            idx = self._t(p + "ffn_gate_tid2eid.weight")[tokens].long()
        else:
            idx = (scores + self._t(p + "exp_probs_b.bias")).topk(c.n_expert_used, dim=-1).indices
        if bool(image.any()):
            vl = (scores + self._t(p + "exp_probs_b_vl.bias")).topk(c.n_expert_used, dim=-1).indices
            idx = torch.where(image[:, None], vl, idx)
        wts = scores.gather(1, idx)
        wts = wts / wts.sum(-1, keepdim=True) * c.route_scale
        cap("router_ids", idx.to(x.dtype))
        cap("router_weights", wts)
        lim = c.swiglu_limit[il]
        y = torch.zeros_like(x)
        for s in range(x.shape[0]):
            for slot in range(c.n_expert_used):
                e = int(idx[s, slot])
                g = (self._expert(p + "ffn_gate_exps.weight", e) @ x[s]).clamp(max=lim)
                u = (self._expert(p + "ffn_up_exps.weight", e) @ x[s]).clamp(-lim, lim)
                y[s] += wts[s, slot] * (self._expert(p + "ffn_down_exps.weight", e) @ (F.silu(g) * u))
        cap("moe_routed", y)
        lim_s = c.swiglu_limit_shexp[il]
        g = (x @ self._t(p + "ffn_gate_shexp.weight").T).clamp(max=lim_s)
        u = (x @ self._t(p + "ffn_up_shexp.weight").T).clamp(-lim_s, lim_s)
        sh = (F.silu(g) * u) @ self._t(p + "ffn_down_shexp.weight").T
        cap("moe_shared", sh)
        return y + sh

    def block(self, h: torch.Tensor, tokens: torch.Tensor, il: int, cap: Callable[[str, torch.Tensor], None],
              attention: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Run V4 HC attention and MoE with caller-supplied attention visibility and history."""
        c, p = self.cfg, f"blk.{il}."
        S = h.shape[0]
        pre, post, comb = self.hc_mix(h, self._t(p + "hc_attn_fn.weight"), self._t(p + "hc_attn_scale.weight"), self._t(p + "hc_attn_base.weight"))
        a = torch.einsum("sj,sjd->sd", pre, h)
        cap("hc_attn_pre", a)
        a = rms(a, c.norm_eps, self._t(p + "attn_norm.weight"))
        cap("attn_norm", a)
        a = attention(a)
        cap("attn_out", a)
        h = self.hc_post(a, h, post, comb)
        cap("hc_attn_post", h.reshape(S, -1))
        pre, post, comb = self.hc_mix(h, self._t(p + "hc_ffn_fn.weight"), self._t(p + "hc_ffn_scale.weight"), self._t(p + "hc_ffn_base.weight"))
        f = torch.einsum("sj,sjd->sd", pre, h)
        cap("hc_ffn_pre", f)
        f = rms(f, c.norm_eps, self._t(p + "ffn_norm.weight"))
        cap("ffn_norm", f)
        f = self.moe(f, tokens, il, cap)
        cap("ffn_out", f)
        h = self.hc_post(f, h, post, comb)
        cap("layer_out", h.reshape(S, -1))
        return h

    def head_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Collapse the HC stream; the confidence head reads this before RMS norm."""
        c = self.cfg
        mixes = rms(h.flatten(1), c.norm_eps) @ self._t("output_hc_fn.weight").T
        pre = torch.sigmoid(mixes * self._t("output_hc_scale.weight") + self._t("output_hc_base.weight")) + c.hc_eps
        return torch.einsum("sj,sjd->sd", pre, h)

    def forward(self, tokens: Sequence[int], capture: Optional[Callable[[str, torch.Tensor], None]] = None,
                image_rows: Optional[torch.Tensor] = None, sentinel_table: Optional[torch.Tensor] = None, *,
                history: Optional[DeepSeekV4TextHistory] = None) -> torch.Tensor:
        """Run the full causal sequence; returns logits for every position [S, vocab].

        With image sentinels in ``tokens`` (see ``deepseek4_vision``), ``image_rows``
        are the aligner outputs of every IMAGE sentinel in order and
        ``sentinel_table`` the five learned sentinel vectors.
        """
        c = self.cfg
        tokens = torch.as_tensor(list(tokens), dtype=torch.long)
        if history is not None:
            from .deepseek4_vision import is_sentinel
            if image_rows is not None or sentinel_table is not None or bool(is_sentinel(tokens).any()):
                raise ValueError("cached DeepSeek-V4 reference histories are text-only")
            if len(history.layers) != c.n_layer or any(
                (layer.raw.shape[0] if layer.raw is not None else 0) != history.position for layer in history.layers
            ):
                raise ValueError("cached DeepSeek-V4 reference history has inconsistent layer positions")

        def cap_fn(il: int):
            def f(name: str, t: torch.Tensor) -> None:
                if capture is not None:
                    capture(f"layer{il}_{name}" if il >= 0 else name, t.detach())
            return f

        x = self._t("token_embd.weight")[tokens]
        if sentinel_table is not None:
            from .deepseek4_vision import merge_embeddings
            x = merge_embeddings(x, tokens, image_rows, sentinel_table)
        h = x[:, None, :].repeat(1, c.hc_mult, 1)
        cap_fn(-1)("embedding", x)
        for il in range(c.n_layer):
            cap = cap_fn(il)
            layer = history.layers[il] if history is not None else None
            h = self.block(h, tokens, il, cap, lambda a: self.attention(a, tokens, il, cap, layer))
        y = self.head_hidden(h)
        cap_fn(-1)("hc_head", y)
        y = rms(y, c.norm_eps, self._t("output_norm.weight"))
        cap_fn(-1)("final_norm", y)
        logits = y @ self._t("output.weight").T
        cap_fn(-1)("logits", logits)
        if history is not None:
            history.position += len(tokens)
        return logits

    def new_text_history(self) -> DeepSeekV4TextHistory:
        """Allocate a clean, independent request for prefill plus frozen cached decode."""
        return DeepSeekV4TextHistory([DeepSeekV4LayerHistory() for _ in range(self.cfg.n_layer)])

    def frozen_text_logits(self, histories: Sequence[tuple[Sequence[int], Sequence[int]]],
                           on_layer: Optional[Callable[[int], None]] = None) -> list[torch.Tensor]:
        """Execute independent cached histories layer-major, sharing only original weight reads.

        Teacher inputs are immutable, so the topological order may move the
        next token of layer L before an earlier token of layer L+1. Histories
        never share KV state; neither prefill nor each scalar decode changes its
        FP32 geometry. This keeps the original GGUF working set at one layer
        even when several independent histories visit the same experts.
        """
        from .deepseek4_vision import is_sentinel
        c = self.cfg
        batches = [[torch.as_tensor(list(prompt), dtype=torch.long)] +
                   [torch.tensor([token], dtype=torch.long) for token in teachers]
                   for prompt, teachers in histories]
        if not batches or any(not tokens[0].numel() or any(is_sentinel(row).any() for row in tokens)
                              for tokens in batches):
            raise ValueError("frozen DeepSeek-V4 histories must be nonempty text requests")
        embedding = self._t("token_embd.weight")
        hidden = [[embedding[ids][:, None, :].repeat(1, c.hc_mult, 1) for ids in case] for case in batches]
        del embedding

        def no_capture(_name: str, _value: torch.Tensor) -> None:
            pass

        for il in range(c.n_layer):
            for i, ids in enumerate(batches):
                state = DeepSeekV4LayerHistory()
                for j, tokens in enumerate(ids):
                    def run_attention(a: torch.Tensor) -> torch.Tensor:
                        return self.attention(a, tokens, il, no_capture, state)
                    hidden[i][j] = self.block(hidden[i][j], tokens, il, no_capture, run_attention)
            if on_layer:
                on_layer(il)
        # Keep each original head shape (all prompt rows and one row per
        # scalar teacher), and share only the immutable matrices by operation.
        mix_weight = self._t("output_hc_fn.weight")
        scale = self._t("output_hc_scale.weight")
        base = self._t("output_hc_base.weight")
        gain = self._t("output_norm.weight")
        output = self._t("output.weight")
        result = []
        for case in hidden:
            rows = []
            for h in case:
                mixes = rms(h.flatten(1), c.norm_eps) @ mix_weight.T
                pre = torch.sigmoid(mixes * scale + base) + c.hc_eps
                y = rms(torch.einsum("sj,sjd->sd", pre, h), c.norm_eps, gain)
                rows.append((y @ output.T)[-1].clone())
            result.append(torch.stack(rows))
        return result

    def greedy(self, prompt: Sequence[int], n_decode: int, capture_step: Optional[Callable[[int, str, torch.Tensor], None]] = None,
               image_rows: Optional[torch.Tensor] = None, sentinel_table: Optional[torch.Tensor] = None) -> List[int]:
        """Prefill then ``n_decode`` greedy steps (full recompute per step); returns generated ids."""
        seq = list(prompt)
        out: List[int] = []
        for step in range(n_decode + 1):
            cb = (lambda n, t, s=step: capture_step(s, n, t)) if capture_step else None
            logits = self.forward(seq, cb, image_rows, sentinel_table)
            nxt = int(logits[-1].argmax())
            out.append(nxt)
            seq.append(nxt)
        return out
