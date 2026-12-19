"""Exact-GGUF CPU/FP32 NemoChonk (Mistral 5 Nano/Flash) reference oracle.

Equations match upstream llama.cpp PR #35028 (`src/models/nemochonk.cpp`,
`conversion/nemochonk.py`, `src/llama-graph.cpp`, `ggml/src/ggml-cpu/ops.cpp`)
and Mistral's `params.json` contract for `NemoChonk-Nano-95B-A7B-Preview`.

Native directory slices are the sole weight source. Expert tensors are decoded
lazily per selected expert so the oracle runs comfortably on CPU/FP32 without
materializing the full 95B model in FP32. Supports both the 40-layer trunk and
the optional external `blk.40` MTP sidecar GGUF.
"""
from dataclasses import dataclass, field
from types import SimpleNamespace
import math

import numpy as np
import torch
import torch.nn.functional as F

from .base import AbstractReferenceModel
from .registry import ModelRegistry
from .pipeline_stages import PipelineStage as S
from .qwen4exp import rms_gain
from .loaders.gguf_parser import GGUFParser
from .loaders.dequantize import dequantize, get_quantization_info
from collections import OrderedDict


class NemoChonkSliceWeights:
    """Native GGUF slice reader that normalizes trailing GGML singleton dimensions.

    Unsloth/llama.cpp GGUF exports may store 4D GGML shapes like [3072, 262144, 1, 1]
    which gguf_parser reverses to (1, 1, 262144, 3072). Leading 1-dims are stripped
    to canonical (rows, cols) / (experts, rows, cols) / (dim,) shapes without ever
    materializing whole 3D expert tensors.
    """

    def __init__(self, path, cache_bytes=1 << 30):
        self.parser = GGUFParser(path)
        self.parser.parse()
        self.directory = {t.name: t for t in self.parser.tensors}
        self.cache_bytes = int(cache_bytes)
        self.cache = OrderedDict()
        self.decoded_bytes = 0

    def close(self):
        self.cache.clear()
        self.decoded_bytes = 0
        self.parser.close()

    @staticmethod
    def _canonical_shape(shape):
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
        return tuple(shape)

    def _decode(self, name, index=None):
        key = (name, index)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        info = self.directory[name]
        cshape = self._canonical_shape(info.shape)
        if len(cshape) == 3 and index is None:
            raise ValueError(f'{name}: 3D expert tensor requires selected-expert index')
        shape = cshape if index is None else cshape[1:]
        if index is not None and not 0 <= index < cshape[0]:
            raise IndexError(f'{name}: expert/row slice {index} out of range [0, {cshape[0]})')
        fmt = get_quantization_info(info.type)
        count = math.prod(shape)
        if not fmt['block_size'] or count % fmt['block_size']:
            raise ValueError(f'{name}: slice count {count} incompatible with {info.type.name}')
        size = count // fmt['block_size'] * fmt['block_bytes']
        start = 0 if index is None else index * size
        raw = self.parser.read_tensor_data(info)
        try:
            payload = bytes(raw[start:start + size])
        finally:
            raw.release()
        result = torch.from_numpy(dequantize(payload, info.type, shape).copy())
        nbytes = result.numel() * result.element_size()
        if nbytes <= self.cache_bytes:
            while self.decoded_bytes + nbytes > self.cache_bytes and self.cache:
                _, old = self.cache.popitem(last=False)
                self.decoded_bytes -= old.numel() * old.element_size()
            self.cache[key] = result
            self.decoded_bytes += nbytes
        return result

    def tensor(self, name):
        return self._decode(name)

    def slice(self, name, index):
        return self._decode(name, int(index))

    def rows(self, name, indices):
        unique, inverse = torch.unique(indices.cpu().long(), sorted=True, return_inverse=True)
        decoded = torch.stack([self.slice(name, i) for i in unique.tolist()])
        return decoded[inverse].reshape(*indices.shape, -1)

    def linear(self, value, name, expert=None):
        weight = self.tensor(name) if expert is None else self.slice(name, expert)
        return F.linear(value, weight)

    def row_range(self, name, start, end):
        info = self.directory[name]
        cshape = self._canonical_shape(info.shape)
        if len(cshape) != 2 or not 0 <= start < end <= cshape[0]:
            raise ValueError(f'{name}: invalid row tile [{start}, {end}) for shape {cshape}')
        fmt = get_quantization_info(info.type)
        width = cshape[1]
        stride = width // fmt['block_size'] * fmt['block_bytes']
        raw = self.parser.read_tensor_data(info)
        try:
            payload = bytes(raw[start * stride:end * stride])
        finally:
            raw.release()
        return torch.from_numpy(dequantize(payload, info.type, (end - start, width)).copy())


def validate_nemochonk_metadata(metadata):
    """Authenticate canonical upstream PR #35028 NemoChonk GGUF metadata."""
    if metadata.get('general.architecture') != 'nemochonk':
        raise ValueError('exact nemochonk GGUF required')
    n_layers = int(metadata['nemochonk.block_count'])
    predictor_layers = int(metadata.get('nemochonk.nextn_predict_layers', 0))
    main_layers = n_layers - predictor_layers
    if main_layers <= 0 or predictor_layers not in (0, 1):
        raise ValueError(f'invalid nemochonk block_count={n_layers}, nextn={predictor_layers}')
    if int(metadata['nemochonk.hyper_connection.count']) != 3:
        raise ValueError('nemochonk requires 3-stream wide residual')
    if int(metadata['nemochonk.ssm.conv_kernel']) != 4:
        raise ValueError('nemochonk requires GDP conv_kernel=4')
    if int(metadata['nemochonk.ssm.state_size']) != 128:
        raise ValueError('nemochonk requires GDP state_size=128')
    if int(metadata['nemochonk.expert_gating_func']) != 2:
        raise ValueError('nemochonk requires sigmoid expert gating (2)')
    if int(metadata['nemochonk.expert_shared_count']) != 1:
        raise ValueError('nemochonk requires 1 shared expert')
    bias_space = metadata.get('nemochonk.router_bias_space', 'score')
    if bias_space not in ('score', 'logit'):
        raise ValueError(f'unsupported router_bias_space={bias_space}')
    return main_layers, predictor_layers


def clamped_relu_sqr(x: torch.Tensor, limit: float = 16.0) -> torch.Tensor:
    """Clamped ReLU^2: (max(0, limit * tanh(x / limit)))^2."""
    if limit > 0.0:
        x = torch.tanh(x / limit) * limit
    x = F.relu(x)
    return x * x


def l2_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact ggml_l2_norm: x / max(||x||_2, eps) matching llama.cpp build_gdn_l2_norm."""
    norm = torch.sqrt(x.square().sum(dim=-1, keepdim=True)).clamp_min(eps)
    return x / norm


def layer_norm_affine(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """Standard LayerNorm with affine weight and bias over the last dimension."""
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).square().mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps) * weight + bias


@dataclass
class NemoChonkCache:
    """Serial reference cache for trunk (GDP conv+state, MQA KV, DSA indexer K) and MTP."""
    layers: dict = field(default_factory=dict)
    position: int = 0


class NemoChonkReferenceModel(AbstractReferenceModel):
    """Exact-GGUF CPU/FP32 NemoChonk reference oracle (trunk + optional MTP sidecar)."""

    def load_model(self, tokenizer=None, cache_bytes=1 << 30, mtp_checkpoint_path=None, **kwargs):
        if self.device.type != 'cpu' or self.dtype != torch.float32:
            raise ValueError('NemoChonk parity reference requires CPU/FP32')
        self.weights = NemoChonkSliceWeights(self.checkpoint_path, cache_bytes)
        self.meta = self.weights.parser.metadata
        self.main_layers, self.predictor_layers = validate_nemochonk_metadata(self.meta)
        self.mtp_weights = None
        if mtp_checkpoint_path is not None:
            self.mtp_weights = NemoChonkSliceWeights(mtp_checkpoint_path, cache_bytes // 2)

        self.d_model = int(self.meta['nemochonk.embedding_length'])
        self.n_stream = int(self.meta['nemochonk.hyper_connection.count'])
        self.n_heads = int(self.meta['nemochonk.attention.head_count'])
        self.head_dim = int(self.meta['nemochonk.attention.key_length'])
        self.rms_eps = float(self.meta['nemochonk.attention.layer_norm_rms_epsilon'])
        self.ln_eps = float(self.meta['nemochonk.attention.layer_norm_epsilon'])
        self.vocab_size = int(self.meta.get('nemochonk.vocab_size', NemoChonkSliceWeights._canonical_shape(self.weights.directory['token_embd.weight'].shape)[0]))

        # Per-layer arrays
        kv_arr = self.meta['nemochonk.attention.head_count_kv']
        ff_arr = self.meta['nemochonk.feed_forward_length']
        exp_ff_arr = self.meta['nemochonk.expert_feed_forward_length']
        self.head_count_kv = [int(v) for v in kv_arr] if isinstance(kv_arr, list) else [int(kv_arr)] * self.main_layers
        self.ff_length = [int(v) for v in ff_arr] if isinstance(ff_arr, list) else [int(ff_arr)] * self.main_layers
        self.exp_ff_length = [int(v) for v in exp_ff_arr] if isinstance(exp_ff_arr, list) else [int(exp_ff_arr)] * self.main_layers

        # GDP parameters
        self.ssm_h = int(self.meta['nemochonk.ssm.group_count'])
        self.ssm_d = int(self.meta['nemochonk.ssm.state_size'])
        self.ssm_inner = int(self.meta['nemochonk.ssm.inner_size'])
        self.ssm_v = self.ssm_inner // self.ssm_h
        self.ssm_conv_k = int(self.meta['nemochonk.ssm.conv_kernel'])
        self.ssm_r = 3
        self.ssm_decay_min = float(self.meta.get('nemochonk.ssm.decay_min', 0.0))

        # DSA indexer parameters
        self.idx_heads = int(self.meta['nemochonk.attention.indexer.head_count'])
        self.idx_dim = int(self.meta['nemochonk.attention.indexer.key_length'])
        self.idx_topk = int(self.meta['nemochonk.attention.indexer.top_k'])

        # MoE parameters
        self.n_experts = int(self.meta['nemochonk.expert_count'])
        self.top_k = int(self.meta['nemochonk.expert_used_count'])
        self.moe_latent = int(self.meta['nemochonk.moe_latent_size'])
        self.expert_scale = float(self.meta['nemochonk.expert_weights_scale'])
        self.expert_norm = bool(self.meta['nemochonk.expert_weights_norm'])
        self.router_bias_on_logits = (self.meta.get('nemochonk.router_bias_space', 'score') == 'logit')
        self.relu_clamp = 16.0

        self.tokenizer = tokenizer
        config = SimpleNamespace(
            architectures=['NemoChonkForCausalLM'],
            num_hidden_layers=self.main_layers,
            num_attention_heads=self.n_heads,
            num_key_value_heads=1,
            hidden_size=self.d_model,
            head_dim=self.head_dim,
            vocab_size=self.vocab_size,
        )
        self.hf_model = SimpleNamespace(config=config)
        self.model = self

    def close(self):
        self.weights.close()
        if self.mtp_weights is not None:
            self.mtp_weights.close()

    def capture_stage(self, stage, tensor, layer_idx=-1):
        if self.capture_stages is not None and stage not in self.capture_stages:
            return
        value = tensor.detach().cpu()
        if value.is_floating_point():
            value = value.float()
        self.snapshots[(stage, layer_idx)] = value.numpy().copy()

    def _wide_read(self, streams: torch.Tensor, w_name: str, norm_name: str, weights=None) -> torch.Tensor:
        wt = weights or self.weights
        w = wt.tensor(w_name)  # [3]
        # streams: [B, T, 3, H]
        mixed = torch.einsum('s,btsh->bth', w, streams)
        return rms_gain(mixed, wt.tensor(norm_name), self.rms_eps)

    def _wide_write(self, streams: torch.Tensor, mix_name: str, w_name: str, update: torch.Tensor, weights=None) -> torch.Tensor:
        wt = weights or self.weights
        mix = wt.tensor(mix_name)  # [3, 3] (in GGUF dims [3, 3]; note ggml_mul_mat(mix, streams)!)
        w = wt.tensor(w_name)      # [3]
        # ggml_mul_mat(mix, streams) contracts mix's inner dim (cols) with streams' inner dim (n_stream).
        # Since mix is diagonal in NemoChonk, mix == mix.T, and F.linear(streams_T, mix) is exact for general 3x3 too.
        mixed = torch.einsum('ds,btsh->btdh', mix, streams)
        return mixed + update.unsqueeze(2) * w.view(1, 1, self.n_stream, 1)

    def _run_gdp(self, x: torch.Tensor, layer_idx: int, cache: NemoChonkCache) -> torch.Tensor:
        """Exact Gated DeltaProduct (P=3 Householder steps, exact [H, 128, 64] state)."""
        p = f'blk.{layer_idx}.'
        B, T, _ = x.shape
        H, D, V, R, K = self.ssm_h, self.ssm_d, self.ssm_v, self.ssm_r, self.ssm_conv_k
        channels = H * (D + R * (D + V))

        q_proj = self.weights.linear(x, p + 'attn_q.weight')  # [B, T, H*D]
        k_proj = self.weights.linear(x, p + 'attn_k.weight')  # [B, T, R*H*D]
        v_proj = self.weights.linear(x, p + 'attn_v.weight')  # [B, T, R*H*V]
        qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1)     # [B, T, channels]

        state_dict = cache.layers.setdefault(layer_idx, {})
        if 'conv_state' not in state_dict:
            state_dict['conv_state'] = torch.zeros(B, K - 1, channels, dtype=torch.float32)
            state_dict['ssm_state'] = torch.zeros(B, H, D, V, dtype=torch.float32)

        conv_in = torch.cat((state_dict['conv_state'], qkv), dim=1)  # [B, K-1+T, channels]
        state_dict['conv_state'] = conv_in[:, -(K - 1):, :].clone()

        # GGUF ssm_conv1d.weight has shape [channels, K] in Python (reversed from GGML [K, channels])
        conv_w = self.weights.tensor(p + 'ssm_conv1d.weight')  # [channels, K]
        # Causal depthwise conv1d over time dimension
        conv_in_t = conv_in.transpose(1, 2)  # [B, channels, K-1+T]
        mixed = F.conv1d(conv_in_t, conv_w.unsqueeze(1), groups=channels).transpose(1, 2)  # [B, T, channels]
        mixed = F.silu(mixed)

        # Slice Q [B, T, 1, H, D], K [B, T, R, H, D], V [B, T, R, H, V]
        q_raw = mixed[:, :, :H * D].reshape(B, T, H, D)
        k_raw = mixed[:, :, H * D:H * D * (1 + R)].reshape(B, T, R, H, D)
        v_raw = mixed[:, :, H * D * (1 + R):].reshape(B, T, R, H, V)

        q = l2_norm_last(q_raw, 1e-6)  # [B, T, H, D]
        k = l2_norm_last(k_raw, 1e-6)  # [B, T, R, H, D]

        beta = torch.sigmoid(self.weights.linear(x, p + 'ssm_beta.weight')).reshape(B, T, R, H)
        alpha = self.weights.linear(x, p + 'ssm_alpha.weight') + self.weights.tensor(p + 'ssm_dt.bias')
        g = F.softplus(alpha) * self.weights.tensor(p + 'ssm_a.weight')  # [B, T, H]
        if self.ssm_decay_min < 0.0:
            g = g.clamp(min=self.ssm_decay_min, max=0.0)

        scale = 1.0 / math.sqrt(float(D))
        S_mat = state_dict['ssm_state']  # [B, H, D, V]
        outs = []
        for t in range(T):
            # Step 0: apply decay exp(g), then delta update
            S_mat = S_mat * torch.exp(g[:, t, :]).view(B, H, 1, 1)
            for step in range(R):
                kt = k[:, t, step, :, :]   # [B, H, D]
                vt = v_raw[:, t, step, :, :]  # [B, H, V]
                bt = beta[:, t, step, :].view(B, H, 1)  # [B, H, 1]
                # sum_d S[d, v] * k[d] -> [B, H, V]
                proj = torch.einsum('bhdv,bhd->bhv', S_mat, kt)
                delta = (vt - proj) * bt
                S_mat = S_mat + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            qt = q[:, t, :, :] * scale  # [B, H, D]
            ot = torch.einsum('bhdv,bhd->bhv', S_mat, qt)  # [B, H, V]
            outs.append(ot)
        state_dict['ssm_state'] = S_mat
        out = torch.stack(outs, dim=1).reshape(B, T, H * V)  # [B, T, 1536]

        gate = F.silu(self.weights.linear(x, p + 'attn_gate.weight'))
        out = out * gate
        out = rms_gain(out, self.weights.tensor(p + 'ssm_norm.weight'), self.rms_eps, group_width=V)
        return self.weights.linear(out, p + 'attn_output.weight')

    def _run_mqa_dsa(self, x: torch.Tensor, layer_idx: int, cache: NemoChonkCache, weights=None) -> torch.Tensor:
        """Exact NoPE Sparse MQA + DSA Lightning Indexer."""
        wt = weights or self.weights
        p = f'blk.{layer_idx}.'
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim

        q = wt.linear(x, p + 'attn_q.weight').reshape(B, T, H, D)
        k = wt.linear(x, p + 'attn_k.weight').reshape(B, T, 1, D)
        v = wt.linear(x, p + 'attn_v.weight').reshape(B, T, 1, D)

        idx_k_raw = wt.linear(x, p + 'indexer.attn_k.weight')
        idx_k = layer_norm_affine(
            idx_k_raw,
            wt.tensor(p + 'indexer.k_norm.weight'),
            wt.tensor(p + 'indexer.k_norm.bias'),
            self.ln_eps,
        )  # [B, T, idx_dim]

        state_dict = cache.layers.setdefault(layer_idx, {})
        if 'k' in state_dict:
            k_all = torch.cat((state_dict['k'], k), dim=1)
            v_all = torch.cat((state_dict['v'], v), dim=1)
            idx_k_all = torch.cat((state_dict['idx_k'], idx_k), dim=1)
        else:
            k_all, v_all, idx_k_all = k, v, idx_k
        state_dict['k'] = k_all
        state_dict['v'] = v_all
        state_dict['idx_k'] = idx_k_all

        total_kv = k_all.shape[1]
        past_len = total_kv - T
        # Causal mask [T, total_kv]
        q_pos = torch.arange(past_len, total_kv).unsqueeze(1)
        k_pos = torch.arange(total_kv).unsqueeze(0)
        causal_allowed = k_pos <= q_pos  # [T, total_kv]

        if total_kv > self.idx_topk:
            idx_q_in = layer_norm_affine(
                x,
                wt.tensor(p + 'indexer.q_norm.weight'),
                wt.tensor(p + 'indexer.q_norm.bias'),
                self.ln_eps,
            )
            idx_q = wt.linear(idx_q_in, p + 'indexer.attn_q_b.weight').reshape(B, T, self.idx_heads, self.idx_dim)
            idx_w = wt.linear(x, p + 'indexer.proj.weight') / math.sqrt(float(self.idx_dim * self.idx_heads))  # [B, T, 4]
            # score[b, t, ik] = sum_h w[b, t, h] * relu(dot(idx_q[b, t, h], idx_k[b, ik]))
            qk_idx = torch.einsum('bthd,bkd->bthk', idx_q, idx_k_all)
            idx_scores = torch.einsum('bth,bthk->btk', idx_w, F.relu(qk_idx))
            idx_scores = idx_scores.masked_fill(~causal_allowed.unsqueeze(0), float('-inf'))
            top_indices = torch.topk(idx_scores, k=self.idx_topk, dim=-1, largest=True, sorted=False).indices  # [B, T, topk]
            sparse_mask = torch.zeros(B, T, total_kv, dtype=torch.bool)
            sparse_mask.scatter_(-1, top_indices, True)
            allowed = sparse_mask & causal_allowed.unsqueeze(0)
        else:
            allowed = causal_allowed.unsqueeze(0).expand(B, T, total_kv)

        # NoPE MQA: q [B, T, H, D], k_all [B, total_kv, 1, D], v_all [B, total_kv, 1, D]
        scores = torch.einsum('bthd,bkd->bhtk', q, k_all[:, :, 0, :]) / math.sqrt(float(D))
        scores = scores.masked_fill(~allowed.unsqueeze(1), float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum('bhtk,bkd->bthd', probs, v_all[:, :, 0, :]).reshape(B, T, H * D)
        return wt.linear(attn_out, p + 'attn_output.weight')

    def _run_dense_ffn(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        p = f'blk.{layer_idx}.'
        h = clamped_relu_sqr(self.weights.linear(x, p + 'ffn_up.weight'), self.relu_clamp)
        return self.weights.linear(h, p + 'ffn_down.weight')

    def _run_moe(self, cur: torch.Tensor, shortcut: torch.Tensor, layer_idx: int, weights=None) -> torch.Tensor:
        """Exact Latent Shortcut MoE with clamped ReLU^2 and sigmoid + score-bias routing."""
        wt = weights or self.weights
        p = f'blk.{layer_idx}.'
        B, T, _ = cur.shape

        logits = wt.linear(shortcut, p + 'ffn_gate_inp.weight')  # [B, T, E]
        probs = torch.sigmoid(logits)
        bias = wt.tensor(p + 'exp_probs_b.bias')
        sel_scores = (logits if self.router_bias_on_logits else probs) + bias
        topk_ids = torch.topk(sel_scores, k=self.top_k, dim=-1, largest=True, sorted=True).indices
        topk_w = probs.gather(-1, topk_ids)
        if self.expert_norm:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_w = topk_w * self.expert_scale

        latent = wt.linear(shortcut, p + 'ffn_latent_down.weight')  # [B, T, 768]
        flat_latent = latent.reshape(-1, self.moe_latent)
        flat_ids = topk_ids.reshape(-1, self.top_k)
        flat_w = topk_w.reshape(-1, self.top_k)
        routed_flat = torch.zeros_like(flat_latent)

        unique_experts = torch.unique(flat_ids).tolist()
        for eid in unique_experts:
            tok_idx, slot_idx = torch.where(flat_ids == eid)
            if tok_idx.numel() == 0:
                continue
            inp = flat_latent[tok_idx]
            h = clamped_relu_sqr(wt.linear(inp, p + 'ffn_up_exps.weight', expert=eid), self.relu_clamp)
            out_e = wt.linear(h, p + 'ffn_down_exps.weight', expert=eid)
            routed_flat.index_add_(0, tok_idx, out_e * flat_w[tok_idx, slot_idx].unsqueeze(-1))

        routed = routed_flat.reshape(B, T, self.moe_latent)
        routed = rms_gain(routed, wt.tensor(p + 'ffn_routed_norm.weight'), self.rms_eps)
        routed_up = wt.linear(routed, p + 'ffn_latent_up.weight')

        shared_h = clamped_relu_sqr(wt.linear(cur, p + 'ffn_up_shexp.weight'), self.relu_clamp)
        shared = wt.linear(shared_h, p + 'ffn_down_shexp.weight')
        return shared + routed_up

    def forward_trunk(self, input_ids: torch.Tensor, cache: NemoChonkCache = None, capture: bool = False):
        """Run exact trunk forward pass, returning (logits, final_hidden, cache)."""
        if cache is None:
            cache = NemoChonkCache()
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, T = input_ids.shape
        x = self.weights.rows('token_embd.weight', input_ids)  # [B, T, 3072]
        if capture:
            self.capture_stage(S.EMBEDDING, x, -1)

        # Initialize 3-stream wide residual by replicating embedding
        streams = x.unsqueeze(2).expand(B, T, self.n_stream, self.d_model).clone()

        for il in range(self.main_layers):
            p = f'blk.{il}.'
            is_recr = (self.head_count_kv[il] == 0)
            has_moe = (self.exp_ff_length[il] > 0)
            has_dense = (self.ff_length[il] > 0)

            cur = self._wide_read(streams, p + 'hc_attn_read.weight', p + 'attn_norm.weight')
            shortcut = self._wide_read(streams, p + 'hc_moe_read.weight', p + 'ffn_pre_exp_norm.weight') if has_moe else None
            if capture:
                self.capture_stage(S.ATTENTION_NORM, cur, il)

            if is_recr:
                mixer_out = self._run_gdp(cur, il, cache)
            else:
                mixer_out = self._run_mqa_dsa(cur, il, cache)
            if capture:
                self.capture_stage(S.ATTENTION_OUTPUT, mixer_out, il)

            streams = self._wide_write(streams, p + 'hc_attn_mix.weight', p + 'hc_attn_write.weight', mixer_out)

            if has_moe or has_dense:
                ffn_in = self._wide_read(streams, p + 'hc_ffn_read.weight', p + 'ffn_norm.weight')
                if has_moe:
                    ffn_out = self._run_moe(ffn_in, shortcut, il)
                else:
                    ffn_out = self._run_dense_ffn(ffn_in, il)
                streams = self._wide_write(streams, p + 'hc_ffn_mix.weight', p + 'hc_ffn_write.weight', ffn_out)

            if capture:
                self.capture_stage(S.LAYER_OUTPUT, streams.reshape(B, T, -1), il)

        final_h = self._wide_read(streams, 'hc_head_read.weight', 'output_norm.weight')
        if capture:
            self.capture_stage(S.FINAL_NORM, final_h, -1)

        # Compute logits for last token (or all tokens if small) using bounded row tiles to stay RAM-friendly
        logits = self.compute_logits(final_h)
        if capture:
            self.capture_stage(S.LM_HEAD, logits, -1)
        cache.position += T
        return logits, final_h, cache

    def forward_mtp(self, next_token_ids: torch.Tensor, trunk_hidden: torch.Tensor, mtp_cache: NemoChonkCache = None):
        """Run exact blk.40 MTP sidecar forward pass."""
        wt = self.mtp_weights if self.mtp_weights is not None else self.weights
        il = self.main_layers
        p = f'blk.{il}.'
        if mtp_cache is None:
            mtp_cache = NemoChonkCache()
        if next_token_ids.ndim == 1:
            next_token_ids = next_token_ids.unsqueeze(0)
        e = self.weights.rows('token_embd.weight', next_token_ids)
        e = rms_gain(e, wt.tensor(p + 'nextn.enorm.weight'), self.rms_eps)
        h = rms_gain(trunk_hidden, wt.tensor(p + 'nextn.hnorm.weight'), self.rms_eps)
        x = wt.linear(torch.cat((e, h), dim=-1), p + 'nextn.eh_proj.weight')
        cur = rms_gain(x, wt.tensor(p + 'attn_norm.weight'), self.rms_eps)
        residual = x + self._run_mqa_dsa(cur, il, mtp_cache, weights=wt)
        cur = rms_gain(residual, wt.tensor(p + 'ffn_norm.weight'), self.rms_eps)
        if (p + 'ffn_pre_exp_norm.weight') in wt.directory:
            routed_in = rms_gain(x, wt.tensor(p + 'ffn_pre_exp_norm.weight'), self.rms_eps)
        else:
            routed_in = cur
        out = residual + self._run_moe(cur, routed_in, il, weights=wt)
        final_h = rms_gain(out, wt.tensor(p + 'nextn.shared_head_norm.weight'), self.rms_eps)
        logits = self.compute_logits(final_h)
        mtp_cache.position += next_token_ids.shape[1]
        return logits, final_h, mtp_cache

    def compute_logits(self, hidden: torch.Tensor, tile_rows: int = 16384) -> torch.Tensor:
        """Compute full-vocab FP32 logits via tiled native output.weight decoding."""
        chunks = []
        for start in range(0, self.vocab_size, tile_rows):
            end = min(start + tile_rows, self.vocab_size)
            w_tile = self.weights.row_range('output.weight', start, end)
            chunks.append(F.linear(hidden, w_tile))
        return torch.cat(chunks, dim=-1)

    def forward(self, input_ids, capture_stages=None, **kwargs):
        self.snapshots = {}
        self.capture_stages = capture_stages
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        logits, hidden, cache = self.forward_trunk(input_ids, cache=None, capture=(capture_stages is not None))
        return {'logits': logits, 'hidden': hidden, 'cache': cache, 'snapshots': self.snapshots}


ModelRegistry.register('nemochonk', NemoChonkReferenceModel)
