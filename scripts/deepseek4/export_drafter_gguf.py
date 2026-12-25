#!/usr/bin/env python3
"""Export the drafter of an official DeepSeek-V4 checkpoint and pack it for Llaminar.

usage:
  export_drafter_gguf.py --source HF_DIR --target TARGET.gguf --external OUT.gguf
  export_drafter_gguf.py --source HF_DIR --target TARGET.gguf --embed OUT_DIR

HF_DIR is an original DeepSeek checkpoint directory (``config.json``,
``model.safetensors.index.json`` and at least the shards holding ``mtp.*``,
``embed.weight`` and ``head.weight``). TARGET.gguf is the first (or only) shard
of the target GGUF that the drafter belongs to. Two distinct methods exist and
are never converted into one another:

* ``dspark``: the block drafter of Vision-Exp (``dspark_*`` config keys, stages
  ``mtp.0..N-1``). Its GGUF directory is llama.cpp's ``dflash`` layout.
* ``nextn``: the learned next-token layer of V4-Flash (``mtp.0.e_proj`` and
  ``mtp.0.h_proj``). Its GGUF directory is llama.cpp's ``deepseek4`` MTP-only
  layout (block 43 plus ``nextn.*``).

``--external`` writes that directory as a standalone GGUF. ``--embed`` writes the
target with the same directory inside it, under one namespace: every metadata
key and tensor name gets the prefix ``drafter.``. The target's own directory,
including ``deepseek4.block_count``, does not change. For a split target only
the first shard is rewritten (``split.tensors.count`` grows); the other shards
are linked or copied unchanged (``--shards``).

Both forms carry the same manifest (``drafter.manifest.*``): layout version,
method, borrowed target tensors, source revision and a digest of sampled rows of
the source checkpoint's embedding and head. The digest is compared with the
target's tables, so a drafter of another checkpoint with the same shapes is
rejected here and by the loader.

Weights are moved without loss by default: FP4 experts become MXFP4 blocks (bit
moves only) and FP8 matrices with power-of-two block scales become BF16, which
holds every such product exactly (checked per tensor). ``--dense q8_0`` instead
quantizes FP8 matrices like llama.cpp's converter. Output is deterministic: the
same inputs give the same bytes. A receipt JSON is written next to the output.
"""
import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

MANIFEST_VERSION = 1
PREFIX = 'drafter.'
MANIFEST = 'drafter.manifest.'
DIGEST_ROWS = 64  # evenly spaced rows of each borrowed table

# GGUF v3 metadata value types and tensor types used here.
U8, I8, U16, I16, U32, I32, F32V, BOOL, STR, ARR, U64, I64, F64V = range(13)
SCALAR = {U8: 'B', I8: 'b', U16: 'H', I16: 'h', U32: 'I', I32: 'i', F32V: 'f', BOOL: '?', U64: 'Q', I64: 'q', F64V: 'd'}
T_F32, T_Q8_0, T_BF16, T_MXFP4 = 0, 8, 30, 39
TYPE_NAME = {T_F32: 'F32', T_Q8_0: 'Q8_0', T_BF16: 'BF16', T_MXFP4: 'MXFP4'}
MAGIC = 0x46554747


class ExportError(ValueError):
    """The inputs do not describe one complete, matching drafter."""


def need(condition, why):
    if not condition:
        raise ExportError(why)


# --------------------------------------------------------------------------- safetensors

class Checkpoint:
    """Read-only view of the shards of one original checkpoint directory."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.config = json.loads((self.dir / 'config.json').read_text())
        index = json.loads((self.dir / 'model.safetensors.index.json').read_text())
        self.where = index['weight_map']
        self.shards = {}

    def _shard(self, name):
        need(name in self.where, f'source checkpoint has no tensor {name}')
        shard = self.where[name]
        if shard not in self.shards:
            path = self.dir / shard
            need(path.is_file(), f'source shard {path} is missing')
            with path.open('rb') as f:
                size, = struct.unpack('<Q', f.read(8))
                header = json.loads(f.read(size))
                view = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            header.pop('__metadata__', None)
            self.shards[shard] = (header, 8 + size, view)
        return self.shards[shard]

    def info(self, name):
        header, _, _ = self._shard(name)
        need(name in header, f'{name}: index and shard header disagree')
        return header[name]['dtype'], header[name]['shape']

    def raw(self, name, dtype, shape):
        """Return the original little-endian bytes of ``name`` as uint8 rows, with its shape checked."""
        header, base, view = self._shard(name)
        got, dims = self.info(name)
        need(got == dtype and dims == list(shape), f'{name}: expected {dtype} {list(shape)}, found {got} {dims}')
        begin, end = header[name]['data_offsets']
        return np.frombuffer(view, dtype=np.uint8, count=end - begin, offset=base + begin)

    def f32(self, name, shape):
        """Return a small F32 or BF16 tensor widened to F32."""
        dtype, _ = self.info(name)
        if dtype == 'F32':
            return self.raw(name, 'F32', shape).view('<f4').reshape(shape)
        bits = self.raw(name, 'BF16', shape).view('<u2').astype('<u4') << 16
        return bits.view('<f4').reshape(shape)

    def bf16(self, name, shape):
        return self.raw(name, 'BF16', shape).view('<u2').reshape(shape)

    def fp8(self, name, shape):
        """Return an FP8 e4m3 matrix times its 128x128 E8M0 block scales, exactly, as F32."""
        rows, cols = shape
        code = self.raw(name + '.weight', 'F8_E4M3', shape).reshape(shape)
        blocks = ((rows + 127) // 128, (cols + 127) // 128)
        scale = self.raw(name + '.scale', 'F8_E8M0', blocks).reshape(blocks)
        need(not (scale == 255).any(), f'{name}.scale holds a NaN exponent')
        power = np.ldexp(np.float32(1), scale.astype(np.int32) - 127)
        out = E4M3[code]
        need(np.isfinite(out).all(), f'{name}.weight holds a NaN code')
        out *= np.repeat(np.repeat(power, 128, 0)[:rows], 128, 1)[:, :cols]
        return out

    def dense(self, name, shape):
        """Return one projection as F32 whichever native encoding the checkpoint uses."""
        dtype, _ = self.info(name + '.weight')
        return self.fp8(name, shape) if dtype == 'F8_E4M3' else self.f32(name + '.weight', shape)

    def mxfp4(self, name, shape):
        """Move one FP4 expert matrix into ggml MXFP4 blocks without changing a value."""
        rows, cols = shape
        need(cols % 32 == 0, f'{name}: MXFP4 needs a multiple of 32 columns')
        groups = cols // 32
        packed = self.raw(name + '.weight', 'I8', (rows, cols // 2)).reshape(rows, groups, 16)
        scale = self.raw(name + '.scale', 'F8_E8M0', (rows, groups)).reshape(rows, groups, 1)
        codes = np.empty((rows, groups, 32), np.uint8)
        codes[:, :, 0::2] = packed & 15
        codes[:, :, 1::2] = packed >> 4
        return np.concatenate([scale, codes[:, :, :16] | codes[:, :, 16:] << 4], axis=2).reshape(rows, groups * 17)


def _e4m3_table():
    code = np.arange(256, dtype=np.uint32)
    exponent, mantissa = (code >> 3 & 15).astype(np.int32), (code & 7).astype(np.float32)
    value = np.where(exponent == 0, np.ldexp(mantissa / 8, -6), np.ldexp(1 + mantissa / 8, exponent - 7))
    value = np.where(code >> 7 == 1, -value, value).astype(np.float32)
    value[[127, 255]] = np.nan
    return value


E4M3 = _e4m3_table()


# --------------------------------------------------------------------------- encodings

def to_f32(x):
    return T_F32, np.ascontiguousarray(x, dtype='<f4')


def to_bf16(x, name):
    bits = np.ascontiguousarray(x, dtype='<f4').view('<u4')
    need(not (bits & 0xFFFF).any(), f'{name}: values are not exact in BF16; use --dense q8_0')
    return T_BF16, (bits >> 16).astype('<u2')


def to_q8_0(x):
    """Quantize like ggml's reference Q8_0 (absolute maximum / 127, halves away from zero)."""
    rows, cols = x.shape
    need(cols % 32 == 0, 'Q8_0 needs a multiple of 32 columns')
    out = np.empty((rows, cols // 32, 34), np.uint8)
    for begin in range(0, rows, 4096):
        block = x[begin:begin + 4096].reshape(-1, cols // 32, 32)
        d = np.abs(block).max(axis=2, keepdims=True) / np.float32(127)
        with np.errstate(divide='ignore'):
            inverse = np.where(d == 0, np.float32(0), np.float32(1) / d)
        q = block * inverse
        magnitude = np.abs(q)
        floor = np.floor(magnitude)
        q = np.sign(q) * (floor + np.floor(2 * (magnitude - floor)))
        out[begin:begin + 4096, :, :2] = d.astype('<f2').view(np.uint8)
        out[begin:begin + 4096, :, 2:] = q.astype(np.int8).view(np.uint8)
    return T_Q8_0, out.reshape(rows, -1)


# --------------------------------------------------------------------------- GGUF

def gguf_string(text):
    data = text.encode()
    return struct.pack('<Q', len(data)) + data


def kv(key, kind, value, element=None):
    out = gguf_string(key) + struct.pack('<I', kind)
    if kind == STR:
        return out + gguf_string(value)
    if kind == ARR:
        out += struct.pack('<IQ', element, len(value))
        if element == STR:
            return out + b''.join(gguf_string(v) for v in value)
        return out + struct.pack(f'<{len(value)}{SCALAR[element]}', *value)
    return out + struct.pack('<' + SCALAR[kind], value)


class Gguf:
    """Header of one GGUF v3 file: raw metadata spans, decoded scalars and tensor extents."""

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as f:
            self.view = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, tensors, entries = struct.unpack_from('<IIQQ', self.view, 0)
        need(magic == MAGIC and version == 3, f'{path}: not a GGUF v3 file')
        self.kvs, self.meta, self.tensors = [], {}, []
        pos = 24
        for _ in range(entries):
            start = pos
            key, pos = self._string(pos)
            kind, = struct.unpack_from('<I', self.view, pos)
            value, end = self._value(kind, pos + 4)
            self.kvs.append((key, start, pos + 4, end))
            self.meta[key] = value
            pos = end
        for _ in range(tensors):
            name, pos = self._string(pos)
            rank, = struct.unpack_from('<I', self.view, pos)
            dims = struct.unpack_from(f'<{rank}Q', self.view, pos + 4)
            kind, offset = struct.unpack_from('<IQ', self.view, pos + 4 + 8 * rank)
            pos += 16 + 8 * rank
            self.tensors.append((name, dims, kind, offset))
        self.align = self.meta.get('general.alignment', 32)
        self.data = pos + (-pos) % self.align

    def _string(self, pos):
        size, = struct.unpack_from('<Q', self.view, pos)
        return self.view[pos + 8:pos + 8 + size].decode(), pos + 8 + size

    def _value(self, kind, pos):
        """Decode scalars, strings and short arrays; long arrays are only measured."""
        if kind in SCALAR:
            return struct.unpack_from('<' + SCALAR[kind], self.view, pos)[0], pos + struct.calcsize(SCALAR[kind])
        if kind == STR:
            return self._string(pos)
        need(kind == ARR, f'{self.path}: unknown metadata type {kind}')
        element, count = struct.unpack_from('<IQ', self.view, pos)
        pos += 12
        if element in SCALAR:
            end = pos + count * struct.calcsize(SCALAR[element])
            return list(struct.unpack_from(f'<{count}{SCALAR[element]}', self.view, pos)) if count < 4096 else count, end
        need(element == STR, f'{self.path}: nested metadata arrays are not supported')
        for _ in range(count):
            size, = struct.unpack_from('<Q', self.view, pos)
            pos += 8 + size
        return count, pos

    def raw_kv(self, index):
        _, start, _, end = self.kvs[index]
        return self.view[start:end]

    def tensor_bytes(self, name):
        """Return (dims, type, memoryview up to the next tensor or the file end) of one tensor."""
        order = sorted(t[3] for t in self.tensors) + [len(self.view) - self.data]
        for got, dims, kind, offset in self.tensors:
            if got == name:
                return dims, kind, memoryview(self.view)[self.data + offset:self.data + min(o for o in order if o > offset)]
        return None

    def shards(self):
        """Return every shard path of this target in order; the given file must be the first."""
        count = self.meta.get('split.count', 1)
        if count <= 1:
            return [self.path]
        match = re.fullmatch(r'(.*)-00001-of-(\d{5})\.gguf', self.path.name)
        need(match and int(match[2]) == count and self.meta.get('split.no', 0) == 0,
             f'{self.path}: --target must name the first shard of the split set')
        paths = [self.path.with_name(f'{match[1]}-{i:05d}-of-{count:05d}.gguf') for i in range(1, count + 1)]
        for path in paths:
            need(path.is_file(), f'target shard {path} is missing')
        return paths


def write_gguf(path, kvs, tensors, align=32):
    """Write a GGUF from raw metadata records and (name, dims, type, size, producer) tensors."""
    infos, offset = [], 0
    for name, dims, kind, size, _ in tensors:
        infos.append(gguf_string(name) + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, kind, offset))
        offset += size + (-size) % align
    header = struct.pack('<IIQQ', MAGIC, 3, len(tensors), len(kvs)) + b''.join(kvs) + b''.join(infos)
    digest = hashlib.sha256()
    partial = path.with_name(path.name + '.partial')
    with partial.open('wb') as f:
        def write(data):
            f.write(data)
            digest.update(data)
        write(header + b'\0' * (-len(header) % align))
        for name, _, _, size, producer in tensors:
            written = 0
            for piece in producer():
                view = memoryview(piece).cast('B')
                for i in range(0, len(view), 64 << 20):
                    write(view[i:i + (64 << 20)])
                written += len(view)
            need(written == size, f'{name}: wrote {written} bytes, declared {size}')
            write(b'\0' * (-size % align))
    os.replace(partial, path)
    return digest.hexdigest()


def type_bytes(kind, dims):
    """Return the byte size of a tensor with ggml dimensions (fastest first)."""
    count = 1
    for d in dims[1:]:
        count *= d
    row = {T_F32: 4 * dims[0], T_BF16: 2 * dims[0], T_Q8_0: dims[0] // 32 * 34, T_MXFP4: dims[0] // 32 * 17}[kind]
    return row * count


# --------------------------------------------------------------------------- drafter directory

class Drafter:
    """The method, metadata and ordered tensor producers of one checkpoint's drafter."""

    def __init__(self, source, dense):
        self.src, self.cfg, self.dense = source, source.config, dense
        self.tensors = []  # (name, dims, type, size, producer)
        self.method = self._method()
        c = self.cfg
        self.d, self.hc = c['hidden_size'], c['hc_mult']
        self.vocab = c['vocab_size']
        self.main_layers = c['num_hidden_layers']
        self.stages = c['num_nextn_predict_layers']
        used = set()
        (self._dspark if self.method == 'dspark' else self._nextn)(used)
        present = {n for n in source.where if n.startswith('mtp.')}
        # The image routing bias of a draft stage has no consumer: draft rows are text tokens.
        ignored = {f'mtp.{s}.ffn.gate.bias_vl' for s in range(self.stages)} & present
        missing, extra = sorted(used - present), sorted(present - used - ignored)
        need(not missing, f'source drafter is incomplete, first missing tensor: {missing[:1]}')
        need(not extra, f'source drafter has an unknown tensor: {extra[:1]}')
        self.unused = sorted(ignored)

    def _method(self):
        """Tell the two methods apart by their own metadata and weights, never by a name prefix alone."""
        names = self.src.where
        need(self.cfg.get('model_type') == 'deepseek_v4', 'source config.json is not deepseek_v4')
        block = 'dspark_block_size' in self.cfg and bool(self.cfg['dspark_block_size'])
        has_block, has_nextn = 'mtp.0.main_proj.weight' in names, 'mtp.0.e_proj.weight' in names
        need(self.cfg.get('num_nextn_predict_layers', 0) > 0 and (has_block or has_nextn),
             'source checkpoint has no mtp.* drafter')
        need(has_block != has_nextn and block == has_block, 'drafter metadata and weights name different methods')
        return 'dspark' if has_block else 'nextn'

    def _add(self, name, shape, kind, make):
        dims = tuple(reversed(shape))
        self.tensors.append((name, dims, kind, type_bytes(kind, dims), make))

    def _gain(self, used, source, name, shape):
        used.add(source)
        self._add(name, shape, T_F32, lambda: [to_f32(self.src.f32(source, shape))[1]])

    def _lookup(self, used, source, name, shape):
        used.add(source)
        self._add(name, shape, T_BF16, lambda: [np.ascontiguousarray(self.src.bf16(source, shape))])

    def _matrix(self, used, sources, name, shape):
        """Add one dense projection; several sources are joined along the input dimension."""
        for s in sources:
            used.add(s + '.weight')
            if self.src.info(s + '.weight')[0] == 'F8_E4M3':
                used.add(s + '.scale')
        part = (shape[0], shape[1] // len(sources))

        def make():
            x = np.concatenate([self.src.dense(s, part) for s in sources], axis=1) if len(sources) > 1 \
                else self.src.dense(sources[0], part)
            return [(to_q8_0(x) if self.dense == 'q8_0' else to_bf16(x, name))[1]]
        self._add(name, shape, T_Q8_0 if self.dense == 'q8_0' else T_BF16, make)

    def _block(self, used, stage, layer):
        """Add one complete uncompressed V4 block (attention, hyper-connections and experts)."""
        c, p, b = self.cfg, f'mtp.{stage}.', f'blk.{layer}.'
        d, hc, heads, head = self.d, self.hc, c['num_attention_heads'], c['head_dim']
        rank, groups, out = c['q_lora_rank'], c['o_groups'], c['o_lora_rank']
        ff, experts, mix = c['moe_intermediate_size'], c['n_routed_experts'], (2 + hc) * hc
        for w, role, shape in (('w1', 'ffn_gate_exps', (ff, d)), ('w2', 'ffn_down_exps', (d, ff)),
                               ('w3', 'ffn_up_exps', (ff, d))):
            names = [f'{p}ffn.experts.{e}.{w}' for e in range(experts)]
            for n in names:
                used.update((n + '.weight', n + '.scale'))
            self._add(f'{b}{role}.weight', (experts, *shape), T_MXFP4,
                      lambda names=names, shape=shape: (self.src.mxfp4(n, shape) for n in names))
        for source, name, shape in (
                ('attn.attn_sink', 'attn_sinks', (heads,)), ('attn.kv_norm.weight', 'attn_kv_a_norm', (head,)),
                ('attn.q_norm.weight', 'attn_q_a_norm', (rank,)), ('attn_norm.weight', 'attn_norm', (d,)),
                ('ffn_norm.weight', 'ffn_norm', (d,)),
                ('hc_attn_base', 'hc_attn_base', (mix,)), ('hc_attn_fn', 'hc_attn_fn', (mix, hc * d)),
                ('hc_attn_scale', 'hc_attn_scale', (3,)), ('hc_ffn_base', 'hc_ffn_base', (mix,)),
                ('hc_ffn_fn', 'hc_ffn_fn', (mix, hc * d)), ('hc_ffn_scale', 'hc_ffn_scale', (3,))):
            self._gain(used, p + source, f'{b}{name}.weight', shape)
        self._gain(used, p + 'ffn.gate.bias', f'{b}exp_probs_b.bias', (experts,))
        for source, name, shape in (
                ('attn.wkv', 'attn_kv', (head, d)), ('attn.wo_a', 'attn_output_a', (groups * out, heads * head // groups)),
                ('attn.wo_b', 'attn_output_b', (d, groups * out)), ('attn.wq_a', 'attn_q_a', (rank, d)),
                ('attn.wq_b', 'attn_q_b', (heads * head, rank)), ('ffn.shared_experts.w1', 'ffn_gate_shexp', (ff, d)),
                ('ffn.shared_experts.w2', 'ffn_down_shexp', (d, ff)), ('ffn.shared_experts.w3', 'ffn_up_shexp', (ff, d))):
            self._matrix(used, [p + source], f'{b}{name}.weight', shape)
        self._lookup(used, p + 'ffn.gate.weight', f'{b}ffn_gate_inp.weight', (experts, d))

    def _head(self, used, stage, norm):
        """Add the drafter's own hyper-connection head and output norm; the projection stays the target's."""
        p = f'mtp.{stage}.'
        self._gain(used, p + 'hc_head_base', 'output_hc_base.weight', (self.hc,))
        self._gain(used, p + 'hc_head_fn', 'output_hc_fn.weight', (self.hc, self.hc * self.d))
        self._gain(used, p + 'hc_head_scale', 'output_hc_scale.weight', (1,))
        self._gain(used, p + 'norm.weight', norm, (self.d,))

    def _dspark(self, used):
        c = self.cfg
        taps, rank = c['dspark_target_layer_ids'], c['dspark_markov_rank']
        need(taps and taps == sorted(set(taps)) and 0 <= taps[0] and taps[-1] < self.main_layers,
             'dspark_target_layer_ids are not ordered main layers')
        need(0 <= c['dspark_noise_token_id'] < self.vocab, 'dspark_noise_token_id is outside the vocabulary')
        for stage in range(self.stages):
            self._block(used, stage, stage)
        last = self.stages - 1
        self._matrix(used, ['mtp.0.main_proj'], 'fc.weight', (self.d, self.d * len(taps)))
        self._gain(used, 'mtp.0.main_norm.weight', 'enc.output_norm.weight', (self.d,))
        self._head(used, last, 'output_norm.weight')
        for w in ('markov_w1', 'markov_w2'):
            self._lookup(used, f'mtp.{last}.markov_head.{w}.weight', f'{w}.weight', (self.vocab, rank))
        self._lookup(used, f'mtp.{last}.confidence_head.proj.weight', 'conf_proj.weight', (1, self.d + rank))

    def _nextn(self, used):
        need(self.stages == 1, 'NextN export supports exactly one learned layer')
        ratios = self.cfg['compress_ratios']
        need(len(ratios) > self.main_layers and ratios[self.main_layers] == 0, 'NextN layer must use window attention')
        layer = self.main_layers
        self._block(used, 0, layer)
        # llama.cpp's MTP layout joins both input projections: eh_proj = [e_proj, h_proj].
        self._matrix(used, ['mtp.0.e_proj', 'mtp.0.h_proj'], f'blk.{layer}.nextn.eh_proj.weight', (self.d, 2 * self.d))
        self._gain(used, 'mtp.0.enorm.weight', f'blk.{layer}.nextn.enorm.weight', (self.d,))
        self._gain(used, 'mtp.0.hnorm.weight', f'blk.{layer}.nextn.hnorm.weight', (self.d,))
        self._head(used, 0, f'blk.{layer}.nextn.shared_head_norm.weight')

    def metadata(self):
        """Return the drafter's own ordered metadata as (key, type, value, element type)."""
        c, dspark = self.cfg, self.method == 'dspark'
        arch = 'dflash' if dspark else 'deepseek4'
        blocks = self.stages if dspark else self.main_layers + 1
        ratios = [0] * blocks if dspark else c['compress_ratios'][:blocks]
        rope = c['rope_scaling']
        need(c['scoring_func'] == 'sqrtsoftplus' and c['norm_topk_prob'] and c['n_shared_experts'] == 1,
             'unsupported expert routing policy')
        clamp = [float(c['swiglu_limit'])] * blocks
        own = [
            ('block_count', U32, blocks), ('context_length', U32, c['max_position_embeddings']),
            ('embedding_length', U32, self.d), ('attention.head_count', U32, c['num_attention_heads']),
            ('attention.head_count_kv', U32, 1), ('rope.scaling.type', STR, rope['type']),
            ('rope.scaling.factor', F32V, float(rope['factor'])),
            ('rope.scaling.original_context_length', U32, rope['original_max_position_embeddings']),
            ('rope.scaling.yarn_beta_fast', F32V, float(rope['beta_fast'])),
            ('rope.scaling.yarn_beta_slow', F32V, float(rope['beta_slow'])),
            ('rope.freq_base', F32V, float(c['rope_theta'])),
            ('attention.layer_norm_rms_epsilon', F32V, float(c['rms_norm_eps'])),
            ('expert_count', U32, c['n_routed_experts']), ('expert_used_count', U32, c['num_experts_per_tok']),
            ('expert_gating_func', U32, 4), ('attention.key_length', U32, c['head_dim']),
            ('attention.value_length', U32, c['head_dim']), ('rope.dimension_count', U32, c['qk_rope_head_dim']),
            ('attention.q_lora_rank', U32, c['q_lora_rank']), ('attention.sliding_window', U32, c['sliding_window']),
            ('expert_feed_forward_length', U32, c['moe_intermediate_size']), ('expert_shared_count', U32, 1),
            ('expert_weights_scale', F32V, float(c['routed_scaling_factor'])), ('expert_weights_norm', BOOL, True),
            ('swiglu_clamp_exp', ARR, clamp, F32V), ('swiglu_clamp_shexp', ARR, clamp, F32V),
            ('attention.indexer.head_count', U32, c['index_n_heads']),
            ('attention.indexer.key_length', U32, c['index_head_dim']), ('attention.indexer.top_k', U32, c['index_topk']),
            ('attention.output_group_count', U32, c['o_groups']), ('attention.output_lora_rank', U32, c['o_lora_rank']),
            ('attention.compress_ratios', ARR, ratios, I32),
            ('attention.compress_rope_freq_base', F32V, float(c['compress_rope_theta'])),
            ('hyper_connection.count', U32, self.hc),
            ('hyper_connection.sinkhorn_iterations', U32, c['hc_sinkhorn_iters']),
            ('hyper_connection.epsilon', F32V, float(c['hc_eps'])),
            ('hash_layer_count', U32, 0 if dspark else c['num_hash_layers']),
        ]
        if dspark:
            # llama.cpp's dflash boundary convention: 1 + the zero-based target layer output.
            own += [('block_size', U32, c['dspark_block_size']),
                    ('target_layers', ARR, [t + 1 for t in c['dspark_target_layer_ids']], I32)]
        else:
            own += [('embedding_length_out', U32, self.d * self.hc), ('nextn_predict_layers', U32, 1)]
        out = [('general.architecture', STR, arch)] + [(f'{arch}.{e[0]}', *e[1:]) for e in own]
        out.append(('general.quantization_version', U32, 2))
        if dspark:
            out.append(('tokenizer.ggml.mask_token_id', U32, c['dspark_noise_token_id']))
        return out


def rows_digest(tables):
    """Hash the sampled BF16 rows of the source embedding and head, in that order."""
    digest = hashlib.sha256()
    for table in tables:
        for i in range(DIGEST_ROWS):
            digest.update(np.ascontiguousarray(table[i * len(table) // DIGEST_ROWS], dtype='<u2').tobytes())
    return digest.hexdigest()


def target_table(paths, name, vocab, width):
    """Return a target table as BF16 rows, or None if its encoding does not hold BF16 exactly."""
    for path in paths:
        found = Gguf(path).tensor_bytes(name)
        if found is None:
            continue
        dims, kind, data = found
        need(tuple(dims) == (width, vocab), f'target {name} has shape {dims}, drafter needs {(width, vocab)}')
        if kind == T_BF16:
            return np.frombuffer(data, '<u2', vocab * width).reshape(vocab, width)
        if kind == T_F32:
            bits = np.frombuffer(data, '<u4', vocab * width).reshape(vocab, width)
            picked = bits[[i * vocab // DIGEST_ROWS for i in range(DIGEST_ROWS)]]
            need(not (picked & 0xFFFF).any(), f'target {name} differs from the source checkpoint')
            return (bits >> 16).astype('<u2')
        return None
    raise ExportError(f'target GGUF has no {name}')


def repository_name(url):
    return url.rstrip('/').rsplit('/', 1)[-1].lower()


def bind_target(source, drafter, paths, first, repo):
    """Prove that this target belongs to the drafter's checkpoint; return how it was proven."""
    need(first.meta.get('general.architecture') == 'deepseek4', '--target must be a deepseek4 GGUF')
    need(not any(k.startswith(PREFIX) for k in first.meta), 'target already contains an embedded drafter')
    c = source.config
    for key, value in (('block_count', drafter.main_layers), ('embedding_length', drafter.d),
                       ('hyper_connection.count', drafter.hc), ('attention.key_length', c['head_dim'])):
        need(first.meta.get('deepseek4.' + key) == value,
             f'target deepseek4.{key} is {first.meta.get("deepseek4." + key)}, source checkpoint has {value}')
    need(first.meta.get('tokenizer.ggml.tokens') == drafter.vocab, 'target and drafter vocabulary sizes differ')
    shape = (drafter.vocab, drafter.d)
    digest = rows_digest([source.bf16('embed.weight', shape), source.bf16('head.weight', shape)])
    tables = [target_table(paths, n, *shape) for n in ('token_embd.weight', 'output.weight')]
    if all(t is not None for t in tables):
        need(rows_digest(tables) == digest,
             'target embedding/head rows differ from the source checkpoint: this drafter belongs to another model')
        return digest, 'borrowed-table rows'
    base = first.meta.get('general.base_model.0.repo_url')
    need(base and repo and repository_name(base) == repository_name(repo),
         'target tables are requantized and general.base_model does not name the --repo checkpoint; cannot prove the pair')
    return digest, 'base-model metadata'


def manifest(drafter, digest, repo, revision):
    """Return the ordered manifest entries shared by the embedded and external forms."""
    out = [(MANIFEST + 'version', U32, MANIFEST_VERSION), (MANIFEST + 'method', STR, drafter.method),
           (MANIFEST + 'tensor_count', U64, len(drafter.tensors)),
           (MANIFEST + 'borrowed_tensors', ARR, ['token_embd.weight', 'output.weight'], STR),
           (MANIFEST + 'target_rows_sha256', STR, digest)]
    if drafter.method == 'dspark':
        out.append((MANIFEST + 'target_layers_base', U32, 1))
    if repo:
        out.append((MANIFEST + 'source_repo', STR, repo))
    if revision:
        out.append((MANIFEST + 'source_revision', STR, revision))
    return out


def export(source_dir, target, external=None, embed=None, dense='bf16', repo='', revision='', shards='hardlink'):
    """Write one form of the drafter and return its receipt."""
    source = Checkpoint(source_dir)
    drafter = Drafter(source, dense)
    first = Gguf(target)
    paths = first.shards()
    digest, proof = bind_target(source, drafter, paths, first, repo)
    records = manifest(drafter, digest, repo, revision)
    if external:
        out = Path(external)
        need(not out.exists(), f'output must be fresh: {out}')
        kvs = [kv(*e) for e in drafter.metadata()] + [kv(*e) for e in records]
        # The token space is the target's: copy its vocabulary records byte for byte.
        own = {e[0] for e in drafter.metadata()}
        kvs += [first.raw_kv(i) for i, e in enumerate(first.kvs) if e[0].startswith('tokenizer.ggml.') and e[0] not in own]
        sha = write_gguf(out, kvs, drafter.tensors)
    else:
        directory = Path(embed)
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / first.path.name
        need(not any((directory / p.name).exists() for p in paths), f'output directory already holds this target: {directory}')
        # Provide the unchanged shards first: a link that cannot be made fails before the long write.
        made = []
        try:
            for path in paths[1:]:
                {'hardlink': os.link, 'symlink': os.symlink, 'copy': shutil.copyfile}[shards](path.resolve(), directory / path.name)
                made.append(directory / path.name)
        except OSError as e:
            for path in made:
                path.unlink()
            raise ExportError(f'cannot {shards} {path.name} ({e.strerror}); choose another --shards mode') from e
        kvs = []
        for i, (key, start, value, _) in enumerate(first.kvs):
            if key == 'split.tensors.count':
                kind, = struct.unpack_from('<I', first.view, value - 4)
                kvs.append(first.view[start:value] + struct.pack('<' + SCALAR[kind], first.meta[key] + len(drafter.tensors)))
            else:
                kvs.append(first.raw_kv(i))
        kvs += [kv(PREFIX + e[0], *e[1:]) for e in drafter.metadata()] + [kv(*e) for e in records]
        tensors = []
        ends = sorted(t[3] for t in first.tensors) + [len(first.view) - first.data]
        for name, dims, kind, offset in first.tensors:
            size = min(o for o in ends if o > offset) - offset
            data = memoryview(first.view)[first.data + offset:first.data + offset + size]
            # The span up to the next tensor includes its zero padding, so sizes stay aligned.
            tensors.append((name, dims, kind, size, lambda data=data: [data]))
        tensors += [(PREFIX + n, d, k, s, make) for n, d, k, s, make in drafter.tensors]
        sha = write_gguf(out, kvs, tensors, first.align)
    receipt = dict(schema='llaminar.deepseek4.drafter-export.v1', method=drafter.method, form='external' if external else 'embedded',
                   dense=dense, source=str(source.dir), source_repo=repo, source_revision=revision,
                   config_sha256=hashlib.sha256((source.dir / 'config.json').read_bytes()).hexdigest(),
                   target=str(first.path), target_proof=proof, target_rows_sha256=digest,
                   drafter_tensors=len(drafter.tensors), drafter_bytes=sum(t[3] for t in drafter.tensors),
                   unused_source_tensors=drafter.unused, output=str(out), bytes=out.stat().st_size, sha256=sha)
    Path(str(out) + '.json').write_text(json.dumps(receipt, indent=1) + '\n')
    return receipt


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', required=True, help='original checkpoint directory (config.json and safetensors)')
    ap.add_argument('--target', required=True, help='first shard of the target GGUF')
    form = ap.add_mutually_exclusive_group(required=True)
    form.add_argument('--external', help='write a standalone drafter GGUF')
    form.add_argument('--embed', help='write the target with the drafter inside it to this directory')
    ap.add_argument('--dense', choices=('bf16', 'q8_0'), default='bf16', help='encoding of FP8 matrices (default: bf16, lossless)')
    ap.add_argument('--repo', default='', help='source repository, recorded as provenance')
    ap.add_argument('--revision', default='', help='source revision, recorded as provenance')
    ap.add_argument('--shards', choices=('hardlink', 'symlink', 'copy'), default='hardlink',
                    help='how --embed provides the unchanged shards')
    a = ap.parse_args(argv)
    try:
        print(json.dumps(export(a.source, a.target, a.external, a.embed, a.dense, a.repo, a.revision, a.shards)))
    except (ExportError, OSError) as e:
        print(f'export_drafter_gguf.py: error: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(cli())
