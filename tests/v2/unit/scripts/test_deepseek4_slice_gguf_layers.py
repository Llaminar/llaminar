#!/usr/bin/env python3
"""Device-free unit test for ``scripts/deepseek4/slice_gguf_layers.py``.

The test writes its own small synthetic *split* GGUF (two shards, 4 main
layers, per-layer metadata arrays and ``split.*`` keys, scalar/string/array and
quantized tensors spread across both shards), slices it with N=2 through the
production tool and proves:

* every kept tensor is byte-identical to the source with unchanged name, shape
  and type, including tensors read from the second shard;
* ``<arch>.block_count`` and the per-layer arrays are cut to N and keep their
  leading entries;
* every ``split.*`` key is dropped and every other metadata entry is emitted
  byte for byte;
* N=0, N above the source block count and an already existing output file are
  rejected, and the rejection leaves an existing output file untouched;
* N equal to the source layer count is accepted (full copy, single file).

No model, accelerator, tokenizer or third-party tensor library is involved.
"""
from pathlib import Path
import hashlib
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'scripts/deepseek4'))

from reference.loaders.gguf_parser import GGUFParser
import slice_gguf_layers as slicer

MAGIC = 0x46554747
ARCH = 'deepseek4'
LAYERS = 4
SHARDS = 2
ALIGN = 32
# Metadata types used by the synthetic model, with their GGUF value codes.
TYPES = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 8: 's',
         9: 'a', 10: 'Q', 11: 'q', 12: 'd'}
U8, I32, U32, F32, F64, BOOL, STR, ARR, U16 = 0, 5, 4, 6, 12, 7, 8, 9, 2
F32T, F16T, Q8_0T, MXFP4T = 0, 1, 8, 39


def encoded(s):
    b = s if isinstance(s, bytes) else s.encode()
    return struct.pack('<Q', len(b)) + b


def scalar(vt, value):
    if vt == STR:
        return encoded(value)
    return struct.pack('<' + TYPES[vt], value)


def array(et, values):
    return struct.pack('<IQ', et, len(values)) + b''.join(scalar(et, v) for v in values)


def kv(key, vt, value):
    return encoded(key) + struct.pack('<I', vt) + value


def payload(name, size):
    """Deterministic per-tensor byte pattern of exactly ``size`` bytes."""
    d = hashlib.sha256(name.encode()).digest()
    return (d * (size // len(d) + 1))[:size]


def tensor_size(tensor_type, dims):
    n = 1
    for d in dims:
        n *= d
    if tensor_type == F32T:
        return n * 4
    if tensor_type == F16T:
        return n * 2
    if tensor_type == Q8_0T:
        return ((n + 31) // 32) * 34
    if tensor_type == MXFP4T:
        return ((n + 31) // 32) * 17
    raise ValueError(tensor_type)


# name -> (logical dims, GGUF tensor type). Tensor data extends deterministically.
# Layer 0 and 1 are kept by the slice; layers 2 and 3 are dropped. Layer 1 also
# has tensors in the second shard so the slice must copy across shards.
SHARD_1 = [
    ('token_embd.weight', [8, 16], F32T),
    ('blk.0.attn_norm.weight', [16], F16T),
    ('blk.0.ffn_gate_exps.weight', [4, 8], Q8_0T),
    ('blk.1.ffn_down_exps.weight', [4, 4], MXFP4T),
    ('blk.2.attn_norm.weight', [16], F16T),  # dropped by N=2
]
SHARD_2 = [
    ('blk.1.attn_norm.weight', [16], F32T),
    ('blk.1.ffn_gate_exps.weight', [4, 8], Q8_0T),
    ('blk.3.attn_norm.weight', [16], F16T),  # dropped by N=2
    ('output.weight', [16, 8], F16T),
    ('output_norm.weight', [16], F32T),
]
DATA = {name: payload(name, tensor_size(tt, dims)) for shard in (SHARD_1, SHARD_2)
        for name, dims, tt in shard}

# Full metadata on the first shard only, mirroring the real model's layout
# where the later shards declare just the three split keys.
META_1 = [
    ('general.architecture', STR, encoded(ARCH)),
    ('general.alignment', U32, scalar(U32, ALIGN)),
    ('general.name', STR, encoded('synthetic-slice-test')),
    ('general.tags', ARR, array(STR, ['slice', 'test'])),  # non-scalar array
    (f'{ARCH}.block_count', U32, scalar(U32, LAYERS)),
    (f'{ARCH}.context_length', U32, scalar(U32, 128)),
    (f'{ARCH}.expert_count', U32, scalar(U32, 16)),
    (f'{ARCH}.expert_weights_norm', BOOL, scalar(BOOL, True)),
    (f'{ARCH}.norm_epsilon', F64, scalar(F64, 1e-5)),
    (f'{ARCH}.attention.compress_ratios', ARR, array(I32, [0, 4, 8, 12])),
    (f'{ARCH}.swiglu_clamp_exp', ARR, array(F32, [1.0, 2.0, 3.0, 4.0])),
    (f'{ARCH}.swiglu_clamp_shexp', ARR, array(F32, [0.5, 1.5, 2.5, 3.5])),
    ('tokenizer.ggml.model', STR, encoded('llama')),
    ('tokenizer.ggml.tokens', ARR, array(STR, ['a', 'bc', 'd'])),
    ('split.count', U16, scalar(U16, SHARDS)),
    ('split.no', U16, scalar(U16, 0)),
    ('split.tensors.count', I32, scalar(I32, len(SHARD_1) + len(SHARD_2))),
]
META_2 = [
    ('split.count', U16, scalar(U16, SHARDS)),
    ('split.no', U16, scalar(U16, 1)),
    ('split.tensors.count', I32, scalar(I32, len(SHARD_1) + len(SHARD_2))),
]


def write_shard(directory, ordinal, tensors, metadata):
    """Write one GGUF v3 shard; returns (path, {name: (dims, type, offset, size)})."""
    header = struct.pack('<IIQQ', MAGIC, 3, len(tensors), len(metadata))
    body = b''.join(kv(k, vt, v) for k, vt, v in metadata)
    infos, offsets, sizes = [], {}, {}
    offset = 0
    for name, dims, tt in tensors:
        size = tensor_size(tt, dims)
        b = name.encode()
        infos.append(struct.pack('<Q', len(b)) + b + struct.pack('<I', len(dims)) +
                     struct.pack(f'<{len(dims)}Q', *reversed(dims)) +
                     struct.pack('<IQ', tt, offset))
        offsets[name] = (dims, tt, offset, size)
        sizes[name] = size
        offset += size + (-size) % ALIGN
    head = header + body + b''.join(infos)
    head += b'\0' * ((-len(head)) % ALIGN)
    data = b''.join(DATA[name] + b'\0' * ((-sizes[name]) % ALIGN) for name, _, _ in tensors)
    path = directory / f'synth-{ordinal + 1:05d}-of-{SHARDS:05d}.gguf'
    path.write_bytes(head + data)
    return path, offsets


def build_model():
    """Build the synthetic split model; returns (directory, first_shard, all tensor offsets)."""
    directory = Path(tempfile.mkdtemp(prefix='ds4-slice-test-'))
    first, offsets_1 = write_shard(directory, 0, SHARD_1, META_1)
    _, offsets_2 = write_shard(directory, 1, SHARD_2, META_2)
    offsets = dict(offsets_1)
    offsets.update(offsets_2)
    return directory, first, offsets


def raw_kvs(buf):
    """Yield (key, type, start, value_start, end) for the metadata of a GGUF header."""
    def string(p):
        n, = struct.unpack_from('<Q', buf, p)
        return buf[p + 8:p + 8 + n], p + 8 + n

    def skip(t, p):
        if t in TYPES and TYPES[t] != 's' and TYPES[t] != 'a':
            return p + struct.calcsize('<' + TYPES[t])
        if t == STR:
            return string(p)[1]
        if t == ARR:
            et, n = struct.unpack_from('<IQ', buf, p)
            p += 12
            if TYPES.get(et) not in ('s', 'a', None):
                return p + n * struct.calcsize('<' + TYPES[et])
            for _ in range(n):
                p = skip(et, p)
            return p
        raise ValueError(t)

    _, _, _, kv_count = struct.unpack_from('<IIQQ', buf, 0)
    pos = 24
    for _ in range(kv_count):
        start = pos
        key, pos = string(pos)
        t, = struct.unpack_from('<I', buf, pos)
        pos += 4
        end = skip(t, pos)
        yield key.decode(), t, start, pos, end
        pos = end


META_BY_KEY = {k: v for k, _, v in META_1 if not k.startswith('split.')}


class SliceGgufLayersTest(unittest.TestCase):
    def setUp(self):
        self.directory, self.first, self.offsets = build_model()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.directory, ignore_errors=True)

    def slice_one(self, n, name='out.gguf'):
        out = self.directory / name
        slicer.main(str(self.first), str(out), n)
        return out

    def test_kept_tensors_byte_identical(self):
        out = self.slice_one(2)
        parsed = GGUFParser(out)
        parsed.open()
        try:
            parsed.parse()
            self.assertEqual(parsed.version, 3)
            self.assertEqual(len(parsed.tensors), 8)
            expected = ['token_embd.weight', 'blk.0.attn_norm.weight', 'blk.0.ffn_gate_exps.weight',
                        'blk.1.ffn_down_exps.weight', 'blk.1.attn_norm.weight',
                        'blk.1.ffn_gate_exps.weight', 'output.weight', 'output_norm.weight']
            got = [t.name for t in parsed.tensors]
            self.assertEqual(got, expected)
            for t in parsed.tensors:
                dims, tt, _, size = self.offsets[t.name]
                self.assertEqual(list(t.dimensions), dims, t.name)
                self.assertEqual(int(t.type), tt, t.name)
                self.assertEqual(len(parsed.read_tensor_data(t)), size, t.name)
                self.assertEqual(bytes(parsed.read_tensor_data(t)), DATA[t.name], t.name)
            for dropped in ('blk.2.attn_norm.weight', 'blk.3.attn_norm.weight'):
                self.assertNotIn(dropped, [t.name for t in parsed.tensors])
        finally:
            parsed.close()

    def test_metadata_rewrites_and_byte_exact_rest(self):
        out = self.slice_one(2)
        buf = out.read_bytes()
        entries = list(raw_kvs(buf))
        self.assertEqual(len(entries), len(META_1) - 3)  # only split.* dropped
        for key, t, start, value, end in entries:
            if key == f'{ARCH}.block_count':
                self.assertEqual(t, U32)
                self.assertEqual(buf[value:end], struct.pack('<I', 2))
            elif key == f'{ARCH}.attention.compress_ratios':
                self.assertEqual(buf[value:value + 12], struct.pack('<IQ', I32, 2))
                self.assertEqual(buf[value + 12:value + 12 + 8], struct.pack('<ii', 0, 4))
                self.assertEqual(len(buf[value + 12:end]), 8)
            elif key == f'{ARCH}.swiglu_clamp_exp':
                self.assertEqual(buf[value + 12:value + 12 + 8], struct.pack('<ff', 1.0, 2.0))
                self.assertEqual(len(buf[value + 12:end]), 8)
            elif key == f'{ARCH}.swiglu_clamp_shexp':
                self.assertEqual(buf[value + 12:value + 12 + 8], struct.pack('<ff', 0.5, 1.5))
                self.assertEqual(len(buf[value + 12:end]), 8)
            else:
                self.assertFalse(key.startswith('split.'), key)
                self.assertEqual(buf[value:end], META_BY_KEY[key], key)

        parsed = GGUFParser(out)
        parsed.open()
        try:
            parsed.parse()
            meta = parsed.metadata
            self.assertEqual(meta[f'{ARCH}.block_count'], 2)
            self.assertEqual(meta[f'{ARCH}.attention.compress_ratios'], [0, 4])
            self.assertEqual(meta[f'{ARCH}.swiglu_clamp_exp'], [1.0, 2.0])
            self.assertEqual(meta[f'{ARCH}.swiglu_clamp_shexp'], [0.5, 1.5])
            self.assertEqual(meta['general.name'], 'synthetic-slice-test')
            self.assertEqual(meta['general.tags'], ['slice', 'test'])
            self.assertEqual(meta[f'{ARCH}.context_length'], 128)
            self.assertEqual(meta[f'{ARCH}.expert_count'], 16)
            self.assertEqual(meta[f'{ARCH}.expert_weights_norm'], True)
            self.assertEqual(meta[f'{ARCH}.norm_epsilon'], 1e-5)
            self.assertEqual(meta['tokenizer.ggml.model'], 'llama')
            self.assertEqual(meta['tokenizer.ggml.tokens'], ['a', 'bc', 'd'])
            self.assertNotIn('split.count', meta)
            self.assertNotIn('split.no', meta)
            self.assertNotIn('split.tensors.count', meta)
        finally:
            parsed.close()

    def test_n_zero_rejected(self):
        with self.assertRaises(ValueError):
            slicer.main(str(self.first), str(self.directory / 'zero.gguf'), 0)

    def test_n_above_layer_count_rejected(self):
        with self.assertRaises(ValueError):
            slicer.main(str(self.first), str(self.directory / 'high.gguf'), LAYERS + 1)

    def test_existing_output_rejected_and_untouched(self):
        out = self.directory / 'exists.gguf'
        out.write_bytes(b'do-not-touch')
        with self.assertRaises(ValueError):
            slicer.main(str(self.first), str(out), 2)
        self.assertEqual(out.read_bytes(), b'do-not-touch')

    def test_n_equal_to_layer_count_accepted(self):
        out = self.slice_one(LAYERS)
        parsed = GGUFParser(out)
        parsed.open()
        try:
            parsed.parse()
            self.assertEqual(parsed.tensor_count, len(SHARD_1) + len(SHARD_2))
            self.assertEqual(parsed.metadata[f'{ARCH}.block_count'], LAYERS)
            self.assertEqual(len(parsed.metadata[f'{ARCH}.attention.compress_ratios']), LAYERS)
        finally:
            parsed.close()


if __name__ == '__main__':
    unittest.main()