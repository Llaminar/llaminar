#!/usr/bin/env python3
"""Device-free contract of ``scripts/deepseek4/export_drafter_gguf.py``.

The test authors two small original-layout checkpoints (one DSpark, one NextN)
and a two-shard target GGUF, exports both forms through the production tool and
checks them with the repository's own GGUF parser and an independent scalar
decoder of FP8, E8M0 and FP4:

* every drafter value survives the default export exactly;
* the embedded directory equals the external one after removing ``drafter.``;
* the target's tensors, metadata and second shard are unchanged;
* repeated exports are byte-identical;
* a drafter of another checkpoint with equal shapes, a missing or unknown
  tensor, contradictory method metadata and an occupied output are rejected.

It uses no model, tokenizer, accelerator or torch.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'scripts/deepseek4'))

import export_drafter_gguf as tool
from reference.loaders.gguf_parser import GGUFParser

D, HC, HEADS, HEAD, RANK, GROUPS, OUT, FF, EXPERTS, VOCAB, MARKOV, LAYERS = 32, 4, 2, 32, 32, 2, 16, 32, 3, 128, 32, 4
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e4m3(code):
    """Decode one FP8 value from its definition, independently of the tool's table."""
    exponent, mantissa = code >> 3 & 15, code & 7
    value = mantissa / 8 * 2.0 ** -6 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    return -value if code >> 7 else value


class Source:
    """A checkpoint in DeepSeek's layout plus the exact value of every tensor."""

    def __init__(self, directory, method, seed):
        self.dir, self.rng, self.tensors, self.values = directory, np.random.default_rng(seed), {}, {}
        directory.mkdir()
        nextn = method == 'nextn'
        self.config = dict(
            model_type='deepseek_v4', hidden_size=D, hc_mult=HC, vocab_size=VOCAB, num_hidden_layers=LAYERS,
            num_nextn_predict_layers=1 if nextn else 2, num_attention_heads=HEADS, head_dim=HEAD, q_lora_rank=RANK,
            o_groups=GROUPS, o_lora_rank=OUT, moe_intermediate_size=FF, n_routed_experts=EXPERTS, n_shared_experts=1,
            num_experts_per_tok=2, norm_topk_prob=True, scoring_func='sqrtsoftplus', routed_scaling_factor=1.5,
            swiglu_limit=10.0, rms_norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20, max_position_embeddings=4096,
            qk_rope_head_dim=16, rope_theta=10000, compress_rope_theta=160000, compress_ratios=[0, 0, 4, 128, 0, 0],
            rope_scaling=dict(type='yarn', factor=16, original_max_position_embeddings=1024, beta_fast=32, beta_slow=1),
            sliding_window=8, num_hash_layers=1, index_n_heads=2, index_head_dim=32, index_topk=4)
        self.bf16('embed.weight', (VOCAB, D))
        self.bf16('head.weight', (VOCAB, D))
        if nextn:
            self.block(0)
            for n in ('e_proj', 'h_proj'):
                self.fp8(f'mtp.0.{n}', (D, D))
            for n in ('enorm', 'hnorm', 'norm'):
                self.bf16(f'mtp.0.{n}.weight', (D,))
            self.head(0)
        else:
            self.config.update(dspark_block_size=3, dspark_noise_token_id=7, dspark_target_layer_ids=[1, 3],
                               dspark_markov_rank=MARKOV)
            self.block(0)
            self.block(1)
            self.fp8('mtp.0.main_proj', (D, 2 * D))
            self.bf16('mtp.0.main_norm.weight', (D,))
            self.bf16('mtp.1.norm.weight', (D,))
            self.head(1)
            for n in ('markov_w1', 'markov_w2'):
                self.bf16(f'mtp.1.markov_head.{n}.weight', (VOCAB, MARKOV))
            self.bf16('mtp.1.confidence_head.proj.weight', (1, D + MARKOV))
        self.save()

    def f32(self, name, shape):
        x = self.rng.normal(size=shape).astype('<f4')
        self.tensors[name], self.values[name] = ('F32', shape, x.tobytes()), x

    def bf16(self, name, shape):
        bits = self.rng.normal(size=shape).astype('<f4').view('<u4') >> 16
        self.tensors[name] = ('BF16', shape, bits.astype('<u2').tobytes())
        self.values[name] = (bits << 16).astype('<u4').view('<f4')

    def fp8(self, name, shape):
        code = self.rng.integers(0, 256, shape, dtype=np.uint8)
        code[(code & 127) == 127] = 1  # NaN codes never occur in weights
        exponent = int(self.rng.integers(118, 128))
        self.tensors[name + '.weight'] = ('F8_E4M3', shape, code.tobytes())
        self.tensors[name + '.scale'] = ('F8_E8M0', (1, 1), bytes([exponent]))
        self.values[name] = np.array([[e4m3(int(c)) * 2.0 ** (exponent - 127) for c in row] for row in code], '<f4')

    def fp4(self, name, shape):
        rows, cols = shape
        code = self.rng.integers(0, 16, shape, dtype=np.uint8)
        exponent = self.rng.integers(118, 128, (rows, cols // 32), dtype=np.uint8)
        self.tensors[name + '.weight'] = ('I8', (rows, cols // 2), (code[:, 0::2] | code[:, 1::2] << 4).tobytes())
        self.tensors[name + '.scale'] = ('F8_E8M0', (rows, cols // 32), exponent.tobytes())
        self.values[name] = np.array([[(-1.0 if c & 8 else 1.0) * FP4[c & 7] * 2.0 ** (int(exponent[r, k // 32]) - 127)
                                       for k, c in enumerate(code[r])] for r in range(rows)], '<f4')

    def block(self, stage):
        p, mix = f'mtp.{stage}.', (2 + HC) * HC
        for e in range(EXPERTS):
            for w, shape in (('w1', (FF, D)), ('w2', (D, FF)), ('w3', (FF, D))):
                self.fp4(f'{p}ffn.experts.{e}.{w}', shape)
        for kind in ('attn', 'ffn'):
            self.f32(f'{p}hc_{kind}_fn', (mix, HC * D))
            self.f32(f'{p}hc_{kind}_base', (mix,))
            self.f32(f'{p}hc_{kind}_scale', (3,))
        self.f32(p + 'attn.attn_sink', (HEADS,))
        self.f32(p + 'ffn.gate.bias', (EXPERTS,))
        self.f32(p + 'ffn.gate.bias_vl', (EXPERTS,))
        for n, size in (('attn.kv_norm', HEAD), ('attn.q_norm', RANK), ('attn_norm', D), ('ffn_norm', D)):
            self.bf16(f'{p}{n}.weight', (size,))
        self.bf16(p + 'ffn.gate.weight', (EXPERTS, D))
        for n, shape in (('attn.wkv', (HEAD, D)), ('attn.wo_a', (GROUPS * OUT, HEADS * HEAD // GROUPS)),
                         ('attn.wo_b', (D, GROUPS * OUT)), ('attn.wq_a', (RANK, D)), ('attn.wq_b', (HEADS * HEAD, RANK)),
                         ('ffn.shared_experts.w1', (FF, D)), ('ffn.shared_experts.w2', (D, FF)),
                         ('ffn.shared_experts.w3', (FF, D))):
            self.fp8(p + n, shape)

    def head(self, stage):
        self.f32(f'mtp.{stage}.hc_head_fn', (HC, HC * D))
        self.f32(f'mtp.{stage}.hc_head_base', (HC,))
        self.f32(f'mtp.{stage}.hc_head_scale', (1,))

    def save(self):
        """Write config, index and one shard for the current tensors."""
        header, offset = {}, 0
        for name, (dtype, shape, data) in self.tensors.items():
            header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[offset, offset + len(data)])
            offset += len(data)
        raw = json.dumps(header).encode()
        (self.dir / 'model.safetensors').write_bytes(
            struct.pack('<Q', len(raw)) + raw + b''.join(t[2] for t in self.tensors.values()))
        (self.dir / 'config.json').write_text(json.dumps(self.config))
        (self.dir / 'model.safetensors.index.json').write_text(
            json.dumps(dict(weight_map={n: 'model.safetensors' for n in self.tensors})))


def write_target(directory, source):
    """Write a two-shard target GGUF that owns the source checkpoint's embedding and head."""
    directory.mkdir()
    tokens = [f't{i}' for i in range(VOCAB)]
    common = [tool.kv('split.no', tool.U16, 0), tool.kv('split.count', tool.U16, 2), tool.kv('split.tensors.count', tool.I32, 3)]
    kvs = [tool.kv('general.architecture', tool.STR, 'deepseek4'), tool.kv('deepseek4.block_count', tool.U32, LAYERS),
           tool.kv('deepseek4.embedding_length', tool.U32, D), tool.kv('deepseek4.hyper_connection.count', tool.U32, HC),
           tool.kv('deepseek4.attention.key_length', tool.U32, HEAD),
           tool.kv('tokenizer.ggml.tokens', tool.ARR, tokens, tool.STR), tool.kv('tokenizer.ggml.bos_token_id', tool.U32, 0)]
    def table(name, key):
        return (name, (D, VOCAB), tool.T_BF16, 2 * D * VOCAB, lambda: [source.tensors[key][2]])
    odd = np.arange(3, dtype='<f4').tobytes()  # not a multiple of the alignment
    first = directory / 'm-00001-of-00002.gguf'
    tool.write_gguf(first, kvs + common, [('output_norm.weight', (3,), tool.T_F32, 12, lambda: [odd]),
                                          table('token_embd.weight', 'embed.weight')])
    tool.write_gguf(directory / 'm-00002-of-00002.gguf', [tool.kv('split.no', tool.U16, 1), *common[1:]],
                    [table('output.weight', 'head.weight')])
    return first


def read(path):
    """Return metadata and {name: (type, shape, bytes)} through the repository's reference parser."""
    parser = GGUFParser(path)
    parser.open()
    parser.parse()
    try:
        tensors = parser.tensors.values() if isinstance(parser.tensors, dict) else parser.tensors
        return dict(parser.metadata), {t.name: (int(t.type), tuple(t.dimensions), bytes(parser.read_tensor_data(t))) for t in tensors}
    finally:
        parser.close()


def decoded(entry):
    """Decode one exported tensor to F32 in row-major order."""
    kind, shape, data = entry
    if kind == tool.T_F32:
        return np.frombuffer(data, '<f4').reshape(shape)
    if kind == tool.T_BF16:
        return (np.frombuffer(data, '<u2').astype('<u4') << 16).view('<f4').reshape(shape)
    blocks = np.frombuffer(data, np.uint8).reshape(-1, 17)
    out = np.empty((len(blocks), 32), '<f4')
    for i, block in enumerate(blocks):
        for k in range(32):
            code = int(block[1 + k % 16]) >> (4 if k >= 16 else 0) & 15
            out[i, k] = (-1.0 if code & 8 else 1.0) * FP4[code & 7] * 2.0 ** (int(block[0]) - 127)
    return out.reshape(shape)


class ExportDrafter(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix='llaminar-drafter-', ignore_cleanup_errors=True)
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)

    def rejects(self, text, *args, **kwargs):
        with self.assertRaisesRegex(tool.ExportError, text):
            tool.export(*args, **kwargs)

    def check_method(self, method):
        source = Source(self.dir / 'hf', method, 1)
        first = write_target(self.dir / 'target', source)
        before = {p.name: p.read_bytes() for p in first.parent.iterdir()}
        external, embedded = self.dir / 'draft.gguf', self.dir / 'packed'
        receipt = tool.export(source.dir, first, external=external, repo='r', revision='v')
        self.assertEqual(receipt['method'], method)
        self.assertEqual(receipt['sha256'], hashlib.sha256(external.read_bytes()).hexdigest())
        tool.export(source.dir, first, embed=embedded, repo='r', revision='v', shards='copy')
        self.assertEqual({p.name: p.read_bytes() for p in first.parent.iterdir()}, before)

        meta, tensors = read(external)
        packed_meta, packed = read(embedded / first.name)
        original_meta, original = read(first)
        self.assertEqual({k.removeprefix('drafter.'): v for k, v in packed.items() if k.startswith('drafter.')}, tensors)
        self.assertEqual({k: v for k, v in packed.items() if not k.startswith('drafter.')}, original)
        self.assertEqual(packed_meta['split.tensors.count'], original_meta['split.tensors.count'] + len(tensors))
        for key, value in original_meta.items():
            if key != 'split.tensors.count':
                self.assertEqual(packed_meta[key], value, key)
        for key, value in meta.items():
            if key.startswith('drafter.manifest.'):
                self.assertEqual(packed_meta[key], value, key)
            elif not key.startswith('tokenizer.ggml.') or key == 'tokenizer.ggml.mask_token_id':
                self.assertEqual(packed_meta['drafter.' + key], value, key)
        self.assertEqual((embedded / 'm-00002-of-00002.gguf').read_bytes(), before['m-00002-of-00002.gguf'])
        self.assertEqual(meta['drafter.manifest.tensor_count'], len(tensors))

        again = self.dir / 'again.gguf'
        tool.export(source.dir, first, external=again, repo='r', revision='v')
        self.assertEqual(again.read_bytes(), external.read_bytes())
        self.rejects('must be fresh', source.dir, first, external=external)
        self.rejects('already holds', source.dir, first, embed=embedded)
        self.rejects('already contains', source.dir, embedded / first.name, external=self.dir / 'x.gguf')
        return source, first, meta, tensors

    def equal(self, tensors, name, value):
        np.testing.assert_array_equal(decoded(tensors[name]), value, name)

    def check_block(self, source, tensors, stage, layer):
        p, b = f'mtp.{stage}.', f'blk.{layer}.'
        for w, name in (('w1', 'ffn_gate_exps'), ('w2', 'ffn_down_exps'), ('w3', 'ffn_up_exps')):
            entry = tensors[f'{b}{name}.weight']
            self.assertEqual(entry[0], tool.T_MXFP4)
            stacked = np.stack([source.values[f'{p}ffn.experts.{e}.{w}'] for e in range(EXPERTS)])
            np.testing.assert_array_equal(decoded(entry).reshape(stacked.shape), stacked)
        for key, name in (('attn.wkv', 'attn_kv'), ('attn.wo_a', 'attn_output_a'), ('attn.wq_b', 'attn_q_b'),
                          ('ffn.shared_experts.w2', 'ffn_down_shexp'), ('ffn.gate.weight', 'ffn_gate_inp'),
                          ('attn.q_norm.weight', 'attn_q_a_norm'), ('hc_ffn_fn', 'hc_ffn_fn'), ('attn.attn_sink', 'attn_sinks')):
            self.equal(tensors, f'{b}{name}.weight', source.values[p + key])
        self.equal(tensors, b + 'exp_probs_b.bias', source.values[p + 'ffn.gate.bias'])

    def test_dspark_block_keeps_every_value_and_one_based_taps(self):
        source, _, meta, tensors = self.check_method('dspark')
        self.assertEqual(meta['general.architecture'], 'dflash')
        self.assertEqual(list(meta['dflash.target_layers']), [2, 4])
        self.assertEqual(meta['dflash.block_size'], 3)
        self.assertEqual(meta['tokenizer.ggml.mask_token_id'], 7)
        for stage in range(2):
            self.check_block(source, tensors, stage, stage)
        self.equal(tensors, 'fc.weight', source.values['mtp.0.main_proj'])
        self.equal(tensors, 'markov_w2.weight', source.values['mtp.1.markov_head.markov_w2.weight'])
        self.equal(tensors, 'conf_proj.weight', source.values['mtp.1.confidence_head.proj.weight'])

    def test_nextn_joins_both_input_projections_and_keeps_its_own_head(self):
        source, _, meta, tensors = self.check_method('nextn')
        self.assertEqual(meta['general.architecture'], 'deepseek4')
        self.assertEqual((meta['deepseek4.block_count'], meta['deepseek4.nextn_predict_layers']), (LAYERS + 1, 1))
        self.assertEqual(list(meta['deepseek4.attention.compress_ratios']), [0, 0, 4, 128, 0])
        self.check_block(source, tensors, 0, LAYERS)
        joined = np.concatenate([source.values['mtp.0.e_proj'], source.values['mtp.0.h_proj']], axis=1)
        self.equal(tensors, f'blk.{LAYERS}.nextn.eh_proj.weight', joined)
        self.equal(tensors, f'blk.{LAYERS}.nextn.hnorm.weight', source.values['mtp.0.hnorm.weight'])
        self.equal(tensors, 'output_hc_fn.weight', source.values['mtp.0.hc_head_fn'])

    def test_rejects_foreign_incomplete_and_contradictory_sources(self):
        source = Source(self.dir / 'hf', 'dspark', 1)
        first = write_target(self.dir / 'target', source)
        out = self.dir / 'out.gguf'
        # Equal shapes and tokenizer do not make another checkpoint's drafter compatible.
        foreign = Source(self.dir / 'foreign', 'dspark', 2)
        self.rejects('another model', foreign.dir, first, external=out)
        kept = source.tensors.pop('mtp.1.attn.wkv.scale')
        source.save()
        self.rejects('no tensor mtp.1.attn.wkv.scale|incomplete', source.dir, first, external=out)
        source.tensors['mtp.1.attn.wkv.scale'] = kept
        source.tensors['mtp.1.surprise'] = ('F32', (1,), b'\0' * 4)
        source.save()
        self.rejects('unknown tensor.*surprise', source.dir, first, external=out)
        del source.tensors['mtp.1.surprise']
        del source.config['dspark_block_size']
        source.save()
        self.rejects('different methods', source.dir, first, external=out)
        source.config['num_nextn_predict_layers'] = 0
        source.save()
        self.rejects('no mtp', source.dir, first, external=out)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
