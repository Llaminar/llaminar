#!/usr/bin/env python3
"""Device-free replay of the DeepSeek-V4 chunk-invariance verifier and geometry contract.

No model, accelerator or tokenizer is involved. Authored tiny full-vocabulary
banks and synthetic geometry receipts prove:

* ``verify`` accepts three complete arms whose banks are byte-identical,
* it reports the exact first differing row/position and word for a one-word
  mutation,
* it rejects an incomplete receipt, changed prompt IDs, changed row
  coordinates, an unverified geometry receipt and a prompt that is not longer
  than 4096 actual token IDs,
* ``run_one`` builds the exact observer command (chunk cap appended) and
  preserves the observer log on failure.
"""
from pathlib import Path
import io
import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts/ci'))
import deepseek4_chunk_invariance as ci

VOCAB = 8
WIDTH = VOCAB * 4
# row coordinates: prefill final row plus one forced decode row
ROWS = [
    {'history_id': 'long-a1', 'context_group': 'a1', 'row_id': 'long-a1:prefill',
     'phase': 'prefill', 'decode_offset': None, 'consumed_tokens': 10, 'vocabulary': VOCAB},
    {'history_id': 'long-a1', 'context_group': 'a1', 'row_id': 'long-a1:decode:0',
     'phase': 'decode', 'decode_offset': 0, 'consumed_tokens': 11, 'vocabulary': VOCAB},
]


def bank(*values):
    return struct.pack('<' + 'f' * len(values), *values)


BANK_A_ROW0 = bank(0.25, -1.5, 3.0, 0.0, 0.125, 1e-40, 2.5, -0.75)
BANK_A_ROW1 = bank(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
BANK_A = BANK_A_ROW0 + BANK_A_ROW1


def geometry(fully_admitted=True, actual_max=512):
    return {'schema': ci.GEOMETRY_SCHEMA, 'history_id': 'long-a1', 'geometry_verified': True,
            'requested_max_bucket': 512, 'actual_max_bucket': actual_max,
            'fully_admitted': fully_admitted, 'ladder': [64, 512], 'logical_rows': 10,
            'chunks': [{'chunk_index': 0, 'token_offset': 0, 'logical_rows': 10,
                        'physical_rows': 512}],
            'native_devices': ['CUDA:0'], 'native_replay_required': True,
            'native_replay_observed': True}


PROMPT_IDS = list(range(4097))


def prompt_digest():
    return ci.sha256(json.dumps(PROMPT_IDS).encode())


def arm(bucket, prompt_ids_sha, bank_bytes, geom=None, rows=None, complete=True,
        prompt_ids=None):
    directory = Path(tempfile.mkdtemp(prefix=f'ci-arm-{bucket}-'))
    case = {'history_id': 'long-a1', 'logits_file': str(directory / 'bank.f32'), 'rows': rows or ROWS}
    (directory / 'bank.f32').write_bytes(bank_bytes)
    value = {'schema': ci.OBSERVER_SCHEMA, 'complete': complete, 'native_retired': True,
             'prompt_ids': PROMPT_IDS if prompt_ids is None else prompt_ids,
             'prompt_ids_sha256': prompt_ids_sha,
             'actual_config': {'vocab_size': VOCAB}, 'case': case,
             'chunk_geometry': geom if geom is not None else geometry()}
    (directory / 'logits.json').write_text(json.dumps(value))
    return directory


class VerifyTests(unittest.TestCase):
    def test_identical_banks_pass(self):
        digest = prompt_digest()
        arms = [(512, arm(512, digest, BANK_A)), (1024, arm(1024, digest, BANK_A)),
                (4096, arm(4096, digest, BANK_A))]
        verdict = ci.verify(arms)
        self.assertTrue(verdict['identical'])
        self.assertEqual(verdict['banks_sha256'], {512: ci.sha256(BANK_A),
                                                   1024: ci.sha256(BANK_A),
                                                   4096: ci.sha256(BANK_A)})
        self.assertEqual(verdict['fully_admitted_chunk_sizes'], [512, 1024, 4096])

    def test_first_difference_is_reported(self):
        digest = prompt_digest()
        changed = BANK_A_ROW0[:4 * 5] + bank(9.5) + BANK_A_ROW0[4 * 6:]
        arms = [(512, arm(512, digest, BANK_A)), (1024, arm(1024, digest, BANK_A)),
                (4096, arm(4096, digest, changed + BANK_A_ROW1))]
        verdict = ci.verify(arms)
        self.assertFalse(verdict['identical'])
        diff = verdict['first_difference']
        self.assertEqual(diff['row_id'], 'long-a1:prefill')
        self.assertEqual(diff['consumed_tokens'], 10)
        self.assertEqual(diff['word_index'], 5)
        self.assertAlmostEqual(diff['value_a'], 1e-40)
        self.assertAlmostEqual(diff['value_b'], 9.5)

    def test_incomplete_receipt_rejected(self):
        digest = prompt_digest()
        directory = arm(512, digest, BANK_A)
        value = json.loads((directory / 'logits.json').read_text())
        value['complete'] = False
        (directory / 'logits.json').write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            ci.verify([(512, directory), (1024, arm(1024, digest, BANK_A)),
                       (4096, arm(4096, digest, BANK_A))])

    def test_changed_prompt_ids_rejected(self):
        other = ci.sha256(json.dumps(list(range(19))).encode())
        with self.assertRaises(ValueError):
            ci.verify([(512, arm(512, other, BANK_A)),
                       (1024, arm(1024, prompt_digest(), BANK_A)),
                       (4096, arm(4096, prompt_digest(), BANK_A))])

    def test_changed_row_coordinates_rejected(self):
        digest = prompt_digest()
        rows = [dict(ROWS[0], consumed_tokens=11), ROWS[1]]
        arms = [(512, arm(512, digest, BANK_A)), (1024, arm(1024, digest, BANK_A)),
                (4096, arm(4096, digest, BANK_A, rows=rows))]
        with self.assertRaises(ValueError):
            ci.verify(arms)

    def test_unverified_geometry_rejected(self):
        digest = prompt_digest()
        geom = geometry()
        geom['geometry_verified'] = False
        arms = [(512, arm(512, digest, BANK_A)), (1024, arm(1024, digest, BANK_A)),
                (4096, arm(4096, digest, BANK_A, geom=geom))]
        with self.assertRaises(ValueError):
            ci.verify(arms)

    def test_short_prompt_rejected(self):
        digest = prompt_digest()
        directory = arm(512, digest, BANK_A)
        value = json.loads((directory / 'logits.json').read_text())
        value['prompt_ids'] = list(range(100))
        value['prompt_ids_sha256'] = ci.sha256(json.dumps(value['prompt_ids']).encode())
        (directory / 'logits.json').write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            ci.verify([(512, directory), (1024, arm(1024, digest, BANK_A)),
                       (4096, arm(4096, digest, BANK_A))])

    def test_requested_size_not_fully_admitted_reported(self):
        digest = prompt_digest()
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A, geom=geometry(fully_admitted=False, actual_max=512))),
                (4096, arm(4096, digest, BANK_A, geom=geometry(fully_admitted=False, actual_max=1024)))]
        verdict = ci.verify(arms)
        self.assertTrue(verdict['identical'])
        self.assertEqual(verdict['fully_admitted_chunk_sizes'], [512])
        self.assertEqual(verdict['actual_admitted_max'], 1024)


class RunOneTests(unittest.TestCase):
    def test_command_builds_chunk_cap_and_preserves_log(self):
        authored = {'schema': 'llaminar.deepseek4-chunk-invariance.v1', 'vocabulary': 129280,
                    'prefill_max_bucket_size': 512,
                    'case': {'id': 'long-a1', 'context_group': 'a1', 'prompt_text': 'x',
                             'continue_text': 'y', 'decode_rows': 2}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'arms' / 'bucket-1024'
            echo = root / 'echo-args.py'
            echo.write_text('#!/usr/bin/env python3\nimport sys\nprint(" ".join(sys.argv[1:]))\nsys.exit(1)\n')
            echo.chmod(0o755)
            code = ci.run_one(echo, authored, output, 1024, ['-m', '/models/x.gguf'])
            self.assertEqual(code, 1)
            parent = output.parent
            self.assertTrue((parent / 'bucket-1024.tail.txt').exists())
            self.assertIn('--prefill-max-bucket-size', (parent / 'bucket-1024.log').read_text())
            self.assertIn('-m /models/x.gguf', (parent / 'bucket-1024.log').read_text())
            workload = parent / 'workload-bucket-1024.json'
            self.assertTrue(workload.exists())
            self.assertEqual(json.loads(workload.read_text())['prefill_max_bucket_size'], 1024)
            self.assertFalse(output.exists(), 'observer owns a fresh output directory')


class GateTests(unittest.TestCase):
    def test_gate_writes_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'verdict.json'
            self.assertEqual(ci.gate(output, {'identical': True, 'fully_admitted_chunk_sizes':
                                              list(ci.CHUNK_SIZES), 'actual_admitted_max': 4096}), 0)
            self.assertEqual(json.loads(output.read_text())['identical'], True)

    def test_gate_fails_on_first_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'verdict.json'
            with patch('sys.stdout', new=io.StringIO()):
                code = ci.gate(output, {'identical': False, 'first_difference': {'arm_b': 999},
                                        'fully_admitted_chunk_sizes': list(ci.CHUNK_SIZES),
                                        'actual_admitted_max': 4096})
            self.assertEqual(code, 1)


if __name__ == '__main__':
    unittest.main()
