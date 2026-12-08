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
import os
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


def geometry(fully_admitted=True, bucket=512, chunk=None, actual_max=None):
    actual_max = bucket if fully_admitted else (actual_max or min(bucket, 512))
    ladder = [64, actual_max]
    if chunk is None:
        chunk = {'chunk_index': 0, 'token_offset': 0, 'logical_rows': 10,
                 'physical_rows': actual_max}
    return {'schema': ci.GEOMETRY_SCHEMA, 'history_id': 'long-a1', 'geometry_verified': True,
            'requested_max_bucket': bucket, 'actual_max_bucket': actual_max,
            'fully_admitted': fully_admitted, 'ladder': ladder,
            'chunks': [chunk],
            'native_devices': ['CUDA:0'], 'native_replay_required': True,
            'native_replay_observed': True}


def scheduler(segment_rows=512, graph_capacity=512, bucket_count=6):
    return {'requested_segment_rows': segment_rows, 'local_graph_capacity': graph_capacity,
            'bucket_count': bucket_count, 'authority': 'continuation_root'}


PROMPT_IDS = list(range(4097))


def prompt_digest():
    return ci.sha256(json.dumps(PROMPT_IDS).encode())


def arm(bucket, prompt_ids_sha, bank_bytes, geom=None, rows=None, complete=True,
        prompt_ids=None, config_cap=None, config_segment=None, schedule=None):
    directory = Path(tempfile.mkdtemp(prefix=f'ci-arm-{bucket}-'))
    case = {'history_id': 'long-a1', 'logits_file': str(directory / 'bank.f32'), 'rows': rows or ROWS}
    (directory / 'bank.f32').write_bytes(bank_bytes)
    value = {'schema': ci.OBSERVER_SCHEMA, 'complete': complete, 'native_retired': True,
             'requested_max_bucket': bucket, 'requested_overlay_segment_rows': bucket,
             'prompt_ids': PROMPT_IDS if prompt_ids is None else prompt_ids,
             'prompt_ids_sha256': prompt_ids_sha,
             'actual_config': {'vocab_size': VOCAB, 'configuration': {
                 'prefill_max_bucket_size': config_cap if config_cap is not None else bucket,
                 'moe_routed_prefill': {
                     'overlay_segment_rows': config_segment if config_segment is not None else bucket}}},
             'case': case,
             'chunk_geometry': geom if geom is not None else geometry()}
    (directory / 'logits.json').write_text(json.dumps(value))
    (directory / 'perf.json').write_text(json.dumps({'schema': 'llaminar.perf_stats.v1',
        'records': [{'name': 'moe_overlay_prefill_schedule_contract_rows', 'tags': {
            'requested_segment_rows': str(schedule['requested_segment_rows'] if schedule else bucket),
            'local_graph_capacity': str(schedule['local_graph_capacity'] if schedule else bucket),
            'bucket_count': str(schedule['bucket_count'] if schedule else 6),
            'authority': 'continuation_root'}}]}))
    return directory


class VerifyTests(unittest.TestCase):
    def test_identical_banks_pass(self):
        digest = prompt_digest()
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A,
                           geom=geometry(bucket=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 1024}))),
                (4096, arm(4096, digest, BANK_A,
                           geom=geometry(bucket=4096,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 4096})))]
        verdict = ci.verify(arms)
        self.assertTrue(verdict['identical'])
        self.assertEqual(verdict['banks_sha256'], {512: ci.sha256(BANK_A),
                                                   1024: ci.sha256(BANK_A),
                                                   4096: ci.sha256(BANK_A)})
        self.assertEqual(verdict['fully_admitted_chunk_sizes'], [512, 1024, 4096])
        self.assertEqual(verdict['compared_arms'], [512, 1024, 4096])

    def test_reconstructions_of_r8_12978_row_geometry(self):
        """Pin the qualified A1 geometries declared on GB10.

        The 12,978-row prompt tail is padded exactly 78 phantom rows in both
        accepted arms (178->256 and 690->768); the final live row is at
        in-chunk offset 177 (512 arm) and 689 (1024 arm), i.e. the same
        logical row 12977 in both. This double-pins the "same position"
        property and the two genuinely distinct submitted geometries so a
        later schedule change cannot silently move the compared row.
        """
        digest = prompt_digest()
        chunks_512 = [
            {'chunk_index': i, 'token_offset': i * 512, 'logical_rows': 512,
             'physical_rows': 512} for i in range(25)
        ] + [{'chunk_index': 25, 'token_offset': 12800, 'logical_rows': 178,
              'physical_rows': 256}]
        chunks_1024 = [
            {'chunk_index': i, 'token_offset': i * 1024, 'logical_rows': 1024,
             'physical_rows': 1024} for i in range(12)
        ] + [{'chunk_index': 12, 'token_offset': 12288, 'logical_rows': 690,
              'physical_rows': 768}]
        long_bank = bank(*([0.5, -2.0, 1.0, 0.0, 0.25, 1e-40, 3.0, -1.25] * 1))
        long_rows = [{'history_id': 'long-a1', 'context_group': 'a1',
                      'row_id': 'long-a1:prefill', 'phase': 'prefill',
                      'decode_offset': None, 'consumed_tokens': 12978,
                      'vocabulary': VOCAB}]
        geom_512 = {'schema': ci.GEOMETRY_SCHEMA, 'history_id': 'long-a1',
                    'geometry_verified': True, 'requested_max_bucket': 512,
                    'actual_max_bucket': 512, 'fully_admitted': True,
                    'ladder': [256, 512], 'logical_rows': 12978,
                    'chunks': chunks_512, 'native_devices': ['CUDA:0'],
                    'native_replay_required': True, 'native_replay_observed': True}
        geom_1024 = {'schema': ci.GEOMETRY_SCHEMA, 'history_id': 'long-a1',
                     'geometry_verified': True, 'requested_max_bucket': 1024,
                     'actual_max_bucket': 1024, 'fully_admitted': True,
                     'ladder': [768, 1024], 'logical_rows': 12978,
                     'chunks': chunks_1024, 'native_devices': ['CUDA:0'],
                     'native_replay_required': True, 'native_replay_observed': True}
        arms = [(512, arm(512, digest, long_bank, geom=geom_512, rows=long_rows,
                          config_segment=512, config_cap=512)),
                (1024, arm(1024, digest, long_bank, geom=geom_1024, rows=long_rows,
                           config_segment=1024, config_cap=1024)),
                (4096, Path(tempfile.mkdtemp(prefix='ci-rejected-4096-')))]
        verdict = ci.verify(arms)
        self.assertEqual([r['arm'] for r in verdict['rejected_arms']], [4096])
        self.assertEqual(verdict['compared_arms'], [512, 1024])
        for bucket, geom in ((512, chunks_512), (1024, chunks_1024)):
            tail = geom[-1]
            self.assertEqual(tail['physical_rows'] - tail['logical_rows'], 78)
            final_live = tail['token_offset'] + tail['logical_rows'] - 1
            self.assertEqual(final_live, 12977)
            self.assertEqual(verdict['arms'][str(bucket)]['actual_max_bucket'],
                             bucket if bucket == 512 else 1024)

    def test_first_difference_is_reported(self):
        digest = prompt_digest()
        changed = BANK_A_ROW0[:4 * 5] + bank(9.5) + BANK_A_ROW0[4 * 6:]
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A,
                           geom=geometry(bucket=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 1024}))),
                (4096, arm(4096, digest, changed + BANK_A_ROW1,
                           geom=geometry(bucket=4096,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 4096})))]
        verdict = ci.verify(arms)
        self.assertFalse(verdict['identical'])
        diff = verdict['first_difference']['4096']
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
        verdict = ci.verify([(512, directory),
                             (1024, arm(1024, digest, BANK_A,
                                        geom=geometry(bucket=1024,
                                                      chunk={'chunk_index': 0,
                                                             'token_offset': 0,
                                                             'logical_rows': 10,
                                                             'physical_rows': 1024}))),
                             (4096, arm(4096, digest, BANK_A,
                                        geom=geometry(bucket=4096,
                                                      chunk={'chunk_index': 0,
                                                             'token_offset': 0,
                                                             'logical_rows': 10,
                                                             'physical_rows': 4096})))])
        self.assertEqual([r['arm'] for r in verdict['rejected_arms']], [512])
        self.assertEqual(verdict['compared_arms'], [1024, 4096])

    def test_changed_prompt_ids_rejected(self):
        other = ci.sha256(json.dumps(list(range(19))).encode())
        with self.assertRaises(ValueError):
            ci.verify([(512, arm(512, other, BANK_A)),
                       (1024, arm(1024, prompt_digest(), BANK_A)),
                       (4096, arm(4096, prompt_digest(), BANK_A))])

    def test_no_complete_arm_records_rejections_and_fails_gate(self):
        """When every requested arm is rejected, the verdict states it plainly.

        The verdict keeps identical null, lists every requested arm in
        rejected_arms with its original per-arm reason, carries the top-level
        reason "no complete arm" and the gate exits non-zero; the written file
        preserves the null identical and the rejections.
        """
        directories = {}
        for bucket in (512, 1024, 4096):
            directory = Path(tempfile.mkdtemp(prefix=f'ci-all-rejected-{bucket}-'))
            (directory / 'logits.json').write_text(json.dumps({
                'complete': True, 'diagnostic_only': True, 'passed': False,
                'error': 'Chunk invariance lost its native continuation chunk evidence',
                'cases': []}))
            directories[bucket] = directory
        arms = [(512, directories[512]), (1024, directories[1024]),
                (4096, directories[4096])]
        verdict = ci.verify(arms)
        self.assertIsNone(verdict['identical'])
        self.assertEqual(verdict['reason'], 'no complete arm')
        self.assertEqual([r['arm'] for r in verdict['rejected_arms']], [512, 1024, 4096])
        self.assertEqual(
            {r['arm']: r['reason'] for r in verdict['rejected_arms']},
            {bucket: 'Chunk invariance lost its native continuation chunk evidence'
             for bucket in (512, 1024, 4096)})
        self.assertEqual(verdict['requested_chunk_sizes'], list(ci.CHUNK_SIZES))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'verdict.json'
            with patch('sys.stdout', new=io.StringIO()):
                self.assertEqual(ci.gate(output, verdict), 5)
            written = json.loads(output.read_text())
            self.assertIsNone(written['identical'])
            self.assertEqual(written['reason'], 'no complete arm')
            self.assertEqual([r['arm'] for r in written['rejected_arms']], [512, 1024, 4096])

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

    def test_not_fully_admitted_still_distinct_is_reported(self):
        digest = prompt_digest()
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A,
                           geom=geometry(fully_admitted=False, bucket=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 512}))),
                (4096, arm(4096, digest, BANK_A,
                           geom=geometry(fully_admitted=False, bucket=4096,
                                         actual_max=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 1024})))]
        verdict = ci.verify(arms)
        self.assertTrue(verdict['identical'])
        self.assertEqual(verdict['fully_admitted_chunk_sizes'], [512])
        self.assertEqual(verdict['actual_admitted_max'], 1024)
        # The 1024 arm collapsed onto the 512-row geometry; 4096 admitted only
        # a 1024-row ladder and remains distinct from the reference.
        self.assertEqual(verdict['compared_arms'], [512, 4096])
        self.assertIn(1024, verdict['collapsed_arms'].get(512, []))
        self.assertEqual(verdict['arms']['4096']['actual_max_bucket'], 1024)
        self.assertEqual(verdict['arms']['1024']['scheduler']['requested_segment_rows'], 1024)

    def test_collapsed_arms_are_not_compared(self):
        digest = prompt_digest()
        # 1024 and 4096 both collapse onto the exact 512-row submitted geometry:
        # nothing may be compared as a differently chunked observation.
        same = geometry(bucket=4096, fully_admitted=False)
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A, geom=same)),
                (4096, arm(4096, digest, BANK_A, geom=same))]
        verdict = ci.verify(arms)
        self.assertTrue(verdict['identical'])
        self.assertEqual(verdict['compared_arms'], [512])
        self.assertIn(4096, verdict['collapsed_arms'].get(512, []))
        self.assertIn(1024, verdict['collapsed_arms'].get(512, []))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ci.gate(Path(tmp) / 'v.json', verdict), 2)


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
            # The helper is executed directly as a subprocess by run_one, so its
            # interpreter must not depend on `python3` being on PATH: embed the
            # running interpreter in the shebang.
            echo.write_text(f'#!{sys.executable}\n'
                            'import sys\nprint(" ".join(sys.argv[1:]))\nsys.exit(1)\n')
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

    def test_helper_runs_with_python3_absent_from_path(self):
        """The helper script must not need `python3` on PATH."""
        authored = {'schema': 'llaminar.deepseek4-chunk-invariance.v1', 'vocabulary': 129280,
                    'prefill_max_bucket_size': 512,
                    'case': {'id': 'long-a1', 'context_group': 'a1', 'prompt_text': 'x',
                             'continue_text': 'y', 'decode_rows': 2}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'arms' / 'bucket-1024'
            echo = root / 'echo-args.py'
            echo.write_text(f'#!{sys.executable}\n'
                            'import sys\nprint(" ".join(sys.argv[1:]))\nsys.exit(1)\n')
            echo.chmod(0o755)
            empty_bin = root / 'empty-bin'
            empty_bin.mkdir()
            with patch.dict(os.environ, {'PATH': str(empty_bin)}):
                code = ci.run_one(echo, authored, output, 1024, ['-m', '/models/x.gguf'])
            self.assertEqual(code, 1)
            parent = output.parent
            self.assertTrue((parent / 'bucket-1024.tail.txt').exists())
            self.assertIn('--prefill-max-bucket-size', (parent / 'bucket-1024.log').read_text())
            self.assertIn('-m /models/x.gguf', (parent / 'bucket-1024.log').read_text())
            self.assertFalse(output.exists(), 'observer owns a fresh output directory')


class GateTests(unittest.TestCase):
    def test_missing_receipt_arm_is_rejected_not_compared(self):
        digest = prompt_digest()
        empty = Path(tempfile.mkdtemp(prefix='ci-rejected-arm-'))
        (empty.parent / 'bucket-4096.tail.txt').write_text('exit 1')
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A,
                           geom=geometry(bucket=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 1024}))),
                (4096, empty)]
        verdict = ci.verify(arms)
        self.assertTrue(verdict['identical'])
        self.assertEqual(verdict['compared_arms'], [512, 1024])
        self.assertEqual([r['arm'] for r in verdict['rejected_arms']], [4096])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ci.gate(Path(tmp) / 'v.json', verdict), 0)

    def test_gate_writes_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'verdict.json'
            self.assertEqual(ci.gate(output, {'identical': True,
                                              'compared_arms': list(ci.CHUNK_SIZES),
                                              'fully_admitted_chunk_sizes': list(ci.CHUNK_SIZES),
                                              'actual_admitted_max': 4096}), 0)
            self.assertEqual(json.loads(output.read_text())['identical'], True)

    def test_gate_fails_on_first_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'verdict.json'
            with patch('sys.stdout', new=io.StringIO()):
                code = ci.gate(output, {'identical': False, 'first_difference': {'arm_b': 999},
                                        'fully_admitted_chunk_sizes': list(ci.CHUNK_SIZES),
                                        'actual_admitted_max': 4096})
            self.assertEqual(code, 1)


class BoundaryTests(unittest.TestCase):
    """Device-free boundary-row mapping and cross-arm comparison."""

    def boundary_arm(self, bucket, geom, records):
        """Write one arm whose receipt carries authored boundary records."""
        digest = prompt_digest()
        directory = arm(bucket, digest, BANK_A, geom=geom)
        case_path = directory / 'logits.json'
        value = json.loads(case_path.read_text())
        value['case']['boundary_snapshots'] = records
        case_path.write_text(json.dumps(value))
        return directory

    def test_boundary_row_index_uses_final_chunk_logical_rows(self):
        geom = geometry(bucket=512,
                        chunk={'chunk_index': 0, 'token_offset': 0,
                               'logical_rows': 10, 'physical_rows': 512})
        record = {'rows': 10, 'cols': 4, 'requested_logical_row': 9,
                  'authored_token_rows': None}
        # A single-chunk fixture is both prompt-wide and chunk-logical; the
        # prompt-wide mapping is preferred and indexes the same boundary row.
        self.assertEqual(ci.boundary_row_index(record, geom), (9, 'prompt_wide'))

    def test_boundary_row_index_uses_authored_prefix_rows(self):
        geom = geometry(bucket=1024,
                        chunk={'chunk_index': 0, 'token_offset': 0,
                               'logical_rows': 10, 'physical_rows': 1024})
        record = {'rows': 10, 'cols': 4, 'requested_logical_row': 12977,
                  'authored_token_rows': {'requests': [
                      {'prefix_rows': 12968, 'live_rows': 10,
                       'row_offset': 0, 'row_capacity': 10,
                       'payload_row_offset': 0}]}}
        self.assertEqual(ci.boundary_row_index(record, geom), (9, 'authored'))

    def test_boundary_row_index_unresolved_when_shape_matches_neither(self):
        geom = geometry(bucket=512,
                        chunk={'chunk_index': 0, 'token_offset': 0,
                               'logical_rows': 10, 'physical_rows': 512})
        record = {'rows': 33, 'cols': 4, 'requested_logical_row': 9,
                  'authored_token_rows': None}
        self.assertEqual(ci.boundary_row_index(record, geom), (-1, 'unresolved'))

    def test_boundary_comparison_reports_first_differing_key(self):
        digest = prompt_digest()
        geom_512 = geometry(bucket=512,
                            chunk={'chunk_index': 0, 'token_offset': 0,
                                   'logical_rows': 10, 'physical_rows': 512})
        geom_1024 = geometry(bucket=1024,
                             chunk={'chunk_index': 0, 'token_offset': 0,
                                    'logical_rows': 10, 'physical_rows': 1024})
        # 10 rows x 4 cols; row 9 differs by one word between arms.
        words_equal = bank(0.0, 0.0, 0.0, 0.0)
        words_diff = bank(0.0, 0.0, 0.0, 1.5)
        # Captured banks are 10 rows x 4 cols = 160 bytes; row 9 is the
        # declared boundary row (requested logical row 9).
        payload_a = bank(*([0.25] * 36 + [0.5] * 4))
        payload_b = bank(*([0.25] * 36 + [-3.0] * 4))
        records = [
            {'key': 'layer{first}_ATTENTION_NORM', 'present': True, 'rows': 10,
             'cols': 4, 'requested_logical_row': 9, 'authored_token_rows': None,
             'artifact': 'boundary/boundary-layer0_ATTENTION_NORM.f32'},
            {'key': 'layer{last}_ATTENTION_NORM', 'present': True, 'rows': 10,
             'cols': 4, 'requested_logical_row': 9, 'authored_token_rows': None,
             'artifact': 'boundary/boundary-layer9_ATTENTION_NORM.f32'},
        ]
        dir_a = self.boundary_arm(512, geom_512, records)
        dir_b = self.boundary_arm(1024, geom_1024, records)
        for directory, payload in ((dir_a, payload_a), (dir_b, payload_b)):
            (directory / 'boundary').mkdir(parents=True, exist_ok=True)
            (directory / 'boundary' / 'boundary-layer0_ATTENTION_NORM.f32').write_bytes(payload)
            (directory / 'boundary' / 'boundary-layer9_ATTENTION_NORM.f32').write_bytes(payload)
        rejected = Path(tempfile.mkdtemp(prefix='ci-boundary-rejected-4096-'))
        (rejected.parent / 'bucket-4096.tail.txt').write_text('exit 1')
        arms = [(512, dir_a), (1024, dir_b), (4096, rejected)]
        verdict = ci.verify(arms, boundary_keys=['layer{first}_ATTENTION_NORM',
                                                 'layer{last}_ATTENTION_NORM'])
        self.assertEqual(verdict['boundary']['excluded_arms'], [4096])
        self.assertEqual(verdict['boundary']['first_boundary_difference']['key'],
                         'layer{first}_ATTENTION_NORM')
        self.assertEqual(verdict['boundary']['first_boundary_difference']['word_index'], 0)
        self.assertEqual(verdict['boundary']['first_boundary_difference']['value_a'], 0.5)
        self.assertEqual(verdict['boundary']['first_boundary_difference']['value_b'], -3.0)
        self.assertEqual(verdict['boundary']['last_sampled_equal'], [])

    def test_boundary_comparison_all_equal_records_last_sampled_equal(self):
        digest = prompt_digest()
        geom_512 = geometry(bucket=512,
                            chunk={'chunk_index': 0, 'token_offset': 0,
                                   'logical_rows': 10, 'physical_rows': 512})
        geom_1024 = geometry(bucket=1024,
                             chunk={'chunk_index': 0, 'token_offset': 0,
                                    'logical_rows': 10, 'physical_rows': 1024})
        payload = bank(*([0.25] * 36 + [0.5] * 4))
        records = [
            {'key': 'layer{first}_ATTENTION_NORM', 'present': True, 'rows': 10,
             'cols': 4, 'requested_logical_row': 9, 'authored_token_rows': None,
             'artifact': 'boundary/boundary-layer0_ATTENTION_NORM.f32'},
            {'key': 'layer{last}_ATTENTION_NORM', 'present': True, 'rows': 10,
             'cols': 4, 'requested_logical_row': 9, 'authored_token_rows': None,
             'artifact': 'boundary/boundary-layer9_ATTENTION_NORM.f32'},
        ]
        dir_a = self.boundary_arm(512, geom_512, records)
        dir_b = self.boundary_arm(1024, geom_1024, records)
        for directory in (dir_a, dir_b):
            (directory / 'boundary').mkdir(parents=True, exist_ok=True)
            (directory / 'boundary' / 'boundary-layer0_ATTENTION_NORM.f32').write_bytes(payload)
            (directory / 'boundary' / 'boundary-layer9_ATTENTION_NORM.f32').write_bytes(payload)
        rejected = Path(tempfile.mkdtemp(prefix='ci-boundary-rejected-4096-'))
        (rejected.parent / 'bucket-4096.tail.txt').write_text('exit 1')
        arms = [(512, dir_a), (1024, dir_b), (4096, rejected)]
        verdict = ci.verify(arms, boundary_keys=['layer{first}_ATTENTION_NORM',
                                                 'layer{last}_ATTENTION_NORM'])
        self.assertEqual(verdict['boundary']['excluded_arms'], [4096])
        self.assertIsNone(verdict['boundary']['first_boundary_difference'])
        self.assertEqual(verdict['boundary']['last_sampled_equal'],
                         ['layer{first}_ATTENTION_NORM', 'layer{last}_ATTENTION_NORM'])
        self.assertTrue(verdict['boundary']['all_sampled_equal'])


class R8ChecksumControlTests(unittest.TestCase):
    def test_r8_mismatch_fails_gate_with_code_4(self):
        digest = prompt_digest()
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A,
                           geom=geometry(bucket=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 1024}))),
                (4096, arm(4096, digest, BANK_A,
                           geom=geometry(bucket=4096,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 4096})))]
        verdict = ci.verify(arms, r8_banks={512: '0' * 64, 1024: ci.sha256(BANK_A)})
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ci.gate(Path(tmp) / 'v.json', verdict), 4)
        self.assertEqual(verdict['r8_checksum_control']['512']['status'], 'mismatch')
        self.assertEqual(verdict['r8_checksum_control']['1024']['status'], 'match')

    def test_r8_match_is_non_perturbation_proof(self):
        digest = prompt_digest()
        arms = [(512, arm(512, digest, BANK_A)),
                (1024, arm(1024, digest, BANK_A,
                           geom=geometry(bucket=1024,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 1024}))),
                (4096, arm(4096, digest, BANK_A,
                           geom=geometry(bucket=4096,
                                         chunk={'chunk_index': 0, 'token_offset': 0,
                                                'logical_rows': 10, 'physical_rows': 4096})))]
        verdict = ci.verify(arms, r8_banks={512: ci.sha256(BANK_A), 1024: ci.sha256(BANK_A)})
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ci.gate(Path(tmp) / 'v.json', verdict), 0)
        self.assertEqual(verdict['r8_checksum_control']['512']['status'], 'match')


class PromptWideBoundaryTests(unittest.TestCase):
    def boundary_arm(self, bucket, geom, records):
        """Write one arm whose receipt carries authored boundary records."""
        digest = prompt_digest()
        directory = arm(bucket, digest, BANK_A, geom=geom)
        case_path = directory / 'logits.json'
        value = json.loads(case_path.read_text())
        value['case']['boundary_snapshots'] = records
        case_path.write_text(json.dumps(value))
        return directory

    def test_prompt_wide_mapping_matches_r8_12978_row_bank(self):
        """A prompt-wide 12978-row publication indexes the boundary row directly."""
        chunks_512 = [
            {'chunk_index': i, 'token_offset': i * 512, 'logical_rows': 512,
             'physical_rows': 512} for i in range(25)
        ] + [{'chunk_index': 25, 'token_offset': 12800, 'logical_rows': 178,
              'physical_rows': 256}]
        geom = {'schema': ci.GEOMETRY_SCHEMA, 'history_id': 'a1', 'geometry_verified': True,
                'requested_max_bucket': 512, 'actual_max_bucket': 512, 'fully_admitted': True,
                'ladder': [256, 512], 'logical_rows': 12978, 'chunks': chunks_512,
                'native_devices': ['CUDA:0'], 'native_replay_required': True,
                'native_replay_observed': True}
        record = {'rows': 12978, 'cols': 16384, 'requested_logical_row': 12977,
                  'authored_token_rows': None}
        self.assertEqual(ci.boundary_row_index(record, geom), (12977, 'prompt_wide'))

    def test_absent_boundary_keys_still_compare_intersection(self):
        digest = prompt_digest()
        geom_512 = geometry(bucket=512,
                            chunk={'chunk_index': 0, 'token_offset': 0,
                                   'logical_rows': 10, 'physical_rows': 512})
        geom_1024 = geometry(bucket=1024,
                             chunk={'chunk_index': 0, 'token_offset': 0,
                                    'logical_rows': 10, 'physical_rows': 1024})
        payload = bank(*([0.25] * 36 + [0.5] * 4))
        records = [
            {'key': 'layer{first}_ATTENTION_NORM', 'present': False, 'reason': 'not_captured',
             'requested_logical_row': 9},
            {'key': 'LM_HEAD', 'present': True, 'rows': 1, 'cols': 8,
             'requested_logical_row': 9, 'authored_token_rows': None,
             'artifact': 'boundary/boundary-LM_HEAD.f32'},
        ]
        dir_a = self.boundary_arm(512, geom_512, records)
        dir_b = self.boundary_arm(1024, geom_1024, records)
        for directory in (dir_a, dir_b):
            (directory / 'boundary').mkdir(parents=True, exist_ok=True)
            (directory / 'boundary' / 'boundary-LM_HEAD.f32').write_bytes(payload)
        rejected = Path(tempfile.mkdtemp(prefix='ci-boundary-rejected-4096-'))
        (rejected.parent / 'bucket-4096.tail.txt').write_text('exit 1')
        verdict = ci.verify([(512, dir_a), (1024, dir_b), (4096, rejected)],
                            boundary_keys=['layer{first}_ATTENTION_NORM', 'LM_HEAD'])
        self.assertEqual(verdict['boundary']['not_captured_keys'],
                         ['layer{first}_ATTENTION_NORM'])
        self.assertEqual(verdict['boundary']['keys']['LM_HEAD']['status'], 'equal')
        self.assertTrue(verdict['boundary']['all_sampled_equal'])


if __name__ == '__main__':
    unittest.main()
