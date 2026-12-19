#!/usr/bin/env python3
"""Device-free replay of the DeepSeek-V4 frozen-history paired panel scorer and gate.

Two kinds of evidence, neither of which loads a model or a device:

* ``RetainedVerdictReplay`` rebuilds the eighteen score receipts of nine real
  candidate builds from ``tests/v2/fixtures/deepseek4_frozen_panel`` (scored
  metrics only), checks each against the SHA-256 of the receipt written on the
  measuring host, and requires the gate to print every original verdict byte
  for byte.
* ``AuthoredPanelTests`` runs the scorer and gate end to end on tiny authored
  logits and proves that incomplete or changed evidence is rejected.
* ``CollectorTests`` drives ``collect`` through both execution orders against
  a stand-in reference model. It proves the receipt records the order that
  actually ran and that bad rows cannot be published. It does not exercise the
  PyTorch reference arithmetic; no GGUF or tensor library is loaded.
"""
from pathlib import Path
import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts/ci'))
import numpy as np
import deepseek4_frozen_panel as panel
from full_vocabulary_metrics import full_vocabulary_metrics
from model_kld_corpus import identity
from production_artifacts import write_json

FIXTURE = ROOT / 'tests/v2/fixtures/deepseek4_frozen_panel'
POLICY = ROOT / 'scripts/ci/deepseek4_fixed_k_paired_gate.json'
TOPOLOGIES = ('cuda-tp2', 'cuda-hosted-cpu-experts')
# Receipt name -> (checks passed of 94, verdict). The measured outcomes, not a policy.
RETAINED = {
    'b2-ingress-67cf': (89, False), 'b2-ingressNormalized-7cca': (83, False), 'b2-ingressQuery-e6b4': (91, False),
    'b2-queryDevice-be95': (94, True), 'b2-router-a16d': (87, False), 'b2-shared-d8ee': (93, False),
    'b2-sharedDevice-adb8': (94, True), 'b2-sharedDown-1874': (92, False), 'b2-sharedGateup-9a55': (91, False),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def rebuild(control, item, topology):
    """Rejoin the shared control arm with one candidate arm into the original score receipt."""
    base, candidate = control['topologies'][topology], item['topologies'][topology]
    rows = [dict({key: value for key, value in row.items() if key != 'control'}, control=row['control'],
                 candidate=changed, paired_kl_nats=changed['kl_nats'] - row['control']['kl_nats'])
            for row, changed in zip(base['rows'], candidate['candidate'], strict=True)]
    return dict(schema=base['schema'], topology=topology, calibration=base['calibration'],
                descriptor_sha256=base['descriptor_sha256'], rows=rows, summary=candidate['summary'] + base['summary'])


class RetainedVerdictReplay(unittest.TestCase):
    """The published gate and policy reproduce every retained real verdict."""

    def test_policy_is_the_one_that_produced_the_retained_verdicts(self):
        control = json.loads((FIXTURE / 'control.json').read_text())
        self.assertEqual(sha256(POLICY.read_bytes()), control['policy_sha256'])
        policy = json.loads(POLICY.read_text())
        self.assertEqual(policy['schema'], panel.GATE_SCHEMA)
        self.assertEqual(sorted(policy['required_topologies']), sorted(TOPOLOGIES))
        self.assertIs(policy['require_native_reset_byte_equality'], True)

    def test_nine_retained_verdicts_replay_byte_for_byte(self):
        control = json.loads((FIXTURE / 'control.json').read_text())
        policy = json.loads(POLICY.read_text())
        self.assertEqual({p.stem for p in FIXTURE.glob('*.json')} - {'control'}, set(RETAINED))
        with tempfile.TemporaryDirectory() as temporary:
            for name, (passed_checks, passed) in RETAINED.items():
                with self.subTest(receipt=name):
                    item = json.loads((FIXTURE / f'{name}.json').read_text())
                    scores = []
                    for topology in TOPOLOGIES:
                        score = rebuild(control, item, topology)
                        path = Path(temporary) / f'{name}.{topology}.json'
                        write_json(path, score)
                        self.assertEqual(sha256(path.read_bytes()), item['topologies'][topology]['score_sha256'])
                        scores.append(score)
                    verdict = panel.gate(policy, scores)
                    self.assertEqual(sha256(panel.verdict_text(verdict).encode()), item['gate_sha256'])
                    self.assertEqual((len(verdict['checks']), sum(c['passed'] for c in verdict['checks']), verdict['passed']),
                                     (94, passed_checks, passed))
                    self.assertEqual((item['checks'], item['checks_passed'], item['passed']), (94, passed_checks, passed))
                    arguments = ['gate', str(POLICY)] + [str(Path(temporary) / f'{name}.{t}.json') for t in TOPOLOGIES]
                    printed = io.StringIO()
                    with contextlib.redirect_stdout(printed):
                        status = panel.main(arguments)
                    self.assertEqual(status, 0 if passed else 1)
                    self.assertEqual(sha256(printed.getvalue().encode()), item['gate_sha256'])

    def test_fixture_carries_scored_metrics_only(self):
        """No logits, prompts, model paths or host paths enter the source tree."""
        for path in FIXTURE.glob('*.json'):
            text = path.read_text()
            for forbidden in ('prompt_ids', 'continuation_ids', 'logits_file', '/mnt/', '/home/', '.gguf', '.f32'):
                self.assertNotIn(forbidden, text, path.name)
        self.assertLess(sum(p.stat().st_size for p in FIXTURE.iterdir()), 256 * 1024)


class AuthoredPanelTests(unittest.TestCase):
    """Tiny authored logits exercise the real scorer; nothing here is model evidence."""

    VOCABULARY = 8

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.policy = json.loads(POLICY.read_text())
        self.source = self.root / 'authored-source.bin'
        self.source.write_bytes(b'not a model')
        self.workload = self.root / 'workload.json'
        self.authored = dict(schema='llaminar.deepseek4-frozen-history.v1', model=str(self.source),
            vocabulary=self.VOCABULARY, cases=[
                dict(id='a', context_group='short', prompt_ids=[1, 2, 3], continuation_ids=[4, 5, 6], decode_rows=2),
                dict(id='b', context_group='short', prompt_ids=[2, 3], continuation_ids=[1, 7], decode_rows=1),
                dict(id='c', context_group='long', prompt_ids=[4, 5, 6, 7], continuation_ids=[0, 1, 2], decode_rows=2)])
        self.workload.write_text(json.dumps(self.authored))

    def tearDown(self):
        self.directory.cleanup()

    def logits(self, case, shift=0.):
        """Deterministic distinct rows; ``shift`` moves probability mass on every row."""
        rows = case['decode_rows'] + 1
        base = np.arange(rows * self.VOCABULARY, dtype=np.float64).reshape(rows, self.VOCABULARY)
        values = np.sin(base * (1 + len(case['prompt_ids']))) * 3
        values[:, 0] += shift
        return values.astype('<f4')

    def bank(self, name, *, native, shift=0., mutate=None):
        directory = self.root / name
        directory.mkdir()
        cases = []
        for case in self.authored['cases']:
            path = directory / (case['id'] + '.f32')
            self.logits(case, shift).tofile(path)
            item = dict(history_id=case['id'], logits_file=str(path), rows=list(panel.coordinates(case, self.VOCABULARY)))
            if not native:
                item['sha256'] = panel.fingerprint(path)
            cases.append(item)
        receipt = dict(schema='llaminar.deepseek4-frozen-observation.v1' if native else 'llaminar.deepseek4-frozen-reference.v1',
                       complete=True, native_retired=True, cases=cases)
        if native:
            receipt['reset_byte_equal'] = True
            reset_directory = directory / 'reset'
            reset_directory.mkdir()
            reset_cases = []
            for case, item in zip(self.authored['cases'], cases, strict=True):
                path = reset_directory / (case['id'] + '.f32')
                self.logits(case, shift).tofile(path)
                reset_cases.append(dict(history_id=case['id'], logits_file=str(path),
                                        rows=list(item['rows']), byte_equal=True))
            receipt['reset_cases'] = reset_cases
            receipt['reset_case'] = {key: value for key, value in reset_cases[0].items() if key != 'byte_equal'}
        else:
            receipt.update(descriptor_sha256=panel.fingerprint(self.workload),
                           original_source={str(self.source.resolve()): list(identity(self.source))})
        if mutate:
            mutate(receipt)
        path = directory / 'receipt.json'
        path.write_text(json.dumps(receipt))
        return path

    def scores(self, candidate_shift):
        reference = self.bank('reference', native=False)
        control = self.bank('control', native=True, shift=.25)
        candidate = self.bank('candidate', native=True, shift=candidate_shift)
        result = []
        for topology in TOPOLOGIES:
            output = self.root / f'{topology}.score.json'
            self.assertEqual(panel.main(['score', str(self.workload), str(reference), str(control), str(candidate),
                                         topology, str(output)]), 0)
            result.append(json.loads(output.read_text()))
        return result

    def test_equal_arms_score_zero_change_and_pass(self):
        scores = self.scores(.25)
        first = scores[0]
        self.assertEqual((first['schema'], first['calibration'], first['topology']),
                         (panel.SCORE_SCHEMA, 'uncalibrated', 'cuda-tp2'))
        self.assertEqual(first['descriptor_sha256'], panel.fingerprint(self.workload))
        self.assertEqual([r['row_id'] for r in first['rows']],
                         ['a:prefill', 'a:decode:0', 'a:decode:1', 'b:prefill', 'b:decode:0',
                          'c:prefill', 'c:decode:0', 'c:decode:1'])
        case = self.authored['cases'][0]
        expected = full_vocabulary_metrics(self.logits(case)[1], self.logits(case, .25)[1], vocabulary=self.VOCABULARY)
        self.assertEqual(first['rows'][1]['control'], expected)
        self.assertGreater(expected['kl_nats'], 0.)
        self.assertTrue(all(r['paired_kl_nats'] == 0. and r['candidate'] == r['control'] for r in first['rows']))
        # Prompt-balanced means come from the release panel's summarize; no absolute verdict is published.
        self.assertTrue(all('passed' not in item and 'maximum_kl' not in item for item in first['summary']))
        short = {(v['case'], v['phase'], v['decode_offset']): v for v in first['summary'] if v['context_group'] == 'short'}
        pooled = short[('cuda-tp2/control', 'decode', 'all')]
        a = [r['control']['kl_nats'] for r in first['rows'] if r['history_id'] == 'a' and r['phase'] == 'decode']
        b = [r['control']['kl_nats'] for r in first['rows'] if r['history_id'] == 'b' and r['phase'] == 'decode']
        self.assertEqual(pooled['prompts'], 2)
        self.assertAlmostEqual(pooled['mean_kl_nats'], (sum(a) / 2 + b[0]) / 2, places=15)
        self.assertEqual(short[('cuda-tp2/control', 'decode', '1')]['prompts'], 1)
        verdict = panel.gate(self.policy, scores)
        self.assertTrue(verdict['passed'])
        self.assertTrue(all(c['observed'] == 0. and c['passed'] for c in verdict['checks']))
        # 8 rows x 2 checks + 8 summary groups x 3 checks, per topology.
        self.assertEqual(len(verdict['checks']), 2 * (8 * 2 + 8 * 3))

    def test_a_worse_candidate_fails_the_paired_checks_it_moves(self):
        scores = self.scores(6.)
        verdict = panel.gate(self.policy, scores)
        self.assertFalse(verdict['passed'])
        failed = {c['identity'] for c in verdict['checks'] if not c['passed'] and c['topology'] == 'cuda-tp2'}
        self.assertIn('a:prefill/kl_increase', failed)
        self.assertIn('short/prefill/-1/mean_kl_increase', failed)
        self.assertTrue(all(r['paired_kl_nats'] == r['candidate']['kl_nats'] - r['control']['kl_nats']
                            for r in scores[0]['rows']))
        # An improving candidate is never a failure: the checks are one-sided.
        better = panel.gate(self.policy, [dict(s, rows=[dict(r, candidate=r['control'], control=r['candidate'],
                                                             paired_kl_nats=-r['paired_kl_nats']) for r in s['rows']],
                                               summary=[dict(v, case=v['case'].replace('candidate', 'x').replace('control', 'candidate').replace('x', 'control'))
                                                        for v in s['summary']]) for s in scores])
        self.assertTrue(better['passed'])

    def test_incomplete_changed_or_misaligned_evidence_is_rejected(self):
        reference = self.bank('reference', native=False)
        control = self.bank('control', native=True)
        output = self.root / 'score.json'

        def run(reference=reference, control=control, candidate=None):
            panel.score(self.workload, reference, control, candidate or control, 'cuda-tp2', output)
        run()
        mutations = dict(
            reset=lambda r: r.__setitem__('reset_byte_equal', False),
            partial=lambda r: r.__setitem__('complete', False),
            live=lambda r: r.__setitem__('native_retired', False),
            missing=lambda r: r['cases'].pop(),
            renamed=lambda r: r['cases'][0].__setitem__('history_id', 'z'),
            shifted=lambda r: r['cases'][0]['rows'][1].__setitem__('consumed_tokens', 99),
            schema=lambda r: r.__setitem__('schema', 'llaminar.deepseek4-frozen-reference.v1'))
        for label, mutate in mutations.items():
            with self.subTest(native=label), self.assertRaises(ValueError):
                run(candidate=self.bank('bad-' + label, native=True, mutate=mutate))
        truncated = self.bank('truncated', native=True)
        bank = Path(json.loads(truncated.read_text())['cases'][0]['logits_file'])
        bank.write_bytes(bank.read_bytes()[:-4])
        with self.assertRaises(ValueError):
            run(candidate=truncated)
        with self.assertRaises(ValueError):
            run(reference=self.bank('foreign', native=False, mutate=lambda r: r.__setitem__('descriptor_sha256', '0' * 64)))
        edited = self.bank('edited', native=False)
        bank = Path(json.loads(edited.read_text())['cases'][0]['logits_file'])
        bank.write_bytes(bytes(reversed(bank.read_bytes())))
        with self.assertRaisesRegex(ValueError, 'changed full-vocabulary bank'):
            run(reference=edited)
        # The reference pins its source files; a replaced source cannot be scored.
        self.source.write_bytes(b'another model')
        with self.assertRaises(ValueError):
            run()

    def test_incomplete_or_corrupt_per_history_reset_evidence_is_rejected(self):
        """Every history needs byte-equal reset rows; the legacy first-case-only shape fails."""
        reference = self.bank('reference', native=False)
        control = self.bank('control', native=True)
        output = self.root / 'reset-score.json'

        def run(candidate):
            panel.score(self.workload, reference, control, candidate, 'cuda-tp2', output)
        mutations = dict(
            legacy=lambda r: r.pop('reset_cases'),
            missing=lambda r: r.__setitem__('reset_cases', None),
            empty=lambda r: r.__setitem__('reset_cases', []),
            fewer=lambda r: r['reset_cases'].pop(),
            reordered=lambda r: r['reset_cases'].reverse(),
            renamed=lambda r: r['reset_cases'][1].__setitem__('history_id', 'z'),
            rows=lambda r: r['reset_cases'][1]['rows'].pop(),
            not_equal=lambda r: r['reset_cases'][1].__setitem__('byte_equal', False))
        for label, mutate in mutations.items():
            candidate = self.bank('bad-' + label, native=True, mutate=mutate)
            with self.subTest(reset=label), self.assertRaisesRegex(ValueError, 'reset'):
                run(candidate)
        for label, corrupt in dict(
                missing=lambda path: path.unlink(),
                truncated=lambda path: path.write_bytes(path.read_bytes()[:-4]),
                flipped=lambda path: path.write_bytes(bytes(reversed(path.read_bytes())))).items():
            candidate = self.bank('file-' + label, native=True)
            logits = Path(json.loads(candidate.read_text())['reset_cases'][1]['logits_file'])
            corrupt(logits)
            with self.subTest(reset_file=label), self.assertRaisesRegex(ValueError, 'reset'):
                run(candidate)
        # The reference bank needs no reset evidence, and complete evidence scores.
        self.assertEqual(len(list(panel.banks(json.loads(control.read_text()), self.authored, native=True))), 3)
        panel.score(self.workload, reference, control, control, 'cuda-tp2', output)
        self.assertEqual(len(json.loads(output.read_text())['rows']), 8)

    def test_reset_evidence_may_not_alias_the_original_bank(self):
        """A reset record pointing at the original bank (path, hardlink or symlink) is rejected."""
        reference = self.bank('reference', native=False)
        control = self.bank('control', native=True)
        output = self.root / 'alias-score.json'

        def run(candidate):
            panel.score(self.workload, reference, control, candidate, 'cuda-tp2', output)

        def receipt(name):
            return json.loads(self.bank(name, native=True).read_text())
        # Non-first history: its reset record must be a genuinely separate file.
        alias = receipt('alias-path')
        alias['reset_cases'][1]['logits_file'] = alias['cases'][1]['logits_file']
        with (self.root / 'alias-path' / 'receipt.json').open('w') as stream:
            json.dump(alias, stream)
        with self.assertRaisesRegex(ValueError, 'alias'):
            run(self.root / 'alias-path' / 'receipt.json')
        hard = receipt('alias-hardlink')
        linked = Path(hard['cases'][1]['logits_file']).parent / 'reset' / 'hardlink-b.f32'
        os.link(Path(hard['cases'][1]['logits_file']), linked)
        hard['reset_cases'][1]['logits_file'] = str(linked)
        with (self.root / 'alias-hardlink' / 'receipt.json').open('w') as stream:
            json.dump(hard, stream)
        with self.assertRaisesRegex(ValueError, 'alias'):
            run(self.root / 'alias-hardlink' / 'receipt.json')
        symbolic = receipt('alias-symlink')
        linked = Path(symbolic['cases'][1]['logits_file']).parent / 'reset' / 'symlink-b.f32'
        os.symlink(Path(symbolic['cases'][1]['logits_file']), linked)
        symbolic['reset_cases'][1]['logits_file'] = str(linked)
        with (self.root / 'alias-symlink' / 'receipt.json').open('w') as stream:
            json.dump(symbolic, stream)
        with self.assertRaisesRegex(ValueError, 'alias'):
            run(self.root / 'alias-symlink' / 'receipt.json')
        # A separate reset bank with identical bytes is still accepted.
        self.assertEqual(len(list(panel.banks(json.loads(control.read_text()), self.authored, native=True))), 3)

    def test_diagnostic_preserves_offsets_without_certifying_a_partial_panel(self):
        scores = self.scores(6.)
        report = panel.diagnose(self.policy, scores[0])
        self.assertNotIn('passed', report)
        self.assertEqual(report['missing_topologies'], [scores[1]['topology']])
        checks = [c for c in panel.gate(self.policy, scores)['checks'] if c['topology'] == scores[0]['topology']]
        self.assertEqual(report['check_count'], len(checks))
        self.assertEqual(report['violations'], [c for c in checks if not c['passed']])
        for offset in ('1', 'all'):
            partial = dict(scores[0], summary=[v for v in scores[0]['summary'] if v['decode_offset'] != offset])
            with self.assertRaisesRegex(ValueError, 'observed offsets'):
                panel.diagnose(self.policy, partial)
            with self.assertRaisesRegex(ValueError, 'observed offsets'):
                panel.gate(self.policy, [partial, scores[1]])

    def test_descriptor_and_gate_inventory_are_closed(self):
        for mutate in (lambda d: d.__setitem__('vocabulary', 4), lambda d: d['cases'].pop(),
                       lambda d: d['cases'][1].__setitem__('id', 'a'),
                       lambda d: d['cases'][1].__setitem__('prompt_ids', [1, 2, 3]),
                       lambda d: d['cases'][0].__setitem__('continuation_ids', [4, 5]),
                       lambda d: d['cases'][0].__setitem__('prompt_ids', [1, 2, 99]),
                       lambda d: d.__setitem__('schema', 'other')):
            bad = copy.deepcopy(self.authored)
            mutate(bad)
            path = self.root / 'bad-workload.json'
            path.write_text(json.dumps(bad))
            with self.subTest(descriptor=bad), self.assertRaises((ValueError, KeyError)):
                panel.descriptor(path)
        scores = self.scores(.25)
        for label, bad in dict(
                one=scores[:1], repeated=[scores[0], scores[0]],
                descriptor=[scores[0], dict(scores[1], descriptor_sha256='0' * 64)],
                schema=[scores[0], dict(scores[1], schema='other')],
                unpaired=[scores[0], dict(scores[1], summary=[v for v in scores[1]['summary'] if 'control' not in v['case']])],
                duplicate=[scores[0], dict(scores[1], summary=scores[1]['summary'] + scores[1]['summary'][:1])],
                weighting=[scores[0], dict(scores[1], summary=[dict(v, prompts=v['prompts'] + ('control' in v['case']))
                                                               for v in scores[1]['summary']])]).items():
            with self.subTest(gate=label), self.assertRaises(ValueError):
                panel.gate(self.policy, bad)
        with self.assertRaises(ValueError):
            panel.gate(dict(self.policy, schema='other'), scores)
        self.assertFalse(panel.gate(self.policy, [dict(s, rows=[], summary=[]) for s in scores])['passed'])


class TopFiveMassDisplacementTests(unittest.TestCase):
    """Per-row probability-mass displacement diagnostics of the paired panel.

    Tiny authored rows only, no model or device: a confident reference winner
    kept by one candidate while the tail swaps, a candidate that knocks it out
    of its top five, an exact tie at the top-five boundary, and receipts of the
    historical shape that carry no optional displacement evidence. The arm
    metric blocks are asserted to stay exactly the shared collector schema, so
    the add-on is panel-owned reporting only.
    """

    VOCABULARY = 8
    # Three distinct authored histories (the descriptor requires at least three);
    # every bank row is the same tiny row matrix, so assertions hold per row.
    CASES = [
        dict(id='a', context_group='short', prompt_ids=[1, 2, 3], continuation_ids=[4, 5], decode_rows=1),
        dict(id='b', context_group='short', prompt_ids=[2, 3], continuation_ids=[6, 7], decode_rows=1),
        dict(id='c', context_group='long', prompt_ids=[4, 5, 6, 7], continuation_ids=[0, 1], decode_rows=1)]
    # Confident reference winner token 0 with well-separated tail tokens.
    WINNER = np.array([np.log(9.), 0., -3., -4., -5., -6., -7., -8.], dtype='<f4')
    # Slight tail swap: token 4 and 5 exchange logits; the winner set is intact.
    TAIL_SWAP = np.array([np.log(9.), 0., -3., -4., -6., -5., -7., -8.], dtype='<f4')
    # The reference winner token 0 collapses below the candidate top-five cutoff.
    KNOCKOUT = np.array([-8., 0., -1., -2., -3., -4., -5., -6.], dtype='<f4')
    # Row with an exact tie at the top-five boundary, all sixes tie.
    TIE = np.array([9., 9., 8., 7., 6., 6., 6., 6.], dtype='<f4')
    TIE_CANDIDATE = np.array([9., 9., 8., 7., 5.5, 6., 6., 6.], dtype='<f4')
    # Panel-owned, reporting-only row fields: absent from historical receipts.
    DISPLACEMENT_FIELDS = frozenset({
        'control_reference_top5_mass_displaced', 'candidate_reference_top5_mass_displaced',
        'paired_reference_top5_mass_displaced', 'control_top5_mass_entered',
        'candidate_top5_mass_entered', 'paired_top5_mass_entered',
        'paired_candidate_probability_at_reference_top1'})

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.policy = json.loads(POLICY.read_text())
        self.source = self.root / 'authored-source.bin'
        self.source.write_bytes(b'not a model')
        self.workload = self.root / 'workload.json'
        self.authored = dict(schema='llaminar.deepseek4-frozen-history.v1', model=str(self.source),
            vocabulary=self.VOCABULARY, cases=self.CASES)
        self.workload.write_text(json.dumps(self.authored))

    def tearDown(self):
        self.directory.cleanup()

    @staticmethod
    def normalized(row):
        """Independent closed softmax over the FP32 values as stored on disk."""
        values = np.asarray(row, dtype=np.float64)
        shifted = values - values.max()
        return np.exp(shifted) / np.exp(shifted).sum()

    def pair(self, rows):
        """Replicate one reference row over this case's prefill and decode rows."""
        return np.vstack([rows, rows])

    def bank(self, name, rows, *, native):
        """Write every case bank and its receipt; ``rows`` is the (2, V) FP32 matrix."""
        directory = self.root / name
        directory.mkdir()
        items = []
        for case in self.authored['cases']:
            path = directory / (case['id'] + '.f32')
            np.asarray(rows, dtype='<f4').tofile(path)
            item = dict(history_id=case['id'], logits_file=str(path),
                        rows=list(panel.coordinates(case, self.VOCABULARY)))
            if not native:
                item['sha256'] = panel.fingerprint(path)
            items.append(item)
        receipt = dict(schema='llaminar.deepseek4-frozen-observation.v1' if native
                       else 'llaminar.deepseek4-frozen-reference.v1',
                       complete=True, native_retired=True, cases=items)
        if native:
            receipt['reset_byte_equal'] = True
            reset_directory = directory / 'reset'
            reset_directory.mkdir()
            reset_cases = []
            for case, item in zip(self.authored['cases'], items, strict=True):
                path = reset_directory / (case['id'] + '.f32')
                np.asarray(rows, dtype='<f4').tofile(path)
                reset_cases.append(dict(history_id=case['id'], logits_file=str(path),
                                        rows=list(item['rows']), byte_equal=True))
            receipt['reset_cases'] = reset_cases
            receipt['reset_case'] = {key: value for key, value in reset_cases[0].items() if key != 'byte_equal'}
        else:
            receipt.update(descriptor_sha256=panel.fingerprint(self.workload),
                           original_source={str(self.source.resolve()): list(identity(self.source))})
        path = directory / 'receipt.json'
        path.write_text(json.dumps(receipt))
        return path

    def scored(self, reference, control, candidate, tag='first'):
        """Score both required topologies over one authored case."""
        reference_path = self.bank(f'{tag}-reference', self.pair(reference), native=False)
        control_path = self.bank(f'{tag}-control', self.pair(control), native=True)
        candidate_path = self.bank(f'{tag}-candidate', self.pair(candidate), native=True)
        result = []
        for topology in TOPOLOGIES:
            output = self.root / f'{tag}.{topology}.score.json'
            self.assertEqual(panel.main(['score', str(self.workload), str(reference_path), str(control_path),
                                         str(candidate_path), topology, str(output)]), 0)
            result.append(json.loads(output.read_text()))
        return result

    def assert_displaced(self, row, *, expected_reference, expected_candidate):
        # ``candidate_top5_ids`` is the arm's own top five; the reference top
        # five is identical in both arms.
        self.assertEqual(row['control']['candidate_top5_ids'], [0, 1, 2, 3, 4])
        self.assertEqual(row['candidate']['candidate_top5_ids'], [0, 1, 2, 3, 5])
        self.assertEqual(row['control']['reference_top5_ids'], [0, 1, 2, 3, 4])
        self.assertEqual(row['control_reference_top5_mass_displaced'], 0.)
        self.assertAlmostEqual(row['candidate_reference_top5_mass_displaced'], expected_reference, places=15)
        self.assertAlmostEqual(row['candidate_top5_mass_entered'], expected_candidate, places=15)
        self.assertEqual(row['paired_reference_top5_mass_displaced'],
                         row['candidate_reference_top5_mass_displaced'] - row['control_reference_top5_mass_displaced'])
        self.assertEqual(row['paired_top5_mass_entered'],
                         row['candidate_top5_mass_entered'] - row['control_top5_mass_entered'])
        self.assertEqual(row['paired_candidate_probability_at_reference_top1'],
                         row['candidate']['candidate_probability_at_reference_top1']
                         - row['control']['candidate_probability_at_reference_top1'])

    def test_confident_winner_tiny_tail_swap_vs_meaningful_swap(self):
        """Winner kept with a tiny tail swap stays a tail story; a knockout moves the winner mass."""
        scores = self.scored(self.WINNER, self.WINNER, self.TAIL_SWAP, 'tail')
        reference = self.normalized(self.WINNER)
        winner = int(np.argmax(reference))
        self.assertEqual(winner, 0)
        for row in scores[0]['rows']:
            # The arm metric blocks remain exactly the shared collector schema.
            self.assertEqual(row['candidate'],
                             full_vocabulary_metrics(self.WINNER, self.TAIL_SWAP, vocabulary=self.VOCABULARY))
            self.assertEqual(row['control']['reference_top1_probability'],
                             row['candidate']['reference_top1_probability'])
            self.assertAlmostEqual(row['control']['reference_top1_probability'], reference[winner], places=15)
            # Reference winner stays the candidate's top1 and keeps its mass.
            self.assertTrue(row['candidate']['top1_same'])
            self.assertAlmostEqual(row['candidate']['candidate_probability_at_reference_top1'],
                                   reference[winner], places=3)
            self.assert_displaced(row, expected_reference=reference[4],
                                  expected_candidate=self.normalized(self.TAIL_SWAP)[5])
            # The tail swap displaces a tiny tail share, far below the winner mass.
            self.assertLess(row['paired_reference_top5_mass_displaced'], reference[winner] / 100)
            self.assertLess(abs(row['paired_candidate_probability_at_reference_top1']), 1e-5)
        scores = self.scored(self.WINNER, self.WINNER, self.KNOCKOUT, 'knockout')
        candidate = self.normalized(self.KNOCKOUT)
        for row in scores[0]['rows']:
            self.assertEqual(row['candidate']['candidate_top5_ids'], [1, 2, 3, 4, 5])
            # The winner is out of the candidate top five: its whole reference
            # mass is the displaced mass, and the candidate gives it nearly none.
            self.assertAlmostEqual(row['candidate_reference_top5_mass_displaced'], reference[winner], places=15)
            self.assertAlmostEqual(row['candidate_top5_mass_entered'], candidate[5], places=15)
            self.assertGreater(
                abs(row['candidate']['candidate_probability_at_reference_top1'] - reference[winner]), .5)
            self.assertAlmostEqual(row['candidate']['candidate_probability_at_reference_top1'],
                                   candidate[winner], places=15)
            self.assertAlmostEqual(row['paired_candidate_probability_at_reference_top1'],
                                   candidate[winner] - reference[winner], places=15)
            # The confused winner displaces more than 100x the tiny tail swap.
            self.assertGreater(row['candidate_reference_top5_mass_displaced'], reference[winner] / 2)

    def test_exact_tie_at_top5_boundary_uses_lowest_token_id(self):
        """Strict tie order admits one boundary token, so only its mass displaces."""
        scores = self.scored(self.TIE, self.TIE, self.TIE_CANDIDATE, 'tie')
        reference = self.normalized(self.TIE)
        # Logit 6 ties among tokens 4..7: lowest ID 4 fills the fifth slot.
        self.assertEqual(reference[4], reference[5])
        for row in scores[0]['rows']:
            self.assertEqual(row['control']['candidate_top5_ids'], [0, 1, 2, 3, 4])
            self.assertEqual(row['candidate']['candidate_top5_ids'], [0, 1, 2, 3, 5])
            self.assertEqual(row['candidate']['top5_overlap'], .8)
            # Only token 4's boundary mass displaces, not both tie tokens.
            self.assertAlmostEqual(row['candidate_reference_top5_mass_displaced'], reference[4], places=15)
            self.assertLess(row['candidate_reference_top5_mass_displaced'], 2 * reference[4])
            self.assertAlmostEqual(row['candidate_top5_mass_entered'],
                                   self.normalized(self.TIE_CANDIDATE)[5], places=15)

    def test_historical_rows_missing_optional_diagnostics_gate_unchanged(self):
        """Legacy receipts without the new fields replay identically; nothing is invented."""
        scores = self.scored(self.WINNER, self.WINNER, self.TAIL_SWAP, 'legacy')
        historical = [dict(s, rows=[{key: value for key, value in row.items()
                                     if key not in self.DISPLACEMENT_FIELDS} for row in s['rows']])
                      for s in scores]
        for legacy in historical:
            for row in legacy['rows']:
                self.assertFalse(self.DISPLACEMENT_FIELDS & set(row))
        full = panel.gate(self.policy, scores)
        legacy_verdict = panel.gate(self.policy, historical)
        self.assertEqual(full, legacy_verdict)
        self.assertEqual(panel.verdict_text(full), panel.verdict_text(legacy_verdict))
        self.assertEqual(panel.diagnose(self.policy, scores[0]),
                         panel.diagnose(self.policy, historical[0]))
        # No check reads the optional evidence and no value is synthesized for it.
        for check in legacy_verdict['checks']:
            self.assertNotIn('displaced', check['identity'])
        self.assertFalse(self.DISPLACEMENT_FIELDS & set(historical[0]['rows'][0]))


class StandInTensor:
    """The few tensor operations the collector uses, over an FP32 NumPy array."""

    def __init__(self, values, dtype='float32'):
        self.values, self.dtype = np.asarray(values, dtype=np.float32), dtype
        self.shape = self.values.shape

    def __getitem__(self, index):
        return StandInTensor(self.values[index], self.dtype)

    def numel(self):
        return self.values.size

    def isfinite(self):
        return np.isfinite(self.values)

    def numpy(self):
        return self.values


class CollectorTests(unittest.TestCase):
    """The collector publishes what ran, under its true label, or nothing."""

    VOCABULARY = 8

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.source = self.root / 'authored-source.gguf'
        self.source.write_bytes(b'not a model')
        self.workload = self.root / 'workload.json'
        self.authored = dict(schema='llaminar.deepseek4-frozen-history.v1', model=str(self.source),
            vocabulary=self.VOCABULARY, cases=[
                dict(id='a', context_group='short', prompt_ids=[1, 2, 3], continuation_ids=[4, 5, 6], decode_rows=2),
                dict(id='b', context_group='short', prompt_ids=[2, 3], continuation_ids=[1, 7], decode_rows=1),
                dict(id='c', context_group='long', prompt_ids=[4, 5, 6, 7], continuation_ids=[0, 1, 2], decode_rows=2)])
        self.workload.write_text(json.dumps(self.authored))
        self.calls = []
        self.fault = None

    def tearDown(self):
        self.directory.cleanup()

    def row(self, prefix):
        """One deterministic row per consumed token prefix, identical in both orders."""
        seed = sum((i + 1) * (t + 1) for i, t in enumerate(prefix))
        values = np.cos(np.arange(self.VOCABULARY, dtype=np.float64) * seed).astype(np.float32)
        if self.fault == 'nonfinite' and len(prefix) == 4:
            values[0] = np.inf
        return values

    def modules(self):
        test, vocabulary = self, self.VOCABULARY

        class Model:
            def __init__(self, path, stream_weights):
                assert stream_weights is True and path == str(test.source)
                parser = SimpleNamespace(file_path=test.source, _split_parsers=[])
                self.cfg = SimpleNamespace(vocab_size=vocabulary + (test.fault == 'vocabulary'))
                self._stream = SimpleNamespace(parser=parser)
                self.closed = False
                test.model = self

            def new_text_history(self):
                return SimpleNamespace(position=0, tokens=[])

            def forward(self, tokens, history):
                test.calls.append(('forward', len(tokens)))
                rows = []
                for token in tokens:
                    history.tokens.append(token)
                    rows.append(test.row(history.tokens))
                history.position += len(tokens) + (test.fault == 'position')
                return StandInTensor(np.stack(rows), 'float64' if test.fault == 'dtype' else 'float32')

            def frozen_text_logits(self, histories, on_layer):
                test.calls.append(('frozen_text_logits', len(histories)))
                on_layer(0)
                return [StandInTensor(np.stack([test.row(list(prompt) + list(teachers[:i]))
                                                for i in range(len(teachers) + 1)])[:None if test.fault != 'short' else -1])
                        for prompt, teachers in histories]

            def close(self):
                self.closed = True

        class Inference:
            def __enter__(self): return self
            def __exit__(self, *error): return False

        settings = {}
        torch = ModuleType('torch')
        torch.float32, torch.__version__ = 'float32', 'stand-in'
        torch.set_num_threads = lambda n: settings.__setitem__('threads', n)
        torch.set_num_interop_threads = lambda n: settings.__setitem__('interop', n)
        torch.set_float32_matmul_precision = lambda p: settings.__setitem__('precision', p)
        torch.inference_mode = Inference
        package, reference = ModuleType('reference'), ModuleType('reference.deepseek4')
        reference.DeepSeekV4Reference = Model
        self.settings = settings
        return {'torch': torch, 'reference': package, 'reference.deepseek4': reference}

    def collect(self, execution, name=None):
        output = self.root / (name or execution)
        with patch.dict(sys.modules, self.modules()), contextlib.redirect_stdout(io.StringIO()) as log:
            status = panel.main(['collect', str(self.workload), str(output), '--execution', execution, '--threads', '3'])
        self.assertEqual(status, 0)
        return output, json.loads((output / 'reference.json').read_text()), log.getvalue()

    def test_both_orders_publish_the_same_rows_under_their_own_label(self):
        first, incremental, log = self.collect('incremental-cached')
        self.assertEqual(self.calls, [('forward', 3), ('forward', 1), ('forward', 1), ('forward', 2), ('forward', 1),
                                      ('forward', 4), ('forward', 1), ('forward', 1)])
        self.assertIn('reference a prefill 3', log)
        self.assertEqual(self.settings, dict(threads=3, interop=1, precision='highest'))
        self.assertTrue(self.model.closed)
        self.calls.clear()
        second, layered, log = self.collect('layer-major')
        self.assertEqual(self.calls, [('frozen_text_logits', 3)])
        self.assertIn('reference layer 0 complete', log)
        self.assertEqual((incremental['reference_execution'], layered['reference_execution']),
                         ('incremental_cached', 'layer_major'))
        for receipt in (incremental, layered):
            self.assertEqual((receipt['schema'], receipt['complete'], receipt['native_retired'], receipt['threads'],
                              receipt['reference_arithmetic'], receipt['torch_version']),
                             ('llaminar.deepseek4-frozen-reference.v1', True, True, 3, 'cpu_fp32', 'stand-in'))
            self.assertEqual(receipt['descriptor_sha256'], panel.fingerprint(self.workload))
            self.assertEqual(receipt['original_source'], {str(self.source.resolve()): list(identity(self.source))})
            self.assertEqual(receipt['reference_source_sha256'], panel.fingerprint(ROOT / 'python/reference/deepseek4.py'))
            self.assertEqual(receipt['collector_sha256'], panel.fingerprint(ROOT / 'scripts/ci/deepseek4_frozen_panel.py'))
        for case, a, b in zip(self.authored['cases'], incremental['cases'], layered['cases'], strict=True):
            self.assertEqual(a['rows'], list(panel.coordinates(case, self.VOCABULARY)))
            self.assertEqual((a['rows'], a['sha256'], a['history_id']), (b['rows'], b['sha256'], b['history_id']))
            bank = np.fromfile(a['logits_file'], dtype='<f4').reshape(case['decode_rows'] + 1, self.VOCABULARY)
            prefix = list(case['prompt_ids'])
            for offset in range(case['decode_rows'] + 1):
                np.testing.assert_array_equal(bank[offset], self.row(prefix + case['continuation_ids'][:offset]))
            self.assertEqual(Path(a['logits_file']).read_bytes(), Path(b['logits_file']).read_bytes())
        # The published bank is accepted by the scorer, whatever its label.
        list(panel.banks(layered, self.authored, native=False))

    def test_order_and_threads_are_explicit(self):
        for arguments in (['--threads', '3'], ['--execution', 'layer-major'], ['--execution', 'other', '--threads', '3']):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                panel.main(['collect', str(self.workload), str(self.root / 'never')] + arguments)
        self.assertFalse((self.root / 'never').exists())
        with patch.dict(sys.modules, self.modules()), self.assertRaises(ValueError):
            panel.collect(self.workload, self.root / 'never', 3, 'layer_major')

    def test_bad_rows_and_changed_sources_publish_no_receipt(self):
        faults = {'nonfinite': ('incremental-cached', 'layer-major'), 'vocabulary': ('incremental-cached', 'layer-major'),
                  'dtype': ('incremental-cached',), 'position': ('incremental-cached',), 'short': ('layer-major',)}
        for fault, executions in faults.items():
            for execution in executions:
                self.fault = fault
                output = self.root / f'{fault}-{execution}'
                with self.subTest(fault=fault, execution=execution), patch.dict(sys.modules, self.modules()), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    panel.collect(self.workload, output, 3, execution)
                self.assertFalse((output / 'reference.json').exists())
                self.assertTrue(self.model.closed)
        self.fault = None
        output, _, _ = self.collect('layer-major', 'fresh')
        with patch.dict(sys.modules, self.modules()), self.assertRaises(FileExistsError):
            panel.collect(self.workload, output, 3, 'layer-major')


if __name__ == '__main__':
    unittest.main()
