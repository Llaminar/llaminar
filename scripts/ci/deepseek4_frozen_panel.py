#!/usr/bin/env python3
"""Collect, score and gate the DeepSeek-V4 frozen-history paired KLD panel.

This is a focused paired diagnostic panel. It is not a release panel, grants no
release eligibility and nothing here runs by default.
An authored descriptor freezes prompt and teacher token IDs and their context
groups. A CPU/FP32 exact-GGUF reference bank and two native observations of the
same histories (a control build and a candidate build, one topology at a time)
are scored row by row with the shared complete-vocabulary FP64 metrics.

``collect`` writes the reference bank with the registered PyTorch reference
(``python/reference/deepseek4.py``). The execution order is an explicit choice
and is recorded in the receipt; see ``collect``. The native observations come
from ``llaminar_model_kld_canary`` given the same descriptor as its workload.

``score`` writes one ``llaminar.deepseek4-frozen-score.v1`` receipt per
topology. Every scored row carries the shared complete-vocabulary FP64
observations for both arms and, in addition, per-row probability-mass
diagnostics: the reference mass each arm's top-five change displaced from the
reference top five, the arm mass its top five newly entered, the reference
winning probability, each arm's probability at that winner, and the paired
deltas of these quantities. None of them feeds a check. Before scoring, a
native observation must carry one byte-equal reset record per authored history
(``reset_cases``); missing, misaligned or corrupt reset rows are rejected.
``gate`` applies the
authored paired policy
(``deepseek4_fixed_k_paired_gate.json``) to the receipts of every required
topology and prints the verdict; it exits nonzero when any check fails.

Ownership: this module owns the row coordinates, receipt validation and the
paired checks. It owns no numeric limit (the policy file does), no metric
(``full_vocabulary_metrics`` does), no prompt weighting
(``release_accuracy_panels.summarize`` does) and no reference arithmetic
(``python/reference/deepseek4.py`` does). The probability-mass diagnostics
above are panel-owned side observations computed with the shared collector's
normalization and tie order; they never alter an arm's metric block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from full_vocabulary_metrics import full_vocabulary_metrics, top_five_mass_displacement
from model_kld_corpus import identity, unchanged
from production_artifacts import write_json
from release_accuracy_panels import summarize

ROOT = Path(__file__).resolve().parents[2]
GATE_SCHEMA = 'llaminar.deepseek4.fixed-k-paired-gate.v1'
SCORE_SCHEMA = 'llaminar.deepseek4-frozen-score.v1'
## Command-line execution order -> label written to the reference receipt.
EXECUTIONS = {'incremental-cached': 'incremental_cached', 'layer-major': 'layer_major'}


def descriptor(path):
    """Load the authored frozen-history descriptor and reject malformed cases."""
    value = json.loads(path.read_text())
    if value['schema'] != 'llaminar.deepseek4-frozen-history.v1' or value['vocabulary'] < 5:
        raise ValueError('invalid DeepSeek-V4 frozen history descriptor')
    names, prompts = set(), set()
    for case in value['cases']:
        name, prompt, continuation = case['id'], case['prompt_ids'], case['continuation_ids']
        if (not name or not name.isascii() or not all(c.isalnum() or c in '-_' for c in name) or
                name in names or not prompt or tuple(prompt) in prompts or not case['context_group'] or
                type(case['decode_rows']) is not int or not 1 <= case['decode_rows'] <= 256 or
                len(continuation) != case['decode_rows'] + 1 or any(
                    type(t) is not int or not 0 <= t < value['vocabulary'] for t in prompt + continuation)):
            raise ValueError(f'invalid or duplicate frozen history: {name}')
        names.add(name)
        prompts.add(tuple(prompt))
    if len(names) < 3:
        raise ValueError('at least three distinct frozen histories are required')
    return value


def fingerprint(path):
    """SHA-256 of one small descriptor or logit bank."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinates(case, vocabulary):
    """Yield the prefill row and every teacher-forced decode row of one history."""
    for offset in range(-1, case['decode_rows']):
        decode = offset >= 0
        yield dict(history_id=case['id'], context_group=case['context_group'],
                   row_id=case['id'] + (f':decode:{offset}' if decode else ':prefill'),
                   phase='decode' if decode else 'prefill', decode_offset=offset if decode else None,
                   consumed_tokens=len(case['prompt_ids']) + offset + 1,
                   input_token=case['continuation_ids'][offset] if decode else None,
                   vocabulary=vocabulary)


def collect(workload, output, threads, execution):
    """Collect the CPU/FP32 exact-GGUF reference bank of every frozen history.

    Both orders read the original GGUF through streamed weights, keep one
    independent cached history per case and use teacher-forced decode inputs.

    ``incremental-cached`` runs each history to completion in turn: one prefill
    forward, then one forward per teacher token. Every forward call reads the
    weights again, so the cost grows with the number of rows.

    ``layer-major`` advances all histories through one layer before the next
    (``DeepSeekV4Reference.frozen_text_logits``), so the weights are read once.
    It is a diagnostic order. Its bytes equal ``incremental-cached`` on the
    synthetic BF16+MXFP4 model; on a real checkpoint that equality has only
    been checked as far as the provenance record states. Do not describe a
    ``layer_major`` bank as the canonical incremental reference.

    Args:
        workload: authored frozen-history descriptor naming the model GGUF.
        output: fresh directory; one ``<history>.f32`` bank per case and
            ``reference.json`` are written there.
        threads: PyTorch intra-op threads. Recorded in the receipt.
        execution: key of ``EXECUTIONS``. Recorded in the receipt as executed.
    Raises:
        ValueError: descriptor/model mismatch, incomplete or nonfinite logits,
            a cache that advanced the wrong row, or model files that changed.
    """
    import torch
    sys.path.insert(0, str(ROOT / 'python'))
    from reference.deepseek4 import DeepSeekV4Reference

    if execution not in EXECUTIONS:
        raise ValueError('unknown reference execution order: ' + str(execution))
    authored = descriptor(workload)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    output.mkdir()
    model = DeepSeekV4Reference(authored['model'], stream_weights=True)
    receipts = []
    try:
        source = model._stream.parser
        models = [source.file_path, *(member.file_path for member in source._split_parsers)]
        pins = {str(path.resolve(strict=True)): identity(path) for path in models}
        if model.cfg.vocab_size != authored['vocabulary']:
            raise ValueError('reference vocabulary does not match the authored model')
        if execution == 'incremental-cached':
            with torch.inference_mode():
                for case in authored['cases']:
                    print(f"reference {case['id']} prefill {len(case['prompt_ids'])}", flush=True)
                    state = model.new_text_history()
                    path = (output / (case['id'] + '.f32')).resolve()
                    with path.open('wb') as bank:
                        tensor = model.forward(case['prompt_ids'], history=state)[-1]
                        for row in coordinates(case, model.cfg.vocab_size):
                            if row['input_token'] is not None:
                                tensor = model.forward([row['input_token']], history=state)[-1]
                            if tensor.dtype != torch.float32 or tensor.numel() != model.cfg.vocab_size or not tensor.isfinite().all():
                                raise ValueError('incomplete or nonfinite reference logits')
                            if state.position != row['consumed_tokens']:
                                raise ValueError('reference cache advanced the wrong frozen row')
                            tensor.numpy().astype('<f4', copy=False).tofile(bank)
                    receipts.append(dict(history_id=case['id'], logits_file=str(path), sha256=fingerprint(path),
                                         rows=list(coordinates(case, model.cfg.vocab_size))))
                    unchanged(pins)
                    print(f"reference {case['id']} complete", flush=True)
        else:
            histories = [(case['prompt_ids'], case['continuation_ids'][:case['decode_rows']]) for case in authored['cases']]
            with torch.inference_mode():
                logits = model.frozen_text_logits(histories, lambda layer: print(f'reference layer {layer} complete', flush=True))
            for case, values in zip(authored['cases'], logits, strict=True):
                path = (output / (case['id'] + '.f32')).resolve()
                rows = list(coordinates(case, model.cfg.vocab_size))
                if values.dtype != torch.float32 or list(values.shape) != [len(rows), model.cfg.vocab_size] or not values.isfinite().all():
                    raise ValueError('incomplete or nonfinite reference logits')
                with path.open('wb') as bank:
                    values.numpy().astype('<f4', copy=False).tofile(bank)
                receipts.append(dict(history_id=case['id'], logits_file=str(path), sha256=fingerprint(path), rows=rows))
                unchanged(pins)
                print(f"reference {case['id']} complete", flush=True)
    finally:
        model.close()
    unchanged(pins)
    write_json(output / 'reference.json', dict(schema='llaminar.deepseek4-frozen-reference.v1', complete=True,
        reference_arithmetic='cpu_fp32', reference_execution=EXECUTIONS[execution], native_retired=True,
        descriptor_sha256=fingerprint(workload), original_source=pins, torch_version=str(torch.__version__),
        threads=threads, reference_source_sha256=fingerprint(ROOT / 'python/reference/deepseek4.py'),
        collector_sha256=fingerprint(Path(__file__).resolve()), cases=receipts))


def banks(receipt, authored, *, native):
    """Yield (coordinates, FP32 rows) per history after validating one bank receipt.

    A native observation must have retired cleanly and reproduced every logit
    byte after reset, with one reset record per authored history (the legacy
    first-case-only evidence is no longer accepted). A reference bank must
    still match its recorded SHA-256.
    """
    import numpy as np
    schema = 'llaminar.deepseek4-frozen-observation.v1' if native else 'llaminar.deepseek4-frozen-reference.v1'
    if receipt['schema'] != schema or receipt['complete'] is not True or receipt['native_retired'] is not True:
        raise ValueError('incomplete frozen bank receipt')
    if native and receipt['reset_byte_equal'] is not True:
        raise ValueError('native reset replay did not reproduce all logits')
    if len(receipt['cases']) != len(authored['cases']):
        raise ValueError('incomplete frozen case list')
    resets = _reset_records(receipt) if native else None
    for case, bank in zip(authored['cases'], receipt['cases'], strict=True):
        coords = list(coordinates(case, authored['vocabulary']))
        if coords != bank['rows'] or case['id'] != bank['history_id']:
            raise ValueError('missing, extra, or misaligned frozen rows')
        path = Path(bank['logits_file'])
        if path.stat().st_size != len(coords) * authored['vocabulary'] * 4 or (
                not native and fingerprint(path) != bank['sha256']):
            raise ValueError('malformed or changed full-vocabulary bank')
        if native:
            _require_reset_bank(resets[case['id']], path, coords, authored['vocabulary'])
        yield coords, np.fromfile(path, dtype='<f4').reshape(len(coords), authored['vocabulary'])


def _reset_records(receipt):
    """Require one complete reset record per case, in case order."""
    if not isinstance(receipt.get('reset_cases'), list):
        raise ValueError('native reset evidence is missing its per-history reset rows')
    records = receipt['reset_cases']
    if len(records) != len(receipt['cases']):
        raise ValueError('native reset evidence row count differs from the frozen cases')
    ordered = {}
    for record, case in zip(records, receipt['cases'], strict=True):
        if not isinstance(record, dict) or record.get('history_id') != case['history_id']:
            raise ValueError('missing, extra, or misaligned reset rows')
        if record.get('byte_equal') is not True:
            raise ValueError('reset row did not reproduce original logits bytes')
        ordered[case['history_id']] = record
    return ordered


def _require_reset_bank(record, original, coords, vocabulary):
    """Require one history's reset rows to exist, differ from, and reproduce its original bytes."""
    if not isinstance(record, dict) or record.get('rows') != coords or \
            not isinstance(record.get('logits_file'), str):
        raise ValueError('missing, extra, or misaligned reset rows')
    path = Path(record['logits_file'])
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ValueError('missing reset logits bank') from error
    if size != len(coords) * vocabulary * 4:
        raise ValueError('malformed or changed reset bank')
    # A reset record must be a genuinely separate observation. The same path,
    # a symlink or a hardlink to the original bank would trivially "reproduce"
    # its bytes without replaying anything, so it cannot certify reset.
    try:
        if os.path.samefile(original, path):
            raise ValueError('reset logits bank aliases the original observation')
    except OSError as error:
        raise ValueError('missing reset logits bank') from error
    with original.open('rb') as before, path.open('rb') as after:
        while True:
            left, right = before.read(1 << 20), after.read(1 << 20)
            if left != right:
                raise ValueError('reset row did not reproduce original logits bytes')
            if not left:
                return


def uncalibrated_summary(rows):
    """Prompt-balanced group means from the release panel's own ``summarize``.

    The paired panel has no absolute per-row KL limit. ``summarize`` is used
    unchanged: every row carries an infinite limit, and the constant ``passed``
    field that follows from it is dropped, so no absolute verdict is published.
    """
    return [{key: value for key, value in item.items() if key != 'passed'}
            for item in summarize([dict(row, maximum_kl=math.inf) for row in rows])]


def score(workload, reference, control, candidate, topology, output):
    """Score control and candidate observations of one topology against the reference.

    Each paired row carries the shared arm metric blocks plus the
    panel-owned probability-mass diagnostics: per-arm reference top-five mass
    displaced and top-five mass entered (computed by the shared collector), and
    the paired deltas of those masses and of each arm's probability at the
    reference winner. Arm metric blocks are the shared schema exactly; no check
    below reads the new fields, so old receipts never acquire them.

    Args:
        workload: authored frozen-history descriptor.
        reference: ``llaminar.deepseek4-frozen-reference.v1`` receipt.
        control, candidate: ``llaminar.deepseek4-frozen-observation.v1`` receipts.
        topology: label recorded in the receipt and matched by the gate policy.
        output: receipt path to write.
    Raises:
        ValueError: any receipt is incomplete, misaligned or changed, or the
            model files pinned by the reference are no longer the same files.
    """
    authored = descriptor(workload)
    reference, control, candidate = [json.loads(p.read_text()) for p in (reference, control, candidate)]
    if reference['descriptor_sha256'] != fingerprint(workload):
        raise ValueError('reference descriptor differs from the frozen input')
    unchanged({path: tuple(pin) for path, pin in reference['original_source'].items()})
    rows = []
    paired = []
    for ((coords, p), (_, b), (_, c)) in zip(banks(reference, authored, native=False),
            banks(control, authored, native=True), banks(candidate, authored, native=True), strict=True):
        for row, original, baseline, changed in zip(coords, p, b, c, strict=True):
            metrics = {arm: full_vocabulary_metrics(original, values, vocabulary=row['vocabulary'])
                       for arm, values in [('control', baseline), ('candidate', changed)]}
            displaced = {arm: top_five_mass_displacement(original, values, vocabulary=row['vocabulary'])
                         for arm, values in [('control', baseline), ('candidate', changed)]}
            context = dict(model='deepseek4', history=row['history_id'], context_group=row['context_group'],
                           phase=row['phase'], decode_offset=row['decode_offset'])
            for arm, values in metrics.items():
                rows.append(dict(context, case=f'{topology}/{arm}', **values))
            # Probability-mass diagnostics are side observations only: no check reads
            # them, and the arm metric blocks above stay exactly the shared schema.
            # The reference winning probability is one row-level value; each arm's
            # probability at that winner already flows in its own metric block.
            entry = dict(row, **metrics,
                         paired_kl_nats=metrics['candidate']['kl_nats'] - metrics['control']['kl_nats'])
            for arm, values in displaced.items():
                entry[f'{arm}_reference_top5_mass_displaced'] = values['reference_top5_mass_displaced']
                entry[f'{arm}_top5_mass_entered'] = values['candidate_top5_mass_entered']
            entry['paired_reference_top5_mass_displaced'] = (entry['candidate_reference_top5_mass_displaced']
                                                             - entry['control_reference_top5_mass_displaced'])
            entry['paired_top5_mass_entered'] = (entry['candidate_top5_mass_entered']
                                                 - entry['control_top5_mass_entered'])
            entry['paired_candidate_probability_at_reference_top1'] = (
                metrics['candidate']['candidate_probability_at_reference_top1']
                - metrics['control']['candidate_probability_at_reference_top1'])
            paired.append(entry)
    write_json(output, dict(schema=SCORE_SCHEMA, topology=topology,
        calibration='uncalibrated', descriptor_sha256=fingerprint(workload), rows=paired,
        summary=uncalibrated_summary(rows)))


def gate(policy, scores):
    """Apply the authored paired policy to the score receipts of every required topology.

    Per scored row: the KL increase and the total-variation increase of the
    candidate over the control. Per summary group (context group, phase and
    decode offset, including the pooled ``all`` offset): the increase of the
    prompt-balanced mean KL and the decrease of mean top-five overlap and mean
    top-one agreement. A check passes when its observed change does not exceed
    the policy limit. Checks keep receipt order, so the printed verdict is
    reproducible byte for byte.

    Raises:
        ValueError: wrong policy or receipt schema, a missing, extra or repeated
            topology, receipts of different descriptors, or summaries whose
            control and candidate arms do not pair exactly.
    """
    if policy['schema'] != GATE_SCHEMA:
        raise ValueError('wrong policy identity')
    if (sorted(s['topology'] for s in scores) != sorted(policy['required_topologies']) or
            len({s['descriptor_sha256'] for s in scores}) != 1 or
            any(s['schema'] != SCORE_SCHEMA for s in scores)):
        raise ValueError('exact required topology/descriptor inventory not covered')
    checks = _checks(policy, scores)
    return dict(schema=policy['schema'], passed=bool(checks) and all(c['passed'] for c in checks), checks=checks)


def _checks(policy, scores):
    """Use identical arithmetic for diagnostics and the complete paired gate."""
    checks = []
    for s in scores:
        topology = s['topology']

        def add(identity, observed, limit):
            checks.append(dict(topology=topology, identity=identity, observed=observed, limit=limit,
                               passed=observed <= limit))
        # Dropping both arms of a decode offset leaves a paired but incomplete
        # summary. Reconstruct the expected groups from the observed histories.
        expected = set()
        for r in s['rows']:
            offset = '-1' if r['phase'] == 'prefill' else str(r['decode_offset'])
            expected.add((r['context_group'], r['phase'], offset))
            if r['phase'] == 'decode':
                expected.add((r['context_group'], 'decode', 'all'))
            add(r['row_id'] + '/kl_increase', r['paired_kl_nats'], policy['maximum_row_kl_increase_nats'])
            add(r['row_id'] + '/tv_increase', r['candidate']['total_variation'] - r['control']['total_variation'],
                policy['maximum_row_total_variation_increase'])
        paired = {}
        for v in s['summary']:
            arm = v['case'].split('/')[-1]
            key = (v['context_group'], v['phase'], v['decode_offset'])
            if arm in paired.setdefault(key, {}):
                raise ValueError(f'duplicate summary row: {key}/{arm}')
            paired[key][arm] = v
        if set(paired) != expected:
            raise ValueError('summary groups do not cover the observed offsets exactly')
        for key, pairs in paired.items():
            if set(pairs) != {'candidate', 'control'}:
                raise ValueError(f'unpaired summary group: {key}')
            c, b = pairs['candidate'], pairs['control']
            if c['prompts'] != b['prompts']:
                raise ValueError(f'changed prompt weighting: {key}')
            prefix = '/'.join(key)
            add(prefix + '/mean_kl_increase', c['mean_kl_nats'] - b['mean_kl_nats'],
                policy['maximum_group_mean_kl_increase_nats'])
            add(prefix + '/mean_top5_decrease', b['mean_top5_overlap'] - c['mean_top5_overlap'],
                policy['maximum_group_mean_top5_overlap_decrease'])
            add(prefix + '/mean_top1_decrease', b['mean_top1_same'] - c['mean_top1_same'],
                policy['maximum_group_mean_top1_agreement_decrease'])
    return checks


def diagnose(policy, score):
    """Report one topology's violations without issuing a qualification verdict."""
    if (policy['schema'] != GATE_SCHEMA or score['schema'] != SCORE_SCHEMA or
            score['topology'] not in policy['required_topologies'] or not score['rows']):
        raise ValueError('expected a nonempty score for a required topology')
    checks = _checks(policy, [score])
    return dict(schema='llaminar.deepseek4.paired-diagnostic.v1', topology=score['topology'],
                descriptor_sha256=score['descriptor_sha256'], check_count=len(checks),
                violations=[c for c in checks if not c['passed']],
                missing_topologies=sorted(set(policy['required_topologies']) - {score['topology']}))


def verdict_text(verdict):
    """Serialize a verdict exactly as ``gate`` prints it."""
    return json.dumps(verdict, indent=2) + '\n'


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest='command', required=True)
    ref = commands.add_parser('collect', help='collect the CPU/FP32 reference bank (diagnostic; never run by default)')
    ref.add_argument('workload', type=Path)
    ref.add_argument('output', type=Path)
    ref.add_argument('--execution', choices=sorted(EXECUTIONS), required=True)
    ref.add_argument('--threads', type=int, required=True)
    run = commands.add_parser('score', help='score one topology against the reference bank')
    for name in ('workload', 'reference', 'control', 'candidate'):
        run.add_argument(name, type=Path)
    run.add_argument('topology')
    run.add_argument('output', type=Path)
    diagnostic = commands.add_parser('diagnose', help='report single-topology violations, not certification')
    diagnostic.add_argument('policy', type=Path)
    diagnostic.add_argument('score', type=Path)
    decide = commands.add_parser('gate', help='apply the paired policy to all required topologies')
    decide.add_argument('policy', type=Path)
    decide.add_argument('scores', type=Path, nargs='+')
    args = cli.parse_args(argv)
    if args.command == 'collect':
        collect(args.workload, args.output, args.threads, args.execution)
        return 0
    if args.command == 'score':
        score(args.workload, args.reference, args.control, args.candidate, args.topology, args.output)
        return 0
    if args.command == 'diagnose':
        report = diagnose(json.loads(args.policy.read_text()), json.loads(args.score.read_text()))
        print(json.dumps(report, indent=2))
        return 1 if report['violations'] else 0
    verdict = gate(json.loads(args.policy.read_text()), [json.loads(p.read_text()) for p in args.scores])
    print(verdict_text(verdict), end='')
    return 0 if verdict['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
