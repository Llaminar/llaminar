#!/usr/bin/env python3
"""Score and gate the DeepSeek-V4 frozen-history paired KLD panel.

This is a focused paired numerical panel, not a release-eligibility matrix.
An authored descriptor freezes prompt and teacher token IDs and their context
groups. A CPU/FP32 exact-GGUF reference bank and two native observations of the
same histories (a control build and a candidate build, one topology at a time)
are scored row by row with the shared complete-vocabulary FP64 metrics.

``score`` writes one ``llaminar.deepseek4-frozen-score.v1`` receipt per
topology. ``gate`` applies the authored paired policy
(``deepseek4_fixed_k_paired_gate.json``) to the receipts of every required
topology and prints the verdict; it exits nonzero when any check fails.

Ownership: this module owns the row coordinates, receipt validation and the
paired checks. It owns no numeric limit (the policy file does), no metric
(``full_vocabulary_metrics`` does) and no prompt weighting
(``release_accuracy_panels.summarize`` does). It does not collect the
reference bank or run the native observer; see the accuracy-panel reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from full_vocabulary_metrics import full_vocabulary_metrics
from model_kld_corpus import unchanged
from production_artifacts import write_json
from release_accuracy_panels import summarize

GATE_SCHEMA = 'llaminar.deepseek4.fixed-k-paired-gate.v1'
SCORE_SCHEMA = 'llaminar.deepseek4-frozen-score.v1'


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


def banks(receipt, authored, *, native):
    """Yield (coordinates, FP32 rows) per history after validating one bank receipt.

    A native observation must have retired cleanly and reproduced every logit
    byte after reset. A reference bank must still match its recorded SHA-256.
    """
    import numpy as np
    schema = 'llaminar.deepseek4-frozen-observation.v1' if native else 'llaminar.deepseek4-frozen-reference.v1'
    if receipt['schema'] != schema or receipt['complete'] is not True or receipt['native_retired'] is not True:
        raise ValueError('incomplete frozen bank receipt')
    if native and receipt['reset_byte_equal'] is not True:
        raise ValueError('native reset replay did not reproduce all logits')
    if len(receipt['cases']) != len(authored['cases']):
        raise ValueError('incomplete frozen case list')
    for case, bank in zip(authored['cases'], receipt['cases'], strict=True):
        coords = list(coordinates(case, authored['vocabulary']))
        if coords != bank['rows'] or case['id'] != bank['history_id']:
            raise ValueError('missing, extra, or misaligned frozen rows')
        path = Path(bank['logits_file'])
        if path.stat().st_size != len(coords) * authored['vocabulary'] * 4 or (
                not native and fingerprint(path) != bank['sha256']):
            raise ValueError('malformed or changed full-vocabulary bank')
        yield coords, np.fromfile(path, dtype='<f4').reshape(len(coords), authored['vocabulary'])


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
            context = dict(model='deepseek4', history=row['history_id'], context_group=row['context_group'],
                           phase=row['phase'], decode_offset=row['decode_offset'])
            for arm, values in metrics.items():
                rows.append(dict(context, case=f'{topology}/{arm}', **values))
            paired.append(dict(row, **metrics, paired_kl_nats=metrics['candidate']['kl_nats'] - metrics['control']['kl_nats']))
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
    checks = []
    for s in scores:
        topology = s['topology']

        def add(identity, observed, limit):
            checks.append(dict(topology=topology, identity=identity, observed=observed, limit=limit,
                               passed=observed <= limit))
        for r in s['rows']:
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
    return dict(schema=policy['schema'], passed=bool(checks) and all(c['passed'] for c in checks), checks=checks)


def verdict_text(verdict):
    """Serialize a verdict exactly as ``gate`` prints it."""
    return json.dumps(verdict, indent=2) + '\n'


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest='command', required=True)
    run = commands.add_parser('score', help='score one topology against the reference bank')
    for name in ('workload', 'reference', 'control', 'candidate'):
        run.add_argument(name, type=Path)
    run.add_argument('topology')
    run.add_argument('output', type=Path)
    decide = commands.add_parser('gate', help='apply the paired policy to all required topologies')
    decide.add_argument('policy', type=Path)
    decide.add_argument('scores', type=Path, nargs='+')
    args = cli.parse_args(argv)
    if args.command == 'score':
        score(args.workload, args.reference, args.control, args.candidate, args.topology, args.output)
        return 0
    verdict = gate(json.loads(args.policy.read_text()), [json.loads(p.read_text()) for p in args.scores])
    print(verdict_text(verdict), end='')
    return 0 if verdict['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
