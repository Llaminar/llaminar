#!/usr/bin/env python3
"""Drive and verify the DeepSeek-V4 prefill chunk-invariance diagnostic.

This is an opt-in diagnostic. It is not a release gate, nothing runs it by
default, and it grants no release eligibility.

The same admitted production runner observes one fixed cold prompt whose
encoded length exceeds 4096 actual token IDs under each explicit
``--prefill-max-bucket-size`` (512, 1024, 4096). The native observer
(``llaminar.deepseek4-chunk-invariance.v1`` inside ``llaminar_model_kld_canary``)
records one full-vocabulary FP32 bank per run and verifies the actual submitted
chunk geometry (PerfStats ``prefill_graph_phase`` replay words) against the
production retained-family planner.

``run`` invokes the observer once per chunk size with identical engine policy
except the chunk cap and records one arm per bucket. ``verify`` requires every
arm to be complete with verified geometry, then byte-compares the complete
full-vocabulary banks. If the rows differ, it reports the first differing row
(role and consumed-token position) and the first differing word (vocabulary
index) with both float bit patterns. If a requested chunk cap was not admitted,
``verify`` reports the actual admitted maximum instead of pretending the run
executed at the requested size. When no requested arm is complete, ``verify``
returns a verdict with ``identical`` null, a top-level ``reason`` of
"no complete arm", every requested arm in ``rejected_arms`` with its original
per-arm reason, and the gate exits 5.

Ownership: this module owns receipt validation and the byte comparison. It owns
no arithmetic, no graph plan (the observer's production planner does) and no
tokenization (the production tokenizer does).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OBSERVER_SCHEMA = 'llaminar.deepseek4-chunk-invariance-observation.v1'
GEOMETRY_SCHEMA = 'llaminar.model-kld-chunk-geometry.v1'
CHUNK_SIZES = (512, 1024, 4096)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def descriptor(path) -> dict:
    """Load an authored chunk-invariance descriptor and reject malformed cases."""
    value = json.loads(Path(path).read_text())
    if value['schema'] != 'llaminar.deepseek4-chunk-invariance.v1' or value['vocabulary'] < 5:
        raise ValueError('invalid chunk-invariance descriptor')
    case = value['case']
    if (not case['id'] or not all(c.isalnum() or c in '-_' for c in case['id']) or
            not case['context_group'] or not case['prompt_text'] or not case['continue_text'] or
            type(case['decode_rows']) is not int or not 1 <= case['decode_rows'] <= 64 or
            type(value['prefill_max_bucket_size']) is not int or
            value['prefill_max_bucket_size'] not in CHUNK_SIZES):
        raise ValueError('invalid or incomplete chunk-invariance case')
    # Segment rows are authored per arm by run_one; the descriptor must not pin them.
    segment = value.get('overlay_segment_rows')
    if segment is not None and (type(segment) is not int or segment <= 0):
        raise ValueError('invalid overlay segment rows')
    boundary = value.get('boundary_snapshots')
    if boundary is not None:
        if (type(boundary) is not dict or 'keys' not in boundary or 'logical_row' not in boundary or
                type(boundary['logical_row']) is not int or boundary['logical_row'] < 0 or
                type(boundary['keys']) is not list or not boundary['keys'] or
                any(type(key) is not str or not key for key in boundary['keys'])):
            raise ValueError('invalid boundary_snapshots declaration')
    return value


def run_one(binary: Path, descriptor_value: dict, output: Path, bucket: int, engine_args,
            launcher='') -> int:
    """Run one arm with the explicit chunk cap and return the observer exit code.

    The observer owns its ``output`` directory (fresh-directory contract), so
    this helper keeps its own artifacts in ``output.parent``. ``launcher`` is an
    optional token prefix (e.g. container launch) that may contain ``{output}``
    and ``{perf}`` placeholders, substituted per arm so the PerfStats
    enablement env reaches the actual observer process.
    """
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    arm_workload = dict(descriptor_value)
    arm_workload['prefill_max_bucket_size'] = bucket
    arm_workload['overlay_segment_rows'] = bucket
    workload = parent / f'workload-bucket-{bucket}.json'
    workload.write_text(json.dumps(arm_workload, indent=2) + '\n')
    perf_path = str(output / 'perf.json')
    env = dict(os.environ)
    env['LLAMINAR_PERF_STATS_JSON'] = perf_path
    if launcher:
        launcher_args = [arg.format(output=str(output), perf=perf_path)
                         for arg in shlex.split(launcher)]
    else:
        launcher_args = []
    command = launcher_args + [str(binary), '--workload', str(workload), '--output', str(output), '--']
    command.extend(str(arg) for arg in engine_args)
    command.extend(['--prefill-max-bucket-size', str(bucket)])
    command.extend(['--moe-overlay-prefill-segment-rows', str(bucket)])
    log = parent / f'bucket-{bucket}.log'
    with log.open('wb') as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(f"arm bucket={bucket} exit={result.returncode}", flush=True)
    if result.returncode != 0:
        (parent / f'bucket-{bucket}.tail.txt').write_bytes(log.read_bytes()[-4096:])
    return result.returncode


def receipt(output: Path) -> dict:
    logits = output / 'logits.json'
    if not logits.exists():
        raise ValueError(f'no observer receipt in {output}')
    value = json.loads(logits.read_text())
    if value['schema'] != OBSERVER_SCHEMA or value.get('complete') is not True or \
            value.get('native_retired') is not True:
        raise ValueError('incomplete chunk-invariance observation receipt')
    return value


def bank_rows(receipt_value: dict, output: Path):
    """Yield (row metadata, full-vocabulary FP32 bytes) after validating one bank."""
    case = receipt_value['case']
    path = Path(case['logits_file'])
    rows = case['rows']
    vocabulary = rows[0]['vocabulary']
    expected = len(rows) * vocabulary * 4
    if path.stat().st_size != expected:
        raise ValueError('malformed or incomplete full-vocabulary bank')
    data = path.read_bytes()
    stride = vocabulary * 4
    for row, offset in zip(rows, range(0, expected, stride)):
        yield row, data[offset:offset + stride]


def boundary_row_index(boundary_record: dict, geometry: dict) -> tuple:
    """Map the declared logical row into one captured boundary bank.

    Returns ``(row_index, mapping)`` where ``mapping`` is one of
    ``authored``, ``logical``, ``physical``, ``terminal``, ``prompt_wide`` or
    ``unresolved``. ``unresolved`` means no frozen provenance was available
    and the captured shape matched neither the prompt-wide row count nor the
    final chunk's logical/physical rows, so no row may be selected without
    guessing.
    """
    rows = int(boundary_record['rows'])
    requested = boundary_record['requested_logical_row']
    final_chunk = geometry['chunks'][-1]
    logical = int(final_chunk['logical_rows'])
    physical = int(final_chunk['physical_rows'])
    prompt_wide = sum(int(chunk['logical_rows']) for chunk in geometry['chunks'])
    authored = boundary_record.get('authored_token_rows')
    if authored:
        requests = authored.get('requests', [])
        if len(requests) == 1:
            record = requests[0]
            prefix_rows = int(record.get('prefix_rows', 0))
            if 0 <= requested - prefix_rows < rows:
                return requested - prefix_rows, 'authored'
    # A prompt-wide publication is the whole-request bank: the boundary row is
    # its declared logical coordinate directly.
    if rows == prompt_wide:
        if 0 <= requested < rows:
            return requested, 'prompt_wide'
    if rows == logical:
        index = logical - 1
        if int(final_chunk['token_offset']) + index == requested:
            return index, 'logical'
    if rows == physical:
        index = logical - 1
        if int(final_chunk['token_offset']) + index == requested:
            return index, 'physical'
    if rows == 1:
        return 0, 'terminal'
    return -1, 'unresolved'


def first_byte_difference(a: bytes, b: bytes) -> int:
    """Return the byte offset of the first differing byte, or -1 when identical."""
    if len(a) != len(b):
        raise ValueError('rows have different word counts')
    for offset in range(len(a)):
        if a[offset] != b[offset]:
            return offset
    return -1


def scheduler_receipt(output: Path) -> dict:
    """Read the overlay prefill schedule contract recorded by the observer process."""
    perf = output / 'perf.json'
    if not perf.exists():
        raise ValueError(f'arm {output} has no PerfStats receipt')
    value = json.loads(perf.read_text())
    found = None
    for record in value.get('records', []):
        if record.get('name') != 'moe_overlay_prefill_schedule_contract_rows':
            continue
        tags = record.get('tags', {})
        found = {'requested_segment_rows': int(tags.get('requested_segment_rows', 0)),
                 'local_graph_capacity': int(tags.get('local_graph_capacity', 0)),
                 'bucket_count': int(tags.get('bucket_count', 0)),
                 'authority': tags.get('authority', '')}
    if found is None or found['requested_segment_rows'] <= 0 or found['local_graph_capacity'] <= 0:
        raise ValueError('arm schedule contract receipt is missing or malformed')
    return found


def verify(arms: list[tuple[int, Path]], boundary_keys: list | None = None,
           chunk_sizes=CHUNK_SIZES, r8_banks=None, r8_change_expected=False) -> dict:
    """Compare complete arms and record any arm without a receipt as rejected.

    Every requested arm is reported. An arm whose observer exited before
    publishing (admission or materialization refusal) is recorded in
    ``rejected_arms`` with its exit evidence and is never compared as if it
    submitted a geometry. Only complete arms participate in byte comparison
    over genuinely distinct submitted geometries.
    """
    if sorted(bucket for bucket, _ in arms) != sorted(chunk_sizes):
        raise ValueError(f'chunk invariance requires exactly the {sorted(chunk_sizes)} arms')
    observed = {}
    rows_by_arm = {}
    banks_by_arm = {}
    byte_hashes = {}
    rejected = []
    complete_arms = []
    for bucket, output in arms:
        failure_receipt = None
        if (output / 'logits.json').exists():
            try:
                value = receipt(output)
            except (KeyError, ValueError) as error:
                # The canary publishes its failure receipt into an existing
                # arm directory: record it as rejection evidence, not as a
                # completed observation.
                failure_receipt = json.loads((output / 'logits.json').read_text())
                value = None
                if failure_receipt.get('error'):
                    error = ValueError(str(failure_receipt['error']))
                rejected.append({'arm': bucket, 'reason': str(error),
                                 'failure_receipt': str(output / 'logits.json'),
                                 'log': str(output.parent / f'bucket-{bucket}.log')})
                continue
        else:
            tail = output.parent / f'bucket-{bucket}.tail.txt'
            rejected.append({'arm': bucket, 'reason': 'observer did not publish a receipt',
                             'exit_evidence': str(tail) if tail.exists() else None,
                             'log': str(output.parent / f'bucket-{bucket}.log')})
            continue
        complete_arms.append((bucket, output))
        geometry = value['chunk_geometry']
        if geometry['schema'] != GEOMETRY_SCHEMA or geometry.get('geometry_verified') is not True:
            raise ValueError(f'arm bucket={bucket} lacks verified geometry')
        if len(value['prompt_ids']) <= 4096:
            raise ValueError(f'arm bucket={bucket} prompt is not longer than 4096 actual IDs')
        if value['requested_max_bucket'] != bucket or value['requested_overlay_segment_rows'] != bucket:
            raise ValueError(f'arm bucket={bucket} receipt does not record the authored arm cap')
        # Record what the config and the overlay scheduler actually admitted.
        config = value['actual_config']['configuration']
        if config['prefill_max_bucket_size'] != bucket:
            raise ValueError(f'arm bucket={bucket} actual_config prefill cap differs')
        if config['moe_routed_prefill']['overlay_segment_rows'] != bucket:
            raise ValueError(f'arm bucket={bucket} actual_config overlay segment rows differ')
        schedule = scheduler_receipt(output)
        if schedule['requested_segment_rows'] != schedule['local_graph_capacity']:
            raise ValueError(f'arm bucket={bucket} scheduler receipt disagrees with itself')
        if schedule['requested_segment_rows'] != bucket:
            raise ValueError(f'arm bucket={bucket} scheduler receipt did not keep the authored segment rows')
        observed[bucket] = geometry
        observed[bucket]['scheduler'] = schedule
        records = list(bank_rows(value, output))
        rows_by_arm[bucket] = [row for row, _ in records]
        banks_by_arm[bucket] = [payload for _, payload in records]
        byte_hashes[bucket] = sha256(b''.join(banks_by_arm[bucket]))
    if not complete_arms:
        # Every requested arm failed to publish a complete observation: no pair
        # may be compared and no prompt-ID claim can be made. Record each arm's
        # rejection verbatim (the per-arm reason as recorded) and let the gate
        # fail with a distinct exit status instead of misleadingly reporting a
        # prompt-ID mismatch between zero complete arms.
        return {'schema': 'llaminar.deepseek4-chunk-invariance-result.v1',
                'identical': None, 'reason': 'no complete arm',
                'requested_chunk_sizes': list(chunk_sizes),
                'rejected_arms': rejected, 'arms': {}}
    prompt_hashes = {bucket: receipt(output)['prompt_ids_sha256'] for bucket, output in complete_arms}
    if len(set(prompt_hashes.values())) != 1:
        raise ValueError('chunk-invariance arms used different prompt token IDs')
    reference = rows_by_arm[min(rows_by_arm)]
    for bucket in sorted(set(rows_by_arm) - {min(rows_by_arm)}):
        current = rows_by_arm[bucket]
        if len(current) != len(reference):
            raise ValueError('chunk-invariance arms produced different row inventories')
        for left, right in zip(reference, current):
            if (left['row_id'], left['consumed_tokens'], left['vocabulary']) != \
                    (right['row_id'], right['consumed_tokens'], right['vocabulary']):
                raise ValueError('chunk-invariance arms changed row coordinates')
    verdict = {'schema': 'llaminar.deepseek4-chunk-invariance-result.v1', 'identical': True,
               'prompt_ids_sha256': next(iter(prompt_hashes.values())),
               'banks_sha256': byte_hashes, 'arms': {}}
    # Non-perturbation control: an instrumented arm that declares boundary
    # snapshots must still reproduce the original r8 full-vocabulary bank bytes.
    if r8_banks:
        for bucket in sorted(r8_banks):
            if bucket not in byte_hashes:
                verdict.setdefault('r8_checksum_control', {})[str(bucket)] = {
                    'status': 'missing_arm', 'expected': r8_banks[bucket]}
            elif byte_hashes[bucket] != r8_banks[bucket]:
                if r8_change_expected:
                    # The sealed r8 hash is the pre-fix reference. A declared
                    # arithmetic repair intentionally changes the produced
                    # bytes; record the delta honestly instead of treating it
                    # as instrumentation noise, and never hide either hash.
                    verdict.setdefault('r8_checksum_control', {})[str(bucket)] = {
                        'status': 'expected_change', 'reference': r8_banks[bucket],
                        'observed': byte_hashes[bucket]}
                else:
                    verdict.setdefault('r8_checksum_control', {})[str(bucket)] = {
                        'status': 'mismatch', 'expected': r8_banks[bucket],
                        'observed': byte_hashes[bucket]}
            else:
                verdict.setdefault('r8_checksum_control', {})[str(bucket)] = {
                    'status': 'match', 'sha256': byte_hashes[bucket]}
    # Group arms by their actual submitted chunk geometry; only arms whose
    # submitted geometry is genuinely distinct may be compared. An arm that
    # collapsed onto the reference geometry is recorded separately, never
    # presented as a differently chunked observation.
    # Group arms by their actually submitted chunk geometry. Only genuinely
    # distinct geometries may be compared; the smallest requested bucket of
    # each group is its representative (its requested cap is nearest the
    # geometry that actually ran), all other members are recorded as collapsed
    # onto that representative and are not presented as differently chunked.
    groups = {}
    for bucket in sorted(observed):
        groups.setdefault(json.dumps(observed[bucket]['chunks'], sort_keys=True), []).append(bucket)
    representative = {geom_key: min(members) for geom_key, members in groups.items()}
    collapsed = {}
    for geom_key, members in groups.items():
        for bucket in members:
            if bucket != representative[geom_key]:
                collapsed.setdefault(representative[geom_key], []).append(bucket)
    verdict['submitted_geometry_groups'] = {groups[key][0]: list(sorted(members))
                                            for key, members in groups.items()}
    verdict['collapsed_arms'] = collapsed
    verdict['compared_arms'] = sorted(set(representative.values()))
    if len(verdict['compared_arms']) < 2:
        # No pair of arms submitted genuinely distinct geometries: nothing may
        # be compared and the gate reports the collapse instead of comparing.
        verdict['requested_chunk_sizes'] = list(chunk_sizes)
        verdict['fully_admitted_chunk_sizes'] = [bucket for bucket, geometry in observed.items()
                                                 if geometry['fully_admitted']]
        verdict['actual_admitted_max'] = max(geometry['actual_max_bucket']
                                             for geometry in observed.values())
        verdict['rejected_arms'] = rejected
        for bucket, geometry_value in observed.items():
            verdict['arms'][str(bucket)] = {
                'requested_max_bucket': geometry_value['requested_max_bucket'],
                'actual_max_bucket': geometry_value['actual_max_bucket'],
                'fully_admitted': geometry_value['fully_admitted'],
                'ladder': geometry_value['ladder'],
                'chunks': geometry_value['chunks'],
                'scheduler': geometry_value.get('scheduler'),
            }
        return verdict
    reference_bucket = min(verdict['compared_arms'])
    reference_banks = banks_by_arm[reference_bucket]
    for bucket in sorted(set(verdict['compared_arms']) - {reference_bucket}):
        if bucket not in banks_by_arm:
            continue
        differing_words = 0
        first = None
        for row, payload, reference_payload in zip(rows_by_arm[bucket],
                                                   banks_by_arm[bucket], reference_banks):
            if payload == reference_payload:
                continue
            differing_words += sum(
                payload[i:i + 4] != reference_payload[i:i + 4]
                for i in range(0, len(payload), 4))
            if first is None:
                first = (row, payload, reference_payload)
        if first is None:
            continue
        verdict['identical'] = False
        row, payload, reference_payload = first
        byte_offset = first_byte_difference(reference_payload, payload)
        word_index = byte_offset // 4
        verdict.setdefault('first_difference', {})
        verdict['first_difference'][str(bucket)] = {
            'arm_a': reference_bucket, 'arm_b': bucket,
            'row_id': row['row_id'], 'phase': row['phase'],
            'decode_offset': row['decode_offset'],
            'consumed_tokens': row['consumed_tokens'],
            'word_index': word_index,
            'value_a': struct.unpack('<f', reference_payload[byte_offset:byte_offset + 4])[0],
            'value_b': struct.unpack('<f', payload[byte_offset:byte_offset + 4])[0],
            'bits_a': reference_payload[byte_offset:byte_offset + 4].hex(),
            'bits_b': payload[byte_offset:byte_offset + 4].hex()}
        verdict.setdefault('differing_words', {})[str(bucket)] = differing_words
    for bucket, geometry in observed.items():
        verdict['arms'][str(bucket)] = geometry
    verdict['requested_chunk_sizes'] = list(chunk_sizes)
    verdict['fully_admitted_chunk_sizes'] = [bucket for bucket, geometry in observed.items()
                                             if geometry['fully_admitted']]
    verdict['actual_admitted_max'] = max(geometry['actual_max_bucket']
                                         for geometry in observed.values())
    verdict['rejected_arms'] = rejected
    # Per-arm actual ladder maxima so the report can show the first limiting
    # decision without hiding any arm's admitted result.
    for bucket, geometry_value in observed.items():
        verdict['arms'][str(bucket)] = {
            'requested_max_bucket': geometry_value['requested_max_bucket'],
            'actual_max_bucket': geometry_value['actual_max_bucket'],
            'fully_admitted': geometry_value['fully_admitted'],
            'ladder': geometry_value['ladder'],
            'chunks': geometry_value['chunks'],
            'scheduler': geometry_value.get('scheduler'),
        }
    # A boundary request is verified across exactly the arms that submitted
    # genuinely distinct geometries (the compared pair). Arms that were
    # rejected or collapsed onto another geometry are listed but must not block
    # or silently join the matched boundary pair. When the CLI did not name
    # explicit keys, the resolved keys declared in the arms' receipts are
    # canonical (the observer resolves {first}/{mid}/{last} against the actual
    # GGUF block count).
    if boundary_keys is None:
        boundary_keys = next((receipt['boundary_request']['keys']
                              for _, receipt in
                              ((bucket, receipt(output))
                               for bucket, output in complete_arms)
                              if receipt.get('boundary_request')),
                             None)
    if boundary_keys:
        compared = [bucket for bucket in verdict.get('compared_arms', [])]
        complete = {bucket: receipt(output) for bucket, output in complete_arms}
        if len(compared) < 2:
            verdict['boundary'] = {'status': 'not_comparable',
                                   'reason': 'fewer than two compared arms'}
        else:
            captured = {bucket: [record.get('key') for record in
                                 complete[bucket]['case'].get('boundary_snapshots', [])
                                 if record.get('present')]
                        for bucket in compared}
            absent = {str(bucket): [record for record in
                                    complete[bucket]['case'].get('boundary_snapshots', [])
                                    if not record.get('present')]
                      for bucket in compared}
            excluded = sorted([bucket for bucket, _ in arms if bucket not in compared])
            # The retained serving family may not publish every declared key
            # (e.g. a fused stage never became an independent snapshot node).
            # Absent keys are recorded as absence evidence; the intersection is
            # still compared. Only zero comparable keys is not comparable.
            comparable = [key for key in boundary_keys
                          if all(key in captured_for_arm for captured_for_arm in captured.values())]
            if not comparable:
                verdict['boundary'] = {
                    'status': 'not_comparable',
                    'reason': 'no declared boundary key was captured by every compared arm',
                    'captured': {str(bucket): keys for bucket, keys in captured.items()},
                    'absent': absent,
                    'declared': boundary_keys,
                    'excluded_arms': excluded}
            else:
                geometry_by_arm = {bucket: complete[bucket]['chunk_geometry']
                                   for bucket in compared}
                arm_dirs = {bucket: output for bucket, output in complete_arms
                            if bucket in compared}
                boundary_result = boundary_comparison(
                    {bucket: complete[bucket] for bucket in compared},
                    arm_dirs, geometry_by_arm, comparable)
                boundary_result['excluded_arms'] = excluded
                boundary_result['declared_keys'] = boundary_keys
                boundary_result['not_captured_keys'] = [key for key in boundary_keys
                                                        if key not in comparable]
                boundary_result['absent_evidence'] = absent
                verdict['boundary'] = boundary_result
    else:
        verdict['boundary'] = {'status': 'not_requested'}
    return verdict


def boundary_comparison(receipts: dict, arm_dirs: dict, geometry_by_arm: dict,
                         expected_keys) -> dict:
    """Compare the declared boundary rows across the compared arms.

    Each key is compared as its captured-bank row that maps to the declared
    logical row. Keys whose mapping is unresolved in any arm are recorded as
    ``unresolved`` and are never compared as if they were observed. The report
    orders keys by declaration order and marks the first sampled difference;
    keys before it form the last sampled equal depth.
    """
    result = {'keys': {}, 'first_boundary_difference': None,
              'last_sampled_equal': [], 'all_sampled_equal': True}
    by_arm = {}
    for bucket, receipt in receipts.items():
        boundary = {}
        for record in receipt['case'].get('boundary_snapshots', []):
            key = record['key']
            artifact = arm_dirs[bucket] / (record.get('artifact') or '')
            if not record.get('present') or not artifact.exists():
                boundary[key] = {'present': False,
                                 'reason': 'missing artifact' if record.get('present') else 'not captured'}
                continue
            boundary[key] = record
        by_arm[bucket] = boundary
    for key in expected_keys:
        records = {}
        for bucket, boundary in by_arm.items():
            records[bucket] = boundary.get(key)
        missing = [bucket for bucket, record in records.items()
                   if not record or not record.get('present')]
        if missing:
            result['keys'][key] = {'status': 'missing',
                                   'arms': {str(bucket): records[bucket] for bucket in records}}
            continue
        resolved = {}
        for bucket, record in records.items():
            row_index, mapping = boundary_row_index(
                {'rows': record['rows'], 'requested_logical_row': record['requested_logical_row'],
                 'authored_token_rows': record.get('authored_token_rows')},
                geometry_by_arm[bucket])
            resolved[bucket] = (row_index, mapping, record)
        if any(mapping == 'unresolved' for _, mapping, _ in resolved.values()):
            result['keys'][key] = {
                'status': 'unresolved',
                'arms': {str(bucket): {'mapping': mapping, 'rows': record['rows'],
                                       'requested_logical_row': record['requested_logical_row']}
                         for bucket, (_, mapping, record) in resolved.items()}}
            continue
        payloads = {}
        for bucket, (row_index, mapping, record) in resolved.items():
            artifact = arm_dirs[bucket] / (record['artifact'] or '')
            data = artifact.read_bytes()
            cols = int(record['cols'])
            row_bytes = data[row_index * cols * 4:(row_index + 1) * cols * 4]
            if len(row_bytes) != cols * 4:
                raise ValueError(f'boundary {key} arm {bucket} row slice is truncated')
            payloads[bucket] = row_bytes
        reference_bucket = min(payloads)
        entry = {'status': 'equal', 'rows': {str(bucket): int(record['rows'])
                                             for bucket, (_, _, record) in resolved.items()},
                 'mapping': resolved[reference_bucket][1],
                 'equal': True}
        differing = {bucket: payloads[bucket] for bucket in payloads
                     if payloads[bucket] != payloads[reference_bucket]}
        if differing:
            entry['equal'] = False
            result['all_sampled_equal'] = False
            bucket = min(differing)
            byte_offset = first_byte_difference(payloads[reference_bucket], differing[bucket])
            # Align to the actual float word boundary so the reported value is
            # the first differing word, never a misaligned byte-span.
            word_offset = (byte_offset // 4) * 4
            word_index = word_offset // 4
            entry['first_word_difference'] = {
                'arm_a': reference_bucket, 'arm_b': bucket,
                'word_index': word_index,
                'value_a': struct.unpack('<f', payloads[reference_bucket][word_offset:word_offset + 4])[0],
                'value_b': struct.unpack('<f', differing[bucket][word_offset:word_offset + 4])[0],
                'bits_a': payloads[reference_bucket][word_offset:word_offset + 4].hex(),
                'bits_b': differing[bucket][word_offset:word_offset + 4].hex()}
            entry['differing_words'] = sum(
                payloads[reference_bucket][i:i + 4] != differing[bucket][i:i + 4]
                for i in range(0, len(payloads[reference_bucket]), 4))
            if result['first_boundary_difference'] is None:
                result['first_boundary_difference'] = {'key': key, **entry['first_word_difference']}
        else:
            result['last_sampled_equal'].append(key)
        result['keys'][key] = entry
    return result


def gate(receipt_path: Path, verdict: dict) -> int:
    """Write the verdict and return the process exit status."""
    receipt_path.write_text(json.dumps(verdict, indent=2) + '\n')
    if verdict.get('reason') == 'no complete arm':
        print('CHUNK INVARIANCE NOT VERIFIED: no complete arm; rejected arms and reasons:',
              json.dumps(verdict['rejected_arms'], indent=2))
        return 5
    if verdict.get('boundary') and verdict['boundary'].get('status') == 'not_comparable':
        print('BOUNDARY NOT COMPARABLE:', json.dumps(verdict['boundary'], indent=2))
        return 3
    if any(entry.get('status') == 'mismatch'
           for entry in verdict.get('r8_checksum_control', {}).values()):
        print('R8 NON-PERTURBATION CONTROL FAILED:', json.dumps(verdict['r8_checksum_control']))
        return 4
    if any(entry.get('status') == 'expected_change'
           for entry in verdict.get('r8_checksum_control', {}).values()):
        print('R8 ARITHMETIC REPAIR DELTA RECORDED (expected change vs sealed reference):',
              json.dumps(verdict['r8_checksum_control']))
    if not verdict['identical']:
        print('CHUNK INVARIANCE FAILED:', json.dumps(verdict['first_difference'], indent=2))
        return 1
    if len(verdict.get('compared_arms', [])) < 2:
        print('CHUNK INVARIANCE NOT DISTINGUISHABLE: all arms collapsed onto one '
              f'submitted geometry: {json.dumps(verdict["collapsed_arms"])}')
        return 2
    print('CHUNK INVARIANCE IDENTICAL: full-vocabulary banks match byte for byte across '
          f'{verdict["compared_arms"]}')
    requested = verdict.get('requested_chunk_sizes', list(CHUNK_SIZES))
    if verdict['fully_admitted_chunk_sizes'] != list(requested):
        print(f"REQUESTED CHUNK SIZE NOT FULLY ADMITTED: "
              f"admitted={verdict['fully_admitted_chunk_sizes']} "
              f"actual_max={verdict['actual_admitted_max']}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_parser = sub.add_parser('run', help='run three arms with the production observer')
    run_parser.add_argument('--binary', required=True, type=Path)
    run_parser.add_argument('--workload', required=True, type=Path)
    run_parser.add_argument('--output', required=True, type=Path)
    run_parser.add_argument('--launcher', default='', help='space-separated launcher prefix (e.g. docker run ...)')
    run_parser.add_argument('--engine-args', default='',
                            help='engine arguments after the tool separator, as one quoted string')
    run_parser.add_argument('--chunk-sizes', default='512,1024,4096',
                            help='comma-separated requested chunk caps (default 512,1024,4096)')
    verify_parser = sub.add_parser('verify', help='compare three completed arms')
    verify_parser.add_argument('--arm', action='append', nargs=2, metavar=('BUCKET', 'DIR'),
                               required=True)
    verify_parser.add_argument('--boundary-key', action='append', dest='boundary_keys',
                               help='declared boundary snapshot key (repeatable, ordered)')
    verify_parser.add_argument('--chunk-sizes', default='512,1024,4096',
                               help='comma-separated requested chunk caps (default 512,1024,4096)')
    verify_parser.add_argument('--r8-bank', action='append', nargs=2, metavar=('BUCKET', 'SHA256'),
                               help='sealed r8 bank checksum for the non-perturbation control')
    verify_parser.add_argument('--r8-change-expected', action='store_true',
                               help='record a sealed-reference bank delta as an intended arithmetic repair '
                                    'instead of failing the non-perturbation control')
    verify_parser.add_argument('--verdict', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'run':
        authored = descriptor(args.workload)
        engine_args = shlex.split(args.engine_args) if args.engine_args else []
        chunk_sizes = tuple(int(part) for part in args.chunk_sizes.split(',') if part)
        if not chunk_sizes or any(bucket not in (512, 1024, 4096) for bucket in chunk_sizes):
            raise ValueError('chunk sizes must be a non-empty subset of 512/1024/4096')
        args.output.mkdir(parents=True, exist_ok=False)
        failed = False
        launcher = args.launcher
        for bucket in chunk_sizes:
            arm = args.output / f'bucket-{bucket}'
            if run_one(args.binary, authored, arm, bucket, engine_args, launcher) != 0:
                failed = True
                print(f'arm bucket={bucket} FAILED: {arm.parent / f"bucket-{bucket}.log"}', flush=True)
        return 1 if failed else 0
    if args.command == 'verify':
        arms = [(int(bucket), Path(directory)) for bucket, directory in args.arm]
        boundary_keys = list(args.boundary_keys) if args.boundary_keys else None
        chunk_sizes = tuple(int(part) for part in args.chunk_sizes.split(',') if part)
        if not chunk_sizes or any(bucket not in (512, 1024, 4096) for bucket in chunk_sizes):
            raise ValueError('chunk sizes must be a non-empty subset of 512/1024/4096')
        r8_banks = {int(bucket): sha256 for bucket, sha256 in (args.r8_bank or [])}
        return gate(args.verdict, verify(arms, boundary_keys, chunk_sizes, r8_banks,
                                         r8_change_expected=args.r8_change_expected))
    return 2


if __name__ == '__main__':
    sys.exit(main())
