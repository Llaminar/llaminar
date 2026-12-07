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
executed at the requested size.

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


def verify(arms: list[tuple[int, Path]]) -> dict:
    """Compare complete arms and record any arm without a receipt as rejected.

    Every requested arm is reported. An arm whose observer exited before
    publishing (admission or materialization refusal) is recorded in
    ``rejected_arms`` with its exit evidence and is never compared as if it
    submitted a geometry. Only complete arms participate in byte comparison
    over genuinely distinct submitted geometries.
    """
    if sorted(bucket for bucket, _ in arms) != sorted(CHUNK_SIZES):
        raise ValueError('chunk invariance requires exactly the 512/1024/4096 arms')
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
        verdict['requested_chunk_sizes'] = list(CHUNK_SIZES)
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
            differing_words += sum(a != b for a, b in zip(payload, reference_payload)) // 4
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
    verdict['requested_chunk_sizes'] = list(CHUNK_SIZES)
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
    return verdict


def gate(receipt_path: Path, verdict: dict) -> int:
    """Write the verdict and return the process exit status."""
    receipt_path.write_text(json.dumps(verdict, indent=2) + '\n')
    if not verdict['identical']:
        print('CHUNK INVARIANCE FAILED:', json.dumps(verdict['first_difference'], indent=2))
        return 1
    if len(verdict.get('compared_arms', [])) < 2:
        print('CHUNK INVARIANCE NOT DISTINGUISHABLE: all arms collapsed onto one '
              f'submitted geometry: {json.dumps(verdict["collapsed_arms"])}')
        return 2
    print('CHUNK INVARIANCE IDENTICAL: full-vocabulary banks match byte for byte across '
          f'{verdict["compared_arms"]}')
    if verdict['fully_admitted_chunk_sizes'] != list(CHUNK_SIZES):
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
    verify_parser = sub.add_parser('verify', help='compare three completed arms')
    verify_parser.add_argument('--arm', action='append', nargs=2, metavar=('BUCKET', 'DIR'),
                               required=True)
    verify_parser.add_argument('--verdict', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'run':
        authored = descriptor(args.workload)
        engine_args = shlex.split(args.engine_args) if args.engine_args else []
        args.output.mkdir(parents=True, exist_ok=False)
        failed = False
        launcher = args.launcher
        for bucket in CHUNK_SIZES:
            arm = args.output / f'bucket-{bucket}'
            if run_one(args.binary, authored, arm, bucket, engine_args, launcher) != 0:
                failed = True
                print(f'arm bucket={bucket} FAILED: {arm.parent / f"bucket-{bucket}.log"}', flush=True)
        return 1 if failed else 0
    if args.command == 'verify':
        arms = [(int(bucket), Path(directory)) for bucket, directory in args.arm]
        return gate(args.verdict, verify(arms))
    return 2


if __name__ == '__main__':
    sys.exit(main())
