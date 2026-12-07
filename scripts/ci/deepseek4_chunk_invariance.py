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


def verify(arms: list[tuple[int, Path]]) -> dict:
    """Require three verified arms and byte-compare their complete banks."""
    if sorted(bucket for bucket, _ in arms) != sorted(CHUNK_SIZES):
        raise ValueError('chunk invariance requires exactly the 512/1024/4096 arms')
    observed = {}
    rows_by_arm = {}
    banks_by_arm = {}
    byte_hashes = {}
    for bucket, output in arms:
        value = receipt(output)
        geometry = value['chunk_geometry']
        if geometry['schema'] != GEOMETRY_SCHEMA or geometry.get('geometry_verified') is not True:
            raise ValueError(f'arm bucket={bucket} lacks verified geometry')
        if len(value['prompt_ids']) <= 4096:
            raise ValueError(f'arm bucket={bucket} prompt is not longer than 4096 actual IDs')
        observed[bucket] = geometry
        records = list(bank_rows(value, output))
        rows_by_arm[bucket] = [row for row, _ in records]
        banks_by_arm[bucket] = [payload for _, payload in records]
        byte_hashes[bucket] = sha256(b''.join(banks_by_arm[bucket]))
    prompt_hashes = {bucket: receipt(output)['prompt_ids_sha256'] for bucket, output in arms}
    if len(set(prompt_hashes.values())) != 1:
        raise ValueError('chunk-invariance arms used different prompt token IDs')
    reference = rows_by_arm[CHUNK_SIZES[0]]
    for bucket in CHUNK_SIZES[1:]:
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
    reference_banks = banks_by_arm[CHUNK_SIZES[0]]
    for bucket in CHUNK_SIZES[1:]:
        for row, payload, reference_payload in zip(rows_by_arm[bucket],
                                                   banks_by_arm[bucket], reference_banks):
            byte_offset = first_byte_difference(reference_payload, payload)
            if byte_offset < 0:
                continue
            verdict['identical'] = False
            word_index = byte_offset // 4
            verdict['first_difference'] = {
                'arm_a': CHUNK_SIZES[0], 'arm_b': bucket,
                'row_id': row['row_id'], 'phase': row['phase'],
                'decode_offset': row['decode_offset'],
                'consumed_tokens': row['consumed_tokens'],
                'word_index': word_index,
                'value_a': struct.unpack('<f', reference_payload[byte_offset:byte_offset + 4])[0],
                'value_b': struct.unpack('<f', payload[byte_offset:byte_offset + 4])[0],
                'bits_a': reference_payload[byte_offset:byte_offset + 4].hex(),
                'bits_b': payload[byte_offset:byte_offset + 4].hex()}
            break
        if not verdict['identical']:
            break
    for bucket, geometry in observed.items():
        verdict['arms'][str(bucket)] = geometry
    verdict['requested_chunk_sizes'] = list(CHUNK_SIZES)
    verdict['fully_admitted_chunk_sizes'] = [bucket for bucket, geometry in observed.items()
                                             if geometry['fully_admitted']]
    verdict['actual_admitted_max'] = max(geometry['actual_max_bucket']
                                         for geometry in observed.values())
    return verdict


def gate(receipt_path: Path, verdict: dict) -> int:
    """Write the verdict and return the process exit status."""
    receipt_path.write_text(json.dumps(verdict, indent=2) + '\n')
    if not verdict['identical']:
        print('CHUNK INVARIANCE FAILED:', json.dumps(verdict['first_difference'], indent=2))
        return 1
    print('CHUNK INVARIANCE IDENTICAL: full-vocabulary banks match byte for byte')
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
