#!/usr/bin/env python3
"""Run a frozen-history TP2 workload and assert reuse of startup decode graphs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def verify(records):
    decode = [r for r in records if r['phase'] == 'decode']
    if any('recapture' in r['name'] and r['count'] for r in decode):
        raise ValueError('Decode recapture recorded')
    for device in ('CUDA:0', 'CUDA:1'):
        matched = [r for r in decode if r['device'] == device and r['tags'].get('context') == 'main_decode']
        rows = [[r for r in matched if r['name'] == name]
                for name in ('full_graph_replay_calls', 'full_graph_replay_graph_launch')]
        if any(len(group) != 1 or group[0]['count'] < 2 for group in rows):
            raise ValueError(f'{device}: missing repeated retained decode launches')
        calls, launches = (group[0] for group in rows)
        family = calls['tags'].get('executable_family')
        if not family or family != launches['tags'].get('executable_family') or calls['count'] != launches['count']:
            raise ValueError(f'{device}: retained calls and launches disagree')
        captures = [r for r in matched if r['name'] == 'full_graph_capture_executable_nodes']
        if len(captures) != 2 or any(r['count'] != 1 for r in captures) or not any(
                r['tags'].get('executable_family') == family
                and r['tags'].get('type') == 'materialized_unlaunched_executable' for r in captures):
            raise ValueError(f'{device}: expected replay of a startup executable family')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--release-owner', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--engine-argv', type=Path, required=True, help='JSON array of canary engine arguments')
    args = parser.parse_args()
    if not args.release_owner.is_file():
        parser.error('build the registered CUDA replay owner first')
    engine = json.loads(args.engine_argv.read_text())
    with tempfile.TemporaryDirectory(prefix='dsv4-retained-') as tmp:
        root = Path(tmp)
        perf = root / 'perf.json'
        env = dict(os.environ, LLAMINAR_PERF_STATS_JSON=str(perf))
        subprocess.run([args.binary, '--workload', str(args.workload), '--output', str(root / 'native'),
                        '--', *engine], env=env, check=True, timeout=240)
        verify(json.loads(perf.read_text())['records'])


if __name__ == '__main__':
    main()
