#!/usr/bin/env python3
"""Image-prefix follow-up (corrected): per-step main-logits at tokens 9, 10, 11.

Reuses the published real-image extension regression module
(test_vision_prefix_extension.py) from the same directory for the qualified
fixture (quantized checkpoint shards, vision projector, exact prompt and
image, mirror control) and for the same-image hit / changed-image miss
controls. Adds an opt-in, env-gated full-vocabulary FP32 capture of the
**exact logits row consumed by the device sampling frontier** at one-based
generated-token positions 9, 10 and 11 for the cold (318-token) and
restored (208 cached + 110 new) requests, then compares raw words.

The previous observer (e847df0c) read the graph-stable LM_HEAD snapshot,
which holds the last prefill publication and is stale for decode positions;
it produced identical but invalid vectors. This driver therefore applies a
hard negative control: for an unmodified greedy request the recorded row's
argmax must equal the token ID returned by decodeStep(), and the row must
not be byte-identical to the previous recorded row. A stale receipt is
rejected even when cold and warm write identical bytes; no differing-logit
finding is ever waived.

The diagnostic runs the ordinary captured CUDA serving path (the same
`llaminar2 serve --device cuda:0 --no-mtp` lifetime) with
LLAMINAR_IMAGE_PREFIX_LOGITS_DIR/STEPS set; without those env variables
the application never enters the recorder branch.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import struct
from contextlib import contextmanager
from pathlib import Path
import sys

from test_vision_prefix_extension import (  # reuse published fixture identity
    authenticate_fixture,
    digest,
    exchange,
    question,
    save,
    server,
    signature,
    token_use,
)

REQUEST_STEPS = (9, 10, 11)


def logits_manifest(root: Path):
    """Read manifest rows keyed by position.

    Columns: position, history_length, selected_id, argmax, argmax_value,
    words, row_state(no_row/row), repetition(new/identical), verdict(ok/FAIL).
    Identity comes from this content, never from file names.
    """
    out = {}
    path = root / 'manifest.tsv'
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split('\t')
        position, history, selected, argmax, argmax_value, words, state, rep, verdict = parts
        out[int(position)] = {
            'history_length': int(history),
            'selected_id': int(selected),
            'argmax': int(argmax),
            'argmax_value': float(argmax_value),
            'words': int(words),
            'row_state': state,
            'repetition': rep,
            'verdict': verdict,
        }
    return out


def load_logits(root: Path, position: int):
    """Return (words, bytes, sha256) for one captured per-position logits file."""
    path = root / f'token_{position}.fp32'
    data = path.read_bytes()
    return len(data) // 4, data, hashlib.sha256(data).hexdigest()


def request_dirs(logits_root: Path):
    """Return per-request directories sorted by ordinal."""
    return sorted(p for p in logits_root.glob('request_*') if (p / 'manifest.tsv').exists())


def find_request_by_prompt_rows(logits_root: Path, prompt_rows: int):
    """Pick the request whose per-position history equals prompt_rows + (position - 1)."""
    best = None
    for candidate in request_dirs(logits_root):
        manifest = logits_manifest(candidate)
        if not manifest:
            continue
        matched = all(manifest[p]['history_length'] == prompt_rows + p - 1
                      for p in REQUEST_STEPS if p in manifest)
        if matched and best is None:
            best = candidate
    if best is None:
        raise RuntimeError(
            f'no request in {logits_root} with prompt rows {prompt_rows}')
    return best


def row_argmax(data: bytes, words: int) -> int:
    """Argmax of raw FP32 words; the negative-control witness."""
    floats = struct.unpack(f'<{words}f', data)
    best = 0
    for i in range(1, words):
        if floats[i] > floats[best]:
            best = i
    return best


def validate_negative_control(manifest: dict, data: bytes, position: int, words: int):
    """Reject a stale receipt independent of cold/warm matching."""
    row = manifest[position]
    if row['row_state'] != 'row' or not data:
        raise AssertionError(
            f'position {position}: no host row recorded; identity cannot be authenticated')
    argmax = row_argmax(data, words)
    if argmax != row['selected_id']:
        raise AssertionError(
            f'position {position}: NEGATIVE CONTROL FAILED recorded argmax={argmax} '
            f'!= selected_id={row["selected_id"]}; the captured row did not select '
            f'the sampled token (stale or wrong producer)')
    if row['verdict'] != 'ok':
        raise AssertionError(
            f'position {position}: recorder verdict={row["verdict"]}')
    return argmax


def compare(cold: Path, warm: Path):
    """Compare raw FP32 words per requested position; separate token vs logit equality."""
    cold_manifest = logits_manifest(cold)
    warm_manifest = logits_manifest(warm)
    reports = []
    cold_side_shas = []
    warm_side_shas = []
    for position in REQUEST_STEPS:
        if position not in cold_manifest or position not in warm_manifest:
            raise AssertionError(
                f'position {position} missing from '
                f'{"cold" if position not in cold_manifest else "warm"} manifest')
        cold_row = cold_manifest[position]
        warm_row = warm_manifest[position]
        cold_words, cold_bytes, cold_sha = load_logits(cold, position)
        warm_words, warm_bytes, warm_sha = load_logits(warm, position)
        assert cold_words == cold_row['words'] == len(cold_bytes) // 4, (position, cold_words)
        assert warm_words == warm_row['words'] == len(warm_bytes) // 4, (position, warm_words)
        cold_argmax = validate_negative_control(cold_manifest, cold_bytes, position, cold_words)
        warm_argmax = validate_negative_control(warm_manifest, warm_bytes, position, warm_words)
        cold_side_shas.append(cold_sha)
        warm_side_shas.append(warm_sha)
        differing_words = 0
        first_different = None
        max_delta = 0.0
        max_delta_at = None
        for index in range(0, cold_words):
            c = cold_bytes[4 * index:4 * index + 4]
            w = warm_bytes[4 * index:4 * index + 4]
            if c != w:
                differing_words += 1
                if first_different is None:
                    first_different = index
                cd, wd = struct.unpack('<f', c)[0], struct.unpack('<f', w)[0]
                delta = abs(cd - wd)
                if delta > max_delta:
                    max_delta = delta
                    max_delta_at = index
        reports.append({
            'position': position,
            'cold_history_length': cold_row['history_length'],
            'warm_history_length': warm_row['history_length'],
            'history_lengths_equal': cold_row['history_length'] == warm_row['history_length'],
            'cold_selected_id': cold_row['selected_id'],
            'warm_selected_id': warm_row['selected_id'],
            'selected_ids_equal': cold_row['selected_id'] == warm_row['selected_id'],
            'cold_argmax': cold_argmax,
            'warm_argmax': warm_argmax,
            'argmax_equals_selected_cold': cold_argmax == cold_row['selected_id'],
            'argmax_equals_selected_warm': warm_argmax == warm_row['selected_id'],
            'cold_repetition': cold_row['repetition'],
            'warm_repetition': warm_row['repetition'],
            'words': cold_words,
            'differing_words': differing_words,
            'first_different_word': first_different,
            'max_abs_delta': max_delta,
            'max_abs_delta_at': max_delta_at,
            'cold_sha256': cold_sha,
            'warm_sha256': warm_sha,
            'logits_equal': cold_sha == warm_sha,
            'control_passed': True,
        })
    # Stale side-control: consecutive requested positions must not be
    # byte-identical on either side.
    if len(set(cold_side_shas)) != len(cold_side_shas):
        raise AssertionError('cold side recorded identical rows at distinct positions: stale receipt')
    if len(set(warm_side_shas)) != len(warm_side_shas):
        raise AssertionError('warm side recorded identical rows at distinct positions: stale receipt')
    return reports


@contextmanager
def logits_server(args, tag, port):
    """Server lifetime identical to the published regression plus the opt-in logits env."""
    import subprocess
    import time
    import urllib.error

    from test_vision_prefix_extension import require

    logfile = args.output / f'{tag}.server.log'
    cache = args.output / f'{tag}.prefix'
    cache.mkdir()
    cmd = [str(args.runtime), 'serve', '-m', str(args.model), '--device', f'cuda:{args.device}',
           '--mmproj', str(args.mmproj), '--moe-residency-maintenance', 'off', '--no-mtp',
           '-c', '32768', '--host', '127.0.0.1', '--port', str(port),
           '--prefix-cache-disk-dir', str(cache)]
    # Each lifetime records into its own directory so the cold bytes are not
    # overwritten by the warm lifetime's identical filenames.
    logits_dir = args.output / f'{tag}-logits'
    logits_dir.mkdir()
    env = dict(os.environ,
               LLAMINAR_ENABLE_SERVER_SHUTDOWN_ENDPOINT='1',
               LLAMINAR_IMAGE_PREFIX_LOGITS_DIR=str(logits_dir.resolve()),
               LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS=','.join(map(str, REQUEST_STEPS)))
    with logfile.open('xb') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        ready = False
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and process.poll() is None:
                if '[ServerReady]' in logfile.read_text(errors='replace'):
                    try:
                        exchange(port, '/health', timeout=1)
                    except (TimeoutError, urllib.error.URLError):
                        pass
                    else:
                        ready = True
                        break
                time.sleep(.25)
            require(ready and process.poll() is None, f'{tag} never admitted the exact serving lifetime')
            yield
            save(args.output, f'{tag}.shutdown', exchange(port, '/admin/shutdown', payload=b'', expected=202, timeout=10))
            require(process.wait(timeout=45) == 0, f'{tag} native retirement failed')
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=45)
    logtext = logfile.read_text(errors='replace')
    require('post_reset_state=quiescent' in logtext and 'DeviceRuntimeGenerationBatch' in logtext,
            f'{tag} did not prove physical-memory retirement')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('runtime', 'model', 'mmproj', 'messages', 'mirror', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--ports', type=int, nargs=2, metavar=('COLD', 'WARM'), required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--source', default='', help='source pin (commit) for the receipt')
    args = parser.parse_args()
    from test_vision_prefix_extension import require, check, PROJECTOR, STEM, SHARD_HASHES, MESSAGES, MIRROR
    cold_port, warm_port = args.ports
    require(0 < cold_port <= 65535 and 0 < warm_port <= 65535 and cold_port != warm_port and args.device >= 0,
            'use two distinct exclusive loopback ports and an observed CUDA endpoint')
    for flag in ('runtime', 'model', 'mmproj', 'messages', 'mirror'):
        setattr(args, flag, getattr(args, flag).resolve(strict=True))
    require(args.model.name == STEM + '-00001-of-00004.gguf' and digest(args.mmproj) == PROJECTOR,
            'wrong Vision checkpoint')
    history, changed = authenticate_fixture(args.messages, args.mirror)
    for i, expected in enumerate(SHARD_HASHES, 1):
        require(digest(args.model.with_name(f'{STEM}-{i:05d}-of-00004.gguf')) == expected,
                f'wrong checkpoint shard {i}')
    args.output.mkdir(exist_ok=True)
    save(args.output, 'fixture', dict(
        runtime_sha256=digest(args.runtime),
        source_pin=args.source,
        original_messages_sha256=MESSAGES,
        mirror_sha256=MIRROR,
        checkpoint_shards_sha256=SHARD_HASHES,
        projector_sha256=PROJECTOR))

    with logits_server(args, 'cold', cold_port):
        cold = question(args, cold_port, 'cold-final', history)
        for position in REQUEST_STEPS:
            cold_dir = find_request_by_prompt_rows(args.output / 'cold-logits', 318)
            cold_words, _, cold_sha = load_logits(cold_dir, position)
            print(f'COLD_LOGITS ordinal={cold_dir.name} position={position} words={cold_words} sha256={cold_sha}', flush=True)
    with logits_server(args, 'warm', warm_port):
        seed = question(args, warm_port, 'seed', history[:1])
        replay = question(args, warm_port, 'replay', history[:1])
        extension = question(args, warm_port, 'extended', history)
        mirror = question(args, warm_port, 'mirrored', changed)
        for position in REQUEST_STEPS:
            warm_dir = find_request_by_prompt_rows(args.output / 'warm-logits', 318)
            warm_words, _, warm_sha = load_logits(warm_dir, position)
            print(f'WARM_LOGITS ordinal={warm_dir.name} position={position} words={warm_words} sha256={warm_sha}', flush=True)

    # Published-regression controls and token/history identity are authoritative.
    check(cold, seed, replay, extension, mirror)
    # Pick the exact requests: cold final (318 prompt, 0 cached) and the warm
    # extension (318 prompt, 208 cached) so per-position history lengths stand.
    cold_dir = find_request_by_prompt_rows(args.output / 'cold-logits', 318)
    warm_dir = find_request_by_prompt_rows(args.output / 'warm-logits', 318)
    reports = compare(cold_dir, warm_dir)
    # The recorder must record history = 318 + (position - 1) on both sides.
    for position in REQUEST_STEPS:
        expected = 318 + position - 1
        for manifest in (logits_manifest(cold_dir), logits_manifest(warm_dir)):
            assert manifest[position]['history_length'] == expected, (position, manifest[position]['history_length'], expected)
    payload = {
        'prompt_tokens': 318,
        'restored_tokens': 208,
        'forwarded_tokens': 110,
        'source_pin': args.source,
        'cold_request_ordinal': cold_dir.name,
        'warm_request_ordinal': warm_dir.name,
        'matched_completion_ids': cold['token_ids']['completion'],
        'cold_completion_ids': cold['token_ids']['completion'],
        'warm_completion_ids': extension['token_ids']['completion'],
        'stop_cold': cold['choices'][0]['finish_reason'],
        'stop_warm': extension['choices'][0]['finish_reason'],
        'cold_sha256': digest(args.runtime),
        'negative_control': 'argmax(recorded row) == selected_id; distinct rows per position',
        'negative_control_result': 'passed',
    }
    payload['logits'] = reports
    save(args.output, 'logits-comparison', payload)
    print(json.dumps({'result': 'passed', 'logits': reports}, indent=2), flush=True)


if __name__ == '__main__':
    main()
