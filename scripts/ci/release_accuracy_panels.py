#!/usr/bin/env python3
## @file release_accuracy_panels.py
# @brief Frozen-history release panels in the existing production parity framework.
"""Frozen-history release panels in the existing production parity framework.

The blessed inventory owns topology and serial-control selection. Each model
uses its registered CPU/FP32 PyTorch implementation and the original GGUF;
all stages, native capture, reset/prefix and movement obligations remain active.
Only final vocabulary rows enter the shared FP64 scorer. Compact CSVs and
original fixture receipts are retained independently of large reference packs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from full_vocabulary_metrics import full_vocabulary_metrics
from production_artifacts import digest, validate_manifest, write_json

SCHEMA = 'llaminar.release-accuracy-panel.v1'
SCOPE = 'blessed_serving_serial_controls'
# Required RC blessed model identities, not a second topology or precision matrix.
MODELS = {
    'Qwen3.8-27B-IQ4_XS.gguf': ('qwen38-dense', 'qwen35'),
    'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf': ('qfn', 'qwen4exp'),
}
# Additional frozen-history panel models sharing the canonical FP64 scorer and qwen4exp reference.
FROZEN_PANEL_MODELS = {
    'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf': ('qwen4-35b-a3b', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf': ('qwen4-35b-a3b-iq4xs', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf': ('qwen4-35b-a3b-q3kxl', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf': ('qwen4-35b-a3b-iq3s', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf': ('qwen4-35b-a3b-q5km', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf': ('qwen4-35b-a3b-q5kxl', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf': ('qwen4-35b-a3b-q6kxl', 'qwen4exp'),
    'Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf': ('qwen4-35b-a3b-q8kxl', 'qwen4exp'),
    'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf': ('qwen4-35b-a3b-q80', 'qwen4exp'),
}
QWEN4EXP_FROZEN_WORKLOAD_SCHEMA = 'llaminar.qwen4exp-frozen-history.v1'
QWEN4EXP_FROZEN_REFERENCE_SCHEMA = 'llaminar.qwen4exp-frozen-reference.v1'
QWEN4EXP_FROZEN_OBSERVATION_SCHEMA = 'llaminar.qwen4exp-frozen-observation.v1'
QWEN4EXP_FROZEN_SCORE_SCHEMA = 'llaminar.qwen4exp-frozen-score.v1'
CSV_FIELDS = ['model', 'case', 'history', 'context_group', 'phase', 'decode_offset', 'prompt_tokens', 'logical_position',
              'kl_nats', 'top1_same', 'top5_overlap', 'total_variation', 'maximum_kl']


def sha(path: Path) -> str:
    """Digest compact evidence files, never GGUFs or numerical tensor payloads."""
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def panel() -> dict:
    """Reuse the authored multi-prompt panel and its declared continuation depth."""
    definition = json.loads((ROOT / 'scripts/ci/release_accuracy_prompts.json').read_text())
    if definition['schema'] != 'llaminar.release-accuracy-prompts.v1' or definition['base_panel'] != 'qfn_accuracy_prompts.json':
        raise ValueError('unrecognized authored release panel')
    path = ROOT / 'scripts/ci' / definition['base_panel']
    authored = json.loads(path.read_text())
    if authored['schema'] != 'llaminar.qfn-accuracy-prompts.v1':
        raise ValueError('unrecognized base prompt panel')
    result = authored
    for case in definition['context_cases']:
        result['cases'].append(dict(case, prompt=definition['context_text'] * definition['context_repetitions']))
    result['schema'] = definition['schema']
    names, prompts = set(), set()
    for case in result['cases']:
        name = case['name']
        if (not isinstance(name, str) or not name or any(not (c.isascii() and (c.isalnum() or c in '-_.')) for c in name)
                or name in ('.', '..') or name in names or not isinstance(case['prompt'], str) or not case['prompt']
                or not case['group'] or type(case.get('decode_rows', result['decode_steps'])) is not int
                or not 1 <= case.get('decode_rows', result['decode_steps']) <= 256):
            raise ValueError('malformed or duplicate authored release history')
        if 'context_tokens' in case and (type(case['context_tokens']) is not int or not 1 <= case['context_tokens'] <= 4096):
            raise ValueError('invalid authored context boundary')
        # Boundary histories deliberately share their source text; their exact
        # predeclared prefix lengths become distinct original token histories.
        identity = (case['prompt'], case.get('context_tokens'))
        if identity in prompts:
            raise ValueError('duplicate authored prompt history')
        names.add(name)
        prompts.add(identity)
    return result


def project(inventory: dict, blessed: dict, revision: str) -> list[dict]:
    """Select every required family's exact source-owned blessed serial controls.

    Serving, stress and benchmark coverage share this same typed inventory.
    Numerical-diagnostic candidates never acquire release eligibility here.
    """
    if inventory.get('scope') != 'all' or inventory.get('source_revision') != revision:
        raise ValueError('accuracy panels require the exact full source inventory')
    controls = {}
    for row in inventory['cells']:
        if row['configuration'].get('inventory_role', 'canonical') != 'canonical':
            continue
        identity = row['configuration']['id']
        if identity in controls:
            raise ValueError('duplicate canonical numerical control identity')
        controls[identity] = row
    selected = {}
    for row in validate_manifest(blessed, revision):
        config = row['configuration']
        model = MODELS.get(Path(config['model']).name)
        if model is None:
            raise ValueError("release accuracy manifest contains a model outside the blessed scope")
        control = controls.get(config['runtime']['generation']['serial_control_id'])
        if control is None or control['configuration']['runtime']['generation']['mtp_policy'] != 'off':
            raise ValueError('blessed accuracy topology omitted its canonical MTP-off control')
        if Path(control['configuration']['model']).name != Path(config['model']).name:
            raise ValueError('accuracy control changed the blessed model')
        selected[control['case']] = dict(control, model_key=model[0], reference_family=model[1])
    counts = {key: sum(row['model_key'] == key for row in selected.values()) for key, _ in MODELS.values()}
    if set(counts.values()) != {3}:
        raise ValueError('release accuracy inventory must include exactly three blessed controls for dense Qwen3.8 and QFN')
    return [selected[key] for key in sorted(selected)]


def source_pins(row: dict) -> dict:
    """Retain every original GGUF split's metadata through reference retirement."""
    from model_kld_corpus import identity
    from run_production_parity_campaigns import _split_gguf_members
    return {str(path.resolve(strict=True)): identity(path)
            for part in row['model_files'] for path in _split_gguf_members(Path(part))}


def reference_implementation(root: Path) -> dict[str, str]:
    """Hash installed source inputs identically with or without Git metadata.

    Only authored Python and dependency/build inputs enter this closure; Python
    bytecode, compiler outputs and model payloads never affect reuse. Installed
    source companions carry these same inputs without a Git index.
    """
    paths = {root / name for name in ('Dockerfile', 'requirements.txt',
        'scripts/ci/release_accuracy_panels.py', 'scripts/ci/qfn_accuracy_prompts.json',
        'scripts/ci/release_accuracy_prompts.json')}
    for name in ('python', 'scripts/docker', 'scripts/build'):
        directory = root / name
        if not directory.is_dir():
            raise ValueError('reference implementation source directory is missing: ' + name)
        for path in directory.rglob('*'):
            relative = path.relative_to(directory)
            if (not path.is_file() or any(part in ('__pycache__', 'build', 'dist') for part in relative.parts)
                    or path.suffix in ('.pyc', '.pyo', '.o', '.so', '.a')):
                continue
            if name != 'python' or path.suffix == '.py':
                paths.add(path)
    return {str(path.relative_to(root)): sha(path) for path in sorted(paths)}


def reference_key(row: dict, authored: dict) -> str:
    """Bind reusable reference packs to real source metadata and reference code."""
    import torch
    sources = source_pins(row)
    from importlib.metadata import distributions
    implementation = reference_implementation(ROOT)
    packages = sorted((item.metadata['Name'], item.version) for item in distributions())
    return digest(dict(sources=sources, implementation=implementation, panel=authored,
                       torch=str(torch.__version__), packages=packages,
                       threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                       cpu_capability=torch.backends.cpu.get_cpu_capability(), torch_config=torch.__config__.show(),
                       environment={k: v for k, v in os.environ.items()
                                    if k.startswith(('ATEN_', 'TORCH_', 'MKL_', 'OMP_', 'DNNL_', 'ONEDNN_', 'OPENBLAS_'))},
                       family=row['reference_family']))


class ReferenceRetirementError(RuntimeError):
    """The reference owner failed to retire; no further model work is admissible."""


def references(row: dict, authored: dict, root: Path) -> tuple[Path, dict]:
    """Collect/resume immutable histories under the canonical reference lease.

    Checkpoints retain completed histories but remain unqualified until the
    whole authored panel and actual model retirement succeed. An interrupted
    unfinished history is retained separately before that same request restarts;
    completed teacher inputs and numerical observations are never regenerated.
    """
    from python.reference import create_reference_model
    from python.reference.generate_qwen35_pipeline_snapshots import run_prefill_and_decode, write_metadata
    from model_kld_corpus import unchanged
    import uuid
    if not callable(create_reference_model):
        raise RuntimeError('registered CPU/FP32 PyTorch reference implementations are unavailable')
    key = reference_key(row, authored)
    destination = root / key
    root.mkdir(parents=True, exist_ok=True)
    lease_path = Path(tempfile.gettempdir()) / 'llaminar-production-parity-reference-generation.lock'
    descriptor = os.open(lease_path, os.O_CREAT | os.O_CLOEXEC | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, 'r+') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        receipt = destination / 'references.json'
        if destination.exists():
            value = json.loads(receipt.read_text())
            if (value.get('schema') != 'llaminar.release-panel-references.v1' or value.get('key') != key
                    or value.get('authored_panel_digest') != digest(authored)):
                raise ValueError('incompatible frozen reference pack: ' + str(destination))
            if value.get('complete') is True:
                if value.get('reference_owner_retired') is not True:
                    raise ValueError('complete reference pack has no retired owner')
                return destination, value
        else:
            destination.mkdir()
            value = dict(schema='llaminar.release-panel-references.v1', key=key, complete=False,
                         reference_owner_retired=False, authored_panel_digest=digest(authored), histories=[])
        histories = value['histories']
        if [h['id'] for h in histories] != [c['name'] for c in authored['cases'][:len(histories)]]:
            raise ValueError('reference checkpoint reordered or duplicated authored histories')
        value['reference_owner_retired'] = False
        write_json(receipt, value)
        pins, model = source_pins(row), None
        try:
            kwargs = {'cache_bytes': 0} if row['reference_family'] == 'qwen4exp' else {}
            model = create_reference_model(row['reference_family'], row['configuration']['model'], **kwargs)
            vocabulary = int(model.hf_model.config.vocab_size)
            seen = set()
            for index, case in enumerate(authored['cases']):
                directory = destination / case['name']
                depth = case.get('decode_rows', authored['decode_steps'])
                if index < len(histories):
                    original = histories[index]
                    if (original['authored_prompt_digest'] != digest(case) or original['vocabulary'] != vocabulary
                            or original['decode_rows'] != depth or len(original['continuation_ids']) != depth + 1
                            or sha(directory / 'metadata.txt') != original['metadata_sha256']
                            or tuple(original['prompt_ids']) in seen):
                        raise ValueError('completed frozen reference history changed')
                    seen.add(tuple(original['prompt_ids']))
                    continue
                if directory.exists():
                    incomplete = destination / 'incomplete'
                    incomplete.mkdir(exist_ok=True)
                    directory.rename(incomplete / (case['name'] + '-' + uuid.uuid4().hex))
                prompt, expected = case['prompt'], None
                if 'context_tokens' in case:
                    expected = model.tokenizer(prompt)['input_ids'][:case['context_tokens']]
                    if len(expected) != case['context_tokens']:
                        raise ValueError('authored context text cannot supply the declared boundary')
                    prompt = model.tokenizer.decode(expected, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                elif row['reference_family'] == 'qwen4exp':
                    expected = case.get('expected_prompt_ids')
                _, tokens, teachers = run_prefill_and_decode(model, prompt, depth, directory, expected_token_ids=expected)
                if tuple(tokens) in seen or len(teachers) != depth + 1:
                    raise ValueError('duplicate prompt or incomplete frozen teacher history')
                seen.add(tuple(tokens))
                extra = []
                if row['reference_family'] == 'qwen4exp':
                    from python.reference.generate_qwen4exp_pipeline_snapshots import reference_fields
                    extra = reference_fields(model)
                write_metadata(directory, row['configuration']['model'], model, prompt, tokens,
                               depth, teachers, extra_metadata_lines=extra)
                unchanged(pins)
                histories.append(dict(id=case['name'], context_group=case['group'], prompt=prompt,
                                      prompt_ids=tokens, continuation_ids=teachers,
                                      decode_rows=depth, vocabulary=vocabulary, authored_prompt_digest=digest(case),
                                      metadata_sha256=sha(directory / 'metadata.txt')))
                write_json(receipt, value)
            unchanged(pins)
        finally:
            if model is not None:
                try:
                    model.close()
                except Exception as error:
                    raise ReferenceRetirementError('original PyTorch reference owner did not retire') from error
                value['reference_owner_retired'] = True
                write_json(receipt, value)
        if reference_key(row, authored) != key:
            raise ValueError('original source or reference implementation changed during collection')
        value['complete'] = True
        write_json(receipt, value)
        return destination, value


def score_history(directory: Path, reference: Path, history: dict, row: dict, binding: dict) -> list[dict]:
    """Score actual full-vocabulary rows and require identical repeated replays."""
    import numpy as np
    depth, vocabulary = history['decode_rows'], history['vocabulary']
    observations = defaultdict(list)
    for path in sorted(directory.rglob('llaminar_snapshots/**/manifest.csv')):
        with path.open() as source:
            records = list(csv.DictReader(source))
        for record in records:
            if record['key'] != 'LM_HEAD':
                continue
            phase, offset = record['phase'].lower(), int(record['step'])
            if phase not in ('prefill', 'decode') or (phase == 'prefill' and offset != -1) or (phase == 'decode' and offset not in range(depth)):
                raise ValueError('unexpected native panel row coordinate')
            elements = int(record['elements'])
            payload = Path(record['file'])
            if (record['scalar_type'] != 'FP32' or int(record['exported_elements']) != elements or
                    elements < vocabulary or elements % vocabulary or payload.stat().st_size != elements * 4):
                raise ValueError('native panel row is partial, trimmed or has the wrong vocabulary')
            values = np.memmap(payload, dtype='<f4', mode='r')[-vocabulary:]
            if not np.isfinite(values).all():
                raise ValueError('nonfinite native final logits')
            observations[(phase, offset)].append(np.array(values, copy=True))
    expected = [('prefill', -1)] + [('decode', i) for i in range(depth)]
    if set(observations) != set(expected):
        raise ValueError('missing or extra native frozen-history observations')
    result = []
    for phase, offset in expected:
        copies = observations[(phase, offset)]
        if any(not np.array_equal(copies[0].view('u4'), other.view('u4')) for other in copies[1:]):
            raise ValueError('reset or participant replay changed the exact final-logit row')
        name = 'LM_HEAD.npy' if phase == 'prefill' else f'decode_step{offset}_LM_HEAD.npy'
        gold = np.load(reference / name, allow_pickle=False)
        if gold.dtype != np.float32 or gold.shape[-1] != vocabulary:
            raise ValueError('reference panel omitted the original complete FP32 vocabulary')
        metric = full_vocabulary_metrics(gold.reshape(-1, vocabulary)[-1], copies[0], vocabulary=vocabulary)
        maximum = binding['native_limits']['prefill_maximum' if phase == 'prefill' else 'decode_maximum']
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError('canonical model omitted its numerical acceptance budget')
        result.append(dict(model=row['model_key'], case=row['case'], history=history['id'],
                           context_group=history['context_group'], phase=phase, decode_offset=offset,
                           prompt_tokens=len(history['prompt_ids']),
                           logical_position=len(history['prompt_ids']) - 1 if phase == 'prefill' else len(history['prompt_ids']) + offset,
                           kl_nats=metric['kl_nats'], top1_same=int(metric['top1_same']),
                           top5_overlap=metric['top5_overlap'], total_variation=metric['total_variation'],
                           maximum_kl=maximum))
    return result


def summarize(rows: list[dict]) -> list[dict]:
    """Give each prompt equal weight; retain phase, group and offset boundaries."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for offset in ({row['decode_offset'], 'all'} if row['phase'] == 'decode' else {-1}):
            key = (row['model'], row['case'], row['context_group'], row['phase'], str(offset))
            groups[key][row['history']].append(row)
    result = []
    for key, prompts in sorted(groups.items()):
        item = dict(zip(('model', 'case', 'context_group', 'phase', 'decode_offset'), key))
        item['prompts'] = len(prompts)
        for metric in ('kl_nats', 'top1_same', 'top5_overlap'):
            item['mean_' + metric] = math.fsum(math.fsum(r[metric] for r in values) / len(values)
                                                  for values in prompts.values()) / len(prompts)
        item['passed'] = all(r['kl_nats'] < r['maximum_kl'] for values in prompts.values() for r in values)
        result.append(item)
    return result


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Retain exact row identities and round-trippable numeric observations."""
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args) -> dict:
    """Run every selected cell/history through the canonical registered lifecycle."""
    from model_parity_inventory import discover, export_manifest, InventoryScope
    from types import SimpleNamespace
    import run_production_parity_campaigns as parity
    import torch
    from model_kld_corpus import physical_workers
    torch.set_num_threads(physical_workers())
    torch.set_num_interop_threads(1)
    selected = discover(SimpleNamespace(build_dir=args.build_dir, manifest=None, backend='.*',
                         campaign='.*', cell='.*'), InventoryScope.ALL)
    inventory = export_manifest(selected, args.source_revision, InventoryScope.ALL)
    blessed = json.loads(args.manifest.read_text())
    plan, authored = project(inventory, blessed, args.source_revision), panel()
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(schema=SCHEMA, complete=False, passed=False, source_revision=args.source_revision,
                  cpu_isa=args.cpu_isa, runtime_image=args.runtime_image, manifest_digest=digest(blessed),
                  plan_digest=digest(plan), panel_digest=digest(authored), cells=[], failures={},
                  prerequisites_digest=digest(json.loads(args.prerequisites_report.read_text())))
    result.update(acceptance_policy='initial_absolute_canonical_model_limits',
                  acceptance_scope=SCOPE, calibrated=False)
    rows = []
    write_json(args.output / 'panel.json', result)
    if parity.prepare_model_fixture(args.build_dir, None)[0] != 0:
        raise ValueError('canonical real-model fixture preparation failed')
    write_json(args.output / 'native-inventory.json', inventory)
    for row in plan:
        cell = dict(case=row['case'], model=row['model_key'], complete=False, passed=False, histories=[])
        result['cells'].append(cell)
        try:
            reference, pack = references(row, authored, args.reference_cache)
            cell['reference_key'] = pack['key']
            for history in pack['histories']:
                lane = args.output / 'native' / digest(row['case']) / history['id']
                lane.mkdir(parents=True)
                descriptor = dict(schema='llaminar.accuracy-panel-history.v1', canonical_cell=row['case'],
                                  model=row['configuration']['model'], reference_scope='full_stages',
                                  reference_arithmetic='cpu_fp32', reference_execution='incremental_cached',
                                  reference_directory=str(reference / history['id']),
                                  **{key: value for key, value in history.items() if key not in ('id', 'context_group')})
                write_json(lane / 'history.json', descriptor)
                environment = dict(os.environ, LLAMINAR_ACCURACY_PANEL_HISTORY=str(lane / 'history.json'),
                                   LLAMINAR_ACCURACY_PANEL_SHA256=sha(lane / 'history.json'))
                command = [sys.executable, str(ROOT / 'scripts/ci/run_production_parity_campaigns.py'),
                           '--build-dir', str(args.build_dir), '--installed-build-receipt', '/src/installed-tests.json',
                           '--reuse-passed-preflight-report', str(args.prerequisites_report),
                           '--exact-cell', row['case'], '--model-ramdisk-root', str(args.model_ramdisk_root),
                           '--persistent-model-cache-dir', 'cache', '--report', str(lane / 'run.json')]
                with (lane / 'run.log').open('w') as log:
                    executed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                report = json.loads((lane / 'run.json').read_text())
                native = report.get('result') or {}
                directories = native.get('artifact_directories', [])
                if (executed.returncode or native.get('return_code') != 0 or native.get('artifact_contract_passed') is not True
                        or report.get('preflight_return_code') != 0 or len(directories) != 1):
                    raise ValueError('canonical full-stage parity failed: ' + str(lane / 'run.log'))
                directory = Path(directories[0])
                binding = json.loads((directory / 'accuracy_panel_binding.json').read_text())
                if {key: value for key, value in binding.items() if key not in ('native_limits', 'descriptor_sha256')} != descriptor or binding['descriptor_sha256'] != environment['LLAMINAR_ACCURACY_PANEL_SHA256']:
                    raise ValueError('native fixture changed the original frozen-history handoff')
                if sha(reference / history['id'] / 'metadata.txt') != history['metadata_sha256']:
                    raise ValueError('reference changed during native parity execution')
                observations = score_history(directory, reference / history['id'], history, row, binding)
                rows.extend(observations)
                proof = lane / 'evidence'
                proof.mkdir()
                for source in [*directory.glob('*.csv'), directory / 'accuracy_panel_binding.json']:
                    shutil.copyfile(source, proof / source.name)
                shutil.copyfile(reference / history['id'] / 'metadata.txt', proof / 'reference-metadata.txt')
                # The source-bound prerequisite report is retained once per
                # ISA. Do not replicate its complete inventory in every row.
                native_proof = {key: report[key] for key in ('gtest_case', 'preflight_return_code',
                                                             'fixture_return_code', 'model_staging_return_code')}
                native_proof['result'] = {key: native[key] for key in ('return_code', 'artifact_contract_passed',
                    'outcome', 'gtest_cases', 'validated_artifact_file_count')}
                cell['histories'].append(dict(id=history['id'], passed=True, binding=binding,
                                             rows=len(observations), native_report=native_proof,
                                             evidence_files={p.name: sha(p) for p in sorted(proof.iterdir())}))
            cell['complete'] = cell['passed'] = True
        except ReferenceRetirementError as error:
            result['failures'][row['case']] = str(error)
            write_json(args.output / 'panel.json', result)
            raise
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            result['failures'][row['case']] = str(error)
            # Retain partial rows, then retire this whole installed companion.
            # A failed native receipt cannot authorize more model/device work.
            break
        write_json(args.output / 'panel.json', result)
    summary = summarize(rows)
    write_csv(args.output / 'accuracy-rows.csv', CSV_FIELDS, rows)
    write_csv(args.output / 'accuracy-summary.csv', list(summary[0]) if summary else ['model'], summary)
    result.update(complete=all(cell['complete'] for cell in result['cells']),
                  passed=bool(summary) and all(cell['passed'] for cell in result['cells']) and all(r['passed'] for r in summary),
                  summary=summary, rows=rows,
                  files={name: sha(args.output / name) for name in ('accuracy-rows.csv', 'accuracy-summary.csv')})
    write_json(args.output / 'panel.json', result)
    return result


def companion(args) -> int:
    """Use the existing cache owner and installed-test lifecycle inside the driver.

    ARC mounts the host cache read-only in the runner pod. Only this existing
    Docker control boundary may acquire its writer lease and create the sibling
    reference cache. Release that lease before any native campaign acquires it.
    """
    from types import SimpleNamespace
    import run_production_parity_campaigns as parity
    import run_production_pipeline as pipeline
    images = json.loads(args.images.read_text())
    with parity.model_staging_workspace(args.model_ramdisk_root, Path('cache'), None) as workspace:
        references = workspace.root / 'release-accuracy-references'
        references.mkdir(exist_ok=True)
    build = SimpleNamespace(models=args.models, model_ramdisk_root=args.model_ramdisk_root,
                            reference_cache_root=references)
    pair = json.loads((args.work / 'images.json').read_text())
    pipeline.require_image(images[pipeline.ImageRole.TEST_RUNNER.value], pair['source'], args.cpu_isa,
                           pipeline.ImageRole.TEST_RUNNER)
    pipeline.run_test_runner(images, ['python3', '-B', 'scripts/ci/release_accuracy_panels.py', 'run',
        '--build-dir', 'build_v2_integration', '--manifest', '/ci-results/manifest.json',
        '--prerequisites-report', '/ci-results/prerequisites/prerequisites.json',
        '--source-revision', pair['source']['revision'], '--cpu-isa', args.cpu_isa,
        '--runtime-image', pair['images'][args.cpu_isa]['id'],
        '--model-ramdisk-root', str(args.model_ramdisk_root), '--output', '/ci-results/panel'],
        build, args.work, 'accuracy-native.log')
    return 0


def _load_frozen_prompts(prompts_path: Path, include_boundaries: bool, max_cases: int | None) -> tuple[list[dict], int]:
    """Load authored frozen-history prompts from qfn_accuracy_prompts.json or release_accuracy_prompts.json."""
    defn = json.loads(prompts_path.read_text())
    if defn.get('schema') == 'llaminar.release-accuracy-prompts.v1':
        base = json.loads((prompts_path.parent / defn['base_panel']).read_text())
        default_depth = int(base['decode_steps'])
        cases = [dict(c) for c in base['cases']]
        if include_boundaries:
            ctx_text = defn['context_text'] * int(defn['context_repetitions'])
            for c in defn['context_cases']:
                cases.append(dict(c, prompt=ctx_text))
    elif defn.get('schema') == 'llaminar.qfn-accuracy-prompts.v1':
        default_depth = int(defn['decode_steps'])
        cases = [dict(c) for c in defn['cases']]
    else:
        raise ValueError(f'Unsupported prompts schema in {prompts_path}')
    if max_cases is not None:
        cases = cases[:max_cases]
    return cases, default_depth


def collect_frozen(args) -> dict:
    """Collect independent CPU/FP32 exact-GGUF golden reference logits for a qwen4exp model (e.g., Qwen4-35B-A3B).

    Consumes incremental cached prefill + D teacher-forced decode steps, validates
    zero NaNs/Infs and complete full-vocabulary FP32 banks, retires the reference
    model cleanly, and publishes workload.json (llaminar.qwen4exp-frozen-history.v1)
    and reference/reference.json for native llaminar_model_kld_canary certification.
    """
    import numpy as np
    import torch
    from model_kld_corpus import identity
    from python.reference import create_reference_model
    from python.reference.qwen4exp import Qwen4ExpCache

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model_path = Path(args.model).resolve(strict=True)
    out_dir = Path(args.output).resolve()
    ref_dir = out_dir / 'reference'
    if out_dir.exists() and not args.resume:
        raise FileExistsError(f'Output directory must be fresh (or pass --resume): {out_dir}')
    ref_dir.mkdir(parents=True, exist_ok=True)

    model_key = args.model_key or FROZEN_PANEL_MODELS.get(model_path.name, ('qwen4exp', 'qwen4exp'))[0]
    ref = create_reference_model('qwen4exp', str(model_path), cache_bytes=args.cache_mb * 1024 * 1024)
    try:
        vocab = int(ref.vocab_size)
        raw_cases, default_depth = _load_frozen_prompts(Path(args.prompts), args.include_boundaries, args.max_cases)
        decode_rows_override = args.decode_rows
        authored_cases = []
        seen_prompts = set()
        for c in raw_cases:
            ids = list(ref.tokenizer(c['prompt'], add_special_tokens=False)['input_ids'])
            if 'context_tokens' in c:
                ids = ids[:int(c['context_tokens'])]
                if len(ids) != int(c['context_tokens']):
                    raise ValueError(f"Prompt {c['name']} could not supply {c['context_tokens']} tokens")
            if not ids:
                raise ValueError(f"Prompt {c['name']} tokenized to empty sequence")
            if tuple(ids) in seen_prompts:
                raise ValueError(f"Duplicate tokenized prompt in frozen panel: {c['name']}")
            seen_prompts.add(tuple(ids))
            authored_cases.append({
                'id': c['name'],
                'context_group': c['group'],
                'prompt': c['prompt'],
                'prompt_ids': [int(t) for t in ids],
                'decode_rows': int(decode_rows_override if decode_rows_override is not None else c.get('decode_rows', default_depth)),
            })

        checkpoint_path = ref_dir / 'checkpoint.json'
        completed = {}
        if args.resume and checkpoint_path.is_file():
            ckpt = json.loads(checkpoint_path.read_text())
            if ckpt.get('model') == str(model_path) and ckpt.get('vocabulary') == vocab:
                for entry in ckpt.get('cases', []):
                    bank_file = Path(entry['ref']['logits_file'])
                    expected_bytes = (1 + entry['workload']['decode_rows']) * vocab * 4
                    if bank_file.is_file() and bank_file.stat().st_size == expected_bytes:
                        completed[entry['workload']['id']] = entry

        workload_cases, ref_cases = [], []
        for idx, case in enumerate(authored_cases):
            cid = case['id']
            prompt_ids = case['prompt_ids']
            decode_rows = case['decode_rows']
            if cid in completed and completed[cid]['workload']['prompt_ids'] == prompt_ids and completed[cid]['workload']['decode_rows'] == decode_rows:
                workload_cases.append(completed[cid]['workload'])
                ref_cases.append(completed[cid]['ref'])
                print(f'[{model_key}-kld collect] ({idx + 1}/{len(authored_cases)}) {cid}: resumed from checkpoint', flush=True)
                continue

            print(f'[{model_key}-kld collect] ({idx + 1}/{len(authored_cases)}) {cid}: '
                  f'prompt={len(prompt_ids)} tok, decode_rows={decode_rows}', flush=True)
            cache = Qwen4ExpCache()
            rows_f32 = []
            teachers = []
            top5_preview = []
            with torch.no_grad():
                out = ref.forward(prompt_ids, capture_stages=[], clear_snapshots=True,
                                  past_key_values=cache, use_cache=True)
                cache = out['past_key_values']
                pf_logits = np.asarray(out['logits'][0, -1], dtype=np.float32)
                if pf_logits.shape != (vocab,) or not np.isfinite(pf_logits).all():
                    raise ValueError(f'Nonfinite or malformed prefill reference logits for {cid}')
                rows_f32.append(pf_logits.copy())
                next_tok = int(np.argmax(pf_logits))
                teachers.append(next_tok)
                top5_ids = np.argsort(-pf_logits)[:5].tolist()
                top5_preview.append([ref.tokenizer.decode([t]) for t in top5_ids])
                for step in range(decode_rows):
                    out = ref.forward([next_tok], capture_stages=[], clear_snapshots=True,
                                      past_key_values=cache, use_cache=True)
                    cache = out['past_key_values']
                    d_logits = np.asarray(out['logits'][0, -1], dtype=np.float32)
                    if d_logits.shape != (vocab,) or not np.isfinite(d_logits).all():
                        raise ValueError(f'Nonfinite or malformed decode step {step} reference logits for {cid}')
                    rows_f32.append(d_logits.copy())
                    next_tok = int(np.argmax(d_logits))
                    teachers.append(next_tok)

            bank = np.stack(rows_f32, axis=0).astype('<f4', copy=False)
            if bank.shape != (1 + decode_rows, vocab):
                raise ValueError(f'Unexpected reference bank shape for {cid}: {bank.shape}')
            bank_path = ref_dir / f'{cid}.f32'
            bank.tofile(bank_path)
            decoded_cont = ref.tokenizer.decode(teachers)
            print(f'  -> prefill top5={top5_preview[0]} | greedy_cont={decoded_cont!r}', flush=True)

            wl_entry = {
                'id': cid,
                'context_group': case['context_group'],
                'prompt_ids': prompt_ids,
                'continuation_ids': teachers,
                'decode_rows': decode_rows,
            }
            ref_entry = {
                'id': cid,
                'context_group': case['context_group'],
                'rows': int(bank.shape[0]),
                'vocabulary': vocab,
                'logits_file': str(bank_path),
                'logits_sha256': sha(bank_path),
                'prefill_top5_tokens': top5_preview[0],
                'greedy_continuation_text': decoded_cont,
            }
            workload_cases.append(wl_entry)
            ref_cases.append(ref_entry)
            completed[cid] = {'workload': wl_entry, 'ref': ref_entry}
            write_json(checkpoint_path, {
                'model': str(model_path), 'vocabulary': vocab,
                'cases': [completed[c['id']] for c in authored_cases if c['id'] in completed],
            })
        geometry = {
            'architecture': 'qwen4exp',
            'main_layers': int(ref.main_layers),
            'predictor_layers': int(ref.predictor_layers),
            'embedding_length': int(ref.width),
            'residual_width': int(ref.width * ref.branches),
            'head_count': int(ref.head_count),
            'kv_head_count': int(ref.kv_head_count),
            'ssm_group_count': int(ref.ssm_group_count),
            'ssm_dt_rank': int(ref.ssm_dt_rank),
            'expert_count': int(ref.expert_count),
            'expert_used_count': int(ref.expert_used_count),
            'moe_intermediate_size': int(ref.moe_intermediate_size),
            'vocab_size': vocab,
        }
    finally:
        ref.close()

    workload_doc = {
        'schema': QWEN4EXP_FROZEN_WORKLOAD_SCHEMA,
        'model_key': model_key,
        'model': str(model_path),
        'model_identity': identity(model_path),
        'vocabulary': vocab,
        'geometry': geometry,
        'cases': workload_cases,
    }
    workload_path = out_dir / 'workload.json'
    write_json(workload_path, workload_doc)
    ref_doc = {
        'schema': QWEN4EXP_FROZEN_REFERENCE_SCHEMA,
        'model_key': model_key,
        'model': str(model_path),
        'model_identity': identity(model_path),
        'vocabulary': vocab,
        'geometry': geometry,
        'threads': args.threads,
        'execution': 'incremental_cached',
        'reference_arithmetic': 'cpu_fp32',
        'reference_owner_retired': True,
        'complete': True,
        'workload_sha256': sha(workload_path),
        'cases': ref_cases,
    }
    write_json(ref_dir / 'reference.json', ref_doc)
    print(f'[{model_key}-kld collect] Done: {len(ref_cases)} histories written to {out_dir}', flush=True)
    return ref_doc


def _load_f32_bank(path: Path, rows: int, vocab: int):
    """Read and validate one complete FP32 full-vocabulary logit bank."""
    import numpy as np
    arr = np.fromfile(path, dtype='<f4')
    if arr.size != rows * vocab:
        raise ValueError(f'Logit bank {path} has {arr.size} floats, expected {rows * vocab}')
    bank = arr.reshape(rows, vocab)
    if not np.isfinite(bank).all():
        raise ValueError(f'Nonfinite logits in bank {path}')
    return bank


def score_frozen(args) -> dict:
    """Score native llaminar_model_kld_canary observation against CPU/FP32 golden reference in FP64.

    Enforces complete row coverage, byte-identical per-history reset replay,
    separate prefill and decode prompt-balanced aggregation (via summarize()),
    and explicit mean/per-offset/single-row/tail/top-1/top-5 guards.
    """
    workload = json.loads(Path(args.workload).read_text())
    reference = json.loads(Path(args.reference).read_text())
    obs = json.loads(Path(args.observation).read_text())

    if workload.get('schema') != QWEN4EXP_FROZEN_WORKLOAD_SCHEMA:
        raise ValueError(f"Invalid workload schema: {workload.get('schema')}")
    if reference.get('schema') != QWEN4EXP_FROZEN_REFERENCE_SCHEMA or not reference.get('complete') or not reference.get('reference_owner_retired'):
        raise ValueError('Reference receipt is invalid, incomplete, or did not retire its owner')
    if obs.get('schema') != QWEN4EXP_FROZEN_OBSERVATION_SCHEMA:
        raise ValueError(f"Invalid observation schema: {obs.get('schema')}")
    if not obs.get('complete') or not obs.get('native_retired') or not obs.get('reset_byte_equal'):
        raise ValueError('Observation is incomplete, unretired, or failed byte-equal reset replay')

    vocab = int(workload['vocabulary'])
    if int(reference['vocabulary']) != vocab:
        raise ValueError('Reference vocabulary mismatch')
    model_key = workload.get('model_key', 'qwen4-35b-a3b')

    obs_by_id = {c['history_id']: c for c in obs.get('cases', [])}
    ref_by_id = {c['id']: c for c in reference.get('cases', [])}
    reset_by_id = {c['history_id']: c for c in obs.get('reset_cases', [])}
    expected_ids = [c['id'] for c in workload['cases']]
    if set(obs_by_id) != set(expected_ids) or set(ref_by_id) != set(expected_ids):
        raise ValueError('Observation or reference is missing/extra frozen histories')
    if set(reset_by_id) != set(expected_ids) or any(not r.get('byte_equal') for r in reset_by_id.values()):
        raise ValueError('Missing or non-byte-equal per-history reset replay record')

    scored_rows = []
    for case in workload['cases']:
        cid = case['id']
        decode_rows = int(case['decode_rows'])
        total_rows = 1 + decode_rows
        ref_path = Path(ref_by_id[cid]['logits_file'])
        if 'logits_sha256' in ref_by_id[cid] and sha(ref_path) != ref_by_id[cid]['logits_sha256']:
            raise ValueError(f'Reference logit bank changed after collection: {cid}')
        ref_bank = _load_f32_bank(ref_path, total_rows, vocab)
        cand_bank = _load_f32_bank(Path(obs_by_id[cid]['logits_file']), total_rows, vocab)
        for row_idx in range(total_rows):
            is_decode = row_idx > 0
            offset = row_idx - 1 if is_decode else -1
            m = full_vocabulary_metrics(ref_bank[row_idx], cand_bank[row_idx], vocabulary=vocab)
            max_kl = args.decode_max_row_kl if is_decode else args.prefill_max_row_kl
            scored_rows.append({
                'model': model_key,
                'case': args.topology,
                'history': cid,
                'context_group': case['context_group'],
                'phase': 'decode' if is_decode else 'prefill',
                'decode_offset': offset,
                'prompt_tokens': len(case['prompt_ids']),
                'logical_position': len(case['prompt_ids']) - 1 + row_idx,
                'kl_nats': float(m['kl_nats']),
                'top1_same': int(bool(m['top1_same'])),
                'top5_overlap': float(m['top5_overlap']),
                'total_variation': float(m['total_variation']),
                'maximum_kl': float(max_kl),
            })

    summary = summarize(scored_rows)
    prefill_rows = [r for r in scored_rows if r['phase'] == 'prefill']
    decode_rows_list = [r for r in scored_rows if r['phase'] == 'decode']

    def _phase_stats(phase_rows: list[dict], mean_limit: float, row_limit: float, tail_threshold: float, max_tail_frac: float, min_top1: float) -> dict:
        by_hist = defaultdict(list)
        for r in phase_rows:
            by_hist[r['history']].append(r)
        mean_kl = math.fsum(math.fsum(r['kl_nats'] for r in vs) / len(vs) for vs in by_hist.values()) / len(by_hist)
        mean_tv = math.fsum(math.fsum(r['total_variation'] for r in vs) / len(vs) for vs in by_hist.values()) / len(by_hist)
        mean_top1 = math.fsum(math.fsum(r['top1_same'] for r in vs) / len(vs) for vs in by_hist.values()) / len(by_hist)
        mean_top5 = math.fsum(math.fsum(r['top5_overlap'] for r in vs) / len(vs) for vs in by_hist.values()) / len(by_hist)
        worst_row = max(phase_rows, key=lambda r: r['kl_nats'])
        tail_count = sum(1 for r in phase_rows if r['kl_nats'] > tail_threshold)
        tail_fraction = tail_count / len(phase_rows)
        checks = {
            'mean_kl_ok': mean_kl < mean_limit,
            'max_row_kl_ok': worst_row['kl_nats'] <= row_limit,
            'tail_fraction_ok': tail_fraction <= max_tail_frac,
            'top1_ok': mean_top1 >= min_top1,
            'top5_ok': mean_top5 >= args.min_top5,
        }
        return {
            'prompts': len(by_hist),
            'rows': len(phase_rows),
            'mean_kl_nats': mean_kl,
            'mean_total_variation': mean_tv,
            'mean_top1_same': mean_top1,
            'mean_top5_overlap': mean_top5,
            'max_row_kl_nats': worst_row['kl_nats'],
            'worst_row': {'history': worst_row['history'], 'decode_offset': worst_row['decode_offset'], 'kl_nats': worst_row['kl_nats']},
            'tail_threshold_nats': tail_threshold,
            'tail_count': tail_count,
            'tail_fraction': tail_fraction,
            'limits': {'mean_kl_nats': mean_limit, 'max_row_kl_nats': row_limit,
                       'max_tail_fraction': max_tail_frac, 'min_top1': min_top1, 'min_top5': args.min_top5},
            'checks': checks,
            'passed': all(checks.values()),
        }

    prefill_min_top1 = args.min_top1 if args.min_top1 is not None else args.prefill_min_top1
    decode_min_top1 = args.min_top1 if args.min_top1 is not None else args.decode_min_top1
    prefill_stats = _phase_stats(prefill_rows, args.prefill_max_mean_kl, args.prefill_max_row_kl,
                                 args.tail_threshold_kl, args.max_tail_fraction, prefill_min_top1)
    decode_stats = _phase_stats(decode_rows_list, args.decode_max_mean_kl, args.decode_max_row_kl,
                                args.tail_threshold_kl, args.max_tail_fraction, decode_min_top1)
    passed = prefill_stats['passed'] and decode_stats['passed'] and all(s['passed'] for s in summary)

    score_doc = {
        'schema': QWEN4EXP_FROZEN_SCORE_SCHEMA,
        'model_key': model_key,
        'topology': args.topology,
        'model': workload['model'],
        'vocabulary': vocab,
        'histories': len(workload['cases']),
        'reset_byte_equal': True,
        'calibrated': False,
        'passed': passed,
        'actual_rank_plan': obs.get('actual_rank_plan'),
        'prefill': prefill_stats,
        'decode': decode_stats,
        'summary': summary,
        'rows': scored_rows,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(out_path, score_doc)
        write_csv(out_path.with_suffix('.rows.csv'), CSV_FIELDS, scored_rows)
        write_csv(out_path.with_suffix('.summary.csv'), list(summary[0]) if summary else ['model'], summary)

    print(f"[{model_key} | {args.topology}] histories={len(workload['cases'])} vocab={vocab} "
          f"reset_byte_equal=True passed={passed}")
    print(f"  PREFILL: mean_kl={prefill_stats['mean_kl_nats']:.6e} max_row={prefill_stats['max_row_kl_nats']:.6e} "
          f"top1={prefill_stats['mean_top1_same']*100:.2f}% top5={prefill_stats['mean_top5_overlap']*100:.2f}% "
          f"tv={prefill_stats['mean_total_variation']:.6e} tail={prefill_stats['tail_fraction']*100:.1f}%")
    print(f"  DECODE : mean_kl={decode_stats['mean_kl_nats']:.6e} max_row={decode_stats['max_row_kl_nats']:.6e} "
          f"top1={decode_stats['mean_top1_same']*100:.2f}% top5={decode_stats['mean_top5_overlap']*100:.2f}% "
          f"tv={decode_stats['mean_total_variation']:.6e} tail={decode_stats['tail_fraction']*100:.1f}%")
    for s in summary:
        print(f"    phase={s['phase']:7s} offset={str(s['decode_offset']):4s} group={s['context_group']} "
              f"mean_kl={s['mean_kl_nats']:.6e} top1={s['mean_top1_same']*100:.2f}% top5={s['mean_top5_overlap']*100:.2f}%")
    return score_doc


def main(argv=None) -> int:
    """Execute only inside the exact-source full-matrix installed test companion or frozen-panel CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    observer = operations.add_parser('run', help='observe in the exact installed full-matrix test companion')
    observer.add_argument('--build-dir', type=Path, required=True)
    observer.add_argument('--manifest', type=Path, required=True)
    observer.add_argument('--prerequisites-report', type=Path, required=True)
    observer.add_argument('--source-revision', required=True)
    observer.add_argument('--runtime-image', required=True)
    observer.add_argument('--reference-cache', type=Path, default=Path('/reference-cache/release-panels'))
    observer.add_argument('--output', type=Path, required=True)
    controller = operations.add_parser('companion', help='delegate to the installed companion as the existing cache owner')
    controller.add_argument('--images', type=Path, required=True)
    controller.add_argument('--work', type=Path, required=True)
    controller.add_argument('--models', type=Path, required=True)
    for operation in (observer, controller):
        operation.add_argument('--cpu-isa', choices=('AVX512', 'AVX2'), required=True)
        operation.add_argument('--model-ramdisk-root', type=Path, required=True)

    collector = operations.add_parser('collect-frozen', help='collect CPU/FP32 exact-GGUF golden reference for qwen4exp (Qwen4-35B-A3B)')
    collector.add_argument('--model', type=Path, required=True)
    collector.add_argument('--output', type=Path, required=True)
    collector.add_argument('--prompts', type=Path, default=ROOT / 'scripts/ci/qfn_accuracy_prompts.json')
    collector.add_argument('--model-key', default=None)
    collector.add_argument('--include-boundaries', action='store_true')
    collector.add_argument('--max-cases', type=int, default=None)
    collector.add_argument('--decode-rows', type=int, default=None)
    collector.add_argument('--threads', type=int, default=16)
    collector.add_argument('--cache-mb', type=int, default=1024)
    collector.add_argument('--resume', action='store_true')

    scorer = operations.add_parser('score-frozen', help='score native llaminar_model_kld_canary observation against qwen4exp golden reference')
    scorer.add_argument('--workload', type=Path, required=True)
    scorer.add_argument('--reference', type=Path, required=True)
    scorer.add_argument('--observation', type=Path, required=True)
    scorer.add_argument('--topology', required=True)
    scorer.add_argument('--output', type=Path, default=None)
    scorer.add_argument('--prefill-max-mean-kl', type=float, default=0.05)
    scorer.add_argument('--decode-max-mean-kl', type=float, default=0.10)
    scorer.add_argument('--prefill-max-row-kl', type=float, default=1.0)
    scorer.add_argument('--decode-max-row-kl', type=float, default=1.2)
    scorer.add_argument('--tail-threshold-kl', type=float, default=0.25)
    scorer.add_argument('--max-tail-fraction', type=float, default=0.10)
    scorer.add_argument('--prefill-min-top1', type=float, default=0.75)
    scorer.add_argument('--decode-min-top1', type=float, default=0.875)
    scorer.add_argument('--min-top1', type=float, default=None)
    scorer.add_argument('--min-top5', type=float, default=0.80)

    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.operation == 'companion':
        return companion(args)
    if args.operation == 'collect-frozen':
        collect_frozen(args)
        return 0
    if args.operation == 'score-frozen':
        return 0 if score_frozen(args)['passed'] else 1
    return 0 if run(args)['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
