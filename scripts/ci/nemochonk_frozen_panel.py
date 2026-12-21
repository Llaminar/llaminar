#!/usr/bin/env python3
"""Collect and score the NemoChonk-Nano-95B frozen-history FP64 full-vocabulary KLD panel.

Follows the exact frozen-history accuracy-panel contract shared with QFN and
DeepSeek-V4 (.agents/llaminar-testing/references/accuracy-panels.md):
  - Independent exact-GGUF CPU/FP32 PyTorch reference (python/reference/nemochonk.py)
    consuming incremental cached prefill + teacher-forced decode;
  - Production native observation via `llaminar_model_kld_canary` using schema
    `llaminar.nemochonk-frozen-history.v1` (MTP off, prefix cache disabled,
    per-history byte-identical reset replay);
  - Complete 131,072-vocabulary FP32 logits scored in FP64 via
    `scripts/ci/full_vocabulary_metrics.py` and prompt-balanced prefill/decode
    aggregation via `scripts/ci/release_accuracy_panels.summarize`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/ci'))

from full_vocabulary_metrics import full_vocabulary_metrics
from model_kld_corpus import identity
from production_artifacts import write_json
from release_accuracy_panels import summarize

WORKLOAD_SCHEMA = 'llaminar.nemochonk-frozen-history.v1'
REFERENCE_SCHEMA = 'llaminar.nemochonk-frozen-reference.v1'
OBSERVATION_SCHEMA = 'llaminar.nemochonk-frozen-observation.v1'
SCORE_SCHEMA = 'llaminar.nemochonk-frozen-score.v1'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_gguf_bpe_encoder(meta: dict):
    """Exact BPE encoder from GGUF tokenizer.ggml.{tokens,merges,bos_token_id}."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    tokens = meta['tokenizer.ggml.tokens']
    merges_raw = meta.get('tokenizer.ggml.merges', [])
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    merges = []
    for m in merges_raw:
        if isinstance(m, bytes):
            m = m.decode('utf-8')
        parts = m.split(' ', 1)
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    bos = int(meta.get('tokenizer.ggml.bos_token_id', 1))

    def encode(text: str) -> list[int]:
        ids = tok.encode(text, add_special_tokens=False).ids
        return [bos] + list(ids)

    return encode


def load_authored_prompts(prompts_path: Path, include_boundaries: bool, max_cases: int | None) -> list[dict]:
    """Load authored panel prompts from scripts/ci/release_accuracy_prompts.json or qfn_accuracy_prompts.json."""
    defn = json.loads(prompts_path.read_text())
    if defn.get('schema') == 'llaminar.release-accuracy-prompts.v1':
        base = json.loads((prompts_path.parent / defn['base_panel']).read_text())
        cases = [dict(c) for c in base['cases']]
        if include_boundaries:
            ctx_text = defn['context_text'] * defn['context_repetitions']
            for c in defn['context_cases']:
                cases.append(dict(c, prompt=ctx_text))
    elif defn.get('schema') == 'llaminar.qfn-accuracy-prompts.v1':
        cases = [dict(c) for c in defn['cases']]
    else:
        raise ValueError(f'Unsupported prompts schema in {prompts_path}')
    if max_cases is not None:
        cases = cases[:max_cases]
    return cases


def cmd_collect(args: argparse.Namespace) -> int:
    import torch
    from python.reference import create_reference_model
    from python.reference.nemochonk import NemoChonkCache

    torch.set_num_threads(args.threads)
    model_path = Path(args.model).resolve(strict=True)
    out_dir = Path(args.output).resolve()
    ref_dir = out_dir / 'reference'
    if out_dir.exists():
        raise FileExistsError(f'Output directory must be fresh: {out_dir}')
    ref_dir.mkdir(parents=True)

    ref = create_reference_model('nemochonk', str(model_path), cache_bytes=args.cache_mb * 1024 * 1024)
    try:
        vocab = int(ref.vocab_size)
        if args.workload:
            wl = json.loads(Path(args.workload).read_text())
            authored_cases = wl['cases']
        else:
            encode = build_gguf_bpe_encoder(ref.meta)
            raw_cases = load_authored_prompts(Path(args.prompts), args.include_boundaries, args.max_cases)
            authored_cases = []
            seen_prompts = set()
            for c in raw_cases:
                ids = encode(c['prompt'])
                if 'context_tokens' in c:
                    ids = ids[:int(c['context_tokens'])]
                if tuple(ids) in seen_prompts:
                    continue
                seen_prompts.add(tuple(ids))
                authored_cases.append({
                    'id': c['name'],
                    'context_group': c['group'],
                    'prompt_ids': ids,
                    'decode_rows': args.decode_rows if args.decode_rows is not None else int(c.get('decode_rows', 4)),
                })

        workload_cases = []
        ref_cases = []
        for idx, case in enumerate(authored_cases):
            cid = case['id']
            prompt_ids = [int(t) for t in case['prompt_ids']]
            decode_rows = int(case['decode_rows'])
            given_teachers = case.get('continuation_ids')
            print(f'[nemochonk-kld collect] ({idx + 1}/{len(authored_cases)}) {cid}: '
                  f'prompt={len(prompt_ids)} tok, decode_rows={decode_rows}', flush=True)

            cache = NemoChonkCache()
            rows_f32 = []
            with torch.no_grad():
                pf_all, _, cache = ref.forward_trunk(torch.tensor([prompt_ids], dtype=torch.long), cache=cache)
                pf_logits = pf_all[0, -1].to(torch.float32).cpu().numpy()
                rows_f32.append(pf_logits)
                teachers = []
                next_tok = int(given_teachers[0]) if given_teachers else int(np.argmax(pf_logits))
                teachers.append(next_tok)
                for step in range(decode_rows):
                    d_all, _, cache = ref.forward_trunk(torch.tensor([[next_tok]], dtype=torch.long), cache=cache)
                    d_logits = d_all[0, -1].to(torch.float32).cpu().numpy()
                    rows_f32.append(d_logits)
                    next_tok = (int(given_teachers[step + 1])
                                if given_teachers and step + 1 < len(given_teachers)
                                else int(np.argmax(d_logits)))
                    teachers.append(next_tok)

            bank = np.stack(rows_f32, axis=0).astype(np.float32, copy=False)
            assert bank.shape == (1 + decode_rows, vocab), bank.shape
            bank_path = ref_dir / f'{cid}.f32'
            bank.tofile(bank_path)

            workload_cases.append({
                'id': cid,
                'context_group': case['context_group'],
                'prompt_ids': prompt_ids,
                'continuation_ids': teachers,
                'decode_rows': decode_rows,
            })
            ref_cases.append({
                'id': cid,
                'context_group': case['context_group'],
                'rows': int(bank.shape[0]),
                'vocabulary': vocab,
                'logits_file': str(bank_path),
                'logits_sha256': sha256_file(bank_path),
            })
    finally:
        ref.close()

    workload_doc = {
        'schema': WORKLOAD_SCHEMA,
        'model': str(model_path),
        'model_identity': identity(model_path),
        'vocabulary': vocab,
        'cases': workload_cases,
    }
    workload_path = out_dir / 'workload.json'
    write_json(workload_path, workload_doc)

    ref_doc = {
        'schema': REFERENCE_SCHEMA,
        'model': str(model_path),
        'model_identity': identity(model_path),
        'vocabulary': vocab,
        'threads': args.threads,
        'execution': 'incremental_cached',
        'workload_sha256': sha256_file(workload_path),
        'cases': ref_cases,
    }
    write_json(ref_dir / 'reference.json', ref_doc)
    print(f'[nemochonk-kld collect] Done: {len(ref_cases)} histories written to {out_dir}', flush=True)
    return 0


def load_bank(path: Path, rows: int, vocab: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size != rows * vocab:
        raise ValueError(f'Logit bank {path} has {arr.size} floats, expected {rows * vocab}')
    return arr.reshape(rows, vocab)


def cmd_score(args: argparse.Namespace) -> int:
    workload = json.loads(Path(args.workload).read_text())
    reference = json.loads(Path(args.reference).read_text())
    obs = json.loads(Path(args.observation).read_text())

    if workload.get('schema') != WORKLOAD_SCHEMA:
        raise ValueError('Invalid workload schema')
    if reference.get('schema') != REFERENCE_SCHEMA:
        raise ValueError('Invalid reference schema')
    if obs.get('schema') != OBSERVATION_SCHEMA:
        raise ValueError(f"Invalid observation schema: {obs.get('schema')}")
    if not obs.get('complete') or not obs.get('native_retired') or not obs.get('reset_byte_equal'):
        raise ValueError('Observation is incomplete or failed byte-equal reset replay')

    vocab = int(workload['vocabulary'])
    if int(reference['vocabulary']) != vocab:
        raise ValueError('Reference vocabulary mismatch')

    obs_by_id = {c['history_id']: c for c in obs['cases']}
    ref_by_id = {c['id']: c for c in reference['cases']}
    reset_by_id = {c['history_id']: c for c in obs.get('reset_cases', [])}
    if len(reset_by_id) != len(workload['cases']) or any(not r.get('byte_equal') for r in reset_by_id.values()):
        raise ValueError('Missing or non-byte-equal per-history reset replay record')

    scored_rows = []
    for case in workload['cases']:
        cid = case['id']
        decode_rows = int(case['decode_rows'])
        total_rows = 1 + decode_rows
        ref_bank = load_bank(Path(ref_by_id[cid]['logits_file']), total_rows, vocab)
        cand_bank = load_bank(Path(obs_by_id[cid]['logits_file']), total_rows, vocab)
        for row_idx in range(total_rows):
            is_decode = row_idx > 0
            offset = row_idx - 1 if is_decode else None
            m = full_vocabulary_metrics(ref_bank[row_idx], cand_bank[row_idx], vocabulary=vocab)
            scored_rows.append({
                'model': 'nemochonk',
                'case': args.topology,
                'history': cid,
                'context_group': case['context_group'],
                'phase': 'decode' if is_decode else 'prefill',
                'decode_offset': offset,
                'prompt_tokens': len(case['prompt_ids']),
                'logical_position': len(case['prompt_ids']) - 1 + row_idx,
                'kl_nats': float(m['kl_nats']),
                'top1_same': bool(m['top1_same']),
                'top5_overlap': float(m['top5_overlap']),
                'total_variation': float(m['total_variation']),
                'maximum_kl': float(m['kl_nats']),
            })

    summary = summarize(scored_rows)
    score_doc = {
        'schema': SCORE_SCHEMA,
        'topology': args.topology,
        'model': workload['model'],
        'vocabulary': vocab,
        'histories': len(workload['cases']),
        'reset_byte_equal': True,
        'actual_rank_plan': obs.get('actual_rank_plan'),
        'summary': summary,
        'rows': scored_rows,
    }
    if args.output:
        write_json(Path(args.output), score_doc)

    print(f"[{args.topology}] histories={len(workload['cases'])} vocab={vocab} reset_byte_equal=True")
    for s in summary:
        print(f"  phase={s['phase']:7s} offset={str(s['decode_offset']):4s} group={s['context_group']} "
              f"mean_kl={s['mean_kl_nats']:.6e} "
              f"top1={s['mean_top1_same']*100:.2f}% top5={s['mean_top5_overlap']*100:.2f}%")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_col = sub.add_parser('collect')
    p_col.add_argument('--model', required=True)
    p_col.add_argument('--output', required=True)
    p_col.add_argument('--prompts', default=str(ROOT / 'scripts/ci/release_accuracy_prompts.json'))
    p_col.add_argument('--workload', default=None)
    p_col.add_argument('--include-boundaries', action='store_true')
    p_col.add_argument('--max-cases', type=int, default=None)
    p_col.add_argument('--decode-rows', type=int, default=4)
    p_col.add_argument('--threads', type=int, default=16)
    p_col.add_argument('--cache-mb', type=int, default=1024)

    p_sc = sub.add_parser('score')
    p_sc.add_argument('--workload', required=True)
    p_sc.add_argument('--reference', required=True)
    p_sc.add_argument('--observation', required=True)
    p_sc.add_argument('--topology', required=True)
    p_sc.add_argument('--output', default=None)

    args = parser.parse_args()
    return cmd_collect(args) if args.cmd == 'collect' else cmd_score(args)


if __name__ == '__main__':
    raise SystemExit(main())
