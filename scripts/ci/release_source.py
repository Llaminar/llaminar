#!/usr/bin/env python3
## @file release_source.py
# @brief Admit an exact protected master commit for trunk-based release certification.
"""Admit an exact protected master commit for trunk-based release certification.

Llaminar develops directly on ``master`` and cuts full releases as vetted tags
on certified ``master`` commits. This receipt binds the exact certified commit
and its immutable source tree to protected ``origin/master`` history so later
commits advancing ``master`` never invalidate an in-flight certification or
allow unmerged side-branch commits to be released.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess

from production_artifacts import write_json

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'llaminar.release-source.v2'


def git(*arguments: str) -> str:
    """Read original Git objects without altering the checkout or index."""
    return subprocess.check_output(['git', *arguments], cwd=ROOT, text=True).strip()


def ancestor(before: str, after: str) -> bool:
    """Distinguish an absent ancestry edge from an invalid Git object."""
    result = subprocess.run(['git', 'merge-base', '--is-ancestor', before, after], cwd=ROOT)
    if result.returncode not in (0, 1):
        raise ValueError('cannot authenticate release source ancestry')
    return result.returncode == 0


def admit(repository: str, revision: str, master_ref: str = 'origin/master') -> dict:
    """Authenticate one exact protected master commit and its source tree."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('repository requires OWNER/REPO')
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('release source requires a full 40-hex master commit SHA')
    if not ancestor(revision, master_ref):
        raise ValueError('release source commit is outside protected master history')
    tree = git('rev-parse', revision + '^{tree}')
    return dict(schema=SCHEMA, complete=True, repository=repository,
                source_revision=revision, source_tree=tree,
                master_revision=git('rev-parse', master_ref))


def validate(receipt: dict, repository: str, revision: str, tree: str,
             master_ref: str = 'origin/master') -> str:
    """Replay the source proof from original Git history before publishing a release."""
    if not ancestor(receipt['master_revision'], master_ref):
        raise ValueError('recorded release master history is outside the protected branch')
    expected = admit(repository, revision, receipt['master_revision'])
    if receipt != expected or receipt['source_tree'] != tree:
        raise ValueError('release source receipt differs from the certified master commit or tree')
    return receipt['source_revision']


def main(argv: list[str] | None = None) -> int:
    """Admit one master commit and optionally emit its source receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--master-ref', default='origin/master')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--github-output', type=Path)
    args = parser.parse_args(argv)
    receipt = admit(args.repository, args.revision, args.master_ref)
    write_json(args.output, receipt)
    if args.github_output:
        with args.github_output.open('a') as output:
            output.write('source_revision=' + receipt['source_revision'] + '\n')
    print('[release-source] admitted master commit ' + receipt['source_revision'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
