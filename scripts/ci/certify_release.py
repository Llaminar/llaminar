#!/usr/bin/env python3
## @file certify_release.py
# @brief Revalidate every certification phase for a master commit before release tagging.
"""Revalidate every certification phase for a master commit before release tagging.

This metadata-only join is also replayed when a vetted release tag is published.
Manual diagnostic runs and historical image evidence cannot grant eligibility.
"""
import argparse
from pathlib import Path

from production_artifacts import write_json
import publish_master_release as release


def main(argv=None) -> int:
    """Read one certification run's complete proof and retain an immutable certificate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--proof', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    tree = release.git('rev-parse', args.revision + '^{tree}')
    evidence = release.validate_proof(
        args.proof / 'preflight', args.proof / 'benchmarks',
        args.repository, args.revision, tree,
        coding_directory=args.proof / 'opencode',
        accuracy_directory=args.proof / 'accuracy',
        source_directory=args.proof / 'source')
    write_json(args.output, release.release_certificate(evidence))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
