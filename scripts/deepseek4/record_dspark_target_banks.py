#!/usr/bin/env python3
"""Freeze independent native target-bank bytes and the serially accepted transaction prefix.

This tape exercises only the storage contract, not model arithmetic. A literal
one-input-at-a-time writer records durable backing before and after the
transaction. Rejected records have distinct payloads. Complete initial
and expected record payloads use a lossless word tag: a record stores its
literal seed, and word i XORs that seed with (i + 1) * 991. Poison records
are literal fill words. The reader needs no ring, pool or acceptance math.
"""

import argparse
import json
from pathlib import Path


SCHEMA = "llaminar.deepseek4.speculative_bank_publication.v2"
CONTEXT, WINDOW, MAX_ROWS = 271, 7, 13


def payload_tag(kind: int, pos: int) -> int:
    """Lossless native test payload seed for one original logical write."""
    return ((kind + 1) << 28) ^ (pos << 11)


def group(kind: int, ratio: int, words: int, cases: list[tuple[int, int]]) -> dict:
    """Record one bank's complete backing for the same controller tape as every other bank."""
    pool = kind in (1, 2)
    slots = CONTEXT // ratio if pool else WINDOW if kind == 0 else 2 * ratio
    pending_slots = min(slots, (MAX_ROWS + ratio - 1) // ratio) if pool else MAX_ROWS
    result = []
    for frontier, accepted in cases:
        backing = [0xA5A5A5A5] * slots
        changed: set[int] = set()

        def write(pos: int) -> None:
            if pool and (pos + 1) % ratio:
                return
            slot = pos // ratio if pool else pos % slots
            backing[slot] = payload_tag(kind, pos)
            if pos >= frontier:
                changed.add(slot)

        for i in range(frontier):
            write(i)
        before = backing.copy()
        for i in range(frontier, frontier + accepted):
            write(i)

        pending = [0xD4D4D4D4] * pending_slots
        live = min(MAX_ROWS, CONTEXT - frontier)
        for i in range(live):
            pos = frontier + i
            if pool and (pos + 1) % ratio:
                continue
            slot = pos // ratio - frontier // ratio if pool else i
            pending[slot] = payload_tag(kind, pos)
        result.append(dict(frontier=frontier, verifier_rows=live, accepted_inputs=accepted,
                           record_rows=len(changed), before=before, pending=pending, after=backing))
    return dict(bank=kind, ratio=ratio, words=words, original_slots=slots, pending_slots=pending_slots, cases=result)


def main() -> None:
    """Materialize the versioned replay artifact without consulting native outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Deliberately alternate wide, empty and context-limited transactions
    # across different CSA/HCA residues with one immutable retained graph.
    cases = [(5, 13), (25, 0), (126, 5), (126, 1), (127, 3), (255, 0), (270, 1),
             (130, 13), (11, 9), (15, 2), (3, 10), (12, 3), (125, 3)]
    groups = [group(kind, ratio, words, cases) for kind, ratio, words in (
        (0, 0, 5), (0, 4, 67), (1, 128, 5), (1, 4, 7), (2, 4, 3),
        (3, 4, 3), (4, 128, 3), (5, 4, 5), (6, 4, 5),
    )]
    receipt = dict(schema=SCHEMA, context=CONTEXT, window=WINDOW, max_rows=MAX_ROWS, groups=groups)
    args.out.write_text(json.dumps(receipt, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
