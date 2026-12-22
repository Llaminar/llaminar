#!/usr/bin/env python3
"""Score grouped speculative-verifier logits against the frozen PyTorch reference.

``V2_Integration_DeepSeekV4FrozenVerifier_*`` proves that grouped rows equal serial decode byte for byte and writes
them, one ``<history>.f32`` per frozen history: the row before the verified ones, then the verified rows. This script
compares those rows with a ``llaminar.deepseek4-frozen-reference.v1`` bank of the same descriptor. It reports
observations and applies no limit; ``deepseek4_frozen_panel.py`` owns the reference format.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from deepseek4_frozen_panel import banks, descriptor, fingerprint
from full_vocabulary_metrics import full_vocabulary_metrics


def score(workload: Path, reference: Path, verifier: Path) -> dict:
    """Return per-row and per-phase metrics.

    Raises:
        ValueError: The reference belongs to another descriptor, or a verifier bank misses rows.
    """
    authored, receipt = descriptor(workload), json.loads(reference.read_text())
    if receipt["descriptor_sha256"] != fingerprint(workload):
        raise ValueError("the reference was collected for another workload")
    vocabulary, rows = authored["vocabulary"], []
    for coordinates, expected in banks(receipt, authored, native=False):
        path = verifier / f"{coordinates[0]['history_id']}.f32"
        actual = np.fromfile(path, dtype="<f4").reshape(-1, vocabulary)
        if len(actual) < len(coordinates):
            raise ValueError(f"{path} has {len(actual)} rows, the reference {len(coordinates)}")
        for row, want, got in zip(coordinates, expected, actual):
            rows.append({"row": row["row_id"], "phase": row["phase"], **full_vocabulary_metrics(want, got, vocabulary=vocabulary)})
    return {"schema": "llaminar.deepseek4-verifier-score.v1", "workload_sha256": fingerprint(workload),
            "reference_sha256": fingerprint(reference), "rows": rows}


def main() -> None:
    """Print one line per row and write the receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workload", "reference", "verifier", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.workload, args.reference, args.verifier)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    for row in result["rows"]:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
