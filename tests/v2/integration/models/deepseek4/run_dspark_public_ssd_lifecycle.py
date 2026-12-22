#!/usr/bin/env python3
"""Verify a public CPU drafter archive across complete native process retirement and changed sources."""

import argparse
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


SUITE = "Method/DeepSeekV4CPUSpeculation"


def run(binary: Path, method: str) -> None:
    """Use a fresh store, allowing only the archive and immutable oracle to cross phases."""
    with tempfile.TemporaryDirectory(prefix="llaminar-dspark-ssd-reopen-") as path:
        archive = Path(path)
        env = dict(os.environ, LLAMINAR_DSV4_DRAFTER_ARCHIVE_DIRECTORY=path)
        original = set()
        for phase in ("SSDPrefixPersists", "SSDPrefixIgnoresChangedSources", "SSDPrefixReopens"):
            junit = archive / f"{phase}.xml"
            # Keep the canonical CTest guardian's inheritable descendants receipt.
            subprocess.run([binary, f"--gtest_filter={SUITE}.{phase}/{method}", f"--gtest_output=xml:{junit}"],
                           env=env, check=True, close_fds=False)
            cases = ET.parse(junit).findall(".//testcase")
            if (len(cases) != 1 or cases[0].get("classname") != SUITE or cases[0].get("name") != f"{phase}/{method}"
                    or cases[0].get("status") != "run" or any(cases[0].findall(tag) for tag in ("failure", "skipped", "error"))):
                raise RuntimeError(f"{phase} did not execute and pass exactly once")
            files = set(archive.glob("*.kvcache"))
            original = original or files
            if (len(original) != 1 or not original <= files or any(file.stat().st_size == 0 for file in files)
                    or not (archive / "ssd-control.json").is_file()):
                raise RuntimeError("The original paired archive or immutable control is missing")
            # Another drafter is another artifact with a file of its own. The service without speculation shares the
            # original's file, where only the key keeps them apart.
            if len(files) != (1 if phase == "SSDPrefixPersists" else 2):
                raise RuntimeError(f"{phase} left {len(files)} archives")
            if phase == "SSDPrefixReopens":
                proof = cases[0].find("./properties/property[@name='disk_read_payload_bytes']")
                if proof is None or int(proof.get("value", "0")) <= 0:
                    raise RuntimeError("Fresh reopen did not report completed payload reads")
                print(f"Fresh paired SSD reopen read {proof.get('value')} payload bytes with zero payload writes")


def main() -> None:
    """Run the production test binary once per independently owned operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("method", choices=("dspark", "nextn"))
    args = parser.parse_args()
    run(args.binary, args.method)


if __name__ == "__main__":
    main()
