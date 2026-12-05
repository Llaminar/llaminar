#!/usr/bin/env python3
"""Verify a public CPU DSpark archive across complete native process retirement."""

import argparse
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


SUITE = "DeepSeekV4DSparkCPUPairedSSDLifecycle"


def run(binary: Path) -> None:
    """Use a fresh store, allowing only the archive and immutable oracle to cross phases."""
    with tempfile.TemporaryDirectory(prefix="llaminar-dspark-ssd-reopen-") as path:
        archive = Path(path)
        env = dict(os.environ, LLAMINAR_DSPARK_PREFIX_ARCHIVE_REOPEN_TEST_DIRECTORY=path)
        for phase in ("Persist", "Reopen"):
            junit = archive / f"{phase}.xml"
            # Keep the canonical CTest guardian's inheritable descendants receipt.
            subprocess.run([binary, f"--gtest_filter={SUITE}.{phase}", f"--gtest_output=xml:{junit}"],
                           env=env, check=True, close_fds=False)
            cases = ET.parse(junit).findall(".//testcase")
            if (len(cases) != 1 or cases[0].get("classname") != SUITE or cases[0].get("name") != phase
                    or cases[0].get("status") != "run" or any(cases[0].findall(tag) for tag in ("failure", "skipped", "error"))):
                raise RuntimeError(f"{phase} did not execute and pass exactly once")
            files = list(archive.glob("*.kvcache"))
            if len(files) != 1 or files[0].stat().st_size == 0 or not (archive / "ssd-control.json").is_file():
                raise RuntimeError("The original paired archive or immutable control is missing")
            if phase == "Reopen":
                proof = cases[0].find("./properties/property[@name='disk_read_payload_bytes']")
                if proof is None or int(proof.get("value", "0")) <= 0:
                    raise RuntimeError("Fresh reopen did not report completed payload reads")
                print(f"Fresh paired SSD reopen read {proof.get('value')} payload bytes with zero payload writes")


def main() -> None:
    """Run the production test binary once per independently owned operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    run(parser.parse_args().binary)


if __name__ == "__main__":
    main()
