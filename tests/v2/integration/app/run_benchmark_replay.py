#!/usr/bin/env python3
"""Repeat a benchmark from the launch configuration in its own report.

    run_benchmark_replay.py <llaminar2> <model.gguf> [benchmark options...]

The first run gets its settings from the command line, the second only from
`--config`. Both must start from the same input, resolve it to the same runtime
configuration and generate the same tokens.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Where a run finds its input and leaves its report, not what it executes.
LOCATIONS = ("config_file_path", "benchmark_json_output_path")


def benchmark(binary: str, report: Path, options: list[str]) -> dict:
    subprocess.run([binary, "benchmark", *options, "--benchmark-json-output", str(report)], check=True)
    return json.loads(report.read_text())


def execution(document: dict) -> dict:
    fields = {name: value for name, value in document["configuration"].items() if name not in LOCATIONS}
    return {**document, "configuration": fields}


def main() -> None:
    binary, model, *options = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="llaminar-benchmark-replay-") as temporary:
        directory = Path(temporary)
        first = benchmark(binary, directory / "first.json", [
            "-m", model, "-c", "512", "-n", "24", "-t", "0", "-s", "42",
            "--prompt", "The capital of France is", *options])
        launch = directory / "launch.json"
        launch.write_text(json.dumps(first["launch_configuration"]))
        repeated = benchmark(binary, directory / "repeated.json", ["--config", str(launch)])

    for name in ("launch_configuration", "runtime_configuration"):
        original, again = execution(first[name]), execution(repeated[name])
        changed = sorted(field for field in original["configuration"]
                         if original["configuration"][field] != again["configuration"].get(field))
        assert original == again, f"{name} changed in the repeated run: {changed}"
    tokens = [[iteration["generated_token_ids"] for iteration in run["iterations"]] for run in (first, repeated)]
    assert tokens[0] and all(tokens[0]), "the benchmark reported no generated tokens"
    assert tokens[0] == tokens[1], "the repeated run generated other tokens"
    print(f"PASS: repeated {len(tokens[0])} iterations of {len(tokens[0][0])} tokens from the report")


if __name__ == "__main__":
    main()
