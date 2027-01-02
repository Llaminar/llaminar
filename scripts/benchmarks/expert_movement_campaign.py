#!/usr/bin/env python3
"""Compare fixed and moving expert placement in fresh `llaminar2 benchmark` processes.

run     Start one process per arm, in the given order, and time each from its first request to its exit.
report  Pair the runs of one result directory and print differences, counting no pair that other builds disturbed.

An arm is NAME=EXTRA ARGUMENTS, for example:
  --arm 'fixed=--moe-residency-maintenance off' --arm 'moving=--moe-residency-maintenance dynamic'
A workload is a JSON file: {"name": str, "n_predict": int, "prompts": [{"id": str, "text": str}, ...]}.
Arguments after `--` are shared by all arms (model, context, expert tiers).

No statistics file is written in timed runs: its size depends on the arm and it is written before the process exits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

COMPILERS = {"cicc", "cc1", "cc1plus", "ptxas", "cudafe++", "nvcc", "nvlink", "fatbinary", "clang", "clang++", "lld", "ld.lld", "ld", "g++", "gcc", "as", "rustc"}
SAMPLING = {"temperature": 0, "top_k": 1, "top_p": 1, "seed": 42}


def computing(process: Path) -> bool:
    """Whether any thread of the process is running right now. An idle server does not count."""
    try:
        return any(") R " in (thread / "stat").read_text() for thread in (process / "task").iterdir())
    except OSError:
        return False


def compilers(own: Path | None = None) -> int:
    """
    Processes of any session in this PID namespace that take the CPU from a timed run: compilers that are running or
    waiting for the disk and, when `own` names the measured binary, computing runs of any other `llaminar2` binary.
    """
    count = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        name, state = stat[stat.index("(") + 1:stat.rindex(")")], stat[stat.rindex(")") + 2]
        count += name in COMPILERS and state in "RD"
        if own and name == "llaminar2":
            try:
                count += Path(os.readlink(entry / "exe")) != own and computing(entry)
            except OSError:
                continue
    return count


def throttled_seconds() -> float:
    """CPU time the quota of this container has withheld so far, added up over its CPUs. Zero without such a quota."""
    for path, field, unit in ((Path("/sys/fs/cgroup/cpu/cpu.stat"), "throttled_time", 1e9), (Path("/sys/fs/cgroup/cpu.stat"), "throttled_usec", 1e6)):
        try:
            return float(dict(line.split() for line in path.read_text().splitlines())[field]) / unit
        except (OSError, KeyError, ValueError):
            continue
    return 0.0


def host_seconds() -> float:
    """CPU seconds that all processes of this machine have used so far, also those outside this container."""
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    except (OSError, IndexError):
        return 0.0
    return sum(int(fields[i]) for i in (0, 1, 2, 5, 6, 7)) / os.sysconf("SC_CLK_TCK")


def thread_seconds(own: Path) -> dict[tuple[int, int], tuple[str, float]]:
    """CPU seconds of every thread of the measured binary so far, by process and thread."""
    found, tick = {}, os.sysconf("SC_CLK_TCK")
    for process in Path("/proc").iterdir():
        try:
            if not process.name.isdigit() or Path(os.readlink(process / "exe")) != own:
                continue
            for thread in (process / "task").iterdir():
                stat = (thread / "stat").read_text()
                fields = stat[stat.rindex(")") + 2:].split()
                found[int(process.name), int(thread.name)] = (stat[stat.index("(") + 1:stat.rindex(")")], (int(fields[11]) + int(fields[12])) / tick)
        except OSError:
            continue
    return found


class HostLoad(threading.Thread):
    """Samples compiler processes, the load average and the CPU quota once a second; own and total CPU time every five."""

    def __init__(self, own: Path) -> None:
        super().__init__(daemon=True)
        self.own = own
        self.samples: list[tuple[float, int, float, float]] = []
        self.threads: list[tuple[float, dict]] = []
        self.host: list[float] = []  # total CPU seconds of the machine, beside each entry of `threads`
        self.done = threading.Event()

    def run(self) -> None:
        while not self.done.wait(1.0):
            self.samples.append((time.time(), compilers(self.own), os.getloadavg()[0], throttled_seconds()))
            if len(self.samples) % 5 == 0:
                self.threads.append((time.time(), thread_seconds(self.own)))
                self.host.append(host_seconds())

    def between(self, begin: float, end: float) -> dict:
        inside = [s for s in self.samples if begin <= s[0] <= end]
        threads = [s for s in self.threads if begin <= s[0] <= end and s[1]]
        rows = [(s[0], sum(cpu for _, cpu in s[1].values()), h) for s, h in zip(self.threads, self.host) if begin <= s[0] <= end and s[1]]
        foreign = [max(0.0, ((h1 - h0) - (c1 - c0)) / (t1 - t0)) for (t0, c0, h0), (t1, c1, h1) in zip(rows, rows[1:-1])]
        busy = []
        if len(threads) > 1:
            (t0, first), (t1, last) = threads[0], threads[-2]  # the last sample may fall into the exit
            busy = sorted(((cpu - first.get(key, (name, 0.0))[1]) / max(t1 - t0, 1.0), name, *key) for key, (name, cpu) in last.items())[::-1]
        return {"throttled_cpu_s": round(inside[-1][3] - inside[0][3], 1) if inside else None,
                "foreign_cpus": round(statistics.fmean(foreign), 1) if foreign else None, "most_foreign_cpus": round(max(foreign), 1) if foreign else None,
                "own_cpus": round(sum(b[0] for b in busy), 2), "busiest_threads": [[round(b[0], 2), *b[1:]] for b in busy if b[0] >= 0.02],
                "samples": len(inside), "samples_with_compilers": sum(s[1] > 0 for s in inside),
                "most_compilers": max((s[1] for s in inside), default=0), "mean_load": round(statistics.fmean([s[2] for s in inside]), 1) if inside else None}


def wait_for_quiet(seconds: float, limit: float, own: Path | None = None) -> float:
    """Wait until no compiler ran for `seconds`. Returns the time waited; raises after `limit`."""
    begin = quiet_since = time.time()
    while time.time() - quiet_since < seconds:
        if compilers(own):
            quiet_since = time.time()
        if time.time() - begin > limit:
            raise TimeoutError(f"the host was not quiet for {seconds:.0f} s within {limit:.0f} s")
        time.sleep(0.5)
    return time.time() - begin


def run_once(args: argparse.Namespace, workload: dict, arm: str, extra: list[str], order: int) -> dict:
    """One fresh process. The clock starts when the campaign creates its output directory, just before the first request."""
    label = f"{workload['name']}-{args.pair}-{order}-{arm}"
    home = args.out / label
    home.mkdir(parents=True)
    cells = home / "cells"
    (home / "campaign.json").write_text(json.dumps({
        "schema": "llaminar.benchmark-campaign.v1", "output_directory": str(cells), "sampling": SAMPLING,
        "prompts": [{"id": p["id"], "partition": "holdout", "text": p["text"]} for p in workload["prompts"]],
        "cells": [{"id": f"{i}-{p['id']}", "prompt_id": p["id"], "mtp": {"mode": "off"}} for i, p in enumerate(workload["prompts"])]}))
    command = [str(args.binary), "benchmark", *args.shared, *extra, "-n", str(workload["n_predict"]), "--temperature", "0", "--top-k", "1",
               "--top-p", "1", "--seed", "42", "--benchmark-campaign", str(home / "campaign.json")]
    environment = {k: v for k, v in os.environ.items() if k != "LLAMINAR_PERF_STATS_JSON"}
    environment |= {"LLAMINAR_BENCHMARK_WARMUP_ITERATIONS": "0", "LLAMINAR_BENCHMARK_ITERATIONS": "1"}
    waited = wait_for_quiet(args.quiet_seconds, args.quiet_limit, args.binary.resolve()) if args.quiet_seconds else 0.0
    load = HostLoad(args.binary.resolve())
    load.start()
    started, first = time.time(), None
    with open(home / "run.log", "wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        while process.poll() is None:
            if first is None and cells.exists():
                first = time.time()
            if time.time() - started > args.timeout:
                process.terminate()
            time.sleep(0.02)
    ended = time.time()
    load.done.set()
    load.join()
    summary = json.loads((cells / "summary.json").read_text()) if (cells / "summary.json").exists() else {}
    requests = []
    for cell in summary.get("cells", []):
        document = json.loads((cells / cell["file"]).read_text())
        requests.append({"id": cell["id"], "prompt_tokens": len(document["prompt"]["token_ids"]), "timing_ms": timings(document), "tokens_sha256": token_digest(document)})
    log_text = (home / "run.log").read_text(errors="replace")
    result = {"label": label, "workload": workload["name"], "pair": args.pair, "order": order, "arm": arm, "command": command,
              "returncode": process.returncode, "success": process.returncode == 0 and bool(summary.get("success")),
              "startup_s": round(first - started, 2) if first else None, "first_request_to_exit_s": round(ended - first, 3) if first else None,
              "requests": requests, "proposals": movement(log_text), "host": load.between(first or started, ended), "waited_for_quiet_s": round(waited, 1)}
    (home / "result.json").write_text(json.dumps(result, indent=1))
    return result


def timings(document: dict) -> dict:
    """Times of the one measured iteration, wherever the schema keeps them."""
    iterations = document.get("iterations") or []
    return (iterations[0] if iterations else document).get("timing_ms", {})


def request_seconds(result: dict) -> float:
    """Prefill and decode of all requests, without the work of the benchmark around them."""
    return sum(request["timing_ms"]["prefill"] + request["timing_ms"]["decode"] for request in result["requests"]) / 1000


def token_digest(document: dict) -> str:
    """Identity of the generated tokens, to compare arms."""
    iterations = document.get("iterations") or []
    tokens = (iterations[0] if iterations else document).get("generated_token_ids", document.get("generated_token_ids"))
    if not tokens:
        raise KeyError("the benchmark result has no generated_token_ids")
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16]


def movement(log: str) -> dict:
    """Proposals that the coordinator authored, and the migrations they contain."""
    found = re.findall(r"Authored distributed proposal.*? migrations=(\d+)", log)
    return {"count": len(found), "migrations": sum(map(int, found))}


def run(args: argparse.Namespace) -> int:
    workload = json.loads(args.workload.read_text())
    arms = [(name, shlex.split(extra)) for name, _, extra in (a.partition("=") for a in args.arm)]
    if args.pair % 2:
        arms.reverse()
    args.out.mkdir(parents=True, exist_ok=True)
    for order, (arm, extra) in enumerate(arms):
        result = run_once(args, workload, arm, extra, order)
        print(f"{result['label']}: success={result['success']} first_request_to_exit={result['first_request_to_exit_s']} s "
              f"migrations={result['proposals']['migrations']} compilers={result['host']['samples_with_compilers']}/{result['host']['samples']}", flush=True)
        if not result["success"]:
            return 1
    return 0


def report(args: argparse.Namespace) -> int:
    results = [json.loads(path.read_text()) for path in sorted(args.out.glob("*/result.json"))]
    status = 0
    for workload in sorted({r["workload"] for r in results}):
        print(f"\n{workload}: {args.base} minus {args.other}, seconds (positive: {args.other} is faster)")
        gains, relative, inside = [], [], []
        for pair in sorted({r["pair"] for r in results if r["workload"] == workload}):
            chosen = {r["arm"]: r for r in results if r["workload"] == workload and r["pair"] == pair}
            if args.base not in chosen or args.other not in chosen:
                continue
            a, b = chosen[args.base], chosen[args.other]
            difference = a["first_request_to_exit_s"] - b["first_request_to_exit_s"]
            disturbed = any(r["host"]["samples_with_compilers"] for r in (a, b))
            same = [x["tokens_sha256"] for x in a["requests"]] == [x["tokens_sha256"] for x in b["requests"]]
            status |= not same
            print(f"  pair {pair}: {a['first_request_to_exit_s']:8.2f} -> {b['first_request_to_exit_s']:8.2f}  {difference:+7.2f}"
                  f"  in requests {request_seconds(a):8.2f} -> {request_seconds(b):8.2f}"
                  f"  migrations {b['proposals']['migrations']:5d}  {'same tokens' if same else 'TOKENS DIFFER'}{'  repeat: a compiler or another engine ran' if disturbed else ''}")
            if not disturbed:
                gains.append(difference)
                inside.append(request_seconds(a) - request_seconds(b))
                relative.append(100 * difference / a["first_request_to_exit_s"])
        if gains:
            print(f"  {len(gains)} quiet pairs, {sum(g > 0 for g in gains)} positive, median {statistics.median(gains):+.2f} s ({statistics.median(relative):+.1f}%); "
                  f"in requests {sum(g > 0 for g in inside)} positive, median {statistics.median(inside):+.2f} s")
    return status


def main() -> int:
    argv, shared = (sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]) if "--" in sys.argv else (sys.argv[1:], [])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="mode", required=True)
    one = commands.add_parser("run")
    one.add_argument("--binary", type=Path, required=True)
    one.add_argument("--workload", type=Path, required=True)
    one.add_argument("--arm", action="append", required=True)
    one.add_argument("--pair", type=int, required=True, help="odd pairs run the arms in reverse order")
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--quiet-seconds", type=float, default=10.0, help="wait until no compiler ran for this long; 0 starts at once")
    one.add_argument("--quiet-limit", type=float, default=1800.0)
    one.add_argument("--timeout", type=float, default=1200.0)
    two = commands.add_parser("report")
    two.add_argument("--out", type=Path, required=True)
    two.add_argument("--base", required=True)
    two.add_argument("--other", required=True)
    args = parser.parse_args(argv)
    args.shared = shared
    args.out = args.out.resolve()
    return run(args) if args.mode == "run" else report(args)


if __name__ == "__main__":
    raise SystemExit(main())
