#!/usr/bin/env python3
"""Compare speculative and ordinary decoding through the public HTTP server, complete and streamed.

With --mmproj the requests carry images instead of plain text. With --commands the same comparison goes through ``oneshot`` and through a
placement that ``plan`` chose and ``serve --config`` applied."""

import argparse
import base64
import json
import os
import re
import socket
import struct
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
import zlib
from contextlib import contextmanager
from pathlib import Path

READY_SECONDS = 600
REQUEST_SECONDS = 600
PROMPTS = ("List three prime numbers.", "Write one sentence about rivers and then repeat it twice.")
LIMITS = (1, 2, 3, 7, 24)
IMAGE_LIMITS = (1, 3, 64)
IMAGE_QUESTION = "Which one colour fills most of this picture? Answer with that word first, then describe the picture in two sentences."
GREEDY = {"temperature": 0}
SAMPLED = {"temperature": 0.8, "top_k": 4, "top_p": 0.94, "seed": 42}
PENALTIES = {"presence_penalty": 0.6, "frequency_penalty": 0.3, "repetition_penalty": 1.1}
# The tiny target never repeats a token, so penalties leave its text alone; a reward for repetition changes it. The tiny drafters do not
# follow these prompts, so only published weights test the counts after accepted proposals.
PENALIZED = ({"temperature": 0, **PENALTIES}, {"temperature": 0, "presence_penalty": -2, "frequency_penalty": 0.5})
DEFAULT_LAW = {"seed": 42}  # No sampling fields: the model's own law, temperature 1 without top-k.
COMMAND_SECONDS = 1800
FIXED = ["--mtp-depth-policy", "fixed", "--mtp-draft-tokens"]
UNPRICED = "adaptive depth has no measured cost on this placement"
CARDS = "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded"
DENSE = ["--moe-continuation-dense-policy", "tensor-parallel", "--tp-allreduce-precision", "fp32"]


def placement(name: str, gpu_experts: int) -> list:
    """Return the options of one placement; the CPU ranks of the mixed one serve the experts beyond gpu_experts per layer."""
    if name == "cpu":
        return ["--mpi-procs", "1", "--device", "cpu:0"]
    if name == "cuda_tp2":
        return ["--mpi-procs", "1", "--expert-tier", CARDS, *DENSE]
    # Prefix reuse is not a qualified option of this placement, with or without a drafter.
    return ["--mpi-procs", "2", "--expert-tier", f"{CARDS};max-experts-per-layer={gpu_experts}", "--expert-tier",
            "capacity=cpu:0,cpu:1;priority=10;scope=node_local;expert_compute=tensor-sharded", "--moe-routed-expert-residency", "rebalanced",
            "--no-prefix-cache", *DENSE]


def picture(seed: int) -> str:
    """Return a deterministic 48x32 PNG as a data URL: mostly red for seed 1, mostly blue for seed 2, so that a real model must answer differently."""
    width, height = 48, 32
    rows = b"".join(b"\0" + bytes((200 if channel == 2 * (seed - 1) else 0) + (x + y * (1 + channel)) % 32 for x in range(width) for channel in range(3))
                    for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def with_picture(text: str, seed: int) -> list:
    """Return the content parts of a user message with one picture."""
    return [{"type": "image_url", "image_url": {"url": picture(seed)}}, {"type": "text", "text": text}]


class Server:
    """One server process and the requests this check sends to it."""

    def __init__(self, port: int) -> None:
        self.root = f"http://127.0.0.1:{port}"

    def _open(self, prompt, limit: int, law: dict, stream: bool, **extra):
        body = {"model": "target", "messages": [{"role": "user", "content": prompt}], "max_tokens": limit, "stream": stream, **law, **extra}
        if stream:
            body["stream_options"] = {"include_usage": True}
        request = urllib.request.Request(f"{self.root}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(request, timeout=REQUEST_SECONDS)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code} for {limit} tokens, {law}, {extra}: {error.read().decode(errors='replace')[:2000]}") from error

    def complete(self, prompt, limit: int, law: dict, **extra) -> dict:
        """Return the visible outcome of one ordinary request."""
        with self._open(prompt, limit, law, False, **extra) as response:
            value = json.load(response)
        choice, message = value["choices"][0], value["choices"][0]["message"]
        return {"reasoning": message.get("reasoning_content") or "", "content": message.get("content") or "",
                "finish": choice["finish_reason"], "tokens": value["usage"]["completion_tokens"]}

    def stream(self, prompt, limit: int, law: dict, **extra) -> dict:
        """Return the same outcome assembled from server-sent events."""
        out, done = {"reasoning": "", "content": "", "finish": None, "tokens": None}, False
        with self._open(prompt, limit, law, True, **extra) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data: "):
                    continue
                if done:
                    raise RuntimeError("the stream continued after its end marker")
                if line == "data: [DONE]":
                    done = True
                    continue
                value = json.loads(line[6:])
                if "error" in value:
                    raise RuntimeError(f"stream error: {value['error']}")
                if value.get("usage"):
                    out["tokens"] = value["usage"]["completion_tokens"]
                for choice in value.get("choices", []):
                    delta = choice.get("delta", {})
                    out["reasoning"] += delta.get("reasoning_content") or ""
                    out["content"] += delta.get("content") or ""
                    out["finish"] = choice.get("finish_reason") or out["finish"]
        if not done:
            raise RuntimeError("the stream ended without its end marker")
        return out

    def abandon(self, prompt: str, limit: int) -> None:
        """Disconnect after the first event of a longer stream."""
        with self._open(prompt, limit, GREEDY, True) as response:
            for raw in response:
                if raw.startswith(b"data: "):
                    return

    def work(self) -> tuple:
        """Return the verifier runs and the drafted tokens so far."""
        with urllib.request.urlopen(f"{self.root}/stats", timeout=60) as response:
            mtp = json.load(response).get("mtp", {})
        return int(mtp.get("verifier_runs", 0)), int(mtp.get("draft_tokens", 0))


@contextmanager
def serve(binary: Path, options: list):
    """Own one server from readiness to a clean exit."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [binary, "serve", "--port", str(port), *options]
    # Keep the canonical CTest guardian's inheritable descendants receipt.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", close_fds=False,
                               env={**os.environ, "LLAMINAR_ENABLE_SERVER_SHUTDOWN_ENDPOINT": "1"})
    ready, lines = threading.Event(), []

    def read() -> None:
        for line in process.stdout:
            lines.append(line)
            if re.search("ready and serving on", line, re.I):
                ready.set()
        ready.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        if not ready.wait(READY_SECONDS) or process.poll() is not None:
            raise RuntimeError("the server did not start:\n" + "".join(lines[-30:]))
        yield Server(port)
        if process.poll() is not None:
            raise RuntimeError("the server died:\n" + "".join(lines[-30:]))
        # A signal would end mpirun after its own short grace, while the server still closes its cards and its prefix archive.
        request = urllib.request.Request(f"http://127.0.0.1:{port}/admin/shutdown", b"{}", {"Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=60).close()
        if process.wait(300):
            raise RuntimeError(f"the server ended with {process.returncode}:\n" + "".join(lines[-30:]))
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(120)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
        reader.join(10)


def expect(name: str, actual, expected) -> None:
    if actual != expected:
        raise RuntimeError(f"{name}:\n  got      {actual}\n  expected {expected}")


def expect_work(name: str, options: list, automatic: bool, work: tuple) -> None:
    """Hold the speculation counters to the options: a fixed depth always drafts, the defaults speculate only where automatic depth has a price."""
    runs, drafted = work
    if not options and not automatic:
        expect(f"{name}: without a measured cost the embedded drafter must stay off", work, (0, 0))
    # Adaptive depth may decline every proposal of an unsure drafter; a fixed depth may not.
    elif runs <= 0 or (options and drafted <= 0):
        raise RuntimeError(f"{name}: speculation was not active ({runs} verifier runs, {drafted} tokens drafted)")


def run(binary: Path, model: list, automatic: bool) -> None:
    """Record ordinary decoding once, then hold every speculative configuration to it."""
    with serve(binary, [*model, "--no-mtp"]) as server:
        control = {(p, n): server.complete(p, n, GREEDY) for p in PROMPTS for n in LIMITS}
        penalized = {(p, i): server.complete(p, LIMITS[-1], law) for p in PROMPTS for i, law in enumerate(PENALIZED)}
        expect("ordinary decoding must not verify or draft", server.work(), (0, 0))
    if all(answer == control[p, LIMITS[-1]] for (p, _), answer in penalized.items()):
        raise RuntimeError("the penalties changed no control response, so they would prove nothing")
    longest = control[PROMPTS[0], LIMITS[-1]]
    text = longest["content"] or longest["reasoning"]
    if len(text) < 8:
        raise RuntimeError("the control response is too short to place a stop string")
    stop = text[len(text) // 2:][:3]
    # This prompt is complete in the prefix archive of the first server, so the new process decodes without any prefill.
    with serve(binary, [*model, "--no-mtp"]) as server:
        expect("ordinary decoding after a restart", server.complete(PROMPTS[0], LIMITS[-1], GREEDY), longest)
        stopped = server.complete(PROMPTS[0], LIMITS[-1], GREEDY, stop=[stop])
    for options in ([], [*FIXED, "1"], [*FIXED, "3"]):
        name = " ".join(options) or "defaults"
        with serve(binary, [*model, *options]) as server:
            for (prompt, limit), expected in control.items():
                expect(f"{name}: complete, {limit} tokens", server.complete(prompt, limit, GREEDY), expected)
                expect(f"{name}: streamed, {limit} tokens", server.stream(prompt, limit, GREEDY), expected)
            expect(f"{name}: complete with a stop string", server.complete(PROMPTS[0], LIMITS[-1], GREEDY, stop=[stop]), stopped)
            expect(f"{name}: streamed with a stop string", server.stream(PROMPTS[0], LIMITS[-1], GREEDY, stop=[stop]), stopped)
            for (prompt, law), expected in penalized.items():
                expect(f"{name}: penalties", server.complete(prompt, LIMITS[-1], PENALIZED[law]), expected)
                expect(f"{name}: penalties, streamed", server.stream(prompt, LIMITS[-1], PENALIZED[law]), expected)
            sampled = server.complete(PROMPTS[1], LIMITS[-1], {**SAMPLED, **PENALTIES})
            expect(f"{name}: seeded request with penalties, streamed",
                   server.stream(PROMPTS[1], LIMITS[-1], {**SAMPLED, **PENALTIES}), sampled)
            sampled = server.complete(PROMPTS[1], LIMITS[-1], SAMPLED)
            expect(f"{name}: seeded request, streamed", server.stream(PROMPTS[1], LIMITS[-1], SAMPLED), sampled)
            sampled = server.complete(PROMPTS[1], LIMITS[-1], DEFAULT_LAW)
            expect(f"{name}: the model's own sampling, streamed", server.stream(PROMPTS[1], LIMITS[-1], DEFAULT_LAW), sampled)
            server.abandon(PROMPTS[1], 200)
            expect(f"{name}: after a disconnect", server.complete(PROMPTS[0], LIMITS[-1], GREEDY), longest)
            runs, drafted = server.work()
            expect_work(name, options, automatic, (runs, drafted))
            print(f"{name}: {2 * len(control) + 2 * len(penalized) + 9} requests match; {runs} verifier runs, {drafted} tokens drafted")


def run_images(binary: Path, model: list, mmproj: Path, automatic: bool) -> None:
    """Hold speculative answers about pictures to ordinary decoding, across a changed picture and a text request."""
    # Reasoning opens with the same words about any picture, so the answer itself is requested.
    greedy, sampled_law = ({**law, "reasoning_effort": "none"} for law in (GREEDY, SAMPLED))
    first, second = (with_picture(IMAGE_QUESTION, seed) for seed in (1, 2))
    images = ["--mmproj", str(mmproj)]
    with serve(binary, [*model, "--no-mtp", *images]) as server:
        control = {n: server.complete(first, n, greedy) for n in IMAGE_LIMITS}
        changed = server.complete(second, IMAGE_LIMITS[-1], greedy)
        text = server.complete(PROMPTS[0], IMAGE_LIMITS[-1], greedy)
        expect("ordinary decoding must not verify or draft", server.work(), (0, 0))
    if changed == control[IMAGE_LIMITS[-1]]:
        raise RuntimeError(f"both pictures gave the same control answer, so a stale picture would go unnoticed: {changed}")
    print(f"pictures, answers of ordinary decoding: {control[IMAGE_LIMITS[-1]]['content'][:60]!r} and {changed['content'][:60]!r}")
    for options in ([], [*FIXED, "3"]):
        name = "pictures, " + (" ".join(options) or "defaults")
        with serve(binary, [*model, *options, *images]) as server:
            for limit, expected in control.items():
                expect(f"{name}: complete, {limit} tokens", server.complete(first, limit, greedy), expected)
                expect(f"{name}: streamed, {limit} tokens", server.stream(first, limit, greedy), expected)
            # Every request so far carried a picture, so this work cannot come from a text request.
            expect_work(name, options, automatic, server.work())
            # Same tokens, other pixels: neither the target prefix nor the drafter context may survive.
            expect(f"{name}: another picture", server.complete(second, IMAGE_LIMITS[-1], greedy), changed)
            expect(f"{name}: text after a picture", server.complete(PROMPTS[0], IMAGE_LIMITS[-1], greedy), text)
            expect(f"{name}: the first picture again", server.stream(first, IMAGE_LIMITS[-1], greedy), control[IMAGE_LIMITS[-1]])
            sampled = server.complete(first, IMAGE_LIMITS[-1], sampled_law)
            expect(f"{name}: seeded request, streamed", server.stream(first, IMAGE_LIMITS[-1], sampled_law), sampled)
            runs, drafted = server.work()
            print(f"{name}: {2 * len(control) + 4} requests match; {runs} verifier runs, {drafted} tokens drafted")


def command(arguments: list) -> str:
    """Return the standard output of one command that must succeed; logs go to the other stream. Its last table lists the speculation counters, if any."""
    environment = {**os.environ, "LLAMINAR_PERF_STATS_SUMMARY": "1", "LLAMINAR_PERF_STATS_FILTER": "dspark"}
    done = subprocess.run(arguments, capture_output=True, text=True, errors="replace", close_fds=False,
                          timeout=COMMAND_SECONDS, env=environment, check=False)
    if done.returncode:
        raise RuntimeError(f"{arguments[1]} ended with {done.returncode}:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}")
    return re.sub(r"\x1b\[[0-9;]*m", "", done.stdout)


def run_commands(binary: Path, model: list, target: Path, archive: str, automatic: bool, backend: str, cards: int) -> None:
    """Hold oneshot to ordinary decoding, then a server that applies the placement which plan chose for the same model."""
    def answer(options: list) -> tuple:
        output = command([binary, "oneshot", *model, *options, "-p", PROMPTS[1], "-n", str(LIMITS[-1]), "--temperature", "0"])
        text, _, counters = output.partition("\nResponse:\n")[2].partition("\n\u2554")
        if not text.strip():
            raise RuntimeError(f"oneshot printed no response:\n{output[-4000:]}")
        return text.rstrip("\n"), "dspark." in counters

    ordinary, speculated = answer(["--no-mtp"])
    expect("oneshot --no-mtp must not speculate", speculated, False)
    expect("oneshot --no-mtp again, from the prefix archive", answer(["--no-mtp"]), (ordinary, False))
    expect("oneshot with the defaults", answer([]), (ordinary, automatic))
    expect("oneshot with a fixed depth", answer([*FIXED, "3"]), (ordinary, True))
    if not automatic:
        try:
            answer(["--mtp"])
        except RuntimeError as error:
            if UNPRICED not in str(error):
                raise
        else:
            raise RuntimeError("--mtp without a measured cost must be refused, not ignored")
    print("oneshot: the response matches ordinary decoding")

    filters = ["--prefix-cache-disk-dir", archive, "--only-backends", backend] + (["--auto-device-counts", f"cuda={cards}"] if cards else [])
    with tempfile.TemporaryDirectory() as scratch:
        documents = {}
        for name, options in {"off": ["--no-mtp"], "on": [] if automatic else [*FIXED, "3"]}.items():
            documents[name] = Path(scratch) / f"{name}.json"
            command([binary, "plan", "-m", target, "--context-length", "512", *filters, *options, "--output", documents[name]])
        with serve(binary, ["--config", documents["off"]]) as server:
            control = server.complete(PROMPTS[0], LIMITS[-1], GREEDY)
            expect("a plan with --no-mtp must not verify or draft", server.work(), (0, 0))
        with serve(binary, ["--config", documents["on"]]) as server:
            expect("planned placement, complete", server.complete(PROMPTS[0], LIMITS[-1], GREEDY), control)
            expect("planned placement, streamed", server.stream(PROMPTS[0], LIMITS[-1], GREEDY), control)
            runs, drafted = server.work()
            if runs <= 0:
                raise RuntimeError("the planned placement did not speculate")
            print(f"plan: 2 requests match; {runs} verifier runs, {drafted} tokens drafted")


def main() -> None:
    """Check one target file with a drafter packed inside."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--mmproj", type=Path, help="vision projector of the target; send pictures")
    parser.add_argument("--placement", choices=("cpu", "cuda_tp2", "cuda_tp2_cpu2"), default="cpu")
    parser.add_argument("--gpu-experts", type=int, default=192, help="experts per layer on the cards where CPU ranks serve the others")
    parser.add_argument("--commands", action="store_true", help="check oneshot and plan instead of the server alone")
    parser.add_argument("--automatic-depth", action="store_true",
                        help="a cost was measured for this drafter on these cards, so it turns on by itself; always so on the CPU")
    args = parser.parse_args()
    automatic = args.placement == "cpu" or (args.automatic_depth and args.placement == "cuda_tp2")
    if args.commands and args.placement == "cuda_tp2_cpu2":
        parser.error("plan chooses its placement itself, so --commands needs cpu or cuda_tp2")
    # Every check starts with an empty prefix archive; the one of the user would make its first request depend on earlier runs.
    with tempfile.TemporaryDirectory(prefix="llaminar-speculative-serve-") as archive:
        model = ["-m", args.target, "--context-length", "512", "--moe-residency-maintenance", "off", *placement(args.placement, args.gpu_experts)]
        if args.placement != "cuda_tp2_cpu2":
            model += ["--prefix-cache-disk-dir", archive]
        if args.commands:
            run_commands(args.binary, model, args.target, archive, automatic, *(("cpu", 0) if args.placement == "cpu" else ("cuda", 2)))
        elif args.mmproj:
            run_images(args.binary, model, args.mmproj, automatic)
        else:
            run(args.binary, model, automatic)


if __name__ == "__main__":
    main()
