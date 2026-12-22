#!/usr/bin/env python3
"""Compare speculative and ordinary decoding through the public HTTP server, complete and streamed."""

import argparse
import json
import re
import socket
import subprocess
import threading
import urllib.request
from contextlib import contextmanager
from pathlib import Path

READY_SECONDS = 600
REQUEST_SECONDS = 600
PROMPTS = ("List three prime numbers.", "Write one sentence about rivers and then repeat it twice.")
LIMITS = (1, 2, 3, 7, 24)
GREEDY = {"temperature": 0}
SAMPLED = {"temperature": 0.8, "top_k": 4, "top_p": 0.94, "seed": 42}


class Server:
    """One server process and the requests this check sends to it."""

    def __init__(self, port: int) -> None:
        self.root = f"http://127.0.0.1:{port}"

    def _open(self, prompt: str, limit: int, law: dict, stream: bool, **extra):
        body = {"model": "target", "messages": [{"role": "user", "content": prompt}], "max_tokens": limit, "stream": stream, **law, **extra}
        if stream:
            body["stream_options"] = {"include_usage": True}
        request = urllib.request.Request(f"{self.root}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=REQUEST_SECONDS)

    def complete(self, prompt: str, limit: int, law: dict, **extra) -> dict:
        """Return the visible outcome of one ordinary request."""
        with self._open(prompt, limit, law, False, **extra) as response:
            value = json.load(response)
        choice, message = value["choices"][0], value["choices"][0]["message"]
        return {"reasoning": message.get("reasoning_content") or "", "content": message.get("content") or "",
                "finish": choice["finish_reason"], "tokens": value["usage"]["completion_tokens"]}

    def stream(self, prompt: str, limit: int, law: dict, **extra) -> dict:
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
def serve(binary: Path, target: Path, options: list):
    """Own one server from readiness to a clean exit."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [binary, "serve", "-m", target, "--mpi-procs", "1", "--device", "cpu:0", "--context-length", "512",
               "--moe-residency-maintenance", "off", "--port", str(port), *options]
    # Keep the canonical CTest guardian's inheritable descendants receipt.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", close_fds=False)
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
    finally:
        process.terminate()
        try:
            process.wait(120)
        except subprocess.TimeoutExpired:
            process.kill()
            raise
        finally:
            reader.join(10)


def expect(name: str, actual, expected) -> None:
    if actual != expected:
        raise RuntimeError(f"{name}:\n  got      {actual}\n  expected {expected}")


def run(binary: Path, target: Path) -> None:
    """Record ordinary decoding once, then hold every speculative configuration to it."""
    with serve(binary, target, ["--no-mtp"]) as server:
        control = {(p, n): server.complete(p, n, GREEDY) for p in PROMPTS for n in LIMITS}
        expect("ordinary decoding must not verify or draft", server.work(), (0, 0))
    longest = control[PROMPTS[0], LIMITS[-1]]
    text = longest["content"] or longest["reasoning"]
    if len(text) < 8:
        raise RuntimeError("the control response is too short to place a stop string")
    stop = text[len(text) // 2:][:3]
    with serve(binary, target, ["--no-mtp"]) as server:
        stopped = server.complete(PROMPTS[0], LIMITS[-1], GREEDY, stop=[stop])
    for options in ([], ["--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "1"], ["--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "3"]):
        name = " ".join(options) or "defaults"
        with serve(binary, target, options) as server:
            for (prompt, limit), expected in control.items():
                expect(f"{name}: complete, {limit} tokens", server.complete(prompt, limit, GREEDY), expected)
                expect(f"{name}: streamed, {limit} tokens", server.stream(prompt, limit, GREEDY), expected)
            expect(f"{name}: complete with a stop string", server.complete(PROMPTS[0], LIMITS[-1], GREEDY, stop=[stop]), stopped)
            expect(f"{name}: streamed with a stop string", server.stream(PROMPTS[0], LIMITS[-1], GREEDY, stop=[stop]), stopped)
            sampled = server.complete(PROMPTS[1], LIMITS[-1], SAMPLED)
            expect(f"{name}: seeded request, streamed", server.stream(PROMPTS[1], LIMITS[-1], SAMPLED), sampled)
            server.abandon(PROMPTS[1], 200)
            expect(f"{name}: after a disconnect", server.complete(PROMPTS[0], LIMITS[-1], GREEDY), longest)
            runs, drafted = server.work()
            # Adaptive depth may decline every proposal of an unsure drafter; a fixed depth may not.
            if runs <= 0 or (options and drafted <= 0):
                raise RuntimeError(f"{name}: speculation was not active ({runs} verifier runs, {drafted} tokens drafted)")
            print(f"{name}: {2 * len(control) + 5} requests match; {runs} verifier runs, {drafted} tokens drafted")


def main() -> None:
    """Check one target file with a drafter packed inside."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    run(args.binary, args.target)


if __name__ == "__main__":
    main()
