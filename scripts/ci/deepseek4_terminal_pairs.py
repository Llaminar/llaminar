#!/usr/bin/env python3
"""Score paired DeepSeek-V4 HTTP terminals without treating enqueue as completion.

Read bodyN.json, resultN.json, statsN.json (the snapshot immediately after N)
and optionally wallN.json ([start_ns, end_ns], monotonic) from one service.
Indices are zero-based. This scorer verifies endpoint matching, not GPU execution,
host exclusivity, model identity, or whether the service had instrumentation.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def milliseconds(timings, key):
    value = timings[key]
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, f"invalid {key}")
    return value * 1000


@dataclass(frozen=True)
class Endpoint:
    index: int
    request: dict
    prompt: list[int]
    completion: list[int]
    restored: bool
    tier: str
    terminal_ms: float
    service_ms: float
    ttft_ms: float
    wall: tuple[int, int] | None

    @classmethod
    def load(cls, root, index):
        def read(name):
            return json.loads((root / f"{name}{index}.json").read_text(encoding="utf-8"))

        require(index >= 0, "negative request index")
        body, reply, stats = read("body"), read("result"), read("stats")["last_request"]
        require(stats["sequence"] == index + 1 and stats["handler_status"] == 200 and
                stats["outcome"] == "completed", "stale or unsuccessful request")
        require(body["temperature"] == 0 and not body.get("stream", False) and
                not stats["mtp"]["enabled"] and stats["mtp"]["verifier_runs"] == 0,
                "expected non-streaming greedy ordinary decode")
        prompt, completion = (reply["token_ids"][k] for k in ("prompt", "completion"))
        require(all(isinstance(ids, list) and ids and all(type(t) is int and t >= 0 for t in ids)
                    for ids in (prompt, completion)), "invalid token IDs")
        n, m = len(prompt), len(completion)
        usage = reply["usage"]
        require(n == usage["prompt_tokens"] == stats["prompt_tokens"] and
                m == usage["completion_tokens"] == stats["completion_tokens"] == body.pop("max_tokens") and
                len(reply["choices"]) == 1 and reply["choices"][0]["finish_reason"] == "length",
                "incomplete endpoint or inconsistent token counts")
        cache = stats["prefix_cache"]
        restored = cache["enabled"]
        matched = n if restored else 0
        require(isinstance(restored, bool) and cache["hit"] is restored and
                not cache["partial_hit"] and not cache["bypassed"] and
                matched == cache["matched_tokens"] == usage["prompt_tokens_details"]["cached_tokens"] and
                stats["throughput"]["prefill_uncached_tokens"] == n - matched,
                "expected disabled cache or complete prefix restore")
        times = stats["timings"]
        # The two intervals share prefill_ended_. Adding cancels that host
        # timestamp, even when pending device work was charged to decode.
        terminal = milliseconds(times, "prefill_seconds") + milliseconds(times, "decode_seconds")
        service = milliseconds(times, "service_seconds")
        ttft = milliseconds(times, "ttft_seconds")
        latency = milliseconds(times, "latency_seconds")
        require(0 < terminal <= service <= latency and 0 < ttft <= latency, "invalid terminal ordering")
        wall = None
        if (root / f"wall{index}.json").exists():
            begin, end = read("wall")
            require(type(begin) is int and type(end) is int and 0 <= begin < end and
                    (end - begin) / 1e6 >= latency, "invalid monotonic client interval")
            wall = begin, end
        return cls(index, body, prompt, completion, restored, cache["storage_tier"],
                   terminal, service, ttft, wall)


def score(first, second):
    """Difference terminal intervals in length order, independent of issue order."""
    short, long = sorted((first, second), key=lambda x: len(x.completion))
    require(short.index != long.index and short.request == long.request and short.prompt == long.prompt,
            "different requests or prompt IDs")
    require((short.restored, short.tier) == (long.restored, long.tier), "different restore regimes")
    # A mixed source is a union of tier bits, not a byte split. Two such
    # observations need not have restored the same amount from each tier.
    tiers = ("device-hot", "ram", "disk-hydrated") if short.restored else ("none",)
    require(short.tier in tiers, "ambiguous restore tier")
    require(short.completion == long.completion[:len(short.completion)], "unequal token history")
    expected = (2, 130) if short.restored else (1, 130)
    require((len(short.completion), len(long.completion)) == expected, "wrong endpoint lengths")
    # The first sampled ID is not a decode forward. It cancels in the slope.
    steps = len(long.completion) - len(short.completion)
    result = {"prompt_tokens": len(short.prompt), "restored": short.restored, "additional_forwards": steps,
              "terminal_ms_per_forward": (long.terminal_ms - short.terminal_ms) / steps,
              "service_ms_per_forward": (long.service_ms - short.service_ms) / steps,
              "short_ttft_ms": short.ttft_ms, "long_ttft_ms": long.ttft_ms}
    if not short.restored:
        result["one_id_ms"] = short.terminal_ms
        result["prefill_tokens_per_second"] = len(short.prompt) * 1000 / short.terminal_ms
    if short.wall or long.wall:
        require(short.wall and long.wall, "missing client interval")
        earlier, later = sorted((short, long), key=lambda x: x.index)
        require(earlier.wall[1] <= later.wall[0], "client order mismatch")
        delta = (long.wall[1] - long.wall[0]) - (short.wall[1] - short.wall[0])
        result["client_ms_per_forward"] = delta / (steps * 1e6)
    require(all(v > 0 for k, v in result.items() if k.endswith("_per_forward")), "nonpositive slope")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", type=Path)
    parser.add_argument("indices", type=int, nargs=2, metavar=("FIRST", "SECOND"))
    args = parser.parse_args()
    try:
        result = score(*(Endpoint.load(args.service, i) for i in args.indices))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
