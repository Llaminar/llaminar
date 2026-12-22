"""Exercise the two terminal protocols and reject mixed cache tiers and stale observations."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "ci"))
from deepseek4_terminal_pairs import Endpoint, score


class TerminalPairs(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def record(self, i, limit, *, restored=False, split=0.005):
        seconds = 1.0 + (limit - 1) * 0.01
        matched = 3 if restored else 0
        request = dict(temperature=0, seed=42, max_tokens=limit, messages=[{"role": "user", "content": "S"}])
        response = dict(token_ids=dict(prompt=[1, 7, 9], completion=list(range(limit))),
                        choices=[dict(finish_reason="length")], usage=dict(prompt_tokens=3,
                        completion_tokens=limit, prompt_tokens_details=dict(cached_tokens=matched)))
        stats = dict(sequence=i + 1, handler_status=200, outcome="completed", prompt_tokens=3,
                     completion_tokens=limit, mtp=dict(enabled=False, verifier_runs=0),
                     prefix_cache=dict(enabled=restored, hit=restored, partial_hit=False, bypassed=False,
                                       storage_tier="ram" if restored else "none", matched_tokens=matched),
                     throughput=dict(prefill_uncached_tokens=3 - matched),
                     timings=dict(prefill_seconds=split, decode_seconds=seconds - split,
                                  service_seconds=seconds + .01, ttft_seconds=seconds + .01,
                                  latency_seconds=seconds + .02))
        start = i * 4_000_000_000
        wall = [start, start + round((seconds + .03) * 1e9)]
        for name, value in (("body", request), ("result", response), ("stats", dict(last_request=stats)), ("wall", wall)):
            (self.root / f"{name}{i}.json").write_text(json.dumps(value), encoding="utf-8")
        return Endpoint.load(self.root, i)

    def test_async_prefill_return_does_not_change_rate(self):
        long = self.record(0, 130, split=.9)
        short = self.record(1, 1)
        result = score(long, short)
        self.assertEqual(result, score(short, long))
        self.assertEqual(result, score(long, self.record(1, 1, split=.75)))
        self.assertEqual(result["additional_forwards"], 129)
        self.assertEqual(result["prefill_tokens_per_second"], 3)
        for key in ("terminal", "service", "client"):
            self.assertAlmostEqual(result[f"{key}_ms_per_forward"], 10)

    def test_same_tier_restore_is_not_prefill(self):
        short = self.record(0, 2, restored=True)
        long = self.record(1, 130, restored=True)
        result = score(short, long)
        self.assertEqual(result["additional_forwards"], 128)
        self.assertAlmostEqual(result["terminal_ms_per_forward"], 10)
        self.assertNotIn("prefill_tokens_per_second", result)
        with self.assertRaisesRegex(ValueError, "restore regimes"):
            score(replace(short, tier="mixed"), long)
        with self.assertRaisesRegex(ValueError, "ambiguous restore tier"):
            score(replace(short, tier="mixed"), replace(long, tier="mixed"))

    def test_mismatched_terminal(self):
        short, long = self.record(0, 1), self.record(1, 130)
        for change in (dict(completion=[7]), dict(prompt=[1, 9, 7]), dict(request={}),
                       dict(wall=None), dict(wall=long.wall), dict(terminal_ms=long.terminal_ms)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score(replace(short, **change), long)
        with self.assertRaisesRegex(ValueError, "endpoint lengths"):
            score(self.record(0, 2), long)

    def test_invalid_observations(self):
        self.record(0, 1)
        path = self.root / "stats0.json"
        original = path.read_text(encoding="utf-8")
        for key, field, value in (("mtp", "enabled", True), ("timings", "decode_seconds", float("nan")),
                                  ("prefix_cache", "partial_hit", True), ("prefix_cache", "matched_tokens", 1),
                                  (None, "sequence", 3), (None, "completion_tokens", 5)):
            stats = json.loads(original)["last_request"]
            target = stats[key] if key else stats
            target[field] = value
            path.write_text(json.dumps(dict(last_request=stats)), encoding="utf-8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                Endpoint.load(self.root, 0)


if __name__ == "__main__":
    unittest.main()
