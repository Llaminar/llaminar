"""Device-free tests of scripts/benchmarks/expert_movement_campaign.py with a stand-in for the engine."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[4] / "scripts/benchmarks/expert_movement_campaign.py"
ENGINE = '''#!{python}
import json, os, pathlib, sys, time
assert "LLAMINAR_PERF_STATS_JSON" not in os.environ
campaign = json.loads(pathlib.Path(sys.argv[sys.argv.index("--benchmark-campaign") + 1]).read_text())
moving = "moving" in sys.argv
time.sleep(0.3)  # start-up, outside the measured time
out = pathlib.Path(campaign["output_directory"]); out.mkdir()
if moving: print("[ExpertOverlay][Residency] Authored distributed proposal device=x migrations=7 cycles=3")
rows = []
for cell in campaign["cells"]:
    time.sleep(0.05 if moving else 0.25)
    tokens = [1, 2, 4 if "--wrong" in sys.argv else 3]
    (out / (cell["id"] + ".json")).write_text(json.dumps({{"prompt": {{"token_ids": [1, 2]}}, "iterations": [{{"timing_ms": {{"prefill": 10 if moving else 2000, "decode": 5}}, "generated_token_ids": tokens}}]}}))
    rows.append({{"id": cell["id"], "file": cell["id"] + ".json", "success": True}})
(out / "summary.json").write_text(json.dumps({{"success": True, "cells": rows}}))
'''


class ExpertMovementCampaign(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.engine = self.home / "engine"
        self.engine.write_text(ENGINE.format(python=sys.executable))
        self.engine.chmod(self.engine.stat().st_mode | stat.S_IXUSR)
        self.workload = self.home / "w.json"
        self.workload.write_text(json.dumps({"name": "w", "n_predict": 3, "prompts": [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}]}))

    def call(self, *arguments):
        environment = os.environ | {"LLAMINAR_PERF_STATS_JSON": "/nonexistent/stats.json"}
        return subprocess.run([sys.executable, str(SCRIPT), *arguments], capture_output=True, text=True, env=environment)

    def pair(self, number, moving="moving"):
        return self.call("run", "--binary", str(self.engine), "--workload", str(self.workload), "--arm", "fixed=", "--arm", f"moving={moving}",
                         "--pair", str(number), "--out", str(self.home / "out"), "--quiet-seconds", "0", "--", "--shared-flag")

    def results(self):
        return {path.parent.name: json.loads(path.read_text()) for path in (self.home / "out").glob("*/result.json")}

    def calm(self):
        """Forget compilers that really ran on the machine of this test."""
        for path in (self.home / "out").glob("*/result.json"):
            result = json.loads(path.read_text())
            result["host"]["samples_with_compilers"] = 0
            path.write_text(json.dumps(result))

    def test_order_alternates_and_startup_is_not_measured(self):
        for number in (0, 1):
            done = self.pair(number)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        results = self.results()
        self.assertEqual(set(results), {"w-0-0-fixed", "w-0-1-moving", "w-1-0-moving", "w-1-1-fixed"})
        for result in results.values():
            self.assertIn("--shared-flag", result["command"])
            self.assertGreaterEqual(result["startup_s"], 0.25)
        self.assertEqual(results["w-0-1-moving"]["proposals"], {"count": 1, "migrations": 7})
        self.assertGreaterEqual(results["w-0-0-fixed"]["first_request_to_exit_s"], 0.45)
        self.calm()
        text = self.call("report", "--out", str(self.home / "out"), "--base", "fixed", "--other", "moving")
        self.assertEqual(text.returncode, 0, text.stderr)
        self.assertIn("2 quiet pairs, 2 positive", text.stdout)
        self.assertIn("in requests 2 positive, median +3.98 s", text.stdout)

    def test_computing_run_of_another_engine_disturbs(self):
        other = self.home / "other"
        other.mkdir()
        busy = other / "llaminar2"
        # a copy, because the kernel names the process after the file and reports the resolved executable
        shutil.copy(os.path.realpath(sys.executable), busy)
        process = subprocess.Popen([str(busy), "-S", "-c", "while True: pass"], env=os.environ | {"PYTHONHOME": sys.base_prefix, "LD_LIBRARY_PATH": sys.base_prefix + "/lib"})
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        time.sleep(0.5)
        self.assertIsNone(process.poll())
        sys.path.insert(0, str(SCRIPT.parent))
        import expert_movement_campaign as campaign
        found = {own: campaign.compilers(own) for own in (self.engine, busy.resolve())}
        self.assertGreaterEqual(found[self.engine], found[busy.resolve()] + 1)

    def test_report_leaves_out_disturbed_pairs(self):
        self.assertEqual(self.pair(0).returncode, 0)
        self.calm()
        path = self.home / "out/w-0-1-moving/result.json"
        result = json.loads(path.read_text())
        result["host"]["samples_with_compilers"] = 1
        path.write_text(json.dumps(result))
        text = self.call("report", "--out", str(self.home / "out"), "--base", "fixed", "--other", "moving").stdout
        self.assertIn("repeat: a compiler or another engine ran", text)
        self.assertNotIn("quiet pairs", text)

    def test_report_fails_when_tokens_differ(self):
        self.assertEqual(self.pair(0, "moving --wrong").returncode, 0)
        text = self.call("report", "--out", str(self.home / "out"), "--base", "fixed", "--other", "moving")
        self.assertEqual(text.returncode, 1)
        self.assertIn("TOKENS DIFFER", text.stdout)


if __name__ == "__main__":
    unittest.main()
