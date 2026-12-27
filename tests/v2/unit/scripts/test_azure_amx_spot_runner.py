#!/usr/bin/env python3
"""@file test_azure_amx_spot_runner.py
@brief Unit tests for the on-demand ephemeral Azure AMX Spot CI runner driver and workflow contract.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import azure_amx_spot_runner as runner


class AzureAMXSpotRunnerTests(unittest.TestCase):
    """Verify Spot billing contract, guaranteed teardown, stale reaping, and OIDC workflow wiring."""

    def test_sanitize_lease_id_and_resource_names(self):
        names = runner.lease_resource_names("PR_134/Run#99999-A1")
        self.assertEqual(names["lease_id"], "pr-134-run-99999-a1")
        self.assertEqual(names["vm"], "amx-ci-vm-pr-134-run-99999-a1")
        self.assertEqual(names["nic"], "amx-ci-nic-pr-134-run-99999-a1")
        self.assertEqual(names["pip"], "amx-ci-pip-pr-134-run-99999-a1")
        self.assertEqual(names["nsg"], "amx-ci-nsg-pr-134-run-99999-a1")
        self.assertEqual(names["osdisk"], "amx-ci-osdisk-pr-134-run-99999-a1")
        with self.assertRaises(ValueError):
            runner.sanitize_lease_id("!!")

    def test_spot_vm_command_enforces_spot_delete_and_cleanup_options(self):
        names = runner.lease_resource_names("pr-42-r1-a1")
        cmd = runner.build_spot_vm_create_command(
            resource_group="rg-llaminar-amx-ci-eastus2",
            location="eastus2",
            vm_size="Standard_E2ds_v6",
            image=runner.DEFAULT_IMAGE,
            names=names,
            ssh_pub_key_path=Path("/tmp/id_ed25519.pub"),
            cloud_init_path=Path("/tmp/cloud-init.yaml"),
            created_utc="2026-12-26T19:00:00Z",
        )
        pairs = list(zip(cmd, cmd[1:]))
        self.assertIn(("--priority", "Spot"), pairs)
        self.assertIn(("--security-type", "Standard"), pairs)
        self.assertIn(("--eviction-policy", "Delete"), pairs)
        self.assertIn(("--max-price", "-1"), pairs)
        self.assertIn(("--os-disk-delete-option", "Delete"), pairs)
        self.assertIn(("--nic-delete-option", "Delete"), pairs)
        self.assertIn(("--size", "Standard_E2ds_v6"), pairs)
        with self.assertRaises(ValueError):
            runner.build_spot_vm_create_command(
                resource_group="rg", location="eastus2", vm_size="invalid-sku",
                image=runner.DEFAULT_IMAGE, names=names,
                ssh_pub_key_path=Path("/tmp/k.pub"), cloud_init_path=Path("/tmp/c.yaml"),
                created_utc="2026-12-26T19:00:00Z",
            )

    def test_cloud_init_mounts_nvme_and_sets_self_destruct_timer(self):
        import yaml

        script = runner.build_cloud_init(180)
        parsed = yaml.safe_load(script)
        self.assertEqual(parsed["runcmd"], [["/usr/bin/bash", "/usr/local/sbin/llaminar-amx-init.sh"]])
        init_file = parsed["write_files"][0]
        self.assertEqual(init_file["path"], "/usr/local/sbin/llaminar-amx-init.sh")
        body = init_file["content"]
        self.assertIn("#!/usr/bin/env bash", body)
        self.assertIn("--on-active=180m /sbin/poweroff", body)
        self.assertIn('"/mnt/nvme/docker"', body)
        self.assertIn("/var/lib/llaminar-amx-ready", body)
        # Prove the written init script passes bash syntax validation.
        check = subprocess.run(["bash", "-n"], input=body, text=True, capture_output=True, check=False)
        self.assertEqual(check.returncode, 0, msg=check.stderr)
        with self.assertRaises(ValueError):
            runner.build_cloud_init(0)

    def test_teardown_deletes_all_lease_resources_and_verifies_empty(self):
        calls = []

        def fake_az(args, *, check=True, capture=True):
            calls.append(args)
            if args[:2] == ["resource", "list"]:
                # Azure CLI forbids combining -g/--resource-group with --tag.
                self.assertNotIn("--tag", args)
                return subprocess.CompletedProcess(args, 0, stdout="[]", stderr="")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        with patch.object(runner, "run_az", side_effect=fake_az):
            runner.teardown_lease("rg-llaminar-amx-ci-eastus2", "pr-7-r1-a1")
        self.assertEqual(calls[0][:3], ["vm", "delete", "-g"])
        self.assertTrue(any(c[:3] == ["network", "nic", "delete"] for c in calls))
        self.assertTrue(any(c[:2] == ["disk", "delete"] for c in calls))
        self.assertTrue(any(c[:3] == ["network", "public-ip", "delete"] for c in calls))
        self.assertTrue(any(c[:3] == ["network", "nsg", "delete"] for c in calls))
        self.assertEqual(calls[-1][:2], ["resource", "list"])

    def test_reap_deletes_only_stale_non_shared_leases(self):
        now = datetime(2026, 12, 26, 19, 0, 0, tzinfo=timezone.utc)
        resources = [
            {"tags": {"llaminar-purpose": runner.PURPOSE_TAG, "llaminar-shared": "true",
                      "llaminar-lease": "shared-vnet", "llaminar-created-utc": "2020-01-01T00:00:00Z"}},
            {"tags": {"llaminar-purpose": runner.PURPOSE_TAG,
                      "llaminar-lease": "stale-1", "llaminar-created-utc": "2026-12-26T15:00:00Z"}},
            {"tags": {"llaminar-purpose": runner.PURPOSE_TAG,
                      "llaminar-lease": "fresh-1", "llaminar-created-utc": "2026-12-26T18:30:00Z"}},
            {"tags": {"llaminar-purpose": "unrelated",
                      "llaminar-lease": "stale-other", "llaminar-created-utc": "2020-01-01T00:00:00Z"}},
        ]
        retired = []

        def fake_az(args, *, check=True, capture=True):
            self.assertNotIn("--tag", args)
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(resources), stderr="")

        with patch.object(runner, "run_az", side_effect=fake_az), \
             patch.object(runner, "teardown_lease", side_effect=lambda rg, lid: retired.append((rg, lid))):
            result = runner.reap_stale_leases("rg-amx", 120, now_utc=now)
        self.assertEqual(result, ["stale-1"])
        self.assertEqual(retired, [("rg-amx", "stale-1")])

    def test_run_always_tears_down_even_on_provisioning_or_ssh_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                resource_group="rg-llaminar-amx-ci-eastus2",
                location="eastus2",
                vm_size="Standard_E2ds_v6",
                image=runner.DEFAULT_IMAGE,
                lease_id="pr-99-r1-a1",
                staged_image="ghcr.io/llaminar/llaminar@sha256:" + "a" * 64,
                output=Path(tmp) / "out",
                shard_index=0,
                shard_count=1,
                self_destruct_minutes=90,
                reap_age_minutes=120,
            )
            with patch.object(runner, "reap_stale_leases", return_value=[]), \
                 patch.object(runner, "detect_controller_ipv4", return_value="203.0.113.10/32"), \
                 patch.object(runner, "ensure_network", side_effect=RuntimeError("simulated azure failure")), \
                 patch.object(runner, "teardown_lease") as teardown:
                with self.assertRaisesRegex(RuntimeError, "simulated azure failure"):
                    runner.run_amx_spot_test(args)
            teardown.assert_called_once_with("rg-llaminar-amx-ci-eastus2", "pr-99-r1-a1")

    def test_pr_amx_workflow_uses_oidc_prebuilt_stage_and_always_teardown(self):
        import yaml

        workflow_text = (ROOT / ".github/workflows/pr-amx.yml").read_text(encoding="utf-8")
        workflow = yaml.load(workflow_text, Loader=yaml.BaseLoader)
        self.assertIn("compile-shards", workflow["jobs"])
        self.assertIn("build-test-runner", workflow["jobs"])
        self.assertIn("amx-spot-tests", workflow["jobs"])
        self.assertIn("failed-job-logs", workflow["jobs"])
        self.assertIn("id-token: write", workflow_text)
        self.assertIn("azure/login@v2", workflow_text)
        self.assertNotIn("client-secret", workflow_text)
        self.assertIn("--build-type Integration+Release", workflow_text)
        self.assertIn('--cmake-targets "v2_unit_gate v2_production_test_preflight_gate"', workflow_text)
        self.assertIn("--stage-test-runner", workflow_text)
        self.assertIn("--cpu-isa AMX", workflow_text)
        self.assertIn("azure_amx_spot_runner.py run", workflow_text)
        self.assertIn("if: always()", workflow_text)
        self.assertIn("azure_amx_spot_runner.py teardown", workflow_text)
        self.assertIn("Standard_E2ds_v6", workflow_text)


if __name__ == "__main__":
    unittest.main()
