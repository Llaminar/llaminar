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
        self.assertEqual(names["shutdown_schedule"], "shutdown-computevm-amx-ci-vm-pr-134-run-99999-a1")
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

    def test_cloud_init_mounts_nvme_and_enforces_two_hour_max_self_destruct_timer(self):
        import yaml

        script = runner.build_cloud_init(120)
        parsed = yaml.safe_load(script)
        self.assertEqual(parsed["runcmd"], [["/usr/bin/bash", "/usr/local/sbin/llaminar-amx-init.sh"]])
        init_file = parsed["write_files"][0]
        self.assertEqual(init_file["path"], "/usr/local/sbin/llaminar-amx-init.sh")
        body = init_file["content"]
        self.assertIn("#!/usr/bin/env bash", body)
        self.assertIn("--on-active=120m /sbin/poweroff", body)
        self.assertIn('"/mnt/nvme/docker"', body)
        self.assertIn("/var/lib/llaminar-amx-ready", body)
        # Prove the written init script passes bash syntax validation.
        check = subprocess.run(["bash", "-n"], input=body, text=True, capture_output=True, check=False)
        self.assertEqual(check.returncode, 0, msg=check.stderr)
        with self.assertRaises(ValueError):
            runner.build_cloud_init(0)
        with self.assertRaises(ValueError):
            runner.build_cloud_init(121)

    def test_multi_region_slot_resolution_vnet_naming_and_failover(self):
        self.assertEqual(runner.vnet_name_for_location("eastus2"), "vnet-llaminar-amx-ci")
        self.assertEqual(runner.vnet_name_for_location("centralus"), "vnet-llaminar-amx-ci-centralus")
        # Deterministic rotation preserves all unique regions across distinct leases.
        pool = "eastus2,eastus,centralus,westus2"
        locs_a = runner.resolve_candidate_locations("", pool, "pr-137-r1-a1")
        locs_b = runner.resolve_candidate_locations("", pool, "pr-137-r1-a1")
        self.assertEqual(locs_a, locs_b)
        self.assertEqual(sorted(locs_a), sorted(["eastus2", "eastus", "centralus", "westus2"]))
        self.assertEqual(runner.resolve_candidate_locations("westus3", "", "pr-137-r1-a1"), ["westus3"])

        # Simulate LowPriorityCores on first region -> partial cleanup -> clean allocation on second region.
        names = runner.lease_resource_names("pr-137-r2-a1")
        calls = []

        def fake_az(args, *, check=True, capture=True):
            calls.append(args)
            if args[:2] == ["vm", "create"]:
                loc = args[args.index("--location") + 1]
                if loc == "eastus2":
                    return subprocess.CompletedProcess(
                        args, 1, stdout="", stderr="Operation could not be completed: LowPriorityCores exceeded"
                    )
                return subprocess.CompletedProcess(
                    args, 0,
                    stdout=json.dumps({
                        "id": f"/subscriptions/0000/resourceGroups/rg/providers/Microsoft.Compute/virtualMachines/{names['vm']}",
                        "publicIpAddress": "203.0.113.55",
                    }),
                    stderr="",
                )
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        with patch.object(runner, "ensure_network", side_effect=lambda rg, loc: runner.vnet_name_for_location(loc)), \
             patch.object(runner, "run_az", side_effect=fake_az):
            selected, info = runner.provision_spot_vm_with_failover(
                resource_group="rg-amx",
                candidate_locations=["eastus2", "centralus"],
                vm_size="Standard_E2ds_v6",
                image=runner.DEFAULT_IMAGE,
                names=names,
                controller_cidr="203.0.113.10/32",
                ssh_pub_key_path=Path("/tmp/k.pub"),
                cloud_init_path=Path("/tmp/c.yaml"),
                created_utc="2026-12-27T10:00:00Z",
                reap_age_minutes=120,
            )
        self.assertEqual(selected, "centralus")
        self.assertEqual(info["publicIpAddress"], "203.0.113.55")
        # Confirm centralus NIC referenced the regional shared VNet and eastus2 partial lease was cleaned up.
        nic_creates = [c for c in calls if c[:3] == ["network", "nic", "create"]]
        self.assertEqual(len(nic_creates), 2)
        self.assertIn("vnet-llaminar-amx-ci-centralus", nic_creates[1])
        self.assertTrue(any(c[:3] == ["network", "nic", "delete"] for c in calls))

    def test_auto_shutdown_schedule_arms_within_two_hours_and_wraps_midnight(self):
        self.assertEqual(
            runner.compute_auto_shutdown_hhmm(datetime(2026, 12, 27, 23, 15, tzinfo=timezone.utc), 120),
            "0115",
        )
        with self.assertRaises(ValueError):
            runner.compute_auto_shutdown_hhmm(datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc), 121)

        with tempfile.TemporaryDirectory() as tmp:
            names = runner.lease_resource_names("pr-137-r5-a1")
            captured = []

            def fake_az(args, *, check=True, capture=True):
                captured.append(args)
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            vm_id = f"/subscriptions/1111/resourceGroups/rg-amx/providers/Microsoft.Compute/virtualMachines/{names['vm']}"
            with patch.object(runner, "run_az", side_effect=fake_az):
                runner.arm_auto_shutdown_schedule(
                    vm_id=vm_id,
                    location="centralus",
                    names=names,
                    created_utc="2026-12-27T10:00:00Z",
                    shutdown_time_hhmm="1200",
                    tmp_dir=Path(tmp),
                )
            self.assertEqual(len(captured), 1)
            cmd = captured[0]
            self.assertEqual(cmd[:3], ["rest", "--method", "PUT"])
            uri = cmd[cmd.index("--uri") + 1]
            self.assertIn(f"/providers/Microsoft.DevTestLab/schedules/{names['shutdown_schedule']}", uri)
            body_arg = cmd[cmd.index("--body") + 1]
            self.assertTrue(body_arg.startswith("@"))
            payload = json.loads(Path(body_arg[1:]).read_text(encoding="utf-8"))
            self.assertEqual(payload["location"], "centralus")
            self.assertEqual(payload["tags"]["llaminar-lease"], names["lease_id"])
            self.assertEqual(payload["properties"]["status"], "Enabled")
            self.assertEqual(payload["properties"]["taskType"], "ComputeVmShutdownTask")
            self.assertEqual(payload["properties"]["dailyRecurrence"]["time"], "1200")
            self.assertEqual(payload["properties"]["timeZoneId"], "UTC")
            self.assertEqual(payload["properties"]["targetResourceId"], vm_id)

    def test_teardown_deletes_all_lease_resources_including_schedule_and_verifies_empty(self):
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
        self.assertTrue(any(
            c[:2] == ["resource", "delete"] and "Microsoft.DevTestLab/schedules" in c
            for c in calls
        ))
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
                locations="",
                vm_size="Standard_E2ds_v6",
                image=runner.DEFAULT_IMAGE,
                lease_id="pr-99-r1-a1",
                staged_image="ghcr.io/llaminar/llaminar@sha256:" + "a" * 64,
                output=Path(tmp) / "out",
                shard_index=0,
                shard_count=1,
                self_destruct_minutes=120,
                reap_age_minutes=120,
            )
            with patch.object(runner, "reap_stale_leases", return_value=[]), \
                 patch.object(runner, "detect_controller_ipv4", return_value="203.0.113.10/32"), \
                 patch.object(runner, "ensure_network", side_effect=RuntimeError("simulated azure failure")), \
                 patch.object(runner, "teardown_lease") as teardown:
                with self.assertRaisesRegex(RuntimeError, "simulated azure failure"):
                    runner.run_amx_spot_test(args)
            teardown.assert_called_once_with("rg-llaminar-amx-ci-eastus2", "pr-99-r1-a1")

    def test_pr_amx_workflow_uses_oidc_prebuilt_amx_gate_multiregion_and_two_hour_cap(self):
        import yaml

        workflow_text = (ROOT / ".github/workflows/pr-amx.yml").read_text(encoding="utf-8")
        workflow = yaml.load(workflow_text, Loader=yaml.BaseLoader)
        self.assertIn("compile-shards", workflow["jobs"])
        self.assertIn("build-test-runner", workflow["jobs"])
        self.assertIn("amx-spot-tests", workflow["jobs"])
        self.assertIn("failed-job-logs", workflow["jobs"])
        self.assertEqual(workflow["jobs"]["amx-spot-tests"]["timeout-minutes"], "120")
        self.assertIn("id-token: write", workflow_text)
        self.assertIn("azure/login@v2", workflow_text)
        self.assertNotIn("client-secret", workflow_text)
        self.assertIn("--enable-cuda OFF", workflow_text)
        self.assertIn("--enable-rocm OFF", workflow_text)
        self.assertIn("--build-type Integration+Release", workflow_text)
        self.assertIn("--cmake-targets v2_amx_pr_gate", workflow_text)
        self.assertIn('--expected "cpp:12"', workflow_text)
        shard_kinds = {s["kind"] for s in workflow["jobs"]["compile-shards"]["strategy"]["matrix"]["shard"]}
        self.assertEqual(shard_kinds, {"cpp"})
        self.assertIn("LLAMINAR_DOCKER_CCACHE_MAXSIZE: 16G", workflow_text)
        self.assertIn("--stage-test-runner", workflow_text)
        self.assertIn("--cpu-isa AMX", workflow_text)
        self.assertIn("azure_amx_spot_runner.py run", workflow_text)
        self.assertIn('--locations "$AZURE_AMX_LOCATIONS"', workflow_text)
        self.assertIn("--self-destruct-minutes 120", workflow_text)
        self.assertIn("--reap-age-minutes 120", workflow_text)
        self.assertIn("if: always()", workflow_text)
        self.assertIn("azure_amx_spot_runner.py teardown", workflow_text)
        self.assertIn("Standard_E2ds_v6", workflow_text)


if __name__ == "__main__":
    unittest.main()
