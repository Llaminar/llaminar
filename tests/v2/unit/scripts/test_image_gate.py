#!/usr/bin/env python3
## @file test_image_gate.py
#  @brief Exercise PR and master image publication commands, hardware scope and failure evidence.
"""Device-free contracts for model-free PR and master image-publication gates.

The x86 PR workflow consumes the shared image driver in independent ISA jobs.
The native ARM64 PR workflow uses the same CTest execution and evidence
contracts with its own label-scoped inventory.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/ci"))

import apply_master_ruleset as ruleset
import run_image_gate as gate
import run_production_pipeline as pipeline
import prebuilt_test_image
import run_pr_tests as pr_runner


def images(isa: str) -> dict:
    """Return just the immutable IDs needed by the outer develop transaction."""
    return {"test-runner": {"id": f"test-runner-{isa.lower()}"},
            "runtime": {"id": f"runtime-{isa.lower()}"}}


def pr_report(scope: pr_runner.PRTestScope = pr_runner.PRTestScope.HOST) -> dict:
    """Build a scoped PR receipt; full accelerator preflight remains unproven."""
    report = {"schema": 1, "scope": scope.value, "complete": True, "return_code": 0,
            "lanes": {lane: {"complete": True, "return_code": 0,
                              "tests": [f"V2_{lane}_Contract"], "test_count": 1}
                      for lane in scope.lanes}}
    if scope is pr_runner.PRTestScope.GPU:
        registered = ["V2_host_Contract", *(name for lane in report["lanes"].values() for name in lane["tests"])]
        report["qualification"] = {"schema": 1, "registered": registered, "selected": registered,
                                   "requirements": {}, "hardware": None, "unqualified": {}}
    return report


def hardware(cuda: int = 1, rocm: int = 1) -> dict:
    """Observe physical cards with valid unknown PCI locality on a one-node host."""
    return {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks",
            "devices": [{"backend": "cpu", "ordinal": 0, "numa_node": 0, "socket_id": 0},
                        *({"backend": backend, "ordinal": index, "numa_node": -1,
                           "uuid": f"{backend}-{index}", "native_isa": "gfx906:sramecc+:xnack-"}
                          for backend, count in (("cuda", cuda), ("rocm", rocm))
                          for index in range(count))], "directed_peer_access": []}


class ImageGateTests(unittest.TestCase):
    """Keep master push publishing smaller than, and incapable of replacing, certification."""

    def test_hardware_preflight_covers_every_supported_lane(self):
        """Replay physical cardinality without excluding mixed or multi-rank work."""
        rows = tuple(pr_runner.PreflightRegistration(
            name=f"V2_Integration_{vendor}",
            labels=frozenset({"Integration", "ProductionTestPreflight", vendor}),
            mpi_ranks=1, lane=lane, ctest_index=index)
            for index, (vendor, lane) in enumerate((
                ("CUDA", pr_runner.PreflightExecutionLane.CUDA_SOCKET),
                ("ROCm", pr_runner.PreflightExecutionLane.ROCM_SOCKET)), start=1))
        rows += (replace(rows[0], name="V2_Integration_MultiRank", mpi_ranks=2,
                         lane=pr_runner.PreflightExecutionLane.EXCLUSIVE, ctest_index=3),
                 replace(rows[0], name="V2_Integration_Mixed", mpi_ranks=2,
                         labels=rows[0].labels | {"ROCm"},
                         lane=pr_runner.PreflightExecutionLane.EXCLUSIVE, ctest_index=4),
                 replace(rows[0], name="V2_Integration_TwoCUDA", ctest_index=5,
                         labels=rows[0].labels | {"HardwareOptional", "LocalHostDevices", "Devices2"}))
        expected = {"cuda": (rows[0].name,), "rocm": (rows[1].name,),
                    "exclusive": (rows[3].name, rows[2].name)}
        for _ in range(3):
            plan, qualification = pr_runner.hardware_preflight_plan(rows, hardware())
            self.assertEqual(plan, expected)
            self.assertEqual(set(qualification["unqualified"]), {rows[-1].name})
            self.assertEqual(len(qualification["registered"]), len(rows))
        plan, qualification = pr_runner.hardware_preflight_plan(rows, hardware(cuda=2))
        self.assertIn(rows[-1].name, plan["cuda"])
        self.assertFalse(qualification["unqualified"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hardware-skips.xml"
            pr_runner.write_hardware_skips(path, qualification)
            self.assertEqual(ET.parse(path).getroot().get("skipped"), "0")
        for incomplete in (hardware(cuda=0), hardware(rocm=0)):
            with self.assertRaisesRegex(ValueError, "both CUDA and ROCm"):
                pr_runner.hardware_preflight_plan(rows, incomplete)

    def test_unknown_gpu_locality_preserves_count_tests_and_rejects_topology_claims(self):
        """Unknown PCI locality is valid evidence, never an invented NUMA cohort."""
        from run_qfn_source_admission import observed_native_isa_cohorts
        observed = pr_runner.source_hardware_devices(hardware())
        self.assertEqual(observed_native_isa_cohorts(observed, "rocm", "gfx906"), {})
        base = pr_runner.PreflightRegistration("V2_Integration_Local", frozenset({
            "Integration", "ProductionTestPreflight", "HardwareOptional", "CUDA", "ROCm",
            "Devices2", "CUDADevices1", "ROCmDevices1", "LocalHostDevices"}),
            2, pr_runner.PreflightExecutionLane.EXCLUSIVE, 1)
        strict = replace(base, name="V2_Integration_Strict", ctest_index=2,
                         labels=(base.labels - {"LocalHostDevices"}) | {"DistinctNUMARanks"})
        plan, qualification = pr_runner.hardware_preflight_plan((base, strict), hardware())
        self.assertEqual(plan["exclusive"], (base.name,))
        self.assertEqual(set(qualification["unqualified"]), {strict.name})
        for constraint in ("NativeISA-gfx906", "StageSizes1x1", "DirectedPeerEdge", "DistinctNUMARanks"):
            with self.subTest(constraint=constraint), self.assertRaises(RuntimeError):
                pr_runner.hardware_preflight_plan((replace(base, labels=base.labels | {constraint}),), hardware())
        aliased = hardware(cuda=2)
        aliased["devices"][2]["uuid"] = aliased["devices"][1]["uuid"]
        with self.assertRaisesRegex(ValueError, "unique native GPU"):
            pr_runner.hardware_preflight_plan((base,), aliased)
        # A valid missing NUMA observation must not relax physical identity checks.
        for mutation in ("missing-uuid", "duplicate-uuid", "invalid-numa"):
            malformed = hardware(rocm=2)
            if mutation == "missing-uuid":
                malformed["devices"][-1].pop("uuid")
            elif mutation == "duplicate-uuid":
                malformed["devices"][-1]["uuid"] = malformed["devices"][-2]["uuid"]
            else:
                malformed["devices"][-1]["numa_node"] = -2
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                observed_native_isa_cohorts(pr_runner.source_hardware_devices(malformed), "rocm", "gfx906")

    def test_gpu_scope_executes_exact_ctest_inventory_and_rejects_skips(self):
        """Replay native CTest indices with poisoned unselected cases and failed GPUs."""
        for outcome in (0, 9, 77):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                build = root / "build"
                build.mkdir()
                # This device-free launcher fixture preserves explicit MPI argv
                # while executing one Python child, with no MPI or GPU runtime.
                launcher = root / "mpirun"
                launcher.write_text(f'#!{sys.executable}\nimport os, sys\n'
                                    'assert sys.argv[1:3] == ["-np", "1"]\n'
                                    'os.execv(sys.argv[3], sys.argv[3:])\n')
                launcher.chmod(0o755)
                forbidden = root / "unselected-ran"
                lines = []
                for name, vendor, selected in (("Host", "", False), ("ROCm", "ROCm", True),
                                                ("Mixed", "CUDA;ROCm", True),
                                                ("Wide", "CUDA;HardwareOptional;LocalHostDevices;Devices2", False),
                                                ("CUDA", "CUDA", True)):
                    code = (f"raise SystemExit({outcome if vendor == 'ROCm' else 0})" if selected else
                            f"from pathlib import Path; Path('{forbidden}').touch(); raise SystemExit(99)")
                    labels = f"Integration;ProductionTestPreflight;{vendor}"
                    skip = "" if "HardwareOptional" in labels else "SKIP_RETURN_CODE 77"
                    lines += [f'add_test(V2_Integration_{name} "{launcher}" -np 1 '
                              f'"{sys.executable}" -c "{code}")',
                              f'set_tests_properties(V2_Integration_{name} PROPERTIES '
                              f'LABELS "{labels}" TIMEOUT 30 {skip})']
                (build / "CTestTestfile.cmake").write_text("\n".join(lines) + "\n")
                output = root / "out"
                arguments = ["--scope", "hardware-preflight", "--build-dir", str(build),
                             "--installed-build-receipt", str(root / "receipt"), "--output", str(output)]
                with patch.object(pr_runner, "validate"), \
                     patch.object(pr_runner, "observe_preflight_hardware", return_value=hardware()):
                    self.assertEqual(pr_runner.main(arguments), 0 if outcome == 0 else 8)
                self.assertFalse(forbidden.exists())
                report = json.loads((output / "pr-tests.json").read_text())
                if outcome == 77:
                    self.assertIn("without skipping", report["lanes"]["rocm"]["validation_error"])
                self.assertEqual(report["scope"], "hardware-preflight")
                self.assertEqual(report["complete"], outcome == 0)
                self.assertEqual(report["lanes"]["cuda"]["tests"], ["V2_Integration_CUDA"])
                self.assertEqual(report["lanes"]["rocm"]["tests"], ["V2_Integration_ROCm"])
                self.assertEqual(set(report["qualification"]["unqualified"]), {"V2_Integration_Wide"})
                suite = ET.parse(output / "hardware-skips.xml").getroot()
                self.assertEqual((suite.get("tests"), suite.get("skipped")), ("1", "1"))
                case, = suite.findall("testcase")
                self.assertEqual((case.get("name"), case.get("status")), ("V2_Integration_Wide", "notrun"))
                skip = case.find("skipped")
                self.assertEqual(skip.get("message"), "requires 2 CUDA GPUs, runner has 1")
                self.assertEqual(json.loads(skip.text), report["qualification"]["unqualified"][case.get("name")])
                self.assertEqual(report["lanes"]["exclusive"]["tests"], ["V2_Integration_Mixed"])
                self.assertTrue(report["lanes"]["exclusive"]["complete"])

    def test_gpu_checks_use_separate_required_container_and_receipt(self):
        """Keep Unit device-free and require both subsequent vendor observations."""
        for mutation in (None, "missing-rocm", "skipped-rocm", "failed-rocm", "omit-exclusive", "forge-qualification"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                scopes = []

                def execute(command, log):
                    scope = (pr_runner.PRTestScope.GPU if "--gpus" in command
                             else pr_runner.PRTestScope.HOST)
                    scopes.append(scope)
                    self.assertEqual(command[command.index("--ulimit") + 1], "core=0:0")
                    prefix = "pr-tests/gpu" if scope is pr_runner.PRTestScope.GPU else "pr-tests"
                    report = pr_report(scope)
                    if scope is pr_runner.PRTestScope.GPU:
                        self.assertEqual(command[-2:], ["--scope", "hardware-preflight"])
                        if mutation == "missing-rocm":
                            report["lanes"].pop("rocm")
                        elif mutation == "skipped-rocm":
                            report["lanes"]["rocm"]["complete"] = False
                        elif mutation == "failed-rocm":
                            report["lanes"]["rocm"]["return_code"] = 8
                        elif mutation == "omit-exclusive":
                            report["lanes"]["exclusive"]["tests"] = []
                            report["lanes"]["exclusive"]["test_count"] = 0
                        elif mutation == "forge-qualification":
                            report["qualification"]["selected"] = ["V2_host_Contract"]
                    gate.write_json(directory / prefix / "pr-tests.json", report)

                with patch.object(gate.docker_paths, "device_args",
                                  side_effect=[[], ["--gpus", "all", "--device", "/dev/kfd"]]) as devices, \
                     patch.object(gate.docker_paths, "mounts", return_value=[]), \
                     patch.object(gate, "run", side_effect=execute), \
                     patch.object(gate.subprocess, "run"):
                    if mutation is None:
                        report = gate.run_pr_tests(images("AVX2"), directory, gate.PRGPUCoverage.CUDA_ROCM)
                        self.assertEqual(set(report["lanes"]), {"unit", "host", "cuda", "rocm", "exclusive"})
                        self.assertEqual(report["scope"], "unit-and-hardware-preflight")
                    else:
                        with self.assertRaises(ValueError):
                            gate.run_pr_tests(images("AVX2"), directory, gate.PRGPUCoverage.CUDA_ROCM)
                    self.assertEqual([call.args[1] for call in devices.call_args_list], ["CPU", "CUDA+ROCm"])
                self.assertEqual(scopes, [pr_runner.PRTestScope.HOST, pr_runner.PRTestScope.GPU])
                self.assertEqual((directory / "pr-tests/pr-validation.json").exists(), mutation is None)

    def test_completed_host_failure_still_exercises_gpus_and_keeps_pr_red(self):
        """A completed CPU test failure preserves both the red job and GPU evidence."""
        with patch.object(gate, "_run_pr_scope", side_effect=[
                subprocess.CalledProcessError(8, "ctest"), pr_report(pr_runner.PRTestScope.GPU)]) as run:
            with self.assertRaises(subprocess.CalledProcessError) as failed:
                gate.run_pr_tests(images("AVX2"), Path("/unused"), gate.PRGPUCoverage.CUDA_ROCM)
        self.assertEqual(failed.exception.returncode, 8)
        self.assertEqual([call.args[2] for call in run.call_args_list],
                         [pr_runner.PRTestScope.HOST, pr_runner.PRTestScope.GPU])

    def test_gpu_requirements_cannot_be_ignored_by_build_only(self):
        """Reject a requested GPU gate when the transaction would not execute tests."""
        with self.assertRaises(SystemExit):
            gate.parse_arguments(["--output", "/unused", "--build-only", "--pr-gpus", "CUDA+ROCm"])

    def test_pr_driver_runs_exact_unit_and_host_inventories_and_rejects_skips(self):
        """Replay real CTest selection while poison accelerator cases stay unrun."""
        for unit_outcome, host_outcome in ((0, 0), (7, 0), (77, 0), (0, 7), (0, 77)):
            with self.subTest(unit=unit_outcome, host=host_outcome), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                build = root / "build"
                build.mkdir()
                forbidden = root / "accelerator-ran"
                registrations = []
                for name, labels, outcome in (
                        ("V2_Unit_Contract", "Unit", unit_outcome),
                        ("V2_Integration_HostContract", "Integration;ProductionTestPreflight", host_outcome)):
                    registrations += [
                        f'add_test({name} "{sys.executable}" "-c" "raise SystemExit({outcome})")',
                        f'set_tests_properties({name} PROPERTIES LABELS "{labels}" TIMEOUT 30 SKIP_RETURN_CODE 77)']
                for name, labels in (("CUDA", "CUDA"), ("ROCm", "ROCm"),
                                     ("Mixed", "CUDA;ROCm"), ("Inventory", "FullDeviceInventory")):
                    registrations += [
                        f'add_test(V2_Integration_{name} "{sys.executable}" "-c" '
                        f'"from pathlib import Path; Path(\'{forbidden}\').touch(); raise SystemExit(99)")',
                        f'set_tests_properties(V2_Integration_{name} PROPERTIES '
                        f'LABELS "Integration;ProductionTestPreflight;{labels}" TIMEOUT 30)']
                (build / "CTestTestfile.cmake").write_text("\n".join(registrations) + "\n")
                output = root / "results"
                arguments = ["--build-dir", str(build), "--installed-build-receipt",
                             str(root / "receipt"), "--output", str(output)]
                with patch.object(pr_runner, "validate") as validate:
                    code = pr_runner.main(arguments)
                    self.assertEqual(code, 0 if unit_outcome == host_outcome == 0 else 8)
                validate.assert_called_once_with(root / "receipt", build,
                                                 pr_runner.InstalledTestScope.PRODUCTION)
                self.assertFalse(forbidden.exists())
                report = json.loads((output / "pr-tests.json").read_text())
                self.assertEqual(report["scope"], "unit-and-host")
                self.assertEqual(report["complete"], unit_outcome == host_outcome == 0)
                self.assertEqual(report["lanes"]["unit"]["tests"], ["V2_Unit_Contract"])
                if unit_outcome == 0:
                    self.assertEqual(report["lanes"]["host"]["tests"], ["V2_Integration_HostContract"])

    def test_required_arm64_context_runs_for_ready_master_prs(self):
        """Keep the ARM64 job name and merge-rule context bound to each other."""
        workflow = yaml.load((ROOT / ".github/workflows/pr-arm64.yml").read_text(),
                             Loader=yaml.BaseLoader)
        self.assertEqual(workflow["on"]["pull_request"], {
            "branches": ["master"],
            "types": ["opened", "synchronize", "reopened", "ready_for_review"],
            "paths-ignore": ["README.md"]})
        job = workflow["jobs"]["arm64"]
        self.assertIn(job["name"], ruleset.MASTER_REQUIRED_CHECKS)
        self.assertEqual(job["runs-on"], "ubuntu-24.04-arm")
        self.assertEqual(job["needs"], ["build-test-runner", "host-shards"])
        for name, entry in workflow["jobs"].items():
            with self.subTest(job=name):
                self.assertIn("github.event_name == 'pull_request'", entry["if"])
                self.assertIn("github.base_ref == 'master'", entry["if"])
                self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", entry["if"])
                self.assertIn("!github.event.pull_request.draft", entry["if"])

    def test_arm64_pr_uses_the_x86_pr_layout_and_drivers(self):
        """NEON runs the x86 PR jobs and drivers on ubuntu-24.04-arm; only the shard set and inventory differ."""
        arm = yaml.load((ROOT / ".github/workflows/pr-arm64.yml").read_text(), Loader=yaml.BaseLoader)
        x86 = yaml.load((ROOT / ".github/workflows/pr-tests.yml").read_text(), Loader=yaml.BaseLoader)
        master = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
        jobs = arm["jobs"]
        self.assertEqual(arm["permissions"], x86["permissions"])
        self.assertEqual(list(jobs), ["toolchain", "compile-shards", "build-test-runner", "host-shards", "arm64"])
        self.assertTrue(all(job["runs-on"] == "ubuntu-24.04-arm" for job in jobs.values()))
        self.assertEqual(jobs["compile-shards"]["needs"], x86["jobs"]["compile-shards"]["needs"])
        self.assertEqual(jobs["build-test-runner"]["needs"], x86["jobs"]["build-test-runner"]["needs"])
        self.assertEqual(jobs["host-shards"]["needs"], x86["jobs"]["avx2-host-shards"]["needs"])
        self.assertEqual(jobs["host-shards"]["strategy"]["matrix"]["shard"],
                         x86["jobs"]["avx2-host-shards"]["strategy"]["matrix"]["shard"])
        # No ROCm on ARM64: master's ARM64 publication shard set.
        self.assertEqual(jobs["compile-shards"]["strategy"]["matrix"]["shard"],
                         master["jobs"]["master-arm64-shards"]["strategy"]["matrix"]["shard"])

        def runs(job: str, marker: str) -> str:
            return next(step["run"] for step in jobs[job]["steps"] if marker in step.get("run", ""))
        shard = runs("compile-shards", "run_compile_shard.py")
        for flag in ("--platform linux/arm64", "--cuda-archs 121", "--enable-rocm OFF",
                     "--build-type Integration+Release", "--cmake-targets v2_arm64_pr_gate"):
            self.assertIn(flag, shard)
        self.assertIn('--expected "cuda:2,cpp:2"', runs("build-test-runner", "merge_ccache_shards.py"))
        self.assertIn("--stage-test-runner", runs("build-test-runner", "run_image_gate.py"))
        host = runs("host-shards", "run_image_gate.py")
        for flag in ("--cpu-isa NEON", "--test-staged-image", "--pr-scope host", "--pr-gpus none", "--shard-count 4"):
            self.assertIn(flag, host)
        aggregate = runs("arm64", "run_image_gate.py")
        for flag in ("--cpu-isa NEON", "--aggregate-pr-shards", "--expected-host-shards 4", "--pr-gpus none"):
            self.assertIn(flag, aggregate)
        # The ARM-only register proofs stay one step of the test-runner job, as before.
        proof_steps = [step for job in jobs.values() for step in job["steps"]
                       if "arm_envelope_checks.py" in step.get("run", "")]
        self.assertEqual(len(proof_steps), 1)
        self.assertIn(proof_steps[0], jobs["build-test-runner"]["steps"])

    def test_arm64_pr_driver_runs_only_scoped_unit_and_host_tests(self):
        """Execute real CTest with unrelated cases around the selected indices."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build = root / "build"
            build.mkdir()
            registrations = []
            for name, labels, outcome in (
                ("V2_Unit_Unrelated", "Unit", 99),
                ("V2_Integration_Unrelated", "Integration;ProductionTestPreflight", 99),
                ("V2_Unit_ARM", "Unit;ARM64PR", 0),
                ("V2_Integration_ARM", "Integration;ProductionTestPreflight;ARM64PR", 0),
                ("V2_Integration_Model", "Integration;FullModel", 99),
            ):
                registrations += [
                    f'add_test({name} "{sys.executable}" "-c" "raise SystemExit({outcome})")',
                    f'set_tests_properties({name} PROPERTIES LABELS "{labels}" TIMEOUT 30)',
                ]
            (build / "CTestTestfile.cmake").write_text("\n".join(registrations) + "\n")
            (build / "CMakeFiles").mkdir()
            for name in ("compile_commands.json", "build.ninja", "CMakeFiles/rules.ninja"):
                (build / name).write_text("fixture metadata")
            mpi = root / "libmpi.so"
            mpi.write_bytes(b"fixture MPI library")
            (build / "CMakeCache.txt").write_text(f"MPI_mpi_LIBRARY:FILEPATH={mpi}\n")
            receipt = root / "receipt.json"
            scope = pr_runner.InstalledTestScope.ARM64_PR
            prebuilt_test_image.seal(receipt, build, scope)
            with self.assertRaisesRegex(ValueError, "does not match"):
                prebuilt_test_image.validate(receipt, build, pr_runner.InstalledTestScope.PRODUCTION)
            output = root / "results"
            with patch.object(pr_runner.platform, "system", return_value="Linux"), \
                 patch.object(pr_runner.platform, "machine", return_value="aarch64"):
                self.assertEqual(pr_runner.main([
                    "--arm64", "--build-dir", str(build), "--output", str(output),
                    "--installed-build-receipt", str(receipt),
                ]), 0)
            report = json.loads((output / "pr-tests.json").read_text())
            self.assertEqual(report["scope"], "arm64-unit-and-host")
            self.assertTrue(report["complete"])
            self.assertEqual(report["lanes"]["unit"]["tests"], ["V2_Unit_ARM"])
            self.assertEqual(report["lanes"]["host"]["tests"], ["V2_Integration_ARM"])

            ctest_file = build / "CTestTestfile.cmake"
            ctest_file.write_text(ctest_file.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                prebuilt_test_image.validate(receipt, build, scope)
            ctest_file.write_text(ctest_file.read_text().replace(
                "Unit;ARM64PR", "Unit;ARM64PR;CUDA"))
            with self.assertRaisesRegex(ValueError, "host-only"):
                prebuilt_test_image.seal(receipt, build, scope)

    def test_pr_driver_rejects_an_empty_host_lane(self):
        """A GPU-only preflight inventory must not become a green host gate."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build = root / "build"
            build.mkdir()
            (build / "CTestTestfile.cmake").write_text(
                f'add_test(V2_Unit_Contract "{sys.executable}" "-c" "pass")\n'
                'set_tests_properties(V2_Unit_Contract PROPERTIES LABELS "Unit" TIMEOUT 30)\n'
                f'add_test(V2_Integration_GPU "{sys.executable}" "-c" "raise SystemExit(99)")\n'
                'set_tests_properties(V2_Integration_GPU PROPERTIES '
                'LABELS "Integration;ProductionTestPreflight;CUDA" TIMEOUT 30)\n')
            with patch.object(pr_runner, "validate"), self.assertRaisesRegex(ValueError, "nonempty"):
                pr_runner.main(["--build-dir", str(build), "--installed-build-receipt",
                                str(root / "receipt"), "--output", str(root / "out")])

    def test_unit_results_reject_missing_duplicate_and_foreign_observations(self):
        """A zero CTest exit status alone cannot prove the complete inventory."""
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "unit.xml"
            for names in ([], ["V2_Unit_A", "V2_Unit_A"], ["V2_Integration_A"]):
                report.write_text('<testsuite>' + ''.join(
                    f'<testcase name="{name}" status="run"/>' for name in names) + '</testsuite>')
                with self.assertRaisesRegex(ValueError, "exact CTest inventory"):
                    pr_runner.validate_results(report, ("V2_Unit_A",))

    def test_pr_cpu_admission_requires_each_selected_isa_on_every_cpu(self):
        """Reject missing VNNI and heterogeneous flags without changing the ISA."""
        avx2 = gate.CPU_ISA_FEATURES[gate.CPUISA.AVX2]
        avx512 = gate.CPU_ISA_FEATURES[gate.CPUISA.AVX512]
        for isa, flags in (("AVX2", avx2), ("AVX512", avx512)):
            with patch.object(gate.Path, "read_text", return_value="flags: " + " ".join(flags)):
                gate.require_host_cpu_isa(isa)
        for flags in (avx2, avx512 - {"avx512_vnni"}):
            with patch.object(gate.Path, "read_text", return_value="flags: " + " ".join(flags)), \
                 self.assertRaisesRegex(ValueError, "AVX512.*missing CPU flags.*avx512_vnni"):
                gate.require_host_cpu_isa("AVX512")
        rows = "flags: " + " ".join(avx512) + "\nflags: " + " ".join(avx2)
        with patch.object(gate.Path, "read_text", return_value=rows), \
             self.assertRaisesRegex(ValueError, "missing CPU flags"):
            gate.require_host_cpu_isa("AVX512")
        with patch.object(gate.Path, "read_text", return_value="flags:\n" + rows), \
             self.assertRaisesRegex(ValueError, "missing CPU flags"):
            gate.require_host_cpu_isa("AVX2")
        with patch.object(gate.Path, "read_text", return_value=""), \
             self.assertRaisesRegex(ValueError, "explicit x86 CPU flags"):
            gate.require_host_cpu_isa("AVX2")

    def test_neon_cpu_admission_requires_native_advanced_simd(self):
        """ARM64 exposes Features rows; every visible CPU must list asimd on an AArch64 host."""
        rows = "Features\t: fp asimd evtstrm aes\nFeatures\t: fp asimd evtstrm aes\n"
        with patch.object(gate.platform, "machine", return_value="aarch64"), \
             patch.object(gate.Path, "read_text", return_value=rows):
            gate.require_host_cpu_isa("NEON")
        for machine, text, message in (("x86_64", rows, "native AArch64"),
                                       ("aarch64", rows + "Features\t: fp\n", "Advanced SIMD"),
                                       ("aarch64", "", "Advanced SIMD")):
            with self.subTest(machine=machine, text=text), \
                 patch.object(gate.platform, "machine", return_value=machine), \
                 patch.object(gate.Path, "read_text", return_value=text), \
                 self.assertRaisesRegex(ValueError, message):
                gate.require_host_cpu_isa("NEON")

    def test_neon_only_stages_tests_and_aggregates_the_arm64_pr_runner(self):
        """NEON is a PR test-runner ISA; build-only, publication and the local full run stay x86."""
        with tempfile.TemporaryDirectory() as temporary:
            out = str(Path(temporary) / "out")
            for extra in ([], ["--build-only"], ["--build-only", "--stage", "--image", "x:y"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    gate.parse_arguments(["--output", out, "--cpu-isa", "NEON", *extra])
            with self.assertRaises(SystemExit):
                gate.parse_arguments(["--output", out, "--build-only", "--publish", "--image", "x:y",
                                      "--cpu-isa", "AVX512", "--cpu-isa", "NEON"])
            args = gate.parse_arguments(["--output", out, "--stage-test-runner", "--image", "x:pr-1",
                                         "--cpu-isa", "NEON"])
            self.assertEqual(args.cpu_isas, ["NEON"])
            self.assertIs(args.pr_gpus, gate.PRGPUCoverage.NONE)
        self.assertEqual(gate.runtime_tag("x:pr-1-staging", "NEON"), "x:pr-1-staging-arm64")
        self.assertEqual(gate.pr_test_inventory("NEON"), gate.TestRunnerInventory.ARM64_PR)
        self.assertEqual(gate.pr_test_inventory("AVX2"), gate.TestRunnerInventory.MODEL_FREE)
        self.assertEqual(gate.SHIPPING_ISAS, ("AVX512", "AVX2"))

    def test_unsupported_pr_isa_fails_before_docker_build(self):
        """A size label cannot authorize expensive compilation for an unusable VM."""
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "out"
            with patch.object(gate, "require_host_cpu_isa", side_effect=ValueError("missing CPU flags")), \
                 patch.object(gate, "build") as build, self.assertRaisesRegex(ValueError, "missing CPU flags"):
                gate.main(["--output", str(output), "--cpu-isa", "AVX512"])
            build.assert_not_called()
            self.assertFalse(output.exists())

    def test_publish_requires_both_shipping_isas(self):
        """A partial local diagnosis can never overwrite a public master tag."""
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit) as error:
                gate.parse_arguments(["--output", str(Path(temporary) / "out"), "--publish",
                                      "--image", "ghcr.io/llaminar/llaminar:master",
                                      "--cpu-isa", "AVX2"])
        self.assertEqual(error.exception.code, 2)

    def test_build_only_publishes_both_runtimes_without_tests(self):
        """Publication builds only runtimes and cannot execute a test container."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        events = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"

            def build(args, admitted, directory, *, roles, test_inventory):
                self.assertEqual(admitted, source)
                self.assertEqual(roles, (gate.ImageRole.RUNTIME,))
                events.append(("build", args.cpu_isa))
                return {"runtime": images(args.cpu_isa)["runtime"]}

            def publish(built, isa, tag, revision, directory, extra_tags=None):
                if isa == "AVX512":
                    self.assertEqual(events, [("build", "AVX512"), ("build", "AVX2")])
                events.append(("publish", isa))
                return {"tag": gate.runtime_tag(tag, isa),
                        "ref_tag": gate.revision_tag(tag, isa, revision),
                        "image": built["runtime"]["id"]}

            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "build", side_effect=build), \
                 patch.object(gate, "require_image"), \
                 patch.object(gate, "require_host_cpu_isa") as cpu_admission, \
                 patch.object(gate, "run_pr_tests") as tests, \
                 patch.object(gate, "publish_runtime", side_effect=publish):
                self.assertEqual(gate.main(["--output", str(output), "--build-only", "--publish",
                                            "--image", "ghcr.io/llaminar/llaminar:master"]), 0)
            tests.assert_not_called()
            cpu_admission.assert_not_called()
            self.assertEqual(events, [("build", "AVX512"), ("build", "AVX2"),
                                      ("publish", "AVX512"), ("publish", "AVX2")])
            receipt = json.loads((output / "image-gate.json").read_text())
            self.assertTrue(receipt["complete"])
            self.assertTrue(receipt["published"])
            self.assertEqual(receipt["validation"], "build-only")
            for variant in receipt["variants"].values():
                self.assertEqual(set(variant), {"runtime_image", "publication"})
            self.assertEqual(receipt["variants"]["AVX2"]["publication"]["ref_tag"],
                             "ghcr.io/llaminar/llaminar:master-" + "a" * 40 + "-avx2")

    def test_second_build_failure_prevents_every_registry_mutation(self):
        """A successful first ISA cannot conceal failure of the second build."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "build", side_effect=[images("AVX512"), RuntimeError("build red")]), \
                 patch.object(gate, "require_image"), \
                 patch.object(gate, "publish_runtime") as publish:
                with self.assertRaisesRegex(RuntimeError, "build red"):
                    gate.main(["--output", str(output), "--build-only", "--publish",
                               "--image", "ghcr.io/llaminar/llaminar:master"])
            publish.assert_not_called()
            self.assertFalse(json.loads((output / "image-gate.json").read_text())["complete"])

    def test_hosted_stage_builds_and_uploads_one_runtime(self):
        """Staging has an ISA-specific receipt and leaves the master aliases to the publisher."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        base = "ghcr.io/llaminar/llaminar:master"
        runtime = "sha256:" + "1" * 64
        manifest = "sha256:" + "2" * 64
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "stage"
            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "build", return_value={"runtime": {"id": runtime}}) as build, \
                 patch.object(gate, "require_image"), \
                 patch.object(gate, "require_host_cpu_isa") as cpu, \
                 patch.object(gate, "run_pr_tests") as tests, \
                 patch.object(gate, "run") as run, \
                 patch.object(gate, "remote_image_id", return_value=runtime) as remote, \
                 patch.object(gate.subprocess, "check_output", return_value=json.dumps(manifest)):
                self.assertEqual(gate.main(["--output", str(output), "--build-only", "--stage",
                                            "--image", base, "--cpu-isa", "AVX2"]), 0)
            self.assertEqual(build.call_args.args[0].cpu_isa, "AVX2")
            self.assertEqual(build.call_args.kwargs["roles"], (gate.ImageRole.RUNTIME,))
            cpu.assert_not_called()
            tests.assert_not_called()
            self.assertEqual([call.args[0] for call in run.call_args_list], [
                ["docker", "tag", runtime, base + "-staging-avx2"],
                ["docker", "push", base + "-staging-avx2"],
            ])
            remote.assert_called_once_with(base.rsplit(":", 1)[0] + "@" + manifest)
            receipt = json.loads((output / "image-gate.json").read_text())
            self.assertTrue(receipt["complete"])
            self.assertFalse(receipt["published"])
            self.assertEqual(receipt["variants"], {"AVX2": {
                "runtime_image": runtime, "staged_manifest": manifest}})

    def test_hosted_publish_verifies_both_sources_before_copying_registry_manifests(self):
        """A missing, stale, mislabeled or conflicting lane cannot publish either ISA."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        base = "ghcr.io/llaminar/llaminar:master"
        sha_tag = base.rsplit(":", 1)[0] + ":sha-" + source["revision"]
        for defect in (None, "missing", "foreign-tree", "foreign-isa", "different-config", "pinned-conflict",
                       "sha-conflict"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                registry, configs, expected = {}, {}, {}
                for index, isa in enumerate(gate.SHIPPING_ISAS):
                    if defect == "missing" and isa == "AVX2":
                        continue
                    manifest = "sha256:" + str(index + 1) * 64
                    runtime = "sha256:" + str(index + 3) * 64
                    ref = f"{base.rsplit(':', 1)[0]}@{manifest}"
                    expected[isa] = runtime
                    negative = defect if isa == "AVX2" else None
                    registry[ref] = "sha256:" + "9" * 64 if negative == "different-config" else runtime
                    configs[ref] = {"config": {"Labels": {
                        "org.opencontainers.image.revision": source["revision"],
                        "org.llaminar.source_tree": source["tree"],
                        "org.llaminar.build_type": "Release", "org.llaminar.image_role": "runtime",
                        "org.llaminar.cpu_isa": "AVX512" if negative == "foreign-isa" else isa,
                        "org.llaminar.cuda": "ON", "org.llaminar.rocm": "ON",
                    }}}
                    if negative == "pinned-conflict":
                        registry[gate.revision_tag(base, isa, source["revision"])] = "sha256:" + "f" * 64
                    if negative == "sha-conflict":
                        registry[gate.runtime_tag(sha_tag, isa)] = "sha256:" + "f" * 64
                    artifact = root / f"master-stage-{isa}"
                    artifact.mkdir()
                    gate.write_json(artifact / "image-gate.json", {
                        "schema": 1, "source": {**source, "tree": "foreign"} if negative == "foreign-tree" else source,
                        "image": base, "validation": "build-only", "complete": True, "published": False,
                        "variants": {isa: {"runtime_image": runtime, "staged_manifest": manifest}},
                    })

                def copy(command, log):
                    self.assertEqual(command[:5], ["docker", "buildx", "imagetools", "create", "--prefer-index=false"])
                    registry[command[-2]] = registry[command[-1]]

                output = root / "published"
                with patch.object(gate, "source_identity", return_value=source), \
                     patch.object(gate, "remote_image_id", side_effect=registry.get), \
                     patch.object(gate.subprocess, "check_output", side_effect=lambda cmd, **_: json.dumps(configs[cmd[-1]])), \
                     patch.object(gate, "run", side_effect=copy) as run, \
                     patch.object(gate, "build") as build, \
                     patch.dict(os.environ, {gate.OCI_TAGS_ENV: sha_tag + "\n"}):
                    args = ["--output", str(output), "--image", base, "--publish-staged", str(root)]
                    if defect is not None:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            gate.main(args)
                        run.assert_not_called()
                    else:
                        self.assertEqual(gate.main(args), 0)
                        # Both ISAs' immutable pins (master-<sha>, sha-<sha>) precede every
                        # movable master alias; AVX2 receives the -avx2 suffix on both.
                        self.assertEqual([call.args[0][-2] for call in run.call_args_list], [
                            *(alias for isa in gate.SHIPPING_ISAS
                              for alias in (gate.revision_tag(base, isa, source["revision"]),
                                            gate.runtime_tag(sha_tag, isa))),
                            *(gate.runtime_tag(base, isa) for isa in gate.SHIPPING_ISAS),
                        ])
                        self.assertEqual(registry[sha_tag + "-avx2"], expected["AVX2"])
                    build.assert_not_called()
                receipt = json.loads((output / "image-gate.json").read_text())
                self.assertEqual(receipt["complete"], defect is None)
                self.assertEqual(receipt["published"], defect is None)
                if defect is None:
                    self.assertEqual({isa: variant["runtime_image"] for isa, variant in receipt["variants"].items()}, expected)

    def test_ref_tag_is_immutable_and_published_before_mutable_branch(self):
        source = "a" * 40
        runtime = {"runtime": {"id": "sha256:" + "1" * 64}}
        base = "ghcr.io/llaminar/llaminar:master"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch.object(gate, "remote_image_id", return_value=None), \
                 patch.object(gate, "run") as execute, \
                 patch.object(gate, "image_identity", return_value=runtime["runtime"]):
                result = gate.publish_runtime(runtime, "AVX2", base, source, directory)
            pinned = base + "-" + source + "-avx2"
            mutable = base + "-avx2"
            self.assertEqual(result["ref_tag"], pinned)
            self.assertEqual([call.args[0][:2] for call in execute.call_args_list],
                             [["docker", "tag"], ["docker", "push"],
                              ["docker", "tag"], ["docker", "push"]])
            self.assertEqual(execute.call_args_list[1].args[0][-1], pinned)
            self.assertEqual(execute.call_args_list[3].args[0][-1], mutable)
            with patch.object(gate, "remote_image_id", return_value="sha256:" + "2" * 64), \
                 patch.object(gate, "run") as execute:
                with self.assertRaisesRegex(ValueError, "different image bytes"):
                    gate.publish_runtime(runtime, "AVX2", base, source, directory)
                execute.assert_not_called()

    def test_registry_probe_distinguishes_missing_from_transport_failure(self):
        manifest = '{"config":{"digest":"sha256:' + "1" * 64 + '"}}'
        with patch.object(gate.subprocess, "run", return_value=type("Result", (), {
                "returncode": 0, "stdout": manifest, "stderr": ""})()):
            self.assertEqual(gate.remote_image_id("example:ref"), "sha256:" + "1" * 64)
        with patch.object(gate.subprocess, "run", return_value=type("Result", (), {
                "returncode": 1, "stdout": "", "stderr": "manifest unknown",
                "args": ["docker"]})()):
            self.assertIsNone(gate.remote_image_id("example:missing"))
        with patch.object(gate.subprocess, "run", return_value=type("Result", (), {
                "returncode": 1, "stdout": "", "stderr": "network unavailable",
                "args": ["docker"]})()):
            with self.assertRaises(gate.subprocess.CalledProcessError):
                gate.remote_image_id("example:failed")

    def test_canceled_build_retires_exact_child_group(self):
        """SIGTERM of the Actions driver cannot orphan its Buildx-style child."""
        driver_source = (
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from run_production_pipeline import run\n"
            "child = 'import os,sys,time;from pathlib import Path;"
            "Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(30)'\n"
            "run([sys.executable, '-c', child, sys.argv[2]], Path(sys.argv[3]))\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pid_file, log = root / "child.pid", root / "build.log"
            driver = subprocess.Popen([sys.executable, "-c", driver_source,
                                       str(ROOT / "scripts/ci"), str(pid_file), str(log)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      start_new_session=True)
            child_pid = None
            try:
                deadline = time.monotonic() + 5
                while not pid_file.exists() and driver.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(pid_file.exists(), "build child never reached its ready edge")
                child_pid = int(pid_file.read_text())
                os.kill(driver.pid, signal.SIGTERM)
                os.kill(driver.pid, signal.SIGTERM)
                self.assertNotEqual(driver.wait(timeout=5), 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if driver.poll() is None:
                    driver.terminate()
                    driver.wait(timeout=5)
                if child_pid is not None:
                    try:
                        os.kill(child_pid, 0)
                    except ProcessLookupError:
                        pass
                    else:
                        os.killpg(child_pid, signal.SIGKILL)

    def test_ci_replaces_the_step_shell_with_the_cancellable_driver(self):
        """The selected CI steps deliver cancellation directly to the image gate."""
        workflows = ROOT / ".github/workflows"
        driver = "python3 scripts/ci/run_image_gate.py"
        for workflow, job in (
            ("pr-tests.yml", "build-test-runner"),
            ("pr-tests.yml", "avx2-host-shards"),
            ("pr-tests.yml", "avx2-gpu-preflight"),
            ("pr-tests.yml", "unit-avx2"),
            ("master-image-isa.yml", "runtime"),
            ("ci.yml", "publish"),
        ):
            with self.subTest(workflow=workflow, job=job):
                policy = yaml.load((workflows / workflow).read_text(), Loader=yaml.BaseLoader)
                commands = [
                    step["run"]
                    for step in policy["jobs"][job]["steps"]
                    if driver in step.get("run", "")
                ]
                self.assertEqual(len(commands), 1)
                self.assertTrue(
                    any(line.startswith(f"exec {driver} ") for line in commands[0].splitlines()),
                    "the image gate must replace its step shell",
                )

    def test_ci_stages_each_isa_after_its_own_toolchain_job(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("exec python3 scripts/ci/run_image_gate.py", workflow)
        policy = yaml.load(workflow, Loader=yaml.BaseLoader)
        job = policy["jobs"]["master-images"]
        self.assertEqual(job["strategy"], {"fail-fast": "false", "matrix": {"cpu_isa": list(gate.SHIPPING_ISAS)}})
        self.assertEqual(job["uses"], "./.github/workflows/master-image-isa.yml")
        self.assertEqual(job["with"], {"cpu-isa": "${{ matrix.cpu_isa }}"})
        self.assertEqual(policy["concurrency"], {
            "group": "llaminar-master-images", "cancel-in-progress": "true"})
        reusable_path = ROOT / job["uses"]
        reusable = yaml.load(reusable_path.read_text(), Loader=yaml.BaseLoader)["jobs"]
        preparation, shards, runtime = reusable["toolchain"], reusable["compile-shards"], reusable["runtime"]
        self.assertEqual(shards["needs"], "toolchain")
        self.assertEqual(runtime["needs"], ["toolchain", "compile-shards"])
        for phase, expected_timeout in ((preparation, "240"), (shards, "120"), (runtime, "360")):
            self.assertEqual(phase["runs-on"], "ubuntu-24.04")
            self.assertEqual(phase["timeout-minutes"], expected_timeout)
            self.assertEqual(phase["steps"][0]["with"]["ref"], "${{ github.sha }}")
        shard_matrix = shards["strategy"]["matrix"]["shard"]
        self.assertEqual([entry["id"] for entry in shard_matrix], [
            "cuda-0", "cuda-1", "cuda-2", "cuda-3",
            "rocm-0", "rocm-1", "rocm-2",
            "cpp-0", "cpp-1", "cpp-2",
        ])
        shard_steps = shards["steps"]
        self.assertTrue(any("exec python3 scripts/ci/run_compile_shard.py" in step.get("run", "") for step in shard_steps))
        self.assertTrue(any(step.get("uses") == "actions/upload-artifact@v4" and "master-shard-" in step.get("with", {}).get("name", "") for step in shard_steps))
        prepare_steps, steps = preparation["steps"], runtime["steps"]
        buildx = next(step for step in steps if step.get("uses") == "docker/setup-buildx-action@v4")
        self.assertEqual(buildx["with"]["driver"], "docker-container")
        self.assertNotEqual(buildx["with"].get("keep-state"), "true")
        cold_build, = [step for step in prepare_steps if step.get("uses") == "./.github/actions/cache-toolchain"]
        self.assertEqual(cold_build["with"], {"cpu-isa": "${{ inputs.cpu-isa }}"})
        self.assertEqual(cold_build["if"], "steps.lookup.outputs.cache-hit != 'true'")
        first_lookup, ready = [step for step in prepare_steps if step.get("uses") == "actions/cache/restore@v5"]
        restore, ccache_restore = [step for step in steps if step.get("uses") == "actions/cache/restore@v5"]
        ccache_save, = [step for step in steps if step.get("uses") == "actions/cache/save@v5"]
        handoff = {"key": "${{ steps.toolchain-cache.outputs.key }}",
                   "path": "${{ steps.toolchain-cache.outputs.path }}"}
        self.assertEqual(first_lookup["with"], {**handoff, "lookup-only": "true"})
        self.assertEqual(ready["with"], {**handoff, "lookup-only": "true", "fail-on-cache-miss": "true"})
        self.assertLess(prepare_steps.index(first_lookup), prepare_steps.index(cold_build))
        self.assertLess(prepare_steps.index(cold_build), prepare_steps.index(ready))
        self.assertEqual(restore["with"], {**handoff, "fail-on-cache-miss": "true"})
        self.assertEqual(ccache_restore["with"], {
            "path": "${{ steps.ccache-key.outputs.path }}",
            "key": "${{ steps.ccache-key.outputs.prefix }}${{ steps.ccache-key.outputs.source-tree }}",
            "restore-keys": "${{ steps.ccache-key.outputs.prefix }}",
        })
        self.assertEqual(ccache_save["with"], {
            "path": "${{ steps.ccache-key.outputs.path }}",
            "key": "${{ steps.ccache-key.outputs.prefix }}${{ steps.ccache-key.outputs.source-tree }}",
        })
        verify = next(step for step in steps if "toolchain_cache.py verify" in step.get("run", ""))
        download_shards = next(step for step in steps if step.get("uses") == "actions/download-artifact@v4")
        merge_shards = next(step for step in steps if "merge_ccache_shards.py" in step.get("run", ""))
        seed_ccache = next(step for step in steps if "transfer_buildkit_ccache.sh restore" in step.get("run", ""))
        staging = next(step for step in steps if "--stage" in step.get("run", ""))
        export_ccache = next(step for step in steps if "transfer_buildkit_ccache.sh save" in step.get("run", ""))
        self.assertIn("transfer_buildkit_ccache.sh restore", seed_ccache["run"])
        self.assertIn("transfer_buildkit_ccache.sh save", export_ccache["run"])
        transfer_script = (ROOT / "scripts/ci/transfer_buildkit_ccache.sh").read_text()
        self.assertIn('docker buildx prune -f --filter "type!=exec.cachemount"', transfer_script)
        self.assertNotIn("if", seed_ccache)
        self.assertLess(steps.index(restore), steps.index(verify))
        self.assertLess(steps.index(verify), steps.index(ccache_restore))
        self.assertLess(steps.index(ccache_restore), steps.index(download_shards))
        self.assertLess(steps.index(download_shards), steps.index(merge_shards))
        self.assertLess(steps.index(merge_shards), steps.index(seed_ccache))
        self.assertLess(steps.index(seed_ccache), steps.index(staging))
        self.assertLess(steps.index(staging), steps.index(export_ccache))
        self.assertLess(steps.index(export_ccache), steps.index(ccache_save))
        self.assertIn("LLAMINAR_DOCKER_TOOLCHAIN_ROOT", verify["run"])
        self.assertIn('--expected "cuda:4,rocm:3,cpp:3"', merge_shards["run"])
        self.assertIn("exec python3 scripts/ci/run_image_gate.py", staging["run"])
        self.assertIn("--build-only", staging["run"])
        self.assertEqual(staging["env"]["LLAMINAR_DOCKER_BUILD_CACHE_ACCESS"], "read-write")
        self.assertEqual(staging["env"]["LLAMINAR_DOCKER_CCACHE_MAXSIZE"], "5G")
        self.assertIn(':build-cache-master"', staging["run"])
        self.assertIn('--cpu-isa "$CPU_ISA"', staging["run"])
        self.assertIn("kernel.core_pattern=/proc/llaminar-core-disabled", reusable_path.read_text())
        arm64_toolchain = policy["jobs"]["master-arm64-toolchain"]
        arm64_shards = policy["jobs"]["master-arm64-shards"]
        arm64_runtime = policy["jobs"]["master-arm64"]
        self.assertEqual(arm64_toolchain["runs-on"], "ubuntu-24.04-arm")
        self.assertEqual(arm64_shards["needs"], "master-arm64-toolchain")
        self.assertEqual([entry["id"] for entry in arm64_shards["strategy"]["matrix"]["shard"]], [
            "cuda-0", "cuda-1", "cpp-0", "cpp-1",
        ])
        self.assertEqual(arm64_runtime["needs"], ["master-arm64-toolchain", "master-arm64-shards"])
        arm64_steps = arm64_runtime["steps"]
        self.assertTrue(any("kernel.core_pattern=/proc/llaminar-core-disabled" in step.get("run", "") for step in arm64_steps))
        self.assertTrue(any("merge_ccache_shards.py" in step.get("run", "") and '--expected "cuda:2,cpp:2"' in step.get("run", "") for step in arm64_steps))
        self.assertTrue(any("transfer_arm64_ccache.sh restore" in step.get("run", "") and "if" not in step for step in arm64_steps))
        self.assertTrue(any("transfer_arm64_ccache.sh save" in step.get("run", "") for step in arm64_steps))
        self.assertTrue(any("LLAMINAR_BUILD_JOBS=2" in step.get("run", "") for step in arm64_steps))
        publisher = policy["jobs"]["publish"]
        self.assertEqual(publisher["runs-on"], "ubuntu-24.04")
        self.assertEqual(publisher["needs"], "master-images")
        self.assertTrue(any("--publish-staged" in step.get("run", "") for step in publisher["steps"]))

    def test_failed_job_logs_survive_a_killed_build_and_a_missing_sibling_log(self):
        """Replay a killed build's GitHub transcript without needing a live runner or network."""
        workflows = ROOT / ".github/workflows"
        for caller, build in (("pr.yml", "unit"), ("ci.yml", "master-images")):
            job = yaml.load((workflows / caller).read_text(), Loader=yaml.BaseLoader)["jobs"]["failed-job-logs"]
            if caller == "ci.yml":
                self.assertEqual(job["needs"], [build, "publish", "master-amx", "publish-amx"])
                self.assertEqual(job["if"], "always() && (contains(needs.*.result, 'failure') || "
                                 "contains(needs.*.result, 'cancelled'))")
            else:
                self.assertEqual(job["needs"], build)
                self.assertEqual(job["if"], f"always() && (needs.{build}.result == 'failure' || needs.{build}.result == 'cancelled')")
            self.assertEqual(job["permissions"], {"actions": "read"})
            self.assertEqual(job["uses"], "./.github/workflows/failed-job-logs.yml")
        workflow = yaml.load((workflows / "failed-job-logs.yml").read_text(), Loader=yaml.BaseLoader)
        collect, upload, summary = workflow["jobs"]["collect"]["steps"]
        self.assertIn('.conclusion == "cancelled"', collect["run"])
        self.assertEqual(upload["if"], "${{ always() && steps.transcripts.outputs.expected == 'true' }}")
        self.assertIn("github.run_attempt", upload["with"]["name"])
        self.assertIn("steps.upload.outputs.artifact-url", summary["env"]["ARTIFACT_URL"])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # The API lists two failed jobs. One has no transcript yet. The
            # other includes both a signed cache URL and the runner's exit code.
            gh = root / "gh"
            gh.write_text("#!/bin/sh\nprintf '12\\tAVX2\\n13\\tAVX512\\n'\n")
            curl = root / "curl"
            curl.write_text("""#!/bin/sh
while [ "$1" != --output ]; do shift; done
case "$3" in
  */12/logs) : > "$2" ;;
  */13/logs) printf '%s\\n' 'https://cache.example/blob?sig=private' 'exit code 137' > "$2" ;;
  *) exit 1 ;;
esac
""")
            gh.chmod(0o755)
            curl.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", RUNNER_TEMP=directory,
                       GITHUB_OUTPUT=str(root / "outputs"), GH_TOKEN="unused", GITHUB_API_URL="https://api.example", GITHUB_REPOSITORY="test/repo",
                       GITHUB_RUN_ID="41", GITHUB_RUN_ATTEMPT="2")
            result = subprocess.run(["bash", "-c", collect["run"]], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("job 12", result.stdout)
            logs = root / "failed-job-logs"
            self.assertEqual([p.name for p in logs.iterdir()], ["AVX512-13.log"])
            self.assertEqual((logs / "AVX512-13.log").read_text(), "https://cache.example/blob?[redacted]\nexit code 137\n")

    def test_readme_only_updates_do_not_trigger_cicd(self):
        """Every push/PR workflow targeting master ignores root README.md-only changes."""
        workflows = ROOT / ".github/workflows"
        for name, event in (
            ("ci.yml", "push"),
            ("pr.yml", "pull_request"),
            ("pr-arm64.yml", "pull_request"),
            ("auto-merge.yml", "pull_request_target"),
        ):
            with self.subTest(workflow=name, event=event):
                policy = yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)
                self.assertIn("README.md", policy["on"][event].get("paths-ignore", []))
        docs = yaml.load((workflows / "docs.yml").read_text(), Loader=yaml.BaseLoader)
        self.assertNotIn("README.md", docs["on"]["push"].get("paths", []))

    def test_pr_fans_out_cloud_compilation_host_shards_and_parallel_gpu_preflight(self):
        """Cloud builds stage both ISAs; AVX2 host fans out on cloud; GPU + AVX512 pull pre-built images."""
        workflow = yaml.load((ROOT / ".github/workflows/pr.yml").read_text(),
                             Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow["on"]), {"pull_request"})
        self.assertEqual(workflow["on"]["pull_request"]["branches"], ["master"])
        self.assertEqual(set(workflow["on"]["pull_request"]["types"]),
                         {"opened", "synchronize", "reopened", "ready_for_review"})
        self.assertEqual(workflow["permissions"], {"contents": "read", "packages": "write"})
        self.assertNotIn("concurrency", workflow)
        self.assertEqual(set(workflow["jobs"]), {"unit", "failed-job-logs"})
        caller = workflow["jobs"]["unit"]
        self.assertEqual(caller["uses"],
                         "Llaminar/llaminar/.github/workflows/pr-tests.yml@master")
        # Drafts allocate no runner, while ready_for_review enters this gate.
        self.assertEqual(caller["if"],
                         "github.event.pull_request.head.repo.full_name == github.repository && "
                         "!github.event.pull_request.draft")

        reusable = yaml.load((ROOT / ".github/workflows/pr-tests.yml").read_text(),
                             Loader=yaml.BaseLoader)
        self.assertEqual(set(reusable["on"]), {"workflow_call"})
        self.assertEqual(reusable["permissions"], {"contents": "read", "packages": "write"})
        jobs = reusable["jobs"]
        self.assertEqual(set(jobs), {
            "toolchain", "compile-shards", "build-test-runner",
            "avx2-host-shards", "avx2-gpu-preflight", "unit-avx2",
        })
        # Every job enforces the same-repo non-draft master PR guard and never touches xeon release host.
        for name, job in jobs.items():
            with self.subTest(job=name):
                self.assertIn("github.event_name == 'pull_request'", job["if"])
                self.assertIn("github.base_ref == 'master'", job["if"])
                self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", job["if"])
                self.assertIn("!github.event.pull_request.draft", job["if"])
                self.assertNotIn(job["runs-on"], ("llaminar-xeon", ["llaminar-xeon"], "llaminar-xeon-host", ["llaminar-xeon-host"]))

        # Cloud compilation & staging for AVX2 only on PRs.
        self.assertEqual(jobs["toolchain"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(jobs["toolchain"]["strategy"]["matrix"]["cpu_isa"], ["AVX2"])
        self.assertEqual(jobs["compile-shards"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(jobs["compile-shards"]["needs"], "toolchain")
        self.assertEqual(jobs["compile-shards"]["strategy"]["matrix"]["cpu_isa"], ["AVX2"])
        self.assertEqual([s["id"] for s in jobs["compile-shards"]["strategy"]["matrix"]["shard"]], [
            "cuda-0", "cuda-1", "cuda-2", "cuda-3", "cuda-4", "cuda-5", "cuda-6",
            "rocm-0", "rocm-1", "rocm-2", "rocm-3", "rocm-4",
            "cpp-0", "cpp-1", "cpp-2", "cpp-3", "cpp-4", "cpp-5", "cpp-6", "cpp-7",
        ])
        shard_run = next(s["run"] for s in jobs["compile-shards"]["steps"]
                         if "run_compile_shard.py" in s.get("run", ""))
        self.assertIn("--build-type Integration+Release", shard_run)
        self.assertIn('--cmake-targets "v2_unit_gate v2_production_test_preflight_gate"', shard_run)

        self.assertEqual(jobs["build-test-runner"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(jobs["build-test-runner"]["needs"], ["toolchain", "compile-shards"])
        self.assertEqual(jobs["build-test-runner"]["strategy"]["matrix"]["cpu_isa"], ["AVX2"])
        stage_run = next(s["run"] for s in jobs["build-test-runner"]["steps"]
                         if "run_image_gate.py" in s.get("run", ""))
        self.assertIn("--stage-test-runner", stage_run)
        merge_run = next(s["run"] for s in jobs["build-test-runner"]["steps"]
                         if "merge_ccache_shards.py" in s.get("run", ""))
        self.assertIn('--expected "cuda:7,rocm:5,cpp:8"', merge_run)

        # AVX2 host shards run in parallel on GitHub cloud; GPU preflight pulls staged image on develop runner.
        self.assertEqual(jobs["avx2-host-shards"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(jobs["avx2-host-shards"]["needs"], "build-test-runner")
        self.assertEqual(jobs["avx2-host-shards"]["strategy"]["matrix"]["shard"], ["0", "1", "2", "3"])
        host_shard_run = next(s["run"] for s in jobs["avx2-host-shards"]["steps"]
                              if "run_image_gate.py" in s.get("run", ""))
        self.assertIn("--test-staged-image", host_shard_run)
        self.assertIn("--pr-scope host", host_shard_run)
        self.assertIn("--shard-count 4", host_shard_run)

        self.assertEqual(jobs["avx2-gpu-preflight"]["runs-on"], "llaminar-develop-avx2")
        self.assertEqual(jobs["avx2-gpu-preflight"]["needs"], "build-test-runner")
        gpu_run = next(s["run"] for s in jobs["avx2-gpu-preflight"]["steps"]
                       if "run_image_gate.py" in s.get("run", ""))
        self.assertIn("--test-staged-image", gpu_run)
        self.assertIn("--pr-scope gpu", gpu_run)
        self.assertIn("--pr-gpus CUDA+ROCm", gpu_run)
        self.assertIn("--parallel-gpu-vendors", gpu_run)
        self.assertNotIn("setup-buildx", str(jobs["avx2-gpu-preflight"]))
        self.assertNotIn("PR / Unit + host (AVX512)", ruleset.MASTER_REQUIRED_CHECKS)

        self.assertEqual(jobs["unit-avx2"]["runs-on"], "ubuntu-24.04")
        self.assertEqual(jobs["unit-avx2"]["needs"],
                         ["build-test-runner", "avx2-host-shards", "avx2-gpu-preflight"])
        self.assertEqual(f"{caller['name']} / {jobs['unit-avx2']['name']}",
                         "PR / Unit + hardware preflight (AVX2)")
        self.assertIn("PR / Unit + hardware preflight (AVX2)", ruleset.MASTER_REQUIRED_CHECKS)
        agg_run = next(s["run"] for s in jobs["unit-avx2"]["steps"]
                       if "run_image_gate.py" in s.get("run", ""))
        self.assertIn("--aggregate-pr-shards", agg_run)
        self.assertIn("--expected-host-shards 4", agg_run)
        self.assertIn("--pr-gpus CUDA+ROCm", agg_run)

    def test_pr_host_sharding_is_disjoint_complete_and_deterministic(self):
        """Partitioning Unit + host across 4 shards executes every test exactly once."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build = root / "build"
            build.mkdir()
            registrations = []
            for idx in range(10):
                registrations += [
                    f'add_test(V2_Unit_Case{idx:02d} "{sys.executable}" "-c" "pass")',
                    f'set_tests_properties(V2_Unit_Case{idx:02d} PROPERTIES LABELS "Unit" TIMEOUT 30)',
                ]
            for idx in range(7):
                registrations += [
                    f'add_test(V2_Integration_Host{idx:02d} "{sys.executable}" "-c" "pass")',
                    f'set_tests_properties(V2_Integration_Host{idx:02d} PROPERTIES '
                    'LABELS "Integration;ProductionTestPreflight" TIMEOUT 30)',
                ]
            (build / "CTestTestfile.cmake").write_text("\n".join(registrations) + "\n")
            seen_units, seen_hosts = [], []
            for shard_idx in range(4):
                out = root / f"shard-{shard_idx}"
                with patch.object(pr_runner, "validate"):
                    rc = pr_runner.main([
                        "--build-dir", str(build),
                        "--installed-build-receipt", str(root / "receipt"),
                        "--output", str(out),
                        "--shard-index", str(shard_idx),
                        "--shard-count", "4",
                    ])
                self.assertEqual(rc, 0)
                report = json.loads((out / "pr-tests.json").read_text())
                self.assertTrue(report["complete"])
                self.assertEqual(report["shard"], {"index": shard_idx, "count": 4})
                self.assertEqual(report["total_inventory"], {"unit": 10, "host": 7})
                seen_units.extend(report["lanes"]["unit"]["tests"])
                seen_hosts.extend(report["lanes"]["host"]["tests"])
            self.assertEqual(sorted(seen_units), [f"V2_Unit_Case{i:02d}" for i in range(10)])
            self.assertEqual(sorted(seen_hosts), [f"V2_Integration_Host{i:02d}" for i in range(7)])
            self.assertEqual(len(seen_units), len(set(seen_units)))
            self.assertEqual(len(seen_hosts), len(set(seen_hosts)))

    def test_parallel_gpu_preflight_runs_cuda_and_rocm_concurrently_before_exclusive(self):
        """Observe CUDA+ROCm once, run CUDA || ROCm concurrently, then exclusive."""
        import threading
        source_qual = {
            "schema": 1,
            "registered": ["V2_host_Contract", "V2_cuda_Contract", "V2_rocm_Contract", "V2_exclusive_Contract"],
            "selected": ["V2_host_Contract", "V2_cuda_Contract", "V2_rocm_Contract", "V2_exclusive_Contract"],
            "requirements": {},
            "hardware": None,
            "unqualified": {},
        }
        barrier = threading.Barrier(2, timeout=5)
        events = []

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)

            def fake_run_scope(imgs, out_dir, scope, *, backends_override=None,
                               prefix_override=None, extra_pr_args=(), expected_lanes=None,
                               expect_report=True, **_):
                if "--observe-only" in extra_pr_args:
                    self.assertEqual(backends_override, "CUDA+ROCm")
                    events.append("observe")
                    gate.write_json(out_dir / prefix_override / "qualification.json", {
                        "schema": 1, "qualification": source_qual,
                        "plan": {"cuda": ["V2_cuda_Contract"], "rocm": ["V2_rocm_Contract"],
                                 "exclusive": ["V2_exclusive_Contract"]},
                    })
                    (out_dir / prefix_override / "hardware-skips.xml").write_text("<testsuite skipped='0'/>")
                    return {}
                lane = extra_pr_args[extra_pr_args.index("--gpu-lanes") + 1]
                if lane in ("cuda", "rocm"):
                    self.assertEqual(backends_override, "CUDA" if lane == "cuda" else "ROCm")
                    # Both single-vendor containers MUST overlap concurrently.
                    barrier.wait()
                    events.append(lane)
                else:
                    self.assertEqual(lane, "exclusive")
                    self.assertEqual(backends_override, "CUDA+ROCm")
                    self.assertEqual(set(events), {"observe", "cuda", "rocm"})
                    events.append("exclusive")
                return {
                    "schema": 1, "scope": "hardware-preflight", "complete": True, "return_code": 0,
                    "lanes": {lane: {"complete": True, "return_code": 0,
                                     "tests": [f"V2_{lane}_Contract"], "test_count": 1}},
                }

            with patch.object(gate, "_run_pr_scope", side_effect=fake_run_scope):
                merged = gate.run_parallel_gpu_preflight(images("AVX2"), directory)
            self.assertEqual(events[0], "observe")
            self.assertEqual(set(events[1:3]), {"cuda", "rocm"})
            self.assertEqual(events[3], "exclusive")
            self.assertTrue(merged["complete"])
            self.assertTrue(merged["parallel_gpu_vendors"])
            self.assertEqual(set(merged["lanes"]), {"cuda", "rocm", "exclusive"})
            self.assertTrue((directory / "pr-tests/gpu/hardware-skips.xml").is_file())
            self.assertTrue((directory / "pr-tests/gpu/pr-tests.json").is_file())

    def test_stage_test_runner_skips_host_cpu_admission_and_records_staged_ref(self):
        """Cloud ubuntu-24.04 can build and stage AVX512 test-runner without native AVX512."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        base = "ghcr.io/llaminar/llaminar:pr-91"
        img_id = "sha256:" + "3" * 64
        manifest = "sha256:" + "4" * 64
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "stage"
            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "build", return_value={"test-runner": {"id": img_id}}) as build, \
                 patch.object(gate, "require_image"), \
                 patch.object(gate, "require_host_cpu_isa") as cpu, \
                 patch.object(gate, "stage_runtime", return_value=manifest):
                self.assertEqual(gate.main([
                    "--stage-test-runner", "--cpu-isa", "AVX512",
                    "--image", base, "--output", str(output),
                ]), 0)
            cpu.assert_not_called()
            self.assertEqual(build.call_args.kwargs["roles"], (gate.ImageRole.TEST_RUNNER,))
            self.assertEqual(build.call_args.kwargs["test_inventory"], gate.TestRunnerInventory.MODEL_FREE)
            receipt = json.loads((output / "image-gate.json").read_text())
            self.assertTrue(receipt["complete"])
            self.assertEqual(receipt["variants"]["AVX512"]["staged_ref"],
                             f"ghcr.io/llaminar/llaminar@{manifest}")
            self.assertEqual(receipt["variants"]["AVX512"]["test_runner_image"], img_id)

    def test_stage_test_runner_builds_the_arm64_pr_inventory_for_neon(self):
        """The ARM64 PR stages its arm64-pr test-runner through the same driver."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        manifest = "sha256:" + "4" * 64
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "stage"
            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "build", return_value={"test-runner": {"id": "sha256:" + "3" * 64}}) as build, \
                 patch.object(gate, "require_image") as admit, \
                 patch.object(gate, "require_host_cpu_isa") as cpu, \
                 patch.object(gate, "stage_runtime", return_value=manifest):
                self.assertEqual(gate.main(["--stage-test-runner", "--cpu-isa", "NEON",
                                            "--image", "ghcr.io/llaminar/llaminar:pr-106",
                                            "--output", str(output)]), 0)
            cpu.assert_not_called()
            self.assertEqual(build.call_args.kwargs["test_inventory"], gate.TestRunnerInventory.ARM64_PR)
            self.assertEqual(admit.call_args.kwargs["test_inventory"], gate.TestRunnerInventory.ARM64_PR)
            variant = json.loads((output / "image-gate.json").read_text())["variants"]["NEON"]
            self.assertEqual(variant["test_runner_inventory"], "arm64-pr")
            self.assertEqual(variant["staged_ref"], f"ghcr.io/llaminar/llaminar@{manifest}")

    def test_arm64_test_runner_runs_the_arm64_scope_and_rejects_gpu_scope(self):
        """The image's inventory label selects run_pr_tests --arm64 and its report scope."""
        neon = {"test-runner": {"id": "test-runner-neon",
                                "labels": {"org.llaminar.test_runner_inventory": "arm64-pr"}}}
        report = {**pr_report(), "scope": pr_runner.ARM64_REPORT_SCOPE}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)

            def run(command, log):
                self.assertEqual(command[-1], "--arm64")
                gate.write_json(directory / "pr-tests/pr-tests.json", report)

            with patch.object(gate.docker_paths, "device_args", return_value=[]), \
                 patch.object(gate.docker_paths, "mounts", return_value=[]), \
                 patch.object(gate, "run", side_effect=run), patch.object(gate.subprocess, "run"):
                self.assertEqual(gate._run_pr_scope(neon, directory, pr_runner.PRTestScope.HOST), report)

            def x86_scope(command, log):
                gate.write_json(directory / "pr-tests/pr-tests.json", pr_report())

            with patch.object(gate.docker_paths, "device_args", return_value=[]), \
                 patch.object(gate.docker_paths, "mounts", return_value=[]), \
                 patch.object(gate, "run", side_effect=x86_scope), patch.object(gate.subprocess, "run"), \
                 self.assertRaisesRegex(ValueError, "incomplete or unsuccessful"):
                gate._run_pr_scope(neon, directory, pr_runner.PRTestScope.HOST)
            with self.assertRaisesRegex(ValueError, "only the Unit \\+ host scope"):
                gate._run_pr_scope(neon, directory, pr_runner.PRTestScope.GPU)

    def test_stage_test_runner_builds_the_amx_pr_inventory_for_amx(self):
        """The AMX PR stages its strict amx-pr test-runner inventory through the same driver."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        manifest = "sha256:" + "6" * 64
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "stage"
            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "build", return_value={"test-runner": {"id": "sha256:" + "7" * 64}}) as build, \
                 patch.object(gate, "require_image") as admit, \
                 patch.object(gate, "require_host_cpu_isa") as cpu, \
                 patch.object(gate, "stage_runtime", return_value=manifest):
                self.assertEqual(gate.main(["--stage-test-runner", "--cpu-isa", "AMX",
                                            "--image", "ghcr.io/llaminar/llaminar:pr-137",
                                            "--output", str(output)]), 0)
            cpu.assert_not_called()
            self.assertEqual(build.call_args.kwargs["test_inventory"], gate.TestRunnerInventory.AMX_PR)
            self.assertEqual(admit.call_args.kwargs["test_inventory"], gate.TestRunnerInventory.AMX_PR)
            variant = json.loads((output / "image-gate.json").read_text())["variants"]["AMX"]
            self.assertEqual(variant["test_runner_inventory"], "amx-pr")
            self.assertEqual(variant["staged_ref"], f"ghcr.io/llaminar/llaminar@{manifest}")

    def test_amx_test_runner_runs_the_amx_scope_and_rejects_gpu_scope(self):
        """The AMX image inventory label selects run_pr_tests --amx and its AMX report scope."""
        amx = {"test-runner": {"id": "test-runner-amx",
                               "labels": {"org.llaminar.test_runner_inventory": "amx-pr"}}}
        report = {**pr_report(), "scope": pr_runner.AMX_REPORT_SCOPE}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)

            def run(command, log):
                self.assertEqual(command[-1], "--amx")
                gate.write_json(directory / "pr-tests/pr-tests.json", report)

            with patch.object(gate.docker_paths, "device_args", return_value=[]), \
                 patch.object(gate.docker_paths, "mounts", return_value=[]), \
                 patch.object(gate, "run", side_effect=run), patch.object(gate.subprocess, "run"):
                self.assertEqual(gate._run_pr_scope(amx, directory, pr_runner.PRTestScope.HOST), report)

            def x86_scope(command, log):
                gate.write_json(directory / "pr-tests/pr-tests.json", pr_report())

            with patch.object(gate.docker_paths, "device_args", return_value=[]), \
                 patch.object(gate.docker_paths, "mounts", return_value=[]), \
                 patch.object(gate, "run", side_effect=x86_scope), patch.object(gate.subprocess, "run"), \
                 self.assertRaisesRegex(ValueError, "incomplete or unsuccessful"):
                gate._run_pr_scope(amx, directory, pr_runner.PRTestScope.HOST)
            with self.assertRaisesRegex(ValueError, "only the Unit \\+ host scope"):
                gate._run_pr_scope(amx, directory, pr_runner.PRTestScope.GPU)

    def test_aggregate_neon_shards_requires_the_arm64_report_scope(self):
        """ARM64 host shards aggregate like AVX2 host shards, under their own report scope."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        for scope, accepted in ((pr_runner.ARM64_REPORT_SCOPE, True), ("unit-and-host", False)):
            with self.subTest(scope=scope), tempfile.TemporaryDirectory() as temporary:
                shards = Path(temporary) / "shards"
                for idx in range(2):
                    sdir = shards / f"host-shard-{idx}"
                    gate.write_json(sdir / "image-gate.json", {
                        "schema": 1, "source": source, "complete": True, "published": False,
                        "variants": {"NEON": {"test_runner_image": "sha256:" + "5" * 64}}})
                    gate.write_json(sdir / "neon/pr-tests/pr-tests.json", {
                        "schema": 1, "scope": scope, "complete": True, "return_code": 0,
                        "shard": {"index": idx, "count": 2}, "total_inventory": {"unit": 2, "host": 2},
                        "lanes": {lane: {"complete": True, "return_code": 0, "tests": [f"V2_{lane}_{idx}"],
                                         "test_count": 1} for lane in ("unit", "host")}})
                args = ["--cpu-isa", "NEON", "--pr-gpus", "none", "--aggregate-pr-shards", str(shards),
                        "--expected-host-shards", "2", "--output", str(Path(temporary) / "out")]
                with patch.object(gate, "source_identity", return_value=source):
                    if accepted:
                        self.assertEqual(gate.main(args), 0)
                        variant = json.loads((Path(temporary) / "out/image-gate.json").read_text())["variants"]["NEON"]
                        self.assertEqual(variant["test_runner_inventory"], "arm64-pr")
                    else:
                        with self.assertRaisesRegex(ValueError, "did not complete cleanly"):
                            gate.main(args)

    def test_aggregate_pr_shards_proves_completeness_and_rejects_defects(self):
        """Aggregator proves exact disjoint union across host shards + GPU preflight."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        img_id = "sha256:" + "5" * 64
        for defect in (None, "missing-shard", "duplicate-test", "missing-test", "image-mismatch", "gpu-mismatch"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                shards = root / "shards"
                for idx in range(2):
                    if defect == "missing-shard" and idx == 1:
                        continue
                    sdir = shards / f"host-shard-{idx}"
                    gate.write_json(sdir / "image-gate.json", {
                        "schema": 1, "source": source, "complete": True, "published": False,
                        "variants": {"AVX2": {
                            "test_runner_image": ("sha256:" + "9" * 64) if (defect == "image-mismatch" and idx == 1) else img_id,
                        }},
                    })
                    u_tests = [f"V2_Unit_{idx}"]
                    if defect == "duplicate-test" and idx == 1:
                        u_tests = ["V2_Unit_0"]
                    h_tests = [f"V2_Host_{idx}"]
                    if defect == "missing-test" and idx == 1:
                        h_tests = []
                    gate.write_json(sdir / "avx2/pr-tests/pr-tests.json", {
                        "schema": 1, "scope": "unit-and-host", "complete": True, "return_code": 0,
                        "shard": {"index": idx, "count": 2},
                        "total_inventory": {"unit": 2, "host": 2},
                        "lanes": {
                            "unit": {"complete": True, "return_code": 0, "tests": u_tests, "test_count": len(u_tests)},
                            "host": {"complete": True, "return_code": 0, "tests": h_tests, "test_count": len(h_tests)},
                        },
                    })
                gdir = shards / "gpu"
                gate.write_json(gdir / "image-gate.json", {
                    "schema": 1, "source": source, "complete": True, "published": False,
                    "variants": {"AVX2": {"test_runner_image": img_id}},
                })
                selected = ["V2_Host_0", "V2_Host_1", "V2_CUDA_0", "V2_ROCm_0", "V2_Exc_0"]
                if defect == "gpu-mismatch":
                    selected = [*selected, "V2_Missing_GPU"]
                gate.write_json(gdir / "avx2/pr-tests/gpu/pr-tests.json", {
                    "schema": 1, "scope": "hardware-preflight", "complete": True, "return_code": 0,
                    "qualification": {"schema": 1, "registered": selected, "selected": selected,
                                      "requirements": {}, "hardware": None, "unqualified": {}},
                    "lanes": {
                        "cuda": {"complete": True, "return_code": 0, "tests": ["V2_CUDA_0"], "test_count": 1},
                        "rocm": {"complete": True, "return_code": 0, "tests": ["V2_ROCm_0"], "test_count": 1},
                        "exclusive": {"complete": True, "return_code": 0, "tests": ["V2_Exc_0"], "test_count": 1},
                    },
                })
                out = root / "out"
                with patch.object(gate, "source_identity", return_value=source):
                    args = ["--cpu-isa", "AVX2", "--pr-gpus", "CUDA+ROCm",
                            "--aggregate-pr-shards", str(shards),
                            "--expected-host-shards", "2", "--output", str(out)]
                    if defect is None:
                        self.assertEqual(gate.main(args), 0)
                        rec = json.loads((out / "image-gate.json").read_text())
                        self.assertTrue(rec["complete"])
                        self.assertEqual(rec["variants"]["AVX2"]["unit_test_count"], 2)
                        self.assertEqual(rec["variants"]["AVX2"]["host_test_count"], 2)
                        self.assertEqual(rec["variants"]["AVX2"]["gpu_test_counts"],
                                         {"cuda": 1, "rocm": 1, "exclusive": 1})
                    else:
                        with self.assertRaises(ValueError):
                            gate.main(args)

    def test_aggregate_pr_shards_matches_staged_ref_across_docker_image_stores(self):
        """Cloud graphdriver (config digest) and self-hosted containerd (manifest digest) agree via staged_ref."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        config_id = "sha256:" + "5" * 64
        manifest_digest = "sha256:" + "a" * 64
        staged_ref = f"ghcr.io/llaminar/llaminar@{manifest_digest}"
        other_staged_ref = "ghcr.io/llaminar/llaminar@sha256:" + "b" * 64
        for defect in (None, "gpu-staged-ref-mismatch", "gpu-missing-staged-ref", "host-staged-ref-mismatch"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                shards = root / "shards"
                for idx in range(2):
                    sdir = shards / f"host-shard-{idx}"
                    gate.write_json(sdir / "image-gate.json", {
                        "schema": 1, "source": source, "complete": True, "published": False,
                        "variants": {"AVX2": {
                            "staged_ref": other_staged_ref if (defect == "host-staged-ref-mismatch" and idx == 1) else staged_ref,
                            "test_runner_image": config_id,
                        }},
                    })
                    gate.write_json(sdir / "avx2/pr-tests/pr-tests.json", {
                        "schema": 1, "scope": "unit-and-host", "complete": True, "return_code": 0,
                        "shard": {"index": idx, "count": 2},
                        "total_inventory": {"unit": 2, "host": 2},
                        "lanes": {
                            "unit": {"complete": True, "return_code": 0, "tests": [f"V2_Unit_{idx}"], "test_count": 1},
                            "host": {"complete": True, "return_code": 0, "tests": [f"V2_Host_{idx}"], "test_count": 1},
                        },
                    })
                gpu_variant = {"test_runner_image": manifest_digest}
                if defect == "gpu-staged-ref-mismatch":
                    gpu_variant["staged_ref"] = other_staged_ref
                elif defect != "gpu-missing-staged-ref":
                    gpu_variant["staged_ref"] = staged_ref
                gdir = shards / "gpu"
                gate.write_json(gdir / "image-gate.json", {
                    "schema": 1, "source": source, "complete": True, "published": False,
                    "variants": {"AVX2": gpu_variant},
                })
                selected = ["V2_Host_0", "V2_Host_1", "V2_CUDA_0", "V2_ROCm_0", "V2_Exc_0"]
                gate.write_json(gdir / "avx2/pr-tests/gpu/pr-tests.json", {
                    "schema": 1, "scope": "hardware-preflight", "complete": True, "return_code": 0,
                    "qualification": {"schema": 1, "registered": selected, "selected": selected,
                                      "requirements": {}, "hardware": None, "unqualified": {}},
                    "lanes": {
                        "cuda": {"complete": True, "return_code": 0, "tests": ["V2_CUDA_0"], "test_count": 1},
                        "rocm": {"complete": True, "return_code": 0, "tests": ["V2_ROCm_0"], "test_count": 1},
                        "exclusive": {"complete": True, "return_code": 0, "tests": ["V2_Exc_0"], "test_count": 1},
                    },
                })
                out = root / "out"
                with patch.object(gate, "source_identity", return_value=source):
                    args = ["--cpu-isa", "AVX2", "--pr-gpus", "CUDA+ROCm",
                            "--aggregate-pr-shards", str(shards),
                            "--expected-host-shards", "2", "--output", str(out)]
                    if defect is None:
                        self.assertEqual(gate.main(args), 0)
                        rec = json.loads((out / "image-gate.json").read_text())
                        self.assertEqual(rec["variants"]["AVX2"]["staged_ref"], staged_ref)
                    else:
                        with self.assertRaises(ValueError):
                            gate.main(args)

    def test_auto_merge_waits_for_protected_pr_gate(self):
        """Only trusted, non-draft PRs arm native auto-merge; no PR code runs."""
        workflow = yaml.load((ROOT / ".github/workflows/auto-merge.yml").read_text(),
                             Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow["on"]), {"pull_request_target"})
        self.assertEqual(workflow["on"]["pull_request_target"]["branches"], ["master"])
        self.assertEqual(set(workflow["on"]["pull_request_target"]["types"]),
                         {"opened", "reopened", "synchronize", "ready_for_review", "edited"})
        self.assertEqual(workflow["permissions"],
                         {"contents": "read", "pull-requests": "read"})
        self.assertEqual(set(workflow["jobs"]), {"arm", "arm-owner"})
        job = workflow["jobs"]["arm"]
        self.assertIn("head.repo.full_name == github.repository", job["if"])
        self.assertIn("!github.event.pull_request.draft", job["if"])
        self.assertIn("github.event.pull_request.user.id != 3513358", job["if"])
        self.assertEqual(len(job["steps"]), 1)
        owner = workflow["jobs"]["arm-owner"]
        self.assertIn("github.event.pull_request.user.id == 3513358", owner["if"])
        self.assertIn("head.repo.full_name == github.repository", owner["if"])
        self.assertIn("!github.event.pull_request.draft", owner["if"])
        self.assertEqual(owner["environment"], "llaminar-bot")
        mint, arm = owner["steps"]
        self.assertRegex(mint["uses"], r"^actions/create-github-app-token@[0-9a-f]{40}$")
        self.assertEqual(mint["with"], {
            "client-id": "${{ vars.LLAMINAR_BOT_CLIENT_ID }}",
            "private-key": "${{ secrets.LLAMINAR_BOT_PRIVATE_KEY }}",
            "permission-contents": "write", "permission-pull-requests": "write"})
        self.assertEqual(arm["env"]["GH_TOKEN"], "${{ steps.bot.outputs.token }}")
        self.assertIn("--auto --squash", arm["run"])
        self.assertIn('--match-head-commit "$PR_HEAD_SHA"', arm["run"])
        self.assertNotIn("--admin", str(workflow))
        self.assertNotIn("checkout", str(owner))
        step = job["steps"][0]
        self.assertEqual(step["env"]["GH_TOKEN"], "${{ secrets.DEVELOP_AUTOMERGE_TOKEN }}")
        self.assertEqual(step["env"]["PR_NUMBER"],
                         "${{ github.event.pull_request.number }}")
        self.assertEqual(step["env"]["PR_HEAD_SHA"], "${{ github.event.pull_request.head.sha }}")
        self.assertIn('gh pr merge "$PR_NUMBER" --repo "$GITHUB_REPOSITORY" --auto --squash', step["run"])
        self.assertIn('--match-head-commit "$PR_HEAD_SHA"', step["run"])
        self.assertNotIn("checkout", str(job))

    def test_owner_job_migrates_native_merge_identity_for_the_current_head(self):
        """Execute the shipped workflow shell for new and previously armed PRs."""
        workflow = yaml.load((ROOT / ".github/workflows/auto-merge.yml").read_text(),
                             Loader=yaml.BaseLoader)
        command = workflow["jobs"]["arm-owner"]["steps"][-1]["run"]
        repo = "Llaminar/llaminar"
        sha = "a" * 40
        arm = f"pr merge 64 --repo {repo} --auto --squash --match-head-commit {sha}"
        disable = f"pr merge 64 --repo {repo} --disable-auto"
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            gh = directory / "gh"
            gh.write_text('#!/bin/sh\nif [ "$1" = api ]; then cat "$PR_JSON"; '
                          'else echo "$*" >> "$MERGE_LOG"; fi\n')
            gh.chmod(0o755)
            fixture, log = directory / "pr.json", directory / "calls"
            for login, action, author, source, expected in [
                    (None, "opened", 3513358, sha, [arm]),
                    ("dbsanfte", "edited", 3513358, sha, [disable, arm]),
                    (None, "edited", 3513358, sha, []),
                    ("llaminar-bot[bot]", "synchronize", 3513358, sha, []),
                    ("dbsanfte", "edited", 42, sha, []),
                    ("dbsanfte", "edited", 3513358, "b" * 40, [])]:
                with self.subTest(login=login, action=action, author=author, source=source):
                    fixture.write_text(json.dumps({"head": {"sha": source, "repo": {"full_name": repo}},
                        "base": {"ref": "master"}, "user": {"id": author}, "draft": False,
                        "state": "open", "auto_merge": {"enabled_by": {"login": login}} if login else None}))
                    log.write_text("")
                    result = subprocess.run(["bash", "-c", command], capture_output=True, text=True,
                        env={**os.environ, "PATH": temp + os.pathsep + os.environ["PATH"],
                             "PR_JSON": str(fixture), "MERGE_LOG": str(log), "GITHUB_REPOSITORY": repo,
                             "PR_NUMBER": "64", "PR_HEAD_SHA": sha, "PR_EVENT_ACTION": action})
                    self.assertEqual(result.returncode == 0, author == 3513358 and source == sha)
                    self.assertEqual(log.read_text().splitlines(), expected)

    def test_all_host_ci_jobs_share_a_serial_non_discarding_queue(self):
        """Production certification jobs cannot contend for this host's GPUs."""
        values = yaml.load((ROOT / "scripts/ci/arc/llaminar-xeon-host-docker-values.yaml")
                           .read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(values["maxRunners"], "1")
        expected = {"group": "llaminar-xeon-gpu-gate",
                    "cancel-in-progress": "false", "queue": "max"}
        admitted = []
        for path in (ROOT / ".github/workflows").glob("*.yml"):
            workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            for name, job in workflow.get("jobs", {}).items():
                if job.get("runs-on") not in (["llaminar-xeon"], "self-hosted"):
                    continue
                admitted.append(f"{path.name}:{name}")
                self.assertEqual(job.get("concurrency", workflow.get("concurrency")),
                                 expected, admitted[-1])
        self.assertGreaterEqual(len(admitted), 5)

    def test_pr_executes_in_exact_test_image_without_devices_or_models(self):
        """A PR must test its built image, not a host checkout or older runtime."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)

            def run(command, log):
                self.assertEqual(command[:3], ["docker", "run", "--rm"])
                self.assertIn("/src/build_v2_integration/Testing:rw,mode=1777", command)
                self.assertIn("/src/build_v2_integration/tests/v2/mpi-sessions:rw,exec,mode=1777", command)
                start = command.index("test-runner-avx512")
                self.assertNotIn("--gpus", command)
                self.assertNotIn("--device", command)
                invocation = command[start + 1:]
                # The log wrapper receives the real canonical prerequisite
                # command as positional arguments, retaining its exit status.
                self.assertEqual(invocation[-8:], [
                    "python3", "scripts/ci/run_pr_tests.py",
                    "--build-dir", "build_v2_integration",
                    "--installed-build-receipt", "/src/installed-tests.json",
                    "--output", "/ci-results/pr-tests"])
                gate.write_json(directory / "pr-tests/pr-tests.json",
                                pr_report())

            with patch.object(gate.docker_paths, "device_args", return_value=[]) as devices, \
                 patch.object(gate.docker_paths, "mounts", return_value=[]) as mounts, \
                 patch.object(gate, "run", side_effect=run), \
                 patch.object(gate.subprocess, "run") as retire:
                self.assertEqual(gate.run_pr_tests(images("AVX512"), directory),
                                 pr_report())
            devices.assert_called_once_with("test-runner-avx512", "CPU",
                                            user=f"{os.getuid()}:{os.getgid()}")
            mounts.assert_called_once_with([(directory, "/ci-results", False)])
            retirement = retire.call_args.args[0]
            self.assertEqual(retirement[:3], ["docker", "rm", "-f"])
            self.assertEqual(len(retirement), 4)
            self.assertTrue(retirement[3].startswith("llaminar-pr-tests-"))

    def test_pr_receipt_cannot_omit_or_skip_the_host_lane(self):
        """The outer image transaction rejects incomplete and broader receipts."""
        mutations = (
            lambda report: report["lanes"].pop("host"),
            lambda report: report["lanes"]["host"].update(complete=False),
            lambda report: report["lanes"]["host"].update(return_code=1),
            lambda report: report["lanes"]["host"].update(tests=[], test_count=0),
            lambda report: report.update(scope="production"),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                report = pr_report()
                mutate(report)
                gate.write_json(directory / "pr-tests/pr-tests.json", report)
                with patch.object(gate.docker_paths, "mounts", return_value=[]), \
                     patch.object(gate, "run"), patch.object(gate.subprocess, "run"), \
                     self.assertRaisesRegex(ValueError, "incomplete"):
                    gate.run_pr_tests(images("AVX2"), directory)

    def test_oci_label_arguments_admit_only_standard_labels_for_the_admitted_source(self):
        """metadata-action labels cannot override admission labels or name another commit."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        oci = "org.opencontainers.image."
        with patch.dict(os.environ, {pipeline.OCI_LABELS_ENV:
                f"{oci}revision={source['revision']}\n{oci}title=Llaminar\n"
                f"{oci}description=\n{oci}created=2026-01-01T00:00:00Z\n\n"}):
            self.assertEqual(pipeline.oci_label_arguments(source), [
                "--label", f"{oci}revision={source['revision']}",
                "--label", f"{oci}title=Llaminar",
                # The empty description is skipped, keeping the Dockerfile default.
                "--label", f"{oci}created=2026-01-01T00:00:00Z"])
        with patch.dict(os.environ, {pipeline.OCI_LABELS_ENV: ""}):
            self.assertEqual(pipeline.oci_label_arguments(source), [])
        for defect in (f"{oci}revision={'b' * 40}", "org.llaminar.cpu_isa=AVX2",
                       f"{oci}title", "Org.Opencontainers.Image.title=x"):
            with self.subTest(defect=defect), patch.dict(os.environ, {pipeline.OCI_LABELS_ENV: defect}):
                with self.assertRaises(ValueError):
                    pipeline.oci_label_arguments(source)

    def test_build_rejects_foreign_oci_revision_before_compiling(self):
        """A mismatched metadata-action revision fails before any buildx invocation."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.dict(os.environ, {pipeline.OCI_LABELS_ENV: "org.opencontainers.image.revision=" + "b" * 40}), \
             patch.object(pipeline.toolchain_cache, "build_context_arguments", return_value=[]), \
             patch.object(pipeline, "snapshot"), \
             patch.object(pipeline, "run") as run:
            with self.assertRaisesRegex(ValueError, "admitted source revision"):
                pipeline.build(argparse.Namespace(cpu_isa="AVX2"), source, Path(temporary),
                               roles=(pipeline.ImageRole.RUNTIME,))
            run.assert_not_called()

    def test_extra_runtime_tags_admit_only_this_repository_and_revision(self):
        base = "ghcr.io/llaminar/llaminar:master"
        revision = "a" * 40
        sha_tag = "ghcr.io/llaminar/llaminar:sha-" + revision
        with patch.dict(os.environ, {gate.OCI_TAGS_ENV: f"{sha_tag}\n\nghcr.io/llaminar/llaminar:edge"}):
            self.assertEqual(gate.extra_runtime_tags([sha_tag], base, revision),
                             [sha_tag, "ghcr.io/llaminar/llaminar:edge"])
        for defect in ("ghcr.io/other/repo:sha-" + revision,
                       "ghcr.io/llaminar/llaminar:sha-" + "b" * 40,
                       "ghcr.io/llaminar/llaminar:sha-abc1234",
                       "ghcr.io/llaminar/llaminar:master",
                       "ghcr.io/llaminar/llaminar:master-avx2",
                       "ghcr.io/llaminar/llaminar:edge-staging",
                       "ghcr.io/llaminar/llaminar:-bad"):
            with self.subTest(defect=defect), patch.dict(os.environ, {gate.OCI_TAGS_ENV: ""}):
                with self.assertRaises(ValueError):
                    gate.extra_runtime_tags([defect], base, revision)

    def test_staging_and_pr_modes_never_accept_public_aliases(self):
        """Per-ISA staging would otherwise move a public alias before the pair is admitted."""
        sha_tag = "ghcr.io/llaminar/llaminar:sha-" + "a" * 40
        for mode in (["--build-only", "--stage", "--cpu-isa", "AVX2"],
                     ["--stage-test-runner", "--cpu-isa", "AVX2"]):
            for flag, env in ((["--extra-tags", sha_tag], ""), ([], sha_tag)):
                with self.subTest(mode=mode, flag=flag), \
                     patch.dict(os.environ, {gate.OCI_TAGS_ENV: env}), \
                     self.assertRaises(SystemExit):
                    gate.parse_arguments(["--output", "/tmp/unused", "--image",
                                          "ghcr.io/llaminar/llaminar:master", *mode, *flag])

    def test_local_publish_writes_sha_pins_before_movable_aliases(self):
        runtime = {"runtime": {"id": "sha256:" + "1" * 64}}
        base = "ghcr.io/llaminar/llaminar:master"
        revision = "a" * 40
        sha_tag = "ghcr.io/llaminar/llaminar:sha-" + revision
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(gate, "remote_image_id", return_value=None), \
                 patch.object(gate, "run") as execute, \
                 patch.object(gate, "image_identity", return_value=runtime["runtime"]):
                gate.publish_runtime(runtime, "AVX2", base, revision, Path(temporary), [sha_tag])
            pushed = [call.args[0][-1] for call in execute.call_args_list if call.args[0][1] == "push"]
            self.assertEqual(pushed, [f"{base}-{revision}-avx2", sha_tag + "-avx2", base + "-avx2"])
            with patch.object(gate, "remote_image_id", return_value="sha256:" + "2" * 64), \
                 patch.object(gate, "run") as execute:
                with self.assertRaisesRegex(ValueError, "different image bytes"):
                    gate.publish_runtime(runtime, "AVX2", base, revision, Path(temporary), [sha_tag])
                execute.assert_not_called()

    def test_workflows_generate_oci_metadata_from_git_context(self):
        """Labels on every build; public aliases only on the paired publishers."""
        workflows = ROOT / ".github/workflows"
        load = lambda name: yaml.load((workflows / name).read_text(), Loader=yaml.BaseLoader)

        def meta(steps):
            step, = [s for s in steps if str(s.get("uses", "")).startswith("docker/metadata-action@")]
            self.assertEqual(step["uses"], "docker/metadata-action@v6")
            self.assertEqual(step["id"], "meta")
            self.assertEqual(step["with"]["images"], "ghcr.io/${{ github.repository }}")
            return step

        labels = "${{ steps.meta.outputs.labels }}"
        tags = "${{ steps.meta.outputs.tags }}"
        stage_steps = load("master-image-isa.yml")["jobs"]["runtime"]["steps"]
        self.assertNotIn("tags", meta(stage_steps)["with"])
        stage = next(s for s in stage_steps if "--stage" in s.get("run", ""))
        self.assertEqual(stage["env"]["LLAMINAR_OCI_LABELS"], labels)
        self.assertNotIn("LLAMINAR_OCI_TAGS", stage["env"])

        ci = load("ci.yml")["jobs"]
        publisher = ci["publish"]["steps"]
        self.assertEqual(meta(publisher)["with"]["tags"].split(), ["type=sha,format=long"])
        publish = next(s for s in publisher if "--publish-staged" in s.get("run", ""))
        self.assertEqual(publish["env"]["LLAMINAR_OCI_TAGS"], tags)
        self.assertLess(publisher.index(meta(publisher)), publisher.index(publish))
        arm64 = ci["master-arm64"]["steps"]
        arm64_build = next(s for s in arm64 if s.get("id") == "build-arm64")
        self.assertEqual(arm64_build["env"]["OCI_LABELS"], labels)
        self.assertIn('"${labels[@]}"', arm64_build["run"])
        self.assertNotIn("tags", meta(arm64)["with"])

        pr_steps = load("pr-tests.yml")["jobs"]["build-test-runner"]["steps"]
        self.assertIn("org.opencontainers.image.title=Llaminar test runner", meta(pr_steps)["with"]["labels"])
        pr_build = next(s for s in pr_steps if "--stage-test-runner" in s.get("run", ""))
        self.assertEqual(pr_build["env"]["LLAMINAR_OCI_LABELS"], labels)
        self.assertNotIn("LLAMINAR_OCI_TAGS", pr_build["env"])

        release = load("release.yml")["jobs"]["promote"]["steps"]
        # Never type=sha: github.sha is not the certified commit on dispatch.
        self.assertEqual(meta(release)["with"]["tags"].split(), ["type=raw,value=latest"])
        promote = next(s for s in release if "publish_master_release.py" in s.get("run", ""))
        self.assertEqual(promote["env"]["OCI_TAGS"], tags)
        self.assertIn("--extra-tags", promote["run"])

    def test_registry_transfer_retries_transient_ghcr_unknown_blob_and_succeeds(self):
        """stage_runtime retries GHCR unknown-blob push failures up to the bounded budget."""
        runtime = "sha256:" + "1" * 64
        manifest = "sha256:" + "2" * 64
        base = "ghcr.io/llaminar/llaminar:pr-124"
        push_attempts = 0
        sleeps: list[float] = []

        def fake_run(command: list[str], log: Path, **_kwargs) -> None:
            nonlocal push_attempts
            if command[:2] == ["docker", "push"]:
                push_attempts += 1
                if push_attempts <= 2:
                    with log.open("ab") as stream:
                        stream.write(
                            b"5f70bf18a086: Layer already exists\n"
                            b"75973102ab47: Pushed\n"
                            b"unknown blob\n"
                        )
                    raise gate.subprocess.CalledProcessError(1, command)
                with log.open("ab") as stream:
                    stream.write(b"pr-124-staging-avx2: digest: sha256:2222 size: 42\n")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch.object(gate, "run", side_effect=fake_run), \
                 patch.object(gate.time, "sleep", side_effect=sleeps.append), \
                 patch.object(gate.subprocess, "check_output", return_value=json.dumps(manifest)), \
                 patch.object(gate, "remote_image_id", return_value=runtime):
                actual = gate.stage_runtime(runtime, "AVX2", base, directory)
            self.assertEqual(actual, manifest)
            self.assertEqual(push_attempts, 3)
            self.assertEqual(sleeps, [5.0, 15.0])
            stage_log = (directory / "stage.log").read_text()
            self.assertIn("transient registry transfer failure (attempt 1/4)", stage_log)
            self.assertIn("transient registry transfer failure (attempt 2/4)", stage_log)

    def test_registry_transfer_fails_fast_on_permanent_auth_error(self):
        """Permanent auth/denied push failures never retry."""
        sleeps: list[float] = []
        attempts = 0

        def fake_run(command: list[str], log: Path, **_kwargs) -> None:
            nonlocal attempts
            attempts += 1
            with log.open("ab") as stream:
                stream.write(b"denied: permission_denied: write_package\n")
            raise gate.subprocess.CalledProcessError(1, command)

        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "stage.log"
            with patch.object(gate, "run", side_effect=fake_run):
                with self.assertRaises(gate.subprocess.CalledProcessError):
                    gate.run_registry_transfer(["docker", "push", "ghcr.io/llaminar/llaminar:pr-124-staging-avx2"],
                                               log, sleep=sleeps.append)
            self.assertEqual(attempts, 1)
            self.assertEqual(sleeps, [])

    def test_registry_transfer_stops_after_bounded_attempts(self):
        """Persistent transient failures stop cleanly once the bounded retry budget is exhausted."""
        sleeps: list[float] = []
        attempts = 0

        def fake_run(command: list[str], log: Path, **_kwargs) -> None:
            nonlocal attempts
            attempts += 1
            with log.open("ab") as stream:
                stream.write(b"unknown blob\n")
            raise gate.subprocess.CalledProcessError(1, command)

        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "stage.log"
            with patch.object(gate, "run", side_effect=fake_run):
                with self.assertRaises(gate.subprocess.CalledProcessError):
                    gate.run_registry_transfer(["docker", "push", "ghcr.io/llaminar/llaminar:pr-124-staging-avx2"],
                                               log, sleep=sleeps.append)
            self.assertEqual(attempts, 1 + len(gate.REGISTRY_TRANSFER_RETRY_DELAYS))
            self.assertEqual(sleeps, list(gate.REGISTRY_TRANSFER_RETRY_DELAYS))

    def test_registry_transfer_ignores_stale_transient_text_from_prior_attempt(self):
        """Only bytes appended by the failing attempt classify whether another retry is allowed."""
        sleeps: list[float] = []
        attempts = 0

        def fake_run(command: list[str], log: Path, **_kwargs) -> None:
            nonlocal attempts
            attempts += 1
            with log.open("ab") as stream:
                if attempts == 1:
                    stream.write(b"unknown blob\n")
                else:
                    stream.write(b"unauthorized: token expired\n")
            raise gate.subprocess.CalledProcessError(1, command)

        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "stage.log"
            with patch.object(gate, "run", side_effect=fake_run):
                with self.assertRaises(gate.subprocess.CalledProcessError):
                    gate.run_registry_transfer(["docker", "push", "ghcr.io/llaminar/llaminar:pr-124-staging-avx2"],
                                               log, sleep=sleeps.append)
            self.assertEqual(attempts, 2)
            self.assertEqual(sleeps, [gate.REGISTRY_TRANSFER_RETRY_DELAYS[0]])

    def test_amx_cpu_admission_requires_avx512_and_amx_flags(self):
        """AMX PR tests require AVX-512 VNNI plus amx_tile, amx_int8 and amx_bf16 on every CPU."""
        amx = gate.AMX_CPU_FEATURES
        with patch.object(gate.Path, "read_text", return_value="flags: " + " ".join(amx)):
            gate.require_host_cpu_isa("AMX")
        for missing in ("amx_tile", "amx_int8", "amx_bf16", "avx512_vnni"):
            with self.subTest(missing=missing), \
                 patch.object(gate.Path, "read_text", return_value="flags: " + " ".join(amx - {missing})), \
                 self.assertRaisesRegex(ValueError, f"AMX.*missing CPU flags.*{missing}"):
                gate.require_host_cpu_isa("AMX")

    def test_amx_staged_publication_emits_amx_and_master_amx_tags(self):
        """Publishing staged AMX receipts verifies labels and writes :amx, :master-amx, and source pins."""
        source = {"revision": "a" * 40, "tree": "tree", "dirty": False}
        base = "ghcr.io/llaminar/llaminar:master"
        sha_tag = f"ghcr.io/llaminar/llaminar:sha-{source['revision']}"
        runtime_id = "sha256:" + "1" * 64
        manifest = "sha256:" + "2" * 64
        ref = f"ghcr.io/llaminar/llaminar@{manifest}"
        registry = {ref: runtime_id}
        published_tags = []

        def fake_remote(tag: str):
            return registry.get(tag)

        def fake_transfer(command: list[str], log: Path, **_kwargs):
            alias = command[command.index("-t") + 1]
            published_tags.append(alias)
            registry[alias] = runtime_id

        amx_image = {
            "config": {
                "Labels": {
                    "org.opencontainers.image.revision": source["revision"],
                    "org.llaminar.source_tree": source["tree"],
                    "org.llaminar.image_role": "runtime",
                    "org.llaminar.build_type": "Release",
                    "org.llaminar.cpu_isa": "AMX",
                    "org.llaminar.cuda": "ON",
                    "org.llaminar.rocm": "ON",
                }
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            staging = Path(temporary) / "staged"
            (staging / "master-stage-AMX").mkdir(parents=True)
            gate.write_json(staging / "master-stage-AMX/image-gate.json", {
                "schema": 1, "source": source, "complete": True, "published": False,
                "image": base, "validation": "build-only",
                "variants": {"AMX": {"runtime_image": runtime_id, "staged_manifest": manifest}},
            })
            out = Path(temporary) / "out"
            with patch.object(gate, "source_identity", return_value=source), \
                 patch.object(gate, "remote_image_id", side_effect=fake_remote), \
                 patch.object(gate, "run_registry_transfer", side_effect=fake_transfer), \
                 patch.object(gate.subprocess, "check_output", return_value=json.dumps(amx_image)):
                rc = gate.main(["--publish-staged", str(staging), "--cpu-isa", "AMX",
                                "--image", base, "--extra-tags", sha_tag, "--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertEqual(published_tags, [
                f"ghcr.io/llaminar/llaminar:master-{source['revision']}-amx",
                f"ghcr.io/llaminar/llaminar:sha-{source['revision']}-amx",
                "ghcr.io/llaminar/llaminar:master-amx",
                "ghcr.io/llaminar/llaminar:amx",
            ])
        policy = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(policy["jobs"]["master-amx"]["uses"], "./.github/workflows/master-image-isa.yml")
        self.assertEqual(policy["jobs"]["master-amx"]["with"], {"cpu-isa": "AMX"})
        self.assertEqual(policy["jobs"]["publish-amx"]["needs"], "master-amx")
        self.assertIn("--cpu-isa AMX", "\n".join(s.get("run", "") for s in policy["jobs"]["publish-amx"]["steps"]))

if __name__ == "__main__":
    unittest.main()
