#!/usr/bin/env python3
"""Unit tests for CPU-CI simulated GPU test classification and invocation."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))

import run_simulated_gpu_tests as sim  # noqa: E402


def _make_ctest_raw(
    name: str,
    labels: list[str],
    *,
    command: list[str] | None = None,
    env: list[str] | None = None,
    timeout: float = 120.0,
    fixtures_required: list[str] | None = None,
) -> dict:
    props = [
        {"name": "LABELS", "value": labels},
        {"name": "TIMEOUT", "value": timeout},
        {"name": "WORKING_DIRECTORY", "value": "/src/build_v2_integration"},
    ]
    if env:
        props.append({"name": "ENVIRONMENT", "value": env})
    if fixtures_required:
        props.append({"name": "FIXTURES_REQUIRED", "value": fixtures_required})
    return {
        "name": name,
        "command": command or [f"/src/build_v2_integration/tests/v2/{name.lower()}"],
        "properties": props,
    }


class TestSimulatedGPUCI(unittest.TestCase):
    def _sample_inventory(self) -> dict:
        return {
            "tests": [
                _make_ctest_raw(
                    "V2_Unit_GPUGraphComputeNodeBudget",
                    ["V2", "Unit", "DeviceFree", "CUDA"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_Qwen4ExpRetainedGDNReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices1"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_DeepSeekV4HashRouterReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "NativeISA-sm_90"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_DeepSeekV4HopperPostReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "NativeISA-sm_90"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_DeepSeek4RetainedDecodeReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA2VerifierCollectiveScratchAdmission",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2", "Collective"],
                ),
                _make_ctest_raw(
                    "V2_Integration_AutomaticPlanningNativeContextHandoff_CUDA",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2"],
                ),
                _make_ctest_raw(
                    "V2_Integration_FusedTransferChannel_CUDA_CUDA",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2"],
                    command=["mpirun", "-np", "2", "--", "/src/build_v2_integration/tests/v2/fused"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDANoPeerGPUExpertBlobTransfer",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_TP4AllReduceReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices4"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDAServingWindowGroup_RequestsTogetherEqualTheirRunAlone",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2", "Serving"],
                ),
                _make_ctest_raw(
                    "V2_Integration_ContinuousBatchingCUDAQwen4Exp_DraftsEqualSingleTokens",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Serving"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_MappedFollowerMoEReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "MappedHost"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CachedGraphReplayExecution_ROCm",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "GraphCapture"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CanonicalRouteFold_ROCm",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "NativeISA-gfx1100"],
                ),
                _make_ctest_raw(
                    "V2_Integration_ROCm_NativeQuantised_GEMV",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "NativeISA-gfx906"],
                ),
                _make_ctest_raw(
                    "V2_Integration_ROCmPeerPushCapturedReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "Devices2"],
                ),
                _make_ctest_raw(
                    "V2_Integration_MoEPipelineStageArrivalInbox_CUDA_ROCm",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "ROCm", "Devices4"],
                ),
                _make_ctest_raw(
                    "V2_Integration_Parity_Qwen4Exp_Production",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "RealModel"],
                    fixtures_required=["V2_Models"],
                ),
            ]
        }

    def test_classification_routes_each_megakernel_tier_accurately(self) -> None:
        entries = sim.parse_ctest_inventory(self._sample_inventory())
        plan = sim.build_simulation_plan(entries, preflight_only=True)

        self.assertEqual(
            plan["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM86.value],
            ["V2_Integration_CUDA_Qwen4ExpRetainedGDNReplay"],
        )
        self.assertEqual(
            plan["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM90.value],
            ["V2_Integration_CUDA_DeepSeekV4HashRouterReplay"],
        )
        self.assertEqual(
            plan["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM90_2GPU.value],
            ["V2_Integration_CUDA_DeepSeek4RetainedDecodeReplay"],
        )
        self.assertEqual(
            plan["lanes"][sim.SimulatedLane.ROCJITSU_ROCM_GFX1100.value],
            ["V2_Integration_CanonicalRouteFold_ROCm"],
        )

        excluded = plan["excluded"]
        self.assertEqual(
            excluded["V2_Integration_CUDA_DeepSeekV4HopperPostReplay"]["reason"],
            sim.ExclusionReason.CUDA_COOPERATIVE_GRAPH_NODE_REFLECTION.value,
        )
        self.assertEqual(
            excluded["V2_Integration_CUDA2VerifierCollectiveScratchAdmission"]["reason"],
            sim.ExclusionReason.CUDA_CUSTOM_NCCL_PROTOCOL.value,
        )
        self.assertEqual(
            excluded["V2_Integration_AutomaticPlanningNativeContextHandoff_CUDA"]["reason"],
            sim.ExclusionReason.CUDA_CUSTOM_NCCL_PROTOCOL.value,
        )
        self.assertEqual(
            excluded["V2_Integration_FusedTransferChannel_CUDA_CUDA"]["reason"],
            sim.ExclusionReason.CUDA_CROSS_PROCESS_IPC.value,
        )
        self.assertEqual(
            excluded["V2_Integration_CUDANoPeerGPUExpertBlobTransfer"]["reason"],
            sim.ExclusionReason.PHYSICAL_TOPOLOGY_NUMA_OR_NO_P2P.value,
        )
        self.assertEqual(
            excluded["V2_Integration_CUDA_TP4AllReduceReplay"]["reason"],
            sim.ExclusionReason.MULTI_GPU_ABOVE_SIM_LIMIT.value,
        )
        self.assertEqual(
            excluded["V2_Integration_CUDAServingWindowGroup_RequestsTogetherEqualTheirRunAlone"]["reason"],
            sim.ExclusionReason.CUDA_CONDITIONAL_OR_DEVICE_GRAPH_NODE.value,
        )
        self.assertEqual(
            excluded["V2_Integration_ContinuousBatchingCUDAQwen4Exp_DraftsEqualSingleTokens"]["reason"],
            sim.ExclusionReason.CUDA_CONDITIONAL_OR_DEVICE_GRAPH_NODE.value,
        )
        self.assertEqual(
            excluded["V2_Integration_CUDA_MappedFollowerMoEReplay"]["reason"],
            sim.ExclusionReason.CONCURRENT_HOST_DEVICE_SPINWAIT.value,
        )
        self.assertEqual(
            excluded["V2_Integration_CachedGraphReplayExecution_ROCm"]["reason"],
            sim.ExclusionReason.CONCURRENT_HOST_DEVICE_SPINWAIT.value,
        )
        self.assertEqual(
            excluded["V2_Integration_ROCm_NativeQuantised_GEMV"]["reason"],
            sim.ExclusionReason.ROCM_GFX906_UNSIMULATED.value,
        )
        self.assertEqual(
            excluded["V2_Integration_ROCmPeerPushCapturedReplay"]["reason"],
            sim.ExclusionReason.ROCM_MULTI_GPU_UNSIMULATED.value,
        )
        self.assertEqual(
            excluded["V2_Integration_MoEPipelineStageArrivalInbox_CUDA_ROCm"]["reason"],
            sim.ExclusionReason.MIXED_VENDOR_TOPOLOGY.value,
        )
        self.assertEqual(
            excluded["V2_Integration_Parity_Qwen4Exp_Production"]["reason"],
            sim.ExclusionReason.REQUIRES_REAL_MODEL_FILES.value,
        )

    def test_experimental_flag_admits_conditional_and_hostcall_suites(self) -> None:
        entries = sim.parse_ctest_inventory(self._sample_inventory())
        plan = sim.build_simulation_plan(entries, preflight_only=True, include_experimental=True)
        self.assertIn(
            "V2_Integration_ContinuousBatchingCUDAQwen4Exp_DraftsEqualSingleTokens",
            plan["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM86.value],
        )
        self.assertIn(
            "V2_Integration_CUDA_MappedFollowerMoEReplay",
            plan["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM86.value],
        )
        self.assertIn(
            "V2_Integration_CUDAServingWindowGroup_RequestsTogetherEqualTheirRunAlone",
            plan["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM90_2GPU.value],
        )

    def test_sharding_is_disjoint_and_complete(self) -> None:
        names = tuple(f"V2_Test_{i:02d}" for i in range(17))
        shards = [sim.partition_sorted(names, idx, 4) for idx in range(4)]
        reconstructed = [n for shard in shards for n in shard]
        self.assertEqual(sorted(reconstructed), sorted(names))
        self.assertEqual(len(reconstructed), len(set(reconstructed)))
        with self.assertRaises(ValueError):
            sim.partition_sorted(names, 4, 4)

    def test_pantheonsim_nccl_overlay_and_invocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shim = root / "shims"
            shim.mkdir()
            rocm_lib = root / "rocm-lib"
            rocm_lib.mkdir()
            libnccl = shim / "libnccl.so"
            libnccl.write_text("stub", encoding="utf-8")
            overlay = sim.stage_pantheonsim_nccl_overlay(shim, root / "overlay")
            self.assertTrue((overlay / "libllaminar_nccl.so").is_symlink())
            self.assertEqual((overlay / "libllaminar_nccl.so").resolve(), libnccl.resolve())

            entries = {e.name: e for e in sim.parse_ctest_inventory(self._sample_inventory())}
            entry = entries["V2_Integration_CUDA_DeepSeek4RetainedDecodeReplay"]
            cmd, env = sim.build_simulated_invocation(
                entry,
                sim.SimulatedLane.PANTHEONSIM_CUDA_SM90_2GPU,
                base_env={"LD_LIBRARY_PATH": "/usr/lib"},
                pantheonsim_shim_dir=shim,
                pantheonsim_overlay_dir=overlay,
                enable_race_detector=True,
                system_rocm_lib_dir=rocm_lib,
            )
            self.assertEqual(cmd[:7], ["vgpu", "run", "--gpu", "nvidia/h100", "--count", "2", "--preload"])
            self.assertIn("--race", cmd)
            self.assertIn("env", cmd)
            self.assertIn(f"LD_LIBRARY_PATH={rocm_lib}:{shim}:/usr/lib", cmd)
            self.assertEqual(env["VGPU_GPU"], "nvidia/h100")
            self.assertEqual(env["VGPU_DEVICE_COUNT"], "2")
            self.assertEqual(env["VGPU_SCHEDULER"], "adversarial")
            self.assertEqual(env["LLAMINAR_SKIP_ROCM_STARTUP"], "1")
            self.assertTrue(env["LD_LIBRARY_PATH"].startswith(str(overlay)))

    def test_rocjitsu_config_discovery_and_cli_vs_preload_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "rocjitsu"
            (prefix / "lib").mkdir(parents=True)
            (prefix / "bin").mkdir(parents=True)
            (prefix / "share" / "rocjitsu" / "configs").mkdir(parents=True)
            cfg = prefix / "share" / "rocjitsu" / "configs" / "gfx1100_rdna3_kmd.json"
            cfg.write_text("{}", encoding="utf-8")
            (prefix / "lib" / "librocjitsu.so").write_text("stub", encoding="utf-8")
            cli = prefix / "bin" / "rocjitsu"
            cli.write_text("#!/bin/sh\n", encoding="utf-8")

            resolved = sim.resolve_rocjitsu_config(prefix)
            self.assertEqual(resolved, cfg)

            entries = {e.name: e for e in sim.parse_ctest_inventory(self._sample_inventory())}
            entry = entries["V2_Integration_CanonicalRouteFold_ROCm"]
            cmd_cli, env_cli = sim.build_simulated_invocation(
                entry,
                sim.SimulatedLane.ROCJITSU_ROCM_GFX1100,
                base_env={},
                rocjitsu_prefix=prefix,
                rocjitsu_config=resolved,
                enable_race_detector=True,
                rocjitsu_launch_mode="cli",
            )
            self.assertEqual(cmd_cli[0], str(cli))
            self.assertIn("--plugin", cmd_cli)
            self.assertIn("race", cmd_cli)
            self.assertEqual(env_cli["HSA_ENABLE_SDMA"], "0")
            self.assertEqual(env_cli["LLAMINAR_SKIP_CUDA_STARTUP"], "1")

            runtime_dir = Path(tmp) / "rt"
            cmd_preload, env_preload = sim.build_simulated_invocation(
                entry,
                sim.SimulatedLane.ROCJITSU_ROCM_GFX1100,
                base_env={},
                rocjitsu_prefix=prefix,
                rocjitsu_config=resolved,
                rocjitsu_runtime_dir=runtime_dir,
                rocjitsu_launch_mode="ld-preload",
            )
            self.assertEqual(cmd_preload, list(entry.command))
            self.assertIn("librocjitsu.so", env_preload["LD_PRELOAD"])
            self.assertEqual(
                (runtime_dir / "config_path").read_text(encoding="utf-8").strip(),
                str(resolved),
            )

    def test_timeout_cap_omp_budget_and_staged_image_reuse(self) -> None:
        self.assertEqual(
            sim.compute_effective_timeout(120.0, timeout_scale=6.0, max_test_timeout=300.0),
            300.0,
        )
        self.assertEqual(
            sim.compute_effective_timeout(20.0, timeout_scale=6.0, max_test_timeout=300.0),
            120.0,
        )
        self.assertEqual(
            sim.compute_effective_timeout(2.0, timeout_scale=6.0, max_test_timeout=300.0),
            30.0,
        )
        self.assertEqual(
            sim.compute_effective_timeout(120.0, timeout_scale=6.0, max_test_timeout=0.0),
            720.0,
        )

        # OMP_NUM_THREADS capped when default_omp_threads is passed, without overriding explicit entry env
        entries = {e.name: e for e in sim.parse_ctest_inventory(self._sample_inventory())}
        entry = entries["V2_Integration_CUDA_Qwen4ExpRetainedGDNReplay"]
        _, env_capped = sim.build_simulated_invocation(
            entry,
            sim.SimulatedLane.PANTHEONSIM_CUDA_SM86,
            base_env={},
            default_omp_threads=2,
        )
        self.assertEqual(env_capped["OMP_NUM_THREADS"], "2")

        explicit_entry = sim.CTestEntry(
            name="V2_Integration_CUDA_ExplicitOMP",
            command=entry.command,
            labels=entry.labels,
            environment={"OMP_NUM_THREADS": "4"},
            working_directory=entry.working_directory,
            timeout=entry.timeout,
            requires_models=False,
        )
        _, env_explicit = sim.build_simulated_invocation(
            explicit_entry,
            sim.SimulatedLane.PANTHEONSIM_CUDA_SM86,
            base_env={},
            default_omp_threads=2,
        )
        self.assertEqual(env_explicit["OMP_NUM_THREADS"], "4")

        self.assertTrue(sim.can_reuse_staged_image_for_changed_paths([]))
        self.assertTrue(sim.can_reuse_staged_image_for_changed_paths([
            ".github/workflows/pr-gpu-simulated.yml",
            "scripts/ci/run_simulated_gpu_tests.py",
            "tests/v2/unit/scripts/test_simulated_gpu_ci.py",
            "docs/v2/projects/2026-12/cpu_ci_gpu_simulation.md",
        ]))
        self.assertFalse(sim.can_reuse_staged_image_for_changed_paths([
            "scripts/ci/run_simulated_gpu_tests.py",
            "src/v2/kernels/cuda/foo.cu",
        ]))
        self.assertFalse(sim.can_reuse_staged_image_for_changed_paths([
            "tests/v2/CMakeLists.txt",
        ]))

    def test_parallel_run_and_multi_shard_summarize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Fake `vgpu` wrapper that simply strips `vgpu run ... --` and executes the command
            fake_vgpu = root / "vgpu"
            fake_vgpu.write_text(
                "#!/usr/bin/env python3\n"
                "import os, subprocess, sys\n"
                "idx = sys.argv.index('--')\n"
                "raise SystemExit(subprocess.call(sys.argv[idx + 1:]))\n",
                encoding="utf-8",
            )
            fake_vgpu.chmod(0o755)

            inv = {
                "tests": [
                    _make_ctest_raw(
                        "V2_Integration_CUDA_ParallelPassA",
                        ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices1"],
                        command=[sys.executable, "-c", "print('ok A')"],
                        timeout=30.0,
                    ),
                    _make_ctest_raw(
                        "V2_Integration_CUDA_ParallelPassB",
                        ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices1"],
                        command=[sys.executable, "-c", "print('ok B')"],
                        timeout=30.0,
                    ),
                    _make_ctest_raw(
                        "V2_Integration_CUDA_ParallelFailC",
                        ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices1"],
                        command=[
                            sys.executable, "-c",
                            "import sys; sys.stdout.buffer.write(b'Expected: 1\\nActual: 2\\n\\xc4\\xff\\n' + b'Shutdown cleared 0\\n'*45); sys.exit(2)",
                        ],
                        timeout=30.0,
                    ),
                    _make_ctest_raw(
                        "V2_Integration_CUDA_ParallelSkipD",
                        ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices1"],
                        command=[sys.executable, "-c", "print('[  SKIPPED ] Test.Case')"],
                        timeout=30.0,
                    ),
                ]
            }
            for t in inv["tests"]:
                for p in t["properties"]:
                    if p["name"] == "WORKING_DIRECTORY":
                        p["value"] = str(root)
            inv_path = root / "ctest.json"
            inv_path.write_text(json.dumps(inv), encoding="utf-8")

            shard0 = root / "reports" / "shard0"
            shard1 = root / "reports" / "shard1"
            rc0 = sim.main([
                "run",
                "--inventory-json", str(inv_path),
                "--lane", sim.SimulatedLane.PANTHEONSIM_CUDA_SM86.value,
                "--shard-index", "0",
                "--shard-count", "2",
                "--jobs", "2",
                "--vgpu-bin", str(fake_vgpu),
                "--output", str(shard0),
            ])
            rc1 = sim.main([
                "run",
                "--inventory-json", str(inv_path),
                "--lane", sim.SimulatedLane.PANTHEONSIM_CUDA_SM86.value,
                "--shard-index", "1",
                "--shard-count", "2",
                "--jobs", "2",
                "--vgpu-bin", str(fake_vgpu),
                "--output", str(shard1),
            ])
            self.assertEqual(rc0, 1)
            self.assertEqual(rc1, 1)

            rep0 = json.loads((shard0 / "simulation-report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep0["schema"], 2)
            self.assertEqual(rep0["jobs"], 2)
            self.assertEqual(rep0["completed_count"], 2)
            self.assertIn("wall_duration_s", rep0)
            self.assertIn("latency_summary_s", rep0)

            summary_json = root / "summary.json"
            summary_md = root / "summary.md"
            rc_sum = sim.main([
                "summarize",
                "--reports-dir", str(root / "reports"),
                "--json-out", str(summary_json),
                "--markdown-out", str(summary_md),
            ])
            self.assertEqual(rc_sum, 0)
            summary = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["totals"]["executed_count"], 4)
            self.assertEqual(summary["totals"]["passed_count"], 2)
            self.assertEqual(summary["totals"]["failed_count"], 1)
            self.assertEqual(summary["totals"]["skipped_disallowed_count"], 1)
            lane_row = summary["lanes"][sim.SimulatedLane.PANTHEONSIM_CUDA_SM86.value]
            self.assertEqual(lane_row["shards_received"], 2)
            self.assertEqual(lane_row["shards_expected"], 2)
            md_text = summary_md.read_text(encoding="utf-8")
            self.assertIn("Simulated GPU Megakernel CI Summary", md_text)
            self.assertIn("V2_Integration_CUDA_ParallelFailC", md_text)
            self.assertIn("Expected: 1", md_text)
            self.assertIn("V2_Integration_CUDA_ParallelSkipD", md_text)

    def test_new_typed_exclusions_and_openmpi_defaults(self) -> None:
        inv = {
            "tests": [
                _make_ctest_raw(
                    "V2_Integration_ROCmRetainedM1Numerics",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "Devices1"],
                ),
                _make_ctest_raw(
                    "V2_Integration_ROCm_LocalHotParentFork_OwnedAllHit",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "Devices1"],
                ),
                _make_ctest_raw(
                    "V2_Integration_ROCmSelectedLMHeadMoEReplay_Q8_1",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "Devices1"],
                ),
                _make_ctest_raw(
                    "V2_Integration_CUDA_DeepSeekV4SelectorKeyImageReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "NativeISA-sm_90"],
                ),
                _make_ctest_raw(
                    "V2_Integration_MoEPipelineRequestLifecycle_CUDA1_CUDA1_DisabledMTP",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices2"],
                ),
                _make_ctest_raw(
                    "V2_Integration_ROCmGroupedWmmaMacroTimingReplay",
                    ["V2", "Integration", "ProductionTestPreflight", "ROCm", "Devices1"],
                ),
            ]
        }
        entries = sim.parse_ctest_inventory(inv)
        plan = sim.build_simulation_plan(entries, preflight_only=True)
        ex = plan["excluded"]
        self.assertEqual(ex["V2_Integration_ROCmRetainedM1Numerics"]["reason"], sim.ExclusionReason.ROCM_GFX906_UNSIMULATED.value)
        self.assertEqual(ex["V2_Integration_ROCm_LocalHotParentFork_OwnedAllHit"]["reason"], sim.ExclusionReason.ROCM_KERNEL_DRIVER_SYSFS_REQUIRED.value)
        self.assertEqual(ex["V2_Integration_ROCmSelectedLMHeadMoEReplay_Q8_1"]["reason"], sim.ExclusionReason.SIMULATOR_EMULATION_TIME_BUDGET.value)
        self.assertEqual(ex["V2_Integration_CUDA_DeepSeekV4SelectorKeyImageReplay"]["reason"], sim.ExclusionReason.SIMULATOR_EMULATION_TIME_BUDGET.value)
        self.assertEqual(ex["V2_Integration_MoEPipelineRequestLifecycle_CUDA1_CUDA1_DisabledMTP"]["reason"], sim.ExclusionReason.CUDA_CUSTOM_NCCL_PROTOCOL.value)
        self.assertEqual(ex["V2_Integration_ROCmGroupedWmmaMacroTimingReplay"]["reason"], sim.ExclusionReason.BENCHMARK_OR_PERF_TIMING.value)

        _, env = sim.build_simulated_invocation(
            entries[0],
            sim.SimulatedLane.PANTHEONSIM_CUDA_SM86,
            base_env={},
        )
        self.assertEqual(env["OMPI_MCA_hwloc_base_binding_policy"], "none")
        self.assertEqual(env["OMPI_MCA_hwloc_base_mem_bind_failure_action"], "silent")
        self.assertEqual(env["OMPI_MCA_rmaps_base_oversubscribe"], "1")

        # Validate version-pinned empirical exclusions manifest loads cleanly with valid typed reasons
        manifest = sim.load_empirical_exclusions()
        self.assertGreater(len(manifest), 100)
        self.assertIn("V2_Integration_CUDAIQ3SOriginalEquation", manifest)
        self.assertEqual(
            manifest["V2_Integration_CUDAIQ3SOriginalEquation"][0],
            sim.ExclusionReason.CUDA_COOPERATIVE_GRAPH_NODE_REFLECTION,
        )
        self.assertIn("V2_Integration_HIPSDMAEventPublication_Held1", manifest)
        self.assertEqual(
            manifest["V2_Integration_HIPSDMAEventPublication_Held1"][0],
            sim.ExclusionReason.ROCM_SDMA_UNSIMULATED,
        )
        self.assertTrue(sim.can_reuse_staged_image_for_changed_paths([
            "scripts/ci/simulated_gpu_exclusions.json",
        ]))
        manifest_entry = sim.parse_ctest_inventory({
            "tests": [
                _make_ctest_raw(
                    "V2_Integration_CUDAIQ3SOriginalEquation",
                    ["V2", "Integration", "ProductionTestPreflight", "CUDA", "Devices1"],
                ),
            ]
        })[0]
        self.assertEqual(
            sim.classify_test(manifest_entry, include_experimental=False).exclusion_reason,
            sim.ExclusionReason.CUDA_COOPERATIVE_GRAPH_NODE_REFLECTION,
        )
        self.assertEqual(
            sim.classify_test(manifest_entry, include_experimental=True).lane,
            sim.SimulatedLane.PANTHEONSIM_CUDA_SM86,
        )

    def test_cli_dry_run_and_workflow_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inv_path = root / "ctest.json"
            inv_path.write_text(json.dumps(self._sample_inventory()), encoding="utf-8")
            out_dir = root / "out"
            rc = sim.main([
                "run",
                "--inventory-json", str(inv_path),
                "--lane", sim.SimulatedLane.PANTHEONSIM_CUDA_SM90.value,
                "--output", str(out_dir),
                "--max-tests", "0",
                "--jobs", "2",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            report = json.loads((out_dir / "simulation-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["selected_count"], 1)
            self.assertEqual(report["failed_count"], 0)
            self.assertEqual(report["results"][0]["status"], "dry_run")

        workflow = (REPO_ROOT / ".github" / "workflows" / "pr-gpu-simulated.yml").read_text(encoding="utf-8")
        self.assertIn("pantheongpu/pantheonsim@4a6a9e506e3beceee2a76166680a41e812589184", workflow)
        self.assertIn("nvidia/rtx-a6000", workflow)
        self.assertIn("ROCm/rocm-systems.git", workflow)
        self.assertIn("runtimes/api-headers", workflow)
        self.assertIn("scripts/ci/run_simulated_gpu_tests.py", workflow)
        self.assertIn("scripts/ci/simulated_gpu_exclusions.json", workflow)
        self.assertIn("prepare-rocjitsu:", workflow)
        self.assertIn("summarize-results:", workflow)
        for idx in range(4):
            self.assertIn(f"id: sm86-{idx}", workflow)
        self.assertNotIn("id: sm86-4", workflow)
        self.assertIn("id: sm90-0", workflow)
        self.assertIn("id: sm90-2gpu-0", workflow)
        self.assertIn("shard_index: [0, 1, 2, 3, 4, 5, 6, 7]", workflow)
        runs_on_lines = [
            line.strip()
            for line in workflow.splitlines()
            if line.strip().startswith("runs-on:")
        ]
        self.assertEqual(len(runs_on_lines), 6)
        for line in runs_on_lines:
            self.assertEqual(line, "runs-on: ubuntu-24.04")


if __name__ == "__main__":
    unittest.main()
