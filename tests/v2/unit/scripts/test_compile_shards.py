#!/usr/bin/env python3
## @file test_compile_shards.py
#  @brief Unit tests for CI compile-shard LPT balancing, ccache delta export/merge, and workflow parity.
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/ci"))

import build_compile_shard as shard_mod
import merge_ccache_shards as merge_mod
import run_compile_shard as driver_mod
import toolchain_cache


class CompileShardTests(unittest.TestCase):
    def test_classify_object_target_excludes_device_link_and_non_objects(self):
        self.assertEqual(shard_mod.classify_object_target("CMakeFiles/cuda_backend.dir/foo.cu.o"), "cuda")
        self.assertEqual(shard_mod.classify_object_target("CMakeFiles/rocm_backend.dir/bar.hip.o"), "rocm")
        self.assertEqual(shard_mod.classify_object_target("CMakeFiles/llaminar2_core.dir/a.cpp.o"), "cpp")
        self.assertEqual(shard_mod.classify_object_target("_deps/pcre2-build/src/p.c.o"), "cpp")
        self.assertEqual(shard_mod.classify_object_target("a.cc.o"), "cpp")
        self.assertEqual(shard_mod.classify_object_target("b.cxx.o"), "cpp")
        # Link artifacts must never enter any compile shard.
        self.assertIsNone(shard_mod.classify_object_target("CMakeFiles/cuda_backend.dir/cmake_device_link.o"))
        self.assertIsNone(shard_mod.classify_object_target("libcuda_backend.a"))
        self.assertIsNone(shard_mod.classify_object_target("src/v2/foo.cu"))

    def test_lpt_partition_is_complete_disjoint_deterministic_and_balanced(self):
        targets = [f"obj_{i:02d}.cu.o" for i in range(16)]
        weights = {f"obj_{i:02d}.cu.o": (1000 if i < 4 else 100) for i in range(16)}
        shards_a = shard_mod.partition_targets_lpt(targets, 4, weights=weights)
        shards_b = shard_mod.partition_targets_lpt(list(reversed(targets)), 4, weights=weights)
        self.assertEqual(shards_a, shards_b)
        flat = [item for bucket in shards_a for item in bucket]
        self.assertEqual(sorted(flat), sorted(targets))
        self.assertEqual(len(flat), len(set(flat)))
        # Every shard gets exactly one heavy megakernel TU (1000) + three light TUs (300).
        loads = [sum(weights[t] for t in bucket) for bucket in shards_a]
        self.assertEqual(loads, [1300, 1300, 1300, 1300])

    def test_select_delta_and_export_filters_lru_hits_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            ccache = Path(tmp) / "ccache"
            (ccache / "a/b").mkdir(parents=True)
            (ccache / "llaminar-guard-receipts/v1/hip-inputs/ab").mkdir(parents=True)
            (ccache / "tmp").mkdir(parents=True)

            # Pre-existing result blob, ccache manifest, and HIP device-input manifest.
            old_r = ccache / "a/b/existingR"
            old_m = ccache / "a/b/existingM"
            old_hip_manifest = ccache / "llaminar-guard-receipts/v1/hip-inputs/ab/deadbeef.json"
            old_r.write_bytes(b"old-result-payload")
            old_m.write_bytes(b"old-manifest")
            old_hip_manifest.write_bytes(b'{"v":512}\n')
            (ccache / "a/stats").write_text("0 0\n", encoding="utf-8")
            (ccache / "ccache.conf").write_text("max_size = 5G\n", encoding="utf-8")

            before = shard_mod.snapshot_ccache_files(ccache)
            self.assertIn("a/b/existingR", before)
            self.assertIn("a/b/existingM", before)
            self.assertNotIn("a/stats", before)
            self.assertNotIn("ccache.conf", before)

            # Simulate: LRU mtime bump on existingR (must NOT be re-exported),
            # header change appending to existingM (MUST be exported),
            # same-size mtime update to hip-inputs manifest (MUST be exported),
            # brand-new result blob + guard receipt (MUST be exported),
            # and transient tmp/stats files (must NOT be exported).
            os.utime(old_r, ns=(before["a/b/existingR"][1] + 5_000_000_000,) * 2)
            old_m.write_bytes(b"old-manifest+new-entry")
            old_hip_manifest.write_bytes(b'{"v":256}\n')
            os.utime(
                old_hip_manifest,
                ns=(before["llaminar-guard-receipts/v1/hip-inputs/ab/deadbeef.json"][1] + 5_000_000_000,) * 2,
            )
            (ccache / "a/b/newblobR").write_bytes(b"new-compiled-object")
            (ccache / "llaminar-guard-receipts/v1/deadbeef.json").write_text('{"ok":true}\n', encoding="utf-8")
            (ccache / "tmp/scratch").write_bytes(b"ignore")
            (ccache / "a/stats").write_text("1 1\n", encoding="utf-8")

            tar_path = Path(tmp) / "ccache-delta.tar"
            count, receipts, size = shard_mod.export_ccache_delta(ccache, before, tar_path)
            self.assertEqual(count, 4)
            self.assertEqual(receipts, 2)
            self.assertGreater(size, 0)
            with tarfile.open(tar_path, "r") as archive:
                names = sorted(m.name for m in archive.getmembers())
            self.assertEqual(names, [
                "a/b/existingM",
                "a/b/newblobR",
                "llaminar-guard-receipts/v1/deadbeef.json",
                "llaminar-guard-receipts/v1/hip-inputs/ab/deadbeef.json",
            ])

    def _write_shard_bundle(self, directory: Path, cpu_isa: str, tree: str, kind: str, idx: int, cnt: int, files: dict[str, bytes]):
        directory.mkdir(parents=True, exist_ok=True)
        tar_path = directory / "ccache-delta.tar"
        with tarfile.open(tar_path, "w") as archive:
            for name, payload in files.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        receipt = {
            "schema": 1,
            "cpu_isa": cpu_isa,
            "source_tree": tree,
            "kind": kind,
            "shard_index": idx,
            "shard_count": cnt,
            "target_count": 10,
            "total_kind_targets": 10 * cnt,
            "new_ccache_files": len(files),
            "new_guard_receipts": sum(1 for k in files if k.startswith("llaminar-guard-receipts/")),
            "delta_bytes": tar_path.stat().st_size,
            "elapsed_seconds": 1.2,
        }
        (directory / "shard-receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    def test_merge_ccache_shards_round_trip_and_fail_closed_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = root / "shards"
            merged = root / "merged-ccache"
            tree = "a" * 40
            self._write_shard_bundle(
                shards / "master-shard-AVX512-cuda-0", "AVX512", tree, "cuda", 0, 2,
                {"0/1/aaaR": b"cuda0", "llaminar-guard-receipts/v1/111.json": b"{}"},
            )
            self._write_shard_bundle(
                shards / "master-shard-AVX512-cuda-1", "AVX512", tree, "cuda", 1, 2,
                {"0/2/bbbR": b"cuda1", "llaminar-guard-receipts/v1/222.json": b"{}"},
            )
            self._write_shard_bundle(
                shards / "master-shard-AVX512-cpp-0", "AVX512", tree, "cpp", 0, 1,
                {"f/0/cccR": b"cpp0"},
            )

            # Missing shard must fail closed before any merge.
            with self.assertRaisesRegex(ValueError, "missing expected compile shards"):
                merge_mod.merge_shards(shards, merged, "AVX512", tree, "cuda:2,rocm:1,cpp:1")

            summary = merge_mod.merge_shards(
                shards, merged, "AVX512", tree, "cuda:2,cpp:1", cleanup=True
            )
            self.assertEqual(summary["shards_merged"], 3)
            self.assertEqual(summary["merged_ccache_files"], 5)
            self.assertEqual(summary["merged_guard_receipts"], 2)
            self.assertEqual((merged / "0/1/aaaR").read_bytes(), b"cuda0")
            self.assertEqual((merged / "0/2/bbbR").read_bytes(), b"cuda1")
            self.assertEqual((merged / "f/0/cccR").read_bytes(), b"cpp0")
            self.assertFalse((shards / "master-shard-AVX512-cpp-0/ccache-delta.tar").exists())

            # Missing ccache-delta.tar after cleanup must also fail closed.
            with self.assertRaisesRegex(ValueError, "missing ccache-delta.tar"):
                merge_mod.merge_shards(shards, merged, "AVX512", tree, "cuda:2,cpp:1")

            # Mismatched ISA must fail closed.
            bad_isa = root / "bad-isa"
            self._write_shard_bundle(bad_isa / "s0", "AVX2", tree, "cpp", 0, 1, {"a/b/cR": b"x"})
            with self.assertRaisesRegex(ValueError, "ISA mismatch"):
                merge_mod.merge_shards(bad_isa, merged, "AVX512", tree, "cpp:1")

            # Path traversal tar member must fail closed.
            evil = root / "evil"
            self._write_shard_bundle(evil / "s0", "AVX512", tree, "cpp", 0, 1, {"../escape": b"x"})
            with self.assertRaisesRegex(ValueError, "disallowed path"):
                merge_mod.merge_shards(evil, merged, "AVX512", tree, "cpp:1")

            # Disallowed stats file in tar must fail closed.
            stats_dir = root / "bad-stats"
            self._write_shard_bundle(stats_dir / "s0", "AVX512", tree, "cpp", 0, 1, {"0/stats": b"1"})
            with self.assertRaisesRegex(ValueError, "disallowed path"):
                merge_mod.merge_shards(stats_dir, merged, "AVX512", tree, "cpp:1")

    def test_run_compile_shard_command_and_dockerfile_parity_do_not_touch_toolchain_inputs(self):
        # None of the sharding helpers belong to toolchain_cache.INPUTS, so adding
        # or editing sharding never invalidates the cached OCI toolchains.
        for rel in (
            "scripts/ci/Dockerfile.shard",
            "scripts/ci/build_compile_shard.py",
            "scripts/ci/run_compile_shard.py",
            "scripts/ci/merge_ccache_shards.py",
        ):
            self.assertTrue((ROOT / rel).is_file(), rel)
            for inp in toolchain_cache.INPUTS:
                self.assertFalse(rel == inp or rel.startswith(inp + "/"), (rel, inp))

        # Dockerfile.shard COPY roots must match root Dockerfile's builder COPY roots.
        root_df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        shard_df = (ROOT / "scripts/ci/Dockerfile.shard").read_text(encoding="utf-8")
        for copy_line in (
            "COPY src ./src",
            "COPY tests ./tests",
            "COPY CMakeLists.txt ./CMakeLists.txt",
            "COPY cmake ./cmake",
            "COPY external/vendor ./external/vendor",
            "COPY scripts ./scripts",
            "COPY benchmarks/production ./benchmarks/production",
        ):
            self.assertIn(copy_line, root_df)
            self.assertIn(copy_line, shard_df)

        args = driver_mod.parse_args([
            "--cpu-isa", "NEON",
            "--platform", "linux/arm64",
            "--cuda-archs", "121",
            "--enable-cuda", "ON",
            "--enable-rocm", "OFF",
            "--build-jobs", "2",
            "--kind", "cuda",
            "--shard-index", "1",
            "--shard-count", "2",
            "--output", "/tmp/out",
        ])
        cmd = driver_mod.build_command(args, "b" * 40, ["--build-context", "toolchain=oci-layout:///tmp/t"], "nonce1")
        self.assertIn("--platform", cmd)
        self.assertIn("linux/arm64", cmd)
        self.assertIn("LLAMINAR_CUDA_ARCHS=121", cmd)
        self.assertIn("LLAMINAR_ENABLE_ROCM=OFF", cmd)
        self.assertIn("LLAMINAR_BUILD_JOBS=2", cmd)
        self.assertIn("LLAMINAR_SHARD_KIND=cuda", cmd)
        self.assertIn("LLAMINAR_SHARD_INDEX=1", cmd)
        self.assertIn("LLAMINAR_SHARD_COUNT=2", cmd)

    def test_cmake_jinja_template_target_is_decoupled_from_gpu_backends(self):
        cmake_txt = (ROOT / "src/v2/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('add_custom_target(llaminar2_jinja_templates DEPENDS "${QWEN35_JINJA_HDR}")', cmake_txt)
        self.assertIn("add_dependencies(llaminar2_core llaminar2_jinja_templates)", cmake_txt)
        self.assertNotIn('target_sources(llaminar2_core PRIVATE "${QWEN35_JINJA_HDR}")', cmake_txt)

    def test_integration_plus_release_shard_command_and_configure_flags(self):
        args = driver_mod.parse_args([
            "--cpu-isa", "AVX512",
            "--build-type", "Integration+Release",
            "--cmake-targets", "v2_unit_gate v2_production_test_preflight_gate",
            "--kind", "rocm",
            "--shard-index", "2",
            "--shard-count", "3",
            "--output", "/tmp/out",
        ])
        cmd = driver_mod.build_command(args, "c" * 40, ["--build-context", "toolchain=oci-layout:///tmp/t"], "nonce2")
        self.assertIn("LLAMINAR_BUILD_TYPE=Integration+Release", cmd)
        self.assertIn("LLAMINAR_BUILD_DIR=build_v2_integration", cmd)
        self.assertIn("LLAMINAR_CMAKE_TARGETS=v2_unit_gate v2_production_test_preflight_gate", cmd)

        shard_df = (ROOT / "scripts/ci/Dockerfile.shard").read_text(encoding="utf-8")
        self.assertIn("Integration:ON|Integration+Release:ON) bash /tmp/install-rocm-test-deps.sh", shard_df)

        captured_cmds: list[list[str]] = []
        from unittest.mock import patch

        def fake_check_output(cmd, **kwargs):
            if cmd[0] == "bash":
                return "gfx906;gfx1100"
            return "/usr/local/bin/ninja"

        def fake_run(cmd, **kwargs):
            captured_cmds.append(cmd)

        ns = shard_mod.parse_args([
            "--build-dir", "build_v2_integration",
            "--source-dir", "src/v2",
            "--build-type", "Integration",
            "--cpu-isa", "AVX2",
            "--enable-cuda", "ON",
            "--enable-rocm", "ON",
            "--kind", "cpp",
            "--shard-index", "0",
            "--shard-count", "4",
            "--export-dir", "/tmp/export",
        ])
        with patch.object(shard_mod.subprocess, "check_output", side_effect=fake_check_output), \
             patch.object(shard_mod.subprocess, "run", side_effect=fake_run):
            shard_mod.configure_release_build(ns, build_type="Integration", build_dir="build_v2_integration")
            shard_mod.configure_release_build(ns, build_type="Release", build_dir="build_v2_release")
        integ_cmd, rel_cmd = captured_cmds
        self.assertIn("-DCMAKE_BUILD_TYPE=Integration", integ_cmd)
        self.assertIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", integ_cmd)
        self.assertNotIn("-DLLAMINAR_BUILD_TESTS=OFF", integ_cmd)
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", rel_cmd)
        self.assertNotIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", rel_cmd)
        self.assertIn("-DLLAMINAR_BUILD_TESTS=OFF", rel_cmd)

    def test_filter_isolated_targets_defers_cross_backend_integration_tests_for_all_kinds(self):
        from unittest.mock import patch

        inputs_by_probe = {
            "CMakeFiles/cuda_backend.dir/k.cu.o": "src/k.cu\n",
            "tests/CMakeFiles/v2_test_cuda_e2e.dir/t.cu.o": (
                "tests/t.cu\nCMakeFiles/rocm_backend.dir/r.hip.o\nCMakeFiles/cuda_backend.dir/cmake_device_link.o\n"
            ),
            "CMakeFiles/rocm_backend.dir/r.hip.o": "src/r.hip\n",
            "tests/CMakeFiles/v2_test_rocm_e2e.dir/t.hip.o": (
                "tests/t.hip\nCMakeFiles/cuda_backend.dir/k.cu.o\n"
            ),
            "CMakeFiles/llaminar2_core.dir/a.cpp.o": "src/a.cpp\n",
            "CMakeFiles/llaminar2.dir/main.cpp.o": "src/main.cpp\nCMakeFiles/cuda_backend.dir/k.cu.o\n",
        }
        with patch.object(shard_mod.subprocess, "check_output", side_effect=lambda cmd, **_: inputs_by_probe[cmd[-1]]):
            kept_cu, skip_cu = shard_mod.filter_isolated_targets(
                Path("/unused"), "cuda",
                ["CMakeFiles/cuda_backend.dir/k.cu.o", "tests/CMakeFiles/v2_test_cuda_e2e.dir/t.cu.o"],
            )
            kept_hip, skip_hip = shard_mod.filter_isolated_targets(
                Path("/unused"), "rocm",
                ["CMakeFiles/rocm_backend.dir/r.hip.o", "tests/CMakeFiles/v2_test_rocm_e2e.dir/t.hip.o"],
            )
            kept_cpp, skip_cpp = shard_mod.filter_isolated_targets(
                Path("/unused"), "cpp",
                ["CMakeFiles/llaminar2_core.dir/a.cpp.o", "CMakeFiles/llaminar2.dir/main.cpp.o"],
            )
        self.assertEqual(kept_cu, ["CMakeFiles/cuda_backend.dir/k.cu.o"])
        self.assertEqual(skip_cu, ["tests/CMakeFiles/v2_test_cuda_e2e.dir/t.cu.o"])
        self.assertEqual(kept_hip, ["CMakeFiles/rocm_backend.dir/r.hip.o"])
        self.assertEqual(skip_hip, ["tests/CMakeFiles/v2_test_rocm_e2e.dir/t.hip.o"])
        self.assertEqual(kept_cpp, ["CMakeFiles/llaminar2_core.dir/a.cpp.o"])
        self.assertEqual(skip_cpp, ["CMakeFiles/llaminar2.dir/main.cpp.o"])

    def test_filter_isolated_targets_defers_cpu_only_core_dependents(self):
        from unittest.mock import patch

        inputs_by_probe = {
            "CMakeFiles/llaminar2_core.dir/a.cpp.o": "src/a.cpp\n",
            "CMakeFiles/llaminar2.dir/Main.cpp.o": (
                "src/Main.cpp\nlibllaminar2_core.so\nCMakeFiles/llaminar2_core.dir/a.cpp.o\n"
            ),
            "tests/v2/CMakeFiles/v2_test_amx.dir/t.cpp.o": (
                "tests/t.cpp\nCMakeFiles/llaminar2_core.dir/a.cpp.o\n"
            ),
        }
        with patch.object(shard_mod.subprocess, "check_output", side_effect=lambda cmd, **_: inputs_by_probe[cmd[-1]]):
            kept, skipped = shard_mod.filter_isolated_targets(
                Path("/unused"),
                "cpp",
                [
                    "CMakeFiles/llaminar2_core.dir/a.cpp.o",
                    "CMakeFiles/llaminar2.dir/Main.cpp.o",
                    "tests/v2/CMakeFiles/v2_test_amx.dir/t.cpp.o",
                ],
            )
        self.assertEqual(kept, ["CMakeFiles/llaminar2_core.dir/a.cpp.o"])
        self.assertEqual(
            skipped,
            [
                "CMakeFiles/llaminar2.dir/Main.cpp.o",
                "tests/v2/CMakeFiles/v2_test_amx.dir/t.cpp.o",
            ],
        )
        with patch.object(
            shard_mod.subprocess,
            "check_output",
            return_value="src/Main.cpp\nlibllaminar2_core.so\n",
        ):
            with self.assertRaises(RuntimeError):
                shard_mod.verify_shard_isolation(
                    Path("/unused"), "cpp", ["CMakeFiles/llaminar2.dir/Main.cpp.o"]
                )

    def test_resolve_object_source_path_resolves_tests_subdir_and_parent_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            src_v2 = repo / "src/v2"
            (src_v2 / "core").mkdir(parents=True)
            (repo / "tests/v2/integration").mkdir(parents=True)
            hdr = src_v2 / "core/big_header.h"
            hdr.write_text("// " + ("x" * 4096) + "\n", encoding="utf-8")
            test_cpp = repo / "tests/v2/integration/Test__Heavy.cpp"
            test_cpp.write_text('#include "core/big_header.h"\nint main() { return 0; }\n', encoding="utf-8")

            target = "tests/v2/CMakeFiles/v2_test_heavy.dir/integration/Test__Heavy.cpp.o"
            resolved = shard_mod.resolve_object_source_path(target, src_v2, repo / "build_v2_integration")
            self.assertEqual(resolved, test_cpp.resolve())
            weights = shard_mod.estimate_target_weights([target], src_v2, repo / "build_v2_integration")
            self.assertGreater(weights[target], 4096)

            parent_target = "CMakeFiles/v2_test_heavy.dir/__/__/tests/v2/integration/Test__Heavy.cpp.o"
            self.assertEqual(
                shard_mod.resolve_object_source_path(parent_target, src_v2, repo / "build_v2_integration"),
                test_cpp.resolve(),
            )

    def test_measured_gpu_weights_profile_scales_unmeasured_targets_and_avoids_toolchain_inputs(self):
        weights_file = ROOT / "scripts/ci/compile_shard_weights.json"
        self.assertTrue(weights_file.is_file())
        for inp in toolchain_cache.INPUTS:
            self.assertFalse(
                "scripts/ci/compile_shard_weights.json" == inp
                or "scripts/ci/compile_shard_weights.json".startswith(inp + "/"),
                inp,
            )
        profile = shard_mod.load_measured_target_weights(weights_file)
        self.assertGreater(len(profile), 400)
        self.assertIn("CUDAFlashAttentionShard3_PVW1.cu.o", profile)
        self.assertIn("ROCmRetainedPrefillHCFFNShardFlexQ58.hip.o", profile)

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            src_v2 = repo / "src/v2"
            src_v2.mkdir(parents=True)
            (src_v2 / "heavy.cu").write_text("// " + ("x" * 1000) + "\n", encoding="utf-8")
            (src_v2 / "light.cu").write_text("// " + ("x" * 1000) + "\n", encoding="utf-8")
            (src_v2 / "brand_new.cu").write_text("// " + ("x" * 2000) + "\n", encoding="utf-8")

            targets = [
                "CMakeFiles/cuda_backend.dir/heavy.cu.o",
                "CMakeFiles/cuda_backend.dir/light.cu.o",
                "CMakeFiles/cuda_backend.dir/brand_new.cu.o",
            ]
            measured = {"heavy.cu.o": 2000, "light.cu.o": 100}
            w = shard_mod.estimate_target_weights(
                targets, src_v2, repo / "build", measured_weights=measured
            )
            self.assertEqual(w[targets[0]], 2000 * shard_mod.MEASURED_WEIGHT_SCALE)
            self.assertEqual(w[targets[1]], 100 * shard_mod.MEASURED_WEIGHT_SCALE)
            # Unmeasured TU must be projected onto the measured scale, not raw #include bytes.
            self.assertGreater(w[targets[2]], w[targets[1]])
            self.assertLess(w[targets[2]], w[targets[0]] * 2)

    def test_rocm_shard_configure_enables_dedicated_hip_pool_without_touching_other_kinds(self):
        from unittest.mock import patch

        captured: dict[str, list[str]] = {}
        for kind in ("rocm", "cuda", "cpp"):
            ns = shard_mod.parse_args([
                "--build-dir", "build_v2_integration",
                "--source-dir", "src/v2",
                "--build-type", "Integration",
                "--cpu-isa", "AVX2",
                "--enable-cuda", "ON",
                "--enable-rocm", "ON",
                "--kind", kind,
                "--shard-index", "0",
                "--shard-count", "4",
                "--export-dir", "/tmp/export",
            ])
            with patch.object(
                shard_mod.subprocess,
                "check_output",
                side_effect=lambda cmd, **_: "gfx906;gfx1100" if cmd[0] == "bash" else "/usr/local/bin/ninja",
            ), patch.object(shard_mod.subprocess, "run", side_effect=lambda cmd, **_: captured.__setitem__(kind, cmd)):
                shard_mod.configure_release_build(ns, build_type="Integration", build_dir="build_v2_integration")
        self.assertIn("-DLLAMINAR_COMPILE_SHARD_KIND=rocm", captured["rocm"])
        self.assertNotIn("-DLLAMINAR_COMPILE_SHARD_KIND=rocm", captured["cuda"])
        self.assertNotIn("-DLLAMINAR_COMPILE_SHARD_KIND=rocm", captured["cpp"])

    def test_gpu_trainer_verification_libs_are_isolated_from_cross_backend_core(self):
        cmake_txt = (ROOT / "tests/v2/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("add_library(v2_rocm_trainer_verification STATIC", cmake_txt)
        self.assertIn("add_library(v2_cuda_trainer_verification STATIC", cmake_txt)
        self.assertIn("target_link_libraries(v2_rocm_trainer_verification PRIVATE hip::host)", cmake_txt)
        self.assertIn("target_link_libraries(v2_cuda_trainer_verification PRIVATE CUDA::cudart)", cmake_txt)


if __name__ == "__main__":
    unittest.main()
