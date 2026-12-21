#!/usr/bin/env python3
"""Unit & negative-control tests for scripts/check_rocm_mi50_safe_persistent_grid.py."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_rocm_mi50_safe_persistent_grid.py"


def _load_guard_module():
    spec = importlib.util.spec_from_file_location("check_rocm_mi50_safe_persistent_grid", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestROCmMI50SafePersistentGridGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = _load_guard_module()

    def test_repo_tree_passes_cleanly(self) -> None:
        violations = self.guard.scan_repo(REPO_ROOT)
        self.assertEqual(violations, [], f"Unexpected repo policy violations: {violations}")

    def test_detects_unprotected_standalone_rocm_persistent_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmGroupedVerifierBad.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "hipError_t prepareROCmGroupedVerifierBad(int device) {\n"
                "    int blocks_per_cu = 0;\n"
                "    hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, fn, 1024, 0);\n"
                "    const int cu_count = rocmHardwareMetadata().at(device).compute_units;\n"
                "    admission.grid = static_cast<unsigned>(cu_count * blocks_per_cu);\n"
                "    return hipSuccess;\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertEqual(len(violations), 1, violations)
            self.assertIn("ROCmGroupedVerifierBad.hip", violations[0])
            self.assertIn("rocmSafe1WGPerCUPersistentCUs", violations[0])

    def test_detects_missing_cwsr_bug_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmGroupedVerifierNoComment.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "hipError_t prepareROCmGroupedVerifierNoComment(int device) {\n"
                "    int blocks_per_cu = 0;\n"
                "    hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, fn, 1024, 0);\n"
                "    const auto &hw = rocmHardwareMetadata().at(device);\n"
                "    const int cus = (blocks_per_cu == 1) ? rocmSafe1WGPerCUPersistentCUs(hw) : hw.compute_units;\n"
                "    admission.grid_blocks = static_cast<unsigned>(cus * blocks_per_cu);\n"
                "    return hipSuccess;\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertEqual(len(violations), 1, violations)
            self.assertIn("without a comment referencing the Vega20/gfx906 CWSR", violations[0])

    def test_detects_hardcoded_60_grid_check_and_divisor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmGroupedVerifierHard60.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "// Vega20 gfx906 MI50 CWSR 59/60 deadlock guard.\n"
                "__device__ void badPartition(int bid, int n) {\n"
                "    int c0 = (bid * n) / 60;\n"
                "}\n"
                "hipError_t prepareROCmGroupedVerifierHard60(unsigned grid_blocks) {\n"
                "    if (grid_blocks != 60u) return hipErrorInvalidValue;\n"
                "    return hipSuccess;\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertEqual(len(violations), 2, violations)
            self.assertTrue(any("hardcoded `/ 60`" in v for v in violations), violations)
            self.assertTrue(any("hardcoded 60-CTA" in v for v in violations), violations)

    def test_detects_broken_native_cooperative_boundary_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "common" / "NativeCooperativeKernel.cuh"
            f.parent.mkdir(parents=True)
            f.write_text(
                "struct NativeCooperativeKernelBoundary {\n"
                "    static void prepare() { /* no MI50 guard */ }\n"
                "};\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertGreaterEqual(len(violations), 1, violations)
            self.assertTrue(any("NativeCooperativeKernel.cuh" in v for v in violations), violations)

    def test_detects_missing_coresidency_reservation_in_retained_prefill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmRetainedPrefillNoCores.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "hipError_t prepareROCmRetainedPrefillNoCores(int device) {\n"
                "    int blocks_per_cu = 0;\n"
                "    hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, fn, 1024, 0);\n"
                "    const auto &hw = rocmHardwareMetadata().at(device);\n"
                "    // Vega20 (gfx906 MI50) CWSR 59/60 SE-saturation deadlock guard.\n"
                "    const int cus = (blocks_per_cu == 1) ? rocmSafe1WGPerCUPersistentCUs(hw) : hw.compute_units;\n"
                "    admission.grid = static_cast<unsigned>(cus * blocks_per_cu);\n"
                "    return hipSuccess;\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertEqual(len(violations), 1, violations)
            self.assertIn("ROCmRetainedPrefillNoCores.hip", violations[0])
            self.assertIn("reserve co-residency CUs", violations[0])

    def test_accepts_properly_guarded_and_documented_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmRetainedPrefillGood.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "hipError_t prepareROCmRetainedPrefillGood(int device, bool reserve_coresidency) {\n"
                "    int blocks_per_cu = 0;\n"
                "    hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, fn, 1024, 0);\n"
                "    const auto &hw = rocmHardwareMetadata().at(device);\n"
                "    // Vega20 (gfx906 MI50) CWSR 59/60 SE-saturation deadlock guard.\n"
                "    const int safe_cus = (blocks_per_cu == 1) ? rocmSafe1WGPerCUPersistentCUs(hw) : hw.compute_units;\n"
                "    const int reserved_cus = (reserve_coresidency && hw.compute_units > 8) ? 6 : 0;\n"
                "    const int usable_cus = std::min(safe_cus, hw.compute_units - reserved_cus);\n"
                "    admission.grid = static_cast<unsigned>(usable_cus * blocks_per_cu);\n"
                "    return hipSuccess;\n"
                "}\n",
                encoding="utf-8",
            )
            self.assertEqual(self.guard.scan_repo(root), [])


if __name__ == "__main__":
    unittest.main()
