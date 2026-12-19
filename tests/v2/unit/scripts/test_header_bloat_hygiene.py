#!/usr/bin/env python3
"""Static regression tests guarding header-bloat hygiene and C++20 aggregate contracts.

Locks in the transitive-include boundaries established across Llaminar's
highest-fan-out headers so heavy stdlib, SIMD, or policy headers do not
silently creep back into hundreds of translation units.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"][^>"]+[>"])')


def direct_includes(path: Path) -> set[str]:
    includes: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = INCLUDE_RE.match(line)
        if m:
            includes.add(m.group(1))
    return includes


def check_forbidden_includes(path: Path, forbidden: set[str]) -> list[str]:
    present = direct_includes(path)
    violations: list[str] = []
    for inc in sorted(present):
        for bad in sorted(forbidden):
            if inc == bad or bad.strip('"<>') in inc:
                violations.append(f"{path.name} must not include {inc} (matched forbidden {bad})")
    return violations


class TestHeaderBloatHygiene(unittest.TestCase):
    def test_logger_header_is_lean(self) -> None:
        header = REPO_ROOT / "src" / "v2" / "utils" / "Logger.h"
        forbidden = {
            '"DebugEnv.h"',
            "<chrono>",
            "<filesystem>",
            "<iostream>",
            "<fstream>",
            "<deque>",
            "<mutex>",
        }
        self.assertEqual(check_forbidden_includes(header, forbidden), [])

    def test_debug_env_header_excludes_rebalance_policy_and_parser_stdlib(self) -> None:
        header = REPO_ROOT / "src" / "v2" / "utils" / "DebugEnv.h"
        forbidden = {
            "DeviceMoERebalancePolicyShared.h",
            "<sstream>",
            "<algorithm>",
            "<cstdlib>",
            "<cctype>",
            "<cstring>",
            "<stdexcept>",
        }
        self.assertEqual(check_forbidden_includes(header, forbidden), [])
        line_count = len(header.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(
            line_count,
            2200,
            f"DebugEnv.h grew to {line_count} lines; keep parsing/reload logic in DebugEnv.cpp",
        )

    def test_runtime_config_header_excludes_heavy_transitives(self) -> None:
        header = REPO_ROOT / "src" / "v2" / "execution" / "config" / "RuntimeConfig.h"
        forbidden = {
            "DeviceMoERebalancePolicyShared.h",
            "DebugEnv.h",
            "Logger.h",
            "CPUFeatures.h",
            "<filesystem>",
            "<sstream>",
        }
        self.assertEqual(check_forbidden_includes(header, forbidden), [])

    def test_cpu_packed_weights_header_isolates_x86_simd(self) -> None:
        header = REPO_ROOT / "src" / "v2" / "kernels" / "cpu" / "gemm" / "CPUNativeQuantisedPackedWeights.h"
        forbidden = {
            "<immintrin.h>",
            "CPUNativeQuantisedMultiScaleKernels.h",
            "SIMDHelpers.h",
            "IQQuantTables.h",
        }
        self.assertEqual(check_forbidden_includes(header, forbidden), [])

    def test_coherence_audit_log_and_tensor_classes_exclude_chrono_and_iostream(self) -> None:
        audit = REPO_ROOT / "src" / "v2" / "tensors" / "CoherenceAuditLog.h"
        tensors = REPO_ROOT / "src" / "v2" / "tensors" / "TensorClasses.h"
        self.assertEqual(check_forbidden_includes(audit, {"<chrono>", "<iostream>", "<thread>"}), [])
        self.assertEqual(check_forbidden_includes(tensors, {"<chrono>", "<iostream>"}), [])

    def test_rebalance_defaults_leaf_header_stays_lightweight(self) -> None:
        defaults = REPO_ROOT / "src" / "v2" / "execution" / "moe" / "DeviceMoERebalanceDefaults.h"
        self.assertTrue(defaults.is_file(), "DeviceMoERebalanceDefaults.h must exist")
        line_count = len(defaults.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(line_count, 120, f"DeviceMoERebalanceDefaults.h grew to {line_count} lines")

    def test_native_partition_plan_reporter_stays_core_free(self) -> None:
        reporter = REPO_ROOT / "src" / "v2" / "kernels" / "cpu" / "gemm" / "CPUNativeOrderedPartitionPlan.cpp"
        forbidden = {"Logger.h", "Assertions.h", "<iostream>", "<sstream>"}
        self.assertEqual(check_forbidden_includes(reporter, forbidden), [])

    def test_negative_control_detects_forbidden_include(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "BadHeader.h"
            bad.write_text('#pragma once\n#include <chrono>\n#include "DeviceMoERebalancePolicyShared.h"\n')
            violations = check_forbidden_includes(bad, {"<chrono>", "DeviceMoERebalancePolicyShared.h"})
            self.assertEqual(len(violations), 2)


if __name__ == "__main__":
    unittest.main()
