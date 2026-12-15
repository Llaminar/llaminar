#!/usr/bin/env python3
"""Unit & negative-control tests for scripts/check_general_compat_dispatch_warnings.py."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_general_compat_dispatch_warnings.py"


def _load_guard_module():
    spec = importlib.util.spec_from_file_location("check_general_compat_dispatch_warnings", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestGeneralCompatDispatchWarningsGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = _load_guard_module()

    def test_repo_tree_passes_cleanly(self) -> None:
        violations = self.guard.scan_repo(REPO_ROOT)
        self.assertEqual(violations, [], f"Unexpected repo policy violations: {violations}")

    def test_detects_silent_compat_fallthrough(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmSilentExample.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "hipError_t prepareROCmSilentExample() {\n"
                "    const void *fn = detail::getExampleShardGen();\n"
                "    return fn ? hipSuccess : hipErrorInvalidValue;\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertEqual(len(violations), 1)
            self.assertIn("missing", violations[0])
            self.assertIn("ROCmSilentExample.hip", violations[0])

    def test_detects_legacy_atomic_warn_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "cuda" / "qwen4exp" / "CUDALegacyWarn.cu"
            f.parent.mkdir(parents=True)
            f.write_text(
                "void prepareCUDALegacy() {\n"
                "    const void *fn = detail::lookupLegacyShardCompatEntry();\n"
                "    static std::atomic<bool> warned{false};\n"
                "    if (!warned.exchange(true)) {\n"
                "        llaminar2::kernels::warnGeneralCompatDispatch(\"Legacy\", \"CUDA:0\", \"cb=4\");\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertTrue(any("legacy process-global" in v for v in violations), violations)

    def test_detects_raw_compat_log_warn_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "src" / "v2" / "kernels" / "rocm" / "qwen4exp" / "ROCmRawWarn.hip"
            f.parent.mkdir(parents=True)
            f.write_text(
                "void prepareROCmRaw() {\n"
                "    const void *fn = detail::getFooShardGen();\n"
                "    LOG_WARN(\"[ROCmRaw] Slow compatibility-layer dispatch\");\n"
                "    llaminar2::kernels::warnGeneralCompatDispatch(\"ROCmRaw\", \"ROCm:0\", \"cb=4\");\n"
                "}\n",
                encoding="utf-8",
            )
            violations = self.guard.scan_repo(root)
            self.assertTrue(any("raw LOG_WARN" in v for v in violations), violations)

    def test_accepts_properly_wired_launcher_and_ignores_pure_shard_def(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "src" / "v2" / "kernels" / "cuda" / "qwen4exp" / "CUDACleanLauncher.cu"
            launcher.parent.mkdir(parents=True)
            launcher.write_text(
                "void prepareCUDAClean() {\n"
                "    const void *fn = detail::lookupCleanShardCompatEntry();\n"
                "    if (isCleanCompatCodebookMode(mode)) {\n"
                "        llaminar2::kernels::warnGeneralCompatDispatch(\"CUDAClean\", \"CUDA:0\", \"cb=4\");\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            shard_def = root / "src" / "v2" / "kernels" / "cuda" / "qwen4exp" / "CUDACleanShardCompat.cu"
            shard_def.write_text(
                "const void *lookupCleanShardCompatEntry() noexcept { return nullptr; }\n",
                encoding="utf-8",
            )
            self.assertEqual(self.guard.scan_repo(root), [])


if __name__ == "__main__":
    unittest.main()
