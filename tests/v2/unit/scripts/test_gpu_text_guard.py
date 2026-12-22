#!/usr/bin/env python3
"""Device-free unit and contract tests for GPU kernel .text bloat enforcement."""

import copy
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("gpu_text_guard", ROOT / "scripts/build/gpu_text_guard.py")
guard = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = guard
SPEC.loader.exec_module(guard)
BUDGETS_PATH = ROOT / "cmake/gpu_kernel_text_budgets.json"


def build_synthetic_elf64(
    sections: list[tuple[str, int, int, int]],
    *,
    endian: str = "<",
    use_xindex: bool = False,
) -> bytes:
    """Build a minimal valid ELF64 file with named sections and exact sh_size values."""
    shstr = bytearray(b"\x00")
    entries = [("", 0, 0, 0)] + list(sections) + [(".shstrtab", 3, 0, 0)]
    name_offsets: list[int] = []
    for name, _, _, _ in entries:
        if not name:
            name_offsets.append(0)
        else:
            name_offsets.append(len(shstr))
            shstr.extend(name.encode("utf-8") + b"\x00")
    shstr_offset = 64
    shstr_size = len(shstr)
    shoff = shstr_offset + shstr_size
    shnum = len(entries)
    shstrndx = shnum - 1

    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = 2  # ELFCLASS64
    e_ident[5] = 1 if endian == "<" else 2
    e_ident[6] = 1
    header = bytes(e_ident) + struct.pack(
        endian + "HHIQQQIHHHHHH",
        1,  # ET_REL
        62,  # EM_X86_64
        1,
        0,
        0,
        shoff,
        0,
        64,
        0,
        0,
        64,
        0 if use_xindex else shnum,
        guard.SHN_XINDEX if use_xindex else shstrndx,
    )
    shdrs = bytearray()
    for index, (name, stype, sflags, ssize) in enumerate(entries):
        if index == 0 and use_xindex:
            sec_offset, sec_size, sec_link = 0, shnum, shstrndx
        elif index == shstrndx:
            sec_offset, sec_size, sec_link = shstr_offset, shstr_size, 0
        else:
            sec_offset, sec_size, sec_link = 0, ssize, 0
        shdrs.extend(struct.pack(
            endian + "IIQQQQIIQQ",
            name_offsets[index],
            stype,
            sflags,
            0,
            sec_offset,
            sec_size,
            sec_link,
            0,
            1,
            0,
        ))
    return header + bytes(shstr) + bytes(shdrs)


def amdgpu_note(name: str = "kernel", private: int = 0) -> str:
    """Canonical AMDGPU metadata YAML with nested .args noise."""
    return (
        "---\n"
        "amdhsa.kernels:\n"
        "  - .args:\n"
        "      - .name: ignored_arg\n"
        f"    .name: {name}\n"
        f"    .private_segment_fixed_size: {private}\n"
        "amdhsa.version:\n"
        "  - 1\n"
        "  - 2\n"
        "...\n"
    )


def readobj_json(
    notes: list[str],
    functions: dict[str, int] | None = None,
    include_symbols: bool = True,
) -> str:
    """Build llvm-readobj --notes --symbols --elf-output-style=JSON payload."""
    obj: dict[str, object] = {
        "NoteSections": [
            {"NoteSection": {"Notes": [{"AMDGPU Metadata": note} for note in notes]}}
        ]
    }
    if include_symbols:
        obj["Symbols"] = [
            {
                "Symbol": {
                    "Name": {"Name": name},
                    "Type": {"Name": "Function"},
                    "Size": size,
                }
            }
            for name, size in (functions or {}).items()
        ]
    return json.dumps([obj])


class Elf64ParserTest(unittest.TestCase):
    """Pure-Python ELF64 section inspection handles LE, BE, extended tables and rejects corruption."""

    def test_parses_little_big_and_extended_elf64_sections(self):
        expected = [(".nv_fatbin", 1, 0, 128), (".text.hot_kernel", 1, 0x4, 49152)]
        for endian in ("<", ">"):
            for use_xindex in (False, True):
                with self.subTest(endian=endian, use_xindex=use_xindex):
                    raw = build_synthetic_elf64(expected, endian=endian, use_xindex=use_xindex)
                    parsed = guard.parse_elf64_sections(raw)
                    names = {name: (stype, sflags, ssize) for name, stype, sflags, ssize in parsed}
                    self.assertEqual(names[".text.hot_kernel"], (1, 0x4, 49152))
                    self.assertEqual(names[".nv_fatbin"], (1, 0, 128))

    def test_rejects_corrupt_or_non_elf64_files(self):
        valid = build_synthetic_elf64([(".text.k", 1, 0x4, 128)])
        for bad in (b"", b"not an elf", valid[:32], b"\x7fELF\x01" + valid[5:]):
            with self.subTest(length=len(bad)), self.assertRaises(guard.TextGuardError):
                guard.parse_elf64_sections(bad)


class RocmTextAuditTest(unittest.TestCase):
    """HIP code-object auditing extracts per-architecture kernel and device-helper text sizes."""

    def test_multi_arch_and_device_helper_text_and_private_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = Path(directory) / "kernel.hip.o"
            obj.write_bytes(build_synthetic_elf64([(".hip_fatbin", 1, 0, 64)]))
            tool_outputs = [
                "",
                "hip-amdgcn-amd-amdhsa--gfx906\nhip-amdgcn-amd-amdhsa--gfx1100\nhost-x86_64-\n",
                "",
                readobj_json(
                    [amdgpu_note("decode_kernel", private=64)],
                    {"decode_kernel": 36864, "heavy_helper": 81920},
                ),
                "",
                readobj_json(
                    ["---\namdhsa.kernels:  []\n...\n"],
                    {"__cxa_pure_virtual": 8},
                ),
            ]
            with patch.object(guard, "run_tool", side_effect=tool_outputs):
                metrics = guard.audit_rocm_object(obj, Path("/llvm"))
        self.assertEqual(metrics, [
            guard.KernelTextMetrics("gfx906", "decode_kernel", 36864, 64, True),
            guard.KernelTextMetrics("gfx906", "heavy_helper", 81920, 0, False),
            guard.KernelTextMetrics("gfx1100", "__cxa_pure_virtual", 8, 0, False),
        ])

    def test_host_only_hip_passes_and_relocatable_ir_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            host = Path(directory) / "host.hip.o"
            host.write_bytes(build_synthetic_elf64([(".text", 1, 0x4, 128)]))
            self.assertEqual(guard.audit_rocm_object(host, Path("/llvm")), [])

            ir = Path(directory) / "ir.hip.o"
            ir.write_bytes(build_synthetic_elf64([("__CLANG_OFFLOAD_BUNDLE__hip", 1, 0, 64)]))
            with self.assertRaisesRegex(guard.TextGuardError, "final device-link"):
                guard.audit_rocm_object(ir, Path("/llvm"))

    def test_missing_symbol_table_or_missing_kernel_symbol_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = Path(directory) / "bad.hip.o"
            obj.write_bytes(build_synthetic_elf64([(".hip_fatbin", 1, 0, 64)]))
            for label, payload in (
                ("missing_symbols", readobj_json([amdgpu_note("k")], include_symbols=False)),
                ("missing_kernel_sym", readobj_json([amdgpu_note("k")], {"other": 128})),
                ("zero_sized_kernel", readobj_json([amdgpu_note("k")], {"k": 0})),
            ):
                with self.subTest(label=label), patch.object(
                    guard,
                    "run_tool",
                    side_effect=["", "hipv4-amdgcn-amd-amdhsa--gfx906\n", "", payload],
                ), self.assertRaises(guard.TextGuardError):
                    guard.audit_rocm_object(obj, Path("/llvm"))


class CudaTextAuditTest(unittest.TestCase):
    """CUDA cubin auditing parses .text.<kernel> sections and optional STACK/LOCAL private bytes."""

    RESOURCE_USAGE = """
Fatbin ptx code:
================
arch = sm_86

Fatbin elf code:
================
arch = sm_86
code version = [1,8]
Resource usage:
 Common:
  GLOBAL:0
 Function _Z12clean_kernelPKfPf:
  REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:368
 Function _ZN9llaminar211anon_kernelEv:
  REG:48 STACK:16 SHARED:0 LOCAL:512 CONSTANT[0]:380
"""

    def test_cuda_cubin_text_and_private_bytes_for_relocatable_and_whole_program(self):
        with tempfile.TemporaryDirectory() as directory:
            for fatbin_sec in (".nv_fatbin", "__nv_relfatbin"):
                obj = Path(directory) / f"obj_{fatbin_sec}.cu.o"
                obj.write_bytes(build_synthetic_elf64([(fatbin_sec, 1, 0, 64)]))
                cubin_bytes = build_synthetic_elf64([
                    (".text._Z12clean_kernelPKfPf", 1, 0x4, 16384),
                    (".text.__nv_static_24__deadbeef_test_cu_1234___ZN9llaminar211anon_kernelEv", 1, 0x4, 65536),
                    (".nv.info", 0x70000000, 0, 256),
                ])

                def fake_run_tool(command, cwd=None):
                    if "--dump-resource-usage" in command:
                        return self.RESOURCE_USAGE
                    if "--extract-elf" in command:
                        (cwd / "sample.1.sm_86.cubin").write_bytes(cubin_bytes)
                        return "Extracting ELF file 1: sample.1.sm_86.cubin\n"
                    raise AssertionError(f"unexpected tool call: {command}")

                with self.subTest(fatbin_sec=fatbin_sec), \
                        patch.object(guard, "run_tool", side_effect=fake_run_tool):
                    metrics = guard.audit_cuda_object(obj, Path("/cuda/bin"), inspect_private=True)
                self.assertEqual(metrics, [
                    guard.KernelTextMetrics("sm_86", "_Z12clean_kernelPKfPf", 16384, 0, True),
                    guard.KernelTextMetrics(
                        "sm_86",
                        "__nv_static_24__deadbeef_test_cu_1234___ZN9llaminar211anon_kernelEv",
                        65536,
                        528,
                        True,
                    ),
                ])

    def test_host_only_cuda_passes_and_missing_cubin_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            host = Path(directory) / "host.cu.o"
            host.write_bytes(build_synthetic_elf64([(".text", 1, 0x4, 64)]))
            self.assertEqual(guard.audit_cuda_object(host, Path("/cuda/bin")), [])

            ptx_only = Path(directory) / "ptx.cu.o"
            ptx_only.write_bytes(build_synthetic_elf64([(".nv_fatbin", 1, 0, 64)]))
            with patch.object(guard, "run_tool", return_value=""), \
                    self.assertRaisesRegex(guard.TextGuardError, "no compiled cubin"):
                guard.audit_cuda_object(ptx_only, Path("/cuda/bin"))


class BudgetPolicyAndEnforcementTest(unittest.TestCase):
    """Code-owned budgets resolve deterministically and retire failed objects cleanly."""

    def test_production_budgets_json_is_valid_and_matches_expected_tiers(self):
        policy = guard.load_budget_policy(BUDGETS_PATH)
        shard_gen = guard.resolve_budget(
            policy, "hip", Path("src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardGen.hip")
        )
        self.assertEqual(shard_gen.max_text_bytes, 851968)
        self.assertFalse(shard_gen.forbid_private_memory)

        regular_hip = guard.resolve_budget(
            policy, "hip", Path("src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillQSAShardQ8.hip")
        )
        self.assertEqual(regular_hip.max_text_bytes, 524288)

        argmax = guard.resolve_budget(
            policy, "hip", Path("src/v2/kernels/rocm/ops/ROCmArgmaxKernels.hip")
        )
        self.assertEqual(argmax.max_text_bytes, 16384)
        self.assertTrue(argmax.forbid_private_memory)

        cuda_default = guard.resolve_budget(
            policy, "cuda", Path("src/v2/kernels/cuda/qwen4exp/CUDARetainedGDN.cu")
        )
        self.assertEqual(cuda_default.max_text_bytes, 524288)

    def test_rule_specificity_conflict_and_target_overrides(self):
        policy = {
            "schema": 1,
            "hip": {
                "warn_text_bytes": 32768,
                "default_max_text_bytes": 524288,
                "default_forbid_private_memory": False,
                "rules": [
                    {"pattern": "*Hot*.hip", "max_text_bytes": 65536},
                    {"pattern": "HotKernel.hip", "max_text_bytes": 32768},
                    {"pattern": "ops/HotKernel.hip", "max_text_bytes": 16384, "forbid_private_memory": True},
                ],
            },
            "cuda": {
                "warn_text_bytes": 131072,
                "default_max_text_bytes": 524288,
                "default_forbid_private_memory": False,
                "rules": [
                    {"pattern": "*A*.cu", "max_text_bytes": 65536},
                    {"pattern": "*B*.cu", "max_text_bytes": 32768},
                ],
            },
        }
        self.assertEqual(guard.resolve_budget(policy, "hip", Path("/repo/ops/HotKernel.hip")).max_text_bytes, 16384)
        self.assertEqual(guard.resolve_budget(policy, "hip", Path("/repo/other/HotKernel.hip")).max_text_bytes, 32768)
        self.assertEqual(guard.resolve_budget(policy, "hip", Path("/repo/other/HotShard.hip")).max_text_bytes, 65536)
        override = guard.resolve_budget(
            policy, "hip", Path("/repo/ops/HotKernel.hip"), max_override=4096, forbid_private_override=True
        )
        self.assertEqual(override.max_text_bytes, 4096)
        self.assertTrue(override.forbid_private_memory)
        with self.assertRaisesRegex(guard.TextGuardError, "ambiguous"):
            guard.resolve_budget(policy, "cuda", Path("AB.cu"))

    def test_advisory_violation_and_forbidden_private_memory(self):
        budget = guard.TextBudget(max_text_bytes=65536, warn_text_bytes=32768, forbid_private_memory=True)
        advisories = guard.audit_kernel_text(
            [guard.KernelTextMetrics("gfx906", "hot_k", 40960, 0)], budget
        )
        self.assertEqual(len(advisories), 1)
        self.assertIn("40.00 KB", advisories[0])

        with self.assertRaisesRegex(guard.TextGuardError, "exceeds limit 65536 B"):
            guard.audit_kernel_text([guard.KernelTextMetrics("gfx906", "bloated", 70000, 0)], budget)

        with self.assertRaisesRegex(guard.TextGuardError, "64 B private/local memory is forbidden"):
            guard.audit_kernel_text([guard.KernelTextMetrics("gfx906", "priv_k", 4096, 64)], budget)

    def test_main_retires_bloated_object_preserves_neighbor_and_skips_debug(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "bloated.hip.o"
            neighbor = root / "untouched.hip.o"
            neighbor.write_bytes(b"neighbor")
            inner_cmd = [
                sys.executable, str(ROOT / "scripts/build/gpu_spill_guard.py"),
                "--llvm-bin", "/llvm", "--config", "Release", "--policy-id", "spill", "--",
                "ccache", "clang++", "-o", str(output), "-x", "hip", "-c", "ROCmArgmaxKernels.hip",
            ]
            args = [
                "--language", "hip", "--tool-bin", "/llvm", "--config", "Release",
                "--policy-id", "text", "--budgets", str(BUDGETS_PATH), "--", *inner_cmd,
            ]
            # Fresh and repeated (cached) oversized object must both fail and unlink output.
            for attempt in range(2):
                output.write_bytes(b"bloated object")
                stderr = io.StringIO()
                with self.subTest(attempt=attempt), \
                        patch.object(guard.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                        patch.object(guard, "audit_rocm_object", return_value=[
                            guard.KernelTextMetrics("gfx906", "argmax_k", 32768, 0)
                        ]), \
                        patch.object(sys, "stderr", stderr):
                    self.assertEqual(guard.main(args), 1)
                self.assertFalse(output.exists())
                self.assertEqual(neighbor.read_bytes(), b"neighbor")
                self.assertIn("exceeds limit 16384 B", stderr.getvalue())

            # Debug must not enforce optimized .text ceilings.
            debug_args = copy.copy(args)
            debug_args[debug_args.index("Release")] = "Debug"
            output.write_bytes(b"debug object")
            with patch.object(guard.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                    patch.object(guard, "audit_rocm_object") as audit:
                self.assertEqual(guard.main(debug_args), 0)
                audit.assert_not_called()
            self.assertTrue(output.exists())

    def test_response_file_and_wrapped_spill_guard_argv_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            rsp = Path(directory) / "compile.rsp"
            rsp.write_text('-x cu -c "/path/to/CUDARetainedGDN.cu" -o "out with spaces.cu.o"')
            out, src = guard.output_and_source_paths(["ccache", "nvcc", f"@{rsp}"])
            self.assertEqual(out, Path("out with spaces.cu.o"))
            self.assertEqual(src, Path("/path/to/CUDARetainedGDN.cu"))

            wrapped = [
                "python3", "/repo/scripts/build/gpu_spill_guard.py", "--config", "Release", "--",
                "ccache", "clang++", "-o", "a.hip.o", "-x", "hip", "-c", "/repo/ROCmArgmaxKernels.hip",
            ]
            out2, src2 = guard.output_and_source_paths(wrapped)
            self.assertEqual(out2, Path("a.hip.o"))
            self.assertEqual(src2, Path("/repo/ROCmArgmaxKernels.hip"))


class ReceiptCacheAndSharedHipAuditTest(unittest.TestCase):
    """Content-addressed text receipts and single-pass HIP handoff skip duplicate inspection fail-closed."""

    def test_cuda_receipt_cache_replays_advisories_and_invalidates_on_budget_or_byte_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ccache_dir = root / "ccache"
            ccache_dir.mkdir()
            output = root / "megakernel_shard.cu.o"
            output.write_bytes(b"cuda-fatbin-v1")
            args = [
                "--language", "cuda", "--tool-bin", "/cuda/bin", "--config", "Release",
                "--policy-id", "text-p1", "--budgets", str(BUDGETS_PATH), "--",
                "ccache", "nvcc", "-o", str(output), "-c", "CUDARetainedPrefillHCFFNShard0.cu",
            ]
            advisory_metric = [guard.KernelTextMetrics("sm_86", "hot_k", 200000, 0, True)]
            with patch.dict(guard.os.environ, {"CCACHE_DIR": str(ccache_dir)}, clear=False):
                # First run: miss -> runs audit_cuda_object and stores receipt.
                stderr1 = io.StringIO()
                with patch.object(guard.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                        patch.object(guard, "audit_cuda_object", return_value=advisory_metric) as audit, \
                        patch.object(sys, "stderr", stderr1):
                    self.assertEqual(guard.main(args), 0)
                    audit.assert_called_once()
                self.assertIn("exceeds 128 KB L1I advisory", stderr1.getvalue())

                # Second run: identical bytes + policy + budget -> receipt hit, cuobjdump skipped.
                stderr2 = io.StringIO()
                with patch.object(guard.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                        patch.object(guard, "audit_cuda_object", side_effect=AssertionError("must not re-audit")) as audit, \
                        patch.object(sys, "stderr", stderr2):
                    self.assertEqual(guard.main(args), 0)
                    audit.assert_not_called()
                self.assertIn("exceeds 128 KB L1I advisory", stderr2.getvalue())

                # Stricter budget override -> receipt miss -> rejects bloated object and unlinks it.
                strict_args = [
                    "--language", "cuda", "--tool-bin", "/cuda/bin", "--config", "Release",
                    "--policy-id", "text-p1", "--budgets", str(BUDGETS_PATH),
                    "--max-kernel-text-bytes", "65536", "--",
                    "ccache", "nvcc", "-o", str(output), "-c", "CUDARetainedPrefillHCFFNShard0.cu",
                ]
                with patch.object(guard.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                        patch.object(guard, "audit_cuda_object", return_value=advisory_metric) as audit, \
                        patch.object(sys, "stderr", io.StringIO()):
                    self.assertEqual(guard.main(strict_args), 1)
                    audit.assert_called_once()
                self.assertFalse(output.exists())

    def test_hip_consumes_authentic_single_pass_handoff_and_rejects_mismatched_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "shard.hip.o"
            output.write_bytes(b"hip-shard-bytes")
            expected_sha = guard._file_sha256(output)
            inner_cmd = [
                sys.executable, str(ROOT / "scripts/build/gpu_spill_guard.py"),
                "--llvm-bin", "/llvm", "--config", "Release", "--policy-id", "spill", "--",
                "ccache", "clang++", "-o", str(output), "-x", "hip", "-c", "ROCmRetainedPrefillQSAShardQ8.hip",
            ]
            args = [
                "--language", "hip", "--tool-bin", "/llvm", "--config", "Release",
                "--policy-id", "text", "--budgets", str(BUDGETS_PATH), "--", *inner_cmd,
            ]

            def fake_inner_with_handoff(cmd, check=False, env=None):
                handoff = Path(env[guard.HIP_TEXT_AUDIT_OUT_ENV])
                handoff.write_text(json.dumps({
                    "schema": 1,
                    "output_sha256": expected_sha,
                    "tool_bin": "/llvm",
                    "metrics": [{"architecture": "gfx906", "name": "k", "text_bytes": 16384, "private_bytes": 0, "is_kernel": True}],
                }), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            with patch.dict(guard.os.environ, {"LLAMINAR_DISABLE_GUARD_RECEIPT_CACHE": "1"}, clear=False):
                with patch.object(guard.subprocess, "run", side_effect=fake_inner_with_handoff), \
                        patch.object(guard, "audit_rocm_object", side_effect=AssertionError("must use handoff")) as audit:
                    self.assertEqual(guard.main(args), 0)
                    audit.assert_not_called()

                # Mismatched sha256 in handoff must fall back to full audit_rocm_object.
                def fake_inner_bad_sha(cmd, check=False, env=None):
                    handoff = Path(env[guard.HIP_TEXT_AUDIT_OUT_ENV])
                    handoff.write_text(json.dumps({
                        "schema": 1,
                        "output_sha256": "0" * 64,
                        "tool_bin": "/llvm",
                        "metrics": [{"architecture": "gfx906", "name": "k", "text_bytes": 1024, "private_bytes": 0, "is_kernel": True}],
                    }), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0)

                with patch.object(guard.subprocess, "run", side_effect=fake_inner_bad_sha), \
                        patch.object(guard, "audit_rocm_object", return_value=[
                            guard.KernelTextMetrics("gfx906", "k", 16384, 0, True)
                        ]) as audit:
                    self.assertEqual(guard.main(args), 0)
                    audit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
