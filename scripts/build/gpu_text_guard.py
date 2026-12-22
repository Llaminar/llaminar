#!/usr/bin/env python3
"""Reject GPU kernel .text bloat and forbidden private memory across HIP and CUDA.

Optimized Release and Integration builds enforce code-owned machine-code size
ceilings on every compiled GPU architecture, including ccache hits, without
loading a GPU or altering code generation. HIP audits final AMDGPU code objects
via llvm-readobj symbol/note metadata; CUDA audits extracted cubin ELF64
executable sections via cuobjdump. Oversized kernels fail compilation and their
object output is retired immediately so no linkable bloated object remains.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import uuid


HIP_TEXT_AUDIT_OUT_ENV = "LLAMINAR_GPU_TEXT_GUARD_HIP_AUDIT_OUT"
DISABLE_RECEIPT_CACHE_ENV = "LLAMINAR_DISABLE_GUARD_RECEIPT_CACHE"
RECEIPT_SCHEMA = 1


ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
SHT_PROGBITS = 1
SHF_EXECINSTR = 0x4
SHN_XINDEX = 0xFFFF
SOURCE_EXTENSIONS = (".hip", ".cu", ".cpp", ".cc", ".cxx", ".c")


class TextGuardError(RuntimeError):
    """A bloated kernel, unreadable code object, or incomplete policy is fatal."""


@dataclass(frozen=True)
class KernelTextMetrics:
    """Measured final machine-code size and optional private memory for one function."""

    architecture: str
    name: str
    text_bytes: int
    private_bytes: int = 0
    is_kernel: bool = True


@dataclass(frozen=True)
class TextBudget:
    """Effective kernel text and private-memory ceiling for one translation unit."""

    max_text_bytes: int
    warn_text_bytes: int
    forbid_private_memory: bool = False
    rule_source: str = "default"


def run_tool(command: list[str], cwd: Path | None = None) -> str:
    """Run an inspection tool and surface its stderr verbatim on failure."""
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise TextGuardError(f"{shlex.join(command)} failed: {detail}")
    return result.stdout


def parse_elf64_sections(raw: bytes) -> list[tuple[str, int, int, int]]:
    """Extract (name, sh_type, sh_flags, sh_size) from an ELF64 object or cubin.

    Pure-Python ELF64 parsing avoids an external readelf process on every
    compile and handles both little- and big-endian images as well as extended
    section tables (> 65279 sections via SHN_XINDEX).
    """
    if len(raw) < 64 or raw[:4] != ELF_MAGIC or raw[4] != ELFCLASS64:
        raise TextGuardError("object is not a valid ELF64 file")
    if raw[5] == ELFDATA2LSB:
        endian = "<"
    elif raw[5] == ELFDATA2MSB:
        endian = ">"
    else:
        raise TextGuardError("invalid ELF64 byte order")

    e_shoff = struct.unpack_from(endian + "Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", raw, 58)
    if e_shoff == 0:
        return []
    if e_shentsize < 64:
        raise TextGuardError(f"invalid ELF64 section header size: {e_shentsize}")

    def read_header(index: int) -> tuple[int, int, int, int, int, int, int]:
        offset = e_shoff + index * e_shentsize
        if offset < 0 or offset + 64 > len(raw):
            raise TextGuardError("truncated ELF64 section header table")
        sh_name, sh_type, sh_flags, _sh_addr, sh_offset, sh_size, sh_link = (
            struct.unpack_from(endian + "IIQQQQI", raw, offset)
        )
        return sh_name, sh_type, sh_flags, sh_offset, sh_size, sh_link, offset

    if e_shnum == 0:
        _, _, _, _, e_shnum, _, _ = read_header(0)
    if e_shstrndx == SHN_XINDEX:
        _, _, _, _, _, e_shstrndx, _ = read_header(0)
    if e_shnum == 0:
        return []
    if e_shstrndx >= e_shnum:
        raise TextGuardError("ELF64 section string table index out of range")

    _, _, _, shstr_off, shstr_size, _, _ = read_header(e_shstrndx)
    if shstr_off + shstr_size > len(raw):
        raise TextGuardError("truncated ELF64 section string table")
    shstr = raw[shstr_off:shstr_off + shstr_size]

    sections: list[tuple[str, int, int, int]] = []
    for index in range(e_shnum):
        sh_name, sh_type, sh_flags, _sh_offset, sh_size, _sh_link, _ = read_header(index)
        if sh_name >= len(shstr):
            raise TextGuardError("ELF64 section name offset out of range")
        end = shstr.find(b"\x00", sh_name)
        if end < 0:
            raise TextGuardError("unterminated ELF64 section name")
        name = shstr[sh_name:end].decode("utf-8", "replace")
        sections.append((name, sh_type, sh_flags, sh_size))
    return sections


def parse_amdgpu_kernel_metadata(metadata: str) -> list[tuple[str, int]]:
    """Parse (kernel_name, private_segment_fixed_size) from AMDGPU note YAML.

    Mirrors gpu_spill_guard.py's narrow indentation-aware parser so nested
    argument fields can never masquerade as kernel entries and empty targets
    (e.g. gfx906 on a wave32-only TU) remain valid while malformed notes fail.
    """
    lines = metadata.splitlines()
    inventory = [line for line in lines if line.startswith("amdhsa.kernels:")]
    if len(inventory) != 1:
        raise TextGuardError("missing or repeated amdhsa.kernels metadata")
    header = inventory[0]
    match = re.fullmatch(r"amdhsa\.kernels:[ \t]*(\[\])?[ \t]*", header)
    if match is None:
        raise TextGuardError("malformed amdhsa.kernels inventory")
    if match[1] is not None:
        for line in lines[lines.index(header) + 1:]:
            if line and not line[0].isspace():
                break
            if line.strip():
                raise TextGuardError("empty kernel inventory contains nested records")
        return []

    records: list[tuple[str, int]] = []
    current: dict[str, str] | None = None
    names: set[str] = set()

    def finish() -> None:
        if current is None:
            return
        required = {"name", "private_segment_fixed_size"}
        if set(current) != required:
            raise TextGuardError(f"incomplete AMDGPU kernel metadata: {current}")
        name_parts = shlex.split(current["name"])
        if len(name_parts) != 1 or name_parts[0] in names:
            raise TextGuardError(f"invalid or duplicate kernel name: {current['name']}")
        if not re.fullmatch(r"[0-9]+", current["private_segment_fixed_size"]):
            raise TextGuardError(f"invalid private_segment_fixed_size for {name_parts[0]}")
        names.add(name_parts[0])
        records.append((name_parts[0], int(current["private_segment_fixed_size"])))

    inside = False
    for line in lines:
        if line == header:
            inside = True
            continue
        if not inside:
            continue
        if line and not line[0].isspace():
            break
        if line.startswith("  - "):
            finish()
            current = {}
        field_match = re.fullmatch(
            r"(?:  - |    )\.(name|private_segment_fixed_size):\s*(.*?)\s*",
            line,
        )
        if field_match:
            if current is None or field_match[1] in current:
                raise TextGuardError(f"unowned or duplicate kernel field: {line.strip()}")
            current[field_match[1]] = field_match[2]
    finish()
    if not records:
        raise TextGuardError("nonempty kernel metadata contained no complete records")
    return records


def audit_rocm_object(path: Path, llvm_bin: Path) -> list[KernelTextMetrics]:
    """Audit every bundled HIP target's kernel and device-helper .text sizes."""
    section_names = {name for name, _, _, _ in parse_elf64_sections(path.read_bytes())}
    if ".hip_fatbin" not in section_names:
        if any(name.startswith("__CLANG_OFFLOAD_BUNDLE__") or name == ".llvm.offloading"
               for name in section_names):
            raise TextGuardError("HIP relocatable/LTO object requires a final device-link text audit")
        return []

    metrics: list[KernelTextMetrics] = []
    with tempfile.TemporaryDirectory(prefix="llaminar-gpu-text-") as directory:
        root = Path(directory)
        bundle = root / "device.bundle"
        run_tool([
            str(llvm_bin / "llvm-objcopy"),
            "--dump-section",
            f".hip_fatbin={bundle}",
            str(path),
            str(root / "host.o"),
        ])
        bundler = str(llvm_bin / "clang-offload-bundler")
        targets = run_tool([bundler, "--list", "--type=o", f"--input={bundle}"]).splitlines()
        devices = [target for target in targets if target.startswith(("hip-", "hipv4-"))]
        if not devices or len(set(devices)) != len(devices):
            raise TextGuardError("HIP bundle has no unique machine-code targets")
        for index, target in enumerate(devices):
            code = root / f"device-{index}.co"
            run_tool([
                bundler,
                "--unbundle",
                "--type=o",
                f"--targets={target}",
                f"--input={bundle}",
                f"--output={code}",
            ])
            payload = json.loads(run_tool([
                str(llvm_bin / "llvm-readobj"),
                "--notes",
                "--symbols",
                "--elf-output-style=JSON",
                str(code),
            ]))
            if not isinstance(payload, list) or not payload:
                raise TextGuardError(f"{target}: malformed llvm-readobj JSON payload")

            arch = target.rpartition("--")[2] or target
            func_sizes: dict[str, int] = {}
            saw_symbols = False
            metadata_blocks: list[str] = []
            for obj in payload:
                if "Symbols" in obj:
                    saw_symbols = True
                    for entry in obj["Symbols"]:
                        symbol = entry["Symbol"]
                        if symbol["Type"]["Name"] != "Function":
                            continue
                        sym_name = symbol["Name"]["Name"]
                        sym_size = symbol["Size"]
                        if not isinstance(sym_name, str) or not isinstance(sym_size, int) or sym_size < 0:
                            raise TextGuardError(f"{arch}: invalid ELF function symbol record")
                        if sym_name in func_sizes and func_sizes[sym_name] != sym_size:
                            raise TextGuardError(f"{arch}: conflicting function symbol sizes for {sym_name}")
                        func_sizes[sym_name] = sym_size
                for section in obj.get("NoteSections", []):
                    for note in section["NoteSection"]["Notes"]:
                        if "AMDGPU Metadata" in note:
                            block = note["AMDGPU Metadata"]
                            if not isinstance(block, str):
                                raise TextGuardError(f"{arch}: malformed AMDGPU metadata partition")
                            metadata_blocks.append(block)
            if not metadata_blocks:
                raise TextGuardError(f"{arch}: missing final AMDGPU metadata")
            if not saw_symbols:
                raise TextGuardError(f"{arch}: missing ELF symbol table for .text audit")

            kernel_names: set[str] = set()
            for block in metadata_blocks:
                for kernel_name, private_bytes in parse_amdgpu_kernel_metadata(block):
                    if kernel_name in kernel_names:
                        raise TextGuardError(f"{arch}: duplicate final kernel metadata: {kernel_name}")
                    kernel_names.add(kernel_name)
                    if kernel_name not in func_sizes or func_sizes[kernel_name] <= 0:
                        raise TextGuardError(
                            f"{arch}: missing or zero-sized function symbol for kernel {kernel_name}"
                        )
                    metrics.append(KernelTextMetrics(
                        architecture=arch,
                        name=kernel_name,
                        text_bytes=func_sizes[kernel_name],
                        private_bytes=private_bytes,
                        is_kernel=True,
                    ))

            # Audit out-of-line device helpers too so text bloat cannot hide behind a tiny entry point.
            for func_name, func_size in sorted(func_sizes.items()):
                if func_name not in kernel_names and func_size > 0:
                    metrics.append(KernelTextMetrics(
                        architecture=arch,
                        name=func_name,
                        text_bytes=func_size,
                        private_bytes=0,
                        is_kernel=False,
                    ))
    return metrics


def parse_cuda_resource_usage(output: str) -> dict[tuple[str, str], int]:
    """Parse per-(arch, function) STACK + LOCAL bytes from cuobjdump --dump-resource-usage."""
    usage: dict[tuple[str, str], int] = {}
    current_arch: str | None = None
    in_elf_section = False
    current_func: str | None = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("Fatbin elf code:"):
            in_elf_section = True
            current_arch = None
            current_func = None
            continue
        if line.startswith("Fatbin ") and not line.startswith("Fatbin elf code:"):
            in_elf_section = False
            current_arch = None
            current_func = None
            continue
        if not in_elf_section:
            continue
        arch_match = re.fullmatch(r"arch\s*=\s*(sm_[0-9a-zA-Z_]+)", line)
        if arch_match:
            current_arch = arch_match.group(1)
            current_func = None
            continue
        func_match = re.fullmatch(r"Function\s+(.+):", line)
        if func_match:
            if current_arch is None:
                raise TextGuardError("cuobjdump resource usage reported Function before arch")
            current_func = func_match.group(1).strip()
            continue
        if current_arch is not None and current_func is not None and "STACK:" in line and "LOCAL:" in line:
            stack_match = re.search(r"\bSTACK:([0-9]+)\b", line)
            local_match = re.search(r"\bLOCAL:([0-9]+)\b", line)
            if stack_match is None or local_match is None:
                raise TextGuardError(f"{current_arch}: malformed cuobjdump resource line: {line}")
            key = (current_arch, current_func)
            private_bytes = int(stack_match.group(1)) + int(local_match.group(1))
            usage[key] = max(usage.get(key, 0), private_bytes)
            current_func = None
    return usage


def _match_cuda_private_bytes(
    usage: dict[tuple[str, str], int],
    arch: str,
    kernel_name: str,
) -> int:
    """Resolve exact or nvcc-static-prefixed kernel name in resource-usage records."""
    if (arch, kernel_name) in usage:
        return usage[(arch, kernel_name)]
    # nvcc prefixes anonymous-namespace cubin sections with __nv_static_<len>__<hash>_<file>_<id>__
    static_match = re.match(r"^__nv_static_[0-9]+__[0-9a-f]+_.*?__([_A-Za-z].*)$", kernel_name)
    if static_match and (arch, static_match.group(1)) in usage:
        return usage[(arch, static_match.group(1))]
    raise TextGuardError(f"{arch}: missing cuobjdump resource-usage record for {kernel_name}")


def audit_cuda_object(
    path: Path,
    cuda_bin: Path,
    inspect_private: bool = False,
) -> list[KernelTextMetrics]:
    """Audit every compiled CUDA cubin's executable .text.<kernel> section sizes."""
    section_names = {name for name, _, _, _ in parse_elf64_sections(path.read_bytes())}
    if ".nv_fatbin" not in section_names and "__nv_relfatbin" not in section_names:
        return []

    cuobjdump = str(cuda_bin / "cuobjdump")
    resolved = path.resolve()
    private_usage: dict[tuple[str, str], int] = {}
    if inspect_private:
        private_usage = parse_cuda_resource_usage(
            run_tool([cuobjdump, "--dump-resource-usage", str(resolved)])
        )

    metrics: list[KernelTextMetrics] = []
    with tempfile.TemporaryDirectory(prefix="llaminar-cuda-text-") as directory:
        root = Path(directory)
        run_tool([cuobjdump, "--extract-elf", "all", str(resolved)], cwd=root)
        cubins = sorted(root.glob("*.cubin"))
        if not cubins:
            raise TextGuardError("CUDA fatbin object contains no compiled cubin ELF for .text audit")
        for cubin in cubins:
            arch_match = re.search(r"\.(sm_[0-9a-zA-Z_]+)\.cubin$", cubin.name)
            arch = arch_match.group(1) if arch_match else cubin.stem
            for sec_name, sec_type, sec_flags, sec_size in parse_elf64_sections(cubin.read_bytes()):
                if sec_type != SHT_PROGBITS or not (sec_flags & SHF_EXECINSTR) or sec_size <= 0:
                    continue
                if sec_name.startswith(".text."):
                    kernel_name = sec_name[len(".text."):]
                elif sec_name == ".text":
                    kernel_name = ".text"
                else:
                    continue
                private_bytes = (
                    _match_cuda_private_bytes(private_usage, arch, kernel_name)
                    if inspect_private and kernel_name != ".text"
                    else 0
                )
                metrics.append(KernelTextMetrics(
                    architecture=arch,
                    name=kernel_name,
                    text_bytes=sec_size,
                    private_bytes=private_bytes,
                    is_kernel=True,
                ))
    return metrics


def _validate_positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise TextGuardError(f"{label} must be a positive integer")
    return value


def _validate_non_negative_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise TextGuardError(f"{label} must be a non-negative integer")
    return value


def load_budget_policy(policy_path: Path) -> dict[str, object]:
    """Load and strictly validate cmake/gpu_kernel_text_budgets.json."""
    data = json.loads(policy_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise TextGuardError(f"unsupported kernel text budget schema in {policy_path}")
    for language in ("hip", "cuda"):
        section = data.get(language)
        if not isinstance(section, dict):
            raise TextGuardError(f"missing {language} policy section in {policy_path}")
        _validate_non_negative_int(section.get("warn_text_bytes"), f"{language}.warn_text_bytes")
        _validate_positive_int(section.get("default_max_text_bytes"), f"{language}.default_max_text_bytes")
        if type(section.get("default_forbid_private_memory")) is not bool:
            raise TextGuardError(f"{language}.default_forbid_private_memory must be a boolean")
        rules = section.get("rules")
        if not isinstance(rules, list):
            raise TextGuardError(f"{language}.rules must be a list")
        seen_patterns: set[str] = set()
        for index, rule in enumerate(rules):
            if not isinstance(rule, dict):
                raise TextGuardError(f"{language}.rules[{index}] must be an object")
            pattern = rule.get("pattern")
            if not isinstance(pattern, str) or not pattern or pattern in seen_patterns:
                raise TextGuardError(f"{language}.rules[{index}] has invalid or duplicate pattern")
            seen_patterns.add(pattern)
            _validate_positive_int(rule.get("max_text_bytes"), f"{language}.rules[{index}].max_text_bytes")
            if "warn_text_bytes" in rule:
                _validate_non_negative_int(
                    rule["warn_text_bytes"], f"{language}.rules[{index}].warn_text_bytes"
                )
            if "forbid_private_memory" in rule and type(rule["forbid_private_memory"]) is not bool:
                raise TextGuardError(f"{language}.rules[{index}].forbid_private_memory must be a boolean")
    return data


def _rule_specificity(pattern: str, source_posix: str, source_name: str) -> int:
    """Rank match specificity: 3 = exact path, 2 = exact basename, 1 = glob, 0 = no match."""
    has_glob = any(ch in pattern for ch in "*?[")
    normalized = pattern.replace("\\", "/")
    if not has_glob:
        if "/" in normalized:
            if source_posix == normalized or source_posix.endswith("/" + normalized):
                return 3
            return 0
        return 2 if source_name == normalized else 0
    if "/" in normalized:
        if fnmatch.fnmatch(source_posix, normalized) or fnmatch.fnmatch(source_posix, "*/" + normalized):
            return 1
        return 0
    return 1 if fnmatch.fnmatch(source_name, normalized) else 0


def resolve_budget(
    policy: dict[str, object],
    language: str,
    source_path: Path | None,
    max_override: int = 0,
    warn_override: int | None = None,
    forbid_private_override: bool = False,
) -> TextBudget:
    """Resolve the active text/private budget for one language and source file."""
    if language not in ("hip", "cuda"):
        raise TextGuardError(f"unsupported GPU language: {language}")
    section = policy[language]
    assert isinstance(section, dict)
    max_bytes = int(section["default_max_text_bytes"])
    warn_bytes = int(section["warn_text_bytes"])
    forbid_private = bool(section["default_forbid_private_memory"])
    rule_source = f"{language}:default"

    if source_path is not None:
        source_posix = source_path.as_posix()
        source_name = source_path.name
        best_tier = 0
        matched: list[dict[str, object]] = []
        for rule in section["rules"]:
            tier = _rule_specificity(str(rule["pattern"]), source_posix, source_name)
            if tier > best_tier:
                best_tier = tier
                matched = [rule]
            elif tier > 0 and tier == best_tier:
                matched.append(rule)
        if len(matched) > 1:
            patterns = ", ".join(str(rule["pattern"]) for rule in matched)
            raise TextGuardError(
                f"ambiguous kernel text budget rules for {source_path}: {patterns}"
            )
        if len(matched) == 1:
            rule = matched[0]
            max_bytes = int(rule["max_text_bytes"])
            if "warn_text_bytes" in rule:
                warn_bytes = int(rule["warn_text_bytes"])
            if "forbid_private_memory" in rule:
                forbid_private = bool(rule["forbid_private_memory"])
            rule_source = f"{language}:rule({rule['pattern']})"

    if max_override < 0:
        raise TextGuardError("--max-kernel-text-bytes must be >= 0")
    if max_override > 0:
        max_bytes = max_override
        rule_source = f"{language}:target-property"
    if warn_override is not None:
        if warn_override < 0:
            raise TextGuardError("--warn-kernel-text-bytes must be >= 0")
        warn_bytes = warn_override
    if forbid_private_override:
        forbid_private = True
        rule_source += "+forbid-private"

    return TextBudget(
        max_text_bytes=max_bytes,
        warn_text_bytes=warn_bytes,
        forbid_private_memory=forbid_private,
        rule_source=rule_source,
    )


def audit_kernel_text(
    metrics: list[KernelTextMetrics],
    budget: TextBudget,
) -> list[str]:
    """Validate measured kernel .text and private-memory budgets; return L1I advisories."""
    violations: list[str] = []
    advisories: list[str] = []
    for item in metrics:
        kind = "kernel" if item.is_kernel else "device helper"
        size_kb = item.text_bytes / 1024.0
        limit_kb = budget.max_text_bytes / 1024.0
        if item.text_bytes > budget.max_text_bytes:
            violations.append(
                f"[{item.architecture}] {kind} {item.name}: "
                f"{item.text_bytes} B ({size_kb:.2f} KB) exceeds limit "
                f"{budget.max_text_bytes} B ({limit_kb:.2f} KB) [{budget.rule_source}]"
            )
        elif budget.warn_text_bytes > 0 and item.text_bytes > budget.warn_text_bytes:
            advisories.append(
                f"[{item.architecture}] {kind} {item.name}: "
                f"{item.text_bytes} B ({size_kb:.2f} KB) exceeds "
                f"{budget.warn_text_bytes / 1024.0:.0f} KB L1I advisory "
                f"(limit {limit_kb:.0f} KB)"
            )
        if budget.forbid_private_memory and item.private_bytes > 0:
            violations.append(
                f"[{item.architecture}] {kind} {item.name}: "
                f"{item.private_bytes} B private/local memory is forbidden [{budget.rule_source}]"
            )
    if violations:
        raise TextGuardError(
            "kernel .text size / private-memory limit exceeded:\n  "
            + "\n  ".join(violations)
        )
    return advisories


def _unwrap_compiler_argv(command: list[str]) -> list[str]:
    """Unwrap an inner gpu_spill_guard.py launcher to inspect actual compiler args."""
    if (
        len(command) >= 3
        and Path(command[1]).name == "gpu_spill_guard.py"
        and "--" in command[2:]
    ):
        sep = command.index("--", 2)
        return command[sep + 1:]
    return command


def output_and_source_paths(command: list[str]) -> tuple[Path, Path | None]:
    """Extract the single named object output and compiled GPU source path."""
    raw_compiler_args = _unwrap_compiler_argv(command)
    arguments: list[str] = []
    for argument in raw_compiler_args:
        if argument.startswith("@"):
            arguments.extend(shlex.split(Path(argument[1:]).read_text(encoding="utf-8")))
        else:
            arguments.append(argument)

    outputs = [
        arguments[index + 1]
        for index, argument in enumerate(arguments[:-1])
        if argument in ("-o", "--output-file")
    ]
    outputs.extend(
        argument.partition("=")[2]
        for argument in arguments
        if argument.startswith("--output-file=")
    )
    if len(outputs) != 1 or not outputs[0] or outputs[0] == "-":
        raise TextGuardError("compiler invocation needs exactly one named object output")
    output = Path(outputs[0])

    # Extract source path from `-c <src>` when adjacent, else sole GPU source token.
    source: Path | None = None
    for index, argument in enumerate(arguments[:-1]):
        if argument == "-c" and not arguments[index + 1].startswith("-"):
            source = Path(arguments[index + 1])
            break
    if source is None:
        candidates = [
            Path(argument)
            for index, argument in enumerate(arguments)
            if not argument.startswith("-")
            and argument.endswith(SOURCE_EXTENSIONS)
            and (index == 0 or arguments[index - 1] not in ("-o", "--output-file", "-MF", "-MT", "-MQ", "-include"))
        ]
        if len(candidates) == 1:
            source = candidates[0]
    return output, source


def parse_bool_flag(raw: str) -> bool:
    """Parse CMake $<BOOL:...> values (0/1/false/true) fail-closed."""
    lowered = raw.strip().lower()
    if lowered in ("0", "false", "off", "no", ""):
        return False
    if lowered in ("1", "true", "on", "yes"):
        return True
    raise TextGuardError(f"invalid boolean flag value: {raw!r}")


def _file_sha256(path: Path) -> str:
    """Hash one compiled object file strictly by its final on-disk bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_wrapped_spill_guard(command: list[str]) -> bool:
    return (
        len(command) >= 3
        and Path(command[1]).name == "gpu_spill_guard.py"
        and "--" in command[2:]
    )


def _receipt_cache_root(command: list[str]) -> Path | None:
    """Return the content-addressed receipt directory inside CCACHE_DIR when active."""
    if os.environ.get(DISABLE_RECEIPT_CACHE_ENV) == "1":
        return None
    unwrapped = _unwrap_compiler_argv(command)
    if not any(Path(argument).name == "ccache" for argument in unwrapped):
        return None
    ccache_dir = os.environ.get("CCACHE_DIR", "").strip()
    if not ccache_dir:
        return None
    base = Path(ccache_dir)
    if not base.is_dir():
        return None
    return base / "llaminar-guard-receipts" / "v1"


def _text_receipt_key(
    language: str,
    config: str,
    policy_id: str,
    obj_sha256: str,
    budget: TextBudget,
) -> str:
    """Bind text/private-memory certification to object bytes, policy, and resolved budget."""
    payload = (
        f"gpu-text-v1\0{language}\0{config}\0{policy_id}\0{obj_sha256}\0"
        f"{budget.max_text_bytes}\0{budget.warn_text_bytes}\0"
        f"{int(budget.forbid_private_memory)}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_text_receipt(root: Path, key: str) -> list[str] | None:
    """Return certified advisories on exact receipt hit, else None (fail closed)."""
    path = root / key[:2] / f"{key}.json"
    try:
        if not path.is_file() or path.is_symlink():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != RECEIPT_SCHEMA
        or data.get("kind") != "gpu-text"
        or data.get("key") != key
    ):
        return None
    advisories = data.get("advisories")
    if not isinstance(advisories, list) or any(not isinstance(item, str) for item in advisories):
        return None
    return advisories


def _store_text_receipt(root: Path, key: str, advisories: list[str]) -> None:
    """Atomically persist one certified text-budget receipt without failing read-only caches."""
    shard = root / key[:2]
    target = shard / f"{key}.json"
    tmp = shard / f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(
        {"schema": RECEIPT_SCHEMA, "kind": "gpu-text", "key": key, "advisories": advisories},
        sort_keys=True,
    ) + "\n"
    try:
        shard.mkdir(parents=True, exist_ok=True)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _load_shared_hip_metrics(
    handoff_path: Path,
    expected_sha256: str,
    expected_tool_bin: Path,
) -> list[KernelTextMetrics] | None:
    """Read single-pass HIP metrics produced by inner gpu_spill_guard.py when authentic."""
    try:
        if not handoff_path.is_file() or handoff_path.is_symlink():
            return None
        data = json.loads(handoff_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != RECEIPT_SCHEMA
        or data.get("output_sha256") != expected_sha256
        or data.get("tool_bin") != str(expected_tool_bin)
        or not isinstance(data.get("metrics"), list)
    ):
        return None
    metrics: list[KernelTextMetrics] = []
    for item in data["metrics"]:
        if not isinstance(item, dict):
            return None
        arch = item.get("architecture")
        name = item.get("name")
        text_bytes = item.get("text_bytes")
        private_bytes = item.get("private_bytes")
        is_kernel = item.get("is_kernel")
        if (
            not isinstance(arch, str)
            or not isinstance(name, str)
            or type(text_bytes) is not int
            or type(private_bytes) is not int
            or type(is_kernel) is not bool
            or text_bytes <= 0
            or private_bytes < 0
        ):
            return None
        metrics.append(KernelTextMetrics(
            architecture=arch,
            name=name,
            text_bytes=text_bytes,
            private_bytes=private_bytes,
            is_kernel=is_kernel,
        ))
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Run the wrapped compiler/guard chain, then certify compiled kernel .text size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("hip", "cuda"), required=True)
    parser.add_argument("--tool-bin", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--max-kernel-text-bytes", type=int, default=0)
    parser.add_argument("--warn-kernel-text-bytes", type=int, default=None)
    parser.add_argument("--forbid-private-memory", default="0")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    output: Path | None = None
    try:
        if not command or args.config not in ("Debug", "Release", "Integration"):
            raise TextGuardError("missing compiler command or unsupported build configuration")
        output, source = output_and_source_paths(command)
        policy = load_budget_policy(args.budgets)
        budget = resolve_budget(
            policy,
            args.language,
            source,
            max_override=args.max_kernel_text_bytes,
            warn_override=args.warn_kernel_text_bytes,
            forbid_private_override=parse_bool_flag(args.forbid_private_memory),
        )
        use_hip_handoff = (
            args.config != "Debug"
            and args.language == "hip"
            and _is_wrapped_spill_guard(command)
        )
        with tempfile.TemporaryDirectory(prefix="llaminar-text-handoff-") as handoff_dir:
            handoff_path = Path(handoff_dir) / "hip-audit.json" if use_hip_handoff else None
            if handoff_path is not None:
                child_env = dict(os.environ)
                child_env[HIP_TEXT_AUDIT_OUT_ENV] = str(handoff_path)
                result = subprocess.run(command, check=False, env=child_env)
            else:
                result = subprocess.run(command, check=False)
            if result.returncode:
                output.unlink(missing_ok=True)
                return result.returncode
            if args.config != "Debug":
                receipt_root = _receipt_cache_root(command)
                obj_sha256: str | None = None
                receipt_key: str | None = None
                cached_advisories: list[str] | None = None
                if receipt_root is not None or (handoff_path is not None and handoff_path.is_file()):
                    obj_sha256 = _file_sha256(output)
                if receipt_root is not None and obj_sha256 is not None:
                    receipt_key = _text_receipt_key(
                        args.language, args.config, args.policy_id, obj_sha256, budget
                    )
                    cached_advisories = _load_text_receipt(receipt_root, receipt_key)
                if cached_advisories is not None:
                    advisories = cached_advisories
                else:
                    metrics: list[KernelTextMetrics] | None = None
                    if handoff_path is not None and obj_sha256 is not None:
                        metrics = _load_shared_hip_metrics(handoff_path, obj_sha256, args.tool_bin)
                    if metrics is None:
                        if args.language == "hip":
                            metrics = audit_rocm_object(output, args.tool_bin)
                        else:
                            metrics = audit_cuda_object(
                                output,
                                args.tool_bin,
                                inspect_private=budget.forbid_private_memory,
                            )
                    advisories = audit_kernel_text(metrics, budget)
                    if receipt_root is not None and receipt_key is not None:
                        _store_text_receipt(receipt_root, receipt_key, advisories)
                for advisory in advisories:
                    print(f"GPU text guard: {advisory}", file=sys.stderr)
        return 0
    except (OSError, ValueError, KeyError, TypeError, TextGuardError) as error:
        print(f"GPU text guard: {output or 'compiler'}: {error}", file=sys.stderr)
        if output is not None:
            output.unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
