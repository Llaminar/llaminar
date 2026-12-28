#!/usr/bin/env python3
"""Reject GPU memory spills, including cached kernels and out-of-line HIP callees.

CUDA uses ptxas's native fatal spill warning. HIP has no equivalent diagnostic,
so its compiler launcher checks the final code-object metadata for every bundled
architecture. This check never loads a GPU, changes code generation, or confuses
private storage alone with spilling. ROCm scalar-to-vector register-lane moves
are reported separately when final stack-slot evidence proves no memory spill.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid


HIP_TEXT_AUDIT_OUT_ENV = "LLAMINAR_GPU_TEXT_GUARD_HIP_AUDIT_OUT"
DISABLE_RECEIPT_CACHE_ENV = "LLAMINAR_DISABLE_GUARD_RECEIPT_CACHE"
RECEIPT_SCHEMA = 1
HIP_INPUT_MANIFEST_MAX_ENTRIES = 8
_HIP_PREPROC_ENV_KEYS = (
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "HIP_PATH",
    "ROCM_PATH",
    "HIP_CLANG_PATH",
    "DEVICE_LIB_PATH",
    "HIP_DEVICE_LIB_PATH",
    "SOURCE_DATE_EPOCH",
    "SDKROOT",
    "SYSROOT",
)


class SpillGuardError(RuntimeError):
    """A spill, unreadable object, or incomplete compiler certificate is fatal."""


@dataclass(frozen=True)
class KernelSpills:
    """One compiled specialization's register-allocation evidence."""

    name: str
    sgpr: int
    vgpr: int
    private_bytes: int = 0
    dynamic_stack: bool = False


def parse_metadata(metadata: str) -> list[KernelSpills]:
    """Read the narrow, canonical YAML projection emitted by llvm-readobj.

    Only kernel-level fields at their exact indentation are interpreted; argument
    names and sizes must never become kernel evidence. Missing / duplicate spill
    fields fail closed. This is deliberately not a general YAML configuration
    parser and needs no build-time Python package beyond the standard library.
    """
    lines = metadata.splitlines()
    inventory = [line for line in lines if line.startswith("amdhsa.kernels:")]
    if len(inventory) != 1:
        raise SpillGuardError("missing or repeated amdhsa.kernels metadata")
    header = inventory[0]
    match = re.fullmatch(r"amdhsa\.kernels:[ \t]*(\[\])?[ \t]*", header)
    if match is None:
        raise SpillGuardError("malformed amdhsa.kernels inventory")
    if match[1] is not None:
        # LLVM aligns an empty inventory with two spaces on some targets.
        # It is valid only as the sole inventory, with no nested kernel rows.
        for line in lines[lines.index(header) + 1:]:
            if line and not line[0].isspace():
                break
            if line.strip():
                raise SpillGuardError("empty kernel inventory contains nested records")
        return []
    records: list[KernelSpills] = []
    current: dict[str, str] | None = None
    names: set[str] = set()

    def finish() -> None:
        """Seal a kernel only after both independent spill counts are present."""
        if current is None:
            return
        required = {"name", "sgpr_spill_count", "vgpr_spill_count",
                    "private_segment_fixed_size", "uses_dynamic_stack"}
        if set(current) != required:
            raise SpillGuardError(f"incomplete kernel spill metadata: {current}")
        name_parts = shlex.split(current["name"])
        if len(name_parts) != 1 or name_parts[0] in names:
            raise SpillGuardError(f"invalid or duplicate kernel name: {current['name']}")
        for key in required - {"name", "uses_dynamic_stack"}:
            if not re.fullmatch(r"[0-9]+", current[key]):
                raise SpillGuardError(f"invalid {key} for {name_parts[0]}")
        if current["uses_dynamic_stack"] not in ("true", "false"):
            raise SpillGuardError(f"invalid dynamic stack metadata for {name_parts[0]}")
        names.add(name_parts[0])
        records.append(KernelSpills(name_parts[0], int(current["sgpr_spill_count"]),
                                   int(current["vgpr_spill_count"]),
                                   int(current["private_segment_fixed_size"]),
                                   current["uses_dynamic_stack"] == "true"))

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
        match = re.fullmatch(r"(?:  - |    )\.(name|sgpr_spill_count|vgpr_spill_count|private_segment_fixed_size|uses_dynamic_stack):\s*(.*?)\s*", line)
        if match:
            if current is None or match[1] in current:
                raise SpillGuardError(f"unowned or duplicate kernel field: {line.strip()}")
            current[match[1]] = match[2]
    finish()
    if not records:
        raise SpillGuardError("nonempty kernel metadata contained no complete records")
    return records


def run_tool(command: list[str]) -> str:
    """Capture an inspection tool's output without hiding its failure diagnostic."""
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode:
        raise SpillGuardError(f"{shlex.join(command)} failed: {result.stderr.strip()}")
    return result.stdout


def _file_sha256(path: Path) -> str:
    """Hash one compiled object file strictly by its final on-disk bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _receipt_cache_root(command: list[str]) -> Path | None:
    """Return the content-addressed receipt directory inside CCACHE_DIR when active."""
    if os.environ.get(DISABLE_RECEIPT_CACHE_ENV) == "1":
        return None
    if not any(Path(argument).name == "ccache" for argument in command):
        return None
    ccache_dir = os.environ.get("CCACHE_DIR", "").strip()
    if not ccache_dir:
        return None
    base = Path(ccache_dir)
    if not base.is_dir():
        return None
    return base / "llaminar-guard-receipts" / "v1"


def _spill_receipt_key(config: str, policy_id: str, obj_sha256: str, stdout_sha256: str) -> str:
    """Bind spill certification to exact object bytes, guard policy, and LLVM frame remarks."""
    payload = f"hip-spill-v1\0{config}\0{policy_id}\0{obj_sha256}\0{stdout_sha256}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_spill_receipt(root: Path, key: str) -> list[str] | None:
    """Return certified spill reports on exact receipt hit, else None (fail closed)."""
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
        or data.get("kind") != "hip-spill"
        or data.get("key") != key
    ):
        return None
    reports = data.get("reports")
    if not isinstance(reports, list) or any(not isinstance(item, str) for item in reports):
        return None
    return reports


def _store_spill_receipt(root: Path, key: str, reports: list[str]) -> None:
    """Atomically persist one certified spill receipt without failing read-only caches."""
    shard = root / key[:2]
    target = shard / f"{key}.json"
    tmp = shard / f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    payload = json.dumps(
        {"schema": RECEIPT_SCHEMA, "kind": "hip-spill", "key": key, "reports": reports},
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


def _parse_depfile_prerequisites(depfile_text: str) -> list[str]:
    """Parse Make-escaped prerequisite file paths from one Clang device depfile."""
    out: list[str] = []
    i = 0
    n = len(depfile_text)
    while i < n:
        ch = depfile_text[i]
        if ch == "\\" and i + 1 < n and depfile_text[i + 1] == "\n":
            out.append(" ")
            i += 2
            continue
        if ch == "\n":
            break
        out.append(ch)
        i += 1
    line = "".join(out)
    colon = -1
    escaped = False
    for index, character in enumerate(line):
        if character == ":" and not escaped:
            colon = index
            break
        escaped = character == "\\" and not escaped
    if colon <= 0:
        return []
    after = line[colon + 1:]
    tokens: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(after)
    while i < n:
        ch = after[i]
        if ch in (" ", "\t", "\r"):
            if buf:
                tokens.append("".join(buf))
                buf = []
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            nxt = after[i + 1]
            if nxt in (" ", "#", ":", "\\"):
                buf.append(nxt)
                i += 2
                continue
        if ch == "$" and i + 1 < n and after[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        buf.append(ch)
        i += 1
    if buf:
        tokens.append("".join(buf))
    return tokens


def _resolve_compiler_identity(compiler_arg: str) -> list[object] | None:
    """Bind direct-mode HIP preprocessing manifests to the exact compiler binary on disk."""
    resolved = compiler_arg if os.sep in compiler_arg else shutil.which(compiler_arg)
    if not resolved:
        return None
    try:
        real = Path(resolved).resolve()
        if not real.is_file():
            return None
        st = real.stat()
    except OSError:
        return None
    return [compiler_arg, str(real), st.st_size, st.st_mtime_ns]


def _hip_input_manifest_key(base: list[str], targets: list[str]) -> str | None:
    """Compute a content-addressed manifest key for one HIP TU compile invocation."""
    compiler_id = _resolve_compiler_identity(base[0])
    if compiler_id is None:
        return None
    payload = json.dumps(
        {
            "schema": RECEIPT_SCHEMA,
            "kind": "hip-dev-inputs",
            "compiler": compiler_id,
            "cwd": os.getcwd(),
            "base": base,
            "targets": targets,
            "env": [[key, os.environ.get(key)] for key in _HIP_PREPROC_ENV_KEYS],
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hip_input_manifest_path(root: Path, key: str) -> Path:
    return root / "hip-inputs" / key[:2] / f"{key}.json"


def _is_valid_manifest_entry(entry: object, targets: list[str] | None = None) -> bool:
    """Validate structure of one stored HIP direct-mode manifest entry (fail closed)."""
    if not isinstance(entry, dict):
        return False
    files = entry.get("files")
    identities = entry.get("identities")
    dependencies = entry.get("dependencies")
    if not isinstance(files, list) or not files:
        return False
    for pair in files:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not pair[0]
            or not isinstance(pair[1], str)
            or len(pair[1]) != 64
        ):
            return False
    if not isinstance(identities, list) or not identities:
        return False
    if not isinstance(dependencies, list) or len(dependencies) != len(identities):
        return False
    if any(not isinstance(dep, str) or not dep for dep in dependencies):
        return False
    if targets is not None and len(identities) != len(targets):
        return False
    for idx, item in enumerate(identities):
        if (
            not isinstance(item, dict)
            or set(item.keys()) != {"target", "preprocessed_sha256", "diagnostic_sha256"}
            or not isinstance(item["target"], str)
            or not isinstance(item["preprocessed_sha256"], str)
            or not isinstance(item["diagnostic_sha256"], str)
        ):
            return False
        if targets is not None and item["target"] != targets[idx]:
            return False
    return True


def _load_hip_input_manifest(
    root: Path,
    key: str,
    targets: list[str],
) -> tuple[list[dict[str, str]], list[str]] | None:
    """Return cached device identities & depfiles iff every recorded header SHA-256 matches."""
    path = _hip_input_manifest_path(root, key)
    try:
        if not path.is_file() or path.is_symlink():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != RECEIPT_SCHEMA
        or data.get("kind") != "hip-dev-inputs"
        or data.get("key") != key
        or not isinstance(data.get("entries"), list)
    ):
        return None
    digest_cache: dict[str, str | None] = {}
    for entry in data["entries"]:
        if not _is_valid_manifest_entry(entry, targets):
            continue
        matched = True
        for file_path, expected_sha256 in entry["files"]:
            actual = digest_cache.get(file_path, "")
            if actual == "":
                candidate = Path(file_path)
                try:
                    actual = _file_sha256(candidate) if candidate.is_file() else None
                except OSError:
                    actual = None
                digest_cache[file_path] = actual
            if actual != expected_sha256:
                matched = False
                break
        if matched:
            return entry["identities"], entry["dependencies"]
    return None


def _collect_hip_input_file_hashes(dependencies: list[str]) -> list[list[str]] | None:
    """Hash every unique file referenced by the compiler-emitted device depfiles."""
    unique_paths: set[str] = set()
    for depfile_text in dependencies:
        parsed = _parse_depfile_prerequisites(depfile_text)
        if not parsed:
            return None
        for token in parsed:
            unique_paths.add(os.path.abspath(token))
    if not unique_paths:
        return None
    # Verify project/non-system headers first so edits fail fast on lookup.
    ordered = sorted(unique_paths, key=lambda item: (item.startswith(("/usr/", "/opt/")), item))
    recorded: list[list[str]] = []
    for file_path in ordered:
        candidate = Path(file_path)
        try:
            if not candidate.is_file():
                return None
            recorded.append([file_path, _file_sha256(candidate)])
        except OSError:
            return None
    return recorded


def _store_hip_input_manifest(
    root: Path,
    key: str,
    files: list[list[str]],
    identities: list[dict[str, str]],
    dependencies: list[str],
) -> None:
    """Atomically append/promote one verified HIP device-input entry in CCACHE_DIR."""
    target = _hip_input_manifest_path(root, key)
    existing_entries: list[dict[str, object]] = []
    try:
        if target.is_file() and not target.is_symlink():
            data = json.loads(target.read_text(encoding="utf-8"))
            if (
                isinstance(data, dict)
                and data.get("schema") == RECEIPT_SCHEMA
                and data.get("kind") == "hip-dev-inputs"
                and data.get("key") == key
                and isinstance(data.get("entries"), list)
            ):
                existing_entries = [
                    item for item in data["entries"]
                    if _is_valid_manifest_entry(item) and item.get("files") != files
                ]
    except (OSError, ValueError):
        existing_entries = []
    entries = [
        {"files": files, "identities": identities, "dependencies": dependencies},
        *existing_entries,
    ][:HIP_INPUT_MANIFEST_MAX_ENTRIES]
    payload = json.dumps(
        {
            "schema": RECEIPT_SCHEMA,
            "kind": "hip-dev-inputs",
            "key": key,
            "entries": entries,
        },
        sort_keys=True,
    ) + "\n"
    shard = target.parent
    tmp = shard / f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        shard.mkdir(parents=True, exist_ok=True)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _extract_rocm_text_metrics(
    arch: str,
    notes_payload: list[object],
    target_kernels: list[KernelSpills],
) -> list[dict[str, object]] | None:
    """Project symbol sizes + kernel private bytes from the same llvm-readobj JSON."""
    func_sizes: dict[str, int] = {}
    saw_symbols = False
    for obj in notes_payload:
        if not isinstance(obj, dict) or "Symbols" not in obj:
            continue
        saw_symbols = True
        for entry in obj["Symbols"]:
            symbol = entry["Symbol"]
            if symbol["Type"]["Name"] != "Function":
                continue
            sym_name = symbol["Name"]["Name"]
            sym_size = symbol["Size"]
            if not isinstance(sym_name, str) or not isinstance(sym_size, int) or sym_size < 0:
                return None
            if sym_name in func_sizes and func_sizes[sym_name] != sym_size:
                return None
            func_sizes[sym_name] = sym_size
    if not saw_symbols:
        return None
    metrics: list[dict[str, object]] = []
    kernel_names: set[str] = set()
    for kernel in target_kernels:
        kernel_names.add(kernel.name)
        if kernel.name not in func_sizes or func_sizes[kernel.name] <= 0:
            return None
        metrics.append({
            "architecture": arch,
            "name": kernel.name,
            "text_bytes": func_sizes[kernel.name],
            "private_bytes": kernel.private_bytes,
            "is_kernel": True,
        })
    for func_name, func_size in sorted(func_sizes.items()):
        if func_name not in kernel_names and func_size > 0:
            metrics.append({
                "architecture": arch,
                "name": func_name,
                "text_bytes": func_size,
                "private_bytes": 0,
                "is_kernel": False,
            })
    return metrics


def audit_rocm_object(
    path: Path,
    llvm_bin: Path,
    *,
    text_audit_out: Path | None = None,
    output_sha256: str | None = None,
) -> list[KernelSpills]:
    """Check every HIP machine-code target; host-only HIP objects need no evidence.

    Inspect after ccache, not just compiler output: an old cached spilling object
    must fail exactly like a newly compiled one. Temporary extraction is private
    to this invocation, so unrestricted parallel builds share no mutable files.
    When invoked under gpu_text_guard.py (via text_audit_out), collects function
    symbol sizes from the same llvm-readobj pass so the outer text guard avoids
    re-extracting and unbundling .hip_fatbin a second time.
    """
    sections = run_tool([str(llvm_bin / "llvm-readelf"), "-SW", str(path)])
    if not re.search(r"\]\s+\.hip_fatbin\s", sections):
        # Relocatable device IR is not a final register-allocation certificate.
        if re.search(r"__CLANG_OFFLOAD_BUNDLE__|\.llvm\.offloading", sections):
            raise SpillGuardError("HIP relocatable/LTO object requires a final device-link spill audit")
        if text_audit_out is not None and output_sha256 is not None:
            try:
                text_audit_out.write_text(json.dumps({
                    "schema": RECEIPT_SCHEMA,
                    "output_sha256": output_sha256,
                    "tool_bin": str(llvm_bin),
                    "metrics": [],
                }), encoding="utf-8")
            except OSError:
                pass
        return []
    kernels: list[KernelSpills] = []
    text_metrics: list[dict[str, object]] | None = [] if text_audit_out is not None else None
    with tempfile.TemporaryDirectory(prefix="llaminar-gpu-spills-") as directory:
        root = Path(directory)
        bundle = root / "device.bundle"
        run_tool([str(llvm_bin / "llvm-objcopy"), "--dump-section",
                  f".hip_fatbin={bundle}", str(path), str(root / "host.o")])
        bundler = str(llvm_bin / "clang-offload-bundler")
        targets = run_tool([bundler, "--list", "--type=o", f"--input={bundle}"]).splitlines()
        devices = [target for target in targets if target.startswith(("hip-", "hipv4-"))]
        if not devices or len(set(devices)) != len(devices):
            raise SpillGuardError("HIP bundle has no unique machine-code targets")
        for index, target in enumerate(devices):
            code = root / f"device-{index}.co"
            run_tool([bundler, "--unbundle", "--type=o", f"--targets={target}",
                      f"--input={bundle}", f"--output={code}"])
            readobj_cmd = [str(llvm_bin / "llvm-readobj"), "--notes"]
            if text_audit_out is not None:
                readobj_cmd.append("--symbols")
            readobj_cmd.extend(["--elf-output-style=JSON", str(code)])
            notes = json.loads(run_tool(readobj_cmd))
            metadata = [note["AMDGPU Metadata"]
                        for obj in notes for section in obj.get("NoteSections", [])
                        for note in section["NoteSection"]["Notes"]
                        if "AMDGPU Metadata" in note]
            if not metadata:
                raise SpillGuardError(f"{target}: missing final AMDGPU metadata")
            # Device LTO emits one metadata note per backend partition. Every
            # partition is final allocation evidence; selecting the first note
            # loses kernels. Names must be unique within this target, even if
            # repeated records happen to agree. Distinct targets may legitimately
            # repeat a name and still require their own allocation observations.
            names: set[str] = set()
            target_kernels: list[KernelSpills] = []
            for partition in metadata:
                if not isinstance(partition, str):
                    raise SpillGuardError(f"{target}: malformed final AMDGPU metadata partition")
                for kernel in parse_metadata(partition):
                    if kernel.name in names:
                        raise SpillGuardError(f"{target}: duplicate final kernel metadata: {kernel.name}")
                    names.add(kernel.name)
                    kernels.append(kernel)
                    target_kernels.append(kernel)
            if text_metrics is not None:
                arch = target.rpartition("--")[2] or target
                extracted = _extract_rocm_text_metrics(arch, notes, target_kernels)
                if extracted is None:
                    text_metrics = None
                else:
                    text_metrics.extend(extracted)
    if text_audit_out is not None and text_metrics is not None and output_sha256 is not None:
        try:
            text_audit_out.write_text(json.dumps({
                "schema": RECEIPT_SCHEMA,
                "output_sha256": output_sha256,
                "tool_bin": str(llvm_bin),
                "metrics": text_metrics,
            }), encoding="utf-8")
        except OSError:
            pass
    return kernels


def output_path(command: list[str]) -> Path:
    """Resolve the single CMake compile output, including Ninja response files."""
    arguments: list[str] = []
    for argument in command:
        arguments.extend(shlex.split(Path(argument[1:]).read_text())
                         if argument.startswith("@") else [argument])
    outputs = [arguments[index + 1] for index, argument in enumerate(arguments[:-1])
               if argument in ("-o", "--output-file")]
    outputs.extend(argument.partition("=")[2] for argument in arguments
                   if argument.startswith("--output-file="))
    if len(outputs) != 1 or not outputs[0] or outputs[0] == "-":
        raise SpillGuardError("compiler invocation needs exactly one named object output")
    return Path(outputs[0])


@dataclass(frozen=True)
class StackSlot:
    """One final physical frame slot, classified by LLVM, not guessed from size."""

    kind: str
    size: int


@dataclass
class FunctionAllocation:
    """Union of final frame slots across all compiled targets for one function."""

    slots: list[StackSlot] = field(default_factory=list)
    instances: int = 1


def allocation_evidence(diagnostics: str) -> tuple[dict[str, FunctionAllocation], str]:
    """Extract LLVM's narrow record schema; preserve unrelated diagnostics.

    Early regalloc remarks count SGPR-to-VGPR moves as spills. The final frame
    layout removes those non-memory slots and classifies surviving slots as
    spills, variables or ABI storage, including helpers absent from kernel
    metadata. LLVM emits these YAML records into cached stdout. Never discard
    partial evidence or interpret an unknown slot kind as harmless storage.
    """
    functions: dict[str, FunctionAllocation] = {}

    def consume(match: re.Match[str]) -> str:
        record = match[0]
        fields = dict(re.findall(r"^(Pass|Name|Function):[ \t]*(.*?)[ \t]*$", record, re.M))
        if fields.get("Pass") != "stack-frame-layout":
            return record
        if not fields.get("Function") or fields.get("Name") != "StackLayout":
            raise SpillGuardError("incomplete device allocation record")
        name = shlex.split(fields["Function"])
        if len(name) != 1:
            raise SpillGuardError("invalid device function name")
        entry = functions.setdefault(name[0], FunctionAllocation(instances=0))
        entry.instances += 1
        pending: str | None = None
        for key, value in re.findall(r"^  - (Type|Size):[ \t]*(.*?)[ \t]*$", record, re.M):
            parts = shlex.split(value)
            if len(parts) != 1:
                raise SpillGuardError("invalid device stack slot")
            if key == "Type":
                if pending is not None or parts[0] not in (
                        "Spill", "Fixed", "VariableSized", "Protector", "Variable"):
                    raise SpillGuardError("unknown or incomplete device stack slot type")
                pending = parts[0]
            else:
                if pending is None or not re.fullmatch(r"[0-9]+", parts[0]):
                    raise SpillGuardError("invalid device stack slot size")
                entry.slots.append(StackSlot(pending, int(parts[0])))
                pending = None
        if pending is not None:
            raise SpillGuardError("missing device stack slot size")
        return ""

    remaining = re.sub(r"^--- !\w+\n.*?^\.\.\.\n", consume, diagnostics,
                       flags=re.M | re.S)
    if re.search(r"^Pass:[ \t]*stack-frame-layout[ \t]*$", remaining, re.M):
        raise SpillGuardError("truncated device allocation evidence")
    return functions, remaining


def audit_device_allocations(functions: dict[str, FunctionAllocation],
                             kernels: list[KernelSpills]) -> list[str]:
    """Forbid memory spills; report only proven register-to-register moves.

    Final spill slots are forbidden even in helpers whose callers have zero
    spill counters. Intentional private arrays and ABI argument slots remain
    legal, including when the same function has register-only scalar moves.
    """
    violations = []
    for name, entry in functions.items():
        slots = [slot for slot in entry.slots if slot.kind == "Spill" and slot.size]
        if slots:
            violations.append(f"{name}: {len(slots)} memory spill slots, "
                              f"{sum(slot.size for slot in slots)} bytes")
    reports = []
    for name, required in Counter(kernel.name for kernel in kernels).items():
        if name not in functions or functions[name].instances < required:
            violations.append(f"{name}: missing per-function allocation evidence for {required} targets")
    for kernel in kernels:
        if kernel.sgpr:
            reports.append(f"{kernel.name}: {kernel.sgpr} scalar-to-vector register moves; "
                           "no memory spill")
        if kernel.vgpr:
            # Some AMD architectures can retain vector spills in accumulator
            # registers. The final physical stack, not the early bank counter,
            # is authoritative for whether the movement reaches memory.
            reports.append(f"{kernel.name}: {kernel.vgpr} vector register moves; no memory spill")
    if violations:
        raise SpillGuardError("memory register spills are forbidden; unable to certify:\n  "
                              + "\n  ".join(violations))
    return reports


def preserve_device_diagnostics(command: list[str]) -> list[str]:
    """Keep device-only code-generation flags intact through ccache.

    ccache classifies device/linker selectors as preprocessing/link-only and can
    remove the pair from the real compiler invocation. Final LTO remarks must
    retain their direct stdout routing as well as frontend diagnostic flags.
    ccache's documented per-argument escape preserves the selector and payload
    in compilation and cache identity. Direct invocations need no cache escape.

    :param command: Original compiler/cache argv, without shell interpretation.
    :return: Equivalent argv with opaque device diagnostic arguments retained.
    """
    if not any(Path(argument).name == "ccache" for argument in command):
        return command
    result: list[str] = []
    operand = False
    for argument in command:
        selector = argument in ("-Xarch_device", "-Xoffload-linker")
        if operand or selector or argument.startswith(
                ("-fsave-optimization-record=", "-foptimization-record-",
                 "-Rpass-analysis=stack-frame-layout", "-mllvm=", "-plugin-opt=opt-remarks-filename=")):
            result.append("--ccache-skip")
        result.append(argument)
        # A retained selector must retain its complete operand, even when a
        # caller adds another legitimate device option beside our diagnostics.
        operand = selector
    return result


def merged_device_dependencies(host: str, devices: list[str]) -> str:
    """Join compiler-owned Make prerequisites onto the original object rule.

    Keep escaped path tokens verbatim, including spaces, dollars and colons.
    Additional host phony rules remain intact. One object rule retains the
    caller's original -MT/-MQ spelling without reconstructing escaped targets.
    """
    def first_rule(text: str) -> tuple[str, str, str]:
        line, _, rest = text.replace("\\\n", "").partition("\n")
        escaped = False
        for index, character in enumerate(line):
            if character == ":" and not escaped:
                if not line[:index].strip() or not line[index + 1:].strip():
                    break
                return line[:index + 1], line[index + 1:], rest
            escaped = character == "\\" and not escaped
        raise SpillGuardError("incomplete HIP compiler dependency rule")

    target, prerequisites, rest = first_rule(host)
    for device in devices:
        _, additional, _ = first_rule(device)
        prerequisites += " " + additional.strip()
    return target + prerequisites + "\n" + rest


def compile_hip(command: list[str], output: Path) -> subprocess.CompletedProcess:
    """Authenticate every device preprocessor input before a compiler-cache hit.

    Clang's ordinary HIP preprocessing and depfile describe only the host pass.
    Device-conditional bodies can therefore reuse a stale preprocessed cache
    entry; device-only includes can evade both ccache and Ninja entirely. Each
    selected architecture contributes its actual preprocessed bytes to ccache
    identity and its compiler-owned prerequisites to the final Ninja depfile.
    Private temporary files permit unrestricted parallel builds. Cache hits still
    pass the final spill audit, and unchanged inputs retain ordinary cache hits.
    """
    expanded: list[str] = []
    for argument in command:
        expanded.extend(shlex.split(Path(argument[1:]).read_text())
                        if argument.startswith("@") else [argument])
    cached = Path(expanded[0]).name == "ccache"
    native = expanded[1:] if cached else expanded
    if not native:
        raise SpillGuardError("missing HIP compiler executable")
    base, targets, depfiles = [native[0]], [], []
    index = 1
    while index < len(native):
        argument = native[index]
        if argument in ("-o", "--output-file", "-MF", "-MT", "-MQ", "--offload-arch"):
            if index + 1 == len(native):
                raise SpillGuardError(f"missing HIP compiler operand after {argument}")
            value = native[index + 1]
            if argument == "-MF":
                depfiles.append(Path(value))
            elif argument == "--offload-arch":
                targets.extend(value.split(","))
            index += 2
            continue
        if argument.startswith("--offload-arch="):
            targets.extend(argument.partition("=")[2].split(","))
        elif argument.startswith("-MF"):
            depfiles.append(Path(argument[3:]))
        elif argument not in ("-c", "-MD", "-MMD", "-MP") and not argument.startswith("--output-file="):
            base.append(argument)
        index += 1
    if len(depfiles) != 1 or not targets or any(not target for target in targets) or len(set(targets)) != len(targets):
        raise SpillGuardError("HIP compilation needs one depfile and explicit unique device targets")
    with tempfile.TemporaryDirectory(prefix="llaminar-hip-inputs-") as directory:
        root = Path(directory)

        def preprocess_target(item: tuple[int, str]) -> tuple[dict[str, str], str]:
            number, target = item
            preprocessed, dependency = root / f"device-{number}.i", root / f"device-{number}.d"
            # The HIP driver ignores -MD/-MF in device-only -E mode. Forward
            # dependency ownership to its cc1 frontend explicitly instead.
            preprocess = subprocess.run([
                *base, "--offload-device-only", f"--offload-arch={target}", "-E",
                "-Xclang", "-sys-header-deps",
                "-Xclang", "-dependency-file", "-Xclang", str(dependency),
                "-Xclang", "-MT", "-Xclang", "hip-device-input",
                "-o", str(preprocessed)], capture_output=True, text=True, check=False)
            if preprocess.returncode:
                raise SpillGuardError(f"{target}: device input preprocessing failed:\n{preprocess.stderr}")
            if not preprocessed.is_file() or not preprocessed.stat().st_size or not dependency.is_file():
                raise SpillGuardError(f"{target}: missing preprocessed device input or dependencies")
            with preprocessed.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            return (
                {"target": target, "preprocessed_sha256": digest,
                 "diagnostic_sha256": hashlib.sha256(preprocess.stderr.encode()).hexdigest()},
                dependency.read_text(),
            )

        receipt_root = _receipt_cache_root(expanded) if cached else None
        manifest_key = _hip_input_manifest_key(base, targets) if cached else None
        manifest_hit = (
            _load_hip_input_manifest(receipt_root, manifest_key, targets)
            if receipt_root is not None and manifest_key is not None
            else None
        )
        if manifest_hit is not None:
            identities, dependencies = manifest_hit
        else:
            if len(targets) > 1:
                with ThreadPoolExecutor(max_workers=len(targets)) as executor:
                    processed = list(executor.map(preprocess_target, enumerate(targets)))
            else:
                processed = [preprocess_target((0, targets[0]))]
            identities = [item[0] for item in processed]
            dependencies = [item[1] for item in processed]
        environment = dict(os.environ)
        if cached:
            identity = root / "device-input-identity.json"
            identity.write_text(json.dumps({"contract": "llaminar-hip-device-input-v1",
                                           "devices": identities}, sort_keys=True) + "\n")
            configured = subprocess.run([expanded[0], "--get-config", "extra_files_to_hash"],
                                        capture_output=True, text=True, check=False)
            if configured.returncode:
                raise SpillGuardError(f"cannot authenticate existing ccache extra inputs: {configured.stderr}")
            if os.pathsep in str(identity):
                raise SpillGuardError("HIP identity temporary directory contains the ccache path separator")
            environment["CCACHE_EXTRAFILES"] = os.pathsep.join(
                value for value in (configured.stdout.strip(), str(identity)) if value)
        result = subprocess.run(preserve_device_diagnostics(expanded), text=True,
                                capture_output=True, check=False, env=environment)
        if result.returncode == 0:
            depfiles[0].write_text(merged_device_dependencies(depfiles[0].read_text(), dependencies))
            if cached and manifest_hit is None and manifest_key is not None:
                store_root = _receipt_cache_root(expanded)
                if store_root is not None:
                    recorded_files = _collect_hip_input_file_hashes(dependencies)
                    if recorded_files is not None:
                        _store_hip_input_manifest(
                            store_root, manifest_key, recorded_files, identities, dependencies
                        )
        return result


def main(argv: list[str] | None = None) -> int:
    """Run the canonical compiler/cache chain, then certify its optimized output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llvm-bin", type=Path, required=True)
    parser.add_argument("--config", required=True)
    # Included in the Ninja command identity so editing this guard rechecks cached
    # objects. It is not another certificate or a way to disable enforcement.
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    output: Path | None = None
    try:
        if not command or args.config not in ("Debug", "Release", "Integration"):
            raise SpillGuardError("missing compiler command or unsupported build configuration")
        output = output_path(command)
        result = compile_hip(command, output)
        if result.returncode:
            sys.stdout.write(result.stdout or "")
            sys.stderr.write(result.stderr or "")
            output.unlink(missing_ok=True)
            return result.returncode
        if args.config != "Debug":
            raw_stdout = result.stdout or ""
            functions, diagnostic = allocation_evidence(raw_stdout)
            sys.stdout.write(diagnostic)
            # The YAML above owns frame evidence. Suppress only its duplicate
            # human-readable remarks (both direct cc1 and Clang 24 device-LTO
            # Function: layout headers); unrelated compiler warnings remain visible.
            cleaned_stderr = re.sub(
                r"[^\n]*: remark: \nFunction: .*?\[-Rpass-analysis=stack-frame-layout\]\n"
                r"(?:[ \t]*(?:[0-9]+[ \t]+)?\|[^\n]*\n)*",
                "", result.stderr or "", flags=re.S)
            cleaned_stderr = re.sub(
                r"^[^\n]+:[0-9]+:[0-9]+:[ \t]*\nFunction: [^\n]+\n",
                "", cleaned_stderr, flags=re.M)
            sys.stderr.write(cleaned_stderr)
            receipt_root = _receipt_cache_root(command)
            text_audit_out_raw = os.environ.get(HIP_TEXT_AUDIT_OUT_ENV, "").strip()
            text_audit_out = Path(text_audit_out_raw) if text_audit_out_raw else None
            obj_sha256: str | None = None
            receipt_key: str | None = None
            cached_reports: list[str] | None = None
            if receipt_root is not None or text_audit_out is not None:
                obj_sha256 = _file_sha256(output)
            if receipt_root is not None and obj_sha256 is not None:
                stdout_sha256 = hashlib.sha256(raw_stdout.encode("utf-8")).hexdigest()
                receipt_key = _spill_receipt_key(args.config, args.policy_id, obj_sha256, stdout_sha256)
                cached_reports = _load_spill_receipt(receipt_root, receipt_key)
            if cached_reports is not None:
                reports = cached_reports
            else:
                if text_audit_out is not None:
                    kernels = audit_rocm_object(
                        output,
                        args.llvm_bin,
                        text_audit_out=text_audit_out,
                        output_sha256=obj_sha256,
                    )
                else:
                    kernels = audit_rocm_object(output, args.llvm_bin)
                reports = audit_device_allocations(functions, kernels)
                if receipt_root is not None and receipt_key is not None:
                    _store_spill_receipt(receipt_root, receipt_key, reports)
            for report in reports:
                print(f"GPU spill guard: {report}", file=sys.stderr)
        else:
            sys.stdout.write(result.stdout or "")
            sys.stderr.write(result.stderr or "")
        return 0
    except (OSError, ValueError, KeyError, TypeError, SpillGuardError) as error:
        print(f"GPU spill guard: {output or 'compiler'}: {error}", file=sys.stderr)
        # Do not leave a linkable failed object behind. The cached copy is harmless:
        # every future cache hit must pass this same post-compile authority.
        if output is not None:
            output.unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
