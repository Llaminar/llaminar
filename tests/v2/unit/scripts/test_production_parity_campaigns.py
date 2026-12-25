#!/usr/bin/env python3
## @file test_production_parity_campaigns.py
#  @brief Test discovery, native process retirement, staging and scheduling without devices.
"""Device-free production campaign discovery, staging and watchdog contracts.

Synthetic artifacts cover the canonical matrix without loading models. Deadline
transition proofs use a controlled clock; explicit process-group tests retain
real children to verify cancellation and cleanup independently of that logic.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from test_source_admission_discovery import discovery_session_arguments


REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "run_production_parity_campaigns.py"
TMPFS_SETUP_SCRIPT = (
    REPO_ROOT / "scripts" / "ci" / "setup_production_parity_tmpfs.sh"
)
def load_campaign_module(name: str):
    """Match a script launch's sibling-import scope during explicit importlib loading.

    exec_module does not prepend the script directory as Python's CLI does.
    Supply that scope only while importing; restore the caller's search path
    afterwards. Register the module before exec for dataclasses' normal lookup.
    """
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with mock.patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
        spec.loader.exec_module(module)
    return module


campaigns = load_campaign_module("production_parity_campaigns")


def native_mpi_helper_target() -> str:
    """Import the real selection policy and process helper into a CMake fixture.

    The installed runner carries this CPU-only executable, so these Unit tests
    need neither a compiler nor another implementation of registration or
    launch policy. The extracted add_v2_test retains its actual selector call.
    """
    return (f'include("{REPO_ROOT}/tests/v2/fixtures/cmake/NativeMPISessionOwner.cmake")\n'
            f'include("{REPO_ROOT}/tests/v2/cmake/V2TestTargetSelection.cmake")\n')


def production_parity_sources_without_typed_expansion(repo_root: Path) -> list[str]:
    """Inspect compiled source/header ownership without crediting mere declarations.

    Thin registrations may put their typed matrix factory in quoted local
    headers or linked object libraries. Follow both boundaries once, restricting
    header traversal to test-owned files. The canonical entrypoint declaration
    itself is not evidence that a consumer actually expands its definition.
    """
    cmake_root = repo_root / "tests" / "v2"
    parity_root = cmake_root / "integration" / "parity"
    entrypoint = (parity_root / "ModelParityDefinition.h").resolve()
    cmake = (cmake_root / "CMakeLists.txt").read_text(encoding="utf-8")
    sources_by_target = {
        target: {
            (cmake_root / source).resolve()
            for source in re.findall(r"(?<!\S)[\w./-]+\.cpp(?!\S)", body)
        }
        for target, body in re.findall(
            r"add_(?:executable|library)\(\s*(\w+)\s+(.*?)\)",
            cmake, re.DOTALL | re.IGNORECASE,
        )
    }
    links_by_target: dict[str, set[str]] = {}
    for target, body in re.findall(
        r"target_link_libraries\(\s*(\w+)\s+(.*?)\)",
        cmake, re.DOTALL | re.IGNORECASE,
    ):
        links_by_target.setdefault(target, set()).update(body.split())

    def source_closure(target: str) -> set[Path]:
        """Collect only compiled sources owned by this target's link closure."""
        pending = [target]
        seen: set[str] = set()
        sources: set[Path] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            sources.update(sources_by_target.get(current, set()))
            pending.extend(links_by_target.get(current, set()) - seen)
        return sources

    non_code = re.compile(
        r'(?P<literal>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
        r'|(?P<comment>//[^\n]*|/\*.*?\*/)', re.DOTALL,
    )
    contents_by_path: dict[Path, str] = {}

    def contents_for(path: Path) -> str:
        """Read each shared source/header once without touching model payloads."""
        if path not in contents_by_path:
            contents_by_path[path] = path.read_text(encoding="utf-8")
        return contents_by_path[path]

    parts_by_path: dict[Path, tuple[str, tuple[Path, ...]]] = {}

    def parts_for(path: Path) -> tuple[str, tuple[Path, ...]]:
        """Parse each shared header once while retaining per-target ownership."""
        if path not in parts_by_path:
            contents = contents_for(path)
            # Comments cannot invent an include edge. Preserve quoted strings
            # here because they carry the actual local include target.
            includes = non_code.sub(
                lambda match: match.group(0) if match.lastgroup == "literal" else " ",
                contents,
            )
            dependencies: list[Path] = []
            for name in re.findall(r'^\s*#\s*include\s*"([^"\n]+)"', includes, re.MULTILINE):
                included = (path.parent / name).resolve()
                if included.is_relative_to(cmake_root.resolve()) and included.is_file():
                    dependencies.append(included)
            # Names in comments or strings do not constitute a typed call.
            parts_by_path[path] = (non_code.sub(" ", contents), tuple(dependencies))
        return parts_by_path[path]

    def contract_for(sources: set[Path]) -> str:
        """Follow quoted local includes; cycles and aliases cannot duplicate proof."""
        pending = list(sources)
        seen: set[Path] = set()
        contracts: list[str] = []
        while pending:
            path = pending.pop().resolve()
            if path in seen or path == entrypoint:
                continue
            seen.add(path)
            contract, dependencies = parts_for(path)
            pending.extend(dependencies)
            contracts.append(contract)
        return "\n".join(contracts)

    contracts_by_target = {
        target: contract_for(source_closure(target))
        for target, sources in sources_by_target.items()
        if any(parity_root in path.parents for path in sources)
    }
    offenders: list[str] = []
    for source in sorted(parity_root.rglob("*.cpp")):
        if "ProductionParity" not in contents_for(source):
            continue
        contracts = [
            contracts_by_target[target]
            for target, sources in sources_by_target.items()
            if source.resolve() in sources
        ]
        if not any(
            re.search(r"\bexpandModelParityDefinition\s*\(", contract)
            for contract in contracts
        ):
            offenders.append(str(source.relative_to(repo_root)))
    return offenders


class CampaignModuleImportTests(unittest.TestCase):
    """CLI and explicit importlib consumers use the actual sibling module."""

    def test_importlib_loads_actual_history_sibling_without_leaking_search_path(self):
        """A clean module cache and unrelated cwd cannot hide the original failure."""
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            isolated = [value for value in sys.path
                        if Path(value or previous).resolve() != SCRIPT.parent.resolve()]
            try:
                os.chdir(directory)
                with mock.patch.object(sys, "path", isolated), mock.patch.dict(sys.modules):
                    sys.modules.pop("model_kld_history_replay", None)
                    loaded = load_campaign_module("production_parity_campaigns_isolated_regression")
                    sibling = sys.modules["model_kld_history_replay"]
                    self.assertEqual(Path(sibling.__file__).resolve(), (SCRIPT.parent / "model_kld_history_replay.py").resolve())
                    self.assertIs(loaded.prepare_history_replay, sibling.prepare_history_replay)
                    self.assertEqual(loaded.HANDOFF_FIELDS, sibling.HANDOFF_FIELDS)
                    self.assertEqual(sys.path, isolated)
            finally:
                os.chdir(previous)

    def test_normal_script_cli_help_keeps_history_replay_option(self):
        """The real CLI help imports normally, without discovery/model/backend work."""
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ)
            environment.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=directory,
                env=environment, text=True, capture_output=True, check=True)
            self.assertIn("--history-replay", result.stdout)
            self.assertNotIn("ModuleNotFoundError", result.stderr)


class TypedMatrixSourceOwnershipTests(unittest.TestCase):
    """Thin registrations retain typed ownership across headers/object boundaries."""

    def check_sources(self, files: dict[str, str], *, linked: bool = False) -> list[str]:
        """Inspect a private metadata-only CMake/source tree, without compilation."""
        with tempfile.TemporaryDirectory(prefix="llaminar-parity-source-policy-") as raw:
            root = Path(raw)
            tests = root / "tests" / "v2"
            parity = tests / "integration" / "parity"
            parity.mkdir(parents=True)
            (parity / "ModelParityDefinition.h").write_text(
                "struct ModelParityDefinition {};\n"
                "inline auto expandModelParityDefinition(const ModelParityDefinition &d) { return d; }\n",
                encoding="utf-8",
            )
            cmake = "add_executable(fixture integration/parity/fixture.cpp)\n"
            if "shared.cpp" in files:
                cmake += "add_library(shared OBJECT integration/parity/shared.cpp)\n"
                if linked:
                    cmake += "target_link_libraries(fixture PRIVATE shared)\n"
            (tests / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
            for name, contents in files.items():
                (parity / name).write_text(contents, encoding="utf-8")
            return production_parity_sources_without_typed_expansion(root)

    def test_nested_header_wrapper_owns_actual_typed_expansion(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": '#include "base.h"\nTEST_P(Fixture, ProductionParity) {}\n',
            "base.h": '#include "cases.h"\n',
            "cases.h": '#include "ModelParityDefinition.h"\n'
                'inline auto cases() { ModelParityDefinition d; return expandModelParityDefinition(d); }\n',
        }), [])

    def test_header_cycles_are_bounded_without_losing_the_expansion(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": '#include "base.h"\nTEST_P(Fixture, ProductionParity) {}\n',
            "base.h": '#include "cases.h"\n',
            "cases.h": '#include "base.h"\n#include "ModelParityDefinition.h"\n'
                'inline auto cases() { ModelParityDefinition d; return expandModelParityDefinition(d); }\n',
        }), [])

    def test_canonical_type_header_alone_does_not_prove_expansion(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": '#include "ModelParityDefinition.h"\nTEST_P(Fixture, ProductionParity) {}\n',
        }), ["tests/v2/integration/parity/fixture.cpp"])

    def test_comments_and_strings_do_not_invent_typed_calls(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": 'TEST_P(Fixture, ProductionParity) {}\n'
                '// ModelParityDefinition expandModelParityDefinition(d)\n'
                'const char *diagnostic = "expandModelParityDefinition(d)";\n',
        }), ["tests/v2/integration/parity/fixture.cpp"])

    def test_commented_include_cannot_borrow_an_unused_factory(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": '/*\n#include "cases.h"\n*/\nTEST_P(Fixture, ProductionParity) {}\n',
            "cases.h": 'inline auto cases() { ModelParityDefinition d; return expandModelParityDefinition(d); }\n',
        }), ["tests/v2/integration/parity/fixture.cpp"])

    def test_linked_object_source_can_own_the_typed_expansion(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": 'TEST_P(Fixture, ProductionParity) {}\n',
            "shared.cpp": '#include "ModelParityDefinition.h"\n'
                'auto cases() { ModelParityDefinition d; return expandModelParityDefinition(d); }\n',
        }, linked=True), [])

    def test_unlinked_source_cannot_rescue_a_fixed_fixture(self) -> None:
        self.assertEqual(self.check_sources({
            "fixture.cpp": 'TEST_P(Fixture, ProductionParity) {}\n',
            "shared.cpp": '#include "ModelParityDefinition.h"\n'
                'auto cases() { ModelParityDefinition d; return expandModelParityDefinition(d); }\n',
        }), ["tests/v2/integration/parity/fixture.cpp"])


class EmptyGTestGateTests(unittest.TestCase):
    """Execute CTest's real registration policy without loading any device."""

    def test_stale_filter_cannot_report_a_green_gate(self) -> None:
        """Brief, ordinary and colorized empty GTest runs fail despite exit 0."""
        source = (REPO_ROOT / "tests/v2/CMakeLists.txt").read_text(encoding="utf-8")
        begin = source.index("function(add_v2_test TEST_NAME)")
        end = source.index("endfunction()", begin) + len("endfunction()")
        # Exercise the installed registration function, not a copied regex.
        with tempfile.TemporaryDirectory(prefix="llaminar-empty-gtest-") as directory:
            root = Path(directory)
            printer = root / "gtest_summary.py"
            summaries = [
                "[==========] Running 0 tests from 0 test suites.",
                "[==========] 0 tests from 0 test suites ran. (0 ms total)",
                "\x1b[0;32m[==========] \x1b[m0 tests from 0 test suites ran.",
                "[==========] 1 test from 1 test suite ran. (0 ms total)",
            ]
            printer.write_text(
                f"import sys\nsummaries = {summaries!r}\nprint(summaries[int(sys.argv[1])])\n",
                encoding="utf-8",
            )
            registrations = []
            for index, summary in enumerate(summaries):
                registrations.append(
                    f'add_v2_test(V2_Unit_Summary{index} COMMAND "{sys.executable}" '
                    f'"{printer}" {index} LABELS "V2;Unit" NO_MPI NO_MODELS)'
                )
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\nproject(EmptyGTestGate NONE)\n"
                "enable_testing()\nset(V2_TEST_CORES_PER_SOCKET 1)\nset(V2_TEST_SOCKETS 1)\n"
                + native_mpi_helper_target() + source[begin:end] + "\n" + "\n".join(registrations), encoding="utf-8"
            )
            configured = subprocess.run(
                ["cmake", "-S", str(root), "-B", str(root / "build")],
                text=True, capture_output=True, timeout=10,
            )
            self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
            for index in range(len(summaries)):
                with self.subTest(summary=index):
                    observed = subprocess.run(
                        ["ctest", "--test-dir", str(root / "build"), "--output-on-failure",
                         "-R", f"^V2_Unit_Summary{index}$"],
                        text=True, capture_output=True, timeout=10,
                    )
                    self.assertEqual(observed.returncode, 0 if index == 3 else 8,
                                     observed.stdout + observed.stderr)


    def test_native_selection_rejects_skipped_or_empty_execution(self) -> None:
        """The actual native registration rejects skip summaries, not normal tools.

        Synthetic stdout is emitted by an exit-zero Python child under real
        CTest. No GPU discovery occurs; only the production registration policy
        classifies the declared backend and finalized gate alias.
        """
        source = (REPO_ROOT / "tests/v2/CMakeLists.txt").read_text(encoding="utf-8")
        begin = source.index("function(add_v2_test TEST_NAME)")
        end = source.index("endfunction()", begin) + len("endfunction()")
        cases = [
            ("AllSkipped", "[  SKIPPED ] 9 tests.\n[  PASSED  ] 0 tests.", False),
            ("PartialSkipped", "[  PASSED  ] 2 tests.\n[  SKIPPED ] 1 test.", False),
            ("ColorSkipped", "\x1b[0;33m[  SKIPPED ]\x1b[m One.Native", False),
            ("Empty", "[==========] 0 tests from 0 test suites ran.", False),
            ("Executed", "[==========] 1 test from 1 test suite ran.\n[  PASSED  ] 1 test.", True),
            ("NonGTest", "NATIVE_ACTOR_BYTE_TAIL_TERMINAL_PASS", True),
            ("ExistingFailure", "existing_failure_sentinel", False),
        ]
        with tempfile.TemporaryDirectory(prefix="llaminar-native-gtest-") as directory:
            root = Path(directory)
            printer = root / "summary.py"
            printer.write_text(
                f"import sys\nsummaries = {[case[1] for case in cases]!r}\n"
                "print(summaries[int(sys.argv[1])])\n", encoding="utf-8",
            )
            declarations = []
            expected = []
            for backend in ("CUDA", "ROCm"):
                for index, (suffix, output, passes) in enumerate(cases):
                    name = f"Native{backend}{suffix}"
                    # Deliberately omit preflight at declaration: existing
                    # native aliases acquire their gate label later in CMake.
                    declarations.append(
                        f'add_v2_test({name} COMMAND "{sys.executable}" "{printer}" '
                        f'{index} LABELS "V2;Integration;{backend}" '
                        'MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 5)'
                    )
                    declarations.append(
                        f'set_property(TEST {name} APPEND PROPERTY LABELS ProductionTestPreflight)'
                    )
                    declarations.append(
                        f'set_property(TEST {name} APPEND PROPERTY FAIL_REGULAR_EXPRESSION existing_failure_sentinel)'
                    )
                    expected.append((name, passes))
            # Device-free/backend metadata and ordinary host tests may exercise
            # GTest skip reporting without claiming native execution.
            for label in ("V2;Integration;DeviceFree;CUDA", "V2;Unit;CPU"):
                name = f"Excluded{len(expected)}"
                declarations.append(
                    f'add_v2_test({name} COMMAND "{sys.executable}" "{printer}" '
                    '0 '
                    f'LABELS "{label}" MPI_PROCS 1 NO_MPI NO_MODELS TIMEOUT 5)'
                )
                expected.append((name, True))
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\nproject(NativeGTestGate NONE)\n"
                "enable_testing()\nset(V2_TEST_CORES_PER_SOCKET 1)\nset(V2_TEST_SOCKETS 1)\n"
                + native_mpi_helper_target() + source[begin:end] + "\n"
                + "\n".join(declarations), encoding="utf-8",
            )
            configured = subprocess.run(
                ["cmake", "-S", str(root), "-B", str(root / "build")],
                text=True, capture_output=True, timeout=10,
            )
            self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
            for name, passes in expected:
                with self.subTest(name=name):
                    observed = subprocess.run(
                        ["ctest", "--test-dir", str(root / "build"), "--output-on-failure",
                         "-R", f"^{name}$"], text=True, capture_output=True, timeout=10,
                    )
                    self.assertEqual(observed.returncode, 0 if passes else 8,
                                     observed.stdout + observed.stderr)


class DeviceInventoryGateTests(unittest.TestCase):
    """Prove CMake startup ownership reaches the actual preflight scheduler."""

    def test_owned_mpi_application_words_do_not_change_rank_geometry(self) -> None:
        """Only the delimited native launcher prefix owns rank count."""
        command = ["/build/llaminar_mpi_session", "--session-base", "/build/sessions", "--",
                   "mpirun", "-np", "2", "--", "program", "mpirun", "-np", "99"]
        self.assertEqual(campaigns._preflight_mpi_ranks("owned", command), 2)
        command[4:] = ["python3", "probe.py", "--mpirun", "/usr/bin/mpirun"]
        self.assertIsNone(campaigns._preflight_mpi_ranks("script", command))

    def test_owned_mpi_missing_application_boundary_fails(self) -> None:
        command = ["/build/llaminar_mpi_session", "--session-base", "/build/sessions", "--",
                   "mpirun", "-np", "2", "program"]
        with self.assertRaisesRegex(RuntimeError, "application boundary"):
            campaigns._preflight_mpi_ranks("owned", command)

    def configure_scope(self, directory: Path, scope: str, labels: str,
                        environment: str = "") -> subprocess.CompletedProcess:
        """Compile the real registration helper with a device-free imported executable.

        An imported Python executable supplies only a CMake target identity;
        no command is run. Two filters of the same target must inherit the
        same startup ownership, irrespective of their selected kernel backend.
        """
        source = (REPO_ROOT / "tests/v2/CMakeLists.txt").read_text(encoding="utf-8")
        begin = source.index("function(add_v2_test TEST_NAME)")
        end = source.index("endfunction()", begin) + len("endfunction()")
        registrations = [
            f'add_v2_test(V2_Integration_Inventory_{backend} '
            f'COMMAND $<TARGET_FILE:inventory_probe> --filter={backend} '
            f'LABELS "V2;{labels};{backend};ProductionTestPreflight" '
            f'MPI_PROCS 1 NO_MODELS TIMEOUT 30 {environment})'
            for backend in ("CUDA", "ROCm")
        ]
        (directory / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\nproject(InventoryScopeGate NONE)\n"
            "enable_testing()\nset(V2_TEST_CORES_PER_SOCKET 1)\nset(V2_TEST_SOCKETS 1)\n"
            "add_executable(inventory_probe IMPORTED)\n"
            f'set_target_properties(inventory_probe PROPERTIES IMPORTED_LOCATION "{sys.executable}" '
            f'V2_TEST_DEVICE_SCOPE "{scope}")\n'
            + native_mpi_helper_target() + source[begin:end] + "\n" + "\n".join(registrations), encoding="utf-8"
        )
        return subprocess.run(
            ["cmake", "-S", str(directory), "-B", str(directory / "build")],
            text=True, capture_output=True, timeout=10,
        )

    def test_native_mpi_registration_leaves_selection_to_mpi_and_accepts_explicit_override(self):
        """Inspect real CTest commands/properties; no MPI process is launched."""
        key = 'OMPI_MCA_btl_vader_single_copy_mechanism'
        for selected in (None, 'cma', 'none'):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                authored = '' if selected is None else f'ENVIRONMENT "{key}={selected}"'
                result = self.configure_scope(root, 'DeclaredBackends', 'Integration', authored)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                tests = json.loads(subprocess.check_output(
                    ['ctest', '--test-dir', str(root/'build'), '--show-only=json-v1'], text=True))['tests']
                self.assertEqual(len(tests), 2)
                for test in tests:
                    self.assertNotIn('btl_vader_single_copy_mechanism', test['command'])
                    properties = {item['name']: item['value'] for item in test['properties']}
                    selections = [item for item in properties['ENVIRONMENT'] if item.startswith(key+'=')]
                    self.assertEqual(selections, [] if selected is None else [key+'='+selected])
                    self.assertIn('mpi_leave_pinned', test['command'])
                    self.assertIn('orte_allowed_exit_without_sync', test['command'])

    def test_process_inventory_scope_overrides_backend_specific_filters(self) -> None:
        """Discovery cannot race either vendor's free-memory/graph certificate."""
        for scope in ("FullInventory", "DeclaredBackends"):
            with self.subTest(scope=scope), tempfile.TemporaryDirectory(prefix="llaminar-inventory-scope-") as directory:
                root = Path(directory)
                result = self.configure_scope(root, scope, "Integration")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                registrations = campaigns.discover_production_test_preflight_registrations(root / "build")
                self.assertEqual(len(registrations), 2)
                for registration in registrations:
                    with self.subTest(registration=registration.name):
                        if scope == "FullInventory":
                            self.assertIn("FullDeviceInventory", registration.labels)
                            self.assertEqual(registration.lane, campaigns.PreflightExecutionLane.EXCLUSIVE)
                        else:
                            self.assertNotIn("FullDeviceInventory", registration.labels)
                            self.assertEqual(registration.lane,
                                campaigns.PreflightExecutionLane.CUDA_SOCKET if "CUDA" in registration.labels
                                else campaigns.PreflightExecutionLane.ROCM_SOCKET)

    def test_invalid_scope_and_unit_discovery_fail_at_registration(self) -> None:
        """A typo must not silently drop ownership; Unit may never discover GPUs."""
        for scope, labels, diagnostic in (
            ("FullInventroy", "Integration", "Unknown device scope"),
            ("FullInventory", "Unit", "Device-free Unit target"),
            ("FullInventory", "Integration;DeviceFree", "Device-free integration target"),
        ):
            with self.subTest(scope=scope, labels=labels), tempfile.TemporaryDirectory(prefix="llaminar-inventory-invalid-") as directory:
                result = self.configure_scope(Path(directory), scope, labels)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stdout + result.stderr)

    def test_device_free_integrations_inherit_the_unit_startup_boundary(self) -> None:
        """Real CTest metadata must disable vendor discovery for both host test kinds."""
        for labels in ("Unit", "Integration;DeviceFree"):
            with self.subTest(labels=labels), tempfile.TemporaryDirectory(prefix="llaminar-cpu-scope-") as directory:
                root = Path(directory)
                result = self.configure_scope(root, "DeclaredBackends", labels)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                document = json.loads(subprocess.check_output(
                    ["ctest", "--test-dir", str(root / "build"), "--show-only=json-v1"], text=True))
                self.assertEqual(len(document["tests"]), 2)
                for test in document["tests"]:
                    properties = {item["name"]: item["value"] for item in test["properties"]}
                    self.assertIn("LLAMINAR_FORCE_CPU_ONLY_STARTUP=1", properties["ENVIRONMENT"])

    def test_device_free_startup_cannot_be_overridden_by_local_environment(self) -> None:
        """The registration rejects conflicting intent instead of trusting environment order."""
        for labels in ("Unit", "Integration;DeviceFree"):
            with self.subTest(labels=labels), tempfile.TemporaryDirectory(prefix="llaminar-cpu-conflict-") as directory:
                result = self.configure_scope(Path(directory), "DeclaredBackends", labels,
                    'ENVIRONMENT "LLAMINAR_FORCE_CPU_ONLY_STARTUP=0"')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Device-free test overrides CPU-only startup", result.stdout + result.stderr)

    def test_full_inventory_is_exclusive_for_every_launcher_and_backend(self) -> None:
        """Startup ownership applies to CPU-labelled and non-MPI probes too."""
        for backend in ("CPU", "CUDA", "ROCm"):
            for command in (["probe"], ["mpirun", "-np", "1", "probe"], ["mpirun", "-np", "2", "probe"]):
                with self.subTest(backend=backend, command=command):
                    _, lane = campaigns._preflight_execution_lane(
                        "inventory", frozenset(("Integration", backend, "FullDeviceInventory")),
                        command, ["Integration_Serial"])
                    self.assertEqual(lane, campaigns.PreflightExecutionLane.EXCLUSIVE)


def ctest_document(*names: str) -> str:
    """Build the minimal CTest JSON shape used by discovery."""

    model_path = "/models/test.gguf"
    return json.dumps(
        {
            "tests": [
                {
                    "name": name,
                    "properties": [
                        {
                            "name": "LABELS",
                            "value": [
                                "V2",
                                "Campaign",
                                "ProductionPath",
                                "AllPrecisions",
                                "WholeMatrix75MinuteTarget",
                            ],
                        },
                        {
                            "name": "ENVIRONMENT",
                            "value": [
                                *sorted(campaigns.REQUIRED_CAMPAIGN_ENV),
                                "LLAMINAR_PERF_STATS_FILTER=forward_graph",
                                f"{campaigns.MODEL_MANIFEST_ENV}={model_path}",
                            ],
                        },
                        {
                            "name": "TIMEOUT",
                            "value": campaigns.REGISTERED_TIMEOUT_SECONDS,
                        },
                        {"name": "REQUIRED_FILES", "value": [model_path]},
                        {
                            "name": "WORKING_DIRECTORY",
                            "value": "/workspaces/llaminar",
                        },
                    ],
                    "command": [
                        "v2_integration_parity_fake_single_device_matrix",
                        "--gtest_filter=Suite.ProductionParity/CPU_KV_FP16",
                    ],
                }
                for name in names
            ]
        }
    )


def preflight_ctest_document(*names: str) -> str:
    """Build a model-free Integration registration for preflight discovery."""

    return json.dumps(
        {
            "tests": [
                {
                    "name": name,
                    "properties": [
                        {
                            "name": "LABELS",
                            "value": [
                                "V2",
                                "Integration",
                                campaigns.PRODUCTION_TEST_PREFLIGHT_LABEL,
                            ],
                        },
                        {"name": "TIMEOUT", "value": 30.0},
                    ],
                    "command": ["fake_integration_test"],
                }
                for name in names
            ]
        }
    )


def preflight_registrations(
    *names: str,
    lane: campaigns.PreflightExecutionLane = campaigns.PreflightExecutionLane.HOST,
) -> tuple[campaigns.PreflightRegistration, ...]:
    """Create the typed model-free preflight inventory used by scheduler tests."""

    return tuple(
        campaigns.PreflightRegistration(
            name=name,
            labels=frozenset(("V2", "Integration", campaigns.PRODUCTION_TEST_PREFLIGHT_LABEL)),
            mpi_ranks=None,
            lane=lane,
            ctest_index=index,
        )
        for index, name in enumerate(names, start=1)
    )


def unit_ctest_document(*names: str) -> str:
    """Build a complete model-free Unit registration document."""

    return json.dumps(
        {
            "tests": [
                {
                    "name": name,
                    "properties": [
                        {
                            "name": "LABELS",
                            "value": ["V2", campaigns.PRODUCTION_PARITY_UNIT_LABEL],
                        },
                        {"name": "TIMEOUT", "value": 30.0},
                    ],
                    "command": ["fake_unit_test"],
                }
                for name in names
            ]
        }
    )


class PreflightIndexSelectionTests(unittest.TestCase):
    """Real CTest numeric selection, excluded sentinels and owned selector lifetime."""

    def write_inventory(self, build: Path, names: list[tuple[str, bool]]) -> None:
        """Write native CTest registrations; excluded/model commands fail if executed."""
        build.mkdir(parents=True, exist_ok=True)
        lines = []
        for name, admitted in names:
            command = [sys.executable, str(build / "record.py"), str(build / "executed.jsonl"), name,
                       "0" if admitted or name.startswith("V2_Unit_") else "97"]
            lines.append("add_test(" + " ".join(json.dumps(value) for value in [name, *command]) + ")")
            labels = ("V2;Integration;ProductionTestPreflight" if admitted else
                      "V2;Unit" if name.startswith("V2_Unit_") else "V2;FullModel")
            lines.append("set_tests_properties(" + json.dumps(name) +
                         ' PROPERTIES LABELS ' + json.dumps(labels) + ' TIMEOUT 5)')
        (build / "CTestTestfile.cmake").write_text("\n".join(lines) + "\n")
        (build / "record.py").write_text(
            "import json,sys\nfrom pathlib import Path\n"
            "with Path(sys.argv[1]).open('a') as output: output.write(json.dumps(sys.argv[2])+'\\n')\n"
            "raise SystemExit(int(sys.argv[3]))\n")

    def selected_names(self, build: Path, selector: Path) -> tuple[str, ...]:
        """Read CTest's exact native selection without a regex or label projection."""
        result = subprocess.run(["ctest", "--test-dir", str(build), "--show-only=json-v1", "-I", str(selector)],
                                capture_output=True, text=True, check=False, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return tuple(test["name"] for test in json.loads(result.stdout)["tests"])

    def test_large_literal_inventory_and_original_regex_negative(self) -> None:
        """A >128KiB name inventory selects exactly through the actual legacy -I ABI."""
        with tempfile.TemporaryDirectory(prefix="llaminar-index-large-") as directory:
            build = Path(directory)
            rows = [("V2_Model_FirstSentinel", False)]
            for index in range(1200):
                name = ("V2_Integration_" if index % 3 else "V2_Model_") + f"{index:04d}_" + "literal" * 25 + ".[x](y)+?"
                rows.append((name, index % 3 != 0))
            self.assertGreater(sum(len(name.encode()) for name, _ in rows), 128 * 1024)
            self.write_inventory(build, rows)
            records = campaigns.discover_production_test_preflight_registrations(build)
            expected = {name for name, admitted in rows if admitted}
            self.assertEqual({record.name for record in records}, expected)
            indices = {name: index for index, (name, _) in enumerate(rows, start=1)}
            self.assertTrue(all(record.ctest_index == indices[record.name] for record in records))
            with campaigns._preflight_index_selection(build, records, tuple(sorted(expected))) as selector:
                self.assertEqual(set(self.selected_names(build, selector)), expected)
                self.assertTrue(selector.read_text().startswith("1,0,1,"))
            self.assertFalse(selector.exists())
            # Execute only two actual children; any interspersed excluded/model
            # selection records a sentinel and exits97 rather than silently passing.
            tiny = (records[0].name, records[-1].name)
            with campaigns._preflight_index_selection(build, records, tiny) as selector:
                result = subprocess.run(["ctest", "--test-dir", str(build), "--no-tests=error", "-I", str(selector)],
                                        capture_output=True, text=True, check=False, timeout=10)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.selected_names(build, selector), tiny)
            executed = [json.loads(line) for line in (build / "executed.jsonl").read_text().splitlines()]
            self.assertEqual(executed, list(tiny))
            # Literal old production helper, retained only as this negative oracle.
            # Bound its argv below Linux's single-argument128KiB limit so CTest's
            # own regex compiler, rather than execve, demonstrates the defect.
            def literal_old_preflight_name_regex(names):
                if not names:
                    raise ValueError("preflight CTest selector requires at least one test")
                if len(set(names)) != len(names):
                    raise ValueError("preflight CTest selector contains duplicate tests")
                return "^(" + "|".join(re.escape(name) for name in names) + ")$"
            old = literal_old_preflight_name_regex(tuple(record.name for record in records[:400]))
            self.assertLess(len(old.encode()), 128 * 1024)
            broken = subprocess.run(["ctest", "--test-dir", str(build), "--no-tests=error", "-R", old],
                                    capture_output=True, text=True, check=False, timeout=10)
            self.assertIn("RegularExpression::compile(): Expression too big", broken.stdout + broken.stderr)
            self.assertNotEqual(broken.returncode, 0)
            self.assertEqual([json.loads(line) for line in (build / "executed.jsonl").read_text().splitlines()], list(tiny))

    def test_unfiltered_native_order_survives_alphabetical_receipt_order(self) -> None:
        """Interspersed foreign rows count toward indices, while receipts stay name-sorted."""
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            self.write_inventory(build, [("V2_Model_One", False), ("V2_Integration_Zeta", True),
                                         ("V2_Model_Two", False), ("V2_Integration_Alpha", True)])
            records = campaigns.discover_production_test_preflight_registrations(build)
            self.assertEqual([(record.name, record.ctest_index) for record in records],
                             [("V2_Integration_Alpha", 4), ("V2_Integration_Zeta", 2)])
            with campaigns._preflight_index_selection(build, records, (records[0].name, records[1].name)) as selector:
                self.assertEqual(selector.read_text(), "1,0,1,2,4\n")
                self.assertEqual(set(self.selected_names(build, selector)), {record.name for record in records})

    def test_empty_duplicate_foreign_and_invalid_indices_reject(self) -> None:
        """Invalid index sets cannot become CTest's implicit all-tests/default range."""
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            self.write_inventory(build, [("V2_Model_Excluded", False), ("V2_Integration_A", True), ("V2_Integration_B", True)])
            records = campaigns.discover_production_test_preflight_registrations(build)
            for names in [(), (records[0].name, records[0].name), ("V2_Integration_Foreign",)]:
                with self.subTest(names=names), self.assertRaises(ValueError):
                    with campaigns._preflight_index_selection(build, records, names):
                        self.fail("invalid names admitted")
            from dataclasses import replace
            for index in [0, -1, True, False, 1.5, "2", None]:
                with self.subTest(index=index), self.assertRaises(ValueError):
                    replace(records[0], ctest_index=index)
            with self.assertRaisesRegex(RuntimeError, "duplicate CTest index"):
                with campaigns._preflight_index_selection(build, (records[0], replace(records[1], ctest_index=records[0].ctest_index)),
                                                          (records[0].name, records[1].name)):
                    self.fail("duplicate native index admitted")
            for index in [1, 100000]:
                with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, "stale or foreign"):
                    with campaigns._preflight_index_selection(build, (replace(records[0], ctest_index=index),), (records[0].name,)):
                        self.fail("foreign native index admitted")
            self.assertFalse((build / "executed.jsonl").exists())

    def test_changed_inventory_rejects_stale_indices_before_execution(self) -> None:
        """A once-valid index shifted onto a model sentinel cannot execute it."""
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            rows = [("V2_Model_First", False), ("V2_Integration_A", True)]
            self.write_inventory(build, rows)
            stale = campaigns.discover_production_test_preflight_registrations(build)
            self.write_inventory(build, [("V2_Model_Added", False), *rows])
            with self.assertRaisesRegex(RuntimeError, "stale or foreign"):
                with campaigns._preflight_index_selection(build, stale, (stale[0].name,)):
                    self.fail("stale index admitted")
            current = campaigns.discover_production_test_preflight_registrations(build)
            self.assertEqual(current[0].ctest_index, 3)
            with campaigns._preflight_index_selection(build, current, (current[0].name,)) as selector:
                self.assertEqual(self.selected_names(build, selector), (current[0].name,))
            self.assertFalse((build / "executed.jsonl").exists())

    def test_selector_cleanup_on_validation_and_child_failure(self) -> None:
        """Temporary ownership spans child use and retires even when validation/launch fails."""
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            self.write_inventory(build, [("V2_Integration_A", True)])
            records = campaigns.discover_production_test_preflight_registrations(build)
            with self.assertRaisesRegex(OSError, "child failure"):
                with campaigns._preflight_index_selection(build, records, (records[0].name,)) as selector:
                    self.assertTrue(selector.exists())
                    raise OSError("child failure")
            self.assertFalse(selector.parent.exists())
            observed = []
            def reject(_build, path, _names):
                observed.append(path)
                self.assertTrue(path.exists())
                raise OSError("preview failure")
            with mock.patch.object(campaigns, "_validate_preflight_index_selection", side_effect=reject):
                with self.assertRaisesRegex(OSError, "preview failure"):
                    with campaigns._preflight_index_selection(build, records, (records[0].name,)):
                        self.fail("preview failure admitted")
            self.assertTrue(all(not path.parent.exists() for path in observed))

    def test_parallel_child_launch_failure_retires_before_selector_cleanup(self) -> None:
        """Both files survive actual parallel-helper retirement on its second Popen failure."""
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            self.write_inventory(build, [("V2_Integration_CUDA", True), ("V2_Integration_ROCm", True)])
            discovered = campaigns.discover_production_test_preflight_registrations(build)
            records = (replace(discovered[0], lane=campaigns.PreflightExecutionLane.CUDA_SOCKET),
                       replace(discovered[1], lane=campaigns.PreflightExecutionLane.ROCM_SOCKET))
            paths = []
            first = mock.Mock()
            first.poll.return_value = None
            def launch(command, **_kwargs):
                selector = Path(command[command.index("-I") + 1])
                paths.append(selector)
                self.assertTrue(all(path.exists() for path in paths))
                if len(paths) == 2:
                    raise OSError("second child launch failed")
                return first
            def retire(process):
                self.assertIs(process, first)
                self.assertEqual(len(paths), 2)
                self.assertTrue(all(path.exists() for path in paths))
                first.poll.return_value = -15
                first.returncode = -15
            with (mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=("V2_Unit_Fake",)),
                  mock.patch.object(campaigns, "discover_production_test_preflight_registrations", return_value=records),
                  mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=("0", "1")),
                  mock.patch.object(campaigns, "_run_process", return_value=0),
                  mock.patch.object(campaigns.subprocess, "Popen", side_effect=launch),
                  mock.patch.object(campaigns, "_terminate_process_group", side_effect=retire) as retirement):
                # Numeric preview is independently exercised against real CTest;
                # keep Popen injection scoped to the actual two-child launcher.
                with mock.patch.object(campaigns, "_validate_preflight_index_selection"):
                    with self.assertRaisesRegex(OSError, "second child launch failed"):
                        campaigns.run_production_test_preflight(build, None)
                retirement.assert_called_once_with(first)
            self.assertTrue(all(not path.parent.exists() for path in paths))

    def test_actual_post_build_inventory_is_rediscovered(self) -> None:
        """A real tiny CMake build replaces/renumbers tests before the gate selects indices."""
        import shutil
        with tempfile.TemporaryDirectory(prefix="llaminar-index-rebuild-") as directory:
            root = Path(directory)
            build = root / "build"
            root.joinpath("CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\nproject(SelectorRebuild NONE)\nenable_testing()\n"
                "add_custom_target(v2_unit_gate COMMAND ${CMAKE_COMMAND} -E copy " +
                json.dumps(str(root / "new-tests.cmake")) + " ${CMAKE_BINARY_DIR}/CTestTestfile.cmake)\n"
                "add_custom_target(v2_production_test_preflight_gate)\n")
            result = subprocess.run(["cmake", "-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=" + shutil.which("ninja"),
                                     "-S", str(root), "-B", str(build)], capture_output=True, text=True, check=False, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.write_inventory(build, [("V2_Model_Inserted", False), ("V2_Unit_Actual", False),
                                         ("V2_Model_Excluded", False), ("V2_Integration_New", True), ("V2_Integration_Added", True)])
            (root / "new-tests.cmake").write_text((build / "CTestTestfile.cmake").read_text())
            self.write_inventory(build, [("V2_Unit_Actual", False), ("V2_Integration_Old", True), ("V2_Model_Excluded", False)])
            with mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=None):
                preflight_result = campaigns.run_production_test_preflight(build, 20)
                code = preflight_result.return_code
                names = preflight_result.tests
            self.assertEqual(code, 0)
            self.assertEqual(names, ("V2_Unit_Actual", "V2_Integration_Added", "V2_Integration_New"))
            executed = [json.loads(line) for line in (build / "executed.jsonl").read_text().splitlines()]
            self.assertEqual(set(executed), set(names))
            self.assertEqual(len(executed), len(names))


class ProductionParityCampaignTest(unittest.TestCase):
    def setUp(self) -> None:
        """Mock CTest preview only for scheduler tests with fabricated registrations."""
        self.selected_names = {}
        self.selector_contents = {}
        def observe(_build, selector, names):
            self.selected_names[str(selector)] = names
            self.selector_contents[str(selector)] = selector.read_text()
        preview = mock.patch.object(campaigns, "_validate_preflight_index_selection", side_effect=observe)
        preview.start()
        self.addCleanup(preview.stop)

    def test_qfn_campaign_requires_query_program_observer_domain(self) -> None:
        """Actual discovery admission authenticates explicit CTest filter overrides."""
        test = json.loads(ctest_document("V2_Campaign_CPU_FP16"))["tests"][0]
        test["command"][-1] = (
            "--gtest_filter=Qwen4ExpMain/Qwen4ExpMainParityTest.ProductionParity/CPU0")
        environment = next(prop["value"] for prop in test["properties"]
                           if prop["name"] == "ENVIRONMENT")
        for domains in ("forward_graph", "forward_graph,qsa.query_program_forward_submissions",
                        "forward_graph,not_qsa"):
            with self.subTest(domains=domains):
                environment[:] = [entry for entry in environment
                                  if not entry.startswith("LLAMINAR_PERF_STATS_FILTER=")]
                environment.append("LLAMINAR_PERF_STATS_FILTER=" + domains)
                with self.assertRaisesRegex(ValueError, "required qsa"):
                    campaigns._validate_campaign_registration(test)
        environment[:] = [entry for entry in environment
                          if not entry.startswith("LLAMINAR_PERF_STATS_FILTER=")]
        environment.append("LLAMINAR_PERF_STATS_FILTER=forward_graph,qsa")
        cases, _, _, actual_environment, _ = campaigns._validate_campaign_registration(test)
        self.assertEqual(len(cases), 1)
        self.assertIn("LLAMINAR_PERF_STATS_FILTER=forward_graph,qsa", actual_environment)
        environment.append("LLAMINAR_PERF_STATS_FILTER=forward_graph")
        with self.assertRaisesRegex(ValueError, "required qsa"):
            campaigns._validate_campaign_registration(test)
        environment[-1] = "LLAMINAR_PERF_STATS_FILTER=forward_graph,qsa"
        with self.assertRaisesRegex(ValueError, "required qsa"):
            campaigns._validate_campaign_registration(test)
        # Unrelated canonical model families retain their existing domain contract.
        generic = json.loads(ctest_document("V2_Campaign_CPU_FP16"))["tests"][0]
        campaigns._validate_campaign_registration(generic)

    def test_gpu_adaptive_complete_artifact_names_fit_without_request_identity_loss(self) -> None:
        """The real writer projection accepts all four source-declared cells and both bodies.

        These explicit source-profile values are an independent boundary oracle,
        not another campaign inventory. The C++ canonical expansion regression
        checks every actual parameter and the exact ASCII byte bound. No model,
        subprocess or artifact directory is created here.
        """
        components = set()
        for backend in ("CUDA", "ROCm"):
            for rows, physical_bytes in ((0, 0), (64, 1048576)):
                parameter = (
                    f"Qwen38FlashNext_UDQ4KXL_{backend}0_CPU0_ExpertOverlay_GpuExperts8_"
                    f"NgramAdaptiveVRAMRAMSSD_G{rows}_B{physical_bytes}_A65536_P3of4_"
                    f"H{rows}_B{physical_bytes}_A65536_P3of4_W65536_N1024_"
                    "Static_Ordinal_ActFP32_KVFP16_MTPOff"
                )
                for body in ("ProductionParity", "SnapshotAdmission"):
                    exact = f"Qwen4ExpGPUAdaptive/Qwen4ExpMainParityTest.{body}/{parameter}"
                    component = campaigns._gtest_artifact_directory_name(exact)
                    self.assertLessEqual(len(component.encode("utf-8")), 255)
                    self.assertIn(parameter, component)
                    self.assertNotIn("/", component)
                    self.assertNotIn(component, components)
                    components.add(component)
                    if rows:
                        old = exact.replace("Qwen4ExpGPUAdaptive/", "Qwen4ExpGPUAdaptiveVRAMRAMSSD/", 1)
                        raw_old = re.sub(r'[/\\:*?"<>|]', "_", old.replace(".", "/", 1))
                        self.assertGreater(len(raw_old.encode("utf-8")), 255)
                        bounded_old = Path(campaigns._gtest_artifact_directory_name(old))
                        self.assertEqual(bounded_old.parts[0], "long-identities")
                        self.assertEqual(bounded_old.parts[-1], "artifacts")
                        self.assertTrue(all(len(os.fsencode(part)) <= 255 for part in bounded_old.parts))
        self.assertEqual(len(components), 8)

    def test_long_exact_artifact_paths_preserve_full_identity_and_prefix_neighbors(self) -> None:
        """The existing mirror chunks bytes without hashes or shared cleanup ancestors."""
        prefix = "Qwen4ExpOppositeVendorMTPRetained15Exact/Qwen4ExpMTPExactReplayTest.MTPExactReplay/"
        identities = [prefix + "a" * size for size in (260, 480, 481)]
        paths = [Path(campaigns._gtest_artifact_directory_name(value)) for value in identities]
        self.assertEqual(len(set(paths)), len(identities))
        for original, path in zip(identities, paths):
            self.assertEqual(path.parts[0], "long-identities")
            self.assertEqual(path.parts[-1], "artifacts")
            self.assertTrue(all(len(os.fsencode(part)) <= 255 for part in path.parts))
            self.assertTrue(all(part.startswith("c") for part in path.parts[1:-1]))
            reconstructed = b"".join(os.fsencode(part)[1:] for part in path.parts[1:-1])
            expected = re.sub(r'[/\\:*?"<>|]', "_", original.replace(".", "/", 1))
            self.assertEqual(reconstructed, os.fsencode(expected))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in paths:
                (root / path).mkdir(parents=True)
                (root / path / "original.txt").write_text("original")
            import shutil
            shutil.rmtree(root / paths[0])
            for path in paths[1:]:
                self.assertEqual((root / path / "original.txt").read_text(), "original")
        for left in paths:
            for right in paths:
                if left != right:
                    self.assertNotIn(left, right.parents)

    def test_short_artifact_names_and_reserved_namespace(self) -> None:
        """Short numerical names retain the original sanitizer; reserved encoding remains disjoint."""
        self.assertEqual(campaigns._gtest_artifact_directory_name("Suite.ProductionParity/Original"),
                         "Suite_ProductionParity_Original")
        # A boundary control exercises escaping without changing a canonical case ID.
        with mock.patch.object(campaigns.re, "sub", return_value="long-identities"):
            self.assertEqual(campaigns._gtest_artifact_directory_name("Suite.Method"),
                             "long-identities/clong-identities/artifacts")

    @staticmethod
    def write_canonical_artifacts(directory: Path) -> None:
        """Materialize the smallest schema-valid campaign evidence fixture."""

        directory.mkdir(parents=True)
        for filename, header in campaigns.REQUIRED_CSV_HEADERS.items():
            payload = header + "\n"
            if filename in campaigns.CSV_ARTIFACTS_REQUIRING_DATA:
                columns = next(campaigns.csv.reader([header]))
                row = dict.fromkeys(columns, "value")
                if filename in ("prefill_stages.csv", "decode_stages.csv"):
                    proof_start = columns.index("checkpoint_evidence_kind")
                    row.update({column: "" for column in columns[proof_start:]})
                    row["checkpoint_evidence_kind"] = "compared_values"
                payload += ",".join(row[column] for column in columns) + "\n"
            (directory / filename).write_text(payload, encoding="utf-8")

    @staticmethod
    def typed_stage_fixture(decode: bool) -> list[list[str]]:
        """Describe the writer layout independently of validator constants.

        Integer diagnostics leave floating metrics empty. Failed canonical
        comparisons remain distinct from successful route-conditioned proof.
        """
        distribution = (
            "min,max,mean,stddev,kurtosis,skewness,p95,p99,outlier_frac,"
            "dynamic_range,sparsity,zero_frac,nan_count,inf_count,elements"
        ).split(",")
        columns = ["backend"] + (["step"] if decode else []) + (
            "layer,stage,cosine,cosine_drop,rel_l2,max_abs_diff,snr_db,rmse,"
            "error_entropy,is_routing,routing_overlap,routing_top1_match,"
            "routing_weight_l1"
        ).split(",")
        columns += [prefix + field for prefix in ("llaminar_", "pytorch_")
                    for field in distribution]
        columns += (
            "proof_authority,canonical_passed,route_conditioned_evaluated,"
            "route_conditioned_passed,route_conditioned_cosine,"
            "route_conditioned_rel_l2,route_conditioned_max_abs,"
            "route_weights_max_error,hf_reconstruction_rel_l2,scalar_type,"
            "integer_mismatch_count,passed,checkpoint_evidence_kind,structural_valid,query_empty_reason,history_prompt_rows,"
            "history_decode_rows_before,history_live_rows,history_source_capacity,observed_request_count,observed_prefix_rows,"
            "observed_live_rows,observed_row_capacity,observed_source_capacity,observed_first_required_logical_row,"
            "observed_row_offset,observed_first_row,observed_end_row,observed_payload_row_offset,observed_physical_rows,"
            "observed_repeats_per_row,observed_slice_first_row,observed_payload_rows,observed_payload_columns,"
            "observed_payload_elements,reference_rows,reference_first_row,query_program_observation"
        ).split(",")
        rows = [columns]
        for scalar_type, stage, mismatches, authority, passed in (
            ("INT64", "PLE_HASH_INDICES", "0", "canonical_hf", "1"),
            ("INT32", "QSA_SELECTED_INDICES", "3", "canonical_hf", "0"),
            ("FP32", "MOE_EXPERT_OUT", "", "route_conditioned_hf", "0"),
        ):
            row = dict.fromkeys(columns, "")
            row["checkpoint_evidence_kind"] = "compared_values"
            row.update(backend="CPU0", layer="1", stage=stage,
                       scalar_type=scalar_type, integer_mismatch_count=mismatches,
                       proof_authority=authority, canonical_passed=passed,
                       route_conditioned_evaluated="0", passed=passed)
            if decode:
                row["step"] = "0"
            if scalar_type == "FP32":
                row.update(cosine="0.75", rel_l2="0.25",
                           route_conditioned_evaluated="1",
                           route_conditioned_passed="1",
                           route_conditioned_cosine="0.9999")
            rows.append([row[column] for column in columns])
        return rows

    def write_typed_stage_artifacts(self, directory: Path) -> None:
        """Write independent stage schemas over other canonical fixtures."""
        self.write_canonical_artifacts(directory)
        for decode in (False, True):
            name = "decode_stages.csv" if decode else "prefill_stages.csv"
            with (directory / name).open("w", encoding="utf-8", newline="") as stream:
                campaigns.csv.writer(stream).writerows(self.typed_stage_fixture(decode))

    @staticmethod
    def typed_stage_cell() -> campaigns.CampaignCell:
        """Use a main-only cell without model or MTP execution."""
        return campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=("MatrixSuite.ProductionParity/CPU_KV_FP16",),
        )

    def test_stage_schema_accepts_typed_integer_and_proof_authority_columns(self) -> None:
        """Admit exact writer layouts with blank floating integer metrics."""
        cell = self.typed_stage_cell()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            directory = root / campaigns._gtest_artifact_directory_name(cell.gtest_cases[0])
            self.write_typed_stage_artifacts(directory)
            count, _, errors = campaigns.validate_campaign_artifacts(
                cell, campaigns.time.time_ns(), revision_results_root=root)
            self.assertEqual(errors, ())
            self.assertEqual(count, len(campaigns.REQUIRED_CSV_HEADERS))
            for decode in (False, True):
                name = "decode_stages.csv" if decode else "prefill_stages.csv"
                self.assertEqual(next(campaigns.csv.reader(
                    [campaigns.REQUIRED_CSV_HEADERS[name]])),
                    self.typed_stage_fixture(decode)[0])
                self.assertTrue(campaigns._prior_artifact_file_has_evidence(
                    directory / name, campaigns.REQUIRED_CSV_HEADERS[name],
                    requires_data=True))

    def test_stage_schema_rejects_unknown_missing_duplicate_or_reordered_columns(self) -> None:
        """Reject legacy and invented typed/proof layouts without normalization."""
        cell = self.typed_stage_cell()
        for decode in (False, True):
            for mutation in ("legacy", "unknown", "duplicate", "reorder", "proof"):
                with self.subTest(decode=decode, mutation=mutation), tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    directory = root / campaigns._gtest_artifact_directory_name(cell.gtest_cases[0])
                    self.write_typed_stage_artifacts(directory)
                    rows = self.typed_stage_fixture(decode)
                    if mutation == "legacy":
                        rows = [row[:-3] + row[-1:] for row in rows]
                    elif mutation == "unknown":
                        rows[0][-2] = "unrecognized_mismatch_count"
                    elif mutation == "duplicate":
                        rows[0][-2] = "scalar_type"
                    elif mutation == "reorder":
                        rows[0][-3], rows[0][-2] = rows[0][-2], rows[0][-3]
                    else:
                        rows[0][rows[0].index("proof_authority")] = "proof_source"
                    name = "decode_stages.csv" if decode else "prefill_stages.csv"
                    path = directory / name
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        campaigns.csv.writer(stream).writerows(rows)
                    count, _, errors = campaigns.validate_campaign_artifacts(
                        cell, campaigns.time.time_ns(), revision_results_root=root)
                    self.assertEqual(count, len(campaigns.REQUIRED_CSV_HEADERS) - 1)
                    self.assertEqual(len(errors), 1)
                    self.assertIn(name + " header does not match", errors[0])
                    self.assertFalse(campaigns._prior_artifact_file_has_evidence(
                        path, campaigns.REQUIRED_CSV_HEADERS[name], requires_data=True))

    def test_stage_schema_rejects_malformed_typed_row_width(self) -> None:
        """Keep exact row-width validation after admitting the typed fields."""
        cell = self.typed_stage_cell()
        for decode in (False, True):
            with self.subTest(decode=decode), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                directory = root / campaigns._gtest_artifact_directory_name(cell.gtest_cases[0])
                self.write_typed_stage_artifacts(directory)
                rows = self.typed_stage_fixture(decode)
                rows[1].pop(-2)
                name = "decode_stages.csv" if decode else "prefill_stages.csv"
                with (directory / name).open("w", encoding="utf-8", newline="") as stream:
                    campaigns.csv.writer(stream).writerows(rows)
                _, _, errors = campaigns.validate_campaign_artifacts(
                    cell, campaigns.time.time_ns(), revision_results_root=root)
                self.assertEqual(len(errors), 1)
                self.assertIn(name + " row 2 has the wrong column count", errors[0])

    @mock.patch.object(campaigns, "_run_process", return_value=8)
    def test_typed_stage_schema_keeps_failed_numerical_campaign(self, run_process: mock.Mock) -> None:
        """Valid CSV evidence cannot override the numerical process failure."""
        cell = self.typed_stage_cell()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            directory = root / campaigns._gtest_artifact_directory_name(cell.gtest_cases[0])
            self.write_typed_stage_artifacts(directory)
            before = {path.name: path.read_bytes() for path in directory.iterdir()}
            result = campaigns.run_campaign(Path("unused-build"), cell, 30.0,
                                           artifact_results_root=root)
            self.assertEqual(result.return_code, 8)
            self.assertEqual(result.outcome, "completed")
            self.assertTrue(result.artifact_contract_passed)
            self.assertEqual(result.artifact_errors, ())
            self.assertEqual(result.validated_artifact_file_count,
                             len(campaigns.REQUIRED_CSV_HEADERS))
            self.assertEqual(before, {path.name: path.read_bytes()
                                      for path in directory.iterdir()})
            self.assertEqual(run_process.call_count, 1)
            ledger_path = root / "individual-green.json"
            with self.assertRaisesRegex(ValueError, "refusing to record non-green"):
                campaigns.record_individual_green(ledger_path, cell, result)
            self.assertFalse(ledger_path.exists())

    def test_prefix_restore_schema_requires_cross_epoch_gdn_evidence(self) -> None:
        """Keep the validator synchronized with typed GDN state comparison."""

        columns = next(
            campaigns.csv.reader(
                [campaigns.REQUIRED_CSV_HEADERS["prefix_restore.csv"]]
            )
        )

        self.assertEqual(
            columns[
                columns.index("main_kv_numerically_passed") + 1 :
                columns.index("terminal_hidden_policy")
            ],
            [
                "gdn_state_policy",
                "gdn_numerically_compared",
                "gdn_numerical_payloads",
                "gdn_numerical_elements",
                "gdn_minimum_cosine",
                "gdn_maximum_relative_l2",
                "gdn_maximum_abs",
                "gdn_numerically_passed",
            ],
        )

    def test_prefix_restore_schema_names_the_actual_seed_authority(self) -> None:
        """The cached seed epoch is distinct from the old serial oracle epoch."""
        header = campaigns.REQUIRED_CSV_HEADERS["prefix_restore.csv"]
        columns = next(campaigns.csv.reader([header]))
        seed = columns.index("cached_prefix_moe_movement_epoch")
        self.assertEqual(columns[seed + 1:seed + 9], [
            "shifted_mtp_kv_numerically_compared", "shifted_mtp_kv_exact_prefix_segments",
            "shifted_mtp_kv_numerical_suffix_payloads", "shifted_mtp_kv_numerical_elements",
            "shifted_mtp_kv_minimum_cosine", "shifted_mtp_kv_maximum_relative_l2",
            "shifted_mtp_kv_maximum_abs", "shifted_mtp_kv_numerically_passed",
        ])
        self.assertIn("oracle_moe_movement_epoch", columns)
        self.assertIn("observed_moe_movement_epoch", columns)
        self.assertEqual(columns.count("cached_prefix_moe_movement_epoch"), 1)

    def test_prefix_restore_schema_preserves_explicit_partial_logit_policy(self) -> None:
        """Require the native writer's policy evidence without changing raw cosine fields."""
        cell = self.typed_stage_cell()
        suffix = ["partial_checkpoint_policy", "partial_checkpoint_rows",
                  "partial_checkpoint_maximum_kl", "partial_checkpoint_kl_limit"]
        columns = next(campaigns.csv.reader([campaigns.REQUIRED_CSV_HEADERS["prefix_restore.csv"]]))
        self.assertEqual(columns[-4:], suffix)
        self.assertIn("checkpoint_cosine", columns)
        for mutation in ("complete", "missing_policy", "duplicate", "reorder"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                directory = root / campaigns._gtest_artifact_directory_name(cell.gtest_cases[0])
                self.write_canonical_artifacts(directory)
                emitted = list(columns)
                if mutation == "missing_policy":
                    emitted = emitted[:-4]
                elif mutation == "duplicate":
                    emitted[-1] = emitted[-2]
                elif mutation == "reorder":
                    emitted[-1], emitted[-2] = emitted[-2], emitted[-1]
                path = directory / "prefix_restore.csv"
                with path.open("w", newline="") as stream:
                    writer = campaigns.csv.writer(stream)
                    writer.writerow(emitted)
                    writer.writerow(["value"] * len(emitted))
                _, _, errors = campaigns.validate_campaign_artifacts(
                    cell, campaigns.time.time_ns(), revision_results_root=root)
                if mutation == "complete":
                    self.assertEqual(errors, ())
                else:
                    self.assertTrue(any("prefix_restore.csv header" in error for error in errors))

    @mock.patch.object(campaigns.subprocess, "run")
    def test_complete_unit_inventory_is_discovered_from_ctest(
        self,
        run: mock.Mock,
    ) -> None:
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=unit_ctest_document(
                "V2_Unit_PhysicalMemoryAuthority",
                "V2_Unit_MemoryPlanner",
            ),
            stderr="",
        )

        discovered = campaigns.discover_production_parity_unit_tests(
            Path("build")
        )

        self.assertEqual(
            discovered,
            (
                "V2_Unit_MemoryPlanner",
                "V2_Unit_PhysicalMemoryAuthority",
            ),
        )
        command = run.call_args.args[0]
        self.assertIn("--show-only=json-v1", command)

    @mock.patch.object(campaigns.subprocess, "run")
    def test_unit_inventory_rejects_model_fixture_dependency(
        self,
        run: mock.Mock,
    ) -> None:
        document = json.loads(unit_ctest_document("V2_Unit_Invalid"))
        document["tests"][0]["properties"].append(
            {"name": "FIXTURES_REQUIRED", "value": ["V2_Models"]}
        )
        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=json.dumps(document), stderr=""
        )

        with self.assertRaisesRegex(RuntimeError, "requires a fixture"):
            campaigns.discover_production_parity_unit_tests(Path("build"))

    @mock.patch.object(campaigns.subprocess, "run")
    def test_preflight_inventory_is_discovered_from_model_free_integration_label(
        self,
        run: mock.Mock,
    ) -> None:
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=preflight_ctest_document(
                "V2_Integration_ParityCellLifecycle_MPI2",
                "V2_Integration_ParityCellLifecycle_MPI1",
            ),
            stderr="",
        )

        discovered = campaigns.discover_production_test_preflight_tests(
            Path("build")
        )

        self.assertEqual(
            discovered,
            (
                "V2_Integration_ParityCellLifecycle_MPI1",
                "V2_Integration_ParityCellLifecycle_MPI2",
            ),
        )
        command = run.call_args.args[0]
        self.assertIn("--show-only=json-v1", command)
        self.assertNotIn("-L", command)  # Native indices belong to the unfiltered inventory.

    @mock.patch.object(campaigns.subprocess, "run")
    def test_preflight_inventory_rejects_model_fixture_dependency(
        self,
        run: mock.Mock,
    ) -> None:
        document = json.loads(
            preflight_ctest_document("V2_Integration_InvalidPreflight")
        )
        document["tests"][0]["properties"].append(
            {"name": "FIXTURES_REQUIRED", "value": ["V2_Models"]}
        )
        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=json.dumps(document), stderr=""
        )

        with self.assertRaisesRegex(RuntimeError, "requires a fixture"):
            campaigns.discover_production_test_preflight_tests(Path("build"))

    def test_directed_peer_optional_geometry_uses_original_complete_asymmetric_facts(self):
        """One original directed edge suffices; absent observations never mean false."""
        row = campaigns.PreflightRegistration("V2_Integration_DirectedPeer", frozenset(
            ("HardwareOptional", "CUDA", "Devices2", "DirectedPeerEdge")), 2,
            campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        requirement = campaigns.preflight_optional_hardware_requirements((row,))[row.name]
        self.assertEqual(requirement["peer_access"], "directed-edge")
        def hardware(nodes=(0, 0), available=(False, False)):
            return {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks",
                "devices": [{"backend": "cpu", "ordinal": 0, "numa_node": node} for node in (0, 1)] +
                    [{"backend": "cuda", "ordinal": i, "numa_node": node} for i, node in enumerate(nodes)],
                "directed_peer_access": [{"backend": "cuda", "accessor": a, "peer": b, "available": value}
                    for (a, b), value in zip(((0, 1), (1, 0)), available)]}
        self.assertIsNotNone(campaigns.optional_native_cohort_absence(requirement, hardware()))
        for direction in ((True, False), (False, True)):
            self.assertIsNone(campaigns.optional_native_cohort_absence(requirement, hardware(available=direction)))
        self.assertIsNotNone(campaigns.optional_native_cohort_absence(requirement,
            hardware(nodes=(0, 1), available=(True, True))))
        missing_cpu = hardware(available=(True, False)); missing_cpu["devices"].pop(1)
        self.assertIsNotNone(campaigns.optional_native_cohort_absence(requirement, missing_cpu))
        unknown_cpu = hardware(available=(True, False)); unknown_cpu["devices"][1]["numa_node"] = -1
        with self.assertRaisesRegex(ValueError, "identity"):
            campaigns.optional_native_cohort_absence(requirement, unknown_cpu)
        for mutate in (lambda h: h.pop("directed_peer_access"),
                       lambda h: h["directed_peer_access"].pop(),
                       lambda h: h["directed_peer_access"].append(dict(h["directed_peer_access"][0])),
                       lambda h: h["directed_peer_access"][0].update(peer=99),
                       lambda h: h["directed_peer_access"][0].update(peer=0)):
            malformed = hardware(); mutate(malformed)
            with self.assertRaisesRegex(ValueError, "peer"):
                campaigns.optional_native_cohort_absence(requirement, malformed)
        later = hardware()
        later["devices"] += [{"backend": "cuda", "ordinal": i, "numa_node": 1} for i in (2, 3)]
        later["directed_peer_access"] = [{"backend": "cuda", "accessor": a, "peer": b,
            "available": a == 3 and b == 2} for a in range(4) for b in range(4) if a != b]
        self.assertIsNone(campaigns.optional_native_cohort_absence(requirement, later))
        for changed in ({"degree": 1}, {"mpi_ranks": 0}, {"peer_access": "clique"},
                        {"locality": "two-distinct-numa-local-ranks"}):
            with self.assertRaises(ValueError):
                campaigns.validate_optional_native_cohort_requirement({**requirement, **changed})
        campaigns.validate_optional_native_cohort_requirement({**requirement, "degree": 3, "mpi_ranks": 1})

    def test_no_peer_pair_requires_two_original_absent_directions_and_one_owner(self):
        """No native edge is disabled: qualify only an observed bidirectionally absent pair."""
        row = campaigns.PreflightRegistration("V2_Integration_NoPeerPair", frozenset(
            ("HardwareOptional", "CUDA", "Devices2", "NoDirectedPeerPair")), 2,
            campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        requirement = campaigns.preflight_optional_hardware_requirements((row,))[row.name]
        self.assertEqual(requirement["peer_access"], "no-directed-pair")
        def hardware(available=(False, False), nodes=(0, 0)):
            return {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks",
                "devices": [{"backend": "cpu", "ordinal": 0, "numa_node": node} for node in (0, 1)] +
                    [{"backend": "cuda", "ordinal": ordinal, "numa_node": node}
                     for ordinal, node in zip((3, 9), nodes)],
                "directed_peer_access": [{"backend": "cuda", "accessor": a, "peer": b, "available": value}
                    for (a, b), value in zip(((3, 9), (9, 3)), available)]}
        original = hardware()
        self.assertIsNone(campaigns.optional_native_cohort_absence(requirement, original))
        reordered = hardware()
        reordered["devices"].reverse()
        reordered["directed_peer_access"].reverse()
        self.assertIsNone(campaigns.optional_native_cohort_absence(requirement, reordered))
        for available in ((True, False), (False, True), (True, True)):
            self.assertIsNotNone(campaigns.optional_native_cohort_absence(requirement, hardware(available)))
        self.assertIsNotNone(campaigns.optional_native_cohort_absence(requirement, hardware(nodes=(0, 1))))
        later = hardware((True, True))
        later["devices"] += [{"backend": "cuda", "ordinal": ordinal, "numa_node": 1} for ordinal in (14, 21)]
        later["directed_peer_access"] = [{"backend": "cuda", "accessor": a, "peer": b,
            "available": {a, b} != {14, 21}} for a in (3, 9, 14, 21) for b in (3, 9, 14, 21) if a != b]
        self.assertIsNone(campaigns.optional_native_cohort_absence(requirement, later))
        for mutate in (lambda h: h.pop("directed_peer_access"),
                       lambda h: h["directed_peer_access"].pop(),
                       lambda h: h["directed_peer_access"].append(dict(h["directed_peer_access"][0])),
                       lambda h: h["directed_peer_access"][0].update(peer=99)):
            malformed = hardware(); mutate(malformed)
            with self.assertRaisesRegex(ValueError, "peer"):
                campaigns.optional_native_cohort_absence(requirement, malformed)
        with self.assertRaises(ValueError):
            campaigns.validate_optional_native_cohort_requirement({**requirement, "degree": 3})
        conflicting = campaigns.PreflightRegistration(row.name, row.labels | {"DirectedPeerEdge"},
            row.mpi_ranks, row.lane, row.ctest_index)
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            campaigns.preflight_optional_hardware_requirements((conflicting,))

    def test_optional_mixed_families_authenticate_original_local_and_distinct_rank_geometry(self):
        """Visible vendor counts cannot admit a fictional original local GPU owner."""
        local_name = "V2_Integration_MixedLocalTransfer"
        remote_name = "V2_Integration_MixedRankTransfer"
        labels = frozenset(("Integration", "ProductionTestPreflight", "HardwareOptional",
                            "CUDA", "ROCm", "Devices2", "CUDADevices1", "ROCmDevices1"))
        rows = (campaigns.PreflightRegistration(local_name, labels, 2,
                    campaigns.PreflightExecutionLane.EXCLUSIVE, 1),
                campaigns.PreflightRegistration(remote_name, labels | {"DistinctNUMARanks"}, 2,
                    campaigns.PreflightExecutionLane.EXCLUSIVE, 2))
        requirements = campaigns.preflight_optional_hardware_requirements(rows)
        self.assertEqual(requirements[local_name],
            {"backend_degrees": {"cuda": 1, "rocm": 1}, "mpi_ranks": 2,
             "locality": "original-numa-local-rank"})
        self.assertEqual(requirements[remote_name]["locality"], "two-distinct-numa-local-ranks")
        cpus = [{"backend": "cpu", "ordinal": 0, "numa_node": node} for node in (7, 11)]
        def hardware(cuda_node, rocm_node):
            return {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                *cpus, {"backend": "cuda", "ordinal": 3, "numa_node": cuda_node, "uuid": "original-cuda"},
                {"backend": "rocm", "ordinal": 9, "numa_node": rocm_node, "uuid": "original-rocm"}]}
        for cuda, rocm, selected in ((7, 11, [remote_name]), (11, 7, [remote_name]),
                                    (7, 7, [local_name]), (11, 11, [local_name]),
                                    (-1, 11, []), (7, -1, []), (7, 13, []), (13, 13, [])):
            with self.subTest(cuda=cuda, rocm=rocm):
                result = campaigns.preflight_hardware_qualification(
                    (local_name, remote_name), requirements, hardware(cuda, rocm))
                self.assertEqual(result["selected"], selected)
                campaigns.validate_preflight_qualification([local_name, remote_name], result)
                for name in set((local_name, remote_name)) - set(selected):
                    self.assertEqual(result["unqualified"][name]["qualification"], "hardware-ineligible-unqualified")
                forged = {**result, "selected": [local_name, remote_name], "unqualified": {}}
                with self.assertRaises(ValueError):
                    campaigns.validate_preflight_qualification([local_name, remote_name], forged)
        observed = hardware(7, 11)
        observed["devices"] = [device for device in observed["devices"]
                               if device["backend"] != "cpu" or device["numa_node"] == 7]
        self.assertFalse(campaigns.preflight_hardware_qualification(
            (local_name, remote_name), requirements, observed)["selected"])

    def test_optional_local_ordinal_zero_requires_exact_isa(self):
        name = "V2_Integration_CUDA_DeepSeekV4GroupedCompensatedHCMixerReplay"
        labels = frozenset(("CUDA", "HardwareOptional", "Devices1", "LocalHostDevices",
                            "LocalHostOrdinal0", "NativeISA-sm_90"))
        def row(labels, ranks=None):
            return campaigns.PreflightRegistration(name, labels, ranks,
                campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        requirements = campaigns.preflight_optional_hardware_requirements((row(labels),))
        self.assertEqual(requirements[name], {"backend": "cuda", "degree": 1,
            "locality": "local-host", "native_isa": "sm_90", "ordinal": 0})
        for zero, selected in (("sm_90", [name]), ("sm_89", []), ("sm_90a", []), ("sm_100", []), (None, [])):
            with self.subTest(zero=zero):
                hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                    {"backend": "cuda", "ordinal": 1, "numa_node": 7, "uuid": "peer", "native_isa": "sm_90"}]}
                if zero is not None:
                    hardware["devices"].append({"backend": "cuda", "ordinal": 0,
                        "numa_node": -1, "uuid": "zero", "native_isa": zero})
                result = campaigns.preflight_hardware_qualification((name,), requirements, hardware)
                self.assertEqual(result["selected"], selected)
                if not selected:
                    with self.assertRaises(ValueError):
                        campaigns.validate_preflight_qualification([name], {**result, "selected": [name], "unqualified": {}})
        for invalid in (row(labels - {"LocalHostDevices"}), row(labels - {"NativeISA-sm_90"}),
                        row(labels, 1), row((labels - {"Devices1"}) | {"Devices2"}),
                        row(labels | {"NUMALocalOrdinal0"})):
            with self.assertRaises(RuntimeError):
                campaigns.preflight_optional_hardware_requirements((invalid,))

    def test_portable_cuda_excludes_split_capability_before_launch(self):
        name = "V2_Integration_CUDA_DeepSeekV4PortablePreSumReplay"
        labels = frozenset(("CUDA", "HardwareOptional", "Devices1", "LocalHostDevices",
                            "LocalHostOrdinal0", "NativeISAExcept-sm_90"))
        def row(labels, ranks=None):
            return campaigns.PreflightRegistration(name, labels, ranks,
                campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        requirements = campaigns.preflight_optional_hardware_requirements((row(labels),))
        self.assertEqual(requirements[name], {"backend": "cuda", "degree": 1,
            "locality": "local-host", "excluded_cuda_capability": "sm_90", "ordinal": 0})
        for zero in (None, "sm_90", "sm_90a", "sm90", "sm_80", "sm_89", "sm_100", "sm_121"):
            with self.subTest(zero=zero):
                hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                    {"backend": "cuda", "ordinal": 1, "numa_node": 7, "uuid": "peer", "native_isa": "sm_86"}]}
                if zero is not None:
                    hardware["devices"].append({"backend": "cuda", "ordinal": 0,
                        "numa_node": -1, "uuid": "zero", "native_isa": zero})
                result = campaigns.preflight_hardware_qualification((name,), requirements, hardware)
                eligible = zero in ("sm_80", "sm_89", "sm_100", "sm_121")
                self.assertEqual(result["selected"], [name] if eligible else [])
                if not eligible:
                    with self.assertRaises(ValueError):
                        campaigns.validate_preflight_qualification([name], {**result, "selected": [name], "unqualified": {}})
        for invalid in (row(labels - {"LocalHostOrdinal0"}), row(labels | {"NativeISA-sm_86"}),
                        row(labels, 1), row((labels - {"Devices1"}) | {"Devices2"}),
                        row((labels - {"CUDA"}) | {"ROCm"}),
                        row((labels - {"NativeISAExcept-sm_90"}) | {"NativeISAExcept-sm_90a"})):
            with self.assertRaises(RuntimeError):
                campaigns.preflight_optional_hardware_requirements((invalid,))
        for target in ("", "garbage", "gfx906", "sm_bad"):
            hardware["devices"][-1]["native_isa"] = target
            with self.assertRaises(ValueError):
                campaigns.preflight_hardware_qualification((name,), requirements, hardware)

    def test_original_gpu_bootstrap_address_and_independent_reporters(self):
        """A visible peer cannot supply ordinal zero's identity; independent reporters may share a NUMA node."""
        lane = campaigns.PreflightExecutionLane.EXCLUSIVE
        bootstrap = campaigns.PreflightRegistration("V2_Integration_Bootstrap", frozenset(
            ("CUDA", "HardwareOptional", "Devices1", "NUMALocalOrdinal0")), 1, lane, 1)
        reporters = campaigns.PreflightRegistration("V2_Integration_Reporters", frozenset(
            ("CUDA", "ROCm", "HardwareOptional", "Devices2", "CUDADevices1", "ROCmDevices1",
             "IndependentNUMAReporters")), 3, lane, 2)
        requirements = campaigns.preflight_optional_hardware_requirements((bootstrap, reporters))
        for cuda, rocm, selected in ((-1, -1, []), (-1, 11, ["V2_Integration_Reporters"]),
                                     (7, 7, ["V2_Integration_Bootstrap", "V2_Integration_Reporters"]), (7, 11, ["V2_Integration_Bootstrap", "V2_Integration_Reporters"])):
            hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                {"backend": "cpu", "ordinal": 0, "numa_node": node} for node in (7, 11)] + [
                {"backend": "cuda", "ordinal": 0, "numa_node": cuda},
                {"backend": "cuda", "ordinal": 1, "numa_node": 7},
                {"backend": "rocm", "ordinal": 0, "numa_node": rocm}]}
            with self.subTest(cuda=cuda, rocm=rocm):
                result = campaigns.preflight_hardware_qualification(("V2_Integration_Bootstrap", "V2_Integration_Reporters"), requirements, hardware)
                self.assertEqual(result["selected"], selected)
                if cuda == 7 and rocm == 11:
                    # Two distinct active reporters consume both processes.
                    busy = {**requirements["V2_Integration_Reporters"], "mpi_ranks": 2}
                    self.assertIsNotNone(campaigns.optional_native_cohort_absence(busy, hardware))
        with self.assertRaisesRegex(ValueError, "ordinal"):
            campaigns.validate_optional_native_cohort_requirement({**requirements["V2_Integration_Bootstrap"], "ordinal": 1})

    def test_optional_rank_populations_preserve_distinct_original_owners(self):
        """Unequal native domains cannot borrow cards from another original NUMA owner."""
        name = "V2_Integration_OriginalUnequalRanks"
        def row(first, second):
            return campaigns.PreflightRegistration(name, frozenset(("HardwareOptional", "ROCm",
                "DistinctNUMARanks", f"Devices{first + second}", f"RankSizes{first}x{second}")),
                2, campaigns.PreflightExecutionLane.EXCLUSIVE, 2)
        for first, second in ((1, 1), (2, 4), (3, 5), (7, 2)):
            requirement = campaigns.preflight_optional_hardware_requirements((row(first, second),))[name]
            self.assertEqual(requirement["rank_sizes"], [first, second])
            hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                *({"backend": "cpu", "ordinal": 0, "numa_node": node} for node in (7, 11)),
                *({"backend": "rocm", "ordinal": 3 * ordinal + offset, "numa_node": node}
                  for node, count, offset in ((7, first, 1), (11, second, 100)) for ordinal in range(count))]}
            self.assertEqual(campaigns.preflight_hardware_qualification((name,), {name: requirement}, hardware)["selected"], [name])
            for device in hardware["devices"]:
                if device["backend"] == "rocm":
                    device["numa_node"] = 7
            self.assertFalse(campaigns.preflight_hardware_qualification((name,), {name: requirement}, hardware)["selected"])
        for requirement in ({"backend": "rocm", "degree": 6, "locality": "two-distinct-numa-local-ranks", "rank_sizes": [2, 3], "mpi_ranks": 2},
                            {"backend": "rocm", "degree": 6, "locality": "two-distinct-numa-local-ranks", "rank_sizes": [2, 4], "mpi_ranks": 1}):
            with self.assertRaises(ValueError):
                campaigns.validate_optional_native_cohort_requirement(requirement)

    def test_process_owned_cross_vendor_replay_uses_one_local_process(self):
        """Direct cross-vendor runs qualify the real local pair with no MPI launcher."""
        name = "V2_Integration_CrossVendorLocal"
        args = ["llaminar_mpi_session", "--session-base", "/sessions", "--",
                "python3", "run_cohort_original_cases.py", "/native", "--gtest_filter=Pair.*"]
        labels = frozenset(("CUDA", "ROCm", "HardwareOptional", "LocalHostDevices",
                            "Devices2", "CUDADevices1", "ROCmDevices1"))
        ranks, lane = campaigns._preflight_execution_lane(name, labels, args, [])
        self.assertIsNone(ranks)
        row = campaigns.PreflightRegistration(name, labels, ranks, lane, 1)
        self.assertEqual(campaigns.preflight_optional_hardware_requirements((row,))[name],
                         {"locality": "local-host", "backend_degrees": {"cuda": 1, "rocm": 1},
                          "mpi_ranks": 1})

    def test_optional_mixed_family_degrees_are_generic_and_fail_closed(self):
        """Positive per-family widths are exact; the legacy receipt arm remains strict."""
        name = "V2_Integration_ArbitraryMixedLocal"
        def registration(cuda, rocm):
            return campaigns.PreflightRegistration(name, frozenset((
                "HardwareOptional", "CUDA", "ROCm", f"Devices{cuda + rocm}",
                f"CUDADevices{cuda}", f"ROCmDevices{rocm}")), 2,
                campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        for cuda, rocm in ((1, 1), (1, 3), (4, 4), (5, 2), (3, 9)):
            row = registration(cuda, rocm)
            requirement = campaigns.preflight_optional_hardware_requirements((row,))[name]
            self.assertEqual(requirement["backend_degrees"], {"cuda": cuda, "rocm": rocm})
            hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                *({"backend": "cpu", "ordinal": 0, "numa_node": node} for node in (7, 11)),
                *({"backend": family, "ordinal": 3 * ordinal + 1, "numa_node": 11}
                  for family, degree in (("cuda", cuda), ("rocm", rocm)) for ordinal in range(degree))]}
            self.assertEqual(campaigns.preflight_hardware_qualification(
                (name,), {name: requirement}, hardware)["selected"], [name])
            hardware["devices"].pop()
            self.assertEqual(campaigns.preflight_hardware_qualification(
                (name,), {name: requirement}, hardware)["selected"], [])
        row = registration(1, 3)
        for labels, ranks in (
            (row.labels - {"HardwareOptional"}, 2), (row.labels - {"CUDADevices1"}, 2),
            (row.labels | {"CUDADevices2"}, 2), (row.labels | {"NativeISA-gfx906"}, 2),
            (row.labels | {"StageSizes1x3"}, 2),
            (row.labels - {"Devices4"} | {"Devices3"}, 2),
            (row.labels - {"ROCmDevices3"} | {"ROCmDevices0"}, 2),
            (row.labels - {"CUDADevices1"} | {"CUDADevices01"}, 2),
            (row.labels, None), (row.labels | {"DistinctNUMARanks"}, 1)):
            invalid = campaigns.PreflightRegistration(name, labels, ranks,
                campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
            with self.subTest(labels=labels, ranks=ranks), self.assertRaisesRegex(RuntimeError, "optional|HardwareOptional"):
                campaigns.preflight_optional_hardware_requirements((invalid,))
        requirement = campaigns.preflight_optional_hardware_requirements((row,))[name]
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            {"backend": "cpu", "ordinal": 0, "numa_node": 7}]}
        for invalid in ({**requirement, "degree": 4},
                        {**requirement, "backend_degrees": {"cuda": True, "rocm": 3}},
                        {**requirement, "backend_degrees": {"cuda": 1, "rocm": 0}},
                        {**requirement, "backend_degrees": {"cuda": 1}},
                        {**requirement, "backend_degrees": {"cpu": 1, "rocm": 3}},
                        {**requirement, "mpi_ranks": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                campaigns.preflight_hardware_qualification((name,), {name: invalid}, hardware)

    def test_optional_native_geometry_uses_actual_inventory_and_keeps_required_cells_strict(self):
        """Original scheduler selects exact eligible indices and retains all absent cases in its receipt."""
        rows = []
        for backend, degrees in (("CUDA", (2, 4, 8)), ("ROCm", (2, 4, 8))):
            for degree in degrees:
                for source in (0, degree - 1):
                    optional = (backend, degree) in (("CUDA", 4), ("CUDA", 8), ("ROCm", 8))
                    labels = {"Integration", "ProductionTestPreflight", backend, f"Devices{degree}"}
                    if optional:
                        labels.add("HardwareOptional")
                    rows.append(campaigns.PreflightRegistration(
                        f"V2_Integration_NativeCompleted_{backend}_Addressed{degree}Source{source}Replay",
                        frozenset(labels), 1, campaigns.PreflightExecutionLane.EXCLUSIVE, len(rows) + 2))
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            {"backend": backend, "ordinal": ordinal, "numa_node": 0}
            for backend, count in (("cuda", 2), ("rocm", 5)) for ordinal in range(count)]}
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=("V2_Unit_A",)), \
             mock.patch.object(campaigns, "discover_production_test_preflight_registrations", return_value=tuple(rows)), \
             mock.patch.object(campaigns, "observe_preflight_hardware", return_value=hardware) as observe, \
             mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=None), \
             mock.patch.object(campaigns, "_run_process", return_value=0):
            result = campaigns.run_production_test_preflight(Path(directory), None,
                artifact_directory=Path(directory) / "evidence")
            self.assertEqual(result.return_code, 0)
            self.assertEqual(len(result.tests), 13)
            self.assertEqual(len(result.qualification["unqualified"]), 6)
            self.assertEqual(len(result.qualification["selected"]), 7)
            executed = set().union(*(set(names) for names in self.selected_names.values()))
            self.assertEqual(executed, set(result.qualification["selected"]) - {"V2_Unit_A"})
            self.assertFalse(executed & set(result.qualification["unqualified"]))
            observe.assert_called_once()
            report = json.loads((Path(directory) / "evidence/prerequisites.json").read_text())
            self.assertEqual(report["preflight_qualification"], result.qualification)
            campaigns.validate_preflight_qualification(list(result.tests), result.qualification)
        # Losing a required board does not silently turn required2 or ROCm4 into absence.
        missing_required = {**hardware, "devices": [d for d in hardware["devices"]
            if (d["backend"] == "cuda" and d["ordinal"] == 0) or
               (d["backend"] == "rocm" and d["ordinal"] < 3)]}
        tests = tuple(row.name for row in rows)
        required = campaigns.preflight_optional_hardware_requirements(rows)
        q = campaigns.preflight_hardware_qualification(tests, required, missing_required)
        for row in rows:
            if "HardwareOptional" not in row.labels:
                self.assertIn(row.name, q["selected"])
        all_present = {**hardware, "devices": [{"backend": b, "ordinal": i, "numa_node": 0}
            for b in ("cuda", "rocm") for i in range(8)]}
        self.assertFalse(campaigns.preflight_hardware_qualification(tests, required, all_present)["unqualified"])

    def test_optional_native_geometry_rejects_bad_hardware_and_dropped_receipt_evidence(self):
        """Actual schema/identity reader and receipt validator reject ambiguous or erased proof."""
        name = "V2_Integration_NativeCompleted_CUDA_Addressed4Source0Replay"
        tests = ("V2_Unit_A", name)
        required = {name: {"backend": "cuda", "degree": 4, "locality": "original-numa-local-rank"}}
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            {"backend": "cuda", "ordinal": 0, "numa_node": 0},
            {"backend": "cuda", "ordinal": 1, "numa_node": 0}]}
        q = campaigns.preflight_hardware_qualification(tests, required, hardware)
        # Native coordinates select real cohort positions; sparse physical ordinals are valid.
        gap = {**hardware, "devices": [{"backend": "cuda", "ordinal": i, "numa_node": 0}
            for i in (0, 1, 4, 5)]}
        gap_q = campaigns.preflight_hardware_qualification(tests, required, gap)
        self.assertFalse(gap_q["unqualified"])
        split = {**hardware, "devices": [{"backend": "cuda", "ordinal": i,
            "numa_node": i // 2} for i in range(4)]}
        split_q = campaigns.preflight_hardware_qualification(tests, required, split)
        self.assertEqual(split_q["unqualified"][name]["observed_numa_cohorts"], [
            {"numa_node": 0, "ordinals": [0, 1]}, {"numa_node": 1, "ordinals": [2, 3]}])
        self.assertEqual(split_q["selected"], ["V2_Unit_A"])
        unknown = {**hardware, "devices": [{"backend": "cuda", "ordinal": i,
            "numa_node": -1} for i in range(4)]}
        unknown_q = campaigns.preflight_hardware_qualification(tests, required, unknown)
        self.assertEqual(unknown_q["unqualified"][name]["unknown_locality_ordinals"], [0, 1, 2, 3])
        from production_artifacts import validate_preflight_qualification
        validate_preflight_qualification(list(tests), split_q)
        with self.assertRaises(ValueError):
            validate_preflight_qualification(list(tests), {**split_q, "selected": list(tests), "unqualified": {}})
        from production_artifacts import validate_prerequisites
        report = {"preflight_return_code": 0, "preflight_tests": list(tests),
            "preflight_test_count": len(tests), "preflight_qualification": q}
        validate_prerequisites(report)
        for mutation in (None, {**q, "selected": list(tests)}, {**q, "unqualified": {}},
                         {**q, "registered": list(tests)[1:]}, {**q, "schema": True}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_prerequisites({**report, "preflight_qualification": mutation})
        for mutation in ({}, {**hardware, "devices": hardware["devices"] * 2},
                         {**hardware, "scope": "filtered"}):
            with self.subTest(hardware=mutation), self.assertRaises(ValueError):
                campaigns.preflight_hardware_qualification(tests, required, mutation)
        generic = campaigns.PreflightRegistration(name,
            frozenset(("HardwareOptional", "ROCm", "Devices4")), 1,
            campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        self.assertEqual(campaigns.preflight_optional_hardware_requirements((generic,))[name],
                         {"backend": "rocm", "degree": 4, "locality": "original-numa-local-rank"})

    def test_optional_observed_pipeline_isa_selects_exact_original_cohort(self):
        """Seven gfx906 boards plus a different ISA cannot certify EP4+EP4."""
        name = "V2_Integration_MoEPipelinePreparation_MI50_EP4_MI50_EP4_Ordinal_Static_DisabledMTP"
        labels = frozenset(("Integration", "ProductionTestPreflight", "HardwareOptional",
                            "ROCm", "Devices8", "NativeISA-gfx906", "StageSizes4x4"))
        row = campaigns.PreflightRegistration(name, labels, 2, campaigns.PreflightExecutionLane.EXCLUSIVE, 3)
        host = campaigns.PreflightRegistration("V2_Integration_RequiredHost", frozenset(("Integration",)),
            None, campaigns.PreflightExecutionLane.HOST, 2)
        requirement = {"backend": "rocm", "degree": 8, "locality": "original-numa-local-rank",
                       "native_isa": "gfx906", "stage_sizes": [4, 4], "mpi_ranks": 2}
        self.assertEqual(campaigns.preflight_optional_hardware_requirements((row,)), {name: requirement})
        cpus = [{"backend": "cpu", "ordinal": 0, "numa_node": numa} for numa in (0, 1)]
        mi50 = [{"backend": "rocm", "ordinal": i, "numa_node": 1,
                 "native_isa": "gfx906:sramecc+:xnack-", "uuid": f"MI50-{i}"} for i in range(8)]
        xtx = {"backend": "rocm", "ordinal": 9, "numa_node": 1, "native_isa": "gfx1100", "uuid": "XTX"}
        for eligible, devices in ((False, cpus + mi50[:7] + [xtx]), (True, cpus + mi50 + [xtx])):
            hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": devices}
            self.selected_names.clear()
            with self.subTest(eligible=eligible), tempfile.TemporaryDirectory() as directory, \
                 mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=("V2_Unit_A",)), \
                 mock.patch.object(campaigns, "discover_production_test_preflight_registrations", return_value=(host, row)), \
                 mock.patch.object(campaigns, "observe_preflight_hardware", return_value=hardware) as observe, \
                 mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=None), \
                 mock.patch.object(campaigns, "_run_process", return_value=0):
                result = campaigns.run_production_test_preflight(Path(directory), None)
                self.assertEqual(result.return_code, 0)
                self.assertIn(name, result.tests)
                self.assertEqual(name in result.qualification["selected"], eligible)
                executed = set().union(*(set(names) for names in self.selected_names.values()))
                self.assertIn(host.name, executed)
                self.assertEqual(name in executed, eligible)
                observe.assert_called_once()
                campaigns.validate_preflight_qualification(list(result.tests), result.qualification)
                if not eligible:
                    absent = result.qualification["unqualified"][name]
                    self.assertEqual(absent["qualification"], "hardware-ineligible-unqualified")
                    self.assertEqual(absent["observed_pipeline_cohort"]["observed_eligible_devices_by_numa"], {"1": 7})
                else:
                    self.assertFalse(result.qualification["unqualified"])
                    forged = {**result.qualification,
                        "selected": [test for test in result.tests if test != name],
                        "unqualified": {name: {"qualification": "hardware-ineligible-unqualified"}}}
                    with self.assertRaises(ValueError):
                        campaigns.validate_preflight_qualification(list(result.tests), forged)
        # Full visible ISA capacity still needs one complete original rank and
        # enough observed CPU discovery participants for the authored MPI width.
        for devices in (cpus[1:] + mi50,
                        cpus + mi50[:4] + [{**gpu, "numa_node": 0} for gpu in mi50[4:]]):
            hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": devices}
            qualified = campaigns.preflight_hardware_qualification((host.name, name), {name: requirement}, hardware)
            self.assertEqual(qualified["selected"], [host.name])
            self.assertIn(name, qualified["unqualified"])

    def test_hostcall_listener_qualifies_only_with_original_host_native_atomics(self):
        """Hostcall capability qualifies its listener regression independently of ordinary compute."""
        labels = {"ROCm", "HardwareOptional", "ROCmHostNativeAtomics", "LocalHostDevices", "Devices1"}
        row = campaigns.PreflightRegistration("V2_Integration_HIPHostThreadStack", frozenset(labels),
                                             1, campaigns.PreflightExecutionLane.ROCM_SOCKET, 1)
        required = campaigns.preflight_optional_hardware_requirements([row])
        device = {"backend": "rocm", "ordinal": 0, "numa_node": -1, "uuid": "original"}
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [device]}
        for capable in (False, True):
            device["host_native_atomics"] = capable
            result = campaigns.preflight_hardware_qualification((row.name,), required, hardware)
            self.assertEqual(result["selected"], [row.name] if capable else [])
            if not capable:
                self.assertIs(result["unqualified"][row.name]["host_native_atomics"], False)
        del device["host_native_atomics"]
        with self.assertRaisesRegex(ValueError, "missing original ROCm host atomics"):
            campaigns.preflight_hardware_qualification((row.name,), required, hardware)

    def test_maximum_context_uses_the_original_ordinal_bom_and_shared_or_dedicated_capacity(self):
        """Shortage is explicit per model/policy, and dedicated gates still require physically capable cards."""
        cases = {"DenseOff": 12, "DenseMTP": 18, "MoEOff": 5, "MoEMTP": 9}
        rows = tuple(campaigns.PreflightRegistration(
            "V2_Integration_MaximumContextStateAllocation_CUDA_" + case,
            frozenset(("CUDA", "HardwareOptional", "LocalHostDevices", "Devices1", "MaximumContext" + case)),
            1, campaigns.PreflightExecutionLane.CUDA_SOCKET, index)
            for index, case in enumerate(cases, 1))
        names = tuple(row.name for row in rows)
        for shared, capacity, eligible in ((True, 5, {"MoEOff"}), (False, 16, {"MoEOff", "MoEMTP", "DenseOff"})):
            required = campaigns.preflight_optional_hardware_requirements(rows, shared_capacity=shared)
            memory = {"basis": "free" if shared else "total", "capacity_bytes": capacity,
                      "minimum_bytes": cases.copy()}
            hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
                {"backend": "cuda", "ordinal": 1, "numa_node": -1, "uuid": "other", "total_memory_bytes": 64},
                {"backend": "cuda", "ordinal": 0, "numa_node": -1, "uuid": "original", "total_memory_bytes": 16,
                 "maximum_context": memory}]}
            receipt = campaigns.preflight_hardware_qualification(names, required, hardware)
            self.assertEqual(set(receipt["selected"]), {row.name for row in rows if row.name.split("_")[-1] in eligible})
            for name, absence in receipt["unqualified"].items():
                self.assertEqual((absence["uuid"], absence["required_bytes"], absence["observed_capacity_bytes"]),
                                 ("original", cases[name.split("_")[-1]], capacity))
            for tamper in ({"capacity_bytes": 17}, {"minimum_bytes": {"MoEOff": 5}},
                           {"basis": "total" if shared else "free"}):
                altered = {**hardware, "devices": [hardware["devices"][0], {**hardware["devices"][1],
                           "maximum_context": {**memory, **tamper}}]}
                with self.assertRaisesRegex(ValueError, "maximum-context"):
                    campaigns.preflight_hardware_qualification(names, required, altered)

    def test_optional_native_geometry_accepts_positive_widths_and_rejects_bad_labels(self):
        """Original local widths are generic; optional declarations stay exact and fail closed."""
        name = "V2_Integration_ArbitraryNativeGeometry"
        def registration(*labels, ranks=2):
            return campaigns.PreflightRegistration(name, frozenset(labels), ranks,
                campaigns.PreflightExecutionLane.EXCLUSIVE, 1)
        base = ("HardwareOptional", "ROCm")
        for width in (1, 3, 5, 9, 17):
            req = campaigns.preflight_optional_hardware_requirements((registration(*base, f"Devices{width}"),))[name]
            self.assertEqual(req, {"backend": "rocm", "degree": width, "locality": "original-numa-local-rank"})
        row = registration(*base, "Devices9", "NativeISA-gfx906", "StageSizes3x1x5")
        odd = campaigns.preflight_optional_hardware_requirements((row,))[name]
        self.assertEqual(odd["stage_sizes"], [3, 1, 5])
        self.assertEqual(odd["mpi_ranks"], 2)
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            *({"backend": "cpu", "ordinal": 0, "numa_node": i} for i in range(2)),
            *({"backend": "rocm", "ordinal": 3 * i, "numa_node": 1,
               "native_isa": "gfx906", "uuid": f"original-{i}"} for i in range(9))]}
        for required in (odd, {key: value for key, value in odd.items() if key != "native_isa"},
                         {key: value for key, value in odd.items() if key not in ("stage_sizes", "mpi_ranks")}):
            self.assertEqual(campaigns.preflight_hardware_qualification((name,), {name: required}, hardware)["selected"], [name])
        for labels, ranks in (
            ((*base, "Devices0"), 2), ((*base, "Devices03"), 2), ((*base, "Devices3", "Devices4"), 2),
            ((*base, "Devices3", "NativeISA-gfx906:xnack-"), 2),
            ((*base, "Devices3", "NativeISA-gfx906", "NativeISA-gfx1100"), 2),
            (("HardwareOptional", "CUDA", "Devices3", "NativeISA-gfx906"), 2),
            ((*base, "Devices3", "StageSizes1x0"), 2), ((*base, "Devices3", "StageSizes3"), 2),
            ((*base, "Devices3", "StageSizes1x3"), 2),
            ((*base, "Devices3", "StageSizes1x2", "StageSizes2x1"), 2),
            ((*base, "Devices3", "StageSizes1x2"), None),
            ((*base, "Devices2", "StageSizes1x1", "DistinctNUMARanks"), 2),
            (("ROCm", "Devices3", "NativeISA-gfx906", "StageSizes1x2"), 2),
        ):
            with self.subTest(labels=labels, ranks=ranks), self.assertRaisesRegex(RuntimeError, "optional|HardwareOptional"):
                campaigns.preflight_optional_hardware_requirements((registration(*labels, ranks=ranks),))
        for invalid in ({**odd, "degree": True}, {**odd, "stage_sizes": [3, False, 5]},
                        {**odd, "mpi_ranks": 0}, {**odd, "native_isa": "gfx906:xnack-"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                campaigns.preflight_hardware_qualification((name,), {name: invalid}, hardware)

    def test_observed_pipeline_cmake_registrations_emit_exact_optional_geometry(self):
        """Discover one exact original-source MPI process per body from actual CMake registrations."""
        include = REPO_ROOT / "tests/v2/cmake/V2ObservedNativePipelineTests.cmake"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            build = Path(directory) / "build"
            source.mkdir()
            launcher = source / "mpiexec"
            launcher.write_text("#!/bin/sh\nexit 99\n") # Inventory only; no fabricated native pass.
            launcher.chmod(0o755)
            (source / "CMakeLists.txt").write_text(r'''
cmake_minimum_required(VERSION 3.20)
project(ObservedNativePipelineRegistration NONE)
enable_testing()
set(HAVE_ROCM TRUE)
add_executable(v2_integration_moe_pipeline_weight_preparation IMPORTED)
set_target_properties(v2_integration_moe_pipeline_weight_preparation PROPERTIES IMPORTED_LOCATION "${CMAKE_COMMAND}")
function(add_v2_test name)
    cmake_parse_arguments(ENTRY "NO_MODELS" "MPI_PROCS;TIMEOUT" "COMMAND;LABELS" ${ARGN})
    if(NOT ENTRY_NO_MODELS OR ENTRY_UNPARSED_ARGUMENTS OR NOT ENTRY_MPI_PROCS)
        message(FATAL_ERROR "Malformed native fixture declaration: ${name}")
    endif()
    add_test(NAME "${name}" COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/mpiexec" -np ${ENTRY_MPI_PROCS} -- ${ENTRY_COMMAND})
    set_tests_properties("${name}" PROPERTIES LABELS "${ENTRY_LABELS}" TIMEOUT "${ENTRY_TIMEOUT}")
endfunction()
''' + f'include({json.dumps(str(include))})\n' + r'''
v2_mi50_pipeline_optional_hardware_labels("MI50_EP3_MI50_EP1_MI50_EP5" _odd)
add_v2_test(V2_Integration_ObservedPipelineOddGeometryProbe COMMAND "${CMAKE_COMMAND}" -E false
    LABELS "V2;Integration;ProductionTestPreflight;ROCm;${_odd}" MPI_PROCS 2 NO_MODELS TIMEOUT 30)
''')
            configured = subprocess.run(["cmake", "-S", str(source), "-B", str(build)],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
            rows = campaigns.discover_production_test_preflight_registrations(build)
            requirements = campaigns.preflight_optional_hardware_requirements(rows)
            self.assertEqual(len(rows), 81) # 80 representative bodies and one odd geometry probe.
            self.assertEqual(set(requirements), {row.name for row in rows})
            listing = json.loads(subprocess.check_output(
                ["ctest", "--test-dir", str(build), "--show-only=json-v1"], text=True, timeout=10))
            filters = {"Preparation": "MoEPipelineWeightPreparation.NativePreparationContract/",
                       "Lifecycle": "MoEPipelineRequestLifecycle.FirstDecodeResetAndPrefixReuse/"}
            exact_bodies = set()
            for test in listing["tests"]:
                self.assertNotIn("ProcessResident", test["name"])
                for role, body in filters.items():
                    prefix = f"V2_Integration_MoEPipeline{role}_"
                    if not test["name"].startswith(prefix):
                        continue
                    expected = "--gtest_filter=Topologies/" + body + test["name"].removeprefix(prefix)
                    self.assertEqual(test["command"][1:3], ["-np", "2"])
                    self.assertEqual(test["command"][-1], expected)
                    self.assertFalse(any(character in expected for character in "*?:"))
                    self.assertNotIn(expected, exact_bodies)
                    exact_bodies.add(expected)
            self.assertEqual(len(exact_bodies), 80)
            # Every topology keeps both actual native bodies and every pair of
            # policy axes. The canonical balanced control retains all triples.
            from itertools import combinations, product
            axes = (("Ordinal", "Random"), ("Static", "Dynamic"),
                    ("DisabledMTP", "Fixed1MTP", "Fixed3MTP", "DynamicMTP"))
            coverage = {}
            for test in listing["tests"]:
                for role in filters:
                    prefix = f"V2_Integration_MoEPipeline{role}_"
                    if test["name"].startswith(prefix):
                        topology, order, movement, lane = test["name"].removeprefix(prefix).rsplit("_", 3)
                        coverage.setdefault((topology, role), set()).add((order, movement, lane))
            self.assertEqual(len(coverage), 8)
            for (topology, role), cases in coverage.items():
                with self.subTest(topology=topology, role=role):
                    if topology == "MI50_EP4_MI50_EP4":
                        self.assertEqual(cases, set(product(*axes)))
                    else:
                        self.assertEqual(len(cases), 8)
                        for first, second in combinations(range(3), 2):
                            self.assertEqual({(case[first], case[second]) for case in cases},
                                             set(product(axes[first], axes[second])))
            for row in rows:
                widths = ([3, 1, 5] if row.name.endswith("OddGeometryProbe") else
                          [int(width) for width in re.findall(r"MI50_EP(\d+)", row.name)])
                self.assertEqual(requirements[row.name], {"backend": "rocm", "degree": sum(widths),
                    "locality": "original-numa-local-rank", "native_isa": "gfx906",
                    "stage_sizes": widths, "mpi_ranks": 2})
            malformed = source / "malformed.cmake"
            malformed.write_text(f'include({json.dumps(str(include))})\n'
                'v2_mi50_pipeline_optional_hardware_labels("MI50_EP0_MI50_EP4" _bad)\n')
            rejected = subprocess.run(["cmake", "-P", str(malformed)], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Malformed original MI50 pipeline geometry", rejected.stderr)

    def test_optional_rank_transfer_geometry_requires_distinct_known_numa_owners(self):
        """Captured rank transport needs actual separate NUMA owners, never two visible ordinals."""
        name = "V2_Integration_CapturedTransferRank_ROCm"
        row = campaigns.PreflightRegistration(name, frozenset(("Integration", "HardwareOptional",
            "ROCm", "Devices2", "DistinctNUMARanks")), 2, campaigns.PreflightExecutionLane.EXCLUSIVE, 2)
        mixed = campaigns.PreflightRegistration("V2_Integration_CapturedTransferRank_MixedCUDA_ROCm",
            frozenset(("Integration", "CUDA", "ROCm", "HardwareOptional", "Devices2",
                       "CUDADevices1", "ROCmDevices1", "DistinctNUMARanks")), 2, campaigns.PreflightExecutionLane.EXCLUSIVE, 3)
        local = campaigns.PreflightRegistration("V2_Integration_NativeCompleted_ROCm4",
            frozenset(("Integration", "ROCm", "Devices4")), 2, campaigns.PreflightExecutionLane.EXCLUSIVE, 4)
        tests = ("V2_Unit_A", name, mixed.name, local.name)
        requirements = campaigns.preflight_optional_hardware_requirements((row, mixed, local))
        self.assertEqual(requirements, {name: {"backend": "rocm", "degree": 2,
            "locality": "two-distinct-numa-local-ranks"},
            mixed.name: {"backend_degrees": {"cuda": 1, "rocm": 1}, "mpi_ranks": 2,
                         "locality": "two-distinct-numa-local-ranks"}})
        same_socket = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            {"backend": "rocm", "ordinal": ordinal, "numa_node": 1} for ordinal in range(5)]}
        from production_artifacts import validate_preflight_qualification
        for nodes, eligible in (((1, 1, 1, 1, 1), False), ((1, 1, 1, 1, 0), True),
                                ((-1, -1, -1, -1, -1), False), ((1, 1, 1, 1, -1), False)):
            with self.subTest(nodes=nodes):
                hardware = {**same_socket, "devices": [{"backend": "rocm", "ordinal": ordinal,
                    "numa_node": numa} for ordinal, numa in enumerate(nodes)]}
                qualified = campaigns.preflight_hardware_qualification(tests, requirements, hardware)
                self.assertEqual(name in qualified["selected"], eligible)
                self.assertEqual(name in qualified["unqualified"], not eligible)
                self.assertIn(mixed.name, qualified["unqualified"])
                self.assertIn(local.name, qualified["selected"])
                validate_preflight_qualification(list(tests), qualified)
                forged = {**qualified, "selected": [test for test in tests if test != name] if eligible else list(tests),
                    "unqualified": {} if not eligible else {name: {"qualification": "hardware-ineligible-unqualified"}}}
                with self.assertRaises(ValueError):
                    validate_preflight_qualification(list(tests), forged)
        # Sparse/reordered ordinals do not change actual physical NUMA ownership.
        sparse = {**same_socket, "devices": [{"backend": "rocm", "ordinal": ordinal, "numa_node": numa}
            for ordinal, numa in ((19, 7), (3, 2))]}
        self.assertIn(name, campaigns.preflight_hardware_qualification(tests, requirements, sparse)["selected"])
        bad_rank_count = campaigns.PreflightRegistration(row.name, row.labels, 1, row.lane, row.ctest_index)
        with self.assertRaisesRegex(RuntimeError, "unsupported optional"):
            campaigns.preflight_optional_hardware_requirements((bad_rank_count,))

    def test_optional_native_geometry_reuse_requires_same_current_hardware(self):
        """The original reuse authority rejects an erased or changed eligibility partition."""
        name = "V2_Integration_NativeCompleted_CUDA_Addressed4Source0Replay"
        tests = ("V2_Unit_A", name)
        row = campaigns.PreflightRegistration(name,
            frozenset(("Integration", "HardwareOptional", "CUDA", "Devices4")), 1,
            campaigns.PreflightExecutionLane.EXCLUSIVE, 2)
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            {"backend": "cuda", "ordinal": i, "numa_node": 0} for i in range(2)]}
        q = campaigns.preflight_hardware_qualification(tests,
            campaigns.preflight_optional_hardware_requirements((row,)), hardware)
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory) / "build"
            build.mkdir()
            for filename in (".ninja_log", "build.ninja", "CTestTestfile.cmake"):
                path = build / filename
                path.write_text("original boundary\n")
                os.utime(path, ns=(1_000_000_000, 1_000_000_000))
            report = Path(directory) / "prerequisites.json"
            document = {"schema": 1, "mode": "model-free-prerequisites", "certification_eligible": False,
                "preflight_return_code": 0, "preflight_tests": list(tests), "preflight_test_count": 2,
                "preflight_build_directory": str(build.resolve()), "preflight_completed_ns": 2_000_000_000,
                "preflight_qualification": q}
            report.write_text(json.dumps(document))
            with mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=tests[:1]), \
                 mock.patch.object(campaigns, "discover_production_test_preflight_registrations", return_value=(row,)), \
                 mock.patch.object(campaigns, "observe_preflight_hardware", return_value=hardware) as observe:
                result = campaigns.reuse_unchanged_production_test_preflight(build, report)
                self.assertEqual(result, campaigns.PreflightResult(0, 0.0, tests, q))
                observe.return_value = {**hardware, "devices": [
                    {"backend": "cuda", "ordinal": i, "numa_node": 0} for i in range(4)]}
                with self.assertRaisesRegex(ValueError, "hardware qualification changed"):
                    campaigns.reuse_unchanged_production_test_preflight(build, report)
                document.pop("preflight_qualification")
                report.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "hardware qualification"):
                    campaigns.reuse_unchanged_production_test_preflight(build, report)

    def test_optional_native_exporter_uses_original_owner_and_preserves_native_failure(self):
        """Observe through the original fresh-file mode; a failed native query is never absence."""
        hardware = {"qfn_source_hardware_schema": 2, "scope": "local-host-all-ranks", "devices": [
            {"backend": "cuda", "ordinal": 0, "numa_node": 0}]}
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            binary = build / "relocated" / "tests" / "v2_integration_parity_qwen4exp_production_matrix"
            binary.parent.mkdir(parents=True)
            binary.touch()
            # A plausible but unregistered build-root binary is never selected.
            (build / binary.name).touch()
            properties = {"LABELS": ["Admission", "RealModel", "FullModel"],
                "FIXTURES_REQUIRED": ["V2_Models"], "RESOURCE_LOCK": ["Integration_Serial"],
                "RUN_SERIAL": True, "TIMEOUT": 900, "REQUIRED_FILES": ["/canonical/model.gguf"]}
            registration = {"name": "V2_Integration_Parity_Qwen4Exp_Production_Opaque",
                "command": ["mpirun", "-np", "1", str(binary),
                    "--gtest_filter=Source.FullSourceAdmission/Opaque"],
                "properties": [{"name": key, "value": value} for key, value in properties.items()]}
            listing = {"tests": [registration]}
            def ctest(command, **kwargs):
                self.assertEqual(command, ["ctest", "--test-dir", str(build), "--show-only=json-v1"])
                self.assertEqual(kwargs, {"text": True, "timeout": 30})
                return json.dumps(listing)
            def export(command, **kwargs):
                self.assertEqual(command[0], str(binary.resolve()))
                self.assertEqual(len(command), 2)
                option = "--preflight-hardware-inventory="
                self.assertTrue(command[1].startswith(option))
                output = Path(command[1][len(option):])
                self.assertFalse(output.exists())
                self.assertEqual(kwargs["timeout"], 30)
                for key in ("LLAMINAR_FORCE_CPU_ONLY_STARTUP", "LLAMINAR_SKIP_CUDA_STARTUP", "LLAMINAR_SKIP_ROCM_STARTUP"):
                    self.assertEqual(kwargs["env"][key], "0")
                self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", kwargs["env"])
                output.write_text(json.dumps(hardware))
                return subprocess.CompletedProcess(command, 0, "")
            with mock.patch.dict(campaigns.os.environ, {"HSA_OVERRIDE_GFX_VERSION": "bogus"}), \
                 mock.patch.object(campaigns.subprocess, "check_output", side_effect=ctest):
                with mock.patch.object(campaigns.subprocess, "run", side_effect=export):
                    self.assertEqual(campaigns.observe_preflight_hardware(build, None), hardware)
                with mock.patch.object(campaigns.subprocess, "run", side_effect=subprocess.CalledProcessError(2, [str(binary)])):
                    with self.assertRaises(subprocess.CalledProcessError):
                        campaigns.observe_preflight_hardware(build, None)
                duplicate = dict(registration, name=registration["name"] + "Other",
                    command=["mpirun", "-np", "1", str(build / binary.name),
                        "--gtest_filter=Source.FullSourceAdmission/Other"])
                listing["tests"].append(duplicate)
                with mock.patch.object(campaigns.subprocess, "run") as native:
                    with self.assertRaisesRegex(ValueError, "more than one executable"):
                        campaigns.observe_preflight_hardware(build, None)
                    native.assert_not_called()
                listing["tests"].pop()
                binary.unlink()
                with mock.patch.object(campaigns.subprocess, "run") as native:
                    with self.assertRaises(FileNotFoundError):
                        campaigns.observe_preflight_hardware(build, None)
                    native.assert_not_called()

    def test_preflight_execution_plan_only_overlaps_single_rank_homogeneous_backends(self) -> None:
        """Mixed and multi-rank GPU tests retain exclusive package ownership."""

        mpi_one = ["/usr/bin/mpirun", "-np", "1", "test"]
        mpi_two = ["/usr/bin/mpirun", "-np", "2", "test"]
        cases = (
            ("host", frozenset(("Integration",)), ["test"], campaigns.PreflightExecutionLane.HOST),
            ("cuda", frozenset(("Integration", "CUDA")), mpi_one, campaigns.PreflightExecutionLane.CUDA_SOCKET),
            ("rocm", frozenset(("Integration", "ROCm")), mpi_one, campaigns.PreflightExecutionLane.ROCM_SOCKET),
            ("mixed", frozenset(("Integration", "CUDA", "ROCm")), mpi_one, campaigns.PreflightExecutionLane.EXCLUSIVE),
            ("cuda-mpi", frozenset(("Integration", "CUDA")), mpi_two, campaigns.PreflightExecutionLane.EXCLUSIVE),
            ("rocm-mpi", frozenset(("Integration", "ROCm")), mpi_two, campaigns.PreflightExecutionLane.EXCLUSIVE),
        )
        registrations = []
        for name, labels, command, expected_lane in cases:
            ranks, lane = campaigns._preflight_execution_lane(name, labels, command, ["Integration_Serial"])
            with self.subTest(name=name):
                self.assertEqual(lane, expected_lane)
                self.assertEqual(ranks, int(command[2]) if command[:2] == ["/usr/bin/mpirun", "-np"] else None)
            registrations.append(campaigns.PreflightRegistration(name, labels, ranks, lane, ctest_index=len(registrations) + 1))
        plan = campaigns.preflight_execution_plan(registrations)
        self.assertEqual(plan[campaigns.PreflightExecutionLane.CUDA_SOCKET], ("cuda",))
        self.assertEqual(plan[campaigns.PreflightExecutionLane.ROCM_SOCKET], ("rocm",))
        self.assertEqual(set(plan[campaigns.PreflightExecutionLane.EXCLUSIVE]), {"mixed", "cuda-mpi", "rocm-mpi"})
        with self.assertRaisesRegex(RuntimeError, "ROCm resource lock"):
            campaigns._preflight_execution_lane(
                "invalid-cuda", frozenset(("Integration", "CUDA")), mpi_one, ["rocm_gpu_0"]
            )

    def test_preflight_completed_ctest_failure_is_distinct_from_infrastructure_exit(self) -> None:
        """Only normal CTest success/test-failure outcomes allow the next owner."""
        self.assertTrue(campaigns._preflight_test_phase_completed(0))
        self.assertTrue(campaigns._preflight_test_phase_completed(8))
        for code in (1, 2, 7, 124, 130, -9, -15):
            self.assertFalse(campaigns._preflight_test_phase_completed(code))
        self.assertEqual(campaigns._preflight_merge_test_phase_return_codes(8, 0), 8)
        self.assertEqual(campaigns._preflight_merge_test_phase_return_codes(8, 124), 124)
        self.assertEqual(campaigns._preflight_merge_test_phase_return_codes(7, 130), 7)
        self.assertEqual(campaigns._preflight_merge_test_phase_return_codes(124, -9), 124)

    def test_preflight_completed_test_failures_collect_all_serial_lanes_and_stay_red(self) -> None:
        """Unit/host/backend failures cannot hide later safe tests or publish green."""
        lanes = campaigns.PreflightExecutionLane
        registrations = tuple(
            campaigns.PreflightRegistration(
                "V2_Integration_" + lane.value, frozenset(("Integration",)), None, lane,
                ctest_index=list(lanes).index(lane) + 2,
            )
            for lane in lanes
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(
                campaigns, "discover_production_parity_unit_tests",
                return_value=("V2_Unit_Example",),
            ),
            mock.patch.object(
                campaigns, "discover_production_test_preflight_registrations",
                return_value=registrations,
            ),
            mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=None),
            mock.patch.object(campaigns, "_run_process", side_effect=[0, 8, 8, 0, 8, 0]) as execute,
        ):
            artifact = Path(folder) / "evidence"
            preflight_result = campaigns.run_production_test_preflight(
                Path(folder), None, artifact_directory=artifact
            )
            code = preflight_result.return_code
            inventory = preflight_result.tests
            self.assertEqual(code, 8)
            self.assertEqual(execute.call_count, 6)
            selectors = [
                call.args[0][call.args[0].index("-I") + 1]
                for call in execute.call_args_list[2:]
            ]
            self.assertEqual(len(selectors), 4)
            for lane in lanes:
                self.assertIn(("V2_Integration_" + lane.value,),
                              [self.selected_names[selector] for selector in selectors])
            self.assertTrue(all(not Path(selector).exists() for selector in selectors))
            report = json.loads((artifact / "prerequisites.json").read_text())
            self.assertEqual(report["preflight_return_code"], 8)
            self.assertEqual(report["preflight_tests"], list(inventory))
            self.assertFalse(report["certification_eligible"])

    def test_preflight_backend_test_failure_still_collects_exclusive_lane(self) -> None:
        """The exact present defect: backend8 preserves EXCLUSIVE and final red."""
        lanes = campaigns.PreflightExecutionLane
        registrations = tuple(
            campaigns.PreflightRegistration(
                "V2_Integration_" + lane.value, frozenset(("Integration",)), 1, lane,
                ctest_index=list(lanes).index(lane) + 2,
            )
            for lane in lanes
        )
        with (
            mock.patch.object(
                campaigns, "discover_production_parity_unit_tests",
                return_value=("V2_Unit_Example",),
            ),
            mock.patch.object(
                campaigns, "discover_production_test_preflight_registrations",
                return_value=registrations,
            ),
            mock.patch.object(
                campaigns, "preflight_accelerator_cpu_sets", return_value=("0-27", "28-55")
            ),
            mock.patch.object(
                campaigns, "_run_preflight_parallel_processes",
                return_value={lanes.CUDA_SOCKET: 0, lanes.ROCM_SOCKET: 8},
            ),
            mock.patch.object(campaigns, "_run_process", return_value=0) as execute,
        ):
            preflight_result = campaigns.run_production_test_preflight(Path("build"), None)
            code = preflight_result.return_code
            self.assertEqual(code, 8)
            self.assertEqual(execute.call_count, 4)
            self.assertEqual(self.selected_names[execute.call_args_list[-1].args[0][-1]], ("V2_Integration_exclusive",))

    def test_preflight_build_and_infrastructure_failures_do_not_admit_later_lanes(self) -> None:
        """An8 build failure is never reinterpreted as completed CTest work."""
        for outcomes, expected_calls in (([8], 1), ([0, 124], 2), ([0, 0, 2], 3)):
            with (
                self.subTest(outcomes=outcomes),
                mock.patch.object(
                    campaigns, "discover_production_parity_unit_tests",
                    return_value=("V2_Unit_Example",),
                ),
                mock.patch.object(
                    campaigns, "discover_production_test_preflight_registrations",
                    return_value=preflight_registrations("V2_Integration_Host"),
                ),
                mock.patch.object(campaigns, "_run_process", side_effect=outcomes) as execute,
            ):
                preflight_result = campaigns.run_production_test_preflight(Path("build"), None)
                code = preflight_result.return_code
                self.assertEqual(code, outcomes[-1])
                self.assertEqual(execute.call_count, expected_calls)

    def test_preflight_first_backend_fatal_is_not_replaced_by_peer_cancellation(self) -> None:
        """Keep the observed fatal result when retirement adds a cancelled sibling."""
        lanes = campaigns.PreflightExecutionLane
        registrations = tuple(
            campaigns.PreflightRegistration(
                "V2_Integration_" + lane.value, frozenset(("Integration",)), 1, lane,
                ctest_index=list(lanes).index(lane) + 2,
            )
            for lane in lanes
        )
        with (
            mock.patch.object(
                campaigns, "discover_production_parity_unit_tests",
                return_value=("V2_Unit_Example",),
            ),
            mock.patch.object(
                campaigns, "discover_production_test_preflight_registrations",
                return_value=registrations,
            ),
            mock.patch.object(
                campaigns, "preflight_accelerator_cpu_sets", return_value=("0-27", "28-55")
            ),
            mock.patch.object(
                campaigns, "_run_preflight_parallel_processes",
                return_value={lanes.ROCM_SOCKET: 7, lanes.CUDA_SOCKET: 130},
            ),
            mock.patch.object(campaigns, "_run_process", return_value=0) as execute,
        ):
            preflight_result = campaigns.run_production_test_preflight(Path("build"), None)
            code = preflight_result.return_code
            self.assertEqual(code, 7)
            self.assertEqual(execute.call_count, 3)  # Build, Unit, host; no EXCLUSIVE.

    def test_preflight_parallel_test_failure_does_not_cancel_peer(self) -> None:
        """A completed CTest8 lets the independently owned sibling finish."""
        lanes = campaigns.PreflightExecutionLane
        commands = {
            lanes.CUDA_SOCKET: ["ctest", "cuda"],
            lanes.ROCM_SOCKET: ["ctest", "rocm"],
        }
        first = mock.Mock()
        first.poll.return_value = 8
        second = mock.Mock()
        second.poll.side_effect = [None, 0]
        with (
            mock.patch.dict(os.environ, {"HSA_OVERRIDE_GFX_VERSION": "9.0.6", "ROCR_VISIBLE_DEVICES": "2,3"}),
            mock.patch.object(campaigns.subprocess, "Popen", side_effect=[first, second]) as launch,
            mock.patch.object(campaigns, "_terminate_process_group") as retire,
            mock.patch.object(campaigns.time, "sleep"),
        ):
            result = campaigns._run_preflight_parallel_processes(commands, None)
        self.assertEqual(result, {lanes.CUDA_SOCKET: 8, lanes.ROCM_SOCKET: 0})
        self.assertEqual(launch.call_count, 2)
        for call in launch.call_args_list:
            self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", call.kwargs["env"])
            self.assertEqual(call.kwargs["env"]["ROCR_VISIBLE_DEVICES"], "2,3")
        retire.assert_not_called()

    def test_preflight_parallel_launch_failure_retires_started_peer(self) -> None:
        """Ownership exceptions stay fatal and close a partially launched pair."""
        lanes = campaigns.PreflightExecutionLane
        commands = {
            lanes.CUDA_SOCKET: ["ctest", "cuda"],
            lanes.ROCM_SOCKET: ["ctest", "rocm"],
        }
        first = mock.Mock()
        first.poll.return_value = None
        with (
            mock.patch.object(
                campaigns.subprocess, "Popen", side_effect=[first, OSError("authored launch failure")]
            ),
            mock.patch.object(campaigns, "_terminate_process_group") as retire,
        ):
            with self.assertRaisesRegex(OSError, "authored launch failure"):
                campaigns._run_preflight_parallel_processes(commands, None)
        retire.assert_called_once_with(first)

    def test_preflight_parallel_lanes_terminate_the_sibling_process_group_on_failure(self) -> None:
        """A red accelerator lane cannot leave its opposite MPI family running."""

        commands = {
            campaigns.PreflightExecutionLane.CUDA_SOCKET: [
                sys.executable, "-c", "import sys; sys.exit(7)",
            ],
            campaigns.PreflightExecutionLane.ROCM_SOCKET: [
                sys.executable, "-c", "import time; time.sleep(20)",
            ],
        }
        started = campaigns.time.monotonic()
        results = campaigns._run_preflight_parallel_processes(commands, 10.0)
        self.assertEqual(results[campaigns.PreflightExecutionLane.CUDA_SOCKET], 7)
        self.assertEqual(results[campaigns.PreflightExecutionLane.ROCM_SOCKET], 130)
        self.assertLess(campaigns.time.monotonic() - started, 6.0)

    @mock.patch.object(campaigns, "_run_preflight_parallel_processes")
    @mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=("0-27,56-83", "28-55,84-111"))
    @mock.patch.object(campaigns, "_run_process", return_value=0)
    @mock.patch.object(
        campaigns,
        "discover_production_test_preflight_registrations",
        return_value=(
            campaigns.PreflightRegistration(
                "V2_Integration_Host", frozenset(("Integration",)), 1,
                campaigns.PreflightExecutionLane.HOST,
                ctest_index=2,
            ),
            campaigns.PreflightRegistration(
                "V2_Integration_CUDA", frozenset(("Integration", "CUDA")), 1,
                campaigns.PreflightExecutionLane.CUDA_SOCKET,
                ctest_index=3,
            ),
            campaigns.PreflightRegistration(
                "V2_Integration_ROCm", frozenset(("Integration", "ROCm")), 1,
                campaigns.PreflightExecutionLane.ROCM_SOCKET,
                ctest_index=4,
            ),
            campaigns.PreflightRegistration(
                "V2_Integration_Mixed", frozenset(("Integration", "CUDA", "ROCm")), 1,
                campaigns.PreflightExecutionLane.EXCLUSIVE,
                ctest_index=5,
            ),
        ),
    )
    @mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=("V2_Unit_One",))
    def test_preflight_runs_disjoint_socket_lanes_together_then_mixed_work(
        self,
        discover_units: mock.Mock,
        discover_registrations: mock.Mock,
        run_process: mock.Mock,
        cpu_sets: mock.Mock,
        parallel: mock.Mock,
    ) -> None:
        """The parallel scheduler is bounded to the two device-owned socket lanes."""

        parallel.return_value = {
            campaigns.PreflightExecutionLane.CUDA_SOCKET: 0,
            campaigns.PreflightExecutionLane.ROCM_SOCKET: 0,
        }
        preflight_result = campaigns.run_production_test_preflight(Path("build"), 60.0)
        code = preflight_result.return_code
        names = preflight_result.tests
        self.assertEqual(code, 0)
        self.assertEqual(names, (
            "V2_Unit_One", "V2_Integration_Host", "V2_Integration_CUDA",
            "V2_Integration_ROCm", "V2_Integration_Mixed",
        ))
        self.assertEqual(discover_units.call_count, 1)
        self.assertEqual(discover_registrations.call_count, 1)
        self.assertEqual(run_process.call_count, 4)  # build, Unit, host, mixed
        cpu_sets.assert_called_once_with()
        commands = parallel.call_args.args[0]
        self.assertEqual(set(commands), {
            campaigns.PreflightExecutionLane.CUDA_SOCKET,
            campaigns.PreflightExecutionLane.ROCM_SOCKET,
        })
        self.assertEqual(commands[campaigns.PreflightExecutionLane.CUDA_SOCKET][:3], ["taskset", "--cpu-list", "0-27,56-83"])
        self.assertEqual(commands[campaigns.PreflightExecutionLane.ROCM_SOCKET][:3], ["taskset", "--cpu-list", "28-55,84-111"])
        self.assertEqual(self.selected_names[commands[campaigns.PreflightExecutionLane.CUDA_SOCKET][-1]], ("V2_Integration_CUDA",))
        self.assertEqual(self.selected_names[commands[campaigns.PreflightExecutionLane.ROCM_SOCKET][-1]], ("V2_Integration_ROCm",))
        self.assertTrue(all(not Path(command[-1]).exists() for command in commands.values()))

    @mock.patch.object(campaigns, "_run_process", return_value=0)
    @mock.patch.object(
        campaigns,
        "discover_production_test_preflight_registrations",
        return_value=preflight_registrations("V2_Integration_ParityCellLifecycle_MPI1"),
    )
    @mock.patch.object(
        campaigns,
        "discover_production_parity_unit_tests",
        return_value=("V2_Unit_PhysicalMemoryAuthority",),
    )
    def test_preflight_executes_the_ctest_label_before_campaign_admission(
        self,
        discover_units: mock.Mock,
        discover: mock.Mock,
        run_process: mock.Mock,
    ) -> None:
        preflight_result = campaigns.run_production_test_preflight(
            Path("build"), 60.0
        )
        return_code = preflight_result.return_code
        tests = preflight_result.tests

        self.assertEqual(return_code, 0)
        self.assertEqual(
            tests,
            (
                "V2_Unit_PhysicalMemoryAuthority",
                "V2_Integration_ParityCellLifecycle_MPI1",
            ),
        )
        self.assertEqual(discover_units.call_args_list,
                         [mock.call(Path("build"))])
        self.assertEqual(discover.call_args_list,
                         [mock.call(Path("build"))])
        self.assertEqual(run_process.call_count, 3)
        build_command = run_process.call_args_list[0].args[0]
        unit_command = run_process.call_args_list[1].args[0]
        command = run_process.call_args_list[2].args[0]
        self.assertIn(campaigns.PRODUCTION_PARITY_UNIT_BUILD_TARGET, build_command)
        self.assertIn("v2_production_test_preflight_gate", build_command)
        self.assertIn("--parallel", unit_command)
        self.assertIn("--no-tests=error", unit_command)
        self.assertIn(f"^{campaigns.PRODUCTION_PARITY_UNIT_PREFIX}", unit_command)
        self.assertIn("-I", command)
        self.assertEqual(self.selected_names[command[command.index("-I") + 1]], ("V2_Integration_ParityCellLifecycle_MPI1",))
        self.assertFalse(Path(command[command.index("-I") + 1]).exists())

    def test_preflight_receipt_uses_registrations_after_build_regeneration(self) -> None:
        """Only the successfully built, regenerated inventory enters the receipt."""
        built = False
        def execute(_command, _timeout):
            nonlocal built
            built = True
            return 0
        with mock.patch.object(
            campaigns, "discover_production_parity_unit_tests",
            side_effect=lambda _build: ("V2_Unit_New", "V2_Unit_Added") if built else ("V2_Unit_Old",),
        ), mock.patch.object(
            campaigns, "discover_production_test_preflight_registrations",
            side_effect=lambda _build: preflight_registrations(
                "V2_Integration_New" if built else "V2_Integration_Old"),
        ), mock.patch.object(campaigns, "_run_process", side_effect=execute):
            preflight_result = campaigns.run_production_test_preflight(Path("build"), 60.0)
            return_code = preflight_result.return_code
            tests = preflight_result.tests
        self.assertEqual(return_code, 0)
        self.assertEqual(tests, ("V2_Unit_New", "V2_Unit_Added", "V2_Integration_New"))

    def test_preflight_build_bootstraps_missing_ctest_command_without_weakening_discovery(self) -> None:
        """An unbuilt CTest entry becomes mandatory runnable metadata after the build."""
        for remains_missing in (False, True):
            built = False
            document = json.loads(preflight_ctest_document("V2_Integration_Bootstrap"))
            def inventory(*_args, **_kwargs):
                current = json.loads(json.dumps(document))
                if not built or remains_missing:
                    current["tests"][0].pop("command", None)
                return subprocess.CompletedProcess([], 0, json.dumps(current), "")
            def execute(command, _timeout):
                nonlocal built
                if command[0] == "cmake":
                    built = True
                return 0
            with self.subTest(remains_missing=remains_missing), \
                 mock.patch.object(campaigns.subprocess, "run", side_effect=inventory), \
                 mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=("V2_Unit_Bootstrap",)), \
                 mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=None), \
                 mock.patch.object(campaigns, "_run_process", side_effect=execute) as run:
                if remains_missing:
                    with self.assertRaisesRegex(RuntimeError, "has no command"):
                        campaigns.run_production_test_preflight(Path("build"), None)
                    self.assertEqual(run.call_count, 1)  # Build only; no unchecked CTest execution.
                else:
                    preflight_result = campaigns.run_production_test_preflight(Path("build"), None)
                    code = preflight_result.return_code
                    tests = preflight_result.tests
                    self.assertEqual(code, 0)
                    self.assertEqual(tests, ("V2_Unit_Bootstrap", "V2_Integration_Bootstrap"))
                    self.assertEqual(run.call_args_list[0].args[0][0], "cmake")
                    self.assertTrue(built)

    def test_preflight_installed_receipt_is_authenticated_before_runnable_inventory(self) -> None:
        """Installed images never build, and bad receipts cannot reach CTest discovery."""
        image = mock.Mock()
        events = []
        image.validate.side_effect = lambda *_args: events.append("receipt")
        def registrations(_build):
            self.assertEqual(events, ["receipt"])
            events.append("inventory")
            return preflight_registrations("V2_Integration_Installed")
        with mock.patch.dict(sys.modules, {"prebuilt_test_image": image}), \
             mock.patch.object(campaigns, "discover_production_parity_unit_tests", return_value=("V2_Unit_Installed",)), \
             mock.patch.object(campaigns, "discover_production_test_preflight_registrations", side_effect=registrations) as discover, \
             mock.patch.object(campaigns, "preflight_accelerator_cpu_sets", return_value=None), \
             mock.patch.object(campaigns, "_run_process", return_value=0) as run:
            preflight_result = campaigns.run_production_test_preflight(Path("build"), None, Path("receipt.json"))
            code = preflight_result.return_code
            tests = preflight_result.tests
            self.assertEqual(code, 0)
            self.assertEqual(tests, ("V2_Unit_Installed", "V2_Integration_Installed"))
            self.assertTrue(all(call.args[0][0] != "cmake" for call in run.call_args_list))
            discover.reset_mock()
            run.reset_mock()
            image.validate.side_effect = RuntimeError("invalid installed receipt")
            with self.assertRaisesRegex(RuntimeError, "invalid installed receipt"):
                campaigns.run_production_test_preflight(Path("build"), None, Path("receipt.json"))
            discover.assert_not_called()
            run.assert_not_called()

    @mock.patch.object(
        campaigns,
        "discover_production_test_preflight_registrations",
        return_value=preflight_registrations("V2_Integration_ParityCellLifecycle_MPI1"),
    )
    @mock.patch.object(
        campaigns,
        "discover_production_parity_unit_tests",
        return_value=("V2_Unit_PhysicalMemoryAuthority",),
    )
    def test_individual_preflight_receipt_requires_unchanged_build_identity(
        self,
        discover_units: mock.Mock,
        discover: mock.Mock,
    ) -> None:
        """Amortize preflight without allowing an unchecked skip switch."""

        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            build = root / "build"
            build.mkdir()
            boundaries = (
                build / ".ninja_log",
                build / "build.ninja",
                build / "CTestTestfile.cmake",
            )
            for boundary in boundaries:
                boundary.write_text("build identity\n", encoding="utf-8")
                os.utime(boundary, ns=(1_000_000_000, 1_000_000_000))

            report = root / "individual.json"
            report.write_text(
                json.dumps(
                    {
                        "schema_version": (
                            campaigns.INDIVIDUAL_PROGRESS_REPORT_SCHEMA_VERSION
                        ),
                        "mode": "sequential_unseen_exact_cells",
                        "certification_eligible": False,
                        "preflight_return_code": 0,
                        "preflight_qualification": campaigns.preflight_hardware_qualification(
                            ("V2_Unit_PhysicalMemoryAuthority", "V2_Integration_ParityCellLifecycle_MPI1"), {}, None),
                        "preflight_test_count": 2,
                        "preflight_tests": [
                            "V2_Unit_PhysicalMemoryAuthority",
                            "V2_Integration_ParityCellLifecycle_MPI1",
                        ],
                    }
                ),
                encoding="utf-8",
            )
            os.utime(report, ns=(2_000_000_000, 2_000_000_000))

            preflight_result = campaigns.reuse_unchanged_production_test_preflight(
                    build,
                    report,
                )
            return_code = preflight_result.return_code
            elapsed = preflight_result.elapsed_seconds
            tests = preflight_result.tests

            self.assertEqual(return_code, 0)
            self.assertEqual(elapsed, 0.0)
            self.assertEqual(
                tests,
                (
                    "V2_Unit_PhysicalMemoryAuthority",
                    "V2_Integration_ParityCellLifecycle_MPI1",
                ),
            )
            discover_units.assert_called_once_with(build.resolve())
            discover.assert_called_once_with(build.resolve())

            # The same prerequisite authority admits generation reports even
            # when the later model cell failed. Model status is not gate status.
            generation = {
                "schema": 1, "mode": "collect-controls", "certification_eligible": False,
                "passed": False, "preflight_return_code": 0, "preflight_test_count": 2,
                "preflight_qualification": campaigns.preflight_hardware_qualification(tests, {}, None),
                "preflight_tests": list(tests), "preflight_build_directory": str(build.resolve()),
                "preflight_completed_ns": 2_000_000_000,
            }
            for mode in ("collect-controls", "compare-controls", "model-free-prerequisites"):
                receipt = {**generation, "mode": mode}
                report.write_text(json.dumps(receipt))
                os.utime(report, ns=(4_000_000_000, 4_000_000_000))
                self.assertEqual(campaigns.reuse_unchanged_production_test_preflight(build, report),
                    campaigns.PreflightResult(0, 0.0, tests, receipt["preflight_qualification"]))
                for mutation in ({"preflight_completed_ns": None}, {"preflight_completed_ns": 5_000_000_000},
                                 {"preflight_build_directory": str(root)}, {"preflight_test_count": 1},
                                 {"preflight_tests": list(reversed(tests))},
                                 {"preflight_return_code": 1}, {"mode": "unknown"}):
                    report.write_text(json.dumps({**receipt, **mutation}))
                    os.utime(report, ns=(4_000_000_000, 4_000_000_000))
                    with self.subTest(mode=mode, mutation=mutation), self.assertRaises(ValueError):
                        campaigns.reuse_unchanged_production_test_preflight(build, report)
            # A later model-progress report cannot hide a rebuild after the
            # actual gate, even though it is newer than the Ninja boundary.
            os.utime(
                boundaries[0],
                ns=(3_000_000_000, 3_000_000_000),
            )
            for mode in ("collect-controls", "compare-controls", "model-free-prerequisites"):
                report.write_text(json.dumps({**generation, "mode": mode}))
                os.utime(report, ns=(4_000_000_000, 4_000_000_000))
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "build or CTest"):
                    campaigns.reuse_unchanged_production_test_preflight(build, report)

    def test_standalone_gate_publishes_its_actual_result_without_a_model_run(self) -> None:
        """Every exit publishes its own result; a later failure cannot retain green."""
        tests = ("V2_Unit_Example", "V2_Integration_Example")
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            for outcomes in ((0, 0, 0), (1,), (0, 2), (0, 0, 3)):
                with self.subTest(outcomes=outcomes), mock.patch.object(
                    campaigns, "discover_production_parity_unit_tests", return_value=tests[:1]
                ), mock.patch.object(
                    campaigns,
                    "discover_production_test_preflight_registrations",
                    return_value=preflight_registrations(*tests[1:]),
                ), mock.patch.object(campaigns, "_run_process", side_effect=outcomes) as run, mock.patch.object(
                    campaigns.time, "time_ns", return_value=123456789
                ):
                    preflight_result = campaigns.run_production_test_preflight(
                        directory, None, artifact_directory=directory / "gate"
                    )
                    code = preflight_result.return_code
                    elapsed = preflight_result.elapsed_seconds
                    inventory = preflight_result.tests
                    report = json.loads((directory / "gate/prerequisites.json").read_text())
                    self.assertEqual(report["mode"], "model-free-prerequisites")
                    self.assertEqual(report["preflight_return_code"], outcomes[-1])
                    self.assertEqual(report["preflight_return_code"], code)
                    self.assertEqual(report["preflight_completed_ns"], 123456789)
                    self.assertEqual(report["preflight_build_directory"], str(directory.resolve()))
                    self.assertEqual(report["preflight_elapsed_seconds"], elapsed)
                    self.assertEqual(report["preflight_tests"], list(inventory))
                    # A failed build has admitted no runnable inventory yet.
                    expected_tests = () if len(outcomes) == 1 else tests
                    self.assertEqual(inventory, expected_tests)
                    self.assertEqual(report["preflight_test_count"], len(expected_tests))
                    self.assertIs(report["certification_eligible"], False)
                    for command in run.call_args_list[1:]:
                        self.assertIn("--output-log", command.args[0])
                        self.assertIn("--output-junit", command.args[0])

    def test_main_orders_preflight_before_model_fixture_and_staging(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        main = source[source.index("def main(") :]
        preflight = main.index("run_production_test_preflight(")
        fixture = main.index("prepare_model_fixture(")
        staging = main.index("stage_models_in_ramdisk(")
        self.assertLess(preflight, fixture)
        self.assertLess(fixture, staging)

    def test_every_production_parity_source_uses_the_typed_definition_expander(
        self,
    ) -> None:
        """Every compiled fixture family must use the typed matrix expander."""

        offenders = production_parity_sources_without_typed_expansion(REPO_ROOT)

        self.assertEqual(
            offenders,
            [],
            "ProductionParity source families must declare and expand the canonical "
            "typed model/topology matrix: " + ", ".join(offenders),
        )

    def test_every_production_parity_body_is_parameterized(self) -> None:
        """Forbid fixed TEST/TEST_F cells beside the typed case expander."""

        parity_root = REPO_ROOT / "tests" / "v2" / "integration" / "parity"
        offenders: list[str] = []
        fixed_test = re.compile(r"\bTEST(?:_F)?\s*\(")
        for source in sorted(parity_root.rglob("*.cpp")):
            contents = source.read_text(encoding="utf-8")
            for match in fixed_test.finditer(contents):
                declaration = contents[match.start() : match.start() + 512]
                declaration = declaration.split("{", maxsplit=1)[0]
                if "ProductionParity" in declaration:
                    line = contents.count("\n", 0, match.start()) + 1
                    offenders.append(
                        f"{source.relative_to(REPO_ROOT)}:{line}"
                    )

        self.assertEqual(
            offenders,
            [],
            "ProductionParity bodies must be TEST_P cases generated from "
            "ModelParityCase: " + ", ".join(offenders),
        )

    def test_persistent_tmpfs_setup_has_a_device_free_help_path(self) -> None:
        """Keep the privileged mount boundary explicit and inspectable."""

        result = subprocess.run(
            ["bash", str(TMPFS_SETUP_SCRIPT), "--help"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--share-uid", result.stdout)
        self.assertIn("--status", result.stdout)
        self.assertIn("--unmount", result.stdout)
        self.assertIn("/mnt/llaminar-production-parity", result.stdout)

    def test_persistent_tmpfs_setup_rejects_an_untyped_shared_uid(self) -> None:
        """A cache reader identity is explicit before mount state is consulted."""

        result = subprocess.run(
            ["bash", str(TMPFS_SETUP_SCRIPT), "--share-uid", "runner"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid shared UID", result.stderr)

    def test_persistent_tmpfs_setup_without_shared_uid_is_idempotent(self) -> None:
        """Optional ARC sharing must not fail ordinary local setup or reuse.

        Execute the actual shell entrypoint for creation, adoption and reuse.
        Only privileged filesystem commands are replaced; a second invocation
        must leave the cache and the mount-call history unchanged.
        """
        for initial_state in ("create", "adopt", "reuse"):
            with self.subTest(initial_state=initial_state), tempfile.TemporaryDirectory(
                prefix="llaminar-tmpfs-local-"
            ) as raw:
                root = Path(raw)
                destination = root / "canonical"
                destination.mkdir()
                fake_bin = root / "bin"
                fake_bin.mkdir()
                calls = root / "calls"

                def fake(name: str, body: str) -> None:
                    """Keep the process boundary real without mount privileges."""
                    path = fake_bin / name
                    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body,
                                    encoding="utf-8")
                    path.chmod(0o755)

                fake("mountpoint", '[[ "${LLAMINAR_TEST_STATE}" == reuse ]]\n')
                fake("findmnt",
                     'if [[ "$*" == *"-rn -t tmpfs -o TARGET,SOURCE"* ]]; then\n'
                     '  if [[ "${LLAMINAR_TEST_STATE}" == adopt ]]; then\n'
                     '    printf "%s llaminar-production-parity\\n" "${LLAMINAR_TEST_EXISTING}"\n'
                     '  fi\n  exit 0\nfi\n'
                     'case "$*" in\n'
                     '  *"-o FSTYPE"*) printf "tmpfs\\n" ;;\n'
                     '  *"-o SOURCE"*) printf "llaminar-production-parity\\n" ;;\n'
                     '  *"-o OPTIONS"*) printf "rw,nosuid,nodev\\n" ;;\n'
                     '  *) exit 2 ;;\nesac\n')
                fake("mount", 'printf "%s\\n" "$*" >> "${LLAMINAR_TEST_CALLS}"\n')
                fake("setfacl", "exit 97\n")
                fake("df", "exit 0\n")
                fake("sudo", 'exec "$@"\n')
                environment = os.environ | {
                    "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
                    "LLAMINAR_TEST_STATE": initial_state,
                    "LLAMINAR_TEST_EXISTING": str(root / "exported"),
                    "LLAMINAR_TEST_CALLS": str(calls),
                }
                command = ["bash", str(TMPFS_SETUP_SCRIPT), "--mount-point", str(destination)]
                first = subprocess.run(command, env=environment, capture_output=True,
                                       text=True, timeout=10)
                self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
                published = destination / "cache" / "retained.gguf"
                published.write_bytes(b"existing immutable model")
                identity = published.stat()
                mounts = calls.read_text() if calls.exists() else ""
                self.assertEqual(len(mounts.splitlines()), 0 if initial_state == "reuse" else 1)
                second = subprocess.run(command, env=environment | {"LLAMINAR_TEST_STATE": "reuse"},
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                self.assertEqual(calls.read_text() if calls.exists() else "", mounts)
                self.assertEqual(published.read_bytes(), b"existing immutable model")
                self.assertEqual(published.stat().st_ino, identity.st_ino)
                self.assertEqual(published.stat().st_mtime_ns, identity.st_mtime_ns)

    def test_persistent_tmpfs_setup_adopts_one_named_mount_without_new_pages(self) -> None:
        """Host adoption is one bind of the named tmpfs, never a second tmpfs."""
        with tempfile.TemporaryDirectory(prefix="llaminar-tmpfs-adoption-") as raw:
            root = Path(raw)
            destination = root / "canonical"
            existing = root / "exported"
            destination.mkdir()
            existing.mkdir()
            fake_bin = root / "bin"
            fake_bin.mkdir()
            calls = root / "calls"

            def fake(name: str, body: str) -> None:
                path = fake_bin / name
                path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body,
                                encoding="utf-8")
                path.chmod(0o755)

            fake(
                "mountpoint",
                "exit 1\n",
            )
            fake(
                "findmnt",
                "if [[ \"$*\" == *\"-rn -t tmpfs -o TARGET,SOURCE\"* ]]; then\n"
                "  printf '%s llaminar-production-parity\\n' \"${LLAMINAR_TEST_EXISTING}\"\n"
                "  exit 0\n"
                "fi\n"
                "case \"$*\" in\n"
                "  *\"-o FSTYPE\"*) printf 'tmpfs\\n' ;;\n"
                "  *\"-o SOURCE\"*) printf 'llaminar-production-parity\\n' ;;\n"
                "  *\"-o OPTIONS\"*) printf 'rw,nosuid,nodev\\n' ;;\n"
                "  *) exit 2 ;;\n"
                "esac\n",
            )
            fake(
                "mount",
                "printf 'mount' >> \"${LLAMINAR_TEST_CALLS}\"\n"
                "for argument in \"$@\"; do printf ' <%s>' \"${argument}\" >> \"${LLAMINAR_TEST_CALLS}\"; done\n"
                "printf '\\n' >> \"${LLAMINAR_TEST_CALLS}\"\n",
            )
            fake(
                "setfacl",
                "printf 'setfacl' >> \"${LLAMINAR_TEST_CALLS}\"\n"
                "for argument in \"$@\"; do printf ' <%s>' \"${argument}\" >> \"${LLAMINAR_TEST_CALLS}\"; done\n"
                "printf '\\n' >> \"${LLAMINAR_TEST_CALLS}\"\n",
            )
            fake("df", "exit 0\n")
            fake("sudo", "exec \"$@\"\n")

            environment = os.environ | {
                "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
                "LLAMINAR_TEST_EXISTING": str(existing),
                "LLAMINAR_TEST_CALLS": str(calls),
            }
            result = subprocess.run(
                [
                    "bash", str(TMPFS_SETUP_SCRIPT), "--mount-point",
                    str(destination), "--share-uid", "1001",
                ],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            recorded = calls.read_text(encoding="utf-8")
            mount_line = recorded.splitlines()[0]
            self.assertEqual(
                mount_line,
                f"mount <--bind> <--> <{existing}> <{destination}>",
            )
            self.assertNotIn("<-t>", mount_line)
            self.assertIn("<u:1001:rX>", recorded)
            self.assertNotIn("rwX", recorded)
            self.assertTrue((destination / "cache").is_dir())

    def test_classifies_single_backend_and_kv_precision(self) -> None:
        group = campaigns.classify_campaign(
            "V2_Integration_Parity_Qwen2_ProductionCampaign_CPU_KV_Q8_1"
        )

        self.assertEqual(group.backends, "CPU")
        self.assertEqual(group.kv_precision, "Q8_1")
        self.assertEqual(group.name, "cpu__kv-q8_1")

    def test_classifies_heterogeneous_backend_signature(self) -> None:
        group = campaigns.classify_campaign(
            "V2_Integration_Parity_Qwen35_ProductionCampaign_CUDA_ROCm_CPU_KV_FP16"
        )

        self.assertEqual(group.backends, "CPU+CUDA+ROCm")
        self.assertEqual(group.kv_precision, "FP16")

    def test_missing_backend_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no backend identity"):
            campaigns.classify_campaign(
                "V2_Integration_Parity_Qwen2_ProductionCampaign_ALL_PRECISIONS"
            )

    def test_classifies_all_precision_process_campaign(self) -> None:
        group = campaigns.classify_campaign(
            "V2_Integration_Parity_Qwen2_"
            "ProductionCampaign_ROCm_ALL_PRECISIONS"
        )

        self.assertEqual(group.backends, "ROCm")
        self.assertEqual(group.kv_precision, "ALL")

    @mock.patch.object(campaigns.subprocess, "run")
    def test_discovery_uses_campaign_label_and_production_name(self, run: mock.Mock) -> None:
        included = (
            "V2_Integration_Parity_Qwen2_"
            "ProductionCampaign_CUDA_ALL_PRECISIONS"
        )
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=ctest_document(
                included,
                "V2_Unit_NotProductionCampaign_CPU_ALL_PRECISIONS",
            ),
            stderr="",
        )

        cells = campaigns.discover_campaigns(Path("build"))

        self.assertEqual([cell.name for cell in cells], [included])
        self.assertEqual(
            cells[0].gtest_cases,
            ("Suite.ProductionParity/CPU_KV_FP16",),
        )
        self.assertEqual(cells[0].model_files, ("/models/test.gguf",))
        run.assert_called_once()

    @mock.patch.object(campaigns.subprocess, "run")
    def test_focused_discovery_ignores_stale_unselected_registration(
        self, run: mock.Mock
    ) -> None:
        """A named slice validates its own CTest authority, not stale siblings."""

        selected = (
            "V2_Integration_Parity_Qwen2_SingleDevice_"
            "ProductionCampaign_CPU_ALL_PRECISIONS"
        )
        stale = (
            "V2_Integration_Parity_Qwen2_LocalTP_"
            "ProductionCampaign_CUDA_ALL_PRECISIONS"
        )
        document = json.loads(ctest_document(selected, stale))
        stale_properties = document["tests"][1]["properties"]
        stale_properties[:] = [
            property_value
            for property_value in stale_properties
            if property_value["name"] != "REQUIRED_FILES"
        ]
        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=json.dumps(document), stderr=""
        )

        cells = campaigns.discover_campaigns(
            Path("build"),
            campaign_regex=re.escape(selected),
        )

        self.assertEqual([cell.name for cell in cells], [selected])

    def test_groups_are_deterministic_and_filterable(self) -> None:
        cells = [
            campaigns.CampaignCell(
                "z_ProductionCampaign_CUDA_ALL_PRECISIONS",
                campaigns.CampaignGroup("CUDA", "ALL"),
            ),
            campaigns.CampaignCell(
                "a_ProductionCampaign_CUDA_ALL_PRECISIONS",
                campaigns.CampaignGroup("CUDA", "ALL"),
            ),
            campaigns.CampaignCell(
                "b_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
            ),
        ]

        selected = campaigns.filter_campaigns(cells, "CUDA", "ALL")
        grouped = campaigns.group_campaigns(selected)

        self.assertEqual(len(grouped), 1)
        self.assertEqual(
            [cell.name for cell in next(iter(grouped.values()))],
            [
                "a_ProductionCampaign_CUDA_ALL_PRECISIONS",
                "z_ProductionCampaign_CUDA_ALL_PRECISIONS",
            ],
        )

    def test_campaign_name_slice_preserves_discovered_matrix_authority(self) -> None:
        cells = [
            campaigns.CampaignCell(
                "Qwen35_ProductionCampaign_CUDA_ALL_PRECISIONS",
                campaigns.CampaignGroup("CUDA", "ALL"),
            ),
            campaigns.CampaignCell(
                "Qwen35MoEExpertOverlay_ProductionCampaign_CUDA_ALL_PRECISIONS",
                campaigns.CampaignGroup("CUDA", "ALL"),
            ),
            campaigns.CampaignCell(
                "Qwen35MoE_35B_NodeExpertOverlay_ProductionCampaign_CUDA_ALL_PRECISIONS",
                campaigns.CampaignGroup("CUDA", "ALL"),
            ),
        ]

        selected = campaigns.filter_campaigns(
            cells,
            ".*",
            ".*",
            ".*",
            ".*ExpertOverlay.*",
        )

        self.assertEqual(
            [cell.name for cell in selected],
            ["Qwen35_ProductionCampaign_CUDA_ALL_PRECISIONS"],
        )

    def test_exact_ctest_regex_escapes_test_names(self) -> None:
        cell = campaigns.CampaignCell(
            "Suite.ProductionCampaign/CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "FP16"),
        )

        regex = campaigns._ctest_exact_regex([cell])

        self.assertRegex(cell.name, regex)
        self.assertNotRegex("x" + cell.name, regex)
        self.assertNotIn("?:", regex)

    def test_individual_command_narrows_only_registered_exact_filter(self) -> None:
        cases = (
            "MatrixSuite.ProductionParity/Ordinal",
            "MatrixSuite.ProductionParity/Random",
        )
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=cases,
            command=(
                "/usr/bin/mpirun",
                "-np",
                "2",
                "v2_integration_parity_fake_single_device_matrix",
                "--flag=retained",
                "--gtest_filter=" + ":".join(cases),
            ),
            environment=("OMP_NUM_THREADS=28",),
            working_directory="/workspaces/llaminar",
        )

        exact = campaigns._exact_registered_command(cell, cases[1])

        self.assertEqual(exact[:-1], cell.command[:-1])
        self.assertEqual(exact[-1], f"--gtest_filter={cases[1]}")
        self.assertEqual(
            campaigns._single_exact_cell(cell, cases[1]).gtest_cases,
            (cases[1],),
        )

    def test_individual_command_rejects_unregistered_or_ambiguous_filter(self) -> None:
        case = "MatrixSuite.ProductionParity/Ordinal"
        missing_filter = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=(case,),
            command=("v2_integration_parity_fake_single_device_matrix",),
        )
        duplicate_filter = campaigns.CampaignCell(
            missing_filter.name,
            missing_filter.group,
            gtest_cases=(case,),
            command=(
                "v2_integration_parity_fake_single_device_matrix",
                f"--gtest_filter={case}",
                f"--gtest_filter={case}",
            ),
        )

        with self.assertRaisesRegex(ValueError, "exactly one"):
            campaigns._exact_registered_command(missing_filter, case)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            campaigns._exact_registered_command(duplicate_filter, case)
        with self.assertRaisesRegex(ValueError, "is not registered"):
            campaigns._exact_registered_command(missing_filter, case + "X")

    @mock.patch.object(campaigns, "validate_campaign_artifacts")
    @mock.patch.object(campaigns, "_run_process", return_value=0)
    def test_individual_cell_uses_registered_process_contract(
        self,
        run_process: mock.Mock,
        validate: mock.Mock,
    ) -> None:
        case = "MatrixSuite.ProductionParity/Ordinal_KVFP16_MTPOff"
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=(case,),
            command=("v2_integration_parity_fake_single_device_matrix", f"--gtest_filter={case}"),
            environment=("OMP_NUM_THREADS=28", "MODE=registered"),
            working_directory="/workspaces/llaminar",
        )
        artifact_directory = "/artifacts/cell"
        validate.return_value = (
            len(campaigns.REQUIRED_CSV_HEADERS),
            (artifact_directory,),
            (),
        )

        result = campaigns.run_individual_cell(
            cell,
            case,
            600.0,
            environment_overrides={"MODE": "override", "EXTRA": "1"},
            artifact_results_root=Path("/artifacts"),
        )

        self.assertEqual(result.return_code, 0)
        self.assertEqual(result.gtest_cases, (case,))
        self.assertEqual(
            run_process.call_args.args[0],
            ["v2_integration_parity_fake_single_device_matrix", f"--gtest_filter={case}"],
        )
        self.assertEqual(
            run_process.call_args.kwargs["working_directory"],
            Path("/workspaces/llaminar"),
        )
        self.assertEqual(
            run_process.call_args.kwargs["environment_overrides"],
            {"OMP_NUM_THREADS": "28", "MODE": "override", "EXTRA": "1"},
        )

    @mock.patch.object(campaigns, "_current_git_short_hash", return_value="abc123")
    def test_green_ledger_requires_exit_zero_and_fresh_artifact_contract(
        self,
        _revision: mock.Mock,
    ) -> None:
        cases = (
            "MatrixSuite.ProductionParity/Ordinal_KVFP16_MTPOff",
            "MatrixSuite.ProductionParity/Random_KVFP16_MTPOff",
        )
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=cases,
            command=("v2_integration_parity_fake_single_device_matrix", "--gtest_filter=" + ":".join(cases)),
            environment=("MODE=production",),
            working_directory="/workspaces/llaminar",
        )
        expected_count = len(campaigns.REQUIRED_CSV_HEADERS)
        green = campaigns.CampaignResult(
            campaign=cell.name,
            test_type=cell.test_type,
            backends="CPU",
            precision_set="ALL",
            precision_types=("FP16",),
            gtest_cases=(cases[0],),
            elapsed_seconds=1.0,
            target_seconds=4500.0,
            return_code=0,
            target_met=True,
            outcome="completed",
            artifact_contract_passed=True,
            validated_artifact_file_count=expected_count,
            artifact_directories=("/fresh/ordinal",),
        )
        failed_but_complete = campaigns.CampaignResult(
            **{
                **green.__dict__,
                "gtest_cases": (cases[1],),
                "return_code": 8,
                "artifact_directories": ("/fresh/random",),
            }
        )

        with tempfile.TemporaryDirectory() as raw_directory:
            path = Path(raw_directory) / "green-ledger.json"
            ledger = campaigns.record_individual_green(path, cell, green)
            self.assertEqual(ledger.green_cases, frozenset((cases[0],)))
            self.assertEqual(
                campaigns.unseen_individual_cells((cell,), ledger),
                ((cell, cases[1]),),
            )
            with self.assertRaisesRegex(ValueError, "refusing to record"):
                campaigns.record_individual_green(
                    path,
                    cell,
                    failed_but_complete,
                )
            reloaded = campaigns.load_individual_green_ledger(path)

        self.assertEqual(reloaded.green_cases, frozenset((cases[0],)))
        self.assertFalse(reloaded.certification_eligible)

        # A recovered per-test OK plus complete historical CSVs is scheduling
        # evidence even if a later sibling failed/cancelled its aggregate. It
        # must remain visibly historical and can never certify the new tree.
        recovered = json.loads(json.dumps(campaigns.asdict(reloaded)))
        recovered["entries"][0]["provenance"] = "prior_gtest_pass_and_complete_artifact_contract"
        decoded = campaigns._decode_individual_green_ledger(recovered)
        self.assertEqual(decoded.green_cases, reloaded.green_cases)
        self.assertFalse(decoded.certification_eligible)
        recovered["certification_eligible"] = True
        with self.assertRaisesRegex(ValueError, "non-certifying"):
            campaigns._decode_individual_green_ledger(recovered)

    def test_green_ledger_rejects_changed_registered_execution_contract(self) -> None:
        case = "MatrixSuite.ProductionParity/Ordinal_KVFP16_MTPOff"
        original = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=(case,),
            command=("v2_integration_parity_fake_single_device_matrix", f"--gtest_filter={case}"),
            environment=("MODE=old",),
            working_directory="/workspaces/llaminar",
        )
        entry = campaigns.IndividualGreenEvidence(
            gtest_case=case,
            campaign=original.name,
            git_revision="abc123",
            passed_wall_time_ns=1,
            elapsed_seconds=1.0,
            validated_artifact_file_count=len(campaigns.REQUIRED_CSV_HEADERS),
            artifact_directory="/artifacts/cell",
            execution_contract_sha256=(
                campaigns._exact_execution_contract_sha256(original, case)
            ),
        )
        ledger = campaigns.IndividualGreenLedger(
            schema_version=campaigns.INDIVIDUAL_GREEN_LEDGER_SCHEMA_VERSION,
            certification_eligible=False,
            entries=(entry,),
        )
        changed = campaigns.CampaignCell(
            original.name,
            original.group,
            gtest_cases=(case,),
            command=original.command,
            environment=("MODE=new",),
            working_directory=original.working_directory,
        )

        with self.assertRaisesRegex(ValueError, "execution contract changed"):
            campaigns.validate_green_ledger_selection((changed,), ledger)

    @mock.patch.object(campaigns, "_current_git_short_hash", return_value="abc123")
    def test_report_seed_imports_only_green_aggregate_and_declared_fail_fast_prefix(
        self,
        _revision: mock.Mock,
    ) -> None:
        prefix = "FailSuite.ProductionParity/Prefix_KVFP16_MTPOff"
        first_red = "FailSuite.ProductionParity/Red_KVFP16_MTPOff"
        unrun = "FailSuite.ProductionParity/Unrun_KVFP16_MTPOff"
        failed = campaigns.CampaignCell(
            "Failed_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=(prefix, first_red, unrun),
            command=(
                "v2_integration_parity_fake_single_device_matrix",
                "--gtest_filter=" + ":".join((prefix, first_red, unrun)),
            ),
            environment=("GTEST_FAIL_FAST=1",),
            working_directory="/workspaces/llaminar",
        )
        aggregate_green = "GreenSuite.ProductionParity/Only_KVFP16_MTPOff"
        green = campaigns.CampaignCell(
            "Green_ProductionCampaign_CUDA_ALL_PRECISIONS",
            campaigns.CampaignGroup("CUDA", "ALL"),
            gtest_cases=(aggregate_green,),
            command=(
                "v2_integration_parity_fake_single_device_matrix",
                f"--gtest_filter={aggregate_green}",
            ),
            environment=("GTEST_FAIL_FAST=1",),
            working_directory="/workspaces/llaminar",
        )

        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            artifacts = root / "artifacts"
            for case in (prefix, first_red, aggregate_green):
                self.write_canonical_artifacts(
                    artifacts / campaigns._gtest_artifact_directory_name(case)
                )
            report = root / "report.json"
            report.write_text(
                json.dumps(
                    {
                        "schema_version": 12,
                        "artifact_root": str(artifacts),
                        "campaigns": [
                            {
                                "campaign": failed.name,
                                "gtest_cases": list(failed.gtest_cases),
                                "return_code": 8,
                                "outcome": "completed",
                                "artifact_contract_passed": False,
                                "validated_artifact_file_count": 0,
                                "artifact_errors": ["first red"],
                            },
                            {
                                "campaign": green.name,
                                "gtest_cases": list(green.gtest_cases),
                                "return_code": 0,
                                "outcome": "completed",
                                "artifact_contract_passed": True,
                                "validated_artifact_file_count": len(
                                    campaigns.REQUIRED_CSV_HEADERS
                                ),
                                "artifact_errors": [],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ledger_path = root / "ledger.json"

            ledger = campaigns.seed_individual_green_ledger_from_campaign_report(
                report,
                (failed, green),
                ledger_path,
                declared_first_reds=((failed.name, first_red),),
            )

        self.assertEqual(
            ledger.green_cases,
            frozenset((prefix, aggregate_green)),
        )
        provenance = {
            entry.gtest_case: entry.provenance for entry in ledger.entries
        }
        self.assertEqual(
            provenance[prefix],
            "aggregate_gtest_fail_fast_prefix_before_declared_first_red",
        )
        self.assertEqual(
            provenance[aggregate_green],
            "aggregate_exit_zero_and_fresh_artifact_contract",
        )
        self.assertNotIn(first_red, ledger.green_cases)
        self.assertNotIn(unrun, ledger.green_cases)

    def test_exact_cell_watch_kills_stuck_process_group_and_names_cell(self) -> None:
        """A silent generated cell must fail in its own bounded lifetime."""

        with tempfile.TemporaryDirectory() as raw_directory:
            progress = Path(raw_directory) / "cell" / "test_log.txt"
            case = "MatrixSuite.ProductionParity/StuckCell"
            script = (
                "from pathlib import Path; import time; "
                f"p=Path({str(progress)!r}); p.parent.mkdir(parents=True); "
                "p.write_text('started'); time.sleep(30)"
            )
            evidence = campaigns.ProcessTerminationEvidence()
            started = campaigns.time.monotonic()

            return_code = campaigns._run_process(
                [sys.executable, "-c", script],
                5.0,
                exact_cell_watch=campaigns.ExactCellTimeoutWatch(
                    timeout_seconds=0.2,
                    progress_files=((case, progress),),
                    not_before_wall_time_ns=campaigns.time.time_ns(),
                ),
                termination_evidence=evidence,
            )

        self.assertEqual(return_code, 124)
        self.assertLess(campaigns.time.monotonic() - started, 2.0)
        self.assertEqual(
            evidence.kind,
            campaigns.ProcessTerminationKind.EXACT_CELL_TIMEOUT,
        )
        self.assertEqual(evidence.exact_gtest_case, case)

    def test_exact_cell_watch_renews_deadline_only_on_next_cell(self) -> None:
        """Cell transitions renew virtual time, independent of CPU scheduling.

        A real sleeping child made this state-machine proof flaky under the
        full parallel Unit gate: scheduler delays became fake cell timeouts.
        The separate stuck-process test still exercises actual process-group
        termination. Here only the observed cell transitions advance the clock.
        """

        with tempfile.TemporaryDirectory() as raw_directory:
            first = Path(raw_directory) / "first" / "test_log.txt"
            second = Path(raw_directory) / "second" / "test_log.txt"
            first.parent.mkdir(parents=True)
            first.write_text("started", encoding="utf-8")
            clock = [0.0]
            process = mock.Mock(spec=subprocess.Popen)

            def wait(timeout: float) -> int:
                """Advance the synthetic child and publish its second cell."""

                clock[0] = min(0.6, clock[0] + timeout)
                if clock[0] >= 0.3 and not second.exists():
                    second.parent.mkdir(parents=True)
                    second.write_text("started", encoding="utf-8")
                if clock[0] >= 0.6:
                    return 0
                raise subprocess.TimeoutExpired("virtual parity child", timeout)

            process.wait.side_effect = wait
            process.poll.side_effect = lambda: 0 if clock[0] >= 0.6 else None
            evidence = campaigns.ProcessTerminationEvidence()
            with (
                mock.patch.object(campaigns.subprocess, "Popen", return_value=process),
                mock.patch.object(campaigns.time, "monotonic", side_effect=lambda: clock[0]),
                mock.patch.object(campaigns, "_terminate_process_group") as terminate,
            ):
                return_code = campaigns._run_process(
                    ["virtual-parity-child"],
                    0.2,
                    exact_cell_watch=campaigns.ExactCellTimeoutWatch(
                        timeout_seconds=0.5,
                        progress_files=(
                            ("MatrixSuite.ProductionParity/First", first),
                            ("MatrixSuite.ProductionParity/Second", second),
                        ),
                        not_before_wall_time_ns=0,
                    ),
                    termination_evidence=evidence,
                )
                terminate.assert_not_called()

        self.assertEqual(return_code, 0)
        self.assertGreater(clock[0], 0.5)
        self.assertEqual(
            evidence.kind,
            campaigns.ProcessTerminationKind.NONE,
        )

    def test_campaign_cancellation_terminates_the_active_process_group(
        self,
    ) -> None:
        """A sibling red must stop both CTest and its MPI-style children."""

        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            child_ready = directory / "child-ready"
            child_terminated = directory / "child-terminated"
            parent_ready = directory / "parent-ready"
            child_script = f"""
import signal
import time
from pathlib import Path

ready = Path({str(child_ready)!r})
terminated = Path({str(child_terminated)!r})

def stop(_signum, _frame):
    terminated.write_text("terminated")
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
ready.write_text("ready")
while True:
    time.sleep(1)
"""
            parent_script = f"""
import subprocess
import sys
import time
from pathlib import Path

child_ready = Path({str(child_ready)!r})
subprocess.Popen([sys.executable, "-c", {child_script!r}])
deadline = time.monotonic() + 5.0
while not child_ready.exists() and time.monotonic() < deadline:
    time.sleep(0.01)
Path({str(parent_ready)!r}).write_text("ready")
time.sleep(30)
"""
            cancellation = campaigns.CampaignCancellation()
            evidence = campaigns.ProcessTerminationEvidence()

            def cancel_active_group() -> None:
                deadline = campaigns.time.monotonic() + 5.0
                while (
                    not parent_ready.exists()
                    and campaigns.time.monotonic() < deadline
                ):
                    campaigns.time.sleep(0.01)
                cancellation.request_after_failure("first-red-campaign")

            publisher = campaigns.threading.Thread(target=cancel_active_group)
            publisher.start()
            started = campaigns.time.monotonic()
            return_code = campaigns._run_process(
                [sys.executable, "-c", parent_script],
                10.0,
                cancellation=cancellation,
                termination_evidence=evidence,
            )
            publisher.join(timeout=1.0)

            terminated_deadline = campaigns.time.monotonic() + 1.0
            while (
                not child_terminated.exists()
                and campaigns.time.monotonic() < terminated_deadline
            ):
                campaigns.time.sleep(0.01)

            self.assertTrue(parent_ready.exists())
            self.assertTrue(child_ready.exists())
            self.assertTrue(child_terminated.exists())

        self.assertEqual(return_code, 130)
        self.assertLess(campaigns.time.monotonic() - started, 2.0)
        self.assertEqual(
            evidence.kind,
            campaigns.ProcessTerminationKind.CAMPAIGN_CANCELLED,
        )
        self.assertEqual(evidence.cancelling_campaign, "first-red-campaign")

    @mock.patch.object(campaigns, "_run_process")
    def test_campaign_receives_only_the_completion_timeout_remaining(
        self, run_process: mock.Mock
    ) -> None:
        cell = campaigns.CampaignCell(
            "V2_Integration_Parity_Qwen35_LocalTP_"
            "ProductionCampaign_ROCm_ALL_PRECISIONS",
            campaigns.CampaignGroup("ROCm", "ALL"),
        )
        run_process.return_value = 0

        environment = {"LLAMINAR_TEST_ENVIRONMENT_PASSTHROUGH": "proof"}
        result = campaigns.run_campaign(
            Path("build"),
            cell,
            campaigns.COMPLETION_TIMEOUT_SECONDS,
            target_seconds=campaigns.GLOBAL_TARGET_SECONDS,
            environment_overrides=environment,
        )

        self.assertEqual(
            result.test_type, "V2_Integration_Parity_Qwen35_LocalTP"
        )
        self.assertEqual(result.campaign, cell.name)
        self.assertEqual(result.backends, "ROCm")
        self.assertEqual(result.precision_set, "ALL")
        self.assertEqual(result.precision_types, ("TOPOLOGY_DEFAULT",))
        self.assertEqual(result.gtest_cases, ())
        self.assertTrue(result.target_met)
        command = run_process.call_args.args[0]
        self.assertRegex(cell.name, command[command.index("-R") + 1])
        self.assertIn("--no-tests=error", command)
        self.assertEqual(
            command[command.index("-FA") + 1],
            campaigns.MODEL_FIXTURE_NAME,
        )
        self.assertEqual(
            run_process.call_args.args[1],
            campaigns.COMPLETION_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            run_process.call_args.kwargs["environment_overrides"],
            environment,
        )
        self.assertIsNone(run_process.call_args.kwargs["exact_cell_watch"])
        self.assertIsInstance(
            run_process.call_args.kwargs["termination_evidence"],
            campaigns.ProcessTerminationEvidence,
        )
        self.assertEqual(
            result.exact_cell_timeout_seconds,
            campaigns.EXACT_CELL_TIMEOUT_SECONDS,
        )

    def test_campaign_artifacts_must_be_fresh_complete_and_schema_exact(self) -> None:
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=("MatrixSuite.ProductionParity/CPU_KV_FP16",),
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            result_directory = root / campaigns._gtest_artifact_directory_name(
                cell.gtest_cases[0]
            )
            started_ns = campaigns.time.time_ns()
            self.write_canonical_artifacts(result_directory)

            count, directories, errors = campaigns.validate_campaign_artifacts(
                cell,
                started_ns,
                revision_results_root=root,
            )

            self.assertEqual(count, len(campaigns.REQUIRED_CSV_HEADERS))
            self.assertEqual(directories, (str(result_directory),))
            self.assertEqual(errors, ())

            (result_directory / "prefill_stages.csv").unlink()
            count, _, errors = campaigns.validate_campaign_artifacts(
                cell,
                started_ns,
                revision_results_root=root,
            )

        self.assertEqual(count, len(campaigns.REQUIRED_CSV_HEADERS) - 1)
        self.assertTrue(
            any("missing prefill_stages.csv" in error for error in errors)
        )

    def test_typed_mtp_cell_requires_exact_transaction_evidence(self) -> None:
        gtest_case = (
            "MatrixSuite.ProductionParity/"
            "Qwen36_CUDA0_ActFP32_KVFP16_MTPDepth15"
        )
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CUDA_ALL_PRECISIONS",
            campaigns.CampaignGroup("CUDA", "ALL"),
            gtest_cases=(gtest_case,),
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            result_directory = root / campaigns._gtest_artifact_directory_name(
                gtest_case
            )
            self.write_canonical_artifacts(result_directory)

            count, _, errors = campaigns.validate_campaign_artifacts(
                cell,
                campaigns.time.time_ns(),
                revision_results_root=root,
            )
            self.assertEqual(count, len(campaigns.REQUIRED_CSV_HEADERS))
            self.assertTrue(
                any("missing mtp_transactions.csv" in error for error in errors)
            )

            columns = next(
                campaigns.csv.reader([campaigns.MTP_TRANSACTIONS_HEADER])
            )
            self.assertIn("acceptance_witness_executed", columns)
            self.assertIn(
                "acceptance_witness_accepted_token_delta", columns
            )
            self.assertIn("dynamic_policy_witness_executed", columns)
            self.assertIn(
                "dynamic_policy_witness_serial_oracle_tokens", columns
            )
            (result_directory / "mtp_transactions.csv").write_text(
                campaigns.MTP_TRANSACTIONS_HEADER
                + "\n"
                + ",".join("value" for _ in columns)
                + "\n",
                encoding="utf-8",
            )
            (result_directory / "mtp_native_verifier_rows.csv").write_text(
                campaigns.NATIVE_VERIFIER_ROWS_HEADER + "\n" + "".join(
                    f"0,4,{stage},16,0,128,exact,0,0,0,0,1\n"
                    for stage in ("EMBEDDING", "FINAL_NORM", "LM_HEAD")),
                encoding="utf-8",
            )
            count, _, errors = campaigns.validate_campaign_artifacts(
                cell,
                campaigns.time.time_ns(),
                revision_results_root=root,
            )

        self.assertEqual(count, len(campaigns.REQUIRED_CSV_HEADERS) + 2)
        self.assertEqual(errors, ())

    def test_dynamic_acceptance_requires_authenticated_complete_continuation(self) -> None:
        header = campaigns.MTP_ACCEPTANCE_WITNESS_HEADER.split(",")
        row = "2,71093,12305,15,15,1,2,71093;12305;198;464,71093;12305;198;464,2,true,15,true,true".split(",")
        rows = [header, row]
        self.assertIsNone(campaigns.validate_mtp_acceptance_witness(rows))
        self.assertIsNotNone(campaigns.validate_mtp_acceptance_witness([header]))
        self.assertIsNotNone(campaigns.validate_mtp_acceptance_witness(rows + [row]))
        for field, value in (
            ("reference_step", "-1"), ("condition_token", "271"),
            ("authenticated_first_draft", "760"), ("admitted_depth", "1"),
            ("attempted_drafts", "14"), ("accepted_drafts", "0"),
            ("accepted_drafts", "16"), ("verifier_transactions", "0"),
            ("emitted_tokens", "71093"), ("serial_tokens", "71093;760;198;464"),
            ("continuation_tokens", "1"), ("state_byte_exact", "false"),
            ("accepted_drafts", "nan"), ("observed_depth", "1"),
            ("prefix_restored", "false"), ("adaptive_enabled", "false"),
        ):
            mutated = [list(values) for values in rows]
            mutated[1][header.index(field)] = value
            with self.subTest(field=field, value=value):
                self.assertIsNotNone(campaigns.validate_mtp_acceptance_witness(mutated))
        dynamic_headers = campaigns._required_csv_headers_for_case(
            "Matrix.ProductionParity/Qwen36MoE_CPU0_MTPDynamicDepth")
        fixed_headers = campaigns._required_csv_headers_for_case(
            "Matrix.ProductionParity/Qwen36MoE_CPU0_MTPDepth15")
        self.assertEqual(dynamic_headers["mtp_acceptance_witness.csv"],
                         campaigns.MTP_ACCEPTANCE_WITNESS_HEADER)
        self.assertNotIn("mtp_acceptance_witness.csv", fixed_headers)
        self.assertIn("mtp_acceptance_witness.csv", campaigns.CSV_ARTIFACTS_REQUIRING_DATA)
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=("Matrix.ProductionParity/Qwen36MoE_CPU0_MTPDynamicDepth",),
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            root = Path(raw_directory)
            result_directory = root / campaigns._gtest_artifact_directory_name(cell.gtest_cases[0])
            self.write_canonical_artifacts(result_directory)
            _, _, errors = campaigns.validate_campaign_artifacts(
                cell, campaigns.time.time_ns(), revision_results_root=root)
            self.assertTrue(any("missing mtp_acceptance_witness.csv" in error for error in errors))
            path = result_directory / "mtp_acceptance_witness.csv"
            path.write_text(campaigns.MTP_ACCEPTANCE_WITNESS_HEADER + "\n" + ",".join(row) + "\n")
            _, _, errors = campaigns.validate_campaign_artifacts(
                cell, campaigns.time.time_ns(), revision_results_root=root)
            self.assertFalse(any("mtp_acceptance_witness.csv" in error for error in errors))
            row[header.index("state_byte_exact")] = "false"
            path.write_text(campaigns.MTP_ACCEPTANCE_WITNESS_HEADER + "\n" + ",".join(row) + "\n")
            _, _, errors = campaigns.validate_campaign_artifacts(
                cell, campaigns.time.time_ns(), revision_results_root=root)
            self.assertTrue(any("mtp_acceptance_witness.csv" in error for error in errors))

    def test_native_verifier_artifacts_reject_close_or_incomplete_evidence(self) -> None:
        header = campaigns.NATIVE_VERIFIER_ROWS_HEADER.split(",")
        rows = [header] + [
            f"0,4,{stage},16,0,128,exact,0,0,0,0,1".split(",")
            for stage in ("EMBEDDING", "FINAL_NORM", "LM_HEAD")
        ]
        self.assertIsNone(campaigns.validate_native_verifier_rows(rows))
        self.assertIsNotNone(campaigns.validate_native_verifier_rows(rows[:-1]))
        self.assertIsNotNone(campaigns.validate_native_verifier_rows(rows + [rows[1]]))
        for field, value in (("status", "byte_mismatch"), ("passed", "0"),
                             ("max_abs_diff", "1e-7"), ("max_abs_diff", "nan"),
                             ("physical_rows", "1"), ("row_elements", "0"),
                             ("condition_position", "5"), ("row", "1")):
            mutated = [list(row) for row in rows]
            mutated[-1][header.index(field)] = value
            with self.subTest(field=field, value=value):
                self.assertIsNotNone(campaigns.validate_native_verifier_rows(mutated))

    @mock.patch.object(
        campaigns,
        "validate_campaign_artifacts",
        return_value=(6, (), ("missing prefill_stages.csv",)),
    )
    @mock.patch.object(campaigns, "_run_process", return_value=0)
    def test_passing_ctest_cannot_hide_an_artifact_contract_failure(
        self,
        _run_process: mock.Mock,
        _validate: mock.Mock,
    ) -> None:
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=("MatrixSuite.ProductionParity/CPU_KV_FP16",),
        )

        result = campaigns.run_campaign(
            Path("build"), cell, 30.0, artifact_results_root=Path("artifacts"))

        self.assertEqual(result.return_code, 126)
        self.assertEqual(result.outcome, "artifact_contract_failed")
        self.assertFalse(result.artifact_contract_passed)
        self.assertEqual(result.validated_artifact_file_count, 6)

    @mock.patch.object(
        campaigns,
        "validate_campaign_artifacts",
        return_value=(0, (), ()),
    )
    @mock.patch.object(campaigns, "_run_process")
    def test_campaign_reports_exact_timed_out_cell(
        self,
        run_process: mock.Mock,
        _validate: mock.Mock,
    ) -> None:
        """The report must distinguish one cell timeout from the global guard."""

        case = "MatrixSuite.ProductionParity/Depth1"
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CUDA_ALL_PRECISIONS",
            campaigns.CampaignGroup("CUDA", "ALL"),
            gtest_cases=(case,),
        )

        def expire_cell(*_args: object, **kwargs: object) -> int:
            evidence = kwargs["termination_evidence"]
            assert isinstance(evidence, campaigns.ProcessTerminationEvidence)
            evidence.kind = campaigns.ProcessTerminationKind.EXACT_CELL_TIMEOUT
            evidence.exact_gtest_case = case
            return 124

        run_process.side_effect = expire_cell

        result = campaigns.run_campaign(
            Path("build"),
            cell,
            21600.0,
            artifact_results_root=Path("artifacts"),
        )

        self.assertEqual(result.return_code, 124)
        self.assertEqual(result.outcome, "exact_cell_timeout")
        self.assertEqual(result.timed_out_gtest_case, case)
        self.assertEqual(
            result.exact_cell_timeout_seconds,
            campaigns.EXACT_CELL_TIMEOUT_SECONDS,
        )

    @mock.patch.object(campaigns, "_run_process", return_value=0)
    def test_soft_target_never_becomes_the_process_timeout(
        self, run_process: mock.Mock
    ) -> None:
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
        )

        result = campaigns.run_campaign(
            Path("build"),
            cell,
            12345.0,
            global_started_at=campaigns.time.monotonic() - 2.0,
            target_seconds=1.0,
        )

        self.assertEqual(result.return_code, 0)
        self.assertFalse(result.target_met)
        self.assertEqual(run_process.call_args.args[1], 12345.0)
        self.assertEqual(result.outcome, "completed")

    def test_scheduler_overlaps_only_backend_disjoint_campaigns(self) -> None:
        cells = campaigns.scheduling_order(
            [
                campaigns.CampaignCell(
                    "cpu_ProductionCampaign_CPU_ALL_PRECISIONS",
                    campaigns.CampaignGroup("CPU", "ALL"),
                ),
                campaigns.CampaignCell(
                    "cuda_ProductionCampaign_CUDA_ALL_PRECISIONS",
                    campaigns.CampaignGroup("CUDA", "ALL"),
                ),
                campaigns.CampaignCell(
                    "rocm_ProductionCampaign_ROCm_ALL_PRECISIONS",
                    campaigns.CampaignGroup("ROCm", "ALL"),
                ),
                campaigns.CampaignCell(
                    "hybrid_ProductionCampaign_CPU_CUDA_ALL_PRECISIONS",
                    campaigns.CampaignGroup("CPU+CUDA", "ALL"),
                ),
            ]
        )

        selected = campaigns.select_runnable_campaigns(cells, set())

        self.assertEqual(
            [cell.group.backends for cell in selected],
            ["CPU+CUDA", "ROCm"],
        )
        claimed: set[str] = set()
        for cell in selected:
            resources = campaigns.campaign_resources(cell)
            self.assertTrue(claimed.isdisjoint(resources))
            claimed.update(resources)

        with_cuda_busy = campaigns.select_runnable_campaigns(cells, {"CUDA"})
        self.assertEqual(
            [cell.group.backends for cell in with_cuda_busy],
            ["CPU", "ROCm"],
        )

    def test_scheduler_prioritizes_unseen_then_partial_then_complete(
        self,
    ) -> None:
        complete_cases = (
            "CompleteSuite.ProductionParity/Ordinal",
            "CompleteSuite.ProductionParity/Random",
        )
        partial_cases = (
            "PartialSuite.ProductionParity/Ordinal",
            "PartialSuite.ProductionParity/Random",
        )
        unseen_cases = (
            "UnseenSuite.ProductionParity/Ordinal",
            "UnseenSuite.ProductionParity/Random",
        )
        complete = campaigns.CampaignCell(
            "a_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=complete_cases,
        )
        partial = campaigns.CampaignCell(
            "b_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=partial_cases,
        )
        unseen = campaigns.CampaignCell(
            "c_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            gtest_cases=unseen_cases,
        )
        selected = [complete, partial, unseen]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for gtest_case in (*complete_cases, partial_cases[0]):
                self.write_canonical_artifacts(
                    root
                    / campaigns._gtest_artifact_directory_name(gtest_case)
                )

            evidence = campaigns.inspect_prior_artifact_evidence(
                selected,
                (root,),
            )
            ordered = campaigns.scheduling_order(
                selected,
                prior_evidence=evidence,
            )

        self.assertEqual(ordered, [unseen, partial, complete])
        self.assertEqual(
            campaigns.scheduling_order(selected),
            [complete, partial, unseen],
        )
        self.assertEqual(len(evidence.observed_gtest_cases), 3)
        self.assertEqual(
            evidence.coverage_for(unseen).kind,
            campaigns.PriorEvidenceCoverageKind.UNSEEN,
        )
        self.assertEqual(
            evidence.coverage_for(partial).kind,
            campaigns.PriorEvidenceCoverageKind.PARTIAL,
        )
        self.assertEqual(
            evidence.coverage_for(complete).kind,
            campaigns.PriorEvidenceCoverageKind.COMPLETE,
        )
        self.assertEqual(
            campaigns.prior_evidence_campaign_counts(selected, evidence),
            {
                campaigns.PriorEvidenceCoverageKind.UNSEEN: 1,
                campaigns.PriorEvidenceCoverageKind.PARTIAL: 1,
                campaigns.PriorEvidenceCoverageKind.COMPLETE: 1,
            },
        )
        self.assertEqual(
            {
                (cell.name, cell.gtest_cases)
                for cell in ordered
            },
            {
                (cell.name, cell.gtest_cases)
                for cell in selected
            },
        )

    def test_prior_artifact_roots_are_repeatable_explicit_directories(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            arguments = campaigns.parse_args(
                [
                    "--prioritize-unseen-from-artifact-root",
                    str(root),
                    "--prioritize-unseen-from-artifact-root",
                    str(root),
                ]
            )

        self.assertEqual(arguments.prior_artifact_roots, (root,))

    @mock.patch.object(campaigns, "run_campaign")
    def test_matrix_admits_remaining_campaigns_after_target_is_missed(
        self, run_campaign: mock.Mock
    ) -> None:
        cells = [
            campaigns.CampaignCell(
                f"case_{index}_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
            )
            for index in range(2)
        ]

        def completed_result(
            _build_dir: Path,
            cell: campaigns.CampaignCell,
            _completion_timeout_seconds: float | None,
            **_kwargs: object,
        ) -> campaigns.CampaignResult:
            self.assertIsNone(_completion_timeout_seconds)
            return campaigns.CampaignResult(
                campaign=cell.name,
                test_type=cell.test_type,
                backends=cell.group.backends,
                precision_set=cell.group.kv_precision,
                precision_types=cell.precision_types,
                gtest_cases=cell.gtest_cases,
                elapsed_seconds=0.1,
                target_seconds=1.0,
                return_code=0,
                target_met=False,
                started_offset_seconds=2.0,
                finished_offset_seconds=2.1,
            )

        run_campaign.side_effect = completed_result
        results, _ = campaigns.run_campaign_matrix(
            Path("build"),
            cells,
            target_seconds=1.0,
            global_started_at=campaigns.time.monotonic() - 31.0,
        )

        self.assertEqual(run_campaign.call_count, 2)
        self.assertEqual([result.campaign for result in results], [c.name for c in cells])
        self.assertTrue(all(result.return_code == 0 for result in results))
        self.assertTrue(all(not result.target_met for result in results))

    @mock.patch.object(campaigns, "run_campaign")
    def test_matrix_first_failure_cancels_sibling_and_stops_admission(
        self,
        run_campaign: mock.Mock,
    ) -> None:
        """Only the initially admitted disjoint set may run after one red."""

        first = campaigns.CampaignCell(
            "a_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
        )
        pending = campaigns.CampaignCell(
            "b_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
        )
        sibling = campaigns.CampaignCell(
            "c_ProductionCampaign_CUDA_ALL_PRECISIONS",
            campaigns.CampaignGroup("CUDA", "ALL"),
        )
        sibling_started = campaigns.threading.Event()
        called: list[str] = []

        def result_for(
            _build_dir: Path,
            cell: campaigns.CampaignCell,
            _completion_timeout_seconds: float,
            **kwargs: object,
        ) -> campaigns.CampaignResult:
            called.append(cell.name)
            cancellation = kwargs["cancellation"]
            assert isinstance(cancellation, campaigns.CampaignCancellation)
            if cell == first:
                self.assertTrue(sibling_started.wait(timeout=1.0))
                return_code = 17
                outcome = "completed"
                cancelled_by = ""
            elif cell == sibling:
                sibling_started.set()
                deadline = campaigns.time.monotonic() + 1.0
                while (
                    not cancellation.requested
                    and campaigns.time.monotonic() < deadline
                ):
                    campaigns.time.sleep(0.01)
                self.assertTrue(cancellation.requested)
                return_code = 130
                outcome = "cancelled_after_campaign_failure"
                cancelled_by = cancellation.failing_campaign
            else:  # pragma: no cover - admission is the invariant under test
                self.fail("pending campaign was admitted after the first red")

            return campaigns.CampaignResult(
                campaign=cell.name,
                test_type=cell.test_type,
                backends=cell.group.backends,
                precision_set=cell.group.kv_precision,
                precision_types=cell.precision_types,
                gtest_cases=cell.gtest_cases,
                elapsed_seconds=0.1,
                target_seconds=30.0,
                return_code=return_code,
                target_met=True,
                cancelled_by_campaign=cancelled_by,
                outcome=outcome,
                artifact_contract_passed=(return_code == 0),
            )

        run_campaign.side_effect = result_for
        results, _ = campaigns.run_campaign_matrix(
            Path("build"),
            [first, pending, sibling],
            target_seconds=30.0,
        )

        by_campaign = {result.campaign: result for result in results}
        self.assertCountEqual(called, [first.name, sibling.name])
        self.assertEqual(by_campaign[first.name].return_code, 17)
        self.assertEqual(
            by_campaign[pending.name].outcome,
            "not_started_after_campaign_failure",
        )
        self.assertEqual(
            by_campaign[sibling.name].outcome,
            "cancelled_after_campaign_failure",
        )
        self.assertEqual(
            by_campaign[pending.name].cancelled_by_campaign,
            first.name,
        )
        self.assertEqual(
            by_campaign[sibling.name].cancelled_by_campaign,
            first.name,
        )

    def test_ctest_exact_regex_selects_one_real_registered_test(self) -> None:
        """The emitted expression must be understood by CTest, not just Python."""

        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            test_name = "Suite.ProductionCampaign/CPU_ALL_PRECISIONS"
            (directory / "CTestTestfile.cmake").write_text(
                f'add_test("{test_name}" "/bin/true")\n',
                encoding="utf-8",
            )
            cell = campaigns.CampaignCell(
                test_name,
                campaigns.CampaignGroup("CPU", "ALL"),
            )
            completed = subprocess.run(
                [
                    "ctest",
                    "--test-dir",
                    str(directory),
                    "--no-tests=error",
                    "-R",
                    campaigns._ctest_exact_regex([cell]),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(
            completed.returncode,
            0,
            msg=completed.stderr or completed.stdout,
        )
        # CTest 4.x removed the redundant `0 tests failed` clause while
        # retaining the same success/count semantics. Accept both renderings;
        # the return code and exact total are the contract under test.
        self.assertRegex(
            completed.stdout,
            r"100% tests passed(?:, 0 tests failed)? out of 1",
        )

    def test_duration_rejects_non_finite_values(self) -> None:
        for value in ("nan", "inf", "-inf", "0"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    campaigns.argparse.ArgumentTypeError,
                    "finite and positive",
                ):
                    campaigns._positive_seconds(value)

    def test_cmake_discovery_groups_production_cells_by_backend(self) -> None:
        discovery = (
            REPO_ROOT / "tests" / "v2" / "cmake" /
            "V2ParityTestDiscovery.cmake"
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            executable = directory / "v2_integration_parity_fake_single_device_matrix"
            executable.write_text(
                "#!/bin/sh\n"
                f"printf '%s' \"${{OMPI_MCA_btl_vader_single_copy_mechanism-__native__}}\" > '{directory / 'mpi-selection.txt'}'\n"
                "cat <<'EOF'\n"
                "MatrixSuite.\n"
                '  ProductionParity/CPU_KV_FP16  # GetParam() = {"argv":["truncated...\n'
                '  ProductionParity/CPU_KV_Q8_1  # GetParam() = {"argv":["a;b;c...\n'
                '  ProductionParity/CUDA_KV_FP16  # GetParam() = [ [ ] unmatched...\n'
                '  ProductionParity/CUDA_ROCm_CPU_KV_FP16  # GetParam() = ] ] \\ ; ...\n'
                "  FocusedInfrastructure/CPU\n"
                "EOF\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            model = directory / "test.gguf"
            model.write_bytes(b"gguf")
            cpu_model = directory / "cpu.gguf"
            cuda_model = directory / "cuda.gguf"
            rocm_model = directory / "rocm.gguf"
            for backend_model in (cpu_model, cuda_model, rocm_model):
                backend_model.write_bytes(backend_model.name.encode("utf-8"))
            generated = directory / "discovered.cmake"

            inherited = dict(os.environ)
            inherited.pop("OMPI_MCA_btl_vader_single_copy_mechanism", None)
            completed = subprocess.run(
                [
                    "cmake",
                    f"-DTEST_EXECUTABLE={executable}",
                    f"-DCTEST_FILE={generated}",
                    *discovery_session_arguments(directory),
                    "-DTEST_PREFIX=V2_Integration_Parity_Fake",
                    "-DLABELS=V2;Integration;Parity;CPU;CUDA;ROCm;NCCL;RCCL",
                    "-DMPI_PROCS=1",
                    "-DNUM_SOCKETS=1",
                    "-DCORES_PER_SOCKET=4",
                    f"-DWORKING_DIR={directory}",
                    "-DTIMEOUT=90",
                    f"-DMODEL_FILES_SERIALIZED={model}",
                    f"-DCPU_MODEL_FILES_SERIALIZED={cpu_model}",
                    f"-DCUDA_MODEL_FILES_SERIALIZED={cuda_model}",
                    f"-DROCM_MODEL_FILES_SERIALIZED={rocm_model}",
                    "-P",
                    str(discovery),
                ],
                env=inherited,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stderr or completed.stdout,
            )
            registration = generated.read_text(encoding="utf-8")
            self.assertNotIn("btl_vader_single_copy_mechanism", registration)
            self.assertEqual((directory/'mpi-selection.txt').read_text(), '__native__')
            explicit = subprocess.run(completed.args, env={**inherited,
                "OMPI_MCA_btl_vader_single_copy_mechanism": "cma"},
                check=False, capture_output=True, text=True)
            self.assertEqual(explicit.returncode, 0, explicit.stdout + explicit.stderr)
            self.assertEqual((directory/'mpi-selection.txt').read_text(), 'cma')
            self.assertNotIn("btl_vader_single_copy_mechanism", generated.read_text())

            # The same production inventory must not be published under a
            # cell-shaped or legacy binary identity. Exercise real discovery,
            # not a source scan of the target declarations.
            stale_executable = directory / "v2_integration_parity_fake_fp16"
            executable.rename(stale_executable)
            stale_command = list(completed.args)
            stale_command[1] = f"-DTEST_EXECUTABLE={stale_executable}"
            rejected = subprocess.run(
                stale_command, check=False, capture_output=True, text=True
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("configuration axes belong in generated cell names",
                          " ".join(rejected.stderr.split()))

        self.assertEqual(
            registration.count(
                'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CPU_ALL_PRECISIONS"'
            ),
            1,
        )
        self.assertEqual(
            registration.count(
                'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CUDA_ALL_PRECISIONS"'
            ),
            1,
        )
        self.assertEqual(
            registration.count(
                'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CPU_CUDA_ROCm_ALL_PRECISIONS"'
            ),
            1,
        )
        self.assertIn(
            "MatrixSuite.ProductionParity/CPU_KV_FP16:"
            "MatrixSuite.ProductionParity/CPU_KV_Q8_1",
            registration,
        )
        self.assertIn("LLAMINAR_PRODUCTION_PARITY_PROCESS_CAMPAIGN=1", registration)
        cpu_campaign = registration.split(
            'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CPU_ALL_PRECISIONS"',
            1,
        )[1].split(
            'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CUDA_ALL_PRECISIONS"',
            1,
        )[0]
        cuda_campaign = registration.split(
            'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CUDA_ALL_PRECISIONS"',
            1,
        )[1].split(
            'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CPU_CUDA_ROCm_ALL_PRECISIONS"',
            1,
        )[0]
        hybrid_campaign = registration.split(
            'add_test("V2_Integration_Parity_Fake_ProductionCampaign_CPU_CUDA_ROCm_ALL_PRECISIONS"',
            1,
        )[1]
        self.assertIn("LLAMINAR_LOG_LEVEL=INFO", cpu_campaign)
        self.assertIn(
            f"{campaigns.MODEL_MANIFEST_ENV}={model}|{cpu_model}",
            cpu_campaign,
        )
        self.assertIn(f'REQUIRED_FILES "{model};{cpu_model}"', cpu_campaign)
        self.assertIn("LLAMINAR_FORCE_CPU_ONLY_STARTUP=1", cpu_campaign)
        self.assertNotIn("LLAMINAR_SKIP_ROCM_STARTUP=1", cpu_campaign)
        self.assertNotIn("NCCL", cpu_campaign)
        self.assertNotIn("RCCL", cpu_campaign)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", cpu_campaign)
        self.assertIn("LLAMINAR_LOG_LEVEL=INFO", cuda_campaign)
        self.assertIn(
            f"{campaigns.MODEL_MANIFEST_ENV}={model}|{cuda_model}",
            cuda_campaign,
        )
        self.assertIn(f'REQUIRED_FILES "{model};{cuda_model}"', cuda_campaign)
        self.assertIn("LLAMINAR_SKIP_ROCM_STARTUP=1", cuda_campaign)
        self.assertNotIn("LLAMINAR_FORCE_CPU_ONLY_STARTUP=1", cuda_campaign)
        self.assertIn("NCCL", cuda_campaign)
        self.assertNotIn("RCCL", cuda_campaign)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", cuda_campaign)
        self.assertIn("LLAMINAR_LOG_LEVEL=INFO", hybrid_campaign)
        self.assertIn(
            f"{campaigns.MODEL_MANIFEST_ENV}="
            f"{model}|{cpu_model}|{cuda_model}|{rocm_model}",
            hybrid_campaign,
        )
        self.assertIn(
            f'REQUIRED_FILES "{model};{cpu_model};{cuda_model};{rocm_model}"',
            hybrid_campaign,
        )
        self.assertNotIn("LLAMINAR_FORCE_CPU_ONLY_STARTUP=1", hybrid_campaign)
        self.assertNotIn("LLAMINAR_SKIP_CUDA_STARTUP=1", hybrid_campaign)
        self.assertNotIn("LLAMINAR_SKIP_ROCM_STARTUP=1", hybrid_campaign)
        self.assertIn("NCCL", hybrid_campaign)
        self.assertIn("RCCL", hybrid_campaign)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION=9.0.6", hybrid_campaign)
        self.assertIn('ENVIRONMENT_MODIFICATION "HSA_OVERRIDE_GFX_VERSION=unset:"', hybrid_campaign)
        self.assertIn(
            f'TIMEOUT "{campaigns.REGISTERED_TIMEOUT_SECONDS:g}"',
            registration,
        )
        self.assertIn("FocusedInfrastructure_CPU", registration)
        self.assertNotIn("ProductionParity_CPU_KV_FP16", registration)

    def test_failed_or_empty_binary_discovery_is_fatal_not_an_empty_gate(self) -> None:
        """A broken list operation cannot publish a successful smaller matrix."""
        discovery = REPO_ROOT / "tests/v2/cmake/V2ParityTestDiscovery.cmake"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "v2_integration_parity_fake_matrix"
            output = root / "discovered.cmake"
            for script in ("exit 7", "exit 0"):
                with self.subTest(script=script):
                    binary.write_text("#!/bin/sh\n" + script + "\n")
                    binary.chmod(0o755)
                    result = subprocess.run(["cmake", f"-DTEST_EXECUTABLE={binary}",
                        f"-DCTEST_FILE={output}", *discovery_session_arguments(root), "-P", str(discovery)],
                        capture_output=True, text=True, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(output.exists())

    def test_cmake_discovery_shards_campaigns_by_explicit_mpi_world(self) -> None:
        discovery = (
            REPO_ROOT / "tests" / "v2" / "cmake" /
            "V2ParityTestDiscovery.cmake"
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            executable = directory / "v2_integration_parity_fake_single_device_matrix"
            executable.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "MatrixSuite.\n"
                "  ProductionParity/NodeTP_2xMPI_CPU\n"
                "  ProductionParity/NodeTP_4xMPI_CPU\n"
                "EOF\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            model = directory / "test.gguf"
            model.write_bytes(b"gguf")
            generated = directory / "discovered.cmake"

            completed = subprocess.run(
                [
                    "cmake",
                    f"-DTEST_EXECUTABLE={executable}",
                    f"-DCTEST_FILE={generated}",
                    *discovery_session_arguments(directory),
                    "-DTEST_PREFIX=V2_Integration_Parity_FakeNodeTP",
                    "-DLABELS=V2;Integration;Parity;CPU;MPI",
                    "-DMPI_PROCS=2",
                    "-DNUM_SOCKETS=2",
                    "-DCORES_PER_SOCKET=4",
                    f"-DWORKING_DIR={directory}",
                    "-DTIMEOUT=90",
                    f"-DMODEL_FILES_SERIALIZED={model}",
                    "-P",
                    str(discovery),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stderr or completed.stdout,
            )
            registration = generated.read_text(encoding="utf-8")

        default_name = (
            "V2_Integration_Parity_FakeNodeTP_"
            "ProductionCampaign_CPU_ALL_PRECISIONS"
        )
        four_rank_name = (
            "V2_Integration_Parity_FakeNodeTP_"
            "ProductionCampaign_CPU_MPI_4_ALL_PRECISIONS"
        )
        self.assertIn(f'add_test("{default_name}"', registration)
        self.assertIn(f'add_test("{four_rank_name}"', registration)
        self.assertIn(
            '"-np" "2"',
            registration.split(f'add_test("{default_name}"', 1)[1].split("\n", 1)[0],
        )
        self.assertIn(
            '"-np" "4"',
            registration.split(f'add_test("{four_rank_name}"', 1)[1].split("\n", 1)[0],
        )
        self.assertIn("ProductionParity/NodeTP_2xMPI_CPU", registration)
        self.assertIn("ProductionParity/NodeTP_4xMPI_CPU", registration)

    def test_cmake_discovery_honors_focused_test_mpi_world_suffix(self) -> None:
        """A focused topology suffix overrides the target's default MPI world."""

        discovery = (
            REPO_ROOT / "tests" / "v2" / "cmake" /
            "V2ParityTestDiscovery.cmake"
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            executable = directory / "v2_integration_parity_fake_single_device_matrix"
            executable.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "FocusedSuite.\n"
                "  SingleRankControl\n"
                "  MixedROCmCPUStaticPlacement_2xMPI\n"
                "EOF\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            generated = directory / "discovered.cmake"

            completed = subprocess.run(
                [
                    "cmake",
                    f"-DTEST_EXECUTABLE={executable}",
                    f"-DCTEST_FILE={generated}",
                    *discovery_session_arguments(directory),
                    "-DTEST_PREFIX=V2_Integration_Parity_FocusedMPI",
                    "-DLABELS=V2;Integration;Parity;CPU;ROCm;MPI",
                    "-DMPI_PROCS=1",
                    "-DNUM_SOCKETS=2",
                    "-DCORES_PER_SOCKET=4",
                    f"-DWORKING_DIR={directory}",
                    "-DTIMEOUT=90",
                    "-DNO_MODELS=ON",
                    "-P",
                    str(discovery),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stderr or completed.stdout,
            )
            registration = generated.read_text(encoding="utf-8")

        control_name = (
            "V2_Integration_Parity_FocusedMPI_"
            "FocusedSuite_SingleRankControl"
        )
        mixed_name = (
            "V2_Integration_Parity_FocusedMPI_"
            "FocusedSuite_MixedROCmCPUStaticPlacement_2xMPI"
        )
        self.assertIn(f'add_test("{control_name}"', registration)
        self.assertIn(f'add_test("{mixed_name}"', registration)
        control_command = registration.split(
            f'add_test("{control_name}"', 1
        )[1].split("\n", 1)[0]
        mixed_command = registration.split(
            f'add_test("{mixed_name}"', 1
        )[1].split("\n", 1)[0]
        self.assertIn('"-np" "1"', control_command)
        self.assertIn('"-np" "2"', mixed_command)

    def test_cmake_discovery_isolates_current_batch_llep_policy(self) -> None:
        """Unfinished LLEP can be omitted without bypassing canonical campaigns."""

        discovery = (
            REPO_ROOT / "tests" / "v2" / "cmake" /
            "V2ParityTestDiscovery.cmake"
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            executable = directory / "v2_integration_parity_fake_single_device_matrix"
            executable.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "MatrixSuite.\n"
                "  ProductionParity/CPU_Static_Ordinal\n"
                "  ProductionParity/CPU_DynamicMaintenance_Ordinal\n"
                "  ProductionParity/CPU_CurrentBatchLLEP_Ordinal\n"
                "EOF\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            model = directory / "test.gguf"
            model.write_bytes(b"gguf")
            generated = directory / "discovered.cmake"

            completed = subprocess.run(
                [
                    "cmake",
                    f"-DTEST_EXECUTABLE={executable}",
                    f"-DCTEST_FILE={generated}",
                    *discovery_session_arguments(directory),
                    "-DTEST_PREFIX=V2_Integration_Parity_FakePolicy",
                    "-DLABELS=V2;Integration;Parity;CPU;Static;Dynamic;LLEP",
                    "-DMPI_PROCS=1",
                    "-DNUM_SOCKETS=1",
                    "-DCORES_PER_SOCKET=4",
                    f"-DWORKING_DIR={directory}",
                    f"-DMODEL_FILES_SERIALIZED={model}",
                    "-P",
                    str(discovery),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stderr or completed.stdout,
            )
            registration = generated.read_text(encoding="utf-8")

        main_name = (
            "V2_Integration_Parity_FakePolicy_"
            "ProductionCampaign_CPU_ALL_PRECISIONS"
        )
        llep_name = (
            "V2_Integration_Parity_FakePolicy_LLEP_"
            "FocusedPolicySlice_CPU_ALL_PRECISIONS"
        )
        self.assertIn(f'add_test("{main_name}"', registration)
        self.assertIn(f'add_test("{llep_name}"', registration)
        main_command = registration.split(
            f'add_test("{main_name}"', 1
        )[1].split("\n", 1)[0]
        llep_command = registration.split(
            f'add_test("{llep_name}"', 1
        )[1].split("\n", 1)[0]
        self.assertIn("ProductionParity/CPU_Static_Ordinal", main_command)
        self.assertIn(
            "ProductionParity/CPU_DynamicMaintenance_Ordinal",
            main_command,
        )
        self.assertNotIn("CurrentBatchLLEP", main_command)
        self.assertIn(
            "ProductionParity/CPU_CurrentBatchLLEP_Ordinal",
            llep_command,
        )
        llep_registration = registration.split(
            f'add_test("{llep_name}"', 1
        )[1]
        llep_properties = llep_registration.split(
            "set_tests_properties", 1
        )[1].split(")\n\n", 1)[0]
        self.assertIn("UnfinishedPolicy", llep_properties)
        self.assertNotIn("WholeMatrix75MinuteTarget", llep_properties)
        self.assertNotRegex(llep_properties, r'LABELS "[^"]*Campaign')

    def test_cmake_discovery_isolates_declared_application_lifetimes(self) -> None:
        discovery = (
            REPO_ROOT / "tests" / "v2" / "cmake" /
            "V2ParityTestDiscovery.cmake"
        )
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            executable = directory / "v2_integration_parity_fake_single_device_matrix"
            executable.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "MatrixSuite.\n"
                "  ProductionParity/CUDA_ROCm_CPU\n"
                "  ProductionParity/SegmentedPrefill_CUDA_ROCm_CPU\n"
                "EOF\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            model = directory / "test.gguf"
            model.write_bytes(b"gguf")
            generated = directory / "discovered.cmake"

            completed = subprocess.run(
                [
                    "cmake",
                    f"-DTEST_EXECUTABLE={executable}",
                    f"-DCTEST_FILE={generated}",
                    *discovery_session_arguments(directory),
                    "-DTEST_PREFIX=V2_Integration_Parity_FakeOverlay",
                    "-DLABELS=V2;Integration;Parity;CPU;CUDA;ROCm;MPI",
                    "-DMPI_PROCS=2",
                    "-DNUM_SOCKETS=2",
                    "-DCORES_PER_SOCKET=4",
                    f"-DWORKING_DIR={directory}",
                    f"-DMODEL_FILES_SERIALIZED={model}",
                    "-DPRODUCTION_ISOLATED_TESTS_SERIALIZED=SegmentedPrefill",
                    "-P",
                    str(discovery),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stderr or completed.stdout,
            )
            registration = generated.read_text(encoding="utf-8")

        ordinary_name = (
            "V2_Integration_Parity_FakeOverlay_ProductionCampaign_"
            "CPU_CUDA_ROCm_ALL_PRECISIONS"
        )
        isolated_name_match = re.search(
            r'add_test\("(V2_Integration_Parity_FakeOverlay_'
            r'Isolated_SegmentedPrefill_[0-9a-f]{12}_ProductionCampaign_'
            r'CPU_CUDA_ROCm_ALL_PRECISIONS)"',
            registration,
        )
        self.assertIn(f'add_test("{ordinary_name}"', registration)
        self.assertIsNotNone(isolated_name_match)
        assert isolated_name_match is not None
        ordinary_command = registration.split(
            f'add_test("{ordinary_name}"', 1
        )[1].split("\n", 1)[0]
        isolated_command = registration.split(
            f'add_test("{isolated_name_match.group(1)}"', 1
        )[1].split("\n", 1)[0]
        self.assertIn("ProductionParity/CUDA_ROCm_CPU", ordinary_command)
        self.assertNotIn("SegmentedPrefill", ordinary_command)
        self.assertIn(
            "ProductionParity/SegmentedPrefill_CUDA_ROCm_CPU",
            isolated_command,
        )
        self.assertIn('LABELS "', registration)
        self.assertIn("FreshMPIWorld", registration)

    def test_exact_precision_types_are_derived_from_gtest_cells(self) -> None:
        cell = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",
            campaigns.CampaignGroup("CPU", "ALL"),
            (
                "Suite.ProductionParity/CPU_KV_TQ",
                "Suite.ProductionParity/CPU_KV_FP16",
                "Suite.ProductionParity/CPU_KV_Q8_1",
                "Suite.ProductionParity/"
                "Qwen36_CUDA0_ActFP32_KVFP32_MTPDepth3",
            ),
        )

        self.assertEqual(
            cell.precision_types,
            ("FP16", "FP32", "Q8_1", "TQ"),
        )

    def test_selected_models_expand_split_gguf_and_deduplicate_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            part_one = directory / "model-00001-of-00002.gguf"
            part_two = directory / "model-00002-of-00002.gguf"
            part_one.write_bytes(b"one")
            part_two.write_bytes(b"two")
            alias = directory / "alias.gguf"
            alias.symlink_to(part_one)
            cells = [
                campaigns.CampaignCell(
                    "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                    campaigns.CampaignGroup("CPU", "ALL"),
                    model_files=(str(part_one), str(alias)),
                )
            ]

            selected = campaigns.selected_model_files(cells)

        self.assertEqual(selected, (part_one.resolve(), part_two.resolve()))

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_ramdisk_staging_records_exact_bytes_and_publishes_read_only_models(
        self, filesystem_type: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            source = directory / "model.gguf"
            payload = (b"real-weights" * 1024) + b"tail"
            source.write_bytes(payload)
            cell = campaigns.CampaignCell(
                "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
                model_files=(str(source),),
            )
            staging = directory / "staged"

            evidence, actual_filesystem = campaigns.stage_models_in_ramdisk(
                [cell], staging, campaigns.time.monotonic() + 30.0
            )

            staged = staging / source.name
            self.assertEqual(staged.read_bytes(), payload)
            self.assertEqual(staged.stat().st_mode & 0o777, 0o400)
            self.assertEqual(actual_filesystem, "tmpfs")
            self.assertEqual(len(evidence), 1)
            self.assertEqual(evidence[0].size_bytes, len(payload))
            self.assertEqual(
                evidence[0].source_identity,
                campaigns._source_identity(source.stat()),
            )
            filesystem_type.assert_called_once_with(staging)

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_cache_reuses_same_inode_under_another_mount_spelling(self, _: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "host" / "model.gguf"
            alias = root / "container" / "model.gguf"
            source.parent.mkdir()
            alias.parent.mkdir()
            source.write_bytes(b"immutable model fixture")
            # Create both names before admission: linking changes ctime, whereas
            # an existing bind mount only changes the file's absolute spelling.
            os.link(source, alias)
            def selected(path):
                return campaigns.CampaignCell("cell", campaigns.CampaignGroup("CPU", "ALL"),
                                              model_files=(str(path),))
            with mock.patch.object(campaigns, "_stage_one_model", wraps=campaigns._stage_one_model) as copy:
                first, _ = campaigns.stage_models_in_ramdisk(
                    [selected(source)], root / "cache/models", None, persistent=True)
                second, _ = campaigns.stage_models_in_ramdisk(
                    [selected(alias)], root / "cache/models", None, persistent=True)
            self.assertEqual(copy.call_count, 1)
            self.assertEqual(first[0].cache_status, "copied")
            self.assertEqual(second[0].cache_status, "reused")
            self.assertEqual(second[0].source_path, str(alias))
            self.assertEqual(first[0].source_identity, second[0].source_identity)

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_ramdisk_cache_reuses_identity_stable_hits_without_reread(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            source = directory / "model.gguf"
            payload = (b"persistent-real-weights" * 1024) + b"tail"
            source.write_bytes(payload)
            cell = campaigns.CampaignCell(
                "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
                model_files=(str(source),),
            )
            staging = directory / "cache" / "models"

            with mock.patch.object(
                campaigns,
                "_stage_one_model",
                wraps=campaigns._stage_one_model,
            ) as stage_one:
                first, _ = campaigns.stage_models_in_ramdisk(
                    [cell],
                    staging,
                    campaigns.time.monotonic() + 30.0,
                    persistent=True,
                )
                second, _ = campaigns.stage_models_in_ramdisk(
                    [cell],
                    staging,
                    campaigns.time.monotonic() + 30.0,
                    persistent=True,
                )

            self.assertEqual(stage_one.call_count, 1)
            self.assertEqual(first[0].cache_status, "copied")
            self.assertEqual(second[0].cache_status, "reused")
            self.assertEqual(second[0].source_identity, first[0].source_identity)
            self.assertEqual((staging / source.name).read_bytes(), payload)
            manifest = json.loads(
                (staging.parent / "model-cache-manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                manifest["schema_version"],
                campaigns.PERSISTENT_MODEL_CACHE_SCHEMA_VERSION,
            )
            self.assertEqual(
                manifest["models"][source.name]["cached_identity"],
                list(campaigns._source_identity((staging / source.name).stat())),
            )
            self.assertNotIn("sha256", manifest["models"][source.name])

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_schema_one_cache_migrates_without_rereading_model_payload(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            source = directory / "model.gguf"
            source.write_bytes(b"persistent-real-weights")
            staging = directory / "cache" / "models"
            staging.mkdir(parents=True)
            destination = staging / source.name
            destination.write_bytes(source.read_bytes())
            destination.chmod(0o400)
            manifest_path = staging.parent / "model-cache-manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "models": {
                            source.name: {
                                "source_path": str(source),
                                "source_identity": list(
                                    campaigns._source_identity(source.stat())
                                ),
                                "cached_identity": list(
                                    campaigns._source_identity(destination.stat())
                                ),
                                "size_bytes": source.stat().st_size,
                                "sha256": "legacy-content-digest",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            cell = campaigns.CampaignCell(
                "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
                model_files=(str(source),),
            )

            with mock.patch.object(
                campaigns, "_stage_one_model", wraps=campaigns._stage_one_model
            ) as stage_one:
                evidence, _ = campaigns.stage_models_in_ramdisk(
                    [cell],
                    staging,
                    campaigns.time.monotonic() + 30.0,
                    persistent=True,
                )

            self.assertEqual(stage_one.call_count, 0)
            self.assertEqual(evidence[0].cache_status, "reused")
            migrated = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                migrated["schema_version"],
                campaigns.PERSISTENT_MODEL_CACHE_SCHEMA_VERSION,
            )
            self.assertNotIn("sha256", migrated["models"][source.name])

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_ramdisk_cache_refreshes_changed_source_atomically(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            source = directory / "model.gguf"
            source.write_bytes(b"old-real-weights")
            cell = campaigns.CampaignCell(
                "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
                model_files=(str(source),),
            )
            staging = directory / "cache" / "models"
            campaigns.stage_models_in_ramdisk(
                [cell],
                staging,
                campaigns.time.monotonic() + 30.0,
                persistent=True,
            )

            source.write_bytes(b"new-real-weights")
            refreshed, _ = campaigns.stage_models_in_ramdisk(
                [cell],
                staging,
                campaigns.time.monotonic() + 30.0,
                persistent=True,
            )

            self.assertEqual(refreshed[0].cache_status, "copied")
            self.assertEqual(
                (staging / source.name).read_bytes(),
                b"new-real-weights",
            )

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_workspace_survives_exit_for_manual_cleanup(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            ramdisk = Path(raw_directory)
            root = ramdisk / "stable-parity-cache"
            try:
                with campaigns.model_staging_workspace(
                    ramdisk,
                    Path("stable-parity-cache"),
                    campaigns.time.monotonic() + 30.0,
                ) as workspace:
                    marker = workspace.root / "operator-owned-marker"
                    marker.write_text("retained", encoding="utf-8")
                    self.assertTrue(workspace.persistent)
                    self.assertEqual(workspace.mode, "persistent")

                self.assertEqual(marker.read_text(encoding="utf-8"), "retained")
                self.assertEqual(root.stat().st_mode & 0o777, 0o500)
            finally:
                if root.exists():
                    campaigns._set_persistent_cache_write_access(
                        root,
                        writable=True,
                    )

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_workspace_seals_all_cache_owned_paths(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            ramdisk = Path(raw_directory)
            root = ramdisk / "stable-parity-cache"
            try:
                with campaigns.model_staging_workspace(
                    ramdisk,
                    Path("stable-parity-cache"),
                    campaigns.time.monotonic() + 30.0,
                ) as workspace:
                    workspace.models.mkdir()
                    published_model = workspace.models / "model.gguf"
                    published_model.write_bytes(b"published-model")

                    workspace.protect_published_models()

                    self.assertEqual(workspace.root.stat().st_mode & 0o777, 0o500)
                    self.assertEqual(workspace.models.stat().st_mode & 0o777, 0o500)
                    if os.geteuid() != 0:
                        with self.assertRaises(PermissionError):
                            published_model.unlink()

                self.assertEqual(root.stat().st_mode & 0o777, 0o500)
                self.assertEqual((root / "models").stat().st_mode & 0o777, 0o500)
                if os.geteuid() != 0:
                    with self.assertRaises(PermissionError):
                        published_model.unlink()
            finally:
                if root.exists():
                    campaigns._set_persistent_cache_write_access(
                        root,
                        writable=True,
                    )

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_workspace_reclaims_only_interrupted_transactions(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            ramdisk = Path(raw_directory)
            root = ramdisk / "stable-parity-cache"
            try:
                models = root / "models"
                models.mkdir(parents=True)
                interrupted_copy = models / ".model.gguf.copying-4242"
                interrupted_copy.write_bytes(b"partial-model")
                interrupted_manifest = (
                    root
                    / ".model-cache-manifest.json.publishing-4242-123456789"
                )
                interrupted_manifest.write_text("partial", encoding="utf-8")
                published_model = models / "model.gguf"
                published_model.write_bytes(b"published-model")
                operator_marker = root / "operator-owned-marker"
                operator_marker.write_text("retained", encoding="utf-8")

                with campaigns.model_staging_workspace(
                    ramdisk,
                    Path("stable-parity-cache"),
                    campaigns.time.monotonic() + 30.0,
                ) as workspace:
                    self.assertEqual(workspace.root, root)
                    self.assertFalse(interrupted_copy.exists())
                    self.assertFalse(interrupted_manifest.exists())
                    self.assertEqual(
                        published_model.read_bytes(),
                        b"published-model",
                    )
                    self.assertEqual(
                        operator_marker.read_text(encoding="utf-8"),
                        "retained",
                    )
            finally:
                if root.exists():
                    campaigns._set_persistent_cache_write_access(
                        root,
                        writable=True,
                    )

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_workspace_rejects_transaction_directory(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            ramdisk = Path(raw_directory)
            root = ramdisk / "stable-parity-cache"
            try:
                transaction = root / "models" / ".model.gguf.copying-4242"
                transaction.mkdir(parents=True)

                with self.assertRaisesRegex(
                    campaigns.ModelStagingError,
                    "transaction path is unexpectedly a directory",
                ):
                    with campaigns.model_staging_workspace(
                        ramdisk,
                        Path("stable-parity-cache"),
                        campaigns.time.monotonic() + 30.0,
                    ):
                        self.fail("corrupt transaction directory was accepted")
            finally:
                if root.exists():
                    campaigns._set_persistent_cache_write_access(
                        root,
                        writable=True,
                    )

    def test_persistent_cache_cli_is_explicit(self) -> None:
        args = campaigns.parse_args(
            ["--persistent-model-cache-dir", "/dev/shm/llaminar-parity-cache"]
        )

        self.assertEqual(
            args.persistent_model_cache_dir,
            Path("/dev/shm/llaminar-parity-cache"),
        )

    def test_individual_cell_admission_limit_is_explicit_and_positive(
        self,
    ) -> None:
        args = campaigns.parse_args(
            [
                "--run-unseen-cells-individually",
                "--green-ledger",
                "green.json",
                "--max-unseen-cells",
                "1",
            ]
        )

        self.assertEqual(args.max_unseen_cells, 1)
        with self.assertRaises(SystemExit):
            campaigns.parse_args(["--max-unseen-cells", "1"])
        with self.assertRaises(SystemExit):
            campaigns.parse_args(
                [
                    "--run-unseen-cells-individually",
                    "--green-ledger",
                    "green.json",
                    "--max-unseen-cells",
                    "0",
                ]
            )

    def test_focused_exact_cell_requires_one_registered_identity(self) -> None:
        """Keep focused diagnosis on CTest-owned exact matrix cases."""
        exact_case = "Suite.ProductionParity/Model_CUDA_Static"
        args = campaigns.parse_args(["--exact-cell", exact_case])
        self.assertEqual(args.exact_cell, exact_case)

        owner = campaigns.CampaignCell(
            "V2_Parity_ProductionCampaign_CUDA_ALL_PRECISIONS",
            campaigns.CampaignGroup("CUDA", "ALL"),
            gtest_cases=(exact_case,),
        )
        self.assertIs(
            campaigns.select_focused_exact_cell((owner,), exact_case),
            owner,
        )
        with self.assertRaisesRegex(ValueError, "not registered"):
            campaigns.select_focused_exact_cell((owner,), "Suite.ProductionParity/Missing")
        with self.assertRaisesRegex(ValueError, "multiple campaign owners"):
            campaigns.select_focused_exact_cell((owner, owner), exact_case)
        with self.assertRaises(SystemExit):
            campaigns.parse_args(["--exact-cell", "Suite.ProductionParity/*"])
        with self.assertRaises(SystemExit):
            campaigns.parse_args(["--exact-cell", exact_case, "--list"])

    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_persistent_workspace_rejects_session_ipc_tmpfs(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            session_ipc = Path(raw_directory)
            with mock.patch.object(
                campaigns,
                "SESSION_IPC_RAMDISK_ROOT",
                session_ipc,
            ):
                with self.assertRaisesRegex(
                    campaigns.ModelStagingError,
                    "requires a dedicated tmpfs mount outside",
                ):
                    with campaigns.model_staging_workspace(
                        session_ipc,
                        Path("persistent-cache"),
                        campaigns.time.monotonic() + 30.0,
                    ):
                        self.fail("session IPC was accepted as persistent storage")

    def test_stage_models_only_requires_a_persistent_cache(self) -> None:
        with self.assertRaises(SystemExit):
            campaigns.parse_args(["--stage-models-only"])

    def test_stage_models_only_and_list_are_mutually_exclusive(self) -> None:
        with self.assertRaises(SystemExit):
            campaigns.parse_args(
                [
                    "--stage-models-only",
                    "--persistent-model-cache-dir",
                    "stable-cache",
                    "--list",
                ]
            )

    @mock.patch.object(campaigns, "prepare_model_fixture", return_value=(0, 0.5))
    @mock.patch.object(campaigns, "_filesystem_type", return_value="tmpfs")
    def test_stage_models_only_uses_the_persistent_campaign_lifecycle(
        self,
        _: mock.Mock,
        prepare_fixture: mock.Mock,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            ramdisk = Path(raw_directory)
            source = ramdisk / "source.gguf"
            source.write_bytes(b"real-weights")
            cell = campaigns.CampaignCell(
                "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
                model_files=(str(source),),
            )
            args = campaigns.parse_args(
                [
                    "--stage-models-only",
                    "--model-ramdisk-root",
                    str(ramdisk),
                    "--persistent-model-cache-dir",
                    "stable-cache",
                ]
            )
            cache = ramdisk / "stable-cache"
            try:
                self.assertEqual(
                    campaigns.stage_selected_models_only(args, (cell,)),
                    0,
                )
                prepare_fixture.assert_called_once()
                self.assertEqual(
                    (cache / "models" / source.name).read_bytes(),
                    b"real-weights",
                )
                self.assertEqual(cache.stat().st_mode & 0o777, 0o500)
                self.assertEqual(
                    (cache / "models").stat().st_mode & 0o777,
                    0o500,
                )
            finally:
                if cache.exists():
                    campaigns._set_persistent_cache_write_access(
                        cache,
                        writable=True,
                    )

    @mock.patch.object(campaigns, "_filesystem_type", return_value="ext4")
    def test_ramdisk_staging_rejects_non_memory_filesystem(
        self, _: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            source = directory / "model.gguf"
            source.write_bytes(b"weights")
            cell = campaigns.CampaignCell(
                "cell_ProductionCampaign_CPU_ALL_PRECISIONS",
                campaigns.CampaignGroup("CPU", "ALL"),
                model_files=(str(source),),
            )

            with self.assertRaisesRegex(
                campaigns.ModelStagingError, "requires tmpfs/ramfs"
            ):
                campaigns.stage_models_in_ramdisk(
                    [cell], directory / "staged", campaigns.time.monotonic() + 30.0
                )

    @mock.patch.object(campaigns.subprocess, "run")
    def test_discovery_rejects_wildcard_campaign_filters(
        self, run: mock.Mock
    ) -> None:
        name = "V2_Parity_ProductionCampaign_CUDA_ALL_PRECISIONS"
        document = json.loads(ctest_document(name))
        document["tests"][0]["command"][-1] = (
            "--gtest_filter=Suite.ProductionParity/*CUDA*"
        )
        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=json.dumps(document), stderr=""
        )

        with self.assertRaisesRegex(RuntimeError, "wildcard-free|enumerate exact"):
            campaigns.discover_campaigns(Path("build"))


class ModelStagingCapacityTests(unittest.TestCase):
    """Exercise atomic cache replacement with a deliberately small tmpfs budget."""

    def setUp(self) -> None:
        """Keep real file transactions while controlling only available capacity."""
        temporary = tempfile.TemporaryDirectory(prefix="llaminar-staging-capacity-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.models = self.root / "cache" / "models"
        self.models.mkdir(parents=True)
        self.page = 4096
        for name, value in (
            ("_filesystem_type", "tmpfs"),
            ("MODEL_RAMDISK_MINIMUM_RESERVE_BYTES", 0),
            ("MODEL_RAMDISK_RESERVE_FRACTION", 0.0),
        ):
            patch = (mock.patch.object(campaigns, name, return_value=value)
                     if name == "_filesystem_type"
                     else mock.patch.object(campaigns, name, value))
            patch.start()
            self.addCleanup(patch.stop)

    def prepare(self, new_pages: tuple[int, ...], old_pages: tuple[int | None, ...]) -> None:
        """Declare source models and stale, fully published cache files."""
        self.sources = []
        for index, (new, old) in enumerate(zip(new_pages, old_pages, strict=True)):
            source = self.root / f"model-{index}.gguf"
            source.write_bytes(b"N" * (new * self.page))
            self.sources.append(source)
            if old is not None:
                cached = self.models / source.name
                cached.write_bytes(b"O" * (old * self.page))
                cached.chmod(0o400)

    def filesystem(self, free_bytes: int) -> os.statvfs_result:
        """Describe page-granular tmpfs space without allocating a real ramdisk."""
        return os.statvfs_result((self.page, self.page, 1000,
                                 free_bytes // self.page, free_bytes // self.page,
                                 1000, 1000, 1000, 0, 255))

    def capacity(self, free_pages: int) -> mock.Mock:
        """Charge actual file blocks, including the atomically published manifest."""
        def used_bytes() -> int:
            return sum(path.stat().st_blocks * 512
                       for path in self.models.parent.rglob("*") if path.is_file())
        initial = used_bytes()
        patch = mock.patch.object(
            campaigns.os, "statvfs",
            side_effect=lambda _: self.filesystem(
                free_pages * self.page - (used_bytes() - initial)),
        )
        result = patch.start()
        self.addCleanup(patch.stop)
        return result

    def stage(self) -> tuple[tuple[campaigns.StagedModelEvidence, ...], str]:
        """Run the same staging transaction used by HTTP and mathematical suites."""
        cell = campaigns.CampaignCell(
            "capacity", campaigns.CampaignGroup("CPU", "ALL"),
            model_files=tuple(str(source) for source in self.sources),
        )
        return campaigns.stage_models_in_ramdisk(
            [cell], self.models, None, persistent=True)

    def test_replacements_require_one_temporary_copy_not_their_sum(self) -> None:
        """Each rename retires its old inode before the next copy begins."""
        self.prepare((16, 16), (16, 16))
        capacity = self.capacity(24)
        records, _ = self.stage()
        self.assertEqual(len(records), 2)
        self.assertEqual(capacity.call_count, 3)
        for source in self.sources:
            self.assertEqual((self.models / source.name).read_bytes(), source.read_bytes())

    def test_replacement_growth_is_retained_between_copies(self) -> None:
        """The second copy pays for the first replacement's increased size."""
        self.prepare((24, 24), (16, 16))
        self.capacity(30)
        with mock.patch.object(campaigns, "_stage_one_model") as copy:
            with self.assertRaisesRegex(campaigns.ModelStagingError, "insufficient ramdisk"):
                self.stage()
        copy.assert_not_called()

    def test_shrinking_replacements_release_capacity(self) -> None:
        """A smaller first replacement can make a larger next transaction fit."""
        self.prepare((16, 24), (32, 24))
        self.capacity(20)
        records, _ = self.stage()
        self.assertEqual(len(records), 2)

    def test_new_models_still_require_their_combined_capacity(self) -> None:
        """There is no old allocation to credit on first admission."""
        self.prepare((16, 16), (None, None))
        self.capacity(24)
        with mock.patch.object(campaigns, "_stage_one_model") as copy:
            with self.assertRaisesRegex(campaigns.ModelStagingError, "insufficient ramdisk"):
                self.stage()
        copy.assert_not_called()

    def test_sparse_old_files_credit_allocated_blocks_not_logical_size(self) -> None:
        """Unallocated holes cannot pay for the next real weight copy."""
        self.prepare((16, 16), (None, None))
        for source in self.sources:
            with (self.models / source.name).open("wb") as cached:
                cached.seek(16 * self.page - 1)
                cached.write(b"O")
        self.capacity(24)
        with mock.patch.object(campaigns, "_stage_one_model") as copy:
            with self.assertRaisesRegex(campaigns.ModelStagingError, "insufficient ramdisk"):
                self.stage()
        copy.assert_not_called()

    def test_hardlinked_old_files_cannot_be_reclaimed_by_replacement(self) -> None:
        """Another directory entry retains the old payload after rename."""
        self.prepare((16, 16), (16, 16))
        for source in self.sources:
            os.link(self.models / source.name, self.root / f"retained-{source.name}")
        self.capacity(24)
        with mock.patch.object(campaigns, "_stage_one_model") as copy:
            with self.assertRaisesRegex(campaigns.ModelStagingError, "insufficient ramdisk"):
                self.stage()
        copy.assert_not_called()

    def test_capacity_is_rechecked_before_each_copy(self) -> None:
        """External consumers or uncooperative readers must fail before more writes."""
        self.prepare((16, 16), (16, 16))
        with mock.patch.object(campaigns.os, "statvfs", side_effect=[
            self.filesystem(24 * self.page),
            self.filesystem(24 * self.page),
            self.filesystem(8 * self.page),
        ]):
            with self.assertRaisesRegex(campaigns.ModelStagingError, "insufficient ramdisk"):
                self.stage()
        self.assertEqual((self.models / self.sources[0].name).read_bytes(), b"N" * (16 * self.page))
        self.assertEqual((self.models / self.sources[1].name).read_bytes(), b"O" * (16 * self.page))
        self.assertEqual(list(self.models.glob(".*.copying-*")), [])

    def test_failed_copy_preserves_the_old_published_file(self) -> None:
        """Admission never deletes old weights to manufacture free space."""
        self.prepare((16,), (16,))
        self.capacity(24)
        with mock.patch.object(campaigns.os, "fsync", side_effect=OSError("injected copy failure")):
            with self.assertRaisesRegex(OSError, "injected copy failure"):
                self.stage()
        self.assertEqual((self.models / self.sources[0].name).read_bytes(), b"O" * (16 * self.page))
        self.assertEqual(list(self.models.glob(".*.copying-*")), [])



class CPUJointMovementArtifactTests(unittest.TestCase):
    """Source-owned obligations and registered MPI width drive the shared audit without name parsing."""
    def test_complete_original_rank_documents_and_freshness_are_required(self):
        from test_generation_movement_ledger import CohortPublicationInferenceTests, topology
        for width in (2,4,8):
            journal,records=CohortPublicationInferenceTests.evidence(width)
            case="OriginalTypedSuite.ProductionParity/Original"
            cell=campaigns.CampaignCell("V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",campaigns.CampaignGroup("CPU","ALL"),
                gtest_cases=(case,),command=("mpirun","-np",str(width),"--","original_matrix"))
            typed={case:dict(model_parity_schema=1,runtime=dict(movement_evidence="required",cohort_publication_inference=True))}
            bound=campaigns.bind_canonical_movement_obligations([cell],typed)[0]
            self.assertEqual(bound.cohort_movement_cases,(case,))
            population=campaigns._preflight_mpi_ranks(bound.name,list(bound.command));self.assertEqual(population,width)
            with tempfile.TemporaryDirectory() as raw:
                directory=Path(raw)
                for rank in range(width):
                    document=CohortPublicationInferenceTests.documents(journal,records,case=case,width=width)[rank]
                    (directory/f"cohort_movement_rank_{rank}.json").write_text(json.dumps(document),encoding="utf-8")
                campaigns.validate_cpu_joint_movement_artifacts(directory,case,0,world_size=population)
                with self.assertRaises(ValueError): campaigns.validate_cpu_joint_movement_artifacts(directory,case+"foreign",0,world_size=population)
                stale=directory/f"cohort_movement_rank_{width-1}.json";os.utime(stale,ns=(0,0))
                with self.assertRaises(ValueError): campaigns.validate_cpu_joint_movement_artifacts(directory,case,1,world_size=population)
                stale.unlink()
                with self.assertRaises(ValueError): campaigns.validate_cpu_joint_movement_artifacts(directory,case,0,world_size=population)

    def test_canonical_typed_obligation_cannot_omit_shared_movement_audit(self):
        case="ArbitraryOriginalSuite.ProductionParity/Original"
        cell=campaigns.CampaignCell("V2_Parity_ProductionCampaign_CPU_ALL_PRECISIONS",campaigns.CampaignGroup("CPU","ALL"),
            gtest_cases=(case,),command=("mpirun","-np","4","--","original_matrix"))
        typed={case:dict(model_parity_schema=1,runtime=dict(movement_evidence="required",cohort_publication_inference=True))}
        cell=campaigns.bind_canonical_movement_obligations([cell],typed)[0]
        with tempfile.TemporaryDirectory() as raw:
            _,_,errors=campaigns.validate_campaign_artifacts(cell,0,revision_results_root=Path(raw))
            self.assertTrue(any("Dynamic cohort movement proof" in error for error in errors),errors)
        for invalid in ({}, {case:dict(model_parity_schema=1,runtime=dict(cohort_publication_inference=False))}):
            with self.assertRaises(ValueError):campaigns.bind_canonical_movement_obligations([cell],invalid)

if __name__ == "__main__":
    unittest.main()
