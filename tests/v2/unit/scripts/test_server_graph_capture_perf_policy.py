#!/usr/bin/env python3
"""Device-free regressions for the production HTTP evidence contract.

Synthetic records test rank/graph identity, ownership and completed runtime
features without loading models or occupying accelerators. A shell request
observer also executes the prefix scenario to prove exact seed/replay identity
and preservation of the different-answer check independently of HTTP serving.
"""

from __future__ import annotations

import re
import json
import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path


SERVER_E2E_DIR = (
    Path(__file__).resolve().parents[2] / "e2e" / "server"
)
REPO_ROOT = SERVER_E2E_DIR.parents[3]
sys.path.insert(0, str(SERVER_E2E_DIR))

from graph_capture_perf_policy import (  # noqa: E402
    DecodeGraphRequirement,
    _incomplete_graph_contexts,
    _missing_prefill_phases,
    validate_graph_capture_policy,
)
from ranked_perf_artifacts import (  # noqa: E402
    collect_ranked_perf_stats,
    collect_and_publish_ranked_perf_stats,
    publish_ranked_perf_stats,
    validate_memory_authority,
)
from moe_route_scratch_perf_policy import validate_moe_route_scratch_policy  # noqa: E402
from flash_attention_perf_policy import (  # noqa: E402
    validate_cpu_flash_attention_execution_policy,
    validate_flash_attention_plan_policy,
)
from gpu_host_transfer_perf_policy import (  # noqa: E402
    DEVICE_GENERATION_DISPATCH_TICKET_ABI_VERSION,
    DEVICE_GENERATION_DISPATCH_TICKET_BYTES,
    DEVICE_GENERATION_DISPATCH_TICKET_WORD_COUNT,
    validate_gpu_host_transfer_policy,
)
from llep_verifier_perf_policy import (  # noqa: E402
    validate_llep_verifier_policy,
)
from mtp_device_generation_perf_policy import (  # noqa: E402
    _terminal_vocabulary_family_error,
    validate_cuda_dynamic_mtp_device_generation_policy,
    validate_host_scheduled_mtp_device_generation_policy,
)
from request_input_lifetime_perf_policy import (  # noqa: E402
    validate_request_input_lifetime_policy,
)
from runtime_feature_perf_policy import MovementEvidence, validate_runtime_feature_policy  # noqa: E402
from server_execution_contract import RuntimeFeaturePolicy  # noqa: E402


def counter(
    name: str,
    *,
    value: float = 1.0,
    domain: str = "forward_graph",
    tags: dict[str, str] | None = None,
    device: str | None = None,
) -> dict[str, object]:
    """Build the minimal PerfStats counter shape consumed by the validator."""

    record: dict[str, object] = {
        "name": name,
        "domain": domain,
        "value": value,
        "tags": tags or {},
    }
    if device is not None:
        record["device"] = device
    return record


def native_movement_record(device: str = "ROCm:0") -> dict:
    """One bounded witness of coherent copied/applied/completed physical work."""
    return counter("device_rebalance_completed_movement_observations", domain="moe_rebalance",
                   device=device, tags={"source": "maintenance_status"}) | {
        "kind": "counter", "rank": 0, "phase": "decode", "count": 1,
        "sequence_word_count": 4, "sequence_minimum_words": [2, 1, 1, 3277312],
        "sequence_maximum_words": [2, 1, 1, 3277312],
        "sequence_digest_lo": 123, "sequence_digest_hi": 456}


def host_movement_records() -> list[dict]:
    """One published wave with bounded, independently authored ordering proof."""
    scope = {"rank": 0, "device": "priority0/priority1", "phase": "maintenance"}
    tags = {"purpose": "placement_change"}
    sequence = {"kind": "ordered_sequence", "count": 1, "sequence_word_count": 2,
                "sequence_digest_lo": 123, "sequence_digest_hi": 456}
    return [counter("expert_migration_edges", domain="moe_overlay_residency", value=2) | scope,
            counter("placement_published_payload_bytes", domain="moe_overlay_residency",
                    value=4096, tags=tags) | scope,
            *[counter(name, domain="moe_overlay_residency", tags=tags) | scope | sequence
              for name in ("placement_transport_publications", "placement_owner_publications")]]


def device_generation_ticket_tags() -> dict[str, str]:
    """Build the reviewed cross-language immutable-ticket ABI tags."""

    return {
        "bytes": str(DEVICE_GENERATION_DISPATCH_TICKET_BYTES),
        "abi_version": str(DEVICE_GENERATION_DISPATCH_TICKET_ABI_VERSION),
        "word_count": str(DEVICE_GENERATION_DISPATCH_TICKET_WORD_COUNT),
        "authority": "immutable_scheduler_snapshot",
        "state_payload": "false",
    }


class TestServerGraphCapturePerfPolicy(unittest.TestCase):
    """Prove topology and PerfStats jointly control production certification."""

    def test_native_graph_setup_timing_is_diagnostic_not_runtime_failure(self) -> None:
        """Cold driver setup duration must not fabricate a failed HTTP certificate.

        This is a logging-policy invariant, not a timing benchmark. Check both
        backend implementations without making the test depend on whether the
        host happens to cross a wall-clock threshold. Actual native failures
        must retain their ERROR diagnostic, and the HTTP scanner remains strict.
        """
        for path in ("rocm/HIPGraphCapture.cpp", "cuda/CUDAGraphCapture.cu"):
            with self.subTest(backend=path):
                source = (REPO_ROOT / "src/v2/backends" / path).read_text()
                success_levels = re.findall(
                    r'LOG_(\w+)\(\s*"\[(?:HIP|CUDA)GraphCapture\] '
                    r'(?:Slow (?:hip|cuda)GraphInstantiate|Instantiated graph executable)',
                    source)
                self.assertTrue(success_levels, "retain successful setup diagnostics")
                self.assertTrue(all(level in {"DEBUG", "TRACE"} for level in success_levels),
                                f"successful setup must not warn: {success_levels}")
                self.assertRegex(source,
                    r'LOG_ERROR\(\s*"\[(?:HIP|CUDA)GraphCapture\] '
                    r'(?:hip|cuda)GraphInstantiate failed: ')

    def test_log_scan_preserves_failures_without_broken_pipe(self) -> None:
        """Large diagnostics stay bounded without aborting the final certificate."""
        script = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
        body = script.split("scan_server_log() {", 1)[1].split("\n}\n", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.log"
            for warnings, mpi_crash in ((0, False), (1, False), (199, True)):
                with self.subTest(warnings=warnings, mpi_crash=mpi_crash):
                    # Exceed pipe capacity, as the real per-lane timeout report
                    # did. head must not SIGPIPE the producer under pipefail.
                    path.write_text(("[WARN ] " + "pending " * 100 + "\n") * warnings
                                    + ("mpirun detected that one or more processes exited with non-zero status\n"
                                       "Exit code: 17\n" if mpi_crash else ""))
                    command = ("set -euo pipefail\nRED= NC=\nfailures=0\n"
                               "fail() { failures=$((failures+1)); printf 'FAIL %s\\n' \"$*\"; }\n"
                               "pass() { printf 'PASS %s\\n' \"$*\"; }\n"
                               "scan_server_log() {" + body + "\n}\n"
                               "scan_server_log test " + shlex.quote(str(path))
                               + "\nprintf 'COMPLETE failures=%s\\n' \"$failures\"\n"
                               "test \"$failures\" -eq 0\n")
                    result = subprocess.run(["bash", "-c", command],
                                            capture_output=True, text=True, timeout=10)
                    expected = int(warnings > 0) + int(mpi_crash)
                    self.assertEqual(result.returncode, int(expected > 0), result.stderr)
                    self.assertIn(f"COMPLETE failures={expected}", result.stdout)
                    if warnings:
                        self.assertIn(f"{warnings} WARN/ERROR entries", result.stdout)
                        self.assertEqual(result.stdout.count("[WARN ]"), min(warnings, 40))
                    if mpi_crash:
                        self.assertIn("child process crashed (exit code: 17)", result.stdout)

    def test_server_disposal_cannot_restore_a_discarded_model(self) -> None:
        """The HTTP surface exports no reusable model contract at shutdown."""
        for name in ("prepared_context_restore_movement_waves", "prepared_context_restore_certifications"):
            for device in ("cuda:0", "rocm:0"):
                with self.subTest(name=name, device=device):
                    record = counter(name, domain="moe_overlay_controller") | {"device": device}
                    self.assertIn("without a retained model", validate_runtime_feature_policy(
                        [record], RuntimeFeaturePolicy(), MovementEvidence.NOT_APPLICABLE) or "")
                    self.assertIsNone(validate_runtime_feature_policy(
                        [record | {"value": 0}], RuntimeFeaturePolicy(), MovementEvidence.NOT_APPLICABLE))
        host = counter("prepared_context_restoration_edges", domain="moe_overlay_residency")
        self.assertIn("without a retained model", validate_runtime_feature_policy(
            [host], RuntimeFeaturePolicy(), MovementEvidence.NOT_APPLICABLE) or "")
        self.assertIsNone(validate_runtime_feature_policy([host | {"value": 0}], RuntimeFeaturePolicy(), MovementEvidence.NOT_APPLICABLE))

    def test_runtime_features_require_execution_not_lookup_or_domain_presence(self) -> None:
        """A cache hit or arbitrary MTP counter is not a completed feature."""
        records = [counter("harvest_inserts", domain="prefix_cache"),
                   counter("block_hits", domain="prefix_cache"),
                   counter("sidecar_graph_cache_hits", domain="mtp")]
        self.assertIn("actual restore", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(prefix_cache=True, mtp=True), MovementEvidence.NOT_APPLICABLE) or "")
        self.assertIn("attempted and accepted", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(mtp=True), MovementEvidence.NOT_APPLICABLE) or "")

    def test_runtime_features_require_mtp_state_in_prefix_restore(self) -> None:
        """Restoring only ordinary KV cannot certify a speculative request."""
        records = [counter("harvest_inserts", domain="prefix_cache"),
                   counter("populate_restores", domain="prefix_cache",
                           tags={"includes_mtp_state": "false"})]
        self.assertIn("MTP-bearing", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(prefix_cache=True, mtp=True), MovementEvidence.NOT_APPLICABLE) or "")

    def test_runtime_features_accept_completed_host_and_device_operations(self) -> None:
        """All backend paths owe restores, accepted drafts and physical commits."""
        common = [counter("harvest_inserts", domain="prefix_cache"),
                  counter("populate_restores", domain="prefix_cache", tags={"includes_mtp_state": "true"}),
                  counter("accepted_tokens", domain="mtp"),
                  counter("depth_policy_windows", domain="mtp")]
        host = [counter("draft_steps", domain="mtp"), *host_movement_records()]
        native = [counter("device_generation_terminal_attempted_draft_tokens", domain="mtp"),
                  native_movement_record()]
        for backend, completed in (("cpu", host), ("cuda", native), ("rocm", native)):
            with self.subTest(backend=backend):
                records = [record | {"device": backend + ":0"} for record in common + completed]
                self.assertIsNone(validate_runtime_feature_policy(iter(records),
                    RuntimeFeaturePolicy(prefix_cache=True, mtp=True, mtp_depth_policy="dynamic", residency_maintenance="dynamic"), MovementEvidence.REQUIRED))

    def test_runtime_features_reject_unexecuted_dynamic_depth(self) -> None:
        """Fixed-depth activity cannot stand in for an adaptive controller."""
        records = [counter("draft_steps", domain="mtp"), counter("accepted_tokens", domain="mtp")]
        self.assertIn("depth-controller", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(mtp=True, mtp_depth_policy="dynamic"), MovementEvidence.NOT_APPLICABLE) or "")

    def test_host_movement_needs_published_bytes_and_matching_bounded_sequences(self) -> None:
        """Committed edges, calibration copies and mismatched publications fail."""
        records = host_movement_records()
        self.assertIsNone(validate_runtime_feature_policy(records, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        for omitted in range(len(records)):
            with self.subTest(omitted=omitted):
                self.assertIsNotNone(validate_runtime_feature_policy(
                    records[:omitted] + records[omitted + 1:], RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        for field, value in (("rank", 1), ("device", "different-tier"), ("phase", "prefill"),
                             ("count", 2), ("sequence_word_count", 4),
                             ("sequence_digest_lo", 999), ("sequence_digest_hi", 999),
                             ("kind", "counter"), ("tags", {"purpose": "economy_calibration"})):
            with self.subTest(field=field):
                broken = [*records[:-1], records[-1] | {field: value}]
                self.assertIsNotNone(validate_runtime_feature_policy(broken, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        for purpose in ("economy_calibration", "prepared_context_restoration", None):
            broken = [records[0], *[r | {"tags": {"purpose": purpose}} for r in records[1:]]]
            self.assertIsNotNone(validate_runtime_feature_policy(broken, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        for value in (0, -1, True, float("nan"), float("inf"), "invalid"):
            broken = [records[0], records[1] | {"value": value}, *records[2:]]
            self.assertIsNotNone(validate_runtime_feature_policy(broken, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))

    def test_static_rejects_completed_placement_payload_without_an_owner_commit(self) -> None:
        """Actual copies are forbidden even if publication later aborts."""
        for name in ("placement_transfer_operations_completed", "placement_transfer_payload_bytes_completed",
                     "placement_published_payload_bytes"):
            with self.subTest(name=name):
                record = counter(name, domain="moe_overlay_residency", tags={"purpose": "placement_change"})
                self.assertIn("static", validate_runtime_feature_policy([record], RuntimeFeaturePolicy(), MovementEvidence.FORBIDDEN) or "")
                # A topology probe is distinct from a placement transaction.
                record["tags"] = {"purpose": "economy_calibration"}
                self.assertIsNone(validate_runtime_feature_policy([record], RuntimeFeaturePolicy(), MovementEvidence.FORBIDDEN))

    def test_host_publications_keep_noop_ranks_explicit_and_do_not_add_rank_mirrors(self) -> None:
        """No-op rank payloads may be zero, never missing, malformed or unmatched."""
        records = host_movement_records()
        follower = [r | {"rank": 1} for r in records]
        follower[1] = follower[1] | {"value": 0}
        self.assertIsNone(validate_runtime_feature_policy(records + follower, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        for invalid in (None, True, -1, float("nan")):
            changed = [follower[0], follower[1] | {"value": invalid}, *follower[2:]]
            self.assertIsNotNone(validate_runtime_feature_policy(records + changed, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        self.assertIsNotNone(validate_runtime_feature_policy(records + [follower[0], *follower[2:]], RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
        self.assertIsNotNone(validate_runtime_feature_policy(records + [records[-1]], RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))

    def test_runtime_features_native_movement_survives_empty_final_wave(self) -> None:
        """One coherent proof survives reuse; unrelated partial totals never join."""
        names = ("device_rebalance_request_copied_payload_lower_bound",
                 "device_rebalance_request_applied_payload_lower_bound",
                 "device_rebalance_request_useful_payload_bytes_lower_bound")
        for backend in ("CUDA", "ROCm"):
            record = native_movement_record(f"{backend}:0")
            scratch = counter("device_rebalance_transfer_useful_payload_bytes",
                              domain="moe_rebalance", value=0)
            with self.subTest(backend=backend):
                self.assertIsNone(validate_runtime_feature_policy([record, scratch], RuntimeFeaturePolicy(),
                                  MovementEvidence.REQUIRED))
                self.assertIn("static", validate_runtime_feature_policy([record], RuntimeFeaturePolicy(),
                              MovementEvidence.FORBIDDEN) or "")
                # Independent partial publications can have positive aggregate
                # totals, but only their owner may attest a joint completion.
                partial = [counter(name, domain="moe_rebalance", value=1,
                                   device=f"{backend}:{index % 2}") for index, name in enumerate(names)]
                self.assertIn("committed physical", validate_runtime_feature_policy(
                    partial, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED) or "")
                for mutation in ({"sequence_minimum_words": [0, 1, 1, 3277312]},
                                 {"sequence_minimum_words": [1, 0, 1, 3277312]},
                                 {"sequence_minimum_words": [2, 1, 0, 3277312]},
                                 {"sequence_minimum_words": [2, 1, 1, 0]},
                                 {"sequence_maximum_words": [2, 1, 2, 3277312]},
                                 {"sequence_word_count": 3}, {"sequence_word_count": True},
                                 {"count": 2}, {"value": True}, {"value": float("nan")},
                                 {"sequence_digest_lo": None}, {"sequence_digest_hi": -1},
                                 {"sequence_minimum_words": [2, True, 1, 3277312]},
                                 {"sequence_maximum_words": [2, 1, 1, 1 << 64]},
                                 {"sequence_minimum_words": []}):
                    with self.subTest(mutation=mutation):
                        self.assertIsNotNone(validate_runtime_feature_policy(
                            partial + [record | mutation], RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))
                # A valid neighbor cannot hide a corrupt publication.
                self.assertIsNotNone(validate_runtime_feature_policy(
                    [record, record | {"device": f"{backend}:1", "sequence_word_count": 3}],
                    RuntimeFeaturePolicy(), MovementEvidence.REQUIRED))

    def test_runtime_features_certify_device_overlay_commits_symmetrically(self) -> None:
        """The sole overlay authority retains exact bounded completion receipts."""
        from test_generation_movement_ledger import controller_transport, ledger
        for backend in ("CUDA", "ROCm"):
            journal = ledger()
            for edge in journal["edges"]:
                # Schema4 retains the exact typed endpoint. Native device
                # authorities have whole endpoints; no cohort is projected
                # onto a representative participant when changing vendors.
                for side in ("source", "destination"):
                    self.assertEqual(edge[side]["kind"], "whole")
                    edge[side]["device"] = f'{backend}:{edge[side]["participant"]}'
            records, terminal = controller_transport(journal)
            with self.subTest(backend=backend):
                self.assertIsNone(validate_runtime_feature_policy(records, RuntimeFeaturePolicy(),
                    MovementEvidence.REQUIRED, terminal_movement=terminal))
                self.assertIn("static", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(),
                    MovementEvidence.FORBIDDEN, terminal_movement=terminal) or "")
                for omitted in range(len(records)):
                    partial = records[:omitted] + records[omitted + 1:]
                    self.assertIn("completed transport", validate_runtime_feature_policy(
                        partial, RuntimeFeaturePolicy(), MovementEvidence.REQUIRED, terminal_movement=terminal) or "")

    def test_device_overlay_completion_cannot_join_unrelated_transactions_or_ranks(self) -> None:
        """Global positive totals cannot fabricate one completed transaction."""
        from test_generation_movement_ledger import controller_transport, ledger
        records, terminal = controller_transport(ledger())
        self.assertIsNone(validate_runtime_feature_policy(records, RuntimeFeaturePolicy(),
            MovementEvidence.REQUIRED, terminal_movement=terminal))
        for field, value in (("rank", 1), ("device", "another-domain"), ("phase", "prefill")):
            with self.subTest(field=field):
                self.assertIsNotNone(validate_runtime_feature_policy(
                    [records[0] | {field: value}, *records[1:]], RuntimeFeaturePolicy(), MovementEvidence.REQUIRED,
                    terminal_movement=terminal))
        for field, value in (("transaction", "4"), ("candidate_epoch", "5"), ("policy_owner", "host")):
            with self.subTest(field=field):
                self.assertIsNotNone(validate_runtime_feature_policy(
                    [records[0] | {"tags": records[0]["tags"] | {field: value}}, *records[1:]],
                    RuntimeFeaturePolicy(), MovementEvidence.REQUIRED, terminal_movement=terminal))

    def test_runtime_features_reject_device_overlay_proposals(self) -> None:
        """Submitted commands and prepared arrivals cannot certify a commit."""
        records = [counter(name, domain="moe_overlay_controller") for name in
                   ("dynamic_movement_commands", "prepared_arrival_descriptor_publications",
                    "physical_wave_parallel_operations_started")]
        self.assertIn("completed transport", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(),
            MovementEvidence.REQUIRED) or "")

    def test_runtime_features_reject_proposals_and_unapplied_payloads(self) -> None:
        """Neither a proposal nor transferred bytes prove published placement."""
        for name in ("device_rebalance_dynamic_ownership_swap_accepts",
                     "device_rebalance_transfer_useful_payload_bytes",
                     "device_rebalance_wave_applied_arrivals_total"):
            with self.subTest(name=name):
                self.assertIn("committed physical", validate_runtime_feature_policy(
                    [counter(name, domain="moe_rebalance")], RuntimeFeaturePolicy(residency_maintenance="dynamic"), MovementEvidence.REQUIRED) or "")

    def test_runtime_features_static_rejects_movement(self) -> None:
        """Static keeps its negative movement obligation."""
        self.assertIsNone(validate_runtime_feature_policy([], RuntimeFeaturePolicy(), MovementEvidence.FORBIDDEN))
        self.assertIn("static", validate_runtime_feature_policy(
            [counter("expert_migration_edges", domain="moe_overlay_residency")],
            RuntimeFeaturePolicy(), MovementEvidence.FORBIDDEN) or "")

    def test_runtime_features_reject_nonfinite_or_malformed_success(self) -> None:
        """Invalid diagnostic values cannot create accepted-token evidence."""
        for value in (float("nan"), float("inf"), "invalid", -1, 0):
            with self.subTest(value=value):
                records = [counter("draft_steps", domain="mtp"),
                           counter("accepted_tokens", domain="mtp", value=value)]
                self.assertIn("attempted and accepted", validate_runtime_feature_policy(records, RuntimeFeaturePolicy(mtp=True), MovementEvidence.NOT_APPLICABLE) or "")

    def test_runtime_features_do_not_invent_unconfigured_requirements(self) -> None:
        """KV/weight flags are not activation of prefix or speculative state."""
        self.assertIsNone(validate_runtime_feature_policy([], RuntimeFeaturePolicy(), MovementEvidence.NOT_APPLICABLE))

    def test_runtime_movement_obligation_is_not_inferred_from_defaults(self) -> None:
        """The same Dynamic CLI default has different typed topology obligations."""
        self.assertIsNone(validate_runtime_feature_policy([], RuntimeFeaturePolicy(residency_maintenance="dynamic"), MovementEvidence.NOT_APPLICABLE))
        self.assertIn("committed physical", validate_runtime_feature_policy([], RuntimeFeaturePolicy(residency_maintenance="dynamic"), MovementEvidence.REQUIRED) or "")
        self.assertIn("typed movement", validate_runtime_feature_policy([], RuntimeFeaturePolicy(residency_maintenance="dynamic"), "not_applicable") or "")

    def test_prefix_http_scenario_seeds_changes_answer_then_repeats_exactly(self) -> None:
        """Execute the shell scenario with a request observer instead of a server."""
        script = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
        body = script.split("run_prefix_cache_checks() {", 1)[1].split("\n}\n", 1)[0]
        observer = "run_chat_answer_check() { printf '%s\\n' \"$5\" \"$6\" \"$7\"; }\n"
        result = subprocess.run(["bash", "-c", observer + "run_prefix_cache_checks() {" + body
                                 + "\n}\nrun_prefix_cache_checks tag 1234 200 true\n"],
                                check=True, text=True, capture_output=True)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 9)
        self.assertEqual(lines[1::3], ["13", "14", "13"])
        self.assertEqual(json.loads(lines[2]), json.loads(lines[8]))
        self.assertNotEqual(json.loads(lines[2]), json.loads(lines[5]))
        self.assertIn("exact-repeat", lines[6])

    def test_http_exchange_artifacts_preserve_exact_bytes_without_overwriting(self) -> None:
        """Full responses must survive repeated prompts and malformed replies."""
        script = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
        body = script.split("record_http_exchange() {", 1)[1].split("\n}\n", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            request = '{"messages":[{"content":"quoted \\\"text\\\""}],"max_tokens":200}'
            responses = ['{"choices":[{"finish_reason":"length"}]}', 'not-json']
            commands = ["HTTP_CASE_SEQUENCE=0", "LOG_DIR=" + shlex.quote(directory),
                        "record_http_exchange() {" + body + "\n}"]
            commands += ["record_http_exchange " + shlex.quote(request) + " " + shlex.quote(response)
                         for response in responses]
            subprocess.run(["bash", "-c", "\n".join(commands)], check=True)
            for index, response in enumerate(responses, 1):
                stem = Path(directory) / f"http_{index:06d}"
                self.assertEqual(stem.with_suffix(".request.json").read_text(), request + "\n")
                self.assertEqual(stem.with_suffix(".response.json").read_text(), response + "\n")

    def test_short_arithmetic_rejects_budget_exhausted_answer_loops(self) -> None:
        """A correct last number cannot hide generation that never reached EOS."""
        script = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
        body = script.split("extract_numeric_answer() {", 1)[1].split("\n}\n", 1)[0]
        for finish in ("stop", "length", "tool_calls", None):
            with self.subTest(finish=finish):
                response = json.dumps({"choices": [{"finish_reason": finish,
                    "message": {"content": "13\n\n13"}}]})
                result = subprocess.run(["bash", "-c", "extract_numeric_answer() {" + body
                    + "\n}\nextract_numeric_answer"], input=response, text=True,
                    capture_output=True, check=True)
                self.assertEqual(result.stdout.strip(), "13" if finish == "stop" else "")

    def test_shared_route_arena_accepts_both_runtime_ownership_models(self) -> None:
        """One expert runtime may serve many graphs without duplicating tables."""
        allocation = counter("moe_serial_route_scratch_arena_allocations", domain="memory",
            device="ROCm:0", tags={"bytes": "1024", "ownership": "per_device_serial_graph_domain",
                                    "immutable": "true", "largest_participant": "true"}) | {"rank": 1}
        binding = counter("moe_serial_route_scratch_runtime_table_bindings", domain="memory",
                          device="ROCm:0") | {"rank": 1}
        def graph(role: str) -> dict:
            return counter("materialized_graphs", domain="moe_overlay_participant_graph",
                           device="ROCm:0,ROCm:1", tags={"graph_role": role, "immutable": "true",
                                                       "allocation_policy": "setup_only"}) | {"rank": 1}
        self.assertIsNone(validate_moe_route_scratch_policy([allocation, binding | {"value": 2}]))
        self.assertIsNone(validate_moe_route_scratch_policy([allocation, binding, graph("main"), graph("mtp_draft")]))
        for bad in (
            [allocation], [allocation, binding],
            [allocation, binding, graph("main")],
            [allocation, binding, graph("main"), graph("mtp_draft") | {"rank": 0}],
            [allocation, binding | {"rank": 0, "value": 2}],
            [allocation, allocation, binding | {"value": 2}],
            [allocation | {"value": 2}, binding | {"value": 2}],
        ):
            with self.subTest(records=bad):
                self.assertIsNotNone(validate_moe_route_scratch_policy(bad))

    def test_mapped_route_arena_requires_native_families_and_one_runtime(self) -> None:
        """Declared shapes alone never certify model-lifetime runtime reuse."""
        def record(name: str, domain: str, tags: dict) -> dict:
            return counter(name, domain=domain, device="ROCm:0", tags=tags) | {"rank": 1}
        allocation = record("moe_serial_route_scratch_arena_allocations", "memory",
            {"bytes": "1024", "ownership": "per_device_serial_graph_domain",
             "immutable": "true", "largest_participant": "true"})
        binding = record("moe_serial_route_scratch_runtime_table_bindings", "memory", {})
        runtime = record("follower_runtime_tables_materialized", "moe_overlay_controller",
                         {"blocking_hot_path": "false"})
        def family(ordinal: str) -> dict:
            return record("materialized_mapped_follower_families", "moe_overlay_participant_graph",
                {"graph_family": ordinal, "standalone_progress_launch": "false",
                 "setup_materialized_gpu_transactions": "4"})
        sealed = record("mapped_follower_serving_graph_family_completions", "moe_overlay_participant_graph",
                        {"authority_installation": "before_native_capture"})
        good = [allocation, binding, runtime, family("0"), family("1"), sealed]
        self.assertIsNone(validate_moe_route_scratch_policy(good))
        for index in range(len(good)):
            with self.subTest(missing=index):
                self.assertIsNotNone(validate_moe_route_scratch_policy(good[:index] + good[index + 1:]))
        for index in (2, 3, 4, 5):
            with self.subTest(wrong_rank=index):
                bad = list(good)
                bad[index] = bad[index] | {"rank": 0}
                self.assertIsNotNone(validate_moe_route_scratch_policy(bad))
        for tags in ({"graph_family": "1", "setup_materialized_gpu_transactions": "0"},
                     {"graph_family": "1", "setup_materialized_gpu_transactions": "bad"}):
            self.assertIsNotNone(validate_moe_route_scratch_policy(
                good[:4] + [family("1") | {"tags": tags}] + good[5:]))

    def test_server_harness_embedded_python_is_syntactically_valid(self) -> None:
        """Compile every quoted Python heredoc used by the server matrix.

        The graph policy is invoked from a large inline validator. A syntax
        error in that shell-owned Python would prevent every GPU cell from
        reaching the standalone policy module even though the module's own
        tests remained green.
        """

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        blocks = re.findall(
            r"<<'PY'\n(.*?)\nPY(?:\n|$)",
            harness,
            flags=re.DOTALL,
        )
        self.assertGreater(len(blocks), 0)
        for index, block in enumerate(blocks):
            try:
                compile(
                    block,
                    f"test_server_e2e.sh:python-heredoc-{index}",
                    "exec",
                )
            except SyntaxError as error:
                self.fail(
                    f"embedded Python heredoc {index} is invalid: {error}"
                )

    def test_flash_attention_policy_accepts_rocm_query_and_context_plans(
        self,
    ) -> None:
        """ROCm capture inventory authenticates both three-node plan shapes."""

        common_tags = {
            "requested_axis": "geometry_selected",
            "batch_size": "1",
            "query_rows": "64",
            "local_query_heads": "16",
            "head_dim": "128",
            "kv_capacity": "8192",
            "query_grid_blocks": "64",
            "tile_q": "16",
            "tile_kv": "32",
            "kv_storage": "FP16",
        }
        query = counter(
            "rocm_fa2_parallel_plan_selections",
            domain="gpu_graph_inventory",
            device="rocm:0",
            tags=common_tags
            | {
                "selected_axis": "query_sequence",
                "context_partitions": "0",
                "context_partition_slots": "0",
                "context_phase_block_slots": "0",
                "device_direct_partition_limit": "0",
                "reducer_dimension_wavefronts": "0",
                "reducer_block_slots": "0",
            },
        ) | {"phase": "capture_setup"}
        context = counter(
            "rocm_fa2_parallel_plan_selections",
            domain="gpu_graph_inventory",
            device="rocm:0",
            tags=common_tags
            | {
                "selected_axis": "key_value_context",
                "context_partitions": "32",
                "context_partition_slots": "32",
                "context_phase_block_slots": "60",
                "device_direct_partition_limit": "1",
                "reducer_dimension_wavefronts": "4",
                "reducer_block_slots": "896",
            },
        ) | {"phase": "capture_setup"}

        result = validate_flash_attention_plan_policy(
            [query, context],
            frozenset({'rocm'}),
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.expected_backends, frozenset({"rocm"}))
        self.assertEqual(result.observed_backends, frozenset({"rocm"}))
        self.assertEqual(result.plan_count, 2)
        self.assertEqual(
            result.selected_modes,
            frozenset({"query_sequence", "key_value_context"}),
        )

    def test_flash_attention_policy_rejects_legacy_query_only_request(
        self,
    ) -> None:
        """A graph that pins the retired backend policy fails closed."""

        record = counter(
            "rocm_fa2_parallel_plan_selections",
            domain="gpu_graph_inventory",
            device="rocm:0",
            tags={
                "requested_axis": "query_sequence",
                "selected_axis": "query_sequence",
                "batch_size": "1",
                "query_rows": "256",
                "local_query_heads": "16",
                "head_dim": "256",
                "kv_capacity": "4096",
                "query_grid_blocks": "256",
                "context_partitions": "0",
                "context_partition_slots": "0",
                "context_phase_block_slots": "0",
                "device_direct_partition_limit": "0",
                "reducer_dimension_wavefronts": "0",
                "reducer_block_slots": "0",
                "tile_q": "16",
                "tile_kv": "16",
                "kv_storage": "FP16",
            },
        ) | {"phase": "capture_setup"}

        result = validate_flash_attention_plan_policy(
            [record],
            frozenset({'rocm'}),
        )
        self.assertIn("geometry-selected", result.error or "")

    def test_flash_attention_policy_requires_every_declared_gpu_backend(
        self,
    ) -> None:
        """A mixed CUDA/ROCm graph cannot omit one backend's FA2 evidence."""

        result = validate_flash_attention_plan_policy(
            [],
            frozenset({'cuda', 'rocm'}),
        )
        self.assertIn("cuda, rocm", result.error or "")







    def test_cpu_flash_attention_policy_accepts_both_physical_modes(
        self,
    ) -> None:
        """A long CPU lane proves prefill and context-split decode execution."""

        common_tags = {
            "requested_axis": "geometry_selected",
            "local_query_heads": "8",
            "head_dim": "256",
            "physical_workers": "28",
            "context_partition_rows": "256",
            "physical_kv_tile": "256",
        }
        query = counter(
            "cpu_fa2_parallel_plan_executions",
            value=96.0,
            domain="kernel",
            device="cpu",
            tags=common_tags
            | {
                "selected_mode": "query_sequence",
                "query_rows": "4096",
                "arithmetic_partitions": "16",
                "context_partitions": "1",
            },
        ) | {"phase": "execute"}
        context = counter(
            "cpu_fa2_parallel_plan_executions",
            value=808.0,
            domain="kernel",
            device="cpu",
            tags=common_tags
            | {
                "selected_mode": "key_value_context",
                "query_rows": "1",
                "arithmetic_partitions": "16",
                "context_partitions": "4",
            },
        ) | {"phase": "execute"}

        result = validate_cpu_flash_attention_execution_policy(
            [query, context]
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.plan_count, 2)
        self.assertEqual(result.execution_count, 904.0)
        self.assertEqual(
            result.selected_modes,
            frozenset({"query_sequence", "key_value_context"}),
        )

    def test_cpu_flash_attention_policy_requires_context_execution(
        self,
    ) -> None:
        """A declaration or query-only run cannot certify context splitting."""

        query = counter(
            "cpu_fa2_parallel_plan_executions",
            domain="kernel",
            device="cpu",
            tags={
                "requested_axis": "geometry_selected",
                "selected_mode": "query_sequence",
                "query_rows": "128",
                "local_query_heads": "8",
                "head_dim": "256",
                "physical_workers": "28",
                "arithmetic_partitions": "4",
                "context_partitions": "1",
                "context_partition_rows": "256",
                "physical_kv_tile": "128",
            },
        ) | {"phase": "execute"}

        result = validate_cpu_flash_attention_execution_policy([query])
        self.assertIn("never exercised K/V-context", result.error or "")

    def test_cpu_flash_attention_policy_rejects_false_context_record(
        self,
    ) -> None:
        """Context mode must represent multiple real physical producers."""

        context = counter(
            "cpu_fa2_parallel_plan_executions",
            domain="kernel",
            device="cpu",
            tags={
                "requested_axis": "geometry_selected",
                "selected_mode": "key_value_context",
                "query_rows": "1",
                "local_query_heads": "8",
                "head_dim": "256",
                "physical_workers": "28",
                "arithmetic_partitions": "8",
                "context_partitions": "1",
                "context_partition_rows": "256",
                "physical_kv_tile": "256",
            },
        ) | {"phase": "execute"}

        result = validate_cpu_flash_attention_execution_policy(
            [context],
            require_query_sequence=False,
        )
        self.assertIn("multiple context producers", result.error or "")

    def test_cpu_flash_attention_policy_rejects_diagnostic_axis(
        self,
    ) -> None:
        """Forced tournament controls cannot authenticate production policy."""

        context = counter(
            "cpu_fa2_parallel_plan_executions",
            domain="kernel",
            device="cpu",
            tags={
                "requested_axis": "key_value_context",
                "selected_mode": "key_value_context",
                "query_rows": "1",
                "local_query_heads": "8",
                "head_dim": "256",
                "physical_workers": "28",
                "arithmetic_partitions": "8",
                "context_partitions": "4",
                "context_partition_rows": "256",
                "physical_kv_tile": "256",
            },
        ) | {"phase": "execute"}

        result = validate_cpu_flash_attention_execution_policy(
            [context],
            require_query_sequence=False,
        )
        self.assertIn("geometry-selected", result.error or "")

    def test_gpu_host_transfer_policy_accepts_only_response_materialization(
        self,
    ) -> None:
        """Compact response mailboxes are the normal GPU-to-host boundary."""

        records = [
            counter(
                "stochastic_request_batch_summary_d2h_sync",
                domain="mtp",
            ),
            counter(
                "grouped_outcome_stochastic_device_outcome_host_bridge",
                domain="mtp",
                tags={"timing": "post_publication_response_bridge"},
            ),
            {
                "kind": "timer",
                "name": "device_generation_terminal_d2h_enqueue",
                "domain": "mtp",
                "value": 0,
                "count": 1,
                "total_ns": 500,
                "tags": {"requests": "1"},
            },
            {
                "kind": "timer",
                "name": "device_generation_terminal_d2h_wait",
                "domain": "mtp",
                "value": 0,
                "count": 1,
                "total_ns": 700,
                "tags": {"requests": "1"},
            },
            counter("d2h_bytes", value=4096.0, domain="transfer"),
        ]
        result = validate_gpu_host_transfer_policy(records)
        self.assertIsNone(result.error)
        self.assertEqual(
            result.final_response_operations,
            (
                "device_generation_terminal_d2h_enqueue",
                "device_generation_terminal_d2h_wait",
                "grouped_outcome_stochastic_device_outcome_host_bridge",
                "stochastic_request_batch_summary_d2h_sync",
            ),
        )

    def test_gpu_host_transfer_policy_accepts_authenticated_rocm_dispatch_ticket(
        self,
    ) -> None:
        """HIP may expose only its immutable graph-branch scheduler ticket."""

        result = validate_gpu_host_transfer_policy(
            [
                counter(
                    "device_generation_dispatch_ticket_d2h_submissions",
                    domain="mtp",
                    device="ROCm:0",
                    tags=device_generation_ticket_tags(),
                )
            ]
        )
        self.assertIsNone(result.error)
        self.assertEqual(
            result.scheduler_dispatch_operations,
            ("device_generation_dispatch_ticket_d2h_submissions",),
        )

    def test_device_generation_ticket_policy_matches_cpp_typed_abi(self) -> None:
        """The Python gate must track the sole C++ ticket ABI declaration."""

        source = (
            REPO_ROOT / "src/v2/kernels/common/SamplingMath.h"
        ).read_text(encoding="utf-8")
        version = re.search(r"kABIVersion\s*=\s*(\d+)u;", source)
        word_count = re.search(r"kWordCount\s*=\s*(\d+)u;", source)
        self.assertIsNotNone(version)
        self.assertIsNotNone(word_count)
        assert version is not None
        assert word_count is not None
        self.assertEqual(
            DEVICE_GENERATION_DISPATCH_TICKET_ABI_VERSION,
            int(version.group(1)),
        )
        self.assertEqual(
            DEVICE_GENERATION_DISPATCH_TICKET_WORD_COUNT,
            int(word_count.group(1)),
        )
        self.assertEqual(
            DEVICE_GENERATION_DISPATCH_TICKET_BYTES,
            DEVICE_GENERATION_DISPATCH_TICKET_WORD_COUNT * 4,
        )

    def test_gpu_host_transfer_policy_accepts_authenticated_rocm_moe_ticket(
        self,
    ) -> None:
        """HIP MoE cadence dispatch may expose only its 60-byte decision."""

        result = validate_gpu_host_transfer_policy(
            [
                counter(
                    "device_moe_rebalance_dispatch_ticket_d2h_submissions",
                    domain="moe_rebalance",
                    device="ROCm:1",
                    tags={
                        "bytes": "60",
                        "authority": "immutable_scheduler_snapshot",
                        "state_payload": "false",
                    },
                )
            ]
        )
        self.assertIsNone(result.error)
        self.assertEqual(
            result.scheduler_dispatch_operations,
            ("device_moe_rebalance_dispatch_ticket_d2h_submissions",),
        )

    def test_gpu_host_transfer_policy_rejects_malformed_rocm_moe_ticket(
        self,
    ) -> None:
        """MoE tickets remain fail-closed over backend, domain, and ABI size."""

        canonical_tags = {
            "bytes": "60",
            "authority": "immutable_scheduler_snapshot",
            "state_payload": "false",
        }
        invalid_records = {
            "cuda": counter(
                "device_moe_rebalance_dispatch_ticket_d2h_submissions",
                domain="moe_rebalance",
                device="CUDA:0",
                tags=canonical_tags,
            ),
            "wrong_domain": counter(
                "device_moe_rebalance_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="ROCm:0",
                tags=canonical_tags,
            ),
            "expanded_payload": counter(
                "device_moe_rebalance_dispatch_ticket_d2h_submissions",
                domain="moe_rebalance",
                device="ROCm:0",
                tags=canonical_tags | {"bytes": "64"},
            ),
        }
        for case, record in invalid_records.items():
            with self.subTest(case=case):
                result = validate_gpu_host_transfer_policy([record])
                self.assertIn(
                    "device_moe_rebalance_dispatch_ticket_d2h_submissions",
                    result.error or "",
                )

    def test_gpu_host_transfer_policy_rejects_noncanonical_dispatch_ticket(
        self,
    ) -> None:
        """Backend, ABI size, and no-state authority tags are fail-closed."""

        canonical_tags = device_generation_ticket_tags()
        invalid_records = {
            "cuda": counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="CUDA:0",
                tags=canonical_tags,
            ),
            "expanded_payload": counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="ROCm:0",
                tags=canonical_tags | {"bytes": "64"},
            ),
            "stale_abi_version": counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="ROCm:0",
                tags=canonical_tags | {"abi_version": "1"},
            ),
            "stale_word_count": counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="ROCm:0",
                tags=canonical_tags | {"word_count": "12"},
            ),
            "state_payload": counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="ROCm:0",
                tags=canonical_tags | {"state_payload": "true"},
            ),
            "mutable_authority": counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                domain="mtp",
                device="ROCm:0",
                tags=canonical_tags | {"authority": "mutable_host_shadow"},
            ),
        }
        for case, record in invalid_records.items():
            with self.subTest(case=case):
                result = validate_gpu_host_transfer_policy([record])
                self.assertIn(
                    "device_generation_dispatch_ticket_d2h_submissions",
                    result.error or "",
                )

    def test_cuda_heterogeneous_ticket_requires_same_owner_retained_family(self) -> None:
        """A genuine mixed-device boundary permits only the exact immutable ABI."""
        ticket = counter("device_generation_dispatch_ticket_d2h_submissions",
                         domain="mtp", device="CUDA:0",
                         tags=device_generation_ticket_tags()) | {"rank": 0}
        family = counter("device_generation_loop_graph_materializations",
                         domain="mtp", device="CUDA:0",
                         tags={"execution": "hosted_captured_transactions_with_ticket_only_dispatch",
                               "fragments": "12"}) | {"rank": 0}
        mixed = frozenset({"cuda", "rocm"})
        self.assertIsNone(validate_gpu_host_transfer_policy([ticket, family], device_kinds=mixed).error)
        for kinds, proof, sample in (
            (frozenset({"cuda"}), family, ticket),
            (mixed, family | {"rank": 1}, ticket),
            (mixed, family | {"device": "CUDA:1"}, ticket),
            (mixed, family | {"value": 0}, ticket),
            (mixed, family | {"tags": {"execution": "native_conditional_parent", "fragments": "12"}}, ticket),
            (mixed, family, ticket | {"tags": device_generation_ticket_tags() | {"bytes": "64"}}),
            (mixed, family, ticket | {"tags": device_generation_ticket_tags() | {"state_payload": "true"}}),
            (mixed, family, ticket | {"name": "device_moe_rebalance_dispatch_ticket_d2h_submissions", "domain": "moe_rebalance"}),
        ):
            with self.subTest(kinds=kinds, proof=proof, sample=sample):
                self.assertIsNotNone(validate_gpu_host_transfer_policy([sample, proof], device_kinds=kinds).error)
        self.assertIsNotNone(validate_gpu_host_transfer_policy([ticket], device_kinds=mixed).error)

    def test_cuda_hosted_transfer_audit_authenticates_live_window_without_setup(self) -> None:
        """Current-window ordinary hosted tickets require actual same-owner replay and exact ABI."""
        import copy
        graph = self.local_ticket_boundary_records("CUDA:0", 0)
        def row(name, value, tags):
            return counter(name, value=value, domain="mtp", device="CUDA:0", tags=tags) | {"rank":0}
        launch = row("device_generation_loop_graph_launches",1,
            {"execution":"hosted_ticket_selected_captured_transactions","backend":"CUDA","requests":"1",
             "draft_depth":"0","minimum_draft_depth":"0","maximum_draft_depth":"0",
             "fragments":"1","conditional_fragments":"0","selector_gated_fragments":"0"})
        ticket = row("device_generation_dispatch_ticket_d2h_submissions",4,device_generation_ticket_tags())
        observation = row("device_generation_dispatch_tickets_observed",3,{"entry_source":"committed_transaction_ticket","complete":"false"})
        final_observation = row("device_generation_dispatch_tickets_observed",1,{"entry_source":"committed_transaction_ticket","complete":"true"})
        fragment = row("hosted_device_generation_fragment_submissions",3,{"fragment_index":"0"})
        branch = row("hosted_device_generation_transaction_submissions",3,
            {"entry_source":"committed_transaction_ticket","dynamic_depth_source":"device_controller_ticket","fragments":"1"})
        terminal = row("hosted_device_generation_terminal_submissions",1,{})
        rows = [*graph,launch,ticket,observation,final_observation,branch,fragment,terminal]
        mixed = frozenset({"cuda","cpu","rocm"})
        self.assertIsNone(validate_gpu_host_transfer_policy(rows,device_kinds=mixed).error)
        for name,changed in (
            ("missing_graph",[launch,ticket,observation,final_observation,branch,fragment,terminal]),
            ("foreign_rank",[*graph,launch|{"rank":1},ticket,observation,final_observation,branch,fragment,terminal]),
            ("foreign_device",[*graph,launch|{"device":"CUDA:1"},ticket,observation,final_observation,branch,fragment,terminal]),
            ("unobserved_ticket",[*graph,launch,ticket,observation|{"value":2},final_observation,branch,fragment,terminal]),
            ("missing_branch",[*graph,launch,ticket,observation,final_observation,fragment,terminal]),
            ("wrong_bytes",[*graph,launch,ticket|{"tags":device_generation_ticket_tags()|{"bytes":"64"}},observation,final_observation,branch,fragment,terminal]),
        ):
            with self.subTest(case=name):
                self.assertIsNotNone(validate_gpu_host_transfer_policy(changed,device_kinds=mixed).error)
        for key,value in (("execution","native_conditional_parent"),("requests","2"),("conditional_fragments","1"),("maximum_draft_depth","-1")):
            changed=copy.deepcopy(rows);changed[len(graph)]["tags"][key]=value
            with self.subTest(geometry=key):
                self.assertIsNotNone(validate_gpu_host_transfer_policy(changed,device_kinds=mixed).error)
        self.assertIsNotNone(validate_gpu_host_transfer_policy(rows,device_kinds=frozenset({"cuda"})).error)

    def test_llep_verifier_policy_accepts_grouped_static_owner_execution(
        self,
    ) -> None:
        """Canonical LLEP keeps verifier rows on ordinary expert owners."""

        result = validate_llep_verifier_policy(
            [
                counter(
                    "static_owner_grouped_verifier_calls",
                    domain="moe_routed_execution",
                    tags={
                        "execution_policy": "static_owner_grouped",
                        "assignment": "static_owner",
                        "runtime_grouping": "runtime_table",
                        "row_execution_policy": "participant_assigned",
                        "current_batch_transport": "none",
                    },
                )
                | {"phase": "verifier"}
            ]
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.policy, "static_owner_grouped")

    def test_native_vocabulary_evidence_requires_each_participant_family(self) -> None:
        """Sharded heads require serial and device-counted verifier capture proof."""

        tags = {"terminal_head_policy": "vocabulary-sharded", "native_local_vocabulary": "true"}
        for device in ("CUDA:0", "ROCm:0"):
            captures = [counter("native_vocabulary_allgather_graph_nodes", device=device,
                domain="collective", tags={"rows_capacity": str(rows), "live_rows": live})
                for rows, live in ((1, "fixed"), (16, "device"))]
            self.assertIsNone(_terminal_vocabulary_family_error(captures, device, tags, 16))
            for kept, missing in ((captures[:1], 16), (captures[1:], 1)):
                self.assertIn(f"{missing}-row capture",
                    _terminal_vocabulary_family_error(kept, device, tags, 16) or "")
            for mutation in ({"device": device + "other"}, {"value": 0, "count": 0}):
                bad = [captures[0], captures[1] | mutation]
                self.assertIn("16-row capture",
                    _terminal_vocabulary_family_error(bad, device, tags, 16) or "")
            wrong_count_owner = [captures[0], captures[1] | {
                "tags": {"rows_capacity": "16", "live_rows": "fixed"}}]
            self.assertIn("16-row capture",
                _terminal_vocabulary_family_error(wrong_count_owner, device, tags, 16) or "")
            self.assertIn("disagrees", _terminal_vocabulary_family_error(captures, device,
                tags | {"terminal_head_policy": "mirrored-full-vocabulary"}, 16) or "")
            self.assertIn("missing or invalid", _terminal_vocabulary_family_error(captures,
                device, tags | {"native_local_vocabulary": "unknown"}, 16) or "")
            self.assertIsNone(_terminal_vocabulary_family_error([], device,
                {"terminal_head_policy": "mirrored-full-vocabulary", "native_local_vocabulary": "false"}, 16))
            compact_and_distributed = [
                counter("native_shard_argmax_allgather_graph_nodes", device=device,
                    domain="collective", tags={"rows_capacity": "1", "live_rows": "fixed"}),
                counter("distributed_stochastic_target_distribution_graph_nodes", device=device,
                    domain="mtp", tags={"rows": "16", "top_k": "20", "local_vocab": "124160"}),
            ]
            self.assertIsNone(_terminal_vocabulary_family_error(
                compact_and_distributed, device, tags | {"sampling_mode": "stochastic"}, 16))
            self.assertIn("16-row capture", _terminal_vocabulary_family_error(
                compact_and_distributed, device, tags | {"sampling_mode": "greedy"}, 16) or "")

    def test_cuda_dynamic_mtp_policy_accepts_exact_switch_terminal_ledger(
        self,
    ) -> None:
        """The native selector and terminal totals jointly prove device ownership."""

        device = "CUDA:0"
        records = [
            counter(
                "device_generation_loop_graph_materializations",
                domain="mtp",
                device=device,
                tags={
                    "backend": "CUDA",
                    "depth_policy": "dynamic",
                    "execution": "native_device_controlled_selector_while",
                    "minimum_draft_depth": "1",
                    "maximum_draft_depth": "15",
                    "draft_depth": "15",
                    "verifier_rows": "16",
                    "sampling_mode": "stochastic",
                    "terminal_head_policy": "mirrored-full-vocabulary",
                    "native_local_vocabulary": "false",
                },
            ),
            counter(
                "device_generation_loop_graph_launches",
                domain="mtp",
                device=device,
                tags={
                    "execution": "single_async_native_selector_while_launch",
                    "minimum_draft_depth": "1",
                    "maximum_draft_depth": "15",
                },
            ),
            counter(
                "dynamic_device_generation_capacity_capture_transactions",
                domain="mtp",
                device=device,
                tags={
                    "capture_depth": "15",
                    "selected_depth": "4",
                    "authority": "device_generation_controller",
                },
            ),
            counter(
                "device_generation_terminal_transactions",
                value=3,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_attempted_draft_tokens",
                value=8,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_verifier_tokens",
                value=11,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_depth_updates",
                value=1,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_depth_evaluated_windows",
                value=2,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_depth_demotions",
                value=1,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_response_bridges",
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_compact_outcome_reductions",
                value=2,
                domain="mtp",
                device=device,
                tags={
                    "authority": "device_generation_controller",
                    "accounting_role": "captured_graph_replay_multiplier",
                    "source": "captured_stochastic_compact_outcome",
                    "execution": "native_conditional_graph",
                },
            ),
            counter(
                "device_generation_terminal_compact_outcome_reductions",
                value=1,
                domain="mtp",
                device=device,
                tags={
                    "authority": "device_generation_controller",
                    "accounting_role": "captured_graph_replay_multiplier",
                    "source": "captured_greedy_compact_outcome",
                    "execution": "native_conditional_graph",
                },
            ),
            counter(
                "device_generation_terminal_consumed_verifier_rows",
                value=6,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_accepted_speculative_tokens",
                value=4,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_rejected_transactions",
                value=1,
                domain="mtp",
                device=device,
            ),
        ]

        result = validate_cuda_dynamic_mtp_device_generation_policy(
            records,
            expected_minimum_depth=1,
            expected_maximum_depth=15,
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.devices, (device,))

        missing_stochastic_parent = list(records)
        missing_stochastic_parent[0] = records[0] | {
            "tags": (records[0].get("tags") or {}) | {"sampling_mode": "greedy"}
        }
        result = validate_cuda_dynamic_mtp_device_generation_policy(
            missing_stochastic_parent,
            expected_minimum_depth=1,
            expected_maximum_depth=15,
        )
        self.assertIn("native stochastic sampling parent", result.error or "")

        missing_stochastic_outcome = [
            record
            if (record.get("tags") or {}).get("source")
            != "captured_stochastic_compact_outcome"
            else record
            | {
                "tags": (record.get("tags") or {})
                | {"source": "captured_greedy_compact_outcome"}
            }
            for record in records
        ]
        result = validate_cuda_dynamic_mtp_device_generation_policy(
            missing_stochastic_outcome,
            expected_minimum_depth=1,
            expected_maximum_depth=15,
        )
        self.assertIn("compact-outcome provenance", result.error or "")

        records[5] = counter(
            "device_generation_terminal_verifier_tokens",
            value=12,
            domain="mtp",
            device=device,
        )
        result = validate_cuda_dynamic_mtp_device_generation_policy(
            records,
            expected_minimum_depth=1,
            expected_maximum_depth=15,
        )
        self.assertIn("terminal depth ledger", result.error or "")

    @staticmethod
    def hosted_mtp_records(device: str = "ROCm:0") -> list[dict]:
        """One complete stochastic ticket/controller ledger for either GPU ABI."""
        return [
            counter(
                "device_generation_loop_graph_materializations",
                domain="mtp",
                device=device,
                tags={
                    "backend": "CUDA" if device.startswith("CUDA:") else "HIP",
                    "depth_policy": "dynamic",
                    "execution":
                        "hosted_captured_transactions_with_ticket_only_dispatch",
                    "conditional_fragments": "0",
                    "fragments": "12",
                    "minimum_draft_depth": "3",
                    "maximum_draft_depth": "3",
                    "draft_depth": "3",
                    "verifier_rows": "4",
                    "physical_verifier_rows": "4",
                    "sampling_mode": "stochastic",
                    "terminal_head_policy": "mirrored-full-vocabulary",
                    "native_local_vocabulary": "false",
                },
            ),
            counter(
                "device_generation_execution_policy_selections",
                domain="mtp",
                device=device,
                tags={
                    "policy": "host_scheduled_captured_transactions",
                    "selection_boundary": "pre_first_draft",
                    "topology": "dynamic_depth",
                },
            ),
            counter(
                "device_generation_loop_graph_launches",
                domain="mtp",
                device=device,
                tags={
                    "backend": "CUDA" if device.startswith("CUDA:") else "HIP",
                    "execution": "hosted_ticket_selected_captured_transactions",
                    "conditional_fragments": "0",
                    "fragments": "12",
                    "minimum_draft_depth": "3",
                    "maximum_draft_depth": "3",
                },
            ),
            counter(
                "dynamic_device_generation_capacity_capture_transactions",
                domain="mtp",
                tags={
                    "capture_depth": "3",
                    "selected_depth": "3",
                    "authority": "device_generation_controller",
                },
            ),
            counter(
                "device_generation_dispatch_ticket_d2h_submissions",
                value=3,
                domain="mtp",
                device=device,
                tags=device_generation_ticket_tags(),
            ),
            counter(
                "device_generation_dispatch_tickets_observed",
                value=3,
                domain="mtp",
                device=device,
                tags={
                    "next_depth": "3",
                    "complete": "false",
                    "maintenance_due": "false",
                },
            ) | {"kind": "counter", "count": 3, "sequence_word_count": 3,
                 "sequence_minimum_words": [1], "sequence_maximum_words": [3],
                 "sequence_digest_lo": 123, "sequence_digest_hi": 456},
            counter(
                "hosted_device_generation_transaction_submissions",
                value=2,
                domain="mtp",
                device=device,
                tags={
                    "depth": "3",
                    "dynamic_depth_source": "device_controller_ticket",
                    "fragments": "12",
                },
            ),
            counter(
                "hosted_device_generation_terminal_submissions",
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_transactions",
                value=3,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_attempted_draft_tokens",
                value=9,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_verifier_tokens",
                value=12,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_depth_evaluated_windows",
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_response_bridges",
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_compact_outcome_reductions",
                value=3,
                domain="mtp",
                device=device,
                tags={
                    "authority": "device_generation_controller",
                    "accounting_role": "captured_graph_replay_multiplier",
                    "source": "captured_stochastic_compact_outcome",
                    "execution": "host_scheduled_captured_transactions",
                },
            ),
            counter(
                "device_generation_terminal_consumed_verifier_rows",
                value=7,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_accepted_speculative_tokens",
                value=4,
                domain="mtp",
                device=device,
            ),
            counter(
                "device_generation_terminal_rejected_transactions",
                domain="mtp",
                device=device,
            ),
        ]


    def test_rocm_dynamic_mtp_policy_accepts_authenticated_host_dispatch(
        self,
    ) -> None:
        """HIP host scheduling exposes decisions while state stays on device."""

        device = "ROCm:0"
        records = self.hosted_mtp_records(device)

        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"rocm"}),
            expected_minimum_depth=3,
            expected_maximum_depth=3,
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.devices, (device,))

        # TP coordinates the loop above the individual participant launch API.
        # Each participant's authenticated terminal frontier must nevertheless
        # publish its own launch evidence; a rank-only aggregate cannot certify it.
        participants = records + [record | {"device": "ROCm:1"}
                                  for record in records if record.get("device") == device]
        result = validate_host_scheduled_mtp_device_generation_policy(
            participants, device_kinds=frozenset({"rocm"}), expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIsNone(result.error)
        self.assertEqual(result.devices, (device, "ROCm:1"))
        missing = [record for record in participants
                   if not (record.get("device") == "ROCm:1"
                           and record.get("name") == "device_generation_loop_graph_launches")]
        result = validate_host_scheduled_mtp_device_generation_policy(
            missing, device_kinds=frozenset({"rocm"}), expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIn("never launched", result.error or "")
        self.assertIn("ROCm:1", result.error or "")

        missing_selection = [record for record in participants
                             if not (record.get("device") == "ROCm:1"
                                     and record.get("name") == "device_generation_execution_policy_selections")]
        result = validate_host_scheduled_mtp_device_generation_policy(
            missing_selection, device_kinds=frozenset({"rocm"}), expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIn("before the first draft", result.error or "")
        self.assertIn("ROCm:1", result.error or "")

        records[4] = records[4] | {
            "tags": (records[4].get("tags") or {}) | {"bytes": "64"}
        }
        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"rocm"}),
            expected_minimum_depth=3,
            expected_maximum_depth=3,
        )
        self.assertIn("scheduler ticket boundary", result.error or "")

    def test_hosted_mtp_transaction_ranges_reject_incomplete_evidence(self) -> None:
        """Bounded ticket evidence must prove every positive 64-bit observation."""
        valid = {"sequence_minimum_words": [(1 << 31) - 3],
                 "sequence_maximum_words": [(1 << 31) - 1]}
        mutations = [
            {"sequence_minimum_words": [0]},
            {"sequence_minimum_words": [-1]},
            {"sequence_minimum_words": [True]},
            {"sequence_maximum_words": [1 << 64]},
            {"sequence_maximum_words": [(1 << 64) - 1]},
            {"sequence_maximum_words": [1 << 31]},
            {"sequence_maximum_words": [2]},
            {"sequence_minimum_words": []},
            {"sequence_minimum_words": [1, 2]},
            {"sequence_maximum_words": None},
            {"sequence_word_count": 2},
            {"sequence_word_count": True},
            {"sequence_word_count": 3.0},
            {"count": 3.0},
            {"count": 0},
            {"value": True},
            {"value": 4},
            {"sequence_digest_hi": None},
            {"sequence_digest_lo": -1},
            {"kind": "ordered_sequence"},
        ]
        for device in ("ROCm:0", "CUDA:0"):
            for mutation in [None, *mutations, "legacy_key", "missing_ranges"]:
                with self.subTest(device=device, mutation=mutation):
                    records = (self.hosted_mtp_records(device) if device.startswith("ROCm")
                               else self.hybrid_hosted_mtp_records())
                    ticket = next(row for row in records if row.get("device") == device
                                  and row["name"] == "device_generation_dispatch_tickets_observed")
                    ticket.update(valid)
                    if mutation == "legacy_key":
                        ticket["tags"]["transaction"] = "1"
                    elif mutation == "missing_ranges":
                        del ticket["sequence_minimum_words"]
                    elif mutation is not None:
                        ticket.update(mutation)
                    result = validate_host_scheduled_mtp_device_generation_policy(
                        records, device_kinds=frozenset({"cuda", "rocm"}),
                        expected_minimum_depth=3, expected_maximum_depth=3)
                    if mutation is None:
                        self.assertIsNone(result.error)
                    else:
                        self.assertIn("unauthenticated scheduler", result.error or "")

    @classmethod
    def continuation_mtp_records(cls, *, cuda: bool = False, rank: int | None = None) -> list[dict]:
        """Append one complete native-admission witness triplet to each controller."""
        records = cls.hybrid_hosted_mtp_records(rank=rank) if cuda else cls.hosted_mtp_records()
        if not cuda and rank is not None:
            for row in records:
                row["rank"] = rank
        devices = {row.get("device") for row in records if row["name"] == "device_generation_loop_graph_materializations"}
        for device in devices:
            existing = next(row for row in records if row.get("device") == device and
                            row["name"] == "device_generation_dispatch_ticket_d2h_submissions")
            existing["value"] += 1
            scope = {"kind": "counter", "count": 1, "phase": "decode", "sequence_word_count": 3,
                     "sequence_minimum_words": [0, 17, 41], "sequence_maximum_words": [0, 17, 41],
                     "sequence_digest_lo": 1234, "sequence_digest_hi": 5678}
            if rank is not None:
                scope["rank"] = rank
            common = {"family": "exact_rows", "physical_rows": "4",
                      "entry_source": "native_continue_response_admission"}
            for name, tags in (
                ("device_generation_continuation_admission_tickets", {**common, "depth": "3"}),
                ("device_generation_dispatch_tickets_observed", {**common, "next_depth": "3", "complete": "false", "maintenance_due": "false"}),
                ("hosted_device_generation_transaction_submissions", {**common, "depth": "3", "fragments": "12", "dynamic_depth_source": "device_controller_ticket"}),
            ):
                records.append(counter(name, domain="mtp", device=device, tags=tags) | copy.deepcopy(scope))
            admission = counter("device_generation_admissions", domain="mtp", device=device, tags={
                "admission_boundary": "continue_response", "response_owner": "persistent_device_ledger",
                "request_count": "1", "minimum_draft_depth": "3", "maximum_draft_depth": "3"}) | {"phase": "decode"}
            if rank is not None:
                admission["rank"] = rank
            records.append(admission)
        return records

    def test_hosted_mtp_continuation_joins_bounded_native_identity_streams(self) -> None:
        """Genuine ticket zero adds exactly one witnessed dispatch per continuation."""
        for cuda in (False, True):
            for multi_rank in (False, True):
                with self.subTest(cuda=cuda, multi_rank=multi_rank):
                    records = (self.continuation_mtp_records(cuda=cuda, rank=0) +
                               self.continuation_mtp_records(cuda=cuda, rank=1)) if multi_rank else self.continuation_mtp_records(cuda=cuda)
                    result = validate_host_scheduled_mtp_device_generation_policy(records,
                        device_kinds=frozenset({"cuda", "rocm"}), expected_minimum_depth=3, expected_maximum_depth=3)
                    self.assertIsNone(result.error)
        # Ordinary first transaction one keeps its original strict schema/law.
        self.assertIsNone(validate_host_scheduled_mtp_device_generation_policy(self.hosted_mtp_records(),
            device_kinds=frozenset({"rocm"}), expected_minimum_depth=3, expected_maximum_depth=3).error)

    def test_hosted_mtp_continuation_rejects_missing_malformed_and_foreign_witnesses(self) -> None:
        """No rank/device/depth or plausible total repairs an absent native identity."""
        faults = ("missing_admission", "missing_observation", "missing_branch", "missing_all", "duplicate",
                  "session", "workspace", "zero_session", "zero_workspace", "digest", "digest_missing", "count",
                  "words", "ordinal", "family", "depth", "physical", "source", "committed_source", "phase",
                  "domain", "device", "rank", "session_tag", "complete", "maintenance", "native_admissions",
                  "word_bool", "word_fraction", "word_string", "count_bool", "count_fraction", "count_string",
                  "word_count_bool", "word_count_fraction", "word_count_string", "epoch_overflow", "range_reverse", "digest_bool")
        for cuda in (False, True):
            for fault in faults:
                with self.subTest(cuda=cuda, fault=fault):
                    records = self.continuation_mtp_records(cuda=cuda, rank=0) + self.continuation_mtp_records(cuda=cuda, rank=1)
                    target = next(row for row in records if row.get("rank") == 0 and
                                  row["name"] == "device_generation_continuation_admission_tickets")
                    device = target["device"]
                    zero = next(row for row in records if row.get("rank") == 0 and row.get("device") == device and
                                row["name"] == "device_generation_dispatch_tickets_observed" and
                                row.get("tags", {}).get("entry_source") == "native_continue_response_admission")
                    branch = next(row for row in records if row.get("rank") == 0 and row.get("device") == device and
                                  row["name"] == "hosted_device_generation_transaction_submissions" and
                                  row.get("tags", {}).get("entry_source") == "native_continue_response_admission")
                    if fault.startswith("missing_"):
                        for row in {"missing_admission": [target], "missing_observation": [zero],
                                    "missing_branch": [branch], "missing_all": [target, zero, branch]}[fault]:
                            records.remove(row)
                    elif fault == "duplicate": records.append(copy.deepcopy(target))
                    elif fault in {"session", "workspace", "zero_session", "zero_workspace"}:
                        word = 1 if "session" in fault else 2
                        for key in ("sequence_minimum_words", "sequence_maximum_words"):
                            zero[key][word] = 0 if fault.startswith("zero_") else zero[key][word] + 1
                    elif fault == "digest": zero["sequence_digest_hi"] += 1
                    elif fault == "digest_missing": del zero["sequence_digest_lo"]
                    elif fault == "count": zero["count"] = zero["value"] = 2
                    elif fault == "words": zero["sequence_word_count"] = 1
                    elif fault == "ordinal": zero["sequence_maximum_words"][0] = 1
                    elif fault == "family": zero["tags"]["family"] = "bounded_buckets"
                    elif fault == "depth": zero["tags"]["next_depth"] = "4"
                    elif fault == "physical": zero["tags"]["physical_rows"] = "16"
                    elif fault == "source": zero["tags"]["entry_source"] = "committed_transaction_ticket"
                    elif fault == "committed_source": branch["tags"]["entry_source"] = "committed_transaction_ticket"
                    elif fault == "phase": zero["phase"] = "setup"
                    elif fault == "domain": zero["domain"] = "forward_graph"
                    elif fault == "device": zero["device"] = "ROCm:99"
                    elif fault == "rank": zero["rank"] = 2
                    elif fault == "session_tag": zero["tags"]["session_epoch"] = "17"
                    elif fault == "complete": zero["tags"]["complete"] = "true"
                    elif fault == "maintenance": zero["tags"]["maintenance_due"] = "true"
                    elif fault in {"word_bool", "word_fraction", "word_string"}:
                        zero["sequence_minimum_words"][1] = {"word_bool": True, "word_fraction": 17.5, "word_string": "17"}[fault]
                    elif fault in {"count_bool", "count_fraction", "count_string"}:
                        zero["count"] = {"count_bool": True, "count_fraction": 1.5, "count_string": "1"}[fault]
                    elif fault in {"word_count_bool", "word_count_fraction", "word_count_string"}:
                        zero["sequence_word_count"] = {"word_count_bool": True, "word_count_fraction": 3.0, "word_count_string": "3"}[fault]
                    elif fault == "epoch_overflow": zero["sequence_maximum_words"][1] = 1 << 64
                    elif fault == "range_reverse": zero["sequence_minimum_words"][2] = 42
                    elif fault == "digest_bool": zero["sequence_digest_lo"] = True
                    elif fault == "native_admissions":
                        row = next(row for row in records if row.get("rank") == 0 and row.get("device") == device and
                                   row["name"] == "device_generation_admissions")
                        row["value"] = 2
                    result = validate_host_scheduled_mtp_device_generation_policy(records,
                        device_kinds=frozenset({"cuda", "rocm"}), expected_minimum_depth=3, expected_maximum_depth=3)
                    self.assertIsNotNone(result.error)

    def test_hybrid_cuda_terminal_mtp_accepts_authenticated_boundary(self) -> None:
        """A CUDA PP tail needs captured ticket dispatch across the ROCm boundary."""
        records = self.hybrid_hosted_mtp_records()
        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"cuda", "rocm"}),
            expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIsNone(result.error)
        self.assertEqual(result.devices, ("CUDA:0", "CUDA:1"))

    @classmethod
    def hybrid_hosted_mtp_records(cls, tail: str = "CUDA", rank: int | None = None) -> list[dict]:
        """Two native TP domains; only the two terminal members own MTP ledgers."""
        first = "ROCm" if tail == "CUDA" else "CUDA"
        records = cls.pipeline_boundary_records(tail.lower() + ":0")[:4]
        for row in records[:2]:
            row["tags"] = row["tags"] | {"native_segments": "2", "host_segments": "0"}
        records[1]["value"] = 2
        for kind in (first, tail):
            for index in range(2):
                device = f"{kind}:{index}"
                records += cls.pipeline_boundary_records(device.lower())[4:]
                if kind == tail:
                    records += cls.hosted_mtp_records(device)
        for row in records:
            row.pop("rank", None)
            if rank is not None:
                row["rank"] = rank
        return records

    def test_hybrid_hosted_mtp_preserves_backend_depth_and_rank_contracts(self) -> None:
        """Both vendor orders and pinned/adaptive ranges retain exact ledgers."""
        for tail in ("CUDA", "ROCm"):
            for minimum in (1, 3):
                with self.subTest(tail=tail, minimum=minimum):
                    records = self.hybrid_hosted_mtp_records(tail)
                    for row in records:
                        if "minimum_draft_depth" in row.get("tags", {}):
                            row["tags"]["minimum_draft_depth"] = str(minimum)
                    result = validate_host_scheduled_mtp_device_generation_policy(
                        records, device_kinds=frozenset({"cuda", "rocm"}),
                        expected_minimum_depth=minimum, expected_maximum_depth=3)
                    self.assertIsNone(result.error)
                    self.assertEqual(result.devices, (tail + ":0", tail + ":1"))
        records = self.hybrid_hosted_mtp_records(rank=0) + self.hybrid_hosted_mtp_records(rank=1)
        # Warmup is service-owned; rank 1 must not manufacture its own copy.
        records = [row for row in records if not (row.get("rank") == 1
            and row["name"] == "dynamic_device_generation_capacity_capture_transactions")]
        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"cuda", "rocm"}),
            expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIsNone(result.error)
        self.assertEqual(len(result.devices), 4)

    def test_hosted_mtp_scopes_cross_domain_sidecar_parent_join_to_original_owner(self) -> None:
        """A neighbor's MTP sidecar must not survive removal of its forward-graph proof."""
        records = self.hybrid_hosted_mtp_records(rank=0)
        for index in range(2):
            device = f"CUDA:{index}"
            context = "mtp_decode_sidecar"
            parents = self.retained_parent_records(device, rank=0)
            for row in parents:
                row["tags"]["context"] = context
                if row["name"].startswith("retained_parent_"):
                    row["tags"]["boundary_authority"] = "captured_device_units"
            records += parents
            records.append(dict(counter("sidecar_graph_capture_path", value=4, device=device,
                tags={"context": "mtp_decode_sidecar_device_target_token_live_position",
                      "graph_context": context, "seq_len": "1", "path": "retained_parent"}),
                domain="mtp", rank=0))
        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"cuda", "rocm"}),
            expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIsNone(result.error)
        for mutation in ("missing_replay", "foreign_device_replay", "foreign_rank_replay"):
            with self.subTest(mutation=mutation):
                broken = copy.deepcopy(records)
                selected = next(row for row in broken if row["name"] == "retained_parent_replays"
                                and row["device"] == "CUDA:0")
                if mutation == "missing_replay":
                    broken.remove(selected)
                elif mutation == "foreign_device_replay":
                    selected["device"] = "CUDA:2"
                else:
                    selected["rank"] = 1
                result = validate_host_scheduled_mtp_device_generation_policy(
                    broken, device_kinds=frozenset({"cuda", "rocm"}),
                    expected_minimum_depth=3, expected_maximum_depth=3)
                self.assertIsNotNone(result.error)

    def test_hybrid_hosted_mtp_rejects_borrowed_or_incomplete_evidence(self) -> None:
        """A neighboring graph, rank, vendor or controller cannot fill a hole."""
        mutations = {
            "missing_boundary": lambda rows: rows.__setitem__(slice(None), [
                row for row in rows if row.get("device") != "pipeline_coordinator"]),
            "wrong_rank_boundary": lambda rows: [row.update(rank=1) for row in rows
                if row.get("device") == "pipeline_coordinator"],
            "missing_boundary_replay": lambda rows: rows.pop(3),
            "wrong_owner_graph": lambda rows: [row.update(device="cuda:2") for row in rows
                if row.get("domain") == "forward_graph" and row.get("device") == "cuda:1"],
            "missing_participant_launch": lambda rows: rows.__setitem__(slice(None), [
                row for row in rows if not (row.get("device") == "CUDA:1"
                    and row["name"] == "device_generation_loop_graph_launches")]),
            "wrong_rank_launch": lambda rows: [row.update(rank=1) for row in rows
                if row.get("device") == "CUDA:1"
                    and row["name"] == "device_generation_loop_graph_launches"],
            "wrong_backend": lambda rows: [row["tags"].update(backend="HIP") for row in rows
                if row.get("device") == "CUDA:1" and "backend" in row.get("tags", {})],
            "wrong_ticket_abi": lambda rows: [row["tags"].update(bytes="64") for row in rows
                if row["name"] == "device_generation_dispatch_ticket_d2h_submissions"],
            "stale_ticket_ledger": lambda rows: [row.update(value=2) for row in rows
                if row.get("device") == "CUDA:1"
                    and row["name"] == "device_generation_dispatch_tickets_observed"],
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                records = self.hybrid_hosted_mtp_records(rank=0)
                mutate(records)
                result = validate_host_scheduled_mtp_device_generation_policy(
                    records, device_kinds=frozenset({"cuda", "rocm"}),
                    expected_minimum_depth=3, expected_maximum_depth=3)
                self.assertIsNotNone(result.error)
        records = self.hybrid_hosted_mtp_records()
        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"cuda"}),
            expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIn("heterogeneous execution boundary", result.error or "")
        # Having complete valid ledgers on another rank cannot repair a hole.
        records = self.hybrid_hosted_mtp_records(rank=0) + self.hybrid_hosted_mtp_records(rank=1)
        records = [row for row in records if not (row.get("rank") == 0
            and row["name"] == "device_generation_loop_graph_launches")]
        result = validate_host_scheduled_mtp_device_generation_policy(
            records, device_kinds=frozenset({"cuda", "rocm"}),
            expected_minimum_depth=3, expected_maximum_depth=3)
        self.assertIn("rank=0", result.error or "")
        self.assertIn("never launched", result.error or "")

    def test_llep_verifier_policy_rejects_prefill_assignment_bleed(self) -> None:
        """Least-loaded current-batch assignment is never a verifier policy."""

        result = validate_llep_verifier_policy(
            [
                counter(
                    "device_rebalance_llep_resident_assignment_calls",
                    domain="moe_rebalance",
                    tags={
                        "assignment": "logical_position_resident",
                        "current_batch_transport": "none",
                    },
                )
                | {"phase": "verifier"}
            ]
        )
        self.assertIn("leaked prefill assignment", result.error or "")

    def test_llep_verifier_policy_rejects_replicated_or_incomplete_evidence(
        self,
    ) -> None:
        """The canonical lane rejects alternate expert-placement policies."""

        mirrored = counter(
            "fully_replicated_local_verifier_execution_calls",
            domain="moe_rebalance",
            tags={
                "execution_policy": "fully_replicated_local",
                "participant_assignment": "none",
                "current_batch_transport": "none",
                "routed_result_collective": "none",
            },
        ) | {"phase": "verifier"}
        static_owner = counter(
            "static_owner_grouped_verifier_calls",
            domain="moe_routed_execution",
            tags={
                "execution_policy": "static_owner_grouped",
                "assignment": "static_owner",
                "runtime_grouping": "runtime_table",
                "row_execution_policy": "participant_assigned",
                "current_batch_transport": "none",
            },
        ) | {"phase": "verifier"}

        self.assertIn(
            "replicated-expert policy",
            validate_llep_verifier_policy([mirrored, static_owner]).error or "",
        )
        incomplete = dict(static_owner)
        incomplete["tags"] = {
            "execution_policy": "static_owner_grouped",
            "assignment": "static_owner",
            "runtime_grouping": "runtime_table",
            "current_batch_transport": "none",
        }
        self.assertIn(
            "incomplete",
            validate_llep_verifier_policy([incomplete]).error or "",
        )

    def test_gpu_host_transfer_policy_rejects_draft_proposal_readback(
        self,
    ) -> None:
        """A draft token remains device-owned until target verification."""

        result = validate_gpu_host_transfer_policy(
            [
                {
                    "kind": "timer",
                    "name": "stochastic_draft_greedy_proposal_d2h_sync",
                    "domain": "mtp",
                    "value": 0,
                    "count": 17,
                    "total_ns": 1200,
                    "tags": {"slot": "3"},
                }
            ]
        )
        self.assertIn("draft_greedy_proposal", result.error or "")

    def test_gpu_host_transfer_policy_rejects_draft_shadow_readback(
        self,
    ) -> None:
        """Diagnostic host shadows cannot enter the production serving path."""

        result = validate_gpu_host_transfer_policy(
            [
                counter(
                    "request_batch_sidecar_device_draft_shadow_d2h_sync",
                    domain="mtp",
                )
            ]
        )
        self.assertIn("draft_shadow", result.error or "")

    def test_gpu_host_transfer_policy_rejects_full_host_logits_access(
        self,
    ) -> None:
        """A full-vocabulary host view is forbidden even without D2H in its name."""

        result = validate_gpu_host_transfer_policy(
            [
                counter(
                    "host_logits_access",
                    domain="sampling",
                    tags={
                        "source": "device_graph_logits",
                        "rows": "1",
                        "cols": "248320",
                    },
                )
            ]
        )
        self.assertIn("host_logits_access", result.error or "")

    def test_gpu_host_transfer_policy_fails_closed_for_unknown_d2h(self) -> None:
        """New D2H boundaries require an explicit architectural review."""

        result = validate_gpu_host_transfer_policy(
            [counter("new_intermediate_state_d2h", domain="decode")]
        )
        self.assertIn("new_intermediate_state_d2h", result.error or "")

    def test_gpu_host_transfer_policy_distinguishes_cpu_tail_logits(self) -> None:
        """CPU-owned logits are legal; a CPU tier cannot authorize GPU logits downloads."""
        for gpu in ("cuda", "rocm"):
            for device in ("CPU", "CPU:0", "CPU:1", "CUDA:0", "ROCm:0", "", "CPU:invalid"):
                with self.subTest(gpu=gpu, device=device):
                    row = counter("host_logits_access", domain="sampling", device=device,
                                  tags={"source": "rank_orchestrator_logits"})
                    result = validate_gpu_host_transfer_policy([row], device_kinds=frozenset({gpu, "cpu"}))
                    self.assertEqual(result.error is None, device in {"CPU", "CPU:0", "CPU:1"})
                    self.assertIsNotNone(validate_gpu_host_transfer_policy([row], device_kinds=frozenset({gpu})).error)

    def test_gpu_host_transfer_policy_accepts_explicit_cache_tier_movement(
        self,
    ) -> None:
        """RAM/disk prefix tiers are intentional storage, not host mirrors."""

        result = validate_gpu_host_transfer_policy(
            [
                counter(
                    "prefix_cache_block_d2h",
                    domain="prefix_cache",
                    tags={"tier": "ram"},
                )
            ]
        )
        self.assertIsNone(result.error)
        self.assertEqual(
            result.prefix_cache_operations,
            ("prefix_cache_block_d2h",),
        )

    def test_server_harness_invokes_gpu_host_transfer_policy(self) -> None:
        """The canonical matrix must invoke the standalone fail-closed gate."""

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "from gpu_host_transfer_perf_policy import "
            "validate_gpu_host_transfer_policy",
            harness,
        )
        self.assertIn(
            "host_transfer_validation = "
            "validate_gpu_host_transfer_policy(\n"
            "        records, device_kinds=graph_capture_validation.device_kinds)",
            harness,
        )

    def test_heterogeneous_activation_collective_is_not_a_host_state_mirror(self) -> None:
        """The reviewed wire requires topology, exact payload tags and local mapping."""
        for backend in ("cuda", "rocm"):
            for rank in (0, 1):
                with self.subTest(backend=backend, rank=rank):
                    mapped = dict(counter("mapped_regions_registered",
                        domain="moe_overlay_activation_epoch", tags={
                            "scope": "node_local", "blocking": "false",
                            "mapping": "typed_external_host_pages"}), rank=rank)
                    transfer = dict(counter("shared_physical_dispatch_d2h_bytes", value=4096,
                        domain="moe_overlay_activation_epoch", device=f"{backend}:0", tags={
                            "host_blocking": "false", "payload_layout": "shared_physical_rows",
                            "payload_path": "shared_physical_mapped", "role": "shared dispatch lane batch"}), rank=rank)
                    kinds = frozenset({backend, "cpu"})
                    result = validate_gpu_host_transfer_policy([mapped, transfer], device_kinds=kinds)
                    self.assertIsNone(result.error)
                    self.assertEqual(result.activation_collective_operations,
                                     ("shared_physical_dispatch_d2h_bytes",))
                    self.assertIsNotNone(validate_gpu_host_transfer_policy([mapped, transfer]).error)
                    self.assertIsNotNone(validate_gpu_host_transfer_policy(
                        [mapped, transfer], device_kinds=frozenset({backend})).error)
                    self.assertIsNotNone(validate_gpu_host_transfer_policy([transfer], device_kinds=kinds).error)
                    for key in transfer["tags"]:
                        bad = dict(transfer, tags={**transfer["tags"], key: "wrong"})
                        self.assertIsNotNone(validate_gpu_host_transfer_policy([mapped, bad], device_kinds=kinds).error)
                    for key in mapped["tags"]:
                        bad = dict(mapped, tags={**mapped["tags"], key: "wrong"})
                        self.assertIsNotNone(validate_gpu_host_transfer_policy([bad, transfer], device_kinds=kinds).error)
                    for key, value in (("rank", 1 - rank), ("domain", "mtp"),
                                       ("name", "verifier_state_d2h_bytes"), ("device", "cpu:0")):
                        bad = dict(transfer, **{key: value})
                        self.assertIsNotNone(validate_gpu_host_transfer_policy([mapped, bad], device_kinds=kinds).error)

    def test_canonical_certification_keeps_prefill_buckets_enabled(self) -> None:
        """Tagged E2E cells cannot inherit the historical prefill opt-out."""
        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
        self.assertIn("e2e-certification", harness)
        driver = (SERVER_E2E_DIR.parents[3] / "scripts/ci/run_model_parity_e2e.py").read_text()
        self.assertNotIn("no-prefill-graph-buckets", driver)
        self.assertIn('"LLAMINAR_E2E_PERF_STATS": "1"', driver)

    def test_canonical_overlay_export_names_movement_policy_explicitly(self) -> None:
        """Actual round-trip tests, not shell-table patterns, prove the axes."""
        root = Path(__file__).resolve().parents[4]
        source = (root / "tests/v2/integration/parity/ModelParityRuntimeExport.h").read_text()
        self.assertIn('add("--moe-residency-maintenance", moeRebalanceRuntimeModeToString(config.moe_rebalance.mode))', source)
        self.assertIn("cell.expert_overlay->owner_order", source)
        self.assertIn("cell.expert_overlay->movement", source)

    def test_harness_has_no_independent_default_policy_matrix(self) -> None:
        """Unfinished LLEP must not enter certification through legacy defaults."""
        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
        self.assertNotIn("S9_LLEP_OVERLAY_", harness)
        self.assertNotIn("S9_STATIC_FLAGS=", harness)
        self.assertIn('exec python3 "$REPO_ROOT/scripts/ci/run_model_parity_e2e.py"', harness)

    def test_prefill_graph_probe_defeats_full_prefix_hits_at_fixed_geometry(
        self,
    ) -> None:
        """Prefix-cache cells must execute warmup, capture, and replay.

        Repeating one byte-identical prompt lets the RAM prefix tier answer the
        second and third requests without launching prefill at all. The probe
        therefore needs distinct first-block keys and an explicit equal-token
        assertion so every request exercises the same prefill graph key.
        """

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        probe_match = re.search(
            r"run_prefill_graph_probe\(\) \{(.*?)\n\}",
            harness,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(probe_match)
        probe = probe_match.group(1)
        for marker in ('probe_marker="A"', 'probe_marker="B"', 'probe_marker="C"'):
            self.assertIn(marker, probe)
        self.assertIn(
            'observed_prompt_tokens" != "$reference_prompt_tokens',
            probe,
        )
        self.assertIn(
            'f"{sys.argv[1]} You are a calculator.',
            probe,
        )

    def test_llep_perf_gate_requires_native_raw_allgather(self) -> None:
        """LLEP must prove native NCCL/RCCL transport without host rendezvous."""

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            'record.get("domain") == "tp_raw_allgather_runtime"',
            harness,
        )
        self.assertIn(
            'record_tags.get("path") != "native_single_device_on_stream"',
            harness,
        )
        self.assertIn(
            'record_tags.get("backend_primitive") != expected_allgather_primitive',
            harness,
        )
        self.assertIn(
            'record_tags.get("host_rendezvous") != "false"',
            harness,
        )
        self.assertIn(
            'expected_allgather_primitive = "ncclAllGather"',
            harness,
        )
        self.assertIn(
            'expected_allgather_primitive = "rcclAllGather"',
            harness,
        )

    def test_movement_probe_uses_one_compact_payload_by_default(self) -> None:
        """The correctness probe must not inflate every captured MoE transfer."""

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "LLAMINAR_E2E_MOE_REBALANCE_COMPACT_PAYLOAD_SLOTS:-1",
            harness,
        )
        self.assertNotIn(
            "LLAMINAR_E2E_MOE_REBALANCE_COMPACT_PAYLOAD_SLOTS:-32",
            harness,
        )

    def test_release_ci_selects_typed_backend_tags(self) -> None:
        """Container variants only filter the canonical discovery inventory."""
        root = Path(__file__).resolve().parents[4]
        harness = root / "scripts/ci/run_release_container_e2e.sh"
        for backend, expected in (("cpu", "CPU"), ("cuda", "(?=.*CUDA)(?!.*ROCm).*"), ("rocm", "(?=.*ROCm)(?!.*CUDA).*"), ("hybrid", ".*CUDA.*ROCm.*")):
            result = subprocess.run(
                [str(harness), "--variant", backend, "--image", "unused:test-image", "--dry-run"],
                check=True, capture_output=True, text=True)
            command = shlex.split(result.stdout)
            self.assertEqual(command[0], "python3")
            self.assertTrue(command[1].endswith("run_model_parity_e2e.py"))
            self.assertEqual(command[command.index("--backend") + 1], expected)
            self.assertNotIn("--suite", command)

    def test_release_backend_partition_includes_cpu_tiers_without_duplicates(self) -> None:
        """GPU+CPU tags belong to the GPU image; mixed GPU tags require both vendors."""
        root = Path(__file__).resolve().parents[4]
        harness = root / "scripts/ci/run_release_container_e2e.sh"
        selected = {}
        for backend in ("cuda", "rocm", "hybrid"):
            result = subprocess.run(
                [str(harness), "--variant", backend, "--image", "unused:image", "--dry-run"],
                check=True, capture_output=True, text=True)
            command = shlex.split(result.stdout)
            pattern = command[command.index("--backend") + 1]
            selected[backend] = {signature for signature in
                ("CPU", "CUDA", "ROCm", "CPU+CUDA", "CPU+ROCm", "CUDA+ROCm", "CPU+CUDA+ROCm")
                if re.fullmatch(pattern, signature)}
        self.assertEqual(selected["cuda"], {"CUDA", "CPU+CUDA"})
        self.assertEqual(selected["rocm"], {"ROCm", "CPU+ROCm"})
        self.assertEqual(selected["hybrid"], {"CUDA+ROCm", "CPU+CUDA+ROCm"})

    def test_canonical_runner_does_not_expand_a_second_configuration_matrix(self) -> None:
        """The runner transports typed arguments and pins the full helper."""
        root = Path(__file__).resolve().parents[4]
        driver = (root / "scripts/ci/run_model_parity_e2e.py").read_text()
        inventory = (root / "scripts/ci/model_parity_inventory.py").read_text()
        self.assertIn("discover_inventory(args, InventoryScope.E2E)", driver)
        self.assertIn("parity.discover_campaigns(", inventory)
        self.assertIn('record["e2e"]["server_args"]', driver)
        self.assertIn('"LLAMINAR_E2E_LONG_CONTEXT_TIER": "full"', driver)
        self.assertNotIn("itertools.product", driver)
        self.assertNotIn("itertools.product", inventory)
        self.assertNotIn("Qwen3.6-", driver)

    def test_stochastic_probe_requires_device_resident_outcome_evidence(
        self,
    ) -> None:
        """The server gate rejects labels that do not execute stochastic GPU MTP."""

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        for marker in (
            'features.mtp_verify_mode != "speculative-sampling"',
            'features.mtp_depth_policy != "dynamic"',
            'record.get("name") == "stochastic_accept_tests"',
            'get("device_resident") == "true"',
            '"stochastic_verify_request_batch_outcomes"',
            '"FAIL: stochastic GPU MTP entered the retired request-batched "',
            'get("sampling_mode") == "stochastic"',
            '"hosted_captured_transactions_with_ticket_only_dispatch"',
            'validate_host_scheduled_mtp_device_generation_policy',
            '"device_generation_terminal_compact_outcome_reductions"',
            '"captured_stochastic_compact_outcome"',
            '"stochastic_serial_equivalent_host_verifier_rows"',
            '"depth_policy_windows"',
        ):
            self.assertIn(marker, harness)

        runner = (
            REPO_ROOT / "src/v2/execution/runner/OrchestrationRunnerMTPHelpers.cpp"
        ).read_text(encoding="utf-8")
        terminal_ledger_start = runner.index(
            "GenerationResult OrchestrationRunner::completeDeviceResidentGeneration"
        )
        terminal_ledger_end = runner.index(
            "std::optional<std::string> OrchestrationRunner::verifyCommittedPrefixReplay",
            terminal_ledger_start,
        )
        terminal_ledger = runner[terminal_ledger_start:terminal_ledger_end]
        for marker in (
            "DeviceGenerationSamplingMode::Stochastic",
            '"device_resident",',
            '"true"',
            '"grouped_decode_equivalent_stochastic"',
            '"device_resident_generation_terminal_ledger"',
            '"stochastic_accept_tests"',
            "stochastic_tags",
        ):
            self.assertIn(marker, terminal_ledger)

    def test_stochastic_probe_can_complete_a_dynamic_depth_window(self) -> None:
        """The HTTP workload must outlive the four-sample controller window."""

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        probe_start = harness.index("run_stochastic_mtp_probe()")
        probe_end = harness.index("run_prefill_graph_probe()", probe_start)
        probe = harness[probe_start:probe_end]

        self.assertIn(
            "LLAMINAR_E2E_STOCHASTIC_MTP_PROBE_MAX_TOKENS:-64",
            probe,
        )
        self.assertIn(
            "LLAMINAR_E2E_STOCHASTIC_MTP_PROBE_REPETITIONS:-1",
            probe,
        )
        self.assertIn("at least sixty-four lowercase", probe)
        self.assertIn("English words", probe)
        self.assertIn(
            '"$messages_json" "$probe_max_tokens" '
            '"false" "false" "stochastic" "12345"',
            probe,
        )
        self.assertIn('printf -v probe_marker "trial%02d"', probe)
        self.assertIn("probe_iteration <= probe_repetitions", probe)
        self.assertIn("common_prefix_chars", probe)
        self.assertIn('"sha256"', probe)

    def test_stochastic_http_probe_runs_only_after_health_publication(
        self,
    ) -> None:
        """HTTP inference must not race model loading and health publication."""

        harness = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text(
            encoding="utf-8"
        )
        runner_start = harness.index("run_backend_tests()")
        runner_end = harness.index("# ─── Run Test Suites", runner_start)
        runner = harness[runner_start:runner_end]

        health_wait = runner.index(
            'if ! wait_for_health "$port" "$server_handle"; then'
        )
        health_pass = runner.index(
            'pass "[${tag}] Server started"',
            health_wait,
        )
        stochastic_probe = runner.index(
            'run_stochastic_mtp_probe "$tag" "$port"',
            health_pass,
        )
        self.assertLess(health_wait, health_pass)
        self.assertLess(health_pass, stochastic_probe)


    def test_homogeneous_full_graph_passes(self) -> None:
        records = [
            counter(
                "decode_graph_phase",
                tags={"context": "main_decode", "phase": "capture"},
            ),
            counter(
                "decode_graph_phase",
                tags={"context": "main_decode", "phase": "replay"},
            ),
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=17.0,
                tags={
                    "context": "main_decode",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'rocm'}),
        )
        self.assertIsNone(result.error)
        self.assertTrue(result.has_full_graph_plan)
        self.assertTrue(result.has_nonempty_full_graph_executable)
        self.assertFalse(result.has_segmented_execution)
        self.assertTrue(result.prefill_lifecycle_complete)
        self.assertEqual(result.missing_prefill_phases, ())
        self.assertEqual(result.incomplete_contexts, ())

    def test_full_tier_gpu_requires_complete_prefill_lifecycle(self) -> None:
        """Decode capture cannot mask a prefill executable stuck before replay."""

        records = [
            counter(
                "decode_graph_phase",
                tags={"context": "main_decode", "phase": "capture"},
            ),
            counter(
                "decode_graph_phase",
                tags={"context": "main_decode", "phase": "replay"},
            ),
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=17.0,
                tags={
                    "context": "main_decode",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
            counter(
                "prefill_graph_phase",
                tags={"capture_phase": "capture"},
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
            require_prefill_lifecycle=True,
        )
        self.assertIn("missing phases: replay", result.error or "")
        self.assertFalse(result.prefill_lifecycle_complete)
        self.assertEqual(result.missing_prefill_phases, ("replay",))

    def test_full_tier_gpu_accepts_complete_prefill_lifecycle(self) -> None:
        """Capture and replay evidence closes the prefill contract without eager work."""

        records = [
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=17.0,
                tags={
                    "context": "main_decode",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
        ]
        records.extend(
            counter(
                "prefill_graph_phase",
                tags={"capture_phase": phase},
            )
            for phase in ("capture", "replay")
        )
        result = validate_graph_capture_policy(
            records,
            frozenset({'rocm'}),
            require_prefill_lifecycle=True,
        )
        self.assertIsNone(result.error)
        self.assertTrue(result.prefill_lifecycle_complete)
        self.assertEqual(result.missing_prefill_phases, ())

    def test_setup_materialized_prefill_requires_same_bucket_and_no_eager_warmup(self) -> None:
        records = [counter("full_graph_plan_graphs", tags={"type": "capturable"}),
                   counter("full_graph_capture_executable_nodes", value=17, tags={
                       "context": "main_decode", "source": "full_graph_capture", "type": "captured_executable"}),
                   counter("prefill_graph_phase", tags={"bucket_seq_len": "256", "cache_phase": "ready",
                       "capture_phase": "materialized_without_launch"}),
                   counter("prefill_graph_phase", tags={"bucket_seq_len": "256", "capture_phase": "replay"})]
        for backend in ("cuda", "rocm"):
            self.assertIsNone(validate_graph_capture_policy(records, frozenset({backend.split(":")[0]}), require_prefill_lifecycle=True).error)
        records[-1]["tags"]["bucket_seq_len"] = "512"
        self.assertIn("capture", validate_graph_capture_policy(records, frozenset({'cuda'}), require_prefill_lifecycle=True).missing_prefill_phases)
        records[-1]["tags"]["bucket_seq_len"] = "256"
        records.append(counter("prefill_graph_phase", tags={"capture_phase": "warmup"}))
        self.assertIn("retired eager warmup", validate_graph_capture_policy(records, frozenset({'cuda'}), require_prefill_lifecycle=True).error)

    def test_native_setup_shapes_are_not_inference_invocations(self) -> None:
        """Unused materializations never demand synthetic inference to certify."""
        for device in ("cuda:0", "rocm:0"):
            rows = [
                counter("decode_graph_phase", value=2, device=device,
                        tags={"context": "condition_batch", "phase": "capture"}),
                dict(counter("full_graph_capture_executable_nodes", value=2859, device=device,
                             tags={"context": "condition_batch", "source": "full_graph_capture",
                                   "type": "materialized_unlaunched_executable"}), count=2),
            ]
            self.assertEqual(_incomplete_graph_contexts(rows), ())
            # Actual repeated execution is still required to produce replay.
            rows.append(counter("decode_capture_policy", value=2, device=device,
                                tags={"context": "condition_batch"}))
            self.assertIn("missing replay", str(_incomplete_graph_contexts(rows)))
            rows[-1]["value"] = 1
            self.assertIn("missing launch", str(_incomplete_graph_contexts(rows)))
            rows.append(counter("decode_graph_phase", device=device,
                                tags={"context": "condition_batch", "phase": "replay"}))
            self.assertEqual(_incomplete_graph_contexts(rows), ())

    def test_materialized_only_family_passes_full_policy_only_with_matching_launch(self) -> None:
        """Exercise the public validator, not only its inner lifecycle helper."""
        for device in ("cuda:0", "rocm:0"):
            rows = [counter("full_graph_plan_graphs", tags={"type": "capturable"}),
                    dict(counter("full_graph_capture_executable_nodes", value=1175, device=device,
                            tags={"context": "main_decode", "source": "full_graph_capture",
                                  "type": "materialized_unlaunched_executable"}), count=1),
                    counter("decode_graph_phase", device=device,
                            tags={"context": "main_decode", "phase": "capture"}),
                    counter("decode_capture_policy", value=1532, device=device,
                            tags={"context": "main_decode"}),
                    counter("decode_graph_phase", value=1532, device=device,
                            tags={"context": "main_decode", "phase": "replay"})]
            self.assertIsNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error)
            self.assertIn("missing launch", validate_graph_capture_policy(rows[:-1], frozenset({device.split(":")[0]})).error)
            for field, bad in (("context", "unrelated"), ("type", "captured_child_template"),
                               ("source", "segmented_graph_capture")):
                changed = copy.deepcopy(rows)
                changed[1]["tags"][field] = bad
                self.assertIsNotNone(validate_graph_capture_policy(changed, frozenset({device.split(":")[0]})).error)
            changed = copy.deepcopy(rows)
            changed[1]["value"] = 0
            self.assertIsNotNone(validate_graph_capture_policy(changed, frozenset({device.split(":")[0]})).error)
            changed = copy.deepcopy(rows)
            changed[1]["domain"] = "unrelated"
            self.assertIsNotNone(validate_graph_capture_policy(changed, frozenset({device.split(":")[0]})).error)

    def test_native_materialization_count_cannot_mask_another_owner_or_launch(self) -> None:
        """Rank/context identity and exact counts prevent over-crediting setup."""
        rows = [dict(counter("decode_graph_phase", value=4, device="rocm:0",
                             tags={"context": "condition_batch", "phase": "capture"}), rank=1),
                dict(counter("full_graph_capture_executable_nodes", value=1024, device="rocm:0",
                             tags={"context": "condition_batch", "source": "full_graph_capture",
                                   "type": "materialized_unlaunched_executable"}), count=2, rank=1)]
        self.assertIn("missing replay", str(_incomplete_graph_contexts(rows)))
        rows[0]["value"] = 2
        self.assertEqual(_incomplete_graph_contexts(rows), ())
        rows[1]["rank"] = 0
        self.assertIn("context-matched", str(_incomplete_graph_contexts(rows)))
        rows[1]["rank"] = 1
        rows[1]["tags"]["context"] = "unrelated"
        self.assertIn("context-matched", str(_incomplete_graph_contexts(rows)))

    def test_verifier_replay_requires_its_own_setup_materialized_executable(self) -> None:
        records = [counter("full_graph_plan_graphs", tags={"type": "capturable"}),
                   counter("full_graph_capture_executable_nodes", value=17, tags={
                       "context": "helper", "source": "full_graph_capture", "type": "captured_executable"}),
                   counter("full_graph_capture_executable_nodes", value=31, tags={
                       "context": "main_verifier", "source": "full_graph_capture", "type": "materialized_unlaunched_executable"}),
                   counter("decode_graph_phase", value=10, tags={"context": "main_verifier", "phase": "replay"})]
        self.assertIsNone(validate_graph_capture_policy(records, frozenset({'rocm'})).error)
        records[2]["tags"]["context"] = "main_decode"
        self.assertIn("main_verifier", validate_graph_capture_policy(records, frozenset({'rocm'})).error)

    def test_materialized_decode_family_satisfies_strict_replay_without_executed_capture(self) -> None:
        """q547 setup captures no arithmetic; exact family launch proves its reuse."""
        for device in ("cuda:1", "rocm:1"):
            rows = [counter("full_graph_plan_graphs", device=device, tags={"type": "capturable"}),
                    counter("full_graph_capture_executable_nodes", value=3463, device=device, tags={
                        "context": "main_verifier", "source": "full_graph_capture",
                        "type": "materialized_unlaunched_executable", "executable_family": "251"}),
                    counter("full_graph_replay_calls", device=device, tags={
                        "context": "main_verifier", "type": "capturable", "decode": "true",
                        "executable_family": "251"}),
                    counter("decode_graph_phase", device=device, tags={
                        "context": "main_verifier", "phase": "replay"})]
            rows = [dict(row, rank=0) for row in rows]
            kinds = frozenset({device.split(":")[0]})
            def validate(candidate):
                return validate_graph_capture_policy(candidate, kinds,
                    decode_requirement=DecodeGraphRequirement.REPLAY).error
            with self.subTest(device=device):
                self.assertIsNone(validate(rows))
                for missing in (1, 2, 3):
                    with self.subTest(missing=missing):
                        self.assertIsNotNone(validate(rows[:missing] + rows[missing+1:]))
                for target, field, value in ((1, "value", 0), (2, "value", 0),
                                              (1, "rank", 1), (2, "device", "rocm:99")):
                    changed = copy.deepcopy(rows); changed[target][field] = value
                    self.assertIsNotNone(validate(changed))
                for target, field, value in ((1, "context", "main_decode"),
                        (1, "executable_family", "250"), (2, "executable_family", "252"),
                        (1, "executable_family", ""), (1, "executable_family", "0"),
                        (1, "source", "unbound"), (1, "type", "graph_only_child")):
                    changed = copy.deepcopy(rows); changed[target]["tags"][field] = value
                    self.assertIsNotNone(validate(changed))

    def test_helper_executable_cannot_mask_legacy_verifier_warmup(self) -> None:
        """Context attribution must expose a verifier using retired eager warmup."""

        records = [
            counter(
                "decode_graph_phase",
                value=8.0,
                tags={"context": "main_verifier", "phase": "warmup"},
            ),
            counter(
                "decode_graph_phase",
                tags={"context": "mtp_helper", "phase": "capture"},
            ),
            counter(
                "decode_graph_phase",
                tags={"context": "mtp_helper", "phase": "replay"},
            ),
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=11.0,
                tags={
                    "context": "mtp_helper",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
        )
        self.assertIn("main_verifier", result.error or "")
        self.assertEqual(len(result.incomplete_contexts), 1)

    def test_transaction_zero_requires_context_matched_capture(self) -> None:
        """Transaction-zero capture must own its matching executable."""

        records = [
            counter(
                "decode_graph_phase",
                tags={"context": "main_decode", "phase": "capture"},
            ),
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=5.0,
                tags={
                    "context": "unrelated",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
        ]
        result = validate_graph_capture_policy(records, frozenset({'rocm'}))
        self.assertIn("context-matched executable", result.error or "")

    def test_repeated_mtp_sidecar_rebuilds_fail(self) -> None:
        """A sliding source pointer must not masquerade as graph progress."""

        records = [
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=17.0,
                tags={
                    "context": "mtp_shifted_prefill",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                value=32.0,
                domain="mtp",
                tags={
                    "context": "mtp_shifted_prefill",
                    "path": "plain_after_build",
                    "seq_len": "3",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                value=64.0,
                domain="mtp",
                tags={
                    "context": "mtp_shifted_prefill",
                    "path": "full_graph",
                    "seq_len": "3",
                },
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
        )
        self.assertIn("rebuilt graph 32 times", result.error or "")
        self.assertEqual(len(result.incomplete_contexts), 1)

    def test_mtp_sidecar_allows_one_build_before_full_graph_replay(self) -> None:
        """One ordinary build is the capture lifecycle, not a fallback."""

        records = [
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=17.0,
                tags={
                    "context": "mtp_shifted_prefill",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                domain="mtp",
                tags={
                    "context": "mtp_shifted_prefill",
                    "path": "plain_after_build",
                    "seq_len": "3",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                value=2.0,
                domain="mtp",
                tags={
                    "context": "mtp_shifted_prefill",
                    "path": "plain",
                    "seq_len": "3",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                value=64.0,
                domain="mtp",
                tags={
                    "context": "mtp_shifted_prefill",
                    "path": "full_graph",
                    "seq_len": "3",
                },
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.incomplete_contexts, ())

    def test_mtp_sidecar_groups_logical_aliases_by_physical_graph(self) -> None:
        """Logical callers cannot conceal duplicate physical graph builds."""

        records = [
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=17.0,
                tags={
                    "context": "mtp_decode_sidecar",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                domain="mtp",
                tags={
                    "context": "mtp_decode_sidecar_chain_device_token",
                    "graph_context": "mtp_decode_sidecar",
                    "path": "plain_after_build",
                    "seq_len": "1",
                },
            ),
            counter(
                "sidecar_graph_capture_path",
                domain="mtp",
                tags={
                    "context": "mtp_decode_sidecar_resident_logical_state",
                    "graph_context": "mtp_decode_sidecar",
                    "path": "plain_after_build",
                    "seq_len": "1",
                },
            ),
        ]
        result = validate_graph_capture_policy(records, frozenset({'cuda'}))
        self.assertIn("rebuilt graph 2 times", result.error or "")
        self.assertEqual(
            result.incomplete_contexts,
            (
                "unknown:mtp_decode_sidecar[seq_len=1] "
                "(rebuilt graph 2 times for one stable shape)",
            ),
        )

    def test_full_graph_plan_without_instantiated_nodes_fails(self) -> None:
        records = [
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
        )
        self.assertIn(
            "non-empty instantiated GPU graph executable",
            result.error or "",
        )

    def test_homogeneous_segmented_plan_fails_even_with_collectives(self) -> None:
        records = [
            counter(
                "decode_capture_policy",
                tags={"has_collectives": "true"},
            ),
            counter(
                "segmented_plan_segments",
                tags={"type": "capturable"},
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
        )
        self.assertIn("forbidden for a homogeneous", result.error or "")

    def test_homogeneous_segmented_policy_tag_fails_without_plan_records(
        self,
    ) -> None:
        """Policy admission itself must fail closed if plan telemetry is absent."""

        records = [
            counter(
                "decode_capture_policy",
                tags={
                    "has_collectives": "true",
                    "heterogeneous_segmented": "true",
                    "replay_plan_policy": (
                        "allow_heterogeneous_boundary_segmentation"
                    ),
                },
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'rocm'}),
        )
        self.assertTrue(result.has_segmented_execution)
        self.assertIn("forbidden for a homogeneous", result.error or "")

    def test_homogeneous_full_graph_policy_tags_remain_admissible(self) -> None:
        records = [
            counter(
                "decode_capture_policy",
                tags={
                    "has_collectives": "true",
                    "heterogeneous_segmented": "false",
                    "replay_plan_policy": "require_full_graph",
                },
            ),
            counter(
                "full_graph_plan_graphs",
                tags={"type": "capturable"},
            ),
            counter(
                "full_graph_capture_executable_nodes",
                value=9.0,
                tags={
                    "context": "main_verifier",
                    "source": "full_graph_capture",
                    "type": "captured_executable",
                },
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda'}),
        )
        self.assertIsNone(result.error)
        self.assertFalse(result.has_segmented_execution)

    def test_heterogeneous_segmentation_requires_collective_evidence(self) -> None:
        records = [
            counter(
                "graph_replay_plan_segments",
                domain="stage_gpu",
                tags={"source": "segmented_graph_capture"},
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda', 'rocm'}),
        )
        self.assertIn("runtime-proven collective", result.error or "")

    @staticmethod
    def pipeline_boundary_records(device: str = "cuda:0") -> list[dict]:
        """One captured GPU child plus one CPU child in a frozen rank-local PP plan."""
        geometry = {"total_segments": "2", "native_segments": "1", "host_segments": "1",
                    "heterogeneous_segmented": "true", "scope": "pipeline_coordinator",
                    "boundary_authority": "rank_pipeline_graph_plan"}
        rows = [counter("segmented_plan_segments", value=2, device="pipeline_coordinator", tags=geometry),
                counter("segmented_graph_capture_segments", device="pipeline_coordinator", tags=geometry)]
        for row in rows:
            row["phase"] = "setup"
        for phase in ("prefill", "decode"):
            rows.append(dict(counter("segmented_replay_segments", value=2, device="pipeline_coordinator",
                                     tags={"segments_per_transaction": "2", "transactions": "1",
                                           "heterogeneous_segmented": "true",
                                           "boundary_authority": "rank_pipeline_graph_plan"}), phase=phase))
        rows += [counter("full_graph_plan_graphs", device=device, tags={"type": "capturable"}),
                 counter("full_graph_capture_executable_nodes", value=17, device=device,
                         tags={"context": "main_decode", "source": "full_graph_capture", "type": "captured_executable"}),
                 counter("decode_graph_phase", device=device, tags={"context": "main_decode", "phase": "capture"}),
                 counter("decode_graph_phase", device=device, tags={"context": "main_decode", "phase": "replay"})]
        return [dict(row, rank=0) for row in rows]

    def test_pipeline_boundary_preserves_full_native_child_proof(self) -> None:
        """PP coordination is not an in-child collective on either GPU vendor."""
        for device in ("cuda:0", "rocm:0"):
            rows = self.pipeline_boundary_records(device)
            result = validate_graph_capture_policy(rows, frozenset({device.split(":")[0], "cpu"}))
            self.assertIsNone(result.error)
            self.assertTrue(result.has_pipeline_boundary_evidence)
            self.assertFalse(result.has_collective_evidence)
            without_executable = [r for r in rows if r["name"] != "full_graph_capture_executable_nodes"]
            self.assertIsNotNone(validate_graph_capture_policy(without_executable, frozenset({device.split(":")[0], "cpu"})).error)
            self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error)

    def test_pipeline_boundary_rejects_incomplete_or_cross_rank_evidence(self) -> None:
        """A policy tag or a neighboring rank cannot certify missing PP work."""
        mutations = (
            lambda r: r.pop(0),
            lambda r: r.pop(1),
            lambda r: r.pop(2),
            lambda r: r.pop(3),
            lambda r: r[1].update(rank=1),
            lambda r: r[1].update(value=2),
            lambda r: r[3].update(value=1),
            lambda r: r[3]["tags"].update(segments_per_transaction="3"),
            lambda r: r[0]["tags"].update(total_segments="wrong"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                rows = copy.deepcopy(self.pipeline_boundary_records())
                mutate(rows)
                # Even a nested TP child's valid collective cannot hide an
                # incomplete outer pipeline lifecycle.
                rows.append(counter("decode_capture_policy", tags={"has_collectives": "true"}))
                self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'cpu'})).error)

    @classmethod
    def overlay_boundary_records(cls, device: str = "cuda:0", rank: int = 0,
                                 native: int = 1, host: int = 1,
                                 generation_phase: str = "decode") -> list[dict]:
        """Reduce a real sparse-overlay server artifact without fabricating TP.

        The coordinator emits one frozen rank plan, bounded retirement families
        and one complete owner sequence. GPU parents separately prove physical
        capture and launches.
        Exercise CPU/GPU and mixed-vendor GPU boundaries using the same schema.
        """
        total = native + host
        identity = {"authority": "typed_overlay_transaction_plan",
                    "scope": "cross_rank_expert_overlay"}
        geometry = identity | {"continuation_rank": str(rank), "graph_family_generation": "1",
                               "follower_segments": str(total - 1), "native_segments": str(native),
                               "eager_host_segments": str(host), "native_participants": str(native)}
        rows = [dict(counter("segmented_plan_segments", value=total, device="continuation_rank",
                             tags=dict(geometry)), rank=rank, phase="setup"),
                dict(counter("segmented_graph_capture_segments", value=native, device="continuation_rank",
                             tags=dict(geometry)), rank=rank, phase="setup")]
        for command, phase in enumerate(("prefill", generation_phase), 1):
            groups = 3 if phase == "mtp" else 1
            rows.append(dict(counter("segmented_replay_segments", value=total * groups,
                device="continuation_rank", tags=identity | {
                    "draft_depth": "2" if phase == "mtp" else "0",
                    "graph_groups": str(groups), "plan_segments": str(total),
                    "terminal": "sparse_return_retired"}), count=1, rank=rank, phase=phase,
                    sequence_word_count=2, sequence_digest_lo=11, sequence_digest_hi=29,
                    sequence_minimum_words=[command, command], sequence_maximum_words=[command, command]))
        rows.append(dict(counter("segmented_retirement_sequence", value=2,
            device="continuation_rank", tags=identity | {"terminal": "sparse_return_retired"}),
            count=2, rank=rank, phase="inference", sequence_word_count=4,
            sequence_digest_lo=31, sequence_digest_hi=47,
            sequence_minimum_words=[1, 1], sequence_maximum_words=[2, 2]))
        for offset in range(native):
            participant = device if offset == 0 else ("rocm:0" if device == "cuda:0" else "cuda:0")
            child = cls.retained_parent_records(participant, rank + offset)
            for row in child:
                row["tags"]["has_collectives"] = "false"
            rows.extend(child)
        return copy.deepcopy(rows)

    def test_overlay_boundary_accepts_retired_sparse_transactions_without_child_tp(self) -> None:
        """Both vendors, shifted continuation ranks, and two/three tiers work."""
        for device in ("cuda:0", "rocm:0"):
            for rank in (0, 1):
                for native, host in ((1, 1), (2, 0), (2, 1)):
                    for phase in ("decode", "mtp"):
                        with self.subTest(device=device, rank=rank, native=native, host=host, phase=phase):
                            rows = self.overlay_boundary_records(device, rank, native, host, phase)
                            result = validate_graph_capture_policy(
                                rows, frozenset({device.split(":")[0], "cpu"} if host else {"cuda", "rocm"}), decode_requirement=DecodeGraphRequirement.REPLAY)
                            self.assertIsNone(result.error)
                            self.assertTrue(result.has_overlay_boundary_evidence)
                            self.assertFalse(result.has_collective_evidence)
                            self.assertFalse(result.has_pipeline_boundary_evidence)

    def test_overlay_boundary_rejects_missing_malformed_and_foreign_evidence(self) -> None:
        """Plan, physical preparation and retirement cannot borrow other owners."""
        mutations = (
            lambda r: r.pop(0), lambda r: r.pop(1), lambda r: r.pop(2), lambda r: r.pop(3),
            lambda r: r[1].update(rank=9), lambda r: r[3].update(rank=9),
            lambda r: r[0]["tags"].update(continuation_rank="9"),
            lambda r: r[1]["tags"].update(graph_family_generation="2"),
            lambda r: r[0]["tags"].update(graph_family_generation="0"),
            lambda r: r[0]["tags"].update(native_participants="0"),
            lambda r: r[0]["tags"].update(eager_host_segments="-1"),
            lambda r: r[0]["tags"].update(follower_segments="invalid"),
            lambda r: r[0].update(count=2), lambda r: r[1].update(value=0),
            lambda r: r[3].update(value=1), lambda r: r[3].update(value=float("nan")),
            lambda r: r[3]["tags"].update(terminal="submitted"),
            lambda r: r[3]["tags"].update(plan_segments="3"),
            lambda r: r[3]["tags"].update(command="0"),
            lambda r: r[3]["tags"].update(sequence="1"),
            lambda r: r[3]["tags"].update(sequence="0"),
            lambda r: r[3].pop("sequence_minimum_words"),
            lambda r: r[3].update(count=2, value=4),
            lambda r: r[3]["tags"].update(graph_groups="0"),
            lambda r: r[3]["tags"].update(draft_depth="2"),
            lambda r: r[3]["tags"].update(scope="unrelated"),
            lambda r: r.pop(4), lambda r: r.append(copy.deepcopy(r[4])),
            lambda r: r[4].update(value=1), lambda r: r[4].update(phase="decode"),
            lambda r: r[4].update(sequence_word_count=2),
            lambda r: r[4].update(sequence_maximum_words=[2, 3]),
            lambda r: r[3].update(sequence_minimum_words=[2, 0]),
            lambda r: r[3].update(sequence_minimum_words=[True, 2]),
            lambda r: r[3].update(sequence_maximum_words=[2, 1 << 64]),
            lambda r: r[3].update(sequence_digest_lo="11"),
            lambda r: r[3].pop("sequence_digest_hi"),
            lambda r: r[3].update(sequence_minimum_words=[1, 1], sequence_maximum_words=[1, 1]),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                rows = self.overlay_boundary_records()
                mutate(rows)
                # A child's TP counter must not hide a broken outer boundary.
                rows.append(counter("decode_capture_policy", tags={"has_collectives": "true"}))
                self.assertIn("Incomplete ExpertOverlay", validate_graph_capture_policy(
                    rows, frozenset({'cuda', 'cpu'})).error or "")

    def test_overlay_boundary_distinguishes_many_sequences_in_one_command(self) -> None:
        """Four-row prefill and ticketed MTP retire sequences, not commands.

        Fifty-four returns aggregate into one bounded family while the complete
        owner span retains every retired sequence. Duplicating an aggregate or
        multiplying a count without its identity witness still fails.
        """
        for device in ("cuda:0", "rocm:0"):
            for phase in ("prefill", "decode", "mtp"):
                with self.subTest(device=device, phase=phase):
                    rows = self.overlay_boundary_records(
                        device, generation_phase="mtp" if phase == "mtp" else "decode")
                    original = rows[2 if phase == "prefill" else 3]
                    original.update(count=54, value=original["value"] * 54,
                                    sequence_word_count=108)
                    original["sequence_maximum_words"][1] = 55
                    rows[4].update(count=55, value=55, sequence_word_count=110,
                                   sequence_maximum_words=[2, 55])
                    self.assertIsNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0], "cpu"})).error)
                    # The collector emits only one aggregate per stable family.
                    duplicate = copy.deepcopy(original)
                    duplicate["tags"]["command"] = "99"
                    rows.append(duplicate)
                    self.assertIn("Incomplete ExpertOverlay", validate_graph_capture_policy(
                        rows, frozenset({device.split(":")[0], "cpu"})).error or "")

    def test_overlay_retirement_preserves_exact_large_ids_across_measurement_reset(self) -> None:
        """A reset may start mid-lifetime; uint64 IDs never pass through floats."""
        rows = self.overlay_boundary_records()
        offset = (1 << 54) + 3
        for row in rows[2:5]:
            for key in ("sequence_minimum_words", "sequence_maximum_words"):
                row[key] = [word + offset for word in row[key]]
        self.assertIsNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'cpu'})).error)
        rows[4]["sequence_maximum_words"][1] += 1
        self.assertIn("Incomplete ExpertOverlay", validate_graph_capture_policy(
            rows, frozenset({'cuda', 'cpu'})).error or "")

    def test_overlay_boundary_keeps_native_executable_and_topology_obligations(self) -> None:
        """A retired command cannot certify missing GPU execution or eager work."""
        for device in ("cuda:0", "rocm:0"):
            rows = self.overlay_boundary_records(device)
            self.assertIn("homogeneous", validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error or "")
            for missing in ("retained_parent_executable_nodes", "retained_parent_transaction_zero_launches",
                            "retained_parent_replays"):
                with self.subTest(device=device, missing=missing):
                    incomplete = [row for row in rows if row["name"] != missing]
                    self.assertIn("lifecycle", validate_graph_capture_policy(
                        incomplete, frozenset({device.split(":")[0], "cpu"})).error or "")
            rows.append(dict(counter("decode_graph_phase", device=device,
                tags={"context": "main_verifier", "phase": "warmup"}), rank=0))
            self.assertIn("eager warmup", validate_graph_capture_policy(
                rows, frozenset({device.split(":")[0], "cpu"})).error or "")

    @classmethod
    def local_ticket_boundary_records(cls, device: str = "cuda:0", rank: int = 0) -> list[dict]:
        """A rank-local CPU service retires alongside one captured GPU parent.

        Physical lowering combines many logical CPU cutpoints into one service
        program. Do not require a fake cross-rank coordinator or TP collective.
        The executor publishes the same sealed geometry on nodes and successful
        initial/repeat submissions, after joining the CPU service worker.
        """
        rows = cls.retained_parent_records(device, rank)
        for row in rows:
            row["tags"]["context"] = "main_decode"
            if row["name"] == "decode_capture_policy":
                row["tags"]["has_collectives"] = "false"
            if row["name"] in {"retained_parent_executable_nodes",
                               "retained_parent_transaction_zero_launches", "retained_parent_replays"}:
                row["tags"].update(boundary_authority="concurrent_ticket_service", ticket_service_units="1")
                row["count"] = 3 if row["name"] == "retained_parent_replays" else 1
        return rows

    def test_rank_local_overlay_boundary_uses_completed_ticket_service(self) -> None:
        """CUDA/CPU and ROCm/CPU need no cross-rank transaction coordinator."""
        for device in ("cuda:0", "rocm:0"):
            for rank in (0, 1):
                with self.subTest(device=device, rank=rank):
                    result = validate_graph_capture_policy(self.local_ticket_boundary_records(device, rank),
                        frozenset({device.split(":")[0], "cpu"}), decode_requirement=DecodeGraphRequirement.REPLAY)
                    self.assertIsNone(result.error)
                    self.assertTrue(result.has_overlay_boundary_evidence)
                    self.assertFalse(result.has_collective_evidence)
                    self.assertFalse(result.has_pipeline_boundary_evidence)

    def test_rank_local_overlay_boundary_rejects_missing_or_borrowed_retirement(self) -> None:
        """Neither a flag, a sibling, nor unrelated TP can certify this boundary."""
        mutations = (
            lambda r: r.pop(2), lambda r: r.pop(4), lambda r: r.pop(5),
            lambda r: r[2].update(rank=9), lambda r: r[4].update(device="rocm:7"),
            lambda r: r[5]["tags"].update(context="unrelated_helper"),
            lambda r: r[4]["tags"].update(child_units="48"),
            lambda r: r[4]["tags"].update(ticket_service_units="2"),
            lambda r: r[2]["tags"].update(ticket_service_units="0"),
            lambda r: r[4]["tags"].pop("boundary_authority"),
            lambda r: r[4].update(count=2), lambda r: r[4].update(value=0),
            lambda r: r[4].update(value=float("nan")),
            lambda r: r[2].update(domain="unrelated"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                rows = self.local_ticket_boundary_records()
                mutate(rows)
                rows.append(counter("decode_capture_policy", tags={"has_collectives": "true"}))
                self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'cpu'})).error)

    def test_rank_local_ticket_boundary_never_permits_homogeneous_segmentation(self) -> None:
        """Even valid CPU-service records cannot change the requested topology."""
        for device in ("cuda:0", "rocm:0"):
            self.assertIn("homogeneous", validate_graph_capture_policy(
                self.local_ticket_boundary_records(device), frozenset({device.split(":")[0]})).error or "")

    def test_mtp_first_launch_must_publish_its_own_ticket_inventory(self) -> None:
        """Setup and replay cannot lend service evidence to an incomplete first launch.

        MTP can capture and submit on first use, unlike setup-only prefill. The
        controller and executor must export the same inventory for both paths.
        Keep a valid ordinary family alongside MTP so it cannot mask the defect.
        """
        for device in ("cuda:0", "rocm:0"):
            for context in ("main_verifier", "mtp_decode_sidecar_device_target_token_live_position"):
                for missing in ("ticket_service_units", "boundary_authority", "child_units"):
                    with self.subTest(device=device, context=context, missing=missing):
                        ordinary = self.local_ticket_boundary_records(device)
                        mtp = copy.deepcopy(ordinary)
                        for row in mtp:
                            row["tags"]["context"] = context
                        self.assertIsNone(validate_graph_capture_policy(
                            ordinary + mtp, frozenset({device.split(":")[0], "cpu"})).error)
                        for row in mtp:
                            if row["name"] == "retained_parent_transaction_zero_launches":
                                del row["tags"][missing]
                        self.assertIn("Incomplete ExpertOverlay graph boundary",
                            validate_graph_capture_policy(
                                ordinary + mtp, frozenset({device.split(":")[0], "cpu"})).error or "")

    def test_decode_replay_gate_uses_native_family_and_not_prefill_or_sidecar(self) -> None:
        """One graph policy owns replay validation for every executable family."""
        for device in ("cuda:0", "rocm:0"):
            for family in ("full", "retained", "segmented"):
                with self.subTest(device=device, family=family):
                    if family == "retained":
                        rows = self.overlay_boundary_records(device)
                    elif family == "segmented":
                        rows = self.segmented_executable_records(device)
                    else:
                        rows = self.pipeline_boundary_records(device)
                    self.assertIsNone(validate_graph_capture_policy(
                        rows, frozenset({device.split(":")[0], "cpu"}), decode_requirement=DecodeGraphRequirement.REPLAY).error)
                    for context in ("prefill_bucket", "mtp_decode_sidecar"):
                        unrelated = copy.deepcopy(rows)
                        for row in unrelated:
                            if "context" in row["tags"]:
                                row["tags"]["context"] = context
                        self.assertIn("no context-matched decode", validate_graph_capture_policy(
                            unrelated, frozenset({device.split(":")[0], "cpu"}),
                            decode_requirement=DecodeGraphRequirement.REPLAY).error or "")

    def test_unused_retained_family_does_not_satisfy_required_decode_replay(self) -> None:
        """An instantiated but unlaunched setup family cannot certify inference."""
        rows = [row for row in self.overlay_boundary_records()
                if row["name"] not in {"decode_capture_policy", "retained_parent_replays",
                                       "retained_parent_transaction_zero_launches"}]
        self.assertIsNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'cpu'})).error)
        self.assertIn("expected context-matched decode", validate_graph_capture_policy(
            rows, frozenset({'cuda', 'cpu'}), decode_requirement=DecodeGraphRequirement.REPLAY).error or "")

    def test_short_probe_still_requires_decode_capture_not_only_a_plan(self) -> None:
        """Consolidation preserves the shell's unconditional GPU capture gate."""
        rows = [counter("full_graph_plan_graphs", tags={"type": "capturable"}),
                counter("full_graph_capture_executable_nodes", value=17,
                        tags={"context": "main_decode", "source": "full_graph_capture",
                              "type": "captured_executable"})]
        self.assertIn("no context-matched decode", validate_graph_capture_policy(
            rows, frozenset({'cuda'}), decode_requirement=DecodeGraphRequirement.CAPTURE).error or "")
        rows.append(counter("decode_graph_phase", tags={"context": "main_decode", "phase": "capture"}))
        self.assertIsNone(validate_graph_capture_policy(
            rows, frozenset({'cuda'}), decode_requirement=DecodeGraphRequirement.CAPTURE).error)
        self.assertIn("expected context-matched decode", validate_graph_capture_policy(
            rows, frozenset({'cuda'}), decode_requirement=DecodeGraphRequirement.REPLAY).error or "")

    @staticmethod
    def segmented_executable_records(device: str, rank: int = 1,
                                     context: str = "main_decode", family: int = 1) -> list[dict]:
        """Reduce the real mixed-vendor TP artifact to two captured segments.

        Setup instantiates both units without executing arithmetic. Transaction
        zero and subsequent inference submit those same native executables.
        One segment cannot provide another segment's physical-node evidence.
        """
        rows = [counter("decode_capture_policy", value=3, device=device, tags={
                    "context": context, "has_collectives": "true",
                    "replay_plan_policy": "allow_heterogeneous_boundary_segmentation"}),
                counter("decode_graph_phase", device=device,
                        tags={"context": context, "phase": "capture"}),
                counter("decode_graph_phase", value=3, device=device,
                        tags={"context": context, "phase": "replay"}),
                counter("materialized_graph_transaction_zero_launches", device=device,
                        tags={"context": context, "segments": "3", "executable_family": str(family)})]
        for first, last in (("embedding", "router"), ("ffn", "output")):
            tags = {"context": context, "first_stage": first,
                    "last_stage": last, "stage_count": "2", "executable_family": str(family)}
            rows += [counter("segmented_graph_capture_executable_nodes", value=8,
                             device=device, tags=tags | {
                                 "source": "segmented_graph_capture",
                                 "type": "materialized_unlaunched_executable"}),
                     counter("segmented_replay_segments", value=3, device=device,
                             tags=tags | {"type": "capturable"})]
        return [dict(row, rank=rank) for row in rows]

    def test_heterogeneous_segments_require_matching_physical_executables(self) -> None:
        """Both vendors and decode/prefill contexts obey the same native proof."""
        for device in ("cuda:0", "rocm:0"):
            for rank in (0, 1):
                for context in ("main_decode", "prefill_bucket"):
                    with self.subTest(device=device, rank=rank, context=context):
                        rows = self.segmented_executable_records(device, rank, context)
                        result = validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'}))
                        self.assertIsNone(result.error)
                        self.assertTrue(result.has_segmented_execution)
                        self.assertFalse(result.has_nonempty_full_graph_executable)

    def test_heterogeneous_segment_lifecycle_rejects_incomplete_or_wrong_owner(self) -> None:
        """A complete neighboring unit cannot hide a missing capture or launch."""
        for device in ("cuda:0", "rocm:0"):
            for missing in ("segmented_graph_capture_executable_nodes",
                            "segmented_replay_segments",
                            "materialized_graph_transaction_zero_launches"):
                with self.subTest(device=device, missing=missing):
                    rows = self.segmented_executable_records(device)
                    rows.remove(next(row for row in rows if row["name"] == missing))
                    self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'})).error)
            for field, value in (("rank", 0), ("device", "rocm:7"),
                                 ("context", "unrelated_helper"), ("source", "full_graph_capture"),
                                 ("first_stage", "different"), ("last_stage", "different"),
                                 ("stage_count", "3"), ("stage_count", "bad"),
                                 ("type", "captured_child_template"), ("value", 0),
                                 ("value", float("nan")), ("value", float("inf"))):
                with self.subTest(device=device, field=field, value=value):
                    rows = self.segmented_executable_records(device)
                    node = next(row for row in rows if row["name"] == "segmented_graph_capture_executable_nodes")
                    (node if field in {"rank", "device", "value"} else node["tags"])[field] = value
                    self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'})).error)

    def test_unused_segmented_family_needs_no_synthetic_launch(self) -> None:
        """Setup counts are physical units/shapes, never inference invocations."""
        rows = [row for row in self.segmented_executable_records("cuda:0")
                if row["name"] not in {"decode_capture_policy", "segmented_replay_segments",
                                       "materialized_graph_transaction_zero_launches"}
                and row["tags"].get("phase") != "replay"]
        rows.append(counter("decode_collective_graph_capture_policy",
                            tags={"has_collectives": "true"}))
        self.assertIsNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'})).error)

    def test_each_segment_replays_after_repeated_execution(self) -> None:
        """Repeated context submissions cannot borrow one neighbor's launches."""
        rows = self.segmented_executable_records("rocm:0")
        next(row for row in rows if row["name"] == "segmented_replay_segments")["value"] = 1
        self.assertIn("missing replay", validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'})).error or "")

    def test_segment_families_separate_unused_setup_from_live_variants(self) -> None:
        """Unused setup tails do not inherit another variant's live obligation."""
        for device in ("cuda:0", "rocm:0"):
            with self.subTest(device=device):
                live = self.segmented_executable_records(device, context="main_verifier", family=7)
                unused = [row for row in self.segmented_executable_records(
                    device, context="main_verifier", family=8)
                    if row["name"] == "segmented_graph_capture_executable_nodes"]
                unused[-1]["tags"]["last_stage"] = "unused_vocabulary_head"
                rows = live + unused
                self.assertIsNone(validate_graph_capture_policy(rows, frozenset({'cpu', device.split(':')[0]})).error)
                # A real launch must retain its own family, even if all stage
                # names happen to match a neighboring prebuilt executable.
                launch = next(row for row in live if row["name"] == "segmented_replay_segments")
                launch["tags"]["executable_family"] = "8"
                self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'})).error)

    def test_segment_family_identity_and_initial_submission_are_mandatory(self) -> None:
        """Missing, malformed and borrowed family identities all fail closed."""
        for name in ("segmented_graph_capture_executable_nodes", "segmented_replay_segments",
                     "materialized_graph_transaction_zero_launches"):
            for family in (None, "0", "-1", "bad", "1.0", str(1 << 64), "99"):
                with self.subTest(name=name, family=family):
                    rows = self.segmented_executable_records("rocm:0")
                    tags = next(row["tags"] for row in rows if row["name"] == name)
                    if family is None:
                        del tags["executable_family"]
                    else:
                        tags["executable_family"] = family
                    self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({'cpu', 'rocm'})).error)

    def test_segmented_sidecar_uses_its_physical_family_proof(self) -> None:
        """Remote MTP may segment only at a declared heterogeneous boundary."""
        for device in ("cuda:0", "rocm:0"):
            context = "mtp_decode_sidecar_device_target_token_live_position"
            rows = self.segmented_executable_records(device, context=context)
            rows.append(dict(counter("sidecar_graph_capture_path", value=4, device=device,
                tags={"context": "caller_alias", "graph_context": context,
                      "seq_len": "1", "path": "segmented"}), rank=1))
            kinds = frozenset({'cpu', device.split(':')[0]})
            self.assertIsNone(validate_graph_capture_policy(rows, kinds).error)
            self.assertIn("homogeneous", validate_graph_capture_policy(
                rows, frozenset({device.split(':')[0]})).error or "")
            for name in ("segmented_graph_capture_executable_nodes", "segmented_replay_segments",
                         "materialized_graph_transaction_zero_launches"):
                broken = copy.deepcopy(rows)
                broken.remove(next(row for row in broken if row["name"] == name))
                self.assertIsNotNone(validate_graph_capture_policy(broken, kinds).error)

    def test_segment_proof_cannot_hide_eager_or_homogeneous_execution(self) -> None:
        """Physical segments are not permission to change the topology policy."""
        for device in ("cuda:0", "rocm:0"):
            rows = self.segmented_executable_records(device)
            self.assertIn("homogeneous", validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error or "")
            rows.append(dict(counter("decode_graph_phase", device=device,
                tags={"context": "main_decode", "phase": "warmup"}), rank=1))
            self.assertIn("eager warmup", validate_graph_capture_policy(rows, frozenset({'cuda', 'rocm'})).error or "")

    @staticmethod
    def retained_parent_records(device: str, rank: int = 1) -> list[dict]:
        """Minimal real retained-parent lifecycle, with process-local ownership."""
        context = "main_verifier"
        rows = [
            counter("decode_capture_policy", value=4, device=device, tags={
                "context": context, "has_collectives": "true",
                "heterogeneous_segmented": "true",
                "replay_plan_policy": "require_retained_parent_with_concurrent_ticket_service"}),
            counter("decode_graph_phase", device=device,
                    tags={"context": context, "phase": "capture"}),
            counter("retained_parent_executable_nodes", value=2781, device=device,
                    tags={"context": context, "child_units": "49"}),
            counter("retained_parent_materialized_without_launch", device=device,
                    tags={"context": context, "child_units": "49", "parent_nodes": "2781"}),
            counter("retained_parent_transaction_zero_launches", device=device,
                    tags={"context": context, "child_units": "49"}),
            counter("retained_parent_replays", value=3, device=device,
                    tags={"context": context, "child_units": "49"}),
        ]
        return [dict(row, rank=rank) for row in rows]

    def test_retained_parent_lifecycle_is_symmetric_and_rank_local(self) -> None:
        """Full parent nodes and launches certify either heterogeneous GPU backend."""
        for device in ("cuda:0", "rocm:0"):
            for rank in (0, 1):
                with self.subTest(device=device, rank=rank):
                    rows = self.retained_parent_records(device, rank)
                    result = validate_graph_capture_policy(rows, frozenset({device.split(":")[0], "cpu"}))
                    self.assertIsNone(result.error)

    def test_retained_parent_requires_its_own_nodes_and_launches(self) -> None:
        """A child template, wrong owner, or missing replay cannot certify a parent."""
        for device in ("cuda:0", "rocm:0"):
            for missing in ("retained_parent_executable_nodes",
                            "retained_parent_transaction_zero_launches",
                            "retained_parent_replays"):
                with self.subTest(device=device, missing=missing):
                    rows = [row for row in self.retained_parent_records(device) if row["name"] != missing]
                    rows.append(dict(counter("retained_parent_child_graph_nodes", value=2781,
                        device=device, tags={"context": "main_verifier"}), rank=1))
                    result = validate_graph_capture_policy(rows, frozenset({device.split(":")[0], "cpu"}))
                    self.assertIsNotNone(result.error)
            for field, value in (("rank", 0), ("device", "rocm:7"), ("context", "unrelated_helper")):
                with self.subTest(device=device, field=field):
                    rows = self.retained_parent_records(device)
                    nodes = next(row for row in rows if row["name"] == "retained_parent_executable_nodes")
                    if field == "context":
                        nodes["tags"][field] = value
                    else:
                        nodes[field] = value
                    self.assertIsNotNone(validate_graph_capture_policy(
                        rows, frozenset({device.split(":")[0], "cpu"})).error)

    def test_retained_parent_sidecar_requires_matching_physical_parent(self) -> None:
        """Logical sidecar aliases use native parent's replay evidence, not plain execution."""
        rows = self.retained_parent_records("rocm:0")
        rows.append(dict(counter("sidecar_graph_capture_path", value=4, domain="mtp", device="rocm:0",
            tags={"context": "logical_alias", "graph_context": "main_verifier",
                  "seq_len": "1", "path": "retained_parent"}), rank=1))
        self.assertIsNone(validate_graph_capture_policy(rows, frozenset({'rocm', 'cpu'})).error)
        rows[-1]["tags"]["graph_context"] = "foreign_parent"
        self.assertIn("no matching certified retained parent",
                      validate_graph_capture_policy(rows, frozenset({'rocm', 'cpu'})).error or "")

    def test_unused_retained_family_requires_no_synthetic_launch(self) -> None:
        """Multiple setup shapes are not repeated inference invocations."""
        rows = [row for row in self.retained_parent_records("cuda:0")
                if row["name"] not in {"decode_capture_policy", "retained_parent_replays",
                                       "retained_parent_transaction_zero_launches"}]
        for row in rows:
            row["value"] *= 2
        rows.append(dict(counter("decode_collective_graph_capture_policy", device="cuda:0",
            tags={"has_collectives": "true"}), rank=1))
        self.assertIsNone(validate_graph_capture_policy(rows, frozenset({'cuda', 'cpu'})).error)

    def test_retained_parent_cannot_hide_homogeneous_segmentation_or_warmup(self) -> None:
        for device in ("cuda:0", "rocm:0"):
            rows = self.retained_parent_records(device)
            self.assertIn("homogeneous", validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error or "")
            rows.append(dict(counter("decode_graph_phase", device=device,
                tags={"context": "main_verifier", "phase": "warmup"}), rank=1))
            self.assertIn("eager warmup", validate_graph_capture_policy(rows, frozenset({device.split(":")[0], "cpu"})).error or "")

    def test_heterogeneous_collective_segmentation_passes(self) -> None:
        records = [
            counter(
                "decode_capture_policy",
                tags={"has_collectives": "true"},
            ),
            counter(
                "segmented_replay_launches",
                tags={"source": "segmented_graph_capture"},
            ),
        ]
        result = validate_graph_capture_policy(
            records,
            frozenset({'cuda', 'cpu'}),
        )
        self.assertIsNone(result.error)
        self.assertTrue(result.heterogeneous_device_mix)
        self.assertTrue(result.has_collective_evidence)

    def test_gpu_cell_without_any_replay_plan_fails(self) -> None:
        result = validate_graph_capture_policy(
            [],
            frozenset({'cuda'}),
        )
        self.assertIn("neither a full-graph plan", result.error or "")

    def test_request_input_lifetime_accepts_complete_multi_request_chain(
        self,
    ) -> None:
        records = [
            counter(
                "device_owned_input_rows",
                value=128.0,
                domain="request_admission",
            ),
            counter(
                "device_input_event_waits",
                value=4.0,
                domain="request_admission",
            ),
            counter(
                "device_input_reader_admissions",
                value=10.0,
                domain="request_admission",
            ),
            counter(
                "device_input_reuse_publications",
                value=10.0,
                domain="request_admission",
            ),
            counter(
                "device_input_reuse_waits",
                value=3.0,
                domain="request_admission",
            ),
        ]
        result = validate_request_input_lifetime_policy(records)
        self.assertIsNone(result.error)
        self.assertEqual(len(result.devices), 1)

    def test_request_input_lifetime_rejects_missing_final_reader_release(
        self,
    ) -> None:
        records = [
            counter(
                "device_owned_input_rows",
                value=128.0,
                domain="request_admission",
            ),
            counter(
                "device_input_event_waits",
                value=4.0,
                domain="request_admission",
            ),
            counter(
                "device_input_reader_admissions",
                value=4.0,
                domain="request_admission",
            ),
            counter(
                "device_input_reuse_publications",
                value=3.0,
                domain="request_admission",
            ),
            counter(
                "device_input_reuse_waits",
                value=2.0,
                domain="request_admission",
            ),
        ]
        result = validate_request_input_lifetime_policy(records)
        self.assertIn("reader admissions (4) != releases (3)", result.error or "")

    def test_request_input_lifetime_rejects_unexercised_reuse_wait(
        self,
    ) -> None:
        records = [
            counter(
                "device_owned_input_rows",
                value=32.0,
                domain="request_admission",
            ),
            counter(
                "device_input_event_waits",
                domain="request_admission",
            ),
            counter(
                "device_input_reader_admissions",
                domain="request_admission",
            ),
            counter(
                "device_input_reuse_publications",
                domain="request_admission",
            ),
        ]
        result = validate_request_input_lifetime_policy(records)
        self.assertIn("no release-to-next-writer event waits", result.error or "")


class TestRankedPerfArtifacts(unittest.TestCase):
    """Require complete runtime membership without imposing a GPU rank layout."""

    def setUp(self) -> None:
        """Give each test a unique cell artifact namespace."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "cell.perfstats.json"

    def write_rank(self, rank: int, *, size: int = 2, authority: int = 1,
                   rows: list[dict] | None = None) -> Path:
        """Emit the same membership row and schema as ServerMode."""
        path = self.output.with_name(f"cell.perfstats.rank-{rank}.json")
        identity = counter("rank_membership", domain="server", tags={
            "rank": str(rank), "world_size": str(size), "authority_rank": str(authority)})
        path.write_text(json.dumps({"schema": "llaminar.perf_stats.v1",
                                    "records": [identity, *(rows or [])]}))
        return path

    def test_nonzero_gpu_authority_and_every_raw_row_are_preserved(self) -> None:
        """No rank-zero convention, reduction or device renumbering is allowed."""
        for authority in (0, 1):
            with self.subTest(authority=authority):
                cpu = counter("compute", device="cpu:0", value=7)
                gpu = counter("compute", device="rocm:0", value=13)
                self.write_rank(0, authority=authority, rows=[cpu])
                self.write_rank(1, authority=authority, rows=[gpu])
                data = collect_ranked_perf_stats(self.output)
                self.assertEqual(data["world_size"], 2)
                self.assertEqual(data["authority_rank"], authority)
                self.assertIn(dict(cpu, rank=0), data["records"])
                self.assertIn(dict(gpu, rank=1), data["records"])
                self.assertEqual(len(data["records"]), 4)
                self.assertFalse(self.output.exists())

    def test_single_rank_is_the_same_collection_protocol(self) -> None:
        self.write_rank(0, size=1, authority=0)
        self.assertEqual(collect_ranked_perf_stats(self.output)["world_size"], 1)

    def test_terminal_movement_sidecars_keep_exact_ranked_metadata(self) -> None:
        """Physical receipts are separate from counters and never parsed as rank names."""
        expected = []
        for rank in range(2):
            path = self.write_rank(rank)
            value = {"schema": 1, "scope": "terminal_model_lifetime", "rank": rank,
                     "movement": {"edges": [{"transaction": 2**54 + rank}]},
                     "device_publications": [{"physical_payload_bytes": 2**54 + rank + 1}]}
            path.with_name(path.name + ".movement.json").write_text(json.dumps(value))
            expected.append(value)
        data = collect_and_publish_ranked_perf_stats(self.output)
        self.assertEqual(data["terminal_movement"], expected)
        self.assertEqual(len(data["records"]), 2)
        self.assertEqual(json.loads(self.output.read_text())["terminal_movement"], expected)

    def test_terminal_movement_requires_complete_and_matching_rank_ownership(self) -> None:
        """Partial, forged and foreign sidecars cannot borrow a valid communicator."""
        paths = [self.write_rank(rank) for rank in range(2)]
        valid = {"schema": 1, "scope": "terminal_model_lifetime", "rank": 0,
                 "movement": {}, "device_publications": []}
        sidecar = paths[0].with_name(paths[0].name + ".movement.json")
        sidecar.write_text(json.dumps(valid))
        with self.assertRaisesRegex(ValueError, "missing or foreign rank"):
            collect_ranked_perf_stats(self.output)
        second = paths[1].with_name(paths[1].name + ".movement.json")
        second.write_text(json.dumps(dict(valid, rank=1)))
        for field, bad in (("rank", 1), ("rank", True), ("schema", True), ("schema", 2),
                           ("scope", "request"), ("movement", []), ("device_publications", {})):
            with self.subTest(field=field, bad=bad):
                sidecar.write_text(json.dumps(dict(valid, **{field: bad})))
                with self.assertRaisesRegex(ValueError, "invalid terminal movement"):
                    collect_ranked_perf_stats(self.output)
        sidecar.write_text(json.dumps(valid))
        self.assertEqual(len(collect_ranked_perf_stats(self.output)["terminal_movement"]), 2)
        foreign = sidecar.with_name("cell.perfstats.rank-9.json.movement.json")
        foreign.write_text(json.dumps(dict(valid, rank=9)))
        with self.assertRaisesRegex(ValueError, "missing or foreign rank"):
            collect_ranked_perf_stats(self.output)

    @staticmethod
    def pipeline_terminal(rank: int, width: int, backends: tuple[str, str]) -> dict:
        """Mirror the production stage envelope without inventing movement proofs.

        These intentionally small journals test collection and exact metadata
        preservation. The movement observer separately validates physical cycles
        and joins their transport witnesses after rank provenance is attached.
        """
        return {"schema": 2, "scope": "terminal_model_lifetime", "rank": rank,
                "stages": [{
                    "identity": {"stage_index": stage, "first_layer": stage * 20,
                                 "main_last_layer": (stage + 1) * 20,
                                 "routed_last_layer": (stage + 1) * 20 + stage,
                                 "terminal": stage == 1,
                                 "participants": [f"localhost:{rank}:{backend}:{device}"
                                                  for device in range(width)]},
                    "transport": {"schema": 1, "scope": "terminal_model_lifetime",
                                  "movement": {"edges": [{"transaction": 2**54 + stage}]},
                                  "device_publications": [{"physical_payload_bytes": 2**54 + stage + 1}]}}
                    for stage, backend in enumerate(backends)]}

    def test_pipeline_terminal_movement_preserves_every_rank_and_stage(self) -> None:
        """Four/eight-device mixed pipelines retain independent large identities."""
        for width in (2, 4):
            for backends in (("rocm", "cuda"), ("cuda", "rocm")):
                with self.subTest(width=width, backends=backends):
                    expected, originals = [], []
                    for rank in range(2):
                        path = self.write_rank(rank)
                        sidecar = path.with_name(path.name + ".movement.json")
                        value = self.pipeline_terminal(rank, width, backends)
                        sidecar.write_text(json.dumps(value))
                        expected.append(value)
                        originals.append((sidecar, sidecar.read_bytes()))
                    data = collect_and_publish_ranked_perf_stats(self.output)
                    self.assertEqual(data["terminal_movement"], expected)
                    self.assertEqual(json.loads(self.output.read_text())["terminal_movement"], expected)
                    self.assertEqual(len(data["records"]), 2)
                    for sidecar, raw in originals:
                        self.assertEqual(sidecar.read_bytes(), raw)

    def test_pipeline_terminal_movement_rejects_incomplete_or_foreign_scopes(self) -> None:
        """Malformed stage metadata cannot publish over an existing aggregate."""
        path = self.write_rank(0, size=1, authority=0)
        sidecar = path.with_name(path.name + ".movement.json")
        valid = self.pipeline_terminal(0, 2, ("rocm", "cuda"))
        corruptions = [
            (("rank",), 1), (("rank",), True), (("schema",), True),
            (("schema",), 1), (("scope",), "request"), (("stages",), []),
            (("movement",), {}), (("device_publications",), []),
            (("stages", 0, "identity", "stage_index"), 1),
            (("stages", 1, "identity", "first_layer"), 19),
            (("stages", 0, "identity", "routed_last_layer"), 21),
            (("stages", 0, "identity", "terminal"), True),
            (("stages", 1, "identity", "terminal"), False),
            (("stages", 1, "identity", "participants"), []),
            (("stages", 1, "identity", "participants"), ["foreign"]),
            (("stages", 1, "identity", "participants"), ["host:cuda:0", "host:cuda:0"]),
            (("stages", 1, "transport", "rank"), 0),
            (("stages", 1, "transport", "schema"), 2),
            (("stages", 1, "transport", "scope"), "request"),
            (("stages", 1, "transport", "stages"), []),
            (("stages", 1, "transport", "movement"), []),
            (("stages", 1, "transport", "device_publications"), {}),
        ]
        previous = '{"previous":"complete evidence"}\n'
        self.output.write_text(previous)
        for coordinate, bad in corruptions:
            with self.subTest(coordinate=coordinate, bad=bad):
                value = copy.deepcopy(valid)
                parent = value
                for key in coordinate[:-1]:
                    parent = parent[key]
                parent[coordinate[-1]] = bad
                sidecar.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, "invalid terminal movement"):
                    collect_and_publish_ranked_perf_stats(self.output)
                self.assertEqual(self.output.read_text(), previous)

    def test_pipeline_terminal_movement_requires_complete_rank_membership(self) -> None:
        """A valid pipeline sidecar cannot stand in for a missing peer rank."""
        paths = [self.write_rank(rank) for rank in range(2)]
        sidecar = paths[0].with_name(paths[0].name + ".movement.json")
        sidecar.write_text(json.dumps(self.pipeline_terminal(0, 2, ("rocm", "cuda"))))
        with self.assertRaisesRegex(ValueError, "missing or foreign rank"):
            collect_ranked_perf_stats(self.output)
        paths[1].with_name(paths[1].name + ".movement.json").write_text(
            json.dumps(self.pipeline_terminal(1, 2, ("rocm", "cuda"))))
        self.assertEqual(len(collect_ranked_perf_stats(self.output)["terminal_movement"]), 2)
        sidecar.with_name("cell.perfstats.rank-9.json.movement.json").write_text(
            json.dumps(self.pipeline_terminal(9, 2, ("rocm", "cuda"))))
        with self.assertRaisesRegex(ValueError, "missing or foreign rank"):
            collect_ranked_perf_stats(self.output)

    def test_publication_and_validation_share_one_parse_per_rank(self) -> None:
        """Preserve all rows and raw bytes while returning the published owner."""
        files = [self.write_rank(rank, rows=[counter("ordered", value=rank + 7)])
                 for rank in range(2)]
        raw = [path.read_bytes() for path in files]
        with mock.patch("ranked_perf_artifacts.json.loads", wraps=json.loads) as parse, \
             mock.patch("ranked_perf_artifacts.publish_ranked_perf_stats",
                        wraps=publish_ranked_perf_stats) as publish:
            data = collect_and_publish_ranked_perf_stats(self.output)
            self.assertEqual(parse.call_count, 2)
            publish.assert_called_once()
            self.assertIs(publish.call_args.args[1], data)
        self.assertEqual(json.loads(self.output.read_text()), data)
        self.assertEqual([path.read_bytes() for path in files], raw)
        self.assertEqual(len(data["records"]), 4)
        self.assertFalse(list(self.output.parent.glob("*.tmp")))

    def test_failed_publication_preserves_previous_aggregate_and_removes_only_temporary(self) -> None:
        """A failed writer cannot advertise partial or replace valid evidence."""
        self.write_rank(0, size=1, authority=0)
        previous = '{"previous":"complete evidence"}\n'
        self.output.write_text(previous)
        before = set(self.output.parent.iterdir())
        with mock.patch("ranked_perf_artifacts.os.replace", side_effect=OSError("injected publish failure")):
            with self.assertRaisesRegex(OSError, "injected publish failure"):
                collect_and_publish_ranked_perf_stats(self.output)
        self.assertEqual(self.output.read_text(), previous)
        self.assertEqual(set(self.output.parent.iterdir()), before)

    def test_invalid_membership_never_publishes_or_reuses_stale_evidence(self) -> None:
        """The same one-pass boundary fails closed before touching the output."""
        self.write_rank(0)
        previous = '{"previous":"not a substitute for missing rank"}\n'
        self.output.write_text(previous)
        with mock.patch("ranked_perf_artifacts.publish_ranked_perf_stats") as publish:
            with self.assertRaisesRegex(ValueError, "missing rank evidence"):
                collect_and_publish_ranked_perf_stats(self.output)
            publish.assert_not_called()
        self.assertEqual(self.output.read_text(), previous)

    def test_missing_last_or_middle_rank_fails_closed(self) -> None:
        self.write_rank(0, size=3, authority=2)
        with self.assertRaisesRegex(ValueError, "missing rank evidence"):
            collect_ranked_perf_stats(self.output)
        self.write_rank(2, size=3, authority=2)
        with self.assertRaisesRegex(ValueError, "missing rank evidence"):
            collect_ranked_perf_stats(self.output)

    def test_conflicting_world_or_authority_is_rejected(self) -> None:
        self.write_rank(0)
        for size, authority in ((3, 1), (2, 0)):
            self.write_rank(1, size=size, authority=authority)
            with self.assertRaisesRegex(ValueError, "conflicting server"):
                collect_ranked_perf_stats(self.output)

    def test_filename_cannot_impersonate_another_rank(self) -> None:
        source = self.write_rank(0)
        source.rename(source.with_name("cell.perfstats.rank-1.json"))
        with self.assertRaisesRegex(ValueError, "outside declared communicator"):
            collect_ranked_perf_stats(self.output)

    def test_missing_duplicate_invalid_membership_and_malformed_rows_rejected(self) -> None:
        path = self.write_rank(0, size=1, authority=0)
        valid = json.loads(path.read_text())
        for records in ([], valid["records"] * 2, [None], {},
                        [dict(valid["records"][0], tags={"rank": "0"})],
                        [dict(valid["records"][0], value=0)]):
            path.write_text(json.dumps(dict(valid, records=records)))
            with self.subTest(records=records), self.assertRaises(ValueError):
                collect_ranked_perf_stats(self.output)

    def test_unqualified_stale_aggregate_is_not_participant_evidence(self) -> None:
        self.output.write_text('{"schema":"llaminar.perf_stats.v1","records":[]}')
        with self.assertRaisesRegex(ValueError, "missing rank-qualified"):
            collect_ranked_perf_stats(self.output)

    def test_prefill_capture_on_one_rank_cannot_certify_another(self) -> None:
        capture = counter("prefill_graph_phase", device="cuda:0",
                          tags={"capture_phase": "capture", "bucket_seq_len": "64"})
        replay = counter("prefill_graph_phase", device="cuda:0",
                         tags={"capture_phase": "replay", "bucket_seq_len": "64"})
        self.assertIn("capture", _missing_prefill_phases(
            [dict(capture, rank=0), dict(replay, rank=1)]))
        self.assertEqual(_missing_prefill_phases(
            [dict(capture, rank=1), dict(replay, rank=1)]), ())

    def test_decode_capture_on_one_rank_cannot_certify_another(self) -> None:
        capture = counter("decode_graph_phase", device="cuda:0",
                          tags={"phase": "capture", "context": "main"})
        replay = counter("decode_graph_phase", device="cuda:0",
                         tags={"phase": "replay", "context": "main"})
        executable = counter("full_graph_capture_executable_nodes", device="cuda:0",
                             tags={"context": "main", "source": "full_graph_capture",
                                   "type": "captured_executable"})
        failures = _incomplete_graph_contexts([dict(capture, rank=0),
                                              dict(executable, rank=0), dict(replay, rank=1)])
        self.assertEqual(len(failures), 1)
        self.assertIn("rank=1/cuda:0:main", failures[0])
        self.assertEqual(_incomplete_graph_contexts([
            dict(row, rank=1) for row in (capture, replay, executable)]), ())

    def memory_evidence(self) -> dict:
        """Build a lazy pool's coherent, authority-produced owner snapshot."""
        resource = counter("resource_admission", domain="physical_memory", device="cpu:0",
                           tags={"rank": "0", "incremental_bytes": "100", "available_bytes": "100",
                                 "owner_count": "1"})
        owner = counter("owner_attestation", domain="physical_memory", device="cpu:0",
                        tags={"rank": "0", "owner": "routed_expert_weights", "planned_new_bytes": "100",
                              "committed_new_bytes": "100", "materialized_new_bytes": "40",
                              "planned_resident_bytes": "20", "adopted_resident_bytes": "20"})
        return {"world_size": 1, "records": [dict(resource, rank=0), dict(owner, rank=0)]}

    def test_lazy_memory_pool_does_not_need_to_be_fully_materialized(self) -> None:
        validate_memory_authority(self.memory_evidence())

    def test_memory_authority_admission_and_owner_bounds_are_required(self) -> None:
        for index, field, value in ((0, "incremental_bytes", "101"),
                                    (1, "committed_new_bytes", "101"),
                                    (1, "materialized_new_bytes", "101"),
                                    (1, "adopted_resident_bytes", "21"),
                                    (1, "materialized_new_bytes", "-1")):
            evidence = self.memory_evidence()
            evidence["records"][index]["tags"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_memory_authority(evidence)

    def test_memory_authority_missing_rank_resource_owner_and_duplicate_rejected(self) -> None:
        valid = self.memory_evidence()
        for evidence in (dict(valid, world_size=2), dict(valid, records=valid["records"][:1]),
                         dict(valid, records=valid["records"][1:]),
                         dict(valid, records=valid["records"] * 2)):
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                validate_memory_authority(evidence)

    def test_shutdown_post_has_explicit_empty_body_and_observes_acceptance(self) -> None:
        """Exercise the actual shell request against a strict local HTTP peer."""
        observed = []

        class ShutdownPeer(BaseHTTPRequestHandler):
            """Require the same body framing that cpp-httplib expects."""

            def do_POST(self) -> None:
                observed.append((self.path, self.headers.get("Content-Length")))
                self.send_response(202 if observed[-1] == ("/admin/shutdown", "0") else 400)
                self.end_headers()

            def log_message(self, *_args) -> None:
                """Keep successful unit tests quiet."""

        with HTTPServer(("127.0.0.1", 0), ShutdownPeer) as server:
            worker = threading.Thread(target=server.handle_request)
            server.timeout = 5
            worker.start()
            shell = (SERVER_E2E_DIR / "test_server_e2e.sh").read_text()
            function = shell.split("request_server_shutdown() {", 1)[1].split("\n}\n", 1)[0]
            try:
                result = subprocess.run(["bash", "-c", "server_base_url() { echo http://127.0.0.1:$1; }\n"
                    + "request_server_shutdown() {" + function + "\n}\n"
                    + f"request_server_shutdown {server.server_port}"], timeout=8, capture_output=True, text=True)
            finally:
                worker.join(timeout=6)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(observed, [("/admin/shutdown", "0")])


class TestNativeRetainedParentEvidence(unittest.TestCase):
    """A composed GPU executable is not a host-segmented execution schedule.

    Pipeline publication composes its captured local mutation and native wire
    exchange into one executable. Its physical ownership tags must be present
    at every lifecycle edge; neither child templates nor a neighboring owner
    can manufacture proof of a complete parent.
    """

    @staticmethod
    def records(device: str, context: str = "main_verifier") -> list[dict]:
        """Project the executor's existing device-only parent publication ABI."""
        boundary = {"context": context, "child_units": "1",
                    "ticket_service_units": "0", "boundary_authority": "captured_device_units"}
        rows = [
            counter("full_graph_plan_graphs", device=device, tags={"context": context, "type": "capturable"}),
            counter("decode_capture_policy", value=4, device=device, tags={
                "context": context, "has_collectives": "true", "replay_plan_policy": "require_full_graph"}),
            counter("decode_graph_phase", device=device, tags={"context": context, "phase": "capture"}),
            counter("retained_parent_child_graph_nodes", value=5, device=device,
                    tags={"context": context, "type": "captured_child_template", "source": "full_graph_capture"}),
            counter("retained_parent_executable_nodes", value=6, device=device, tags=dict(boundary)),
            counter("retained_parent_transaction_zero_launches", device=device, tags=dict(boundary)),
            counter("retained_parent_replays", value=3, device=device, tags=dict(boundary)),
        ]
        return [dict(row, rank=1) for row in rows]

    def test_complete_native_parent_passes_on_both_backends(self) -> None:
        """Validate physical nodes/launches, not just a favorable policy string."""
        for device in ("cuda:0", "rocm:0"):
            for context in ("main_verifier", "mtp_speculative_state_publication"):
                with self.subTest(device=device, context=context):
                    result = validate_graph_capture_policy(self.records(device, context),
                        frozenset({device.split(":")[0]}), decode_requirement=(
                            DecodeGraphRequirement.REPLAY if context == "main_verifier" else DecodeGraphRequirement.OBSERVE))
                    self.assertIsNone(result.error)
                    self.assertFalse(result.has_segmented_execution)
                    self.assertTrue(result.has_nonempty_full_graph_executable)

    def test_setup_only_decode_parent_keeps_capture_and_replay_distinct(self) -> None:
        """Retained decode setup need not invent an executed capture counter.

        The CUDA/CPU smoke executes its verifier once. Native and CPU-service
        parents must both prove their own nodes, setup and original launch;
        the app additionally needs a repeat submission of that same context.
        This class is explicitly registered in production preflight.
        """
        for device in ("cuda:0", "rocm:0"):
            for host_service in (False, True):
                with self.subTest(device=device, host_service=host_service):
                    kinds = frozenset({device.split(":")[0]} | ({"cpu"} if host_service else set()))
                    rows = (TestServerGraphCapturePerfPolicy.local_ticket_boundary_records(device, 1)
                            if host_service else self.records(device))
                    rows = [row for row in rows if row["name"] != "decode_graph_phase"]
                    if not any(row["name"] == "retained_parent_materialized_without_launch" for row in rows):
                        setup = copy.deepcopy(next(row for row in rows if row["name"] == "retained_parent_executable_nodes"))
                        setup.update(name="retained_parent_materialized_without_launch", value=1)
                        rows.append(setup)

                    def validate(candidate, requirement=DecodeGraphRequirement.REPLAY):
                        return validate_graph_capture_policy(candidate, kinds, decode_requirement=requirement).error

                    self.assertIsNone(validate(rows))
                    first = copy.deepcopy([row for row in rows if row["name"] != "retained_parent_replays"])
                    next(row for row in first if row["name"] == "decode_capture_policy")["value"] = 1
                    self.assertIsNone(validate(first, DecodeGraphRequirement.CAPTURE))
                    self.assertIsNotNone(validate(first))
                    for name in ("retained_parent_executable_nodes", "retained_parent_materialized_without_launch",
                                 "retained_parent_transaction_zero_launches", "retained_parent_replays"):
                        with self.subTest(missing=name):
                            self.assertIsNotNone(validate([row for row in rows if row["name"] != name]))
                        for field, value in (("rank", 2), ("device", "cuda:7"), ("context", "mtp_decode_sidecar"),
                                             ("value", 0)):
                            with self.subTest(record=name, field=field):
                                changed = copy.deepcopy(rows)
                                target = next(row for row in changed if row["name"] == name)
                                (target["tags"] if field == "context" else target)[field] = value
                                self.assertIsNotNone(validate(changed))

    def test_native_parent_rejects_missing_or_foreign_lifecycle(self) -> None:
        """All lifecycle evidence belongs to the same rank/device/context."""
        for device in ("cuda:0", "rocm:0"):
            for missing in ("retained_parent_executable_nodes", "retained_parent_transaction_zero_launches",
                            "retained_parent_replays"):
                with self.subTest(device=device, missing=missing):
                    rows = [row for row in self.records(device) if row["name"] != missing]
                    self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error)
            for field, value in (("rank", 2), ("device", "cuda:7"), ("context", "unrelated")):
                with self.subTest(device=device, field=field):
                    rows = self.records(device)
                    nodes = next(row for row in rows if row["name"] == "retained_parent_executable_nodes")
                    (nodes["tags"] if field == "context" else nodes)[field] = value
                    self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error)

    def test_native_parent_rejects_host_service_or_incomplete_boundary(self) -> None:
        """No missing/contradictory physical inventory can masquerade as native."""
        for device in ("cuda:0", "rocm:0"):
            for name in ("retained_parent_executable_nodes", "retained_parent_transaction_zero_launches",
                         "retained_parent_replays"):
                for field, value in (("boundary_authority", "concurrent_ticket_service"),
                                     ("boundary_authority", None), ("ticket_service_units", "1"),
                                     ("ticket_service_units", None), ("child_units", "0"),
                                     ("child_units", "nan")):
                    with self.subTest(device=device, name=name, field=field, value=value):
                        rows = self.records(device)
                        tags = next(row for row in rows if row["name"] == name)["tags"]
                        if value is None:
                            tags.pop(field)
                        else:
                            tags[field] = value
                        self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error)

    def test_native_parent_does_not_hide_segmentation_or_eager_work(self) -> None:
        """A valid native helper cannot certify a different illegal main path."""
        for device in ("cuda:0", "rocm:0"):
            for extra in (counter("segmented_replay_segments", device=device),
                          counter("decode_graph_phase", device=device, tags={"context": "main_verifier", "phase": "warmup"}),
                          counter("decode_capture_policy", device=device, tags={"heterogeneous_segmented": "true"})):
                with self.subTest(device=device, extra=extra["name"]):
                    rows = self.records(device) + [dict(extra, rank=1)]
                    self.assertIsNotNone(validate_graph_capture_policy(rows, frozenset({device.split(":")[0]})).error)

    def test_native_setup_parent_requires_launch_after_runtime_admission(self) -> None:
        """An unused setup variant is valid; admitting it creates a launch obligation."""
        for device in ("cuda:0", "rocm:0"):
            with self.subTest(device=device):
                rows = [row for row in self.records(device) if row["name"] not in {
                    "decode_capture_policy", "retained_parent_transaction_zero_launches", "retained_parent_replays"}]
                materialized = copy.deepcopy(next(row for row in rows if row["name"] == "retained_parent_executable_nodes"))
                materialized.update(name="retained_parent_materialized_without_launch", value=1)
                rows.append(materialized)
                kinds = frozenset({device.split(":")[0]})
                self.assertIsNone(validate_graph_capture_policy(rows, kinds).error)
                admission = copy.deepcopy(next(row for row in self.records(device) if row["name"] == "decode_capture_policy"))
                admission["value"] = 1
                rows.append(admission)
                self.assertIsNotNone(validate_graph_capture_policy(rows, kinds).error)


class StochasticRequestGraphMatrixTests(unittest.TestCase):
    """Exercise the executable HTTP matrix, including failures hidden inside SSE."""

    @staticmethod
    def response(body: dict, text: str = "PASS.") -> str:
        """Return equivalent OpenAI JSON/SSE payloads from a fake server."""
        if body.get("dry_multiplier", 0) != 0:
            from io import BytesIO
            from urllib.error import HTTPError
            error = {"error": {"type": "invalid_request_error",
                "code": "unsupported_mtp_sampling_policy", "param": "dry_multiplier"}}
            raise HTTPError("http://fixture", 400, "unsupported policy", None,
                            BytesIO(json.dumps(error).encode()))
        if body["stream"]:
            return "data: " + json.dumps({"choices": [{
                "delta": {"content": text}, "finish_reason": "stop"}]}) + "\n\ndata: [DONE]\n\n"
        return json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                           "runtime_summary": {"mtp": {"enabled": True, "bypassed": False,
                               "verifier_runs": 1, "stochastic_verify": body["temperature"] > 0}}})

    def test_matrix_covers_unseeded_first_and_policy_return(self) -> None:
        import stochastic_mtp_scenarios as matrix
        requests = []

        def send(url, body, timeout):
            requests.append(body)
            return self.response(body)

        records = matrix.run("http://fixture", "fixture", 1, send=send)
        self.assertTrue(all(row["status"] == "passed" for row in records))
        self.assertNotIn("seed", requests[0])
        self.assertEqual(requests[1]["seed"], 0)
        self.assertEqual({row["top_k"] for row in requests}, {1, 2, 20, 40, 256})
        self.assertEqual({row["stream"] for row in requests}, {False, True})
        self.assertGreater(len({row["temperature"] for row in requests}), 3)
        self.assertTrue(any(row.get("presence_penalty", 0) != 0 for row in requests))
        self.assertTrue(any(row.get("frequency_penalty", 0) != 0 for row in requests))
        self.assertTrue(any(row.get("dry_multiplier", 0) != 0 for row in requests))
        self.assertTrue(any(row["max_tokens"] == 1 for row in requests))
        self.assertEqual(records[2]["status"], records[7]["status"])

    def test_disabled_mtp_cannot_pass_a_successful_http_response(self) -> None:
        import stochastic_mtp_scenarios as matrix

        def send(url, body, timeout):
            response = json.loads(self.response(body))
            response["runtime_summary"]["mtp"]["bypassed"] = True
            return json.dumps(response)

        records = matrix.run("http://fixture", "fixture", 1,
                             scenarios=(matrix.SCENARIOS[0],), send=send)
        self.assertEqual(records[0]["status"], "failed")
        self.assertIn("did not execute", records[0]["error"])

    def test_sse_error_is_failure_and_remaining_cases_run(self) -> None:
        import stochastic_mtp_scenarios as matrix
        calls = []

        def send(url, body, timeout):
            calls.append(body)
            if len(calls) == 2:
                return 'data: {"error":{"message":"graph construction failed"}}\n\n'
            return self.response(body)

        records = matrix.run("http://fixture", "fixture", 1, send=send)
        self.assertEqual(len(calls), len(matrix.SCENARIOS))
        self.assertEqual([i for i, row in enumerate(records) if row["status"] == "failed"], [1])

    def test_sampler_change_cannot_corrupt_seeded_restore(self) -> None:
        import stochastic_mtp_scenarios as matrix
        calls = []

        def send(url, body, timeout):
            calls.append(body)
            return self.response(body, "STALE" if len(calls) == 8 else "PASS.")

        records = matrix.run("http://fixture", "fixture", 1, send=send)
        self.assertEqual(records[7]["status"], "failed")
        self.assertIn("seeded output changed", records[7]["error"])

    def test_role_only_or_unfinished_stream_is_not_success(self) -> None:
        from stochastic_mtp_scenarios import decode_response
        for packet in ({"choices": [{"delta": {"role": "assistant"}, "finish_reason": "stop"}]},
                       {"choices": [{"delta": {"content": "partial"}, "finish_reason": None}]}):
            with self.subTest(packet=packet), self.assertRaises(ValueError):
                decode_response("data: " + json.dumps(packet), streaming=True)

    def test_dry_rejection_is_explicit_and_not_generation(self) -> None:
        import stochastic_mtp_scenarios as matrix
        dry = next(case for case in matrix.SCENARIOS if case.name == "dry_penalty")
        records = matrix.run("http://fixture", "fixture", 1, scenarios=(dry,),
                             send=lambda url, body, timeout: self.response(body))
        self.assertEqual(records[0]["status"], "passed")
        self.assertEqual(records[0]["outcome"], "unsupported_policy_rejected")

    def test_dry_supported_by_cpu_must_still_prove_generation(self) -> None:
        import stochastic_mtp_scenarios as matrix
        dry = next(case for case in matrix.SCENARIOS if case.name == "dry_penalty")
        records = matrix.run("http://fixture", "fixture", 1, scenarios=(dry,),
            send=lambda url, body, timeout: self.response({**body, "dry_multiplier": 0}))
        self.assertEqual(records[0]["status"], "passed")
        self.assertEqual(records[0]["outcome"], "generation")

    def test_generic_http_failures_cannot_masquerade_as_admission_rejection(self) -> None:
        import stochastic_mtp_scenarios as matrix
        from io import BytesIO
        from urllib.error import HTTPError
        dry = next(case for case in matrix.SCENARIOS if case.name == "dry_penalty")
        for status, code, parameter in ((500, "unsupported_mtp_sampling_policy", "dry_multiplier"),
                                       (400, "server_error", "dry_multiplier"),
                                       (400, "unsupported_mtp_sampling_policy", "temperature")):
            with self.subTest(status=status, code=code, parameter=parameter):
                def send(url, body, timeout):
                    detail = {"error": {"type": "invalid_request_error", "code": code,
                                       "param": parameter}}
                    raise HTTPError(url, status, "bad request", None,
                                    BytesIO(json.dumps(detail).encode()))
                records = matrix.run("http://fixture", "fixture", 1, scenarios=(dry,), send=send)
                self.assertEqual(records[0]["status"], "failed")

    def test_malformed_http_error_body_does_not_hide_later_scenarios(self) -> None:
        import stochastic_mtp_scenarios as matrix
        from io import BytesIO
        from urllib.error import HTTPError
        for malformed in (b"\xff", b"not JSON", b"{\"error\":null}"):
            with self.subTest(body=malformed):
                calls = []

                def send(url, body, timeout):
                    calls.append(body)
                    if len(calls) == 1:
                        raise HTTPError(url, 400, "bad body", None, BytesIO(malformed))
                    return self.response(body)

                records = matrix.run("http://fixture", "fixture", 1,
                                     scenarios=matrix.SCENARIOS[:2], send=send)
                self.assertEqual(len(calls), 2)
                self.assertEqual(records[0]["status"], "failed")
                self.assertEqual(records[0]["http_status"], 400)
                self.assertEqual(records[1]["status"], "passed")


if __name__ == "__main__":
    unittest.main()
