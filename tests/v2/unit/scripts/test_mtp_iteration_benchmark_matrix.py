#!/usr/bin/env python3
"""Regression tests for the MTP iteration benchmark matrix wrapper."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
import textwrap


REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / "scripts" / "run_mtp_iteration_benchmark_matrix.sh"
# The script notes `git status` in its metadata, which no test here reads. Its
# search for untracked files takes a second per run on a slow checkout, such as
# a bind mount, and these tests run the script about twenty times. It must not
# lock the index either: a test killed at its time limit would leave the lock.
os.environ.update(GIT_OPTIONAL_LOCKS="0", GIT_CONFIG_COUNT="1",
                  GIT_CONFIG_KEY_0="status.showUntrackedFiles", GIT_CONFIG_VALUE_0="no")


class MTPIterationBenchmarkMatrixTest(unittest.TestCase):
    def run_matrix(
        self,
        variants: str,
        *,
        allow_partial: bool = False,
        topologies: str = "single",
        models: str = "dense",
        perfstats: bool = False,
        gpu_stage_timing: bool = False,
        mtp_request_batch: int | str = 1,
    ) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dense = tmp_path / "dense.gguf"
            moe = tmp_path / "moe.gguf"
            dense.write_text("dense fixture\n", encoding="utf-8")
            moe.write_text("moe fixture\n", encoding="utf-8")
            cmd = [
                str(SCRIPT),
                "--dry-run",
                "--binary",
                "/bin/true",
                "--dense-model",
                str(dense),
                "--moe-model",
                str(moe),
                "--topologies",
                topologies,
                "--devices",
                "cpu:0",
                "--models",
                models,
                "--modes",
                "greedy",
                "--variants",
                variants,
                "--mtp-request-batch",
                str(mtp_request_batch),
                "--output-dir",
                str(tmp_path / "out"),
            ]
            if allow_partial:
                cmd.append("--allow-partial-variants")
            if perfstats:
                cmd.append("--perfstats")
            if gpu_stage_timing:
                cmd.append("--gpu-stage-timing")
            return subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

    def test_dynamic_requires_fixed_depth_neighbors(self) -> None:
        result = self.run_matrix("baseline,fixed_d1,dynamic")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dynamic matrix rows require", result.stderr)
        self.assertIn("fixed_d2", result.stderr)
        self.assertIn("fixed_d3", result.stderr)

    def test_dynamic_accepts_full_iteration_variant_shape(self) -> None:
        result = self.run_matrix("baseline,fixed_d1,fixed_d2,fixed_d3,dynamic")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dry-run:", result.stdout)

    def test_fixed_depth_sweep_covers_the_production_range(self) -> None:
        """The offline economics sweep must not silently stop at depth three."""
        for depth in range(1, 16):
            with self.subTest(depth=depth):
                result = self.run_matrix(f"fixed_d{depth}")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"--mtp-draft-tokens {depth} ", result.stdout)
                self.assertIn("--mtp-depth-policy fixed", result.stdout)
        for depth in (0, 16, -1):
            result = self.run_matrix(f"fixed_d{depth}")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("fixed MTP depth must be in [1, 15]", result.stderr)

    def test_dynamic_uses_the_learned_start_and_production_capacity(self) -> None:
        """Timing an authored small envelope would not measure dynamic defaults."""
        result = self.run_matrix("dynamic", allow_partial=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for override in ("--mtp-draft-tokens", "--mtp-max-draft-tokens",
                         "--mtp-initial-draft-tokens"):
            self.assertNotIn(override, result.stdout)

    def test_partial_variant_escape_is_explicit(self) -> None:
        result = self.run_matrix("baseline,dynamic", allow_partial=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dry-run:", result.stdout)
        self.assertIn("--mtp-depth-policy dynamic", result.stdout)
        self.assertIn("--mtp-min-draft-tokens 1", result.stdout)
        self.assertNotIn("--mtp-initial-draft-tokens", result.stdout)

    def test_localtp_rocm_topology_uses_tp_devices_without_single_device_flag(self) -> None:
        result = self.run_matrix(
            "baseline",
            topologies="localtp_rocm2",
            models="dense",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--tp-devices rocm:0\\,rocm:1", result.stdout)
        self.assertIn("--tp-scope rank_local", result.stdout)
        self.assertIn("--backend rccl", result.stdout)
        self.assertNotIn(" -d ", result.stdout)

    def test_localpp_rocm_topology_uses_named_domains(self) -> None:
        result = self.run_matrix(
            "baseline",
            topologies="localpp_rocm2",
            models="dense",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--pipeline-parallelism-degree 2", result.stdout)
        self.assertIn("--define-domain stage0=rocm:0\\;scope=rank_local\\;owner=0", result.stdout)
        self.assertIn("--pp-stage 0=stage0:0-31", result.stdout)
        self.assertIn("--pp-stage 1=stage1:32-63", result.stdout)
        self.assertNotIn(" -d ", result.stdout)

    def test_nodelocaltp_topology_uses_auto_inventory_constraints(self) -> None:
        """The planner owns rank/domain wiring for the requested two CPU endpoints."""
        result = self.run_matrix(
            "baseline",
            topologies="nodelocaltp_cpu2",
            models="dense",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--mpi-procs 2", result.stdout)
        self.assertIn("--only-backends cpu", result.stdout)
        self.assertIn("--auto-device-counts cpu=2", result.stdout)
        self.assertIn("--only-strategies tp", result.stdout)
        self.assertNotIn("--device-map", result.stdout)
        self.assertNotIn("--backend", result.stdout)
        self.assertNotIn(" -d ", result.stdout)

    def test_nodelocaltp_topology_accepts_moe_models(self) -> None:
        """MoE needs the planner's explicit domain, not retired implicit cross-rank TP."""
        result = self.run_matrix(
            "baseline",
            topologies="nodelocaltp_cpu2",
            models="moe",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--only-backends cpu", result.stdout)
        self.assertIn("--auto-device-counts cpu=2", result.stdout)
        self.assertIn("--only-strategies tp", result.stdout)
        self.assertNotIn("--device-map", result.stdout)
        self.assertNotIn("--tensor-parallelism-degree", result.stdout)
        self.assertIn("moe.gguf", result.stdout)

    def test_tiered_routed_expert_topology_uses_explicit_policy_flags(self) -> None:
        result = self.run_matrix(
            "baseline",
            topologies="routed_expert_tiered_rocm2_cpu2",
            models="moe",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--moe-routed-expert-placement tiered-overlay", result.stdout)
        self.assertIn("--moe-routed-expert-continuation-domain qwen36_moe_rocm_hot", result.stdout)
        self.assertIn("qwen36_moe_rocm_hot=rocm:0\\,rocm:1", result.stdout)
        self.assertIn("qwen36_moe_cpu_cold=cpu:0\\,cpu:1", result.stdout)
        self.assertIn("cold@qwen36_moe_cpu_cold\\;priority=1", result.stdout)
        self.assertNotIn(" -d ", result.stdout)

    def test_topology_model_mismatch_fails_fast(self) -> None:
        result = self.run_matrix(
            "baseline",
            topologies="localpp_rocm2",
            models="moe",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("topology 'localpp_rocm2' is not supported for model 'moe'", result.stderr)

    def test_gpu_stage_timing_requires_perfstats_output(self) -> None:
        result = self.run_matrix(
            "fixed_d1",
            gpu_stage_timing=True,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--gpu-stage-timing requires --perfstats", result.stderr)

    def test_gpu_stage_timing_sets_perfstats_env_for_mtp_rows(self) -> None:
        result = self.run_matrix(
            "fixed_d1",
            perfstats=True,
            gpu_stage_timing=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("LLAMINAR_PERF_STATS_JSON=", result.stdout)
        self.assertIn("LLAMINAR_PERF_STATS_GPU_STAGE_TIMING=1", result.stdout)

    def test_mtp_request_batch_is_forwarded_to_mtp_variants(self) -> None:
        result = self.run_matrix(
            "fixed_d1",
            mtp_request_batch=4,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--mtp-max-request-batch 4", result.stdout)

    def test_mtp_request_batch_rejects_non_positive_values(self) -> None:
        result = self.run_matrix(
            "fixed_d1",
            mtp_request_batch=0,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--mtp-request-batch must be a positive integer", result.stderr)

    def test_baseline_summary_row_matches_header_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dense = tmp_path / "dense.gguf"
            dense.write_text("dense fixture\n", encoding="utf-8")
            fake_binary = tmp_path / "fake_llaminar2"
            fake_binary.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    out=""
                    while [[ $# -gt 0 ]]; do
                      if [[ "$1" == "--benchmark-json-output" ]]; then
                        out="$2"
                        shift 2
                      else
                        shift
                      fi
                    done
                    cat > "${out}" <<'JSON'
                    {"success":true,"throughput_tokens_per_sec":{"decode":10.0,"overall":20.0},"tokens":{"prefill":1,"decode":1},"config":{"mtp_depth_policy":"fixed","mtp_draft_tokens":1},"mtp":{}}
                    JSON
                    """
                ),
                encoding="utf-8",
            )
            fake_binary.chmod(0o755)
            output_dir = tmp_path / "out"
            result = subprocess.run(
                [
                    str(SCRIPT),
                    "--binary",
                    str(fake_binary),
                    "--dense-model",
                    str(dense),
                    "--devices",
                    "cpu:0",
                    "--models",
                    "dense",
                    "--modes",
                    "greedy",
                    "--variants",
                    "baseline",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=REPO_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            lines = (output_dir / "summary.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            header = lines[0].split("\t")
            row = lines[1].split("\t")
            self.assertEqual(len(header), len(row))
            self.assertGreaterEqual(len(header), 120)
            self.assertEqual(len(header), len(set(header)))
            self.assertIn("topology", header)
            self.assertEqual(row[header.index("topology")], "single")
            self.assertEqual(row[header.index("device")], "cpu:0")
            for required_column in (
                "generated_policy",
                "min_depth",
                "max_depth",
                "request_batch",
                "depth_updates",
                "depth_promotions",
                "depth_demotions",
                "depth_windows",
                "last_depth_reason",
                "stochastic_physical_verify_rows",
                "stochastic_semantic_verify_rows",
                "stochastic_post_reject_rows",
                "stochastic_seeded_device_threshold_rows",
                "condition_skipped_pending",
                "pending_condition_rows",
                "first_token_pending_condition_rows",
                "stochastic_distribution_build_gpu_ms",
                "stochastic_distribution_batch_build_gpu_ms",
                "stochastic_processed_rows_build_gpu_ms",
                "resident_outcome_enqueue_ms",
                "resident_outcome_host_bridge_ms",
                "stochastic_batch_gpu_reducer_ms",
                "first_sidecar_prelaunch_ms",
                "first_sidecar_prelaunches",
                "first_sidecar_prelaunch_reuses",
                "first_sidecar_prelaunch_drops",
                "first_sidecar_prelaunch_discarded_complete",
                "first_sidecar_resident_ready_inputs",
                "first_sidecar_resident_condition_inputs",
                "sidecar_device_token_inputs",
                "sidecar_device_token_inputs_from_host",
                "sidecar_device_token_inputs_from_device",
                "outcome_catchup_plan_ms",
                "transaction_plan_ms",
                "host_state_adoption_ms",
                "transaction_output_commit_ms",
                "stochastic_batch_d2h_sync_ms",
                "stochastic_batch_d2h_enqueue_ms",
                "stochastic_batch_d2h_wait_ms",
                "bridge_stream_create_ms",
                "bridge_stream_creations",
                "bridge_stream_reuses",
                "main_decode_graph_replay_gpu_ms",
                "main_verifier_graph_replay_gpu_ms",
                "main_verifier_stage_sample_gpu_ms",
                "main_verifier_moe_expert_ffn_gpu_ms",
                "main_verifier_moe_router_gpu_ms",
                "main_verifier_gdn_projection_gpu_ms",
                "main_verifier_gdn_recurrence_gpu_ms",
                "main_verifier_attention_gpu_ms",
                "main_verifier_lm_head_gpu_ms",
                "sidecar_graph_replay_gpu_ms",
                "sidecar_replay_reset_ms",
                "sidecar_replay_reset_after_spec_publication",
                "sidecar_replay_preserved_for_spec_publication",
            ):
                self.assertIn(required_column, header)
            self.assertEqual(row[header.index("depth_updates")], "0")
            self.assertEqual(row[header.index("last_depth_reason")], "")
            self.assertEqual(row[header.index("generated_policy")], "false")
            self.assertEqual(row[header.index("request_batch")], "1")

    def test_policy_features_match_live_controller_denominators(self) -> None:
        """Do not train on tested-token acceptance or include TTFT in decode."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.gguf"
            model.write_text("fixture")
            fake = root / "llaminar2"
            result_json = {
                "success": True,
                "throughput_tokens_per_sec": {"decode": 999, "overall": 888},
                "tokens": {"decode": 256, "prefill": 512},
                "mtp": {"draft_steps": 100, "accepted_tokens": 60,
                        "rejected_tokens": 5, "acceptance_rate": 60 / 65},
                "iterations": [
                    {"throughput_tokens_per_sec": {"decode_after_prefill": rate}}
                    for rate in (200, 100, 300)
                ],
            }
            fake.write_text("#!/usr/bin/env python3\nimport json, sys\n"
                "from pathlib import Path\n"
                "output = sys.argv[sys.argv.index('--benchmark-json-output') + 1]\n"
                f"Path(output).write_text({json.dumps(json.dumps(result_json))})\n")
            fake.chmod(0o755)
            result = subprocess.run([
                str(SCRIPT), "--binary", str(fake), "--moe-model", str(model),
                "--devices", "rocm:0", "--models", "moe", "--modes", "stochastic",
                "--variants", "baseline,fixed_d1", "--output-dir", str(root / "out"),
            ], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (root / "out/summary.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(float(row["decode_tps"]), 200)
                self.assertEqual(float(row["acceptance_pct"]), 60)
                self.assertEqual(float(row["speedup_vs_baseline"]), 1)

    def test_perfstats_rows_emit_ranked_stage_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dense = tmp_path / "dense.gguf"
            dense.write_text("dense fixture\n", encoding="utf-8")
            fake_binary = tmp_path / "fake_llaminar2"
            fake_binary.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    out=""
                    while [[ $# -gt 0 ]]; do
                      if [[ "$1" == "--benchmark-json-output" ]]; then
                        out="$2"
                        shift 2
                      else
                        shift
                      fi
                    done
                    cat > "${out}" <<'JSON'
                    {"success":true,"throughput_tokens_per_sec":{"decode":10.0,"overall":20.0},"tokens":{"prefill":1,"decode":1},"config":{"mtp_depth_policy":"fixed","mtp_draft_tokens":1},"mtp":{}}
                    JSON
                    if [[ -n "${LLAMINAR_PERF_STATS_JSON:-}" ]]; then
                      cat > "${LLAMINAR_PERF_STATS_JSON}" <<'JSON'
                    {
                      "schema": "llaminar.perf_stats.v1",
                      "records": [
                        {
                          "kind": "timer",
                          "domain": "stage_gpu",
                          "name": "type.MOE_EXPERT_FFN",
                          "phase": "decode",
                          "device": "CUDA:0",
                          "tags": {
                            "context": "main_verifier",
                            "source": "stage_timeline",
                            "stage_count": "40"
                          },
                          "count": 3,
                          "total_ms": 12.5,
                          "avg_us": 4166.6
                        },
                        {
                          "kind": "timer",
                          "domain": "mtp",
                          "name": "condition_forward",
                          "phase": "decode",
                          "count": 2,
                          "total_ms": 7.25,
                          "avg_us": 3625.0
                        },
                        {
                          "kind": "timer",
                          "domain": "stage_gpu",
                          "name": "type.MOE_ROUTER",
                          "phase": "prefill",
                          "count": 99,
                          "total_ms": 99.0
                        },
                        {
                          "kind": "counter",
                          "domain": "stage_gpu",
                          "name": "graph_replay_plan_stage_types",
                          "phase": "decode",
                          "value": 120,
                          "tags": {
                            "context": "main_verifier",
                            "source": "segmented_graph_capture",
                            "segment_type": "capturable",
                            "stage_type": "MOE_EXPERT_FFN"
                          }
                        }
                      ]
                    }
                    JSON
                    fi
                    """
                ),
                encoding="utf-8",
            )
            fake_binary.chmod(0o755)
            output_dir = tmp_path / "out"
            result = subprocess.run(
                [
                    str(SCRIPT),
                    "--binary",
                    str(fake_binary),
                    "--dense-model",
                    str(dense),
                    "--devices",
                    "cpu:0",
                    "--models",
                    "dense",
                    "--modes",
                    "greedy",
                    "--variants",
                    "fixed_d1",
                    "--perfstats",
                    "--gpu-stage-timing",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=REPO_ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            lines = (output_dir / "stage_summary.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            header = lines[0].split("\t")
            first = lines[1].split("\t")
            second = lines[2].split("\t")
            third = lines[3].split("\t")
            self.assertEqual(header[:5], ["topology", "device", "model", "mode", "variant"])
            self.assertEqual(first[header.index("name")], "type.MOE_EXPERT_FFN")
            self.assertEqual(first[header.index("context")], "main_verifier")
            self.assertEqual(first[header.index("total_ms")], "12.5")
            self.assertEqual(first[header.index("stage_count")], "40")
            self.assertEqual(first[header.index("source")], "stage_timeline")
            self.assertEqual(second[header.index("name")], "condition_forward")
            self.assertEqual(second[header.index("total_ms")], "7.25")
            self.assertEqual(third[header.index("name")], "graph_replay_plan_stage_types.MOE_EXPERT_FFN")
            self.assertEqual(third[header.index("context")], "main_verifier")
            self.assertEqual(third[header.index("count")], "120")
            self.assertEqual(third[header.index("stage_count")], "120")
            self.assertEqual(third[header.index("source")], "segmented_graph_capture")
            self.assertNotIn("type.MOE_ROUTER", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
