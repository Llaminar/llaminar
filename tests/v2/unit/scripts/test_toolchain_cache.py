#!/usr/bin/env python3
"""@file test_toolchain_cache.py
@brief Replay dependency identity and OCI admission without compilers or devices.

The fixture repository separates source edits from actual dependency changes.
Real OCI descriptors exercise swapped ISAs, stale inputs, missing/corrupt blobs
and symlink substitution through the same admission used by cloud builds.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import toolchain_cache as cache


def cache_to_types(run: str) -> list[str]:
    """Return the ``type`` of every BuildKit ``--cache-to`` export in a shell step.

    The run text is tokenised like the shell would (line continuations joined,
    quotes removed), so quoted, unquoted and ``--cache-to=`` forms are all seen.
    """
    import shlex
    tokens = shlex.split(run.replace("\\\n", " "), comments=False, posix=True)
    values = []
    for index, token in enumerate(tokens):
        if token == "--cache-to":
            if index + 1 == len(tokens):
                raise AssertionError("--cache-to without a value")
            values.append(tokens[index + 1])
        elif token.startswith("--cache-to="):
            values.append(token.split("=", 1)[1])
    types = []
    for value in values:
        fields = dict(field.split("=", 1) for field in value.split(",") if "=" in field)
        if "type" not in fields:
            raise AssertionError("--cache-to without an explicit type: " + value)
        types.append(fields["type"])
    return types


def oci(layout: Path, admitted: dict, *, architecture: str = "amd64") -> tuple[dict, Path]:
    """Write an actual descriptor graph with small, authenticated layer bytes."""
    (layout / "blobs/sha256").mkdir(parents=True)
    def store(value, kind):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        digest = hashlib.sha256(data).hexdigest()
        path = layout / "blobs/sha256" / digest
        path.write_bytes(data)
        return {"mediaType": kind, "digest": "sha256:" + digest, "size": len(data)}, path
    layer, layer_path = store(b"completed-sdk-and-toolchain", "application/vnd.oci.image.layer.v1.tar")
    config, _ = store({"os": "linux", "architecture": architecture, "config": {"Labels": {
        cache.INPUT_LABEL: admitted["fingerprint"], cache.ISA_LABEL: admitted["cpu_isa"]}}},
        "application/vnd.oci.image.config.v1+json")
    manifest, _ = store({"schemaVersion": 2, "config": config, "layers": [layer]}, cache.MANIFEST_TYPE)
    (layout / "index.json").write_text(json.dumps({"schemaVersion": 2, "manifests": [manifest]}))
    (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    return manifest, layer_path


class ToolchainCacheTests(unittest.TestCase):
    """A declared toolchain authority either admits exact bytes or fails hard."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        for name, data in {"Dockerfile": "FROM scratch AS toolchain\n", ".dockerignore": ".git\n",
                           "requirements.txt": "dependency==1\n", "scripts/docker/seed": "SDK1\n",
                           "scripts/build/guard.py": "policy = 1\n",
                           "cmake/CPUInstructionSet.cmake": "# isa\n",
                           "cmake/OneDNNBuild.cmake": "# onednn\n",
                           "src/source.cpp": "version1\n",
                           "scripts/ci/toolchain_cache.py": "schema = 1\n",
                           ".github/actions/cache-toolchain/action.yml": "name: policy\n"}.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)
        self.tree = self.commit()
        self.policy = patch.object(cache, "ROOT", self.repo)
        self.policy.start()
        self.addCleanup(self.policy.stop)

    def git(self, *arguments):
        """Keep temporary Git state isolated from developer hooks/configuration."""
        return subprocess.check_output(["git", "-C", str(self.repo), *arguments], stderr=subprocess.DEVNULL)

    def commit(self):
        """Publish fixture inputs into the same object database read by admission."""
        self.git("add", ".")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD^{tree}").decode().strip()

    def test_split_jobs_resolve_the_existing_toolchain_cache_keys(self):
        """Run the workflow shell steps against a committed dependency fixture for both ISAs."""
        workflow = ROOT / ".github/workflows/master-image-isa.yml"
        jobs = yaml.safe_load(workflow.read_text())["jobs"]
        commands = [next(step["run"] for step in job["steps"] if step.get("id") == "toolchain-cache")
                    for job in jobs.values()]
        self.assertEqual(commands[0], commands[1])
        script = Path(cache.__file__).read_text()
        (self.repo / "scripts/ci/toolchain_cache.py").write_text(script)
        self.commit()
        for isa in cache.ISAS:
            with self.subTest(isa=isa):
                runner = self.root / isa
                runner.mkdir()
                outputs = runner / "workflow-outputs"
                env = dict(os.environ, RUNNER_TEMP=str(runner), TMPDIR=str(runner),
                           GITHUB_OUTPUT=str(outputs), CPU_ISA=isa)
                ran = subprocess.run(["bash", "-c", commands[0]], env=env, cwd=self.repo,
                                     text=True, capture_output=True, timeout=10)
                self.assertEqual(ran.returncode, 0, ran.stderr)
                original_outputs = runner / "original-outputs"
                cache.prepare(runner / "llaminar-toolchains", isa, original_outputs)
                expected = dict(line.split("=", 1) for line in original_outputs.read_text().splitlines())
                self.assertEqual(dict(line.split("=", 1) for line in outputs.read_text().splitlines()), {
                    "key": expected[f"key_{isa.lower()}"], "path": expected[f"path_{isa.lower()}"],
                })

    def test_sdk_cache_upload_failure_is_independent_of_toolchain_build_status(self):
        """Only publishing intermediate layers can fail independently of the build."""
        action = yaml.safe_load((ROOT / ".github/actions/cache-toolchain/action.yml").read_text())
        steps = action["runs"]["steps"]
        checkpoint = next(step for step in steps if step.get("with", {}).get("target") == "gpu-sdk")
        cache_export = dict(field.split("=", 1) for field in checkpoint["with"]["cache-to"].split(","))
        self.assertEqual(cache_export["type"], "gha")
        self.assertEqual(cache_export.get("ignore-error"), "true")
        for step in steps:
            self.assertFalse(step.get("continue-on-error", False))

    def test_dedicated_avx512_cache_miss_uses_the_persistent_builder(self):
        """A warm AVX512 worker can produce a verified OCI image without a remote SDK round-trip."""
        action = yaml.safe_load((ROOT / ".github/actions/cache-toolchain/action.yml").read_text())
        checkpoint, avx512, avx2, amx = [step for step in action["runs"]["steps"]
                                         if step.get("with", {}).get("target") in {"gpu-sdk", "toolchain"}
                                         and "NEON" not in step["if"]]
        self.assertNotIn("inputs.cpu-isa == 'AVX512'", checkpoint["if"])
        self.assertIn("inputs.cpu-isa == 'both'", checkpoint["if"])
        self.assertIn("inputs.cpu-isa == 'AVX2'", checkpoint["if"])
        self.assertIn("inputs.cpu-isa == 'AMX'", checkpoint["if"])
        self.assertEqual(avx512["with"]["cache-from"], "type=registry,ref=${{ steps.cache.outputs.image }}-avx512")
        self.assertIn("type=oci,", avx512["with"]["outputs"])
        self.assertIn("type=gha,", avx2["with"]["cache-from"])
        self.assertEqual(amx["with"]["build-args"], "LLAMINAR_CPU_ISA=AMX")
        self.assertIn("type=gha,", amx["with"]["cache-from"])

    def test_dependency_key_survives_source_edits_and_rejects_each_dependency_change(self):
        before = cache.identity(self.tree, "AVX512")
        (self.repo / "src/source.cpp").write_text("version2\n")
        tree = self.commit()
        self.assertEqual(cache.identity(tree, "AVX512"), before)
        self.assertNotEqual(cache.identity(tree, "AVX2")["fingerprint"], before["fingerprint"])
        for name in ("Dockerfile", ".dockerignore", "requirements.txt", "scripts/docker/seed", "scripts/build/guard.py",
                     "cmake/CPUInstructionSet.cmake", "cmake/OneDNNBuild.cmake",
                     "scripts/ci/toolchain_cache.py", ".github/actions/cache-toolchain/action.yml"):
            previous = cache.identity(tree, "AVX512")
            with (self.repo / name).open("a") as stream:
                stream.write("changed\n")
            tree = self.commit()
            self.assertNotEqual(cache.identity(tree, "AVX512")["fingerprint"], previous["fingerprint"])

    def test_restricted_context_contains_all_keyed_dependencies_and_no_application_source(self):
        output = self.root / "output"
        cache.prepare(self.root / "prepared", "both", output)
        self.assertTrue((self.root / "prepared/inputs/scripts/docker/seed").is_file())
        self.assertFalse((self.root / "prepared/inputs/src").exists())
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        for isa in ("AVX512", "AVX2"):
            self.assertIn(cache.identity(self.tree, isa)["fingerprint"], values["key_" + isa.lower()])

    def test_neon_cache_admits_only_arm64_and_emits_the_pinned_context(self):
        """Restore a real OCI descriptor graph and pass its exact identity to BuildKit."""
        output = self.root / "output"
        prepared = self.root / "prepared"
        cache.prepare(prepared, "NEON", output)
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        expected = cache.identity(self.tree, "NEON")
        self.assertIn(expected["fingerprint"], values["key_neon"])
        self.assertNotEqual(expected["fingerprint"], cache.identity(self.tree, "AVX2")["fingerprint"])
        foreign = self.root / "foreign"
        oci(foreign, expected)
        with self.assertRaisesRegex(ValueError, "must target linux/arm64"):
            cache.admit(foreign, expected, verify_layers=True)
        layout = Path(values["path_neon"])
        manifest, _ = oci(layout, expected, architecture="arm64")
        with patch.object(sys, "argv", ["toolchain_cache.py", "verify", "--root", str(prepared),
                                        "--cpu-isa", "NEON", "--cache-hit", "true",
                                        "--github-output", str(output)]):
            cache.main()
        receipt = json.loads((prepared / "neon-toolchain.json").read_text())
        self.assertTrue(receipt["cache_restored"])
        self.assertEqual(receipt["manifest"], manifest["digest"])
        context = f"toolchain=oci-layout://{layout}@{manifest['digest']}"
        self.assertIn(f"build_context={context}", output.read_text().splitlines())

    def test_arm64_pr_and_publication_share_the_neon_cache_contract(self):
        """Require authenticated inputs and keep registry writes on trusted master jobs."""
        action = yaml.safe_load((ROOT / ".github/actions/cache-toolchain/action.yml").read_text())
        neon_steps = [step for step in action["runs"]["steps"] if "NEON" in step.get("if", "")]
        restore, checkpoint, toolchain, verify, save = neon_steps
        self.assertEqual(restore["with"], save["with"])
        self.assertEqual(restore["uses"], "actions/cache/restore@v5")
        self.assertEqual(save["uses"], "actions/cache/save@v5")
        self.assertEqual(checkpoint["with"]["target"], "gpu-sdk")
        self.assertIn("scope=llaminar-gpu-sdk-neon", checkpoint["with"]["cache-to"])
        self.assertEqual(toolchain["with"]["target"], "toolchain")
        # A cold toolchain must reuse the checkpointed SDK, not rebuild it.
        self.assertIn("type=gha,scope=llaminar-gpu-sdk-neon,", toolchain["with"]["cache-from"])
        for step in (checkpoint, toolchain):
            self.assertEqual(step["with"]["platforms"], "linux/arm64")
            self.assertIn("LLAMINAR_CUDA_ARCHS=121", step["with"]["build-args"])
            self.assertIn("LLAMINAR_ENABLE_ROCM=OFF", step["with"]["build-args"])
        self.assertIn("--github-output", verify["run"])
        workflows = ROOT / ".github/workflows"
        pr = yaml.load((workflows / "pr-arm64.yml").read_text(), Loader=yaml.BaseLoader)
        publication = yaml.load((workflows / "ci.yml").read_text(), Loader=yaml.BaseLoader)
        pr_steps = [step for job in pr["jobs"].values() for step in job["steps"]]
        publication_steps = publication["jobs"]["master-arm64"]["steps"]
        cache_step = next(step for step in publication_steps if step.get("id") == "toolchain")
        self.assertEqual(cache_step["uses"], "./.github/actions/cache-toolchain")
        self.assertEqual(cache_step["with"]["cpu-isa"], "NEON")
        # The PR prepares NEON exactly as the x86 PR prepares AVX2/AVX512: the
        # shared action on a cache miss, then an authenticated restore per job.
        prepare = next(step for step in pr["jobs"]["toolchain"]["steps"]
                       if step.get("uses") == "./.github/actions/cache-toolchain")
        self.assertEqual(prepare["with"]["cpu-isa"], "NEON")
        for job in ("compile-shards", "build-test-runner"):
            with self.subTest(job=job):
                verify = next(step for step in pr["jobs"][job]["steps"] if step.get("id") == "toolchain-verify")
                self.assertIn("toolchain_cache.py verify", verify["run"])
                self.assertIn("LLAMINAR_DOCKER_TOOLCHAIN_ROOT", verify["run"])
        # The only PR shell build is the ARM register proof; it consumes the verified context.
        pr_builds = [step for step in pr_steps if "docker buildx build" in step.get("run", "")]
        self.assertEqual(len(pr_builds), 1)
        self.assertEqual(pr_builds[0]["env"]["TOOLCHAIN_CONTEXT"],
                         "${{ steps.toolchain-verify.outputs.build_context }}")
        self.assertRegex(pr_builds[0]["run"], r'--build-context "\$TOOLCHAIN_CONTEXT"')
        # No PR step, of any kind, may export to the trusted registry cache, in
        # any spelling (quoted, unquoted or --cache-to=).
        # Allowlist: the only cache a PR may export is the job-scoped gha cache.
        # Action steps' `with: cache-to` values are checked as well as shell runs.
        for step in pr_steps:
            exports = cache_to_types(step.get("run", ""))
            action_cache = step.get("with", {}).get("cache-to", "")
            if action_cache:
                exports += [line.split("type=", 1)[1].split(",", 1)[0]
                            if "type=" in line else "<untyped>"
                            for line in action_cache.splitlines() if line.strip()]
            with self.subTest(step=step.get("name")):
                self.assertTrue(all(kind == "gha" for kind in exports), exports)
        # The test-runner imports the master registry cache read-only, as the x86 PR does.
        stage = next(step for step in pr["jobs"]["build-test-runner"]["steps"]
                     if "--stage-test-runner" in step.get("run", ""))
        self.assertEqual(stage["env"]["LLAMINAR_DOCKER_BUILD_CACHE_ACCESS"], "import-only")
        publish_build = next(step for step in publication_steps if "--cache-to" in step.get("run", ""))
        login = next(step for step in publication_steps if step.get("uses") == "docker/login-action@v4")
        self.assertLess(publication_steps.index(login), publication_steps.index(publish_build))
        self.assertEqual(publish_build["env"]["REGISTRY_CACHE"],
                         "${{ steps.toolchain.outputs.neon-registry-cache }}")
        self.assertIn("--build-context", publish_build["run"])
        self.assertIn("--cache-from", publish_build["run"])
        self.assertIn('--cache-to "type=registry,ref=$REGISTRY_CACHE', publish_build["run"])

    def test_cache_to_parser_sees_every_registry_export_spelling(self):
        """The PR registry-write guard must not be bypassed by quoting or ``=``."""
        for run in ('docker buildx build --cache-to type=registry,ref=x .',
                    'docker buildx build --cache-to "type=registry,ref=$REGISTRY_CACHE,mode=max" .',
                    "docker buildx build \\\n  --cache-to='type=registry,ref=x' .",
                    'docker buildx build --cache-to=type=registry,ref=x .'):
            with self.subTest(run=run):
                self.assertIn("registry", cache_to_types(run))
        self.assertEqual(cache_to_types(
            'docker buildx build --cache-to type=gha,scope=s,mode=max .'), ["gha"])
        self.assertEqual(cache_to_types("echo no cache export"), [])
        # A parameterised type is not provably gha; the allowlist rejects it.
        self.assertEqual(cache_to_types('docker buildx build --cache-to "type=${KIND},ref=x" .'), ["${KIND}"])
        with self.assertRaises(AssertionError):
            cache_to_types("docker buildx build --cache-to ref=x .")

    def test_artifact_survives_source_failure_and_binds_a_new_source_tree_by_digest(self):
        expected = cache.identity(self.tree, "AVX512")
        root = self.root / "artifacts"
        descriptor, _ = oci(root / "avx512", expected)
        # A failed/changed application does not change the completed dependency image.
        (self.repo / "src/source.cpp").write_text("downstream source failed\n")
        source_tree = self.commit()
        with patch.dict(os.environ, {cache.TOOLCHAIN_ROOT_ENV: str(root)}):
            arguments = cache.build_context_arguments("AVX512", source_tree)
        self.assertEqual(arguments, ["--build-context",
            f"toolchain=oci-layout://{root}/avx512@{descriptor['digest']}"])
        (self.repo / "scripts/docker/seed").write_text("SDK2\n")
        source_tree = self.commit()
        with patch.dict(os.environ, {cache.TOOLCHAIN_ROOT_ENV: str(root)}), \
             self.assertRaisesRegex(ValueError, "dependency inputs/ISA"):
            cache.build_context_arguments("AVX512", source_tree)

    def test_artifact_rejects_cross_isa_missing_or_corrupt_layer(self):
        expected = cache.identity(self.tree, "AVX512")
        layout = self.root / "layout"
        _, layer = oci(layout, expected)
        cache.admit(layout, expected, verify_layers=True)
        with self.assertRaisesRegex(ValueError, "dependency inputs/ISA"):
            cache.admit(layout, cache.identity(self.tree, "AVX2"))
        original = layer.read_bytes()
        layer.write_bytes(b"x" * len(original))
        with self.assertRaisesRegex(ValueError, "layer digest mismatch"):
            cache.admit(layout, expected, verify_layers=True)
        layer.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            cache.admit(layout, expected)
        other = self.root / "other"
        other.write_bytes(original)
        layer.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "symlink"):
            cache.admit(layout, expected)

    def test_declared_authority_cannot_silently_build_an_absent_toolchain(self):
        for root in ("", "relative", str(self.root / "absent")):
            with self.subTest(root=root), patch.dict(os.environ, {cache.TOOLCHAIN_ROOT_ENV: root}), \
                 self.assertRaisesRegex(ValueError, "prepared absolute directory"):
                cache.build_context_arguments("AVX512", self.tree)
        with patch.dict(os.environ, {cache.TOOLCHAIN_ROOT_ENV: str(self.root)}), \
             self.assertRaisesRegex(ValueError, "missing"):
            cache.build_context_arguments("AVX512", self.tree)

    def test_invalid_metadata_cannot_substitute_or_redirect_the_cached_image(self):
        expected = cache.identity(self.tree, "AVX512")
        layout = self.root / "layout"
        descriptor, _ = oci(layout, expected)
        index = {"schemaVersion": 2, "manifests": [descriptor]}
        for manifests in ([], [descriptor, descriptor], [{**descriptor, "digest": "../../other"}]):
            with self.subTest(manifests=manifests):
                (layout / "index.json").write_text(json.dumps({**index, "manifests": manifests}))
                with self.assertRaises(ValueError):
                    cache.admit(layout, expected)
        (layout / "index.json").write_text(json.dumps(index))
        manifest = layout / "blobs/sha256" / descriptor["digest"].split(":")[1]
        original = manifest.read_bytes()
        manifest.write_bytes(b"x" * len(original))
        with self.assertRaisesRegex(ValueError, "blob digest mismatch"):
            cache.admit(layout, expected)

    def test_cloud_driver_rejects_bad_toolchain_before_snapshot_or_docker(self):
        """The image pipeline must enforce admission before paying for a build."""
        import run_production_pipeline as pipeline
        source = {"tree": self.tree, "revision": "fixture", "dirty": False}
        with patch.dict(os.environ, {cache.TOOLCHAIN_ROOT_ENV: str(self.root / "absent")}), \
             patch.object(pipeline, "snapshot") as snapshot, \
             patch.object(pipeline, "run") as run, \
             patch.object(pipeline, "image_identity"), \
             self.assertRaisesRegex(ValueError, "prepared absolute directory"):
            pipeline.build(argparse.Namespace(cpu_isa="AVX512"), source, self.root)
        snapshot.assert_not_called()
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
