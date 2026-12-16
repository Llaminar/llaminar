# @file test_arm_envelope_checks.py
# @brief Exercise failure aggregation and immutable build evidence without ARM execution.
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from arm_envelope_checks import run


class EnvelopeChecks(unittest.TestCase):
    def test_workflow_exports_cached_proofs_without_loading_an_image(self):
        """Each matrix cell runs one envelope in one source/toolchain-bound BuildKit export."""
        workflow = (Path(__file__).resolve().parents[2] /
                    '.github/workflows/pr-arm64.yml').read_text()
        step = workflow.split('      - name: Compile and verify the ${{ matrix.envelope.isa }} '
                              '${{ matrix.envelope.configuration }} register proof\n', 1)[1]
        step = step.split('      - name: Retain the register proof evidence\n', 1)[0]
        self.assertEqual(step.count('docker buildx build'), 1)
        self.assertNotIn('docker run', step)
        self.assertNotIn('--load', step)
        self.assertIn('FROM toolchain AS proofs', step)
        self.assertIn('ARG ARM_ENVELOPE_MANIFEST_SHA256', step)
        self.assertIn('--build-arg "ARM_ENVELOPE_MANIFEST_SHA256=$manifest_sha"', step)
        self.assertIn('COPY --from=proofs /evidence/ /', step)
        self.assertIn('--cache-from type=gha,scope=llaminar-arm-envelope-proofs-${{ matrix.envelope.id }}', step)
        self.assertIn('--cache-to type=gha,scope=llaminar-arm-envelope-proofs-${{ matrix.envelope.id }}', step)
        self.assertIn('/envelope-source /evidence "$ENVELOPE_ISA" "$ENVELOPE_CONFIGURATION"', step)
        self.assertIn('--output "type=local,dest=', step)
        self.assertIn('[[ "$proof_status" == 0 ]]', step)

    def test_exported_failure_status_cannot_admit_a_failed_proof(self):
        """Export diagnostics on failure while enforcing its status on the host."""
        import subprocess
        for code in (0, 1, 7, 127):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                status = Path(directory) / 'exit-code'
                result = subprocess.run(
                    ['bash', '-c', 'bash -c "exit $1"; status=$?; printf "%s\\n" "$status" > "$2"',
                     'proof-export', str(code), str(status)], check=False)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(status.read_text(), f'{code}\n')
                gate = subprocess.run(
                    ['bash', '-c', 'read -r proof_status < "$1"; [[ "$proof_status" == 0 ]]',
                     'proof-gate', str(status)], check=False)
                self.assertEqual(gate.returncode, int(code != 0))

    def test_one_selected_envelope_runs_alone_and_unknown_selections_fail(self):
        from arm_envelope_checks import ENVELOPES
        self.assertEqual(len(ENVELOPES), 4)
        seen = []
        def execute(command, **_):
            seen.append(command)
            return SimpleNamespace(returncode=0)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(run('.', directory, execute, test_identity=True,
                                 envelopes=(('NEON_I8MM', 'Release'),)), 0)
            attempt, = Path(directory).iterdir()
            stages = json.loads((attempt / 'stages.json').read_text())
        self.assertEqual({(r['isa'], r['configuration']) for r in stages}, {('NEON_I8MM', 'Release')})
        self.assertEqual(len(stages), 3)
        for selection in ((), (('NEON', 'Release'),), (('NEON_I8MM', 'Debug'),)):
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as directory, \
                    self.assertRaises(ValueError):
                run('.', directory, execute, test_identity=True, envelopes=selection)

    def test_stage_controls(self):
        for failure in (None, 0, 1, 2, 'missing'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                calls = []
                def execute(command, **kwargs):
                    index = len(calls)
                    calls.append(command)
                    if command[0] == 'cmake' and '--build' in command:
                        proof = Path(command[2]) / 'cpu_native_tile_registers'
                        proof.mkdir(parents=True)
                        (proof / 'driver.json').write_text('build')
                    if command[0] == 'ctest':
                        (Path(command[2]) / 'cpu_native_tile_registers/driver.json').write_text('verify')
                    if failure == 'missing':
                        raise FileNotFoundError('missing tool')
                    return SimpleNamespace(returncode=int(index % 3 == failure))
                self.assertEqual(run('.', directory, execute, test_identity=True), int(failure is not None))
                attempt, = Path(directory).iterdir()
                records = json.loads((attempt / 'stages.json').read_text())
                self.assertEqual(len(records), 12)
                self.assertEqual(len({(r['isa'], r['configuration']) for r in records}), 4)
                self.assertEqual(len(list(attempt.glob('*.log'))), 12)
                self.assertTrue((attempt / 'identity.json').exists())
                for snapshot in attempt.glob('*-build-evidence'):
                    witness = snapshot / 'cpu_native_tile_registers/driver.json'
                    if witness.exists():
                        self.assertEqual(witness.read_text(), 'build')
                self.assertIn('-DCMAKE_MAKE_PROGRAM:FILEPATH=', ' '.join(calls[0]))

    def test_source_and_manifest_tampering(self):
        import hashlib
        import os
        from unittest.mock import patch
        from arm_envelope_checks import source_identity
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = root / 'header.h'
            header.write_text('original')
            manifest = root / 'arm-envelope-manifest.json'
            manifest.write_text(json.dumps(dict(commit='a'*40, tree='b'*40, files={'header.h': {'sha256': hashlib.sha256(header.read_bytes()).hexdigest()}})))
            (root / 'arm-envelope.Dockerfile').write_text('FROM toolchain')
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            with patch.dict(os.environ, ARM_ENVELOPE_MANIFEST_SHA256=digest):
                self.assertEqual(source_identity(root)['tree'], 'b'*40)
                header.write_text('tampered')
                with self.assertRaisesRegex(ValueError, 'source mismatch'):
                    source_identity(root)
                manifest.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'manifest digest'):
                    source_identity(root)

    def test_identity_failure_records_every_cell_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            def execute(*args, **kwargs):
                self.fail('invalid identity must not execute stages')
            self.assertEqual(run('.', directory, execute, test_identity=False), 1)
            attempt, = Path(directory).iterdir()
            records = json.loads((attempt / 'stages.json').read_text())
            self.assertEqual(len(records), 12)
            self.assertTrue(all(r['returncode'] and r['status'] == 'skipped-after-failure' for r in records))

    def test_identity_admission_truth_table(self):
        from arm_envelope_checks import identity_bound
        for compiler, source, expected in ((True, True, True), (True, False, False),
                                           (False, True, False), (False, False, False)):
            with self.subTest(compiler=compiler, source=source):
                self.assertIs(identity_bound(compiler, source), expected)

    def test_noncanonical_compiler_with_authenticated_source(self):
        import hashlib
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            root.mkdir()
            (root / 'arm-envelope.Dockerfile').write_text('FROM toolchain')
            manifest = root / 'arm-envelope-manifest.json'
            manifest.write_text(json.dumps(dict(commit='a'*40, tree='b'*40, files={})))
            compiler = Path(directory) / 'noncanonical-compiler'
            compiler.write_text('#!/bin/sh\necho noncanonical compiler\n')
            compiler.chmod(0o755)
            calls = []
            def execute(command, **kwargs):
                calls.append(command)
                raise FileNotFoundError('diagnostic missing compiler')
            with patch.dict(os.environ, ARM_ENVELOPE_MANIFEST_SHA256=hashlib.sha256(manifest.read_bytes()).hexdigest(), CC=str(compiler), CXX=str(compiler)):
                self.assertEqual(run(root, Path(directory) / 'out', execute), 1)
            attempt, = (Path(directory) / 'out').iterdir()
            identity = json.loads((attempt / 'identity.json').read_text())
            self.assertTrue(identity['source_bound'])
            self.assertFalse(identity['compiler_bound'])
            self.assertNotIn('source_error', identity)
            self.assertEqual(len(calls), 1)
            records = json.loads((attempt / 'stages.json').read_text())
            self.assertEqual(len(records), 12)
            self.assertTrue(all(r['status'] == 'skipped-after-failure' and r['returncode'] for r in records))

    def test_exact_inventory_and_symlink_targets(self):
        import hashlib
        import os
        from unittest.mock import patch
        from arm_envelope_checks import source_identity
        for change in ('extra', 'commit', 'symlink'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'header').write_text('data')
                (root / 'link').symlink_to('header')
                (root / 'arm-envelope.Dockerfile').write_text('FROM toolchain')
                manifest = dict(commit='a'*40, tree='b'*40, files={'header': {'sha256': hashlib.sha256(b'data').hexdigest()}, 'link': {'symlink': 'header'}})
                if change == 'commit':
                    manifest['commit'] = 'invalid'
                path = root / 'arm-envelope-manifest.json'
                path.write_text(json.dumps(manifest))
                if change == 'extra':
                    (root / 'extra').write_text('extra')
                if change == 'symlink':
                    (root / 'link').unlink()
                    (root / 'link').symlink_to('other')
                with patch.dict(os.environ, ARM_ENVELOPE_MANIFEST_SHA256=hashlib.sha256(path.read_bytes()).hexdigest()):
                    with self.assertRaises(ValueError):
                        source_identity(root)

    def test_failed_attempt_is_host_readable(self):
        import os
        from types import SimpleNamespace
        # The reader changes identity, so neither TMPDIR nor Python's cached
        # temporary root may place this fixture below a private ancestor.
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            Path(directory).chmod(0o755)
            def execute(*args, **kwargs):
                return SimpleNamespace(returncode=7)
            self.assertEqual(run('.', directory, execute, test_identity=False), 1)
            attempt, = Path(directory).iterdir()
            self.assertEqual(attempt.stat().st_mode & 0o777, 0o755)
            self.assertTrue(all(path.stat().st_mode & 0o004 for path in attempt.rglob('*') if path.is_file()))
            if os.name == 'posix' and os.geteuid() == 0:
                # Exercise real Linux DAC with a root-created failed attempt,
                # not root's ability to read its own private output.
                for ancestor in (Path(directory), *Path(directory).resolve().parents):
                    self.assertTrue(
                        ancestor.stat().st_mode & 0o001,
                        f'unprivileged reader fixture ancestor is not world-traversable: {ancestor}')
                child = os.fork()
                if child == 0:
                    try:
                        os.setgroups([])
                        os.setgid(65534)
                        os.setuid(65534)
                        for path in Path(directory).rglob('*'):
                            if path.is_file():
                                path.read_bytes()
                        os._exit(0)
                    except BaseException:
                        import traceback
                        traceback.print_exc()
                        os._exit(1)
                _, status = os.waitpid(child, 0)
                self.assertEqual(os.waitstatus_to_exitcode(status), 0,
                                 'unprivileged reader could not read failed-attempt artifacts')

    def test_failed_attempt_is_host_readable_with_private_tmpdir(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir='/tmp') as private:
            Path(private).chmod(0o700)
            # tempfile caches its selected root independently of the environment.
            # Bind both so this reproduces a root runner with a private TMPDIR.
            with patch.dict(os.environ, TMPDIR=private), patch.object(tempfile, 'tempdir', private):
                self.test_failed_attempt_is_host_readable()
            self.assertEqual(Path(private).stat().st_mode & 0o777, 0o700)
            self.assertEqual(list(Path(private).iterdir()), [])
