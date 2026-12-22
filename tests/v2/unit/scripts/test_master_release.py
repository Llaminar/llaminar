#!/usr/bin/env python3
## @file test_master_release.py
# @brief Device-free trunk-based master release lineage, certification and ruleset regressions.
"""Device-free trunk-based master release lineage, certification and ruleset regressions.

Temporary Git histories authenticate real protected-master ancestry and tree
behavior. Metadata fixtures never claim numerical, hardware or image qualification.
"""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts/ci'))
import release_source
import publish_master_release as release
import apply_master_ruleset as rules
import wait_for_master_image_gate as wait
import yaml


class MasterReleaseTests(unittest.TestCase):
    """Trunk-based master releases require protected master ancestry and complete certification."""

    def test_release_source_admits_master_ancestor_and_rejects_unmerged_side_branch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root, text=True).strip()
            git('init', '-q', '-b', 'master')
            git('config', 'user.name', 'Test')
            git('config', 'user.email', 'test@example.com')
            (root / 'source').write_text('a')
            git('add', 'source')
            git('commit', '-qm', 'master source')
            certified = git('rev-parse', 'HEAD')
            git('update-ref', 'refs/remotes/origin/master', certified)
            with patch.object(release_source, 'ROOT', root):
                receipt = release_source.admit('Llaminar/llaminar', certified, 'origin/master')
                (root / 'source').write_text('b')
                git('commit', '-qam', 'later master commit')
                tip = git('rev-parse', 'HEAD')
                git('update-ref', 'refs/remotes/origin/master', tip)
                self.assertEqual(
                    release_source.validate(receipt, 'Llaminar/llaminar', certified,
                                            git('rev-parse', certified + '^{tree}')),
                    certified)
                # An unmerged side-branch commit outside origin/master must be rejected.
                git('checkout', '-q', '-b', 'side', certified)
                (root / 'source').write_text('unmerged')
                git('commit', '-qam', 'side commit')
                unmerged = git('rev-parse', 'HEAD')
                with self.assertRaisesRegex(ValueError, 'outside protected master'):
                    release_source.admit('Llaminar/llaminar', unmerged, 'origin/master')
                fake = deepcopy(receipt)
                fake['master_revision'] = unmerged
                with self.assertRaisesRegex(ValueError, 'outside the protected branch'):
                    release_source.validate(fake, 'Llaminar/llaminar', certified, receipt['source_tree'])

    def test_historical_master_publication_requires_protected_master_ancestry(self):
        revision = 'a' * 40
        branch = {'commit': {'sha': 'b' * 40}}
        run = {'id': 42, 'head_sha': revision, 'head_branch': 'master', 'event': 'push',
               'status': 'completed', 'conclusion': 'success'}
        with patch.object(wait, 'github_json', side_effect=[branch, {'status': 'ahead'}, {'workflow_runs': [run]}]):
            self.assertEqual(wait.wait_for_image_gate('Llaminar/llaminar', revision, 1, allow_ancestor=True), 42)
        with patch.object(wait, 'github_json', side_effect=[branch, {'status': 'diverged'}]), self.assertRaises(ValueError):
            wait.wait_for_image_gate('Llaminar/llaminar', revision, 1, allow_ancestor=True)

    def test_certification_workflow_graph_and_vetted_tag_release_contract(self):
        workflows = ROOT / '.github/workflows'
        # Retired develop and rc/* workflows must stay deleted.
        for retired in ('branch-policy.yml', 'develop-pr.yml', 'develop-pr-tests.yml',
                        'develop-pr-arm64.yml', 'develop-auto-merge.yml',
                        'develop-image-isa.yml', 'master-pr-certification.yml'):
            self.assertFalse((workflows / retired).exists(), f'retired workflow still present: {retired}')

        workflow = yaml.load((workflows / 'release-certification.yml').read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow['on']), {'push', 'workflow_dispatch'})
        rc_patterns = workflow['on']['push']['tags']
        self.assertIn('v*-rc.*', rc_patterns)
        self.assertIn('[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].*-rc.*', rc_patterns)
        jobs = workflow['jobs']
        self.assertEqual(set(jobs), {'source', 'certify', 'promote', 'documentation', 'readme'})
        self.assertEqual(jobs['certify']['needs'], ['source'])
        self.assertEqual(jobs['certify']['runs-on'], ['llaminar-xeon'])
        self.assertEqual(jobs['certify']['concurrency']['group'], 'llaminar-xeon-gpu-gate')
        self.assertEqual(jobs['promote']['needs'], ['source', 'certify'])
        self.assertEqual(jobs['documentation']['needs'], ['promote'])
        self.assertEqual(jobs['documentation']['uses'], './.github/workflows/docs.yml')
        self.assertEqual(jobs['readme']['needs'], ['source', 'promote'])
        names = {job['name'] for job in jobs.values()}
        self.assertEqual(set(rules.RELEASE_CERTIFICATION_PHASES), names)
        commands = '\n'.join(s.get('run', '') for j in jobs.values() for s in j.get('steps', []))
        self.assertIn('--allow-ancestor', commands)
        self.assertIn('scripts/ci/run_rc_qfn_certification.py certify', commands)
        self.assertIn('scripts/ci/promote_rc_release.py', commands)
        self.assertIn('scripts/ci/publish_release_readme.py', commands)
        self.assertNotIn(':develop', commands)
        self.assertNotIn('--model-kld-canaries', commands)
        self.assertNotIn('run_published_image_suite.py e2e', commands)
        self.assertNotIn('run_model_parity_e2e.py', commands)
        self.assertNotIn('lfs pull', commands)

        release_wf = yaml.load((workflows / 'release.yml').read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(set(release_wf['on']), {'push', 'workflow_dispatch'})
        self.assertIn('v*', release_wf['on']['push']['tags'])
        self.assertIn('!*-rc.*', release_wf['on']['push']['tags'])
        release_text = (workflows / 'release.yml').read_text()
        self.assertNotIn("rc/", release_text)
        self.assertNotIn(":develop", release_text)
        self.assertIn("!contains(github.ref_name, '-rc.')", release_text)
        self.assertIn("scripts/ci/publish_master_release.py", release_text)
        self.assertIn("scripts/ci/publish_pr_high_water.py", release_text)

    def test_release_tag_accepts_vetted_semver_and_dated_tags_and_rejects_duplicates(self):
        sha = 'a' * 40
        existing = [{'tag_name': '2026-12-14.1', 'draft': False, 'target_commitish': 'b' * 40,
                     'published_at': '2026-12-14T10:00:00Z'}]
        self.assertEqual(release.release_tag('2026-12-14', existing, sha, explicit_tag='v1.2.0'),
                         ('v1.2.0', '2026-12-14.1'))
        self.assertEqual(release.release_tag('2026-12-14', existing, sha),
                         ('2026-12-14.2', '2026-12-14.1'))
        with self.assertRaisesRegex(ValueError, 'unsupported release tag'):
            release.release_tag('2026-12-14', existing, sha, explicit_tag='develop')
        with self.assertRaisesRegex(ValueError, 'already published'):
            release.release_tag('2026-12-14', existing, sha, explicit_tag='2026-12-14.1')

    def test_master_ruleset_protects_trunk_only_and_retires_develop_and_rc(self):
        original_owner = dict(
            name='Owner approval', target='branch', enforcement='active', bypass_actors=[],
            conditions={'ref_name': {'include': ['refs/heads/master', 'refs/heads/develop', 'refs/heads/rc/**'],
                                     'exclude': []}},
            rules=[{'type': 'pull_request', 'parameters': {'required_approving_review_count': 1,
                    'required_reviewers': [{'reviewer': {'type': 'Team', 'id': 1}}]}}])
        cleaned = rules.proposed_owner_ruleset(original_owner)
        self.assertEqual(cleaned['conditions']['ref_name']['include'], ['refs/heads/master'])
        clone = rules.master_owner_policy(cleaned, 42)
        self.assertEqual(clone['conditions']['ref_name'], {'include': [rules.MASTER_REF], 'exclude': []})
        self.assertEqual(clone['bypass_actors'], [{'actor_type': 'Integration', 'actor_id': 42,
                                                   'bypass_mode': 'exempt'}])
        with self.assertRaises(ValueError):
            rules.master_owner_policy(cleaned, rules.GITHUB_ACTIONS_APP_ID)
        with self.assertRaises(ValueError):
            rules.master_owner_policy({**cleaned, 'rules': [*cleaned['rules'], {'type': 'required_status_checks'}]}, 42)
        with self.assertRaises(ValueError):
            rules.verify_policy({**clone, 'enforcement': 'disabled'}, clone)


    def test_release_aliases_are_movable_per_isa_and_never_shadow_pins(self):
        """metadata-action `latest` follows the release grammar's -avx2 suffix."""
        repository, sha = 'Llaminar/llaminar', 'a' * 40
        image = 'ghcr.io/llaminar/llaminar'
        self.assertEqual(release.release_alias_tags(repository, [f'{image}:latest'], 'AVX512'),
                         [f'{image}:latest'])
        self.assertEqual(release.release_alias_tags(repository, [f'{image}:latest'], 'AVX2'),
                         [f'{image}:latest-avx2'])
        for defect in ('ghcr.io/other/repo:latest', f'{image}:master', f'{image}:master-{sha}',
                       f'{image}:sha-{sha}', f'{image}:2026-01-01.1', f'{image}:v1.2.3', f'{image}:-x'):
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                release.release_alias_tags(repository, [defect], 'AVX512')

        evidence = {'pair': {'images': {isa: {'id': f'sha256:{isa}', 'registry_ref': f'{image}@{isa}'}
                                        for isa in release.suite.ISAS}}}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(release.subprocess, 'run') as gh, \
             patch.object(release, 'promote_tag') as promote:
            release.publish(repository, sha, '2026-01-01.1', Path(temporary) / 'notes.md', [],
                            evidence, False, [f'{image}:latest'])
        calls = [(call.args[0], call.kwargs['immutable']) for call in promote.call_args_list]
        expected = []
        for isa in release.suite.ISAS:
            tagged, pinned, _ = release.master_image_tags(repository, sha, '2026-01-01.1', isa)
            suffix = '-avx2' if isa == 'AVX2' else ''
            expected += [(tagged, True), (pinned, True), (f'{image}:latest{suffix}', False)]
        self.assertEqual(calls, expected)
        # The release is published only after every image alias resolved.
        self.assertIn('--draft=false', gh.call_args_list[-1].args[0])

    def test_release_cli_rejects_invalid_aliases_before_any_side_effect(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(release, 'git') as git:
            output = Path(temporary) / 'out'
            with self.assertRaises(SystemExit):
                release.main(['--repository', 'Llaminar/llaminar', '--master-sha', 'a' * 40,
                              '--output', str(output),
                              '--extra-tags', 'ghcr.io/llaminar/llaminar:sha-' + 'a' * 40])
            git.assert_not_called()
            self.assertFalse(output.exists())

if __name__ == '__main__':
    unittest.main()
