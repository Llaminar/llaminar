#!/usr/bin/env python3
## @file test_opencode_cell_runtime.py
# @brief Exercise coding-cell ownership and failure frontiers without devices or models.
"""Exercise coding-cell ownership and failure frontiers without devices or models.

The daemon fixture can lose a successful create reply, reject a stop, or return
an unexpected admission result. The real lifecycle must retain those failures,
close independent observers and forbid successors until every native owner is
proven retired. Existing app validators authenticate the synthetic client report.
"""
from contextlib import ExitStack, nullcontext
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tests/v2/e2e/server'))
sys.path.insert(0, str(Path(__file__).parent))
import opencode_cell_runtime as runtime
from retired_prefix_archive import reclaim
from test_opencode_certification_evidence import finished_report


def configuration(backend='ROCm', policy='dynamic'):
    """Small typed inventory fixture; no HTTP stress flags enter production argv."""
    return {'e2e': {'context_length': 8192, 'readiness_timeout_seconds': 30,
                    'cell_timeout_seconds': {'AVX512': 60, 'AVX2': 60},
                    'planning': {'mode': 'auto', 'strategy': 'tp',
                                 'device_counts': {backend.lower(): 2}, 'mpi_ranks': 1}},
            'benchmark': {'schema': 1, 'policy': 'production_defaults', 'context_length': 8192,
                          'args': ['--placement', 'auto', '--strategy', 'tp',
                                   '--devices', backend.lower() + ':2']},
            'runtime': {'generation': {'mtp_policy': policy, 'mtp_verify_mode': 'speculative-sampling'}}}


class ContainerOwnershipTests(unittest.TestCase):
    """A client failure cannot erase a native resource that may already exist."""

    def test_lost_create_reply_still_requires_native_retirement(self):
        owners = runtime.ContainerOwners()
        with patch.object(runtime, 'command', side_effect=subprocess.TimeoutExpired(['docker'], 30)):
            with self.assertRaises(subprocess.TimeoutExpired):
                owners.create('owned', ['image'])
        self.assertEqual(owners.identities, {'owned': None})
        self.assertIn('--init', owners.commands['owned'])
        with patch.object(runtime.docker_paths, 'inspect_owned_container', return_value={'Id': 'a' * 64}), \
             patch.object(runtime, 'retire_owned', return_value={'Running': False, 'Pid': 0}) as retire:
            self.assertTrue(owners.close()['passed'])
        retire.assert_called_once_with('owned')

    def test_only_daemon_proved_absent_unacknowledged_create_is_safe(self):
        owners = runtime.ContainerOwners({'owned': None})
        with patch.object(runtime.docker_paths, 'inspect_owned_container', return_value=None):
            self.assertTrue(owners.close()['passed'])
        for failure in (ValueError('foreign name'), OSError('daemon unavailable')):
            with self.subTest(failure=failure), patch.object(runtime.docker_paths,
                    'inspect_owned_container', side_effect=failure):
                self.assertFalse(owners.close()['passed'])
        owners.identities['owned'] = 'a' * 64
        failure = subprocess.CalledProcessError(1, ['docker', 'inspect', 'owned'],
                                               output='Error: No such object: owned')
        with patch.object(runtime, 'retire_owned', side_effect=failure):
            self.assertFalse(owners.close()['passed'])

    def test_failure_does_not_skip_other_owned_resources(self):
        owners = runtime.ContainerOwners({'first': 'a' * 64, 'second': 'b' * 64})
        def retire(name):
            if name == 'first':
                raise OSError('daemon unreachable')
            return {'Running': False, 'Pid': 0}
        with patch.object(runtime, 'retire_owned', side_effect=retire) as action:
            result = owners.close()
        self.assertFalse(result['passed'])
        self.assertEqual(set(result['retired']), {'second'})
        self.assertEqual(action.call_count, 2)
        with self.assertRaisesRegex(ValueError, 'unowned'):
            owners.retire('unrelated')

    def test_unknown_admission_never_becomes_a_smaller_context(self):
        self.assertEqual(runtime.admission_outcome(0, '--dry-run complete: preflight validation passed'),
                         runtime.AdmissionOutcome.ACCEPTED)
        self.assertEqual(runtime.admission_outcome(1, 'Memory plan validation failed'),
                         runtime.AdmissionOutcome.CAPACITY_REJECTED)
        for code, log in [(139, 'Memory plan validation failed'), (1, 'failed to initialize graph'),
                          (0, ''), (137, '--dry-run complete: preflight validation passed')]:
            with self.subTest(code=code, log=log), self.assertRaises(ValueError):
                runtime.admission_outcome(code, log)

    def test_fixed_head_capacity_requires_a_complete_positive_bom_deficit(self):
        """A real fixed-head rejection is capacity; crashes and partial quotes are not."""
        marker = 'Explicit fixed head native ranges exceed complete frozen PMA capacity;'
        # Retained PP8 failure: the ordinary dry-run capacity message differs
        # from the generic MemoryPlan boundary, but carries exact PMA totals.
        quote = (' rank=0;device=ROCm:6 total=34261230328 incremental=34261230328'
                 ' available=34261172224 deficit_bytes=58104')
        other = ('; rank=0;device=ROCm:7 total=34261235564 incremental=34261235564'
                 ' available=34261172224 deficit_bytes=63340')
        self.assertEqual(runtime.admission_outcome(1, '[ERROR] ' + marker + quote + other),
                         runtime.AdmissionOutcome.CAPACITY_REJECTED)
        for code, log in (
                (139, marker + quote), (0, marker + quote), (1, marker),
                (1, marker + ' deficit_bytes=58104'),
                (1, marker + quote.replace('58104', '0')),
                (1, marker + quote.replace('58104', '58105')),
                (1, marker + quote.replace('total=34261230328', 'total=1')),
                (1, marker + quote + other.replace('63340', '0')),
                (1, marker + quote + '\n' + marker),
                (1, 'failed to initialize graph' + quote)):
            with self.subTest(code=code, log=log), self.assertRaises(ValueError):
                runtime.admission_outcome(code, log)

    def test_auto_overlay_capacity_requires_a_limited_physical_resource(self):
        """Replay a TP4 context rejection, including a mix of fitting and limiting owners."""
        phase = "Planning publication step threw: 'planning-selection.select': "
        reason = ("No automatic candidate fits the complete physical admission: "
                  "No complete ExpertOverlay candidate graph fits: ExpertOverlay tier 'tier_0' "
                  "cannot admit its fallback remainder for layer 29: requested 512 experts under the complete physical BOM")
        quote = ("; resource='overlay-rank=0;device=ROCm:0' device=ROCm:0"
                 " requires_additional_bytes=972800 remaining_bytes=402712 usable_bytes=34261172224")
        peer = quote.replace('ROCm:0', 'ROCm:1').replace('remaining_bytes=402712', 'remaining_bytes=1000000')
        message = phase + reason + quote
        for line in (message, message + peer):
            self.assertEqual(runtime.admission_outcome(1, '[ERROR] [0] ' + line),
                             runtime.AdmissionOutcome.CAPACITY_REJECTED)
        for code, log in ((139, message), (1, reason + quote), (1, phase + reason + peer),
                          (1, phase + reason), (1, message + peer.replace(' usable_bytes=', ' missing=')),
                          (1, message.replace('usable_bytes=34261172224', 'usable_bytes=7')),
                          (1, message.replace('planning-selection.select', 'device.prepare')),
                          (1, phase + reason + '; resolved tier maximum=8 experts' + quote)):
            with self.subTest(code=code, log=log), self.assertRaises(ValueError):
                runtime.admission_outcome(code, log)

    def test_frozen_overlay_capacity_requires_the_typed_complete_bom(self):
        """Replay the physical rejection at the R12 40,704-token adjacent context."""
        marker = ("Failed to freeze MoE expert overlay plan from model metadata: ExpertOverlay has no "
                  "resident captured-prefill shape with complete expert coverage under the physical BOM: "
                  "ExpertOverlay capacity step threw: 'overlay-candidate.complete-bom': ")
        reason = ("ExpertOverlay tier 'tier_0' cannot admit its fallback remainder for layer 48: "
                  "requested 512 experts under the complete physical BOM")
        quote = ("; resource='overlay-rank=0;device=ROCm:0' device=ROCm:0 requires_additional_bytes=1305600 "
                 "remaining_bytes=150744 usable_bytes=34261172224 fixed_bytes=9005277480")
        peer = quote.replace('ROCm:0', 'ROCm:1').replace('remaining_bytes=150744', 'remaining_bytes=1400000')
        message = marker + reason + quote + peer
        echoed = '[ERROR] [0] ' + message + '\n[ERROR] [0] --dry-run preflight failed: ' + message
        for log in (message, echoed):
            self.assertEqual(runtime.admission_outcome(1, log), runtime.AdmissionOutcome.CAPACITY_REJECTED)
        for code, log in ((137, echoed), (1, marker + reason),
                          (1, marker + reason + peer),
                          (1, message.replace('overlay-candidate.complete-bom', 'device.initialize')),
                          (1, message.replace('remaining_bytes=150744', 'remaining_bytes=1305600')),
                          (1, message.replace('usable_bytes=34261172224', 'usable_bytes=7')),
                          (1, message + quote.replace(' usable_bytes=', ' missing=')),
                          (1, marker + reason + '; resolved tier maximum=8 experts' + quote),
                          (1, message + '\n' + message.replace('requires_additional_bytes=1305600',
                                                                  'requires_additional_bytes=1400000'))):
            with self.subTest(code=code, log=log), self.assertRaises(ValueError):
                runtime.admission_outcome(code, log)

    def test_failed_helper_retirement_cannot_replace_operator_cancellation(self):
        owners = runtime.ContainerOwners()
        interrupted = KeyboardInterrupt('cancelled')
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(runtime, 'command', return_value='a' * 64), \
             patch.object(runtime.subprocess, 'run', side_effect=interrupted), \
             patch.object(owners, 'remove', side_effect=OSError('daemon unavailable')):
            with self.assertRaises(KeyboardInterrupt) as caught:
                runtime.run_retired(owners, 'owned', ['image'], log=Path(temporary) / 'helper.log')
        self.assertIs(caught.exception, interrupted)
        self.assertEqual(owners.identities, {'owned': 'a' * 64})
        self.assertIn('retirement remains unproven', ' '.join(interrupted.__notes__))

    def test_fast_helper_uses_complete_daemon_logs_not_truncated_attach_output(self):
        owners = runtime.ContainerOwners()
        retired = {'Running': False, 'Pid': 0, 'Status': 'exited', 'ExitCode': 0,
                   'OOMKilled': False, 'Error': ''}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(owners, 'create'), patch.object(owners, 'remove'), \
             patch.object(runtime, 'require_retired', return_value=retired), \
             patch.object(runtime.subprocess, 'run', side_effect=[
                 subprocess.CompletedProcess(['docker', 'start'], 0, 'truncated', ''),
                 subprocess.CompletedProcess(['docker', 'logs'], 0, '{"complete":true}\n', 'diagnostic\n')]) as run:
            log = Path(temporary) / 'helper.log'
            result, state = runtime.run_retired(owners, 'owned', ['image'], log=log, input_text='request')
            self.assertEqual(result.stdout, '{"complete":true}\n')
            self.assertEqual(result.stderr, 'diagnostic\n')
            self.assertEqual(log.read_text(), result.stdout + result.stderr)
        self.assertEqual(state, retired)
        self.assertIn('--interactive', run.call_args_list[0].args[0])
        self.assertEqual(run.call_args_list[0].kwargs['input'], 'request')
        self.assertEqual(run.call_args_list[1].args[0], ['docker', 'logs', 'owned'])

    def test_helper_cannot_retire_a_preexisting_owners_name(self):
        owners = runtime.ContainerOwners({'owned': 'a' * 64})
        with patch.object(owners, 'remove') as remove, self.assertRaises(ValueError):
            runtime.run_retired(owners, 'owned', ['image'], log=Path('/unused.log'))
        remove.assert_not_called()
        self.assertEqual(owners.identities, {'owned': 'a' * 64})

    def test_selected_policy_and_full_reasoning_budget_are_retained(self):
        for backend in ('CPU', 'CUDA', 'ROCm'):
            for policy in ('off', 'dynamic', 'depth_1', 'depth_15'):
                config = configuration(backend, policy)
                cell = runtime.CodingCell('sha256:' + 'a' * 64, config, backend,
                                          Path('/model/model.gguf'), Path('/results'))
                args = cell.server_arguments(131072)
                self.assertEqual(args[1:1 + len(config['benchmark']['args'])], config['benchmark']['args'])
                self.assertEqual(args[args.index('--context-length') + 1], '131072')
                self.assertNotIn('--mtp', args)
                with self.assertRaises(ValueError):
                    cell.server_arguments(32768)
        for policy in ('unknown', 'depth_0', 'depth_01', None):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                runtime.generation_policy(configuration(policy=policy))


class EvidenceCollectionTests(unittest.TestCase):
    """Serving filters retain both required evidence and forbidden operations."""

    def test_transfer_domains_preserve_unknown_semantic_operations(self):
        """An unknown readback must remain visible regardless of its producer."""
        for domain in ('backend', 'heterogeneous_collective', 'transfer', 'sampling',
                       'mtp', 'moe_rebalance', 'moe_overlay_activation_epoch'):
            self.assertIn(domain, runtime.PERF_STATS_FAMILIES)
            for name in ('unexpected_d2h', 'unexpected_host_bridge',
                         'unexpected_host_materialization', 'host_logits_access'):
                with self.subTest(domain=domain, name=name):
                    record = {'domain': domain, 'name': name, 'kind': 'counter',
                              'device': 'cuda:0', 'phase': 'decode', 'rank': 0,
                              'count': 1, 'value': 1, 'tags': {}}
                    # Broad domain selection must preserve unknown names. The
                    # real production validator, not a success-counter oracle,
                    # then decides whether this transfer is authorized.
                    retained = [record] if domain in runtime.PERF_STATS_FAMILIES else []
                    result = runtime.validate_gpu_host_transfer_policy(
                        retained, device_kinds=frozenset({'cuda'}))
                    self.assertIsNotNone(result.error)
                    self.assertIn(name, result.forbidden_operations)

    def test_serving_collection_excludes_detailed_cpu_geometry(self):
        self.assertNotIn('kernel', runtime.PERF_STATS_FAMILIES)
        self.assertNotIn('cpu_moe_grouped_rows', runtime.PERF_STATS_FAMILIES)
        self.assertNotIn('moe_overlay_participant_graph', runtime.PERF_STATS_FAMILIES)
        self.assertIn('kernel.cpu_fa2_parallel_plan_executions', runtime.PERF_STATS_FAMILIES)
        self.assertIn('collective.native_vocabulary_allgather_graph_nodes', runtime.PERF_STATS_FAMILIES)
        self.assertIn('collective.native_shard_argmax_allgather_graph_nodes', runtime.PERF_STATS_FAMILIES)
        self.assertIn('physical_memory', runtime.PERF_STATS_FAMILIES)
        self.assertIn('forward_graph', runtime.PERF_STATS_FAMILIES)

    def test_coding_cell_emits_cpuset_cpus_when_declared(self):
        cell = runtime.CodingCell('sha256:' + 'a' * 64, configuration(), 'ROCm',
                                  Path('/models/model.gguf'), Path('/tmp/out'),
                                  env=(('ROCR_VISIBLE_DEVICES', '1,2,3,4'),),
                                  cpuset_cpus='28-55')
        self.assertEqual(cell.env_arguments(), ['--cpuset-cpus', '28-55', '--env', 'ROCR_VISIBLE_DEVICES=1,2,3,4'])
        with self.assertRaisesRegex(ValueError, 'immutable image'):
            runtime.CodingCell('sha256:' + 'a' * 64, configuration(), 'ROCm',
                               Path('/models/model.gguf'), Path('/tmp/out'), cpuset_cpus='bad;cpu')


class CellLifetimeTests(unittest.TestCase):
    """Drive the real lifetime through independent faults and retirement ordering."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        temporary = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.output = Path(temporary) / 'cell'
        self.cell = runtime.CodingCell('sha256:' + 'a' * 64, configuration(), 'ROCm',
                                      Path(temporary) / 'model.gguf', self.output)
        self.containers, self.events = {}, []
        self.client_version = runtime.QUALIFIED_CLIENT_VERSION
        self.client_error = self.stop_error = self.create_error = self.admission_error = self.collective_error = None
        self.stats = {'model': 'Qwen-fixture',
                      'configuration': {'context_tokens': 131072, 'prefix_cache': {
                          'ram_budget_bytes_per_participant': runtime.RAM_MIB * 1024**2,
                          'disk_budget_bytes': runtime.DISK_MIB * 1024**2}},
                      'prefix_cache': {'storage': {'tiers': {
                          'ram': {'capacity_bytes': runtime.RAM_MIB * 2 * 1024**2},
                          'disk': {'capacity_bytes': runtime.DISK_MIB * 1024**2}}}}}
        for name, effect in [('command', self.command), ('admit_context', self.admit),
                             ('fresh_observation', self.observation), ('metadata', self.metadata),
                             ('runtime_evidence', lambda *_: {'passed': True}),
                             ('assess_observations', lambda **_: {'passed': True})]:
            self.stack.enter_context(patch.object(runtime, name, side_effect=effect))
        self.stack.enter_context(patch.object(runtime.docker_paths, 'device_args', return_value=[]))
        self.stack.enter_context(patch.object(runtime.docker_paths, 'mounts', return_value=[]))
        self.stack.enter_context(patch.object(runtime.docker_paths, 'inspect_owned_container',
            side_effect=lambda name: {'Id': 'a' * 64} if name in self.containers else None))
        self.stack.enter_context(patch.object(runtime, 'RuntimeStatsObserver', return_value=nullcontext()))
        participant = SimpleNamespace(device='ROCm:0')
        rank = SimpleNamespace(rank=0, pid=123, start_ticks=45, devices=[participant])
        calls = [{'domain': 'tp_raw_allgather_runtime', 'name': 'calls', 'rank': 0,
                  'value': 1, 'device': 'ROCm:0', 'tags': {'backend': 'rccl', 'degree': '2'}}]
        self.stack.enter_context(patch.object(runtime, 'bind_native_ranks', return_value=(rank,)))
        self.stack.enter_context(patch.object(runtime, 'bind_discovery_membership',
            return_value=SimpleNamespace(processes=(rank,))))
        self.stack.enter_context(patch.object(runtime, 'collect_and_publish_ranked_perf_stats',
                                            return_value={'records': calls}))
        self.stack.enter_context(patch.object(runtime.subprocess, 'run', side_effect=self.process))
        self.stack.enter_context(patch.object(runtime.subprocess, 'Popen', side_effect=self.launch))
        self.stack.enter_context(patch.object(runtime, 'urlopen', side_effect=self.shutdown))

    def command(self, args, **kwargs):
        """Model native Docker state independently from the controller's flags."""
        self.events.append(tuple(args))
        if args == [self.cell.opencode, '--version']:
            return self.client_version + '\n'
        if args[0] != 'docker':
            return ''  # Independent driver diagnostics are covered separately.
        action = args[1]
        if action == 'create':
            name = args[args.index('--name') + 1]
            self.containers[name] = {'Running': False, 'Pid': 0, 'Status': 'created',
                                     'ExitCode': 0, 'Error': '', 'OOMKilled': False}
            if self.create_error:
                raise self.create_error
            return ('b' if name.endswith('-resources') else 'a') * 64
        if action == 'exec':
            self.assertTrue(args[2].endswith('-resources'))
            self.assertTrue(self.containers[args[2]]['Running'])
            self.assertEqual(args[3:5], ['python3', '/scripts/collective_runtime_binding.py'])
            self.assertEqual(json.loads(args[5]), [{'pid': 123, 'start_ticks': 45}])
            if self.collective_error is not None:
                raise self.collective_error
            return json.dumps({'processes': [
                {'pid': 123, 'start_ticks': 45, 'mappings': {'rocm': ['fixture executable map']}}]})
        name = args[-1]
        if action == 'inspect':
            return json.dumps([{'State': self.containers[name]}])
        if action == 'start':
            self.containers[name].update(Running=True, Pid=123, Status='running')
            return name
        if action == 'wait':
            if name.endswith('-resources'):
                observer = json.loads((self.output / 'resource-controller.json').read_text())
                self.assertTrue(observer['complete'])
                self.assertFalse(json.loads((self.output / 'controller.json').read_text())['complete'])
                self.assertFalse(self.containers[name.removesuffix('-resources')]['Running'])
                self.containers[name].update(Running=False, Pid=0, Status='exited')
            return '0'
        if action == 'stop':
            if self.stop_error:
                raise self.stop_error
            self.containers[name].update(Running=False, Pid=0, Status='exited')
            return name
        if action == 'run':
            return json.dumps({'passed': True, 'archives': []})
        if action == 'rm':
            self.assertFalse(self.containers[name]['Running'])
            return name
        raise AssertionError(args)

    def admit(self, cell, name, devices, owners):
        """Publish a fixed admitted context, or leave one failed probe owned."""
        if self.admission_error:
            owners.create(name + '-admit', ['image'])
            self.containers[name + '-admit'].update(Running=True, Pid=123, Status='running')
            raise self.admission_error
        return {'context_tokens': 131072}

    def observation(self, output, identity, **kwargs):
        """Create bounded host metadata without /proc access or GPU probes."""
        resource = output / 'resources'
        resource.mkdir(exist_ok=True)
        (resource / 'observations.jsonl').write_text('{}\n')
        return {'observed': time.time(), 'boot_id': 'fixture', 'cells': {
            'app': {'stats_observation': {'stats': self.stats},
                    'processes': [{'comm': 'llaminar2', 'pid': 123, 'start_ticks': 45}]}}}

    def metadata(self, url, route='/stats'):
        """The mock transport exposes the same admitted model/cache identity."""
        return {'status': 'ok'} if route == '/health' else self.stats

    def process(self, args, **kwargs):
        """Retain full authentic phase prompts through the existing app validator."""
        if args[0] == 'docker':
            self.containers[args[-1]].update(Running=False, Pid=0, Status='exited')
            return subprocess.CompletedProcess(args, 0, json.dumps({'passed': True,
                'payload_read_bytes': 0, 'remaining_entries': 0, 'archives': []}), '')
        if args[1].endswith('opencode_tool_stress.py'):
            if self.client_error:
                raise self.client_error
            directory = self.output / 'app'
            directory.mkdir()
            (directory / 'stress.json').write_text(json.dumps(finished_report()))
        else:
            self.assertTrue(args[1].endswith('opencode_native_audit.py'))
            directory = self.output / 'native-audit'
            directory.mkdir()
            (directory / 'result.json').write_text(json.dumps({
                'complete': True, 'passed': True, 'joined_responses': 30,
                'verified_native_calls': 21, 'changed_responses': 0, 'changes': []}))
        self.assertNotIn('timeout', kwargs)
        return SimpleNamespace(returncode=0)

    def launch(self, args, **kwargs):
        """Create a client or log follower without sharing their distinct lifetimes."""
        if args[0] != 'docker':
            self.assertTrue(kwargs['start_new_session'])
            self.process(args, **kwargs)
        return MagicMock(**{'wait.return_value': 0, 'poll.return_value': 0})

    def shutdown(self, request, **kwargs):
        """The server acknowledges shutdown before Docker observes native exit."""
        for name, state in self.containers.items():
            if not name.endswith('-resources'):
                state.update(Running=False, Pid=0, Status='exited')
        from io import BytesIO
        response = BytesIO(b'{"status":"shutting_down"}')
        response.status = 202
        return response

    def test_stock_client_rejected_before_device_or_model_admission(self):
        self.client_version = '1.18.34'
        with self.assertRaisesRegex(ValueError, 'OpenCode cell requires'):
            runtime.run_app(self.cell)
        self.assertEqual(self.events, [(self.cell.opencode, '--version')])
        runtime.admit_context.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_collective_observer_error_preserved_through_retirement(self):
        self.collective_error = ValueError('foreign RCCL mapping')
        result = runtime.run_app(self.cell)
        self.assertTrue(result['native_retired'] and result['observer_retired'])
        self.assertFalse(result['passed'])
        self.assertIn("workload: ValueError('foreign RCCL mapping')", result['errors'])
        self.assertFalse(any('collective runtime binding:' in error for error in result['errors']))

    def test_complete_only_after_native_and_observer_retirement(self):
        result = runtime.run_app(self.cell)
        self.assertTrue(result['passed'], result['errors'])
        self.assertTrue(result['complete'])
        self.assertEqual(result['app']['completed_phases'], 10)
        self.assertTrue(all(not state['Running'] for state in self.containers.values()))
        serving_commands = [args for args in result['command']
                            if isinstance(args, str) and args.startswith('LLAMINAR_PERF_STATS_FILTER=')]
        self.assertEqual(serving_commands,
                         ['LLAMINAR_PERF_STATS_FILTER=' + ','.join(runtime.PERF_STATS_FAMILIES)])

    def test_failed_audit_preserved_while_other_audits_finish(self):
        with patch.object(runtime, 'runtime_evidence', side_effect=ValueError('graph mismatch')):
            result = runtime.run_app(self.cell)
        self.assertFalse(result['passed'])
        self.assertIn('graph mismatch', repr(result['errors']))
        self.assertIn('app', result)
        self.assertTrue(result['owned_containers']['passed'])
        self.assertTrue(any('finish' in event for event in self.events))

    def test_cancelled_client_closes_owned_resources_and_reraises(self):
        self.client_error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            runtime.run_app(self.cell)
        result = json.loads((self.output / 'controller.json').read_text())
        self.assertFalse(result['passed'])
        self.assertTrue(result['owned_containers']['passed'])
        self.assertTrue(all(not state['Running'] for state in self.containers.values()))

    def test_shutdown_flush_can_outlive_administrative_command_timeout(self):
        """A successful RAM-to-disk flush may take longer than daemon administration."""
        waits = []

        def wait_for_flush(args, **kwargs):
            """Model a 45-second flush without sleeping or starting a native server."""
            if args[:2] == ['docker', 'wait'] and not args[-1].endswith('-resources'):
                timeout = kwargs.get('timeout', 30)
                waits.append(timeout)
                if timeout is not None and timeout < 45:
                    raise subprocess.TimeoutExpired(args, timeout)
            return self.command(args, **kwargs)

        with patch.object(runtime, 'command', side_effect=wait_for_flush):
            result = runtime.run_app(self.cell)
        self.assertTrue(result['passed'], result['errors'])
        self.assertEqual(waits, [None])
        self.assertTrue(result['normal_shutdown'])
        self.assertTrue(result['native_retired'] and result['observer_retired'])

    def test_cancelled_shutdown_retires_writers_before_reraising(self):
        """Cancellation during a long flush still closes every native owner and observer."""
        interrupted = KeyboardInterrupt('cancel during shutdown flush')

        def acknowledge_flush(request, **kwargs):
            """Acknowledge shutdown while the native writer remains live."""
            response = self.shutdown(request, **kwargs)
            for name, state in self.containers.items():
                if not name.endswith('-resources'):
                    state.update(Running=True, Pid=123, Status='running')
            return response

        def cancel_wait(args, **kwargs):
            """Interrupt only the serving process's first normal retirement wait."""
            if args[:2] == ['docker', 'wait'] and not args[-1].endswith('-resources'):
                raise interrupted
            return self.command(args, **kwargs)

        with patch.object(runtime, 'urlopen', side_effect=acknowledge_flush), \
             patch.object(runtime, 'command', side_effect=cancel_wait), \
             self.assertRaises(KeyboardInterrupt) as caught:
            runtime.run_app(self.cell)
        self.assertIs(caught.exception, interrupted)
        result = json.loads((self.output / 'controller.json').read_text())
        self.assertTrue(result['complete'])
        self.assertFalse(result['passed'])
        self.assertTrue(result['owned_containers']['passed'])
        self.assertTrue(result['native_retired'] and result['observer_retired'])
        self.assertTrue(all(not state['Running'] for state in self.containers.values()))
        self.assertTrue(any('finish' in event for event in self.events))

    def test_failed_admission_owner_prevents_any_successor(self):
        self.admission_error = ValueError('admission failed')
        self.stop_error = OSError('daemon did not retire probe')
        with self.assertRaisesRegex(RuntimeError, 'no successor'):
            runtime.run_app(self.cell)
        result = json.loads((self.output / 'controller.json').read_text())
        self.assertFalse(result['passed'])
        self.assertFalse(result['owned_containers']['passed'])

    def test_create_reply_loss_keeps_cleanup_ownership(self):
        self.create_error = subprocess.TimeoutExpired(['docker', 'create'], 30)
        result = runtime.run_app(self.cell)
        self.assertFalse(result['passed'])
        self.assertTrue(result['owned_containers']['passed'])
        self.assertEqual(len(result['owned_containers']['retired']), 1)

    def test_mpi_session_guardian_parent_is_excluded_from_collective_binding_observation(self):
        base_observation = self.observation

        def observation_with_guardian(output, identity, **kwargs):
            obs = base_observation(output, identity, **kwargs)
            obs['cells']['app']['processes'] = [
                {'comm': 'llaminar2', 'pid': 90, 'start_ticks': 40, 'drm_clients': []},
                {'comm': 'llaminar_mpi_se', 'pid': 95, 'ppid': 90, 'start_ticks': 42},
                *obs['cells']['app']['processes'],
            ]
            return obs

        with patch.object(runtime, 'fresh_observation', side_effect=observation_with_guardian):
            result = runtime.run_app(self.cell)
        self.assertTrue(result['passed'], result.get('errors'))


class RetiredArchiveTests(unittest.TestCase):
    """A complete matrix keeps only metadata; cache bytes are never read to reclaim them."""

    def test_payload_unlinked_without_reading_or_following_external_symlinks(self):
        retirement = {'passed': True, 'errors': {}, 'retired': {
            'native': {'Running': False, 'Pid': 0, 'Status': 'exited'}}}
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            archive = parent / 'archive'
            archive.mkdir()
            outside = parent / 'outside'
            outside.write_text('keep')
            blocks = archive / 'model.kvcache.blocks'
            blocks.mkdir()
            (blocks / 'payload.kvblock').write_bytes(b'payload')
            (archive / 'alias').symlink_to(outside)
            (archive / 'model.kvcache').write_bytes(b'journal')
            with patch.object(Path, 'open', side_effect=AssertionError('cache payload opened')):
                result = reclaim(archive, retirement)
            self.assertEqual(result['payload_read_bytes'], 0)
            self.assertEqual(result['remaining_entries'], 0)
            self.assertEqual(outside.read_text(), 'keep')

    def test_missing_or_live_retirement_leaves_every_byte_owned(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary)
            payload = archive / 'payload.kvblock'
            payload.write_bytes(b'live')
            states = [{}, {'passed': True, 'errors': {}, 'retired': {}},
                      {'passed': True, 'errors': {}, 'retired': {'native': {
                          'Running': True, 'Pid': 123, 'Status': 'running'}}},
                      {'passed': False, 'errors': {'native': 'daemon error'}, 'retired': {}}]
            for state in states:
                with self.subTest(state=state), self.assertRaises(ValueError):
                    reclaim(archive, state)
                self.assertEqual(payload.read_bytes(), b'live')


if __name__ == '__main__':
    unittest.main()
