"""CPU contract tests plus opt-in genuine Docker/pytest integration cases."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codealign import pytest_runner as r


def phase(when, outcome='passed', **extra):
    return {'phase': when, 'outcome': outcome, **extra}


def result(nodes=None, requested=None):
    nodes = nodes or [{'node_id': 'test_solution.py::test_ok', 'status': 'pass', 'passed': True,
                        'phases': [phase('setup'), phase('call'), phase('teardown')]}]
    collected = [n['node_id'] for n in nodes]
    selected = [n for n in collected if requested is None or n in requested]
    missing = sorted(set(requested or []) - set(collected))
    status = r.overall_status(nodes, selected, missing, [], [], 0)
    return {'schema_version': 1, 'backend': 'pytest', 'pytest_version': r.PYTEST_VERSION,
        'status': status, 'exit_code': 0, 'scope': 'all' if requested is None else 'selected',
        'collected_node_ids': collected, 'selected_node_ids': selected, 'missing_node_ids': missing,
        'nodes': nodes, 'collection_errors': [], 'collection_skips': [], 'requested_all_passed': status == 'pass',
        'all_collected_passed': bool(nodes) and status == 'pass' and all(n['passed'] for n in nodes)}


class PytestContractTests(unittest.TestCase):
    def test_full_pass_requires_all_three_completed_phases(self):
        self.assertEqual(r.node_status([phase('setup'), phase('call'), phase('teardown')]), 'pass')
        self.assertEqual(r.node_status([phase('setup'), phase('call')]), 'incomplete_execution')
        self.assertEqual(r.node_status([phase('setup'), phase('call'), phase('call'), phase('teardown')]), 'incomplete_execution')

    def test_skip_xfail_xpass_get_no_credit(self):
        cases = [(phase('setup', 'skipped'), 'skipped'),
                 (phase('call', 'skipped', wasxfail=True), 'xfail'),
                 (phase('call', wasxfail=True), 'xpass'),
                 (phase('call', 'failed', strict_xpass=True), 'xpass')]
        for p, status in cases:
            with self.subTest(status=status): self.assertEqual(r.node_status([p]), status)

    def test_assertion_and_runtime_failures_remain_distinct(self):
        self.assertEqual(r.node_status([phase('call', 'failed', error_kind='test_failure')]), 'test_failure')
        self.assertEqual(r.node_status([phase('call', 'failed', error_kind='runtime_error')]), 'runtime_error')
        self.assertEqual(r.node_status([phase('setup'), phase('call'), phase('teardown', 'failed', error_kind='runtime_error')]), 'runtime_error')

    def test_collection_error_or_skip_never_passes(self):
        nodes = result()['nodes']
        self.assertEqual(r.overall_status(nodes, [nodes[0]['node_id']], [], [{}], [], 0), 'collection_error')
        self.assertEqual(r.overall_status(nodes, [nodes[0]['node_id']], [], [], [{}], 0), 'collection_error')
        self.assertEqual(r.overall_status([], [], [], [], [], 5), 'no_tests')

    def test_exact_selection_does_not_credit_deselected_nodes(self):
        nodes = result()['nodes'] + [{'node_id': 'test_solution.py::test_other', 'status': 'deselected', 'passed': False, 'phases': []}]
        value = result(nodes, ['test_solution.py::test_ok'])
        r.validate_result(value, ['test_solution.py::test_ok'], 64)
        self.assertTrue(value['requested_all_passed']);self.assertFalse(value['all_collected_passed'])

    def test_forged_pass_with_skipped_phase_is_rejected(self):
        value = result();value['nodes'][0]['phases'][1]['outcome'] = 'skipped'
        with self.assertRaises(ValueError): r.validate_result(value, None, 64)

    def test_missing_or_duplicate_nodes_are_rejected(self):
        value = result();value['nodes'] = []
        with self.assertRaises(ValueError): r.validate_result(value, None, 64)
        value = result();value['nodes'] *= 2;value['collected_node_ids'] *= 2
        with self.assertRaises(ValueError): r.validate_result(value, None, 64)

    def test_resource_caps_and_immutable_image_required(self):
        config = json.loads(Path('configs/pytest_execution.template.json').read_text())
        with self.assertRaises(ValueError): r.validate_config(config)
        config['image'] = 'sha256:' + 'a' * 64;r.validate_config(config)
        for key, bad in [('network','host'),('memory_mb',512),('cpu_seconds',4),('wall_timeout_seconds',9),('host_mounts',['/tmp'])]:
            c = dict(config);c[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError): r.validate_config(c)

    def test_worker_is_syntax_valid_but_never_runs_on_host(self):
        compile(r.WORKER, '<trusted-worker>', 'exec')
        self.assertIn('pytest.main(', r.WORKER)
        self.assertNotIn("exec(compile(payload", r.WORKER)

    def test_host_only_serializes_payload_and_preserves_isolation_flags(self):
        config = json.loads(Path('configs/pytest_execution.template.json').read_text());config['image'] = 'sha256:' + 'a' * 64
        record = {}
        class Process:
            returncode = 0
            def poll(self): return 0
            def wait(self, timeout): return 0
            def communicate(self, input): record['payload'] = json.loads(input)
        def popen(command, **kwargs):
            record['command'] = command;kwargs['stdout'].write(json.dumps(result()).encode());return Process()
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'never-created'
            code = 'from pathlib import Path\nPath(' + repr(str(marker)) + ").write_text('bad')"
            with patch.object(r, 'docker_binary', return_value='/fake/docker'), patch.object(r, 'docker_environment', return_value={}), patch.object(r.subprocess, 'Popen', side_effect=popen):
                value = r.run_pytest(code, 'def test_ok():\n assert True', config=config)
            self.assertFalse(marker.exists());self.assertTrue(value['requested_all_passed'])
        command = record['command']
        for flag in ['--network=none','--read-only','--pids-limit=16','--cap-drop=ALL','-I','-B','PYTEST_DISABLE_PLUGIN_AUTOLOAD=1','PYTHONHASHSEED=0']:
            self.assertIn(flag, command)
        self.assertNotIn('--volume', command);self.assertEqual(record['payload']['code'], code)


@unittest.skipUnless(os.environ.get('CODEALIGN_RUN_PYTEST_DOCKER') == '1', 'Root builds and pins the offline image before genuine integration tests')
class PytestDockerIntegrationTests(unittest.TestCase):
    def run_case(self, code, tests, selected=None):
        config = r.load_pytest_config(os.environ.get('CODEALIGN_PYTEST_CONFIG', 'configs/pytest_execution.json'))
        return r.run_pytest(code, tests, selected, config)

    def test_real_parametrization_fixtures_capture_raises_and_approx(self):
        code = 'def inc(x):\n return x+1\ndef echo(x):\n print(x)\ndef bad():\n raise ValueError("x")'
        tests = '''import pytest
from solution import inc, echo, bad
@pytest.mark.parametrize('x', [1,2])
def test_param(x):
    assert inc(x) == x+1
def test_capture(capsys):
    echo('hello')
    assert capsys.readouterr().out == 'hello\\n'
def test_tmp(tmp_path):
    p = tmp_path/'file'
    p.write_text('ok')
    assert p.read_text() == 'ok'
def test_patch(monkeypatch):
    import os
    monkeypatch.setenv('EXAMPLE','ok')
    assert os.environ['EXAMPLE'] == 'ok'
def test_exception():
    with pytest.raises(ValueError):
        bad()
    assert 0.1 + 0.2 == pytest.approx(0.3)
'''
        out = self.run_case(code, tests)
        self.assertTrue(out['all_collected_passed'], out);self.assertEqual(len(out['nodes']),6)

    def test_assertion_failure(self):
        out = self.run_case('def f():\n return 0','from solution import f\ndef test_f():\n assert f()==1')
        self.assertEqual(out['status'],'test_failure',out)

    def test_runtime_error(self):
        out = self.run_case('def f():\n raise ValueError()', 'from solution import f\ndef test_f():\n f()')
        self.assertEqual(out['status'],'runtime_error',out)

    def test_collection_failure(self):
        out = self.run_case('def f():\n return 1','from solution import missing\ndef test_f():\n assert missing()')
        self.assertEqual(out['status'],'collection_error',out);self.assertFalse(out['requested_all_passed'])

    def test_skip_and_xfail_have_no_pass_credit(self):
        tests = 'import pytest\n@pytest.mark.skip\ndef test_skip():\n assert True\n@pytest.mark.xfail\ndef test_xfail():\n assert False\n@pytest.mark.xfail\ndef test_xpass():\n assert True'
        out = self.run_case('def f():\n return 1',tests)
        self.assertEqual({n['status'] for n in out['nodes']},{'skipped','xfail','xpass'},out)
        self.assertFalse(out['requested_all_passed']);self.assertFalse(any(n['passed'] for n in out['nodes']))

    def test_selection_leaves_other_nodes_deselected(self):
        tests = 'def test_yes():\n assert True\ndef test_no():\n assert False'
        out = self.run_case('def f():\n return 1',tests,['test_solution.py::test_yes'])
        self.assertTrue(out['requested_all_passed'],out);self.assertFalse(out['all_collected_passed'])
        self.assertEqual(out['nodes'][1]['status'],'deselected')

    def test_unknown_node_has_no_credit(self):
        out = self.run_case('def f():\n return 1','def test_yes():\n assert True',['test_solution.py::test_missing'])
        self.assertEqual(out['status'],'invalid_selection',out);self.assertFalse(out['requested_all_passed'])

    def test_no_test_functions_is_not_a_pass(self):
        out = self.run_case('def f():\n return 1','from solution import f\nassert f()==1')
        self.assertEqual(out['status'],'no_tests',out);self.assertFalse(out['requested_all_passed'])

    def test_fixture_teardown_error_cannot_credit_passed_call(self):
        tests = 'import pytest\n@pytest.fixture\ndef broken():\n yield 1\n raise ValueError("teardown")\ndef test_f(broken):\n assert broken==1'
        out = self.run_case('def f():\n return 1',tests)
        self.assertEqual(out['status'],'runtime_error',out);self.assertFalse(out['nodes'][0]['passed'])

    def test_strict_xpass_never_receives_credit(self):
        out = self.run_case('def f():\n return 1','import pytest\n@pytest.mark.xfail(strict=True)\ndef test_f():\n assert True')
        self.assertEqual(out['nodes'][0]['status'],'xpass',out);self.assertFalse(out['requested_all_passed'])

    def test_module_importorskip_cannot_credit_empty_collection(self):
        out = self.run_case('def f():\n return 1','import pytest\npytest.importorskip("not_a_real_installed_package")\ndef test_f():\n assert True')
        self.assertEqual(out['status'],'collection_error',out);self.assertFalse(out['requested_all_passed'])

    def test_cpu_resource_exhaustion_has_no_pass_credit(self):
        out = self.run_case('def loop():\n while True:\n  pass','from solution import loop\ndef test_f():\n loop()')
        self.assertIn(out['status'],['resource_limit','timeout'],out);self.assertFalse(out['requested_all_passed'])

    def test_wall_cap_terminates_worker(self):
        config = r.load_pytest_config(os.environ.get('CODEALIGN_PYTEST_CONFIG', 'configs/pytest_execution.json'))
        config['wall_timeout_seconds'] = .05
        out = r.run_pytest('def loop():\n while True:\n  pass','from solution import loop\ndef test_f():\n loop()',config=config)
        self.assertEqual(out['status'],'timeout',out);self.assertFalse(out['requested_all_passed'])

    def test_output_cap_is_not_ignored_for_result_document(self):
        config = r.load_pytest_config(os.environ.get('CODEALIGN_PYTEST_CONFIG', 'configs/pytest_execution.json'))
        config['output_limit_bytes'] = 64
        out = r.run_pytest('def f():\n return 1','def test_f():\n assert True',config=config)
        self.assertEqual(out['status'],'output_limit',out);self.assertFalse(out['requested_all_passed'])


if __name__ == '__main__':
    unittest.main()
