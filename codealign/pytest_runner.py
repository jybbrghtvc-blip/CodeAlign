"""Real pytest execution in disposable, pinned, resource-limited Docker only.

Dataset modules are never imported, compiled, or executed by the host. Pytest
collects the entire test module before optional exact node-ID selection. Only a
complete passed setup/call/teardown receives credit; skipped/xfail/xpass nodes do
not. The old assertion runner and execution configuration are independent.
"""

import inspect
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from codealign.runner import RunnerInfrastructureError, docker_binary, docker_environment

PYTEST_VERSION = '9.0.3'
NODE_STATUSES = {'pass', 'test_failure', 'runtime_error', 'skipped', 'xfail', 'xpass',
                 'deselected', 'incomplete_execution'}


def node_status(phases):
    """Collapse real pytest phase outcomes without credit for partial execution."""
    if not phases:
        return 'incomplete_execution'
    if len({p['phase'] for p in phases}) != len(phases):
        return 'incomplete_execution'
    if any(p.get('wasxfail') and p['outcome'] == 'skipped' for p in phases):
        return 'xfail'
    if any(p.get('wasxfail') and p['outcome'] == 'passed' for p in phases):
        return 'xpass'
    if any(p.get('strict_xpass') for p in phases):
        return 'xpass'
    if any(p['outcome'] == 'failed' and p.get('error_kind') == 'runtime_error' for p in phases):
        return 'runtime_error'
    if any(p['outcome'] == 'failed' for p in phases):
        return 'test_failure'
    if any(p['outcome'] == 'skipped' for p in phases):
        return 'skipped'
    if [p['phase'] for p in phases] != ['setup', 'call', 'teardown']:
        return 'incomplete_execution'
    return 'pass' if all(p['outcome'] == 'passed' for p in phases) else 'incomplete_execution'


def overall_status(nodes, selected, missing, collection_errors, collection_skips, exit_code):
    if collection_errors or collection_skips:
        return 'collection_error'
    if missing:
        return 'invalid_selection'
    if not selected:
        return 'no_tests'
    statuses = [n['status'] for n in nodes if n['node_id'] in selected]
    if len(statuses) != len(selected):
        return 'incomplete_execution'
    if 'runtime_error' in statuses:
        return 'runtime_error'
    if 'test_failure' in statuses:
        return 'test_failure'
    if all(s == 'pass' for s in statuses) and exit_code == 0:
        return 'pass'
    return 'not_passed'


# Only the container interpreter executes this trusted worker and supplied data.
# Sharing the pure reducers does not execute dataset strings on the host.
WORKER = inspect.getsource(node_status) + '\n' + inspect.getsource(overall_status) + r'''
import contextlib, io, json, os, resource, sys
from pathlib import Path
payload = json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
resource.setrlimit(resource.RLIMIT_CPU, (payload['cpu_seconds'], payload['cpu_seconds']))
resource.setrlimit(resource.RLIMIT_AS, (224 * 1024 * 1024, 224 * 1024 * 1024))
assert os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] == '1'
assert os.environ['PYTHONHASHSEED'] == '0'
Path('/tmp/solution.py').write_text(payload['code'], encoding='utf-8')
Path('/tmp/test_solution.py').write_text(payload['test_code'], encoding='utf-8')
sys.path.insert(0, '/tmp')
import pytest
if pytest.__version__ != '9.0.3':
    raise RuntimeError('Pinned pytest version mismatch')
class BoundedText(io.StringIO):
    truncated = False
    def write(self, value):
        remaining = max(0, 4096 - self.tell())
        self.truncated = self.truncated or len(value) > remaining
        super().write(value[:remaining])
        return len(value)
class Recorder:
    def __init__(self):
        self.collected = []
        self.selected = []
        self.missing = []
        self.phases = {}
        self.collection_errors = []
        self.collection_skips = []
    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            target = self.collection_errors if report.failed else self.collection_skips
            target.append({'node_id': report.nodeid, 'message': str(report.longrepr)[:300]})
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, config, items):
        self.collected = [item.nodeid for item in items]
        if len(self.collected) > payload['max_nodes'] or any(len(n) > 1024 for n in self.collected):
            self.collection_errors.append({'node_id': 'test_solution.py', 'message': 'Collection exceeds fixed node budget'})
            self.collected = self.collected[:payload['max_nodes']]
            items[:] = []
            return
        requested = payload['selected_node_ids']
        wanted = set(self.collected if requested is None else requested)
        self.missing = sorted(wanted - set(self.collected))
        kept, removed = [], []
        for item in items:
            (kept if item.nodeid in wanted else removed).append(item)
        self.selected = [item.nodeid for item in kept]
        if removed:
            config.hook.pytest_deselected(items=removed)
        items[:] = kept
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        outcome = yield
        report = outcome.get_result()
        kind = None
        if call.excinfo is not None:
            assertion = call.excinfo.errisinstance((AssertionError, pytest.fail.Exception))
            kind = 'test_failure' if call.when == 'call' and assertion else 'runtime_error'
        report._codealign_error_kind = kind
    def pytest_runtest_logreport(self, report):
        phase = {'phase': report.when, 'outcome': report.outcome}
        if getattr(report, 'wasxfail', None) is not None:
            phase['wasxfail'] = True
        if str(report.longrepr).startswith('[XPASS(strict)]'):
            phase['strict_xpass'] = True
        if getattr(report, '_codealign_error_kind', None):
            phase['error_kind'] = report._codealign_error_kind
        self.phases.setdefault(report.nodeid, []).append(phase)
recorder = Recorder()
captured = BoundedText()
with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
    exit_code = int(pytest.main(['-q', '-c', '/dev/null', '--rootdir=/tmp',
        '--basetemp=/tmp/pytest-basetemp', '-p', 'no:cacheprovider',
        '--tb=short', '--color=no', 'test_solution.py'], plugins=[recorder]))
nodes = []
for node_id in recorder.collected:
    phases = recorder.phases.get(node_id, [])
    status = node_status(phases) if node_id in recorder.selected else 'deselected'
    nodes.append({'node_id': node_id, 'status': status, 'passed': status == 'pass', 'phases': phases})
status = overall_status(nodes, recorder.selected, recorder.missing,
    recorder.collection_errors, recorder.collection_skips, exit_code)
result = {'schema_version': 1, 'backend': 'pytest', 'pytest_version': pytest.__version__,
    'status': status, 'exit_code': exit_code, 'scope': 'all' if payload['selected_node_ids'] is None else 'selected',
    'collected_node_ids': recorder.collected, 'selected_node_ids': recorder.selected,
    'missing_node_ids': recorder.missing, 'nodes': nodes,
    'collection_errors': recorder.collection_errors, 'collection_skips': recorder.collection_skips,
    'requested_all_passed': status == 'pass',
    'all_collected_passed': bool(nodes) and status == 'pass' and all(n['passed'] for n in nodes),
    'captured': captured.getvalue(), 'captured_truncated': captured.truncated}
print(json.dumps(result))
'''


def load_pytest_config(path='configs/pytest_execution.json'):
    return json.loads(Path(path).read_text())


def validate_config(config):
    if (config.get('network') != 'none' or config.get('read_only_rootfs') is not True
            or config.get('uid') != '65534:65534' or config.get('host_mounts') != []
            or config.get('pids_limit') != 16 or config.get('pytest_version') != PYTEST_VERSION):
        raise ValueError('Pinned pytest isolation policy is required')
    if not re.fullmatch(r'(?:sha256:|[a-zA-Z0-9./:_-]+@sha256:)[0-9a-f]{64}', config.get('image', '')):
        raise ValueError('Build and verify the offline pytest image, then pin its immutable sha256 image ID/digest')
    for name, ceiling in [('cpu_seconds', 3), ('memory_mb', 256), ('output_limit_bytes', 65536), ('max_nodes', 128)]:
        if type(config.get(name)) is not int or not 1 <= config[name] <= ceiling:
            raise ValueError('Invalid fixed pytest resource cap: ' + name)
    wall = config.get('wall_timeout_seconds')
    if type(wall) not in (int, float) or not math.isfinite(wall) or not 0 < wall <= 8:
        raise ValueError('Invalid fixed wall timeout')


def validate_result(result, selected_node_ids, max_nodes):
    if (result['schema_version'] != 1 or result['backend'] != 'pytest'
            or result['pytest_version'] != PYTEST_VERSION or type(result['exit_code']) is not int):
        raise ValueError('Unexpected pytest worker schema/version')
    collected, selected, nodes = result['collected_node_ids'], result['selected_node_ids'], result['nodes']
    if (not isinstance(collected, list) or len(collected) > max_nodes or len(set(collected)) != len(collected)
            or any(not isinstance(n, str) or not n.startswith('test_solution.py::') or len(n) > 1024 for n in collected)
            or [n['node_id'] for n in nodes] != collected):
        raise ValueError('Missing, repeated, or unsafe pytest nodes')
    wanted = set(collected if selected_node_ids is None else selected_node_ids)
    expected_selected = [n for n in collected if n in wanted]
    expected_missing = sorted(wanted - set(collected))
    if selected != expected_selected or result['missing_node_ids'] != expected_missing:
        raise ValueError('Requested pytest node selection changed')
    for node in nodes:
        phases = node['phases']
        if any(p.get('phase') not in ('setup', 'call', 'teardown') or p.get('outcome') not in ('passed', 'failed', 'skipped')
               or p.get('error_kind') not in (None, 'test_failure', 'runtime_error') for p in phases):
            raise ValueError('Invalid pytest phase report')
        expected = node_status(phases) if node['node_id'] in selected else 'deselected'
        if node['status'] != expected or node['passed'] is not (expected == 'pass'):
            raise ValueError('Incomplete or skipped pytest node received pass credit')
        if node['node_id'] not in selected and phases:
            raise ValueError('Deselected node unexpectedly executed')
    status = overall_status(nodes, selected, expected_missing, result['collection_errors'], result['collection_skips'], result['exit_code'])
    if (result['status'] != status or result['requested_all_passed'] is not (status == 'pass')
            or result['all_collected_passed'] is not (bool(nodes) and status == 'pass' and all(n['passed'] for n in nodes))
            or result['scope'] != ('all' if selected_node_ids is None else 'selected')):
        raise ValueError('Pytest aggregate status disagrees with real node outcomes')
    return result


def run_pytest(code, test_code, selected_node_ids=None, config=None):
    config = load_pytest_config() if config is None else dict(config)
    validate_config(config)
    for text in (code, test_code):
        if not isinstance(text, str) or not text.strip() or len(text.encode('utf-8')) > 65536:
            raise ValueError('Modules must be nonempty strings bounded to64KiB each')
    if selected_node_ids is not None:
        if (not isinstance(selected_node_ids, list) or not selected_node_ids
                or any(not isinstance(n, str) or not n.startswith('test_solution.py::') or '\x00' in n or len(n) > 1024 for n in selected_node_ids)
                or len(set(selected_node_ids)) != len(selected_node_ids) or len(selected_node_ids) > config['max_nodes']):
            raise ValueError('Use nonempty unique exact collected test_solution.py node IDs')
    encoded = json.dumps({'code': code, 'test_code': test_code, 'selected_node_ids': selected_node_ids,
                          'cpu_seconds': config['cpu_seconds'], 'max_nodes': config['max_nodes']}).encode()
    if len(encoded) > 1024 * 1024:
        raise ValueError('Pytest payload exceeds1MiB')
    docker, env, name = docker_binary(), docker_environment(), 'codealign-pytest-' + uuid.uuid4().hex
    command = [docker, 'run', '--rm', '--pull=never', '--name', name, '--network=none', '--read-only',
        '--cap-drop=ALL', '--security-opt=no-new-privileges', '--pids-limit=16',
        '--memory', f"{config['memory_mb']}m", '--memory-swap', f"{config['memory_mb']}m", '--cpus=1',
        '--user', '65534:65534', '--tmpfs', '/tmp:rw,noexec,nosuid,size=16m', '--workdir=/tmp',
        '--env', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD=1', '--env', 'PYTHONHASHSEED=0', '--env', 'TZ=UTC',
        '--interactive', config['image'], 'python', '-I', '-B', '-c', WORKER]
    started, aborted = time.monotonic(), None
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env)
        def communicate():
            try:
                proc.communicate(input=encoded)
            except (BrokenPipeError, OSError):
                pass
        thread = threading.Thread(target=communicate, daemon=True)
        thread.start()
        while proc.poll() is None:
            if time.monotonic() - started > config['wall_timeout_seconds']:
                aborted = 'timeout'
            elif os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size > config['output_limit_bytes']:
                aborted = 'output_limit'
            if aborted:
                subprocess.run([docker, 'rm', '--force', name], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
                if proc.poll() is None:
                    proc.kill()
                break
            time.sleep(.05)
        proc.wait(timeout=5)
        thread.join(timeout=1)
        if os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size > config['output_limit_bytes']:
            aborted = 'output_limit'
        stdout.seek(0);stderr.seek(0)
        out = stdout.read(config['output_limit_bytes']).decode(errors='replace')
        err = stderr.read(2000).decode(errors='replace')
    elapsed = round(time.monotonic() - started, 3)
    def failed(status):
        return {'schema_version': 1, 'backend': 'pytest', 'status': status, 'nodes': [],
                'requested_all_passed': False, 'all_collected_passed': False, 'elapsed_seconds': elapsed}
    if aborted:
        return failed(aborted)
    if proc.returncode in (125, 126, 127):
        raise RunnerInfrastructureError('Docker could not start pytest: ' + err[:500])
    if proc.returncode != 0:
        return failed('resource_limit' if proc.returncode in (137, 152) else 'process_error')
    try:
        result = validate_result(json.loads(out), selected_node_ids, config['max_nodes'])
    except (ValueError, KeyError, TypeError, AttributeError):
        return failed('invalid_output')
    result['elapsed_seconds'] = elapsed
    return result
