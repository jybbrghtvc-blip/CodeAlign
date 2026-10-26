"""Run Python candidates only inside a constrained, disposable Docker container."""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path


class RunnerInfrastructureError(RuntimeError):
    pass


# This program is passed to the container, never evaluated on the host.
WORKER = r'''
import contextlib, io, json, resource, sys
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
payload = json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_CPU, (payload['cpu_seconds'], payload['cpu_seconds']))
resource.setrlimit(resource.RLIMIT_AS, (224 * 1024 * 1024, 224 * 1024 * 1024))
class BoundedText(io.StringIO):
    def write(self, value):
        remaining = max(0, 4096 - self.tell())
        super().write(value[:remaining])
        return len(value)
captured = BoundedText()
namespace = {'__name__': '__candidate__'}
results = []
status = 'pass'
with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
    try:
        exec(compile(payload['setup'], '<setup>', 'exec'), namespace)
        exec(compile(payload['code'], '<candidate>', 'exec'), namespace)
    except BaseException as exc:
        status = 'unsupported_dependency' if isinstance(exc, ModuleNotFoundError) else 'runtime_error'
        results.append({'index': None, 'status': status, 'error_type': type(exc).__name__, 'message': str(exc)[:300]})
    else:
        for index, test in enumerate(payload['tests']):
            try:
                exec(compile(test, '<test>', 'exec'), namespace)
                results.append({'index': index, 'status': 'pass'})
            except BaseException as exc:
                kind = 'test_failure' if isinstance(exc, AssertionError) else 'runtime_error'
                results.append({'index': index, 'status': kind, 'error_type': type(exc).__name__, 'message': str(exc)[:300]})
        if any(item['status'] == 'runtime_error' for item in results):
            status = 'runtime_error'
        elif any(item['status'] == 'test_failure' for item in results):
            status = 'test_failure'
print(json.dumps({'schema_version': 1, 'status': status, 'tests': results, 'captured': captured.getvalue()}))
'''


def docker_binary():
    candidates = [shutil.which('docker'), str(Path.home() / '.docker/bin/docker'),
                  '/Applications/Docker.app/Contents/Resources/bin/docker']
    for item in candidates:
        if item and Path(item).is_file():
            return item
    raise RunnerInfrastructureError('Docker CLI not found')


def docker_environment():
    env = os.environ.copy()
    helper_dir = '/Applications/Docker.app/Contents/Resources/bin'
    if Path(helper_dir).is_dir():
        env['PATH'] = helper_dir + os.pathsep + env.get('PATH', '')
    return env


def load_execution_config():
    return json.loads(Path('configs/execution.json').read_text())


def run_code(code: str, tests: list[str], setup: str = '', config=None) -> dict:
    config = config or load_execution_config()
    if (config.get('network') != 'none' or config.get('read_only_rootfs') is not True
            or config.get('uid') != '65534:65534' or config.get('host_mounts') != []):
        raise ValueError('Unsupported execution policy; isolation must remain enabled')
    if not isinstance(code, str) or len(code) > 100_000:
        raise ValueError('code must be a bounded string')
    if not isinstance(setup, str) or len(setup) > 100_000:
        raise ValueError('setup must be a bounded string')
    if not tests or len(tests) > 100 or any(not isinstance(t, str) or len(t) > 100_000 for t in tests):
        raise ValueError('tests must be nonempty bounded strings')
    encoded = json.dumps({'code': code, 'tests': tests, 'setup': setup,
                          'cpu_seconds': config['cpu_seconds']}).encode()
    if len(encoded) > 1024 * 1024:
        raise ValueError('payload exceeds 1 MiB')
    docker = docker_binary()
    name = 'codealign-' + uuid.uuid4().hex
    command = [docker, 'run', '--rm', '--pull=never', '--name', name,
               '--network=none', '--read-only', '--cap-drop=ALL',
               '--security-opt=no-new-privileges', '--pids-limit=16',
               '--memory', f"{config['memory_mb']}m", '--memory-swap', f"{config['memory_mb']}m",
               '--cpus=1', '--user', '65534:65534',
               '--tmpfs', '/tmp:rw,noexec,nosuid,size=16m', '--workdir=/tmp',
               '--interactive', config['image'], 'python', '-I', '-B', '-c', WORKER]
    started = time.monotonic()
    aborted = None
    env = docker_environment()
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
                subprocess.run([docker, 'rm', '--force', name], env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
                if proc.poll() is None:
                    proc.kill()
                break
            time.sleep(.05)
        proc.wait(timeout=5)
        thread.join(timeout=1)
        if os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size > config['output_limit_bytes']:
            aborted = 'output_limit'
        stdout.seek(0)
        stderr.seek(0)
        out = stdout.read(config['output_limit_bytes']).decode(errors='replace')
        err = stderr.read(2000).decode(errors='replace')
    elapsed = round(time.monotonic() - started, 3)
    if aborted:
        return {'status': aborted, 'tests': [], 'elapsed_seconds': elapsed}
    if proc.returncode in (125, 126, 127):
        raise RunnerInfrastructureError(f'Docker could not start candidate: {err[:500]}')
    if proc.returncode != 0:
        return {'status': 'resource_limit' if proc.returncode in (137, 152) else 'process_error',
                'tests': [], 'exit_code': proc.returncode, 'elapsed_seconds': elapsed}
    try:
        result = json.loads(out)
        if result.get('schema_version') != 1 or result.get('status') not in (
            'pass', 'test_failure', 'runtime_error', 'unsupported_dependency'
        ):
            raise ValueError('Invalid result schema')
        if result['status'] in ('pass', 'test_failure'):
            if [item.get('index') for item in result['tests']] != list(range(len(tests))):
                raise ValueError('Missing test results')
            expected = 'pass' if all(item['status'] == 'pass' for item in result['tests']) else 'test_failure'
            if result['status'] != expected:
                raise ValueError('Inconsistent result status')
    except (ValueError, KeyError, TypeError):
        return {'status': 'invalid_output', 'tests': [], 'elapsed_seconds': elapsed}
    result['elapsed_seconds'] = elapsed
    return result
