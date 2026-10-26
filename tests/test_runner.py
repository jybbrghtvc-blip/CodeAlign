import os
import tempfile
import unittest
from pathlib import Path

from codealign.runner import run_code


@unittest.skipUnless(os.environ.get('CODEALIGN_RUN_CONTAINER_TESTS') == '1', 'Docker integration tests are opt-in')
class DockerRunnerTests(unittest.TestCase):
    def test_benign_code_and_failure_are_reported(self):
        self.assertEqual(run_code('answer=2', ['assert answer == 2'])['status'], 'pass')
        self.assertEqual(run_code('answer=2', ['assert answer == 3'])['status'], 'test_failure')

    def test_network_and_rootfs_write_are_blocked(self):
        code = '''import socket
try:
    socket.create_connection(('1.1.1.1', 443), timeout=.5)
    blocked = False
except OSError:
    blocked = True
try:
    open('/etc/codealign-canary', 'w').write('x')
    readonly = False
except OSError:
    readonly = True
'''
        result = run_code(code, ['assert blocked', 'assert readonly'])
        self.assertEqual(result['status'], 'pass')

    def test_host_file_is_not_visible(self):
        with tempfile.NamedTemporaryFile(prefix='codealign-canary-') as f:
            result = run_code(f"from pathlib import Path\nvisible=Path({f.name!r}).exists()", ['assert not visible'])
            self.assertEqual(result['status'], 'pass')

    def test_uid_and_process_limits(self):
        result = run_code('''import os
try:
    child = os.fork()
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
    blocked = False
except OSError:
    blocked = True
''', ['assert os.getuid() != 0', 'assert blocked'])
        self.assertEqual(result['status'], 'pass')

    def test_busy_loop_is_bounded(self):
        self.assertIn(run_code('while True: pass', ['assert True'])['status'], ('timeout', 'resource_limit'))

    def test_container_resource_limits_are_active(self):
        result = run_code('''from pathlib import Path
import resource
memory = Path('/sys/fs/cgroup/memory.max').read_text().strip()
pids = Path('/sys/fs/cgroup/pids.max').read_text().strip()
''', ['assert int(memory) == 256 * 1024 * 1024', "assert pids == '16'",
      'assert resource.getrlimit(resource.RLIMIT_NPROC) == (1, 1)'])
        self.assertEqual(result['status'], 'pass')

    def test_raw_output_flood_is_bounded(self):
        result = run_code("import os\nos.write(1, b'x' * 100000)", ['assert True'])
        self.assertEqual(result['status'], 'output_limit')


if __name__ == '__main__':
    unittest.main()
