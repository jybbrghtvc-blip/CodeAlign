"""Download exact official wheels as inert bytes; image installation is offline."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('configs/pytest_wheels.json'))
    parser.add_argument('--output', type=Path, default=Path('data/pytest_wheels'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    expected = {p['filename'] for p in manifest['packages']}
    if {p.name for p in args.output.iterdir()} - expected:
        raise ValueError('Wheel directory contains unpinned files')
    for package in manifest['packages']:
        name = package['filename']
        if Path(name).name != name or not name.endswith('-py3-none-any.whl'):
            raise ValueError('Unsafe or platform-specific wheel filename')
        if urlparse(package['url']).scheme != 'https' or urlparse(package['url']).hostname != 'files.pythonhosted.org':
            raise ValueError('Wheel URL must be the pinned official PyPI file host')
        target = args.output / name
        if target.is_symlink():
            raise ValueError('Refusing wheel symlink')
        if not target.exists():
            if args.check_only:
                raise ValueError('Pinned wheel missing: ' + name)
            pending = target.with_name(name + '.pending')
            try:
                subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '3', '--retry-all-errors',
                    '--max-time', '60', '--output', str(pending), package['url']], check=True)
                if pending.stat().st_size != package['size'] or hashlib.sha256(pending.read_bytes()).hexdigest() != package['sha256']:
                    raise ValueError('Official wheel size/SHA mismatch: ' + name)
                pending.rename(target)
            finally:
                pending.unlink(missing_ok=True)
        if target.stat().st_size != package['size'] or hashlib.sha256(target.read_bytes()).hexdigest() != package['sha256']:
            raise ValueError('Pinned wheel bytes changed: ' + name)
    print(json.dumps({'verified_wheels': len(expected), 'bytes': sum(p['size'] for p in manifest['packages']),
                      'installed_or_executed_on_host': False}))


if __name__ == '__main__':
    main()
