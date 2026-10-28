"""Fetch only pinned UTF-8 QuixBugs files; verify Git blobs and SHA256, never run them."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/quixbugs_source.json'))
    parser.add_argument('--output', type=Path, default=Path('data/external/quixbugs'))
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    raw_manifest = args.config.read_bytes()
    source = json.loads(raw_manifest)
    revision = source['revision']
    if source['repo'] != 'jkoppel/QuixBugs' or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Expected pinned public QuixBugs source')

    def fetch(item):
        name, expected = item
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe upstream path')
        target = args.output / relative
        if target.is_symlink():
            raise ValueError('Refusing source symlink')
        if target.exists():
            contents = target.read_bytes()
        elif args.local_only:
            raise FileNotFoundError('Pinned source not cached: ' + name)
        else:
            url = f'https://raw.githubusercontent.com/jkoppel/QuixBugs/{revision}/{name}'
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as response:
                        contents = response.read(1024 * 1024 + 1)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        if len(contents) > 1024 * 1024:
            raise ValueError('Unexpected upstream file size')
        blob = hashlib.sha1(b'blob ' + str(len(contents)).encode() + b'\0' + contents).hexdigest()
        if hashlib.sha256(contents).hexdigest() != expected['sha256'] or blob != expected['git_blob_sha']:
            raise ValueError('Pinned source mismatch: ' + name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, source['files'].items()))
    manifest_path = args.output / 'source_manifest.json'
    if manifest_path.exists() and manifest_path.read_bytes() != raw_manifest:
        raise ValueError('Source manifest differs; refusing overwrite')
    manifest_path.write_bytes(raw_manifest)
    print(json.dumps({'revision': revision, 'verified_files': len(source['files']), 'code_executed': False}))


if __name__ == '__main__':
    main()
