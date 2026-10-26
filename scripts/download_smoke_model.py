"""Resume a pinned model download in bounded HTTP ranges and verify SHA256."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def sha256_file(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def download_weights(config, workers=3):
    folder = Path(config['local_dir'])
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / config['weight_file']
    if target.exists() and sha256_file(target) == config['weight_sha256']:
        return
    parts = folder / '.cache' / 'codealign-parts'
    parts.mkdir(parents=True, exist_ok=True)
    chunk_size = 8 * 1024 * 1024
    total = config['weight_bytes']
    count = (total + chunk_size - 1) // chunk_size
    url = f"https://huggingface.co/{config['repo_id']}/resolve/{config['revision']}/{config['weight_file']}"
    curl = shutil.which('curl')
    if curl is None:
        raise RuntimeError('curl is required for bounded range downloads')

    def fetch(index):
        start = index * chunk_size
        end = min(total, start + chunk_size) - 1
        path = parts / f'{index:04d}.part'
        if path.exists() and path.stat().st_size == end - start + 1:
            return index
        for attempt in range(4):
            temporary = path.with_suffix('.downloading')
            headers = path.with_suffix('.headers')
            result = subprocess.run([
                curl, '--silent', '--show-error', '--fail', '--location',
                '--connect-timeout', '15', '--max-time', '45',
                '--range', f'{start}-{end}', '--dump-header', str(headers),
                '--output', str(temporary), '--write-out', '%{http_code}',
                f'{url}?download=true&codealign_part={index}&attempt={attempt}',
            ], capture_output=True, text=True, timeout=50)
            ranges = re.findall(r'content-range:\s*bytes (\d+)-(\d+)/(\d+)',
                                headers.read_text(errors='replace') if headers.exists() else '', re.I)
            valid_range = ranges and tuple(map(int, ranges[-1])) == (start, end, total)
            if (result.returncode == 0 and result.stdout.strip() == '206' and valid_range
                    and temporary.exists() and temporary.stat().st_size == end - start + 1):
                os.replace(temporary, path)
                return index
            time.sleep(attempt + 1)
        raise RuntimeError(f'Could not download verified range {index + 1}/{count}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, index) for index in range(count)]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 8 == 0 or done == count:
                print(f'Weight ranges complete: {done}/{count}', flush=True)
    assembled = target.with_suffix('.assembled')
    with assembled.open('wb') as output:
        for index in range(count):
            with (parts / f'{index:04d}.part').open('rb') as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
    if assembled.stat().st_size != total or sha256_file(assembled) != config['weight_sha256']:
        raise RuntimeError('Assembled weight SHA256 mismatch; refusing to load model')
    os.replace(assembled, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-only', action='store_true', help='Reuse already downloaded tokenizer/config files')
    args = parser.parse_args()
    config = json.loads(Path('configs/model_smoke.json').read_text())
    folder = Path(config['local_dir'])
    if not args.weights_only:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=config['repo_id'], revision=config['revision'],
                          local_dir=folder, allow_patterns=config['allow_patterns'],
                          ignore_patterns=['*.safetensors'], max_workers=2, token=False)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        if not (folder / name).exists():
            raise RuntimeError(f'Missing {name}; rerun without --weights-only')
    download_weights(config)
    files = {path.name: {'sha256': sha256_file(path), 'bytes': path.stat().st_size}
             for path in sorted(folder.iterdir()) if path.is_file()}
    report = {**config, 'files': files, 'total_bytes': sum(item['bytes'] for item in files.values())}
    Path('reports').mkdir(exist_ok=True)
    Path('reports/model_smoke_snapshot.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'revision': config['revision'], 'bytes': report['total_bytes'],
                      'weight_sha256_verified': True}, indent=2), flush=True)


if __name__ == '__main__':
    main()
