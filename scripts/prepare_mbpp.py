"""Download one pinned Parquet file and inspect it without executing its code."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.data import group_and_split, normalize_record


def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/mbpp_source.json'))
    parser.add_argument('--output', type=Path, default=Path('data/mbpp_source'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--local-only', action='store_true', help='Read only already cached data')
    args = parser.parse_args()
    source = json.loads(args.config.read_text())
    revision = source['revision']
    if len(revision) != 40 or any(char not in '0123456789abcdef' for char in revision):
        parser.error('source revision must be a complete lowercase commit SHA')
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    cache = Path('data/.cache/huggingface')
    raw_path = hf_hub_download(
        repo_id=source['repo_id'], repo_type='dataset', revision=revision,
        filename=source['filename'], cache_dir=cache, token=False,
        local_files_only=args.local_only,
    )
    raw = Path(raw_path).read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    if source_sha256 != source['sha256']:
        parser.error('source file SHA256 mismatch; refusing to prepare data')
    rows = pq.read_table(raw_path).to_pylist()
    records, rejected = [], []
    for row in rows:
        try:
            records.append(normalize_record(row, source))
        except ValueError as exc:
            rejected.append({'upstream_task_id': row.get('task_id'), 'reason': str(exc)})
    splits, grouping = group_and_split(records, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, items in {**splits, 'rejected': rejected}.items():
        contents = jsonl_bytes(items)
        (args.output / f'{split}.jsonl').write_bytes(contents)
        hashes[f'{split}.jsonl'] = hashlib.sha256(contents).hexdigest()
    manifest = {
        'schema_version': 1, 'source': source,
        'source_sha256': source_sha256,
        'runtime': {'python': platform.python_version(),
                    'pyarrow': importlib.metadata.version('pyarrow'),
                    'huggingface_hub': importlib.metadata.version('huggingface-hub')},
        'source_rows': len(rows), 'accepted_rows': len(records), 'rejected_rows': len(rejected),
        'split_counts': {name: len(items) for name, items in splits.items()},
        'grouping': grouping, 'file_sha256': hashes, 'execution_status': 'not_run',
        'test_count_histogram': dict(sorted(Counter(len(item['tests']) for item in records).items())),
        'records_with_syntax_warnings': sum(bool(item['syntax_warnings']) for item in records),
        'official_validation_and_test': 'not_downloaded',
        'ready_for_training': False,
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    # These are reading exercises from train only, never examples from a held-out test.
    priorities = {602: 0, 605: 1, 610: 2}
    chosen = sorted(splits['train'], key=lambda item: (priorities.get(item['upstream_task_id'], 99), item['upstream_task_id']))[:3]
    review = [
        '# 第一批样本阅读练习', '',
        f"来源：[{source['repo_id']}]({source['source_url']})，版本 `{revision}`。",
        f"许可：[{source['license']}]({source['license_url']})；{source['attribution']}。", '',
        '以下仅做静态阅读，参考实现与测试尚未执行验证，不是已验证的训练标签。', '',
        '每题回答：输入输出是什么？参考解是否符合题意？现有测试还缺哪个边界？', '',
    ]
    for item in chosen:
        review += [f"## {item['task_id']}", '', item['instruction'], '',
                   '参考实现：', '', '```python', item['reference_code'], '```', '',
                   '上游测试：', '', '```python', *item['tests'], '```', '']
    review += ['后续会将原题转换为代码修复任务；当前数据尚不包含缺陷代码。', '']
    (args.output / 'review_samples.md').write_text('\n'.join(review))
    summary = {key: manifest[key] for key in ('source_rows', 'accepted_rows', 'rejected_rows', 'split_counts', 'execution_status', 'ready_for_training')}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"阅读练习：{args.output / 'review_samples.md'}")


if __name__ == '__main__':
    main()
