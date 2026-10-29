"""Reconstruct the fixed ID-only training coverage selection without code execution."""

import hashlib
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = read('data/mbpp_source/train.jsonl')
    assert sha('data/mbpp_source/train.jsonl') == 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'
    source_ids = {row['task_id'] for row in source}
    used = {row['task_id'] for row in read('data/coverage_sft_v1/D_review_corrected/train.jsonl')}
    excluded = {}
    for name in ('configs/train_curated_v1.json', 'configs/train_curated_v2.json'):
        record = json.loads(Path(name).read_text())
        for key, value in record['excluded_review_notes'].items():
            excluded['mbpp/full/train/' + key] = value
    for name in ('configs/edit_expansion_review.json', 'configs/sft_expansion_review_v1.json'):
        records = json.loads(Path(name).read_text()).get('records', [])
        if isinstance(records, dict):
            records = [dict(value, task_id=key) for key, value in records.items()]
        for row in records:
            if row.get('decision') == 'exclude' and row.get('task_id') in source_ids:
                excluded[row['task_id']] = row.get('reason', 'previously excluded')
    prefix = 'CodeAlign-DPO-extra-training-20261029:'
    remaining = [row for row in source if row['task_id'] not in used | set(excluded)]
    selected = sorted(remaining, key=lambda row: hashlib.sha256((prefix + row['task_id']).encode()).hexdigest())[:60]
    folder = Path('data/dpo_novel_source')
    folder.mkdir(exist_ok=True)
    content = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in selected)
    destination = folder / 'records.jsonl'
    if destination.exists() and destination.read_text() != content:
        raise ValueError('Frozen ID-only source selection changed')
    if not destination.exists():
        destination.write_text(content)
    selection = json.loads(Path('configs/dpo_novel_selection.json').read_text())
    assert selection['source_records_sha256'] == sha(destination)
    assert selection['selected_task_ids'] == [row['task_id'] for row in selected]
    assert selection['known_excluded_task_ids'] == sorted(excluded)
    assert selection['previous_D_task_ids'] == sorted(used)
    assert selection['eligible_source_tasks_before_selection'] == len(remaining)
    print(json.dumps({'selected': len(selected), 'source_records_sha256': sha(destination)}))


if __name__ == '__main__':
    main()
