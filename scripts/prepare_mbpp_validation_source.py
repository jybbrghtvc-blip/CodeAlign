"""Prepare all90 pinned MBPP validation records and static near-clone flags.

This script never downloads official test500, executes reference code, selects
repairs, or consumes model outputs. The upstream validation split is a fresh
confirmation cohort for an already frozen recipe, not a new tuning source.
"""

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codealign.data import code_shingles, normalize_record
from codealign.evaluation import file_sha256, fingerprint


SOURCE_TRAIN_SHA256 = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def frozen_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != text:
        raise ValueError('Refusing to replace a frozen source artifact: ' + str(path))
    path.write_text(text)


def matches(record, training, shingles):
    target = code_shingles(record['reference_code'])
    scores = []
    for row in training:
        candidate = shingles[row['task_id']]
        union = target | candidate
        scores.append((row, len(target & candidate) / len(union) if union else 1.0))
    return {
        'max_jaccard': max((score for _, score in scores), default=None),
        'near_clone_task_ids': [row['task_id'] for row, score in scores if score >= .85],
        'exact_prompt_task_ids': [row['task_id'] for row, _ in scores
                                  if row['prompt_fingerprint'] == record['prompt_fingerprint']],
        'exact_ast_task_ids': [row['task_id'] for row, _ in scores
                               if row['code_fingerprint'] == record['code_fingerprint']],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/mbpp_validation_source.json'))
    parser.add_argument('--output', type=Path, default=Path('data/mbpp_validation_source'))
    parser.add_argument('--source-training-file', type=Path, default=Path('data/mbpp_source/train.jsonl'))
    parser.add_argument('--actual-training-file', type=Path, default=Path('data/coverage_sft_v1/C/train.jsonl'))
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    source = json.loads(args.config.read_text())
    if (source['revision'] != '4bb6404fdc6cacfda99d4ac4205087b89d32030c'
            or source['filename'] != 'full/validation-00000-of-00001.parquet'
            or source['upstream_config'] != 'full' or source['upstream_split'] != 'validation'):
        raise ValueError('Only the declared pinned validation split is allowed')
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    raw_path = Path(hf_hub_download(
        repo_id=source['repo_id'], repo_type='dataset', revision=source['revision'],
        filename=source['filename'], cache_dir='data/.cache/huggingface', token=False,
        local_files_only=args.local_only))
    if file_sha256(raw_path) != source['sha256'] or raw_path.stat().st_size != source['byte_size']:
        raise ValueError('Pinned validation Parquet checksum/size mismatch')
    raw = pq.read_table(raw_path).to_pylist()
    if len(raw) != source['expected_rows'] or len(raw) != 90:
        raise ValueError('The complete90-record validation cohort is required')
    records = [normalize_record(row, source) for row in raw]
    if len({r['task_id'] for r in records}) != 90:
        raise ValueError('Duplicate validation task IDs')
    for row in records:
        row['group_id'] = fingerprint({'namespace': row['task_id'], 'source_revision': source['revision']})
    if file_sha256(args.source_training_file) != SOURCE_TRAIN_SHA256:
        raise ValueError('Source-training comparison partition changed')
    training = read(args.source_training_file)
    actual_rows = read(args.actual_training_file)
    actual_ids = {row['task_id'] for row in actual_rows}
    if len(training) != 300 or len(actual_ids) != 60 or len(actual_rows) != 107:
        raise ValueError('Expected all300 source-training tasks and the frozen C60/107 recipe')
    if not actual_ids <= {row['task_id'] for row in training}:
        raise ValueError('Actual training tasks are not in the source-training partition')
    actual = [row for row in training if row['task_id'] in actual_ids]
    shingles = {row['task_id']: code_shingles(row['reference_code']) for row in training}
    flags = [{'task_id': row['task_id'], 'all_source_training300': matches(row, training, shingles),
              'actual_C_training60': matches(row, actual, shingles)} for row in records]
    contents = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in records)
    frozen_write(args.output / 'records.jsonl', contents)
    flags_payload = {'threshold': .85, 'algorithm': 'Jaccard over identifier-normalized Python token trigrams',
                     'source_training_tasks': 300, 'actual_training_tasks': 60,
                     'source_training_sha256': SOURCE_TRAIN_SHA256,
                     'actual_training_sha256': file_sha256(args.actual_training_file),
                     'per_task': flags,
                     'limitations': ['Heuristic flags are not semantic-equivalence proofs or pretraining contamination checks.',
                                     'Flags are fixed before any model outputs; the entire eligible cohort must be reported.']}
    frozen_write(args.output / 'near_clones.json', json.dumps(flags_payload, ensure_ascii=False, indent=2) + '\n')
    manifest = {'schema_version': 1, 'source': source, 'source_parquet_sha256': source['sha256'],
                'source_rows': len(raw), 'normalized_rows': len(records),
                'task_ids': [row['task_id'] for row in records],
                'file_sha256': {name: file_sha256(args.output / name) for name in ('records.jsonl', 'near_clones.json')},
                'source_training_sha256': SOURCE_TRAIN_SHA256,
                'actual_training_sha256': file_sha256(args.actual_training_file),
                'versions': {name: importlib.metadata.version(name) for name in ('pyarrow', 'huggingface-hub')},
                'execution_status': 'not_run', 'official_test500': 'not_downloaded_or_read',
                'model_outputs_used': False, 'reference_semantic_review_required': True,
                'grouping': 'Each official validation task has an independent namespace group; near-clones are separately flagged, never silently reassigned.'}
    frozen_write(args.output / 'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'source_records': len(records),
                      'near_clone_flags_to_source300': sum(bool(r['all_source_training300']['near_clone_task_ids']) for r in flags),
                      'near_clone_flags_to_actual60': sum(bool(r['actual_C_training60']['near_clone_task_ids']) for r in flags),
                      'reference_execution': 'not_run', 'official_test500': 'not_read'}))


if __name__ == '__main__':
    main()
