"""Prepare an ID-selected final cohort; never execute dataset or model code.

The first Parquet read requests task_id only. The fixed150-ID selection is
persisted before reading instruction/reference/test text. No model outputs or
post-training scores participate in source selection or static clone flags.
"""

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.data import code_shingles, normalize_record
from codealign.evaluation import file_sha256, fingerprint


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def freeze(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != text:
        raise ValueError('Frozen source artifact changed: ' + str(path))
    path.write_text(text)


def dump(path, value):
    freeze(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/dpo_test_source.json'))
    parser.add_argument('--output', type=Path, default=Path('data/dpo_test_source'))
    parser.add_argument('--source-training-file', type=Path, default=Path('data/mbpp_source/train.jsonl'))
    parser.add_argument('--source-development-file', type=Path, default=Path('data/mbpp_source/dev.jsonl'))
    parser.add_argument('--validation-source-file', type=Path, default=Path('data/mbpp_validation_source/records.jsonl'))
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    source = json.loads(args.config.read_text())
    if (source['revision'] != '4bb6404fdc6cacfda99d4ac4205087b89d32030c'
            or source['filename'] != 'full/test-00000-of-00001.parquet'
            or source['selection_prefix'] != 'CodeAlign-DPO-final-20261028:'
            or source['selected_rows'] != 150 or source['expected_rows'] != 500
            or source['upstream_config'] != 'full' or source['upstream_split'] != 'test'):
        raise ValueError('Only the predeclared ID-selected150 of official test500 are allowed')
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path = Path(hf_hub_download(repo_id=source['repo_id'], repo_type='dataset', revision=source['revision'],
                               filename=source['filename'], cache_dir='data/.cache/huggingface',
                               token=False, local_files_only=args.local_only))
    if file_sha256(path) != source['sha256'] or path.stat().st_size != source['byte_size']:
        raise ValueError('Pinned official-test Parquet checksum/size mismatch')
    identifiers = pq.read_table(path, columns=['task_id']).column('task_id').to_pylist()
    if len(identifiers) != 500 or len(set(identifiers)) != 500:
        raise ValueError('Expected500 unique source IDs')
    by_hash = sorted(identifiers, key=lambda value: hashlib.sha256(
        (source['selection_prefix'] + str(value)).encode()).hexdigest())[:150]
    chosen = set(by_hash)
    ordered_ids = [value for value in identifiers if value in chosen]
    selection = {'source_sha256': source['sha256'], 'selection_prefix': source['selection_prefix'],
                 'population': 500, 'selected_count': 150, 'selected_upstream_ids': ordered_ids,
                 'rule': 'Lowest150 SHA256(prefix+decimalID), restored to upstream order; IDs read before question content',
                 'model_scores_used': False}
    dump(args.output / 'selection.json', selection)
    # Materialize question/reference content for selected IDs only. Reading the
    # ID column above and freezing selection precede this filtered content read.
    raw = pq.read_table(path, filters=[('task_id', 'in', ordered_ids)]).to_pylist()
    if [row['task_id'] for row in raw] != ordered_ids:
        raise ValueError('Content rows differ from the frozen ID selection')
    records = [normalize_record(row, source) for row in raw]
    for row in records:
        row['group_id'] = fingerprint({'namespace': row['task_id'], 'source_revision': source['revision']})
    comparison_paths = {'source_train300': args.source_training_file,
                        'source_dev74': args.source_development_file,
                        'validation90': args.validation_source_file}
    pools = {name: read(file) for name, file in comparison_paths.items()}
    if [len(pools[k]) for k in ('source_train300', 'source_dev74', 'validation90')] != [300, 74, 90]:
        raise ValueError('Expected the complete previously seen source464 pool')
    prior = [row for pool in pools.values() for row in pool]
    prior_shingles = {row['task_id']: code_shingles(row['reference_code']) for row in prior}
    flags = []
    for row in records:
        target = code_shingles(row['reference_code'])
        scores = []
        for old in prior:
            other = prior_shingles[old['task_id']]
            union = target | other
            score = len(target & other) / len(union) if union else 1.0
            scores.append((old, score))
        flags.append({'task_id': row['task_id'],
                      'max_jaccard': max(score for _, score in scores),
                      'near_clone_task_ids': [old['task_id'] for old, score in scores if score >= .85],
                      'exact_prompt_task_ids': [old['task_id'] for old, _ in scores if old['prompt_fingerprint'] == row['prompt_fingerprint']],
                      'exact_ast_task_ids': [old['task_id'] for old, _ in scores if old['code_fingerprint'] == row['code_fingerprint']]})
    contents = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in records)
    freeze(args.output / 'records.jsonl', contents)
    comparison_hashes = {name: file_sha256(file) for name, file in comparison_paths.items()}
    dump(args.output / 'near_clones.json', {
        'threshold': .85, 'algorithm': 'identifier-normalized Python token-trigram Jaccard',
        'comparison_source_rows': 464, 'comparison_sha256': comparison_hashes, 'per_task': flags,
        'filter_policy': 'Exclude exact prompt, exact AST, or Jaccard>=.85 match to prior source464 before model outputs',
        'limitations': ['Heuristic matching does not prove semantic independence or exclude pretraining contamination.']})
    manifest = {'schema_version': 1, 'source': source, 'population_rows': 500, 'selected_rows': 150,
                'task_ids': [row['task_id'] for row in records],
                'selection_sha256': file_sha256(args.output / 'selection.json'),
                'file_sha256': {name: file_sha256(args.output / name) for name in ('selection.json', 'records.jsonl', 'near_clones.json')},
                'comparison_source_sha256': comparison_hashes, 'source_training_sha256': comparison_hashes['source_train300'],
                'reference_execution': 'not_run', 'model_outputs_used': False,
                'protocol': 'Static review of all150; qualify reference+extra checks in Docker; choose one first source-assertion-failing mutant with no combined runtime error, max24 per family. Family priority is SHA256(family:+task_id) parity; fallback only if priority has no qualifying mutant. No model-based replacement.',
                'versions': {name: importlib.metadata.version(name) for name in ('pyarrow', 'huggingface-hub')},
                'limitations': ['The full500-source file is downloaded; only the fixed150 selected source tasks are reviewed.',
                                'Final repair scores use all eligible selected sources, not all500 official MBPP tasks.',
                                'Finite independent assertions and static review cannot prove universal correctness.']}
    dump(args.output / 'manifest.json', manifest)
    print(json.dumps({'selected_source_tasks': len(records), 'near_clone_flags_to_prior464': sum(
        bool(r['near_clone_task_ids'] or r['exact_prompt_task_ids'] or r['exact_ast_task_ids']) for r in flags),
                      'reference_execution': 'not_run', 'model_outputs_used': False}))


if __name__ == '__main__':
    main()
