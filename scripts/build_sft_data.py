"""Build reviewed training-only repair examples, without crossing source splits."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, file_sha256
from codealign.mutations import generate_mutations
from codealign.runner import load_execution_config, run_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train_curated_v1.json'))
    parser.add_argument('--report', type=Path, help='Optional publication copy; the local manifest is always written')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if 'additional_review' in config:
        review = config['additional_review']
        if file_sha256(review['path']) != review['sha256']:
            raise RuntimeError('Additional review ledger checksum mismatch')
    output, source, dev_dir = map(Path, (config['output_dir'], config['source_dir'], config['dev_dir']))
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Refusing to overwrite frozen training data')
    source_manifest = json.loads((source / 'manifest.json').read_text())
    for name in ('train.jsonl', 'dev.jsonl'):
        if file_sha256(source / name) != source_manifest['file_sha256'][name]:
            raise RuntimeError('Source partition fingerprint mismatch')
    dev_manifest = json.loads((dev_dir / 'manifest.json').read_text())
    if file_sha256(dev_dir / 'valid.jsonl') != dev_manifest['file_sha256']['valid.jsonl']:
        raise RuntimeError('Development dataset fingerprint mismatch')
    training = {row['task_id'].rsplit('/', 1)[-1]: row for row in map(json.loads, (source / 'train.jsonl').read_text().splitlines())}
    source_dev = list(map(json.loads, (source / 'dev.jsonl').read_text().splitlines()))
    selected = [training[key] for key in config['tasks']]
    assert_disjoint(selected, source_dev)
    execution = load_execution_config()
    examples, audit, rejected = [], [], []
    for key, extra in config['tasks'].items():
        row = training[key]
        task_id = row['task_id']
        if key in config['excluded_review_notes'] or task_id in execution['exclude_reference_task_ids']:
            raise RuntimeError('Excluded task was selected')
        tests = row['tests'] + extra
        reference = run_code(row['reference_code'], tests, row['test_setup_code'], execution)
        audit.append({'task_id': task_id, 'stage': 'reference', **reference})
        if reference['status'] != 'pass':
            rejected.append({'task_id': task_id, 'reason': 'reference_failed_reviewed_checks', 'status': reference['status']})
            print(f'Rejected reference: {task_id}', flush=True)
            continue
        count = 0
        for mutation in generate_mutations(row['reference_code'], limit=config['max_variants']):
            result = run_code(mutation['code'], tests, row['test_setup_code'], execution)
            audit.append({'task_id': task_id, 'stage': 'mutation', 'mutation_id': mutation['mutation_id'], **result})
            if result['status'] != 'test_failure':
                continue
            failed = next(item['index'] for item in result['tests'] if item['status'] == 'test_failure')
            public = tests[failed]
            prompt = (
                f"Task: {row['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
                f"Known failing check:\n```python\n{public}\n```\n\n"
                'Return only the full corrected Python module. Preserve the function interfaces.'
            )
            examples.append({
                'example_id': task_id + '/' + mutation['mutation_id'], 'task_id': task_id,
                'group_id': row['group_id'], 'source_record_hash': row['record_hash'],
                'prompt': prompt, 'completion': row['reference_code'], 'mutation': mutation,
                'public_test': public, 'reviewed_checks': tests,
                'test_setup_code': row['test_setup_code'],
                'reference_validation': 'passes_source_and_handwritten_checks',
                'semantic_correctness_proven': False,
            })
            count += 1
            if count == config['repairs_per_task']:
                break
        if not count:
            rejected.append({'task_id': task_id, 'reason': 'no_assertion_detectable_mutation'})
        print(f'{task_id}: {count} repairs; total {len(examples)}', flush=True)
    task_ids = sorted({row['task_id'] for row in examples})
    if len(task_ids) < config['minimum_tasks'] or len(examples) < config['minimum_examples']:
        raise RuntimeError(f'Insufficient reviewed data: {len(task_ids)} tasks, {len(examples)} examples')
    output.mkdir(parents=True, exist_ok=True)
    for name, records in [('train.jsonl', examples), ('execution_audit.jsonl', audit)]:
        (output / name).write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in records))
    report = {
        'schema_version': 1, 'purpose': config['purpose'], 'source': source_manifest['source'],
        'config_sha256': file_sha256(args.config), 'source_training_sha256': file_sha256(source / 'train.jsonl'),
        'frozen_development_sha256': dev_manifest['file_sha256']['valid.jsonl'],
        'file_sha256': {name: file_sha256(output / name) for name in ('train.jsonl', 'execution_audit.jsonl')},
        'selected_tasks': len(selected), 'accepted_tasks': len(task_ids), 'examples': len(examples),
        'group_count': len({row['group_id'] for row in examples}), 'task_ids': task_ids,
        'examples_per_task': dict(Counter(row['task_id'] for row in examples)),
        'mutation_kind_counts': dict(Counter(row['mutation']['kind'] for row in examples)),
        'reference_status_counts': dict(Counter(row['status'] for row in audit if row['stage'] == 'reference')),
        'mutation_status_counts': dict(Counter(row['status'] for row in audit if row['stage'] == 'mutation')),
        'rejected': rejected, 'excluded_review_notes': config['excluded_review_notes'],
        'source_development_task_overlap': 0, 'source_development_group_overlap': 0,
        'execution': execution,
        'limitations': [
            'A small manually reviewed training subset; passing six checks is not a proof of correctness.',
            'Up to two mutations share an original problem and target; report unique task and example counts separately.',
            'No official validation/test split was read; current development pilot is for development only.',
        ],
    }
    for path in [output / 'manifest.json'] + ([] if args.report is None else [args.report]):
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'tasks': len(task_ids), 'examples': len(examples), 'rejected': rejected}), flush=True)


if __name__ == '__main__':
    main()
