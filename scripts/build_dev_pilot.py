"""Freeze a reviewed development pilot before any model generation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, file_sha256
from codealign.mutations import generate_mutations
from codealign.runner import load_execution_config, run_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/dev_pilot.json'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config['output_dir'])
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Refusing to overwrite a frozen dataset; choose a new output_dir')
    source = Path(config['source_dir'])
    manifest = json.loads((source / 'manifest.json').read_text())
    for name in ('train.jsonl', 'dev.jsonl'):
        if file_sha256(source / name) != manifest['file_sha256'][name]:
            raise RuntimeError('Source split SHA256 mismatch')
    dev = {row['task_id'].rsplit('/', 1)[-1]: row
           for row in map(json.loads, (source / 'dev.jsonl').read_text().splitlines())}
    training = list(map(json.loads, (source / 'train.jsonl').read_text().splitlines()))
    selected = [dev[key] for key in config['tasks']]
    assert_disjoint(selected, training)
    execution = load_execution_config()
    examples, audit = [], []
    for key, checks in config['tasks'].items():
        row = dev[key]
        task_id = row['task_id']
        if task_id in execution['exclude_reference_task_ids'] or task_id in config['excluded_review_notes']:
            raise RuntimeError(f'Excluded reference selected: {task_id}')
        all_checks = row['tests'] + checks
        reference = run_code(row['reference_code'], all_checks, row['test_setup_code'], execution)
        audit.append({'task_id': task_id, 'stage': 'reference', **reference})
        if reference['status'] != 'pass':
            raise RuntimeError(f'Reference fails reviewed checks: {task_id}: {reference}')
        for mutation in generate_mutations(row['reference_code'], limit=config['max_variants']):
            result = run_code(mutation['code'], row['tests'], row['test_setup_code'], execution)
            audit.append({'task_id': task_id, 'stage': 'mutation', 'mutation_id': mutation['mutation_id'], **result})
            if result['status'] != 'test_failure':
                continue
            public_index = next(test['index'] for test in result['tests'] if test['status'] == 'test_failure')
            public = row['tests'][public_index]
            prompt = (
                f"Task: {row['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
                f"Known failing check:\n```python\n{public}\n```\n\n"
                'Return only the full corrected Python module. Preserve the function interfaces.'
            )
            examples.append({
                'task_id': task_id, 'group_id': row['group_id'], 'prompt': prompt,
                'reference_code': row['reference_code'], 'source_record_hash': row['record_hash'],
                'mutation': mutation, 'public_test_index': public_index,
                'source_tests': row['tests'], 'extra_tests': checks,
                'test_setup_code': row['test_setup_code'],
            })
            print(f"Frozen {len(examples)}/{len(config['tasks'])}: {task_id}", flush=True)
            break
        else:
            raise RuntimeError(f'No assertion-detectable mutation within budget: {task_id}')
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('valid.jsonl', examples), ('execution_audit.jsonl', audit)]:
        (output / name).write_text(''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in rows))
    report = {
        'schema_version': 1, 'purpose': config['purpose'], 'selection': config['selection'],
        'source': manifest['source'], 'config_sha256': file_sha256(args.config),
        'source_manifest_sha256': file_sha256(source / 'manifest.json'),
        'source_training_sha256': file_sha256(source / 'train.jsonl'),
        'file_sha256': {name: file_sha256(output / name) for name in ('valid.jsonl', 'execution_audit.jsonl')},
        'task_ids': [row['task_id'] for row in examples],
        'task_count': len(examples), 'group_count': len({row['group_id'] for row in examples}),
        'source_tests_per_task': [len(row['source_tests']) for row in examples],
        'extra_tests_per_task': [len(row['extra_tests']) for row in examples],
        'source_training_task_overlap': 0, 'source_training_group_overlap': 0,
        'reference_checks': 'All references pass source and hand-written extra checks in Docker.',
        'excluded_review_notes': config['excluded_review_notes'], 'execution': execution,
        'limitations': [
            'A manually selected development pilot, not a representative final test or an official MBPP score.',
            'Extra checks were authored before generation and also validate references; they are not independent final tests.',
            'Passing available checks does not prove semantic correctness; public tasks may have pretraining contamination.',
        ],
    }
    for path in (output / 'manifest.json', Path('reports/dev_pilot_data.json')):
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
