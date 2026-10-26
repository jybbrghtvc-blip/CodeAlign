"""Validate source references and select test-detectable repairs inside Docker."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.mutations import generate_mutations
from codealign.runner import load_execution_config, run_code


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/mbpp_source'))
    parser.add_argument('--output', type=Path, default=Path('data/repairs_smoke'))
    parser.add_argument('--train-count', type=int, default=8)
    parser.add_argument('--dev-count', type=int, default=2)
    parser.add_argument('--max-variants', type=int, default=6)
    args = parser.parse_args()
    if min(args.train_count, args.dev_count, args.max_variants) < 1:
        parser.error('counts must be positive')
    config = load_execution_config()
    source_manifest = json.loads((args.source / 'manifest.json').read_text())
    audit, examples = [], {'train': [], 'valid': []}
    for source_split, output_split, desired in [('train', 'train', args.train_count), ('dev', 'valid', args.dev_count)]:
        source_path = args.source / f'{source_split}.jsonl'
        actual_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if actual_sha != source_manifest['file_sha256'][source_path.name]:
            raise RuntimeError('Source split SHA256 mismatch')
        rows = [json.loads(line) for line in source_path.read_text().splitlines()]
        for row in rows:
            task_id = row['task_id']
            if task_id in config['exclude_reference_task_ids']:
                audit.append({'task_id': task_id, 'stage': 'reference', 'status': 'excluded_manual_review'})
                continue
            reference = run_code(row['reference_code'], row['tests'], row['test_setup_code'], config)
            audit.append({'task_id': task_id, 'stage': 'reference', **reference})
            if reference['status'] != 'pass':
                continue
            for mutation in generate_mutations(row['reference_code'], limit=args.max_variants):
                result = run_code(mutation['code'], row['tests'], row['test_setup_code'], config)
                audit.append({'task_id': task_id, 'stage': 'mutation', 'mutation_id': mutation['mutation_id'], **result})
                # Use logic failures, rather than syntax/import/runtime crashes, for this first batch.
                if result['status'] != 'test_failure':
                    continue
                failed = next(item['index'] for item in result['tests'] if item['status'] == 'test_failure')
                public_test = row['tests'][failed]
                prompt = (
                    f"Task: {row['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
                    f"Known failing check:\n```python\n{public_test}\n```\n\n"
                    'Return only the full corrected Python module. Preserve the function interfaces.'
                )
                examples[output_split].append({
                    'prompt': prompt, 'completion': row['reference_code'], 'task_id': task_id,
                    'group_id': row['group_id'], 'source_record_hash': row['record_hash'],
                    'source': row['source'], 'mutation': mutation,
                    'public_test': public_test,
                    'reserved_tests': [test for i, test in enumerate(row['tests']) if i != failed],
                    'test_setup_code': row['test_setup_code'],
                    'reference_validation': 'passes_available_tests',
                    'mutation_validation': 'fails_available_assertion',
                    'semantic_correctness_proven': False,
                })
                print(f"{output_split}: {len(examples[output_split])}/{desired} {task_id}", flush=True)
                break
            if len(examples[output_split]) >= desired:
                break
        if len(examples[output_split]) < desired:
            raise RuntimeError(f'Only {len(examples[output_split])} verified repairs available for {output_split}')
    train_groups = {item['group_id'] for item in examples['train']}
    valid_groups = {item['group_id'] for item in examples['valid']}
    if train_groups & valid_groups:
        raise RuntimeError('Source groups cross splits')
    args.output.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, rows in examples.items():
        content = jsonl(rows)
        (args.output / f'{split}.jsonl').write_text(content)
        files[f'{split}.jsonl'] = hashlib.sha256(content.encode()).hexdigest()
    (args.output / 'execution_audit.jsonl').write_text(jsonl(audit))
    report = {
        'schema_version': 1, 'purpose': 'small data-pipeline and training smoke test only',
        'execution': config, 'source': source_manifest['source'],
        'counts': {key: len(value) for key, value in examples.items()},
        'reference_status_counts': dict(Counter(item['status'] for item in audit if item['stage'] == 'reference')),
        'mutation_status_counts': dict(Counter(item['status'] for item in audit if item['stage'] == 'mutation')),
        'tasks': {key: [item['task_id'] for item in rows] for key, rows in examples.items()},
        'file_sha256': files, 'group_overlap': 0,
        'limitations': 'References only pass available source tests; semantic correctness is not proven. Reserved tests are source tests, not an independent enhanced suite. No model scores are reported.',
    }
    (args.output / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    Path('reports/repairs_smoke.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    item = next((row for row in examples['train'] if row['task_id'].endswith('/602')), examples['train'][0])
    preview = '\n'.join(['# 第一条已执行验证的修复样本', '', f"原问题：{item['task_id']}", '',
        '## 输入 prompt', '', item['prompt'], '', '## 目标 completion', '', '```python', item['completion'], '```', '',
        '## 保留检查', '', '以下未放入 prompt，但已用于样本筛选，不能称为独立的最终测试集。', '',
        '```python', *item['reserved_tests'], '```', '',
        '参考实现通过现有测试，缺陷版本至少触发一条断言失败；这不构成对所有输入正确性的证明。', ''])
    (args.output / 'sample_preview.md').write_text(preview)
    print(json.dumps(report['counts']), flush=True)


if __name__ == '__main__':
    main()
