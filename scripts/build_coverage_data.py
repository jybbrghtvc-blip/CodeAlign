"""Freeze a training-only 2x2 data/defect-coverage comparison, with Docker caches."""

import ast
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import assert_disjoint, file_sha256, fingerprint, text_sha256
from codealign.mutations import generate_mutations
from codealign.diverse_mutations import generate_diverse_mutations
from codealign.runner import load_execution_config, run_code
from build_edit_data import transform, write_dataset


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    root = Path('data/coverage_sft_v1')
    root.mkdir(parents=True, exist_ok=True)
    old_file = Path('data/sft_curated_v2/train.jsonl')
    old = read(old_file)
    source_path = Path('data/mbpp_source/train.jsonl')
    source = {row['task_id']: row for row in read(source_path)}
    review_path = Path('configs/edit_expansion_review.json')
    review = json.loads(review_path.read_text())
    candidates_path = Path('data/edit_expansion_candidates.jsonl')
    candidates = read(candidates_path)
    old_ids = {row['task_id'] for row in old}
    expected_candidates = [row for row in source.values() if row['task_id'] not in old_ids][:80]
    if candidates != expected_candidates or file_sha256(candidates_path) != review['candidate_source_sha256']:
        raise ValueError('Candidate selection changed')
    if [r['task_id'] for r in review['records']] != [r['task_id'] for r in candidates]:
        raise ValueError('Review does not cover fixed candidates in order')
    accepted = []
    for record in review['records']:
        row = source[record['task_id']]
        if review['candidate_source_record_hashes'][row['task_id']] != row['record_hash']:
            raise ValueError('Reviewed source changed')
        if record['decision'] == 'accept':
            if len(record['extra_tests']) < 3:
                raise ValueError('Insufficient independent checks')
            for check in record['extra_tests']:
                parsed = ast.parse(check)
                if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.Assert):
                    raise ValueError('Extra check must be a single assertion')
            accepted.append(record)
    checks_by_id = {r['task_id']: r['reviewed_checks'] for r in old}
    checks_by_id.update({r['task_id']: source[r['task_id']]['tests'] + r['extra_tests'] for r in accepted})
    task_ids = list(dict.fromkeys(r['task_id'] for r in old)) + [r['task_id'] for r in accepted]
    execution = load_execution_config()
    if set(task_ids) & set(execution['exclude_reference_task_ids']):
        raise ValueError('Known excluded reference selected')
    protocol = {
        'old_data_sha256': file_sha256(old_file), 'source_training_sha256': file_sha256(source_path),
        'review_sha256': file_sha256(review_path), 'candidate_sha256': file_sha256(candidates_path),
        'task_ids': task_ids, 'execution': execution, 'max_mutants_per_family': 24,
        'max_accepted_per_family_per_task': 2,
        'selection': 'first two deterministic mutants per family that cause assertion failure without runtime error; no model outputs',
        'implementation_sha256': {p: file_sha256(p) for p in ('scripts/build_coverage_data.py',
            'codealign/diverse_mutations.py', 'codealign/mutations.py', 'codealign/runner.py',
            'scripts/build_edit_data.py', 'codealign/evaluation.py')},
    }
    protocol_sha = fingerprint(protocol)
    frozen = root / 'protocol.json'
    saved = {'sha256': protocol_sha, 'protocol': protocol}
    if frozen.exists() and json.loads(frozen.read_text()) != saved:
        raise ValueError('Frozen data-building protocol changed')
    frozen.write_text(json.dumps(saved, indent=2) + '\n')
    cache = root / 'checks'
    cache.mkdir(exist_ok=True)

    def execute(row, code):
        request = {'code': code, 'tests': checks_by_id[row['task_id']],
                   'setup': row['test_setup_code'], 'execution': execution,
                   'runner_sha256': protocol['implementation_sha256']['codealign/runner.py']}
        sha = fingerprint(request)
        path = cache / (sha + '.json')
        if path.exists():
            item = json.loads(path.read_text())
            if item['request_sha256'] != sha or item['result_sha256'] != fingerprint(item['result']):
                raise ValueError('Execution cache changed')
            return item['result']
        result = run_code(code, request['tests'], request['setup'], execution)
        path.write_text(json.dumps({'request_sha256': sha, 'result_sha256': fingerprint(result), 'result': result}, indent=2) + '\n')
        return result

    old_examples = {r['example_id'] for r in old}

    def build(task_id):
        row = source[task_id]
        audit, additions = [], {'legacy': [], 'diverse': []}
        reference = execute(row, row['reference_code'])
        audit.append({'stage': 'reference', **reference})
        if reference['status'] != 'pass':
            return {'task_id': task_id, 'outcome': 'reference_rejected', 'audit': audit, 'additions': additions}
        families = [('diverse', generate_diverse_mutations)]
        if task_id not in old_ids:
            families.insert(0, ('legacy', generate_mutations))
        for family, generator in families:
            for mutation in generator(row['reference_code'], limit=24):
                example_id = task_id + '/' + mutation['mutation_id']
                if example_id in old_examples:
                    continue
                result = execute(row, mutation['code'])
                audit.append({'stage': family, 'mutation_id': mutation['mutation_id'], 'kind': mutation['kind'], **result})
                if result['status'] != 'test_failure':
                    continue
                public = checks_by_id[task_id][next(t['index'] for t in result['tests'] if t['status'] == 'test_failure')]
                prompt = (f"Task: {row['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
                          f"Known failing check:\n```python\n{public}\n```\n\n"
                          'Return only the full corrected Python module. Preserve the function interfaces.')
                additions[family].append({
                    'task_id': task_id, 'example_id': example_id, 'group_id': row['group_id'],
                    'source_record_hash': row['record_hash'], 'prompt': prompt, 'completion': row['reference_code'],
                    'mutation': mutation, 'public_test': public, 'reviewed_checks': checks_by_id[task_id],
                    'test_setup_code': row['test_setup_code'], 'reference_validation': 'passes_source_and_reviewed_extra_checks',
                    'semantic_correctness_proven': False,
                })
                if len(additions[family]) == 2:
                    break
        print(f"{task_id}: legacy={len(additions['legacy'])}, diverse={len(additions['diverse'])}", flush=True)
        return {'task_id': task_id, 'outcome': 'reference_passed', 'audit': audit, 'additions': additions}

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(build, task_ids))
    audit_file = root / 'execution_audit.jsonl'
    audit_file.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in outcomes))
    new_legacy = [r for row in outcomes for r in row['additions']['legacy']]
    old_diverse = [r for row in outcomes if row['task_id'] in old_ids for r in row['additions']['diverse']]
    new_diverse = [r for row in outcomes if row['task_id'] not in old_ids for r in row['additions']['diverse']]
    report = {'protocol_sha256': protocol_sha, 'protocol': protocol,
              'candidate_review_counts': dict(Counter(r['decision'] for r in review['records'])),
              'reference_outcome_counts': dict(Counter(row['outcome'] for row in outcomes)),
              'reference_rejected': [{'task_id': row['task_id'], 'checks': row['audit'][0]} for row in outcomes if row['outcome'] == 'reference_rejected'],
              'execution_audit_sha256': file_sha256(audit_file), 'datasets': {}}
    for label, rows in {'B': old + old_diverse, 'C': old + new_legacy,
                        'D': old + new_legacy + old_diverse + new_diverse}.items():
        # Preserve the original87 records before the already declared AST layout transform.
        if rows[:len(old)] != old:
            raise RuntimeError('Original examples changed')
        rows = list({row['example_id']: row for row in rows}.values())
        assert_disjoint(read('data/mbpp_source/dev.jsonl'), rows)
        formatted = [transform(row, 'module', True) for row in rows]
        manifest = write_dataset(root / label, formatted, 'train.jsonl', old_file,
                                 response_mode='module', coverage_protocol_sha256=protocol_sha,
                                 original_examples_preserved_before_layout=len(old),
                                 reviewed_domain_notes_sha256=file_sha256(review_path),
                                 limitations=['Training-only reviewed synthetic defects; finite checks do not prove correctness.',
                                              'Fixed updates do not imply equal token compute or equal problem exposures.'])
        report['datasets'][label] = {**manifest, 'examples': len(rows),
                                     'new_unique_tasks': len({r['task_id'] for r in rows} - old_ids),
                                     'group_count': len({r['group_id'] for r in rows}),
                                     'mutation_kinds': dict(Counter(r['mutation']['kind'] for r in rows))}
    Path('reports/edit_sft/coverage_data.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: {'tasks': v['accepted_tasks'], 'examples': v['examples']} for k, v in report['datasets'].items()}))


if __name__ == '__main__':
    main()
