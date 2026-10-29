"""Qualify fixed new training problems after separate label and blind-audit review."""

import ast
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.confirmation import make_example
from codealign.diverse_mutations import generate_diverse_mutations
from codealign.evaluation import assert_disjoint, file_sha256, fingerprint, text_sha256
from codealign.mutations import generate_mutations
from codealign.runner import load_execution_config, run_code


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def freeze(path, value, raw=False):
    path = Path(path)
    content = value if raw else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != content:
            raise ValueError('Frozen training qualification changed: ' + str(path))
        return
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(content)
    temporary.replace(path)


def main():
    source = Path('data/dpo_novel_source/records.jsonl')
    selection_path = Path('configs/dpo_novel_selection.json')
    label_path = Path('configs/dpo_novel_label_review.json')
    audit_path = Path('configs/dpo_novel_audit.json')
    rows, selection, label, blind = read(source), load(selection_path), load(label_path), load(audit_path)
    if (len(rows) != 60 or [r['task_id'] for r in rows] != selection['selected_task_ids']
            or file_sha256(source) != selection['source_records_sha256']):
        raise ValueError('Preselected60 source records changed')
    source_training = 'data/mbpp_source/train.jsonl'
    train = {row['task_id']: row for row in read(source_training)}
    for ledger in (label, blind):
        if (ledger['source_file_sha256'] != file_sha256(source)
                or ledger['source_training_sha256'] != file_sha256(source_training)
                or set(ledger['tasks']) != {r['task_id'] for r in rows}):
            raise ValueError('Blind/label review does not cover the fixed source')
    if label.get('selection_sha256') != file_sha256(selection_path):
        raise ValueError('Label review binds a different ID selection')
    for row in rows:
        if row != train[row['task_id']] or row['record_hash'] != selection['source_record_hashes'][row['task_id']]:
            raise ValueError('Novel task is not the original source-training record')
        for ledger, field in ((label, 'extra_tests'), (blind, 'audit_tests')):
            review = ledger['tasks'][row['task_id']]
            if review['decision'] not in ('include', 'exclude'):
                raise ValueError('Unknown blind review outcome')
            if review['decision'] == 'include':
                if len(review[field]) < 3:
                    raise ValueError('Included source lacks three new assertions')
                for check in review[field]:
                    body = ast.parse(check).body
                    if len(body) != 1 or not isinstance(body[0], ast.Assert):
                        raise ValueError('Review checks must be single assertions')
    old = read('data/coverage_sft_v1/D_review_corrected/train.jsonl')
    if {r['task_id'] for r in rows} & {r['task_id'] for r in old}:
        raise ValueError('Novel selection overlaps the old D81 pool')
    for holdout in ('data/mbpp_source/dev.jsonl', 'data/mbpp_validation_source/records.jsonl'):
        assert_disjoint(rows, read(holdout))
    output = Path('data/dpo_novel_training_v1')
    execution = load_execution_config()
    protocol = {'source_records_sha256': file_sha256(source), 'selection_sha256': file_sha256(selection_path),
                'label_review_sha256': file_sha256(label_path), 'blind_audit_sha256': file_sha256(audit_path),
                'source_training_sha256': file_sha256(source_training), 'execution': execution,
                'selection': 'all fixed60 reviewed; include intersection; no replacements; one hashpriority first qualifying mutant per problem;24perfamily',
                'audit_role': 'Reference validity only before generation; candidate audit only after pair freeze, never selects pairs',
                'implementations_sha256': {p: file_sha256(p) for p in (
                    'scripts/build_dpo_novel_training.py', 'codealign/confirmation.py', 'codealign/diverse_mutations.py',
                    'codealign/mutations.py', 'codealign/runner.py', 'codealign/evaluation.py')}}
    protocol_sha = fingerprint(protocol)
    freeze(output / 'protocol.json', {'sha256': protocol_sha, 'protocol': protocol})
    cache = output / 'checks'
    cache.mkdir(exist_ok=True)

    def execute(row, code, checks):
        request = {'code_sha256': text_sha256(code), 'tests_sha256': fingerprint(checks),
                   'setup_sha256': text_sha256(row['test_setup_code']), 'execution': execution,
                   'runner_sha256': protocol['implementations_sha256']['codealign/runner.py']}
        key = fingerprint(request)
        path = cache / (key + '.json')
        if path.exists():
            value = load(path)
            if value['request_sha256'] != key or value['result_sha256'] != fingerprint(value['result']):
                raise ValueError('Training qualification execution cache changed')
            return value['result']
        result = run_code(code, checks, row['test_setup_code'], execution)
        freeze(path, {'request_sha256': key, 'result_sha256': fingerprint(result), 'result': result})
        return result

    def qualify(row):
        review, audit = label['tasks'][row['task_id']], blind['tasks'][row['task_id']]
        result = {'task_id': row['task_id'], 'record_hash': row['record_hash'], 'protocol_sha256': protocol_sha,
                  'label_decision': review['decision'], 'blind_decision': audit['decision'], 'mutations': [], 'example': None}
        if review['decision'] != 'include' or audit['decision'] != 'include':
            result['outcome'] = 'excluded_static_reference_review'
            return result
        checks = row['tests'] + review['extra_tests']
        reference = execute(row, row['reference_code'], checks)
        result['reference_checks'] = reference
        audit_reference = execute(row, row['reference_code'], audit['audit_tests'])
        result['blind_reference_checks'] = audit_reference
        if reference['status'] != 'pass' or audit_reference['status'] != 'pass':
            result['outcome'] = 'reference_failed_predeclared_checks'
            return result
        families = [('legacy', generate_mutations), ('diverse', generate_diverse_mutations)]
        if int(hashlib.sha256(('family:' + row['task_id']).encode()).hexdigest(), 16) % 2:
            families.reverse()
        result['priority_family'] = families[0][0]
        result['outcome'] = 'no_qualifying_mutant'
        for family, generator in families:
            for mutation in generator(row['reference_code'], limit=24):
                source_result = execute(row, mutation['code'], row['tests'])
                event = {'family': family, 'mutation_id': mutation['mutation_id'], 'source': source_result}
                result['mutations'].append(event)
                if source_result['status'] != 'test_failure':
                    continue
                combined = execute(row, mutation['code'], checks)
                event['combined'] = combined
                if combined['status'] != 'test_failure':
                    continue
                example = make_example(row, review['extra_tests'], mutation, source_result, row['group_id'])
                result['example'] = {**example, 'example_id': row['task_id'] + '/' + mutation['mutation_id'],
                    'completion': ast.unparse(ast.parse(row['reference_code'])), 'reviewed_checks': checks,
                    'public_test': row['tests'][example['public_test_index']], 'defect_family': family}
                result['outcome'] = 'eligible'
                return result
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(qualify, rows))
    examples = [r['example'] for r in results if r['example'] is not None]
    if not examples:
        raise ValueError('No qualified new training examples; preserve negative evidence')
    for name, records in (('train.jsonl', examples), ('execution_audit.jsonl', results)):
        freeze(output / name, ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n' for r in records), raw=True)
    manifest = {'schema_version': 1, 'source_training_sha256': protocol['source_training_sha256'],
                'builder_protocol_sha256': protocol_sha, 'candidate_tasks': 60, 'task_count': len(examples),
                'example_count': len(examples), 'task_ids': [r['task_id'] for r in examples],
                'outcome_counts': dict(Counter(r['outcome'] for r in results)),
                'defect_family_counts': dict(Counter(r['defect_family'] for r in examples)),
                'file_sha256': {name: file_sha256(output / name) for name in ('train.jsonl', 'execution_audit.jsonl')},
                'all_tasks_from_source_training': True, 'novel_to_retained_sft_and_D81': True,
                'model_outputs_used_for_selection': False}
    freeze(output / 'manifest.json', manifest)
    subset = {'source_file_sha256': file_sha256(output / 'train.jsonl'),
              'source_training_sha256': protocol['source_training_sha256'], 'original_blind_ledger_sha256': file_sha256(audit_path),
              'eligibility_protocol_sha256': protocol_sha,
              'tasks': {r['task_id']: blind['tasks'][r['task_id']] for r in examples}}
    freeze('configs/dpo_novel_sampling_audit.json', subset)
    freeze('reports/dpo/novel_eligibility.json', {'manifest': manifest, 'audits': [{k: v for k, v in r.items() if k != 'example'} for r in results]})
    print(json.dumps({'eligible': len(examples), 'outcomes': manifest['outcome_counts'], 'data_sha256': file_sha256(output / 'train.jsonl')}))


if __name__ == '__main__':
    main()
