"""Freeze every eligible reviewed official-validation derived repair before model outputs."""

import ast
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.confirmation import make_example
from codealign.evaluation import assert_disjoint, file_sha256, fingerprint, text_sha256
from codealign.mutations import generate_mutations
from codealign.runner import load_execution_config, run_code


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write(path, value):
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    source = Path('data/mbpp_validation_source')
    output = Path('data/mbpp_validation_confirmation_v1')
    ledger_path = Path('configs/mbpp_validation_confirmation_review.json')
    ledger, manifest = load(ledger_path), load(source / 'manifest.json')
    for name, expected in manifest['file_sha256'].items():
        if file_sha256(source / name) != expected:
            raise ValueError('Pinned validation source changed')
    if (file_sha256(source / 'records.jsonl') != ledger['source_records_sha256']
            or file_sha256(source / 'manifest.json') != ledger['source_manifest_sha256']
            or file_sha256(source / 'near_clones.json') != ledger['near_clone_flags_sha256']):
        raise ValueError('Reviewed source/clone ledger changed')
    rows, reviews = read(source / 'records.jsonl'), ledger['records']
    if len(rows) != 90 or [r['task_id'] for r in rows] != [r['task_id'] for r in reviews]:
        raise ValueError('Review must cover all90 in source order')
    flags = {r['task_id']: r for r in load(source / 'near_clones.json')['per_task']}
    for row, review in zip(rows, reviews):
        if row['record_hash'] != ledger['source_record_hashes'][row['task_id']]:
            raise ValueError('Source record provenance changed')
        if review['decision'] not in ('accept', 'exclude'):
            raise ValueError('Unknown review outcome')
        if review['decision'] == 'accept':
            if len(review['extra_tests']) < 3:
                raise ValueError('Accepted reference lacks independent checks')
            for check in review['extra_tests']:
                parsed = ast.parse(check)
                if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.Assert):
                    raise ValueError('Independent check must be one assertion')
    training = read('data/mbpp_source/train.jsonl')
    assert_disjoint(rows, training)
    execution = load_execution_config()
    protocol = {
        'source_manifest_sha256': file_sha256(source / 'manifest.json'),
        'source_records_sha256': file_sha256(source / 'records.jsonl'),
        'source_training_sha256': file_sha256('data/mbpp_source/train.jsonl'),
        'review_sha256': file_sha256(ledger_path), 'near_clone_flags_sha256': file_sha256(source / 'near_clones.json'),
        'execution': execution, 'candidate_tasks': [r['task_id'] for r in rows],
        'selection': 'all90 reviewed; exclude source300 exactprompt/AST or shingle>=.85 clones; first of24legacy mutants with source assertion failure and no combined runtime errors',
        'public_check': 'first failing original source assertion; extra assertion outcomes never enter model prompt',
        'implementations_sha256': {p: file_sha256(p) for p in ('scripts/build_mbpp_validation_confirmation.py',
            'codealign/confirmation.py', 'codealign/mutations.py', 'codealign/runner.py', 'codealign/evaluation.py')},
    }
    sha = fingerprint(protocol)
    output.mkdir(parents=True, exist_ok=True)
    frozen = {'sha256': sha, 'protocol': protocol}
    if (output / 'protocol.json').exists() and load(output / 'protocol.json') != frozen:
        raise ValueError('Validation builder protocol changed')
    write(output / 'protocol.json', frozen)
    cache = output / 'checks'
    cache.mkdir(exist_ok=True)

    def execute(row, code, tests):
        request = {'code_sha256': text_sha256(code), 'tests_sha256': fingerprint(tests),
                   'setup_sha256': text_sha256(row['test_setup_code']), 'execution': execution,
                   'runner_sha256': protocol['implementations_sha256']['codealign/runner.py']}
        request_sha = fingerprint(request)
        path = cache / (request_sha + '.json')
        if path.exists():
            saved = load(path)
            if saved['request_sha256'] != request_sha or saved['result_sha256'] != fingerprint(saved['result']):
                raise ValueError('Validation execution cache changed')
            return saved['result']
        result = run_code(code, tests, row['test_setup_code'], execution)
        write(path, {'request_sha256': request_sha, 'result_sha256': fingerprint(result), 'result': result})
        return result

    def audit(pair):
        row, review = pair
        flag = flags[row['task_id']]['all_source_training300']
        clone = any(flag[k] for k in ('near_clone_task_ids', 'exact_prompt_task_ids', 'exact_ast_task_ids'))
        result = {'task_id': row['task_id'], 'record_hash': row['record_hash'], 'review_decision': review['decision'],
                  'near_clone_flags_to_source300': flag, 'protocol_sha256': sha, 'example': None, 'mutations': []}
        if clone:
            result['outcome'] = 'excluded_source_training_near_clone'
        elif review['decision'] == 'exclude':
            result['outcome'] = 'excluded_static_reference_review'
        else:
            tests = row['tests'] + review['extra_tests']
            reference = execute(row, row['reference_code'], tests)
            result['reference_checks'] = reference
            result['outcome'] = 'reference_failed_reviewed_checks'
            if reference['status'] == 'pass':
                result['outcome'] = 'no_qualifying_assertion_detectable_mutation'
                for mutation in generate_mutations(row['reference_code'], limit=24):
                    checked = execute(row, mutation['code'], row['tests'])
                    event = {'mutation_id': mutation['mutation_id'], 'source': checked}
                    result['mutations'].append(event)
                    if checked['status'] != 'test_failure':
                        continue
                    combined = execute(row, mutation['code'], tests)
                    event['combined'] = combined
                    if combined['status'] != 'test_failure':
                        continue
                    result['example'] = make_example(row, review['extra_tests'], mutation, checked, row['group_id'])
                    result['outcome'] = 'eligible'
                    break
        print(row['task_id'] + ': ' + result['outcome'], flush=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        audited = list(pool.map(audit, zip(rows, reviews)))
    examples = [r['example'] for r in audited if r['example'] is not None]
    if not examples:
        raise ValueError('No eligible confirmation tasks')
    assert_disjoint(examples, training)
    for name, records in (('valid.jsonl', examples), ('execution_audit.jsonl', audited)):
        content = ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n' for r in records)
        path = output / name
        if path.exists() and path.read_text() != content:
            raise ValueError('Refusing to change frozen validation cohort')
        path.write_text(content)
    data_manifest = {'schema_version': 1, 'source': manifest['source'], 'purpose': 'Fresh in-distribution derived repair confirmation of frozen models; not official MBPP pass@1',
                     'builder_protocol_sha256': sha, 'source_training_sha256': protocol['source_training_sha256'],
                     'file_sha256': {p: file_sha256(output / p) for p in ('valid.jsonl', 'execution_audit.jsonl')},
                     'candidate_count': 90, 'task_count': len(examples), 'group_count': len({r['group_id'] for r in examples}),
                     'task_ids': [r['task_id'] for r in examples], 'outcome_counts': dict(Counter(r['outcome'] for r in audited)),
                     'source_training_task_overlap': 0, 'source_training_group_overlap': 0,
                     'model_outputs_used_for_selection': False, 'official_test500': 'not_downloaded_or_read',
                     'limitations': ['Reviewed synthetic single-edit repairs; finite extra checks do not prove correctness.',
                                    'All eligible tasks count, including model formatting/runtime failures. No score-based replacement.',
                                    'Namespace grouping and clone heuristics do not prove semantic independence or pretraining decontamination.',
                                    'C and checkpoint-selected followup models share this cohort; repeated seeds do not multiply independent tasks.']}
    write(output / 'manifest.json', data_manifest)
    publication = {'manifest': data_manifest, 'audits': [{k: v for k, v in r.items() if k != 'example'} for r in audited]}
    write(Path('reports/depth_sft/validation_eligibility.json'), publication)
    print(json.dumps({'tasks': len(examples), 'outcomes': data_manifest['outcome_counts'], 'data_sha256': data_manifest['file_sha256']['valid.jsonl']}))


if __name__ == '__main__':
    main()
