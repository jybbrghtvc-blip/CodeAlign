"""Audit and freeze a declared confirmation partition before any model output."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.confirmation import make_example
from codealign.evaluation import assert_disjoint, file_sha256, fingerprint
from codealign.mutations import generate_mutations
from codealign.review import validate_reviews
from codealign.runner import load_execution_config, run_code


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--partition', choices=('primary', 'supplemental'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    ledger_path = Path('configs/sft_confirmation_review.json')
    ledger = json.loads(ledger_path.read_text())['reviews']
    selections = [json.loads(Path(p).read_text()) for p in (
        'configs/confirmation_v1_selection.json', 'configs/sft_closure_additional_selection.json')]
    validate_reviews(ledger, [r['task_id'].rsplit('/', 1)[-1] for s in selections for r in s['task_records']])
    source_path = Path('data/mbpp_source/dev.jsonl')
    if file_sha256(source_path) != selection['source_development_sha256']:
        raise RuntimeError('Source development partition changed')
    source = {r['task_id']: r for r in read_rows(source_path)}
    selected = [source[r['task_id']] for r in selection['task_records']]
    if any(row['record_hash'] != meta['record_hash'] or row['group_id'] != meta['group_id']
           for row, meta in zip(selected, selection['task_records'])):
        raise RuntimeError('Frozen selection provenance changed')
    assert_disjoint(selected, read_rows('data/mbpp_source/train.jsonl'))
    assert_disjoint(selected, read_rows('data/dev_pilot/valid.jsonl'))
    if args.partition == 'supplemental':
        assert_disjoint(selected, selections[0]['task_records'])
    execution = load_execution_config()
    protocol = {'partition': args.partition, 'selection_sha256': file_sha256(args.selection),
                'review_ledger_sha256': file_sha256(ledger_path), 'source_development_sha256': file_sha256(source_path),
                'source_training_sha256': file_sha256('data/mbpp_source/train.jsonl'),
                'pilot_sha256': file_sha256('data/dev_pilot/valid.jsonl'),
                'task_records': selection['task_records'], 'mutation_limit': 24,
                'mutation_selection': 'first source-assertion-detectable mutation; no added tests used to select',
                'execution': execution,
                'implementation_sha256': {p: file_sha256(p) for p in (
                    'scripts/build_sft_confirmation.py', 'codealign/confirmation.py',
                    'codealign/mutations.py', 'codealign/review.py', 'codealign/runner.py')}}
    sha = fingerprint(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    frozen, journal = args.output / 'protocol.json', args.output / 'execution_audit.jsonl'
    expected = {'sha256': sha, 'protocol': protocol}
    if frozen.exists():
        if json.loads(frozen.read_text()) != expected:
            raise RuntimeError('Builder protocol changed; choose a new output directory')
    else:
        dump(frozen, expected)
    audited = read_rows(journal) if journal.exists() else []
    if ([r['task_id'] for r in audited] != [r['task_id'] for r in selected[:len(audited)]]
            or any(r['protocol_sha256'] != sha for r in audited)):
        raise RuntimeError('Confirmation audit journal changed')
    for row in selected[len(audited):]:
        review = ledger[row['task_id'].rsplit('/', 1)[-1]]
        included = review['decision'] == 'include'
        extra = review['extra_tests'] if included else review.get('probes', [])
        reference = run_code(row['reference_code'], row['tests'], row['test_setup_code'], execution)
        independent = run_code(row['reference_code'], extra, row['test_setup_code'], execution) if extra else None
        result = {'task_id': row['task_id'], 'group_id': row['group_id'], 'record_hash': row['record_hash'],
                  'protocol_sha256': sha, 'review': review, 'source_reference_checks': reference,
                  'independent_checks_or_exclusion_probes': independent, 'mutations': [], 'example': None}
        if not included:
            result['outcome'] = 'excluded_by_review'
        elif reference['status'] != 'pass' or independent['status'] != 'pass':
            result['outcome'] = 'included_reference_failed_checks'
        else:
            result['outcome'] = 'no_assertion_detectable_mutation'
            for mutation in generate_mutations(row['reference_code'], limit=24):
                checked = run_code(mutation['code'], row['tests'], row['test_setup_code'], execution)
                result['mutations'].append({'mutation_id': mutation['mutation_id'], **checked})
                if checked['status'] == 'test_failure':
                    result['example'] = make_example(row, extra, mutation, checked, review['family'])
                    result['outcome'] = 'frozen'
                    break
        with journal.open('a') as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        audited.append(result)
        print(f'{len(audited)}/{len(selected)} {row["task_id"]}: {result["outcome"]}', flush=True)
    failed = [r['task_id'] for r in audited if r['outcome'] == 'included_reference_failed_checks']
    if failed:
        raise RuntimeError('Review requires correction before confirmation generation: ' + repr(failed))
    examples = [r['example'] for r in audited if r['example'] is not None]
    if not examples:
        raise RuntimeError('No eligible confirmation tasks; do not run models')
    assert_disjoint(examples, read_rows('data/mbpp_source/train.jsonl'))
    (args.output / 'valid.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in examples))
    source_manifest = json.loads(Path('data/mbpp_source/manifest.json').read_text())
    manifest = {
        'schema_version': 1, 'purpose': 'untuned SFT confirmation partition: ' + args.partition,
        'partition': args.partition, 'selection': selection['selection'], 'source': source_manifest['source'],
        'builder_protocol_sha256': sha, 'source_training_sha256': protocol['source_training_sha256'],
        'file_sha256': {name: file_sha256(args.output / name) for name in ('valid.jsonl', 'execution_audit.jsonl')},
        'task_ids': [r['task_id'] for r in examples], 'task_count': len(examples),
        'group_count': len({r['group_id'] for r in examples}), 'candidate_count': len(selected),
        'outcome_counts': dict(Counter(r['outcome'] for r in audited)),
        'semantic_family_counts': dict(Counter(r['semantic_family'] for r in examples)),
        'source_training_task_overlap': 0, 'source_training_group_overlap': 0,
        'pilot_task_and_group_overlap': 0, 'execution': execution,
        'limitations': ['Internal source-training split confirmation, not official MBPP or final project testing.',
                        'Review and checks were frozen before these questions had model outputs; no performance-based replacements.',
                        'Finite checks and explicitly stated input contracts do not establish full semantic correctness.',
                        'Arithmetic/comparison/integer mutation families exclude many otherwise valid tasks.',
                        'Semantic families may contain multiple task IDs; do not inflate independence across families or seeds.'],
    }
    dump(args.output / 'manifest.json', manifest)
    report = {**manifest, 'audit': audited, 'ready_for_evaluation': True}
    dump(args.report, report)
    print(json.dumps({'partition': args.partition, 'tasks': len(examples), 'outcomes': manifest['outcome_counts']}), flush=True)


if __name__ == '__main__':
    main()
