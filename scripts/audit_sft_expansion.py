"""Execute frozen semantic-review checks; keep exclusions and probes separate."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, file_sha256, fingerprint
from codealign.review import validate_reviews
from codealign.runner import load_execution_config, run_code


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/sft_expansion_review_v1.json'))
    parser.add_argument('--output', type=Path, default=Path('data/sft_expansion_audit_v1'))
    parser.add_argument('--report', type=Path, default=Path('reports/sft_expansion_review.json'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if file_sha256(config['candidate_file']) != config['candidate_sha256']:
        raise RuntimeError('Frozen candidate file changed')
    rows = read_rows(config['candidate_file'])
    validate_reviews(config['reviews'], [str(r['upstream_task_id']) for r in rows])
    assert_disjoint(rows, read_rows('data/mbpp_source/dev.jsonl'))
    assert_disjoint(rows, read_rows('data/sft_curated_v1/train.jsonl'))
    source = {r['task_id']: r for r in read_rows('data/mbpp_source/train.jsonl')}
    if any(row['record_hash'] != source[row['task_id']]['record_hash'] for row in rows):
        raise RuntimeError('Candidate source provenance mismatch')
    execution = load_execution_config()
    protocol = {'review_config_sha256': file_sha256(args.config), 'candidate_sha256': config['candidate_sha256'],
                'source_training_sha256': file_sha256('data/mbpp_source/train.jsonl'),
                'task_ids': [r['task_id'] for r in rows], 'execution': execution,
                'implementation_sha256': {p: file_sha256(p) for p in (
                    'scripts/audit_sft_expansion.py', 'codealign/review.py', 'codealign/runner.py')}}
    sha = fingerprint(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path, journal = args.output / 'protocol.json', args.output / 'results.jsonl'
    saved = {'sha256': sha, 'protocol': protocol}
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != saved:
            raise RuntimeError('Review protocol changed; use a new audit output directory')
    else:
        protocol_path.write_text(json.dumps(saved, indent=2) + '\n')
    results = read_rows(journal) if journal.exists() else []
    if ([r['task_id'] for r in results] != protocol['task_ids'][:len(results)]
            or any(r['protocol_sha256'] != sha for r in results)):
        raise RuntimeError('Review journal mismatch')
    for row in rows[len(results):]:
        entry = config['reviews'][str(row['upstream_task_id'])]
        source_result = run_code(row['reference_code'], row['tests'], row['test_setup_code'], execution)
        checks = entry['extra_tests'] if entry['decision'] == 'include' else entry.get('probes', [])
        extra = run_code(row['reference_code'], checks, row['test_setup_code'], execution) if checks else None
        verified = (entry['decision'] == 'include' and source_result['status'] == 'pass'
                    and extra is not None and extra['status'] == 'pass')
        result = {'task_id': row['task_id'], 'record_hash': row['record_hash'], 'group_id': row['group_id'],
                  'protocol_sha256': sha, 'decision': entry['decision'],
                  'review_note': entry.get('contract', entry.get('reason')),
                  'source_checks': source_result, 'independent_checks_or_exclusion_probes': extra,
                  'reference_review_accepted': verified, 'semantic_correctness_proven': False}
        with journal.open('a') as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        results.append(result)
        print(f'{len(results)}/{len(rows)} {row["task_id"]}: decision={entry["decision"]}; '
              f'checks={None if extra is None else extra["status"]}; accepted={verified}', flush=True)
    report = {'protocol_sha256': sha, 'protocol': protocol, 'complete': len(results) == len(rows),
              'decisions': dict(Counter(r['decision'] for r in results)),
              'accepted_references': sum(r['reference_review_accepted'] for r in results),
              'included_but_failed_review': [r['task_id'] for r in results
                                            if r['decision'] == 'include' and not r['reference_review_accepted']],
              'excluded_with_probe_failures': [r['task_id'] for r in results if r['decision'] == 'exclude'
                                             and r['independent_checks_or_exclusion_probes'] is not None
                                             and r['independent_checks_or_exclusion_probes']['status'] != 'pass'],
              'results_sha256': file_sha256(journal), 'per_task': results,
              'limitations': ['Review includes stated input contracts and bounded property checks, not semantic proof.',
                              'Exclusion probes document an interpretation; ambiguous contracts are excluded conservatively.',
                              'Accepted references still need assertion-detectable mutations before entering repair SFT.']}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('accepted_references', 'included_but_failed_review')}), flush=True)


if __name__ == '__main__':
    main()
