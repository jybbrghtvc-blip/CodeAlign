"""Compare complete repair evaluations only when their protocols match."""

import argparse
import copy
import json
from pathlib import Path


def comparable_protocol(report):
    protocol = copy.deepcopy(report['protocol'])
    protocol['config']['adapter_path'] = None
    protocol['adapter_files_sha256'] = None
    return protocol


def compare(base, trained):
    if not base['summary']['complete'] or not trained['summary']['complete']:
        raise ValueError('Both evaluations must be complete')
    if comparable_protocol(base) != comparable_protocol(trained):
        raise ValueError('Model, dataset, decoding or evaluator protocols differ')
    left, right = base['per_task'], trained['per_task']
    if [row['task_id'] for row in left] != [row['task_id'] for row in right]:
        raise ValueError('Evaluation tasks/order differ')
    transitions = {'improved': [], 'regressed': [], 'both_passed': [], 'both_failed': []}
    for before, after in zip(left, right):
        a, b = before['status'] == 'pass', after['status'] == 'pass'
        name = 'both_passed' if a and b else 'regressed' if a else 'improved' if b else 'both_failed'
        transitions[name].append({'task_id': before['task_id'], 'before': before['status'], 'after': after['status']})
    return {
        'purpose': 'paired development comparison of a fixed-budget SFT checkpoint; not an independent final test',
        'tasks': len(left), 'baseline_passed': base['summary']['all_checks_passed'],
        'sft_passed': trained['summary']['all_checks_passed'],
        'baseline_success_rate': base['summary']['single_attempt_success_rate'],
        'sft_success_rate': trained['summary']['single_attempt_success_rate'],
        'difference_percentage_points': 100 * (trained['summary']['all_checks_passed'] - base['summary']['all_checks_passed']) / len(left),
        'transition_counts': {key: len(rows) for key, rows in transitions.items()},
        'transitions': transitions,
        'baseline_protocol_sha256': base['protocol_sha256'], 'sft_protocol_sha256': trained['protocol_sha256'],
        'verified_equal_except_adapter': True,
        'limitations': ['20 manually selected development problems, one seed and one greedy candidate each.',
                        'No statistical/general benchmark improvement claim; independent final testing remains pending.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('reports/base_dev_pilot.json'))
    parser.add_argument('--trained', type=Path, default=Path('outputs/sft_v1_dev_pilot/report.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/sft_v1_comparison.json'))
    args = parser.parse_args()
    report = compare(json.loads(args.base.read_text()), json.loads(args.trained.read_text()))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('baseline_passed', 'sft_passed', 'difference_percentage_points', 'transition_counts')}))


if __name__ == '__main__':
    main()
