"""Reproduce the prime-reference audit and verify a curated repair in Docker."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.runner import run_code


FIXED = '''def prime_num(num):
    if num < 2:
        return False
    divisor = 2
    while divisor * divisor <= num:
        if num % divisor == 0:
            return False
        divisor += 1
    return True
'''


def main():
    rows = [json.loads(line) for line in Path('data/mbpp_source/train.jsonl').read_text().splitlines()]
    row = next(item for item in rows if item['upstream_task_id'] == 605)
    tests = [f'assert prime_num({n}) is {expected}' for n, expected in
             [(-3, False), (0, False), (1, False), (2, True), (3, True),
              (4, False), (9, False), (13, True), (25, False)]]
    original = run_code(row['reference_code'], row['tests'])
    enhanced = run_code(row['reference_code'], tests)
    fixed = run_code(FIXED, row['tests'] + tests)
    if original['status'] != 'pass' or enhanced['status'] != 'test_failure' or fixed['status'] != 'pass':
        raise RuntimeError('Prime audit did not reproduce expected behavior')
    report = {
        'task_id': row['task_id'], 'source': row['source'],
        'original_available_tests': original, 'original_enhanced_tests': enhanced,
        'curated_fix': FIXED, 'curated_fix_combined_tests': fixed,
        'enhanced_tests': tests, 'training_status': 'excluded from current smoke batch',
        'limitations': 'Handwritten edge cases for one task, not an independent benchmark or full correctness proof.',
    }
    Path('reports/mbpp_605_execution.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'original_on_source_tests': original['status'],
                      'original_on_edge_cases': enhanced['status'],
                      'curated_fix_on_all_checks': fixed['status']}, indent=2))


if __name__ == '__main__':
    main()
