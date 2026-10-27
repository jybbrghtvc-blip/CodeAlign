"""Descriptive summaries that retain task/family and seed sample boundaries."""

from collections import defaultdict
from statistics import mean


def seed_summary(counts, tasks):
    if type(tasks) is not int or tasks < 1 or not counts:
        raise ValueError('Positive task count and nonempty seed results required')
    if any(type(n) is not int or not 0 <= n <= tasks for n in counts.values()):
        raise ValueError('Invalid per-seed passed count')
    values = list(counts.values())
    return {'tasks_per_seed': tasks, 'seed_count': len(values), 'passed_per_seed': counts,
            'mean_passed': mean(values), 'mean_success_rate': mean(values) / tasks,
            'passed_range': [min(values), max(values)],
            'success_rate_range': [min(values) / tasks, max(values) / tasks],
            'independence_note': 'Seeds reuse the same tasks; task sample size is not multiplied by seeds.'}


def family_summary(results, family_map):
    ids = [r['task_id'] for r in results]
    if not ids or len(set(ids)) != len(ids) or any(i not in family_map for i in ids):
        raise ValueError('Unique tasks and complete family labels required')
    families = defaultdict(list)
    for row in results:
        families[family_map[row['task_id']]].append(row['status'] == 'pass')
    rates = {name: mean(values) for name, values in sorted(families.items())}
    return {'task_count': len(ids), 'family_count': len(families),
            'per_family_success_rate': rates, 'macro_family_success_rate': mean(rates.values()),
            'note': 'Descriptive equal-family weighting; semantic labels do not prove independent observations.'}
