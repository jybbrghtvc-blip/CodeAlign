"""Validate a complete, explicit review ledger without running any assertion."""

import ast


def validate_reviews(reviews, task_ids):
    if set(reviews) != set(task_ids):
        raise ValueError('Review decisions must cover exactly the frozen candidates')
    for key, entry in reviews.items():
        decision = entry.get('decision')
        if decision not in ('include', 'exclude'):
            raise ValueError(f'Missing explicit review decision: {key}')
        if decision == 'include':
            if not entry.get('contract', '').strip() or len(entry.get('extra_tests', [])) < 3:
                raise ValueError('Included references need a contract and three independent checks')
            checks = entry['extra_tests']
        else:
            if not entry.get('reason', '').strip():
                raise ValueError('Excluded references need an explanation')
            checks = entry.get('probes', [])
        for check in checks:
            tree = ast.parse(check)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
                raise ValueError('Review checks must each be one assertion')
