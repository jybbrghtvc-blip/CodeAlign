"""Deterministic evaluation helpers; parsing never executes candidate code."""

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def text_sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()


def extract_candidate(text):
    """Accept raw Python or one whole-response Python/unlabelled fence.

    No prose removal, code completion, import insertion, or syntax repair is done.
    """
    code = text.strip()
    if not code:
        return {'status': 'empty_output', 'code': ''}
    if '```' in code:
        match = re.fullmatch(r'```(?:python|py)?[ \t]*\n(.*?)\n```', code, re.DOTALL)
        if not match or '```' in match.group(1):
            return {'status': 'format_error', 'code': '', 'message': 'Expected a single complete code block'}
        code = match.group(1).strip()
    if not code:
        return {'status': 'empty_output', 'code': ''}
    try:
        ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        return {'status': 'syntax_error', 'code': code, 'message': str(exc)[:300]}
    return {'status': 'parsed', 'code': code}


def assert_disjoint(rows, training_rows):
    task_ids = [row['task_id'] for row in rows]
    if len(task_ids) != len(set(task_ids)) or not rows:
        raise ValueError('Evaluation tasks must be nonempty and unique')
    for key in ('task_id', 'group_id'):
        if {row[key] for row in rows} & {row[key] for row in training_rows}:
            raise ValueError(f'Evaluation {key} overlaps the source training partition')


def summarize(results, expected_tasks):
    if not results or len({row['task_id'] for row in results}) != len(results):
        raise ValueError('Results must be nonempty with unique task IDs')
    if len(results) > expected_tasks:
        raise ValueError('More results than planned tasks')
    counts = dict(Counter(row['status'] for row in results))
    passed = counts.get('pass', 0)
    return {
        'planned_tasks': expected_tasks, 'evaluated_tasks': len(results),
        'complete': len(results) == expected_tasks,
        'all_checks_passed': passed, 'single_attempt_success_rate': passed / len(results),
        'status_counts': counts,
        'source_checks_passed': sum(row.get('source_passed', False) for row in results),
        'extra_checks_passed': sum(row.get('extra_passed', False) for row in results),
        'public_check_passed': sum(row.get('public_passed', False) for row in results),
        'length_limited_outputs': sum(row['finish_reason'] == 'length' for row in results),
        'denominator_policy': 'Every attempted task, including format/syntax/runtime errors and timeouts, counts in the denominator.',
    }
