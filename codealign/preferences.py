"""Per-grader execution labels and deterministic, training-only pair selection."""

import ast

from codealign.evaluation import fingerprint, text_sha256


def grade(candidate, indices):
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('A nonempty set of grading indices is required')
    if candidate['parse_status'] != 'parsed':
        return 'invalid_output'
    if candidate['finish_reason'] != 'stop':
        return 'incomplete_generation'
    execution = candidate.get('execution')
    if execution is None:
        return 'incomplete_execution'
    results = {row['index']: row['status'] for row in execution['tests'] if row['index'] is not None}
    if any(index not in results for index in indices):
        return 'incomplete_execution'
    statuses = [results[index] for index in indices]
    if all(status == 'pass' for status in statuses):
        return 'pass'
    if all(status in ('pass', 'test_failure') for status in statuses):
        return 'test_failure'
    return 'runtime_error'


def unique_candidates(candidates):
    """Retain first completed candidate per exact AST, within one prompt."""
    unique, seen = [], set()
    for candidate in candidates:
        if candidate['parse_status'] != 'parsed' or candidate['finish_reason'] != 'stop':
            continue
        key = fingerprint(ast.dump(ast.parse(candidate['code']), include_attributes=False))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def build_pair(example, candidates, indices, grader):
    candidates = unique_candidates(candidates)
    chosen = next((row for row in candidates if grade(row, indices) == 'pass'), None)
    rejected = next((row for row in candidates if grade(row, indices) == 'test_failure'), None)
    if chosen is None or rejected is None:
        return None
    return {
        'prompt': example['prompt'], 'chosen': chosen['response'], 'rejected': rejected['response'],
        'task_id': example['task_id'], 'group_id': example['group_id'], 'example_id': example['example_id'],
        'grader': grader, 'grading_test_indices': indices,
        'chosen_id': chosen['candidate_id'], 'rejected_id': rejected['candidate_id'],
        'chosen_code_sha256': text_sha256(chosen['code']), 'rejected_code_sha256': text_sha256(rejected['code']),
        'pair_id': fingerprint([example['example_id'], grader, chosen['candidate_id'], rejected['candidate_id']]),
        'completion_source': 'verbatim model response; extracted code used only for execution',
        'label_claim': 'chosen passes selected checks; rejected fails an assertion within those checks',
    }
