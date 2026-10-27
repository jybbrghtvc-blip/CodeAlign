"""Construct confirmation prompts using only one source failing check."""


def make_example(row, extra_tests, mutation, executed, family):
    if executed['status'] != 'test_failure':
        raise ValueError('Confirmation mutations must produce a source assertion failure')
    failed = next((t['index'] for t in executed['tests'] if t['status'] == 'test_failure'), None)
    if type(failed) is not int or not 0 <= failed < len(row['tests']):
        raise ValueError('Failing check must be an original source check')
    public = row['tests'][failed]
    prompt = (f"Task: {row['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
              f"Known failing check:\n```python\n{public}\n```\n\n"
              'Return only the full corrected Python module. Preserve the function interfaces.')
    return {'task_id': row['task_id'], 'group_id': row['group_id'], 'prompt': prompt,
            'reference_code': row['reference_code'], 'source_record_hash': row['record_hash'],
            'mutation': mutation, 'public_test_index': failed, 'source_tests': row['tests'],
            'extra_tests': extra_tests, 'test_setup_code': row['test_setup_code'], 'semantic_family': family}
