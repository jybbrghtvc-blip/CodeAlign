import unittest

from codealign.preferences import build_pair, grade, unique_candidates


def candidate(identifier, code, statuses, response=None):
    return {'candidate_id': identifier, 'parse_status': 'parsed', 'finish_reason': 'stop',
            'code': code, 'response': code if response is None else response,
            'execution': {'tests': [{'index': i, 'status': value} for i, value in enumerate(statuses)]}}


class PreferenceTests(unittest.TestCase):
    def test_weak_label_does_not_inspect_stronger_failures(self):
        row = candidate('a', 'x=1', ['pass', 'test_failure'])
        self.assertEqual(grade(row, [0]), 'pass')
        self.assertEqual(grade(row, [0, 1]), 'test_failure')
        row['execution']['tests'][1]['status'] = 'runtime_error'
        self.assertEqual(grade(row, [0]), 'pass')
        self.assertEqual(grade(row, [0, 1]), 'runtime_error')

    def test_incomplete_and_runtime_outputs_cannot_be_logic_negatives(self):
        row = candidate('a', 'x=1', ['runtime_error'])
        self.assertEqual(grade(row, [0]), 'runtime_error')
        row['finish_reason'] = 'length'
        self.assertEqual(grade(row, [0]), 'incomplete_generation')
        row['finish_reason'] = 'stop'
        self.assertEqual(grade(row, [1]), 'incomplete_execution')

    def test_ast_duplicates_are_not_new_candidates(self):
        rows = [candidate('a', 'x = 1', ['pass']), candidate('b', 'x=1 # comment', ['pass']),
                candidate('c', 'x=2', ['test_failure'])]
        self.assertEqual([r['candidate_id'] for r in unique_candidates(rows)], ['a', 'c'])

    def test_pairs_preserve_actual_response_and_ignore_audit_feedback(self):
        example = {'prompt': 'repair', 'task_id': 'a', 'group_id': 'g', 'example_id': 'a/m'}
        good = candidate('good', 'x=1', ['pass'], '```python\nx=1\n```')
        bad = candidate('bad', 'x=2', ['test_failure'])
        result = build_pair(example, [good, bad], [0], 'weak')
        self.assertEqual(result['chosen'], good['response'])
        good['audit_execution'] = {'status': 'test_failure'}
        self.assertEqual(build_pair(example, [good, bad], [0], 'weak'), result)

    def test_all_pass_or_only_runtime_failures_yield_no_pair(self):
        example = {'prompt': 'repair', 'task_id': 'a', 'group_id': 'g', 'example_id': 'a/m'}
        good = candidate('good', 'x=1', ['pass'])
        crash = candidate('crash', 'x=2', ['runtime_error'])
        self.assertIsNone(build_pair(example, [good, crash], [0], 'strong'))
        self.assertIsNone(build_pair(example, [good], [0], 'strong'))


if __name__ == '__main__':
    unittest.main()
