import tempfile
import unittest
from pathlib import Path

from codealign.evaluation import assert_disjoint, extract_candidate, summarize


class EvaluationTests(unittest.TestCase):
    def test_raw_and_single_fence(self):
        code = 'def f():\n    return 1'
        for text in (code, f'```python\n{code}\n```', f'```\n{code}\n```'):
            self.assertEqual(extract_candidate(text), {'status': 'parsed', 'code': code})

    def test_no_guessing_or_repair(self):
        self.assertEqual(extract_candidate('')['status'], 'empty_output')
        self.assertEqual(extract_candidate('def f(')['status'], 'syntax_error')
        self.assertEqual(extract_candidate('```python\nx=1')['status'], 'format_error')
        self.assertEqual(extract_candidate('```python\nx=1\n```\n```python\nx=2\n```')['status'], 'format_error')

    def test_parsing_does_not_execute(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / 'must_not_exist'
            result = extract_candidate(f"open({str(marker)!r}, 'w').write('bad')")
            self.assertEqual(result['status'], 'parsed')
            self.assertFalse(marker.exists())

    def test_all_failures_count_in_denominator(self):
        rows = [{'task_id': str(i), 'status': status, 'finish_reason': 'stop'}
                for i, status in enumerate(('pass', 'syntax_error', 'timeout', 'test_failure'))]
        report = summarize(rows, 4)
        self.assertEqual(report['single_attempt_success_rate'], .25)
        self.assertTrue(report['complete'])
        self.assertEqual(report['evaluated_tasks'], 4)

    def test_partial_run_and_duplicates(self):
        row = {'task_id': 'a', 'status': 'pass', 'finish_reason': 'length'}
        self.assertFalse(summarize([row], 2)['complete'])
        with self.assertRaises(ValueError):
            summarize([row, row], 2)

    def test_task_and_group_leakage_rejected(self):
        train = [{'task_id': 'a', 'group_id': 'g'}]
        assert_disjoint([{'task_id': 'b', 'group_id': 'h'}], train)
        for candidate in ({'task_id': 'a', 'group_id': 'h'}, {'task_id': 'b', 'group_id': 'g'}):
            with self.assertRaises(ValueError):
                assert_disjoint([candidate], train)


if __name__ == '__main__':
    unittest.main()
