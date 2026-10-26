import copy
import unittest

from scripts.compare_repairs import compare


class ComparisonTests(unittest.TestCase):
    def reports(self):
        base = {'summary': {'complete': True, 'all_checks_passed': 1, 'single_attempt_success_rate': .5},
                'protocol': {'config': {'adapter_path': None, 'max_tokens': 512}, 'adapter_files_sha256': None},
                'protocol_sha256': 'base',
                'per_task': [{'task_id': 'a', 'status': 'pass'}, {'task_id': 'b', 'status': 'test_failure'}]}
        trained = copy.deepcopy(base)
        trained['protocol']['config']['adapter_path'] = 'adapter'
        trained['protocol']['adapter_files_sha256'] = {'adapters.safetensors': 'hash'}
        trained['per_task'] = [{'task_id': 'a', 'status': 'runtime_error'}, {'task_id': 'b', 'status': 'pass'}]
        return base, trained

    def test_equal_aggregate_score_still_reports_regression(self):
        report = compare(*self.reports())
        self.assertEqual(report['difference_percentage_points'], 0)
        self.assertEqual(report['transition_counts']['improved'], 1)
        self.assertEqual(report['transition_counts']['regressed'], 1)

    def test_changed_decoding_and_partial_runs_are_rejected(self):
        base, trained = self.reports()
        trained['protocol']['config']['max_tokens'] = 256
        with self.assertRaises(ValueError):
            compare(base, trained)
        base, trained = self.reports()
        trained['summary']['complete'] = False
        with self.assertRaises(ValueError):
            compare(base, trained)


if __name__ == '__main__':
    unittest.main()
