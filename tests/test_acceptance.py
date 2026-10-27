import unittest

from codealign.acceptance import family_summary, seed_summary


class AcceptanceSummaryTests(unittest.TestCase):
    def test_seed_denominator_does_not_multiply_question_count(self):
        result = seed_summary({'42': 13, '7': 11, '2026': 13}, 20)
        self.assertEqual(result['tasks_per_seed'], 20)
        self.assertEqual(result['seed_count'], 3)
        self.assertAlmostEqual(result['mean_success_rate'], (13 + 11 + 13) / 60)
        self.assertEqual(result['passed_range'], [11, 13])

    def test_semantic_duplicate_tasks_share_one_family_weight(self):
        rows = [{'task_id': 'a', 'status': 'pass'}, {'task_id': 'b', 'status': 'pass'},
                {'task_id': 'c', 'status': 'test_failure'}]
        result = family_summary(rows, {'a': 'product', 'b': 'product', 'c': 'heap'})
        self.assertEqual(result['family_count'], 2)
        self.assertEqual(result['macro_family_success_rate'], .5)

    def test_invalid_counts_and_duplicate_tasks_rejected(self):
        with self.assertRaises(ValueError):
            seed_summary({'42': 21}, 20)
        with self.assertRaises(ValueError):
            family_summary([{'task_id': 'a', 'status': 'pass'}] * 2, {'a': 'product'})
