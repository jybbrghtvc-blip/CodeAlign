import unittest

from codealign.review import validate_reviews


class ReviewTests(unittest.TestCase):
    def test_ledger_cannot_omit_or_invent_a_frozen_task(self):
        with self.assertRaises(ValueError):
            validate_reviews({'1': {'decision': 'exclude', 'reason': 'ambiguous'}}, ['1', '2'])
        with self.assertRaises(ValueError):
            validate_reviews({'2': {'decision': 'exclude', 'reason': 'ambiguous'}}, ['1'])

    def test_include_requires_contract_and_three_assertions(self):
        for entry in ({'decision': 'include', 'extra_tests': ['assert True'] * 3},
                      {'decision': 'include', 'contract': 'positive integers', 'extra_tests': ['assert True']},
                      {'decision': 'include', 'contract': 'positive integers',
                       'extra_tests': ['assert True', 'assert True', 'x = 1']}):
            with self.assertRaises(ValueError):
                validate_reviews({'1': entry}, ['1'])

    def test_checks_are_only_parsed_and_exclusions_need_a_reason(self):
        validate_reviews({'1': {'decision': 'include', 'contract': 'reviewed',
                                'extra_tests': ["assert undefined_name()", 'assert False', 'assert 1 == 2']}}, ['1'])
        with self.assertRaises(ValueError):
            validate_reviews({'1': {'decision': 'exclude'}}, ['1'])
