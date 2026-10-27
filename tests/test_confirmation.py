import unittest

from codealign.confirmation import make_example


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.row = {'task_id': 't1', 'group_id': 'g1', 'record_hash': 'h1', 'instruction': 'Add one.',
                    'reference_code': 'def f(x): return x+1', 'test_setup_code': '',
                    'tests': ['assert f(1)==2', 'assert f(2)==3', 'assert f(3)==4']}
        self.mutation = {'code': 'def f(x): return x-1', 'mutation_id': 'm1'}

    def test_only_source_public_check_enters_prompt(self):
        result = make_example(self.row, ['assert f(99)==100'], self.mutation,
                              {'status': 'test_failure', 'tests': [{'index': 1, 'status': 'test_failure'}]}, 'addition')
        self.assertIn('assert f(2)==3', result['prompt'])
        for hidden in ('assert f(1)==2', 'assert f(3)==4', 'assert f(99)==100', self.row['reference_code']):
            self.assertNotIn(hidden, result['prompt'])
        self.assertEqual(result['public_test_index'], 1)
        self.assertEqual(result['semantic_family'], 'addition')

    def test_runtime_or_out_of_source_indices_are_rejected(self):
        for execution in ({'status': 'runtime_error', 'tests': []},
                          {'status': 'test_failure', 'tests': [{'index': 3, 'status': 'test_failure'}]},
                          {'status': 'test_failure', 'tests': []}):
            with self.assertRaises(ValueError):
                make_example(self.row, [], self.mutation, execution, 'addition')
