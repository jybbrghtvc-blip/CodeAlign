import unittest

from codealign.repair_request import repair_prompt, validate_request


class RepairRequestTests(unittest.TestCase):
    def example(self):
        return {'instruction': 'Add one.', 'buggy_code': 'def f(x): return x-1',
                'public_test': 'assert f(1)==2', 'checks': ['assert f(99)==100'],
                'test_setup_code': 'hidden = 7'}

    def test_verifier_checks_and_setup_never_enter_model_prompt(self):
        prompt = repair_prompt(self.example())
        self.assertIn('assert f(1)==2', prompt)
        self.assertNotIn('assert f(99)==100', prompt)
        self.assertNotIn('hidden = 7', prompt)

    def test_code_is_parsed_without_execution(self):
        request = self.example()
        request['buggy_code'] = "raise RuntimeError('must not execute on host')"
        validate_request(request)

    def test_reference_or_malformed_request_is_rejected(self):
        for change in ({'reference_code': 'correct answer'}, {'public_test': 'print(1)'},
                       {'checks': 'not a list'}, {'buggy_code': 'def broken('}):
            with self.assertRaises((ValueError, SyntaxError)):
                validate_request({**self.example(), **change})
