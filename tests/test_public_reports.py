import json
import unittest

from codealign.public_reports import confirmation_summary


class PublicAuditReportTests(unittest.TestCase):
    def test_modules_and_prompt_are_replaced_with_hashes_without_mutating_local_report(self):
        example = {'task_id': 't', 'group_id': 'g', 'source_record_hash': 'h', 'public_test_index': 0,
                   'semantic_family': 'f', 'prompt': 'PRIVATE_PROMPT', 'reference_code': 'PRIVATE_GOLD',
                   'mutation': {'code': 'PRIVATE_MUTATION', 'mutation_id': 'm'}}
        local = {'audit': [{'decision': 'include', 'example': example}]}
        public = confirmation_summary(local)
        encoded = json.dumps(public)
        for text in ('PRIVATE_PROMPT', 'PRIVATE_GOLD', 'PRIVATE_MUTATION'):
            self.assertNotIn(text, encoded)
        self.assertEqual(local['audit'][0]['example']['prompt'], 'PRIVATE_PROMPT')
        self.assertEqual(public['audit'][0]['example_summary']['mutation_id'], 'm')

    def test_excluded_record_keeps_its_decision(self):
        result = confirmation_summary({'audit': [{'decision': 'exclude', 'example': None}]})
        self.assertEqual(result['audit'][0]['decision'], 'exclude')
        self.assertIsNone(result['audit'][0]['example_summary'])
