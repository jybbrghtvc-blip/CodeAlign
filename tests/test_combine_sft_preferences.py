"""CPU-only union invariants: no candidate code is executed by these tests."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    'combine_sft_preferences', Path(__file__).resolve().parents[1] / 'scripts/combine_sft_preferences.py')
union = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(union)


class TinyTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        prefix = [1] + list(messages[0]['content'].encode()) + [2]
        return prefix if len(messages) == 1 else prefix + list(messages[1]['content'].encode()) + [3]


def execution(*statuses):
    overall = ('runtime_error' if 'runtime_error' in statuses else
               'test_failure' if 'test_failure' in statuses else 'pass')
    return {'status': overall, 'tests': [{'index': i, 'status': status} for i, status in enumerate(statuses)]}


def example(name='e1'):
    return {'example_id': name, 'task_id': 'task/' + name, 'group_id': 'group/' + name,
            'source_record_hash': 'source/' + name, 'prompt': 'Repair ' + name,
            'public_test': 'assert f() == 1', 'reviewed_checks': ['assert f() == 1', 'assert f() != 0'],
            'test_setup_code': '', 'completion': 'def f():\n    return 1',
            'mutation': {'code': 'def f():\n    return 0'}}


def candidate(name, value, weak, enhanced, row=None):
    row = row or example()
    return {'candidate_id': name, 'example_id': row['example_id'], 'task_id': row['task_id'],
            'code': 'def f():\n    return ' + str(value), 'parse_status': 'parsed', 'finish_reason': 'stop',
            'weak_execution': execution(weak), 'enhanced_execution': execution(*enhanced)}


class CombineTests(unittest.TestCase):
    def test_independent_weak_and_enhanced_first_labels(self):
        cs = [candidate('weak-only', 0, 'pass', ('pass', 'test_failure')),
              candidate('good', 1, 'pass', ('pass', 'pass')),
              candidate('bad', 2, 'test_failure', ('test_failure', 'test_failure'))]
        pairs, _ = union.select_pairs([example()], cs)
        self.assertEqual((pairs['weak_matched'][0]['chosen_id'], pairs['weak_matched'][0]['rejected_id']),
                         ('weak-only', 'bad'))
        self.assertEqual((pairs['enhanced_matched'][0]['chosen_id'], pairs['enhanced_matched'][0]['rejected_id']),
                         ('good', 'weak-only'))

    def test_duplicate_ast_retains_first_pool_candidate(self):
        first = candidate('pool1/first', 0, 'pass', ('pass', 'test_failure'))
        later = candidate('pool2/later', 0, 'pass', ('pass', 'pass'))
        later['code'] = 'def f( ):\n return 0 # same AST'
        bad = candidate('bad', 2, 'test_failure', ('test_failure', 'test_failure'))
        pairs, counts = union.select_pairs([example()], [first, later, bad])
        self.assertEqual(counts[0]['unique_completed_asts'], 2)
        self.assertEqual(pairs['weak_all'][0]['chosen_id'], 'pool1/first')
        self.assertEqual(pairs['enhanced_all'], [])

    def test_invalid_incomplete_and_runtime_are_not_assertion_negatives(self):
        cs = [candidate('good', 1, 'pass', ('pass', 'pass')),
              candidate('runtime', 2, 'runtime_error', ('pass', 'runtime_error')),
              candidate('incomplete', 3, 'test_failure', ('test_failure', 'test_failure')),
              candidate('invalid', 4, 'test_failure', ('test_failure', 'test_failure'))]
        cs[2]['finish_reason'] = 'length'
        cs[3]['parse_status'] = 'ineligible_completion'
        pairs, _ = union.select_pairs([example()], cs)
        self.assertTrue(all(not values for values in pairs.values()))

    def test_common_prompt_intersection_preserves_source_order(self):
        a, b = example('a'), example('b')
        cs = [candidate('b-good', 1, 'pass', ('pass', 'pass'), b),
              candidate('a-good', 1, 'pass', ('pass', 'pass'), a),
              candidate('a-bad', 0, 'test_failure', ('test_failure', 'test_failure'), a),
              candidate('b-weak-only', 0, 'test_failure', ('pass', 'pass'), b)]
        pairs, _ = union.select_pairs([b, a], cs)
        self.assertEqual([p['example_id'] for p in pairs['weak_all']], ['b', 'a'])
        self.assertEqual([p['example_id'] for p in pairs['enhanced_matched']], ['a'])

    def test_audit_feedback_cannot_change_selection(self):
        cs = [candidate('good', 1, 'pass', ('pass', 'pass')),
              candidate('bad', 0, 'test_failure', ('test_failure', 'test_failure'))]
        before = union.select_pairs([example()], cs)
        for c in cs:
            c['audit_execution'] = execution('test_failure' if c['candidate_id'] == 'good' else 'pass')
        self.assertEqual(before, union.select_pairs([example()], cs))

    def test_namespace_is_collision_free_and_does_not_mutate_input(self):
        cs = [candidate('same', 1, 'pass', ('pass', 'pass'))]
        pool = {'saved': {'sha256': 'sha'}, 'candidates': cs, 'generation_hashes': {'same': 'gen-sha'}}
        before = copy.deepcopy(pool)
        a, b = union.namespace_candidates(1, pool), union.namespace_candidates(2, pool)
        self.assertNotEqual(a[0]['candidate_id'], b[0]['candidate_id'])
        self.assertEqual(a[0]['source_generation_sha256'], 'gen-sha')
        self.assertEqual(a[0]['source_candidate_id'], 'same')
        self.assertEqual(pool, before)
        a[0]['weak_execution']['tests'].clear()
        self.assertEqual(pool, before)

    def test_provenance_and_text_comparison_ignore_grader_pair_id(self):
        pool = {'saved': {'sha256': 'sha'}, 'candidates': [
            candidate('good', 1, 'pass', ('pass', 'pass')),
            candidate('bad', 0, 'test_failure', ('test_failure', 'test_failure'))],
            'generation_hashes': {'good': 'g1', 'bad': 'g2'}}
        pairs, _ = union.select_pairs([example()], union.namespace_candidates(1, pool), provenance=True)
        weak, enhanced = pairs['weak_matched'][0], pairs['enhanced_matched'][0]
        self.assertNotEqual(weak['pair_id'], enhanced['pair_id'])
        self.assertEqual((weak['chosen'], weak['rejected']), (enhanced['chosen'], enhanced['rejected']))
        self.assertEqual(weak['chosen_sampling_protocol_sha256'], 'sha')
        self.assertEqual(weak['prompt_sha256'], union.text_sha256(example()['prompt']))

    def test_freeze_is_byte_idempotent_and_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frozen.json'
            union.frozen_json(path, {'a': 1})
            before = path.stat().st_mtime_ns
            union.frozen_json(path, {'a': 1})
            self.assertEqual(before, path.stat().st_mtime_ns)
            with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
                union.frozen_json(path, {'a': 2})
            path.write_text('{"a": 9}')
            with self.assertRaises(ValueError):
                union.frozen_json(path, {'a': 1})

    def test_execution_requires_complete_ordered_checks_and_consistent_status(self):
        for value in [execution('pass'), {'status': 'pass', 'tests': [{'index': 1, 'status': 'pass'},
                      {'index': 0, 'status': 'pass'}]}, {'status': 'pass', 'tests': execution('test_failure', 'pass')['tests']}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                union.validate_execution(value, 2)
        union.validate_execution(execution('pass', 'test_failure'), 2)

    def test_cache_checksum_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'execution_cache'
            cache.mkdir()
            value = execution('pass')
            record = {'request_sha256': 'key', 'result_sha256': union.fingerprint(value), 'result': value}
            path = cache / 'key.json'
            path.write_text(json.dumps(record))
            self.assertEqual(union.cached_execution(tmp, 'key', 1), value)
            record['result']['status'] = 'test_failure'
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                union.cached_execution(tmp, 'key', 1)

    def test_normalization_keeps_ast_and_refuses_interface_or_budget_changes(self):
        g = {'response': '```python\ndef f( ):\n return 1\n```'}
        c = union.normalized_candidate(g, example(), TinyTokenizer(), {'max_seq_length': 1024})
        self.assertEqual(c['code'], 'def f():\n    return 1')
        self.assertEqual(c['parse_status'], 'parsed')
        g['response'] = 'def g():\n return 1'
        self.assertEqual(union.normalized_candidate(g, example(), TinyTokenizer(), {'max_seq_length': 1024})['parse_status'],
                         'ineligible_completion')
        g['response'] = 'def f():\n return 1'
        self.assertEqual(union.normalized_candidate(g, example(), TinyTokenizer(), {'max_seq_length': 4})['parse_status'],
                         'ineligible_completion')

    def test_untrusted_candidate_is_never_executed_on_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'must-not-exist'
            g = {'response': "from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text('bad')\ndef f():\n return 1"}
            union.normalized_candidate(g, example(), TinyTokenizer(), {'max_seq_length': 1024})
            self.assertFalse(marker.exists())

    def test_manifest_hashes_exact_serialized_files(self):
        pairs, _ = union.select_pairs([example()], [candidate('good', 1, 'pass', ('pass', 'pass')),
            candidate('bad', 0, 'test_failure', ('test_failure', 'test_failure'))])
        manifest = union.pool_manifest(pairs, 'protocol', 'source', 'adapter')
        self.assertEqual(manifest['counts'], {name: 1 for name in union.PAIR_NAMES})
        for name in union.PAIR_NAMES:
            self.assertEqual(manifest['file_sha256'][name + '.jsonl'], union.text_sha256(union.jsonl(pairs[name])))

    def test_audit_cache_reuses_evidence_without_runner_or_pair_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            (source / 'execution_cache').mkdir(parents=True)
            protocol = {'execution': {'network': 'none'}, 'implementations_sha256': {'codealign/runner.py': 'runner'}}
            job = ('def f():\n return 1', ['assert f() == 1'], '')
            key = union.execution_key(protocol, *job)
            value = execution('pass')
            union.frozen_json(source / 'execution_cache' / (key + '.json'),
                              {'request_sha256': key, 'result_sha256': union.fingerprint(value), 'result': value})
            cache = union.AuditCache(root / 'destination', [{'folder': source}], protocol)
            with patch.object(union, 'run_code', side_effect=AssertionError('No new execution needed')):
                first = cache.execute(job)
                self.assertEqual(first, cache.execute(job))
            self.assertEqual(first[1]['origin']['kind'], 'existing_input_cache')


if __name__ == '__main__':
    unittest.main()
