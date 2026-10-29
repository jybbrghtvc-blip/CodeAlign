"""Synthetic CPU-only evidence fixtures; never execute any candidate body."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/validate_novel_preferences.py'
SPEC = importlib.util.spec_from_file_location('validate_novel_preferences', SCRIPT)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        prefix = [1] + list(messages[0]['content'].encode()) + [2]
        return prefix if len(messages) == 1 else prefix + list(messages[1]['content'].encode()) + [3]


def executed(statuses):
    status = ('runtime_error' if 'runtime_error' in statuses else
              'test_failure' if 'test_failure' in statuses else 'pass')
    return {'status': status, 'tests': [{'index': i, 'status': s} for i, s in enumerate(statuses)]}


class Fixture:
    """A complete eight-slot single-task journal with deliberately synthetic labels."""
    def __init__(self, root):
        self.root, self.tokenizer = Path(root), Tokenizer()
        self.pool = self.root / 'pool'
        for name in ('generations', 'execution_cache', 'pairs'):
            (self.pool / name).mkdir(parents=True)
        row = {'example_id': 'task/mutation', 'task_id': 'task', 'group_id': 'group',
               'source_record_hash': 'source', 'prompt': 'repair f', 'test_setup_code': '',
               'mutation': {'code': 'def f():\n    return 0'}, 'completion': 'def f():\n    return 1',
               'public_test': 'assert f() == 1', 'reviewed_checks': ['assert f() == 1', 'assert f() != 0']}
        self.rows = [row]
        self.write(self.root / 'data.jsonl', self.rows, lines=True)
        self.write(self.root / 'manifest.json', {'source_training_sha256': v.TRAIN_SHA})
        self.ledger = {'tasks': {'task': {'decision': 'include', 'audit_tests': [
            'assert f() == 1', 'assert f() < 2', 'assert f() > 0']}}}
        self.write(self.root / 'ledger.json', self.ledger)
        self.ledger_sha, self.source_sha = v.file_sha256(self.root / 'ledger.json'), v.file_sha256(self.root / 'data.jsonl')
        self.cfg = {'data_file': str(self.root / 'data.jsonl'), 'data_manifest': str(self.root / 'manifest.json'),
            'audit_ledger': str(self.root / 'ledger.json'), 'source_adapter_sha256': v.ADAPTER_SHA,
            'candidates_per_prompt': 8, 'greedy_candidates': 1, 'max_tokens': 512, 'max_seq_length': 1024,
            'top_p': .95, 'temperature': 1., 'seed': 20261030, 'max_prompt_tokens': 2048}
        self.anchor = {'adapter_sha256': v.ADAPTER_SHA, 'protocol_sha256': 'sft',
                       'model_source': {'local_dir': 'synthetic'}, 'model_files_sha256': {'tokenizer.json': 'synthetic'}}
        self.protocol = {'config': self.cfg, 'source_sft_protocol_sha256': 'sft', 'source_adapter_sha256': v.ADAPTER_SHA,
            'model_source': self.anchor['model_source'], 'model_files_sha256': self.anchor['model_files_sha256'],
            'input_data_sha256': self.source_sha, 'input_manifest_sha256': v.file_sha256(self.root / 'manifest.json'),
            'source_training_sha256': v.TRAIN_SHA, 'example_ids': [row['example_id']], 'execution': v.load_execution_config(),
            'implementations_sha256': {'codealign/runner.py': v.file_sha256('codealign/runner.py')}}
        self.sha = v.fingerprint(self.protocol)
        self.write(self.pool / 'protocol.json', {'sha256': self.sha, 'protocol': self.protocol})
        texts = ['def f():\n return 0', 'def f():\n return 1', 'def f():\n return 2',
                 'def f():\n raise ValueError()', 'not valid!', 'def f():\n return 3',
                 'def f():\n return 4', 'def f( ):\n return 1']
        self.generations, self.candidates = [], []
        for i, text in enumerate(texts):
            g = {'candidate_id': row['example_id'] + f'/sample-{i:02d}', 'example_id': row['example_id'], 'task_id': row['task_id'],
                'sample_index': i, 'seed': int(v.fingerprint([self.cfg['seed'], row['example_id'], i])[:8], 16),
                'temperature': 0. if i == 0 else 1., 'protocol_sha256': self.sha,
                'prompt_tokens_sha256': v.fingerprint(self.tokenizer.apply_chat_template([{'content': row['prompt']}])),
                'response': text, 'prompt_tokens': len(self.tokenizer.apply_chat_template([{'content': row['prompt']}])),
                'generation_tokens': 10, 'finish_reason': 'length' if i == 5 else 'stop',
                'generation_seconds': .1, 'peak_mlx_memory_bytes': 1}
            self.generations.append({'sha256': v.fingerprint(g), 'generation': g})
            c = v.normalized_candidate(g, row, self.tokenizer, self.cfg)
            for label, tests in [('weak', [row['public_test']]), ('enhanced', row['reviewed_checks'])]:
                result = None
                if c['parse_status'] == 'parsed' and c['finish_reason'] == 'stop':
                    statuses = (['runtime_error'] * len(tests) if i == 3 else
                                ['test_failure'] * len(tests) if i == 2 or (i == 0 and label == 'enhanced') else
                                ['pass'] * len(tests))
                    c[label + '_execution_key'] = self.cache(c['code'], tests, executed(statuses))
                    result = executed(statuses)
                c[label + '_execution'] = result
            self.candidates.append(c)
        self.write(self.pool / 'generations.jsonl', self.generations, lines=True)
        for i, g in enumerate(self.generations):
            self.write(self.pool / 'generations' / f'{i:05d}.json', g)
        self.write(self.pool / 'graded_candidates.jsonl', self.candidates, lines=True)
        journal_sha = v.file_sha256(self.pool / 'generations.jsonl')
        self.write(self.pool / 'sampling_summary.json', {'protocol_sha256': self.sha, 'complete': True,
            'planned_candidates': 8, 'completed_candidates': 8, 'problems': 1, 'repair_inputs': 1,
            'source_adapter_sha256': v.ADAPTER_SHA, 'generations_sha256': journal_sha})
        key = self.cache(row['completion'], row['reviewed_checks'], executed(['pass', 'pass']))
        self.write(self.pool / 'reference_preflight.json', {'protocol_sha256': self.sha,
            'tasks': [{'task_id': 'task', 'status': 'pass', 'execution_key': key}]})
        self.cache(row['completion'], self.ledger['tasks']['task']['audit_tests'], executed(['pass'] * 3))
        pp = {'sampling_protocol_sha256': self.sha, 'generations_sha256': journal_sha,
              'audit_ledger_sha256': self.ledger_sha}
        self.pair_sha = v.fingerprint(pp)
        self.write(self.pool / 'pairs/protocol.json', {'sha256': self.pair_sha, 'protocol': pp})
        pairs, per_input = v.select_pairs(self.rows, self.candidates)
        for name, data in pairs.items(): self.write(self.pool / 'pairs' / (name + '.jsonl'), data, lines=True)
        manifest = v.pool_manifest(pairs, self.pair_sha, v.TRAIN_SHA, v.ADAPTER_SHA)
        self.write(self.pool / 'pairs/manifest.json', manifest)
        selected = {p[side + '_id'] for name in ('weak_all', 'enhanced_all') for p in pairs[name] for side in ('chosen', 'rejected')}
        outcomes = {}
        for c in self.candidates:
            if c['candidate_id'] in selected:
                result = executed(['pass'] * 3 if c['sample_index'] == 1 else ['test_failure'] * 3)
                key = self.cache(c['code'], self.ledger['tasks']['task']['audit_tests'], result)
                outcomes[c['candidate_id']] = {'request_sha256': key, 'result': result}
        self.write(self.pool / 'pair_audit.json', {'pair_protocol_sha256': self.pair_sha, 'outcomes': outcomes})
        report = {'complete': True, 'sampling_protocol_sha256': self.sha, 'pair_protocol_sha256': self.pair_sha,
            'candidate_journal_sha256': journal_sha, 'graded_candidates_sha256': v.file_sha256(self.pool / 'graded_candidates.jsonl'),
            'pair_manifest': manifest, 'per_input': per_input, 'candidate_slots': 8,
            'unique_asts_per_prompt_total': sum(r['unique_completed_asts'] for r in per_input), 'repair_inputs': 1, 'source_problems': 1,
            'pair_audit_sha256': v.file_sha256(self.pool / 'pair_audit.json'), 'matched_pair_tasks': 1,
            'engineering_training_gate_met': False, 'matched_pair_content_differences': 1,
            'different_example_ids': [row['example_id']], 'source_adapter_sha256': v.ADAPTER_SHA,
            'unique_label_execution_requests': len({c[k] for c in self.candidates for k in ('weak_execution_key','enhanced_execution_key') if k in c}),
            'audit_summary': {name: {'pairs': len(data), **{side + '_audited_pass': sum(
                outcomes[p[side + '_id']]['result']['status'] == 'pass' for p in data) for side in ('chosen','rejected')}}
                for name, data in pairs.items()}}
        self.write(self.pool / 'report.json', report)

    def write(self, path, value, lines=False):
        Path(path).write_text(v.jsonl(value) if lines else json.dumps(value))

    def cache(self, code, tests, result):
        key = v.execution_key(self.protocol, code, tests, '')
        self.write(self.pool / 'execution_cache' / (key + '.json'),
            {'request_sha256': key, 'result_sha256': v.fingerprint(result), 'result': result})
        return key

    def check(self):
        return v.verify_frozen_pool(self.pool, self.rows, self.anchor, self.ledger,
                                    self.ledger_sha, self.tokenizer, self.source_sha)

    def update_report(self, **changes):
        path = self.pool / 'report.json'
        value = v.load(path);value.update(changes);self.write(path, value)

    def resign_generation(self, index, **changes):
        """Resign surrounding containers so slot checks must detect the change."""
        entries = copy.deepcopy(self.generations)
        entries[index]['generation'].update(changes)
        entries[index]['sha256'] = v.fingerprint(entries[index]['generation'])
        self.write(self.pool / 'generations.jsonl', entries, lines=True)
        self.write(self.pool / 'generations' / f'{index:05d}.json', entries[index])
        journal_sha = v.file_sha256(self.pool / 'generations.jsonl')
        summary = v.load(self.pool / 'sampling_summary.json')
        summary['generations_sha256'] = journal_sha;self.write(self.pool / 'sampling_summary.json', summary)
        pair_protocol = v.load(self.pool / 'pairs/protocol.json')['protocol']
        pair_protocol['generations_sha256'] = journal_sha
        pair_sha = v.fingerprint(pair_protocol)
        self.write(self.pool / 'pairs/protocol.json', {'sha256': pair_sha, 'protocol': pair_protocol})
        self.update_report(candidate_journal_sha256=journal_sha, pair_protocol_sha256=pair_sha)


class NovelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = Fixture(self.tmp.name)

    def test_complete_dynamic_eight_slot_fixture_is_read_only(self):
        f = self.fixture
        before = {str(p): p.read_bytes() for p in f.root.rglob('*') if p.is_file()}
        verified = f.check()
        self.assertEqual(len(verified['candidates']), 8)
        self.assertEqual(verified['evidence']['pair_counts_recomputed'], {name: 1 for name in v.PAIR_NAMES})
        self.assertEqual(before, {str(p): p.read_bytes() for p in f.root.rglob('*') if p.is_file()})

    def test_raw_to_graded_code_replacement_is_rejected_even_if_report_rehashed(self):
        f = self.fixture
        cs = copy.deepcopy(f.candidates);cs[1]['code'] = 'def f():\n    return 999'
        f.write(f.pool / 'graded_candidates.jsonl', cs, lines=True)
        f.update_report(graded_candidates_sha256=v.file_sha256(f.pool / 'graded_candidates.jsonl'))
        with self.assertRaisesRegex(ValueError, 'Graded candidate differs'): f.check()

    def test_cached_response_mismatch_is_rejected(self):
        f = self.fixture
        value = copy.deepcopy(f.generations[0]);value['generation']['response'] = 'def f():\n return 42'
        value['sha256'] = v.fingerprint(value['generation']);f.write(f.pool / 'generations/00000.json', value)
        with self.assertRaisesRegex(ValueError, 'Cached generation and journal differ'): f.check()

    def test_journal_response_change_is_rejected(self):
        f = self.fixture
        gs = copy.deepcopy(f.generations);gs[0]['generation']['response'] = 'def f():\n return 42'
        f.write(f.pool / 'generations.jsonl', gs, lines=True)
        with self.assertRaises(ValueError): f.check()

    def test_missing_execution_check_is_rejected_after_result_resign(self):
        f = self.fixture
        path = f.pool / 'execution_cache' / (f.candidates[0]['enhanced_execution_key'] + '.json')
        record = v.load(path);record['result']['tests'].pop();record['result_sha256'] = v.fingerprint(record['result'])
        f.write(path, record)
        with self.assertRaisesRegex(ValueError, 'Missing, repeated or reordered'): f.check()

    def test_weak_labels_cannot_be_borrowed_from_enhanced_execution(self):
        f = self.fixture
        cs = copy.deepcopy(f.candidates);cs[0]['weak_execution'] = cs[0]['enhanced_execution']
        f.write(f.pool / 'graded_candidates.jsonl', cs, lines=True)
        f.update_report(graded_candidates_sha256=v.file_sha256(f.pool / 'graded_candidates.jsonl'))
        with self.assertRaisesRegex(ValueError, 'Graded candidate differs'): f.check()

    def test_changed_first_choice_pair_is_rejected(self):
        f = self.fixture
        path = f.pool / 'pairs/enhanced_all.jsonl'
        pairs = v.read(path);pairs[0]['chosen_id'] = f.candidates[6]['candidate_id']
        f.write(path, pairs, lines=True)
        with self.assertRaisesRegex(ValueError, 'Source pair file changed'): f.check()

    def test_reference_preflight_cannot_drop_tasks(self):
        f = self.fixture
        f.write(f.pool / 'reference_preflight.json', {'protocol_sha256': f.sha, 'tasks': []})
        with self.assertRaisesRegex(ValueError, 'Reference preflight evidence changed'): f.check()

    def test_audit_outcome_cannot_change_after_rehashing_report(self):
        f = self.fixture
        path = f.pool / 'pair_audit.json';value = v.load(path);value['outcomes'] = {}
        f.write(path,value);f.update_report(pair_audit_sha256=v.file_sha256(path))
        with self.assertRaisesRegex(ValueError, 'Source audit evidence changed'): f.check()

    def test_report_count_cannot_replace_actual_denominator(self):
        self.fixture.update_report(candidate_slots=200)
        with self.assertRaisesRegex(ValueError, 'counts differ'): self.fixture.check()

    def test_generation_cache_inventory_cannot_add_slots(self):
        f = self.fixture
        f.write(f.pool / 'generations/00008.json', f.generations[0])
        with self.assertRaisesRegex(ValueError, 'inventory changed'): f.check()

    def test_rehashed_prompt_token_sha_cannot_replace_recomputed_tokens(self):
        self.fixture.resign_generation(1, prompt_tokens_sha256='wrong-tokens')
        with self.assertRaisesRegex(ValueError, 'prompt, seed or source provenance'): self.fixture.check()

    def test_rehashed_seed_cannot_change_declared_slot(self):
        self.fixture.resign_generation(1, seed=123)
        with self.assertRaisesRegex(ValueError, 'prompt, seed or source provenance'): self.fixture.check()

    def test_inconsistent_pass_flag_is_rejected_after_cache_resign(self):
        f = self.fixture
        path = f.pool / 'execution_cache' / (f.candidates[0]['enhanced_execution_key'] + '.json')
        record = v.load(path);record['result']['status'] = 'pass'
        record['result_sha256'] = v.fingerprint(record['result']);f.write(path, record)
        with self.assertRaisesRegex(ValueError, 'Execution status disagrees'): f.check()

    def test_assertion_parser_does_not_execute_input(self):
        with self.assertRaises(ValueError): v.assertion_asts(['raise RuntimeError()'])
        self.assertEqual(len(v.assertion_asts(['assert 1 == 1'])), 1)


if __name__ == '__main__':
    unittest.main()
