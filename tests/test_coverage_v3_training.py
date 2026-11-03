"""CPU-only coverage-v3 protocol tests; no model load, Metal or optimizer run."""

import builtins
import copy
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from codealign.evaluation import file_sha256, fingerprint
from codealign.training_data import encode_completion, learning_rate_at
from scripts import train_coverage_v3 as trainer


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1, 2] if len(messages) == 1 else [1, 2, 3, 4, 5]


def dataset_fixture():
    records = [{'task_id': 'mbpp/train/1' if i == 0 else f'kodcode/train/{i}',
                'group_id': 'anchor-group' if i == 0 else 'expanded-group',
                'record_hash': fingerprint(['original-record', i]),
                'reference_code': f'def solve(x):\n return x + {i}\n',
                'source': {'repo_id': 'mbpp' if i == 0 else 'kodcode'}} for i in range(3)]
    rows = []
    for i, source_index in enumerate((0, 0, 1, 2, 2)):
        source = records[source_index]
        rows.append({'example_id': f'input/{i}', 'task_id': source['task_id'], 'group_id': source['group_id'],
                     'source_record_hash': source['record_hash'], 'prompt': f'Fix module for input {i}',
                     'completion': trainer.canonical_completion(source['reference_code']),
                     'partition': 'anchor' if source_index == 0 else 'expanded'})
    anchors = copy.deepcopy(rows[:2])
    manifest = {'schema_version': 1, 'source_record_map': {r['task_id']: {
                    'record_hash': r['record_hash'], 'group_id': r['group_id']} for r in records},
                'source_record_count': 3, 'source_group_count': 2, 'example_count': 5, 'task_count': 3,
                'group_count': 2, 'partition_counts': {'anchor': 2, 'expanded': 3},
                'anchor_example_ids': [row['example_id'] for row in anchors]}
    return rows, records, manifest, anchors


class CoverageDataTests(unittest.TestCase):
    def test_mixed_source_group_counts_and_exact_teacher(self):
        rows, records, manifest, anchors = dataset_fixture()
        meta = trainer.validate_dataset(rows, records, manifest, anchors)
        summary = trainer.population_statistics(meta)
        self.assertEqual(summary['unique_tasks'], 3)
        self.assertEqual(summary['unique_groups'], 2)
        self.assertEqual(summary['by_source']['kodcode'], {'examples': 3, 'unique_tasks': 2, 'unique_groups': 1})
        for field, value in (('source_record_hash', '0' * 64), ('group_id', 'wrong'),
                             ('completion', rows[2]['completion'] + '\n'), ('partition', 'evaluation')):
            bad = copy.deepcopy(rows)
            bad[2][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                trainer.validate_dataset(bad, records, manifest, anchors)

    def test_duplicate_ids_source_map_and_anchor_changes_refused(self):
        rows, records, manifest, anchors = dataset_fixture()
        for change in ('duplicate_example', 'duplicate_source', 'source_map', 'groups', 'anchor_prompt', 'anchor_order'):
            r, s, m, a = copy.deepcopy((rows, records, manifest, anchors))
            if change == 'duplicate_example': r[2]['example_id'] = r[0]['example_id']
            if change == 'duplicate_source': s.append(copy.deepcopy(s[0]))
            if change == 'source_map': m['source_record_map'][s[0]['task_id']]['record_hash'] = '0' * 64
            if change == 'groups': m['group_count'] = 3
            if change == 'anchor_prompt': r[0]['prompt'] += ' changed'
            if change == 'anchor_order': r[0], r[1] = r[1], r[0]
            with self.subTest(change=change), self.assertRaises(ValueError):
                trainer.validate_dataset(r, s, m, a)

    def test_teacher_strings_are_only_parsed_never_executed(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / 'must-not-exist'
            code = f'from pathlib import Path\nPath({str(marker)!r}).write_text("forbidden")'
            completion = trainer.canonical_completion(code)
            self.assertTrue(completion.startswith('```python\n'))
            self.assertFalse(marker.exists())
        for code in ('def invalid(', 'text = "```"'):
            with self.assertRaises(ValueError): trainer.canonical_completion(code)


class CoverageExposureTests(unittest.TestCase):
    def setUp(self):
        rows, source, manifest, anchors = dataset_fixture()
        self.metadata = trainer.validate_dataset(rows, source, manifest, anchors)

    def test_quarter_replay_full_pairs_and_carried_bucket_tails(self):
        plan = trainer.exposure_plan(self.metadata, 12, 42, .25)
        self.assertEqual(plan, trainer.exposure_plan(self.metadata, 12, 42, .25))
        self.assertNotEqual(plan, trainer.exposure_plan(self.metadata, 12, 7, .25))
        exposures = [(index, part, epoch) for batch in plan for index, part, epoch in
                     zip(batch['indices'], batch['partitions'], batch['bucket_epochs'])]
        self.assertTrue(all(len(batch['indices']) == 2 for batch in plan))
        self.assertEqual([part for _, part, _ in exposures], ['anchor', 'expanded', 'expanded', 'expanded'] * 6)
        for part, expected_indices in (('anchor', {0, 1}), ('expanded', {2, 3, 4})):
            selected = [(index, epoch) for index, bucket, epoch in exposures if bucket == part]
            for start in range(0, len(selected), len(expected_indices)):
                chunk = selected[start:start + len(expected_indices)]
                if len(chunk) == len(expected_indices):
                    self.assertEqual({index for index, _ in chunk}, expected_indices)
                    self.assertEqual({epoch for _, epoch in chunk}, {start // len(expected_indices) + 1})
        self.assertEqual(trainer.data_cursor(plan, 12)['bucket_exposures'], {'anchor': 6, 'expanded': 18})

    def test_zero_replay_uses_only_expanded_and_rejects_fraction_rounding(self):
        plan = trainer.exposure_plan(self.metadata, 5, 42, 0)
        self.assertTrue(all(index in (2, 3, 4) for batch in plan for index in batch['indices']))
        self.assertEqual(trainer.data_cursor(plan, 5)['bucket_exposures'], {'anchor': 0, 'expanded': 10})
        for steps, fraction in ((3, .25), (4, .2), (True, 0), (0, 0)):
            with self.subTest(steps=steps, fraction=fraction), self.assertRaises(ValueError):
                trainer.exposure_plan(self.metadata, steps, 42, fraction)

    def test_history_binds_token_denominator_data_cursor_and_lr(self):
        encoded = [{'tokens': [1, 2, 3, 4, 5], 'mask': [0, 1, 1, 1]} for _ in self.metadata]
        plan = trainer.exposure_plan(self.metadata, 4, 42, .25)
        config = {'warmup_steps': 1, 'learning_rate': 1e-5, 'end_learning_rate_ratio': .1}
        history = make_history(plan, encoded, self.metadata, config)
        trainer.validate_history(history, plan, encoded, self.metadata, config)
        self.assertEqual(history[0]['normalization_denominator'], 6)
        self.assertEqual(encoded[0]['mask'][-1], 1)  # EOS is supervised.
        for key, value in (('normalization_denominator', 2), ('learning_rate', .9), ('indices', [4, 4]), ('train_loss', math.nan)):
            bad = copy.deepcopy(history)
            bad[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                trainer.validate_history(bad, plan, encoded, self.metadata, config)


def make_history(plan, encoded, metadata, config):
    return [{'step': index + 1, **batch,
             'learning_rate': learning_rate_at(index, len(plan), config['warmup_steps'], config['learning_rate'], config['end_learning_rate_ratio']),
             **trainer.batch_usage(batch['indices'], encoded, metadata),
             'normalization_denominator': trainer.batch_usage(batch['indices'], encoded, metadata)['completion_tokens'],
             'train_loss': .5, 'gradient_l2_norm_before_clip': 1., 'step_seconds': .01, 'peak_mlx_memory_bytes': 0}
            for index, batch in enumerate(plan)]


class CoverageResumeTests(unittest.TestCase):
    def test_completed_resume_is_cpu_only_noop_and_wrong_seed_refused(self):
        """Synthetic file-only state: exercise real main without ever importing MLX."""
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old_cwd = Path.cwd()
            def put(path, value):
                path = root / path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value if isinstance(value, str) else json.dumps(value))
                return path
            rows, records, manifest, anchors = dataset_fixture()
            for name in trainer.IMPLEMENTATIONS:
                put(name, (repository / name).read_text())
            put('models/toy/config.json', {})
            weight = put('models/toy/model.safetensors', 'SYNTHETIC BASE FILE, NOT A MODEL')
            source = {'local_dir': 'models/toy', 'weight_file': weight.name, 'weight_sha256': file_sha256(weight)}
            put('model.json', source)
            put('anchor/train.jsonl', ''.join(json.dumps(r) + '\n' for r in anchors))
            put('data/records.jsonl', ''.join(json.dumps(r) + '\n' for r in records))
            put('data/train.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
            manifest.update(source_records_file='data/records.jsonl', source_records_sha256=file_sha256(root / 'data/records.jsonl'),
                            file_sha256={'train.jsonl': file_sha256(root / 'data/train.jsonl')})
            put('data/manifest.json', manifest)
            source_weights = put('source/adapters.safetensors', 'SYNTHETIC SOURCE LORA')
            config = {'source_adapter': 'source', 'source_adapter_sha256': file_sha256(source_weights), 'model_source': 'model.json',
                      'data_dir': 'data', 'micro_batch_size': 1, 'gradient_accumulation_steps': 2,
                      'optimizer': 'AdamW', 'num_layers': 4, 'lora_parameters': trainer.LORA_PARAMETERS,
                      'max_seq_length': 1536, 'max_optimizer_steps': 4, 'warmup_steps': 1, 'seed': 42,
                      'learning_rate': 1e-5, 'end_learning_rate_ratio': .1, 'max_gradient_norm': 1.,
                      'memory_limit_gib': 8, 'checkpoint_every_steps': 2, 'report_every_steps': 2, 'replay_fraction': .25}
            adapter_config = {'num_layers': 4, 'lora_parameters': trainer.LORA_PARAMETERS, 'model': 'models/toy'}
            put('source/adapter_config.json', adapter_config)
            source_protocol = {'config': {'data_dir': 'anchor', **adapter_config}, 'model_source': source,
                               'model_files_sha256': {weight.name: source['weight_sha256']},
                               'training_data_sha256': file_sha256(root / 'anchor/train.jsonl')}
            put('source/protocol.json', {'protocol': source_protocol, 'sha256': fingerprint(source_protocol)})
            put('source/report.json', {'complete': True, 'protocol': source_protocol, 'protocol_sha256': fingerprint(source_protocol),
                                       'adapter_sha256': file_sha256(source_weights)})
            put('config.json', config)
            tokenizer_module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: FakeTokenizer()))
            original_import = builtins.__import__
            def guarded_import(name, *args, **kwargs):
                if name.startswith('mlx'):
                    raise RuntimeError('GPU IMPORT BLOCKED BY CPU TEST')
                return original_import(name, *args, **kwargs)
            argv = ['trainer', '--config', 'config.json', '--output', 'output']
            try:
                os.chdir(root)
                with patch.object(trainer, 'RETAINED_SHA256', config['source_adapter_sha256']), \
                     patch.dict('sys.modules', {'transformers': tokenizer_module}), patch('builtins.__import__', guarded_import):
                    with patch.object(sys, 'argv', argv), self.assertRaisesRegex(RuntimeError, 'GPU IMPORT BLOCKED'):
                        trainer.main()  # Stops immediately after writing its actual CPU-validated protocol.
                    saved = trainer.read_json('output/protocol.json')
                    metadata = trainer.validate_dataset(rows, records, manifest, anchors)
                    encoded = [encode_completion(FakeTokenizer(), row['prompt'], row['completion'], 1536) for row in rows]
                    plan = trainer.exposure_plan(metadata, 4, 42, .25)
                    history = make_history(plan, encoded, metadata, config)
                    checkpoint = root / 'output/checkpoints/step-00004'
                    put('output/checkpoints/step-00004/adapters.safetensors', 'SYNTHETIC FINAL LORA')
                    put('output/checkpoints/step-00004/adapter_config.json', adapter_config)
                    put('output/checkpoints/step-00004/training_state.npz', 'SYNTHETIC OPTIMIZER/RNG STATE')
                    metrics = {'probe_loss': .5}
                    state = {'protocol_sha256': saved['sha256'], 'step': 4, 'data_cursor': trainer.data_cursor(plan, 4),
                             'history': history, 'metrics_history': [{'step': 4, **metrics}], 'checkpoint_metrics': metrics,
                             'initial_metrics': metrics, 'initialization_proof': {'maximum_absolute_error': 0},
                             'files_sha256': {name: file_sha256(checkpoint / name) for name in trainer.CHECKPOINT_FILES}}
                    put('output/checkpoints/step-00004/checkpoint.json', state)
                    latest = {'checkpoint': 'checkpoints/step-00004', 'metadata_sha256': file_sha256(checkpoint / 'checkpoint.json')}
                    put('output/latest.json', latest)
                    for name in ('adapters.safetensors', 'adapter_config.json'):
                        put('output/' + name, (checkpoint / name).read_text())
                    report = {'complete': True, 'protocol': saved['protocol'], 'protocol_sha256': saved['sha256'],
                              'completed_steps': 4, 'planned_steps': 4, 'training_curve': history,
                              'metrics_history': state['metrics_history'], 'initial_metrics': metrics, 'final_metrics': metrics,
                              'initialization_proof': state['initialization_proof'], 'adapter_sha256': file_sha256(checkpoint / 'adapters.safetensors'),
                              'final_reload_probe_loss_error': 0}
                    selected = trainer.history_metadata(history)
                    report.update(dataset_statistics=trainer.population_statistics(metadata),
                                  exposure_statistics=trainer.population_statistics(selected),
                                  exposure_partition_counts={'anchor': 2, 'expanded': 6}, actual_replay_exposure_fraction=.25,
                                  source_sft_adapter_sha256=config['source_adapter_sha256'],
                                  source_sft_protocol_sha256=fingerprint(source_protocol),
                                  probe_example_id=metadata[plan[0]['indices'][0]]['example_id'],
                                  source_adapter_unchanged=True, base_and_tokenizer_files_unchanged=True,
                                  training_input_files_unchanged=True, truncated_examples=0)
                    for key, field in (('total_examples_seen', 'examples'), ('training_policy_response_forwards', 'response_forwards'),
                                       ('total_actual_completion_tokens', 'completion_tokens'), ('training_forward_input_tokens', 'input_tokens')):
                        report[key] = sum(row[field] for row in history)
                    put('output/report.json', report)
                    put('output/finalization.json', trainer.receipt(root / 'output', latest, saved['sha256']))
                    put('output/curve.jsonl', ''.join(json.dumps(row) + '\n' for row in history))
                    snapshot = lambda: {str(p.relative_to(root)): file_sha256(p) for p in root.rglob('*') if p.is_file()}
                    before = snapshot()
                    with patch.object(sys, 'argv', argv + ['--resume']): trainer.main()
                    self.assertEqual(snapshot(), before)
                    config['seed'] = 7
                    put('config.json', config)
                    before = snapshot()
                    with patch.object(sys, 'argv', argv + ['--resume']), self.assertRaisesRegex(ValueError, 'protocol changed'):
                        trainer.main()
                    self.assertEqual(snapshot(), before)
                    self.assertTrue(trainer.final_artifacts_valid(root / 'output', latest, state, saved['protocol'], saved['sha256']))
                    bad_report = copy.deepcopy(report)
                    bad_report['total_actual_completion_tokens'] += 1
                    put('output/report.json', bad_report)
                    put('output/finalization.json', trainer.receipt(root / 'output', latest, saved['sha256']))
                    self.assertFalse(trainer.final_artifacts_valid(root / 'output', latest, state, saved['protocol'], saved['sha256']))
                    put('output/report.json', report)
                    put('output/finalization.json', trainer.receipt(root / 'output', latest, saved['sha256']))
                    (root / 'output/report.json').unlink()
                    self.assertFalse(trainer.final_artifacts_valid(root / 'output', latest, state, saved['protocol'], saved['sha256']))
            finally:
                os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main()
