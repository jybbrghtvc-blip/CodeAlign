"""CPU-only complete-data preflight for the fixed Arbor n2 recipe.

MLX imports are explicitly blocked. A temporary trainer invocation stops at its
first GPU import after creating the real protocol; no target adapter is created.
An explicit root GO and independent data review are still required to train.
"""

import argparse
import builtins
import importlib.metadata
import json
import os
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import verify_adapter
from codealign.training_data import encode_completion
from scripts import train_coverage_v3 as trainer

CONFIG = Path('configs/coverage_v3/train_low_v2_42.json')
MANIFEST_SHA256 = 'b7572fe3bb28da70b8b1f93e546444cb3c3a64332783806ec67cf57cccb7f34e'
TRAIN_SHA256 = 'd6ab18c3885f2d3ba7d6d59e25f68f5064bcc5c0a8e25b88ab17f26bd9e142bb'
ADAPTER = 'adapters/coverage_v3_low_v2_42'


class GPUImportBlocked(RuntimeError):
    pass


def lengths(values):
    values = sorted(values)
    return {'minimum': values[0], 'median': statistics.median(values),
            'p95': values[int((len(values) - 1) * .95)], 'maximum': values[-1], 'sum': sum(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('reports/coverage_v3/low_v2_42_preflight.json'))
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TORCH='0', USE_TF='0', USE_FLAX='0')
    require = trainer.require
    config = trainer.read_json(CONFIG)
    trainer.validate_config(config)
    expected = {'data_dir': 'data/coverage_v3_train_v2', 'seed': 42, 'learning_rate': 1e-5,
                'max_optimizer_steps': 1000, 'replay_fraction': .25, 'warmup_steps': 50,
                'end_learning_rate_ratio': .1, 'max_gradient_norm': 1., 'memory_limit_gib': 8,
                'checkpoint_every_steps': 100, 'report_every_steps': 25}
    require(all(config[key] == value for key, value in expected.items()), 'n2 frozen recipe changed')
    target = Path(ADAPTER)
    require(not target.exists(), 'Preflight refuses an already-created target adapter')
    data = Path(config['data_dir'])
    require(file_sha256(data / 'manifest.json') == MANIFEST_SHA256, 'Frozen training manifest changed')
    require(file_sha256(data / 'train.jsonl') == TRAIN_SHA256, 'Frozen training rows changed')
    manifest = trainer.read_json(data / 'manifest.json')
    source = trainer.read_json(config['model_source'])
    source_saved, source_report = verify_adapter(config['source_adapter'], source)
    require(source_report['adapter_sha256'] == trainer.RETAINED_SHA256, 'Retained C42 adapter changed')
    records_path = Path(manifest['source_records_file'])
    anchor_path = Path(source_saved['protocol']['config']['data_dir']) / 'train.jsonl'
    require(file_sha256(records_path) == manifest['source_records_sha256'], 'Source-record file changed')
    require(file_sha256(anchor_path) == source_saved['protocol']['training_data_sha256'], 'Original C107 changed')
    rows, records, anchors = trainer.read_rows(data / 'train.jsonl'), trainer.read_rows(records_path), trainer.read_rows(anchor_path)
    metadata = trainer.validate_dataset(rows, records, manifest, anchors)
    expanded = [row for row in metadata if row['partition'] == 'expanded']
    require(len(rows) == 1107 and len(anchors) == 107 and len(expanded) == 1000
            and len({row['task_id'] for row in expanded}) == len({row['group_id'] for row in expanded}) == 1000,
            'n2 requires exactly1000 independent expanded source tasks and107 anchors')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source['local_dir'], local_files_only=True, trust_remote_code=False)
    encoded = [encode_completion(tokenizer, row['prompt'], row['completion'], 1536) for row in rows]
    require(all(set(row['mask']) <= {0, 1} and row['mask'][-1] == 1
                and row['mask'][row['prompt_tokens'] - 1] == 1
                and not any(row['mask'][:row['prompt_tokens'] - 1]) for row in encoded), 'Completion/EOS/prompt mask differs')
    plan = trainer.exposure_plan(metadata, 1000, 42, .25)
    selected_indices = [index for batch in plan for index in batch['indices']]
    counts = Counter(metadata[index]['partition'] for index in selected_indices)
    require(len(plan) == 1000 and len(selected_indices) == 2000 and counts == {'anchor': 500, 'expanded': 1500},
            'n2 exposure budget differs')
    original_import = builtins.__import__
    blocked = []

    def cpu_import(name, *values, **options):
        if name.split('.')[0] in ('mlx', 'mlx_lm'):
            blocked.append(name)
            raise GPUImportBlocked('CPU preflight stopped before importing ' + name)
        return original_import(name, *values, **options)

    with tempfile.TemporaryDirectory(prefix='coverage-v3-n2-cpu-') as temporary:
        output = Path(temporary) / 'adapter'
        argv = ['train_coverage_v3.py', '--config', str(CONFIG), '--output', str(output)]
        try:
            with patch.object(sys, 'argv', argv), patch('builtins.__import__', cpu_import):
                trainer.main()
        except GPUImportBlocked:
            pass
        else:
            raise ValueError('Trainer did not stop at the expected GPU boundary')
        require(blocked == ['mlx.core'] and (output / 'protocol.json').is_file()
                and sorted(path.name for path in output.iterdir()) == ['protocol.json'], 'Unexpected preflight side effects')
        saved = trainer.read_json(output / 'protocol.json')
    protocol = saved['protocol']
    require(saved['sha256'] == fingerprint(protocol) and protocol['config'] == config
            and protocol['training_manifest_sha256'] == MANIFEST_SHA256 and protocol['training_data_sha256'] == TRAIN_SHA256
            and protocol['encoded_training_sha256'] == fingerprint(encoded) and protocol['plan_sha256'] == fingerprint(plan),
            'Actual trainer CPU protocol differs from independent preflight')
    inputs = {str(CONFIG): file_sha256(CONFIG), str(data / 'manifest.json'): MANIFEST_SHA256,
              str(data / 'train.jsonl'): TRAIN_SHA256, str(records_path): file_sha256(records_path),
              str(anchor_path): file_sha256(anchor_path), config['model_source']: file_sha256(config['model_source'])}
    for name, expected_sha in protocol['source_sft_adapter_files_sha256'].items():
        inputs[str(Path(config['source_adapter']) / name)] = expected_sha
    require(all(file_sha256(path) == value for path, value in inputs.items()) and not target.exists(), 'Preflight inputs/target changed')
    report = {'schema_version': 1, 'complete': True, 'scope': 'CPU provenance/canonicalization/tokenization only; no model or optimizer loaded',
              'arbor_node': 'n2', 'code_base_commit': '073c8e6', 'training_started': False, 'gpu_started': False,
              'independent_data_review': 'Awaiting coordinator clearance', 'explicit_go_required_before_gpu': True,
              'training_data_approved': False,
              'review_amendment_pending': 'Coordinator reports an Ace-low poker reference defect in Apps_16289_I; all25 blind reviews must finish before a filtered dataset is frozen. No optimizer run has begun.',
              'dev_score': None, 'config': config, 'input_files_sha256': inputs,
              'implementation_sha256': {**protocol['implementation_sha256'],
                                         'scripts/preflight_coverage_v3_low_v2.py': file_sha256(__file__)},
              'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')},
              'dataset_statistics': trainer.population_statistics(metadata), 'source_record_count': len(records),
              'expanded_independent_tasks': 1000, 'expanded_independent_groups': 1000,
              'sequence_tokens': lengths([len(row['tokens']) for row in encoded]),
              'prompt_tokens': lengths([row['prompt_tokens'] for row in encoded]),
              'completion_tokens': lengths([sum(row['mask']) for row in encoded]), 'truncated_examples': 0,
              'training_budget': {'optimizer_updates': 1000, 'response_forwards': 2000, 'partition_exposures': dict(counts),
                  'unique_examples_exposed': len(set(selected_indices)),
                  'completion_tokens': sum(sum(encoded[index]['mask']) for index in selected_indices),
                  'input_tokens': sum(len(encoded[index]['tokens']) - 1 for index in selected_indices)},
              'expected_training_protocol_sha256': saved['sha256'], 'expected_training_protocol': protocol,
              'historical_v2_command_do_not_run_pending_review_amendment': ['.venv/bin/python', 'scripts/train_coverage_v3.py', '--config', str(CONFIG),
                  '--output', ADAPTER, '--report', 'reports/coverage_v3/low_v2_42_training.json'],
              'planned_development_after_training': {
                  'pytest100': {'template': 'configs/coverage_v3/eval_pytest_dev_retained_v2.json',
                                'config': 'configs/coverage_v3/eval_pytest_dev_low_v2_42.json',
                                'output': 'outputs/coverage_v3_low_v2_42/pytest_dev',
                                'adapter_sha256': 'Fill exact completed-training weight SHA before evaluation'},
                  'legacy119': {'template': 'configs/coverage_v3/eval_legacy_retained.json',
                                'config': 'configs/coverage_v3/eval_legacy_low_v2_42.json',
                                'output': 'outputs/coverage_v3_low_v2_42/legacy_dev'}},
              'not_read': ['MBPP gate task content/results', 'final task content/results', 'other optimization seeds'],
              'limitations': ['Static provenance and passing token budgets do not establish semantic teacher correctness.',
                              'No MLX inference, gradient computation, optimizer update or development generation occurred.']}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    trainer.write_json(args.report, report)
    print(json.dumps({'complete': True, 'gpu_started': False, 'rows': len(rows),
                      'maximum_sequence_tokens': report['sequence_tokens']['maximum'],
                      'partition_exposures': dict(counts), 'expected_training_protocol_sha256': saved['sha256'],
                      'report': str(args.report)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
