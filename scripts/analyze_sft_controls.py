"""Summarize every SFT control without replacing unsuccessful experiments."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256
from compare_repairs import compare


VARIANTS = {
    'base': ('reports/base_dev_pilot.json', None, 'outputs/sft_train_diagnosis_base'),
    'v1': ('reports/sft_v1_dev_pilot.json', 'reports/sft_v1_training.json', 'outputs/sft_train_diagnosis_v1'),
    'v2': ('reports/sft_v2_format_dev_pilot.json', 'reports/sft_v2_format_training.json', None),
    'v3': ('reports/sft_v3_repair_weight_dev_pilot.json', 'reports/sft_v3_repair_weight_training.json', 'outputs/sft_train_diagnosis_v3'),
    'v4': ('reports/sft_v4_fenced_weight_dev_pilot.json', 'reports/sft_v4_fenced_weight_training.json', 'outputs/sft_train_diagnosis_v4'),
    'v5': ('reports/sft_v5_fit_budget_dev_pilot.json', 'reports/sft_v5_fit_budget_training.json', 'outputs/sft_train_diagnosis_v5'),
}


def load(path):
    return json.loads(Path(path).read_text())


def main():
    baseline, original = load(VARIANTS['base'][0]), load(VARIANTS['v1'][1])
    result, journals = {}, {}
    changed = {'purpose', 'completion_format', 'repair_token_weight', 'epochs',
               'checkpoint_every_steps', 'report_every_steps'}
    for name, (dev_path, train_path, diagnostic) in VARIANTS.items():
        dev = load(dev_path)
        paired = compare(baseline, dev)
        item = {'dev_passed': dev['summary']['all_checks_passed'], 'dev_total': 20,
                'dev_statuses': dev['summary']['status_counts'], 'dev_paired_with_base': paired,
                'development_protocol_sha256': dev['protocol_sha256']}
        if train_path:
            train = load(train_path)
            if not train['complete']:
                raise RuntimeError('Partial training result')
            for key in ('model_files_sha256', 'training_data_sha256', 'development_data_sha256',
                        'training_manifest_sha256', 'plan_sha256', 'versions'):
                if key == 'plan_sha256' and name == 'v5':
                    continue
                if train['protocol'][key] != original['protocol'][key]:
                    raise RuntimeError(f'Unexpected changed condition: {name}/{key}')
            for key, value in original['protocol']['config'].items():
                if key not in changed and train['protocol']['config'][key] != value:
                    raise RuntimeError(f'Unexpected hyperparameter change: {name}/{key}')
            if train['adapter_sha256'] != dev['protocol']['adapter_files_sha256']['adapters.safetensors']:
                raise RuntimeError('Training/evaluation adapter mismatch')
            expected = {'v1': ('raw_python', 1, 2), 'v2': ('python_fence', 1, 2),
                        'v3': ('raw_python', 20, 2), 'v4': ('python_fence', 20, 2),
                        'v5': ('python_fence', 20, 8)}[name]
            actual = (train.get('training_completion_format', 'raw_python'),
                      train.get('repair_token_weight', 1), train['protocol']['config']['epochs'])
            if actual != expected:
                raise RuntimeError('Control matrix does not match the planned conditions')
            item.update({'epochs': train['protocol']['config']['epochs'],
                         'updates': train['completed_steps'],
                         'completion_format': train.get('training_completion_format', 'raw_python'),
                         'repair_token_weight': train.get('repair_token_weight', 1),
                         'actual_completion_tokens': train.get('total_actual_completion_tokens', train['total_completion_tokens']),
                         'supervision_weight_sum': train.get('total_supervision_weight', train['total_completion_tokens']),
                         'training_protocol_sha256': train['protocol_sha256'],
                         'adapter_sha256': train['adapter_sha256'],
                         'reload_error': train['final_reload_probe_loss_error']})
        if diagnostic:
            summary = load(Path(diagnostic) / 'report.json')
            journal = Path(diagnostic) / 'results.jsonl'
            if not summary['complete'] or file_sha256(journal) != summary['results_sha256']:
                raise RuntimeError('Incomplete or changed training diagnostic')
            rows = [json.loads(line) for line in journal.read_text().splitlines()]
            journals[name] = rows
            if len(rows) != 60:
                raise RuntimeError('Unexpected seen-data size')
            item['seen_training'] = summary['summary']
            item['teacher_forcing_wrapper'] = summary['protocol'].get('teacher_forcing_completion_format', 'raw_python')
            item['diagnostic_protocol_sha256'] = summary['protocol_sha256']
            item['runtime_error_examples'] = [row['example_id'] for row in rows if row['status'] == 'runtime_error']
            item['fenced_generations'] = sum(row['response'].lstrip().startswith('```') for row in rows)
        result[name] = item
    transitions = {}
    v2_targets = load(VARIANTS['v2'][1])['protocol']['formatted_training_targets_sha256']
    for name in ('v4', 'v5'):
        if load(VARIANTS[name][1])['protocol']['formatted_training_targets_sha256'] != v2_targets:
            raise RuntimeError('Fenced target body or wrapper changed')
    if result['v5']['actual_completion_tokens'] != 4 * result['v4']['actual_completion_tokens']:
        raise RuntimeError('Expected fourfold fixed training-token exposure')
    for a, b in [('base', 'v1'), ('v1', 'v3'), ('v3', 'v4'), ('v4', 'v5')]:
        left, right = journals[a], journals[b]
        if [r['example_id'] for r in left] != [r['example_id'] for r in right]:
            raise RuntimeError('Training diagnostic order differs')
        transitions[a + '_to_' + b] = {
            key: [x['example_id'] for x, y in zip(left, right)
                  if (x['status'] == 'pass', y['status'] == 'pass') == flag]
            for key, flag in [('improved', (False, True)), ('regressed', (True, False))]}
    report = {
        'purpose': 'development and seen-training diagnostics; DPO remains deferred',
        'variants': result, 'seen_training_transitions': transitions,
        'v5_seen_fitting_threshold': 57,
        'v5_seen_fitting_threshold_met': result['v5']['seen_training']['statuses'].get('pass', 0) >= 57,
        'v5_dev_exceeds_original': result['v5']['dev_passed'] > result['base']['dev_passed'],
        'limitations': ['One seed and 20 repeatedly inspected development tasks; no independent final-test claim.',
                        'Seen-data fitting is not generalization; six checks are not semantic proof.',
                        'v5 has four times the examples/answer-token exposure and a longer cosine schedule.',
                        'Teacher-forced raw/canonical names describe module body; wrapper is disclosed separately.',
                        'Known AST repair spans are available from this synthetic corruption process, not assumed for natural defects.'],
    }
    Path('reports/sft_controls_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({name: {'dev': x['dev_passed'], 'seen': x.get('seen_training', {}).get('statuses')}
                      for name, x in result.items()}))


if __name__ == '__main__':
    main()
