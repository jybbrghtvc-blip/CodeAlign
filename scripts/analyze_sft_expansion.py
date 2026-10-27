"""Compare the reviewed data expansion with the frozen same-update SFT run."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256
from compare_repairs import compare


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    old = load('reports/sft_v5_fit_budget_training.json')
    new = load('reports/sft_v6_data_expansion_training.json')
    for key in ('model_source', 'model_files_sha256', 'development_data_sha256', 'versions'):
        if old['protocol'][key] != new['protocol'][key]:
            raise RuntimeError('Unexpected protocol change: ' + key)
    allowed = {'purpose', 'data_dir', 'max_optimizer_steps'}
    before, after = old['protocol']['config'], new['protocol']['config']
    if {k: v for k, v in before.items() if k not in allowed} != {k: v for k, v in after.items() if k not in allowed}:
        raise RuntimeError('Hyperparameters changed beyond the declared data/step cap')
    if not new['complete'] or new['completed_steps'] != old['completed_steps'] or new['completed_steps'] != 240:
        raise RuntimeError('Expected two complete fixed-240-update runs')
    if [r['learning_rate'] for r in old['training_curve']] != [r['learning_rate'] for r in new['training_curve']]:
        raise RuntimeError('Learning-rate trajectories differ')
    dev = load('reports/sft_v6_data_expansion_dev_pilot.json')
    if dev['protocol']['adapter_files_sha256']['adapters.safetensors'] != new['adapter_sha256']:
        raise RuntimeError('Training/development adapter mismatch')
    base_comparison = compare(load('reports/base_dev_pilot.json'), dev)
    previous_comparison = compare(load('reports/sft_v5_fit_budget_dev_pilot.json'), dev)
    diagnostic = load('outputs/sft_train_diagnosis_v6/report.json')
    journal = Path('outputs/sft_train_diagnosis_v6/results.jsonl')
    if not diagnostic['complete'] or file_sha256(journal) != diagnostic['results_sha256']:
        raise RuntimeError('Expanded training diagnostic is incomplete or changed')
    generated = rows(journal)
    old_generated = rows('outputs/sft_train_diagnosis_v5/results.jsonl')
    indexed = {r['example_id']: r for r in generated}
    old_ids = {r['example_id'] for r in old_generated}
    if not old_ids <= indexed.keys():
        raise RuntimeError('Original training inputs absent from expanded diagnostic')
    common = [indexed[r['example_id']] for r in old_generated]
    added = [r for r in generated if r['example_id'] not in old_ids]
    preflight = load('reports/sft_v6_data_preflight.json')
    if diagnostic['protocol']['dataset_sha256'] != preflight['dataset_sha256']:
        raise RuntimeError('Diagnostic did not use the verified expanded data')
    summary = {
        'purpose': 'reviewed training coverage experiment under equal optimizer-update and learning-rate budgets',
        'data_preflight': preflight,
        'review': {'frozen_candidates': 40, 'accepted_references': 29, 'excluded_references': 11,
                   'added_usable_tasks': len({r['task_id'] for r in added}),
                   'reviewed_new_tasks_without_detectable_mutation': 14},
        'compared_training': {name: {key: r[key] for key in (
            'completed_steps', 'training_examples', 'unique_training_tasks', 'total_examples_seen',
            'total_actual_completion_tokens', 'total_supervision_weight', 'training_step_seconds',
            'peak_mlx_memory_bytes', 'adapter_sha256', 'final_reload_probe_loss_error', 'protocol_sha256')}
                              for name, r in [('v5', old), ('v6', new)]},
        'same_learning_rate_at_every_update': True,
        'development_vs_original': base_comparison, 'development_vs_v5': previous_comparison,
        'seen_training': {'complete': True, 'total': len(generated),
                          'passed': sum(r['status'] == 'pass' for r in generated),
                          'original_examples': len(common), 'original_passed': sum(r['status'] == 'pass' for r in common),
                          'added_examples': len(added), 'added_passed': sum(r['status'] == 'pass' for r in added),
                          'original_regressions': [r['example_id'] for r in common if r['status'] != 'pass'],
                          'summary': diagnostic['summary']},
        'limitations': ['One seed; 20 development tasks repeatedly used for diagnosis; no independent final test.',
                        'Same optimizer updates and rates; actual sample/completion-token exposures differ.',
                        'Arithmetic/comparison/small-integer corruption families unchanged; some reviewed tasks cannot be used.',
                        'Input contracts and finite checks do not prove complete semantic correctness.',
                        'Data coverage/composition changed together; no isolated causal claim for imports or question count.'],
    }
    Path('reports/sft_v6_expansion_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'seen_passed': summary['seen_training']['passed'], 'seen_total': len(generated),
                      'dev_original': base_comparison['baseline_passed'], 'dev_v5': previous_comparison['baseline_passed'],
                      'dev_v6': base_comparison['sft_passed']}))


if __name__ == '__main__':
    main()
