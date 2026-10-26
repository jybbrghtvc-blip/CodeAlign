"""Verify the planned target-format control and summarize paired outcomes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256, text_sha256
from codealign.import_audit import missing_import_candidates, output_style
from codealign.training_data import format_completion
from scripts.compare_repairs import compare


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def main():
    v1 = read_json('reports/sft_v1_training.json')
    v2 = read_json('reports/sft_v2_format_training.json')
    preflight = read_json('reports/sft_v2_format_preflight.json')
    parity = read_json('reports/sft_v2_raw_path_validation.json')
    original = read_json('reports/base_dev_pilot.json')
    raw_eval = read_json('reports/sft_v1_dev_pilot.json')
    fenced_eval = read_json('outputs/sft_v2_format_dev_pilot/report.json')
    if not v2['complete'] or v2['completed_steps'] != 60 or v2['resume_events']:
        raise RuntimeError('Expected a fresh-base, complete 60-step format run')
    raw_config = v1['protocol']['config']
    fenced_config = v2['protocol']['config']
    if fenced_config.get('completion_format') != 'python_fence' or {
            key: value for key, value in fenced_config.items() if key != 'completion_format'} != raw_config:
        raise RuntimeError('Training configuration differs beyond the planned format factor')
    for key in ('model_files_sha256', 'training_manifest_sha256', 'training_data_sha256',
                'development_data_sha256', 'baseline_protocol_sha256', 'plan_sha256', 'optimizer_steps', 'versions'):
        if v1['protocol'][key] != v2['protocol'][key]:
            raise RuntimeError(f'Control mismatch: {key}')
    if not parity['first_four_update_losses_gradients_and_order_exact_match'] or parity['lora_parameter_max_error'] != 0:
        raise RuntimeError('Raw training-path parity validation failed')
    if parity['historical_v1_protocol_sha256'] != v1['protocol_sha256']:
        raise RuntimeError('Raw-path validation refers to a different control run')
    for before, after in zip(v1['training_curve'], v2['training_curve']):
        for key in ('step', 'epoch', 'learning_rate', 'examples', 'example_ids'):
            if before[key] != after[key]:
                raise RuntimeError('Training order, schedule or update budget changed')
    for key in ('training_examples', 'unique_training_tasks', 'trainable_lora_parameters', 'total_examples_seen'):
        if v1[key] != v2[key]:
            raise RuntimeError('Training data/model budget changed')
    if v2['protocol']['formatted_training_targets_sha256'] != preflight['fenced_targets_sha256']:
        raise RuntimeError('Formatted targets differ from the pre-run fingerprint')
    if file_sha256('docs/experiments/sft-v2-format-plan.md') != preflight['predefined_plan_sha256']:
        raise RuntimeError('The pre-run experiment plan was modified')
    rows = read_jsonl('data/sft_curated_v1/train.jsonl')
    for row in rows:
        target = format_completion(row['completion'], 'python_fence')
        if target[len('```python\n'):-len('\n```')] != row['completion']:
            raise RuntimeError('Module body changed under formatting')
    adapter = Path('adapters/sft_v2_format')
    metadata = read_json(adapter / 'checkpoints/step-00060/checkpoint.json')
    if metadata['step'] != 60 or metadata['protocol_sha256'] != v2['protocol_sha256']:
        raise RuntimeError('Final checkpoint provenance mismatch')
    hashes = [v2['adapter_sha256'], file_sha256(adapter / 'adapters.safetensors'),
              file_sha256(adapter / 'checkpoints/step-00060/adapters.safetensors'),
              fenced_eval['protocol']['adapter_files_sha256']['adapters.safetensors']]
    if len(set(hashes)) != 1:
        raise RuntimeError('Training, final checkpoint and evaluated adapter hashes differ')
    vs_original, vs_v1 = compare(original, fenced_eval), compare(raw_eval, fenced_eval)
    dev = {row['task_id']: row for row in read_jsonl('data/dev_pilot/valid.jsonl')}
    model_audits = []
    matrix = {task_id: {} for task_id in dev}
    for label, evaluation, journal_path in (
        ('original', original, 'outputs/base_dev_pilot_v1/results.jsonl'),
        ('sft_v1_raw', raw_eval, 'outputs/sft_v1_dev_pilot/results.jsonl'),
        ('sft_v2_fenced', fenced_eval, 'outputs/sft_v2_format_dev_pilot/results.jsonl'),
    ):
        if file_sha256(journal_path) != evaluation['results_sha256']:
            raise RuntimeError('Evaluation journal fingerprint mismatch')
        generated = read_jsonl(journal_path)
        summary = {row['task_id']: row for row in evaluation['per_task']}
        if [row['task_id'] for row in generated] != original['protocol']['task_ids']:
            raise RuntimeError('Evaluation task order changed')
        confirmed, styles = {}, {}
        for row in generated:
            task_id = row['task_id']
            if text_sha256(row['code']) != summary[task_id]['code_sha256'] or text_sha256(row['response']) != summary[task_id]['response_sha256']:
                raise RuntimeError('Generated code does not match the recorded evaluation')
            if row['protocol_sha256'] != evaluation['protocol_sha256'] or row['status'] != summary[task_id]['status']:
                raise RuntimeError('Candidate protocol or status mismatch')
            matrix[task_id][label] = row['status']
            style = output_style(row['response'])
            styles[style] = styles.get(style, 0) + 1
            try:
                missing = missing_import_candidates(dev[task_id]['reference_code'], row['code'])
            except (SyntaxError, ValueError):
                missing = []
            tests = [] if row['execution'] is None else row['execution']['tests']
            errors = [name for name in missing if any(test.get('error_type') == 'NameError'
                      and test.get('message') == f"name '{name}' is not defined" for test in tests)]
            if errors:
                confirmed[task_id] = errors
        model_audits.append({
            'model': label, 'passed': evaluation['summary']['all_checks_passed'],
            'tasks': evaluation['summary']['evaluated_tasks'], 'success_rate': evaluation['summary']['single_attempt_success_rate'],
            'status_counts': evaluation['summary']['status_counts'], 'confirmed_import_name_errors': confirmed,
            'output_styles': styles, 'evaluation_protocol_sha256': evaluation['protocol_sha256'],
        })
    report = {
        'schema_version': 1, 'purpose': 'predefined training-target format control on a previously used development pilot',
        'active_factor': 'raw Python target versus the identical module inside one Python code fence',
        'verified_training_config_difference_keys': ['completion_format'],
        'model_results': model_audits, 'task_status_matrix': matrix,
        'v2_vs_original': vs_original, 'v2_vs_v1': vs_v1,
        'fixed_conditions': {'training_tasks': v2['unique_training_tasks'], 'training_examples': v2['training_examples'],
                             'optimizer_updates_each': v2['completed_steps'], 'examples_seen_each': v2['total_examples_seen'],
                             'trainable_lora_parameters_each': v2['trainable_lora_parameters'],
                             'training_plan_sha256': v2['protocol']['plan_sha256'], 'frozen_data_and_eval_protocol': True},
        'budget': {
            'v1_completion_tokens': v1['total_completion_tokens'], 'v2_completion_tokens': v2['total_completion_tokens'],
            'extra_completion_tokens': v2['total_completion_tokens'] - v1['total_completion_tokens'],
            'extra_completion_tokens_percent': 100 * (v2['total_completion_tokens'] / v1['total_completion_tokens'] - 1),
            'v1_step_seconds': v1['training_step_seconds'], 'v2_step_seconds': v2['training_step_seconds'],
            'v1_peak_mlx_memory_bytes': v1['peak_mlx_memory_bytes'], 'v2_peak_mlx_memory_bytes': v2['peak_mlx_memory_bytes'],
            'engineering_validation_updates_separate_from_experiment': 4,
        },
        'loss_metrics': {
            'v1_raw_target_training_loss': v1['final_metrics']['train_loss'],
            'v2_fenced_target_training_loss': v2['final_metrics']['train_loss'],
            'v1_raw_reference_dev_loss': v1['final_metrics']['dev_loss'],
            'v2_raw_reference_dev_loss': v2['final_metrics']['dev_loss'],
            'interpretation': 'Training target distributions differ. Development loss keeps raw references for both models; fenced output preference can penalize raw-reference loss. Execution success is the primary outcome.',
        },
        'training_protocols': {'v1': v1['protocol_sha256'], 'v2': v2['protocol_sha256']},
        'raw_path_validation': parity,
        'input_file_sha256': {path: file_sha256(path) for path in (
            'reports/sft_v1_training.json', 'reports/sft_v2_format_training.json', 'reports/sft_v2_format_preflight.json',
            'reports/sft_v2_raw_path_validation.json', 'reports/base_dev_pilot.json', 'reports/sft_v1_dev_pilot.json',
            'data/sft_curated_v1/train.jsonl', 'data/dev_pilot/valid.jsonl')},
        'limitations': [
            '20 manually selected development tasks, one seed and one candidate per task; no independent final-test claim.',
            'This format intervention also changes supervised token counts; optimizer-step and example budgets match, token budgets do not.',
            'Zero observed import-related NameErrors does not guarantee every module or unseen import will be correct.',
            'Loss values and local runtime measurements do not establish general model-quality or speed improvements.',
        ],
    }
    Path('reports/sft_v2_format_control.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    Path('reports/sft_v2_format_dev_pilot.json').write_text(Path('outputs/sft_v2_format_dev_pilot/report.json').read_text())
    print(json.dumps({'models': [{'model': row['model'], 'passed': row['passed'], 'import_failures': len(row['confirmed_import_name_errors'])} for row in model_audits], 'extra_completion_tokens': report['budget']['extra_completion_tokens'], 'v2_vs_v1': vs_v1['transition_counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
