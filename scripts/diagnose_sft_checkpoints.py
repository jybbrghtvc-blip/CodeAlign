"""Audit existing SFT checkpoints and import coverage without training or patching code."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256, text_sha256
from codealign.import_audit import import_bindings, missing_import_candidates, output_style, used_import_bindings
from scripts.compare_repairs import compare, comparable_protocol


def read_jsonl(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def main():
    training_report = json.loads(Path('reports/sft_v1_training.json').read_text())
    training_manifest = json.loads(Path('data/sft_curated_v1/manifest.json').read_text())
    train_path, dev_path = Path('data/sft_curated_v1/train.jsonl'), Path('data/dev_pilot/valid.jsonl')
    if file_sha256(train_path) != training_report['protocol']['training_data_sha256']:
        raise RuntimeError('Training data fingerprint mismatch')
    if file_sha256(dev_path) != training_report['protocol']['development_data_sha256']:
        raise RuntimeError('Development data fingerprint mismatch')
    train = read_jsonl(train_path)
    dev = {row['task_id']: row for row in read_jsonl(dev_path)}
    source_path = Path('data/mbpp_source/train.jsonl')
    if file_sha256(source_path) != training_manifest['source_training_sha256']:
        raise RuntimeError('Source training partition changed')
    source = {row['task_id']: row for row in read_jsonl(source_path)}
    target_audit = []
    for row in train:
        original = source[row['task_id']]['reference_code']
        target_audit.append({
            'example_id': row['example_id'], 'task_id': row['task_id'],
            'full_source_module_preserved': row['completion'] == original,
            'source_import_bindings_preserved': import_bindings(row['completion']) == import_bindings(original),
            'import_bindings': import_bindings(row['completion']),
            'used_import_bindings': used_import_bindings(row['completion']),
            'style': output_style(row['completion']),
        })
    if not all(row['full_source_module_preserved'] and row['source_import_bindings_preserved'] for row in target_audit):
        raise RuntimeError('A training target dropped source content or imports')
    baseline = json.loads(Path('reports/base_dev_pilot.json').read_text())
    final = json.loads(Path('reports/sft_v1_dev_pilot.json').read_text())
    paths = [
        (0, Path('reports/base_dev_pilot.json'), Path('outputs/base_dev_pilot_v1/results.jsonl'), None),
        (15, Path('outputs/sft_v1_step15_dev_pilot/report.json'), Path('outputs/sft_v1_step15_dev_pilot/results.jsonl'), Path('adapters/sft_v1/checkpoints/step-00015')),
        (30, Path('outputs/sft_v1_step30_dev_pilot/report.json'), Path('outputs/sft_v1_step30_dev_pilot/results.jsonl'), Path('adapters/sft_v1/checkpoints/step-00030')),
        (60, Path('reports/sft_v1_dev_pilot.json'), Path('outputs/sft_v1_dev_pilot/results.jsonl'), Path('adapters/sft_v1/checkpoints/step-00060')),
    ]
    dev_losses = {row['step']: row['dev_loss'] for row in training_report['validation_loss_curve']}
    checkpoints, task_matrix = [], {task_id: {} for task_id in dev}
    for step, report_path, journal_path, adapter in paths:
        evaluation = json.loads(report_path.read_text())
        if comparable_protocol(baseline) != comparable_protocol(evaluation):
            raise RuntimeError('Checkpoint evaluation protocol differs beyond the adapter')
        if file_sha256(journal_path) != evaluation['results_sha256']:
            raise RuntimeError('Raw evaluation journal fingerprint mismatch')
        raw = read_jsonl(journal_path)
        if [row['task_id'] for row in raw] != baseline['protocol']['task_ids']:
            raise RuntimeError('Raw evaluation task order mismatch')
        if adapter is not None:
            metadata = json.loads((adapter / 'checkpoint.json').read_text())
            if metadata['step'] != step or metadata['protocol_sha256'] != training_report['protocol_sha256']:
                raise RuntimeError('Checkpoint does not belong to the recorded training run')
            for name, digest in metadata['files_sha256'].items():
                if file_sha256(adapter / name) != digest:
                    raise RuntimeError('Checkpoint file fingerprint mismatch')
            if file_sha256(adapter / 'adapters.safetensors') != evaluation['protocol']['adapter_files_sha256']['adapters.safetensors']:
                raise RuntimeError('Evaluated adapter differs from checkpoint weights')
        flags, confirmed, import_task_outcomes = {}, {}, {}
        summary_by_id = {row['task_id']: row for row in evaluation['per_task']}
        for row in raw:
            task_id = row['task_id']
            if row['protocol_sha256'] != evaluation['protocol_sha256'] or text_sha256(row['response']) != summary_by_id[task_id]['response_sha256']:
                raise RuntimeError('Candidate provenance mismatch')
            if text_sha256(row['code']) != summary_by_id[task_id]['code_sha256'] or row['status'] != summary_by_id[task_id]['status']:
                raise RuntimeError('Raw candidate does not match evaluation summary')
            task_matrix[task_id][str(step)] = row['status']
            if import_bindings(dev[task_id]['reference_code']):
                import_task_outcomes[task_id] = row['status']
            try:
                missing = missing_import_candidates(dev[task_id]['reference_code'], row['code'])
            except (SyntaxError, ValueError):
                missing = []
            if missing:
                flags[task_id] = missing
                errors = [] if row['execution'] is None else row['execution']['tests']
                names = [name for name in missing if any(test.get('error_type') == 'NameError'
                         and test.get('message') == f"name '{name}' is not defined" for test in errors)]
                if names:
                    confirmed[task_id] = names
        paired = compare(baseline, evaluation)
        relative_final = compare(final, evaluation)
        checkpoint = {
            'step': step, 'passed': evaluation['summary']['all_checks_passed'],
            'tasks': evaluation['summary']['evaluated_tasks'],
            'success_rate': evaluation['summary']['single_attempt_success_rate'],
            'status_counts': evaluation['summary']['status_counts'], 'dev_teacher_forced_loss': dev_losses[step],
            'output_style_counts': dict(Counter(output_style(row['response']) for row in raw)),
            'missing_source_import_candidates': flags, 'confirmed_import_name_errors': confirmed,
            'source_import_task_outcomes': import_task_outcomes,
            'relative_to_original': paired['transitions'], 'relative_to_final': relative_final['transitions'],
            'evaluation_report_sha256': file_sha256(report_path),
            'evaluation_protocol_sha256': evaluation['protocol_sha256'],
            'adapter_sha256': None if adapter is None else file_sha256(adapter / 'adapters.safetensors'),
        }
        checkpoints.append(checkpoint)
        if step in (15, 30):
            Path(f'reports/sft_v1_step{step}_dev_pilot.json').write_text(report_path.read_text())
    imported = [row for row in target_audit if row['import_bindings']]
    imported_tasks = sorted({row['task_id'] for row in imported})
    report = {
        'schema_version': 1, 'purpose': 'post-hoc development diagnosis of existing checkpoints; no new training',
        'training_protocol_sha256': training_report['protocol_sha256'],
        'new_training_steps': 0, 'original_checkpoint_selection': training_report['checkpoint_selection'],
        'original_final_result': final['summary'], 'checkpoints': checkpoints, 'task_status_matrix': task_matrix,
        'training_target_audit': {
            'examples': len(train), 'unique_tasks': len({row['task_id'] for row in train}),
            'full_source_modules_preserved': sum(row['full_source_module_preserved'] for row in target_audit),
            'source_import_bindings_preserved': sum(row['source_import_bindings_preserved'] for row in target_audit),
            'examples_with_imports': len(imported), 'unique_tasks_with_imports': len(imported_tasks),
            'import_task_ids': imported_tasks,
            'import_binding_counts_by_example': dict(Counter(name for row in target_audit for name in row['import_bindings'])),
            'used_import_binding_counts_by_example': dict(Counter(name for row in target_audit for name in row['used_import_bindings'])),
            'target_output_styles': dict(Counter(row['style'] for row in target_audit)),
            'development_tasks_with_imports': sum(bool(import_bindings(row['reference_code'])) for row in dev.values()),
            'per_import_example': imported,
        },
        'input_file_sha256': {str(path): file_sha256(path) for path in (
            train_path, dev_path, Path('reports/sft_v1_training.json'), Path('reports/base_dev_pilot.json'),
            Path('reports/sft_v1_dev_pilot.json'))},
        'implementation_sha256': {name: file_sha256(name) for name in ('scripts/diagnose_sft_checkpoints.py', 'codealign/import_audit.py')},
        'limitations': [
            'Exploratory checkpoint evaluation after seeing the final result; the original preselected final score is not replaced.',
            'Only checkpoints 0, 15, 30 and 60 were evaluated here, so the precise first failing update is unknown.',
            'Twenty manually selected development problems and one seed do not establish generalization or statistical significance.',
            'Import coverage and output-format associations are observations, not identified causes.',
            'Static import flags are scope-insensitive hints; confirmed failures additionally require runtime NameError evidence.',
        ],
    }
    Path('reports/sft_v1_checkpoint_diagnosis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checkpoints': [{'step': r['step'], 'passed': r['passed'],
                        'confirmed_import_failures': r['confirmed_import_name_errors']} for r in checkpoints],
                      'training_examples_with_imports': len(imported), 'targets_preserved': len(target_audit)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
