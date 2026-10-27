"""Run the SFT pre-delivery self-audit against frozen files and real tests."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256


def invoke(arguments, expected_error=None):
    result = subprocess.run(arguments, capture_output=True, text=True)
    if expected_error:
        if result.returncode == 0 or expected_error not in result.stderr:
            raise RuntimeError('Expected protocol refusal did not occur')
    elif result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout + result.stderr


def snapshots(paths):
    return {str(p): file_sha256(p) for p in paths}


def no_raw_modules(value):
    if isinstance(value, dict):
        if set(value) & {'reference_code', 'prompt', 'code'}:
            raise RuntimeError('Full module/prompt appeared in a publication audit')
        for item in value.values():
            no_raw_modules(item)
    elif isinstance(value, list):
        for item in value:
            no_raw_modules(item)


def main():
    logs = Path('outputs/sft_acceptance_audit')
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['CODEALIGN_RUN_CONTAINER_TESTS'] = '1'
    tested = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'],
                            env=env, capture_output=True, text=True)
    test_log = tested.stdout + tested.stderr
    (logs / 'tests.txt').write_text(test_log)
    found = re.search(r'Ran (\d+) tests', test_log)
    if tested.returncode or found is None or 'skipped=' in test_log:
        raise RuntimeError('Complete real-container/Metal test suite did not pass: ' + test_log)
    invoke([sys.executable, 'scripts/analyze_sft_acceptance.py'])
    before = snapshots([p for p in Path('outputs').glob('confirmation_*/results.jsonl')]
                       + [p for p in Path('outputs').glob('sft_train_diagnosis_v7*/results.jsonl')]
                       + [Path('adapters') / name / 'adapters.safetensors' for name in (
                           'sft_v7_source_layout', 'sft_v7_seed_7', 'sft_v7_seed_2026')])
    resume_log = invoke([sys.executable, 'scripts/run_sft_acceptance.py', '--stage', 'all', '--report-dir', 'reports'])
    (logs / 'resume.txt').write_text(resume_log)
    if before != snapshots([Path(p) for p in before]):
        raise RuntimeError('Completed workflow changed weights or raw generation journals')
    immutable = [Path('adapters/sft_v7_source_layout') / name for name in (
        'protocol.json', 'report.json', 'adapters.safetensors')]
    before_refusal = snapshots(immutable)
    invoke([sys.executable, 'scripts/train_sft.py', '--config', 'configs/sft_v7_seed_7.json',
            '--output', 'adapters/sft_v7_source_layout', '--resume'], 'Resume refused: training protocol changed')
    if before_refusal != snapshots(immutable):
        raise RuntimeError('Rejected training resume modified the representative')
    evaluation_files = [Path('outputs/confirmation_primary_s42') / name for name in (
        'protocol.json', 'report.json', 'results.jsonl')]
    before_refusal = snapshots(evaluation_files)
    invoke([sys.executable, 'scripts/evaluate_repairs.py', '--config', 'configs/eval_confirmation_primary_s7.json',
            '--output', 'outputs/confirmation_primary_s42', '--resume'], 'Resume refused:')
    if before_refusal != snapshots(evaluation_files):
        raise RuntimeError('Rejected evaluation resume modified frozen results')
    for partition in ('primary', 'supplemental'):
        no_raw_modules(json.loads(Path(f'reports/sft_confirmation_{partition}_data.json').read_text()))
    invoke(['git', 'diff', '--check'])
    ignored = invoke(['git', 'check-ignore', 'outputs/sft_release_v1/adapters.safetensors', 'outputs/sft_release_v1.zip'])
    if len(ignored.splitlines()) != 2:
        raise RuntimeError('Local delivery artifacts must stay outside Git')
    summary = json.loads(Path('reports/sft_acceptance_summary.json').read_text())
    if any(r['seen_training']['statuses'] != {'pass': 87} for r in summary['training'].values()):
        raise RuntimeError('An observed seed has not fully fitted the training checks')
    payload = {'scope': 'pre-export SFT data/training/evaluation/code self-audit; delivery smoke is recorded separately',
               'all_required_checks_passed': True, 'tests_passed': int(found.group(1)),
               'real_docker_and_metal_tests_enabled': True, 'completed_workflow_repeated_no_generations_or_updates': True,
               'wrong_seed_resume_rejected_without_changes': True,
               'wrong_adapter_eval_resume_rejected_without_changes': True,
               'all_three_seed_fitting_checks': '87/87 each',
               'trained_weights_equal_evaluated_weights': True, 'frozen_confirmation_source_and_journal_hashes_valid': True,
               'public_prompts_contain_only_instruction_bug_and_one_source_check': True,
               'full_confirmation_modules_and_prompts_retained_only_locally': True,
               'primary_and_supplemental_results_reported_separately': True,
               'duplicate_semantic_families_not_counted_as_independent_seed_samples': True,
               'representative_seed': 42, 'best_seed_selection_performed': False,
               'official_final_test_read': False, 'dpo_training_performed': False,
               'test_log_sha256': file_sha256(logs / 'tests.txt'), 'resume_log_sha256': file_sha256(logs / 'resume.txt'),
               'material_findings': [
                   'Original six-task primary confirmation regresses for every SFT seed; pooled gain is not universal.',
                   'Seed 7 changes mutiple_tuple to multiple_tuple and violates the preserved interface.',
                   'SFT heap repair omits a recursion branch and fails a boundary/property check.',
                   'Seed 7 spiral loop retains a boundary error and hits the original resource limit.',
                   'SFT evidence is bounded to a small internal confirmation set, not a broad benchmark claim.']}
    Path('reports/sft_self_audit.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'self_audit_passed': True, 'tests_passed': payload['tests_passed']}))


if __name__ == '__main__':
    main()
