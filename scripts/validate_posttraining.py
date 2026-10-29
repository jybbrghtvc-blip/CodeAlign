"""Validate real posttraining mechanics using two SYNTHETIC implementation fixtures.

The gold/bug pairs here are test fixtures, not sampled preference data or evidence
of model quality. They are created only in a fresh owned outputs/ directory.
"""

import argparse
import ast
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import verify_adapter
from codealign.training_data import format_completion


RETAINED_SFT_SHA256 = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
SOURCE_TRAINING_SHA256 = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def snapshot(directory):
    paths = sorted(directory.rglob('*'))
    require(not any(path.is_symlink() for path in paths), 'Validation artifacts must not contain symlinks')
    return {str(path.relative_to(directory)): file_sha256(path) for path in paths if path.is_file()}


def make_fixtures(source_data, source_training, destination):
    source_rows = [json.loads(line) for line in source_data.read_text().splitlines()]
    require(len(source_rows) >= 2, 'Need the first two declared D training records')
    require(file_sha256(source_training) == SOURCE_TRAINING_SHA256, 'The original300-task source partition changed')
    originals = {row['task_id']: row for row in
                 [json.loads(line) for line in source_training.read_text().splitlines()]}
    fixtures = []
    for index, row in enumerate(source_rows[:2]):
        original = originals[row['task_id']]
        require(row['group_id'] == original['group_id'] and row['source_record_hash'] == original['record_hash'],
                'Fixture source provenance does not match source training')
        gold = ast.unparse(ast.parse(row['completion']))
        buggy = ast.unparse(ast.parse(row['mutation']['code']))
        require(gold != buggy, 'A synthetic implementation fixture must contain an actual changed source string')
        identity = fingerprint({'index': index, 'source_example_id': row['example_id'],
                                'source_data_sha256': file_sha256(source_data)})
        fixtures.append({'pair_id': 'SYNTHETIC-TEST-ONLY/' + identity,
                         'example_id': 'implementation-preflight/' + identity,
                         'source_example_id': row['example_id'], 'task_id': row['task_id'],
                         'group_id': row['group_id'], 'source_record_hash': row['source_record_hash'],
                         'prompt': row['prompt'], 'chosen': format_completion(gold, 'python_fence'),
                         'rejected': format_completion(buggy, 'python_fence'),
                         'test_only': True, 'preference_pool_eligible': False,
                         'fixture_origin': 'known canonical gold versus supplied injected defect; not sampled policy output'})
    data_file = destination / 'synthetic_test_only_pairs.jsonl'
    data_file.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in fixtures))
    manifest = {'schema_version': 1, 'dataset_role': 'SYNTHETIC_IMPLEMENTATION_TEST_ONLY',
                'test_only': True, 'preference_pool_eligible': False,
                'quality_evaluation_eligible': False, 'pair_count': 2,
                'unique_source_tasks': len({row['task_id'] for row in fixtures}),
                'source_data_sha256': file_sha256(source_data),
                'source_training_sha256': SOURCE_TRAINING_SHA256,
                'file_sha256': {data_file.name: file_sha256(data_file)},
                'pair_ids': [row['pair_id'] for row in fixtures],
                'purpose': 'Trainer math/state/ref-cache implementation validation only; never merge with the candidate preference pool'}
    manifest_file = destination / 'synthetic_test_only_manifest.json'
    write_json(manifest_file, manifest)
    return data_file, manifest_file, manifest


def initial_policy_checks(report):
    require(report['complete'] is True and report['completed_steps'] == report['planned_steps'] == 4,
            'Expected one complete four-update validation run')
    require(report['source_sft_adapter_sha256'] == RETAINED_SFT_SHA256,
            'Validation started from a different SFT adapter')
    require(report['protocol']['source_sft_adapter_files_sha256']['adapters.safetensors'] == RETAINED_SFT_SHA256,
            'Protocol initialization lineage differs')
    require(report['initialization_proof']['maximum_absolute_error'] == 0,
            'Initial trainable LoRA differs from the retained SFT')
    require(report['initial_metrics']['policy_reference_max_abs_delta'] == 0,
            'Initial policy and cached reference differ')
    require(abs(report['initial_metrics']['dpo_loss'] - math.log(2)) <= 1e-7,
            'Initial DPO loss does not equal log2')
    require(report['reference_source_unchanged'] is True and report['base_and_tokenizer_files_unchanged'] is True,
            'Trainer did not confirm immutable source/base files')


def comparable_curve(report):
    return [{key: value for key, value in row.items() if key not in ('step_seconds', 'peak_mlx_memory_bytes')}
            for row in report['training_curve']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/posttraining_validation'))
    parser.add_argument('--report', type=Path, default=Path('reports/dpo/training_preflight.json'))
    parser.add_argument('--source-data', type=Path, default=Path('data/coverage_sft_v1/D_review_corrected/train.jsonl'))
    parser.add_argument('--source-adapter', type=Path, default=Path('adapters/edit_sft_coverage_C_42'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    unresolved_output = root / args.output
    output = unresolved_output.resolve()
    report_path = (root / args.report).resolve()
    source_data = (root / args.source_data).resolve()
    source_adapter = (root / args.source_adapter).resolve()
    require(output.is_relative_to(root / 'outputs') and output != root / 'outputs',
            'Validation output must be a dedicated directory inside this project outputs/')
    require(not unresolved_output.is_symlink() and (not output.exists() or output.is_dir())
            and not (output.exists() and any(output.iterdir())),
            'Validation output must be new or empty; retain previous negative evidence separately')
    require(not report_path.exists(), 'Validation report already exists; choose a new report path')
    source_training = root / 'data/mbpp_source/train.jsonl'
    source_files = {name: file_sha256(source_adapter / name)
                    for name in ('adapters.safetensors', 'adapter_config.json', 'protocol.json', 'report.json')}
    require(source_files['adapters.safetensors'] == RETAINED_SFT_SHA256, 'Expected the fixed retained C42 SFT weights')
    output.mkdir(parents=True, exist_ok=True)
    fixture_data, fixture_manifest, manifest = make_fixtures(source_data, source_training, output)
    cache_dir = output / 'reference_cache'
    config = {'purpose': 'SYNTHETIC TEST ONLY: four-update trainer implementation preflight; not a preference experiment',
              'objective': 'dpo', 'beta': .1, 'data_file': str(fixture_data), 'data_manifest': str(fixture_manifest),
              'data_sha256': file_sha256(fixture_data), 'data_manifest_sha256': file_sha256(fixture_manifest),
              'source_training_file': str(source_training), 'source_adapter': str(source_adapter),
              'model_source': 'configs/model_smoke.json', 'reference_cache_dir': str(cache_dir),
              'seed': 42, 'epochs': 8, 'max_optimizer_steps': 4, 'warmup_steps': 1,
              'gradient_accumulation_steps': 2, 'micro_batch_size': 1, 'learning_rate': 1e-6,
              'end_learning_rate_ratio': .1, 'optimizer': 'AdamW', 'weight_decay': 0.,
              'max_gradient_norm': 1., 'num_layers': 4,
              'lora_parameters': {'rank': 8, 'scale': 16., 'dropout': 0.},
              'memory_limit_gib': 8, 'max_seq_length': 1024, 'checkpoint_every_steps': 2,
              'report_every_steps': 1}
    config_path, sft_config_path = output / 'dpo_config.json', output / 'chosen_sft_config.json'
    write_json(config_path, config)
    write_json(sft_config_path, {**config, 'objective': 'sft'})
    owner = {'scope': 'owned synthetic posttraining implementation validation',
             'fixture_data_sha256': file_sha256(fixture_data), 'config_sha256': file_sha256(config_path),
             'source_sft_files_sha256': source_files}
    owner_path = output / 'ownership.json'
    write_json(owner_path, owner)
    evidence = {'schema_version': 1, 'complete': False,
                'scope': 'SYNTHETIC IMPLEMENTATION VALIDATION ONLY',
                'repair_quality_evaluated': False, 'preference_pool_modified': False,
                'synthetic_pairs_eligible_for_real_preference_training': False,
                'fixture_manifest': manifest, 'source_sft_files_sha256': source_files,
                'implementation_sha256': {name: file_sha256(root / name) for name in
                                          ('scripts/validate_posttraining.py', 'scripts/train_preferences.py',
                                           'codealign/posttraining.py', 'codealign/objectives.py', 'codealign/sft.py')},
                'checks': {}, 'events': []}
    checks, events = evidence['checks'], evidence['events']
    full, resumed, sft = output / 'dpo_uninterrupted', output / 'dpo_resumed', output / 'chosen_sft'

    def run(label, destination, *, config_file=config_path, resume=False, max_steps=None, expected_error=None):
        command = [sys.executable, str(root / 'scripts/train_preferences.py'),
                   '--config', str(config_file), '--output', str(destination)]
        if resume:
            command.append('--resume')
        if max_steps is not None:
            command += ['--max-new-steps', str(max_steps)]
        print(label, flush=True)
        started = time.monotonic()
        result = subprocess.run(command, cwd=root, env={**os.environ, 'HF_HUB_OFFLINE': '1'},
                                capture_output=True, text=True, timeout=1200)
        stdout, stderr = output / (label + '.stdout.log'), output / (label + '.stderr.log')
        stdout.write_text(result.stdout)
        stderr.write_text(result.stderr)
        events.append({'stage': label, 'returncode': result.returncode,
                       'seconds': round(time.monotonic() - started, 6),
                       'stdout_sha256': file_sha256(stdout), 'stderr_sha256': file_sha256(stderr),
                       'expected_error': expected_error})
        if expected_error:
            require(result.returncode != 0 and expected_error in result.stderr,
                    label + ' did not refuse the expected invalid state; inspect its retained stderr log')
        else:
            require(result.returncode == 0, label + ' failed; inspect its retained stderr log')

    def assert_source_unchanged():
        require({name: file_sha256(source_adapter / name) for name in source_files} == source_files,
                'Retained SFT source files changed during implementation validation')

    try:
        run('01-dpo-uninterrupted-4', full)
        full_report = read_json(full / 'report.json')
        initial_policy_checks(full_report)
        verify_adapter(full, read_json(root / config['model_source']))
        require(full_report['training_policy_response_forwards'] == 16, 'Toy DPO forward-count accounting differs')
        require(file_sha256(full / 'checkpoints/step-00000/adapters.safetensors') != full_report['adapter_sha256'],
                'The real four-update DPO run did not change its LoRA weights')
        reference_before = snapshot(cache_dir)
        require(len(reference_before) == 1, 'Expected one owned immutable reference cache')
        checks['initial_retained_sft_exact_reference_delta_zero_log2'] = True
        checks['real_dpo_updates_changed_weights'] = True
        run('02-dpo-first-2', resumed, max_steps=2)
        partial = read_json(resumed / 'report.json')
        require(partial['complete'] is False and partial['completed_steps'] == 2, 'Partial run did not stop after two updates')
        require(snapshot(cache_dir) == reference_before, 'Partial run changed the fixed reference cache')
        run('03-dpo-resume-next-2', resumed, resume=True)
        resumed_report = read_json(resumed / 'report.json')
        initial_policy_checks(resumed_report)
        verify_adapter(resumed, read_json(root / config['model_source']))
        require(full_report['protocol_sha256'] == resumed_report['protocol_sha256'],
                'Uninterrupted and resumed DPO protocols differ')
        require(full_report['adapter_sha256'] == resumed_report['adapter_sha256'],
                'Uninterrupted and resumed DPO adapter bytes differ')
        require(comparable_curve(full_report) == comparable_curve(resumed_report),
                'Uninterrupted and resumed DPO loss/gradient/LR/data/usage histories differ')
        require(snapshot(cache_dir) == reference_before, 'Resumed run changed the fixed reference cache')
        checks['resume_exact_adapter_and_loss_grad_lr_data_usage'] = True
        run('04-chosen-sft-4', sft, config_file=sft_config_path)
        sft_report = read_json(sft / 'report.json')
        initial_policy_checks(sft_report)
        verify_adapter(sft, read_json(root / config['model_source']))
        require(sft_report['training_policy_response_forwards'] == 8, 'Toy chosen-SFT forward-count accounting differs')
        require(sft_report['initialization_proof'] == full_report['initialization_proof'],
                'Chosen-SFT and DPO have different retained LoRA initialization proofs')
        require(sft_report['reference_cache']['file_sha256'] == full_report['reference_cache']['file_sha256']
                and snapshot(cache_dir) == reference_before, 'Objectives did not share the same immutable starting-SFT reference')
        checks['chosen_sft_same_retained_initialization_and_reference'] = True
        checkpoint_before = snapshot(resumed / 'checkpoints')
        preserved = {name: file_sha256(resumed / name) for name in ('protocol.json', 'curve.jsonl', 'latest.json')}
        original_curve = (resumed / 'curve.jsonl').read_bytes()
        require(read_json(owner_path) == owner, 'Validation ownership marker changed')
        removed = []
        for name in ('adapters.safetensors', 'adapter_config.json', 'report.json'):
            path = resumed / name
            require(path.is_file() and not path.is_symlink() and path.parent == resumed
                    and path.resolve().is_relative_to(output), 'Refusing deletion outside owned resumed root exports')
            removed.append({'path': str(path.relative_to(output)), 'sha256': file_sha256(path)})
            path.unlink()
        run('05-recover-final-exports-zero-updates', resumed, resume=True)
        recovered = read_json(resumed / 'report.json')
        initial_policy_checks(recovered)
        verify_adapter(resumed, read_json(root / config['model_source']))
        require(recovered['adapter_sha256'] == full_report['adapter_sha256'], 'Finalization recovery changed selected final weights')
        require(recovered['training_curve'] == resumed_report['training_curve']
                and recovered['training_policy_response_forwards'] == 16,
                'Finalization recovery repeated or changed optimizer updates')
        require(snapshot(resumed / 'checkpoints') == checkpoint_before
                and {name: file_sha256(resumed / name) for name in preserved} == preserved
                and (resumed / 'curve.jsonl').read_bytes() == original_curve,
                'Finalization recovery rewrote checkpoints, cursor, protocol or training curve')
        restored_event = recovered['resume_events'][-1]
        require(restored_event['restored_step'] == 4 and restored_event['optimizer_state_restored'] is True
                and restored_event['rng_state_restored'] is True and restored_event['probe_loss_error'] <= 1e-5,
                'Finalization recovery did not verify model/optimizer/RNG restoration')
        require(snapshot(cache_dir) == reference_before, 'Finalization recovery modified reference values')
        evidence['removed_only_owned_root_exports'] = removed
        checks['finalization_recovers_same_weights_zero_extra_updates'] = True
        intact_before = snapshot(resumed)
        run('06-intact-completed-noop', resumed, resume=True)
        require(snapshot(resumed) == intact_before, 'Intact completed resume modified artifact bytes')
        checks['intact_resume_preserves_all_artifact_sha256'] = True
        wrong_config = output / 'wrong_seed_config.json'
        write_json(wrong_config, {**config, 'seed': 7})
        run('07-wrong-seed-refusal', resumed, config_file=wrong_config, resume=True,
            expected_error='Resume refused: posttraining protocol changed')
        require(snapshot(resumed) == intact_before and snapshot(cache_dir) == reference_before,
                'Wrong-seed refusal modified trained artifacts or reference cache')
        checks['wrong_seed_refused_without_mutation'] = True
        cache_path = cache_dir / next(iter(reference_before))
        require(cache_path.resolve().is_relative_to(output) and cache_path.stat().st_nlink == 1,
                'Refusing a negative test on any shared or externally linked reference cache')
        original_cache_bytes = cache_path.read_bytes()
        bad_output = output / 'negative_coherent_false_reference'
        try:
            false_cache = read_json(cache_path)
            false_cache['entries'][0]['chosen_logp'] -= 1.
            false_cache['entries_sha256'] = fingerprint(false_cache['entries'])
            write_json(cache_path, false_cache)
            evidence['negative_coherent_false_reference_sha256'] = file_sha256(cache_path)
            run('08-coherent-false-reference-refusal', bad_output,
                expected_error='Initial policy/reference mismatch')
            require(not (bad_output / 'checkpoints').exists() and not (bad_output / 'curve.jsonl').exists()
                    and not (bad_output / 'latest.json').exists() and not (bad_output / 'adapters.safetensors').exists(),
                    'False reference reached an optimizer checkpoint or update journal')
        finally:
            cache_path.write_bytes(original_cache_bytes)
        require(snapshot(cache_dir) == reference_before, 'Owned reference cache was not restored byte-exactly')
        checks['coherent_false_reference_refused_before_first_update'] = True
        checks['reference_cache_restored_byte_exactly'] = True
        assert_source_unchanged()
        require(file_sha256(source_data) == manifest['source_data_sha256']
                and file_sha256(source_training) == SOURCE_TRAINING_SHA256,
                'Implementation preflight modified protected source training inputs')
        checks['retained_source_files_unchanged'] = True
        evidence.update({'complete': True, 'optimizer_steps_per_positive_run': 4,
                         'dpo_adapter_sha256': full_report['adapter_sha256'],
                         'resumed_dpo_adapter_sha256': resumed_report['adapter_sha256'],
                         'recovered_dpo_adapter_sha256': recovered['adapter_sha256'],
                         'chosen_sft_adapter_sha256': sft_report['adapter_sha256'],
                         'dpo_training_response_forwards': 16, 'chosen_sft_training_response_forwards': 8,
                         'dpo_comparable_curve': comparable_curve(full_report),
                         'initial_metrics': {'dpo': full_report['initial_metrics'], 'chosen_sft': sft_report['initial_metrics']},
                         'reference_cache_files_sha256': reference_before,
                         'resumed_artifact_files_sha256': intact_before,
                         'limitations': ['Known-gold/injected-bug pairs test implementation only and were not sampled from the policy.',
                                         'The two fixtures may share a source task; they are not two independent evaluation problems.',
                                         'Four updates for both objectives is a mechanics smoke test, not a matched-compute quality comparison.',
                                         'No repair benchmark or held-out generation is run by this validation.']})
    except Exception as error:
        evidence['failure'] = {'type': type(error).__name__, 'message': str(error)[:600]}
        evidence['evidence_sha256'] = fingerprint(evidence)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(report_path, evidence)
        raise
    evidence['evidence_sha256'] = fingerprint(evidence)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, evidence)
    print(json.dumps({'complete': True, 'scope': evidence['scope'], 'checks': checks,
                      'report': str(report_path)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
