"""Run a real four-update parity, finalization-recovery and refusal validation.

Run when no other MLX training job is active. All mutations are confined to the
fresh validation directory, and only its v2 root export files are removed.
Neither trainer implementation nor shared training data/config is modified.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256, fingerprint, text_sha256


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def snapshot(folder):
    paths = sorted(folder.rglob('*'))
    if any(path.is_symlink() for path in paths):
        raise ValueError('Refusing symlinks in validation artifacts')
    return {str(path.relative_to(folder)): file_sha256(path) for path in paths if path.is_file()}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def training_source_parity(root):
    paths = [root / 'scripts' / name for name in ('train_edit_sft.py', 'train_edit_sft_v2.py')]
    sources = [path.read_text() for path in paths]
    blocks = {}
    for name, start, end in (
        ('model_encoding_optimizer_and_restore', '    import mlx.core as mx\n', '    current_checkpoint ='),
        ('final_metrics_export_and_reload', '    complete = len(history) == len(plan)\n',
         "    write_json(args.output / 'report.json', report)\n"),
    ):
        segments = [source[source.index(start):source.index(end, source.index(start))] for source in sources]
        require(segments[0] == segments[1], 'Training implementation parity failed: ' + name)
        blocks[name] = text_sha256(segments[0])
    for name, node_type, predicate in (
        ('optimizer_loop', ast.For, lambda node: ast.unparse(node.target) == 'index'
         and ast.unparse(node.iter) == 'range(start_step, len(plan))'),
        ('checkpoint_writer', ast.FunctionDef, lambda node: node.name == 'save_checkpoint'),
    ):
        segments = []
        for source in sources:
            nodes = [node for node in ast.walk(ast.parse(source)) if isinstance(node, node_type) and predicate(node)]
            require(len(nodes) == 1, 'Expected one source block: ' + name)
            segments.append(ast.get_source_segment(source, nodes[0]))
        require(segments[0] == segments[1], 'Training implementation parity failed: ' + name)
        blocks[name] = text_sha256(segments[0])
    return {'trainer_sha256': {str(path.relative_to(root)): file_sha256(path) for path in paths},
            'byte_identical_block_sha256': blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/finalization_validation'))
    parser.add_argument('--report', type=Path, default=Path('reports/edit_sft/finalization_validation.json'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    report_path = (root / args.report).resolve() if not args.report.is_absolute() else args.report.resolve()
    if not output.is_relative_to(root / 'outputs') or output == root / 'outputs':
        parser.error('--output must be a dedicated directory inside this project outputs/')
    if output.exists() and any(output.iterdir()):
        parser.error('Validation output is nonempty; choose a new directory')
    if report_path.exists():
        parser.error('Validation report already exists; choose a new --report')
    source_parity = training_source_parity(root)
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(root / 'configs/edit_sft_v1_module_42.json')
    config.update({'purpose': 'four-update old-v2 trainer parity and interrupted finalization validation',
                   'seed': 42, 'epochs': 1, 'max_optimizer_steps': 4, 'warmup_steps': 1,
                   'checkpoint_every_steps': 2, 'report_every_steps': 2})
    require(config['data_dir'] == 'data/edit_sft_v1/module', 'Validation requires the frozen original87 module examples')
    data_file = root / config['data_dir'] / 'train.jsonl'
    require(len(data_file.read_text().splitlines()) == 87, 'Validation requires exactly87 examples')
    config_path = output / 'config.json'
    write_json(config_path, config)
    ownership = {'purpose': 'owned finalization validation artifacts only',
                 'validation_script_sha256': file_sha256(Path(__file__)),
                 'config_sha256': file_sha256(config_path), 'source_parity': source_parity}
    write_json(output / 'ownership.json', ownership)
    old_output, new_output = output / 'old', output / 'v2'
    events = []

    def run(label, script, destination, *, config_file=config_path, resume=False, expect_refusal=False):
        command = [sys.executable, str(root / 'scripts' / script), '--config', str(config_file),
                   '--output', str(destination)]
        if resume:
            command.append('--resume')
        print(label + ': ' + script, flush=True)
        started = time.monotonic()
        result = subprocess.run(command, cwd=root, env={**os.environ, 'HF_HUB_OFFLINE': '1'},
                                capture_output=True, text=True, timeout=900)
        stdout, stderr = output / (label + '.stdout.log'), output / (label + '.stderr.log')
        stdout.write_text(result.stdout)
        stderr.write_text(result.stderr)
        event = {'stage': label, 'script': script, 'returncode': result.returncode,
                 'seconds': round(time.monotonic() - started, 3),
                 'stdout_sha256': file_sha256(stdout), 'stderr_sha256': file_sha256(stderr)}
        events.append(event)
        if expect_refusal:
            require(result.returncode != 0 and 'Resume refused: training protocol changed' in result.stderr,
                    'Changed-seed resume was not refused for its changed protocol')
        else:
            require(result.returncode == 0, label + ' failed; inspect ' + str(stderr))
        return result

    run('01-old-train', 'train_edit_sft.py', old_output)
    run('02-v2-train', 'train_edit_sft_v2.py', new_output)
    old_report, new_report = (read_json(folder / 'report.json') for folder in (old_output, new_output))
    require(old_report['complete'] and new_report['complete'], 'Both four-update runs must complete')
    require(old_report['completed_steps'] == new_report['completed_steps'] == 4, 'Unexpected optimizer budget')
    require(old_report['adapter_sha256'] == new_report['adapter_sha256'], 'Old and v2 final adapter bytes differ')
    losses = [[row['train_loss'] for row in report['training_curve']] for report in (old_report, new_report)]
    require(losses[0] == losses[1], 'Old and v2 per-step losses differ')
    for key in ('training_curve',):
        for old_row, new_row in zip(old_report[key], new_report[key]):
            for field in ('step', 'epoch', 'example_ids', 'examples', 'learning_rate', 'completion_tokens',
                          'actual_completion_tokens', 'supervision_weight_sum', 'gradient_l2_norm_before_clip'):
                require(old_row[field] == new_row[field], 'Training parity differs for ' + field)
    old_protocol = {key: value for key, value in old_report['protocol'].items() if key != 'implementation_sha256'}
    new_protocol = {key: value for key, value in new_report['protocol'].items() if key != 'implementation_sha256'}
    require(old_protocol == new_protocol, 'Data, optimizer, schedule, targets or model protocol changed')
    shared_implementations = []
    for report in (old_report, new_report):
        shared_implementations.append({name: sha for name, sha in report['protocol']['implementation_sha256'].items()
                                       if name not in ('scripts/train_edit_sft.py', 'scripts/train_edit_sft_v2.py')})
    require(shared_implementations[0] == shared_implementations[1], 'Shared training helper implementation changed')
    expected_adapter_sha = new_report['adapter_sha256']
    original_curve = (new_output / 'curve.jsonl').read_bytes()
    checkpoint_before = snapshot(new_output / 'checkpoints')
    latest_before = file_sha256(new_output / 'latest.json')
    removed = []
    require(read_json(output / 'ownership.json') == ownership, 'Validation ownership changed')
    for name in ('adapters.safetensors', 'adapter_config.json', 'report.json'):
        path = new_output / name
        require(path.is_file() and not path.is_symlink() and path.parent == new_output,
                'Refusing removal outside the owned v2 root files')
        removed.append({'path': str(path.relative_to(output)), 'sha256_before_removal': file_sha256(path)})
        path.unlink()
    recovered_process = run('03-v2-recover-finalization', 'train_edit_sft_v2.py', new_output, resume=True)
    recovered = read_json(new_output / 'report.json')
    require('zero optimizer updates' in recovered_process.stdout, 'Recovery did not identify its zero-update path')
    require(recovered['complete'] and recovered['completed_steps'] == recovered['planned_steps'] == 4,
            'Recovery changed the completed update count')
    require(recovered['adapter_sha256'] == expected_adapter_sha == file_sha256(new_output / 'adapters.safetensors'),
            'Recovery failed to reproduce final adapter bytes')
    require([row['train_loss'] for row in recovered['training_curve']] == losses[1], 'Recovery changed step losses')
    require((new_output / 'curve.jsonl').read_bytes() == original_curve, 'Recovery changed the training journal')
    require(snapshot(new_output / 'checkpoints') == checkpoint_before, 'Recovery rewrote optimizer checkpoints')
    require(file_sha256(new_output / 'latest.json') == latest_before, 'Recovery advanced latest checkpoint')
    event = recovered['resume_events'][-1]
    require(event['restored_step'] == 4 and event['optimizer_state_restored'] is True
            and event['rng_state_restored'] is True and event['probe_loss_error'] <= 1e-5,
            'Final checkpoint model/optimizer/RNG restoration was not verified')
    intact_before = snapshot(new_output)
    run('04-v2-intact-noop', 'train_edit_sft_v2.py', new_output, resume=True)
    require(snapshot(new_output) == intact_before, 'Intact completed resume changed artifact bytes')
    wrong_config = {**config, 'seed': 7}
    wrong_path = output / 'config_wrong_seed.json'
    write_json(wrong_path, wrong_config)
    run('05-v2-wrong-seed-refusal', 'train_edit_sft_v2.py', new_output,
        config_file=wrong_path, resume=True, expect_refusal=True)
    require(snapshot(new_output) == intact_before, 'Refused resume modified training artifacts')
    report = {'schema_version': 1, 'complete': True, 'source_parity': source_parity,
              'config_sha256': file_sha256(config_path), 'training_data_sha256': file_sha256(data_file),
              'base_model_files_sha256': old_report['protocol']['model_files_sha256'],
              'old_protocol_sha256': old_report['protocol_sha256'], 'v2_protocol_sha256': new_report['protocol_sha256'],
              'optimizer_steps_per_run': 4, 'training_examples': 87,
              'step_losses_old': losses[0], 'step_losses_v2': losses[1],
              'old_adapter_sha256': old_report['adapter_sha256'], 'v2_adapter_sha256': expected_adapter_sha,
              'recovered_adapter_sha256': recovered['adapter_sha256'],
              'removed_only_owned_files': removed, 'resume_event': event,
              'checks': {'byte_identical_training_blocks': True, 'identical_adapter_bytes': True,
                         'identical_step_losses': True, 'identical_model_data_schedule_target_protocol': True,
                         'zero_extra_recovery_updates': True, 'checkpoints_and_curve_unchanged': True,
                         'intact_resume_preserves_all_file_sha256': True, 'wrong_seed_resume_refused': True,
                         'refusal_preserves_all_file_sha256': True},
              'v2_artifact_files_sha256': intact_before, 'events': events,
              'limitations': ['This validates real four-update training and finalization recovery, not repair quality.',
                              'The historical trainer and current experiment protocols remain unchanged.']}
    report['evidence_sha256'] = fingerprint(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    print(json.dumps({'complete': True, 'adapter_sha256': expected_adapter_sha,
                      'checks': report['checks'], 'report': str(report_path)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
