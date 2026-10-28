"""Maintain fixed-budget SFT with recoverable finalization and no-op completed resume."""

import argparse
import gc
import importlib.metadata
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, file_sha256, fingerprint
from codealign.training_data import encode_completion, format_completion, learning_rate_at, training_plan
from codealign.repair_focus import focus_mask
from codealign.repair_weighting import repair_weights
from codealign.source_format import normalize_source


def read_jsonl(path):
    return list(map(json.loads, path.read_text().splitlines()))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


FINAL_ARTIFACT_FILES = ('adapters.safetensors', 'adapter_config.json', 'report.json')


def finalization_receipt(output, latest, protocol_hash):
    return {'schema_version': 1, 'protocol_sha256': protocol_hash,
            'checkpoint': latest['checkpoint'], 'checkpoint_metadata_sha256': latest['metadata_sha256'],
            'files_sha256': {name: file_sha256(output / name) for name in FINAL_ARTIFACT_FILES}}


def final_artifacts_valid(output, checkpoint, latest, state, protocol, protocol_hash, planned_steps):
    """Verify delivered files without loading Metal or repeating optimizer work.

    A missing/stale receipt or regular file requests recovery from the verified
    final checkpoint. Symlinks and non-file collisions are refused before export.
    """
    for name in (*FINAL_ARTIFACT_FILES, 'finalization.json'):
        path = output / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise RuntimeError('Refusing unsafe final-artifact path: ' + str(path))
    try:
        receipt = json.loads((output / 'finalization.json').read_text())
        expected = finalization_receipt(output, latest, protocol_hash)
        if (receipt != expected or state['protocol_sha256'] != protocol_hash
                or state['step'] != planned_steps
                or file_sha256(checkpoint / 'checkpoint.json') != latest['metadata_sha256']):
            return False
        for name in ('adapters.safetensors', 'adapter_config.json'):
            if (expected['files_sha256'][name] != state['files_sha256'][name]
                    or file_sha256(checkpoint / name) != state['files_sha256'][name]):
                return False
        report = json.loads((output / 'report.json').read_text())
        if (report['protocol_sha256'] != protocol_hash or report['protocol'] != protocol
                or report['complete'] is not True
                or report['completed_steps'] != planned_steps or report['planned_steps'] != planned_steps
                or report['training_curve'] != state['history']
                or report['validation_loss_curve'] != state['validations']
                or report['initial_metrics'] != state['initial_metrics']
                or report['adapter_sha256'] != expected['files_sha256']['adapters.safetensors']
                or report['adapter_bytes'] != (output / 'adapters.safetensors').stat().st_size):
            return False
        final_metrics = report['final_metrics']
        if (set(final_metrics) != {'train_loss', 'dev_loss'}
                or not all(math.isfinite(value) for value in final_metrics.values())
                or not math.isfinite(report['final_reload_probe_loss_error'])
                or not 0 <= report['final_reload_probe_loss_error'] <= 1e-5):
            return False
        return True
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/sft_v1.json'))
    parser.add_argument('--output', type=Path, default=Path('adapters/sft_v1'))
    parser.add_argument('--report', type=Path, help='Optional publication copy; the local output report is always saved')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-steps', type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config['micro_batch_size'] != 1 or config['optimizer'] != 'AdamW' or config['lora_parameters']['dropout'] != 0:
        raise ValueError('This first trainer supports microbatch=1, AdamW and dropout=0')
    if args.max_new_steps is not None and args.max_new_steps < 1:
        parser.error('--max-new-steps must be positive')
    source = json.loads(Path(config['model_source']).read_text())
    model_path, data, dev = map(Path, (source['local_dir'], config['data_dir'], config['dev_dir']))
    manifest, dev_manifest = (json.loads((path / 'manifest.json').read_text()) for path in (data, dev))
    for path, expected in ((data / 'train.jsonl', manifest['file_sha256']['train.jsonl']),
                           (dev / 'valid.jsonl', dev_manifest['file_sha256']['valid.jsonl'])):
        if file_sha256(path) != expected:
            raise RuntimeError('Training or development data fingerprint mismatch')
    baseline = json.loads(Path(config['baseline_report']).read_text())
    if baseline['protocol']['dataset_sha256'] != dev_manifest['file_sha256']['valid.jsonl']:
        raise RuntimeError('Development tasks differ from the frozen baseline')
    model_files = {path.name: file_sha256(path) for path in sorted(model_path.glob('*.json'))}
    model_files[source['weight_file']] = file_sha256(model_path / source['weight_file'])
    if model_files[source['weight_file']] != source['weight_sha256']:
        raise RuntimeError('Base model checksum mismatch')
    rows, dev_rows = read_jsonl(data / 'train.jsonl'), read_jsonl(dev / 'valid.jsonl')
    completion_format = config.get('completion_format', 'raw_python')
    repair_weight = config.get('repair_token_weight', 1)
    source_layout = config.get('source_layout', 'verbatim')
    response_mode = config['response_mode']
    if response_mode not in ('module', 'exact_edit') or repair_weight != 1:
        raise ValueError('This controlled trainer requires module/exact_edit and uniform loss')
    bodies = [normalize_source(row['completion'], source_layout) if response_mode == 'module' else row['completion'] for row in rows]
    formatted = [format_completion(body, completion_format) if response_mode == 'module' else body for body in bodies]
    if len({row['example_id'] for row in rows}) != len(rows):
        raise RuntimeError('Duplicate training example IDs')
    assert_disjoint(dev_rows, rows)
    source_train_path = Path('data/mbpp_source/train.jsonl')
    if file_sha256(source_train_path) != manifest['source_training_sha256']:
        raise RuntimeError('Source training partition changed')
    source_train = {row['task_id']: row for row in read_jsonl(source_train_path)}
    for row in rows:
        original = source_train[row['task_id']]
        if row['source_record_hash'] != original['record_hash'] or row['group_id'] != original['group_id']:
            raise RuntimeError('Training example provenance mismatch')
    plan = training_plan(len(rows), config['epochs'], config['gradient_accumulation_steps'], config['seed'],
                         config.get('max_optimizer_steps'))
    protocol = {
        'config': config, 'model_source': source, 'model_files_sha256': model_files,
        'training_manifest_sha256': file_sha256(data / 'manifest.json'),
        'training_data_sha256': manifest['file_sha256']['train.jsonl'],
        'development_data_sha256': dev_manifest['file_sha256']['valid.jsonl'],
        'baseline_protocol_sha256': baseline['protocol_sha256'],
        'plan_sha256': fingerprint(plan), 'optimizer_steps': len(plan),
        'effective_completion_format': completion_format,
        'formatted_training_targets_sha256': fingerprint([
            {'example_id': row['example_id'], 'completion': target} for row, target in zip(rows, formatted)]),
        'development_loss_completion_format': completion_format if response_mode == 'module' else 'exact_edit_json',
        'repair_token_weight': repair_weight,
        'source_layout': source_layout,
        'implementation_sha256': {name: file_sha256(name) for name in (
            'scripts/train_edit_sft_v2.py', 'codealign/exact_edit.py', 'codealign/sft.py', 'codealign/training_data.py', 'codealign/objectives.py',
            'codealign/repair_focus.py', 'codealign/repair_weighting.py', 'codealign/source_format.py')},
        'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')},
    }
    protocol_hash = fingerprint(protocol)
    state = None
    if args.resume:
        if json.loads((args.output / 'protocol.json').read_text()) != {'sha256': protocol_hash, 'protocol': protocol}:
            raise RuntimeError('Resume refused: training protocol changed')
        latest = json.loads((args.output / 'latest.json').read_text())
        checkpoint = args.output / latest['checkpoint']
        if file_sha256(checkpoint / 'checkpoint.json') != latest['metadata_sha256']:
            raise RuntimeError('Checkpoint metadata checksum mismatch')
        state = json.loads((checkpoint / 'checkpoint.json').read_text())
        if state['protocol_sha256'] != protocol_hash:
            raise RuntimeError('Checkpoint protocol mismatch')
        for name, expected in state['files_sha256'].items():
            if file_sha256(checkpoint / name) != expected:
                raise RuntimeError('Checkpoint file checksum mismatch')
        if state['step'] == len(plan):
            if [row['step'] for row in state['history']] != list(range(1, len(plan) + 1)):
                raise RuntimeError('Final checkpoint history is incomplete')
            if final_artifacts_valid(args.output, checkpoint, latest, state, protocol, protocol_hash, len(plan)):
                print('Training and finalization already complete; no files or updates repeated.', flush=True)
                return
            print('Final checkpoint is complete; recovering final artifacts with zero optimizer updates.', flush=True)
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise RuntimeError('Output is nonempty; use --resume or a new directory')
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / 'protocol.json', {'sha256': protocol_hash, 'protocol': protocol})

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from codealign.sft import accumulate_gradients, completion_loss, restore_training_state, save_training_state

    if not mx.metal.is_available():
        raise RuntimeError('Metal unavailable')
    mx.set_memory_limit(config['memory_limit_gib'] * 1024 ** 3)
    mx.set_cache_limit(256 * 1024 ** 2)
    mx.random.seed(config['seed'])
    os.environ['HF_HUB_OFFLINE'] = '1'
    model, tokenizer = load(str(model_path), tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    encoded = [encode_completion(tokenizer, row['prompt'], target, config['max_seq_length'])
               for row, target in zip(rows, formatted)]
    if repair_weight != 1:
        for row, example, body in zip(rows, encoded, bodies):
            prefix, suffix = ('```python\n', '\n```') if completion_format == 'python_fence' else ('', '')
            focused = focus_mask(tokenizer, row['prompt'], body, row['mutation']['code'],
                                 example, prefix, suffix)
            example['weights'] = repair_weights(example['mask'], focused, repair_weight)
    raw_encoded = encoded if completion_format == 'raw_python' else [
        encode_completion(tokenizer, row['prompt'], body, config['max_seq_length']) for row, body in zip(rows, bodies)]
    original_encoded = raw_encoded if source_layout == 'verbatim' else [
        encode_completion(tokenizer, row['prompt'], row['completion'], config['max_seq_length']) for row in rows]
    encoded_dev = [encode_completion(tokenizer, row['prompt'], row['completion'], config['max_seq_length']) for row in dev_rows]
    model.freeze()
    linear_to_lora_layers(model, config['num_layers'], config['lora_parameters'])
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if not trainable or any('.lora_' not in name for name in trainable):
        raise RuntimeError('Unexpected trainable base-model parameters')
    mx.eval(model.parameters())
    parameter_count = sum(value.size for value in trainable.values())
    del trainable
    optimizer = optim.AdamW(learning_rate=config['learning_rate'], weight_decay=config['weight_decay'])
    optimizer.init(model.trainable_parameters())
    mx.eval(optimizer.state)
    adapter_config = {'model': str(model_path), 'fine_tune_type': 'lora', 'num_layers': config['num_layers'],
                      'lora_parameters': config['lora_parameters']}

    def mean_loss(examples):
        model.eval()
        numerator, denominator = 0.0, 0
        for example in examples:
            count = sum(example.get('weights', example['mask']))
            numerator += completion_loss(model, example).item() * count
            denominator += count
        return numerator / denominator

    history, validations, resume_events = [], [], []
    if state is None:
        initial_metrics = {'train_loss': mean_loss(encoded), 'dev_loss': mean_loss(encoded_dev)}
        if not all(math.isfinite(value) for value in initial_metrics.values()):
            raise RuntimeError('Initial loss is nonfinite')
        validations.append({'step': 0, 'dev_loss': initial_metrics['dev_loss']})
        start_step = 0
        print(f"Initial train loss {initial_metrics['train_loss']:.6f}; dev loss {initial_metrics['dev_loss']:.6f}", flush=True)
    else:
        weights = mx.load(str(checkpoint / 'adapters.safetensors'))
        if weights.keys() != dict(tree_flatten(model.trainable_parameters())).keys():
            raise RuntimeError('Checkpoint LoRA structure mismatch')
        model.load_weights(list(weights.items()), strict=False)
        restore_training_state(checkpoint / 'training_state.npz', optimizer)
        start_step = state['step']
        if optimizer.step.item() != start_step:
            raise RuntimeError('Optimizer step differs from checkpoint progress')
        model.eval()
        error = abs(completion_loss(model, encoded[0]).item() - state['probe_loss'])
        if error > 1e-5:
            raise RuntimeError('Checkpoint does not reproduce the saved probe loss')
        history, validations = state['history'], state['validations']
        initial_metrics = state['initial_metrics']
        resume_events = state['resume_events'] + [{'restored_step': start_step, 'probe_loss_error': error,
                                                   'optimizer_state_restored': True, 'rng_state_restored': True}]
        print(f'Resumed optimizer/data cursor at step {start_step}; probe error {error}', flush=True)
    curve_path = args.output / 'curve.jsonl'
    expected_curve = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in history)
    if curve_path.exists() and curve_path.read_text() != expected_curve:
        curve_path.replace(args.output / f'curve-before-resume-{time.time_ns()}.jsonl')
    curve_path.write_text(expected_curve)
    grad_fn = nn.value_and_grad(model, completion_loss)
    current_checkpoint = checkpoint if state is not None else None

    def save_checkpoint(step):
        nonlocal current_checkpoint
        model.eval()
        probe = completion_loss(model, encoded[0]).item()
        dev_loss = mean_loss(encoded_dev)
        if not math.isfinite(probe) or not math.isfinite(dev_loss):
            raise RuntimeError('Checkpoint evaluation is nonfinite')
        validations.append({'step': step, 'dev_loss': dev_loss})
        folder = args.output / 'checkpoints' / f'step-{step:05d}'
        pending = folder.with_name(folder.name + '.pending')
        pending.mkdir(parents=True, exist_ok=False)
        mx.save_safetensors(str(pending / 'adapters.safetensors'), dict(tree_flatten(model.trainable_parameters())))
        write_json(pending / 'adapter_config.json', adapter_config)
        save_training_state(pending / 'training_state.npz', optimizer)
        metadata = {
            'protocol_sha256': protocol_hash, 'step': step, 'probe_loss': probe,
            'history': history, 'validations': validations, 'initial_metrics': initial_metrics,
            'resume_events': resume_events,
            'files_sha256': {name: file_sha256(pending / name) for name in (
                'adapters.safetensors', 'adapter_config.json', 'training_state.npz')},
        }
        write_json(pending / 'checkpoint.json', metadata)
        pending.replace(folder)
        latest_path = args.output / 'latest.pending.json'
        write_json(latest_path, {'checkpoint': str(folder.relative_to(args.output)),
                                 'metadata_sha256': file_sha256(folder / 'checkpoint.json')})
        latest_path.replace(args.output / 'latest.json')
        current_checkpoint = folder
        print(f'Checkpoint {step}/{len(plan)}; dev loss {dev_loss:.6f}', flush=True)

    print(f'{len(rows)} examples / {manifest["accepted_tasks"]} tasks; {len(plan)} optimizer steps; {parameter_count} trainable parameters', flush=True)
    for index in range(start_step, len(plan)):
        model.train()
        started = time.monotonic()
        batch = [encoded[i] for i in plan[index]['indices']]
        rate = learning_rate_at(index, len(plan), config['warmup_steps'], config['learning_rate'], config['end_learning_rate_ratio'])
        optimizer.learning_rate = rate
        loss, grads, weight_sum = accumulate_gradients(model, batch, grad_fn)
        grads, norm = optim.clip_grad_norm(grads, config['max_gradient_norm'])
        mx.eval(loss, norm, grads)
        loss_value, norm_value = loss.item(), norm.item()
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            raise RuntimeError('Nonfinite loss or gradients; refusing optimizer update')
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        row = {
            'step': index + 1, 'epoch': plan[index]['epoch'], 'train_loss': loss_value,
            'learning_rate': rate, 'gradient_l2_norm_before_clip': norm_value,
            'completion_tokens': sum(sum(example['mask']) for example in batch), 'examples': len(batch),
            'actual_completion_tokens': sum(sum(example['mask']) for example in batch),
            'supervision_weight_sum': weight_sum,
            'example_ids': [rows[i]['example_id'] for i in plan[index]['indices']],
            'step_seconds': round(time.monotonic() - started, 4),
            'peak_mlx_memory_bytes': mx.get_peak_memory(),
        }
        history.append(row)
        with curve_path.open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        step = index + 1
        stopping = args.max_new_steps is not None and step - start_step >= args.max_new_steps
        if step % config['report_every_steps'] == 0 or stopping:
            print(f'Step {step}/{len(plan)} epoch {row["epoch"]}: loss {loss_value:.6f}, lr {rate:.8f}, {row["step_seconds"]:.3f}s', flush=True)
        if step % config['checkpoint_every_steps'] == 0 or step == len(plan) or stopping:
            save_checkpoint(step)
        del grads, loss, norm
        mx.clear_cache()
        if stopping:
            break
    complete = len(history) == len(plan)
    final_metrics = {'train_loss': mean_loss(encoded), 'dev_loss': mean_loss(encoded_dev)} if complete else None
    report = {
        'schema_version': 1, 'purpose': config['purpose'], 'protocol_sha256': protocol_hash, 'protocol': protocol,
        'complete': complete, 'completed_steps': len(history), 'planned_steps': len(plan),
        'training_examples': len(rows), 'unique_training_tasks': manifest['accepted_tasks'],
        'trainable_lora_parameters': parameter_count, 'initial_metrics': initial_metrics, 'final_metrics': final_metrics,
        'total_examples_seen': sum(row['examples'] for row in history),
        'epoch_example_exposures': {epoch: sum(row['examples'] for row in history if row['epoch'] == epoch)
                                   for epoch in sorted({row['epoch'] for row in history})},
        'total_completion_tokens': sum(row['completion_tokens'] for row in history),
        'total_actual_completion_tokens': sum(row['actual_completion_tokens'] for row in history),
        'total_supervision_weight': sum(row['supervision_weight_sum'] for row in history),
        'maximum_sequence_tokens': max(len(example['tokens']) for example in encoded + encoded_dev),
        'truncated_examples': 0, 'gradient_weighting': 'supervision-weight-sum across microbatches',
        'repair_token_weight': repair_weight,
        'source_layout': source_layout,
        'loss_note': 'Uniform completion-only CE; development targets use the same output contract as training',
        'training_completion_format': completion_format,
        'development_loss_completion_format': completion_format if response_mode == 'module' else 'exact_edit_json',
        'raw_completion_tokens_per_epoch': sum(sum(example['mask']) for example in raw_encoded),
        'original_reference_completion_tokens_per_epoch': sum(sum(example['mask']) for example in original_encoded),
        'formatted_completion_tokens_per_epoch': sum(sum(example['mask']) for example in encoded),
        'training_step_seconds': round(sum(row['step_seconds'] for row in history), 4),
        'peak_mlx_memory_bytes': max(row['peak_mlx_memory_bytes'] for row in history),
        'resume_events': resume_events, 'validation_loss_curve': validations, 'training_curve': history,
        'checkpoint_selection': config['checkpoint_selection'],
        'quality_claim': 'Loss changes are diagnostic; compare independently generated repairs with the frozen development baseline.',
    }
    if complete:
        for name in ('adapters.safetensors', 'adapter_config.json'):
            shutil.copy2(current_checkpoint / name, args.output / name)
        expected = completion_loss(model, encoded[0]).item()
        del grad_fn, optimizer, model
        gc.collect()
        mx.clear_cache()
        reloaded, _ = load(str(model_path), adapter_path=str(args.output),
                           tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
        reloaded.eval()
        reload_error = abs(completion_loss(reloaded, encoded[0]).item() - expected)
        if reload_error > 1e-5:
            raise RuntimeError('Final adapter failed reload verification')
        report.update({'adapter_sha256': file_sha256(args.output / 'adapters.safetensors'),
                       'adapter_bytes': (args.output / 'adapters.safetensors').stat().st_size,
                       'final_reload_probe_loss_error': reload_error})
        if args.report is not None:
            write_json(args.report, report)
    write_json(args.output / 'report.json', report)
    if complete:
        latest = json.loads((args.output / 'latest.json').read_text())
        write_json(args.output / 'finalization.json', finalization_receipt(args.output, latest, protocol_hash))
        checkpoint_state = json.loads((current_checkpoint / 'checkpoint.json').read_text())
        if not final_artifacts_valid(args.output, current_checkpoint, latest, checkpoint_state,
                                     protocol, protocol_hash, len(plan)):
            raise RuntimeError('Final artifact receipt failed verification')
    print(json.dumps({key: report[key] for key in ('complete', 'completed_steps', 'initial_metrics', 'final_metrics')}), flush=True)


if __name__ == '__main__':
    main()
