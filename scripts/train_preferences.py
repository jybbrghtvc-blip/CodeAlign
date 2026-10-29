"""Train matched DPO/chosen-SFT from one retained SFT, with immutable references.

This trainer never reads evaluation data or executes dataset Python. All final
checkpoints use a fixed budget; diagnostics cannot select an intermediate step.
"""

import argparse
import gc
import importlib.metadata
import json
import math
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256, fingerprint, text_sha256
from codealign.posttraining import (RETAINED_SFT_SHA256, accumulate_objective, bind_reference, chosen_loss,
                                    fixed_pair_plan, initial_alignment, objective_usage, pair_metrics, preference_loss,
                                    reference_entries, validate_pairs, validate_reference_cache, verify_lora_initialization)
from codealign.sft_artifacts import verify_adapter
from codealign.training_data import encode_completion, learning_rate_at


SOURCE_TRAINING_SHA256 = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'
IMPLEMENTATIONS = ('scripts/train_preferences.py', 'codealign/posttraining.py', 'codealign/objectives.py',
                   'codealign/sft.py', 'codealign/training_data.py', 'codealign/sft_artifacts.py', 'codealign/evaluation.py')
ROOT_FILES = ('adapters.safetensors', 'adapter_config.json', 'report.json')
CHECKPOINT_FILES = {'adapters.safetensors', 'adapter_config.json', 'training_state.npz'}


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def write_immutable_json(path, value):
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    try:
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        os.link(pending, path)  # Exclusive publish: an existing immutable cache is never replaced.
    finally:
        pending.unlink(missing_ok=True)


def ensure_regular(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('Refusing unsafe artifact file: ' + str(path))


def validate_history(history, plan, pairs, config):
    for index, row in enumerate(history):
        batch = [pairs[i] for i in plan[index]['indices']]
        expected = {'step': index + 1, 'epoch': plan[index]['epoch'],
                    'example_epochs': plan[index]['example_epochs'],
                    'pair_ids': [pair['pair_id'] for pair in batch],
                    'example_ids': [pair['example_id'] for pair in batch],
                    'learning_rate': learning_rate_at(index, len(plan), config['warmup_steps'],
                                                      config['learning_rate'], config['end_learning_rate_ratio']),
                    'normalization_denominator': len(batch) if config['objective'] == 'dpo'
                    else sum(sum(pair['chosen']['mask']) for pair in batch),
                    **objective_usage(batch, config['objective'])}
        if any(row.get(name) != value for name, value in expected.items()):
            raise ValueError('Checkpoint history differs from the fixed data/optimizer plan')
        if any(not math.isfinite(row[name]) or row[name] < 0 for name in
               ('train_loss', 'gradient_l2_norm_before_clip', 'step_seconds', 'peak_mlx_memory_bytes')):
            raise ValueError('Checkpoint history contains invalid numeric diagnostics')


def receipt(output, latest, protocol_sha):
    return {'schema_version': 1, 'protocol_sha256': protocol_sha,
            'checkpoint': latest['checkpoint'], 'checkpoint_metadata_sha256': latest['metadata_sha256'],
            'files_sha256': {name: file_sha256(output / name) for name in ROOT_FILES}}


def final_artifacts_valid(output, latest, state, protocol, protocol_sha):
    for name in (*ROOT_FILES, 'finalization.json'):
        ensure_regular(output / name)
    try:
        if read_json(output / 'finalization.json') != receipt(output, latest, protocol_sha):
            return False
        report = read_json(output / 'report.json')
        if (report['complete'] is not True or report['protocol'] != protocol or report['protocol_sha256'] != protocol_sha
                or report['completed_steps'] != protocol['optimizer_steps']
                or report['planned_steps'] != protocol['optimizer_steps']
                or report['training_curve'] != state['history']
                or report['metrics_history'] != state['metrics_history']
                or report['final_metrics'] != state['checkpoint_metrics']
                or report['adapter_sha256'] != file_sha256(output / 'adapters.safetensors')
                or not math.isfinite(report['final_reload_probe_loss_error'])
                or not 0 <= report['final_reload_probe_loss_error'] <= 1e-5):
            return False
        return all(file_sha256(output / name) == state['files_sha256'][name]
                   for name in ('adapters.safetensors', 'adapter_config.json'))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def main():
    process_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-steps', type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    objective = config['objective']
    beta = config.get('beta', .1)
    if (objective not in ('dpo', 'sft') or beta != .1 or config['gradient_accumulation_steps'] != 2
            or config.get('micro_batch_size', 1) != 1 or config.get('optimizer', 'AdamW') != 'AdamW'
            or config.get('weight_decay', 0.) != 0. or config['num_layers'] != 4
            or config['lora_parameters'] != {'rank': 8, 'scale': 16., 'dropout': 0.}):
        raise ValueError('This protocol requires DPO/chosen-SFT, beta=.1, accumulation2, AdamW0 and the retained4-layer LoRA')
    if args.max_new_steps is not None and args.max_new_steps < 1:
        parser.error('--max-new-steps must be positive')
    if config['max_optimizer_steps'] <= config['warmup_steps'] or config['learning_rate'] <= 0:
        raise ValueError('Invalid fixed update/schedule budget')
    os.environ['HF_HUB_OFFLINE'] = '1'
    source = read_json(config['model_source'])
    source_adapter, model_path = Path(config['source_adapter']), Path(source['local_dir'])
    source_saved, source_report = verify_adapter(source_adapter, source)
    source_files = {name: file_sha256(source_adapter / name)
                    for name in ('adapters.safetensors', 'adapter_config.json', 'protocol.json', 'report.json')}
    if source_files['adapters.safetensors'] != RETAINED_SFT_SHA256:
        raise ValueError('Every objective/seed must start from the exact retained C42 SFT adapter')
    source_config = read_json(source_adapter / 'adapter_config.json')
    if (source_config['num_layers'] != config['num_layers'] or source_config['lora_parameters'] != config['lora_parameters']
            or source_config.get('fine_tune_type', 'lora') != 'lora' or source_report['complete'] is not True
            or source_report['protocol'] != source_saved['protocol']):
        raise ValueError('Retained source LoRA contract mismatch')
    model_files = {path.name: file_sha256(path) for path in sorted(model_path.iterdir())
                   if path.is_file() and path.suffix in ('.json', '.txt', '.model', '.jinja', '.tiktoken')}
    model_files[source['weight_file']] = file_sha256(model_path / source['weight_file'])
    if model_files[source['weight_file']] != source['weight_sha256']:
        raise ValueError('Pinned base model checksum mismatch')
    data_file, manifest_path = Path(config['data_file']), Path(config['data_manifest'])
    manifest = read_json(manifest_path)
    data_sha = file_sha256(data_file)
    if data_sha != config['data_sha256'] or data_sha != manifest['file_sha256'][data_file.name]:
        raise ValueError('Preference dataset checksum mismatch')
    if config.get('data_manifest_sha256', file_sha256(manifest_path)) != file_sha256(manifest_path):
        raise ValueError('Preference manifest checksum mismatch')
    source_train_path = Path(config.get('source_training_file', 'data/mbpp_source/train.jsonl'))
    if (file_sha256(source_train_path) != SOURCE_TRAINING_SHA256
            or manifest['source_training_sha256'] != SOURCE_TRAINING_SHA256):
        raise ValueError('Source training-only partition differs from the fixed300-task partition')
    rows = read_rows(data_file)
    validate_pairs(rows, read_rows(source_train_path))
    if manifest.get('pair_count', len(rows)) != len(rows):
        raise ValueError('Preference manifest row count mismatch')
    plan = fixed_pair_plan(len(rows), config['epochs'], 2, config['seed'], config['max_optimizer_steps'])
    if args.output.is_symlink() or (args.output.exists() and not args.output.is_dir()):
        raise ValueError('Unsafe output directory')
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output is nonempty; use --resume or a new directory')
    # CPU tokenization allows completed no-op resume to validate inputs without
    # loading the policy model or allocating its optimizer on Metal.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=False, local_files_only=True)
    encoded = [{'pair_id': row['pair_id'], 'example_id': row['example_id'],
                'chosen': encode_completion(tokenizer, row['prompt'], row['chosen'], config['max_seq_length']),
                'rejected': encode_completion(tokenizer, row['prompt'], row['rejected'], config['max_seq_length'])}
               for row in rows]
    implementation = {name: file_sha256(name) for name in IMPLEMENTATIONS}
    versions = {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')}
    reference_key = {'source_adapter_files_sha256': source_files, 'source_training_protocol_sha256': source_saved['sha256'],
                     'model_source': source, 'model_files_sha256': model_files, 'data_sha256': data_sha,
                     'data_manifest_sha256': file_sha256(manifest_path), 'encoded_pairs_sha256': fingerprint(encoded),
                     'implementation_sha256': implementation, 'versions': versions,
                     'score_contract': 'completion-only shifted sequence SUM including chat EOS; frozen retained SFT before updates'}
    cache_path = Path(config.get('reference_cache_dir', 'data/posttraining_reference_cache')) / (fingerprint(reference_key) + '.json')
    ensure_regular(cache_path)
    if args.resume and not cache_path.is_file():
        raise ValueError('Resume requires the original immutable reference cache')
    model = None
    initialization = None
    created_cache = not cache_path.exists()

    def load_initial_policy():
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.tuner.utils import load_adapters
        if not mx.metal.is_available():
            raise RuntimeError('Metal is unavailable')
        mx.set_memory_limit(config['memory_limit_gib'] * 1024 ** 3)
        mx.set_cache_limit(256 * 1024 ** 2)
        mx.random.seed(config['seed'])
        current, wrapped = load(str(model_path), tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
        current.freeze()
        load_adapters(current, str(source_adapter))
        expected = mx.load(str(source_adapter / 'adapters.safetensors'))
        proof = verify_lora_initialization(current, expected)
        # No LoRA conversion/initialization is permitted after source load.
        current.eval()
        for row, pair in zip(rows, encoded):
            for side in ('chosen', 'rejected'):
                if encode_completion(wrapped, row['prompt'], row[side], config['max_seq_length']) != pair[side]:
                    raise RuntimeError('CPU/inference tokenizer alignment differs')
        return current, proof

    if created_cache:
        model, initialization = load_initial_policy()
        started = time.monotonic()
        entries = reference_entries(model, encoded)
        usage = objective_usage(encoded, 'dpo')
        cache = {'schema_version': 1, 'key': reference_key, 'key_sha256': fingerprint(reference_key),
                 'entries': entries, 'entries_sha256': fingerprint(entries),
                 'creation_cost': {'response_forwards': usage['response_forwards'],
                                   'completion_tokens': usage['completion_tokens'], 'input_tokens': usage['input_tokens'],
                                   'seconds': round(time.monotonic() - started, 6)}}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            raise ValueError('Reference cache appeared concurrently; restart and validate its immutable contents')
        write_immutable_json(cache_path, cache)
    else:
        cache = read_json(cache_path)
    entries = validate_reference_cache(cache, reference_key, encoded)
    pairs = bind_reference(encoded, entries)
    protocol = {'config': config, 'model_source': source, 'model_files_sha256': model_files,
                'source_sft_adapter_files_sha256': source_files, 'source_sft_protocol_sha256': source_saved['sha256'],
                'training_manifest_sha256': file_sha256(manifest_path), 'training_data_sha256': data_sha,
                'source_training_sha256': SOURCE_TRAINING_SHA256,
                'prompt_identity_sha256': fingerprint([{'example_id': row['example_id'], 'task_id': row['task_id'],
                                                       'prompt_sha256': text_sha256(row['prompt'])} for row in rows]),
                'pair_ids_sha256': fingerprint([row['pair_id'] for row in rows]),
                'encoded_pairs_sha256': fingerprint(encoded), 'plan_sha256': fingerprint(plan), 'optimizer_steps': len(plan),
                'reference_cache_key_sha256': fingerprint(reference_key), 'reference_cache_path': str(cache_path),
                'reference_cache_sha256': file_sha256(cache_path), 'reference_entries_sha256': cache['entries_sha256'],
                'objective_normalization': 'per-pair mean' if objective == 'dpo' else 'chosen completion-token mean',
                'reference_model': 'immutable cached retained C42 SFT; no second model and no moving reference',
                'checkpoint_selection': 'final fixed-budget checkpoint; no evaluation-data checkpoint selection',
                'implementation_sha256': implementation, 'versions': versions}
    protocol_sha = fingerprint(protocol)
    state = None
    latest, checkpoint = None, None
    if args.resume:
        if read_json(args.output / 'protocol.json') != {'sha256': protocol_sha, 'protocol': protocol}:
            raise ValueError('Resume refused: posttraining protocol changed')
        latest = read_json(args.output / 'latest.json')
        checkpoint = args.output / latest['checkpoint']
        if ((args.output / 'checkpoints').is_symlink() or checkpoint.is_symlink()
                or not checkpoint.resolve().is_relative_to((args.output / 'checkpoints').resolve())
                or file_sha256(checkpoint / 'checkpoint.json') != latest['metadata_sha256']):
            raise ValueError('Checkpoint metadata integrity mismatch')
        state = read_json(checkpoint / 'checkpoint.json')
        if (state['protocol_sha256'] != protocol_sha or set(state['files_sha256']) != CHECKPOINT_FILES
                or not 0 <= state['step'] <= len(plan)
                or latest['checkpoint'] != f'checkpoints/step-{state["step"]:05d}'
                or [row['step'] for row in state['history']] != list(range(1, state['step'] + 1))):
            raise ValueError('Checkpoint state/protocol/cursor mismatch')
        validate_history(state['history'], plan, encoded, config)
        if (not state['metrics_history'] or state['metrics_history'][-1]['step'] != state['step']
                or {key: value for key, value in state['metrics_history'][-1].items() if key != 'step'} != state['checkpoint_metrics']):
            raise ValueError('Checkpoint metrics are not bound to the saved step')
        for name, sha in state['files_sha256'].items():
            ensure_regular(checkpoint / name)
            if file_sha256(checkpoint / name) != sha:
                raise ValueError('Checkpoint file checksum mismatch: ' + name)
        if state['step'] == len(plan) and final_artifacts_valid(args.output, latest, state, protocol, protocol_sha):
            print('Posttraining and finalization complete; no updates or artifact files repeated.', flush=True)
            return
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / 'protocol.json', {'sha256': protocol_sha, 'protocol': protocol})
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from codealign.sft import restore_training_state, save_training_state
    if model is None:
        model, initialization = load_initial_policy()
    alignment_started = time.monotonic()
    actual_initial_entries = reference_entries(model, encoded)
    alignment = initial_alignment(actual_initial_entries, entries, beta)
    maximum_delta, initial_dpo_loss = alignment['maximum_absolute_delta'], alignment['dpo_loss']
    alignment_seconds = time.monotonic() - alignment_started
    initial_ce = -sum(row['chosen_logp'] for row in actual_initial_entries) / sum(row['chosen_completion_tokens'] for row in entries)
    initial_metrics = {'loss': initial_dpo_loss if objective == 'dpo' else initial_ce,
                       'chosen_ce': initial_ce, 'dpo_loss': initial_dpo_loss,
                       'policy_reference_max_abs_delta': maximum_delta}
    optimizer = optim.AdamW(learning_rate=config['learning_rate'], weight_decay=0.)
    optimizer.init(model.trainable_parameters())
    mx.eval(model.trainable_parameters(), optimizer.state)
    loss_fn = (lambda current, pair: preference_loss(current, pair, beta)) if objective == 'dpo' else chosen_loss
    grad_fn = nn.value_and_grad(model, loss_fn)
    history, metrics_history, resume_events = [], [], []
    counters = {'reference_cache_response_forwards': 2 * len(pairs) if created_cache else 0,
                'initial_alignment_response_forwards': 2 * len(pairs), 'diagnostic_response_forwards': 0,
                'probe_response_forwards': 0, 'diagnostic_seconds': 0., 'initial_alignment_seconds': alignment_seconds}
    cache_created_for_training_run = created_cache
    start_step = 0
    if state is not None:
        weights = mx.load(str(checkpoint / 'adapters.safetensors'))
        if set(weights) != set(dict(tree_flatten(model.trainable_parameters()))):
            raise ValueError('Restored LoRA structure differs')
        model.load_weights(list(weights.items()), strict=False)
        restore_training_state(checkpoint / 'training_state.npz', optimizer)
        start_step = state['step']
        if optimizer.step.item() != start_step:
            raise ValueError('Optimizer step differs from the data cursor')
        model.eval()
        probe_error = abs(loss_fn(model, pairs[0]).item() - state['probe_loss'])
        if not math.isfinite(probe_error) or probe_error > 1e-5:
            raise ValueError('Restored model probe differs from the saved checkpoint')
        history, metrics_history, initial_metrics = state['history'], state['metrics_history'], state['initial_metrics']
        counters = dict(state['counters'])
        counters['initial_alignment_response_forwards'] += 2 * len(pairs)
        counters['initial_alignment_seconds'] += alignment_seconds
        counters['probe_response_forwards'] += 2 if objective == 'dpo' else 1
        cache_created_for_training_run = state['cache_created_for_training_run']
        resume_events = state['resume_events'] + [{'restored_step': start_step, 'probe_loss_error': probe_error,
                                                  'optimizer_state_restored': True, 'rng_state_restored': True,
                                                  'initial_policy_reference_max_abs_delta': maximum_delta}]
    curve = args.output / 'curve.jsonl'
    expected_curve = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in history)
    if curve.exists() and curve.read_text() != expected_curve:
        curve.replace(args.output / ('curve-before-resume-' + str(time.time_ns()) + '.jsonl'))
    curve.write_text(expected_curve)
    adapter_config = dict(source_config)
    current_checkpoint = checkpoint
    checkpoint_metrics = state['checkpoint_metrics'] if state is not None else None

    def save_checkpoint(step):
        nonlocal current_checkpoint, checkpoint_metrics
        model.eval()
        probe = loss_fn(model, pairs[0]).item()
        counters['probe_response_forwards'] += 2 if objective == 'dpo' else 1
        started = time.monotonic()
        checkpoint_metrics = pair_metrics(model, pairs, objective, beta)
        counters['diagnostic_response_forwards'] += 2 * len(pairs)
        counters['diagnostic_seconds'] += time.monotonic() - started
        metrics_history.append({'step': step, **checkpoint_metrics})
        if not math.isfinite(probe):
            raise ValueError('Nonfinite checkpoint probe')
        folder = args.output / 'checkpoints' / f'step-{step:05d}'
        pending = folder.with_name(folder.name + '.pending')
        pending.mkdir(parents=True, exist_ok=False)
        mx.save_safetensors(str(pending / 'adapters.safetensors'), dict(tree_flatten(model.trainable_parameters())))
        write_json(pending / 'adapter_config.json', adapter_config)
        save_training_state(pending / 'training_state.npz', optimizer)
        metadata = {'protocol_sha256': protocol_sha, 'step': step, 'probe_loss': probe,
                    'history': history, 'metrics_history': metrics_history, 'initial_metrics': initial_metrics,
                    'checkpoint_metrics': checkpoint_metrics, 'resume_events': resume_events, 'counters': counters,
                    'cache_created_for_training_run': cache_created_for_training_run,
                    'initialization_proof': initialization,
                    'files_sha256': {name: file_sha256(pending / name) for name in sorted(CHECKPOINT_FILES)}}
        write_json(pending / 'checkpoint.json', metadata)
        pending.rename(folder)
        write_json(args.output / 'latest.json', {'checkpoint': str(folder.relative_to(args.output)),
                                                'metadata_sha256': file_sha256(folder / 'checkpoint.json')})
        current_checkpoint = folder
        print(f'Checkpoint {step}/{len(plan)}: loss={checkpoint_metrics["loss"]:.6f}, margin={checkpoint_metrics["relative_margin_mean"]:.6f}', flush=True)

    if state is None:
        # A durable optimizer/RNG/data cursor exists before the first update.
        save_checkpoint(0)
    print(f'{len(pairs)} pairs; objective={objective}; {len(plan)} updates; initial delta={maximum_delta}; DPO={initial_dpo_loss:.8f}', flush=True)
    for index in range(start_step, len(plan)):
        model.train()
        batch = [pairs[i] for i in plan[index]['indices']]
        rate = learning_rate_at(index, len(plan), config['warmup_steps'], config['learning_rate'],
                                config['end_learning_rate_ratio'])
        optimizer.learning_rate = rate
        started = time.monotonic()
        loss, grads, denominator = accumulate_objective(model, batch, grad_fn, objective)
        grads, norm = optim.clip_grad_norm(grads, config.get('max_gradient_norm', 1.))
        mx.eval(loss, grads, norm)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise ValueError('Nonfinite preference loss or gradients; no update applied')
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        usage = objective_usage(batch, objective)
        row = {'step': index + 1, 'epoch': plan[index]['epoch'], 'example_epochs': plan[index]['example_epochs'],
               'pair_ids': [pair['pair_id'] for pair in batch], 'example_ids': [pair['example_id'] for pair in batch],
               'train_loss': loss.item(), 'learning_rate': rate, 'gradient_l2_norm_before_clip': norm.item(),
               'normalization_denominator': denominator, **usage,
               'step_seconds': round(time.monotonic() - started, 6), 'peak_mlx_memory_bytes': mx.get_peak_memory()}
        history.append(row)
        with curve.open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        step = index + 1
        stopping = args.max_new_steps is not None and step - start_step >= args.max_new_steps
        if step % config.get('report_every_steps', 20) == 0 or stopping:
            print(f'Step {step}/{len(plan)} loss={row["train_loss"]:.6f} lr={rate:.8g}', flush=True)
        if step % config['checkpoint_every_steps'] == 0 or step == len(plan) or stopping:
            save_checkpoint(step)
        del loss, grads, norm
        mx.clear_cache()
        if stopping:
            break
    complete = len(history) == len(plan)
    if state is not None and start_step == len(plan):
        # Recover root artifacts from a finished checkpoint; no optimizer loop.
        diagnostic_started = time.monotonic()
        fresh = pair_metrics(model, pairs, objective, beta)
        if any(abs(fresh[name] - checkpoint_metrics[name]) > 1e-5 for name in fresh):
            raise ValueError('Finalization recovery diagnostics differ from the final checkpoint')
        counters['diagnostic_response_forwards'] += 2 * len(pairs)
        counters['diagnostic_seconds'] += time.monotonic() - diagnostic_started
    if any(file_sha256(source_adapter / name) != sha for name, sha in source_files.items()):
        raise ValueError('Retained SFT reference source changed during training')
    if any(file_sha256(model_path / name) != sha for name, sha in model_files.items()):
        raise ValueError('Pinned base/tokenizer files changed during training')
    if file_sha256(cache_path) != protocol['reference_cache_sha256']:
        raise ValueError('Immutable reference cache changed during training')
    report = {'schema_version': 1, 'purpose': config.get('purpose', 'matched preference posttraining'),
              'protocol_sha256': protocol_sha, 'protocol': protocol, 'complete': complete,
              'completed_steps': len(history), 'planned_steps': len(plan), 'objective': objective,
              'training_pairs': len(pairs), 'unique_training_tasks': len({row['task_id'] for row in rows}),
              'trainable_lora_parameters': initialization['trainable_parameters'],
              'initialization_proof': initialization, 'initial_metrics': initial_metrics,
              'source_sft_adapter_sha256': source_files['adapters.safetensors'],
              'source_sft_protocol_sha256': source_saved['sha256'],
              'final_metrics': checkpoint_metrics if complete else None, 'metrics_history': metrics_history,
              'training_curve': history, 'resume_events': resume_events,
              'total_pairs_seen': sum(row['pairs'] for row in history),
              'training_policy_response_forwards': sum(row['response_forwards'] for row in history),
              'policy_response_forwards': sum(row['response_forwards'] for row in history),
              'total_actual_completion_tokens': sum(row['completion_tokens'] for row in history),
              'training_forward_input_tokens': sum(row['input_tokens'] for row in history),
              'training_step_seconds': sum(row['step_seconds'] for row in history),
              'peak_mlx_memory_bytes': max(row['peak_mlx_memory_bytes'] for row in history),
              'reference_cache': {'key_sha256': fingerprint(reference_key), 'entries_sha256': cache['entries_sha256'],
                                  'file_sha256': protocol['reference_cache_sha256'],
                                  'created_for_this_training_run': cache_created_for_training_run,
                                  'original_creation_cost': cache['creation_cost']},
              'nontraining_forward_costs': counters, 'reference_source_unchanged': True,
              'base_and_tokenizer_files_unchanged': True, 'truncated_examples': 0,
              'maximum_sequence_tokens': max(len(pair[side]['tokens']) for pair in pairs for side in ('chosen', 'rejected')),
              'checkpoint_selection': protocol['checkpoint_selection'],
              'limitations': ['Response-forward counts match the declared budget; tokens, optimizer steps, diagnostics, reference-cache cost and FLOPs do not.',
                              'Only training losses and preference margins are measured here; no held-out repair-quality claim.']}
    if complete:
        for name in ('adapters.safetensors', 'adapter_config.json'):
            ensure_regular(args.output / name)
            shutil.copyfile(current_checkpoint / name, args.output / name)
        model.eval()
        expected_probe = loss_fn(model, pairs[0]).item()
        counters['probe_response_forwards'] += 2 if objective == 'dpo' else 1
        del grad_fn, optimizer, model
        gc.collect()
        mx.clear_cache()
        reloaded, _ = load(str(model_path), adapter_path=str(args.output),
                           tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
        reloaded.eval()
        reload_error = abs(loss_fn(reloaded, pairs[0]).item() - expected_probe)
        counters['probe_response_forwards'] += 2 if objective == 'dpo' else 1
        if not math.isfinite(reload_error) or reload_error > 1e-5:
            raise ValueError('Final adapter failed its reload loss probe')
        report.update({'adapter_sha256': file_sha256(args.output / 'adapters.safetensors'),
                       'adapter_bytes': (args.output / 'adapters.safetensors').stat().st_size,
                       'final_reload_probe_loss_error': reload_error})
    report['current_process_wall_seconds'] = round(time.monotonic() - process_started, 6)
    write_json(args.output / 'report.json', report)
    if complete:
        latest = read_json(args.output / 'latest.json')
        write_json(args.output / 'finalization.json', receipt(args.output, latest, protocol_sha))
        state = read_json(current_checkpoint / 'checkpoint.json')
        if not final_artifacts_valid(args.output, latest, state, protocol, protocol_sha):
            raise ValueError('Final posttraining artifact receipt failed validation')
        verify_adapter(args.output, source)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.report, report)
    print(json.dumps({'complete': complete, 'completed_steps': len(history),
                      'initial_metrics': initial_metrics, 'final_metrics': report['final_metrics']}), flush=True)


if __name__ == '__main__':
    main()
