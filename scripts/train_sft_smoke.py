"""Perform one real MLX LoRA update and verify adapter save/reload equivalence."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.training_data import target_mask


def file_sha256(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/sft_smoke.json'))
    parser.add_argument('--output', type=Path, default=Path('adapters/sft_smoke'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config['optimizer_steps'] != 1:
        raise ValueError('This script intentionally runs exactly one optimizer step')
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError('Output is nonempty; choose a new --output directory')
    source = json.loads(Path(config['model_source']).read_text())
    model_path = Path(source['local_dir'])
    weight = model_path / source['weight_file']
    if not weight.exists() or file_sha256(weight) != source['weight_sha256']:
        raise RuntimeError('Model weights are missing or fail SHA256 verification')
    data_path = Path(config['data'])
    data_manifest = json.loads((data_path / 'manifest.json').read_text())
    if file_sha256(data_path / 'train.jsonl') != data_manifest['file_sha256']['train.jsonl']:
        raise RuntimeError('Training data SHA256 mismatch')
    rows = [json.loads(line) for line in (data_path / 'train.jsonl').read_text().splitlines()]
    item = next((row for row in rows if row['task_id'] == config['preferred_task_id']), None)
    if item is None:
        raise RuntimeError('Preferred smoke-test task is missing')
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from codealign.objectives import sft_loss

    if not mx.metal.is_available():
        raise RuntimeError('Metal is unavailable in this process')
    mx.set_memory_limit(config['memory_limit_gib'] * 1024 ** 3)
    mx.set_cache_limit(256 * 1024 ** 2)
    mx.random.seed(config['seed'])
    started = time.monotonic()
    print('Loading verified local model weights...', flush=True)
    model, tokenizer = load(str(model_path), tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    messages = [{'role': 'user', 'content': item['prompt']},
                {'role': 'assistant', 'content': item['completion']}]
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, return_dict=False, add_generation_prompt=True)
    if tokens[:len(prefix)] != prefix:
        raise RuntimeError('Chat template prompt is not a prefix of full training sequence')
    if len(tokens) > config['max_seq_length']:
        raise RuntimeError('Sample would be truncated; refusing to train')
    mask_values = target_mask(len(tokens), len(prefix))
    inputs = mx.array(tokens[:-1])[None, :]
    labels = mx.array(tokens[1:])[None, :]
    mask = mx.array(mask_values, dtype=mx.float32)[None, :]
    model.freeze()
    linear_to_lora_layers(model, config['num_layers'], config['lora_parameters'])
    model.eval()
    initial = dict(tree_flatten(model.trainable_parameters()))
    mx.eval(initial)
    trainable_count = sum(value.size for value in initial.values())

    def loss_fn(current):
        return sft_loss(current(inputs).astype(mx.float32), labels, mask)

    before = loss_fn(model).item()
    print(f"Task {item['task_id']}: {len(tokens)} total tokens, {sum(mask_values)} completion tokens", flush=True)
    print(f'Trainable LoRA parameters: {trainable_count}; loss before: {before:.6f}', flush=True)
    model.train()
    optimizer = optim.Adam(learning_rate=config['learning_rate'])
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss, grads = loss_and_grad(model)
    grad_norm = mx.sqrt(sum(mx.sum(value.astype(mx.float32) ** 2) for _, value in tree_flatten(grads)))
    optimizer.update(model, grads)
    mx.eval(model.trainable_parameters(), optimizer.state, loss, grad_norm)
    model.eval()
    after = loss_fn(model).item()
    current = dict(tree_flatten(model.trainable_parameters()))
    max_delta = max(mx.max(mx.abs(current[name] - initial[name])).item() for name in initial)
    if not all(math.isfinite(value) for value in (before, after, grad_norm.item())) or max_delta <= 0:
        raise RuntimeError('Optimizer update is nonfinite or parameters did not change')
    args.output.mkdir(parents=True, exist_ok=True)
    adapter_config = {'model': str(model_path), 'fine_tune_type': 'lora', 'num_layers': config['num_layers'],
                      'lora_parameters': config['lora_parameters']}
    (args.output / 'adapter_config.json').write_text(json.dumps(adapter_config, indent=2) + '\n')
    mx.save_safetensors(str(args.output / 'adapters.safetensors'), current)
    expected_logits = mx.array(model(inputs)[:, -1, :].astype(mx.float32))
    mx.eval(expected_logits)
    norm = grad_norm.item()
    del model, optimizer, grads, initial, current, loss_and_grad
    gc.collect()
    mx.clear_cache()
    reloaded, _ = load(str(model_path), adapter_path=str(args.output),
                       tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    actual_logits = reloaded(inputs)[:, -1, :].astype(mx.float32)
    reload_error = mx.max(mx.abs(actual_logits - expected_logits)).item()
    reloaded_loss = loss_fn(reloaded).item()
    if reload_error > 1e-4 or abs(reloaded_loss - after) > 1e-4:
        raise RuntimeError('Saved adapter does not reproduce trained-model outputs')
    token_details = [{'full_token_index': i, 'token_id': value, 'text': tokenizer.decode([value]),
                      'included_in_loss': bool(mask_values[i - 1])}
                     for i, value in enumerate(tokens) if i > 0]
    (data_path / 'token_mask.json').write_text(json.dumps(token_details, ensure_ascii=False, indent=2) + '\n')
    boundary = [row for row in token_details if len(prefix) - 8 <= row['full_token_index'] < len(prefix) + 12]
    preview = ['# Prompt 与 completion 的实际 token 边界', '',
               f"任务：{item['task_id']}；总 token {len(tokens)}；参与 loss 的 token {sum(mask_values)}。", '',
               '| 完整序列位置 | token 文本 | 计入 loss |', '|---|---|---|']
    for row in boundary:
        text = json.dumps(row['text'], ensure_ascii=False).replace('|', '\\|')
        preview.append(f"| {row['full_token_index']} | {text} | {row['included_in_loss']} |")
    (data_path / 'token_mask_preview.md').write_text('\n'.join(preview) + '\n')
    report = {
        'purpose': config['purpose'], 'model': source, 'config': config,
        'task_id': item['task_id'], 'optimizer_steps': 1, 'examples_used': 1,
        'training_examples_available': len(rows), 'total_tokens': len(tokens),
        'prompt_tokens': len(prefix), 'completion_tokens': sum(mask_values),
        'trainable_lora_parameters': trainable_count, 'loss_before': before,
        'loss_after': after, 'gradient_l2_norm': norm, 'max_parameter_delta': max_delta,
        'reload_max_logit_error': reload_error, 'reload_loss': reloaded_loss,
        'adapter_sha256': file_sha256(args.output / 'adapters.safetensors'),
        'adapter_bytes': (args.output / 'adapters.safetensors').stat().st_size,
        'adapter_path': str(args.output), 'peak_mlx_memory_bytes': mx.get_peak_memory(),
        'elapsed_seconds': round(time.monotonic() - started, 3),
        'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')},
        'data_file_sha256': data_manifest['file_sha256']['train.jsonl'],
        'quality_claim': 'none; one-step engineering check, not a benchmark or generalization result',
    }
    (args.output / 'smoke_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    Path('reports/sft_smoke.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
