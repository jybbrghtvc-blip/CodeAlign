"""Continue retained-C42 SFT on provenance-checked expanded coverage.

The completion-token mean CE is uniform, including EOS; prompts are masked.
Every update contains two examples. Optional quarter replay uses an explicit
anchor/expanded exposure stream. No evaluation data or dataset code is executed.
"""

import argparse
import ast
import gc
import importlib.metadata
import json
import math
import os
import random
import shutil
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256, fingerprint, text_sha256
from codealign.sft_artifacts import verify_adapter
from codealign.training_data import encode_completion, learning_rate_at


RETAINED_SHA256 = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
LORA_PARAMETERS = {'rank': 8, 'scale': 16., 'dropout': 0.}
ROOT_FILES = ('adapters.safetensors', 'adapter_config.json', 'report.json')
CHECKPOINT_FILES = {'adapters.safetensors', 'adapter_config.json', 'training_state.npz'}
IMPLEMENTATIONS = ('scripts/train_coverage_v3.py', 'codealign/sft.py', 'codealign/posttraining.py',
                   'codealign/training_data.py', 'codealign/objectives.py',
                   'codealign/sft_artifacts.py', 'codealign/evaluation.py')
PARTITIONS = ('anchor', 'expanded')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_json(path, value):
    path = Path(path)
    ensure_regular(path)
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    try:
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def ensure_regular(path):
    path = Path(path)
    require(not path.is_symlink() and (not path.exists() or path.is_file()), 'Unsafe artifact file: ' + str(path))


def require_hash(value, label):
    require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value),
            'Invalid SHA256: ' + label)


def canonical_completion(reference):
    require(isinstance(reference, str) and reference.strip() and len(reference) <= 100_000, 'Invalid teacher reference text')
    try:
        tree = ast.parse(reference)
        body = ast.unparse(tree)
        require(body.strip() and '```' not in body, 'Teacher cannot be represented by one unambiguous Python fence')
        require(ast.dump(ast.parse(body), include_attributes=False) == ast.dump(tree, include_attributes=False),
                'Teacher canonicalization changed its AST')
    except (SyntaxError, RecursionError, TypeError) as exc:
        raise ValueError('Teacher reference is not static valid Python') from exc
    return '```python\n' + body + '\n```'


def source_key(record):
    source = record.get('source')
    if isinstance(source, dict) and isinstance(source.get('repo_id'), str) and source['repo_id']:
        return source['repo_id']
    if isinstance(source, str) and source:
        return source
    return record['task_id'].split('/')[0]


def validate_dataset(rows, records, manifest, original_anchor):
    """Static identity/teacher checks; no import or execution of program text."""
    require(manifest.get('schema_version') == 1 and rows and records and original_anchor, 'Empty/unsupported coverage dataset')
    record_ids = [row.get('task_id') for row in records]
    require(all(isinstance(value, str) and value for value in record_ids)
            and len(record_ids) == len(set(record_ids)), 'Duplicate/invalid source task ID')
    source = {row['task_id']: row for row in records}
    actual_map = {}
    for record in records:
        require(isinstance(record.get('group_id'), str) and record['group_id'], 'Missing source group ID')
        require_hash(record.get('record_hash'), 'source record')
        actual_map[record['task_id']] = {'record_hash': record['record_hash'], 'group_id': record['group_id']}
    require(manifest['source_record_map'] == actual_map
            and manifest['source_record_count'] == len(records)
            and manifest['source_group_count'] == len({row['group_id'] for row in records}), 'Source map/counts differ from exact source records')
    ids = [row.get('example_id') for row in rows]
    require(all(isinstance(value, str) and value for value in ids) and len(ids) == len(set(ids)), 'Duplicate/invalid training example ID')
    anchors = [row for row in rows if row.get('partition') == 'anchor']
    require([row['example_id'] for row in anchors] == [row['example_id'] for row in original_anchor]
            == manifest['anchor_example_ids'], 'Anchor replay must preserve the complete ordered retained-SFT dataset')
    anchor_lookup = {row['example_id']: row for row in original_anchor}
    require(len(anchor_lookup) == len(original_anchor), 'Original anchor example IDs are duplicated')
    canonical, metadata = {}, []
    for row in rows:
        require(row.get('partition') in PARTITIONS, 'Unknown training partition')
        original = source.get(row.get('task_id'))
        require(original is not None and row.get('group_id') == original['group_id']
                and row.get('source_record_hash') == original['record_hash'], 'Training row source provenance mismatch')
        require(isinstance(row.get('prompt'), str) and row['prompt'].strip() and len(row['prompt']) <= 100_000, 'Invalid training prompt')
        if row['task_id'] not in canonical:
            canonical[row['task_id']] = canonical_completion(original['reference_code'])
        require(row.get('completion') == canonical[row['task_id']], 'Teacher completion differs from canonical source-reference AST/fence')
        if row['partition'] == 'anchor':
            anchor = anchor_lookup[row['example_id']]
            require(all(row[key] == anchor[key] for key in ('example_id', 'task_id', 'group_id', 'source_record_hash', 'prompt')),
                    'Anchor prompt/provenance differs from the retained SFT training example')
        metadata.append({'example_id': row['example_id'], 'task_id': row['task_id'], 'group_id': row['group_id'],
                         'partition': row['partition'], 'source': source_key(original)})
    counts = {part: sum(row['partition'] == part for row in rows) for part in PARTITIONS}
    require(manifest['example_count'] == len(rows) and manifest['task_count'] == len({r['task_id'] for r in rows})
            and manifest['group_count'] == len({r['group_id'] for r in rows})
            and manifest['partition_counts'] == counts and all(counts.values()), 'Training task/group/partition denominator mismatch')
    return metadata


def exposure_plan(metadata, max_steps, seed, replay_fraction):
    """Cycle buckets independently with seeded shuffles and no dropped tails.

    Quarter replay has the fixed pattern anchor, expanded, expanded, expanded.
    Its complete budget must contain whole four-exposure cycles (even steps).
    With no replay, all exposures come from expanded. Sampling cycles are not
    claimed to be full-dataset epochs; each exposure records its bucket epoch.
    """
    require(type(max_steps) is int and max_steps > 0 and type(seed) is int and seed >= 0, 'Invalid optimizer budget/seed')
    require(replay_fraction in (0, .25) and type(replay_fraction) in (int, float), 'Replay must be exactly0 or0.25')
    require(replay_fraction == 0 or max_steps % 2 == 0, 'Quarter replay needs an even step budget for exact25% exposure')
    buckets = {part: [i for i, row in enumerate(metadata) if row['partition'] == part] for part in PARTITIONS}
    require(buckets['expanded'] and (replay_fraction == 0 or buckets['anchor']), 'Required replay bucket is empty')
    stream = {}
    for part, offset in (('anchor', 0), ('expanded', 1_000_003)):
        needed = max_steps // 2 if part == 'anchor' and replay_fraction else (0 if part == 'anchor' else max_steps * 2)
        values, epoch = [], 0
        while len(values) < needed:
            order = list(buckets[part])
            random.Random(seed + offset + epoch).shuffle(order)
            values.extend({'index': index, 'bucket_epoch': epoch + 1} for index in order)
            epoch += 1
        stream[part] = iter(values)
    exposures = []
    for position in range(max_steps * 2):
        part = 'anchor' if replay_fraction and position % 4 == 0 else 'expanded'
        exposures.append({**next(stream[part]), 'partition': part})
    return [{'indices': [row['index'] for row in exposures[i:i + 2]],
             'partitions': [row['partition'] for row in exposures[i:i + 2]],
             'bucket_epochs': [row['bucket_epoch'] for row in exposures[i:i + 2]]}
            for i in range(0, len(exposures), 2)]


def data_cursor(plan, step):
    counts = Counter(part for batch in plan[:step] for part in batch['partitions'])
    return {'next_optimizer_step': step, 'next_exposure': step * 2,
            'bucket_exposures': {part: counts[part] for part in PARTITIONS}}


def batch_usage(indices, encoded, metadata):
    batch = [encoded[index] for index in indices]
    meta = [metadata[index] for index in indices]
    return {'examples': len(indices), 'response_forwards': len(indices),
            'completion_tokens': sum(sum(row['mask']) for row in batch),
            'input_tokens': sum(len(row['tokens']) - 1 for row in batch),
            'example_ids': [row['example_id'] for row in meta], 'task_ids': [row['task_id'] for row in meta],
            'group_ids': [row['group_id'] for row in meta], 'sources': [row['source'] for row in meta],
            'partition_counts': {part: sum(row['partition'] == part for row in meta) for part in PARTITIONS},
            'source_counts': dict(sorted(Counter(row['source'] for row in meta).items()))}


def validate_history(history, plan, encoded, metadata, config):
    require(len(history) <= len(plan), 'Checkpoint history exceeds the planned budget')
    for index, row in enumerate(history):
        expected = {'step': index + 1, 'indices': plan[index]['indices'], 'partitions': plan[index]['partitions'],
                    'bucket_epochs': plan[index]['bucket_epochs'],
                    'learning_rate': learning_rate_at(index, len(plan), config['warmup_steps'],
                                                      config['learning_rate'], config['end_learning_rate_ratio']),
                    **batch_usage(plan[index]['indices'], encoded, metadata)}
        expected['normalization_denominator'] = expected['completion_tokens']
        require(all(row.get(key) == value for key, value in expected.items()), 'Checkpoint data/exposure/loss-normalization history differs from frozen plan')
        require(all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) and row[key] >= 0 for key in
                    ('train_loss', 'gradient_l2_norm_before_clip', 'step_seconds', 'peak_mlx_memory_bytes')),
                'Nonfinite/negative optimizer diagnostics')


def population_statistics(metadata):
    def summarize(rows):
        return {'examples': len(rows), 'unique_tasks': len({row['task_id'] for row in rows}),
                'unique_groups': len({row['group_id'] for row in rows})}
    return {**summarize(metadata),
            'by_partition': {part: summarize([row for row in metadata if row['partition'] == part]) for part in PARTITIONS},
            'by_source': {source: summarize([row for row in metadata if row['source'] == source])
                          for source in sorted({row['source'] for row in metadata})}}


def history_metadata(history):
    return [{'example_id': example, 'task_id': task, 'group_id': group, 'partition': part, 'source': source}
            for batch in history for example, task, group, part, source in
            zip(batch['example_ids'], batch['task_ids'], batch['group_ids'], batch['partitions'], batch['sources'])]


def receipt(output, latest, protocol_sha):
    return {'schema_version': 1, 'protocol_sha256': protocol_sha, 'checkpoint': latest['checkpoint'],
            'checkpoint_metadata_sha256': latest['metadata_sha256'],
            'files_sha256': {name: file_sha256(output / name) for name in ROOT_FILES}}


def final_artifacts_valid(output, latest, state, protocol, protocol_sha):
    for name in (*ROOT_FILES, 'finalization.json'):
        ensure_regular(output / name)
    try:
        report = read_json(output / 'report.json')
        require(read_json(output / 'finalization.json') == receipt(output, latest, protocol_sha), 'Stale finalization receipt')
        require(report['complete'] is True and report['protocol'] == protocol and report['protocol_sha256'] == protocol_sha
                and report['completed_steps'] == report['planned_steps'] == protocol['optimizer_steps']
                and report['training_curve'] == state['history'] and report['metrics_history'] == state['metrics_history']
                and report['initial_metrics'] == state['initial_metrics'] and report['final_metrics'] == state['checkpoint_metrics']
                and report['adapter_sha256'] == file_sha256(output / 'adapters.safetensors')
                and report['initialization_proof'] == state['initialization_proof']
                and type(report['final_reload_probe_loss_error']) in (float, int)
                and math.isfinite(report['final_reload_probe_loss_error']) and 0 <= report['final_reload_probe_loss_error'] <= 1e-5,
                'Incomplete/stale final report')
        selected = history_metadata(state['history'])
        expected_totals = {'total_examples_seen': 'examples', 'training_policy_response_forwards': 'response_forwards',
                           'total_actual_completion_tokens': 'completion_tokens', 'training_forward_input_tokens': 'input_tokens'}
        require(all(report[key] == sum(row[field] for row in state['history']) for key, field in expected_totals.items())
                and report['dataset_statistics'] == protocol['dataset_statistics']
                and report['exposure_statistics'] == population_statistics(selected)
                and report['exposure_partition_counts'] == {part: sum(row['partition'] == part for row in selected) for part in PARTITIONS}
                and report['actual_replay_exposure_fraction'] == sum(row['partition'] == 'anchor' for row in selected) / len(selected)
                and report['source_sft_adapter_sha256'] == protocol['source_sft_adapter_files_sha256']['adapters.safetensors']
                and report['source_sft_protocol_sha256'] == protocol['source_sft_protocol_sha256']
                and report['probe_example_id'] == protocol['probe_example_id']
                and report['source_adapter_unchanged'] is True and report['base_and_tokenizer_files_unchanged'] is True
                and report['training_input_files_unchanged'] is True and report['truncated_examples'] == 0,
                'Final report source/exposure/usage accounting differs from checkpoint')
        return all(file_sha256(output / name) == state['files_sha256'][name]
                   for name in ('adapters.safetensors', 'adapter_config.json'))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def validate_config(config):
    require(config['micro_batch_size'] == 1 and config['gradient_accumulation_steps'] == 2
            and config['optimizer'] == 'AdamW' and config.get('weight_decay', 0.) == 0.
            and config['num_layers'] == 4 and config['lora_parameters'] == LORA_PARAMETERS
            and config['max_seq_length'] == 1536 and config['source_adapter_sha256'] == RETAINED_SHA256,
            'Coverage-v3 requires retainedC42,last4/r8/scale16/drop0,micro1/accum2,AdamW0,maxseq1536')
    require(type(config['max_optimizer_steps']) is int and type(config['warmup_steps']) is int
            and 0 < config['warmup_steps'] < config['max_optimizer_steps'], 'Invalid fixed schedule budget')
    require(type(config['seed']) is int and config['seed'] >= 0, 'Invalid seed')
    for name in ('checkpoint_every_steps', 'report_every_steps'):
        require(type(config[name]) is int and config[name] > 0, 'Invalid checkpoint/report interval')
    require(type(config['memory_limit_gib']) in (int, float) and math.isfinite(config['memory_limit_gib'])
            and config['memory_limit_gib'] > 0 and math.isfinite(config['max_gradient_norm'])
            and config['max_gradient_norm'] > 0, 'Invalid memory/gradient limit')
    learning_rate_at(0, config['max_optimizer_steps'], config['warmup_steps'], config['learning_rate'], config['end_learning_rate_ratio'])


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
    validate_config(config)
    require(args.max_new_steps is None or args.max_new_steps > 0, '--max-new-steps must be positive')
    os.environ['HF_HUB_OFFLINE'] = '1'
    source = read_json(config['model_source'])
    source_adapter, model_path, data = map(Path, (config['source_adapter'], source['local_dir'], config['data_dir']))
    saved_source, report_source = verify_adapter(source_adapter, source)
    source_files = {name: file_sha256(source_adapter / name) for name in (*ROOT_FILES, 'protocol.json')}
    require(source_files['adapters.safetensors'] == RETAINED_SHA256
            and report_source['complete'] is True and report_source['protocol'] == saved_source['protocol'], 'Retained source SFT changed')
    source_config = read_json(source_adapter / 'adapter_config.json')
    require(source_config['num_layers'] == 4 and source_config['lora_parameters'] == LORA_PARAMETERS
            and source_config.get('fine_tune_type', 'lora') == 'lora', 'Retained source LoRA configuration differs')
    model_files = {path.name: file_sha256(path) for path in sorted(model_path.iterdir()) if path.is_file()
                   and path.suffix in ('.json', '.txt', '.model', '.jinja', '.tiktoken')}
    model_files[source['weight_file']] = file_sha256(model_path / source['weight_file'])
    require(model_files[source['weight_file']] == source['weight_sha256'], 'Pinned base weight changed')
    manifest = read_json(data / 'manifest.json')
    require(file_sha256(data / 'train.jsonl') == manifest['file_sha256']['train.jsonl'], 'Training data checksum mismatch')
    records_path = Path(manifest['source_records_file'])
    require(not records_path.is_absolute() and '..' not in records_path.parts, 'source_records_file must be repository-relative')
    require(file_sha256(records_path) == manifest['source_records_sha256'], 'Combined source-records checksum mismatch')
    anchor_path = Path(saved_source['protocol']['config']['data_dir']) / 'train.jsonl'
    require(file_sha256(anchor_path) == saved_source['protocol']['training_data_sha256'], 'Original retained-SFT anchor data changed')
    rows, records = read_rows(data / 'train.jsonl'), read_rows(records_path)
    metadata = validate_dataset(rows, records, manifest, read_rows(anchor_path))
    plan = exposure_plan(metadata, config['max_optimizer_steps'], config['seed'], config['replay_fraction'])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=False, local_files_only=True)
    encoded = [encode_completion(tokenizer, row['prompt'], row['completion'], config['max_seq_length']) for row in rows]
    implementations = {name: file_sha256(name) for name in IMPLEMENTATIONS}
    protocol = {'config': config, 'model_source': source, 'model_files_sha256': model_files,
                'source_sft_adapter_files_sha256': source_files, 'source_sft_protocol_sha256': saved_source['sha256'],
                'training_manifest_sha256': file_sha256(data / 'manifest.json'), 'training_data_sha256': file_sha256(data / 'train.jsonl'),
                'source_records_file': str(records_path), 'source_records_sha256': file_sha256(records_path),
                'source_record_map_sha256': fingerprint(manifest['source_record_map']),
                'anchor_training_file': str(anchor_path), 'anchor_training_sha256': file_sha256(anchor_path),
                'encoded_training_sha256': fingerprint(encoded), 'training_identity_sha256': fingerprint(metadata),
                'formatted_training_targets_sha256': fingerprint([{'example_id': row['example_id'], 'completion': row['completion']} for row in rows]),
                'plan_sha256': fingerprint(plan), 'optimizer_steps': len(plan), 'dataset_statistics': population_statistics(metadata),
                'probe_example_id': metadata[plan[0]['indices'][0]]['example_id'],
                'replay_definition': 'example exposures: fixed anchor/expanded/expanded/expanded cycle at .25; expanded-only at0; independent shuffled bucket epochs with carried tails',
                'objective': 'uniform completion-token mean cross entropy including EOS; prompt positions masked; token-weighted microbatch accumulation',
                'checkpoint_selection': 'final fixed-budget checkpoint; no evaluation data read by trainer',
                'implementation_sha256': implementations,
                'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')}}
    protocol_sha = fingerprint(protocol)
    require(not args.output.is_symlink() and (not args.output.exists() or args.output.is_dir()), 'Unsafe output directory')
    state, checkpoint, latest, discarded_history = None, None, None, []
    if args.resume:
        for path in (args.output / 'protocol.json', args.output / 'latest.json', args.output / 'curve.jsonl'):
            ensure_regular(path)
        require(read_json(args.output / 'protocol.json') == {'sha256': protocol_sha, 'protocol': protocol}, 'Resume refused: coverage training protocol changed')
        latest = read_json(args.output / 'latest.json')
        checkpoint = args.output / latest['checkpoint']
        require(not (args.output / 'checkpoints').is_symlink() and not checkpoint.is_symlink()
                and checkpoint.resolve().is_relative_to((args.output / 'checkpoints').resolve())
                and file_sha256(checkpoint / 'checkpoint.json') == latest['metadata_sha256'], 'Checkpoint metadata/path mismatch')
        ensure_regular(checkpoint / 'checkpoint.json')
        state = read_json(checkpoint / 'checkpoint.json')
        require(state['protocol_sha256'] == protocol_sha and set(state['files_sha256']) == CHECKPOINT_FILES
                and type(state['step']) is int and 0 <= state['step'] <= len(plan)
                and latest['checkpoint'] == f'checkpoints/step-{state["step"]:05d}'
                and len(state['history']) == state['step'] and state['data_cursor'] == data_cursor(plan, state['step']),
                'Checkpoint optimizer/data cursor mismatch')
        validate_history(state['history'], plan, encoded, metadata, config)
        require(state['metrics_history'] and state['metrics_history'][-1] == {'step': state['step'], **state['checkpoint_metrics']},
                'Checkpoint probe metrics do not match saved step')
        for name, expected in state['files_sha256'].items():
            ensure_regular(checkpoint / name)
            require(file_sha256(checkpoint / name) == expected, 'Checkpoint file checksum mismatch')
        journal = read_rows(args.output / 'curve.jsonl')
        require(journal[:state['step']] == state['history'] and len(journal) >= state['step'],
                'Training curve differs from committed checkpoint history')
        validate_history(journal, plan, encoded, metadata, config)
        discarded_history = journal[state['step']:]
        if state['step'] == len(plan) and final_artifacts_valid(args.output, latest, state, protocol, protocol_sha):
            print('Training and finalization already complete; no files or updates repeated.', flush=True)
            return
    else:
        require(not args.output.exists() or not any(args.output.iterdir()), 'Output is nonempty; use --resume or a new directory')
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / 'protocol.json', {'sha256': protocol_sha, 'protocol': protocol})

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters
    from codealign.posttraining import verify_lora_initialization
    from codealign.sft import accumulate_gradients, completion_loss, restore_training_state, save_training_state
    require(mx.metal.is_available(), 'Metal is unavailable')
    mx.set_memory_limit(int(config['memory_limit_gib'] * 1024 ** 3))
    mx.set_cache_limit(256 * 1024 ** 2)
    mx.random.seed(config['seed'])
    model, wrapped_tokenizer = load(str(model_path), tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    model.freeze()
    load_adapters(model, str(source_adapter))
    initialization = verify_lora_initialization(model, mx.load(str(source_adapter / 'adapters.safetensors')))
    for row, example in zip(rows, encoded):
        require(encode_completion(wrapped_tokenizer, row['prompt'], row['completion'], config['max_seq_length']) == example,
                'CPU/inference tokenizer alignment differs')
    optimizer = optim.AdamW(learning_rate=config['learning_rate'], weight_decay=0.)
    optimizer.init(model.trainable_parameters())
    mx.eval(model.trainable_parameters(), optimizer.state)
    grad_fn = nn.value_and_grad(model, completion_loss)
    probe_index = plan[0]['indices'][0]
    probe = encoded[probe_index]
    model.eval()
    source_probe = completion_loss(model, probe).item()
    require(math.isfinite(source_probe), 'Nonfinite retained-SFT probe loss')
    initial_metrics = {'probe_loss': source_probe}
    history, metrics_history, resume_events, start_step = [], [], [], 0
    counters = {'probe_response_forwards': 1, 'discarded_optimizer_updates': 0, 'discarded_training_response_forwards': 0}
    if state is not None:
        weights = mx.load(str(checkpoint / 'adapters.safetensors'))
        require(set(weights) == set(dict(tree_flatten(model.trainable_parameters()))), 'Restored LoRA structure differs')
        model.load_weights(list(weights.items()), strict=False)
        restore_training_state(checkpoint / 'training_state.npz', optimizer)
        start_step = state['step']
        require(optimizer.step.item() == start_step, 'Optimizer step differs from saved data cursor')
        model.eval()
        probe_error = abs(completion_loss(model, probe).item() - state['probe_loss'])
        require(math.isfinite(probe_error) and probe_error <= 1e-5, 'Restored model probe differs from checkpoint')
        require(initialization == state['initialization_proof']
                and abs(source_probe - state['initial_metrics']['probe_loss']) <= 1e-5, 'Retained initialization differs on resume')
        history, metrics_history, initial_metrics = state['history'], state['metrics_history'], state['initial_metrics']
        counters = dict(state['counters'])
        counters['probe_response_forwards'] += 2
        counters['discarded_optimizer_updates'] += len(discarded_history)
        counters['discarded_training_response_forwards'] += sum(row['response_forwards'] for row in discarded_history)
        resume_events = state['resume_events'] + [{'restored_step': start_step, 'probe_loss_error': probe_error,
                                                  'optimizer_state_restored': True, 'rng_state_restored': True,
                                                  'rolled_back_uncommitted_steps': len(discarded_history)}]
    curve = args.output / 'curve.jsonl'
    ensure_regular(curve)
    if state is None:
        curve.write_text('')
    elif discarded_history:
        curve.rename(args.output / ('curve-before-resume-' + str(time.time_ns()) + '.jsonl'))
        curve.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in history))
    current_checkpoint = checkpoint
    checkpoint_metrics = state['checkpoint_metrics'] if state is not None else None

    def save_checkpoint(step):
        nonlocal current_checkpoint, checkpoint_metrics
        model.eval()
        loss = completion_loss(model, probe).item()
        counters['probe_response_forwards'] += 1
        require(math.isfinite(loss), 'Nonfinite checkpoint probe')
        checkpoint_metrics = {'probe_loss': loss}
        metrics_history.append({'step': step, **checkpoint_metrics})
        folder = args.output / 'checkpoints' / f'step-{step:05d}'
        pending = folder.with_name(folder.name + '.pending')
        pending.mkdir(parents=True, exist_ok=False)
        mx.save_safetensors(str(pending / 'adapters.safetensors'), dict(tree_flatten(model.trainable_parameters())))
        write_json(pending / 'adapter_config.json', source_config)
        save_training_state(pending / 'training_state.npz', optimizer)
        saved = {'protocol_sha256': protocol_sha, 'step': step, 'data_cursor': data_cursor(plan, step),
                 'probe_loss': loss, 'history': history, 'metrics_history': metrics_history,
                 'initial_metrics': initial_metrics, 'checkpoint_metrics': checkpoint_metrics,
                 'resume_events': resume_events, 'counters': counters, 'initialization_proof': initialization,
                 'files_sha256': {name: file_sha256(pending / name) for name in sorted(CHECKPOINT_FILES)}}
        write_json(pending / 'checkpoint.json', saved)
        pending.rename(folder)
        write_json(args.output / 'latest.json', {'checkpoint': str(folder.relative_to(args.output)),
                                                'metadata_sha256': file_sha256(folder / 'checkpoint.json')})
        current_checkpoint = folder
        print(f'Checkpoint {step}/{len(plan)}: train-probe CE={loss:.6f}', flush=True)

    if state is None:
        save_checkpoint(0)
    for index in range(start_step, len(plan)):
        model.train()
        batch = [encoded[i] for i in plan[index]['indices']]
        rate = learning_rate_at(index, len(plan), config['warmup_steps'], config['learning_rate'], config['end_learning_rate_ratio'])
        optimizer.learning_rate = rate
        started = time.monotonic()
        loss, grads, denominator = accumulate_gradients(model, batch, grad_fn)
        grads, norm = optim.clip_grad_norm(grads, config['max_gradient_norm'])
        mx.eval(loss, grads, norm)
        require(math.isfinite(loss.item()) and math.isfinite(norm.item()), 'Nonfinite loss/gradient; no update applied')
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        entry = {'step': index + 1, 'indices': plan[index]['indices'], 'partitions': plan[index]['partitions'],
                 'bucket_epochs': plan[index]['bucket_epochs'], 'learning_rate': rate, 'train_loss': loss.item(),
                 'gradient_l2_norm_before_clip': norm.item(), 'normalization_denominator': denominator,
                 **batch_usage(plan[index]['indices'], encoded, metadata),
                 'step_seconds': round(time.monotonic() - started, 6), 'peak_mlx_memory_bytes': mx.get_peak_memory()}
        history.append(entry)
        with curve.open('a') as stream:
            stream.write(json.dumps(entry, sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        step = index + 1
        stopping = args.max_new_steps is not None and step - start_step >= args.max_new_steps
        if step % config['report_every_steps'] == 0 or stopping:
            print(f'Step {step}/{len(plan)} CE={entry["train_loss"]:.6f} lr={rate:.8g}', flush=True)
        if step % config['checkpoint_every_steps'] == 0 or step == len(plan) or stopping:
            save_checkpoint(step)
        del loss, grads, norm
        mx.clear_cache()
        if stopping:
            break
    complete = len(history) == len(plan)
    if state is not None and start_step == len(plan):
        recovery_error = abs(completion_loss(model, probe).item() - checkpoint_metrics['probe_loss'])
        counters['probe_response_forwards'] += 1
        require(math.isfinite(recovery_error) and recovery_error <= 1e-5, 'Finalization recovery differs from finished checkpoint')
    require(all(file_sha256(source_adapter / name) == expected for name, expected in source_files.items()), 'Retained source adapter changed')
    require(all(file_sha256(model_path / name) == expected for name, expected in model_files.items()), 'Pinned base/tokenizer files changed')
    for path, expected in ((data / 'train.jsonl', protocol['training_data_sha256']),
                           (data / 'manifest.json', protocol['training_manifest_sha256']),
                           (records_path, protocol['source_records_sha256']), (anchor_path, protocol['anchor_training_sha256'])):
        require(file_sha256(path) == expected, 'Frozen training input changed during training')
    selected = [metadata[i] for batch in plan[:len(history)] for i in batch['indices']]
    report = {
        'schema_version': 1, 'purpose': config.get('purpose', 'retained-C42 coverage expansion SFT'),
        'protocol_sha256': protocol_sha, 'protocol': protocol, 'complete': complete,
        'completed_steps': len(history), 'planned_steps': len(plan), 'training_examples': len(rows),
        'unique_training_tasks': len({r['task_id'] for r in rows}), 'unique_training_groups': len({r['group_id'] for r in rows}),
        'dataset_statistics': protocol['dataset_statistics'], 'exposure_statistics': population_statistics(selected),
        'exposure_partition_counts': {part: sum(r['partition'] == part for r in selected) for part in PARTITIONS},
        'actual_replay_exposure_fraction': sum(r['partition'] == 'anchor' for r in selected) / len(selected),
        'initialization_proof': initialization, 'trainable_lora_parameters': initialization['trainable_parameters'],
        'source_sft_adapter_sha256': source_files['adapters.safetensors'], 'source_sft_protocol_sha256': saved_source['sha256'],
        'initial_metrics': initial_metrics, 'final_metrics': checkpoint_metrics if complete else None,
        'probe_example_id': metadata[probe_index]['example_id'], 'metrics_history': metrics_history,
        'training_curve': history, 'resume_events': resume_events, 'nontraining_forward_costs': counters,
        'total_examples_seen': sum(row['examples'] for row in history),
        'training_policy_response_forwards': sum(row['response_forwards'] for row in history),
        'total_actual_completion_tokens': sum(row['completion_tokens'] for row in history),
        'training_forward_input_tokens': sum(row['input_tokens'] for row in history),
        'training_step_seconds': sum(row['step_seconds'] for row in history),
        'peak_mlx_memory_bytes': max(row['peak_mlx_memory_bytes'] for row in history),
        'maximum_sequence_tokens': max(len(row['tokens']) for row in encoded), 'truncated_examples': 0,
        'source_adapter_unchanged': True, 'base_and_tokenizer_files_unchanged': True, 'training_input_files_unchanged': True,
        'checkpoint_selection': protocol['checkpoint_selection'],
        'limitations': ['Probe CE is one fixed training example, not a full-dataset or held-out loss.',
                        'Replay fraction describes example exposures; token fractions and loss contributions can differ.',
                        'Source/group provenance and finite static checks do not prove teacher semantic correctness or pretraining decontamination.',
                        'No held-out repair-quality evaluation or checkpoint selection is performed by this trainer.'],
    }
    if complete:
        for name in ('adapters.safetensors', 'adapter_config.json'):
            ensure_regular(args.output / name)
            shutil.copyfile(current_checkpoint / name, args.output / name)
        model.eval()
        expected_probe = completion_loss(model, probe).item()
        counters['probe_response_forwards'] += 1
        del grad_fn, optimizer, model
        gc.collect()
        mx.clear_cache()
        reloaded, _ = load(str(model_path), adapter_path=str(args.output), tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
        reloaded.eval()
        reload_error = abs(completion_loss(reloaded, probe).item() - expected_probe)
        counters['probe_response_forwards'] += 1
        require(math.isfinite(reload_error) and reload_error <= 1e-5, 'Final exported adapter failed reload probe')
        report.update(adapter_sha256=file_sha256(args.output / 'adapters.safetensors'),
                      adapter_bytes=(args.output / 'adapters.safetensors').stat().st_size,
                      final_reload_probe_loss_error=reload_error)
    report['current_process_wall_seconds'] = round(time.monotonic() - process_started, 6)
    write_json(args.output / 'report.json', report)
    if complete:
        latest = read_json(args.output / 'latest.json')
        write_json(args.output / 'finalization.json', receipt(args.output, latest, protocol_sha))
        state = read_json(current_checkpoint / 'checkpoint.json')
        require(final_artifacts_valid(args.output, latest, state, protocol, protocol_sha), 'Final exported receipt failed validation')
        verify_adapter(args.output, source)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.report, report)
    print(json.dumps({'complete': complete, 'completed_steps': len(history), 'final_metrics': report['final_metrics'],
                      'exposure_partition_counts': report['exposure_partition_counts']}), flush=True)


if __name__ == '__main__':
    main()
