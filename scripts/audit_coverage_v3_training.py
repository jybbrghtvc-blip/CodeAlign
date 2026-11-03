"""Independently audit frozen coverage-v3 training artifacts on CPU only.

No trainer/helper is imported; no model, dataset module, optimizer, or execution
container runs. Tokenization uses local files with remote code disabled. This
verifies saved evidence consistency, not that a loss/gradient was computed as
claimed, model quality, or teacher semantic correctness.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
from collections import Counter

import numpy as np

SOURCE_SHA = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
TRAIN_SHA = 'e4e9cb73956d43f974e0f5464584df6b3cb5049a9374d61cd54025b347ebcca3'
MANIFEST_SHA = '9a19f9a8b1abf828e39b7ce5be34511a9df79c7c0e48ac93fb5bec663e2e7eb0'
QUALITY_SHA = '29840bb56da793e893ad0a738b88c7ce2184824442f00078087fef05b1934e37'
PARTITIONS = ('anchor', 'expanded')
CHECKPOINT_FILES = {'adapters.safetensors', 'adapter_config.json', 'training_state.npz'}
ROOT_FILES = ('adapters.safetensors', 'adapter_config.json', 'report.json')


def require(value, message):
    if not value:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def path(self, path):
        candidate = Path(path)
        require(not candidate.is_absolute() and '..' not in candidate.parts,
                'Input path must be repository-relative: ' + str(path))
        value = self.root / candidate
        require(not value.is_symlink() and value.is_file() and
                value.resolve().is_relative_to(self.root), 'Unsafe or missing input: ' + str(path))
        return value

    def bind(self, path, expected=None):
        resolved = self.path(path)
        value = sha256(resolved)
        key = str(Path(path))
        require(key not in self.files or self.files[key] == value, 'Input changed while auditing: ' + key)
        if expected is not None:
            require(value == expected, 'Checksum mismatch: ' + key)
        self.files[key] = value
        return resolved

    def json(self, path, expected=None):
        return json.loads(self.bind(path, expected).read_text())

    def rows(self, path, expected=None):
        return [json.loads(line) for line in self.bind(path, expected).read_text().splitlines()]

    def unchanged(self):
        for path, expected in self.files.items():
            require(sha256(self.path(path)) == expected, 'Audit mutated or raced with an input: ' + path)


def tensors(path):
    """Read only known F32 LoRA safetensors using NumPy; no deserialization code."""
    raw = Path(path).read_bytes()
    require(len(raw) >= 8, 'Truncated safetensors')
    size = struct.unpack('<Q', raw[:8])[0]
    require(0 < size <= 1_000_000 and 8 + size <= len(raw), 'Invalid safetensors header size')
    header = json.loads(raw[8:8 + size])
    result, intervals = {}, []
    for name, item in header.items():
        if name == '__metadata__':
            require(item is None or isinstance(item, dict), 'Invalid safetensors metadata')
            continue
        require(item['dtype'] == 'F32' and isinstance(item['shape'], list) and
                all(type(n) is int and n > 0 for n in item['shape']), 'Unexpected adapter tensor dtype/shape')
        start, stop = item['data_offsets']
        require(type(start) is int and type(stop) is int and
                0 <= start < stop <= len(raw) - 8 - size and
                stop - start == math.prod(item['shape']) * 4, 'Invalid adapter tensor offsets')
        intervals.append((start, stop))
        result[name] = np.frombuffer(raw, dtype='<f4', count=(stop - start) // 4,
                                     offset=8 + size + start).reshape(item['shape']).copy()
        require(np.isfinite(result[name]).all(), 'Nonfinite adapter tensor: ' + name)
    ordered = sorted(intervals)
    require(ordered and ordered[0][0] == 0 and ordered[-1][1] == len(raw) - 8 - size and
            all(left[1] == right[0] for left, right in zip(ordered, ordered[1:])),
            'Safetensors payload gap, overlap, or trailing bytes')
    return result


def topology(base):
    require((base['num_hidden_layers'], base['hidden_size'], base['intermediate_size'],
             base['num_attention_heads'], base['num_key_value_heads']) == (28, 1536, 8960, 12, 2),
            'Unexpected pinned base topology')
    dimensions = {'self_attn.q_proj': (1536, 1536), 'self_attn.k_proj': (1536, 256),
                  'self_attn.v_proj': (1536, 256), 'self_attn.o_proj': (1536, 1536),
                  'mlp.gate_proj': (1536, 8960), 'mlp.up_proj': (1536, 8960),
                  'mlp.down_proj': (8960, 1536)}
    expected = {}
    for layer in range(24, 28):
        for module, (width_in, width_out) in dimensions.items():
            expected[f'model.layers.{layer}.{module}.lora_a'] = (width_in, 8)
            expected[f'model.layers.{layer}.{module}.lora_b'] = (8, width_out)
    require(len(expected) == 56 and sum(math.prod(v) for v in expected.values()) == 1_318_912,
            'Internal topology accounting error')
    return expected


def check_topology(arrays, expected):
    require({key: value.shape for key, value in arrays.items()} == expected,
            'Adapter must contain exactly last4/r8, 56 LoRA arrays / 1318912 parameters')


def bitwise_equal(left, right):
    return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()


def plan_rows(metadata, seed):
    """Independent reconstruction of the fixed two-example, quarter-replay stream."""
    streams = {}
    for partition, offset, needed in [('anchor', 0, 500), ('expanded', 1_000_003, 1500)]:
        bucket = [i for i, row in enumerate(metadata) if row['partition'] == partition]
        require(bucket, 'Empty exposure bucket')
        stream, epoch = [], 0
        while len(stream) < needed:
            order = bucket.copy()
            random.Random(seed + offset + epoch).shuffle(order)
            stream.extend((index, epoch + 1) for index in order)
            epoch += 1
        streams[partition] = iter(stream)
    exposures = []
    for number in range(2000):
        part = 'anchor' if number % 4 == 0 else 'expanded'
        index, epoch = next(streams[part])
        exposures.append((index, part, epoch))
    return [{'indices': [x[0] for x in exposures[i:i + 2]],
             'partitions': [x[1] for x in exposures[i:i + 2]],
             'bucket_epochs': [x[2] for x in exposures[i:i + 2]]} for i in range(0, 2000, 2)]


def lr_at(index, peak):
    if index < 50:
        return peak * (index + 1) / 50
    fraction = (index - 50) / 949
    return peak * (0.1 + (1 - 0.1) * 0.5 * (1 + math.cos(math.pi * fraction)))


def population(metadata):
    def count(rows):
        return {'examples': len(rows), 'unique_tasks': len({x['task_id'] for x in rows}),
                'unique_groups': len({x['group_id'] for x in rows})}
    return {**count(metadata), 'by_partition': {
                part: count([x for x in metadata if x['partition'] == part]) for part in PARTITIONS},
            'by_source': {source: count([x for x in metadata if x['source'] == source])
                          for source in sorted({x['source'] for x in metadata})}}


def expected_history_row(index, batch, metadata, encoded, peak):
    meta = [metadata[i] for i in batch['indices']]
    token_rows = [encoded[i] for i in batch['indices']]
    completion = sum(sum(x['mask']) for x in token_rows)
    return {'step': index + 1, **batch, 'learning_rate': lr_at(index, peak),
            'examples': 2, 'response_forwards': 2, 'completion_tokens': completion,
            'normalization_denominator': completion,
            'input_tokens': sum(len(x['tokens']) - 1 for x in token_rows),
            'example_ids': [x['example_id'] for x in meta], 'task_ids': [x['task_id'] for x in meta],
            'group_ids': [x['group_id'] for x in meta], 'sources': [x['source'] for x in meta],
            'partition_counts': {part: sum(x['partition'] == part for x in meta) for part in PARTITIONS},
            'source_counts': dict(sorted(Counter(x['source'] for x in meta).items()))}


def check_history(history, expected):
    require(len(history) == len(expected), 'Incomplete training history')
    for row, target in zip(history, expected):
        require(all(row.get(k) == v for k, v in target.items()),
                'History differs from independently rebuilt exposures/tokens/LR at step ' + str(target['step']))
        require(all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) and row[key] >= 0
                    for key in ('train_loss', 'gradient_l2_norm_before_clip', 'step_seconds', 'peak_mlx_memory_bytes')),
                'Nonfinite/negative saved optimizer diagnostics')


def cursor(step):
    return {'next_optimizer_step': step, 'next_exposure': 2 * step,
            'bucket_exposures': {'anchor': (step + 1) // 2, 'expanded': 2 * step - (step + 1) // 2}}


def optimizer_state(path, step, expected, peak):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    moments = {'optimizer.' + name + '.' + moment: shape for name, shape in expected.items() for moment in ('m', 'v')}
    rng = sorted(key for key in data if key.startswith('rng.'))
    require(rng and rng == ['rng.' + str(i) for i in range(len(rng))] and
            set(data) == set(moments) | {'optimizer.step', 'optimizer.learning_rate'} | set(rng),
            'Missing/extra Adam moment or RNG state arrays')
    require(data['optimizer.step'].shape == () and np.issubdtype(data['optimizer.step'].dtype, np.integer) and
            int(data['optimizer.step']) == step, 'Saved optimizer.step mismatch')
    require(data['optimizer.learning_rate'].shape == () and
            float(data['optimizer.learning_rate']) == float(np.float32(peak if step == 0 else lr_at(step - 1, peak))),
            'Saved optimizer LR mismatch')
    for key, shape in moments.items():
        array = data[key]
        require(array.shape == shape and array.dtype == np.float32 and np.isfinite(array).all(),
                'Invalid optimizer moment: ' + key)
        if key.endswith('.v'):
            require((array >= 0).all(), 'Negative Adam second moment')
        if step == 0:
            require(not np.any(array), 'Nonzero initial optimizer moments')
    if step:
        require(any(np.any(data[key]) for key in moments), 'Final optimizer moments are all zero')
    for key in rng:
        require(data[key].dtype == np.uint32 and data[key].shape == (2,), 'Invalid saved MLX RNG key')
    return {'step': step, 'array_count': len(data), 'adam_moment_arrays': len(moments),
            'rng_arrays': len(rng), 'rng_sha256': fingerprint({key: data[key].tolist() for key in rng})}


def prepare_data(inputs, protocol):
    config = protocol['config']
    directory = Path(config['data_dir'])
    rows = inputs.rows(directory / 'train.jsonl', TRAIN_SHA)
    manifest = inputs.json(directory / 'manifest.json', MANIFEST_SHA)
    quality_path = Path('configs/coverage_v3/quality_filter.json')
    quality = inputs.json(quality_path, QUALITY_SHA)
    require(manifest['quality_filter_sha256'] == QUALITY_SHA and
            protocol['training_data_sha256'] == TRAIN_SHA and protocol['training_manifest_sha256'] == MANIFEST_SHA,
            'Unreviewed training/quality policy')
    records = inputs.rows(protocol['source_records_file'], protocol['source_records_sha256'])
    lookup = {x['task_id']: x for x in records}
    require(len(lookup) == len(records) == 1242 and len(rows) == 1049, 'Training/source count mismatch')
    source_map = {x['task_id']: {'record_hash': x['record_hash'], 'group_id': x['group_id']} for x in records}
    require(source_map == manifest['source_record_map'] and fingerprint(source_map) == protocol['source_record_map_sha256'],
            'Source record map mismatch')
    metadata = []
    for row in rows:
        source = lookup[row['task_id']]
        require(row['source_record_hash'] == source['record_hash'] and row['group_id'] == source['group_id'],
                'Training source identity mismatch')
        require(row['partition'] in PARTITIONS and (row['partition'] == 'anchor' or
                row['group_id'] not in quality['blocked_full_group_ids']), 'Blocked training group')
        source_name = source['source']['repo_id'] if isinstance(source['source'], dict) else source['source']
        metadata.append({key: row[key] for key in ('example_id', 'task_id', 'group_id', 'partition')} | {'source': source_name})
    require(len({x['example_id'] for x in metadata}) == len(rows) and
            Counter(x['partition'] for x in metadata) == {'anchor': 107, 'expanded': 942}, 'Training denominator mismatch')
    anchors = inputs.rows(protocol['anchor_training_file'], protocol['anchor_training_sha256'])
    anchor_rows = [x for x in rows if x['partition'] == 'anchor']
    require([x['example_id'] for x in anchors] == [x['example_id'] for x in anchor_rows] == manifest['anchor_example_ids'] and
            all(all(original[key] == row[key] for key in ('example_id', 'task_id', 'group_id', 'source_record_hash', 'prompt'))
                for original, row in zip(anchors, anchor_rows)), 'Original 107 anchors not preserved')
    require(fingerprint(metadata) == protocol['training_identity_sha256'] and
            fingerprint([{'example_id': x['example_id'], 'completion': x['completion']} for x in rows]) ==
            protocol['formatted_training_targets_sha256'], 'Training identity/target fingerprint mismatch')
    require(population(metadata) == protocol['dataset_statistics'], 'Dataset statistics mismatch')
    model_dir = Path(protocol['model_source']['local_dir'])
    for name, expected in protocol['model_files_sha256'].items():
        require(Path(name).name == name, 'Unsafe pinned model file')
        inputs.bind(model_dir / name, expected)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(inputs.root / model_dir), local_files_only=True, trust_remote_code=False)
    encoded = []
    for row in rows:
        user = [{'role': 'user', 'content': row['prompt']}]
        prefix = tokenizer.apply_chat_template(user, tokenize=True, return_dict=False, add_generation_prompt=True)
        tokens = tokenizer.apply_chat_template(user + [{'role': 'assistant', 'content': row['completion']}],
                                               tokenize=True, return_dict=False)
        require(tokens[:len(prefix)] == prefix and 1 <= len(prefix) < len(tokens) <= 1536,
                'Token budget/prompt prefix changed; truncation forbidden')
        encoded.append({'tokens': tokens, 'mask': [int(i >= len(prefix)) for i in range(1, len(tokens))],
                        'prompt_tokens': len(prefix)})
    require(fingerprint(encoded) == protocol['encoded_training_sha256'], 'Independent offline tokenization fingerprint mismatch')
    return metadata, encoded


def audit_adapter(inputs, directory, common=None):
    directory = Path(directory)
    saved = inputs.json(directory / 'protocol.json')
    protocol, digest = saved['protocol'], saved['sha256']
    require(fingerprint(protocol) == digest, 'Protocol fingerprint mismatch')
    config = protocol['config']
    require(inputs.json(config['model_source']) == protocol['model_source'], 'Pinned base source config mismatch')
    experiment = inputs.json('configs/coverage_v3/experiment_plan_reviewed.json')
    fixed = experiment['fixed_common_recipe'].copy()
    fixed.update(seed=config['seed'], learning_rate=config['learning_rate'])
    require(config == fixed and config['seed'] in (42, 7, 2026) and
            config['learning_rate'] in [x['learning_rate'] for x in experiment['candidate_recipes'].values()] and
            config['source_adapter_sha256'] == SOURCE_SHA and protocol['optimizer_steps'] == 1000 and
            experiment['quality_filter_sha256'] == QUALITY_SHA, 'Frozen training recipe mismatch')
    matches = [p.relative_to(inputs.root) for p in (inputs.root / 'configs/coverage_v3').glob('train_*reviewed*.json')
               if json.loads(p.read_text()) == config]
    require(matches, 'No exact frozen config file matches training protocol')
    for match in matches:
        inputs.bind(match)
    for name, expected in protocol['implementation_sha256'].items():
        inputs.bind(name, expected)
    source_dir = Path(config['source_adapter'])
    for name, expected in protocol['source_sft_adapter_files_sha256'].items():
        inputs.bind(source_dir / name, expected)
    require(protocol['source_sft_adapter_files_sha256']['adapters.safetensors'] == SOURCE_SHA,
            'Initialization source is not retained C42')
    source_protocol = inputs.json(source_dir / 'protocol.json')
    require(source_protocol['sha256'] == protocol['source_sft_protocol_sha256'] == fingerprint(source_protocol['protocol']),
            'Source C42 protocol changed')
    source_report = inputs.json(source_dir / 'report.json')
    require(source_report['complete'] is True and source_report['adapter_sha256'] == SOURCE_SHA and
            source_report['protocol_sha256'] == source_protocol['sha256'] and
            source_report['protocol'] == source_protocol['protocol'] and
            source_protocol['protocol']['model_source'] == protocol['model_source'], 'Source C42 report mismatch')
    base = inputs.json(Path(protocol['model_source']['local_dir']) / 'config.json')
    expected = topology(base)
    if common is None:
        metadata, encoded = prepare_data(inputs, protocol)
    else:
        metadata, encoded, previous_protocol = common
        invariant = [key for key in protocol if key not in ('config', 'plan_sha256', 'probe_example_id')]
        require(all(protocol[key] == previous_protocol[key] for key in invariant), 'Different data/source/base/implementation across runs')
        require({k:v for k,v in config.items() if k not in ('seed', 'learning_rate')} ==
                {k:v for k,v in previous_protocol['config'].items() if k not in ('seed', 'learning_rate')},
                'Configs differ beyond LR/seed')
    plan = plan_rows(metadata, config['seed'])
    require(fingerprint(plan) == protocol['plan_sha256'] and
            protocol['probe_example_id'] == metadata[plan[0]['indices'][0]]['example_id'], 'Exposure plan/probe mismatch')
    expected_rows = [expected_history_row(i, batch, metadata, encoded, config['learning_rate']) for i, batch in enumerate(plan)]
    curve = inputs.rows(directory / 'curve.jsonl')
    check_history(curve, expected_rows)
    report = inputs.json(directory / 'report.json')
    require(report['complete'] is True and report['completed_steps'] == report['planned_steps'] == 1000 and
            report['protocol'] == protocol and report['protocol_sha256'] == digest and report['training_curve'] == curve,
            'Final training report/protocol/history mismatch')
    source_arrays = tensors(inputs.bind(source_dir / 'adapters.safetensors', SOURCE_SHA))
    check_topology(source_arrays, expected)
    initialization = {'maximum_absolute_error': 0.0, 'trainable_parameters': 1_318_912,
                      'trainable_array_names': sorted(expected)}
    require(report['initialization_proof'] == initialization and report['trainable_lora_parameters'] == 1_318_912,
            'Initialization report topology mismatch')
    expected_steps = list(range(0, 1001, 100))
    actual_dirs = sorted(p.name for p in (inputs.root / directory / 'checkpoints').iterdir())
    require(actual_dirs == [f'step-{i:05d}' for i in expected_steps], 'Missing/extra/pending checkpoints')
    states, summaries = {}, []
    source_adapter_config = inputs.json(source_dir / 'adapter_config.json')
    require(source_adapter_config == {'model': protocol['model_source']['local_dir'], 'fine_tune_type': 'lora',
            'num_layers': 4, 'lora_parameters': {'rank': 8, 'scale': 16.0, 'dropout': 0.0}}, 'LoRA config mismatch')
    for step in expected_steps:
        folder = directory / 'checkpoints' / f'step-{step:05d}'
        state = inputs.json(folder / 'checkpoint.json')
        require(state['protocol_sha256'] == digest and state['step'] == step and state['data_cursor'] == cursor(step) and
                state['history'] == curve[:step] and state['initialization_proof'] == initialization and
                set(state['files_sha256']) == CHECKPOINT_FILES, 'Checkpoint state/history/cursor mismatch')
        for name, expected_sha in state['files_sha256'].items():
            inputs.bind(folder / name, expected_sha)
        require(inputs.json(folder / 'adapter_config.json') == source_adapter_config, 'Checkpoint adapter config changed')
        arrays = tensors(inputs.bind(folder / 'adapters.safetensors'))
        check_topology(arrays, expected)
        if step == 0:
            require(all(bitwise_equal(arrays[key], source_arrays[key]) for key in expected),
                    'Checkpoint0 differs bitwise from retained C42')
        require(state['initial_metrics'] == report['initial_metrics'] and
                state['metrics_history'] == [x for x in report['metrics_history'] if x['step'] <= step] and
                state['metrics_history'][-1] == {'step': step, **state['checkpoint_metrics']} and
                state['probe_loss'] == state['checkpoint_metrics']['probe_loss'], 'Checkpoint metric history mismatch')
        optimizer_summary = optimizer_state(inputs.bind(folder / 'training_state.npz'), step, expected, config['learning_rate'])
        summaries.append(optimizer_summary)
        states[step] = state
    final_arrays = tensors(inputs.bind(directory / 'adapters.safetensors'))
    check_topology(final_arrays, expected)
    changed = [name for name in sorted(expected) if not bitwise_equal(final_arrays[name], source_arrays[name])]
    require(changed, 'Final weights did not change from source')
    for name in ('adapters.safetensors', 'adapter_config.json'):
        inputs.bind(directory / name, states[1000]['files_sha256'][name])
    latest = inputs.json(directory / 'latest.json')
    require(latest == {'checkpoint': 'checkpoints/step-01000',
            'metadata_sha256': inputs.files[str(directory / 'checkpoints/step-01000/checkpoint.json')]}, 'Latest checkpoint pointer mismatch')
    require(inputs.json(directory / 'finalization.json') == {
        'schema_version': 1, 'protocol_sha256': digest, 'checkpoint': latest['checkpoint'],
        'checkpoint_metadata_sha256': latest['metadata_sha256'],
        'files_sha256': {name: inputs.files[str(directory / name)] for name in ROOT_FILES}}, 'Finalization receipt mismatch')
    exposures = [metadata[i] for batch in plan for i in batch['indices']]
    totals = {'total_examples_seen': 2000, 'training_policy_response_forwards': 2000,
              'total_actual_completion_tokens': sum(x['completion_tokens'] for x in curve),
              'training_forward_input_tokens': sum(x['input_tokens'] for x in curve)}
    require(all(report.get(k) == v for k,v in totals.items()) and
            report['dataset_statistics'] == population(metadata) and report['exposure_statistics'] == population(exposures) and
            report['exposure_partition_counts'] == {'anchor': 500, 'expanded': 1500} and report['actual_replay_exposure_fraction'] == 0.25 and
            report['training_examples'] == 1049 and report['unique_training_tasks'] == report['unique_training_groups'] == 1002 and
            report['maximum_sequence_tokens'] == max(len(x['tokens']) for x in encoded) and report['truncated_examples'] == 0 and
            report['final_metrics'] == states[1000]['checkpoint_metrics'] and report['adapter_bytes'] == inputs.path(directory / 'adapters.safetensors').stat().st_size and
            report['adapter_sha256'] == inputs.files[str(directory / 'adapters.safetensors')], 'Final report accounting mismatch')
    require(all(report[key] is True for key in ('source_adapter_unchanged', 'base_and_tokenizer_files_unchanged', 'training_input_files_unchanged')) and
            report['source_sft_adapter_sha256'] == SOURCE_SHA and report['source_sft_protocol_sha256'] == source_protocol['sha256'] and
            report['probe_example_id'] == protocol['probe_example_id'] and report['checkpoint_selection'] == protocol['checkpoint_selection'] and
            report['resume_events'] == states[1000]['resume_events'] and
            type(report['final_reload_probe_loss_error']) in (int, float) and math.isfinite(report['final_reload_probe_loss_error']) and
            0 <= report['final_reload_probe_loss_error'] <= 1e-5, 'Final provenance/probe evidence mismatch')
    require(report['training_step_seconds'] == sum(x['step_seconds'] for x in curve) and
            report['peak_mlx_memory_bytes'] == max(x['peak_mlx_memory_bytes'] for x in curve), 'Saved compute accounting mismatch')
    summary = {'adapter': str(directory), 'status': 'pass', 'seed': config['seed'], 'learning_rate': config['learning_rate'],
               'protocol_sha256': digest, 'adapter_sha256': report['adapter_sha256'], 'steps': 1000,
               'checkpoint0_bitwise_equal_source': True, 'changed_final_arrays': len(changed),
               'trainable_array_count': 56, 'trainable_parameter_count': 1_318_912, 'layers': [24,25,26,27],
               'training_rows': 1049, 'source_records': 1242, 'exposures': {'anchor': 500, 'expanded': 1500},
               'history_rows': len(curve), **totals, 'checkpoints': summaries,
               'export_bitwise_equal_final_checkpoint': True, 'optimizer_and_rng_saved': True}
    return summary, final_arrays, (metadata, encoded, protocol)


def self_test():
    import tempfile
    import unittest
    class AuditTests(unittest.TestCase):
        def test_plan_seed_and_denominators(self):
            data = [{'partition': 'anchor'}] * 107 + [{'partition': 'expanded'}] * 942
            a = plan_rows(data,42)
            self.assertEqual(a, plan_rows(data,42))
            self.assertNotEqual(a, plan_rows(data,7))
            self.assertEqual(Counter(p for batch in a for p in batch['partitions']), {'anchor':500,'expanded':1500})
            self.assertEqual(cursor(1000)['next_optimizer_step'],1000)
        def test_history_refuses_semantic_tamper(self):
            target = {'step':1,'input_tokens':100,'example_ids':['one'],'learning_rate':1e-5}
            row = target | dict(train_loss=.1, gradient_l2_norm_before_clip=1., step_seconds=1., peak_mlx_memory_bytes=1)
            check_history([row],[target])
            for key,value in [('input_tokens',101),('example_ids',['two']),('learning_rate',1e-4),('train_loss',float('nan'))]:
                with self.assertRaises(ValueError):
                    check_history([row | {key:value}],[target])
        def test_safetensors_bounds_and_bitwise(self):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'a.safetensors'
                def write(stop):
                    header=json.dumps({'a':{'dtype':'F32','shape':[2], 'data_offsets':[0,stop]}}).encode()
                    path.write_bytes(struct.pack('<Q',len(header))+header+np.array([0.,-0.],dtype='<f4').tobytes())
                write(8)
                value=tensors(path)['a']
                self.assertFalse(bitwise_equal(value, np.array([0.,0.],dtype=np.float32)))
                write(12)
                with self.assertRaises(ValueError): tensors(path)
        def test_optimizer_refuses_step_and_missing_rng(self):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'s.npz'
                data={'optimizer.a.m':np.zeros((2,),dtype=np.float32), 'optimizer.a.v':np.zeros((2,),dtype=np.float32),
                      'optimizer.step':np.array(0,dtype=np.uint64), 'optimizer.learning_rate':np.array(1e-5,dtype=np.float32),
                      'rng.0':np.array([1,2],dtype=np.uint32)}
                np.savez(path,**data)
                optimizer_state(path,0,{'a':(2,)},1e-5)
                with self.assertRaises(ValueError): optimizer_state(path,1,{'a':(2,)},1e-5)
                del data['rng.0'];np.savez(path,**data)
                with self.assertRaises(ValueError): optimizer_state(path,0,{'a':(2,)},1e-5)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AuditTests))
    require(result.wasSuccessful(), 'CPU audit self-tests failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--adapter',action='append',type=Path)
    parser.add_argument('--report',type=Path,default=Path('reports/coverage_v3/training_artifact_audit.json'))
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
        if not args.adapter: return
    require(args.adapter and len(set(args.adapter)) == len(args.adapter), 'Provide unique --adapter paths')
    inputs=Inputs(args.root)
    summaries,weights,common=[],[],None
    for directory in args.adapter:
        summary,arrays,common=audit_adapter(inputs,directory,common)
        summaries.append(summary); weights.append(arrays)
    differences=[]
    for i in range(len(weights)):
        for j in range(i+1,len(weights)):
            changed=sum(not bitwise_equal(weights[i][k],weights[j][k]) for k in weights[i])
            require(changed, 'Two independent runs have identical final weights')
            differences.append({'left':summaries[i]['adapter'],'right':summaries[j]['adapter'],'different_arrays':changed})
    inputs.unchanged()
    report={'schema_version':1,'status':'pass','scope':'CPU-only saved-training-artifact consistency; no model execution, data-code execution, evaluator or final-output reading',
            'audit_script_sha256':sha256(__file__),'adapters':summaries,'pairwise_final_weight_differences':differences,
            'pinned_data_sha256':TRAIN_SHA,'pinned_manifest_sha256':MANIFEST_SHA,'pinned_quality_policy_sha256':QUALITY_SHA,
            'source_c42_sha256':SOURCE_SHA,'inputs_sha256':dict(sorted(inputs.files.items())),
            'audit_input_files_unchanged':True,'limitations':[
                'This checks persisted consistency and bitwise evidence; it cannot independently prove the claimed forward/backward computations happened.',
                'Saved loss/probe/gradient values are checked for finiteness and consistency, not recomputed.',
                'No held-out performance or semantic teacher-correctness claim is made.',
                'RNG keys may remain unchanged with dropout0; saved valid RNG state, not a forced change, is required.']}
    output=args.report if args.report.is_absolute() else Path(__file__).resolve().parents[1]/args.report
    require(not output.is_symlink() and output.resolve() not in [inputs.root/p for p in inputs.files], 'Report would overwrite an input')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'pass','adapters':len(summaries),'report':str(output),
                      'completed_steps':[x['steps'] for x in summaries],'actual_completion_tokens':[x['total_actual_completion_tokens'] for x in summaries]}))


if __name__=='__main__':
    main()
