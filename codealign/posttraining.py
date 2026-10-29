"""Auditable preference objectives and immutable-reference utilities.

All program strings remain data. This module never executes dataset code.
"""

import ast
import math
import random

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from codealign.evaluation import fingerprint, text_sha256
from codealign.objectives import completion_logps, dpo_loss
from codealign.sft import completion_loss


RETAINED_SFT_SHA256 = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'


def validate_pairs(rows, source_rows):
    """Require unique pair/example IDs and membership in source training only."""
    if not rows:
        raise ValueError('Preference training requires nonempty pairs')
    source = {row['task_id']: row for row in source_rows}
    if len(source) != len(source_rows):
        raise ValueError('Source training IDs must be unique')
    for key in ('pair_id', 'example_id'):
        ids = [row.get(key) for row in rows]
        if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
            raise ValueError('Preference ' + key + ' must be nonempty and unique')
    for row in rows:
        original = source.get(row.get('task_id'))
        if (original is None or row.get('group_id') != original['group_id']
                or row.get('source_record_hash') != original['record_hash']):
            raise ValueError('Preference row is not from the pinned source training partition')
        if not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
            raise ValueError('Preference prompt must be nonempty text')
        if row.get('prompt_sha256', text_sha256(row['prompt'])) != text_sha256(row['prompt']):
            raise ValueError('Preference prompt checksum mismatch')
        for field in ('chosen', 'rejected'):
            value = row.get(field)
            if (not isinstance(value, str) or not value.startswith('```python\n')
                    or not value.endswith('\n```') or value.count('```') != 2):
                raise ValueError('Completions must already use one canonical Python fence')
            ast.parse(value[len('```python\n'):-len('\n```')])
        if row['chosen'] == row['rejected']:
            raise ValueError('Chosen and rejected completions must differ')


def fixed_pair_plan(size, epochs, accumulation_steps, seed, max_steps):
    """Carry seeded epoch remainders forward; every update has a full batch.

    This gives exactly 480 response forwards for 120 DPO or 240 chosen-SFT
    updates with accumulation=2, even when the pair count is odd.
    """
    if any(type(value) is not int or value < 1 for value in (size, epochs, accumulation_steps, max_steps)):
        raise ValueError('Pair plan lengths must be positive integers')
    if size * epochs < accumulation_steps * max_steps:
        raise ValueError('Not enough declared epochs for the full fixed-update pair stream')
    stream = []
    for epoch in range(epochs):
        order = list(range(size))
        random.Random(seed + epoch).shuffle(order)
        stream.extend((index, epoch + 1) for index in order)
    plan = []
    for start in range(0, accumulation_steps * max_steps, accumulation_steps):
        chunk = stream[start:start + accumulation_steps]
        plan.append({'indices': [index for index, _ in chunk], 'example_epochs': [epoch for _, epoch in chunk],
                     'epoch': chunk[0][1]})
    return plan


def sequence_logp(model, example):
    tokens = mx.array(example['tokens'])
    logits = model(tokens[:-1][None, :]).astype(mx.float32)
    return completion_logps(logits, tokens[1:][None, :], mx.array(example['mask'], dtype=mx.float32)[None, :])[0]


def preference_loss(model, pair, beta=.1):
    return dpo_loss(sequence_logp(model, pair['chosen'])[None], sequence_logp(model, pair['rejected'])[None],
                    mx.array([pair['reference_chosen_logp']], dtype=mx.float32),
                    mx.array([pair['reference_rejected_logp']], dtype=mx.float32), beta)


def chosen_loss(model, pair):
    return completion_loss(model, pair['chosen'])


def objective_usage(pairs, objective):
    if objective not in ('dpo', 'sft'):
        raise ValueError('Unknown preference-training objective')
    examples = [pair[side] for pair in pairs for side in (('chosen', 'rejected') if objective == 'dpo' else ('chosen',))]
    return {'pairs': len(pairs), 'response_forwards': len(examples),
            'completion_tokens': sum(sum(example['mask']) for example in examples),
            'input_tokens': sum(len(example['tokens']) - 1 for example in examples)}


def accumulate_objective(model, pairs, grad_fn, objective):
    """DPO averages pairs; chosen-SFT averages supervised completion tokens."""
    if not pairs or objective not in ('dpo', 'sft'):
        raise ValueError('Nonempty pairs and a known objective are required')
    accumulated, loss_sum, denominator = None, mx.array(0.), 0
    for pair in pairs:
        weight = 1 if objective == 'dpo' else sum(pair['chosen']['mask'])
        if weight <= 0:
            raise ValueError('Empty chosen completion')
        loss, grads = grad_fn(model, pair)
        weighted = tree_map(lambda value: value * weight, grads)
        accumulated = weighted if accumulated is None else tree_map(lambda a, b: a + b, accumulated, weighted)
        loss_sum = loss_sum + loss * weight
        denominator += weight
        mx.eval(loss_sum, accumulated)
    return loss_sum / denominator, tree_map(lambda value: value / denominator, accumulated), denominator


def verify_lora_initialization(model, expected):
    actual = dict(tree_flatten(model.trainable_parameters()))
    if not actual or set(actual) != set(expected) or any('.lora_' not in name for name in actual):
        raise ValueError('Only the exact retained LoRA arrays may be trainable')
    maximum = 0.
    for name, value in actual.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError('Retained LoRA shape/dtype mismatch: ' + name)
        error = mx.max(mx.abs(value - expected[name])).item()
        if not math.isfinite(error) or error != 0:
            raise ValueError('Policy was not initialized from the retained SFT weights: ' + name)
        maximum = max(maximum, error)
    return {'maximum_absolute_error': maximum, 'trainable_parameters': sum(value.size for value in actual.values()),
            'trainable_array_names': sorted(actual)}


def reference_entries(model, pairs):
    model.eval()
    entries = []
    for pair in pairs:
        chosen, rejected = sequence_logp(model, pair['chosen']).item(), sequence_logp(model, pair['rejected']).item()
        if not math.isfinite(chosen) or not math.isfinite(rejected):
            raise ValueError('Nonfinite starting-SFT reference log probability')
        entries.append({'pair_id': pair['pair_id'], 'chosen_logp': chosen, 'rejected_logp': rejected,
                        'chosen_completion_tokens': sum(pair['chosen']['mask']),
                        'rejected_completion_tokens': sum(pair['rejected']['mask'])})
        mx.clear_cache()
    return entries


def validate_reference_cache(cache, key, pairs):
    if (cache.get('schema_version') != 1 or cache.get('key') != key or cache.get('key_sha256') != fingerprint(key)
            or cache.get('entries_sha256') != fingerprint(cache.get('entries'))):
        raise ValueError('Reference cache identity/content fingerprint mismatch')
    entries = cache['entries']
    if [row.get('pair_id') for row in entries] != [pair['pair_id'] for pair in pairs]:
        raise ValueError('Reference cache pair order mismatch')
    for pair, entry in zip(pairs, entries):
        for side in ('chosen', 'rejected'):
            if (type(entry.get(side + '_logp')) not in (float, int) or not math.isfinite(entry[side + '_logp'])
                    or entry.get(side + '_completion_tokens') != sum(pair[side]['mask'])):
                raise ValueError('Reference cache has invalid scores or completion lengths')
    cost, usage = cache.get('creation_cost', {}), objective_usage(pairs, 'dpo')
    if (any(cost.get(name) != usage[name] for name in ('response_forwards', 'completion_tokens', 'input_tokens'))
            or type(cost.get('seconds')) not in (int, float) or not math.isfinite(cost['seconds']) or cost['seconds'] < 0):
        raise ValueError('Reference cache creation-cost metadata mismatch')
    return entries


def bind_reference(pairs, entries):
    return [{**pair, 'reference_chosen_logp': entry['chosen_logp'], 'reference_rejected_logp': entry['rejected_logp']}
            for pair, entry in zip(pairs, entries)]


def initial_alignment(actual, reference, beta=.1, tolerance=1e-5):
    if not actual or [row['pair_id'] for row in actual] != [row['pair_id'] for row in reference]:
        raise ValueError('Initial reference/policy pair identity mismatch')
    delta = max(abs(a[side + '_logp'] - r[side + '_logp'])
                for a, r in zip(actual, reference) for side in ('chosen', 'rejected'))
    losses = []
    for a, r in zip(actual, reference):
        margin = (a['chosen_logp'] - a['rejected_logp']) - (r['chosen_logp'] - r['rejected_logp'])
        scaled = -beta * margin
        losses.append(max(scaled, 0.) + math.log1p(math.exp(-abs(scaled))))
    loss = sum(losses) / len(losses)
    if not math.isfinite(delta) or not math.isfinite(loss) or delta >= tolerance or abs(loss - math.log(2)) >= tolerance:
        raise ValueError('Initial policy/reference mismatch; retained SFT or immutable reference is wrong')
    return {'maximum_absolute_delta': delta, 'dpo_loss': loss}


def pair_metrics(model, pairs, objective, beta=.1):
    model.eval()
    chosen_sum, chosen_tokens, losses, margins, chosen_rewards, rejected_rewards = 0., 0, [], [], [], []
    for pair in pairs:
        chosen = sequence_logp(model, pair['chosen']).item()
        rejected = sequence_logp(model, pair['rejected']).item()
        margin = (chosen - rejected) - (pair['reference_chosen_logp'] - pair['reference_rejected_logp'])
        # Stable scalar softplus(-beta*margin), used only for reporting.
        scaled = -beta * margin
        losses.append(max(scaled, 0.) + math.log1p(math.exp(-abs(scaled))))
        chosen_sum += chosen
        chosen_tokens += sum(pair['chosen']['mask'])
        margins.append(margin)
        chosen_rewards.append(beta * (chosen - pair['reference_chosen_logp']))
        rejected_rewards.append(beta * (rejected - pair['reference_rejected_logp']))
        mx.clear_cache()
    metrics = {'chosen_ce': -chosen_sum / chosen_tokens, 'dpo_loss': sum(losses) / len(losses),
               'relative_margin_mean': sum(margins) / len(margins),
               'relative_margin_positive_fraction': sum(value > 0 for value in margins) / len(margins),
               'chosen_reward_mean': sum(chosen_rewards) / len(chosen_rewards),
               'rejected_reward_mean': sum(rejected_rewards) / len(rejected_rewards)}
    metrics['loss'] = metrics['dpo_loss'] if objective == 'dpo' else metrics['chosen_ce']
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError('Nonfinite preference diagnostics')
    return metrics
