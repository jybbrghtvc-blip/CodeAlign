"""Completion-only gradient accumulation and restorable MLX training state."""

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from codealign.objectives import sft_loss


def completion_loss(model, example):
    tokens = mx.array(example['tokens'])
    inputs, targets = tokens[:-1][None, :], tokens[1:][None, :]
    mask = mx.array(example.get('weights', example['mask']), dtype=mx.float32)[None, :]
    return sft_loss(model(inputs).astype(mx.float32), targets, mask)


def accumulate_gradients(model, examples, loss_and_grad):
    if not examples:
        raise ValueError('At least one microbatch is required')
    total_tokens, loss_sum, accumulated = 0, mx.array(0.0), None
    for example in examples:
        count = sum(example.get('weights', example['mask']))
        if count <= 0:
            raise ValueError('Empty completion microbatch')
        loss, grads = loss_and_grad(model, example)
        weighted = tree_map(lambda value: value * count, grads)
        accumulated = weighted if accumulated is None else tree_map(lambda left, right: left + right, accumulated, weighted)
        loss_sum = loss_sum + loss * count
        total_tokens += count
        mx.eval(loss_sum, accumulated)
    return loss_sum / total_tokens, tree_map(lambda value: value / total_tokens, accumulated), total_tokens


def save_training_state(path, optimizer):
    arrays = {'optimizer.' + key: value for key, value in tree_flatten(optimizer.state)}
    arrays.update({'rng.' + str(i): value for i, value in enumerate(mx.random.state)})
    mx.eval(arrays)
    mx.savez(str(path), **arrays)
    restored = mx.load(str(path))
    if restored.keys() != arrays.keys() or any(not mx.all(restored[key] == value).item() for key, value in arrays.items()):
        raise RuntimeError('Training state did not round-trip exactly')


def restore_training_state(path, optimizer):
    arrays = mx.load(str(Path(path)))
    optimizer.state = tree_unflatten({key.removeprefix('optimizer.'): value
                                     for key, value in arrays.items() if key.startswith('optimizer.')})
    rng = {int(key.removeprefix('rng.')): value for key, value in arrays.items() if key.startswith('rng.')}
    if not rng or set(rng) != set(range(len(rng))):
        raise RuntimeError('Missing or invalid random-generator state')
    if len(mx.random.state) != len(rng):
        raise RuntimeError('Random-generator state shape changed')
    # MLX 0.32 exposes a thread-local state proxy, not an assignable list.
    for index in range(len(rng)):
        mx.random.state[index][:] = rng[index]
    mx.eval(optimizer.state, list(mx.random.state))
