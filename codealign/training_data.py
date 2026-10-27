"""Alignment helpers shared by training and its preflight checks."""

import math
import random


def target_mask(token_count: int, prompt_length: int) -> list[int]:
    """Mask for logits on tokens[:-1] predicting tokens[1:].

    The first completion token has full-sequence index prompt_length, so its
    supervised logit has index prompt_length - 1. EOS is also supervised.
    """
    if type(token_count) is not int or type(prompt_length) is not int:
        raise ValueError('lengths must be integers')
    if not 1 <= prompt_length < token_count:
        raise ValueError('a nonempty prompt and completion are required')
    return [int(target_index >= prompt_length) for target_index in range(1, token_count)]


def format_completion(completion, mode='raw_python'):
    """Change only the outer presentation; preserve the module body verbatim."""
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError('Completion must be a nonempty string')
    if mode == 'raw_python':
        return completion
    if mode == 'python_fence':
        if '```' in completion:
            raise ValueError('Nested code fences are ambiguous under the fixed evaluator')
        return '```python\n' + completion + '\n```'
    raise ValueError(f'Unsupported completion format: {mode}')


def encode_completion(tokenizer, prompt, completion, max_seq_length):
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(completion, str) or not completion.strip():
        raise ValueError('A nonempty prompt and completion are required')
    messages = [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': completion}]
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, return_dict=False, add_generation_prompt=True)
    if tokens[:len(prefix)] != prefix:
        raise ValueError('Training sequence does not preserve the inference prompt prefix')
    if len(tokens) > max_seq_length:
        raise ValueError('Sequence exceeds the budget; truncation is disabled')
    return {'tokens': tokens, 'mask': target_mask(len(tokens), len(prefix)), 'prompt_tokens': len(prefix)}


def training_plan(size, epochs, accumulation_steps, seed, max_steps=None):
    if any(type(value) is not int or value < 1 for value in (size, epochs, accumulation_steps)):
        raise ValueError('Dataset size, epochs and accumulation must be positive integers')
    plan = []
    for epoch in range(epochs):
        order = list(range(size))
        random.Random(seed + epoch).shuffle(order)
        for index in range(0, size, accumulation_steps):
            plan.append({'epoch': epoch + 1, 'indices': order[index:index + accumulation_steps]})
    if max_steps is not None:
        if type(max_steps) is not int or not 1 <= max_steps <= len(plan):
            raise ValueError('Step budget must be a positive integer within the epoch plan')
        return plan[:max_steps]
    return plan


def learning_rate_at(step, total_steps, warmup_steps, peak, end_ratio):
    if not 0 <= step < total_steps or not 0 < warmup_steps < total_steps:
        raise ValueError('Invalid schedule step or warmup length')
    if not math.isfinite(peak) or peak <= 0 or not 0 < end_ratio <= 1:
        raise ValueError('Invalid learning-rate settings')
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    fraction = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return peak * (end_ratio + (1 - end_ratio) * .5 * (1 + math.cos(math.pi * fraction)))
