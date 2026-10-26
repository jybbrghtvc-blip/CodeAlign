"""Alignment helpers shared by training and its preflight checks."""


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
