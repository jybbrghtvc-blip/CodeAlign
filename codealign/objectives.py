"""MLX objectives, not a complete trainer. The caller shifts tokens/masks.

Reject empty completions in data validation; keep the DPO reference immutable.
"""

import math

import mlx.core as mx


def completion_logps(logits: mx.array, targets: mx.array, mask: mx.array) -> mx.array:
    """Sum completion log probabilities; exclude prompt and padding.

    Shapes: logits [B,T,V], targets and binary mask [B,T]. Pair logits[:, :-1]
    with input_ids[:, 1:] and shift the mask identically before calling.
    Uses sums, as in original DPO, rather than length-normalized averages.
    """
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or mask.shape != targets.shape:
        raise ValueError("Expected logits [B,T,V] and targets/mask [B,T]")
    selected = mx.take_along_axis(logits, targets[..., None], axis=-1).squeeze(-1)
    logps = selected - mx.logsumexp(logits, axis=-1)
    return mx.sum(logps * mask, axis=-1)


def sft_loss(logits: mx.array, targets: mx.array, mask: mx.array) -> mx.array:
    """Completion-only token-weighted cross entropy.

    A denominator guard keeps empty microbatches finite. Data validation must
    still reject empty completions before training.
    """
    return -mx.sum(completion_logps(logits, targets, mask)) / mx.maximum(mx.sum(mask), 1)


def dpo_loss(
    policy_chosen: mx.array,
    policy_rejected: mx.array,
    reference_chosen: mx.array,
    reference_rejected: mx.array,
    beta: float = 0.1,
) -> mx.array:
    """Original DPO logistic loss, with constant reference log probabilities."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    arrays = (policy_chosen, policy_rejected, reference_chosen, reference_rejected)
    if policy_chosen.ndim != 1 or policy_chosen.size == 0 or any(
        value.shape != policy_chosen.shape for value in arrays
    ):
        raise ValueError("DPO scores must be nonempty vectors with matching shapes")
    reference_margin = mx.stop_gradient(reference_chosen - reference_rejected)
    margin = (policy_chosen - policy_rejected) - reference_margin
    return mx.mean(mx.logaddexp(mx.zeros_like(margin), -beta * margin))
