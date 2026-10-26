"""Validated optional supervision weights for the known synthetic repair span."""

import math


def repair_weights(mask, focus, weight):
    if (not isinstance(weight, (int, float)) or isinstance(weight, bool)
            or not math.isfinite(weight) or weight < 1):
        raise ValueError('Repair weight must be finite and at least one')
    if (len(mask) != len(focus) or not any(focus)
            or any(x not in (0, 1) for x in mask + focus)
            or any(on and not allowed for on, allowed in zip(focus, mask))):
        raise ValueError('Repair positions must be a nonempty subset of completion positions')
    return [weight if on else allowed for allowed, on in zip(mask, focus)]
