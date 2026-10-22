"""Check the MLX backend without loading model weights."""

import importlib.metadata
import json

import mlx.core as mx


def main():
    value = mx.sum(mx.array([1., 2., 3.]) ** 2)
    mx.eval(value)
    result = {
        'mlx': importlib.metadata.version('mlx'),
        'mlx_lm': importlib.metadata.version('mlx-lm'),
        'metal_available': mx.metal.is_available(),
        'tensor_check': value.item(),
    }
    print(json.dumps(result, indent=2))
    if not result['metal_available'] or result['tensor_check'] != 14.:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
