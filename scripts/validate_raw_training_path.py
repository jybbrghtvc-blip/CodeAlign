"""Check that the refactored raw-target path reproduces historical step four."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx

from codealign.evaluation import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', type=Path, default=Path('adapters/sft_v2_raw_validation'))
    parser.add_argument('--report', type=Path, default=Path('reports/sft_v2_raw_path_validation.json'))
    args = parser.parse_args()
    mx.set_default_device(mx.cpu)
    old = json.loads(Path('reports/sft_v1_training.json').read_text())
    new = json.loads((args.validation / 'report.json').read_text())
    if new['completed_steps'] != 4 or new['complete'] or new['protocol']['plan_sha256'] != old['protocol']['plan_sha256']:
        raise RuntimeError('Expected the same plan stopped after four updates')
    if new['initial_metrics'] != old['initial_metrics']:
        raise RuntimeError('Initial losses differ')
    for before, after in zip(old['training_curve'][:4], new['training_curve']):
        for key in ('step', 'epoch', 'train_loss', 'learning_rate', 'gradient_l2_norm_before_clip',
                    'completion_tokens', 'examples', 'example_ids'):
            if before[key] != after[key]:
                raise RuntimeError(f'Raw training path differs: {key}')
    original = Path('adapters/sft_v1/checkpoints/step-00004')
    validation = args.validation / 'checkpoints/step-00004'
    left = mx.load(str(original / 'adapters.safetensors'))
    right = mx.load(str(validation / 'adapters.safetensors'))
    if left.keys() != right.keys():
        raise RuntimeError('LoRA parameter names differ')
    error = max(mx.max(mx.abs(left[key] - right[key])).item() for key in left)
    if error != 0:
        raise RuntimeError('LoRA parameters differ')
    left_state = mx.load(str(original / 'training_state.npz'))
    right_state = mx.load(str(validation / 'training_state.npz'))
    if left_state.keys() != right_state.keys() or not all(mx.all(left_state[key] == right_state[key]).item() for key in left_state):
        raise RuntimeError('Optimizer or random state differs')
    report = {
        'purpose': 'engineering parity check, separate from the planned 60-step format experiment',
        'validation_optimizer_updates': 4, 'initial_metrics_exact_match': True,
        'first_four_update_losses_gradients_and_order_exact_match': True,
        'lora_parameter_max_error': error, 'optimizer_and_rng_array_values_exact_match': True,
        'checkpoint_adapter_file_sha256_equal': file_sha256(original / 'adapters.safetensors') == file_sha256(validation / 'adapters.safetensors'),
        'raw_validation_protocol_sha256': new['protocol_sha256'], 'historical_v1_protocol_sha256': old['protocol_sha256'],
    }
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
