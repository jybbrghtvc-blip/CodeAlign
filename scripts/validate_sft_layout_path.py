"""Verify the new layout option preserves the prior verbatim training path."""

import json
from pathlib import Path

import mlx.core as mx


def main():
    mx.set_default_device(mx.cpu)
    previous = json.loads(Path('reports/sft_v6_data_expansion_training.json').read_text())
    root = Path('adapters/sft_v7_verbatim_validation')
    current = json.loads((root / 'report.json').read_text())
    if current['completed_steps'] != 60 or current['complete']:
        raise RuntimeError('Expected the fixed control stopped after sixty updates')
    for key in ('initial_metrics',):
        if current[key] != previous[key]:
            raise RuntimeError('Control initialization differs')
    for key in ('plan_sha256', 'training_data_sha256', 'formatted_training_targets_sha256'):
        if current['protocol'][key] != previous['protocol'][key]:
            raise RuntimeError('Control plan or targets differ')
    for a, b in zip(previous['training_curve'][:60], current['training_curve']):
        for key in ('step', 'epoch', 'train_loss', 'learning_rate', 'gradient_l2_norm_before_clip',
                    'completion_tokens', 'supervision_weight_sum', 'examples', 'example_ids'):
            if a[key] != b[key]:
                raise RuntimeError('Control update differs: ' + key)
    old_folder = Path('adapters/sft_v6_data_expansion/checkpoints/step-00060')
    new_folder = root / 'checkpoints/step-00060'
    errors = {}
    for name in ('adapters.safetensors', 'training_state.npz'):
        a, b = mx.load(str(old_folder / name)), mx.load(str(new_folder / name))
        if a.keys() != b.keys():
            raise RuntimeError('Control array keys differ')
        if not all(a[key].shape == b[key].shape and a[key].dtype == b[key].dtype
                   and mx.all(a[key] == b[key]).item() for key in a):
            raise RuntimeError('Control array values differ')
        errors[name] = 0
    report = {'purpose': 'engineering parity, not the v7 experiment checkpoint or an additional model selection',
              'control_updates': 60, 'initial_metrics_exact_match': True,
              'all_sixty_update_losses_gradients_order_and_rates_exact_match': True,
              'target_and_plan_fingerprints_equal': True, 'array_max_errors': errors,
              'old_training_protocol_sha256': previous['protocol_sha256'],
              'new_control_protocol_sha256': current['protocol_sha256']}
    Path('reports/sft_v7_verbatim_path_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
