"""Resume the complete frozen SFT acceptance workflow, stopping on any failure."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codealign.public_reports import confirmation_summary


def run(script, arguments, output=None, resumable=False):
    command = [sys.executable, str(ROOT / 'scripts' / script), *map(str, arguments)]
    if resumable and output is not None and (Path(output) / 'protocol.json').exists():
        command.append('--resume')
    print('Running:', ' '.join(command[1:]), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('data', 'train', 'evaluate', 'fit', 'all'), default='all')
    parser.add_argument('--report-dir', type=Path, default=Path('outputs/sft_acceptance_reports'))
    args = parser.parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    models = {'s42': 'adapters/sft_v7_source_layout', 's7': 'adapters/sft_v7_seed_7',
              's2026': 'adapters/sft_v7_seed_2026'}
    train_configs = {'s42': 'configs/sft_v7_source_layout.json', 's7': 'configs/sft_v7_seed_7.json',
                     's2026': 'configs/sft_v7_seed_2026.json'}
    if args.stage in ('data', 'all'):
        for partition, selection in [('primary', 'configs/confirmation_v1_selection.json'),
                                     ('supplemental', 'configs/sft_closure_additional_selection.json')]:
            local_report = Path(f'data/sft_confirmation_{partition}_v1/full_review_report.json')
            run('build_sft_confirmation.py', ['--selection', selection, '--partition', partition,
                '--output', f'data/sft_confirmation_{partition}_v1',
                '--report', local_report])
            public = confirmation_summary(json.loads(local_report.read_text()))
            (args.report_dir / f'sft_confirmation_{partition}_data.json').write_text(
                json.dumps(public, ensure_ascii=False, indent=2) + '\n')
    if args.stage in ('train', 'all'):
        for name, adapter in models.items():
            run('train_sft.py', ['--config', train_configs[name], '--output', adapter], adapter, True)
            source = Path(adapter) / 'report.json'
            report = json.loads(source.read_text())
            if not report['complete']:
                raise RuntimeError('Training has not completed')
            destination = ('sft_v7_source_layout_training.json' if name == 's42'
                           else f'sft_v7_seed_{7 if name == "s7" else 2026}_training.json')
            shutil.copyfile(source, args.report_dir / destination)
    if args.stage in ('evaluate', 'all'):
        pilot = {
            'base': ('configs/eval_dev_pilot.json', 'outputs/base_dev_pilot_v1', 'base_dev_pilot.json'),
            's42': ('configs/eval_sft_v7_source_layout.json', 'outputs/sft_v7_source_layout_dev_pilot', 'sft_v7_source_layout_dev_pilot.json'),
            's7': ('configs/eval_sft_v7_seed_7.json', 'outputs/sft_v7_seed_7_dev_pilot', 'sft_v7_seed_7_dev_pilot.json'),
            's2026': ('configs/eval_sft_v7_seed_2026.json', 'outputs/sft_v7_seed_2026_dev_pilot', 'sft_v7_seed_2026_dev_pilot.json'),
        }
        for config, output, published in pilot.values():
            run('evaluate_repairs.py', ['--config', config, '--output', output], output, True)
            shutil.copyfile(Path(output) / 'report.json', args.report_dir / published)
        for partition in ('primary', 'supplemental'):
            for name in ('base', *models):
                output = f'outputs/confirmation_{partition}_{name}'
                run('evaluate_repairs.py', ['--config', f'configs/eval_confirmation_{partition}_{name}.json',
                                            '--output', output], output, True)
                shutil.copyfile(Path(output) / 'report.json',
                                args.report_dir / f'confirmation_{partition}_{name}.json')
    if args.stage in ('fit', 'all'):
        for name, adapter in models.items():
            tag = 'v7' if name == 's42' else 'v7_seed_' + ('7' if name == 's7' else '2026')
            output = f'outputs/sft_train_diagnosis_{tag}'
            run('diagnose_sft_training.py', ['--adapter', adapter, '--data-dir', 'data/sft_curated_v2',
                '--completion-format', 'python_fence', '--output', output], output, True)
            shutil.copyfile(Path(output) / 'report.json', args.report_dir / f'sft_train_diagnosis_{tag}.json')
    print('SFT acceptance workflow stage completed:', args.stage, flush=True)


if __name__ == '__main__':
    main()
