"""Run a bounded, predeclared checkpoint search on previously used development tasks."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import verify_adapter
from analyze_sft_improvement import compare, load


SOURCES = {
    'C': ('adapters/edit_sft_coverage_C_42', 'configs/edit_sft_coverage_C_42.json'),
    'depth4': ('adapters/depth_sft_4_42', 'configs/depth_sft_4_42.json'),
    'depth27': ('adapters/depth_sft_27_42', 'configs/depth_sft_27_42.json'),
}


def main():
    root = Path('outputs/checkpoint_search')
    root.mkdir(parents=True, exist_ok=True)
    source = load('configs/model_smoke.json')
    protocol = {'plan_sha256': file_sha256('docs/experiments/sft-checkpoint-selection-plan.md'),
                'script_sha256': file_sha256(__file__), 'sources': {},
                'evaluation_implementation_sha256': file_sha256('scripts/evaluate_edit_repairs.py'),
                'development_datasets': {split: file_sha256(f'data/edit_dev/{split}/module/valid.jsonl')
                                         for split in ('pilot', 'confirmation')},
                'criterion': 'all-check pass count across40 internaldevelopment tasks; ties fewerlayers,earlierstep,lowerLR,name',
                'admission_minimum': 32, 'external_outputs_used': False}
    for name, (directory, config_path) in SOURCES.items():
        saved, report = verify_adapter(directory, source)
        config = load(config_path)
        if config != saved['protocol']['config'] or config['seed'] != 42:
            raise ValueError('Training source differs from declared search')
        protocol['sources'][name] = {'directory': directory, 'config_path': config_path,
                                     'training_protocol_sha256': saved['sha256'], 'final_adapter_sha256': report['adapter_sha256'],
                                     'steps': list(range(60, report['completed_steps'] + 1, 60))}
    protocol_sha = fingerprint(protocol)
    frozen = root / 'protocol.json'
    if frozen.exists() and load(frozen) != {'sha256': protocol_sha, 'protocol': protocol}:
        raise ValueError('Checkpoint search protocol changed')
    frozen.write_text(json.dumps({'sha256': protocol_sha, 'protocol': protocol}, indent=2) + '\n')
    candidates = []
    for name, meta in protocol['sources'].items():
        directory = Path(meta['directory'])
        config = load(meta['config_path'])
        for step in meta['steps']:
            checkpoint = directory / 'checkpoints' / f'step-{step:05d}'
            state = load(checkpoint / 'checkpoint.json')
            if state['protocol_sha256'] != meta['training_protocol_sha256'] or state['step'] != step:
                raise ValueError('Source checkpoint metadata changed')
            for filename, expected in state['files_sha256'].items():
                if file_sha256(checkpoint / filename) != expected:
                    raise ValueError('Source checkpoint file changed')
            scores, folders = {}, {}
            final = step == meta['steps'][-1]
            for split in ('pilot', 'confirmation'):
                if final:
                    # Reuse only byte-identical final weights and adapter configuration.
                    for filename in ('adapters.safetensors', 'adapter_config.json'):
                        if file_sha256(checkpoint / filename) != file_sha256(directory / filename):
                            raise ValueError('Final checkpoint is not the exported model')
                    folder = Path(f'outputs/edit_coverage_C_{split}_42' if name == 'C' else f'outputs/depth_{split}_{config["num_layers"]}_42')
                else:
                    evaluation = load(f'configs/edit_eval_{split}_module_base.json')
                    evaluation['adapter_path'] = str(checkpoint)
                    config_file = root / f'{name}_{step}_{split}_config.json'
                    config_file.write_text(json.dumps(evaluation, indent=2) + '\n')
                    folder = root / f'{name}_{step}_{split}'
                    command = [sys.executable, 'scripts/evaluate_edit_repairs.py', '--config', str(config_file), '--output', str(folder)]
                    if (folder / 'protocol.json').exists():
                        command.append('--resume')
                    subprocess.run(command, check=True)
                result = load(folder / 'report.json')
                if not result['summary']['complete'] or result['protocol']['adapter_files_sha256']['adapters.safetensors'] != file_sha256(checkpoint / 'adapters.safetensors'):
                    raise ValueError('Incomplete/mismatched checkpoint evaluation')
                compare(load(f'outputs/edit_v1_{split}_module_base/report.json'), result)
                scores[split] = result['summary']['all_checks_passed']
                folders[split] = str(folder)
            candidate = {'name': name, 'source_adapter': str(directory), 'step': step,
                         'num_layers': config['num_layers'], 'learning_rate': config['learning_rate'],
                         'adapter_sha256': file_sha256(checkpoint / 'adapters.safetensors'),
                         'scores': scores, 'development_successes': sum(scores.values()),
                         'evaluation_folders': folders, 'existing_final_results_reused': final}
            candidates.append(candidate)
            print('Checkpoint result ' + json.dumps(candidate), flush=True)
            (root / 'progress.json').write_text(json.dumps(candidates, indent=2) + '\n')
    candidates.sort(key=lambda r: (-r['development_successes'], r['num_layers'], r['step'], r['learning_rate'], r['name']))
    report = {'protocol_sha256': protocol_sha, 'protocol': protocol, 'candidates': candidates,
              'selected': candidates[0], 'admitted': candidates[0]['development_successes'] >= 32,
              'original_C_final_successes': 30, 'unique_development_tasks': 40,
              'limitations': ['Selected using repeated internal development; only fresh confirmation can support transfer.',
                              '16checkpoints are dependent candidates, not16 independent experiments.',
                              'The same fixed selectedstep will be used for alltrainingseeds; no bestseed selection.']}
    Path('reports/depth_sft/checkpoint_search.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'selected': report['selected'], 'admitted': report['admitted']}), flush=True)


if __name__ == '__main__':
    main()
