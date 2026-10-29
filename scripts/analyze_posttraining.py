"""Audit every predeclared run and compare repair outcomes by original problem."""

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_sft_improvement import Audit
from analyze_sft_improvement import compare
from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import verify_adapter


RETAINED = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
FINAL_DATA = 'b8ece3af452143ffcfc21b4fa1199a65fac1fd9f8f05d1f0b700a722ff80785d'
SEEDS = [42, 7, 2026]


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def wrapped(path):
    record = load(path)
    require(fingerprint(record['protocol']) == record['sha256'], 'Protocol fingerprint changed: ' + str(path))
    return record['protocol']


def flags(report):
    return {row['task_id']: int(row['status'] == 'pass') for row in report['per_task']}


def percentile(values, probability):
    index = (len(values) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def paired_interval(candidate, baseline):
    require(list(candidate) == list(baseline) and candidate, 'Paired task identity/order mismatch')
    changes = [candidate[key] - baseline[key] for key in baseline]
    rng = random.Random(20261028)
    samples = sorted(sum(rng.choices(changes, k=len(changes))) / len(changes) for _ in range(10000))
    return {'mean_delta_percentage_points': statistics.mean(changes) * 100,
            'paired_problem_bootstrap95_percentage_points': [percentile(samples, p) * 100 for p in (.025, .975)],
            'original_problems': len(changes), 'replications': 10000, 'bootstrap_seed': 20261028,
            'unit': 'original problem; average optimization seeds within each problem before resampling'}


def audit_training(run, source):
    directory = Path(run['adapter_path'])
    protocol, report = verify_adapter(directory, source)
    config = load(run['train_config'])
    require(run['condition'] in ('strong_dpo', 'weak_dpo', 'chosen_sft'), 'Unknown training condition')
    require(config['objective'] == ('sft' if run['condition'] == 'chosen_sft' else 'dpo'),
            'Condition name does not match its training objective')
    expected_data_name = 'weak_matched.jsonl' if run['condition'] == 'weak_dpo' else 'enhanced_matched.jsonl'
    require(Path(config['data_file']).name == expected_data_name, 'Condition uses the wrong preference arm')
    require(protocol['protocol'] == report['protocol'] and report['protocol']['config'] == config,
            'Training report/config disagreement')
    require(config['seed'] == run['seed'] and report['source_sft_adapter_sha256'] == RETAINED,
            'Different seed or starting SFT')
    steps = 240 if config['objective'] == 'sft' else 120
    require(report['completed_steps'] == report['planned_steps'] == steps and report['complete'] is True,
            'Incomplete fixed-budget training')
    require(report['training_policy_response_forwards'] == 480 and report['truncated_examples'] == 0,
            'Response budget differs or examples were truncated')
    require(report['initialization_proof']['maximum_absolute_error'] == 0
            and report['initial_metrics']['policy_reference_max_abs_delta'] < 1e-5
            and abs(report['initial_metrics']['dpo_loss'] - math.log(2)) < 1e-5,
            'Starting policy/reference alignment is wrong')
    require(report['reference_source_unchanged'] and report['base_and_tokenizer_files_unchanged'],
            'Source/reference mutation detected')
    require(math.isfinite(report['final_reload_probe_loss_error'])
            and 0 <= report['final_reload_probe_loss_error'] <= 1e-5, 'Final reload probe failed')
    for path, digest in report['protocol']['implementation_sha256'].items():
        require(file_sha256(path) == digest, 'Frozen training implementation changed: ' + path)
    data = Path(config['data_file'])
    manifest = load(config['data_manifest'])
    require(file_sha256(data) == config['data_sha256'] == manifest['file_sha256'][data.name], 'Training pairs changed')
    require(file_sha256(config['data_manifest']) == config['data_manifest_sha256'], 'Training manifest changed')
    require(file_sha256(report['protocol']['reference_cache_path']) == report['protocol']['reference_cache_sha256'],
            'Immutable reference cache changed')
    receipt = load(directory / 'finalization.json')
    require(receipt['protocol_sha256'] == protocol['sha256'], 'Finalization protocol differs')
    require(set(receipt['files_sha256']) == {'adapters.safetensors', 'adapter_config.json', 'report.json'},
            'Incomplete final export inventory')
    for name, digest in receipt['files_sha256'].items():
        require(file_sha256(directory / name) == digest, 'Final export receipt mismatch: ' + name)
    require(report['adapter_sha256'] != RETAINED, 'No actual weight update')
    latest = load(directory / 'latest.json')
    require(latest['checkpoint'] == f'checkpoints/step-{steps:05d}', 'Latest checkpoint is not the final fixed step')
    checkpoint = directory / latest['checkpoint']
    require(not checkpoint.is_symlink() and checkpoint.resolve().is_relative_to((directory / 'checkpoints').resolve()),
            'Unsafe checkpoint path')
    require(file_sha256(checkpoint / 'checkpoint.json') == latest['metadata_sha256']
            == receipt['checkpoint_metadata_sha256'] and receipt['checkpoint'] == latest['checkpoint'],
            'Finalization/latest checkpoint chain differs')
    state = load(checkpoint / 'checkpoint.json')
    require(state['step'] == steps and state['protocol_sha256'] == protocol['sha256']
            and state['history'] == report['training_curve'] and state['metrics_history'] == report['metrics_history']
            and state['checkpoint_metrics'] == report['final_metrics'], 'Checkpoint/report optimizer cursor differs')
    require(set(state['files_sha256']) == {'adapters.safetensors', 'adapter_config.json', 'training_state.npz'},
            'Checkpoint does not contain full optimizer/RNG state')
    for name, digest in state['files_sha256'].items():
        require(file_sha256(checkpoint / name) == digest, 'Checkpoint artifact changed: ' + name)
        if name != 'training_state.npz':
            require(file_sha256(directory / name) == digest, 'Final weights differ from the last checkpoint')
    require(len(report['training_curve']) == steps
            and sum(row['response_forwards'] for row in report['training_curve']) == 480,
            'Optimizer history/budget disagreement')
    history = [json.loads(line) for line in (directory / 'curve.jsonl').read_text().splitlines()]
    require(history == state['history'], 'Optimizer journal differs from final checkpoint history')
    require(Path(run['training_report']).is_file() and load(run['training_report']) == report,
            'Published training report missing or differs from adapter report')
    return {key: report[key] for key in (
        'objective', 'completed_steps', 'training_pairs', 'unique_training_tasks', 'adapter_sha256',
        'source_sft_adapter_sha256', 'initial_metrics', 'final_metrics', 'total_pairs_seen',
        'training_policy_response_forwards', 'total_actual_completion_tokens', 'training_forward_input_tokens',
        'training_step_seconds', 'peak_mlx_memory_bytes', 'reference_cache', 'nontraining_forward_costs',
        'maximum_sequence_tokens', 'final_reload_probe_loss_error')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=Path('reports/dpo/experiment_protocol.json'))
    parser.add_argument('--freeze', type=Path, default=Path('reports/dpo/final_freeze.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/dpo/results.json'))
    args = parser.parse_args()
    experiment = wrapped(args.protocol)
    final_freeze = wrapped(args.freeze)
    require(final_freeze['experiment_protocol_sha256'] == fingerprint(experiment), 'Final freeze binds another experiment')
    prepared_files = {}
    for name in ('implementation_sha256', 'input_files_sha256', 'config_files_sha256'):
        require(isinstance(experiment.get(name), dict) and experiment[name], 'Missing prepared inventory: ' + name)
        for path, digest in experiment[name].items():
            require(file_sha256(path) == digest, 'Prepared artifact changed: ' + path)
            prepared_files[path] = digest
    required_implementations = {'scripts/analyze_posttraining.py', 'scripts/audit_sft_improvement.py',
                                'scripts/analyze_sft_improvement.py', 'docs/experiments/dpo-analysis-plan.md',
                                'docs/experiments/dpo-v1-plan.md', 'docs/experiments/dpo-novel-coverage-plan.md'}
    require(required_implementations <= set(experiment['implementation_sha256']), 'Incomplete frozen analysis dependency closure')
    required_training, required_prerequisites = set(), set()
    for run in experiment['runs']:
        directory = Path(run['adapter_path'])
        steps = 240 if run['condition'] == 'chosen_sft' else 120
        required_training |= {str(directory / name) for name in (
            'protocol.json', 'report.json', 'adapters.safetensors', 'adapter_config.json', 'finalization.json', 'latest.json', 'curve.jsonl')}
        required_training |= {str(directory / f'checkpoints/step-{steps:05d}' / name) for name in (
            'checkpoint.json', 'training_state.npz', 'adapters.safetensors', 'adapter_config.json')}
        for split, item in run['evals'].items():
            if split != 'final':
                required_prerequisites |= {str(Path(item['output']) / name) for name in ('protocol.json', 'report.json', 'results.jsonl')}
        require(run['train_config'] in prepared_files, 'Unfrozen training config')
        for item in run['evals'].values():
            require(item['config'] in prepared_files, 'Unfrozen evaluation config')
    for split, item in experiment['baseline'].items():
        if split != 'final':
            required_prerequisites |= {str(Path(item['output']) / name) for name in ('protocol.json', 'report.json', 'results.jsonl')}
    require(required_training <= set(final_freeze['training_artifacts_sha256']), 'Incomplete frozen training artifact inventory')
    require(required_prerequisites <= set(final_freeze['prerequisite_evaluations_sha256']), 'Incomplete frozen prerequisite evaluation inventory')
    for name in ('training_artifacts_sha256', 'prerequisite_evaluations_sha256'):
        require(final_freeze[name], 'Empty final freeze artifact inventory')
        for path, digest in final_freeze[name].items():
            require(file_sha256(path) == digest, 'Final freeze prerequisite changed: ' + path)
    require(file_sha256('data/dpo_final_v1/valid.jsonl') == FINAL_DATA, 'Sealed final data changed')
    audit = Audit()
    require(set(experiment['baseline']) == {'pilot', 'confirmation', 'mbpp_regression', 'quixbugs_regression', 'final'},
            'Missing declared baseline evaluation')
    baseline = {split: audit.strict_evaluation(item['output']) for split, item in experiment['baseline'].items()}
    for evaluation in baseline.values():
        require(evaluation['protocol']['config']['adapter_path'] == 'adapters/edit_sft_coverage_C_42'
                and evaluation['protocol']['adapter_files_sha256']['adapters.safetensors'] == RETAINED,
                'Baseline evaluation did not use the retained C42 SFT')
    def decoding(evaluation):
        config = evaluation['protocol']['config']
        expected = {'temperature': 0., 'attempts_per_task': 1, 'seed': 42, 'max_tokens': 512,
                    'max_prompt_tokens': 2048, 'generation_timeout_seconds': 60, 'response_mode': 'module',
                    'extra_eos_tokens': ['<|im_end|>']}
        require(all(config.get(key) == value for key, value in expected.items()), 'Evaluation violates fixed greedy decoding')
    for evaluation in baseline.values():
        decoding(evaluation)
    require(baseline['final']['protocol']['config']['dataset_dir'] == 'data/dpo_final_v1'
            and baseline['final']['protocol']['dataset_sha256'] == FINAL_DATA, 'Baseline final cohort changed')
    require(len(baseline['final']['per_task']) == 79, 'Final cohort denominator changed')
    source = load('configs/model_smoke.json')
    _, retained_report = verify_adapter('adapters/edit_sft_coverage_C_42', source)
    require(retained_report['adapter_sha256'] == RETAINED, 'Retained SFT changed')
    rows = [json.loads(line) for line in Path('data/dpo_final_v1/valid.jsonl').read_text().splitlines()]
    family = {row['task_id']: row['defect_family'] for row in rows}
    grouped, runs, artifacts = defaultdict(list), [], {}
    for run in experiment['runs']:
        expected_splits = {'pilot', 'confirmation', 'final'}
        if run['seed'] == 42:
            expected_splits |= {'mbpp_regression', 'quixbugs_regression'}
        require(set(run['evals']) == expected_splits, 'Missing or undeclared evaluation for this seed')
        training = audit_training(run, source)
        evaluations, comparisons = {}, {}
        for split, item in run['evals'].items():
            evaluation = audit.strict_evaluation(item['output'])
            decoding(evaluation)
            require(evaluation['protocol']['config']['adapter_path'] == run['adapter_path']
                    and evaluation['protocol']['adapter_files_sha256']['adapters.safetensors'] == training['adapter_sha256'],
                    'Evaluation used another run or adapter')
            require(load(item['config']) == evaluation['protocol']['config'], 'Evaluation config/report differs')
            comparisons[split] = compare(baseline[split], evaluation)
            evaluations[split] = evaluation
            for name in ('protocol.json', 'report.json', 'results.jsonl'):
                path = str(Path(item['output']) / name)
                artifacts[path] = file_sha256(path)
        result = {'condition': run['condition'], 'seed': run['seed'], 'training': training,
                  'comparisons': comparisons, 'development_passed': sum(evaluations[s]['summary']['all_checks_passed']
                                                                        for s in ('pilot', 'confirmation')),
                  'final_passed': evaluations['final']['summary']['all_checks_passed'],
                  'final_per_problem': flags(evaluations['final']),
                  'final_defect_families': {name: {'problems': sum(value == name for value in family.values()),
                      'passed': sum(flags(evaluations['final'])[key] for key, value in family.items() if value == name)}
                      for name in sorted(set(family.values()))}}
        grouped[run['condition']].append(result)
        runs.append(result)
        for name in ('protocol.json', 'report.json', 'adapters.safetensors', 'finalization.json'):
            path = str(Path(run['adapter_path']) / name)
            artifacts[path] = file_sha256(path)
    aggregate, means = {}, {}
    baseline_flags = flags(baseline['final'])
    for condition, group in grouped.items():
        require([run['seed'] for run in group] == SEEDS, 'Missing/reordered optimization seeds')
        means[condition] = {key: statistics.mean(run['final_per_problem'][key] for run in group) for key in baseline_flags}
        scores = [run['final_passed'] for run in group]
        aggregate[condition] = {'seed_order': SEEDS, 'final_passed': scores, 'problems_per_seed': 79,
                                'mean_passed': statistics.mean(scores), 'mean_pass_rate': statistics.mean(scores) / 79,
                                'sample_std_passed': statistics.stdev(scores),
                                'development_passed': [run['development_passed'] for run in group],
                                'versus_retained_sft': paired_interval(means[condition], baseline_flags)}
    require(list(grouped) == experiment['actual_conditions'], 'Declared condition omitted or reordered')
    primary_data = load(next(run['train_config'] for run in experiment['runs'] if run['condition'] == 'strong_dpo'))
    primary_pairs = [json.loads(line) for line in Path(primary_data['data_file']).read_text().splitlines()]
    identities = [(p['example_id'], p['task_id'], p['group_id'], p['source_record_hash'], p['prompt']) for p in primary_pairs]
    weak_pairs = [json.loads(line) for line in (Path(primary_data['data_file']).parent / 'weak_matched.jsonl').read_text().splitlines()]
    require(identities == [(p['example_id'], p['task_id'], p['group_id'], p['source_record_hash'], p['prompt']) for p in weak_pairs],
            'Underlying weak/enhanced matched input identities differ')
    differences = sum((w['chosen'], w['rejected']) != (s['chosen'], s['rejected']) for w, s in zip(weak_pairs, primary_pairs))
    require(differences == experiment['pair_content_differences'], 'Weak/enhanced text difference count changed')
    if differences:
        require('weak_dpo' in grouped and not experiment['condition_aliases'], 'Distinct weak-DPO condition was omitted')
    else:
        require('weak_dpo' not in grouped and experiment['condition_aliases'] == {'weak_dpo': 'strong_dpo'},
                'Text-identical weak/enhanced DPO must be one aliased condition')
    for run in experiment['runs']:
        config = load(run['train_config'])
        if run['condition'] in ('strong_dpo', 'chosen_sft'):
            require(all(config[key] == primary_data[key] for key in ('data_file', 'data_sha256', 'data_manifest', 'data_manifest_sha256')),
                    'DPO and chosen-SFT do not use the same enhanced pairs')
        else:
            pairs = [json.loads(line) for line in Path(config['data_file']).read_text().splitlines()]
            require(identities == [(p['example_id'], p['task_id'], p['group_id'], p['source_record_hash'], p['prompt']) for p in pairs],
                    'Weak and enhanced DPO do not use the same ordered repair inputs')
    require('strong_dpo' in grouped and 'chosen_sft' in grouped, 'Missing primary DPO or continued-SFT control')
    aggregate['strong_dpo']['versus_chosen_sft'] = paired_interval(means['strong_dpo'], means['chosen_sft'])
    primary = aggregate['strong_dpo']
    controls = {'each_seed_at_least_retained_sft': all(score >= sum(baseline_flags.values()) for score in primary['final_passed']),
                'mean_strictly_above_retained_sft': primary['mean_passed'] > sum(baseline_flags.values()),
                'paired_interval_lower_above_zero': primary['versus_retained_sft']['paired_problem_bootstrap95_percentage_points'][0] > 0,
                'mean_strictly_above_chosen_sft': primary['mean_passed'] > aggregate['chosen_sft']['mean_passed']}
    promoted = all(controls.values())
    for split, item in experiment['baseline'].items():
        for name in ('protocol.json', 'report.json', 'results.jsonl'):
            path = str(Path(item['output']) / name)
            artifacts[path] = file_sha256(path)
    for path in (args.protocol, args.freeze, Path('docs/experiments/dpo-analysis-plan.md'), Path(__file__).resolve().relative_to(Path.cwd().resolve())):
        artifacts[str(path)] = file_sha256(path)
    result = {'schema_version': 1, 'complete': True, 'all_declared_runs_reported': True,
              'primary_baseline': {'adapter_sha256': RETAINED, 'final_passed': sum(baseline_flags.values()),
                                   'final_problems': 79, 'final_per_problem': baseline_flags,
                                   'development_passed': sum(baseline[s]['summary']['all_checks_passed'] for s in ('pilot', 'confirmation')),
                                   'regression_passed': {s: baseline[s]['summary']['all_checks_passed'] for s in ('mbpp_regression', 'quixbugs_regression')}},
              'conditions': aggregate, 'runs': runs, 'promotion_checks': controls,
              'strong_dpo_promoted': promoted,
              'recommended_adapter': 'adapters/dpo_v1_strong_dpo_42' if promoted else 'adapters/edit_sft_coverage_C_42',
              'representative_seed': 42, 'files_sha256': artifacts,
              'limitations': ['Derived repair tasks, not official MBPP pass@1.',
                  'The same79 problems are evaluated for all seeds; not237 independent problems.',
                  'Problem bootstrap covers this selected cohort, not task selection or residual semantic-family dependence.',
                  'Old40 internal tasks and old27/Quix40 are development/regression, not fresh DPO holdouts.',
                  'Finite label and audit tests can miss logical errors.',
                  'Training response forwards match480; tokens, steps, reference/diagnostic work and FLOPs differ.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'retained_sft': sum(baseline_flags.values()),
                      'conditions': {k: v['final_passed'] for k, v in aggregate.items()},
                      'promoted': promoted}, ensure_ascii=False))


if __name__ == '__main__':
    main()
