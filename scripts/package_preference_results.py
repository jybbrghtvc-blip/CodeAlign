"""Package every predeclared preference condition/seed after sealed evaluation.

This exporter performs static integrity checks only. It copies a fixed allowlist,
never generations, optimizer/reference caches, base weights or private documents.
Existing different releases are refused, and ZIP entries are deterministic.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import verify_adapter


RETAINED = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
RETAINED_PATH = 'adapters/edit_sft_coverage_C_42'
SEEDS = [42, 7, 2026]
MODEL_SOURCE = 'configs/model_smoke.json'
PAIR_FILES = ('weak_all.jsonl', 'enhanced_all.jsonl', 'weak_matched.jsonl', 'enhanced_matched.jsonl')
MODEL_FILES = ('adapters.safetensors', 'adapter_config.json', 'protocol.json', 'report.json')
EVAL_SPLITS = ('pilot', 'confirmation', 'mbpp_regression', 'quixbugs_regression', 'final')
SPLIT_COUNTS = {'pilot': 20, 'confirmation': 20, 'mbpp_regression': 27, 'quixbugs_regression': 40, 'final': 79}
BASELINE_OUTPUTS = {
    'pilot': 'outputs/edit_coverage_C_pilot_42',
    'confirmation': 'outputs/edit_coverage_C_confirmation_42',
    'mbpp_regression': 'outputs/mbpp_validation_seed42',
    'quixbugs_regression': 'outputs/edit_quixbugs_seed42',
    'final': 'outputs/dpo_v1/retained_C42/final',
}
PLANS = ('dpo-v1-plan.md', 'dpo-analysis-plan.md', 'dpo-novel-coverage-plan.md')
REQUIRED_IMPLEMENTATIONS = {
    'scripts/analyze_posttraining.py', 'scripts/audit_sft_improvement.py', 'scripts/analyze_sft_improvement.py',
    *(str(Path('docs/experiments') / name) for name in PLANS),
}
ZIP_PREFIX = 'dpo_experiment_v1/'
PRIOR_RELEASE = 'outputs/sft_release_v2.zip'
OPTIONAL_EVIDENCE = (
    'reports/figures/dpo_v1.svg',
    'docs/audits/dpo-public-test-miss.md',
    'reports/dpo/preference_diagnostics.json',
    'reports/dpo/preferences_novel.json',
    'reports/dpo/published_source_commit.json',
    'reports/dpo/final_execution_context.json',
    'reports/dpo/actual_training_audit.json',
    'reports/dpo/actual_training_resume_check.json',
    'reports/dpo/actual_final_resume_check.json',
    'reports/dpo/preference_dataset_audit.json',
    'reports/dpo/final_experiment_audit.json',
    'reports/dpo/figure_verification.json',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    relative = path.absolute().relative_to(ROOT)
    require('..' not in relative.parts, 'Parent traversal in package source/destination')
    current = ROOT
    for part in relative.parts:
        current = current / part
        require(not current.is_symlink(), 'Package paths cannot contain symlinks: ' + str(path))
    return path


def relative(path):
    return safe_path(path).relative_to(ROOT).as_posix()


def member(name):
    require(isinstance(name, str) and name and '\\' not in name, 'Invalid package member')
    value = PurePosixPath(name)
    require(not value.is_absolute() and all(part not in ('', '.', '..') for part in name.split('/'))
            and value.as_posix() == name, 'Unsafe package member: ' + name)
    return name


def load(path):
    return json.loads(safe_path(path).read_text())


def digest(path):
    path = safe_path(path)
    require(path.is_file(), 'Missing regular input file: ' + relative(path))
    return file_sha256(path)


def wrapped(path):
    saved = load(path)
    require(set(saved) == {'sha256', 'protocol'} and fingerprint(saved['protocol']) == saved['sha256'],
            'Invalid frozen protocol: ' + relative(path))
    return saved['protocol']


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def metadata_only(value):
    """Public preference JSONL is explicit; all other JSON must be metadata."""
    forbidden = {'response', 'code', 'reference_code', 'prompt', 'completion', 'old', 'new',
                 'chosen', 'rejected', 'source_tests', 'extra_tests', 'reviewed_checks', 'audit_tests'}
    if isinstance(value, dict):
        # Audit summaries use these role names for numeric outcome counts.
        # Completion strings and arbitrary mappings remain forbidden.
        for role in ('chosen', 'rejected'):
            counts = value.get(role)
            if (isinstance(counts, dict) and counts and set(counts) <= {'pass', 'test_failure'}
                    and all(type(count) is int and count >= 0 for count in counts.values())):
                forbidden.remove(role)
        require(not set(value) & forbidden, 'Raw program/generation field in metadata package source')
        for item in value.values():
            metadata_only(item)
    elif isinstance(value, list):
        for item in value:
            metadata_only(item)


def check_inventory(inventory):
    require(isinstance(inventory, dict) and inventory, 'Empty or invalid frozen inventory')
    for path, expected in inventory.items():
        require(isinstance(expected, str) and len(expected) == 64 and digest(path) == expected,
                'Frozen input checksum mismatch: ' + str(path))


def model_slug(condition, seed):
    require(condition in ('strong_dpo', 'weak_dpo', 'chosen_sft') and seed in SEEDS, 'Undeclared model identifier')
    return f'{condition}_seed{seed}'


def model_mapping(experiment, results):
    """Derive the exhaustive model set without consulting any scores."""
    conditions = experiment['actual_conditions']
    require(conditions in (['strong_dpo', 'chosen_sft'], ['strong_dpo', 'weak_dpo', 'chosen_sft']),
            'Unknown or reordered declared conditions')
    require(experiment['seeds'] == SEEDS and experiment['evaluation_seed'] == 42, 'Declared seed protocol changed')
    if 'weak_dpo' in conditions:
        require(experiment['pair_content_differences'] > 0 and experiment['condition_aliases'] == {}, 'Invalid distinct weak condition')
    else:
        require(experiment['pair_content_differences'] == 0 and experiment['condition_aliases'] == {'weak_dpo': 'strong_dpo'},
                'Missing weak-DPO alias provenance')
    expected = [(condition, seed) for condition in conditions for seed in SEEDS]
    require([(run['condition'], run['seed']) for run in experiment['runs']] == expected,
            'A declared condition/seed is missing, duplicated or reordered')
    require([(run['condition'], run['seed']) for run in results['runs']] == expected
            and list(results['conditions']) == conditions, 'Results omit or reorder declared runs')
    mapping = {RETAINED_PATH: 'models/retained_sft'}
    for run in experiment['runs']:
        suffix = f"{run['condition']}_{run['seed']}"
        require(run['adapter_path'] == 'adapters/dpo_v1_' + suffix
                and run['train_config'] == f'configs/dpo_v1/train_{suffix}.json'
                and run['training_report'] == f'reports/dpo/training_{suffix}.json', 'Unexpected model/config/report path')
        expected_splits = {'pilot', 'confirmation', 'final'} | ({'mbpp_regression', 'quixbugs_regression'} if run['seed'] == 42 else set())
        require(set(run['evals']) == expected_splits, 'A declared evaluation split is missing')
        for split, item in run['evals'].items():
            require(item == {'config': f'configs/dpo_v1/eval_{suffix}_{split}.json',
                             'output': f'outputs/dpo_v1/{suffix}/{split}'}, 'Unexpected evaluation path')
        mapping[run['adapter_path']] = 'models/' + model_slug(run['condition'], run['seed'])
    require(set(experiment['baseline']) == set(EVAL_SPLITS), 'Baseline split missing')
    for split, output in BASELINE_OUTPUTS.items():
        require(experiment['baseline'][split]['output'] == output, 'Unexpected baseline output path')
    require(results['representative_seed'] == 42 and results['recommended_adapter'] in (RETAINED_PATH, 'adapters/dpo_v1_strong_dpo_42'),
            'Recommendation violates the predeclared seed42 mapping')
    checks = results['promotion_checks']
    require(set(checks) == {'each_seed_at_least_retained_sft', 'mean_strictly_above_retained_sft',
                           'paired_interval_lower_above_zero', 'mean_strictly_above_chosen_sft'}
            and all(type(value) is bool for value in checks.values()), 'Invalid promotion evidence')
    promoted = all(checks.values())
    require(results['strong_dpo_promoted'] is promoted
            and results['recommended_adapter'] == ('adapters/dpo_v1_strong_dpo_42' if promoted else RETAINED_PATH),
            'Recommendation differs from the fixed promotion rule')
    return mapping


def check_evaluation(item, adapter, expected_weights, split, expected_config=None):
    folder = Path(item['output'])
    protocol = wrapped(folder / 'protocol.json')
    report = load(folder / 'report.json')
    require(report['protocol'] == protocol and report['protocol_sha256'] == fingerprint(protocol)
            and report['summary']['complete'] is True and len(report['per_task']) == SPLIT_COUNTS[split],
            'Incomplete or mismatched evaluation report')
    require(report['results_sha256'] == digest(folder / 'results.jsonl'), 'Evaluation result journal changed')
    config = protocol['config']
    fixed = {'temperature': 0., 'attempts_per_task': 1, 'seed': 42, 'max_tokens': 512,
             'max_prompt_tokens': 2048, 'generation_timeout_seconds': 60, 'response_mode': 'module',
             'extra_eos_tokens': ['<|im_end|>']}
    require(all(config.get(key) == value for key, value in fixed.items()) and config['adapter_path'] == adapter,
            'Evaluation used different decoding/model configuration')
    require(protocol['adapter_files_sha256'] == {name: digest(Path(adapter) / name) for name in
            ('adapter_config.json', 'adapters.safetensors')}
            and protocol['adapter_files_sha256']['adapters.safetensors'] == expected_weights, 'Final evaluation/model weight disagreement')
    if 'config' in item:
        require(load(item['config']) == config, 'Declared evaluation config changed')
    if expected_config is not None:
        require(config == expected_config, 'Evaluation configuration differs from frozen config')
    task_ids = [row['task_id'] for row in report['per_task']]
    require(len(set(task_ids)) == len(task_ids) and task_ids == protocol['task_ids'], 'Evaluation task identity/order changed')
    require(report['summary']['all_checks_passed'] == sum(row['status'] == 'pass' for row in report['per_task']),
            'Evaluation pass count differs from per-task outcomes')
    return report


def audit_summary(experiment):
    """Only named metadata fields can enter this summary; never candidate text."""
    fields = {'complete', 'scope', 'repair_quality_evaluated', 'candidate_slots', 'source_problems', 'repair_inputs',
              'matched_pairs', 'matched_tasks', 'matched_pair_tasks', 'engineering_training_gate_met',
              'matched_pair_content_differences', 'matched_pair_TEXT_differences', 'matched_completions_identical',
              'audit_performed_after_pair_freeze', 'audit_changed_pair_selection', 'input_pool_files_unchanged',
              'synthetic_pairs_eligible_for_real_preference_training', 'preference_pool_modified', 'new_model_generations'}
    items = []

    def numeric_tree(value):
        if isinstance(value, dict):
            return all(isinstance(key, str) and numeric_tree(item) for key, item in value.items())
        return type(value) in (int, float, bool) and math.isfinite(value)

    for path, expected in sorted(experiment['input_files_sha256'].items()):
        if Path(path).parent == Path('reports/dpo') and path.endswith('.json'):
            value = load(path)
            summary = {key: value[key] for key in sorted(fields & value.keys())
                       if isinstance(value[key], (str, int, float, bool)) or value[key] is None}
            if isinstance(value.get('checks'), dict) and all(type(v) is bool for v in value['checks'].values()):
                summary['checks'] = value['checks']
            for key in ('audit_summary', 'independent_audit', 'outcome_counts'):
                if isinstance(value.get(key), dict) and numeric_tree(value[key]):
                    summary[key] = value[key]
            for field in ('pair_manifest', 'manifest'):
                for key in ('counts', 'unique_tasks', 'outcome_counts', 'defect_family_counts'):
                    counts = value.get(field, {}).get(key)
                    if isinstance(counts, dict) and numeric_tree(counts):
                        summary[field + '_' + key] = counts
            items.append({'source_path': path, 'source_sha256': expected, 'summary': summary})
    return {'schema_version': 1, 'frozen_audit_reports': items,
            'scope': 'Metadata summary only; full frozen source reports remain in the repository by recorded SHA256',
            'finite_tests_prove_general_correctness': False}


def documentation_aliases(args, add):
    """Resolve known source-README links without copying arbitrary directories."""
    for name, source in (('results.json', args.results), ('experiment_protocol.json', args.protocol),
                         ('final_freeze.json', args.freeze)):
        add('reports/dpo/' + name, source)
    for name in PLANS:
        path = Path('docs/experiments') / name
        add(path.as_posix(), path)
    included = []
    for path in OPTIONAL_EVIDENCE:
        if safe_path(path).exists():
            add(path, path)
            included.append(path)
    return included


def package_readme(recommended_model):
    member(recommended_model)
    return (f'''# DPO 全部模型与证据快照

本包是全部预先声明的实验条件、全部优化种子及保留 SFT 的推理与证据快照。模型保存在 `models/`，
不按成绩删除实验条件或选择最佳种子。固定代表种子为 42；本次推荐目录为 `{recommended_model}`。

请从 [DPO_MODEL_CARD.md](DPO_MODEL_CARD.md) 的模型加载说明开始：准备其中指定的固定底座，
再加载相应包内目录的 LoRA 适配器。底座权重需要另行获取，不在本包内。

本包包含冻结偏好对及其来源清单、全部模型适配器与协议/报告、评测摘要和分析计划。
它不包含原始训练题全集、完整数据准备流水线、Docker 执行器源码、底座权重、原始候选生成、
参考分数缓存或优化器检查点。完整训练与复验必须在对应版本的源码仓库中运行。

[DPO_README.md](DPO_README.md) 介绍的是源码仓库流程，其中的训练、数据准备和评测命令
不能直接在解压后的 ZIP 中运行。该文档引用的 `SFT_README.md`、历史 SFT 模型卡等历史文档
也需到源码仓库查看，本包没有复制这些历史材料。

- [完整分析结果](reports/dpo/results.json)
- [冻结实验协议](reports/dpo/experiment_protocol.json)
- [最终评测前冻结记录](reports/dpo/final_freeze.json)
- [统计分析预声明](docs/experiments/dpo-analysis-plan.md)
- [数据与模型来源说明](DATA_NOTICES.md)

`plans/` 与 `reports/` 中原有扁平位置继续保留；`docs/experiments/` 和 `reports/dpo/` 为同内容别名，
便于阅读源文档的相对链接。若附带结果图、公开断言漏检案例或偏好诊断，它们只是冻结后的描述性补充，
不能用于重新选模型、挑种子或改写偏好对。各文件内容与校验指纹见 `release_manifest.json`。
''').encode()


def collect(args):
    experiment, freeze = wrapped(args.protocol), wrapped(args.freeze)
    results_digest = digest(args.results)
    results = load(args.results)
    require(results['complete'] is True and results['all_declared_runs_reported'] is True, 'Completed all-run analysis is required')
    require(experiment['source_adapter'] == RETAINED_PATH and experiment['source_adapter_sha256'] == RETAINED,
            'Experiment retained source model changed')
    require(freeze['experiment_protocol_sha256'] == fingerprint(experiment) and freeze['final_order'] == experiment['final_order'],
            'Final freeze does not bind this experiment/order')
    for name in ('implementation_sha256', 'input_files_sha256', 'config_files_sha256'):
        check_inventory(experiment[name])
    require(REQUIRED_IMPLEMENTATIONS <= set(experiment['implementation_sha256']), 'Frozen analysis/plan closure is incomplete')
    for name in ('training_artifacts_sha256', 'prerequisite_evaluations_sha256'):
        check_inventory(freeze[name])
    check_inventory(results['files_sha256'])
    mapping = model_mapping(experiment, results)
    source = load(MODEL_SOURCE)
    copies, generated, models = {}, {}, []
    verified = {}

    def add(name, path, inventory=None):
        member(name)
        path = relative(path)
        require(name not in copies and name not in generated, 'Duplicate package destination')
        if inventory is not None:
            require(path in inventory and inventory[path] == digest(path), 'Package source was not frozen: ' + path)
        if Path(path).suffix == '.json':
            metadata_only(load(path))
        copies[name] = path
        verified[path] = digest(path)

    add('reports/results.json', args.results)
    add('reports/experiment_protocol.json', args.protocol, results['files_sha256'])
    add('reports/final_freeze.json', args.freeze, results['files_sha256'])
    add('configs/model_source.json', MODEL_SOURCE, experiment['input_files_sha256'])
    baseline_saved, baseline_training = verify_adapter(RETAINED_PATH, source)
    require(baseline_training['complete'] is True and baseline_training['protocol'] == baseline_saved['protocol']
            and baseline_training['adapter_sha256'] == RETAINED and baseline_saved['protocol']['config']['seed'] == 42,
            'Retained SFT adapter/protocol changed')
    for name in MODEL_FILES:
        add(mapping[RETAINED_PATH] + '/' + name, Path(RETAINED_PATH) / name, experiment['input_files_sha256'])
    models.append({'condition': 'retained_sft', 'seed': 42, 'source_adapter': RETAINED_PATH,
                   'directory': mapping[RETAINED_PATH], 'adapter_sha256': RETAINED,
                   'training_protocol_sha256': baseline_saved['sha256']})
    required_results, required_training, required_prerequisites = set(), set(), set()
    baseline_reports = {}
    for split, item in experiment['baseline'].items():
        baseline_reports[split] = check_evaluation(item, RETAINED_PATH, RETAINED, split)
        for name in ('protocol.json', 'report.json', 'results.jsonl'):
            path = str(Path(item['output']) / name)
            required_results.add(path)
            if split != 'final':
                required_prerequisites.add(path)
        for name in ('protocol.json', 'report.json'):
            add('evaluations/retained_sft/' + split + '/' + name, Path(item['output']) / name, results['files_sha256'])
    require(results['primary_baseline']['adapter_sha256'] == RETAINED
            and results['primary_baseline']['final_passed'] == baseline_reports['final']['summary']['all_checks_passed']
            and results['primary_baseline']['final_problems'] == 79
            and results['primary_baseline']['final_per_problem'] == {
                row['task_id']: int(row['status'] == 'pass') for row in baseline_reports['final']['per_task']}
            and baseline_reports['final']['protocol']['dataset_sha256'] == experiment['final_dataset_sha256']
            and baseline_reports['final']['protocol']['config']['dataset_dir'] == 'data/dpo_final_v1', 'Baseline analysis/report mismatch')
    data_contract = None
    result_by_run = {(run['condition'], run['seed']): run for run in results['runs']}
    for run in experiment['runs']:
        directory = Path(run['adapter_path'])
        saved, training = verify_adapter(directory, source)
        cfg = load(run['train_config'])
        analyzed = result_by_run[(run['condition'], run['seed'])]
        steps = 240 if run['condition'] == 'chosen_sft' else 120
        require(saved['protocol'] == training['protocol'] and saved['protocol']['config'] == cfg
                and training['complete'] is True and training['completed_steps'] == training['planned_steps'] == steps
                and cfg['source_adapter'] == RETAINED_PATH and cfg['seed'] == run['seed']
                and cfg['objective'] == ('sft' if run['condition'] == 'chosen_sft' else 'dpo')
                and training['source_sft_adapter_sha256'] == RETAINED
                and training['source_sft_protocol_sha256'] == baseline_saved['sha256']
                and training['adapter_sha256'] == analyzed['training']['adapter_sha256'],
                'Model training/config/analysis lineage disagrees')
        require(load(run['training_report']) == training, 'Published training report changed')
        expected_data = Path(experiment['pairs_directory']) / ('weak_matched.jsonl' if run['condition'] == 'weak_dpo' else 'enhanced_matched.jsonl')
        expected_manifest = Path(experiment['pairs_directory']) / 'manifest.json'
        require(cfg['data_file'] == expected_data.as_posix() and cfg['data_manifest'] == expected_manifest.as_posix()
                and cfg['data_sha256'] == digest(expected_data) == saved['protocol']['training_data_sha256']
                and cfg['data_manifest_sha256'] == digest(expected_manifest) == saved['protocol']['training_manifest_sha256'],
                'Training model is not bound to the packaged preference data')
        require(training['training_policy_response_forwards'] == 480 and training['truncated_examples'] == 0
                and training['initialization_proof']['maximum_absolute_error'] == 0
                and 0 <= training['initial_metrics']['policy_reference_max_abs_delta'] < 1e-5
                and abs(training['initial_metrics']['dpo_loss'] - math.log(2)) < 1e-5
                and training['reference_source_unchanged'] is True and training['base_and_tokenizer_files_unchanged'] is True
                and math.isfinite(training['final_reload_probe_loss_error'])
                and 0 <= training['final_reload_probe_loss_error'] <= 1e-5, 'Training initialization/reference/export checks failed')
        if run['condition'] in ('strong_dpo', 'chosen_sft'):
            contract = {key: cfg[key] for key in ('data_file', 'data_sha256', 'data_manifest', 'data_manifest_sha256')}
            require(Path(cfg['data_file']).name == 'enhanced_matched.jsonl'
                    and (data_contract is None or contract == data_contract), 'Strong DPO/chosen-SFT training data differ')
            data_contract = contract
        else:
            require(Path(cfg['data_file']).name == 'weak_matched.jsonl', 'Weak-DPO used another data arm')
        checkpoint = directory / f'checkpoints/step-{steps:05d}'
        for name in ('protocol.json', 'report.json', 'adapters.safetensors', 'adapter_config.json',
                     'finalization.json', 'latest.json', 'curve.jsonl'):
            required_training.add(str(directory / name))
        for name in ('checkpoint.json', 'training_state.npz', 'adapters.safetensors', 'adapter_config.json'):
            required_training.add(str(checkpoint / name))
        latest = load(directory / 'latest.json')
        receipt = load(directory / 'finalization.json')
        state = load(checkpoint / 'checkpoint.json')
        require(latest['checkpoint'] == f'checkpoints/step-{steps:05d}'
                and latest['metadata_sha256'] == digest(checkpoint / 'checkpoint.json') == receipt['checkpoint_metadata_sha256']
                and receipt['checkpoint'] == latest['checkpoint'] and receipt['protocol_sha256'] == saved['sha256']
                and state['protocol_sha256'] == saved['sha256'] and state['step'] == steps,
                'Final weights are not bound to the frozen last checkpoint')
        require(set(receipt['files_sha256']) == {'adapters.safetensors', 'adapter_config.json', 'report.json'}, 'Invalid final export receipt inventory')
        for name, expected in receipt['files_sha256'].items():
            require(digest(directory / name) == expected, 'Final export receipt changed')
        for name in ('adapters.safetensors', 'adapter_config.json'):
            require(digest(directory / name) == digest(checkpoint / name) == state['files_sha256'][name],
                    'Packaged weights differ from final training checkpoint')
        slug = model_slug(run['condition'], run['seed'])
        for name in MODEL_FILES:
            add(mapping[run['adapter_path']] + '/' + name, directory / name, freeze['training_artifacts_sha256'])
        add('configs/training/' + slug + '.json', run['train_config'], experiment['config_files_sha256'])
        models.append({'condition': run['condition'], 'seed': run['seed'], 'source_adapter': run['adapter_path'],
                       'directory': mapping[run['adapter_path']], 'adapter_sha256': training['adapter_sha256'],
                       'training_protocol_sha256': saved['sha256']})
        evaluations = {}
        for split, item in run['evals'].items():
            config = load(item['config'])
            evaluations[split] = check_evaluation(item, run['adapter_path'], training['adapter_sha256'], split, config)
            matched = []
            for evaluation in (baseline_reports[split], evaluations[split]):
                protocol = json.loads(json.dumps(evaluation['protocol']))
                protocol.pop('adapter_files_sha256')
                protocol['config'].pop('adapter_path')
                matched.append(protocol)
            require(matched[0] == matched[1], 'Condition/baseline evaluation protocols are not strictly matched')
            add('configs/evaluation/' + slug + '_' + split + '.json', item['config'], experiment['config_files_sha256'])
            for name in ('protocol.json', 'report.json', 'results.jsonl'):
                path = str(Path(item['output']) / name)
                required_results.add(path)
                if split != 'final':
                    required_prerequisites.add(path)
            for name in ('protocol.json', 'report.json'):
                add('evaluations/' + slug + '/' + split + '/' + name, Path(item['output']) / name, results['files_sha256'])
        require(analyzed['final_passed'] == evaluations['final']['summary']['all_checks_passed']
                and analyzed['development_passed'] == sum(evaluations[s]['summary']['all_checks_passed'] for s in ('pilot', 'confirmation'))
                and analyzed['final_per_problem'] == {row['task_id']: int(row['status'] == 'pass') for row in evaluations['final']['per_task']},
                'Published all-run analysis differs from evaluated outcomes')
        for name in ('protocol.json', 'report.json', 'adapters.safetensors', 'finalization.json'):
            required_results.add(str(directory / name))
    require(required_training <= set(freeze['training_artifacts_sha256'])
            and required_prerequisites <= set(freeze['prerequisite_evaluations_sha256']), 'Freeze inventory omits declared model/evaluation artifacts')
    required_results |= {relative(args.protocol), relative(args.freeze), 'docs/experiments/dpo-analysis-plan.md',
                         'scripts/analyze_posttraining.py'}
    require(required_results <= set(results['files_sha256']), 'Analysis inventory omits required evidence')
    for condition in experiment['actual_conditions']:
        group = [r for r in results['runs'] if r['condition'] == condition]
        aggregate = results['conditions'][condition]
        require(aggregate['seed_order'] == SEEDS and aggregate['problems_per_seed'] == 79
                and aggregate['final_passed'] == [r['final_passed'] for r in group]
                and aggregate['mean_passed'] == statistics.mean(r['final_passed'] for r in group), 'Aggregate condition summary changed')
    primary = results['conditions']['strong_dpo']
    baseline_score = results['primary_baseline']['final_passed']
    interval = primary['versus_retained_sft']['paired_problem_bootstrap95_percentage_points']
    require(len(interval) == 2 and all(math.isfinite(value) for value in interval) and interval[0] <= interval[1],
            'Invalid paired analysis interval')
    require(results['promotion_checks'] == {
        'each_seed_at_least_retained_sft': all(score >= baseline_score for score in primary['final_passed']),
        'mean_strictly_above_retained_sft': primary['mean_passed'] > baseline_score,
        'paired_interval_lower_above_zero': interval[0] > 0,
        'mean_strictly_above_chosen_sft': primary['mean_passed'] > results['conditions']['chosen_sft']['mean_passed'],
    }, 'Promotion checks disagree with the complete analysis')
    pairs = Path(experiment['pairs_directory'])
    pair_manifest = load(pairs / 'manifest.json')
    pair_protocol = wrapped(pairs / 'protocol.json')
    require(pair_manifest['protocol_sha256'] == fingerprint(pair_protocol) and pair_manifest['source_adapter_sha256'] == RETAINED,
            'Preference data protocol/source changed')
    for name in (*PAIR_FILES, 'manifest.json', 'protocol.json'):
        add('data/preferences/' + name, pairs / name, experiment['input_files_sha256'])
        if name in PAIR_FILES:
            require(digest(pairs / name) == pair_manifest['file_sha256'][name], 'Preference pair data changed')
    strong = [json.loads(line) for line in safe_path(pairs / 'enhanced_matched.jsonl').read_text().splitlines()]
    weak = [json.loads(line) for line in safe_path(pairs / 'weak_matched.jsonl').read_text().splitlines()]
    identity = lambda row: tuple(row[key] for key in ('example_id', 'task_id', 'group_id', 'source_record_hash', 'prompt'))
    require([identity(row) for row in strong] == [identity(row) for row in weak]
            and len(strong) == experiment['common_pairs'] >= 20
            and len({row['task_id'] for row in strong}) == experiment['unique_source_questions'] >= 15
            and sum((w['chosen'], w['rejected']) != (s['chosen'], s['rejected']) for w, s in zip(weak, strong))
            == experiment['pair_content_differences'], 'Packaged preference identity/gate/alias disagrees')
    for name in PLANS:
        add('plans/' + name, Path('docs/experiments') / name, experiment['implementation_sha256'])
    for name, path in (('DPO_MODEL_CARD.md', args.model_card), ('DPO_README.md', args.readme), ('DATA_NOTICES.md', args.data_notices)):
        require(safe_path(path).suffix == '.md' and safe_path(path).read_text().strip(), 'Missing release documentation')
        add(name, path)
    notices = safe_path(args.data_notices).read_text().lower()
    require('qwen' in notices and 'mbpp' in notices and 'apache' in notices and '4.0' in notices
            and any(label in notices for label in ('cc-by', 'cc by', 'creativecommons.org/licenses/by/4.0')),
            'DATA_NOTICES must contain the provided Qwen/MBPP source and license notices')
    generated['reports/audit_summary.json'] = json_bytes(audit_summary(experiment))
    generated['reports/final_freeze_summary.json'] = json_bytes({
        'schema_version': 1, 'experiment_protocol_sha256': fingerprint(experiment),
        'final_freeze_protocol_sha256': fingerprint(freeze), 'training_files': len(freeze['training_artifacts_sha256']),
        'prerequisite_evaluation_files': len(freeze['prerequisite_evaluations_sha256']),
        'training_inventory_sha256': fingerprint(freeze['training_artifacts_sha256']),
        'prerequisite_inventory_sha256': fingerprint(freeze['prerequisite_evaluations_sha256']),
        'final_order': freeze['final_order'], 'all_declared_conditions_and_seeds_included': True,
    })
    documentation_aliases(args, add)
    generated['README.md'] = package_readme(mapping[results['recommended_adapter']])
    for inventory in (results['files_sha256'], *[experiment[k] for k in
                      ('input_files_sha256', 'implementation_sha256', 'config_files_sha256')],
                      freeze['training_artifacts_sha256'], freeze['prerequisite_evaluations_sha256']):
        verified.update(inventory)
    require(digest(args.results) == results_digest, 'Analysis report changed while collecting the release')
    verified[relative(args.results)] = results_digest
    return experiment, results, mapping, models, copies, generated, verified


def package_inventory(directory):
    directory = safe_path(directory)
    result = {}
    for path in sorted(directory.rglob('*')):
        require(not path.is_symlink(), 'Symlink in release directory')
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = file_sha256(path)
    return result


def verify_package(directory, expected_files, expected_manifest, source):
    directory = safe_path(directory)
    saved = load(directory / 'release_manifest.json')
    require(saved == {'sha256': fingerprint(expected_manifest), 'manifest': expected_manifest}, 'Existing release manifest differs')
    actual = package_inventory(directory)
    expected = dict(expected_files, **{'release_manifest.json': digest(directory / 'release_manifest.json')})
    require(actual == expected, 'Unexpected, missing or changed files in release directory')
    for model in expected_manifest['models']:
        _, report = verify_adapter(directory / model['directory'], source)
        require(report['adapter_sha256'] == model['adapter_sha256'], 'Packaged adapter failed independent verification')


def export(args):
    output, archive, verification = (safe_path(getattr(args, name)) for name in ('output', 'archive', 'verification'))
    require(output.relative_to(ROOT).parts[0] == archive.relative_to(ROOT).parts[0] == 'outputs'
            and archive.suffix == '.zip' and output != archive, 'Release destinations must be separate local outputs')
    require(not str(relative(output)).startswith('outputs/sft_release')
            and not str(relative(archive)).startswith('outputs/sft_release'), 'Historical SFT releases cannot be overwritten')
    require(relative(verification).startswith('reports/dpo/') and verification.suffix == '.json', 'Unsafe verification report path')
    prior = digest(PRIOR_RELEASE) if safe_path(PRIOR_RELEASE).exists() else None
    experiment, results, mapping, models, copies, generated, verified = collect(args)
    source = load(MODEL_SOURCE)
    require(relative(verification) not in verified and not output.is_relative_to(archive)
            and not archive.is_relative_to(output), 'Output/archive/verification overlaps frozen inputs')
    for path in verified:
        require(not safe_path(path).is_relative_to(output), 'Release output overlaps an input artifact')
    files = {name: verified[path] for name, path in copies.items()}
    files.update({member(name): hashlib.sha256(data).hexdigest() for name, data in generated.items()})
    manifest = {
        'schema_version': 1, 'purpose': 'Every predeclared preference-posttraining condition and seed; no score-based omissions',
        'representative_seed': 42, 'recommended_model': mapping[results['recommended_adapter']],
        'recommended_source_adapter': results['recommended_adapter'], 'models': models,
        'actual_conditions': experiment['actual_conditions'], 'condition_aliases': experiment['condition_aliases'],
        'optimization_seeds': SEEDS, 'evaluation_seed': 42, 'model_source': source,
        'experiment_protocol_sha256': fingerprint(experiment), 'analysis_report_sha256': digest(args.results),
        'files_sha256': dict(sorted(files.items())), 'source_files_sha256': {name: verified[path] for name, path in sorted(copies.items())},
        'source_path_mapping': dict(sorted(copies.items())),
        'optional_descriptive_evidence': [path for path in OPTIONAL_EVIDENCE if path in copies],
        'packaging_implementation_sha256': digest(Path(__file__)),
        'zip_prefix': ZIP_PREFIX, 'base_weights_included': False, 'raw_generations_included': False,
        'reference_caches_included': False, 'optimizer_checkpoints_included': False, 'private_documents_included': False,
        'public_preference_pair_code_included': True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        verify_package(output, files, manifest, source)
    else:
        with tempfile.TemporaryDirectory(prefix='.dpo-release-', dir=output.parent) as tmp:
            staging = Path(tmp) / 'release'
            staging.mkdir()
            for name, path in copies.items():
                destination = staging / member(name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(safe_path(path), destination)
            for name, data in generated.items():
                destination = staging / member(name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            (staging / 'release_manifest.json').write_bytes(json_bytes({'sha256': fingerprint(manifest), 'manifest': manifest}))
            verify_package(staging, files, manifest, source)
            check_inventory(verified)
            staging.rename(output)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dpo-zip-', dir=archive.parent) as tmp:
        pending = Path(tmp) / 'release.zip'
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
            for name in sorted(set(files) | {'release_manifest.json'}):
                info = zipfile.ZipInfo(ZIP_PREFIX + member(name), date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                zipped.writestr(info, (output / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(pending) as zipped:
            require(zipped.testzip() is None and zipped.namelist() == [ZIP_PREFIX + name for name in sorted(set(files) | {'release_manifest.json'})],
                    'ZIP member integrity/order mismatch')
            for name, expected in package_inventory(output).items():
                require(hashlib.sha256(zipped.read(ZIP_PREFIX + name)).hexdigest() == expected, 'ZIP payload checksum mismatch')
        if archive.exists():
            require(digest(archive) == digest(pending), 'Existing ZIP differs; choose a new release destination')
        else:
            pending.rename(archive)
    verify_package(output, files, manifest, source)
    check_inventory(verified)
    require((digest(PRIOR_RELEASE) if safe_path(PRIOR_RELEASE).exists() else None) == prior, 'Historical SFT release changed')
    result = {
        'schema_version': 1, 'complete': True, 'directory': relative(output), 'archive': relative(archive),
        'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size,
        'release_manifest_sha256': digest(output / 'release_manifest.json'),
        'file_count': len(files) + 1, 'model_count': len(models), 'representative_seed': 42,
        'recommended_model': manifest['recommended_model'], 'files_sha256': package_inventory(output),
        'checks': {'all_declared_models_and_seeds_included': True, 'source_and_packaged_adapters_verified': True,
                   'analysis_file_inventory_verified': True, 'prepared_and_final_freeze_files_verified': True,
                   'final_evaluation_weights_match_models': True, 'deterministic_sorted_zip_verified': True,
                   'only_allowed_package_members': True, 'historical_sft_release_unchanged': True},
        'base_weights_included': False, 'raw_generations_included': False, 'reference_caches_included': False,
        'optimizer_checkpoints_included': False, 'private_documents_included': False,
        'prior_sft_release_sha256': prior,
    }
    data = json_bytes(result)
    if verification.exists():
        require(verification.read_bytes() == data, 'Existing verification report differs; refusing overwrite')
    else:
        verification.parent.mkdir(parents=True, exist_ok=True)
        with verification.open('xb') as stream:
            stream.write(data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('reports/dpo/results.json'))
    parser.add_argument('--protocol', type=Path, default=Path('reports/dpo/experiment_protocol.json'))
    parser.add_argument('--freeze', type=Path, default=Path('reports/dpo/final_freeze.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/dpo_experiment_v1'))
    parser.add_argument('--archive', type=Path, default=Path('outputs/dpo_experiment_v1.zip'))
    parser.add_argument('--verification', type=Path, default=Path('reports/dpo/release_verification.json'))
    parser.add_argument('--model-card', type=Path, default=Path('DPO_MODEL_CARD.md'))
    parser.add_argument('--readme', type=Path, default=Path('DPO_README.md'))
    parser.add_argument('--data-notices', type=Path, default=Path('DATA_NOTICES.md'))
    args = parser.parse_args()
    os.chdir(ROOT)
    result = export(args)
    print(json.dumps({key: result[key] for key in ('archive', 'archive_sha256', 'archive_bytes', 'model_count', 'recommended_model')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
