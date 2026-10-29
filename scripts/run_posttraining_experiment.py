"""Freeze and run the predeclared, retained-C42 preference experiment.

Preparation and auditing are CPU-only. Training/generation is delegated to the
existing scripts; program strings are never executed here. The sealed final
cohort is opened only after every declared prerequisite has been audited.
"""

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from codealign.evaluation import file_sha256, fingerprint, text_sha256
from codealign.sft_artifacts import verify_adapter


RETAINED = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
SOURCE_TRAIN = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'
FINAL_SHA = 'b8ece3af452143ffcfc21b4fa1199a65fac1fd9f8f05d1f0b700a722ff80785d'
SOURCE_ADAPTER = 'adapters/edit_sft_coverage_C_42'
SOURCE_FILE = 'data/mbpp_source/train.jsonl'
MODEL_SOURCE = 'configs/model_smoke.json'
FINAL_DATA = 'data/dpo_final_v1'
SEEDS = [42, 7, 2026]
TEMPLATES = {
    'pilot': 'configs/edit_eval_pilot_coverage_C_42.json',
    'confirmation': 'configs/edit_eval_confirmation_coverage_C_42.json',
    'mbpp_regression': 'configs/eval_mbpp_validation_seed42.json',
    'quixbugs_regression': 'configs/edit_eval_quixbugs_seed42.json',
}
BASELINE_OUTPUTS = {
    'pilot': 'outputs/edit_coverage_C_pilot_42',
    'confirmation': 'outputs/edit_coverage_C_confirmation_42',
    'mbpp_regression': 'outputs/mbpp_validation_seed42',
    'quixbugs_regression': 'outputs/edit_quixbugs_seed42',
}
SPLIT_COUNTS = {'pilot': 20, 'confirmation': 20, 'mbpp_regression': 27, 'quixbugs_regression': 40}
ORIGINAL_POOLS = ['outputs/dpo_preferences_v1', 'outputs/dpo_preferences_temperature1']
DEFAULT_EVIDENCE = ['outputs/dpo_preferences_combined', 'outputs/dpo_preferences_novel']
FINAL_PURPOSE = 'Once-only sealed79 preference-posttraining confirmation; all declared conditions and seeds, no selection'
REQUIRED_IMPLEMENTATIONS = (
    'scripts/run_posttraining_experiment.py', 'scripts/train_preferences.py',
    'scripts/evaluate_edit_repairs.py', 'scripts/audit_sft_improvement.py',
    'scripts/analyze_sft_improvement.py', 'scripts/analyze_posttraining.py',
    'docs/experiments/dpo-analysis-plan.md', 'docs/experiments/dpo-v1-plan.md',
    'docs/experiments/dpo-novel-coverage-plan.md',
    'codealign/posttraining.py', 'codealign/objectives.py', 'codealign/sft.py',
    'codealign/training_data.py', 'codealign/sft_artifacts.py', 'codealign/evaluation.py',
    'codealign/exact_edit.py', 'codealign/runner.py',
)
_AUDIT = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(path):
    """Keep lexical repository paths; allow only explicitly trusted asset links.

    An isolated final gate may reuse content-pinned large assets. An opt-in
    environment variable permits only the named top-level links to the exact
    canonical trusted-root child. Nested links and all code links stay forbidden.
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    relative = path.absolute().relative_to(ROOT)
    require('..' not in relative.parts, 'Parent traversal in artifact path')
    current = ROOT
    for index, part in enumerate(relative.parts):
        current = current / part
        if current.is_symlink():
            trusted = os.environ.get('CODEALIGN_SHARED_ASSETS_ROOT')
            allowed = index == 0 and part in {'data', 'models', 'adapters', 'outputs', '.venv'} and trusted
            require(allowed, 'Symlink in artifact path: ' + str(path))
            trusted_root = Path(trusted).expanduser()
            require(trusted_root.is_absolute() and trusted_root.is_dir(), 'Invalid trusted shared-assets root')
            expected = trusted_root.resolve(strict=True) / part
            require(not expected.is_symlink() and current.resolve(strict=True) == expected,
                    'Asset link does not target the exact trusted directory: ' + str(path))
    return path


def path_text(path):
    return safe_path(path).relative_to(ROOT).as_posix()


def load(path):
    return json.loads(safe_path(path).read_text())


def read(path):
    return [json.loads(line) for line in safe_path(path).read_text().splitlines()]


def digest(path):
    path = safe_path(path)
    require(path.is_file(), 'Missing regular artifact: ' + str(path))
    return file_sha256(path)


def pin(inventory, path, expected=None):
    name = path_text(path)
    actual = digest(path)
    require(expected is None or actual == expected, 'Artifact checksum mismatch: ' + name)
    require(name not in inventory or inventory[name] == actual, 'Conflicting artifact pin: ' + name)
    inventory[name] = actual
    return actual


def snapshot(directory):
    directory = safe_path(directory)
    require(directory.is_dir(), 'Missing artifact directory: ' + str(directory))
    result = {}
    for path in sorted(directory.rglob('*')):
        require(not path.is_symlink(), 'Symlink in artifact inventory')
        if path.is_file():
            pin(result, path)
    return result


def check_files(inventory):
    require(inventory, 'Empty frozen file inventory')
    for path, expected in inventory.items():
        require(digest(path) == expected, 'Frozen artifact changed: ' + path)


def write_immutable(path, value):
    path = safe_path(path)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if path.exists():
        require(path.is_file() and path.read_bytes() == data, 'Refusing to replace frozen file: ' + path_text(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    try:
        pending.write_bytes(data)
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def wrapped(path):
    saved = load(path)
    require(set(saved) == {'sha256', 'protocol'} and fingerprint(saved['protocol']) == saved['sha256'],
            'Protocol fingerprint mismatch: ' + path_text(path))
    return saved['protocol']


def versions():
    return {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')}


def auditor():
    global _AUDIT
    if _AUDIT is None:
        from audit_sft_improvement import Audit
        _AUDIT = Audit()
    return _AUDIT


def empty_or_absent(directory):
    directory = safe_path(directory)
    require(not directory.exists() or (directory.is_dir() and not any(directory.iterdir())),
            'Premature final-evaluation artifacts already exist: ' + path_text(directory))


def check_evaluation(item, complete_required=True):
    """Check complete reports without rewriting; also audit a partial resume."""
    from audit_sft_improvement import GENERATED_FIELDS, validate_execution
    from codealign.evaluation import assert_disjoint, extract_candidate
    from codealign.exact_edit import validate_interface
    from codealign.runner import load_execution_config

    folder = safe_path(item['output'])
    config = load(item['config'])
    if not (folder / 'protocol.json').exists():
        empty_or_absent(folder)
        require(not complete_required, 'Evaluation has not started: ' + item['output'])
        return None
    protocol = wrapped(folder / 'protocol.json')
    require(protocol['config'] == config, 'Evaluation configuration differs from prepared contract')
    audit = auditor()
    audit.model(protocol)
    audit.implementation(protocol)
    require(protocol['execution'] == load_execution_config(), 'Docker execution protocol changed')
    require(protocol['versions'] == versions(), 'Evaluation runtime versions changed')
    adapter = safe_path(config['adapter_path'])
    require(protocol['adapter_files_sha256'] == {name: digest(adapter / name) for name in
            ('adapter_config.json', 'adapters.safetensors')}, 'Evaluation adapter weights/config changed')
    data = safe_path(config['dataset_dir'])
    manifest = load(data / 'manifest.json')
    require(digest(data / 'manifest.json') == protocol['dataset_manifest_sha256']
            and digest(data / 'valid.jsonl') == protocol['dataset_sha256'] == manifest['file_sha256']['valid.jsonl'],
            'Evaluation dataset changed')
    rows = read(data / 'valid.jsonl')
    require(protocol['task_ids'] == manifest['task_ids'] == [r['task_id'] for r in rows], 'Evaluation task order changed')
    assert_disjoint(rows, read(config['source_training_file']))
    if (folder / 'report.json').exists() and load(folder / 'report.json')['summary']['complete']:
        return audit.strict_evaluation(folder)
    require(not complete_required, 'Evaluation is incomplete: ' + item['output'])
    results = read(folder / 'results.jsonl') if (folder / 'results.jsonl').exists() else []
    require([r['task_id'] for r in results] == protocol['task_ids'][:len(results)], 'Invalid partial evaluation cursor')
    by_task = {r['task_id']: r for r in rows}
    cache_names = {task.replace('/', '_') + '.json': task for task in by_task}
    require(len(cache_names) == len(rows), 'Evaluation task IDs collide in cache filenames')
    tokenizer = audit.tokenizer(protocol)
    cached = {}
    generation_dir = safe_path(folder / 'generations')
    for path in sorted(generation_dir.glob('*')):
        require(path.name in cache_names, 'Unknown cached generation file')
        generated = load(path)
        task = cache_names[path.name]
        tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': by_task[task]['prompt']}],
                                               tokenize=True, return_dict=False, add_generation_prompt=True)
        require(set(generated) == GENERATED_FIELDS and generated['task_id'] == task
                and generated['protocol_sha256'] == fingerprint(protocol)
                and generated['prompt_tokens_sha256'] == fingerprint(tokens)
                and type(generated['prompt_tokens']) is int and generated['prompt_tokens'] == len(tokens)
                and len(tokens) <= config['max_prompt_tokens'], 'Invalid cached generation identity/prompt')
        require(isinstance(generated['response'], str) and type(generated['generation_tokens']) is int
                and 0 < generated['generation_tokens'] <= config['max_tokens']
                and generated['finish_reason'] in ('stop', 'length', 'generation_timeout')
                and math.isfinite(generated['generation_seconds']) and generated['generation_seconds'] >= 0
                and type(generated['peak_mlx_memory_bytes']) is int and generated['peak_mlx_memory_bytes'] >= 0,
                'Invalid cached generation budgets/diagnostics')
        cached[task] = generated
    for row, result in zip(rows, results):
        require(result['task_id'] in cached and all(result.get(k) == v for k, v in cached[result['task_id']].items()),
                'Partial journal/cache mismatch')
        parsed = extract_candidate(result['response'])
        code, extraction = parsed['code'], parsed['status']
        if extraction == 'parsed':
            try:
                validate_interface(row['mutation']['code'], code)
            except ValueError:
                code, extraction = '', 'interface_error'
        require(result['code'] == code and result['response_sha256'] == text_sha256(result['response'])
                and result['code_sha256'] == text_sha256(code), 'Partial extraction/text checksum mismatch')
        execution = result['execution']
        if result['finish_reason'] == 'generation_timeout':
            require(result['status'] == 'generation_timeout' and execution is None, 'Timed-out candidate received execution credit')
        elif extraction != 'parsed':
            require(result['status'] == extraction and execution is None, 'Invalid candidate received execution credit')
        else:
            require(execution is not None and execution['status'] == result['status'], 'Missing partial execution evidence')
            validate_execution(execution, len(row['source_tests']) + len(row['extra_tests']))
        checks = {} if execution is None else {c['index']: c['status'] for c in execution['tests'] if c['index'] is not None}
        n = len(row['source_tests'])
        flags = {'public_passed': checks.get(row['public_test_index']) == 'pass',
                 'source_passed': all(checks.get(i) == 'pass' for i in range(n)),
                 'extra_passed': all(checks.get(i) == 'pass' for i in range(n, n + len(row['extra_tests'])))}
        require(all(result[k] == v for k, v in flags.items()), 'Partial test outcome flags changed')
    return None


def verify_training(run, require_publication=True):
    """Verify optimizer cursor, immutable references and final export receipts."""
    from codealign.posttraining import fixed_pair_plan, validate_pairs, validate_reference_cache
    from codealign.training_data import encode_completion
    from train_preferences import validate_history
    from transformers import AutoTokenizer

    folder = safe_path(run['adapter_path'])
    config = load(run['train_config'])
    source = load(config['model_source'])
    saved, report = verify_adapter(folder, source)
    protocol = wrapped(folder / 'protocol.json')
    steps = 240 if run['condition'] == 'chosen_sft' else 120
    require(protocol == report['protocol'] and protocol['config'] == config
            and config['seed'] == run['seed'] and config['source_adapter'] == SOURCE_ADAPTER
            and config['objective'] == ('sft' if run['condition'] == 'chosen_sft' else 'dpo'), 'Training identity/config mismatch')
    require(protocol['versions'] == versions() and protocol['source_training_sha256'] == SOURCE_TRAIN,
            'Training runtime/source split changed')
    require(report['complete'] is True and report['completed_steps'] == report['planned_steps']
            == protocol['optimizer_steps'] == config['max_optimizer_steps'] == steps, 'Incomplete training budget')
    require(report['source_sft_adapter_sha256'] == RETAINED and report['initialization_proof']['maximum_absolute_error'] == 0
            and 0 <= report['initial_metrics']['policy_reference_max_abs_delta'] < 1e-5
            and abs(report['initial_metrics']['dpo_loss'] - math.log(2)) < 1e-5, 'Wrong starting policy/reference')
    require(report['reference_source_unchanged'] is True and report['base_and_tokenizer_files_unchanged'] is True
            and report['truncated_examples'] == 0 and report['adapter_sha256'] != RETAINED
            and math.isfinite(report['final_reload_probe_loss_error'])
            and 0 <= report['final_reload_probe_loss_error'] <= 1e-5, 'Invalid training/export diagnostics')
    for name, expected in protocol['implementation_sha256'].items():
        require(digest(name) == expected, 'Training implementation changed: ' + name)
    for name, expected in protocol['source_sft_adapter_files_sha256'].items():
        require(digest(Path(SOURCE_ADAPTER) / name) == expected, 'Source SFT changed')
    require(wrapped(Path(SOURCE_ADAPTER) / 'protocol.json') == load(Path(SOURCE_ADAPTER) / 'report.json')['protocol']
            and load(Path(SOURCE_ADAPTER) / 'protocol.json')['sha256'] == protocol['source_sft_protocol_sha256'],
            'Source SFT lineage changed')
    manifest = load(config['data_manifest'])
    require(digest(config['data_file']) == config['data_sha256'] == protocol['training_data_sha256']
            == manifest['file_sha256'][Path(config['data_file']).name]
            and digest(config['data_manifest']) == config['data_manifest_sha256'] == protocol['training_manifest_sha256'],
            'Training data/manifest changed')
    rows = read(config['data_file'])
    validate_pairs(rows, read(SOURCE_FILE))
    plan = fixed_pair_plan(len(rows), config['epochs'], 2, config['seed'], steps)
    require(fingerprint(plan) == protocol['plan_sha256'] and report['training_pairs'] == len(rows)
            and report['unique_training_tasks'] == len({r['task_id'] for r in rows}), 'Training plan/denominator changed')
    os.environ['HF_HUB_OFFLINE'] = '1'
    tokenizer = AutoTokenizer.from_pretrained(source['local_dir'], trust_remote_code=False, local_files_only=True)
    encoded = [{'pair_id': row['pair_id'], 'example_id': row['example_id'],
                'chosen': encode_completion(tokenizer, row['prompt'], row['chosen'], config['max_seq_length']),
                'rejected': encode_completion(tokenizer, row['prompt'], row['rejected'], config['max_seq_length'])} for row in rows]
    require(fingerprint(encoded) == protocol['encoded_pairs_sha256'], 'Tokenized preference pairs changed')
    require(fingerprint([r['pair_id'] for r in rows]) == protocol['pair_ids_sha256']
            and fingerprint([{'example_id': r['example_id'], 'task_id': r['task_id'],
                              'prompt_sha256': text_sha256(r['prompt'])} for r in rows]) == protocol['prompt_identity_sha256'],
            'Training pair/prompt identity changed')
    history = report['training_curve']
    require(len(history) == steps and [r['step'] for r in history] == list(range(1, steps + 1)), 'Missing optimizer updates')
    validate_history(history, plan, encoded, config)
    require(read(folder / 'curve.jsonl') == history, 'Optimizer journal differs from checkpoint/report')
    totals = {'training_policy_response_forwards': 'response_forwards', 'total_pairs_seen': 'pairs',
              'total_actual_completion_tokens': 'completion_tokens', 'training_forward_input_tokens': 'input_tokens'}
    require(all(report[k] == sum(row[v] for row in history) for k, v in totals.items())
            and report['training_policy_response_forwards'] == report['policy_response_forwards'] == 480,
            'Training usage accounting mismatch')
    require(digest(protocol['reference_cache_path']) == protocol['reference_cache_sha256'], 'Reference cache changed')
    cache = load(protocol['reference_cache_path'])
    expected_key = {
        'source_adapter_files_sha256': protocol['source_sft_adapter_files_sha256'],
        'source_training_protocol_sha256': protocol['source_sft_protocol_sha256'],
        'model_source': source, 'model_files_sha256': protocol['model_files_sha256'],
        'data_sha256': protocol['training_data_sha256'], 'data_manifest_sha256': protocol['training_manifest_sha256'],
        'encoded_pairs_sha256': protocol['encoded_pairs_sha256'],
        'implementation_sha256': protocol['implementation_sha256'], 'versions': protocol['versions'],
        'score_contract': 'completion-only shifted sequence SUM including chat EOS; frozen retained SFT before updates',
    }
    require(cache['key'] == expected_key and fingerprint(cache['key']) == protocol['reference_cache_key_sha256']
            and cache['entries_sha256'] == protocol['reference_entries_sha256'], 'Reference cache lineage differs')
    validate_reference_cache(cache, expected_key, encoded)
    latest = load(folder / 'latest.json')
    require(latest['checkpoint'] == f'checkpoints/step-{steps:05d}', 'Latest checkpoint is not final fixed step')
    checkpoint = safe_path(folder / latest['checkpoint'])
    require(digest(checkpoint / 'checkpoint.json') == latest['metadata_sha256'], 'Final checkpoint metadata changed')
    state = load(checkpoint / 'checkpoint.json')
    require(state['protocol_sha256'] == saved['sha256'] and state['step'] == steps and state['history'] == history
            and state['metrics_history'] == report['metrics_history'] and state['checkpoint_metrics'] == report['final_metrics']
            and set(state['files_sha256']) == {'adapters.safetensors', 'adapter_config.json', 'training_state.npz'},
            'Final checkpoint/report cursor disagreement')
    for name, expected in state['files_sha256'].items():
        require(digest(checkpoint / name) == expected, 'Checkpoint file changed: ' + name)
        if name != 'training_state.npz':
            require(digest(folder / name) == expected, 'Export differs from final checkpoint')
    require(load(folder / 'finalization.json') == {
        'schema_version': 1, 'protocol_sha256': saved['sha256'], 'checkpoint': latest['checkpoint'],
        'checkpoint_metadata_sha256': latest['metadata_sha256'],
        'files_sha256': {name: digest(folder / name) for name in ('adapters.safetensors', 'adapter_config.json', 'report.json')}},
        'Final export receipt mismatch')
    if require_publication:
        require(load(run['training_report']) == report, 'Published training report missing or differs')
    return report


def declared_source_files(manifest, inventory):
    """Union builders may expose recursive input pins under this shared field."""
    for name, expected in manifest.get('source_files_sha256', {}).items():
        pin(inventory, name, expected)


def evidence(folder, inventory):
    """Pin actual completed pools and collect only sampled, parsed completions."""
    folder = safe_path(folder)
    report = load(folder / 'report.json')
    require(report.get('complete') is True and report.get('source_adapter_sha256') == RETAINED,
            'Candidate evidence is incomplete/from another SFT: ' + path_text(folder))
    inventory.update(snapshot(folder))
    for key, name in (('candidate_journal_sha256', 'generations.jsonl'),
                      ('graded_candidates_sha256', 'graded_candidates.jsonl'), ('pair_audit_sha256', 'pair_audit.json')):
        if key in report:
            pin(inventory, folder / name, report[key])
    if (folder / 'protocol.json').exists():
        protocol = wrapped(folder / 'protocol.json')
        for field in ('sampling_protocol_sha256', 'union_protocol_sha256'):
            if field in report:
                require(report[field] == fingerprint(protocol), 'Candidate report/protocol link changed')
        if 'config' in protocol and 'source_adapter' in protocol['config']:
            cfg = protocol['config']
            require(cfg['source_adapter'] == SOURCE_ADAPTER and protocol['source_adapter_sha256'] == RETAINED,
                    'Candidate pool used another starting model')
            for key in ('data_file', 'data_manifest', 'audit_ledger'):
                pin(inventory, cfg[key])
            require(digest(cfg['data_file']) == protocol['input_data_sha256']
                    and digest(cfg['data_manifest']) == protocol['input_manifest_sha256']
                    and protocol['source_training_sha256'] == SOURCE_TRAIN,
                    'Candidate source-data lineage changed')
            data_manifest = load(cfg['data_manifest'])
            builder_path = safe_path(cfg['data_manifest']).parent / 'protocol.json'
            if 'builder_protocol_sha256' in data_manifest:
                builder = wrapped(builder_path)
                require(fingerprint(builder) == data_manifest['builder_protocol_sha256'], 'Candidate dataset builder changed')
                pin(inventory, builder_path)
                for key, path in (('source_records_sha256', 'data/dpo_novel_source/records.jsonl'),
                                  ('selection_sha256', 'configs/dpo_novel_selection.json'),
                                  ('label_review_sha256', 'configs/dpo_novel_label_review.json'),
                                  ('blind_audit_sha256', 'configs/dpo_novel_audit.json')):
                    if key in builder:
                        pin(inventory, path, builder[key])
                for name, expected in builder.get('implementations_sha256', {}).items():
                    pin(inventory, name, expected)
        for field in ('implementation_sha256', 'implementations_sha256'):
            for name, expected in protocol.get(field, {}).items():
                pin(inventory, name, expected)
        for pool in protocol.get('source_pools', []):
            for name, expected in pool['files_sha256'].items():
                pin(inventory, Path(pool['directory']) / name, expected)
        if 'combined_candidates_sha256' in protocol:
            pin(inventory, folder / 'combined_candidates.jsonl', protocol['combined_candidates_sha256'])
    if (folder / 'sampling_summary.json').exists():
        summary = load(folder / 'sampling_summary.json')
        require(summary.get('complete') is True and summary['planned_candidates'] == summary['completed_candidates']
                and summary['source_adapter_sha256'] == RETAINED
                and summary['protocol_sha256'] == fingerprint(protocol)
                and summary['generations_sha256'] == digest(folder / 'generations.jsonl'), 'Candidate sampling is incomplete/changed')
    for path in sorted(folder.rglob('manifest.json')):
        manifest = load(path)
        declared_source_files(manifest, inventory)
        for name, expected in manifest.get('file_sha256', {}).items():
            require(Path(name).name == name, 'Unsafe candidate manifest filename')
            pin(inventory, path.parent / name, expected)
        if 'protocol_sha256' in manifest:
            require(fingerprint(wrapped(path.parent / 'protocol.json')) == manifest['protocol_sha256'],
                    'Candidate pair manifest/protocol link changed')
        if path == folder / 'pairs/manifest.json' and 'pair_manifest' in report:
            require(report['pair_manifest'] == manifest, 'Candidate report/pair manifest changed')
    completions = {}
    candidate_paths = sorted(set(folder.rglob('graded_candidates.jsonl')) | set(folder.rglob('combined_candidates.jsonl')))
    for path in candidate_paths:
        for row in read(path):
            if row.get('parse_status') == 'parsed' and row.get('finish_reason') == 'stop':
                require(isinstance(row['code'], str), 'Invalid graded candidate body')
                completions.setdefault(row['example_id'], set()).add('```python\n' + row['code'] + '\n```')
    return completions


def core_files():
    names = set(REQUIRED_IMPLEMENTATIONS)
    names.update(path_text(path) for path in (ROOT / 'scripts').glob('*.py')
                 if any(word in path.name for word in ('preference', 'posttraining', 'dpo')))
    return sorted(names)


def prepare(pairs_directory, report_path, candidate_evidence):
    from codealign.posttraining import validate_pairs
    from codealign.runner import load_execution_config

    if safe_path(report_path).exists():
        protocol = verify_prepared(report_path)
        require(protocol['pairs_directory'] == path_text(pairs_directory)
                and protocol['candidate_evidence'] == [path_text(p) for p in candidate_evidence],
                'Existing preparation uses different preference evidence')
        return protocol
    pairs_directory = safe_path(pairs_directory)
    manifest = load(pairs_directory / 'manifest.json')
    pair_protocol = wrapped(pairs_directory / 'protocol.json')
    require(manifest['protocol_sha256'] == fingerprint(pair_protocol) and manifest['source_training_sha256'] == SOURCE_TRAIN
            and manifest['source_adapter_sha256'] == RETAINED, 'Preference manifest/protocol/source mismatch')
    require(manifest.get('test_only') is not True and manifest.get('preference_pool_eligible') is not False,
            'Synthetic implementation fixtures cannot enter the experiment')
    inputs = {}
    for name in ('manifest.json', 'protocol.json'):
        pin(inputs, pairs_directory / name)
    declared_source_files(manifest, inputs)
    for name, expected in manifest['file_sha256'].items():
        require(Path(name).name == name, 'Unsafe pair manifest filename')
        pin(inputs, pairs_directory / name, expected)
    weak, strong = (read(pairs_directory / name) for name in ('weak_matched.jsonl', 'enhanced_matched.jsonl'))
    require(len(strong) >= 20 and len({row['task_id'] for row in strong}) >= 15,
            'Training gate requires at least20 common pairs from at least15 source questions')
    require(len(weak) == len(strong) and [r['example_id'] for r in weak] == [r['example_id'] for r in strong]
            == manifest['matched_example_ids'], 'Weak/strong matched example order differs')
    pin(inputs, SOURCE_FILE, SOURCE_TRAIN)
    source_rows = read(SOURCE_FILE)
    validate_pairs(weak, source_rows)
    validate_pairs(strong, source_rows)
    for name, rows in (('weak_matched', weak), ('enhanced_matched', strong)):
        require(manifest['counts'][name] == len(rows) and manifest['unique_tasks'][name] == len({r['task_id'] for r in rows}),
                'Manifest preference denominator differs')
        for row in rows:
            require(row.get('test_only') is not True and row.get('preference_pool_eligible') is not False
                    and row.get('chosen_id') and row.get('rejected_id'), 'Preference row lacks real candidate provenance')
    identity_fields = ('example_id', 'task_id', 'group_id', 'source_record_hash', 'prompt')
    require(all(all(w[k] == s[k] for k in identity_fields) for w, s in zip(weak, strong)),
            'Weak/strong training prompt identity differs')
    different = [s['example_id'] for w, s in zip(weak, strong) if (w['chosen'], w['rejected']) != (s['chosen'], s['rejected'])]
    conditions = ['strong_dpo'] + (['weak_dpo'] if different else []) + ['chosen_sft']
    aliases = {} if different else {'weak_dpo': 'strong_dpo'}
    sampled = {}
    evidence_paths = list(dict.fromkeys(ORIGINAL_POOLS + [path_text(p) for p in candidate_evidence]))
    for folder in evidence_paths:
        for example, texts in evidence(folder, inputs).items():
            sampled.setdefault(example, set()).update(texts)
    require(all(row[side] in sampled.get(row['example_id'], set()) for row in weak + strong for side in ('chosen', 'rejected')),
            'Preference completion is not a completed, parsed sample from declared evidence')
    preflight_path = 'reports/dpo/training_preflight.json'
    preflight = load(preflight_path)
    require(preflight['complete'] is True and preflight['checks'] and all(value is True for value in preflight['checks'].values()),
            'Real-model trainer implementation preflight has not passed')
    pin(inputs, preflight_path)
    for path in sorted((ROOT / 'reports/dpo').glob('*.json')):
        if path != safe_path(report_path) and path.name != 'final_freeze.json':
            pin(inputs, path)
    pin(inputs, MODEL_SOURCE)
    pin(inputs, 'configs/execution.json')
    execution = load_execution_config()
    require(execution['network'] == 'none' and execution['read_only_rootfs'] is True and execution['host_mounts'] == [],
            'Execution must remain in the existing restricted Docker runner')
    source = load(MODEL_SOURCE)
    source_saved, source_report = verify_adapter(SOURCE_ADAPTER, source)
    require(source_report['complete'] is True and source_report['protocol'] == source_saved['protocol']
            and digest(Path(SOURCE_ADAPTER) / 'adapters.safetensors') == RETAINED, 'Retained C42 SFT changed')
    for name in ('adapters.safetensors', 'adapter_config.json', 'protocol.json', 'report.json'):
        pin(inputs, Path(SOURCE_ADAPTER) / name)
    for path in sorted(safe_path(source['local_dir']).iterdir()):
        if path.suffix in ('.json', '.txt', '.model', '.jinja', '.tiktoken') or path.name == source['weight_file']:
            pin(inputs, path, source['weight_sha256'] if path.name == source['weight_file'] else None)
    templates = {}
    for split, name in TEMPLATES.items():
        pin(inputs, name)
        config = load(name)
        require(config['adapter_path'] == SOURCE_ADAPTER and config['seed'] == 42 and config['temperature'] == 0
                and config['attempts_per_task'] == 1 and config['response_mode'] == 'module'
                and config['max_tokens'] == 512 and config['max_prompt_tokens'] == 2048
                and config['generation_timeout_seconds'] == 60 and config['memory_limit_gib'] == 8,
                'Historical matched evaluation template changed')
        data = Path(config['dataset_dir'])
        info = load(data / 'manifest.json')
        require(len(info['task_ids']) == SPLIT_COUNTS[split], 'Historical evaluation denominator changed')
        pin(inputs, data / 'manifest.json')
        pin(inputs, data / 'valid.jsonl', info['file_sha256']['valid.jsonl'])
        templates[split] = config
    final_manifest = load(Path(FINAL_DATA) / 'manifest.json')
    require(final_manifest['task_count'] == final_manifest['group_count'] == len(final_manifest['task_ids']) == 79
            and final_manifest['model_outputs_used_for_selection'] is False
            and final_manifest['source_training_sha256'] == SOURCE_TRAIN, 'Sealed final cohort contract differs')
    pin(inputs, Path(FINAL_DATA) / 'manifest.json')
    pin(inputs, Path(FINAL_DATA) / 'valid.jsonl', FINAL_SHA)
    configs, runs = {}, []
    for condition in conditions:
        for seed in SEEDS:
            name = f'{condition}_{seed}'
            steps = 240 if condition == 'chosen_sft' else 120
            pair_file = pairs_directory / ('weak_matched.jsonl' if condition == 'weak_dpo' else 'enhanced_matched.jsonl')
            train_path = f'configs/dpo_v1/train_{name}.json'
            adapter = f'adapters/dpo_v1_{name}'
            configs[train_path] = {
                'purpose': 'Predeclared matched preference posttraining from the identical retained C42 SFT',
                'objective': 'sft' if condition == 'chosen_sft' else 'dpo', 'beta': .1,
                'model_source': MODEL_SOURCE, 'source_adapter': SOURCE_ADAPTER, 'source_adapter_sha256': RETAINED,
                'source_training_file': SOURCE_FILE, 'data_file': path_text(pair_file),
                'data_sha256': digest(pair_file), 'data_manifest': path_text(pairs_directory / 'manifest.json'),
                'data_manifest_sha256': digest(pairs_directory / 'manifest.json'),
                'reference_cache_dir': 'data/dpo_v1_reference_cache', 'seed': seed,
                'epochs': math.ceil(2 * steps / len(strong)), 'max_optimizer_steps': steps,
                'gradient_accumulation_steps': 2, 'micro_batch_size': 1, 'learning_rate': 1e-6,
                'warmup_steps': 5, 'end_learning_rate_ratio': .1, 'optimizer': 'AdamW', 'weight_decay': 0.,
                'max_gradient_norm': 1., 'num_layers': 4, 'lora_parameters': {'rank': 8, 'scale': 16., 'dropout': 0.},
                'max_seq_length': 1024, 'checkpoint_every_steps': 60, 'report_every_steps': 20, 'memory_limit_gib': 8,
            }
            run = {'condition': condition, 'seed': seed, 'train_config': train_path, 'adapter_path': adapter,
                   'training_report': f'reports/dpo/training_{name}.json', 'evals': {}}
            splits = ['pilot', 'confirmation'] + (['mbpp_regression', 'quixbugs_regression'] if seed == 42 else []) + ['final']
            for split in splits:
                eval_path = f'configs/dpo_v1/eval_{name}_{split}.json'
                config = dict(templates['pilot' if split == 'final' else split], adapter_path=adapter)
                if split == 'final':
                    config.update(purpose=FINAL_PURPOSE, dataset_dir=FINAL_DATA)
                configs[eval_path] = config
                run['evals'][split] = {'config': eval_path, 'output': f'outputs/dpo_v1/{name}/{split}'}
            runs.append(run)
    baseline = {split: {'output': output} for split, output in BASELINE_OUTPUTS.items()}
    baseline_config = 'configs/dpo_v1/eval_retained_C42_final.json'
    configs[baseline_config] = dict(templates['pilot'], purpose=FINAL_PURPOSE, dataset_dir=FINAL_DATA)
    baseline['final'] = {'config': baseline_config, 'output': 'outputs/dpo_v1/retained_C42/final'}
    final_order = [baseline['final']] + [run['evals']['final'] for run in runs]
    for item in final_order:
        empty_or_absent(item['output'])
    implementations = {name: digest(name) for name in core_files()}
    clean = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *implementations], cwd=ROOT, check=False)
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', *implementations], cwd=ROOT,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
    require(clean.returncode == tracked.returncode == 0, 'Commit all frozen implementation/analysis files before prepare')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    config_hashes = {}
    for path, config in configs.items():
        write_immutable(path, config)
        pin(config_hashes, path)
    protocol = {
        'schema_version': 1, 'purpose': 'Frozen matched DPO/continued-SFT experiment; fresh sealed79 primary confirmation',
        'git_commit': commit, 'pairs_directory': path_text(pairs_directory),
        'candidate_evidence': [path_text(p) for p in candidate_evidence], 'source_pool_directories': evidence_paths,
        'common_pairs': len(strong), 'unique_source_questions': len({r['task_id'] for r in strong}),
        'matched_example_ids': manifest['matched_example_ids'], 'pair_content_differences': len(different),
        'different_example_ids': different, 'actual_conditions': conditions, 'condition_aliases': aliases,
        'seeds': SEEDS, 'evaluation_seed': 42, 'source_adapter': SOURCE_ADAPTER, 'source_adapter_sha256': RETAINED,
        'source_sft_protocol_sha256': source_saved['sha256'], 'input_files_sha256': inputs,
        'implementation_sha256': implementations, 'config_files_sha256': config_hashes, 'versions': versions(),
        'runs': runs, 'baseline': baseline, 'final_order': final_order,
        'final_dataset_sha256': FINAL_SHA, 'final_dataset_dir': FINAL_DATA,
        'final_freeze_file': path_text(safe_path(report_path).parent / 'final_freeze.json'),
        'analysis_plan': 'docs/experiments/dpo-analysis-plan.md',
        'limitations': ['At least20 pairs/15 questions is an engineering gate, not statistical power.',
            'Weak-DPO is aliased only when every ordered chosen/rejected TEXT pair is identical.',
            'Training response forwards match480; steps, tokens, reference/diagnostic cost, time and FLOPs differ.',
            'All seeds initialize the same retainedC42; all evaluations use the historical greedy seed42 protocol.',
            'Old40 internal and old27/Quix40 are development/regression; the sealed79 is the primary new cohort.',
            'Every declared final run is reported; no development-based omissions or best-seed selection.'],
    }
    check_files(inputs)
    check_files(implementations)
    write_immutable(report_path, {'sha256': fingerprint(protocol), 'protocol': protocol})
    return protocol


def verify_prepared(path):
    protocol = wrapped(path)
    for name in ('input_files_sha256', 'implementation_sha256', 'config_files_sha256'):
        check_files(protocol[name])
    require(protocol['versions'] == versions() and protocol['seeds'] == SEEDS
            and protocol['source_adapter_sha256'] == RETAINED and protocol['final_dataset_sha256'] == FINAL_SHA,
            'Prepared runtime/source/final contract changed')
    return protocol


def invoke(stage, arguments):
    started = time.monotonic()
    command = [sys.executable, *map(str, arguments)]
    result = subprocess.run(command, cwd=ROOT, check=False)
    events = safe_path('outputs/dpo_v1/driver_events.jsonl')
    events.parent.mkdir(parents=True, exist_ok=True)
    with events.open('a') as stream:
        stream.write(json.dumps({'stage': stage, 'command': command, 'returncode': result.returncode,
                                 'seconds': round(time.monotonic() - started, 6)}, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    require(result.returncode == 0, 'Experiment stage failed: ' + stage)


def run_evaluation(item):
    if check_evaluation(item, complete_required=False) is not None:
        print('Already audited complete; preserving evaluation bytes: ' + item['output'], flush=True)
        return
    args = ['scripts/evaluate_edit_repairs.py', '--config', item['config'], '--output', item['output']]
    if safe_path(Path(item['output']) / 'protocol.json').exists():
        args.append('--resume')
    invoke(item['output'], args)
    check_evaluation(item)


def verify_freeze(path, experiment):
    frozen = wrapped(path)
    require(frozen['experiment_protocol_sha256'] == fingerprint(experiment)
            and frozen['final_order'] == experiment['final_order'], 'Final freeze binds another experiment/order')
    for name in ('training_artifacts_sha256', 'prerequisite_evaluations_sha256'):
        check_files(frozen[name])
    return frozen


def freeze_final(experiment):
    path = experiment['final_freeze_file']
    if safe_path(path).exists():
        return verify_freeze(path, experiment)
    for item in experiment['final_order']:
        empty_or_absent(item['output'])
    training, evaluations = {}, {}
    for run in experiment['runs']:
        verify_training(run)
        training.update(snapshot(run['adapter_path']))
        pin(training, run['training_report'])
        for split, item in run['evals'].items():
            if split != 'final':
                check_evaluation(item)
                evaluations.update(snapshot(item['output']))
    for split, output in BASELINE_OUTPUTS.items():
        item = {'config': TEMPLATES[split], 'output': output}
        check_evaluation(item)
        evaluations.update(snapshot(output))
    frozen = {'schema_version': 1, 'experiment_protocol_sha256': fingerprint(experiment),
              'training_artifacts_sha256': training, 'prerequisite_evaluations_sha256': evaluations,
              'final_order': experiment['final_order'], 'final_dataset_sha256': FINAL_SHA,
              'policy': 'All declared final runs, baseline first then fixed condition/seed order; no outcome-based omissions'}
    write_immutable(path, {'sha256': fingerprint(frozen), 'protocol': frozen})
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('prepare', 'train', 'dev', 'regression', 'freeze-final', 'final'))
    parser.add_argument('--pairs', type=Path, default=Path('outputs/dpo_preferences_combined/pairs'))
    parser.add_argument('--report', type=Path, default=Path('reports/dpo/experiment_protocol.json'))
    parser.add_argument('--candidate-evidence', type=Path, action='append',
                        help='Repeat for complete sampled/combined provenance directories; defaults to combined and novel')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.phase == 'prepare':
        protocol = prepare(args.pairs, args.report, args.candidate_evidence or DEFAULT_EVIDENCE)
        print(json.dumps({'prepared_sha256': fingerprint(protocol), 'conditions': protocol['actual_conditions'],
                          'aliases': protocol['condition_aliases'], 'pairs': protocol['common_pairs'],
                          'questions': protocol['unique_source_questions']}, ensure_ascii=False))
        return
    protocol = verify_prepared(args.report)
    if args.phase == 'train':
        require(not safe_path(protocol['final_freeze_file']).exists(), 'Training is sealed by final freeze')
        for run in protocol['runs']:
            verify_prepared(args.report)
            arguments = ['scripts/train_preferences.py', '--config', run['train_config'], '--output', run['adapter_path'],
                         '--report', run['training_report']]
            if safe_path(Path(run['adapter_path']) / 'protocol.json').exists():
                arguments.append('--resume')
            invoke(run['condition'] + '/' + str(run['seed']), arguments)
            report = verify_training(run, require_publication=False)
            # The trainer's intact no-op intentionally writes no files. Recover a
            # missing publication copy only from its independently checked root.
            published = safe_path(run['training_report'])
            if published.exists() and load(published) != report:
                old = load(published)
                require(old['protocol_sha256'] == report['protocol_sha256'] and old['adapter_sha256'] == report['adapter_sha256'],
                        'Refusing to replace a different published training result')
                published.write_bytes(safe_path(Path(run['adapter_path']) / 'report.json').read_bytes())
            elif not published.exists():
                published.parent.mkdir(parents=True, exist_ok=True)
                published.write_bytes(safe_path(Path(run['adapter_path']) / 'report.json').read_bytes())
            verify_training(run)
    elif args.phase in ('dev', 'regression'):
        splits = ('pilot', 'confirmation') if args.phase == 'dev' else ('mbpp_regression', 'quixbugs_regression')
        for run in protocol['runs']:
            verify_training(run)
            for split in splits:
                if split in run['evals']:
                    verify_prepared(args.report)
                    run_evaluation(run['evals'][split])
    elif args.phase == 'freeze-final':
        frozen = freeze_final(protocol)
        print('Final weights and all prerequisites frozen: ' + fingerprint(frozen))
    else:
        require(safe_path(protocol['final_freeze_file']).is_file(), 'Final phase requires a completed freeze-final phase')
        verify_freeze(protocol['final_freeze_file'], protocol)
        for item in protocol['final_order']:
            verify_prepared(args.report)
            verify_freeze(protocol['final_freeze_file'], protocol)
            run_evaluation(item)


if __name__ == '__main__':
    main()
