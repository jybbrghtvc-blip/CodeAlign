"""Independently audit frozen SFT artifacts, cached evaluations, and Docker replay.

No model generations or optimizer updates are requested. Candidate and dataset
Python is parsed on the host; execution is restricted to the existing runner.
"""

import argparse
import ast
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from codealign.evaluation import file_sha256, fingerprint, summarize, text_sha256

SOURCE_TRAIN_SHA256 = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'
ORIGINAL_87_SHA256 = 'a549ac82875a64a748312e779e435da4fffa8c4f7e77367ceb8eb3fe31664852'
GENERATED_FIELDS = {'task_id', 'protocol_sha256', 'prompt_tokens_sha256', 'response', 'prompt_tokens',
                    'generation_tokens', 'finish_reason', 'generation_seconds', 'peak_mlx_memory_bytes'}
EXECUTION_STATUSES = {'pass', 'test_failure', 'runtime_error', 'unsupported_dependency',
                      'timeout', 'resource_limit', 'output_limit', 'process_error'}
NO_RAW_FIELDS = {'prompt', 'reference_code', 'code', 'completion', 'response',
                 'old', 'new', 'source_tests', 'extra_tests', 'reviewed_checks'}


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def structure(source):
    return ast.dump(ast.parse(source), include_attributes=False)


def no_raw_fields(value):
    if isinstance(value, dict):
        require(not (set(value) & NO_RAW_FIELDS), 'Raw task material appeared in publication audit')
        for item in value.values():
            no_raw_fields(item)
    elif isinstance(value, list):
        for item in value:
            no_raw_fields(item)


class Audit:
    def __init__(self):
        self.tokenizers = {}
        self.model_checks = {}
        self.data_checks = {}

    def model(self, protocol):
        source = protocol['model_source']
        model_path = Path(source['local_dir'])
        expected = protocol['model_files_sha256']
        key = (str(model_path.resolve()), fingerprint(expected))
        if key in self.model_checks:
            return self.model_checks[key]
        names = {p.name for p in model_path.glob('*.json')} | {source['weight_file']}
        require(names == set(expected), 'Model/tokenizer file inventory changed')
        for name, sha in expected.items():
            require(Path(name).name == name and file_sha256(model_path / name) == sha,
                    'Pinned model/tokenizer checksum mismatch')
        require(expected[source['weight_file']] == source['weight_sha256'], 'Base weight pin differs from protocol')
        require(load(protocol['config']['model_source']) == source, 'Model source configuration changed')
        result = {'model_revision': source['revision'], 'model_files_sha256': expected,
                  'verified_base_weights_and_tokenizer_files': True}
        self.model_checks[key] = result
        return result

    def tokenizer(self, protocol):
        key = (protocol['model_source']['local_dir'], fingerprint(protocol['model_files_sha256']))
        if key not in self.tokenizers:
            from transformers import AutoTokenizer
            os.environ['HF_HUB_OFFLINE'] = '1'
            self.tokenizers[key] = AutoTokenizer.from_pretrained(
                key[0], local_files_only=True, trust_remote_code=False)
        return self.tokenizers[key]

    def implementation(self, protocol):
        for name, sha in protocol['implementation_sha256'].items():
            require(file_sha256(name) == sha, 'A frozen implementation file changed: ' + name)

    def strict_evaluation(self, folder):
        from analyze_sft_improvement import audited_evaluation
        from codealign.exact_edit import apply_edit, validate_interface
        from codealign.evaluation import extract_candidate

        folder = Path(folder)
        report = audited_evaluation(folder)
        protocol = report['protocol']
        self.model(protocol)
        self.implementation(protocol)
        rows = read(Path(protocol['config']['dataset_dir']) / 'valid.jsonl')
        results = read(folder / 'results.jsonl')
        require([r['task_id'] for r in report['per_task']] == [r['task_id'] for r in rows],
                'Publication task order/count differs from frozen data')
        require(protocol['task_ids'] == [r['task_id'] for r in rows], 'Protocol task order changed')
        tokenizer = self.tokenizer(protocol)
        for row, result in zip(rows, results):
            cached = load(folder / 'generations' / (row['task_id'].replace('/', '_') + '.json'))
            require(set(cached) == GENERATED_FIELDS, 'Unexpected or missing generation cache fields')
            tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                                   tokenize=True, return_dict=False, add_generation_prompt=True)
            require(type(result['prompt_tokens']) is int and result['prompt_tokens'] == len(tokens)
                    and result['prompt_tokens_sha256'] == fingerprint(tokens), 'Prompt token count/fingerprint mismatch')
            require(len(tokens) <= protocol['config']['max_prompt_tokens'], 'Prompt exceeds its frozen budget')
            require(type(result['generation_tokens']) is int and 0 < result['generation_tokens'] <= protocol['config']['max_tokens'],
                    'Generation token count exceeds its frozen budget')
            require(result['finish_reason'] in ('stop', 'length', 'generation_timeout'), 'Unknown generation finish reason')
            require(math.isfinite(result['generation_seconds']) and result['generation_seconds'] >= 0,
                    'Invalid generation duration')
            mode = protocol['config'].get('response_mode', 'module')
            try:
                if mode == 'exact_edit':
                    candidate = apply_edit(row['mutation']['code'], result['response'])
                    extraction = 'parsed'
                else:
                    parsed = extract_candidate(result['response'])
                    candidate, extraction = parsed['code'], parsed['status']
                    if extraction == 'parsed':
                        validate_interface(row['mutation']['code'], candidate)
            except ValueError:
                candidate = ''
                extraction = 'invalid_edit' if mode == 'exact_edit' else 'interface_error'
            require(result['code'] == candidate, 'Strict extraction differs from execution journal')
            execution = result['execution']
            if result['finish_reason'] == 'generation_timeout':
                require(result['status'] == 'generation_timeout' and execution is None,
                        'Timed-out generation was incorrectly executed or accepted')
            elif extraction != 'parsed':
                require(result['status'] == extraction and execution is None,
                        'Invalid output received execution credit')
            else:
                require(execution is not None and result['status'] == execution['status'],
                        'A parsed candidate lacks matching execution evidence')
                validate_execution(execution, len(row['source_tests']) + len(row['extra_tests']))
            require(type(row['public_test_index']) is int and 0 <= row['public_test_index'] < len(row['source_tests']),
                    'Invalid public check index')
        return report

    def training_data(self, protocol):
        from codealign.diverse_mutations import generate_diverse_mutations
        from codealign.exact_edit import apply_edit, edit_prompt
        from codealign.evaluation import extract_candidate
        from codealign.mutations import generate_mutations
        from codealign.source_format import normalize_source
        from codealign.training_data import format_completion

        config = protocol['config']
        data = Path(config['data_dir'])
        key = (str(data), protocol['training_data_sha256'], config['response_mode'])
        if key in self.data_checks:
            return self.data_checks[key]
        manifest = load(data / 'manifest.json')
        require(file_sha256(data / 'manifest.json') == protocol['training_manifest_sha256'], 'Training manifest changed')
        require(file_sha256(data / 'train.jsonl') == protocol['training_data_sha256']
                == manifest['file_sha256']['train.jsonl'], 'Training data checksum mismatch')
        source_path = Path('data/mbpp_source/train.jsonl')
        require(file_sha256(source_path) == SOURCE_TRAIN_SHA256 == manifest['source_training_sha256'],
                'Original pinned source-training partition changed')
        old_path = Path('data/sft_curated_v2/train.jsonl')
        require(file_sha256(old_path) == ORIGINAL_87_SHA256, 'Original87 preservation anchor changed')
        old = {r['example_id']: r for r in read(old_path)}
        source = {r['task_id']: r for r in read(source_path)}
        excluded = set()
        for name in ('configs/train_curated_v1.json', 'configs/train_curated_v2.json'):
            excluded.update(load(name)['excluded_review_notes'])
        excluded.update(item.split('/')[-1] for item in load('configs/execution.json')['exclude_reference_task_ids'])
        rows = read(data / 'train.jsonl')
        require(len({r['example_id'] for r in rows}) == len(rows), 'Duplicate training example ID')
        require(not ({r['task_id'].split('/')[-1] for r in rows} & excluded), 'Known-excluded reference entered training')
        mutant_cache = {}
        formatted, originals_present = [], 0
        for row in rows:
            original = source[row['task_id']]
            require(row['source_record_hash'] == original['record_hash'] and row['group_id'] == original['group_id'],
                    'Training source provenance mismatch')
            require(row['test_setup_code'] == original['test_setup_code'], 'Training setup differs from pinned source')
            mutation = row['mutation']
            require(text_sha256(mutation['code']) == mutation['mutation_id']
                    and row['example_id'] == row['task_id'] + '/' + mutation['mutation_id'], 'Mutation/example identifier mismatch')
            if row['task_id'] not in mutant_cache:
                mutants = list(generate_mutations(original['reference_code'], limit=24))
                mutants += list(generate_diverse_mutations(original['reference_code'], limit=24))
                mutant_cache[row['task_id']] = mutants
            require(mutation in mutant_cache[row['task_id']], 'Training mutant is outside the first24 declared candidates')
            require(row['public_test'] in row['reviewed_checks'], 'Public training check lacks reviewed provenance')
            require(row['reviewed_checks'][:len(original['tests'])] == original['tests'], 'Source checks were modified')
            parsed_check = ast.parse(row['public_test'])
            require(len(parsed_check.body) == 1 and isinstance(parsed_check.body[0], ast.Assert),
                    'Training public check is not one assertion')
            if config['response_mode'] == 'exact_edit':
                gold = apply_edit(mutation['code'], row['completion'])
                prompt = edit_prompt(original['instruction'], mutation['code'], row['public_test'])
                target = row['completion']
            else:
                parsed = extract_candidate(row['completion'])
                require(parsed['status'] == 'parsed', 'Training target does not parse')
                gold = parsed['code']
                prompt = (f"Task: {original['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
                          f"Known failing check:\n```python\n{row['public_test']}\n```\n\n"
                          'Return only the full corrected Python module. Preserve the function interfaces.')
                body = normalize_source(row['completion'], config.get('source_layout', 'verbatim'))
                target = format_completion(body, config.get('completion_format', 'raw_python'))
            require(structure(gold) == structure(original['reference_code']), 'Training gold AST differs from pinned original source')
            require(row['prompt'] == prompt, 'Training prompt contains unexpected material')
            formatted.append({'example_id': row['example_id'], 'completion': target})
            if row['example_id'] in old:
                originals_present += 1
                for field, value in old[row['example_id']].items():
                    if field not in ('completion', 'prompt'):
                        require(row.get(field) == value, 'An original87 record changed before the output transform')
        require(fingerprint(formatted) == protocol['formatted_training_targets_sha256'], 'Formatted training supervision changed')
        require(manifest['accepted_tasks'] == len({r['task_id'] for r in rows}), 'Training task denominator mismatch')
        if 'original_examples_preserved_before_layout' in manifest:
            require(originals_present == manifest['original_examples_preserved_before_layout'] == 87,
                    'Promised original87 records are missing')
        result = {'dataset_dir': str(data), 'dataset_sha256': protocol['training_data_sha256'],
                  'examples': len(rows), 'unique_tasks': len({r['task_id'] for r in rows}),
                  'unique_groups': len({r['group_id'] for r in rows}),
                  'all_gold_asts_equal_pinned_source': True, 'all_mutations_in_declared_first24': True,
                  'known_exclusion_union_respected': True, 'original87_records_present': originals_present,
                  'original_records_preserved_before_output_transform': True}
        self.data_checks[key] = result
        return result

    def adapter(self, directory):
        from codealign.sft_artifacts import verify_adapter
        from codealign.training_data import learning_rate_at, training_plan
        import numpy as np

        directory = Path(directory)
        saved = load(directory / 'protocol.json')
        protocol = saved['protocol']
        self.model(protocol)
        self.implementation(protocol)
        _, report = verify_adapter(directory, protocol['model_source'])
        require(report['protocol'] == protocol, 'Training report differs from saved protocol')
        dataset = self.training_data(protocol)
        config = protocol['config']
        plan = training_plan(dataset['examples'], config['epochs'], config['gradient_accumulation_steps'],
                             config['seed'], config.get('max_optimizer_steps'))
        steps = len(plan)
        require(report['complete'] and report['completed_steps'] == report['planned_steps'] == protocol['optimizer_steps'] == steps,
                'Final optimizer-step accounting mismatch')
        require(fingerprint(plan) == protocol['plan_sha256'], 'Training example/shuffle plan changed')
        rows = read(Path(config['data_dir']) / 'train.jsonl')
        history = report['training_curve']
        require([h['step'] for h in history] == list(range(1, steps + 1)), 'Missing or duplicate optimizer updates')
        for index, (entry, planned) in enumerate(zip(history, plan)):
            require(entry['example_ids'] == [rows[i]['example_id'] for i in planned['indices']]
                    and entry['examples'] == len(planned['indices']), 'Optimizer update used unexpected examples')
            rate = learning_rate_at(index, steps, config['warmup_steps'], config['learning_rate'], config['end_learning_rate_ratio'])
            require(entry['learning_rate'] == rate, 'Learning-rate schedule differs from the frozen plan')
        require(report['training_examples'] == dataset['examples'] and report['unique_training_tasks'] == dataset['unique_tasks'],
                'Reported training denominator differs from actual data')
        require(report['total_examples_seen'] == sum(h['examples'] for h in history), 'Example exposure count mismatch')
        latest = load(directory / 'latest.json')
        checkpoint = (directory / latest['checkpoint']).resolve()
        require(checkpoint.is_relative_to(directory.resolve()), 'Checkpoint path escapes adapter directory')
        require(file_sha256(checkpoint / 'checkpoint.json') == latest['metadata_sha256'], 'Final checkpoint metadata changed')
        state = load(checkpoint / 'checkpoint.json')
        require(state['step'] == steps and state['protocol_sha256'] == saved['sha256']
                and state['history'] == history, 'Final checkpoint cursor/history mismatch')
        for name, sha in state['files_sha256'].items():
            require(Path(name).name == name and file_sha256(checkpoint / name) == sha, 'Final checkpoint payload changed')
        for name in ('adapters.safetensors', 'adapter_config.json'):
            require(file_sha256(directory / name) == state['files_sha256'][name], 'Root adapter differs from final checkpoint')
        with np.load(checkpoint / 'training_state.npz', allow_pickle=False) as arrays:
            require('optimizer.step' in arrays.files and int(arrays['optimizer.step'].item()) == steps,
                    'Serialized optimizer cursor differs from completed updates')
            require(any(k.startswith('rng.') for k in arrays.files), 'Serialized RNG state is missing')
        require(math.isfinite(report['final_reload_probe_loss_error']) and report['final_reload_probe_loss_error'] <= 1e-5,
                'Final adapter reload probe failed')
        return {'adapter_dir': str(directory), 'seed': config['seed'], 'optimizer_updates': steps,
                'adapter_sha256': report['adapter_sha256'], 'training_protocol_sha256': saved['sha256'],
                'final_checkpoint_cursor_weights_config_and_optimizer_match': True,
                'dataset': dataset}


def validate_execution(execution, count):
    status = execution['status']
    require(status in EXECUTION_STATUSES, 'Unknown execution status')
    checks = execution.get('tests', [])
    if status in ('timeout', 'resource_limit', 'output_limit', 'process_error'):
        require(not checks, 'Killed execution contains unexpected partial test credit')
        return
    indices = [item['index'] for item in checks]
    if indices == [None]:
        require(status in ('runtime_error', 'unsupported_dependency') and checks[0]['status'] == status,
                'Invalid module-load failure evidence')
        return
    require(all(type(i) is int for i in indices) and indices == list(range(count)),
            'Execution has missing, repeated, reordered, or unexpected checks')
    require(all(c['status'] in ('pass', 'test_failure', 'runtime_error') for c in checks), 'Unknown per-check status')
    expected = ('runtime_error' if any(c['status'] == 'runtime_error' for c in checks) else
                'test_failure' if any(c['status'] == 'test_failure' for c in checks) else 'pass')
    require(expected == status, 'Aggregate execution status disagrees with its checks')


def execution_signature(result):
    return {'status': result['status'], 'checks': [(c['index'], c['status']) for c in result.get('tests', [])]}


def replay(folder, workers):
    from codealign.runner import run_code
    report = load(Path(folder) / 'report.json')
    rows = read(Path(report['protocol']['config']['dataset_dir']) / 'valid.jsonl')
    results = read(Path(folder) / 'results.jsonl')
    pending = [(row, result) for row, result in zip(rows, results) if result['execution'] is not None]

    def one(item):
        row, result = item
        executed = run_code(result['code'], row['source_tests'] + row['extra_tests'],
                            row['test_setup_code'], report['protocol']['execution'])
        require(execution_signature(executed) == execution_signature(result['execution']),
                'Docker replay category/check sequence differs for ' + row['task_id'])
        return row['task_id']

    with ThreadPoolExecutor(max_workers=workers) as pool:
        completed = list(pool.map(one, pending))
    return {'cached_executions_replayed': len(completed), 'all_status_and_check_sequences_identical': True,
            'invalid_or_generation_timeout_outputs_not_executed': len(rows) - len(completed)}


def snapshot(paths):
    return {str(path): file_sha256(path) for path in paths}


def resume_check(folder, kind, log_dir):
    folder = Path(folder)
    saved = load(folder / 'protocol.json')
    config = saved['protocol']['config']
    paths = [folder / name for name in ('protocol.json', 'report.json')]
    if kind == 'evaluation':
        paths = [p for p in paths if p.name != 'report.json'] + [folder / 'results.jsonl']
        paths += sorted((folder / 'generations').glob('*.json'))
        adapter = config['adapter_path']
        if adapter:
            paths += [Path(adapter) / n for n in ('adapters.safetensors', 'adapter_config.json')]
        script = 'scripts/evaluate_edit_repairs.py'
    else:
        paths += [folder / n for n in ('latest.json', 'adapters.safetensors', 'adapter_config.json', 'curve.jsonl')]
        checkpoint = folder / load(folder / 'latest.json')['checkpoint']
        paths += [p for p in checkpoint.iterdir() if p.is_file()]
        script = 'scripts/train_edit_sft_v2.py' if 'scripts/train_edit_sft_v2.py' in saved['protocol']['implementation_sha256'] else 'scripts/train_edit_sft.py'
    require(script in saved['protocol']['implementation_sha256'], 'Resume script was not part of the frozen protocol')
    before, report_before = snapshot(paths), load(folder / 'report.json')
    cache_inventory = sorted(p.name for p in (folder / 'generations').glob('*.json')) if kind == 'evaluation' else None
    with tempfile.TemporaryDirectory(prefix='resume-', dir=log_dir) as temporary:
        config_path = Path(temporary) / 'config.json'
        write(config_path, config)
        arguments = [sys.executable, script, '--config', str(config_path), '--output', str(folder), '--resume']
        result = subprocess.run(arguments, cwd=ROOT, capture_output=True, text=True, timeout=240)
    require(result.returncode == 0, 'Completed-artifact resume failed; see local audit log')
    require(snapshot(paths) == before and load(folder / 'report.json') == report_before,
            'Completed resume changed a journal, cached generation, weights, or report meaning')
    if cache_inventory is not None:
        require(cache_inventory == sorted(p.name for p in (folder / 'generations').glob('*.json')), 'Resume added generations')
    require(('Already complete; no generations repeated.' if kind == 'evaluation' else
             ('Training and finalization already complete; no files or updates repeated.' if script.endswith('_v2.py') else 'Training already complete; no updates repeated.')) in result.stdout, 'Resume did not explicitly confirm no work repeated')
    log = log_dir / (kind + '-' + fingerprint(str(folder))[:16] + '.txt')
    log.write_text(result.stdout + result.stderr)
    return {'already_complete_resume_preserved_all_artifacts': True, 'resume_log_sha256': file_sha256(log)}


def make_fixture(folder, target):
    """Construct a coherent one-task local fixture before intentional tampering."""
    source_report = load(Path(folder) / 'report.json')
    results = read(Path(folder) / 'results.jsonl')
    index = next((i for i, r in enumerate(results) if r['status'] == 'pass'), 0)
    result = copy.deepcopy(results[index])
    old_protocol = source_report['protocol']
    row = read(Path(old_protocol['config']['dataset_dir']) / 'valid.jsonl')[index]
    data = target / 'data'
    data.mkdir(parents=True)
    (data / 'valid.jsonl').write_text(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = copy.deepcopy(source_report['dataset'])
    manifest['task_ids'] = [row['task_id']]
    manifest['file_sha256']['valid.jsonl'] = file_sha256(data / 'valid.jsonl')
    write(data / 'manifest.json', manifest)
    protocol = copy.deepcopy(old_protocol)
    protocol['config']['dataset_dir'] = str(data)
    protocol['task_ids'] = [row['task_id']]
    protocol['dataset_manifest_sha256'] = file_sha256(data / 'manifest.json')
    protocol['dataset_sha256'] = file_sha256(data / 'valid.jsonl')
    sha = fingerprint(protocol)
    result['protocol_sha256'] = sha
    write(target / 'protocol.json', {'sha256': sha, 'protocol': protocol})
    (target / 'results.jsonl').write_text(json.dumps(result, ensure_ascii=False) + '\n')
    generations = target / 'generations'
    generations.mkdir()
    write(generations / (row['task_id'].replace('/', '_') + '.json'), {k: result[k] for k in GENERATED_FIELDS})
    report = copy.deepcopy(source_report)
    report.update(protocol=protocol, protocol_sha256=sha, dataset=manifest,
                  summary=summarize([result], 1), results_sha256=file_sha256(target / 'results.jsonl'))
    report['per_task'] = [{k: result[k] for k in source_report['per_task'][index]}]
    write(target / 'report.json', report)


def refresh_fixture_report(folder):
    result = read(folder / 'results.jsonl')[0]
    report = load(folder / 'report.json')
    report['results_sha256'] = file_sha256(folder / 'results.jsonl')
    report['summary'] = summarize([result], 1)
    report['per_task'] = [{k: result[k] for k in report['per_task'][0]}]
    write(folder / 'report.json', report)


def tamper_checks(audit, folder, log_dir):
    with tempfile.TemporaryDirectory(prefix='tamper-', dir=log_dir) as temporary:
        root = Path(temporary)
        fixture = root / 'positive'
        make_fixture(folder, fixture)
        audit.strict_evaluation(fixture)
        rejected = []
        for label in ('journal_response', 'cached_response', 'code_hash', 'pass_status', 'prompt_tokens_hash'):
            changed = root / label
            shutil.copytree(fixture, changed)
            result = read(changed / 'results.jsonl')[0]
            cache_path = next((changed / 'generations').glob('*.json'))
            cached = load(cache_path)
            if label == 'journal_response':
                result['response'] += '\nTAMPER'
                result['response_sha256'] = text_sha256(result['response'])
            elif label == 'cached_response':
                cached['response'] += '\nTAMPER'
            elif label == 'code_hash':
                result['code_sha256'] = '0' * 64
            elif label == 'pass_status':
                result['status'] = 'test_failure' if result['status'] == 'pass' else 'pass'
            else:
                # Change both copies and refresh publication checksums. Only
                # independently retokenizing the frozen prompt exposes this.
                result['prompt_tokens_sha256'] = cached['prompt_tokens_sha256'] = '0' * 64
            write(cache_path, cached)
            (changed / 'results.jsonl').write_text(json.dumps(result, ensure_ascii=False) + '\n')
            refresh_fixture_report(changed)
            try:
                audit.strict_evaluation(changed)
            except (ValueError, KeyError):
                rejected.append(label)
            else:
                raise ValueError('A coherent tampered fixture was accepted: ' + label)
    return {'one_task_positive_control_accepted': True, 'tampered_variants_rejected': rejected,
            'publication_checksums_refreshed_in_tampered_fixtures': True,
            'joint_cache_and_journal_prompt_hash_forgery_rejected_by_retokenization': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', action='append', type=Path, default=[])
    parser.add_argument('--adapter', action='append', type=Path, default=[])
    parser.add_argument('--report', type=Path, default=Path('reports/edit_sft/self_audit.json'))
    parser.add_argument('--replay-workers', type=int, default=4)
    parser.add_argument('--skip-replay', action='store_true')
    args = parser.parse_args()
    if not args.evaluation and not args.adapter:
        parser.error('At least one --evaluation or --adapter is required')
    if not 1 <= args.replay_workers <= 4:
        parser.error('--replay-workers must be between1 and4')
    os.chdir(ROOT)
    log_dir = Path('outputs/sft_improvement_audit') / str(time.time_ns())
    log_dir.mkdir(parents=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    audit = Audit()
    payload = {'schema_version': 1, 'all_required_checks_passed': False,
               'scope': 'Frozen SFT provenance, optimizer state, independent prompt tokenization, cache/journal integrity, no-op resumes, and optional unchanged-runner replay',
               'docker_replay_requested': not args.skip_replay, 'evaluations': [], 'adapters': []}
    stage = 'initialization'
    try:
        adapters = list(args.adapter)
        for folder in args.evaluation:
            stage = 'evaluation:' + str(folder)
            report = audit.strict_evaluation(folder)
            rows = read(Path(report['protocol']['config']['dataset_dir']) / 'valid.jsonl')
            adapter = report['protocol']['config']['adapter_path']
            if adapter is not None:
                adapters.append(Path(adapter))
            nonempty_extra = sum(bool(r['extra_tests']) for r in rows)
            entry = {'evaluation_dir': str(folder), 'tasks': len(rows),
                     'protocol_sha256': report['protocol_sha256'], 'results_sha256': report['results_sha256'],
                     'dataset_sha256': report['protocol']['dataset_sha256'],
                     'all_prompt_token_hashes_recomputed_offline': True,
                     'all_caches_journals_extraction_execution_checks_and_flags_valid': True,
                     'tasks_with_additional_suite': nonempty_extra,
                     'additional_suite_evidence': 'not_applicable' if nonempty_extra == 0 else 'recorded_for_tasks_with_nonempty_additional_checks',
                     'extra_suite_warning': 'Empty additional suites are vacuously true in legacy summaries and supply no independent quality evidence.'}
            if not args.skip_replay:
                entry['docker_replay'] = replay(folder, args.replay_workers)
            entry['resume'] = resume_check(folder, 'evaluation', log_dir)
            payload['evaluations'].append(entry)
            print('Audited evaluation ' + str(folder), flush=True)
        for directory in dict.fromkeys(adapters):
            stage = 'adapter:' + str(directory)
            entry = audit.adapter(directory)
            entry['resume'] = resume_check(directory, 'training', log_dir)
            payload['adapters'].append(entry)
            print('Audited adapter ' + str(directory), flush=True)
        if args.evaluation:
            stage = 'tamper-refusal-controls'
            payload['tamper_refusal'] = tamper_checks(audit, args.evaluation[0], log_dir)
        payload['model_files'] = list(audit.model_checks.values())
        payload['published_raw_modules_or_prompts'] = False
        payload['new_generations_or_optimizer_updates_requested'] = False
        payload['all_required_checks_passed'] = True
        payload['full_execution_replay_completed'] = not args.skip_replay
        no_raw_fields(payload)
        write(args.report, payload)
    except Exception as exc:
        failure = log_dir / 'failure.txt'
        import traceback
        failure.write_text(traceback.format_exc())
        payload.update(failure_stage=stage, failure_type=type(exc).__name__, failure_log_sha256=file_sha256(failure))
        no_raw_fields(payload)
        write(args.report, payload)
        raise
    print(json.dumps({'self_audit_passed': True, 'evaluations': len(payload['evaluations']),
                      'adapters': len(payload['adapters']), 'replay_performed': not args.skip_replay}), flush=True)


if __name__ == '__main__':
    main()
