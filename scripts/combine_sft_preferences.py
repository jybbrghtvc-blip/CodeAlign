"""Verify two frozen SFT pools, union in declared order, freeze pairs, then audit.

No generation, optimizer updates, reference answers as candidates, or audit-based
pair filtering are permitted. Supplied Python executes only in the old runner.
"""

import argparse
import ast
import copy
import json
import math
import os
import sys
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import extract_candidate, file_sha256, fingerprint, text_sha256
from codealign.exact_edit import validate_interface
from codealign.preferences import grade, unique_candidates
from codealign.runner import load_execution_config, run_code
from codealign.sft_artifacts import verify_adapter
from codealign.training_data import encode_completion, format_completion

SOURCE_SHA = '6ccda2e1b37dc53f98ace744d64c51edfc521e3d0af112bfeccabd16b5070eac'
TRAIN_SHA = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'
ADAPTER_SHA = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'
PAIR_NAMES = ('weak_all', 'enhanced_all', 'weak_matched', 'enhanced_matched')
GENERATED_FIELDS = {'candidate_id', 'example_id', 'task_id', 'sample_index', 'seed', 'temperature',
                    'protocol_sha256', 'prompt_tokens_sha256', 'response', 'prompt_tokens',
                    'generation_tokens', 'finish_reason', 'generation_seconds', 'peak_mlx_memory_bytes'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), 'Expected a regular evidence file: ' + str(path))
    return json.loads(path.read_text())


def read(path):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), 'Expected a regular journal: ' + str(path))
    return [json.loads(line) for line in path.read_text().splitlines()]


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n' for row in rows)


def inventory_sha(folder):
    return fingerprint({p.name: file_sha256(p) for p in sorted(Path(folder).iterdir()) if p.is_file()})


def directory(path):
    path = Path(path)
    require(not path.is_symlink() and (not path.exists() or path.is_dir()), 'Unsafe output directory')
    path.mkdir(parents=True, exist_ok=True)


def frozen_text(path, content):
    """Publish exclusively; identical reruns do not rewrite existing bytes."""
    path = Path(path)
    require(not path.is_symlink() and (not path.exists() or path.is_file()), 'Unsafe immutable file')
    if path.exists():
        require(path.read_text() == content, 'Frozen file changed: ' + str(path))
        return
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    try:
        temporary.write_text(content)
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(not path.is_symlink() and path.read_text() == content, 'Concurrent immutable publication differs')
    finally:
        temporary.unlink(missing_ok=True)


def frozen_json(path, value):
    frozen_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def execution_key(protocol, code, tests, setup):
    return fingerprint({'code': code, 'tests': tests, 'setup': setup, 'execution': protocol['execution'],
                        'runner_sha256': protocol['implementations_sha256']['codealign/runner.py']})


def validate_execution(value, count):
    status, checks = value['status'], value.get('tests', [])
    if status in ('timeout', 'resource_limit', 'output_limit', 'process_error'):
        require(not checks, 'Killed execution has partial check credit')
        return
    if [r['index'] for r in checks] == [None]:
        require(status in ('runtime_error', 'unsupported_dependency') and checks[0]['status'] == status,
                'Invalid initial execution failure')
        return
    require([r['index'] for r in checks] == list(range(count))
            and all(type(r['index']) is int for r in checks), 'Missing, repeated or reordered execution checks')
    require(all(r['status'] in ('pass', 'test_failure', 'runtime_error') for r in checks), 'Unknown check status')
    expected = ('runtime_error' if any(r['status'] == 'runtime_error' for r in checks) else
                'test_failure' if any(r['status'] == 'test_failure' for r in checks) else 'pass')
    require(status == expected, 'Execution status disagrees with checks')


def cached_execution(folder, key, count):
    path = Path(folder) / 'execution_cache' / (key + '.json')
    saved = load(path)
    require(saved['request_sha256'] == key and saved['result_sha256'] == fingerprint(saved['result']),
            'Execution cache fingerprint mismatch')
    validate_execution(saved['result'], count)
    return saved['result']


def normalized_candidate(generation, row, tokenizer, config):
    parsed = extract_candidate(generation['response'])
    code = parsed['code']
    if parsed['status'] == 'parsed':
        try:
            validate_interface(row['mutation']['code'], code)
            canonical = ast.unparse(ast.parse(code))
            require(ast.dump(ast.parse(code)) == ast.dump(ast.parse(canonical)), 'Canonicalization changed AST')
            code = canonical
            encode_completion(tokenizer, row['prompt'], format_completion(code, 'python_fence'), config['max_seq_length'])
        except (ValueError, SyntaxError):
            parsed['status'] = 'ineligible_completion'
    return {**generation, 'code': code, 'parse_status': parsed['status']}


def graded(candidate, label, row):
    return grade({**candidate, 'execution': candidate[label + '_execution']},
                 [0] if label == 'weak' else list(range(len(row['reviewed_checks']))))


def select_pairs(rows, candidates, provenance=False):
    """The same first-AST/first-pass/first-assertion rule for pools and union."""
    by_example = {r['example_id']: [] for r in rows}
    for candidate in candidates:
        require(candidate['example_id'] in by_example, 'Candidate references an unknown prompt')
        by_example[candidate['example_id']].append(candidate)
    pairs, per_input = {'weak_all': [], 'enhanced_all': []}, []
    for row in rows:
        unique = unique_candidates(by_example[row['example_id']])
        item = {'task_id': row['task_id'], 'example_id': row['example_id'], 'unique_completed_asts': len(unique)}
        for label in ('weak', 'enhanced'):
            item[label + '_grades'] = dict(Counter(graded(c, label, row) for c in unique))
            chosen = next((c for c in unique if graded(c, label, row) == 'pass'), None)
            rejected = next((c for c in unique if graded(c, label, row) == 'test_failure'), None)
            if chosen is None or rejected is None:
                continue
            pair = {'prompt': row['prompt'], 'chosen': format_completion(chosen['code'], 'python_fence'),
                    'rejected': format_completion(rejected['code'], 'python_fence'),
                    'task_id': row['task_id'], 'group_id': row['group_id'], 'source_record_hash': row['source_record_hash'],
                    'example_id': row['example_id'], 'chosen_id': chosen['candidate_id'], 'rejected_id': rejected['candidate_id'],
                    'chosen_code_sha256': text_sha256(chosen['code']), 'rejected_code_sha256': text_sha256(rejected['code']),
                    'pair_id': fingerprint([row['example_id'], label, chosen['candidate_id'], rejected['candidate_id']]),
                    'grader': label, 'completion_source': 'AST-preserving normalized model response, not gold reference'}
            if provenance:
                for side, candidate in (('chosen', chosen), ('rejected', rejected)):
                    for field in ('sampling_protocol_sha256', 'source_pool_index', 'source_candidate_id', 'source_generation_sha256'):
                        pair[side + '_' + field] = candidate[field]
                pair['prompt_sha256'] = text_sha256(row['prompt'])
            pairs[label + '_all'].append(pair)
        per_input.append(item)
    common = {r['example_id'] for r in pairs['weak_all']} & {r['example_id'] for r in pairs['enhanced_all']}
    for label in ('weak', 'enhanced'):
        pairs[label + '_matched'] = [row for row in pairs[label + '_all'] if row['example_id'] in common]
    return pairs, per_input


def pool_manifest(pairs, pair_sha, source_sha, adapter_sha):
    return {'schema_version': 1, 'protocol_sha256': pair_sha, 'source_training_sha256': source_sha,
            'source_adapter_sha256': adapter_sha, 'counts': {k: len(v) for k, v in pairs.items()},
            'unique_tasks': {k: len({p['task_id'] for p in v}) for k, v in pairs.items()},
            'file_sha256': {name + '.jsonl': text_sha256(jsonl(pairs[name])) for name in pairs},
            'matched_example_ids': [p['example_id'] for p in pairs['enhanced_matched']]}


def validate_pool(folder, rows, anchor, ledger, ledger_sha, tokenizer):
    """Reconstruct every graded candidate/pair, rather than trusting counts."""
    folder = Path(folder)
    saved, report = load(folder / 'protocol.json'), load(folder / 'report.json')
    protocol, sha = saved['protocol'], saved['sha256']
    cfg = protocol['config']
    require(fingerprint(protocol) == sha and report['complete'] is True
            and report['sampling_protocol_sha256'] == sha, 'Incomplete or changed sampling protocol')
    require(protocol['source_adapter_sha256'] == cfg['source_adapter_sha256'] == anchor['adapter_sha256'] == ADAPTER_SHA
            and protocol['source_sft_protocol_sha256'] == anchor['protocol_sha256'], 'Pool did not sample retained C42')
    require(protocol['model_source'] == anchor['model_source'] and protocol['model_files_sha256'] == anchor['model_files_sha256'],
            'Pool base/tokenizer pin differs from retained C42')
    require(protocol['input_data_sha256'] == file_sha256(cfg['data_file']) == SOURCE_SHA
            and protocol['input_manifest_sha256'] == file_sha256(cfg['data_manifest'])
            and protocol['source_training_sha256'] == TRAIN_SHA, 'Pool source files changed')
    require(protocol['example_ids'] == [r['example_id'] for r in rows]
            and cfg['candidates_per_prompt'] == 8 and cfg['greedy_candidates'] == 1, 'Pool prompt/slot selection changed')
    require(cfg['max_tokens'] == 512 and cfg['top_p'] == .95 and cfg['max_seq_length'] == 1024,
            'Pool is outside the declared candidate budget')
    require(protocol['execution'] == load_execution_config(), 'Pool execution boundary changed')
    for path, expected in protocol['implementations_sha256'].items():
        require(file_sha256(path) == expected, 'Frozen sampler/helper changed: ' + path)
    entries = read(folder / 'generations.jsonl')
    require(len(entries) == len(rows) * 8, 'Pool is not fully sampled')
    expected_names = {f'{i:05d}.json' for i in range(len(entries))}
    require({p.name for p in (folder / 'generations').iterdir()} == expected_names, 'Generation cache inventory changed')
    journal_sha, graded_sha = file_sha256(folder / 'generations.jsonl'), file_sha256(folder / 'graded_candidates.jsonl')
    sampling_summary = load(folder / 'sampling_summary.json')
    require(sampling_summary == {'protocol_sha256': sha, 'complete': True, 'planned_candidates': len(entries),
            'completed_candidates': len(entries), 'problems': len({r['task_id'] for r in rows}),
            'repair_inputs': len(rows), 'source_adapter_sha256': ADAPTER_SHA, 'generations_sha256': journal_sha},
            'Sampling summary differs from actual journal')
    require(report['candidate_journal_sha256'] == journal_sha and report['graded_candidates_sha256'] == graded_sha,
            'Report journal/graded checksums disagree')
    pair_saved = load(folder / 'pairs/protocol.json')
    pair_protocol, pair_sha = pair_saved['protocol'], pair_saved['sha256']
    require(fingerprint(pair_protocol) == pair_sha and pair_protocol['sampling_protocol_sha256'] == sha
            and pair_protocol['generations_sha256'] == journal_sha and pair_protocol['audit_ledger_sha256'] == ledger_sha
            and report['pair_protocol_sha256'] == pair_sha, 'Pair protocol is not bound to the frozen source/audit')
    require(file_sha256(cfg['audit_ledger']) == ledger_sha, 'Pool uses a different blind ledger')
    originals = list({r['task_id']: r for r in rows}.values())
    preflight = load(folder / 'reference_preflight.json')
    expected_preflight = []
    for row in originals:
        key = execution_key(protocol, row['completion'], row['reviewed_checks'], row['test_setup_code'])
        result = cached_execution(folder, key, len(row['reviewed_checks']))
        require(result['status'] == 'pass', 'Source reference no longer passes the label suite')
        expected_preflight.append({'task_id': row['task_id'], 'status': 'pass', 'execution_key': key})
        review = ledger['tasks'][row['task_id']]
        if review['decision'] == 'include':
            key = execution_key(protocol, row['completion'], review['audit_tests'], row['test_setup_code'])
            require(cached_execution(folder, key, len(review['audit_tests']))['status'] == 'pass',
                    'Blind diagnostic tests lack passing reference validation')
    require(preflight == {'protocol_sha256': sha, 'tasks': expected_preflight}, 'Reference preflight evidence changed')
    recorded = read(folder / 'graded_candidates.jsonl')
    require(len(recorded) == len(entries), 'Graded candidate journal is incomplete')
    candidates, generation_hashes, prompt_cache = [], {}, {}
    for ordinal, (entry, observed) in enumerate(zip(entries, recorded)):
        row, index = rows[ordinal // 8], ordinal % 8
        require(set(entry) == {'sha256', 'generation'}, 'Unexpected generation envelope')
        generation = entry['generation']
        require(set(generation) == GENERATED_FIELDS and fingerprint(generation) == entry['sha256']
                and load(folder / 'generations' / f'{ordinal:05d}.json') == entry, 'Cached generation and journal differ')
        if row['example_id'] not in prompt_cache:
            prompt_cache[row['example_id']] = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                tokenize=True, return_dict=False, add_generation_prompt=True)
        tokens = prompt_cache[row['example_id']]
        require(generation['candidate_id'] == row['example_id'] + f'/sample-{index:02d}'
                and generation['example_id'] == row['example_id'] and generation['task_id'] == row['task_id']
                and generation['sample_index'] == index and generation['protocol_sha256'] == sha
                and generation['prompt_tokens_sha256'] == fingerprint(tokens) and generation['prompt_tokens'] == len(tokens)
                and len(tokens) <= cfg['max_prompt_tokens']
                and generation['temperature'] == (0.0 if index == 0 else cfg['temperature'])
                and generation['seed'] == int(fingerprint([cfg['seed'], row['example_id'], index])[:8], 16),
                'Generation slot, prompt, seed or source provenance changed')
        require(type(generation['generation_tokens']) is int and 0 < generation['generation_tokens'] <= cfg['max_tokens']
                and generation['finish_reason'] in ('stop', 'length', 'generation_timeout')
                and math.isfinite(generation['generation_seconds']) and generation['generation_seconds'] >= 0,
                'Invalid generation accounting')
        candidate = normalized_candidate(generation, row, tokenizer, cfg)
        for label, tests in (('weak', [row['public_test']]), ('enhanced', row['reviewed_checks'])):
            value = None
            if candidate['parse_status'] == 'parsed' and candidate['finish_reason'] == 'stop':
                key = execution_key(protocol, candidate['code'], tests, row['test_setup_code'])
                candidate[label + '_execution_key'] = key
                value = cached_execution(folder, key, len(tests))
            candidate[label + '_execution'] = value
        if candidate['parse_status'] == 'parsed' and candidate['finish_reason'] == 'stop':
            require(candidate['weak_execution_key'] != candidate['enhanced_execution_key'],
                    'Weak and enhanced execution were not independent requests')
        require(observed == candidate, 'Graded candidate differs from reconstructed raw response and independent executions')
        candidates.append(candidate)
        generation_hashes[candidate['candidate_id']] = entry['sha256']
    require(len(generation_hashes) == len(candidates), 'Candidate ID collision within a source pool')
    pairs, per_input = select_pairs(rows, candidates)
    expected_manifest = pool_manifest(pairs, pair_sha, TRAIN_SHA, ADAPTER_SHA)
    require(load(folder / 'pairs/manifest.json') == expected_manifest and report['pair_manifest'] == expected_manifest,
            'Source pair manifest differs from independently reconstructed first-candidate labels')
    for name, expected in pairs.items():
        path = folder / 'pairs' / (name + '.jsonl')
        require(read(path) == expected and file_sha256(path) == expected_manifest['file_sha256'][path.name],
                'Source pair file changed: ' + name)
    require(report['per_input'] == per_input and report['candidate_slots'] == len(candidates)
            and report['unique_asts_per_prompt_total'] == sum(r['unique_completed_asts'] for r in per_input)
            and report['repair_inputs'] == len(rows) and report['source_problems'] == len(originals),
            'Source report counts differ from actual reconstructed candidates')
    audit_path = folder / 'pair_audit.json'
    audit = load(audit_path)
    require(report['pair_audit_sha256'] == file_sha256(audit_path) and audit['pair_protocol_sha256'] == pair_sha,
            'Source independent audit is not bound to frozen pairs')
    selected = {pair[side + '_id'] for name in ('weak_all', 'enhanced_all') for pair in pairs[name] for side in ('chosen', 'rejected')}
    row_lookup = {r['example_id']: r for r in rows}
    expected_outcomes = {}
    for candidate in candidates:
        if candidate['candidate_id'] not in selected:
            continue
        row = row_lookup[candidate['example_id']]
        review = ledger['tasks'][row['task_id']]
        if review['decision'] == 'include':
            key = execution_key(protocol, candidate['code'], review['audit_tests'], row['test_setup_code'])
            expected_outcomes[candidate['candidate_id']] = {'request_sha256': key,
                'result': cached_execution(folder, key, len(review['audit_tests']))}
    require(audit['outcomes'] == expected_outcomes, 'Source audit evidence changed')
    weak = {p['example_id']: p for p in pairs['weak_matched']}
    enhanced = {p['example_id']: p for p in pairs['enhanced_matched']}
    differences = [key for key in weak if (weak[key]['chosen'], weak[key]['rejected'])
                   != (enhanced[key]['chosen'], enhanced[key]['rejected'])]
    audit_summary = {name: {'pairs': len(data), **{side + '_audited_pass': sum(
        pair[side + '_id'] in expected_outcomes
        and expected_outcomes[pair[side + '_id']]['result']['status'] == 'pass' for pair in data)
        for side in ('chosen', 'rejected')}} for name, data in pairs.items()}
    distinct_jobs = {c[label + '_execution_key'] for c in candidates for label in ('weak', 'enhanced')
                     if label + '_execution_key' in c}
    require(report['matched_pair_tasks'] == expected_manifest['unique_tasks']['enhanced_matched']
            and report['engineering_training_gate_met'] == (len(weak) >= 20
                and expected_manifest['unique_tasks']['enhanced_matched'] >= 15)
            and report['matched_pair_content_differences'] == len(differences)
            and report['different_example_ids'] == differences and report['audit_summary'] == audit_summary
            and report['unique_label_execution_requests'] == len(distinct_jobs)
            and report['source_adapter_sha256'] == ADAPTER_SHA, 'Source report contains inconsistent derived counts')
    core = ['protocol.json', 'sampling_summary.json', 'reference_preflight.json', 'generations.jsonl',
            'graded_candidates.jsonl', 'pairs/protocol.json', 'pairs/manifest.json', 'pair_audit.json', 'report.json']
    core += ['pairs/' + name + '.jsonl' for name in PAIR_NAMES]
    files = {name: file_sha256(folder / name) for name in core}
    return {'folder': folder, 'saved': saved, 'candidates': candidates, 'generation_hashes': generation_hashes,
            'evidence': {'directory': str(folder), 'sampling_protocol_sha256': sha, 'pair_protocol_sha256': pair_sha,
                         'files_sha256': files, 'generation_cache_inventory_sha256': inventory_sha(folder / 'generations'),
                         'execution_cache_inventory_sha256': inventory_sha(folder / 'execution_cache'),
                         'candidate_slots_verified': len(candidates), 'pair_counts_recomputed': expected_manifest['counts']}}


def namespace_candidates(index, pool):
    sha = pool['saved']['sha256']
    output = []
    for source in pool['candidates']:
        candidate = copy.deepcopy(source)
        candidate.update(source_candidate_id=source['candidate_id'], sampling_protocol_sha256=sha,
                         source_pool_index=index, source_generation_sha256=pool['generation_hashes'][source['candidate_id']],
                         candidate_id=f'pool-{index}/{sha}/' + source['candidate_id'])
        output.append(candidate)
    return output


class AuditCache:
    def __init__(self, root, pools, protocol):
        self.root, self.pools, self.protocol = Path(root), pools, protocol
        directory(self.root)

    def execute(self, job):
        code, tests, setup = job
        key = execution_key(self.protocol, code, tests, setup)
        path = self.root / (key + '.json')
        if path.exists():
            record = load(path)
            require(record['request_sha256'] == key and record['result_sha256'] == fingerprint(record['result']),
                    'Union diagnostic cache changed')
            validate_execution(record['result'], len(tests))
            return key, record
        result, origin = None, None
        for index, pool in enumerate(self.pools, 1):
            candidate = pool['folder'] / 'execution_cache' / (key + '.json')
            if candidate.exists():
                result = cached_execution(pool['folder'], key, len(tests))
                origin = {'kind': 'existing_input_cache', 'source_pool_index': index, 'cache_file_sha256': file_sha256(candidate)}
                break
        if result is None:
            result = run_code(code, tests, setup, self.protocol['execution'])
            validate_execution(result, len(tests))
            origin = {'kind': 'new_isolated_Docker_execution'}
        record = {'request_sha256': key, 'result_sha256': fingerprint(result), 'result': result, 'origin': origin}
        frozen_json(path, record)
        return key, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', action='append', type=Path, help='Exactly two pools, in declared order')
    parser.add_argument('--output', type=Path, default=Path('outputs/dpo_preferences_combined'))
    parser.add_argument('--report', type=Path, default=Path('reports/dpo/preferences_combined.json'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    folders = args.pool or [Path('outputs/dpo_preferences_v1'), Path('outputs/dpo_preferences_temperature1')]
    require(len(folders) == 2 and 1 <= args.workers <= 4, 'Exactly two ordered pools and1..4 workers required')
    for folder in folders:
        require(not folder.is_symlink() and folder.is_dir(), 'Unsafe or missing source pool')
        require(not args.output.resolve().is_relative_to(folder.resolve())
                and not folder.resolve().is_relative_to(args.output.resolve()), 'Output must not overlap either source pool')
        require(not args.report.resolve().is_relative_to(folder.resolve()), 'Publication report must not modify a source pool')
    first = load(folders[0] / 'protocol.json')['protocol']
    cfg = first['config']
    saved_sft, sft = verify_adapter(cfg['source_adapter'], first['model_source'])
    require(sft['adapter_sha256'] == ADAPTER_SHA and saved_sft['protocol']['config']['seed'] == 42, 'Retained C42 source changed')
    rows = read(cfg['data_file'])
    require(file_sha256(cfg['data_file']) == SOURCE_SHA and len(rows) == 184
            and len({r['task_id'] for r in rows}) == 81 and len({r['example_id'] for r in rows}) == len(rows),
            'The complete fixed D81/184 source pool is required')
    training = read('data/mbpp_source/train.jsonl')
    require(file_sha256('data/mbpp_source/train.jsonl') == TRAIN_SHA and len(training) == 300,
            'Pinned source-training partition changed')
    original = {r['task_id']: r for r in training}
    for row in rows:
        source = original[row['task_id']]
        require(row['source_record_hash'] == source['record_hash'] and row['group_id'] == source['group_id']
                and text_sha256(row['mutation']['code']) == row['mutation']['mutation_id']
                and ast.dump(ast.parse(row['completion'])) == ast.dump(ast.parse(source['reference_code']))
                and row['public_test'] in row['reviewed_checks'], 'Preference input is not from the pinned source-training task')
    ledger, ledger_sha = load(cfg['audit_ledger']), file_sha256(cfg['audit_ledger'])
    require(ledger['source_file_sha256'] == SOURCE_SHA and ledger['source_training_sha256'] == TRAIN_SHA
            and set(ledger['tasks']) == {r['task_id'] for r in rows}, 'Blind audit ledger does not cover the source pool')
    for review in ledger['tasks'].values():
        require(review['decision'] in ('include', 'exclude'), 'Unknown blind-audit decision')
        require(review['decision'] != 'include' or len(review['audit_tests']) >= 3, 'Blind audit suite is incomplete')
    os.environ['HF_HUB_OFFLINE'] = '1'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(first['model_source']['local_dir'], local_files_only=True, trust_remote_code=False)
    anchor = {'adapter_sha256': sft['adapter_sha256'], 'protocol_sha256': saved_sft['sha256'],
              'model_source': first['model_source'], 'model_files_sha256': saved_sft['protocol']['model_files_sha256']}
    pools = [validate_pool(folder, rows, anchor, ledger, ledger_sha, tokenizer) for folder in folders]
    comparable = []
    for index, pool in enumerate(pools):
        p = copy.deepcopy(pool['saved']['protocol'])
        expected_temp, expected_seed = ((.8, 20261028), (1., 20261029))[index]
        require(p['config']['temperature'] == expected_temp and p['config']['seed'] == expected_seed,
                'Pool order/temperature/seed differs from the declared fallback')
        for key in ('temperature', 'seed', 'purpose', 'report'):
            p['config'].pop(key)
        comparable.append(p)
    require(comparable[0] == comparable[1], 'Pools differ beyond the predeclared sampling temperature/seed')
    combined = [candidate for index, pool in enumerate(pools, 1) for candidate in namespace_candidates(index, pool)]
    require(len(combined) == 2944 and len({c['candidate_id'] for c in combined}) == 2944,
            'The complete2944 candidate union with distinct provenance is required')
    combined_content = jsonl(combined)
    protocol = {'schema_version': 1, 'source_pools': [p['evidence'] for p in pools],
                'source_adapter_sha256': ADAPTER_SHA, 'source_sft_protocol_sha256': saved_sft['sha256'],
                'input_data_sha256': SOURCE_SHA, 'source_training_sha256': TRAIN_SHA,
                'audit_ledger_sha256': ledger_sha, 'combined_candidates_sha256': text_sha256(combined_content),
                'selection': 'entire pool1 then entire pool2; first completed AST per example; first passing and first assertion-failing per independent grader; common-example intersection',
                'normalization': 'verify existing AST-preserving canonical source/fence and completion encoding; no response repair',
                'audit_use': 'only after four pair files and manifest freeze; never filter/relabel/replace/weight pairs',
                'engineering_gate': {'minimum_matched_inputs': 20, 'minimum_original_tasks': 15},
                'implementations_sha256': {name: file_sha256(name) for name in ('scripts/combine_sft_preferences.py',
                    'codealign/preferences.py', 'codealign/evaluation.py', 'codealign/exact_edit.py',
                    'codealign/runner.py', 'codealign/training_data.py')},
                'execution': first['execution']}
    protocol_sha = fingerprint(protocol)
    directory(args.output)
    allowed = {'protocol.json', 'combined_candidates.jsonl', 'pairs', 'execution_cache', 'pair_audit.json', 'report.json'}
    require({p.name for p in args.output.iterdir()} <= allowed, 'Union output contains unrelated files')
    frozen_json(args.output / 'protocol.json', {'sha256': protocol_sha, 'protocol': protocol})
    frozen_text(args.output / 'combined_candidates.jsonl', combined_content)
    pairs, per_input = select_pairs(rows, combined, provenance=True)
    pair_dir = args.output / 'pairs'
    directory(pair_dir)
    frozen_json(pair_dir / 'protocol.json', {'sha256': protocol_sha, 'protocol': protocol})
    for name in PAIR_NAMES:
        frozen_text(pair_dir / (name + '.jsonl'), jsonl(pairs[name]))
    manifest = pool_manifest(pairs, protocol_sha, TRAIN_SHA, ADAPTER_SHA)
    manifest.update(input_data_sha256=SOURCE_SHA, combined_candidates_sha256=text_sha256(combined_content),
                    source_sampling_protocol_sha256s=[p['saved']['sha256'] for p in pools],
                    task_ids={name: list(dict.fromkeys(p['task_id'] for p in pairs[name])) for name in PAIR_NAMES},
                    source_record_hashes={r['task_id']: r['source_record_hash'] for r in rows},
                    audit_policy='Frozen after selection; diagnostic tests cannot change any pair')
    frozen_json(pair_dir / 'manifest.json', manifest)
    # Candidate audit starts only after the complete immutable pair publication.
    selected = {p[side + '_id'] for name in ('weak_all', 'enhanced_all') for p in pairs[name] for side in ('chosen', 'rejected')}
    row_lookup = {r['example_id']: r for r in rows}
    jobs, keys = {}, {}
    cache = AuditCache(args.output / 'execution_cache', pools, first)
    for candidate in combined:
        if candidate['candidate_id'] not in selected:
            continue
        row = row_lookup[candidate['example_id']]
        review = ledger['tasks'][row['task_id']]
        if review['decision'] == 'include':
            job = (candidate['code'], review['audit_tests'], row['test_setup_code'])
            key = execution_key(first, *job)
            jobs[key] = job
            keys[candidate['candidate_id']] = key
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        audit_results = dict(pool.map(cache.execute, jobs.values()))
    audit = {'pair_protocol_sha256': protocol_sha, 'frozen_pair_manifest_sha256': file_sha256(pair_dir / 'manifest.json'),
             'outcomes': {candidate_id: audit_results[key] for candidate_id, key in keys.items()},
             'selection_changed_after_audit': False}
    frozen_json(args.output / 'pair_audit.json', audit)
    for name, sha in manifest['file_sha256'].items():
        require(file_sha256(pair_dir / name) == sha, 'Diagnostic audit changed frozen pairs')
    weak = {p['example_id']: p for p in pairs['weak_matched']}
    enhanced = {p['example_id']: p for p in pairs['enhanced_matched']}
    differences = {side: [key for key in weak if weak[key][side] != enhanced[key][side]] for side in ('chosen', 'rejected')}
    changed = [key for key in weak if key in set(differences['chosen']) | set(differences['rejected'])]
    audit_summary = {}
    for name in PAIR_NAMES:
        values = pairs[name]
        audit_summary[name] = {'pairs': len(values), **{
            side + '_audit_status_counts': dict(Counter(audit_results[keys[p[side + '_id']]]['result']['status']
                if p[side + '_id'] in keys else 'not_audited' for p in values)) for side in ('chosen', 'rejected')}}
    for source_pool in pools:
        for name, sha in source_pool['evidence']['files_sha256'].items():
            require(file_sha256(source_pool['folder'] / name) == sha, 'An immutable source-pool file changed during union')
        require(inventory_sha(source_pool['folder'] / 'generations') == source_pool['evidence']['generation_cache_inventory_sha256']
                and inventory_sha(source_pool['folder'] / 'execution_cache') == source_pool['evidence']['execution_cache_inventory_sha256'],
                'A source-pool cache inventory changed during union')
    report = {'complete': True, 'union_protocol_sha256': protocol_sha,
              'source_pools': [p['evidence'] for p in pools], 'source_adapter_sha256': ADAPTER_SHA,
              'candidate_slots': len(combined), 'source_problems': 81, 'repair_inputs': 184,
              'unique_completed_asts_per_prompt_total': sum(r['unique_completed_asts'] for r in per_input),
              'pair_manifest': manifest, 'matched_pairs': len(weak),
              'matched_tasks': manifest['unique_tasks']['enhanced_matched'],
              'engineering_training_gate_met': len(weak) >= 20 and manifest['unique_tasks']['enhanced_matched'] >= 15,
              'matched_pair_TEXT_differences': len(changed), 'different_example_ids': changed,
              'chosen_TEXT_differences': differences['chosen'], 'rejected_TEXT_differences': differences['rejected'],
              'matched_completions_identical': bool(weak) and not changed,
              'duplicate_DPO_conditions_need_not_be_trained': bool(weak) and not changed,
              'independent_audit': audit_summary, 'pair_audit_sha256': file_sha256(args.output / 'pair_audit.json'),
              'audit_performed_after_pair_freeze': True, 'audit_changed_pair_selection': False,
              'input_pool_files_unchanged': True, 'new_model_generations': 0, 'per_input': per_input,
              'limitations': ['Training-only pair availability is not held-out model quality.',
                              'AST deduplication is per repair input and preserves first-pool ordering; it does not prove semantic uniqueness.',
                              'Independent audit outcomes never filter, replace, relabel or weight training pairs.',
                              'Runtime, timeout, invalid and incomplete responses cannot serve as assertion-based logical negatives.',
                              '2944 slots span184 repair inputs from81 original training problems, not2944 independent tasks.']}
    frozen_json(args.output / 'report.json', report)
    directory(args.report.parent)
    frozen_json(args.report, report)
    print(json.dumps({'matched_pairs': len(weak), 'unique_tasks': report['matched_tasks'],
                      'TEXT_differences': len(changed), 'gate_met': report['engineering_training_gate_met']}), flush=True)


if __name__ == '__main__':
    main()
