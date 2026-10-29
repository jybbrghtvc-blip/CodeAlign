"""Read-only CPU reconstruction of the complete novel training preference pool.

No model loading, code execution, cache changes, pair selection changes, or new
candidate audit is performed. A successful immutable receipt binds every input.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from combine_sft_preferences import (
    ADAPTER_SHA, GENERATED_FIELDS, PAIR_NAMES, TRAIN_SHA, cached_execution,
    directory, execution_key, file_sha256, fingerprint, frozen_json, inventory_sha,
    jsonl, load, load_execution_config, normalized_candidate, pool_manifest, read,
    require, select_pairs, text_sha256, validate_execution, verify_adapter,
)
from codealign.confirmation import make_example
from codealign.diverse_mutations import generate_diverse_mutations
from codealign.mutations import generate_mutations

SOURCE60_SHA = '55d6442019f224a280ea998849e8fa7002f3ae5c0d90370b5ab35bd33742b3aa'
SELECTION_SHA = '71135ed30f29b20d017d8c5fa5929548e8ead0ed79cf58b62cc3a92ed0156595'
OLD_D_SHA = '6ccda2e1b37dc53f98ace744d64c51edfc521e3d0af112bfeccabd16b5070eac'
SAMPLER_FILES = {'scripts/sample_sft_preferences_novel.py', 'codealign/preferences.py',
    'codealign/evaluation.py', 'codealign/exact_edit.py', 'codealign/runner.py',
    'codealign/training_data.py', 'codealign/sft_artifacts.py'}
BUILDER_FILES = {'scripts/build_dpo_novel_training.py', 'codealign/confirmation.py',
    'codealign/diverse_mutations.py', 'codealign/mutations.py', 'codealign/runner.py', 'codealign/evaluation.py'}


def assertion_asts(tests):
    values = []
    for text in tests:
        module = ast.parse(text)
        require(len(module.body) == 1 and isinstance(module.body[0], ast.Assert), 'Expected one static assertion')
        values.append(ast.dump(module, include_attributes=False))
    return values


def qualification(cfg, rows):
    """Reconstruct source-only eligibility from recorded Docker checks, never run it."""
    dataset = Path(cfg['data_file']).parent
    saved = load(dataset / 'protocol.json')
    protocol, protocol_sha = saved['protocol'], saved['sha256']
    manifest = load(cfg['data_manifest'])
    require(fingerprint(protocol) == protocol_sha == manifest['builder_protocol_sha256'], 'Builder protocol changed')
    require(set(protocol['implementations_sha256']) == BUILDER_FILES, 'Builder implementation inventory changed')
    for name, sha in protocol['implementations_sha256'].items():
        require(file_sha256(name) == sha, 'Frozen qualification implementation changed: ' + name)
    require(protocol['execution'] == load_execution_config(), 'Qualification isolation changed')
    names = {'source': 'data/dpo_novel_source/records.jsonl', 'selection': 'configs/dpo_novel_selection.json',
             'label': 'configs/dpo_novel_label_review.json', 'audit': 'configs/dpo_novel_audit.json',
             'training': 'data/mbpp_source/train.jsonl', 'old_D': 'data/coverage_sft_v1/D_review_corrected/train.jsonl'}
    hashes = {key: file_sha256(path) for key, path in names.items()}
    require(hashes['source'] == SOURCE60_SHA == protocol['source_records_sha256']
            and hashes['selection'] == SELECTION_SHA == protocol['selection_sha256']
            and hashes['training'] == TRAIN_SHA == protocol['source_training_sha256']
            and hashes['old_D'] == OLD_D_SHA, 'Pinned source-only eligibility inputs changed')
    require(hashes['label'] == protocol['label_review_sha256'] and hashes['audit'] == protocol['blind_audit_sha256'],
            'Qualification review ledgers changed')
    original = read(names['source'])
    selection, label, blind = load(names['selection']), load(names['label']), load(names['audit'])
    training = read(names['training'])
    source = {r['task_id']: r for r in training}
    old_ids = {r['task_id'] for r in read(names['old_D'])}
    require(len(training) == len(source) == 300 and len(original) == 60 and len(old_ids) == 81,
            'Unexpected source population')
    require(selection['source_records_sha256'] == SOURCE60_SHA and selection['source_training_sha256'] == TRAIN_SHA
            and selection['previous_D_task_ids'] == sorted(old_ids), 'Selection lineage changed')
    candidates = [r for r in training if r['task_id'] not in old_ids | set(selection['known_excluded_task_ids'])]
    selected = sorted(candidates, key=lambda r: hashlib.sha256(
        ('CodeAlign-DPO-extra-training-20261029:' + r['task_id']).encode()).hexdigest())[:60]
    require(original == selected and [r['task_id'] for r in original] == selection['selected_task_ids']
            and len(candidates) == selection['eligible_source_tasks_before_selection'], 'ID-only source selection changed')
    overlap_count = 0
    for ledger in (label, blind):
        require(ledger['source_file_sha256'] == SOURCE60_SHA and ledger['source_training_sha256'] == TRAIN_SHA
                and set(ledger['tasks']) == {r['task_id'] for r in original}, 'Review coverage changed')
    require(label['selection_sha256'] == SELECTION_SHA, 'Label review selection binding changed')
    for row in original:
        require(row == source[row['task_id']] and row['record_hash'] == selection['source_record_hashes'][row['task_id']],
                'Selected task is not the unchanged source-training record')
        source_asts = set(assertion_asts(row['tests']))
        for ledger, field in ((label, 'extra_tests'), (blind, 'audit_tests')):
            review = ledger['tasks'][row['task_id']]
            require(review['decision'] in ('include', 'exclude'), 'Unknown static disposition')
            if review['decision'] == 'include':
                values = assertion_asts(review[field])
                require(len(values) >= 3 and len(set(values)) == len(values) and not source_asts & set(values),
                        'Review does not contain three new distinct assertions')
        a, b = label['tasks'][row['task_id']], blind['tasks'][row['task_id']]
        if a['decision'] == b['decision'] == 'include':
            overlap_count += len(set(assertion_asts(a['extra_tests'])) & set(assertion_asts(b['audit_tests'])))

    def recorded_execution(row, code, tests):
        request = {'code_sha256': text_sha256(code), 'tests_sha256': fingerprint(tests),
                   'setup_sha256': text_sha256(row['test_setup_code']), 'execution': protocol['execution'],
                   'runner_sha256': protocol['implementations_sha256']['codealign/runner.py']}
        key = fingerprint(request)
        record = load(dataset / 'checks' / (key + '.json'))
        require(record['request_sha256'] == key and record['result_sha256'] == fingerprint(record['result']),
                'Qualification Docker cache checksum changed')
        validate_execution(record['result'], len(tests))
        return record['result']

    expected_results = []
    for row in original:
        review, audit = label['tasks'][row['task_id']], blind['tasks'][row['task_id']]
        result = {'task_id': row['task_id'], 'record_hash': row['record_hash'], 'protocol_sha256': protocol_sha,
                  'label_decision': review['decision'], 'blind_decision': audit['decision'], 'mutations': [], 'example': None}
        expected_results.append(result)
        if review['decision'] != 'include' or audit['decision'] != 'include':
            result['outcome'] = 'excluded_static_reference_review'
            continue
        tests = row['tests'] + review['extra_tests']
        result['reference_checks'] = recorded_execution(row, row['reference_code'], tests)
        result['blind_reference_checks'] = recorded_execution(row, row['reference_code'], audit['audit_tests'])
        if result['reference_checks']['status'] != 'pass' or result['blind_reference_checks']['status'] != 'pass':
            result['outcome'] = 'reference_failed_predeclared_checks'
            continue
        families = [('legacy', generate_mutations), ('diverse', generate_diverse_mutations)]
        if int(hashlib.sha256(('family:' + row['task_id']).encode()).hexdigest(), 16) % 2:
            families.reverse()
        result['priority_family'], result['outcome'] = families[0][0], 'no_qualifying_mutant'
        for family, generator in families:
            for mutation in generator(row['reference_code'], limit=24):
                executed = recorded_execution(row, mutation['code'], row['tests'])
                event = {'family': family, 'mutation_id': mutation['mutation_id'], 'source': executed}
                result['mutations'].append(event)
                if executed['status'] != 'test_failure':
                    continue
                event['combined'] = recorded_execution(row, mutation['code'], tests)
                if event['combined']['status'] != 'test_failure':
                    continue
                base = make_example(row, review['extra_tests'], mutation, executed, row['group_id'])
                result['example'] = {**base, 'example_id': row['task_id'] + '/' + mutation['mutation_id'],
                    'completion': ast.unparse(ast.parse(row['reference_code'])), 'reviewed_checks': tests,
                    'public_test': row['tests'][base['public_test_index']], 'defect_family': family}
                result['outcome'] = 'eligible'
                break
            if result['outcome'] == 'eligible':
                break
    expected_rows = [r['example'] for r in expected_results if r['example'] is not None]
    require(read(dataset / 'execution_audit.jsonl') == expected_results and rows == expected_rows,
            'Eligibility is not the fixed first source-assertion-failing mutation and unchanged reference')
    require(manifest['candidate_tasks'] == 60 and manifest['task_count'] == manifest['example_count'] == len(rows)
            and manifest['task_ids'] == [r['task_id'] for r in rows]
            and manifest['outcome_counts'] == dict(Counter(r['outcome'] for r in expected_results))
            and manifest['defect_family_counts'] == dict(Counter(r['defect_family'] for r in rows))
            and manifest['all_tasks_from_source_training'] is True
            and manifest['novel_to_retained_sft_and_D81'] is True
            and manifest['model_outputs_used_for_selection'] is False, 'Qualification manifest counts/policy changed')
    require(set(manifest['file_sha256']) == {'train.jsonl', 'execution_audit.jsonl'}, 'Qualification file inventory changed')
    for name, sha in manifest['file_sha256'].items():
        require(file_sha256(dataset / name) == sha, 'Frozen qualified source file changed')
    subset = load(cfg['audit_ledger'])
    require(subset == {'source_file_sha256': file_sha256(cfg['data_file']), 'source_training_sha256': TRAIN_SHA,
        'original_blind_ledger_sha256': hashes['audit'], 'eligibility_protocol_sha256': protocol_sha,
        'tasks': {r['task_id']: blind['tasks'][r['task_id']] for r in rows}}, 'Sampling audit subset changed')
    bindings = {names[key]: value for key, value in hashes.items()}
    for name in ('protocol.json', 'manifest.json', 'train.jsonl', 'execution_audit.jsonl'):
        bindings[str(dataset / name)] = file_sha256(dataset / name)
    bindings[cfg['audit_ledger']] = file_sha256(cfg['audit_ledger'])
    return {'builder_protocol_sha256': protocol_sha, 'files_sha256': bindings,
            'execution_cache_inventory_sha256': inventory_sha(dataset / 'checks'),
            'execution_cache_directory': str(dataset / 'checks'),
            'source_tasks_selected': 60, 'qualified_inputs': len(rows),
            'outcome_counts': manifest['outcome_counts'], 'extra_audit_assertion_AST_overlap_with_label': overlap_count,
            'overlap_changes_pair_eligibility': False}, subset


def verify_frozen_pool(folder, rows, anchor, ledger, ledger_sha, tokenizer, source_sha):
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
    require(protocol['input_data_sha256'] == file_sha256(cfg['data_file']) == source_sha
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', type=Path, default=Path('outputs/dpo_preferences_novel'))
    parser.add_argument('--config', type=Path, default=Path('configs/dpo_sampling_novel.json'))
    parser.add_argument('--report', type=Path, default=Path('reports/dpo/novel_preferences_integrity.json'))
    args = parser.parse_args()
    require(not args.pool.is_symlink() and args.pool.is_dir(), 'Expected a complete novel sampling pool')
    saved = load(args.pool / 'protocol.json')
    protocol, cfg = saved['protocol'], load(args.config)
    require(fingerprint(protocol) == saved['sha256'] and protocol['config'] == cfg, 'Sampling configuration changed')
    require(set(protocol['implementations_sha256']) == SAMPLER_FILES, 'Sampler implementation inventory changed')
    require(cfg['temperature'] == 1.0 and cfg['seed'] == 20261030 and cfg['top_p'] == .95
            and cfg['max_tokens'] == 512 and cfg['max_seq_length'] == 1024 and cfg['max_prompt_tokens'] == 2048
            and cfg['greedy_candidates'] == 1 and cfg['candidates_per_prompt'] == 8
            and cfg['generation_timeout_seconds'] == 60 and cfg['memory_limit_gib'] == 8,
            'Novel sampling recipe differs from the declared coverage experiment')
    rows = read(cfg['data_file'])
    data_sha = file_sha256(cfg['data_file'])
    require(data_sha == cfg['data_file_sha256'] and 1 <= len(rows) <= 60
            and len(rows) == cfg['expected_repair_inputs'] == cfg['expected_source_problems']
            and len({r['task_id'] for r in rows}) == len(rows) == len({r['example_id'] for r in rows}),
            'The complete dynamically frozen one-input-per-new-task source is required')
    source = load(cfg['model_source'])
    require(protocol['model_source'] == source, 'Pinned base source configuration changed')
    sft_saved, sft_report = verify_adapter(cfg['source_adapter'], source)
    require(sft_report['adapter_sha256'] == cfg['source_adapter_sha256'] == ADAPTER_SHA
            and sft_saved['protocol']['config']['seed'] == 42, 'The exact retained C42 adapter is required')
    qualified, ledger = qualification(cfg, rows)
    os.environ['HF_HUB_OFFLINE'] = '1'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source['local_dir'], local_files_only=True, trust_remote_code=False)
    anchor = {'adapter_sha256': sft_report['adapter_sha256'], 'protocol_sha256': sft_saved['sha256'],
              'model_source': source, 'model_files_sha256': sft_saved['protocol']['model_files_sha256']}
    verified = verify_frozen_pool(args.pool, rows, anchor, ledger, file_sha256(cfg['audit_ledger']), tokenizer, data_sha)
    require(protocol['versions'] == {p: importlib.metadata.version(p) for p in ('mlx', 'mlx-lm', 'transformers')},
            'Sampler runtime versions changed')
    bindings = dict(qualified['files_sha256'])
    bindings[str(args.config)] = file_sha256(args.config)
    bindings[cfg['model_source']] = file_sha256(cfg['model_source'])
    for name in ('protocol.json', 'report.json', 'adapter_config.json', 'adapters.safetensors'):
        path = str(Path(cfg['source_adapter']) / name)
        bindings[path] = file_sha256(path)
    implementations = {'scripts/validate_novel_preferences.py', 'scripts/combine_sft_preferences.py'} | SAMPLER_FILES | BUILDER_FILES
    bindings.update({name: file_sha256(name) for name in sorted(implementations)})
    bindings.update({str(args.pool / name): sha for name, sha in verified['evidence']['files_sha256'].items()})
    forbidden = [args.pool, Path(cfg['data_file']).parent, Path(cfg['source_adapter']), Path(source['local_dir'])]
    require(all(not args.report.resolve().is_relative_to(path.resolve()) for path in forbidden)
            and args.report.resolve() not in {Path(p).resolve() for p in bindings}, 'Report must not modify frozen inputs')
    for path, sha in bindings.items():
        require(file_sha256(path) == sha, 'Input changed during CPU validation')
    for directory_path, expected in ((args.pool / 'generations', verified['evidence']['generation_cache_inventory_sha256']),
            (args.pool / 'execution_cache', verified['evidence']['execution_cache_inventory_sha256']),
            (Path(qualified['execution_cache_directory']), qualified['execution_cache_inventory_sha256'])):
        require(inventory_sha(directory_path) == expected, 'Execution/generation cache changed during validation')
    record = {'schema_version': 1, 'complete': True, 'sampling_protocol_sha256': saved['sha256'],
              'pair_protocol_sha256': verified['evidence']['pair_protocol_sha256'],
              'source_adapter_sha256': ADAPTER_SHA, 'input_data_sha256': data_sha, 'source_training_sha256': TRAIN_SHA,
              'files_sha256': bindings, 'source_qualification': qualified, 'sampling_evidence': verified['evidence'],
              'checked': ['source-only ID selection and both frozen review ledgers',
                  'every reference and every attempted first-qualifying-mutant Docker cache',
                  'every original generation envelope, cached response, slot, prompt token SHA, seed and protocol',
                  'AST-preserving raw-to-canonical code, interface and untruncated completion eligibility',
                  'separate weak/enhanced request keys, result checksums and complete test index sequences',
                  'first completed AST, first pass/assertion-failure, common input intersection and all four exact pair files',
                  'reference preflight, independent audit references and frozen post-selection candidate audit'],
              'new_generations': 0, 'new_Docker_executions': 0, 'candidate_audit_feedback_used_to_select_pairs': False,
              'held_out_model_quality_claim': False,
              'limits': ['Cache integrity is checked against recorded isolated execution evidence; no new execution is performed.',
                         'Finite tests do not prove semantic correctness; assertion overlap is reported without filtering any pair.']}
    directory(args.report.parent)
    frozen_json(args.report, record)
    print(json.dumps({'complete': True, 'candidates_verified': len(verified['candidates']),
                      'pairs': verified['evidence']['pair_counts_recomputed'], 'report_sha256': file_sha256(args.report)}))


if __name__ == '__main__':
    main()
