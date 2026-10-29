"""Sample the separately qualified novel-training pool from retained SFT, then freeze and audit."""

import argparse
import ast
import contextlib
import importlib.metadata
import json
import os
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import assert_disjoint, extract_candidate, file_sha256, fingerprint, text_sha256
from codealign.exact_edit import validate_interface
from codealign.preferences import grade, unique_candidates
from codealign.runner import load_execution_config, run_code
from codealign.sft_artifacts import verify_adapter
from codealign.training_data import encode_completion, format_completion


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def frozen_text(path, content):
    if path.exists() and path.read_text() != content:
        raise ValueError('Frozen file changed: ' + str(path))
    path.write_text(content)


def jsonl(rows):
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/dpo_sampling_novel.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/dpo_preferences_novel'))
    parser.add_argument('--phase', choices=('sample', 'pairs', 'all'), default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-candidates', type=int)
    args = parser.parse_args()
    cfg = load(args.config)
    if cfg['greedy_candidates'] != 1 or cfg['candidates_per_prompt'] != 8:
        raise ValueError('The frozen pool requires1 greedy+7 sampled candidates per prompt')
    if args.max_new_candidates is not None and args.max_new_candidates < 1:
        parser.error('--max-new-candidates must be positive')
    source = load(cfg['model_source'])
    saved_sft, sft = verify_adapter(cfg['source_adapter'], source)
    if sft['adapter_sha256'] != cfg['source_adapter_sha256'] or sft['protocol']['config']['seed'] != 42:
        raise ValueError('Must sample from the retained representative C42 SFT')
    rows = read(cfg['data_file'])
    manifest = load(cfg['data_manifest'])
    if file_sha256(cfg['data_file']) != manifest['file_sha256']['train.jsonl']:
        raise ValueError('Preference source dataset changed')
    if (len(rows) != cfg['expected_repair_inputs'] or len({r['task_id'] for r in rows}) != cfg['expected_source_problems']
            or file_sha256(cfg['data_file']) != cfg['data_file_sha256']):
        raise ValueError('Expected the complete separately frozen novel-training pool')
    training_rows = read('data/mbpp_source/train.jsonl')
    training = {r['task_id']: r for r in training_rows}
    if file_sha256('data/mbpp_source/train.jsonl') != manifest['source_training_sha256']:
        raise ValueError('Source training split changed')
    for row in rows:
        original = training[row['task_id']]
        if (row['source_record_hash'] != original['record_hash'] or row['group_id'] != original['group_id']
                or row['mutation']['mutation_id'] != text_sha256(row['mutation']['code'])
                or ast.dump(ast.parse(row['completion'])) != ast.dump(ast.parse(original['reference_code']))
                or row['public_test'] not in row['reviewed_checks']):
            raise ValueError('Preference source provenance mismatch')
    for holdout in ('data/mbpp_source/dev.jsonl', 'data/mbpp_validation_source/records.jsonl'):
        assert_disjoint(read(holdout), rows)
    execution = load_execution_config()
    protocol = {'config': cfg, 'source_sft_protocol_sha256': saved_sft['sha256'],
                'source_adapter_sha256': sft['adapter_sha256'], 'model_source': source,
                'model_files_sha256': saved_sft['protocol']['model_files_sha256'],
                'input_data_sha256': file_sha256(cfg['data_file']), 'input_manifest_sha256': file_sha256(cfg['data_manifest']),
                'source_training_sha256': manifest['source_training_sha256'],
                'example_ids': [r['example_id'] for r in rows], 'execution': execution,
                'implementations_sha256': {p: file_sha256(p) for p in ('scripts/sample_sft_preferences_novel.py',
                    'codealign/preferences.py', 'codealign/evaluation.py', 'codealign/exact_edit.py',
                    'codealign/runner.py', 'codealign/training_data.py', 'codealign/sft_artifacts.py')},
                'versions': {p: importlib.metadata.version(p) for p in ('mlx', 'mlx-lm', 'transformers')},
                'independent_audit': 'Separate blind ledger frozen before pair selection; audit never filters or relabels frozen pairs.'}
    sha = fingerprint(protocol)
    record = {'sha256': sha, 'protocol': protocol}
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError('Output nonempty; use --resume or a new directory')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'protocol.json').exists() and load(args.output / 'protocol.json') != record:
        raise ValueError('Resume refused: sampling/model/data/code protocol changed')
    write(args.output / 'protocol.json', record)
    cache = args.output / 'execution_cache'
    cache.mkdir(exist_ok=True)

    def execution_key(code, tests, setup):
        return fingerprint({'code': code, 'tests': tests, 'setup': setup, 'execution': execution,
                            'runner_sha256': protocol['implementations_sha256']['codealign/runner.py']})

    def execute(job):
        code, tests, setup = job
        key = execution_key(*job)
        path = cache / (key + '.json')
        if path.exists():
            item = load(path)
            if item['request_sha256'] != key or item['result_sha256'] != fingerprint(item['result']):
                raise ValueError('Execution cache tampered')
            return key, item['result']
        result = run_code(code, tests, setup, execution)
        write(path, {'request_sha256': key, 'result_sha256': fingerprint(result), 'result': result})
        return key, result

    # Only pre-existing label checks are used in sampling preflight. The blind
    # audit ledger is bound in a separate protocol before any pair selection.
    originals = list({r['task_id']: r for r in rows}.values())
    ref_path = args.output / 'reference_preflight.json'
    if ref_path.exists():
        preflight = load(ref_path)
        if preflight['protocol_sha256'] != sha or any(r['status'] != 'pass' for r in preflight['tasks']):
            raise ValueError('Reference preflight changed')
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            checks = list(pool.map(execute, [(r['completion'], r['reviewed_checks'], r['test_setup_code']) for r in originals]))
        preflight = {'protocol_sha256': sha, 'tasks': [{'task_id': r['task_id'], 'status': value['status'],
                     'execution_key': key} for r, (key, value) in zip(originals, checks)]}
        if any(r['status'] != 'pass' for r in preflight['tasks']):
            write(args.output / 'reference_preflight_failure.json', preflight)
            raise ValueError('Reference does not pass the frozen label suite')
        write(ref_path, preflight)

    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(source['local_dir'], local_files_only=True, trust_remote_code=False)
    prompts = {r['example_id']: hf.apply_chat_template([{'role': 'user', 'content': r['prompt']}],
                tokenize=True, return_dict=False, add_generation_prompt=True) for r in rows}
    if max(map(len, prompts.values())) > cfg['max_prompt_tokens']:
        raise ValueError('Prompt exceeds fixed budget; truncation disabled')
    slots = [(row, i) for row in rows for i in range(cfg['candidates_per_prompt'])]
    ids = [r['example_id'] + f'/sample-{i:02d}' for r, i in slots]
    journal_path = args.output / 'generations.jsonl'
    entries = read(journal_path)
    generation_dir = args.output / 'generations'
    generation_dir.mkdir(exist_ok=True)

    def validate_generation(entry, ordinal):
        value = entry['generation']
        row, index = slots[ordinal]
        if (fingerprint(value) != entry['sha256'] or value['protocol_sha256'] != sha
                or value['candidate_id'] != ids[ordinal]
                or value['prompt_tokens_sha256'] != fingerprint(prompts[row['example_id']])
                or value['temperature'] != (0.0 if index == 0 else cfg['temperature'])
                or value['seed'] != int(fingerprint([cfg['seed'], row['example_id'], index])[:8], 16)):
            raise ValueError('Generation provenance/content changed')
        path = generation_dir / f'{ordinal:05d}.json'
        if load(path) != entry:
            raise ValueError('Cached generation differs from append-only journal')

    if len(entries) > len(slots):
        raise ValueError('Too many generation records')
    for ordinal, entry in enumerate(entries):
        validate_generation(entry, ordinal)
    if args.phase != 'pairs' and len(entries) < len(slots):
        import mlx.core as mx
        from mlx_lm import load as load_model, stream_generate
        from mlx_lm.sample_utils import make_sampler
        if not mx.metal.is_available():
            raise ValueError('Metal unavailable')
        mx.set_memory_limit(cfg['memory_limit_gib'] * 1024 ** 3)
        mx.set_cache_limit(256 * 1024 ** 2)
        os.environ['HF_HUB_OFFLINE'] = '1'
        model, tokenizer = load_model(source['local_dir'], adapter_path=cfg['source_adapter'],
                                     tokenizer_config={'local_files_only': True, 'trust_remote_code': False})
        tokenizer.add_eos_token('<|im_end|>')
        model.eval()
        started_count = len(entries)
        for ordinal in range(len(entries), len(slots)):
            row, index = slots[ordinal]
            temperature = 0.0 if index == 0 else cfg['temperature']
            seed = int(fingerprint([cfg['seed'], row['example_id'], index])[:8], 16)
            path = generation_dir / f'{ordinal:05d}.json'
            if path.exists():
                entry = load(path)
                validate_generation(entry, ordinal)
            else:
                mx.random.seed(seed)
                started, texts, last, timed_out = time.monotonic(), [], None, False
                with contextlib.closing(stream_generate(model, tokenizer, prompts[row['example_id']],
                      max_tokens=cfg['max_tokens'], sampler=make_sampler(temp=temperature, top_p=cfg['top_p']), prefill_step_size=512)) as stream:
                    for event in stream:
                        texts.append(event.text)
                        last = event
                        if time.monotonic() - started > cfg['generation_timeout_seconds']:
                            timed_out = True
                            break
                if last is None:
                    raise ValueError('Generation API yielded no events')
                value = {'candidate_id': ids[ordinal], 'example_id': row['example_id'], 'task_id': row['task_id'],
                         'sample_index': index, 'seed': seed, 'temperature': temperature,
                         'protocol_sha256': sha, 'prompt_tokens_sha256': fingerprint(prompts[row['example_id']]),
                         'response': ''.join(texts), 'prompt_tokens': len(prompts[row['example_id']]),
                         'generation_tokens': last.generation_tokens,
                         'finish_reason': 'generation_timeout' if timed_out else last.finish_reason,
                         'generation_seconds': round(time.monotonic() - started, 3), 'peak_mlx_memory_bytes': mx.get_peak_memory()}
                entry = {'sha256': fingerprint(value), 'generation': value}
                write(path, entry)
            with journal_path.open('a') as stream:
                stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            entries.append(entry)
            if (ordinal + 1) % 8 == 0:
                print(f'{len(entries)}/{len(slots)} sampled {row["task_id"]}', flush=True)
            if args.max_new_candidates and len(entries) - started_count >= args.max_new_candidates:
                break
        del model
        mx.clear_cache()
    write(args.output / 'sampling_summary.json', {'protocol_sha256': sha, 'complete': len(entries) == len(slots),
          'planned_candidates': len(slots), 'completed_candidates': len(entries), 'problems': len(originals),
          'repair_inputs': len(rows), 'source_adapter_sha256': sft['adapter_sha256'],
          'generations_sha256': file_sha256(journal_path) if journal_path.exists() else None})
    if args.phase == 'sample' or len(entries) < len(slots):
        return

    ledger = load(cfg['audit_ledger'])
    if ledger['source_file_sha256'] != file_sha256(cfg['data_file']) or set(ledger['tasks']) != {r['task_id'] for r in originals}:
        raise ValueError('Blind audit ledger does not cover this pool')
    audit_jobs = [(r['completion'], ledger['tasks'][r['task_id']]['audit_tests'], r['test_setup_code'])
                  for r in originals if ledger['tasks'][r['task_id']]['decision'] == 'include']
    with ThreadPoolExecutor(max_workers=4) as pool:
        audit_refs = list(pool.map(execute, audit_jobs))
    if any(result['status'] != 'pass' for _, result in audit_refs):
        write(args.output / 'audit_reference_failure.json', [{'key': key, 'result': result} for key, result in audit_refs if result['status'] != 'pass'])
        raise ValueError('Independent audit tests fail source reference; resolve blind test validity before pair freezing')
    pair_protocol = {'sampling_protocol_sha256': sha, 'generations_sha256': file_sha256(journal_path),
                     'audit_ledger_sha256': file_sha256(cfg['audit_ledger']),
                     'normalization': 'AST-preserving canonical Python body inside one Python fence, applied before grading',
                     'selection': 'first AST-unique passing and first assertion-failing candidate in fixed sample order; same prompt intersection',
                     'audit_use': 'after frozen pairs only, no relabel/delete/replacement'}
    pair_sha = fingerprint(pair_protocol)
    pair_dir = args.output / 'pairs'
    pair_dir.mkdir(exist_ok=True)
    if (pair_dir / 'protocol.json').exists() and load(pair_dir / 'protocol.json') != {'sha256': pair_sha, 'protocol': pair_protocol}:
        raise ValueError('Frozen pair protocol changed')
    write(pair_dir / 'protocol.json', {'sha256': pair_sha, 'protocol': pair_protocol})
    candidates, jobs = [], {}
    for ordinal, entry in enumerate(entries):
        value = entry['generation']
        row, _ = slots[ordinal]
        parsed = extract_candidate(value['response'])
        code = parsed['code']
        if parsed['status'] == 'parsed':
            try:
                validate_interface(row['mutation']['code'], code)
                canonical = ast.unparse(ast.parse(code))
                if ast.dump(ast.parse(code)) != ast.dump(ast.parse(canonical)):
                    raise ValueError('Normalization changed AST')
                code = canonical
                completion = format_completion(code, 'python_fence')
                encode_completion(hf, row['prompt'], completion, cfg['max_seq_length'])
            except (ValueError, SyntaxError) as exc:
                parsed['status'] = 'ineligible_completion'
        candidate = {**value, 'code': code, 'parse_status': parsed['status']}
        if parsed['status'] == 'parsed' and value['finish_reason'] == 'stop':
            for label, tests in [('weak', [row['public_test']]), ('enhanced', row['reviewed_checks'])]:
                job = (code, tests, row['test_setup_code'])
                key = execution_key(*job)
                jobs[key] = job
                candidate[label + '_execution_key'] = key
        candidates.append(candidate)
    print(f'Grading {len(candidates)} candidates with {len(jobs)} unique execution requests', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(execute, jobs.values()))
    for candidate in candidates:
        for label in ('weak', 'enhanced'):
            candidate[label + '_execution'] = results.get(candidate.get(label + '_execution_key'))
    frozen_text(args.output / 'graded_candidates.jsonl', jsonl(candidates))

    def grader(candidate, label, row):
        view = {**candidate, 'execution': candidate[label + '_execution']}
        return grade(view, [0] if label == 'weak' else list(range(len(row['reviewed_checks']))))

    pairs = {'weak_all': [], 'enhanced_all': []}
    per_input = []
    for row in rows:
        pool = [c for c in candidates if c['example_id'] == row['example_id']]
        unique = unique_candidates(pool)
        item = {'task_id': row['task_id'], 'example_id': row['example_id'], 'unique_completed_asts': len(unique)}
        for label in ('weak', 'enhanced'):
            item[label + '_grades'] = dict(Counter(grader(c, label, row) for c in unique))
            chosen = next((c for c in unique if grader(c, label, row) == 'pass'), None)
            rejected = next((c for c in unique if grader(c, label, row) == 'test_failure'), None)
            if chosen is not None and rejected is not None:
                pairs[label + '_all'].append({
                    'prompt': row['prompt'], 'chosen': format_completion(chosen['code'], 'python_fence'),
                    'rejected': format_completion(rejected['code'], 'python_fence'),
                    'task_id': row['task_id'], 'group_id': row['group_id'], 'source_record_hash': row['source_record_hash'],
                    'example_id': row['example_id'], 'chosen_id': chosen['candidate_id'], 'rejected_id': rejected['candidate_id'],
                    'chosen_code_sha256': text_sha256(chosen['code']), 'rejected_code_sha256': text_sha256(rejected['code']),
                    'pair_id': fingerprint([row['example_id'], label, chosen['candidate_id'], rejected['candidate_id']]),
                    'grader': label, 'completion_source': 'AST-preserving normalized model response, not gold reference'})
        per_input.append(item)
    matched = {p['example_id'] for p in pairs['weak_all']} & {p['example_id'] for p in pairs['enhanced_all']}
    for label in ('weak', 'enhanced'):
        pairs[label + '_matched'] = [p for p in pairs[label + '_all'] if p['example_id'] in matched]
    for name, data in pairs.items():
        frozen_text(pair_dir / (name + '.jsonl'), jsonl(data))
    pair_manifest = {'schema_version': 1, 'protocol_sha256': pair_sha,
                     'source_training_sha256': manifest['source_training_sha256'],
                     'source_adapter_sha256': sft['adapter_sha256'], 'counts': {k: len(v) for k, v in pairs.items()},
                     'unique_tasks': {k: len({p['task_id'] for p in v}) for k, v in pairs.items()},
                     'file_sha256': {name + '.jsonl': file_sha256(pair_dir / (name + '.jsonl')) for name in pairs},
                     'matched_example_ids': [p['example_id'] for p in pairs['enhanced_matched']]}
    if (pair_dir / 'manifest.json').exists() and load(pair_dir / 'manifest.json') != pair_manifest:
        raise ValueError('Frozen pair manifest changed')
    write(pair_dir / 'manifest.json', pair_manifest)
    print('Frozen pairs ' + json.dumps(pair_manifest['counts']), flush=True)
    # Only now run the independently authored audit tests on selected model answers.
    selected_ids = {p[k] for group in ('weak_all', 'enhanced_all') for p in pairs[group] for k in ('chosen_id', 'rejected_id')}
    row_lookup = {r['example_id']: r for r in rows}
    audit_jobs, audit_keys = {}, {}
    for c in candidates:
        if c['candidate_id'] not in selected_ids:
            continue
        row = row_lookup[c['example_id']]
        review = ledger['tasks'][row['task_id']]
        if review['decision'] != 'include':
            continue
        job = (c['code'], review['audit_tests'], row['test_setup_code'])
        key = execution_key(*job)
        audit_jobs[key] = job
        audit_keys[c['candidate_id']] = key
    with ThreadPoolExecutor(max_workers=4) as pool:
        audit_results = dict(pool.map(execute, audit_jobs.values()))
    write(args.output / 'pair_audit.json', {'pair_protocol_sha256': pair_sha, 'outcomes': {
        candidate_id: {'request_sha256': key, 'result': audit_results[key]} for candidate_id, key in audit_keys.items()}})
    for filename, digest in pair_manifest['file_sha256'].items():
        if file_sha256(pair_dir / filename) != digest:
            raise ValueError('Audit modified frozen pairs')
    weak = {p['example_id']: p for p in pairs['weak_matched']}
    strong = {p['example_id']: p for p in pairs['enhanced_matched']}
    differences = [key for key in weak if (weak[key]['chosen'], weak[key]['rejected']) != (strong[key]['chosen'], strong[key]['rejected'])]
    audit_summary = {}
    for group, data in pairs.items():
        audit_summary[group] = {name + '_audited_pass': sum(
            p[name + '_id'] in audit_keys and audit_results[audit_keys[p[name + '_id']]]['status'] == 'pass' for p in data)
            for name in ('chosen', 'rejected')}
        audit_summary[group]['pairs'] = len(data)
    report = {'complete': True, 'sampling_protocol_sha256': sha, 'pair_protocol_sha256': pair_sha,
              'source_adapter_sha256': sft['adapter_sha256'], 'candidate_slots': len(slots),
              'source_problems': len(originals), 'repair_inputs': len(rows),
              'unique_asts_per_prompt_total': sum(r['unique_completed_asts'] for r in per_input),
              'unique_label_execution_requests': len(jobs), 'pair_manifest': pair_manifest,
              'matched_pair_content_differences': len(differences), 'different_example_ids': differences,
              'matched_pair_tasks': len({p['task_id'] for p in pairs['enhanced_matched']}),
              'engineering_training_gate_met': len(matched) >= 20 and len({p['task_id'] for p in pairs['enhanced_matched']}) >= 15,
              'audit_summary': audit_summary, 'per_input': per_input,
              'candidate_journal_sha256': file_sha256(journal_path), 'graded_candidates_sha256': file_sha256(args.output / 'graded_candidates.jsonl'),
              'pair_audit_sha256': file_sha256(args.output / 'pair_audit.json'),
              'limitations': ['Training-only pair availability, not generalization.',
                              'This new source-training pool was ID-selected before review and candidate outputs; it is not held-out evaluation.',
                              'Independent audit never filters frozen pairs; finite tests do not establish correctness.']}
    write(args.output / 'report.json', report)
    write(Path(cfg['report']), report)
    print(json.dumps({'matched_pairs': len(matched), 'matched_tasks': report['matched_pair_tasks'],
                      'different_pairs': len(differences), 'gate_met': report['engineering_training_gate_met']}), flush=True)


if __name__ == '__main__':
    main()
