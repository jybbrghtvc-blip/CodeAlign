"""Sample a fixed training-only pool, freeze pairs, then audit without relabeling."""

import argparse
import contextlib
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, extract_candidate, file_sha256, fingerprint
from codealign.preferences import build_pair, grade, unique_candidates
from codealign.runner import load_execution_config, run_code


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return list(map(json.loads, Path(path).read_text().splitlines())) if Path(path).exists() else []


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)


def append_jsonl(path, row):
    with path.open('a') as stream:
        stream.write(jsonl([row]))
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/preference_pilot.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/preference_pilot_v1'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-candidates', type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    if not 0 < config['greedy_candidates'] < config['candidates_per_prompt']:
        raise ValueError('Expected both greedy and sampled candidates')
    if args.max_new_candidates is not None and args.max_new_candidates < 1:
        parser.error('--max-new-candidates must be positive')
    source, training_dir = Path(config['source_dir']), Path(config['training_dir'])
    manifest = read_json(training_dir / 'manifest.json')
    training_path = training_dir / 'train.jsonl'
    if file_sha256(training_path) != manifest['file_sha256']['train.jsonl']:
        raise RuntimeError('Training dataset fingerprint mismatch')
    sft = read_json(config['sft_report'])
    if sft['protocol']['training_data_sha256'] != manifest['file_sha256']['train.jsonl']:
        raise RuntimeError('Sampling data differs from the recorded SFT training data')
    source_manifest = read_json(source / 'manifest.json')
    for name in ('train.jsonl', 'dev.jsonl'):
        if file_sha256(source / name) != source_manifest['file_sha256'][name]:
            raise RuntimeError('Source partition fingerprint mismatch')
    source_rows = {row['task_id']: row for row in read_jsonl(source / 'train.jsonl')}
    rows = read_jsonl(training_path)
    selected = []
    for task in config['tasks']:
        item = next(row for row in rows if row['task_id'].rsplit('/', 1)[-1] == task)
        original = source_rows[item['task_id']]
        if item['source_record_hash'] != original['record_hash'] or item['group_id'] != original['group_id']:
            raise RuntimeError('Training example provenance mismatch')
        if len(item['reviewed_checks']) != 6 or item['public_test'] not in item['reviewed_checks']:
            raise RuntimeError('Unexpected grading checks')
        selected.append(item)
    assert_disjoint(selected, read_jsonl(source / 'dev.jsonl'))
    model_source = read_json(config['model_source'])
    model_path, adapter_path = Path(model_source['local_dir']), Path(config['adapter_path'])
    model_files = {path.name: file_sha256(path) for path in sorted(model_path.glob('*.json'))}
    model_files[model_source['weight_file']] = file_sha256(model_path / model_source['weight_file'])
    if model_files[model_source['weight_file']] != model_source['weight_sha256']:
        raise RuntimeError('Base weights fingerprint mismatch')
    adapter_files = {name: file_sha256(adapter_path / name) for name in ('adapters.safetensors', 'adapter_config.json')}
    if adapter_files['adapters.safetensors'] != sft['adapter_sha256'] or model_files != sft['protocol']['model_files_sha256']:
        raise RuntimeError('Sampler is not the fixed SFT v1 checkpoint')
    execution = load_execution_config()
    protocol = {
        'config': config, 'model_source': model_source, 'model_files_sha256': model_files,
        'adapter_files_sha256': adapter_files, 'sft_protocol_sha256': sft['protocol_sha256'],
        'training_file_sha256': file_sha256(training_path),
        'source_development_sha256': file_sha256(source / 'dev.jsonl'),
        'example_ids': [row['example_id'] for row in selected],
        'execution': execution,
        'implementation_sha256': {name: file_sha256(name) for name in (
            'scripts/sample_preferences.py', 'codealign/preferences.py', 'codealign/evaluation.py', 'codealign/runner.py')},
        'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')},
    }
    protocol_hash = fingerprint(protocol)
    protocol_record = {'sha256': protocol_hash, 'protocol': protocol}
    if args.resume:
        if read_json(args.output / 'protocol.json') != protocol_record:
            raise RuntimeError('Resume refused: sampling, grading, data, model or code changed')
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise RuntimeError('Output is nonempty; use --resume or a new output')
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / 'protocol.json', protocol_record)
    generations = args.output / 'generations'
    generations.mkdir(exist_ok=True)
    reference_path = args.output / 'reference_preflight.json'
    if reference_path.exists():
        preflight = read_json(reference_path)
        if preflight['protocol_sha256'] != protocol_hash or any(row['result']['status'] != 'pass' for row in preflight['references']):
            raise RuntimeError('Reference preflight is inconsistent')
    else:
        references = []
        for item in selected:
            task = item['task_id'].rsplit('/', 1)[-1]
            result = run_code(item['completion'], item['reviewed_checks'] + config['tasks'][task], item['test_setup_code'], execution)
            if result['status'] != 'pass':
                raise RuntimeError(f'Reference fails label/audit checks: {item["task_id"]}: {result}')
            references.append({'task_id': item['task_id'], 'result': result})
            print(f'Reference checked: {item["task_id"]}', flush=True)
        write_json(reference_path, {'protocol_sha256': protocol_hash, 'references': references})
    slots = [(item, sample) for item in selected for sample in range(config['candidates_per_prompt'])]
    expected_ids = [item['example_id'] + f'/sample-{sample:02d}' for item, sample in slots]
    journal_path = args.output / 'candidates.jsonl'
    candidates = read_jsonl(journal_path)
    if ([row['candidate_id'] for row in candidates] != expected_ids[:len(candidates)]
            or any(row['protocol_sha256'] != protocol_hash for row in candidates)):
        raise RuntimeError('Candidate journal is inconsistent with the fixed pool')
    if len(candidates) < len(slots):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler

        if not mx.metal.is_available():
            raise RuntimeError('Metal unavailable')
        mx.set_memory_limit(config['memory_limit_gib'] * 1024 ** 3)
        mx.set_cache_limit(256 * 1024 ** 2)
        os.environ['HF_HUB_OFFLINE'] = '1'
        model, tokenizer = load(str(model_path), adapter_path=str(adapter_path),
                                tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
        for token in config['extra_eos_tokens']:
            tokenizer.add_eos_token(token)
        model.eval()
        initial_count = len(candidates)
        for ordinal in range(len(candidates), len(slots)):
            item, sample = slots[ordinal]
            candidate_id = expected_ids[ordinal]
            tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': item['prompt']}],
                                                   tokenize=True, return_dict=False, add_generation_prompt=True)
            if len(tokens) > config['max_prompt_tokens']:
                raise RuntimeError('Prompt exceeds fixed token budget')
            seed = int(fingerprint([config['seed'], item['example_id'], sample])[:8], 16)
            temperature = 0.0 if sample < config['greedy_candidates'] else config['temperature']
            cached_path = generations / f'{ordinal:04d}.json'
            if cached_path.exists():
                generated = read_json(cached_path)
                if generated['protocol_sha256'] != protocol_hash or generated['candidate_id'] != candidate_id:
                    raise RuntimeError('Cached generation provenance mismatch')
            else:
                mx.random.seed(seed)
                started = time.monotonic()
                segments, last, finish = [], None, None
                with contextlib.closing(stream_generate(model, tokenizer, tokens, max_tokens=config['max_tokens'],
                        sampler=make_sampler(temp=temperature, top_p=config['top_p']), prefill_step_size=512)) as stream:
                    for event in stream:
                        segments.append(event.text)
                        last = event
                        if time.monotonic() - started > config['generation_timeout_seconds']:
                            finish = 'generation_timeout'
                            break
                if last is None:
                    raise RuntimeError('Generation API returned no events')
                generated = {
                    'candidate_id': candidate_id, 'example_id': item['example_id'], 'task_id': item['task_id'],
                    'sample_index': sample, 'seed': seed, 'temperature': temperature, 'top_p': config['top_p'],
                    'protocol_sha256': protocol_hash, 'prompt_tokens_sha256': fingerprint(tokens),
                    'response': ''.join(segments), 'prompt_tokens': len(tokens),
                    'generation_tokens': last.generation_tokens, 'finish_reason': finish or last.finish_reason,
                    'generation_seconds': round(time.monotonic() - started, 3),
                    'peak_mlx_memory_bytes': mx.get_peak_memory(),
                }
                write_json(cached_path, generated)
            parsed = extract_candidate(generated['response'])
            result = None
            if parsed['status'] == 'parsed' and generated['finish_reason'] == 'stop':
                result = run_code(parsed['code'], item['reviewed_checks'], item['test_setup_code'], execution)
            candidate = {**generated, 'code': parsed['code'], 'parse_status': parsed['status'], 'execution': result}
            append_jsonl(journal_path, candidate)
            candidates.append(candidate)
            weak_index = item['reviewed_checks'].index(item['public_test'])
            print(f'{len(candidates)}/{len(slots)} {item["task_id"]} #{sample}: weak={grade(candidate, [weak_index])}, enhanced={grade(candidate, list(range(6)))}', flush=True)
            mx.clear_cache()
            if args.max_new_candidates is not None and len(candidates) - initial_count >= args.max_new_candidates:
                break
    if len(candidates) < len(slots):
        write_json(args.output / 'report.json', {'complete': False, 'protocol_sha256': protocol_hash,
                   'planned_candidates': len(slots), 'completed_candidates': len(candidates), 'pairs_frozen': False})
        return
    by_example = {item['example_id']: [row for row in candidates if row['example_id'] == item['example_id']] for item in selected}
    weak_pairs, enhanced_pairs, per_prompt = [], [], []
    for item in selected:
        pool = by_example[item['example_id']]
        weak_indices = [item['reviewed_checks'].index(item['public_test'])]
        weak = build_pair(item, pool, weak_indices, 'weak_public')
        enhanced = build_pair(item, pool, list(range(6)), 'enhanced_six')
        if weak is not None:
            weak_pairs.append(weak)
        if enhanced is not None:
            enhanced_pairs.append(enhanced)
        per_prompt.append({'task_id': item['task_id'], 'example_id': item['example_id'], 'candidates': len(pool),
                           'unique_completed_asts': len(unique_candidates(pool)),
                           'weak_grade_counts': dict(Counter(grade(row, weak_indices) for row in pool)),
                           'enhanced_grade_counts': dict(Counter(grade(row, list(range(6))) for row in pool)),
                           'has_weak_pair': weak is not None, 'has_enhanced_pair': enhanced is not None})
    matched = {row['example_id'] for row in weak_pairs} & {row['example_id'] for row in enhanced_pairs}
    datasets = {'weak_all': weak_pairs, 'enhanced_all': enhanced_pairs,
                'weak_matched': [row for row in weak_pairs if row['example_id'] in matched],
                'enhanced_matched': [row for row in enhanced_pairs if row['example_id'] in matched]}
    pair_dir = args.output / 'pairs'
    pair_dir.mkdir(exist_ok=True)
    manifest_path = pair_dir / 'manifest.json'
    if manifest_path.exists():
        pair_manifest = read_json(manifest_path)
        for name, digest in pair_manifest['file_sha256'].items():
            if file_sha256(pair_dir / name) != digest:
                raise RuntimeError('Frozen pair file changed')
    else:
        for name, pairs in datasets.items():
            (pair_dir / f'{name}.jsonl').write_text(jsonl(pairs))
        pair_manifest = {'protocol_sha256': protocol_hash, 'counts': {key: len(value) for key, value in datasets.items()},
                         'matched_example_ids': sorted(matched),
                         'file_sha256': {name + '.jsonl': file_sha256(pair_dir / (name + '.jsonl')) for name in datasets}}
        write_json(manifest_path, pair_manifest)
    for name, pairs in datasets.items():
        if (pair_dir / f'{name}.jsonl').read_text() != jsonl(pairs):
            raise RuntimeError('Frozen pair selection differs from the fixed selection rule')
    print('Frozen pairs: ' + json.dumps(pair_manifest['counts']), flush=True)
    # Audit feedback is obtained only after the training pair files are frozen.
    selected_ids = {pair[key] for pair in weak_pairs + enhanced_pairs for key in ('chosen_id', 'rejected_id')}
    lookup = {row['candidate_id']: row for row in candidates}
    examples = {row['example_id']: row for row in selected}
    audit_path = args.output / 'audit_results.jsonl'
    audited = read_jsonl(audit_path)
    if len({row['candidate_id'] for row in audited}) != len(audited) or any(row['candidate_id'] not in selected_ids or row['protocol_sha256'] != protocol_hash for row in audited):
        raise RuntimeError('Audit journal is inconsistent')
    audited_ids = {row['candidate_id'] for row in audited}
    for candidate in candidates:
        candidate_id = candidate['candidate_id']
        if candidate_id not in selected_ids or candidate_id in audited_ids:
            continue
        item = examples[candidate['example_id']]
        task = item['task_id'].rsplit('/', 1)[-1]
        result = run_code(candidate['code'], config['tasks'][task], item['test_setup_code'], execution)
        row = {'candidate_id': candidate_id, 'task_id': item['task_id'], 'protocol_sha256': protocol_hash, 'execution': result}
        append_jsonl(audit_path, row)
        audited.append(row)
        print(f'Audit {len(audited)}/{len(selected_ids)}: {item["task_id"]} {result["status"]}', flush=True)
    for name, digest in pair_manifest['file_sha256'].items():
        if file_sha256(pair_dir / name) != digest:
            raise RuntimeError('Audit feedback changed a training pair file')
    audit_lookup = {row['candidate_id']: row for row in audited}
    pair_audits = {}
    for name, pairs in datasets.items():
        pair_audits[name] = {
            'pairs': len(pairs),
            'chosen_pass_audit': sum(audit_lookup[pair['chosen_id']]['execution']['status'] == 'pass' for pair in pairs),
            'rejected_pass_audit': sum(audit_lookup[pair['rejected_id']]['execution']['status'] == 'pass' for pair in pairs),
            'details': [{'task_id': pair['task_id'], 'chosen_id': pair['chosen_id'], 'rejected_id': pair['rejected_id'],
                         'chosen_enhanced_grade': grade(lookup[pair['chosen_id']], list(range(6))),
                         'chosen_audit_status': audit_lookup[pair['chosen_id']]['execution']['status'],
                         'rejected_audit_status': audit_lookup[pair['rejected_id']]['execution']['status']} for pair in pairs],
        }
    report = {
        'schema_version': 1, 'complete': True, 'purpose': config['purpose'], 'protocol_sha256': protocol_hash, 'protocol': protocol,
        'training_tasks': len(selected), 'planned_candidates': len(slots), 'completed_candidates': len(candidates),
        'unique_completed_asts': sum(row['unique_completed_asts'] for row in per_prompt),
        'parse_status_counts': dict(Counter(row['parse_status'] for row in candidates)),
        'finish_reason_counts': dict(Counter(row['finish_reason'] for row in candidates)),
        'per_prompt': per_prompt, 'frozen_pairs': pair_manifest, 'pair_audits': pair_audits,
        'audited_selected_candidates': len(audited), 'audit_did_not_modify_pairs': True,
        'source_development_task_overlap': 0, 'source_development_group_overlap': 0,
        'generation_seconds': round(sum(row['generation_seconds'] for row in candidates), 3),
        'generation_tokens': sum(row['generation_tokens'] for row in candidates),
        'peak_mlx_memory_bytes': max(row['peak_mlx_memory_bytes'] for row in candidates),
        'candidates_sha256': file_sha256(journal_path), 'audit_sha256': file_sha256(audit_path) if audited else None,
        'reference_preflight_sha256': file_sha256(reference_path), 'new_optimizer_updates': 0,
        'limitations': [
            'A 12-task training-only feasibility pilot, not a generalization benchmark or a DPO training result.',
            'Sampled from problems already used for SFT; duplicates and small pair counts limit useful training volume.',
            'Chosen/rejected labels refer only to their selected checks; passing tests is not a proof of correctness.',
            'Extra audit checks are prewritten same-problem checks, held out from pair selection; they are not an independent final problem set.',
            'No audit-based filtering or relabeling is performed; all raw responses are retained locally.',
            'Wall generation timeout is checked between tokens, not an OS-enforced GPU deadline.',
        ],
    }
    if file_sha256(adapter_path / 'adapters.safetensors') != adapter_files['adapters.safetensors']:
        raise RuntimeError('Sampling modified the frozen SFT adapter')
    for path in (args.output / 'report.json', Path('reports/preference_pilot.json')):
        write_json(path, report)
    preview_pairs = enhanced_pairs or weak_pairs
    if preview_pairs:
        item = preview_pairs[0]
        preview = ['# 第一对执行偏好样本', '', '这是一条训练题的模型生成样本，不是评测成绩。', '',
                   f"任务：{item['task_id']}；标签：{item['grader']}", '', '## Prompt', '', item['prompt'], '',
                   '## Chosen 原始模型回答', '', item['chosen'], '', '## Rejected 原始模型回答', '', item['rejected'], '',
                   '标签来自指定检查；额外审计结果不用于改写或筛掉这对样本。', '']
        (args.output / 'pair_preview.md').write_text('\n'.join(preview))
    print(json.dumps({'complete': True, 'candidates': len(candidates), 'unique_asts': report['unique_completed_asts'],
                      'pairs': pair_manifest['counts'], 'audit': {key: {k: value[k] for k in ('pairs', 'chosen_pass_audit', 'rejected_pass_audit')} for key, value in pair_audits.items()}}), flush=True)


if __name__ == '__main__':
    main()
