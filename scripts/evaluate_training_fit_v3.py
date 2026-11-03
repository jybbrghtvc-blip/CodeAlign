"""Greedy fit on the frozen27 training prompts; explicitly NOT a heldout metric."""

import argparse
import contextlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, extract_candidate, file_sha256, fingerprint, summarize, text_sha256
from codealign.exact_edit import apply_edit, validate_interface
from codealign.runner import load_execution_config, run_code


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/eval_dev_pilot.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/base_dev_pilot_v1'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-tasks', type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config['attempts_per_task'] != 1 or config['temperature'] != 0:
        raise ValueError('This protocol requires one greedy attempt per task')
    if min(config['max_tokens'], config['max_prompt_tokens'], config['generation_timeout_seconds']) <= 0:
        raise ValueError('Generation budgets must be positive')
    if args.max_new_tasks is not None and args.max_new_tasks < 1:
        parser.error('--max-new-tasks must be positive')
    source = json.loads(Path(config['model_source']).read_text())
    model_path = Path(source['local_dir'])
    model_files = {path.name: file_sha256(path) for path in sorted(model_path.glob('*.json'))}
    model_files[source['weight_file']] = file_sha256(model_path / source['weight_file'])
    if model_files[source['weight_file']] != source['weight_sha256']:
        raise RuntimeError('Model weights fail SHA256 verification')
    data = Path(config['dataset_dir'])
    manifest = json.loads((data / 'manifest.json').read_text())
    if file_sha256(data / 'valid.jsonl') != manifest['file_sha256']['valid.jsonl']:
        raise RuntimeError('Evaluation dataset SHA256 mismatch')
    if file_sha256(config['source_training_file']) != manifest['source_training_sha256']:
        raise RuntimeError('Source training partition SHA256 mismatch')
    rows = list(map(json.loads, (data / 'valid.jsonl').read_text().splitlines()))
    training = list(map(json.loads, Path(config['source_training_file']).read_text().splitlines()))
    if config.get('dataset_role') != 'training_fit_diagnostic' or manifest.get('dataset_role') != 'training_fit_diagnostic':
        raise ValueError('Training overlap is allowed only for the explicit diagnostic role')
    source_by_id = {row['task_id']: row for row in training}
    if len(set(row['task_id'] for row in rows)) != len(rows):
        raise ValueError('Diagnostic input IDs must be unique')
    for row in rows:
        original = source_by_id[row['original_task_id']]
        if row['source_record_hash'] != original['record_hash'] or row['group_id'] != original['group_id']:
            raise ValueError('Diagnostic source identity mismatch')
        if row['source_tests'] != original['tests'] or row['test_setup_code'] != original['test_setup_code']:
            raise ValueError('Diagnostic checks changed')
    if [row['task_id'] for row in rows] != manifest['task_ids']:
        raise RuntimeError('Unexpected evaluation task order')
    adapter = config['adapter_path']
    adapter_files = None if adapter is None else {
        name: file_sha256(Path(adapter) / name) for name in ('adapter_config.json', 'adapters.safetensors')}
    execution = load_execution_config()
    protocol = {
        'config': config, 'model_source': source, 'model_files_sha256': model_files,
        'adapter_files_sha256': adapter_files,
        'dataset_manifest_sha256': file_sha256(data / 'manifest.json'),
        'dataset_sha256': manifest['file_sha256']['valid.jsonl'],
        'execution': execution, 'task_ids': manifest['task_ids'],
        'implementation_sha256': {name: file_sha256(name) for name in (
            'scripts/evaluate_training_fit_v3.py', 'codealign/exact_edit.py', 'codealign/evaluation.py', 'codealign/runner.py')},
        'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')},
    }
    protocol_hash = fingerprint(protocol)
    run_path = args.output / 'protocol.json'
    result_path = args.output / 'results.jsonl'
    if args.resume:
        saved = json.loads(run_path.read_text())
        if saved != {'sha256': protocol_hash, 'protocol': protocol}:
            raise RuntimeError('Resume refused: model/data/decoding/code/execution protocol changed')
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise RuntimeError('Output is nonempty; use --resume or a new --output')
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(run_path, {'sha256': protocol_hash, 'protocol': protocol})
    generations = args.output / 'generations'
    generations.mkdir(exist_ok=True)
    results = list(map(json.loads, result_path.read_text().splitlines())) if result_path.exists() else []
    if ([row['task_id'] for row in results] != manifest['task_ids'][:len(results)]
            or any(row['protocol_sha256'] != protocol_hash for row in results)):
        raise RuntimeError('Resume journal is inconsistent with the protocol')

    def save_report():
        report = {
            'schema_version': 1, 'purpose': config['purpose'],
            'protocol_sha256': protocol_hash, 'protocol': protocol,
            'summary': summarize(results, len(rows)),
            'dataset': manifest,
            'results_sha256': file_sha256(result_path),
            'peak_mlx_memory_bytes': max(row['peak_mlx_memory_bytes'] for row in results),
            'generation_seconds': round(sum(row['generation_seconds'] for row in results), 3),
            'per_task': [{key: row[key] for key in (
                'task_id', 'status', 'public_passed', 'source_passed', 'extra_passed',
                'prompt_tokens', 'generation_tokens', 'finish_reason', 'generation_seconds',
                'response_sha256', 'code_sha256', 'failed_checks')} for row in results],
            'limitations': manifest['limitations'] + [
                'Greedy one-candidate derived repair evaluation; no pass@k or official benchmark claim.',
                'Generation wall timeout is checked between yielded tokens, not an OS-enforced GPU deadline.',
                'Peak memory covers MLX allocations, not total system or Docker memory.',
            ],
        }
        write_json(args.output / 'report.json', report)

    if len(results) == len(rows):
        save_report()
        print('Already complete; no generations repeated.', flush=True)
        return
    # Detect execution infrastructure failures before attributing any failures to the model.
    if run_code('value = 1', ['assert value == 1'], config=execution)['status'] != 'pass':
        raise RuntimeError('Docker execution preflight failed')
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    if not mx.metal.is_available():
        raise RuntimeError('Metal unavailable')
    mx.set_memory_limit(config['memory_limit_gib'] * 1024 ** 3)
    mx.set_cache_limit(256 * 1024 ** 2)
    mx.random.seed(config['seed'])
    os.environ['HF_HUB_OFFLINE'] = '1'
    model, tokenizer = load(str(model_path), adapter_path=adapter,
                            tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    for token in config['extra_eos_tokens']:
        tokenizer.add_eos_token(token)
    model.eval()
    new_count = 0
    for row in rows[len(results):]:
        # Only prompt is passed to the tokenizer/model; reference_code and evaluator tests stay outside.
        tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                               tokenize=True, return_dict=False, add_generation_prompt=True)
        if len(tokens) > config['max_prompt_tokens']:
            raise RuntimeError(f"Prompt would exceed fixed budget: {row['task_id']}")
        cached_path = generations / (row['task_id'].replace('/', '_') + '.json')
        if cached_path.exists():
            generated = json.loads(cached_path.read_text())
            if (generated['protocol_sha256'] != protocol_hash
                    or generated['prompt_tokens_sha256'] != fingerprint(tokens)):
                raise RuntimeError('Cached generation fingerprint mismatch')
        else:
            started = time.monotonic()
            segments, last = [], None
            finish = None
            with contextlib.closing(stream_generate(model, tokenizer, tokens, max_tokens=config['max_tokens'],
                                                     sampler=make_sampler(temp=0), prefill_step_size=512)) as stream:
                for event in stream:
                    segments.append(event.text)
                    last = event
                    if time.monotonic() - started > config['generation_timeout_seconds']:
                        finish = 'generation_timeout'
                        break
            if last is None:
                raise RuntimeError('Generation API yielded no events')
            generated = {
                'task_id': row['task_id'], 'protocol_sha256': protocol_hash,
                'prompt_tokens_sha256': fingerprint(tokens), 'response': ''.join(segments),
                'prompt_tokens': len(tokens), 'generation_tokens': last.generation_tokens,
                'finish_reason': finish or last.finish_reason,
                'generation_seconds': round(time.monotonic() - started, 3),
                'peak_mlx_memory_bytes': mx.get_peak_memory(),
            }
            # Persist before Docker execution so infrastructure retries reuse the same candidate.
            write_json(cached_path, generated)
        extracted = {'status': 'format_error', 'code': ''}
        try:
            if config['response_mode'] == 'exact_edit':
                extracted = {'status': 'parsed', 'code': apply_edit(row['mutation']['code'], generated['response'])}
            elif config['response_mode'] == 'module':
                extracted = extract_candidate(generated['response'])
                if extracted['status'] == 'parsed':
                    validate_interface(row['mutation']['code'], extracted['code'])
            else:
                raise ValueError('Unknown response mode')
        except ValueError as exc:
            extracted = {'status': 'invalid_edit' if config['response_mode'] == 'exact_edit' else 'interface_error',
                         'code': '', 'message': str(exc)[:300]}
        execution_result = None
        status = extracted['status']
        if generated['finish_reason'] == 'generation_timeout':
            status = 'generation_timeout'
        elif status == 'parsed':
            execution_result = run_code(extracted['code'], row['source_tests'] + row['extra_tests'],
                                        row['test_setup_code'], execution)
            status = execution_result['status']
        checks = {} if execution_result is None else {
            item['index']: item['status'] for item in execution_result['tests'] if item['index'] is not None}
        source_count = len(row['source_tests'])
        result = {
            **generated, 'status': status, 'code': extracted['code'],
            'response_sha256': text_sha256(generated['response']),
            'code_sha256': text_sha256(extracted['code']),
            'execution': execution_result, 'parse_message': extracted.get('message'),
            'public_passed': checks.get(row['public_test_index']) == 'pass',
            'source_passed': all(checks.get(i) == 'pass' for i in range(source_count)),
            'extra_passed': all(checks.get(i) == 'pass' for i in range(source_count, source_count + len(row['extra_tests']))),
            'failed_checks': [] if execution_result is None else [
                item for item in execution_result['tests'] if item['status'] != 'pass'],
        }
        with result_path.open('a') as journal:
            journal.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + '\n')
            journal.flush()
            os.fsync(journal.fileno())
        results.append(result)
        save_report()
        print(f"{len(results)}/{len(rows)} {row['task_id']}: {status}; "
              f"{generated['generation_tokens']} tokens, {generated['generation_seconds']}s", flush=True)
        mx.clear_cache()
        new_count += 1
        if args.max_new_tasks is not None and new_count >= args.max_new_tasks:
            break
    print(json.dumps(summarize(results, len(rows)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
