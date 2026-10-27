"""Diagnose seen training inputs: rollout, repair-token loss and formatting sensitivity.

This is deliberately separate from the held-out development evaluator. Training
success measures fitting only and must never be reported as generalization.
"""

import argparse
import ast
import contextlib
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import extract_candidate, file_sha256, fingerprint
from codealign.repair_focus import focus_mask
from codealign.runner import load_execution_config, run_code
from codealign.training_data import encode_completion, format_completion


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def same_ast(left, right):
    return ast.dump(ast.parse(left)) == ast.dump(ast.parse(right))


def aggregate(results):
    summary = {'completed': len(results), 'statuses': dict(Counter(r['status'] for r in results)),
               'unchanged_buggy_ast': sum(r['unchanged_buggy_ast'] for r in results),
               'unique_tasks': len({r['task_id'] for r in results})}
    summary['teacher_forcing'] = {}
    for style in ('raw', 'canonical'):
        items = [r['teacher_forcing'][style] for r in results]
        counts = {key: sum(r[key] for r in items) for key in ('tokens', 'repair_tokens', 'repair_top1_correct')}
        summary['teacher_forcing'][style] = {
            **counts,
            'completion_ce': sum(r['nll_sum'] for r in items) / counts['tokens'],
            'repair_ce': sum(r['repair_nll_sum'] for r in items) / counts['repair_tokens'],
            'other_ce': sum(r['nll_sum'] - r['repair_nll_sum'] for r in items) / (counts['tokens'] - counts['repair_tokens']),
            'repair_top1_accuracy': counts['repair_top1_correct'] / counts['repair_tokens'],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', help='Omit for the original model')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--data-dir', type=Path, default=Path('data/sft_curated_v1'))
    parser.add_argument('--completion-format', choices=('raw_python', 'python_fence'), default='raw_python',
                        help='Teacher-forced target wrapper only; generation prompt and scoring stay fixed')
    args = parser.parse_args()
    data = args.data_dir
    manifest = json.loads((data / 'manifest.json').read_text())
    if file_sha256(data / 'train.jsonl') != manifest['file_sha256']['train.jsonl']:
        raise RuntimeError('Training dataset checksum mismatch')
    rows = [json.loads(line) for line in (data / 'train.jsonl').read_text().splitlines()]
    if len({r['example_id'] for r in rows}) != len(rows):
        raise RuntimeError('Training diagnostic requires unique example IDs')
    source = json.loads(Path('configs/model_smoke.json').read_text())
    model_path = Path(source['local_dir'])
    model_files = {p.name: file_sha256(p) for p in sorted(model_path.glob('*.json'))}
    model_files[source['weight_file']] = file_sha256(model_path / source['weight_file'])
    if model_files[source['weight_file']] != source['weight_sha256']:
        raise RuntimeError('Base model checksum mismatch')
    adapter_files = None if args.adapter is None else {
        name: file_sha256(Path(args.adapter) / name) for name in ('adapters.safetensors', 'adapter_config.json')}
    execution = load_execution_config()
    protocol = {
        'scope': 'seen training diagnostic; not a held-out score',
        'dataset_sha256': manifest['file_sha256']['train.jsonl'],
        'example_ids': [r['example_id'] for r in rows],
        'model_source': source, 'model_files_sha256': model_files,
        'adapter': args.adapter, 'adapter_files_sha256': adapter_files,
        'generation': {'temperature': 0, 'seed': 42, 'max_tokens': 512, 'timeout_seconds': 60,
                       'extra_eos_tokens': ['<|im_end|>'], 'attempts': 1},
        'teacher_forcing': 'raw reference and AST-equivalent ast.unparse reference; same prompt',
        'teacher_forcing_completion_format': args.completion_format,
        'repair_mask': 'token offsets overlapping the single changed AST operator or integer in the gold module',
        'execution': execution,
        'implementation_sha256': {p: file_sha256(p) for p in (
            'scripts/diagnose_sft_training.py', 'codealign/repair_focus.py',
            'codealign/training_data.py', 'codealign/evaluation.py', 'codealign/runner.py')},
        'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-lm', 'transformers')},
    }
    sha = fingerprint(protocol)
    protocol_path = args.output / 'protocol.json'
    if args.resume:
        if json.loads(protocol_path.read_text()) != {'sha256': sha, 'protocol': protocol}:
            raise RuntimeError('Resume refused: diagnostic protocol changed')
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise RuntimeError('Output is nonempty; use --resume or a new directory')
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(protocol_path, {'sha256': sha, 'protocol': protocol})
    cache = args.output / 'generations'
    cache.mkdir(exist_ok=True)
    journal = args.output / 'results.jsonl'
    results = [json.loads(x) for x in journal.read_text().splitlines()] if journal.exists() else []
    if ([r['example_id'] for r in results] != protocol['example_ids'][:len(results)]
            or any(r['protocol_sha256'] != sha for r in results)):
        raise RuntimeError('Journal does not match this diagnostic')
    if len(results) == len(rows):
        print('Already complete', flush=True)
        return
    if run_code('value=1', ['assert value == 1'], config=execution)['status'] != 'pass':
        raise RuntimeError('Docker preflight failed')
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    if not mx.metal.is_available():
        raise RuntimeError('Metal unavailable')
    mx.set_memory_limit(8 * 1024 ** 3)
    mx.set_cache_limit(256 * 1024 ** 2)
    mx.random.seed(42)
    os.environ['HF_HUB_OFFLINE'] = '1'
    model, tokenizer = load(str(model_path), adapter_path=args.adapter,
                            tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    tokenizer.add_eos_token('<|im_end|>')
    model.eval()

    def teacher_metrics(row, correct):
        encoded = encode_completion(tokenizer, row['prompt'], format_completion(correct, args.completion_format), 1024)
        prefix, suffix = ('```python\n', '\n```') if args.completion_format == 'python_fence' else ('', '')
        focus = focus_mask(tokenizer, row['prompt'], correct, row['mutation']['code'], encoded, prefix, suffix)
        tokens = mx.array(encoded['tokens'])
        logits = model(tokens[:-1][None, :]).astype(mx.float32)[0]
        gold_logit = mx.take_along_axis(logits, tokens[1:, None], axis=-1)[:, 0]
        nll = mx.logsumexp(logits, axis=-1) - gold_logit
        mask, repair = mx.array(encoded['mask']), mx.array(focus)
        predicted = mx.argmax(logits, axis=-1)
        total, focused, accurate = (mx.sum(nll * mask), mx.sum(nll * repair),
                                    mx.sum((predicted == tokens[1:]) * repair))
        mx.eval(total, focused, accurate, predicted, nll)
        indices = [i for i, on in enumerate(focus) if on]
        return {'tokens': sum(encoded['mask']), 'repair_tokens': len(indices),
                'nll_sum': total.item(), 'repair_nll_sum': focused.item(), 'repair_top1_correct': accurate.item(),
                'repair_predictions': [{'gold': tokenizer.decode([encoded['tokens'][i + 1]]),
                                        'top1': tokenizer.decode([predicted[i].item()]), 'nll': nll[i].item()}
                                       for i in indices]}

    for index, row in enumerate(rows[len(results):], start=len(results)):
        path = cache / f'{index:03d}.json'
        if path.exists():
            generated = json.loads(path.read_text())
            if generated['protocol_sha256'] != sha or generated['example_id'] != row['example_id']:
                raise RuntimeError('Cached generation mismatch')
        else:
            canonical = ast.unparse(ast.parse(row['completion']))
            if not same_ast(canonical, row['completion']):
                raise RuntimeError('Canonical reference changed the AST')
            metrics = {'raw': teacher_metrics(row, row['completion']), 'canonical': teacher_metrics(row, canonical)}
            tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                        tokenize=True, return_dict=False, add_generation_prompt=True)
            if len(tokens) > 2048:
                raise RuntimeError('Prompt exceeds frozen generation budget')
            started, segments, last, timeout = time.monotonic(), [], None, False
            with contextlib.closing(stream_generate(model, tokenizer, tokens, max_tokens=512,
                        sampler=make_sampler(temp=0), prefill_step_size=512)) as stream:
                for event in stream:
                    segments.append(event.text)
                    last = event
                    if time.monotonic() - started > 60:
                        timeout = True
                        break
            if last is None:
                raise RuntimeError('Generation yielded no events')
            generated = {'example_id': row['example_id'], 'task_id': row['task_id'], 'protocol_sha256': sha,
                         'response': ''.join(segments), 'generation_tokens': last.generation_tokens,
                         'generation_seconds': round(time.monotonic() - started, 3),
                         'finish_reason': 'generation_timeout' if timeout else last.finish_reason,
                         'teacher_forcing': metrics}
            write_json(path, generated)
        candidate = extract_candidate(generated['response'])
        status, executed = candidate['status'], None
        if generated['finish_reason'] == 'generation_timeout':
            status = 'generation_timeout'
        elif status == 'parsed':
            executed = run_code(candidate['code'], row['reviewed_checks'], row['test_setup_code'], execution)
            status = executed['status']
        result = {**generated, 'status': status, 'code': candidate['code'], 'execution': executed,
                  'unchanged_buggy_ast': bool(candidate['code']) and same_ast(candidate['code'], row['mutation']['code'])}
        with journal.open('a') as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        results.append(result)
        write_json(args.output / 'report.json', {
            'protocol_sha256': sha, 'protocol': protocol, 'summary': aggregate(results),
            'complete': len(results) == len(rows), 'results_sha256': file_sha256(journal),
            'per_example': [{k: r[k] for k in ('example_id', 'task_id', 'status', 'unchanged_buggy_ast', 'teacher_forcing')}
                            for r in results],
            'limitations': ['Seen-data fitting diagnostic only.',
                            'AST-equivalent formatting can change tokenization; compare token-weighted means and matched rollouts cautiously.',
                            'Repair top1 is teacher-forced, not an independently generated repair.',
                            'Passing six checks does not prove semantic correctness.'],
        })
        print(f'{len(results)}/{len(rows)} {row["task_id"]}: {status}; unchanged={result["unchanged_buggy_ast"]}', flush=True)
        mx.clear_cache()
    print(json.dumps(aggregate(results)), flush=True)


if __name__ == '__main__':
    main()
