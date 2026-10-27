"""Run one frozen SFT repair; optional checks execute only in Docker."""

import argparse
import contextlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import extract_candidate, file_sha256, fingerprint
from codealign.repair_request import repair_prompt, validate_request
from codealign.runner import load_execution_config, run_code
from codealign.sft_artifacts import verify_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, default=Path('outputs/sft_release_v1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true', help='Execute supplied checks in isolated Docker after generation')
    args = parser.parse_args()
    request = validate_request(json.loads(args.request.read_text()))
    source = json.loads(Path('configs/model_smoke.json').read_text())
    saved, training = verify_adapter(args.adapter, source)
    prompt = repair_prompt(request)
    execution = load_execution_config()
    protocol = {
        'request_sha256': fingerprint(request), 'model_prompt_sha256': fingerprint(prompt),
        'training_protocol_sha256': saved['sha256'], 'adapter_sha256': training['adapter_sha256'],
        'adapter_config_sha256': file_sha256(args.adapter / 'adapter_config.json'),
        'base_files_sha256': saved['protocol']['model_files_sha256'],
        'generation': {'temperature': 0, 'seed': 42, 'max_tokens': 512, 'max_prompt_tokens': 2048,
                       'timeout_seconds_between_tokens': 60, 'extra_eos_tokens': ['<|im_end|>']},
        'verify': args.verify, 'execution': execution if args.verify else None,
        'implementation_sha256': {p: file_sha256(p) for p in ('scripts/repair_with_sft.py',
            'codealign/repair_request.py', 'codealign/sft_artifacts.py', 'codealign/evaluation.py', 'codealign/runner.py')},
        'versions': {p: importlib.metadata.version(p) for p in ('mlx', 'mlx-lm', 'transformers')},
    }
    sha = fingerprint(protocol)
    if args.output.exists():
        result = json.loads(args.output.read_text())
        digest = result.pop('output_sha256', None)
        if (result['protocol_sha256'] != sha or result['protocol'] != protocol
                or digest != fingerprint(result)):
            raise RuntimeError('Output belongs to a different request/adapter/protocol; choose a new output file')
        print(json.dumps({'cached': True, 'status': result['status'], 'output': str(args.output)}))
        return
    if args.verify and run_code('value=1', ['assert value==1'], config=execution)['status'] != 'pass':
        raise RuntimeError('Docker preflight failed')
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    if not mx.metal.is_available():
        raise RuntimeError('Metal unavailable')
    mx.set_memory_limit(8 * 1024**3)
    mx.set_cache_limit(256 * 1024**2)
    mx.random.seed(42)
    os.environ['HF_HUB_OFFLINE'] = '1'
    model, tokenizer = load(source['local_dir'], adapter_path=str(args.adapter),
                            tokenizer_config={'trust_remote_code': False, 'local_files_only': True})
    tokenizer.add_eos_token('<|im_end|>')
    model.eval()
    tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                           return_dict=False, add_generation_prompt=True)
    if len(tokens) > 2048:
        raise ValueError('Prompt exceeds the fixed 2048-token budget; truncation is disabled')
    started, segments, last, timed_out = time.monotonic(), [], None, False
    with contextlib.closing(stream_generate(model, tokenizer, tokens, max_tokens=512,
                sampler=make_sampler(temp=0), prefill_step_size=512)) as stream:
        for event in stream:
            segments.append(event.text)
            last = event
            if time.monotonic() - started > 60:
                timed_out = True
                break
    if last is None:
        raise RuntimeError('Generation produced no events')
    generation_seconds = round(time.monotonic() - started, 3)
    response = ''.join(segments)
    parsed = extract_candidate(response)
    status = 'generation_timeout' if timed_out else parsed['status']
    checked = None
    if status == 'parsed' and args.verify:
        checks = request.get('checks') or [request['public_test']]
        checked = run_code(parsed['code'], checks, request.get('test_setup_code', ''), execution)
        status = checked['status']
    result = {'protocol_sha256': sha, 'protocol': protocol, 'status': status,
              'response': response, 'code': parsed['code'], 'execution': checked,
              'prompt_tokens': len(tokens), 'generation_tokens': last.generation_tokens,
              'finish_reason': 'generation_timeout' if timed_out else last.finish_reason,
              'generation_seconds': generation_seconds,
              'quality_scope': 'One generated candidate; passing supplied checks is not semantic proof.'}
    result['output_sha256'] = fingerprint(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'cached': False, 'status': status, 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
