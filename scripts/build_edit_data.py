"""Derive matched module/edit targets without changing task selection or checks."""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256, fingerprint
from codealign.exact_edit import build_edit, edit_prompt, format_edit, apply_edit
from codealign.training_data import format_completion


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def instruction(row):
    prefix = row['prompt'].split('\n\nBuggy Python module:', 1)[0]
    if not prefix.startswith('Task: '):
        raise ValueError('Unexpected historical prompt')
    return prefix[6:]


def transform(row, mode, training):
    result = dict(row)
    buggy = row['mutation']['code']
    gold = ast.unparse(ast.parse(row['completion'] if training else row['reference_code']))
    public = row['public_test'] if training else row['source_tests'][row['public_test_index']]
    if mode == 'exact_edit':
        result['prompt'] = edit_prompt(instruction(row), buggy, public)
        result['completion'] = format_edit(build_edit(buggy, gold))
        if apply_edit(buggy, result['completion']) != gold:
            raise RuntimeError('Gold reconstruction failed')
    else:
        result['completion'] = gold if training else format_completion(gold, 'python_fence')
    return result


def write_dataset(destination, rows, filename, source, **metadata):
    destination.mkdir(parents=True, exist_ok=True)
    contents = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
    target = destination / filename
    if target.exists() and target.read_text() != contents:
        raise RuntimeError('Refusing to overwrite frozen data')
    target.write_text(contents)
    manifest = {
        'schema_version': 1, 'source_training_sha256': file_sha256('data/mbpp_source/train.jsonl'),
        'input_dataset_file': str(source), 'input_dataset_sha256': file_sha256(source),
        'accepted_tasks': len({row['task_id'] for row in rows}),
        'task_ids': list(dict.fromkeys(row['task_id'] for row in rows)),
        'file_sha256': {filename: file_sha256(target)},
        'limitations': ['Previously examined internal development tasks; not an untouched final test.',
                        'Synthetic single AST-edit defects; test passing is not a proof of correctness.'],
        **metadata,
    }
    manifest_path = destination / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError('Refusing to alter a frozen manifest')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main():
    train_source = Path('data/sft_curated_v2/train.jsonl')
    train = read(train_source)
    pilot_source = Path('data/dev_pilot/valid.jsonl')
    confirm_sources = [Path('data/sft_confirmation_primary_v1/valid.jsonl'),
                       Path('data/sft_confirmation_supplemental_v1/valid.jsonl')]
    report = {}
    for mode in ('module', 'exact_edit'):
        data = Path('data/edit_sft_v1') / mode
        report[mode] = write_dataset(data, [transform(row, mode, True) for row in train],
                                     'train.jsonl', train_source, response_mode=mode)
        for name, source, rows in (
            ('pilot', pilot_source, read(pilot_source)),
            ('confirmation', confirm_sources[0], sum((read(path) for path in confirm_sources), [])),
        ):
            extra = {'response_mode': mode}
            if name == 'confirmation':
                extra['input_files_sha256'] = {str(p): file_sha256(p) for p in confirm_sources}
            write_dataset(Path('data/edit_dev') / name / mode,
                          [transform(row, mode, False) for row in rows], 'valid.jsonl', source, **extra)
    Path('reports/edit_sft/data.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({mode: {'tasks': value['accepted_tasks'], 'sha256': value['file_sha256']}
                      for mode, value in report.items()}, indent=2))


if __name__ == '__main__':
    main()
