"""Freeze new source-training candidates for review; never add them to SFT yet."""

import ast
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, file_sha256, fingerprint
from codealign.runner import load_execution_config, run_code


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    source_file = Path('data/mbpp_source/train.jsonl')
    source = read_rows(source_file)
    existing = read_rows('data/sft_curated_v1/train.jsonl')
    manifest = json.loads(Path('data/sft_curated_v1/manifest.json').read_text())
    if file_sha256(source_file) != manifest['source_training_sha256']:
        raise RuntimeError('Source training partition changed')
    assert_disjoint(source, read_rows('data/mbpp_source/dev.jsonl'))
    excluded = {605, 609, 617, 631, 650, 665, 670}
    used = {r['group_id'] for r in existing}
    pools = {True: [], False: []}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        for row in source:
            if row['group_id'] in used or row['upstream_task_id'] in excluded or len(row['reference_code']) > 1600:
                continue
            tree = ast.parse(row['reference_code'])
            imports = any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree))
            pools[imports].append(row)
    selected = []
    for imports, count in [(True, 16), (False, 24)]:
        candidates = sorted(pools[imports], key=lambda r: hashlib.sha256(
            ('sft-expansion-review-v1/' + r['task_id']).encode()).hexdigest())
        chosen = 0
        for row in candidates:
            if row['group_id'] in used:
                continue
            selected.append({**row, 'contains_import': imports})
            used.add(row['group_id'])
            chosen += 1
            if chosen == count:
                break
        if chosen != count:
            raise RuntimeError('Insufficient disjoint candidate groups')
    execution = load_execution_config()
    protocol = {'purpose': 'source-check screening only; manual semantic review and new boundary checks still required',
                'source_training_sha256': file_sha256(source_file),
                'existing_training_sha256': file_sha256('data/sft_curated_v1/train.jsonl'),
                'selection': 'stable hash; 16 import-bearing + 24 other tasks, new groups, <=1600 source characters',
                'excluded_upstream_ids': sorted(excluded),
                'task_ids': [r['task_id'] for r in selected], 'execution': execution,
                'implementation_sha256': file_sha256(__file__)}
    sha = fingerprint(protocol)
    output = Path('data/sft_expansion_review_v1')
    output.mkdir(exist_ok=True)
    manifest_path, journal = output / 'protocol.json', output / 'screening.jsonl'
    expected = {'sha256': sha, 'protocol': protocol}
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != expected:
            raise RuntimeError('Existing review protocol changed; refusing to mix candidates')
    else:
        manifest_path.write_text(json.dumps(expected, indent=2) + '\n')
    results = read_rows(journal) if journal.exists() else []
    if [r['task_id'] for r in results] != protocol['task_ids'][:len(results)]:
        raise RuntimeError('Review journal order changed')
    for row in selected[len(results):]:
        checked = run_code(row['reference_code'], row['tests'], row['test_setup_code'], execution)
        result = {'task_id': row['task_id'], 'group_id': row['group_id'], 'record_hash': row['record_hash'],
                  'protocol_sha256': sha, 'contains_import': row['contains_import'],
                  'status': checked['status'], 'execution': checked, 'ready_for_sft': False}
        with journal.open('a') as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        results.append(result)
        print(f'{len(results)}/40 {row["task_id"]}: source checks {checked["status"]}; review pending', flush=True)
    (output / 'candidates.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected))
    preview = ['# New training candidates: review pending',
               'Source checks alone do not establish correct answers. Do not train before semantic review and three new boundary checks.']
    for row, result in zip(selected, results):
        preview.extend([f'\n## {row["task_id"]} — {result["status"]}', row['instruction'],
                        '```python\n' + row['reference_code'] + '\n```',
                        'Source checks:\n```python\n' + '\n'.join(row['tests']) + '\n```',
                        'Review: pending. Three independently justified boundary checks: pending.'])
    (output / 'review.md').write_text('\n\n'.join(preview) + '\n')
    report = {'protocol_sha256': sha, 'protocol': protocol, 'selected_tasks': len(selected),
              'source_checks_passed': sum(r['status'] == 'pass' for r in results),
              'import_bearing_tasks': sum(r['contains_import'] for r in results),
              'ready_for_training': 0, 'results_sha256': file_sha256(journal),
              'per_task': [{key: r[key] for key in ('task_id', 'group_id', 'record_hash', 'contains_import', 'status', 'ready_for_sft')}
                           for r in results],
              'limitations': ['Only original source checks executed; semantic review and new tests pending.',
                              'No candidate has been added to SFT or chosen using development performance.',
                              'MBPP CC-BY-4.0; Google Research contributors; provenance retained in local candidates.']}
    Path('reports/sft_expansion_screening.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
