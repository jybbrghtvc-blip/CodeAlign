"""Reserve previously unreviewed MBPP IDs before reading their question text."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.data import normalize_record
from codealign.evaluation import file_sha256, fingerprint


def freeze(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != text:
        raise ValueError('Frozen artifact differs: ' + str(path))
    path.write_text(text)


def main():
    import pyarrow.parquet as pq
    source = json.loads(Path('configs/dpo_test_source.json').read_text())
    # Archive identity is shared with v1; its selection metadata is not.
    source.pop('selected_rows', None)
    source.pop('selection_prefix', None)
    config = json.loads(Path('configs/coverage_v3/plan.json').read_text())['new_mbpp_id_allocation']
    path = Path('data/.cache/huggingface/datasets--google-research-datasets--mbpp/snapshots') / source['revision'] / source['filename']
    if file_sha256(path) != source['sha256']:
        raise ValueError('Pinned MBPP source checksum mismatch')
    old = json.loads(Path('data/dpo_test_source/selection.json').read_text())['selected_upstream_ids']
    ids = pq.read_table(path, columns=['task_id']).column('task_id').to_pylist()
    if len(ids) != 500 or len(set(old)) != 150 or not set(old) <= set(ids):
        raise ValueError('Unexpected prior IDs or source population')
    remaining = sorted(set(ids) - set(old), key=lambda value: hashlib.sha256((config['prefix'] + str(value)).encode()).hexdigest())
    groups = {'gate': remaining[:80], 'final': remaining[80:280], 'untouched': remaining[280:]}
    output = Path('data/coverage_v3_mbpp_reserves')
    # This write MUST precede any read of question/code/test columns.
    selection = {'source_sha256': source['sha256'], 'prior_selection_sha256': file_sha256('data/dpo_test_source/selection.json'), 'plan_sha256': file_sha256('configs/coverage_v3/plan.json'), 'prefix': config['prefix'], 'population': 500, 'previously_seen_ids': old, 'reserved_ids_by_role': groups, 'model_outputs_used': False}
    freeze(output / 'selection.json', selection)
    for role in ('gate', 'final'):
        wanted = set(groups[role])
        raw = pq.read_table(path, filters=[('task_id', 'in', sorted(wanted))]).to_pylist()
        if {r['task_id'] for r in raw} != wanted:
            raise ValueError('Filtered content read differs from reservation')
        records = [normalize_record(row, source) for row in raw]
        for row in records:
            row['group_id'] = fingerprint({'namespace': row['task_id'], 'source_revision': source['revision']})
        text = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records)
        p = output / (role + '_source.jsonl')
        if p.exists() and p.read_text() != text:
            raise ValueError('Reserved content changed')
        p.write_text(text)
    freeze(output / 'manifest.json', {'schema_version': 1, 'source': source, 'source_count_by_role': {k: len(v) for k, v in groups.items()}, 'file_sha256': {p.name: file_sha256(p) for p in [output/'selection.json',output/'gate_source.jsonl',output/'final_source.jsonl']}, 'reference_execution': 'not_run', 'model_outputs': 'not_run', 'policy': 'All eligible source tasks; no score-based replacement. Static review and reference/mutation qualification required before evaluation.'})
    print(json.dumps({'counts': {k:len(v) for k,v in groups.items()}, 'model_outputs_used':False}))

if __name__ == '__main__':
    main()
