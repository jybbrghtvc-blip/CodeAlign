"""Join disjoint frozen old/new training pairsets without relabeling or reselecting."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256, fingerprint, text_sha256
from codealign.preferences import grade
from codealign.training_data import format_completion


NAMES = ('weak_all', 'enhanced_all', 'weak_matched', 'enhanced_matched')
SOURCE_SHA = 'e3e81c369e1eb9e292e71d81f302a20d1c2adb1046ba3c3144fd7425de796f50'
ADAPTER_SHA = '1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474'


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, value, raw=False):
    path = Path(path)
    content = value if raw else json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_text() == content, 'Frozen concatenation differs: ' + str(path))
        return
    pending = path.with_name(path.name + '.pending')
    pending.write_text(content)
    pending.replace(path)


def main():
    # These validators reconstruct raw generations and fixed pair choices.
    # Their immutable reruns preserve both source datasets before concatenation.
    subprocess.run([sys.executable, 'scripts/combine_sft_preferences.py'], check=True)
    subprocess.run([sys.executable, 'scripts/validate_novel_preferences.py'], check=True)
    folders = [Path('outputs/dpo_preferences_combined'), Path('outputs/dpo_preferences_novel')]
    integrity_report = 'reports/dpo/novel_preferences_integrity.json'
    require(Path(integrity_report).is_file(), 'Novel raw-generation integrity report is missing')
    source_files, groups, inputs, candidate_slots, audits = {integrity_report: file_sha256(integrity_report)}, [], [], 0, []
    for index, folder in enumerate(folders):
        saved, report, manifest = load(folder / 'protocol.json'), load(folder / 'report.json'), load(folder / 'pairs/manifest.json')
        require(fingerprint(saved['protocol']) == saved['sha256'] and report['complete'] is True, 'Incomplete candidate evidence')
        require(manifest['source_training_sha256'] == SOURCE_SHA and manifest['source_adapter_sha256'] == ADAPTER_SHA,
                'The two datasets must originate from the same retained SFT and source training partition')
        for name, digest in manifest['file_sha256'].items():
            require(file_sha256(folder / 'pairs' / name) == digest, 'Original pairset changed')
        pair_protocol = load(folder / 'pairs/protocol.json')
        require(fingerprint(pair_protocol['protocol']) == pair_protocol['sha256'] == manifest['protocol_sha256'],
                'Pair protocol fingerprint differs')
        if index == 0:
            require(report['union_protocol_sha256'] == saved['sha256'], 'Old union protocol/report mismatch')
            candidates = read(folder / 'combined_candidates.jsonl')
            input_file = 'data/coverage_sft_v1/D_review_corrected/train.jsonl'
            candidate_file = folder / 'combined_candidates.jsonl'
        else:
            require(report['sampling_protocol_sha256'] == saved['sha256'] and report['pair_protocol_sha256'] == pair_protocol['sha256'],
                    'Novel sampling protocol/report mismatch')
            require(saved['protocol']['source_adapter_sha256'] == ADAPTER_SHA
                    and saved['protocol']['source_training_sha256'] == SOURCE_SHA, 'Novel source lineage changed')
            require(file_sha256(folder / 'generations.jsonl') == report['candidate_journal_sha256']
                    and file_sha256(folder / 'graded_candidates.jsonl') == report['graded_candidates_sha256'],
                    'Novel candidate journal changed')
            candidates = read(folder / 'graded_candidates.jsonl')
            input_file = saved['protocol']['config']['data_file']
            require(file_sha256(input_file) == saved['protocol']['input_data_sha256'], 'Novel repair inputs changed')
            candidate_file = folder / 'graded_candidates.jsonl'
        by_id = {c['candidate_id']: c for c in candidates}
        require(len(by_id) == len(candidates), 'Candidate identity collision')
        source = {r['example_id']: r for r in read(input_file)}
        actual = {name: read(folder / 'pairs' / (name + '.jsonl')) for name in NAMES}
        for name, pairs in actual.items():
            require(len(pairs) == manifest['counts'][name]
                    and len({p['task_id'] for p in pairs}) == manifest['unique_tasks'][name], 'Pair denominator differs')
            label = 'weak' if name.startswith('weak') else 'enhanced'
            for pair in pairs:
                row = source[pair['example_id']]
                require(all(pair[key] == row[key] for key in ('prompt', 'task_id', 'group_id', 'source_record_hash')),
                        'Training prompt or source identity differs')
                for side, status in (('chosen', 'pass'), ('rejected', 'test_failure')):
                    candidate = by_id[pair[side + '_id']]
                    expected = grade({**candidate, 'execution': candidate[label + '_execution']},
                                     [0] if label == 'weak' else list(range(len(row['reviewed_checks']))))
                    require(expected == status and pair[side] == format_completion(candidate['code'], 'python_fence')
                            and pair[side + '_code_sha256'] == text_sha256(candidate['code']),
                            'Frozen preference is not the recorded model candidate and label')
        require([p['example_id'] for p in actual['weak_matched']] == [p['example_id'] for p in actual['enhanced_matched']],
                'Weak/enhanced prompts do not match')
        require(file_sha256(folder / 'pair_audit.json') == report['pair_audit_sha256'], 'Independent audit evidence changed')
        for name in ('protocol.json', 'report.json', 'pair_audit.json', 'pairs/protocol.json', 'pairs/manifest.json'):
            source_files[str(folder / name)] = file_sha256(folder / name)
        for name in NAMES:
            path = folder / 'pairs' / (name + '.jsonl')
            source_files[str(path)] = file_sha256(path)
        source_files[str(candidate_file)] = file_sha256(candidate_file)
        if index:
            source_files[str(folder / 'generations.jsonl')] = file_sha256(folder / 'generations.jsonl')
        source_files[input_file] = file_sha256(input_file)
        groups.append(actual)
        inputs.append(set(source))
        candidate_slots += report['candidate_slots']
        audits.append(report.get('independent_audit', report.get('audit_summary')))
    require(not inputs[0] & inputs[1], 'Old and novel repair input identities overlap')
    old_ids = {p['task_id'] for pairs in groups[0].values() for p in pairs}
    new_ids = {p['task_id'] for pairs in groups[1].values() for p in pairs}
    require(not old_ids & new_ids, 'The old/new source problems must be disjoint')
    pairs = {name: [row for group in groups for row in group[name]] for name in NAMES}
    for name, values in pairs.items():
        require(len({v['example_id'] for v in values}) == len(values)
                and len({v['pair_id'] for v in values}) == len(values), 'Concatenated pair identity collision')
    protocol = {'source_adapter_sha256': ADAPTER_SHA, 'source_training_sha256': SOURCE_SHA,
                'source_files_sha256': source_files, 'ordered_source_pools': [str(p) for p in folders],
                'selection': 'Concatenate unchanged frozen disjoint old union then novel pairsets; no new pair choice or audit filtering',
                'implementation_sha256': {p: file_sha256(p) for p in ('scripts/concatenate_dpo_pairsets.py',
                    'scripts/validate_novel_preferences.py', 'scripts/combine_sft_preferences.py',
                    'codealign/preferences.py', 'codealign/evaluation.py', 'codealign/training_data.py')}}
    protocol_sha = fingerprint(protocol)
    output = Path('outputs/dpo_preferences_training')
    saved = {'sha256': protocol_sha, 'protocol': protocol}
    freeze(output / 'protocol.json', saved)
    freeze(output / 'pairs/protocol.json', saved)
    for name, values in pairs.items():
        freeze(output / 'pairs' / (name + '.jsonl'), ''.join(json.dumps(v, sort_keys=True, ensure_ascii=False) + '\n' for v in values), raw=True)
    weak, enhanced = pairs['weak_matched'], pairs['enhanced_matched']
    require([p['example_id'] for p in weak] == [p['example_id'] for p in enhanced], 'Final matched inputs changed')
    changed = [a['example_id'] for a, b in zip(weak, enhanced) if (a['chosen'], a['rejected']) != (b['chosen'], b['rejected'])]
    manifest = {'schema_version': 1, 'protocol_sha256': protocol_sha, 'source_training_sha256': SOURCE_SHA,
                'source_adapter_sha256': ADAPTER_SHA, 'source_files_sha256': source_files,
                'counts': {name: len(values) for name, values in pairs.items()},
                'unique_tasks': {name: len({v['task_id'] for v in values}) for name, values in pairs.items()},
                'matched_example_ids': [p['example_id'] for p in enhanced],
                'file_sha256': {name + '.jsonl': file_sha256(output / 'pairs' / (name + '.jsonl')) for name in NAMES}}
    freeze(output / 'pairs/manifest.json', manifest)
    report = {'complete': True, 'protocol_sha256': protocol_sha, 'pair_manifest': manifest,
              'candidate_slots': candidate_slots, 'matched_pairs': len(enhanced),
              'matched_tasks': manifest['unique_tasks']['enhanced_matched'],
              'matched_pair_content_differences': len(changed), 'different_example_ids': changed,
              'engineering_training_gate_met': len(enhanced) >= 20 and manifest['unique_tasks']['enhanced_matched'] >= 15,
              'source_pool_audits': audits, 'audit_modified_selection': False,
              'limits': ['Training-only source coverage, not a held-out score.', 'No new test feedback or model candidates used to concatenate pairsets.']}
    freeze(output / 'report.json', report)
    freeze('reports/dpo/preferences_training.json', report)
    for path, digest in source_files.items():
        require(file_sha256(path) == digest, 'Input artifact changed during concatenation')
    print(json.dumps({key: report[key] for key in ('matched_pairs', 'matched_tasks', 'matched_pair_content_differences', 'engineering_training_gate_met')}))


if __name__ == '__main__':
    main()
