"""Verify frozen preference files and report candidate-pool limitations."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256
from codealign.preferences import build_pair, grade, unique_candidates


def read_jsonl(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def main():
    root = Path('outputs/preference_pilot_v1')
    report = json.loads((root / 'report.json').read_text())
    if not report['complete']:
        raise RuntimeError('Candidate/audit run is not complete')
    protocol = report['protocol']
    for name, digest in protocol['implementation_sha256'].items():
        if file_sha256(name) != digest:
            raise RuntimeError('Sampling/labeling implementation changed')
    candidates = read_jsonl(root / 'candidates.jsonl')
    if file_sha256(root / 'candidates.jsonl') != report['candidates_sha256']:
        raise RuntimeError('Candidate journal changed')
    rows = read_jsonl(Path(protocol['config']['training_dir']) / 'train.jsonl')
    examples = {row['example_id']: row for row in rows}
    pools = {example_id: [row for row in candidates if row['example_id'] == example_id] for example_id in protocol['example_ids']}
    reasons, contradictions, unique_grades = Counter(), [], Counter()
    for example_id, pool in pools.items():
        example = examples[example_id]
        weak_index = example['reviewed_checks'].index(example['public_test'])
        unique = unique_candidates(pool)
        grades = [grade(row, list(range(6))) for row in unique]
        unique_grades.update(grades)
        if 'pass' in grades and 'test_failure' in grades:
            reason = 'has_positive_and_logic_negative'
        elif 'pass' not in grades:
            reason = 'no_passing_candidate'
        else:
            reason = 'no_assertion_failing_candidate'
        reasons[reason] += 1
        for candidate in unique:
            if grade(candidate, [weak_index]) == 'pass' and grade(candidate, list(range(6))) != 'pass':
                contradictions.append({'task_id': example['task_id'], 'candidate_id': candidate['candidate_id'],
                                       'enhanced_grade': grade(candidate, list(range(6)))})
    pair_dir = root / 'pairs'
    datasets = {}
    for name, digest in report['frozen_pairs']['file_sha256'].items():
        if file_sha256(pair_dir / name) != digest:
            raise RuntimeError('Frozen pair data changed')
        pairs = read_jsonl(pair_dir / name)
        if len({pair['example_id'] for pair in pairs}) != len(pairs):
            raise RuntimeError('More than one pair per prompt')
        for pair in pairs:
            example = examples[pair['example_id']]
            pool = pools[pair['example_id']]
            indices = [example['reviewed_checks'].index(example['public_test'])] if pair['grader'] == 'weak_public' else list(range(6))
            expected = build_pair(example, pool, indices, pair['grader'])
            if pair != expected:
                raise RuntimeError('Pair does not match the predeclared selection rule')
        datasets[name.removesuffix('.jsonl')] = pairs
    weak, enhanced = datasets['weak_matched'], datasets['enhanced_matched']
    if [row['example_id'] for row in weak] != [row['example_id'] for row in enhanced]:
        raise RuntimeError('Matched graders use different prompts')
    differences = []
    for left, right in zip(weak, enhanced):
        if (left['chosen_id'], left['rejected_id']) != (right['chosen_id'], right['rejected_id']):
            lookup = {row['candidate_id']: row for row in candidates}
            differences.append({'task_id': left['task_id'], 'chosen_same': left['chosen_id'] == right['chosen_id'],
                                'weak_rejected_id': left['rejected_id'], 'enhanced_rejected_id': right['rejected_id'],
                                'weak_rejected_enhanced_grade': grade(lookup[left['rejected_id']], list(range(6))),
                                'enhanced_rejected_enhanced_grade': grade(lookup[right['rejected_id']], list(range(6)))})
    analysis = {
        'purpose': 'training-only preference feasibility audit; not a DPO performance result',
        'sampling_protocol_sha256': report['protocol_sha256'],
        'tasks': report['training_tasks'], 'candidate_slots': len(candidates),
        'ast_unique_completed_candidates': sum(len(unique_candidates(pool)) for pool in pools.values()),
        'ast_unique_enhanced_grades': dict(unique_grades),
        'task_pairability_reasons': dict(reasons),
        'weak_pass_but_enhanced_nonpass_ast_candidates': contradictions,
        'matched_pairs_per_grader': len(weak),
        'matched_grader_pair_differences': differences,
        'matched_task_ids': [row['task_id'] for row in weak],
        'audit': {key: {field: value[field] for field in ('pairs', 'chosen_pass_audit', 'rejected_pass_audit')}
                  for key, value in report['pair_audits'].items()},
        'pair_files_unchanged_and_recomputed_without_audit_feedback': True,
        'report_sha256': file_sha256(root / 'report.json'),
        'conclusions': [
            f'{len(weak)} original training tasks yield matched pairs under the predefined sampling and selection rules.',
            (f'{len(contradictions)} AST-unique candidates pass the public check but fail to pass all enhanced checks.'
             if contradictions else 'No weak-pass/enhanced-nonpass positive candidate was observed; this pool cannot demonstrate noisy weak positive labels.'),
            f'{len(differences)} matched prompts select a different candidate pair; inspect recorded negative eligibility before interpreting this as label noise.',
            'A broader and more diverse candidate pool is needed before a meaningful fixed-budget DPO comparison.',
        ],
    }
    Path('reports/preference_pilot_analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + '\n')
    # A compact real sample for reading; response text is preserved verbatim.
    example = next((row for row in enhanced if row['task_id'].endswith('/610')), enhanced[0] if enhanced else None)
    if example:
        preview = ['# 一条实际偏好样本：删除第 k 个元素', '', '仅用于理解训练输入，不是模型能力评测。', '',
                   example['prompt'], '', '## Chosen：模型原始回答', '', example['chosen'], '',
                   '## Rejected：模型原始回答', '', example['rejected'], '',
                   '标签来自 6 条检查；额外 3 条审计检查在这对样本冻结后运行，没有用于替换或筛除。', '']
        (root / 'pair_preview_short.md').write_text('\n'.join(preview))
    print(json.dumps({key: analysis[key] for key in ('candidate_slots', 'ast_unique_completed_candidates',
                     'task_pairability_reasons', 'matched_pairs_per_grader', 'weak_pass_but_enhanced_nonpass_ast_candidates')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
