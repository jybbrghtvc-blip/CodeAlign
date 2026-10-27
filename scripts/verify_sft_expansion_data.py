"""Verify the frozen expansion preserves old examples and the planned budget."""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import assert_disjoint, file_sha256
from codealign.repair_focus import edit_spans
from codealign.training_data import learning_rate_at, training_plan


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def has_import(row):
    return any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(ast.parse(row['completion'])))


def main():
    old, new = (read_rows(f'data/sft_curated_{v}/train.jsonl') for v in ('v1', 'v2'))
    by_id = {row['example_id']: row for row in new}
    if len(by_id) != len(new) or not all(by_id.get(r['example_id']) == r for r in old):
        raise RuntimeError('Original examples changed or IDs duplicated')
    # The first argument has unique evaluation task IDs; training may have variants.
    assert_disjoint(read_rows('data/mbpp_source/dev.jsonl'), new)
    source = {r['task_id']: r for r in read_rows('data/mbpp_source/train.jsonl')}
    review = json.loads(Path('configs/sft_expansion_review_v1.json').read_text())['reviews']
    old_ids = {r['example_id'] for r in old}
    added = [r for r in new if r['example_id'] not in old_ids]
    for row in added:
        original = source[row['task_id']]
        decision = review[str(original['upstream_task_id'])]
        if (decision['decision'] != 'include' or row['completion'] != original['reference_code']
                or row['reviewed_checks'] != original['tests'] + decision['extra_tests']
                or row['source_record_hash'] != original['record_hash']):
            raise RuntimeError('Added example lacks the frozen review/provenance')
    for row in new:
        edit_spans(row['completion'], row['mutation']['code'])
    config = json.loads(Path('configs/sft_v6_data_expansion.json').read_text())
    previous = json.loads(Path('reports/sft_v5_fit_budget_training.json').read_text())
    plan = training_plan(len(new), config['epochs'], config['gradient_accumulation_steps'],
                         config['seed'], config['max_optimizer_steps'])
    rates = [learning_rate_at(i, len(plan), config['warmup_steps'], config['learning_rate'],
                              config['end_learning_rate_ratio']) for i in range(len(plan))]
    if rates != [row['learning_rate'] for row in previous['training_curve']]:
        raise RuntimeError('Learning-rate trajectory differs from the fixed comparison')
    report = {
        'old_examples': len(old), 'expanded_examples': len(new),
        'old_tasks': len({r['task_id'] for r in old}), 'expanded_tasks': len({r['task_id'] for r in new}),
        'added_examples': len(added), 'added_tasks': len({r['task_id'] for r in added}),
        'all_original_examples_preserved_field_for_field': True, 'all_references_unchanged_from_source': True,
        'one_supported_ast_edit_per_example': True, 'new_questions_passed_independent_review': True,
        'source_dev_task_and_group_overlap': 0, 'dataset_sha256': file_sha256('data/sft_curated_v2/train.jsonl'),
        'optimizer_updates': len(plan), 'planned_example_exposures': sum(len(r['indices']) for r in plan),
        'learning_rates_equal_v5_step_for_step': True, 'import_examples': sum(has_import(r) for r in new),
        'import_tasks': len({r['task_id'] for r in new if has_import(r)}),
    }
    Path('reports/sft_v6_data_preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
