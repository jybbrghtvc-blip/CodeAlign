"""Report the pre-frozen recipe on internal development and one external gate."""

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256
from analyze_sft_improvement import audited_evaluation, compare, load


def paired_stats(comparison):
    wins, losses = (len(comparison[key]) for key in ('improved_task_ids', 'regressed_task_ids'))
    discordant = wins + losses
    p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2 ** discordant) if discordant else 1.0
    return {**comparison, 'paired_exact_binomial_two_sided_p': p,
            'p_value_scope': 'Exploratory paired discordance statistic per seed, not evidence of independent repeated tasks or corrected multiple comparisons.'}


def internal_family_macro(reports):
    families = {}
    for report in reports:
        for row in report['per_task']:
            key = 'known_product_family_919_925' if row['task_id'].split('/')[-1] in ('919', '925') else row['task_id']
            families.setdefault(key, []).append(row['status'] == 'pass')
    return {'declared_family_count': len(families), 'macro_success_rate': statistics.mean(statistics.mean(v) for v in families.values()),
            'definition': 'Explicit known919/925 duplicate contract collapsed; other task IDs separate, not a proof of semantic independence.'}


def main():
    freeze = load('reports/edit_sft/recipe_freeze.json')
    if file_sha256('reports/edit_sft/development_summary.json') != freeze['development_summary_sha256']:
        raise ValueError('Selection evidence changed after recipe freeze')
    if (file_sha256('data/quixbugs_eval_v2/valid.jsonl') != freeze['external_data_sha256']
            or file_sha256('data/quixbugs_eval_v2/manifest.json') != freeze['external_manifest_sha256']):
        raise ValueError('External data changed after selection')
    base_external = audited_evaluation('outputs/edit_quixbugs_base')
    base_internal = [audited_evaluation('outputs/edit_v1_' + split + '_module_base') for split in ('pilot', 'confirmation')]
    per_seed = {}
    for seed in (42, 7, 2026):
        external_dir = f'outputs/edit_quixbugs_seed{seed}'
        external = audited_evaluation(external_dir)
        internal_dirs = [f'outputs/edit_coverage_C_{split}_42' if seed == 42 else f'outputs/edit_selected_{split}_{seed}'
                         for split in ('pilot', 'confirmation')]
        internal = [audited_evaluation(p) for p in internal_dirs]
        adapter = external['protocol']['config']['adapter_path']
        training = load(Path(adapter) / 'report.json')
        expected_config = load(freeze['seed42']['config_path'])
        expected_config['seed'] = seed
        if training['protocol']['config'] != expected_config:
            raise ValueError('Seed replication changed the frozen recipe')
        if seed == 42 and training['adapter_sha256'] != freeze['seed42']['adapter_sha256']:
            raise ValueError('Representative seed changed after selection')
        per_seed[str(seed)] = {'adapter_path': adapter, 'adapter_sha256': training['adapter_sha256'],
                               'training_protocol_sha256': training['protocol_sha256'],
                               'internal_development': {split: compare(a, b) for split, a, b in zip(('pilot', 'confirmation'), base_internal, internal)},
                               'internal_total_passed': sum(r['summary']['all_checks_passed'] for r in internal),
                               'internal_family_macro': internal_family_macro(internal),
                               'external': paired_stats(compare(base_external, external)),
                               'external_status_counts': external['summary']['status_counts'],
                               'evaluation_reports_sha256': {p: file_sha256(Path(p) / 'report.json') for p in internal_dirs + [external_dir]}}
    base_count = base_external['summary']['all_checks_passed']
    counts = [row['external']['candidate_passed'] for row in per_seed.values()]
    mean = statistics.mean(counts)
    gate_passed = counts[0] > base_count and mean > base_count
    summary = {'schema_version': 1, 'recipe_freeze_sha256': file_sha256('reports/edit_sft/recipe_freeze.json'),
               'representative_seed': 42, 'selected_recipe': freeze['selected_recipe'],
               'source_training_tasks': freeze['seed42']['training_tasks'], 'training_examples': freeze['seed42']['training_examples'],
               'training_updates_per_seed': freeze['seed42']['updates'],
               'internal_development': {'unique_tasks': 40, 'baseline_passed': sum(r['summary']['all_checks_passed'] for r in base_internal),
                                        'selected_before_external': True, 'selection_used_these_tasks': True,
                                        'three_seed_mean_passed': statistics.mean(r['internal_total_passed'] for r in per_seed.values()),
                                        'baseline_family_macro': internal_family_macro(base_internal)},
               'external': {'benchmark': 'QuixBugs Python, pinned converted retained upstream suite',
                            'unique_algorithms': 40, 'source_cases_retained': 276, 'upstream_slow_cases_skipped': 2,
                            'baseline_passed': base_count, 'three_seed_mean_passed': mean,
                            'three_seed_passed_range': [min(counts), max(counts)],
                            'three_seed_mean_rate': mean / 40,
                            'all_seeds_strictly_above_baseline': all(c > base_count for c in counts),
                            'additional_independent_suite': 'not_applicable; no independent extra tests on this external benchmark',
                            'novel_subset_task_ids': load('reports/edit_sft/external_training_overlap.json')['novel_subset_task_ids']},
               'per_seed': per_seed, 'external_gate_passed': gate_passed,
               'external_gate_rule': 'Representative42 and mean of3 predeclaredseeds bothstrictly exceed baseline; all regressions retained.',
               'phase_metrics_complete': True,
               'project_acceptance_summary': 'reports/sft_improvement_summary.json',
               'limitations': ['Internal40 used repeatedly for search; their gains are development evidence.',
                               'External40 algorithms and3trainingseeds do not become120 independent testproblems.',
                               'Public benchmark may occur in pretraining; finite tests and clone heuristics do not prove universal correctness or decontamination.',
                               'Four coverage arms change realized taskcount and exampleexposures; not a taskcount-fixed orthogonal causalexperiment.',
                               'No DPO training or real repository patch benchmark result is claimed.']}
    Path('reports/edit_sft/final_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'development': [r['internal_total_passed'] for r in per_seed.values()],
                      'external_base': base_count, 'external_seeds': counts, 'gate_passed': gate_passed}))


if __name__ == '__main__':
    main()
