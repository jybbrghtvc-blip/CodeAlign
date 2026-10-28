"""Combine independently audited in-domain confirmation, transfer and negative trials."""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256
from analyze_sft_improvement import audited_evaluation, compare, load, read
from summarize_sft_improvement import paired_stats


def main():
    first = load('reports/edit_sft/final_summary.json')
    freeze = load('reports/depth_sft/final_candidate_freeze.json')
    if (file_sha256('data/mbpp_validation_confirmation_v1/valid.jsonl') != freeze['data_sha256']
            or file_sha256('data/mbpp_validation_confirmation_v1/manifest.json') != freeze['manifest_sha256']):
        raise ValueError('Fresh cohort changed after candidate freeze')
    if load('reports/depth_sft/checkpoint_search.json')['admitted']:
        raise ValueError('This release expects the retained predeclared C recipe')
    baseline = audited_evaluation('outputs/mbpp_validation_base')
    seeds = {}
    for seed in (42, 7, 2026):
        folder = f'outputs/mbpp_validation_seed{seed}'
        report = audited_evaluation(folder)
        if report['protocol']['adapter_files_sha256']['adapters.safetensors'] != freeze['seed_results'][str(seed)]['adapter_sha256']:
            raise ValueError('Final evaluated adapter differs from frozen seed')
        historical = dict(first['per_seed'][str(seed)])
        refreshed = {}
        for evaluation_folder in historical['evaluation_reports_sha256']:
            current = audited_evaluation(evaluation_folder)
            if evaluation_folder.startswith('outputs/edit_quixbugs_'):
                expected = paired_stats(compare(audited_evaluation('outputs/edit_quixbugs_base'), current))
                if expected != historical['external']:
                    raise ValueError('Transfer outcomes changed, not just report serialization')
            refreshed[evaluation_folder] = file_sha256(Path(evaluation_folder) / 'report.json')
        historical['evaluation_reports_sha256'] = refreshed
        seeds[str(seed)] = {**historical,
                           'fresh_confirmation': paired_stats(compare(baseline, report)),
                           'fresh_status_counts': report['summary']['status_counts'],
                           'fresh_report_sha256': file_sha256(Path(folder) / 'report.json')}
    audit_paths = ['reports/edit_sft/development_self_audit.json', 'reports/edit_sft/external_self_audit.json',
                   'reports/depth_sft/validation_self_audit.json', 'reports/depth_sft/training_self_audit.json']
    if any(not load(p)['all_required_checks_passed'] for p in audit_paths):
        raise ValueError('A required self-audit did not pass')
    finalization = load('reports/edit_sft/finalization_validation.json')
    if not finalization['complete'] or not all(finalization['checks'].values()):
        raise ValueError('Finalization numerical/recovery validation failed')
    rows = read('data/mbpp_validation_confirmation_v1/valid.jsonl')
    counts = [r['fresh_confirmation']['candidate_passed'] for r in seeds.values()]
    n, base = len(rows), baseline['summary']['all_checks_passed']
    summary = {
        'schema_version': 2, 'acceptance_complete': True,
        'scope': 'Reviewed small-model SFT and reproducible execution evaluation; no DPO training',
        'final_representative_adapter': seeds['42']['adapter_path'], 'representative_seed': 42,
        'selection': 'Original frozen C retained after deeper-adaptation and all16-checkpoint trials failed32/40 admission threshold; no final-cohort model selection.',
        'training': {'unique_source_tasks': 60, 'examples': 107, 'optimizer_updates_each_seed': 480,
                     'trainable_parameters': 1318912, 'lora_layers': 4, 'rank': 8,
                     'example_exposures_each_seed': 952},
        'internal_development': first['internal_development'],
        'quixbugs_transfer': first['external'],
        'fresh_in_distribution_confirmation': {
            'source': 'Previously unread official MBPP full/validation, converted into repair tasks',
            'source_candidates': 90, 'static_review_accepted': 58, 'static_review_excluded': 32,
            'source_training_near_clones_excluded': 7, 'no_qualifying_mutation': 24,
            'unique_tasks': n, 'source_tests': sum(len(r['source_tests']) for r in rows),
            'extra_tests': sum(len(r['extra_tests']) for r in rows),
            'baseline_passed': base, 'baseline_rate': base / n,
            'three_seed_passed_counts': counts, 'three_seed_mean_rate': statistics.mean(counts) / n,
            'three_seed_range': [min(counts) / n, max(counts) / n],
            'mean_gain_percentage_points': 100 * (statistics.mean(counts) - base) / n,
            'all_predeclared_seeds_above_baseline': all(c > base for c in counts),
            'dataset_sha256': freeze['data_sha256'], 'candidate_freeze_sha256': file_sha256('reports/depth_sft/final_candidate_freeze.json'),
            'source_and_candidate_freeze_git_commit': '2246f1f6d82069d1c80f1ce097603683041ed58e',
            'official_MBPP_pass_at_1_claim': False,
        },
        'per_seed': seeds,
        'negative_experiments': {'exact_edit_json_development': '19/40; same-contract base12/40; inferior to module baseline24/40',
                                 'coverage': 'B49/127 andD81/184 both29/40; C60/107 at30/40 retained',
                                 'deeper_adaptation': '4 and27 layers matched240/lowerLR both29/40',
                                 'native28_layer_numerics': 'Layer0 qkv LoRA gradients nonfinite; guarded before any optimizer update',
                                 'checkpoint_search': '16 candidates; best30/40, failed predeclared32/40 admission'},
        'verification': {'full_unit_tests': load('reports/depth_sft/test_suite.json')['tests'],
                         'all_required_audits_passed': True, 'real_Docker_replay_of_all_final_evaluations': True,
                         'finalization_recovery_and_numerical_parity': True,
                         'audit_report_sha256': {p: file_sha256(p) for p in audit_paths},
                         'finalization_report_sha256': file_sha256('reports/edit_sft/finalization_validation.json')},
        'quality_conclusion': 'Replicated improvement on this derived-repair distribution; weak natural-algorithm transfer and small independent sample sizes limit the claim.',
        'statistical_significance_claim': False,
        'limitations': first['limitations'] + [
            'New confirmation has27 eligible repairs, not90 testproblems; all90 dispositions are retained.',
            'The three seeds reuse the same27/40 questions and are not81/120 independent testproblems.',
            'QuixBugs average20% indicates weak transfer; task-specific improvement does not imply a generally stronger code model.',
            'Paired discordance p values are exploratory, not a statistical-significance claim.',
            'The fixed official test500 remains unread; public pretraining contamination cannot be ruled out.'],
    }
    Path('reports/sft_improvement_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'base': base, 'sft_seeds': counts, 'n': n,
                      'mean_gain_pp': summary['fresh_in_distribution_confirmation']['mean_gain_percentage_points'],
                      'acceptance_complete': True}))


if __name__ == '__main__':
    main()
