"""Audit all frozen SFT acceptance results and retain partition/seed boundaries."""

import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.acceptance import family_summary, seed_summary
from codealign.evaluation import assert_disjoint, extract_candidate, file_sha256, fingerprint, text_sha256
from codealign.repair_request import repair_prompt
from codealign.sft_artifacts import verify_adapter
from compare_repairs import compare


MODELS = {'s42': ('adapters/sft_v7_source_layout', 'reports/sft_v7_source_layout_training.json',
                  'reports/sft_v7_source_layout_dev_pilot.json', 'outputs/sft_train_diagnosis_v7'),
          's7': ('adapters/sft_v7_seed_7', 'reports/sft_v7_seed_7_training.json',
                 'reports/sft_v7_seed_7_dev_pilot.json', 'outputs/sft_train_diagnosis_v7_seed_7'),
          's2026': ('adapters/sft_v7_seed_2026', 'reports/sft_v7_seed_2026_training.json',
                    'reports/sft_v7_seed_2026_dev_pilot.json', 'outputs/sft_train_diagnosis_v7_seed_2026')}


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def check_evaluation(report, output):
    records = rows(Path(output) / 'results.jsonl')
    if (not report['summary']['complete'] or file_sha256(Path(output) / 'results.jsonl') != report['results_sha256']
            or [r['task_id'] for r in records] != report['protocol']['task_ids']):
        raise RuntimeError('Partial or changed evaluation journal')
    for r in records:
        if (r['protocol_sha256'] != report['protocol_sha256'] or text_sha256(r['response']) != r['response_sha256']
                or text_sha256(r['code']) != r['code_sha256'] or extract_candidate(r['response'])['code'] != r['code']):
            raise RuntimeError('Candidate changed after generation')
    if report['summary']['all_checks_passed'] != sum(r['status'] == 'pass' for r in records):
        raise RuntimeError('Published score differs from all attempted tasks')
    return records


def main():
    source_config = load('configs/model_smoke.json')
    source_manifest = load('data/mbpp_source/manifest.json')
    for name in ('train.jsonl', 'dev.jsonl'):
        if file_sha256('data/mbpp_source/' + name) != source_manifest['file_sha256'][name]:
            raise RuntimeError('Original source partition changed')
    base_pilot = load('reports/base_dev_pilot.json')
    pilot_rows = {'base': check_evaluation(base_pilot, 'outputs/base_dev_pilot_v1')}
    pilot_counts = {}
    train_metrics = {}
    reference = load(MODELS['s42'][1])
    reference_settings = {k: v for k, v in reference['protocol']['config'].items() if k not in ('seed', 'purpose')}
    for name, (adapter, training_path, pilot_path, diagnostic_path) in MODELS.items():
        saved, report = verify_adapter(adapter, source_config)
        published = load(training_path)
        if report != published or report['completed_steps'] != 240 or report['final_reload_probe_loss_error'] != 0:
            raise RuntimeError('Training publication or completed checkpoint mismatch')
        settings = {k: v for k, v in report['protocol']['config'].items() if k not in ('seed', 'purpose')}
        if settings != reference_settings:
            raise RuntimeError('Seed repeat changed the recipe')
        for key in ('implementation_sha256', 'training_data_sha256', 'model_files_sha256', 'versions'):
            if report['protocol'][key] != reference['protocol'][key]:
                raise RuntimeError('Seed repeat changed implementation, data, model or runtime')
        if [r['learning_rate'] for r in report['training_curve']] != [r['learning_rate'] for r in reference['training_curve']]:
            raise RuntimeError('Seed repeat changed update budget or schedule')
        pilot = load(pilot_path)
        compare(base_pilot, pilot)
        if pilot['protocol']['adapter_files_sha256']['adapters.safetensors'] != report['adapter_sha256']:
            raise RuntimeError('Pilot evaluated different adapter weights')
        output = {'s42': 'outputs/sft_v7_source_layout_dev_pilot',
                  's7': 'outputs/sft_v7_seed_7_dev_pilot', 's2026': 'outputs/sft_v7_seed_2026_dev_pilot'}[name]
        pilot_rows[name] = check_evaluation(pilot, output)
        pilot_counts[name] = pilot['summary']['all_checks_passed']
        fitting = load(Path(diagnostic_path) / 'report.json')
        if (not fitting['complete'] or fitting['results_sha256'] != file_sha256(Path(diagnostic_path) / 'results.jsonl')
                or fitting['protocol']['adapter_files_sha256']['adapters.safetensors'] != report['adapter_sha256']):
            raise RuntimeError('Training fitting diagnostic incomplete or wrong weights')
        train_metrics[name] = {'seed': report['protocol']['config']['seed'],
            'updates': report['completed_steps'], 'examples_seen': report['total_examples_seen'],
            'completion_tokens': report['total_actual_completion_tokens'],
            'supervision_weight_sum': report['total_supervision_weight'],
            'adapter_sha256': report['adapter_sha256'], 'training_protocol_sha256': saved['sha256'],
            'seen_training': fitting['summary'], 'optimizer_step_seconds': report['training_step_seconds'],
            'peak_mlx_allocation_bytes': report['peak_mlx_memory_bytes']}
    all_frozen, partition_reports, all_results = [], {}, defaultdict(list)
    dataset_files = {}
    source_dev = {r['task_id']: r for r in rows('data/mbpp_source/dev.jsonl')}
    audit_outcomes = Counter()
    reviewed = Counter()
    for partition in ('primary', 'supplemental'):
        directory = Path(f'data/sft_confirmation_{partition}_v1')
        manifest = load(directory / 'manifest.json')
        saved = load(directory / 'protocol.json')
        if fingerprint(saved['protocol']) != saved['sha256'] or saved['sha256'] != manifest['builder_protocol_sha256']:
            raise RuntimeError('Confirmation builder protocol changed')
        for path, expected in saved['protocol']['implementation_sha256'].items():
            if file_sha256(path) != expected:
                raise RuntimeError('Confirmation builder source changed after freezing')
        for name, expected in manifest['file_sha256'].items():
            if file_sha256(directory / name) != expected:
                raise RuntimeError('Frozen confirmation data changed')
        frozen = rows(directory / 'valid.jsonl')
        assert_disjoint(frozen, rows('data/mbpp_source/train.jsonl'))
        assert_disjoint(frozen, rows('data/dev_pilot/valid.jsonl'))
        if all_frozen:
            assert_disjoint(frozen, all_frozen)
        for row in frozen:
            original = source_dev[row['task_id']]
            expected = repair_prompt({'instruction': original['instruction'], 'buggy_code': row['mutation']['code'],
                                      'public_test': row['source_tests'][row['public_test_index']]})
            if row['prompt'] != expected or row['source_record_hash'] != original['record_hash']:
                raise RuntimeError('Prompt leaked fields or source provenance changed')
        all_frozen.extend(frozen)
        dataset_files[partition] = {'data_sha256': manifest['file_sha256']['valid.jsonl'],
                                    'manifest_sha256': file_sha256(directory / 'manifest.json'),
                                    'builder_protocol_sha256': manifest['builder_protocol_sha256']}
        audit = rows(directory / 'execution_audit.jsonl')
        audit_outcomes.update(r['outcome'] for r in audit)
        reviewed.update(r['review']['decision'] for r in audit)
        base = load(f'reports/confirmation_{partition}_base.json')
        section = {'tasks': len(frozen), 'candidate_tasks': manifest['candidate_count'],
                   'base_passed': base['summary']['all_checks_passed'], 'per_model': {}, 'comparisons': {}}
        for name in ('base', *MODELS):
            result = load(f'reports/confirmation_{partition}_{name}.json')
            comparison = compare(base, result)
            records = check_evaluation(result, f'outputs/confirmation_{partition}_{name}')
            if result['protocol']['dataset_sha256'] != manifest['file_sha256']['valid.jsonl']:
                raise RuntimeError('Model did not use frozen confirmation data')
            if name != 'base' and result['protocol']['adapter_files_sha256']['adapters.safetensors'] != train_metrics[name]['adapter_sha256']:
                raise RuntimeError('Confirmation weights differ from training')
            all_results[name].extend(records)
            section['per_model'][name] = {'passed': result['summary']['all_checks_passed'],
                                           'statuses': result['summary']['status_counts']}
            if name != 'base':
                section['comparisons'][name] = comparison
        section['seed_summary'] = seed_summary({n: section['per_model'][n]['passed'] for n in MODELS}, len(frozen))
        partition_reports[partition] = section
    family_map = {r['task_id']: r['semantic_family'] for r in all_frozen}
    combined = {}
    base_by_id = {r['task_id']: r for r in all_results['base']}
    for name, records in all_results.items():
        improved = [r['task_id'] for r in records if r['status'] == 'pass' and base_by_id[r['task_id']]['status'] != 'pass']
        regressed = [r['task_id'] for r in records if r['status'] != 'pass' and base_by_id[r['task_id']]['status'] == 'pass']
        combined[name] = {'passed': sum(r['status'] == 'pass' for r in records),
                          'tasks': len(records), 'statuses': dict(Counter(r['status'] for r in records)),
                          'improved_vs_base': improved, 'regressed_vs_base': regressed,
                          'families': family_summary(records, family_map),
                          'failures': [{'task_id': r['task_id'], 'family': family_map[r['task_id']],
                                        'status': r['status'], 'failed_checks': r['failed_checks'],
                                        'response_sha256': r['response_sha256'], 'code_sha256': r['code_sha256']}
                                       for r in records if r['status'] != 'pass']}
    disagreements = [r['task_id'] for i, r in enumerate(pilot_rows['s42'])
                     if len({pilot_rows[n][i]['status'] == 'pass' for n in MODELS}) > 1]
    summary = {
        'acceptance_complete': True, 'scope': 'SFT training/evaluation acceptance; portable delivery checked separately',
        'representative_seed': 42, 'representative_selection': 'fixed before repeat/confirmation outcomes; no best-seed selection',
        'training': train_metrics, 'pilot_base_passed': base_pilot['summary']['all_checks_passed'],
        'pilot_seed_summary': seed_summary(pilot_counts, 20), 'pilot_seed_disagreement_tasks': disagreements,
        'review_decisions': dict(reviewed), 'review_outcomes': dict(audit_outcomes),
        'confirmation_data': dataset_files, 'confirmation_partitions': partition_reports,
        'confirmation_combined': combined,
        'confirmation_seed_summary': seed_summary({n: combined[n]['passed'] for n in MODELS}, len(all_frozen)),
        'confirmation_unique_families': len(set(family_map.values())),
        'scientific_conclusion': 'All observed seeds improve combined internal confirmation counts, but the original primary partition regresses; small correlated data do not establish broad or significant improvement.',
        'limitations': ['One preselected recipe and three seeds evaluated on the same questions; no independent question multiplication.',
                        'Primary and supplemental partitions must remain separately visible; supplemental coverage was added before confirmation outputs.',
                        'Finite checks, bounded input contracts and heuristic source grouping limit validity; public pretraining contamination remains possible.',
                        'Internal source-train split confirmation is not official MBPP testing or the final DPO comparison benchmark.',
                        'Observed failures include interface changes, omitted recursion and a nonterminating boundary loop.'],
        'official_validation_test_read': False, 'dpo_training_performed': False,
    }
    Path('reports/sft_acceptance_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'pilot': pilot_counts, 'confirmation': {n: r['passed'] for n, r in combined.items()},
                      'confirmation_questions': len(all_frozen), 'semantic_families': len(set(family_map.values()))}))


if __name__ == '__main__':
    main()
