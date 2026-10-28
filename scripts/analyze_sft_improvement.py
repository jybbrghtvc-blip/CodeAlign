"""Audit matched development evaluations and freeze a recipe without test feedback."""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import assert_disjoint, extract_candidate, file_sha256, fingerprint, text_sha256, summarize
from codealign.exact_edit import apply_edit, validate_interface
from codealign.sft_artifacts import verify_adapter


CANDIDATES = {
    'module240': ('configs/edit_sft_v1_module_42.json', 'outputs/edit_v1_pilot_module_sft42', 'outputs/edit_v1_confirmation_module_sft42'),
    'lowlr240': ('configs/edit_sft_v1_lowlr_42.json', 'outputs/edit_v1_pilot_lowlr_42', 'outputs/edit_v1_confirmation_lowlr_42'),
    'A_old480': ('configs/edit_sft_v2_old87_42.json', 'outputs/edit_v2_pilot_old87_42', 'outputs/edit_v2_confirmation_old87_42'),
    **{f'{label}_coverage480': (f'configs/edit_sft_coverage_{label}_42.json', f'outputs/edit_coverage_{label}_pilot_42', f'outputs/edit_coverage_{label}_confirmation_42') for label in ('B', 'C', 'D')},
}


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def audited_evaluation(folder, tokenizer=None):
    folder = Path(folder)
    saved, report = load(folder / 'protocol.json'), load(folder / 'report.json')
    protocol = saved['protocol']
    if fingerprint(protocol) != saved['sha256'] or report['protocol'] != protocol or report['protocol_sha256'] != saved['sha256']:
        raise ValueError('Protocol/report disagreement')
    config = protocol['config']
    dataset = Path(config['dataset_dir'])
    if (file_sha256(dataset / 'manifest.json') != protocol['dataset_manifest_sha256']
            or file_sha256(dataset / 'valid.jsonl') != protocol['dataset_sha256']):
        raise ValueError('Frozen dataset changed')
    rows = read(dataset / 'valid.jsonl')
    assert_disjoint(rows, read(config['source_training_file']))
    if config['adapter_path'] is not None:
        _, training = verify_adapter(config['adapter_path'], protocol['model_source'])
        if training['adapter_sha256'] != protocol['adapter_files_sha256']['adapters.safetensors']:
            raise ValueError('Evaluation did not use the checked training weights')
    results = read(folder / 'results.jsonl')
    if ([r['task_id'] for r in results] != protocol['task_ids']
            or report['results_sha256'] != file_sha256(folder / 'results.jsonl')
            or report['summary'] != summarize(results, len(rows)) or not report['summary']['complete']):
        raise ValueError('Incomplete or altered result journal')
    by_task = {r['task_id']: r for r in report['per_task']}
    for row, result in zip(rows, results):
        cached = load(folder / 'generations' / (row['task_id'].replace('/', '_') + '.json'))
        if tokenizer is not None:
            tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}], tokenize=True, return_dict=False, add_generation_prompt=True)
            if cached['prompt_tokens_sha256'] != fingerprint(tokens) or cached['prompt_tokens'] != len(tokens):
                raise ValueError('Cached prompt token checksum mismatch')
        if any(result.get(key) != value for key, value in cached.items()) or result['protocol_sha256'] != saved['sha256']:
            raise ValueError('Generation cache and execution journal disagree')
        if result['response_sha256'] != text_sha256(result['response']) or result['code_sha256'] != text_sha256(result['code']):
            raise ValueError('Candidate text checksum mismatch')
        for key, value in by_task[row['task_id']].items():
            if result[key] != value:
                raise ValueError('Publication task outcome changed')
        try:
            if config['response_mode'] == 'exact_edit':
                code = apply_edit(row['mutation']['code'], result['response'])
            else:
                parsed = extract_candidate(result['response'])
                code = parsed['code']
                if parsed['status'] == 'parsed':
                    validate_interface(row['mutation']['code'], code)
        except ValueError:
            code = ''
        if code != result['code']:
            raise ValueError('Candidate extraction is not reproducible')
        execution = result['execution']
        if result['status'] == 'pass' and (execution is None or [c['index'] for c in execution['tests']] != list(range(len(row['source_tests']) + len(row['extra_tests']))) or any(c['status'] != 'pass' for c in execution['tests'])):
            raise ValueError('Passing result lacks a complete passing execution suite')
        if execution is not None and execution['status'] != result['status']:
            raise ValueError('Execution and reported status disagree')
        checks = {} if execution is None else {c['index']: c['status'] for c in execution['tests'] if c['index'] is not None}
        n = len(row['source_tests'])
        flags = {'public_passed': checks.get(row['public_test_index']) == 'pass',
                 'source_passed': all(checks.get(i) == 'pass' for i in range(n)),
                 'extra_passed': all(checks.get(i) == 'pass' for i in range(n, n + len(row['extra_tests'])))}
        if any(result[k] != v for k, v in flags.items()):
            raise ValueError('Reported test outcome flags changed')
    return report


def compare(base, candidate):
    left, right = (copy.deepcopy(r['protocol']) for r in (base, candidate))
    for p in (left, right):
        p.pop('adapter_files_sha256')
        p['config'].pop('adapter_path')
    if left != right:
        raise ValueError('Unmatched decoding/model/data/execution protocols')
    a = {r['task_id']: r['status'] == 'pass' for r in base['per_task']}
    b = {r['task_id']: r['status'] == 'pass' for r in candidate['per_task']}
    return {'baseline_passed': sum(a.values()), 'candidate_passed': sum(b.values()),
            'improved_task_ids': [key for key in a if b[key] and not a[key]],
            'regressed_task_ids': [key for key in a if a[key] and not b[key]],
            'unchanged_task_count': sum(a[key] == b[key] for key in a),
            'total_tasks': len(a)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    bases = [audited_evaluation('outputs/edit_v1_' + split + '_module_base') for split in ('pilot', 'confirmation')]
    candidates = {}
    for label, (config_path, pilot, confirmation) in CANDIDATES.items():
        config = load(config_path)
        evaluations = [audited_evaluation(p) for p in (pilot, confirmation)]
        adapter = evaluations[0]['protocol']['config']['adapter_path']
        _, training = verify_adapter(adapter, evaluations[0]['protocol']['model_source'])
        if training['protocol']['config'] != config:
            raise ValueError('Training config differs from selected recipe')
        candidates[label] = {'config_path': config_path, 'adapter_path': adapter,
                             'training_protocol_sha256': training['protocol_sha256'],
                             'adapter_sha256': training['adapter_sha256'],
                             'training_tasks': training['unique_training_tasks'], 'training_examples': training['training_examples'],
                             'updates': training['completed_steps'], 'learning_rate': config['learning_rate'],
                             'actual_supervised_tokens': training['total_actual_completion_tokens'],
                             'example_exposures': training['total_examples_seen'],
                             'splits': {split: compare(base, report) for split, base, report in zip(('pilot', 'confirmation'), bases, evaluations)},
                             'development_successes': sum(r['summary']['all_checks_passed'] for r in evaluations),
                             'evaluation_report_sha256': {p: file_sha256(Path(p) / 'report.json') for p in (pilot, confirmation)}}
    ranking = sorted(candidates, key=lambda k: (-candidates[k]['development_successes'], candidates[k]['updates'],
                                               candidates[k]['training_examples'], candidates[k]['learning_rate'], k))
    edit_base = [audited_evaluation('outputs/edit_v1_' + split + '_exact_edit_base') for split in ('pilot', 'confirmation')]
    edit_sft = [audited_evaluation('outputs/edit_v1_' + split + '_exact_edit_sft42') for split in ('pilot', 'confirmation')]
    report = {'development_tasks': 40, 'base_module_successes': sum(r['summary']['all_checks_passed'] for r in bases),
              'candidates': candidates, 'ranking': ranking, 'selected_recipe': ranking[0],
              'selection_rule': 'Maximize pilot+confirmation successes; ties fewer updates, fewer training examples, lower LR, stable name.',
              'exact_edit_negative_control': {split: compare(a, b) for split, a, b in zip(('pilot', 'confirmation'), edit_base, edit_sft)},
              'limitations': ['All40 internal tasks have been used repeatedly for development and selection.',
                              'Problem919 and925 share a known semantic family;40 tasks do not imply40 independent families.',
                              'This selection uses no QuixBugs model outputs. External transfer remains unmeasured at recipe selection.']}
    Path('reports/edit_sft/development_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if args.freeze:
        selected = candidates[ranking[0]]
        frozen = {'selected_recipe': ranking[0], 'seed42': selected,
                  'development_summary_sha256': file_sha256('reports/edit_sft/development_summary.json'),
                  'external_data_sha256': file_sha256('data/quixbugs_eval_v2/valid.jsonl'),
                  'external_manifest_sha256': file_sha256('data/quixbugs_eval_v2/manifest.json'),
                  'replication_seeds': [7, 2026], 'representative_seed': 42,
                  'external_model_outputs_used_for_selection': False}
        path = Path('reports/edit_sft/recipe_freeze.json')
        if path.exists() and load(path) != frozen:
            raise ValueError('Selected recipe already frozen differently')
        path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'ranking': [(k, candidates[k]['development_successes']) for k in ranking],
                      'selected': ranking[0], 'frozen': args.freeze}))


if __name__ == '__main__':
    main()
