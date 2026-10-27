"""Verify the source-layout-only SFT comparison and report all outcomes."""

import ast
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256
from codealign.source_format import normalize_source
from compare_repairs import compare


def load(path):
    return json.loads(Path(path).read_text())


def main():
    old = load('reports/sft_v6_data_expansion_training.json')
    new = load('reports/sft_v7_source_layout_training.json')
    for key in ('training_data_sha256', 'development_data_sha256', 'model_files_sha256', 'plan_sha256', 'versions'):
        if old['protocol'][key] != new['protocol'][key]:
            raise RuntimeError('Unexpected protocol change: ' + key)
    allowed = {'purpose', 'source_layout'}
    if ({k: v for k, v in old['protocol']['config'].items() if k not in allowed}
            != {k: v for k, v in new['protocol']['config'].items() if k not in allowed}):
        raise RuntimeError('Hyperparameters differ beyond the declared layout factor')
    if not new['complete'] or new['source_layout'] != 'ast_unparse' or new['completed_steps'] != 240:
        raise RuntimeError('Expected the complete fixed-layout treatment')
    if (new['total_examples_seen'] != old['total_examples_seen']
            or [x['learning_rate'] for x in old['training_curve']] != [x['learning_rate'] for x in new['training_curve']]):
        raise RuntimeError('Exposure or schedule changed')
    source_rows = [json.loads(line) for line in Path('data/sft_curated_v2/train.jsonl').read_text().splitlines()]
    for row in source_rows:
        if ast.dump(ast.parse(normalize_source(row['completion'], 'ast_unparse'))) != ast.dump(ast.parse(row['completion'])):
            raise RuntimeError('Target AST changed')
    dev = load('reports/sft_v7_source_layout_dev_pilot.json')
    if new['adapter_sha256'] != dev['protocol']['adapter_files_sha256']['adapters.safetensors']:
        raise RuntimeError('Evaluation uses different trained weights')
    diagnostics = {n: load(f'outputs/sft_train_diagnosis_{n}/report.json') for n in ('v6', 'v7')}
    protocols = {}
    for n, report in diagnostics.items():
        if not report['complete'] or report['results_sha256'] != file_sha256(f'outputs/sft_train_diagnosis_{n}/results.jsonl'):
            raise RuntimeError('Incomplete or changed training diagnostic')
        protocol = copy.deepcopy(report['protocol'])
        protocol['adapter'] = protocol['adapter_files_sha256'] = None
        protocols[n] = protocol
    if protocols['v6'] != protocols['v7']:
        raise RuntimeError('Diagnostic protocols differ beyond adapters')
    summary = {
        'purpose': 'target source-layout control under the same expanded data, plan and update budget',
        'reference_training_protocol_sha256': old['protocol_sha256'],
        'treatment_training_protocol_sha256': new['protocol_sha256'],
        'all_87_target_asts_preserved': True, 'same_sample_order_and_learning_rates': True,
        'optimizer_steps_each': 240, 'example_exposures_each': new['total_examples_seen'],
        'completion_tokens': {'v6': old['total_actual_completion_tokens'], 'v7': new['total_actual_completion_tokens']},
        'supervision_weight_sum': {'v6': old['total_supervision_weight'], 'v7': new['total_supervision_weight']},
        'development_vs_original': compare(load('reports/base_dev_pilot.json'), dev),
        'development_vs_v5': compare(load('reports/sft_v5_fit_budget_dev_pilot.json'), dev),
        'development_vs_v6': compare(load('reports/sft_v6_data_expansion_dev_pilot.json'), dev),
        'seen_training': {n: r['summary'] for n, r in diagnostics.items()},
        'teacher_forcing_actual_target_body': {'v6': 'raw', 'v7': 'canonical'},
        'verbatim_path_validation': load('reports/sft_v7_verbatim_path_validation.json'),
        'final_reload_probe_loss_error': new['final_reload_probe_loss_error'],
        'limitations': ['One seed, 20 repeatedly used development tasks; independent final evaluation pending.',
                        'AST/body-layout factor also changes BPE tokens and supervision normalization; not token-equal compute.',
                        'Reference and treatment use different teacher-forced target layouts; ordinary CE is not execution quality.',
                        'Known synthetic edit spans and limited corruption families remain a task restriction.'],
    }
    Path('reports/sft_v7_layout_control.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'v6_dev': summary['development_vs_v6']['baseline_passed'],
                      'v7_dev': summary['development_vs_v6']['sft_passed'],
                      'v7_seen': diagnostics['v7']['summary']['statuses']}))


if __name__ == '__main__':
    main()
