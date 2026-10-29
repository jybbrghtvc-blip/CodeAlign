"""Post-freeze descriptive diagnostics; never alter pairs or select models."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256
from codealign.preferences import grade


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    pair_dir = Path('outputs/dpo_preferences_training/pairs')
    strong, weak = (read(pair_dir / (name + '_matched.jsonl')) for name in ('enhanced', 'weak'))
    candidate_files = ['outputs/dpo_preferences_combined/combined_candidates.jsonl',
                       'outputs/dpo_preferences_novel/graded_candidates.jsonl']
    candidates = [row for path in candidate_files for row in read(path)]
    by_id, greedy = {c['candidate_id']: c for c in candidates}, {}
    for c in candidates:
        if c['sample_index'] == 0:
            greedy.setdefault(c['example_id'], c)  # Frozen first-pool order, not a best candidate.
    source_files = ['data/coverage_sft_v1/D_review_corrected/train.jsonl', 'data/dpo_novel_training_v1/train.jsonl']
    rows = {row['example_id']: row for path in source_files for row in read(path)}
    outcomes = []
    for enhanced, public in zip(strong, weak):
        if enhanced['example_id'] != public['example_id']:
            raise ValueError('Matched pair identity changed')
        row = rows[enhanced['example_id']]
        g = greedy[enhanced['example_id']]
        status = grade({**g, 'execution': g['enhanced_execution']}, list(range(len(row['reviewed_checks']))))
        outcomes.append({'example_id': enhanced['example_id'], 'task_id': row['task_id'],
                         'starting_sft_greedy_enhanced_status': status,
                         'strong_chosen_sample_index': by_id[enhanced['chosen_id']]['sample_index'],
                         'weak_chosen_sample_index': by_id[public['chosen_id']]['sample_index'],
                         'strong_rejected_sample_index': by_id[enhanced['rejected_id']]['sample_index'],
                         'weak_strong_chosen_text_differs': enhanced['chosen'] != public['chosen']})
    paths = candidate_files + source_files + [str(pair_dir / (name + '_matched.jsonl')) for name in ('weak', 'enhanced')]
    report = {'complete': True, 'scope': 'Post-freeze training-data description; no new model output or model selection',
              'repair_inputs': len(strong), 'source_problems': len({p['task_id'] for p in strong}),
              'starting_sft_greedy_enhanced_status_counts': dict(Counter(r['starting_sft_greedy_enhanced_status'] for r in outcomes)),
              'strong_chosen_greedy_count': sum(r['strong_chosen_sample_index'] == 0 for r in outcomes),
              'per_input': outcomes, 'files_sha256': {p: file_sha256(p) for p in paths},
              'limitations': ['These selected inputs require both a passing and an assertion-failing candidate by design.',
                             'A sampled negative may be low probability even when the starting greedy response is correct.',
                             'Training optimization of such pairs need not change unseen greedy decoding.',
                             'These are27repair inputs/25original source problems, not independent held-out outcomes.']}
    path = Path('reports/dpo/preference_diagnostics.json')
    content = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if path.exists() and path.read_text() != content:
        raise ValueError('Preference diagnostics already frozen differently')
    if not path.exists():
        path.write_text(content)
    print(json.dumps({k: report[k] for k in ('repair_inputs', 'source_problems', 'starting_sft_greedy_enhanced_status_counts', 'strong_chosen_greedy_count')}))


if __name__ == '__main__':
    main()
