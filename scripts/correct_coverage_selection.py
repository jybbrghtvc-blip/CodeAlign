"""Apply a pre-training cross-review exclusion without editing the review ledger."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256
from build_edit_data import write_dataset


def main():
    known = json.loads(Path('configs/train_curated_v2.json').read_text())['excluded_review_notes']
    source = Path('data/coverage_sft_v1/D/train.jsonl')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    excluded = [r for r in rows if r['task_id'].split('/')[-1] in known]
    if {r['task_id'] for r in excluded} != {'mbpp/full/train/715'}:
        raise RuntimeError('Unexpected cross-review disagreement; inspect before training')
    for label in ('B', 'C'):
        other = [json.loads(line) for line in Path(f'data/coverage_sft_v1/{label}/train.jsonl').read_text().splitlines()]
        if any(r['task_id'].split('/')[-1] in known for r in other):
            raise RuntimeError('Other factor datasets need explicit correction')
    corrected = [r for r in rows if r not in excluded]
    report = write_dataset(Path('data/coverage_sft_v1/D_review_corrected'), corrected, 'train.jsonl', source,
                           response_mode='module', known_exclusions_sha256=file_sha256('configs/train_curated_v2.json'),
                           removed_examples=[r['example_id'] for r in excluded],
                           correction='Cross-review found715 was previously rejected for an implicit comma-space-only domain; do not override known semantic exclusions just because finite checks pass.',
                           corrected_before_first_training=True,
                           limitations=['Finite checks cannot establish oracle correctness; original review and uncorrected dataset retained for audit.'])
    Path('reports/edit_sft/coverage_selection_correction.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print({'remaining_tasks': report['accepted_tasks'], 'examples': len(corrected), 'removed': len(excluded)})


if __name__ == '__main__':
    main()
