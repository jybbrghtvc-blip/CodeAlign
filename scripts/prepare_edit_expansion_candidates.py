"""Recreate exactly the fixed first80 unused source-training review candidates."""

import json
from pathlib import Path


def main():
    old = [json.loads(s) for s in Path('data/sft_curated_v2/train.jsonl').read_text().splitlines()]
    source = [json.loads(s) for s in Path('data/mbpp_source/train.jsonl').read_text().splitlines()]
    seen = {row['task_id'] for row in old}
    rows = [row for row in source if row['task_id'] not in seen][:80]
    if len(seen) != 49 or len(source) != 300 or len(rows) != 80:
        raise ValueError('Unexpected source pool')
    contents = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    import hashlib
    expected = json.loads(Path('configs/edit_expansion_review.json').read_text())['candidate_source_sha256']
    if hashlib.sha256(contents.encode()).hexdigest() != expected:
        raise ValueError('Candidate source differs from the frozen review')
    path = Path('data/edit_expansion_candidates.jsonl')
    if path.exists() and path.read_text() != contents:
        raise ValueError('Refusing to replace candidate source')
    path.write_text(contents)
    print(json.dumps({'candidates': len(rows), 'sha256': expected, 'code_executed': False}))


if __name__ == '__main__':
    main()
