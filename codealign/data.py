"""Static inspection and grouping of source tasks. Never execute source code."""

import ast
import hashlib
import io
import json
import keyword
import math
import tokenize
import warnings
from collections import defaultdict


def digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalize_record(row: dict, source: dict) -> dict:
    task_id = row.get('task_id')
    if type(task_id) is not int or task_id < 0:
        raise ValueError('task_id must be a nonnegative integer')
    for field in ('text', 'code'):
        value = row.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > 100_000:
            raise ValueError(f'{field} must be a nonempty bounded string')
    tests = row.get('test_list')
    if not isinstance(tests, list) or not tests or any(
        not isinstance(value, str) or not value.strip() or len(value) > 100_000 for value in tests
    ):
        raise ValueError('test_list must contain nonempty bounded strings')
    setup = row.get('test_setup_code', '')
    additional = row.get('challenge_test_list', [])
    if not isinstance(setup, str) or len(setup) > 100_000:
        raise ValueError('test_setup_code must be a bounded string')
    if not isinstance(additional, list) or any(
        not isinstance(value, str) or len(value) > 100_000 for value in additional
    ):
        raise ValueError('challenge_test_list must contain bounded strings')
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', SyntaxWarning)
            tree = ast.parse(row['code'])
            ast.parse(setup)
            for test in tests + additional:
                ast.parse(test)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError('invalid Python syntax in code, setup or tests') from exc
    prompt = ' '.join(row['text'].casefold().split())
    return {
        'schema_version': 1,
        'task_id': f"mbpp/{source['upstream_config']}/{source['upstream_split']}/{task_id}",
        'upstream_task_id': task_id,
        'source': source,
        'instruction': row['text'].strip(),
        'reference_code': row['code'].replace('\r\n', '\n').replace('\r', '\n').strip(),
        'tests': tests,
        'test_setup_code': setup,
        'additional_tests': additional,
        'prompt_fingerprint': digest(prompt),
        'code_fingerprint': digest(ast.dump(tree, include_attributes=False)),
        'record_hash': digest(row),
        'syntax_warnings': [{'category': item.category.__name__, 'message': str(item.message)} for item in caught],
        'stage': 'source_only',
        'execution_status': 'not_run',
    }


def code_shingles(code: str) -> set:
    tokens = []
    ignored = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING,
               tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT}
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type in ignored:
            continue
        value = token.string
        if token.type == tokenize.NAME and not keyword.iskeyword(value):
            value = 'IDENTIFIER'
        tokens.append((token.type, value))
    return {tuple(tokens[i:i + 3]) for i in range(max(0, len(tokens) - 2))}


def group_and_split(records: list[dict], seed: int = 42, dev_fraction: float = .2,
                    similarity_threshold: float = .85) -> tuple[dict, dict]:
    """Keep exact/heuristically similar tasks in one split before augmentation.

    Similarity is Jaccard over identifier-normalized token trigrams. This is
    conservative grouping, not a semantic-equivalence proof or leakage guarantee.
    """
    if not 0 < dev_fraction < 1 or not 0 < similarity_threshold <= 1:
        raise ValueError('fractions/thresholds must be within their valid ranges')
    records = sorted(records, key=lambda item: item['task_id'])
    ids = [item['task_id'] for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate original task IDs')
    if len(records) < 2:
        raise ValueError('at least two source tasks are required')
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        left, right = find(i), find(j)
        parents[max(left, right)] = min(left, right)

    seen = {}
    for i, record in enumerate(records):
        for field in ('prompt_fingerprint', 'code_fingerprint'):
            key = (field, record[field])
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    shingles = [code_shingles(item['reference_code']) for item in records]
    similar_pairs = []
    for i in range(len(records)):
        for j in range(i):
            left, right = shingles[i], shingles[j]
            if not left or not right:
                continue
            similarity = len(left & right) / len(left | right)
            if similarity >= similarity_threshold:
                union(i, j)
                similar_pairs.append([ids[j], ids[i], round(similarity, 6)])
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    if len(groups) < 2:
        raise ValueError('all tasks belong to one similarity group; cannot split safely')
    ranked = sorted(groups.values(), key=lambda members: digest([seed, [ids[i] for i in members]]))
    dev_group_count = min(len(ranked) - 1, max(1, math.ceil(len(ranked) * dev_fraction)))
    splits = {'train': [], 'dev': []}
    for rank, members in enumerate(ranked):
        split = 'dev' if rank < dev_group_count else 'train'
        group_id = digest([ids[i] for i in members])
        for i in members:
            splits[split].append({**records[i], 'group_id': group_id, 'split': split})
    for split in splits:
        splits[split].sort(key=lambda item: item['upstream_task_id'])
    assert not ({x['group_id'] for x in splits['train']} & {x['group_id'] for x in splits['dev']})
    return splits, {
        'seed': seed, 'dev_group_fraction': dev_fraction, 'group_count': len(groups),
        'multi_task_groups': sum(len(members) > 1 for members in groups.values()),
        'similarity_method': 'identifier_normalized_token_trigram_jaccard',
        'similarity_threshold': similarity_threshold, 'similar_pairs': similar_pairs,
        'limitations': 'Heuristic grouping; not proof of semantic deduplication or absence of pretraining contamination.',
    }
