"""Static helpers for broader repair data; never execute dataset Python here."""
import ast
import builtins
import collections
import hashlib
import json
import math
import sys

from codealign.data import code_shingles
from codealign.evaluation import fingerprint


def rank(value):
    return hashlib.sha256(('CodeAlign-coverage-v3:' + value).encode()).hexdigest()


def canonical(code):
    return ast.unparse(ast.parse(code))


def imports(tree):
    return {name for node in ast.walk(tree) for name in (
        [alias.name.split('.')[0] for alias in node.names] if isinstance(node, ast.Import)
        else [node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module else [])}


def public_checks(test_code):
    """Self-contained, undecorated, fixture-free pytest functions, with imports.

    Hidden helpers/global constants stay hidden. If a function needs them, it
    cannot be the public example. Full source pytest remains the hidden grader.
    """
    tree = ast.parse(test_code)
    headers = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    imported = set()
    for node in headers:
        for alias in node.names:
            if alias.name == '*':
                return []
            imported.add(alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name))
    result = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith('test_') or node.decorator_list:
            continue
        if node.args.posonlyargs or node.args.args or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
            continue
        stores = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        nested = {n.name for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        args = {a.arg for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in (n.args.posonlyargs + n.args.args + n.args.kwonlyargs)}
        loads = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        if loads - stores - imported - nested - args - set(dir(builtins)):
            continue
        result.append({'node_id': 'test_solution.py::' + node.name,
                       'check': ast.unparse(ast.Module(body=headers + [node], type_ignores=[]))})
    return result


def static_record(raw, source, *, apply_profile=True):
    """Pin original source identity; keep provided solution/test, no oracle swaps."""
    code, test = raw['solution'], raw['test']
    tree, tests = ast.parse(code), ast.parse(test)
    unsupported = (imports(tree) | imports(tests)) - set(sys.stdlib_module_names) - {'solution', 'pytest', '__future__'}
    if apply_profile and unsupported:
        raise ValueError('unsupported_dependency:' + ','.join(sorted(unsupported)))
    if apply_profile and not public_checks(test):
        raise ValueError('no_self_contained_public_test')
    metadata = raw['metadata']
    seed_ids = ast.literal_eval(metadata['seed_ids']) if metadata.get('seed_ids') else []
    if not isinstance(seed_ids, list) or any(not isinstance(x, (str, int)) for x in seed_ids):
        raise ValueError('invalid_seed_metadata')
    return {'schema_version': 1, 'task_id': 'kodcode/light-rl-10k/' + raw['question_id'],
            'instruction': raw['question'], 'reference_code': code, 'test_code': test,
            'record_hash': fingerprint(raw), 'source': source,
            'prompt_fingerprint': fingerprint(' '.join(raw['question'].casefold().split())),
            'code_fingerprint': fingerprint(ast.dump(tree, include_attributes=False)),
            'seed_keys': [raw['subset'] + ':' + str(x) for x in seed_ids],
            'subset': raw['subset'], 'upstream_difficulty': raw['gpt_difficulty']}


def group_records(records, threshold=.85):
    """Union shared seed/exact prompt/AST and all >=threshold shingle matches.

    A common global token ordering permits the exact Jaccard prefix filter:
    qualifying pairs must overlap in their length-(n-ceil(t*n)+1) prefixes.
    This saves the quadratic all-pair scan without sampling similarity pairs.
    """
    parents = list(range(len(records)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        parents[max(a,b)] = min(a,b)
    seen = {}
    sets = [code_shingles(r['reference_code']) for r in records]
    frequency = collections.Counter(s for shingles in sets for s in shingles)
    inverted = collections.defaultdict(list)
    similar = 0
    for i,r in enumerate(records):
        keys = [('seed',s) for s in r['seed_keys']] + [(k,r[k]) for k in ('prompt_fingerprint','code_fingerprint')]
        for key in keys:
            if key in seen:
                union(i,seen[key])
            else:
                seen[key]=i
        ordered=sorted(sets[i],key=lambda s:(frequency[s],s))
        prefix=ordered[:len(ordered)-math.ceil(threshold*len(ordered))+1] if ordered else []
        candidates={j for shingle in prefix for j in inverted[shingle]}
        for j in candidates:
            if not threshold*len(sets[i]) <= len(sets[j]) <= len(sets[i])/threshold:
                continue
            if len(sets[i]&sets[j])/len(sets[i]|sets[j]) >= threshold:
                union(i,j);similar+=1
        for shingle in prefix:
            inverted[shingle].append(i)
    members=collections.defaultdict(list)
    for i,r in enumerate(records):members[find(i)].append(r['task_id'])
    groups={i:fingerprint(sorted(ids)) for i,ids in members.items()}
    for i,r in enumerate(records):
        r['group_id']=groups[find(i)]
        bucket=int(rank('split:'+r['group_id'])[:8],16)/2**32
        r['partition_role']='sft' if bucket<.65 else 'preference_reserve' if bucket<.80 else 'dev' if bucket<.88 else 'final'
    return {'group_count':len(groups),'near_clone_edges':similar,'maximum_group_size':max(map(len,members.values()),default=0),'threshold':threshold,'algorithm':'shared subset-seed/exact prompt/exact AST or exact identifier-normalized token-trigram Jaccard>=.85; exact prefix-filtered join'}


def make_prompt(record, mutation, public):
    return (f"Task: {record['instruction']}\n\nBuggy Python module:\n```python\n{mutation['code']}\n```\n\n"
            f"Known failing check (pytest):\n```python\n{public['check']}\n```\n\n"
            'Return only the full corrected Python module. Preserve the function interfaces.')
