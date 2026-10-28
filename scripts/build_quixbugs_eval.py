"""Freeze pinned QuixBugs Python repair tasks using Docker-only eligibility checks.

No model is loaded. Upstream source is parsed statically on the host; reference,
buggy and fixture code executes only through the existing constrained runner.
"""

import argparse
import ast
import copy
import hashlib
import json
import sys
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.data import code_shingles
from codealign.evaluation import assert_disjoint, file_sha256, fingerprint, text_sha256
from codealign.repair_request import repair_prompt
from codealign.runner import load_execution_config, run_code


REVISION = '4257f44b0ff1181dedaedee6a447e133219fcebf'
UPSTREAM_SKIP_INPUTS = {
    'knapsack': [6404180, [[382745, 825594], [799601, 1677009], [909247, 1676628],
                         [729069, 1523970], [467902, 943972], [44328, 97426],
                         [34610, 69666], [698150, 1296457], [823460, 1679693],
                         [903959, 1902996], [853665, 1844992], [551830, 1049289],
                         [610856, 1252836], [670702, 1319836], [488960, 953277],
                         [951111, 2067538], [323046, 675367], [446298, 853655],
                         [931161, 1826027], [31385, 65731], [496951, 901489],
                         [264724, 577243], [224916, 466257], [169684, 369261]]],
    'levenshtein': ['amanaplanacanalpanama', 'docnoteidissentafastneverpreventsafatnessidietoncod'],
}
# This helper is source passed to Docker, never imported or called on the host.
GRAPH_CHECK_HELPER = '''
def _quix_check(case_source):
    namespace = globals().copy()
    exec(compile(case_source, '<quixbugs-case>', 'exec'), namespace)
    namespace['_quix_case']()
    return True
'''.lstrip()
HANOI_EXPECTED_TRANSFORM = 'testdata = [[inp, [tuple(x) for x in out]] for inp, out in testdata]'


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def dump(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def verify_source(root, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('repo') != 'jkoppel/QuixBugs' or manifest.get('revision') != REVISION:
        raise ValueError('Expected the predeclared pinned QuixBugs revision')
    for name, expected in manifest['files'].items():
        path = root / name
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe upstream path')
        raw = path.read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        if hashlib.sha256(raw).hexdigest() != expected['sha256'] or blob != expected['git_blob_sha']:
            raise ValueError('Pinned source file changed: ' + name)
    names = sorted(Path(name).stem[5:] for name in manifest['files']
                   if name.startswith('python_testcases/test_') and name.endswith('.py'))
    if len(names) != 40 or len(set(names)) != 40:
        raise ValueError('Pinned Python suite must contain exactly 40 algorithm tasks')
    return manifest, names


class BindCase(ast.NodeTransformer):
    """Replace parameter names with JSON literals in the upstream assertion AST."""
    def __init__(self, input_data, expected):
        self.bindings = {'input_data': ast.parse(repr(input_data), mode='eval').body,
                         'expected': ast.parse(repr(expected), mode='eval').body}

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.bindings:
            return copy.deepcopy(self.bindings[node.id])
        return node


def _same_ast(left, right):
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def json_pipeline_transform(name, tree):
    """Recognize every top-level operation instead of discarding preprocessing.

    The pinned suite has one JSON loader per task. Hanoi alone then converts
    each expected movement pair from a list to a tuple. This is implemented as
    an explicit host-side data transformation, never by executing upstream AST.
    """
    load = ast.parse(f'testdata = load_json_testcases({name}.__name__)').body[0]
    transform = ast.parse(HANOI_EXPECTED_TRANSFORM).body[0]
    selector = ast.parse(f'if pytest.use_correct:\n    from correct_python_programs.{name} import {name}\n'
                         f'else:\n    from python_programs.{name} import {name}\n').body[0]
    loaded, transformed, test_defined = False, False, False
    for node in tree.body:
        if isinstance(node, ast.Import):
            if [(alias.name, alias.asname) for alias in node.names] != [('pytest', None)]:
                raise ValueError('Unrecognized parametrized test import')
        elif isinstance(node, ast.ImportFrom):
            if (node.module != 'load_testdata' or node.level != 0
                    or [(alias.name, alias.asname) for alias in node.names] != [('load_json_testcases', None)]):
                raise ValueError('Unrecognized parametrized test dependency')
        elif isinstance(node, ast.If):
            if not _same_ast(node, selector):
                raise ValueError('Unrecognized parametrized test import selector')
        elif isinstance(node, ast.FunctionDef):
            test_defined = True
            continue
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        elif _same_ast(node, load) and not loaded and not test_defined:
            loaded = True
        elif name == 'hanoi' and loaded and not transformed and not test_defined and _same_ast(node, transform):
            transformed = True
        else:
            raise ValueError('Unrecognized top-level JSON test-data pipeline: ' + ast.unparse(node))
    if not loaded or transformed != (name == 'hanoi'):
        raise ValueError('Missing declared JSON loader or Hanoi expected-tuple transformation')
    return 'hanoi_expected_movement_tuples' if transformed else 'identity'


def validate_json_test_body(name, function):
    """Only the final assertion and the two reviewed upstream skip guards occur."""
    expected = ast.parse("@pytest.mark.parametrize('input_data,expected', testdata)\n"
                         f'def test_{name}(input_data, expected): pass\n').body[0]
    if (function.name != expected.name or not _same_ast(function.args, expected.args)
            or len(function.decorator_list) != 1
            or not _same_ast(function.decorator_list[0], expected.decorator_list[0])):
        raise ValueError('Unrecognized parametrization or test signature')
    for node in function.body:
        if isinstance(node, ast.Assert):
            continue
        if name not in UPSTREAM_SKIP_INPUTS or not isinstance(node, ast.If) or node.orelse:
            raise ValueError('Unrecognized parametrized test-body preprocessing')
        condition = f'input_data == {UPSTREAM_SKIP_INPUTS[name]!r}'
        if name == 'knapsack':
            condition = 'not pytest.run_slow and ' + condition
        if not _same_ast(node.test, ast.parse(condition, mode='eval').body) or len(node.body) != 1:
            raise ValueError('Unrecognized upstream skip condition')
        statement = node.body[0]
        if (not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call)
                or ast.unparse(statement.value.func) != 'pytest.skip' or statement.value.keywords
                or len(statement.value.args) != 1 or not isinstance(statement.value.args[0], ast.Constant)
                or not isinstance(statement.value.args[0].value, str)):
            raise ValueError('Upstream skip guard contains unrecognized operations')


def json_case_tests(name, test_source, json_source):
    tree = ast.parse(test_source)
    expected_transform = json_pipeline_transform(name, tree)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1:
        raise ValueError('Unexpected parametrized test structure')
    function = functions[0]
    validate_json_test_body(name, function)
    assertions = [node for node in function.body if isinstance(node, ast.Assert)]
    if len(assertions) != 1:
        raise ValueError('Expected one final parametrized assertion')
    rows = [json.loads(line) for line in json_source.splitlines() if line.strip()]
    tests, cases, skipped = [], [], []
    for index, (input_data, expected) in enumerate(rows):
        if name in UPSTREAM_SKIP_INPUTS and input_data == UPSTREAM_SKIP_INPUTS[name]:
            skipped.append({'upstream_index': index,
                            'reason': 'Upstream pytest skip under run_slow=False (knapsack) or unconditional skip (levenshtein)'})
            continue
        if expected_transform == 'hanoi_expected_movement_tuples':
            if not isinstance(expected, list) or any(not isinstance(move, list) for move in expected):
                raise ValueError('Hanoi expected moves must be a JSON list of lists')
            expected = [tuple(move) for move in expected]
        assertion = copy.deepcopy(assertions[0])
        if name == 'sqrt':
            # pytest.approx(expected, abs=epsilon) with rel omitted considers only
            # the explicit absolute tolerance. Inputs here are finite scalars.
            expected_shape = 'sqrt(*input_data) == pytest.approx(expected, abs=input_data[-1])'
            if ast.unparse(assertion.test) != expected_shape:
                raise ValueError('Pinned sqrt comparator differs from reviewed AST')
            assertion.test = ast.parse('abs(sqrt(*input_data) - expected) <= input_data[-1]', mode='eval').body
        assertion = BindCase(input_data, expected).visit(assertion)
        ast.fix_missing_locations(assertion)
        test = ast.unparse(assertion)
        if 'pytest' in {node.id for node in ast.walk(assertion) if isinstance(node, ast.Name)}:
            raise ValueError('Unconverted pytest dependency')
        ast.parse(test)
        tests.append(test)
        cases.append({'kind': 'json_parametrized_assertion', 'upstream_index': index,
                      'source_test_function': function.name, 'expected_data_transform': expected_transform,
                      'assertion_sha256': text_sha256(test)})
    if name in UPSTREAM_SKIP_INPUTS and len(skipped) != 1:
        raise ValueError('Expected exactly one upstream slow-case skip for ' + name)
    return tests, cases, skipped, ''


def graph_case_tests(test_source, node_source):
    tree = ast.parse(test_source)
    fixtures, functions = [], []
    needs_node = False
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name != 'pytest' for alias in node.names):
                raise ValueError('Unexpected graph test import')
        elif isinstance(node, ast.ImportFrom):
            if node.module != 'node' or [(alias.name, alias.asname) for alias in node.names] != [('Node', None)]:
                raise ValueError('Unexpected graph test dependency')
            needs_node = True
        elif isinstance(node, ast.If):
            if ast.unparse(node.test) != 'pytest.use_correct':
                raise ValueError('Unexpected conditional graph fixture')
            # Both arms only select the candidate import. Never load either arm.
            if any(not isinstance(child, ast.ImportFrom) for child in node.body + node.orelse):
                raise ValueError('Unexpected graph import-selection body')
        elif isinstance(node, ast.FunctionDef):
            if node.args.args or node.args.posonlyargs or node.args.kwonlyargs or node.decorator_list:
                raise ValueError('Unexpected graph test function signature')
            if not any(isinstance(child, ast.Assert) for child in ast.walk(node)):
                raise ValueError('Graph test contains no assertion')
            functions.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
            fixtures.append(node)
        else:
            raise ValueError('Unsupported graph fixture statement: ' + type(node).__name__)
    if not functions:
        raise ValueError('No graph test functions')
    setup = (node_source + '\n' if needs_node else '') + GRAPH_CHECK_HELPER
    tests, cases = [], []
    for function in functions:
        wrapper = copy.deepcopy(function)
        wrapper.name = '_quix_case'
        module = ast.Module(body=copy.deepcopy(fixtures) + [wrapper], type_ignores=[])
        ast.fix_missing_locations(module)
        # The complete first failing case, including its fixture and all its
        # assertions, is visible as this one assertion's literal string argument.
        source = ast.unparse(module)
        test = 'assert _quix_check(' + repr(source) + ')'
        tests.append(test)
        cases.append({'kind': 'isolated_upstream_graph_function', 'source_test_function': function.name,
                      'assertion_sha256': text_sha256(test)})
    return tests, cases, [], setup


def instruction_from_bug(name, buggy_code, graph_case=False):
    tree = ast.parse(buggy_code)
    descriptions = [node.value.value for node in tree.body
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)]
    instruction = 'Repair the Python ' + name + ' algorithm while preserving its interface.'
    if descriptions:
        instruction += '\n\nUpstream algorithm specification:\n' + max(descriptions, key=len).strip()
    if graph_case:
        instruction += ('\n\nTest harness: _quix_check(source) executes the shown case source in a fresh '
                        'namespace containing the candidate functions and Node, calls _quix_case(), '
                        'and returns True only if execution and all assertions succeed. '
                        'Node(value=None, successor=None, successors=[], predecessors=[], '
                        'incoming_nodes=[], outgoing_nodes=[]) stores these six attributes. '
                        'Only the shown failing case is public.')
    return instruction


def make_task(root, name, source_manifest, training_gold):
    paths = {'buggy': f'python_programs/{name}.py', 'reference': f'correct_python_programs/{name}.py',
             'tests': f'python_testcases/test_{name}.py'}
    for path in paths.values():
        if path not in source_manifest['files']:
            raise ValueError('Missing pinned task file: ' + path)
    buggy, reference, test_source = ((root / paths[key]).read_bytes().decode('utf-8') for key in ('buggy', 'reference', 'tests'))
    ast.parse(buggy)
    ast.parse(reference)
    json_path = f'json_testcases/{name}.json'
    is_graph = json_path not in source_manifest['files']
    if is_graph:
        tests, cases, skipped, setup = graph_case_tests(test_source, (root / 'python_testcases/node.py').read_bytes().decode('utf-8'))
        paths['node'] = 'python_testcases/node.py'
    else:
        paths['json'] = json_path
        tests, cases, skipped, setup = json_case_tests(name, test_source, (root / json_path).read_bytes().decode('utf-8'))
    nearest = []
    query = code_shingles(reference)
    for task_id, target in sorted(training_gold.items()):
        other = code_shingles(target)
        union = query | other
        similarity = len(query & other) / len(union) if union else float(query == other)
        if similarity >= .85:
            nearest.append({'training_task_id': task_id, 'normalized_token_trigram_jaccard': similarity})
    return {'task_id': 'quixbugs/' + name,
            'group_id': fingerprint({'benchmark': 'quixbugs', 'algorithm': name}),
            'instruction': instruction_from_bug(name, buggy, is_graph),
            'reference_code': reference, 'mutation': {'code': buggy, 'kind': 'upstream_QuixBugs_bug',
                                                      'mutation_id': text_sha256(buggy)},
            'source_tests': tests, 'extra_tests': [], 'test_setup_code': setup,
            'source_files': {key: {'path': path, **source_manifest['files'][path]} for key, path in paths.items()},
            'source_record_hash': fingerprint({path: source_manifest['files'][path] for path in paths.values()}),
            'test_cases': cases, 'upstream_skipped_cases': skipped,
            'training_near_duplicates': nearest, 'novel_by_declared_shingle_filter': not nearest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path('data/external/quixbugs'))
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--source-training-file', type=Path, default=Path('data/mbpp_source/train.jsonl'))
    parser.add_argument('--actual-training-file', type=Path, default=Path('data/sft_curated_v2/train.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('data/quixbugs_eval_v1'))
    parser.add_argument('--report', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--static-only', action='store_true', help='Inspect conversion without Docker; no evaluation dataset is frozen')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be between 1 and 8')
    source_manifest_path = args.source_manifest or args.source_dir / 'source_manifest.json'
    source_manifest, names = verify_source(args.source_dir, source_manifest_path)
    actual_training = read_rows(args.actual_training_file)
    training_gold = {}
    for row in actual_training:
        if row['task_id'] in training_gold and training_gold[row['task_id']] != row['completion']:
            raise ValueError('Inconsistent gold for one actual training task')
        training_gold[row['task_id']] = row['completion']
    tasks = [make_task(args.source_dir, name, source_manifest, training_gold) for name in names]
    assert_disjoint(tasks, read_rows(args.source_training_file))
    if args.static_only:
        print(json.dumps({'task_count': len(tasks), 'retained_case_count': sum(len(t['source_tests']) for t in tasks),
                          'skipped_cases': {t['task_id']: t['upstream_skipped_cases'] for t in tasks if t['upstream_skipped_cases']},
                          'near_duplicate_tasks': [t['task_id'] for t in tasks if t['training_near_duplicates']],
                          'execution': 'not run; no frozen dataset produced'}, indent=2))
        return
    execution = load_execution_config()
    protocol = {'revision': REVISION, 'source_manifest_sha256': file_sha256(source_manifest_path),
                'source_training_sha256': file_sha256(args.source_training_file),
                'actual_training_sha256': file_sha256(args.actual_training_file),
                'actual_training_task_count': len(training_gold), 'execution': execution,
                'task_preparation_sha256': fingerprint(tasks),
                'eligibility': 'all retained reference cases pass individually and together under the evaluator budget; at least one buggy case fails',
                'public_check': 'first nonpassing retained upstream case in upstream order, including resource-limit/runtime failures',
                'json_pipeline_policy': 'AST allowlist of JSON loader plus Hanoi expected movement tuples; reject all unrecognized module or test-body preprocessing',
                'skip_policy': UPSTREAM_SKIP_INPUTS,
                'near_duplicate_filter': 'reference-code identifier-normalized token trigram Jaccard >= 0.85 vs actual SFT gold; retain and flag',
                'implementation_sha256': {name: file_sha256(name) for name in
                                          ('scripts/build_quixbugs_eval.py', 'codealign/data.py', 'codealign/runner.py',
                                           'codealign/repair_request.py', 'codealign/evaluation.py')}}
    sha = fingerprint(protocol)
    expected = {'sha256': sha, 'protocol': protocol}
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError('Output is nonempty; use --resume or choose a new directory')
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = args.output / 'protocol.json'
    if frozen.exists():
        if json.loads(frozen.read_text()) != expected:
            raise ValueError('Builder protocol changed; refusing cached eligibility')
    else:
        dump(frozen, expected)
    cache = args.output / 'checks'
    cache.mkdir(exist_ok=True)

    def check(task, role, index, code):
        case_label = 'combined' if index is None else f'{index:03d}'
        tests = task['source_tests'] if index is None else [task['source_tests'][index]]
        path = cache / (task['task_id'].split('/')[-1] + f'-{role}-{case_label}.json')
        request = {'protocol_sha256': sha, 'code_sha256': text_sha256(code),
                   'tests_sha256': fingerprint(tests),
                   'setup_sha256': text_sha256(task['test_setup_code'])}
        request_sha = fingerprint(request)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['request_sha256'] != request_sha or saved['result_sha256'] != fingerprint(saved['result']):
                raise ValueError('Cached execution changed: ' + str(path))
            return saved['result']
        result = run_code(code, tests, task['test_setup_code'], execution)
        dump(path, {'request_sha256': request_sha, 'result_sha256': fingerprint(result), 'result': result})
        return result

    def audit(task):
        reference, buggy = [], []
        for index in range(len(task['source_tests'])):
            reference.append(check(task, 'reference', index, task['reference_code']))
            buggy.append(check(task, 'buggy', index, task['mutation']['code']))
        reference_combined = check(task, 'reference', None, task['reference_code'])
        buggy_combined = check(task, 'buggy', None, task['mutation']['code'])
        failed_references = [i for i, result in enumerate(reference) if result['status'] != 'pass']
        failed_buggy = [i for i, result in enumerate(buggy) if result['status'] != 'pass']
        outcome = ('excluded_reference_failed_retained_checks' if failed_references else
                   'excluded_reference_failed_combined_budget' if reference_combined['status'] != 'pass' else
                   'excluded_bug_not_detected' if not failed_buggy else 'eligible')
        example = None
        if outcome == 'eligible':
            example = {**task, 'public_test_index': failed_buggy[0]}
            example['prompt'] = repair_prompt({'instruction': task['instruction'], 'buggy_code': task['mutation']['code'],
                                                'public_test': task['source_tests'][failed_buggy[0]]})
        result = {'task_id': task['task_id'], 'protocol_sha256': sha, 'outcome': outcome,
                  'reference_cases': reference, 'buggy_cases': buggy,
                  'reference_combined_check': reference_combined, 'buggy_combined_check': buggy_combined,
                  'failed_reference_indices': failed_references, 'failed_buggy_indices': failed_buggy,
                  'upstream_skipped_cases': task['upstream_skipped_cases'],
                  'training_near_duplicates': task['training_near_duplicates'],
                  'source_files': task['source_files'], 'test_cases': task['test_cases'], 'example': example}
        print(task['task_id'] + ': ' + outcome + f' ({len(failed_buggy)}/{len(buggy)} buggy checks fail)', flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        audited = list(pool.map(audit, tasks))
    examples = [record['example'] for record in audited if record['example'] is not None]
    if not examples:
        raise ValueError('No eligible tasks; do not run models')
    assert_disjoint(examples, read_rows(args.source_training_file))
    for name, rows in (('valid.jsonl', examples), ('execution_audit.jsonl', audited)):
        contents = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
        (args.output / name).write_text(contents)
    limitations = [
        'External source benchmark, not proof of pretraining decontamination; these public algorithms may be memorized.',
        'Eligibility and public-check selection use reference/bug checks only, before model outputs; no failed-model replacements.',
        'Task pass rate uses this converted retained upstream suite, not a full official pytest score; two upstream slow cases are skipped.',
        'Graph fixture globals reset for each upstream test function; its assertions and ordering within that function are retained.',
        'The complete first failing graph case appears in one public assertion string; other case bodies are hidden from model input.',
        'Near-duplicate filtering is a heuristic vs actual SFT gold, not a semantic independence guarantee.',
        'No additional independently authored checks are included; test-suite passing does not establish complete correctness.',
    ]
    manifest = {'schema_version': 1, 'purpose': 'predeclared independent external repair confirmation; no training or model-based task selection',
                'source': {'repo': 'jkoppel/QuixBugs', 'revision': REVISION, 'license': 'MIT',
                           'license_sha256': source_manifest['files']['LICENSE']['sha256'],
                           'source_url': 'https://github.com/jkoppel/QuixBugs/tree/' + REVISION,
                           'attribution': 'Copyright 2017-2019 James Koppel'},
                'builder_protocol_sha256': sha, 'source_manifest_sha256': file_sha256(source_manifest_path),
                'source_training_sha256': protocol['source_training_sha256'],
                'actual_training_sha256': protocol['actual_training_sha256'],
                'file_sha256': {name: file_sha256(args.output / name) for name in ('valid.jsonl', 'execution_audit.jsonl')},
                'candidate_count': 40, 'task_count': len(examples),
                'group_count': len({row['group_id'] for row in examples}),
                'task_ids': [row['task_id'] for row in examples],
                'novel_subset_task_ids': [row['task_id'] for row in examples if row['novel_by_declared_shingle_filter']],
                'outcome_counts': dict(Counter(row['outcome'] for row in audited)),
                'excluded_tasks': {row['task_id']: {'outcome': row['outcome'], 'failed_reference_indices': row['failed_reference_indices'],
                                                  'reference_combined_status': row['reference_combined_check']['status']}
                                   for row in audited if row['outcome'] != 'eligible'},
                'source_tests_per_task': [len(row['source_tests']) for row in examples],
                'extra_tests_per_task': [0] * len(examples), 'source_training_task_overlap': 0,
                'source_training_group_overlap': 0, 'execution': execution,
                'upstream_skipped_cases': {row['task_id']: row['upstream_skipped_cases'] for row in tasks if row['upstream_skipped_cases']},
                'limitations': limitations}
    dump(args.output / 'manifest.json', manifest)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        # Publication copy contains validation outcomes and provenance, never the
        # complete held-out modules or hidden assertion bodies.
        dump(args.report, {'manifest': manifest, 'audits': [{key: value for key, value in row.items() if key != 'example'}
                                                          for row in audited]})
    print(json.dumps({'eligible': len(examples), 'outcomes': manifest['outcome_counts'],
                      'novel_subset': len(manifest['novel_subset_task_ids']), 'dataset_sha256': manifest['file_sha256']['valid.jsonl']}, indent=2))


if __name__ == '__main__':
    main()
