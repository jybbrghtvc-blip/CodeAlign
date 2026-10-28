"""Build and apply one exact, verifiable source edit without executing Python.

The model receives no gold edit location. Its response must select a unique old
substring itself. The interface guard compares declarations visible at module
or class scope; it is not a proof of behavioral equivalence or a sandbox.
"""

import ast
import difflib
import json


MAX_CODE_CHARACTERS = 100_000
MAX_RESPONSE_CHARACTERS = 1_000_000


def edit_prompt(instruction, buggy_code, public_test):
    """Construct inference input from the three public task fields only."""
    for name, value, maximum in (("instruction", instruction, 10_000),
                                 ("buggy_code", buggy_code, MAX_CODE_CHARACTERS),
                                 ("public_test", public_test, MAX_CODE_CHARACTERS)):
        if not isinstance(value, str) or not value.strip() or len(value) > maximum:
            raise ValueError('Invalid public task field: ' + name)
    ast.parse(buggy_code)
    check = ast.parse(public_test)
    if len(check.body) != 1 or not isinstance(check.body[0], ast.Assert):
        raise ValueError('Public failing check must be one assertion')
    return (f'Task: {instruction}\n\nBuggy Python module:\n```python\n{buggy_code}\n```\n\n'
            f'Known failing check:\n```python\n{public_test}\n```\n\n'
            'Repair the bug with one exact source replacement. Return only a JSON object '
            'with exactly two string fields: "old" and "new". '
            'The nonempty "old" string must occur exactly once in the buggy module; '
            'include surrounding source context when needed. "new" replaces that exact '
            'substring once. Preserve indentation, all function and class interfaces, '
            'and unrelated code. Do not return the full module or an explanation.')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _validate_edit(edit):
    if not isinstance(edit, dict) or set(edit) != {'old', 'new'}:
        raise ValueError('An edit must have exactly old and new fields')
    if any(not isinstance(edit[name], str) or len(edit[name]) > MAX_CODE_CHARACTERS
           for name in ('old', 'new')):
        raise ValueError('Edit fields must be bounded strings')
    if not edit['old']:
        raise ValueError('The old substring must be nonempty')
    if edit['old'] == edit['new']:
        raise ValueError('A no-op is not a repair')
    return {'old': edit['old'], 'new': edit['new']}


def parse_edit(response):
    """Accept whole JSON or one whole-response JSON/unlabelled fenced block."""
    if not isinstance(response, str) or not response.strip() or len(response) > MAX_RESPONSE_CHARACTERS:
        raise ValueError('Edit response must be a bounded nonempty string')
    value = response.strip()
    if value.startswith('```'):
        lines = value.splitlines()
        if len(lines) < 3 or lines[0] not in ('```', '```json') or lines[-1] != '```':
            raise ValueError('Malformed or unsupported response fence')
        value = '\n'.join(lines[1:-1])
    try:
        edit = json.loads(value, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise ValueError('Response is not one complete JSON object') from exc
    return _validate_edit(edit)


def format_edit(edit):
    """Use a deterministic JSON target, preserving Unicode and source strings."""
    return json.dumps(_validate_edit(edit), ensure_ascii=False)


def _argument_signature(arguments):
    return (tuple(arg.arg for arg in arguments.posonlyargs),
            tuple(arg.arg for arg in arguments.args),
            arguments.vararg.arg if arguments.vararg else None,
            tuple(arg.arg for arg in arguments.kwonlyargs),
            arguments.kwarg.arg if arguments.kwarg else None)


def interface_signature(code):
    """Describe module/class declarations, excluding implementation-local helpers.

    Argument names and kinds and sync/async status are protected. Default values,
    annotations, decorators, class bases, and function bodies are not compared.
    Conditional declarations are included, and class scopes are kept distinct.
    This intentionally conservative API guard also protects underscore names.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        raise ValueError('Module does not parse as Python source') from exc
    declarations = []

    def visit(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            declarations.append((scope + (node.name,), type(node).__name__, _argument_signature(node.args)))
            # Local functions/classes are implementation details of this function.
            return
        if isinstance(node, ast.ClassDef):
            nested_scope = scope + (node.name,)
            declarations.append((nested_scope, 'ClassDef', ()))
            for child in node.body:
                visit(child, nested_scope)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return tuple(sorted(declarations, key=repr))


def validate_interface(buggy_code, fixed_code):
    """Apply the same static declaration guard to edits and full-module output."""
    for name, value in (('buggy', buggy_code), ('fixed', fixed_code)):
        if not isinstance(value, str) or len(value) > MAX_CODE_CHARACTERS:
            raise ValueError(name + ' module must be a bounded string')
    if interface_signature(buggy_code) != interface_signature(fixed_code):
        raise ValueError('Repair changes a module or class declaration interface')


def _unique_position(source, old):
    first = source.find(old)
    if first < 0:
        raise ValueError('Old substring does not occur in the buggy module')
    # Starting at first + 1 detects overlapping occurrences (e.g. aa in aaa).
    if source.find(old, first + 1) >= 0:
        raise ValueError('Old substring is ambiguous in the buggy module')
    return first


def apply_edit(buggy_code, edit):
    """Apply a single strict edit and reject syntax/interface changes; never exec."""
    if not isinstance(buggy_code, str) or not buggy_code.strip() or len(buggy_code) > MAX_CODE_CHARACTERS:
        raise ValueError('Buggy module must be a bounded nonempty string')
    edit = parse_edit(edit) if isinstance(edit, str) else _validate_edit(edit)
    position = _unique_position(buggy_code, edit['old'])
    candidate = buggy_code[:position] + edit['new'] + buggy_code[position + len(edit['old']):]
    if len(candidate) > MAX_CODE_CHARACTERS:
        raise ValueError('Edited module exceeds the source budget')
    validate_interface(buggy_code, candidate)
    return candidate


def build_edit(buggy_code, fixed_code):
    """Build one line-aligned gold replacement, expanding until old is unique.

    All changed line ranges are covered by one contiguous span. This preserves
    the exact supplied target, including comments and final-newline differences.
    Gold code is used only to construct training labels, never by apply_edit.
    """
    if not isinstance(buggy_code, str) or not buggy_code.strip() or len(buggy_code) > MAX_CODE_CHARACTERS:
        raise ValueError('Buggy module must be a bounded nonempty string')
    if not isinstance(fixed_code, str) or len(fixed_code) > MAX_CODE_CHARACTERS:
        raise ValueError('Fixed module must be a bounded string')
    ast.parse(buggy_code)
    ast.parse(fixed_code)
    if buggy_code == fixed_code:
        raise ValueError('Gold target is unchanged')
    before, after = buggy_code.splitlines(keepends=True), fixed_code.splitlines(keepends=True)
    changes = [op for op in difflib.SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes()
               if op[0] != 'equal']
    left, right = changes[0][1], changes[-1][2]
    target_left, target_right = changes[0][3], changes[-1][4]

    def expand_left():
        nonlocal left, target_left
        left -= 1
        target_left -= 1

    def expand_right():
        nonlocal right, target_right
        right += 1
        target_right += 1

    while True:
        old = ''.join(before[left:right])
        if old and buggy_code.find(old, buggy_code.find(old) + 1) < 0:
            break
        # Deterministic nearest context: left first, then right each round.
        if left > 0:
            expand_left()
            old = ''.join(before[left:right])
            if old and buggy_code.find(old, buggy_code.find(old) + 1) < 0:
                break
        if right < len(before):
            expand_right()
        elif left == 0:
            raise ValueError('Could not construct a unique nonempty old span')
    edit = {'old': ''.join(before[left:right]), 'new': ''.join(after[target_left:target_right])}
    if apply_edit(buggy_code, edit) != fixed_code:
        raise ValueError('Gold edit does not reconstruct the exact target')
    return edit
