"""Generate deterministic API/control-flow mutants without executing source.

These are candidate defects, not validated training examples. The caller must
reject runtime/resource errors and require an assertion-detected behavioral
change in the isolated runner. The historical arithmetic mutator is unchanged.
"""

import ast
import copy
import hashlib


BUILTIN_SWAPS = {
    'any': ('all',), 'all': ('any',),
    'min': ('max',), 'max': ('min',),
    'sorted': ('list',), 'set': ('list',), 'tuple': ('list',),
    'list': ('sorted', 'set', 'tuple'),
}
METHOD_SWAPS = {
    'startswith': 'endswith', 'endswith': 'startswith',
    'lower': 'upper', 'upper': 'lower',
    'lstrip': 'rstrip', 'rstrip': 'lstrip',
    'append': 'extend', 'extend': 'append',
}
SEPARATOR_METHODS = {'split', 'rsplit', 'join', 'replace', 'strip', 'lstrip', 'rstrip'}
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _body_nodes(node, path=()):
    """Visit executable bodies, excluding declaration signatures/annotations."""
    yield path, node
    for field, value in ast.iter_fields(node):
        if isinstance(node, FUNCTION_NODES + (ast.ClassDef, ast.Lambda)) and field != 'body':
            continue
        if isinstance(node, (ast.arg, ast.arguments)) or field in ('annotation', 'type_comment'):
            continue
        if isinstance(value, ast.AST):
            yield from _body_nodes(value, path + ((field, None),))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                if isinstance(child, ast.AST):
                    yield from _body_nodes(child, path + ((field, index),))


def _bound_names(tree):
    """Conservatively avoid treating a possibly shadowed name as a builtin.

    Any binding anywhere in the module suppresses that name's builtin swap.
    This deliberately loses some opportunities rather than guessing scopes.
    """
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, FUNCTION_NODES + (ast.ClassDef,)):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split('.')[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
    return names


def _actions(tree):
    """Yield one target field change; replacement values never share AST nodes."""
    bound = _bound_names(tree)
    for path, node in _body_nodes(tree):
        if isinstance(node, ast.BoolOp):
            replacement = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            yield path, 'op', replacement, f'{type(node.op).__name__}_to_{type(replacement).__name__}', node
        elif isinstance(node, ast.Constant) and type(node.value) is bool:
            yield path, 'value', not node.value, 'boolean_invert', node
        elif isinstance(node, (ast.If, ast.While)):
            if isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not):
                yield path, 'test', node.test.operand, 'condition_remove_not', node.test
            else:
                yield path, 'test', ast.UnaryOp(op=ast.Not(), operand=node.test), 'condition_add_not', node.test
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in bound:
                for new_name in BUILTIN_SWAPS.get(node.func.id, ()):
                    replacement = ast.Name(id=new_name, ctx=ast.Load())
                    yield path, 'func', replacement, f'builtin_{node.func.id}_to_{new_name}', node.func
            if not isinstance(node.func, ast.Attribute):
                continue
            method = node.func.attr
            if method in METHOD_SWAPS:
                replacement = copy.deepcopy(node.func)
                replacement.attr = METHOD_SWAPS[method]
                yield path, 'func', replacement, f'method_{method}_to_{replacement.attr}', node.func
            if method not in SEPARATOR_METHODS:
                continue
            positions = [(path + (('args', index),), arg) for index, arg in enumerate(node.args)]
            positions += [(path + (('keywords', index), ('value', None)), keyword.value)
                          for index, keyword in enumerate(node.keywords) if keyword.arg in ('sep', 'old', 'new', 'chars')]
            # In ''.join(items), the separator is the receiver, not an argument.
            if method == 'join':
                positions.append((path + (('func', None), ('value', None)), node.func.value))
            for target_path, value in positions:
                if isinstance(value, ast.Constant) and type(value.value) is str and value.value in ('', ' '):
                    replacement = ' ' if value.value == '' else ''
                    yield target_path, 'value', replacement, 'separator_empty_to_space' if replacement else 'separator_space_to_empty', value


def generate_diverse_mutations(code: str, limit: int = 24):
    """Yield unique one-node API/control-flow variants in a stable order.

    No dataset/model code is imported or run. Argument names, defaults, type
    annotations, function/class names, decorators, and bases are never changed.
    AST unparse canonicalizes formatting; metadata identifies the edited source
    line, while mutation_id hashes the exact emitted canonical source string.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('limit must be a positive integer')
    if not isinstance(code, str) or not code.strip() or len(code) > 100_000:
        raise ValueError('code must be a bounded nonempty source string')
    original = ast.parse(code)
    seen = {ast.dump(original, include_attributes=False)}
    emitted = 0
    for path, field, replacement, kind, source_node in _actions(original):
        variant = copy.deepcopy(original)
        changed = variant
        for name, index in path:
            changed = getattr(changed, name)
            if index is not None:
                changed = changed[index]
        setattr(changed, field, copy.deepcopy(replacement))
        ast.fix_missing_locations(variant)
        tree_fingerprint = ast.dump(variant, include_attributes=False)
        if tree_fingerprint in seen:
            continue
        result = ast.unparse(variant)
        # Reparse the emitted artifact as a syntax/round-trip check, never exec.
        if ast.dump(ast.parse(result), include_attributes=False) != tree_fingerprint:
            raise ValueError('Mutation did not round-trip through source syntax')
        seen.add(tree_fingerprint)
        yield {'code': result, 'kind': kind, 'line': getattr(source_node, 'lineno', None),
               'mutation_id': hashlib.sha256(result.encode()).hexdigest()}
        emitted += 1
        if emitted >= limit:
            return
