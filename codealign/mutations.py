"""Generate single-edit Python variants without executing them."""

import ast
import copy
import hashlib


SWAPS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
    ast.Div: ast.Mult, ast.FloorDiv: ast.Div, ast.Mod: ast.FloorDiv,
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
}


def generate_mutations(code: str, limit: int = 8):
    if limit < 1:
        raise ValueError('limit must be positive')
    original = ast.parse(code)
    seen = {ast.dump(original, include_attributes=False)}
    emitted = 0
    for index, node in enumerate(ast.walk(original)):
        field, replacement, kind = None, None, None
        if isinstance(node, ast.BinOp) and type(node.op) in SWAPS:
            field, replacement = 'op', SWAPS[type(node.op)]()
            kind = f'{type(node.op).__name__}_to_{type(replacement).__name__}'
        elif isinstance(node, ast.Compare) and type(node.ops[0]) in SWAPS:
            field, replacement = 'ops', [SWAPS[type(node.ops[0])](), *node.ops[1:]]
            kind = f'{type(node.ops[0]).__name__}_to_{type(replacement[0]).__name__}'
        elif isinstance(node, ast.Constant) and type(node.value) is int and -10 <= node.value <= 10:
            field, replacement, kind = 'value', node.value + 1, 'integer_plus_one'
        if field is None:
            continue
        variant = copy.deepcopy(original)
        changed = list(ast.walk(variant))[index]
        setattr(changed, field, copy.deepcopy(replacement))
        ast.fix_missing_locations(variant)
        fingerprint = ast.dump(variant, include_attributes=False)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        result = ast.unparse(variant)
        yield {'code': result, 'kind': kind, 'line': getattr(node, 'lineno', None),
               'mutation_id': hashlib.sha256(result.encode()).hexdigest()}
        emitted += 1
        if emitted >= limit:
            return
