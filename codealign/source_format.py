"""Optional source-layout normalization with an explicit AST preservation check."""

import ast


def normalize_source(source, mode='verbatim'):
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Source must be a nonempty string')
    if mode == 'verbatim':
        return source
    if mode != 'ast_unparse':
        raise ValueError('Unsupported source layout mode')
    before = ast.parse(source)
    normalized = ast.unparse(before)
    if ast.dump(ast.parse(normalized)) != ast.dump(before):
        raise ValueError('Layout normalization changed the AST')
    return normalized
