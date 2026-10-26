"""Conservative static import diagnostics. Candidate programs are never executed."""

import ast


def import_bindings(code):
    bindings = {}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bindings[alias.asname or alias.name.split('.')[0]] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = '.' * node.level + (node.module or '')
            for alias in node.names:
                if alias.name != '*':
                    bindings[alias.asname or alias.name] = module + '.' + alias.name
    return bindings


def used_import_bindings(code):
    names = {node.id for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return sorted(names & import_bindings(code).keys())


def missing_import_candidates(source_code, candidate_code):
    """Find source-import names loaded without any syntactic binding.

    Scope-insensitive and intentionally conservative: bindings anywhere can
    suppress a flag, star/dynamic imports are not resolved, and source imports
    unused by a rewritten solution are not required. Use runtime NameError
    evidence to confirm actual failures; absence of flags proves nothing.
    """
    tree = ast.parse(candidate_code)
    loaded, bound = set(), set(import_bindings(candidate_code))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loaded if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return sorted(import_bindings(source_code).keys() & loaded - bound)


def output_style(text):
    return 'fenced' if text.lstrip().startswith('```') else 'raw_or_other'
