"""Locate a single synthetic AST edit without executing either module."""

import ast
import io
import tokenize


OPERATORS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.FloorDiv: '//', ast.Mod: '%',
             ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=', ast.Eq: '==', ast.NotEq: '!='}


def char_offset(code, line, column, byte_column=False):
    lines = code.splitlines(keepends=True)
    if not 1 <= line <= len(lines):
        raise ValueError('Invalid source line')
    prefix = lines[line - 1].encode()[:column].decode() if byte_column else lines[line - 1][:column]
    return sum(len(value) for value in lines[:line - 1]) + len(prefix)


def node_span(code, node):
    return (char_offset(code, node.lineno, node.col_offset, True),
            char_offset(code, node.end_lineno, node.end_col_offset, True))


def edit_spans(correct, buggy):
    """Return the correct-code span of one integer or operator mutation.

    AST comparison ignores indentation, comments and redundant parentheses.
    Unsupported or multiple structural edits are rejected rather than guessed.
    """
    left, right = ast.parse(correct), ast.parse(buggy)
    edits = []

    def visit(a, b, parent=None, field=None, index=None):
        if type(a) is not type(b):
            if type(a) not in OPERATORS or type(b) not in OPERATORS:
                raise ValueError('Unsupported structural edit')
            if isinstance(parent, ast.BinOp) and field == 'op':
                low, high = node_span(correct, parent.left)[1], node_span(correct, parent.right)[0]
            elif isinstance(parent, ast.Compare) and field == 'ops':
                before = parent.left if index == 0 else parent.comparators[index - 1]
                low, high = node_span(correct, before)[1], node_span(correct, parent.comparators[index])[0]
            else:
                raise ValueError('Operator has no supported parent')
            matches = []
            for token in tokenize.generate_tokens(io.StringIO(correct).readline):
                start = char_offset(correct, *token.start) if token.start[0] <= len(correct.splitlines()) else len(correct)
                end = char_offset(correct, *token.end) if token.end[0] <= len(correct.splitlines()) else len(correct)
                if token.type == tokenize.OP and token.string == OPERATORS[type(a)] and low <= start < end <= high:
                    matches.append((start, end))
            if len(matches) != 1:
                raise ValueError('Ambiguous operator span')
            edits.append(matches[0])
            return
        if isinstance(a, ast.Constant):
            if a.value != b.value:
                if type(a.value) is not int or type(b.value) is not int:
                    raise ValueError('Only integer constant edits are supported')
                edits.append(node_span(correct, a))
            return
        if isinstance(a, ast.AST):
            for key, value in ast.iter_fields(a):
                visit(value, getattr(b, key), a, key)
        elif isinstance(a, list):
            if len(a) != len(b):
                raise ValueError('AST sequence lengths differ')
            for i, (one, two) in enumerate(zip(a, b)):
                visit(one, two, parent, field, i)
        elif a != b:
            raise ValueError('Unsupported scalar edit')

    visit(left, right)
    if len(edits) != 1:
        raise ValueError(f'Expected one structural edit, found {len(edits)}')
    return edits


def focus_mask(tokenizer, prompt, correct, buggy, encoded, completion_prefix='', completion_suffix=''):
    """Align semantic edit spans to the exact chat-template token positions."""
    full_text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt},
                    {'role': 'assistant', 'content': completion_prefix + correct + completion_suffix}], tokenize=False)
    prefix_text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                tokenize=False, add_generation_prompt=True)
    body_start = len(prefix_text) + len(completion_prefix)
    if full_text[:len(prefix_text)] != prefix_text or full_text[body_start:body_start + len(correct)] != correct:
        raise ValueError('Chat template does not preserve the source text')
    raw = getattr(tokenizer, '_tokenizer', tokenizer)
    tokens = raw(full_text, add_special_tokens=False, return_offsets_mapping=True)
    if list(tokens['input_ids']) != encoded['tokens']:
        raise ValueError('Offset tokenization differs from the actual training sequence')
    spans = [(body_start + start, body_start + end) for start, end in edit_spans(correct, buggy)]
    selected = [int(any(start < high and end > low for low, high in spans))
                for start, end in tokens['offset_mapping']][1:]
    if not any(selected) or any(on and not allowed for on, allowed in zip(selected, encoded['mask'])):
        raise ValueError('Repair-token mask is empty or overlaps the prompt')
    return selected
