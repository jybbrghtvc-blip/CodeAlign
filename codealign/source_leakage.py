"""Detect copied reference implementations in task instructions using AST only."""
import ast
import copy
import re
import textwrap


class WithoutDocumentation(ast.NodeTransformer):
    def clean(self,node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body=node.body[1:]
        return node
    visit_Module=clean
    visit_FunctionDef=clean
    visit_AsyncFunctionDef=clean
    visit_ClassDef=clean


def signature(tree):
    return ast.dump(WithoutDocumentation().visit(copy.deepcopy(tree)),include_attributes=False)


def snippets(question):
    # Language labels do not establish validity; AST parsing below does.
    found=[match.group(1) for match in re.finditer(r'```[^\n]*\n(.*?)```',question,re.DOTALL)]
    lines=question.expandtabs(4).splitlines()
    for i,line in enumerate(lines):
        if not re.match(r'^\s*(?:async\s+)?def\s+\w+\s*\(',line):continue
        indent=len(line)-len(line.lstrip());end=i+1
        while end<len(lines):
            other=lines[end]
            if other.strip() and len(other)-len(other.lstrip())<=indent:break
            end+=1
        found.append(textwrap.dedent('\n'.join(lines[i:end])))
    return list(dict.fromkeys(found))


def reference_leaks(question,reference):
    """Conservative exact AST/body-copy evidence, not semantic-equivalence proof.

    Preserve function names. Ignore docstrings and formatting, and allow a
    copied implementation's type annotations to differ by comparing its body.
    Mere API stubs, example calls and unrelated functions are not body matches.
    """
    target=WithoutDocumentation().visit(ast.parse(reference))
    module_sig=signature(target)
    functions={}
    for node in ast.walk(target):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and len(list(ast.walk(node)))>=10:
            functions.setdefault(node.name,set()).add(signature(ast.Module(body=node.body,type_ignores=[])))
    evidence=[]
    for index,text in enumerate(snippets(question)):
        try:tree=WithoutDocumentation().visit(ast.parse(text))
        except (SyntaxError,ValueError,RecursionError):continue
        if signature(tree)==module_sig and len(list(ast.walk(tree)))>=10:
            evidence.append({'snippet':index,'match':'complete_reference_module_ast'});continue
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in functions:
                body=signature(ast.Module(body=node.body,type_ignores=[]))
                if body in functions[node.name]:
                    evidence.append({'snippet':index,'match':'reference_function_body_ast','function':node.name})
    return evidence
