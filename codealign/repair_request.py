"""Validate inference requests without executing code or leaking verifier checks."""

import ast


def validate_request(request):
    allowed = {'instruction', 'buggy_code', 'public_test', 'checks', 'test_setup_code'}
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError('Request contains unsupported fields')
    for key, maximum in [('instruction', 10000), ('buggy_code', 100000), ('public_test', 100000)]:
        if not isinstance(request.get(key), str) or not request[key].strip() or len(request[key]) > maximum:
            raise ValueError('Invalid request field: ' + key)
    ast.parse(request['buggy_code'])
    tree = ast.parse(request['public_test'])
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise ValueError('Public failing check must be one assertion')
    checks = request.get('checks', [])
    if not isinstance(checks, list) or len(checks) > 100 or any(not isinstance(c, str) or len(c) > 100000 for c in checks):
        raise ValueError('Verifier checks must be a bounded list of strings')
    setup = request.get('test_setup_code', '')
    if not isinstance(setup, str) or len(setup) > 100000:
        raise ValueError('Invalid verifier setup')
    return request


def repair_prompt(request):
    validate_request(request)
    return (f"Task: {request['instruction']}\n\nBuggy Python module:\n```python\n{request['buggy_code']}\n```\n\n"
            f"Known failing check:\n```python\n{request['public_test']}\n```\n\n"
            'Return only the full corrected Python module. Preserve the function interfaces.')
