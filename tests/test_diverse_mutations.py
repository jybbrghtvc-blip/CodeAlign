import ast
import hashlib
import unittest

from codealign.diverse_mutations import generate_diverse_mutations


def structure(code):
    return ast.dump(ast.parse(code), include_attributes=False)


class DiverseMutationTests(unittest.TestCase):
    def test_deterministic_unique_parseable_nonmutating_and_hashed(self):
        code = 'def f(items):\n    if any(items):\n        return sorted(items)\n    return []'
        original = code
        first = list(generate_diverse_mutations(code))
        self.assertEqual(first, list(generate_diverse_mutations(code)))
        self.assertEqual(code, original)
        self.assertEqual(len(first), len({row['mutation_id'] for row in first}))
        self.assertEqual(len(first), len({structure(row['code']) for row in first}))
        for row in first:
            self.assertNotEqual(structure(code), structure(row['code']))
            self.assertEqual(row['mutation_id'], hashlib.sha256(row['code'].encode()).hexdigest())
            self.assertIsInstance(row['line'], int)
            ast.parse(row['code'])

    def test_each_variant_is_one_local_field_change(self):
        source = 'def f(a, b):\n    if a and b:\n        return True\n    return False'
        expected = [
            'def f(a, b):\n    if not (a and b):\n        return True\n    return False',
            'def f(a, b):\n    if a or b:\n        return True\n    return False',
            'def f(a, b):\n    if a and b:\n        return False\n    return False',
            'def f(a, b):\n    if a and b:\n        return True\n    return True',
        ]
        rows = list(generate_diverse_mutations(source))
        self.assertEqual({structure(row['code']) for row in rows}, {structure(code) for code in expected})

    def test_only_condition_level_not_is_added_or_removed(self):
        source = 'def f(x):\n    while not x:\n        x = x.upper()\n    return not x'
        rows = list(generate_diverse_mutations(source))
        conditions = [row for row in rows if row['kind'].startswith('condition_')]
        self.assertEqual(len(conditions), 1)
        self.assertEqual(conditions[0]['kind'], 'condition_remove_not')
        tree = ast.parse(conditions[0]['code'])
        self.assertIsInstance(tree.body[0].body[0].test, ast.Name)
        self.assertIsInstance(tree.body[0].body[1].value, ast.UnaryOp)

    def test_string_api_coverage_without_numeric_operations(self):
        code = 'def f(text):\n    return text.upper().startswith("A")'
        rows = list(generate_diverse_mutations(code))
        self.assertEqual({row['kind'] for row in rows}, {'method_upper_to_lower', 'method_startswith_to_endswith'})
        self.assertEqual(len(rows), 2)

    def test_builtin_container_families(self):
        code = 'def f(items):\n    return list(items), set(items), tuple(items), sorted(items), min(items), any(items)'
        kinds = {row['kind'] for row in generate_diverse_mutations(code)}
        self.assertEqual(kinds, {'builtin_list_to_sorted', 'builtin_list_to_set', 'builtin_list_to_tuple',
                                'builtin_set_to_list', 'builtin_tuple_to_list', 'builtin_sorted_to_list',
                                'builtin_min_to_max', 'builtin_any_to_all'})

    def test_reverse_builtin_families_and_methods(self):
        code = 'def f(xs, text):\n    xs.append(text)\n    xs.extend(text)\n    return max(xs), all(xs), text.lower(), text.endswith("a"), text.lstrip(), text.rstrip()'
        kinds = {row['kind'] for row in generate_diverse_mutations(code)}
        self.assertEqual(kinds, {'method_append_to_extend', 'method_extend_to_append', 'builtin_max_to_min',
                                'builtin_all_to_any', 'method_lower_to_upper', 'method_endswith_to_startswith',
                                'method_lstrip_to_rstrip', 'method_rstrip_to_lstrip'})

    def test_separator_only_at_explicit_string_api_positions(self):
        code = "def f(xs, text):\n    note = ''\n    return ''.join(xs), text.replace(' ', ''), text.strip(chars=' '), text.split(sep=' ')"
        rows = list(generate_diverse_mutations(code))
        separator_rows = [row for row in rows if row['kind'].startswith('separator_')]
        self.assertEqual(len(separator_rows), 5)
        self.assertTrue(all(ast.parse(row['code']).body[0].body[0].value.value == '' for row in rows))
        self.assertEqual(list(generate_diverse_mutations("import re\ndef f(s):\n    return re.sub(' ', '', s)")), [])

    def test_no_declared_interface_or_signature_metadata_is_mutated(self):
        code = '''
@decorator(True)
class Thing(base(True)):
    @decorate(False)
    async def method(self, x: Literal[True] = False, *, y=True) -> Literal[False]:
        marker: Literal[True] = False
        return x.upper()
'''
        original = ast.parse(code)
        rows = list(generate_diverse_mutations(code))
        self.assertEqual({row['kind'] for row in rows}, {'boolean_invert', 'method_upper_to_lower'})
        for row in rows:
            tree = ast.parse(row['code'])
            before_class, after_class = original.body[0], tree.body[0]
            self.assertEqual(before_class.name, after_class.name)
            self.assertEqual(ast.dump(before_class.bases[0]), ast.dump(after_class.bases[0]))
            self.assertEqual(ast.dump(before_class.decorator_list[0]), ast.dump(after_class.decorator_list[0]))
            before, after = before_class.body[0], after_class.body[0]
            self.assertEqual(before.name, after.name)
            self.assertEqual(ast.dump(before.args), ast.dump(after.args))
            self.assertEqual(ast.dump(before.returns), ast.dump(after.returns))
            self.assertEqual(ast.dump(before.decorator_list[0]), ast.dump(after.decorator_list[0]))
            self.assertEqual(ast.dump(before.body[0].annotation), ast.dump(after.body[0].annotation))

    def test_avoid_possibly_shadowed_builtins(self):
        sources = [
            'def f(list):\n    return list(items)',
            'from other import sorted\ndef f(xs):\n    return sorted(xs)',
            'list = custom\ndef f(xs):\n    return list(xs)',
            'def max(xs):\n    return xs\ndef f(xs):\n    return max(xs)',
            'def f(xs):\n    match xs:\n        case {"x": min}:\n            return min(xs)',
        ]
        for code in sources:
            self.assertEqual(list(generate_diverse_mutations(code)), [])

    def test_integer_constants_are_not_changed_by_boolean_family(self):
        code = 'def f(x):\n    return 0, 1, -1, x + 2'
        self.assertEqual(list(generate_diverse_mutations(code)), [])
        self.assertEqual(list(generate_diverse_mutations('def f():\n    return True'))[0]['kind'], 'boolean_invert')

    def test_limit_is_prefix_and_bad_limits_are_rejected(self):
        code = 'def f(xs):\n    return list(xs), all(xs), max(xs)'
        all_rows = list(generate_diverse_mutations(code))
        self.assertEqual(list(generate_diverse_mutations(code, limit=2)), all_rows[:2])
        for value in (0, -1, True, 1.5, None):
            with self.assertRaises(ValueError):
                list(generate_diverse_mutations(code, limit=value))

    def test_input_validation(self):
        for value in ('', ' ', None, 'x' * 100_001):
            with self.assertRaises(ValueError):
                list(generate_diverse_mutations(value))
        with self.assertRaises(SyntaxError):
            list(generate_diverse_mutations('def broken('))


if __name__ == '__main__':
    unittest.main()
