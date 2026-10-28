import json
import unittest

from codealign.exact_edit import apply_edit, build_edit, edit_prompt, format_edit, interface_signature, parse_edit, validate_interface


class ExactEditTests(unittest.TestCase):
    def test_prompt_contains_only_public_inputs(self):
        prompt = edit_prompt('Add one.', 'def f(x): return x - 1', 'assert f(1) == 2')
        self.assertIn('Add one.', prompt)
        self.assertIn('def f(x): return x - 1', prompt)
        self.assertIn('assert f(1) == 2', prompt)
        self.assertIn('exactly once', prompt)
        with self.assertRaises(TypeError):
            edit_prompt('Add one.', 'def f(x): return x - 1', 'assert f(1) == 2', reference_code='gold')

    def test_prompt_rejects_invalid_public_fields(self):
        for values in (('', 'x=1', 'assert x == 1'), ('task', 'def (', 'assert True'),
                       ('task', 'x=1', 'print(x)'), ('task', 'x=1', 'assert True\nassert True')):
            with self.assertRaises((ValueError, SyntaxError)):
                edit_prompt(*values)

    def test_json_and_whole_response_fences(self):
        target = {'old': 'x - 1', 'new': 'x + 1'}
        text = json.dumps(target)
        for response in (text, ' \n' + text + '\t', '```json\n' + text + '\n```', '```\n' + text + '\n```'):
            self.assertEqual(parse_edit(response), target)

    def test_rejects_prose_multiple_objects_and_unsupported_fences(self):
        text = '{"old":"1","new":"2"}'
        for response in ('Here is the fix: ' + text, text + '\nExplanation', text + text,
                         '```python\n' + text + '\n```', '```json\n' + text,
                         '```json extra\n' + text + '\n```', '```json\n' + text + '\n```\nextra'):
            with self.assertRaises(ValueError):
                parse_edit(response)

    def test_rejects_duplicate_extra_and_wrong_type_fields(self):
        invalid = ('{"old":"1","old":"2","new":"3"}',
                   '{"old":"1","new":"2","new":"3"}',
                   '{"old":"1","new":"2","line":3}',
                   '{"old":"1"}', '[{"old":"1","new":"2"}]',
                   '{"old":1,"new":"2"}', '{"old":"1","new":null}',
                   '{"old":"1","new":NaN}', '{"old":"","new":"1"}',
                   '{"old":"1","new":"1"}')
        for response in invalid:
            with self.subTest(response=response), self.assertRaises(ValueError):
                parse_edit(response)

    def test_exact_replacement_preserves_unrelated_bytes_and_imports(self):
        source = '# comment\r\nimport math\r\ndef f(x):\r\n    return x - 1\r\n'
        edited = apply_edit(source, {'old': 'x - 1', 'new': 'x + 1'})
        self.assertEqual(edited, source.replace('x - 1', 'x + 1'))

    def test_rejects_missing_and_repeated_old_strings(self):
        for old in ('missing', 'x', 'aa'):
            with self.assertRaises(ValueError):
                apply_edit('x = "aaa"\ny = x\n', {'old': old, 'new': 'z'})

    def test_empty_new_deletes_source(self):
        self.assertEqual(apply_edit('import math\nx = 1\n', {'old': 'import math\n', 'new': ''}), 'x = 1\n')

    def test_rejects_syntax_error_without_executing_code(self):
        source = "raise RuntimeError('must never run on host')\nx = 1\n"
        self.assertIn('x = 2', apply_edit(source, {'old': 'x = 1', 'new': 'x = 2'}))
        with self.assertRaises(ValueError):
            apply_edit('x = 1', {'old': '1', 'new': '('})

    def test_full_module_guard_matches_edit_guard(self):
        source = 'def f(x): return x - 1\n'
        self.assertIsNone(validate_interface(source, 'def f(x): return x + 1\n'))
        for fixed in ('def g(x): return x + 1\n', 'def f(y): return y + 1\n', 'def f('):
            with self.subTest(fixed=fixed), self.assertRaises(ValueError):
                validate_interface(source, fixed)

    def test_rejects_interface_renaming_removal_and_argument_kind_change(self):
        source = 'class A:\n    def f(self, x, /, y=1, *, z=2):\n        return x + y\n'
        for old, new in (('class A', 'class B'), ('def f', 'def g'), ('self, x', 'self, other'),
                         ('x, /, y', 'x, y'), ('*, z=2', 'z=2')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                apply_edit(source, {'old': old, 'new': new})
        with self.assertRaises(ValueError):
            apply_edit('def f(x): return x\n', {'old': 'def f(x): return x\n', 'new': ''})

    def test_default_values_can_be_repaired(self):
        source = 'def f(x=0, *, y=1): return x + y\n'
        self.assertEqual(apply_edit(source, {'old': 'x=0', 'new': 'x=1'}), source.replace('x=0', 'x=1'))

    def test_class_scopes_async_and_variadic_arguments_are_distinct(self):
        source = ('class A:\n    async def f(self, *args, **kwargs): return 1\n'
                  'class B:\n    def f(self, *, x): return x\n')
        self.assertEqual(len(interface_signature(source)), 4)
        for old, new in (('async def', 'def'), ('*args', '*values'), ('**kwargs', '**options')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                apply_edit(source, {'old': old, 'new': new})

    def test_nested_implementation_helpers_are_not_public_interfaces(self):
        source = 'def f(x):\n    def local(y): return y - 1\n    return local(x)\n'
        fixed = source.replace('local', 'helper').replace('y - 1', 'y + 1')
        self.assertEqual(apply_edit(source, build_edit(source, fixed)), fixed)
        self.assertEqual(interface_signature(source), interface_signature(fixed))

    def test_conditional_exports_and_nested_class_methods_are_guarded(self):
        source = ('if True:\n    def f(x): return x - 1\n'
                  'class A:\n    class B:\n        def f(self, x): return x\n')
        self.assertEqual(len(interface_signature(source)), 4)
        with self.assertRaises(ValueError):
            apply_edit(source, {'old': 'def f(self, x)', 'new': 'def f(self, y)'})

    def test_build_edit_reconstructs_one_and_multiple_changed_lines(self):
        source = 'def f(x):\n    y = x - 1\n    z = y * 2\n    return z - 1\n'
        for fixed in (source.replace('x - 1', 'x + 1'),
                      source.replace('x - 1', 'x + 1').replace('z - 1', 'z + 1')):
            edit = build_edit(source, fixed)
            self.assertEqual(apply_edit(source, edit), fixed)
            self.assertEqual(parse_edit(format_edit(edit)), edit)
            self.assertEqual(build_edit(source, fixed), edit)

    def test_build_edit_expands_repeated_line_context(self):
        source = 'def f(x):\n    x += 1\n    x += 1\n    return x\n'
        fixed = source.replace('    x += 1\n', '    x += 2\n', 1)
        edit = build_edit(source, fixed)
        self.assertGreater(len(edit['old']), len('    x += 1\n'))
        self.assertEqual(apply_edit(source, edit), fixed)

    def test_build_edit_supports_insertions_at_start_middle_and_end(self):
        source = 'def f(x):\n    return math.ceil(x)\n'
        for fixed in ('import math\n' + source, source.replace('    return', '    # repair\n    return'),
                      source + '# trailing comment\n'):
            with self.subTest(fixed=fixed):
                self.assertEqual(apply_edit(source, build_edit(source, fixed)), fixed)

    def test_build_edit_preserves_final_newline_and_unicode(self):
        for source, fixed in (('x = 1', 'x = 1\n'), ('x = 1\n', 'x = 1'),
                              ('# 中文\nx = 1\n', '# 中文\nx = 2\n')):
            edit = build_edit(source, fixed)
            self.assertEqual(apply_edit(source, edit), fixed)
            self.assertEqual(parse_edit(format_edit(edit)), edit)

    def test_build_edit_supports_deleting_first_last_or_all_assignment_lines(self):
        for source, fixed in (('x=1\ny=2\n', 'y=2\n'), ('x=1\ny=2\n', 'x=1\n'), ('x=1\n', '')):
            self.assertEqual(apply_edit(source, build_edit(source, fixed)), fixed)

    def test_build_edit_rejects_noop_and_changed_public_interface(self):
        for fixed in ('def f(x): return x', 'def g(x): return x'):
            with self.assertRaises(ValueError):
                build_edit('def f(x): return x', fixed)

    def test_bounds_and_dict_validation_apply_to_both_entry_points(self):
        for edit in ({'old': '', 'new': 'x'}, {'old': '1', 'new': '2', 'extra': 1},
                     {'old': '1', 'new': 'x' * 100001}, {'old': 1, 'new': '2'}):
            with self.assertRaises(ValueError):
                apply_edit('x=1', edit)
        with self.assertRaises(ValueError):
            parse_edit(' ' * 1000001)
        with self.assertRaises(ValueError):
            apply_edit('x=1' + ' ' * 100000, {'old': '1', 'new': '2'})


if __name__ == '__main__':
    unittest.main()
