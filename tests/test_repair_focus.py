import unittest

from codealign.repair_focus import edit_spans


class RepairFocusTests(unittest.TestCase):
    def changed_text(self, correct, buggy):
        return [correct[start:end] for start, end in edit_spans(correct, buggy)]

    def test_operator_location_ignores_formatting(self):
        self.assertEqual(self.changed_text('def f(x):\n  return (x + 1)', 'def f(x):\n    return x - 1'), ['+'])
        self.assertEqual(self.changed_text('def f(x):\n return x >= 2', 'def f(x):\n return x > 2'), ['>='])

    def test_integer_and_unicode_byte_offsets(self):
        self.assertEqual(self.changed_text('def f():\n s="中文"; return 1', 'def f():\n s="中文"; return 2'), ['1'])
        self.assertEqual(self.changed_text('def f():\n s="中文"; return 1 + 2', 'def f():\n s="中文"; return 1 - 2'), ['+'])

    def test_nested_and_chained_operators(self):
        self.assertEqual(self.changed_text('def f(a,b): return (a+1) * b', 'def f(a,b): return (a+1) + b'), ['*'])
        self.assertEqual(self.changed_text('def f(a,b,c): return a < b <= c', 'def f(a,b,c): return a < b < c'), ['<='])

    def test_unsupported_or_multiple_edits_are_rejected(self):
        for correct, buggy in [('x=1', 'x=1'), ('x=1+2', 'x=2-2'), ('def f(): return 1', 'def g(): return 1')]:
            with self.assertRaises(ValueError):
                edit_spans(correct, buggy)


if __name__ == '__main__':
    unittest.main()
