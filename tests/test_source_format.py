import ast
import unittest

from codealign.source_format import normalize_source


class SourceFormatTests(unittest.TestCase):
    def test_default_is_byte_preserving(self):
        text = '\n# note\nimport math\ndef f(x):\n\treturn (math.sqrt(x));\n'
        self.assertEqual(normalize_source(text), text)

    def test_normalization_preserves_imports_interfaces_literals_and_ast(self):
        text = 'import math\ndef f(x=2):\n\t"""中文 doc"""\n\treturn (math.sqrt(x) + 1);\n'
        result = normalize_source(text, 'ast_unparse')
        self.assertEqual(ast.dump(ast.parse(result)), ast.dump(ast.parse(text)))
        self.assertIn('import math', result)
        self.assertIn('def f(x=2):', result)
        self.assertNotIn('\t', result)

    def test_empty_or_unknown_modes_are_rejected(self):
        for text, mode in [('', 'verbatim'), ('  ', 'ast_unparse'), ('x=1', 'unknown')]:
            with self.assertRaises(ValueError):
                normalize_source(text, mode)
