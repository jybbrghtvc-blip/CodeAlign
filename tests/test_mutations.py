import ast
import unittest

from codealign.mutations import generate_mutations


class MutationTests(unittest.TestCase):
    def test_variants_change_ast_preserve_interface_and_are_unique(self):
        code = 'def add(a, b):\n    return a + b + 1'
        before = ast.dump(ast.parse(code))
        variants = list(generate_mutations(code))
        self.assertGreater(len(variants), 0)
        self.assertEqual(len({item['mutation_id'] for item in variants}), len(variants))
        for item in variants:
            tree = ast.parse(item['code'])
            self.assertEqual(tree.body[0].name, 'add')
            self.assertEqual([arg.arg for arg in tree.body[0].args.args], ['a', 'b'])
            self.assertNotEqual(ast.dump(tree), before)

    def test_boolean_is_not_mutated_as_integer(self):
        self.assertEqual(list(generate_mutations('def f():\n    return True')), [])

    def test_limit_and_single_edit(self):
        variants = list(generate_mutations('def f(x):\n    return x + 1', limit=1))
        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0]['kind'], 'Add_to_Sub')
        self.assertEqual(variants[0]['code'], 'def f(x):\n    return x - 1')


if __name__ == '__main__':
    unittest.main()
