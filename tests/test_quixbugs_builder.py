import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_quixbugs_eval import HANOI_EXPECTED_TRANSFORM, REVISION, UPSTREAM_SKIP_INPUTS, graph_case_tests, instruction_from_bug, json_case_tests, verify_source


def parametrized_source(name, function, preprocessing=''):
    if not function.lstrip().startswith('@'):
        function = '@pytest.mark.parametrize("input_data,expected", testdata)\n' + function
    return f'testdata = load_json_testcases({name}.__name__)\n' + preprocessing + '\n' + function


class QuixBugsBuilderTests(unittest.TestCase):
    def test_json_conversion_preserves_generator_adapter_and_literals(self):
        source = ('@pytest.mark.parametrize("input_data,expected", testdata)\n'
                  'def test_flatten(input_data, expected):\n'
                  '    assert list(flatten(*input_data)) == expected\n')
        tests, cases, skipped, setup = json_case_tests('flatten', parametrized_source('flatten', source), '[[[1, [2, 3]]], [1, 2, 3]]\n')
        self.assertEqual(tests, ['assert list(flatten(*[[1, [2, 3]]])) == [1, 2, 3]'])
        self.assertEqual(cases[0]['upstream_index'], 0)
        self.assertEqual(skipped, [])
        self.assertEqual(setup, '')

    def test_json_conversion_handles_bool_none_strings_and_multiple_cases(self):
        source = 'def test_f(input_data, expected):\n    assert f(*input_data) == expected\n'
        tests, cases, _, _ = json_case_tests('f', parametrized_source('f', source), '[["a\\nb"], null]\n[[false], true]\n')
        self.assertEqual(len(tests), 2)
        self.assertIn('None', tests[0])
        self.assertIn('False', tests[1])
        self.assertIn('True', tests[1])
        self.assertEqual([row['upstream_index'] for row in cases], [0, 1])
        for test in tests:
            self.assertIsInstance(ast.parse(test).body[0], ast.Assert)

    def test_sqrt_explicit_absolute_tolerance(self):
        source = 'def test_sqrt(input_data, expected):\n    assert sqrt(*input_data) == pytest.approx(expected, abs=input_data[-1])\n'
        tests, _, _, _ = json_case_tests('sqrt', parametrized_source('sqrt', source), '[[2, 0.01], 1.4166666666666665]\n')
        self.assertEqual(tests, ['assert abs(sqrt(*[2, 0.01]) - 1.4166666666666665) <= [2, 0.01][-1]'])
        self.assertNotIn('pytest', tests[0])
        with self.assertRaises(ValueError):
            json_case_tests('sqrt', parametrized_source('sqrt', source.replace('abs=input_data[-1]', 'rel=0.01')), '[[2,0.01],1.4]')

    def test_only_predeclared_upstream_slow_inputs_are_skipped(self):
        for name in ('knapsack', 'levenshtein'):
            source = f'def test_{name}(input_data, expected):\n    assert {name}(*input_data) == expected\n'
            data = json.dumps([[1], 1]) + '\n' + json.dumps([UPSTREAM_SKIP_INPUTS[name], 0]) + '\n'
            tests, cases, skipped, _ = json_case_tests(name, parametrized_source(name, source), data)
            self.assertEqual(len(tests), 1)
            self.assertEqual([case['upstream_index'] for case in cases], [0])
            self.assertEqual([case['upstream_index'] for case in skipped], [1])
            with self.assertRaises(ValueError):
                json_case_tests(name, parametrized_source(name, source), json.dumps([[1], 1]))

    def test_unsupported_assertion_or_pytest_semantics_fail_closed(self):
        for source in ('def test_f(input_data, expected):\n    pass\n',
                       'def test_f(input_data, expected):\n    assert f(*input_data) == expected\n    assert True\n',
                       'def test_f(input_data, expected):\n    assert f(*input_data) == pytest.approx(expected)\n'):
            with self.assertRaises(ValueError):
                json_case_tests('f', parametrized_source('f', source), '[[1],1]')

    def test_hanoi_expected_moves_become_tuples_as_in_upstream_pipeline(self):
        function = 'def test_hanoi(input_data, expected):\n    assert hanoi(*input_data) == expected\n'
        source = parametrized_source('hanoi', function, HANOI_EXPECTED_TRANSFORM)
        tests, cases, _, _ = json_case_tests('hanoi', source, '[[2], [[1, 2], [1, 3], [2, 3]]]\n[[0], []]\n')
        self.assertEqual(tests[0], 'assert hanoi(*[2]) == [(1, 2), (1, 3), (2, 3)]')
        self.assertEqual(tests[1], 'assert hanoi(*[0]) == []')
        self.assertEqual(cases[0]['expected_data_transform'], 'hanoi_expected_movement_tuples')
        with self.assertRaises(ValueError):
            json_case_tests('hanoi', parametrized_source('hanoi', function), '[[2], [[1,2]]]\n')

    def test_unrecognized_top_level_data_operations_fail_closed(self):
        function = 'def test_f(input_data, expected):\n    assert f(*input_data) == expected\n'
        for preprocessing in ('testdata = sorted(testdata)', 'testdata.reverse()',
                              'testdata = testdata[1:]', 'testdata += testdata',
                              'other = [tuple(row) for row in testdata]', HANOI_EXPECTED_TRANSFORM):
            with self.subTest(preprocessing=preprocessing), self.assertRaises(ValueError):
                json_case_tests('f', parametrized_source('f', function, preprocessing), '[[1],1]\n')

    def test_unrecognized_function_body_preprocessing_fails_closed(self):
        function = 'def test_f(input_data, expected):\n    expected = tuple(expected)\n    assert f(*input_data) == expected\n'
        with self.assertRaises(ValueError):
            json_case_tests('f', parametrized_source('f', function), '[[1],[1]]\n')

    def test_hanoi_transform_after_parametrized_function_is_rejected(self):
        function = 'def test_hanoi(input_data, expected):\n    assert hanoi(*input_data) == expected\n'
        source = parametrized_source('hanoi', function) + HANOI_EXPECTED_TRANSFORM + '\n'
        with self.assertRaises(ValueError):
            json_case_tests('hanoi', source, '[[2],[[1,2]]]\n')

    def test_parametrization_cannot_silently_filter_or_transform_data(self):
        function = '@pytest.mark.parametrize("input_data,expected", testdata[1:])\ndef test_f(input_data, expected):\n    assert f(*input_data) == expected\n'
        with self.assertRaises(ValueError):
            json_case_tests('f', parametrized_source('f', function), '[[1],1]\n')

    def test_graph_case_public_assert_contains_its_complete_fixture_and_body(self):
        source = ('import pytest\nfrom node import Node\n'
                  'if pytest.use_correct:\n    from correct_python_programs.f import f\n'
                  'else:\n    from python_programs.f import f\n'
                  'node = Node(1)\n'
                  'def test1():\n    result = f(node)\n    assert result == 2\n'
                  'def test2():\n    assert f(Node(3)) == 4\n')
        node_source = 'class Node:\n    def __init__(self, value): self.value=value\n'
        tests, cases, skipped, setup = graph_case_tests(source, node_source)
        self.assertEqual(len(tests), 2)
        self.assertEqual([row['source_test_function'] for row in cases], ['test1', 'test2'])
        public = ast.parse(tests[0]).body[0].test
        self.assertIsInstance(public, ast.Call)
        case_source = ast.literal_eval(public.args[0])
        self.assertIn('node = Node(1)', case_source)
        self.assertIn('assert result == 2', case_source)
        self.assertNotIn('Node(3)', case_source)
        self.assertNotIn('correct_python_programs', setup + case_source)
        self.assertNotIn('python_programs', setup + case_source)
        self.assertIn(node_source, setup)
        self.assertEqual(skipped, [])
        ast.parse(setup)
        ast.parse(case_source)

    def test_graph_conversion_preserves_all_assertions_and_loops(self):
        source = ('def test1():\n    result = f()\n    assert result == 1\n'
                  '    output = []\n    while result:\n        output.append(result)\n        result -= 1\n'
                  '    assert output == [1]\n')
        tests, _, _, setup = graph_case_tests(source, '')
        case_source = ast.literal_eval(ast.parse(tests[0]).body[0].test.args[0])
        tree = ast.parse(case_source)
        self.assertEqual(sum(isinstance(node, ast.Assert) for node in ast.walk(tree)), 2)
        self.assertEqual(sum(isinstance(node, ast.While) for node in ast.walk(tree)), 1)
        self.assertNotIn('class Node', setup)

    def test_graph_unreviewed_dependencies_and_setup_fail_closed(self):
        bad_sources = ('import os\ndef test1(): assert f()\n',
                       'from package import Node\ndef test1(): assert f()\n',
                       'if False:\n    pass\ndef test1(): assert f()\n',
                       'def test1(value): assert f(value)\n',
                       'def test1(): pass\n')
        for source in bad_sources:
            with self.subTest(source=source), self.assertRaises(ValueError):
                graph_case_tests(source, '')

    def test_instruction_uses_buggy_specification_and_describes_public_harness(self):
        instruction = instruction_from_bug('f', 'def f(x): return x\n\n"""A public specification."""\n', True)
        self.assertIn('A public specification.', instruction)
        self.assertIn('_quix_check', instruction)
        self.assertIn('Node(value=None', instruction)
        self.assertNotIn('reference_code', instruction)

    def test_source_verification_checks_both_hashes_revision_and_task_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {}
            for index in range(40):
                name = f'python_testcases/test_f{index}.py'
                raw = b'def test1(): assert True\n'
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                files[name] = {'sha256': hashlib.sha256(raw).hexdigest(),
                               'git_blob_sha': hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()}
            manifest = root / 'source_manifest.json'
            expected = {'repo': 'jkoppel/QuixBugs', 'revision': REVISION, 'files': files}
            manifest.write_text(json.dumps(expected))
            self.assertEqual(len(verify_source(root, manifest)[1]), 40)
            (root / 'python_testcases/test_f0.py').write_text('def test1(): assert False\n')
            with self.assertRaises(ValueError):
                verify_source(root, manifest)


if __name__ == '__main__':
    unittest.main()
