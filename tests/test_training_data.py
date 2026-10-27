import unittest

from codealign.training_data import format_completion, target_mask, training_plan


class TargetMaskTests(unittest.TestCase):
    def test_first_completion_and_eos_are_included(self):
        # Full sequence: P0 P1 Y0 Y1 EOS; shifted targets: P1 Y0 Y1 EOS.
        self.assertEqual(target_mask(5, 2), [0, 1, 1, 1])

    def test_completion_token_count_matches_mask(self):
        for total in range(2, 20):
            for prompt in range(1, total):
                mask = target_mask(total, prompt)
                self.assertEqual(len(mask), total - 1)
                self.assertEqual(sum(mask), total - prompt)
                self.assertEqual(mask[prompt - 1], 1)

    def test_empty_completion_or_prompt_is_rejected(self):
        for lengths in ((5, 5), (5, 0), (1, 1), (0, 0), (5, True)):
            with self.assertRaises(ValueError):
                target_mask(*lengths)


class CompletionFormatTests(unittest.TestCase):
    def test_raw_default_is_exact_identity(self):
        text = '\nimport math\n\ndef f(x):\n    return "中文" + str(math.pi * x)\n'
        self.assertEqual(format_completion(text), text)
        self.assertEqual(format_completion(text, 'raw_python'), text)

    def test_fence_preserves_module_whitespace_and_imports(self):
        text = '\nfrom itertools import groupby\n\ndef f(xs):\n    return list(groupby(xs))\n'
        wrapped = format_completion(text, 'python_fence')
        self.assertTrue(wrapped.startswith('```python\n'))
        self.assertTrue(wrapped.endswith('\n```'))
        self.assertEqual(wrapped[len('```python\n'):-len('\n```')], text)

    def test_ambiguous_or_invalid_targets_are_rejected(self):
        for text, mode in [('', 'python_fence'), ('   ', 'raw_python'), (None, 'raw_python'),
                           ('x = 1', 'unknown'), ('```python\nx=1\n```', 'python_fence')]:
            with self.assertRaises(ValueError):
                format_completion(text, mode)


class FixedBudgetTests(unittest.TestCase):
    def test_budget_is_a_deterministic_prefix_and_keeps_epoch_remainders(self):
        full = training_plan(5, 3, 2, 42)
        capped = training_plan(5, 3, 2, 42, max_steps=4)
        self.assertEqual(capped, full[:4])
        self.assertEqual([len(x['indices']) for x in capped], [2, 2, 1, 2])
        self.assertEqual(training_plan(5, 3, 2, 42, max_steps=len(full)), full)

    def test_invalid_or_unreachable_step_budget_is_rejected(self):
        for budget in (0, -1, True, 1.5, 10):
            with self.assertRaises(ValueError):
                training_plan(5, 3, 2, 42, max_steps=budget)


if __name__ == '__main__':
    unittest.main()
