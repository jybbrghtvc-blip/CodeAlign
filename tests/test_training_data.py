import unittest

from codealign.training_data import target_mask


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


if __name__ == '__main__':
    unittest.main()
