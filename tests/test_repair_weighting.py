import unittest

from codealign.repair_weighting import repair_weights


class RepairWeightTests(unittest.TestCase):
    def test_prompt_and_nonrepair_tokens_keep_original_weights(self):
        self.assertEqual(repair_weights([0, 0, 1, 1, 1], [0, 0, 0, 1, 0], 20), [0, 0, 1, 20, 1])
        self.assertEqual(repair_weights([0, 1, 1], [0, 1, 0], 1), [0, 1, 1])

    def test_invalid_weight_or_prompt_repair_rejected(self):
        for weight in (0, -1, True, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                repair_weights([0, 1], [0, 1], weight)
        for mask, focus in [([0, 1], [1, 0]), ([1], [0]), ([1], [1, 0]), ([1, 1], [2, 0])]:
            with self.assertRaises(ValueError):
                repair_weights(mask, focus, 20)
