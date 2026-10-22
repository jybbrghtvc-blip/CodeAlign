import math
import unittest

import mlx.core as mx

from codealign.objectives import completion_logps, dpo_loss, sft_loss


class ObjectiveTests(unittest.TestCase):
    def test_completion_probability_matches_hand_calculation(self):
        logits = mx.log(mx.array([[[.9, .1], [.25, .75], [.5, .5]]]))
        result = completion_logps(logits, mx.array([[0, 1, 0]]), mx.array([[0, 1, 1]]))
        self.assertAlmostEqual(result.item(), math.log(.75 * .5), places=5)

    def test_prompt_and_padding_receive_zero_gradient(self):
        targets = mx.array([[0, 1, 0]])
        mask = mx.array([[0, 1, 0]])
        grad = mx.grad(lambda scores: sft_loss(scores, targets, mask))(mx.zeros((1, 3, 2)))
        self.assertEqual(grad[0, 0].tolist(), [0., 0.])
        self.assertEqual(grad[0, 2].tolist(), [0., 0.])
        self.assertAlmostEqual(grad[0, 1, 1].item(), -.5, places=5)

    def test_sft_weights_tokens_instead_of_sequences(self):
        scores = mx.log(mx.array([[[.5, .5], [.5, .5]], [[.25, .75], [.25, .75]]]))
        value = sft_loss(scores, mx.array([[0, 0], [1, 1]]), mx.array([[1, 1], [1, 0]]))
        self.assertAlmostEqual(value.item(), -(2 * math.log(.5) + math.log(.75)) / 3, places=5)

    def test_policy_equal_to_reference_has_log_two_loss(self):
        chosen, rejected = mx.array([-2., -3.]), mx.array([-5., -1.])
        self.assertAlmostEqual(dpo_loss(chosen, rejected, chosen, rejected).item(), math.log(2), places=5)

    def test_preference_gradient_has_correct_direction(self):
        zero = mx.array([0.])
        grad = mx.grad(lambda score: dpo_loss(score, zero, zero, zero))(zero)
        self.assertAlmostEqual(grad.item(), -.05, places=5)
        self.assertLess(dpo_loss(mx.array([2.]), zero, zero, zero).item(), math.log(2))

    def test_reference_is_not_optimized(self):
        zero = mx.array([0.])
        grad = mx.grad(lambda reference: dpo_loss(zero, zero, reference, zero))(zero)
        self.assertEqual(grad.item(), 0.)

    def test_extreme_margins_stay_finite(self):
        zero = mx.array([0.])
        self.assertTrue(math.isfinite(dpo_loss(mx.array([-100000.]), zero, zero, zero).item()))

    def test_invalid_beta_and_shapes_rejected(self):
        zero = mx.array([0.])
        for beta in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                dpo_loss(zero, zero, zero, zero, beta=beta)
        with self.assertRaises(ValueError):
            completion_logps(mx.zeros((1, 2, 3)), mx.zeros((1, 3)), mx.zeros((1, 3)))
        with self.assertRaises(ValueError):
            dpo_loss(zero, mx.array([0., 1.]), zero, zero)


if __name__ == '__main__':
    unittest.main()
