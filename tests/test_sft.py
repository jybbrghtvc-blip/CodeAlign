import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from codealign.sft import accumulate_gradients, completion_loss, restore_training_state, save_training_state
from codealign.training_data import encode_completion, learning_rate_at, training_plan


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.linear = nn.Linear(4, 8)

    def __call__(self, tokens):
        return self.linear(self.embedding(tokens))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.previous_device = mx.default_device()
        mx.set_default_device(mx.cpu)

    def tearDown(self):
        mx.set_default_device(self.previous_device)

    def test_accumulation_matches_combined_token_objective(self):
        mx.random.seed(3)
        model = TinyModel()
        examples = [{'tokens': [0, 1, 2], 'mask': [0, 1]}, {'tokens': [3, 4, 5, 6], 'mask': [1, 1, 1]}]
        loss, grads, count = accumulate_gradients(model, examples, nn.value_and_grad(model, completion_loss))
        reference_fn = lambda current: (completion_loss(current, examples[0]) + 3 * completion_loss(current, examples[1])) / 4
        expected_loss, expected_grads = nn.value_and_grad(model, reference_fn)(model)
        self.assertEqual(count, 4)
        self.assertAlmostEqual(loss.item(), expected_loss.item(), places=6)
        for (_, left), (_, right) in zip(tree_flatten(grads), tree_flatten(expected_grads)):
            self.assertLess(mx.max(mx.abs(left - right)).item(), 1e-6)

    def test_optimizer_and_rng_resume_reproduce_next_update(self):
        mx.random.seed(4)
        model = TinyModel()
        optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=0)
        example = {'tokens': [0, 1, 2], 'mask': [1, 1]}
        grad_fn = nn.value_and_grad(model, completion_loss)
        _, grads = grad_fn(model, example)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
        weights = {key: mx.array(value) for key, value in tree_flatten(model.parameters())}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'state.npz'
            save_training_state(path, optimizer)
            expected_random = mx.random.uniform(shape=(4,))
            mx.eval(expected_random)
            _, grads = grad_fn(model, example)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            expected = dict(tree_flatten(model.parameters()))
            restored = TinyModel()
            restored.load_weights(list(weights.items()))
            restored_optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=0)
            restore_training_state(path, restored_optimizer)
            self.assertTrue(mx.all(mx.random.uniform(shape=(4,)) == expected_random).item())
            _, grads = nn.value_and_grad(restored, completion_loss)(restored, example)
            restored_optimizer.update(restored, grads)
            mx.eval(restored.parameters(), restored_optimizer.state)
            self.assertEqual(restored_optimizer.step.item(), 2)
            for key, value in tree_flatten(restored.parameters()):
                self.assertLess(mx.max(mx.abs(value - expected[key])).item(), 1e-7)

    def test_weighted_accumulation_matches_joint_weighted_ce(self):
        from codealign.objectives import sft_loss
        mx.random.seed(7)
        model = TinyModel()
        examples = [{'tokens': [0, 1, 2], 'mask': [0, 1], 'weights': [0, 20]},
                    {'tokens': [3, 4, 5, 6], 'mask': [1, 1, 1], 'weights': [1, 1, 1]}]
        loss, grads, count = accumulate_gradients(model, examples, nn.value_and_grad(model, completion_loss))

        def joint(current):
            logits = mx.concatenate([current(mx.array(e['tokens'][:-1])[None, :]) for e in examples], axis=1)
            targets = mx.array([[1, 2, 4, 5, 6]])
            weights = mx.array([[0, 20, 1, 1, 1]], dtype=mx.float32)
            return sft_loss(logits, targets, weights)

        expected, reference = nn.value_and_grad(model, joint)(model)
        self.assertEqual(count, 23)
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        for (_, left), (_, right) in zip(tree_flatten(grads), tree_flatten(reference)):
            self.assertLess(mx.max(mx.abs(left - right)).item(), 1e-6)

    def test_metal_accumulation_with_float_matmul_tolerance(self):
        if not mx.metal.is_available():
            self.skipTest('Metal is unavailable')
        mx.set_default_device(mx.gpu)
        mx.random.seed(3)
        model = TinyModel()
        examples = [{'tokens': [0, 1, 2], 'mask': [0, 1]}, {'tokens': [3, 4, 5, 6], 'mask': [1, 1, 1]}]
        _, grads, _ = accumulate_gradients(model, examples, nn.value_and_grad(model, completion_loss))
        reference_fn = lambda current: (completion_loss(current, examples[0]) + 3 * completion_loss(current, examples[1])) / 4
        _, reference = nn.value_and_grad(model, reference_fn)(model)
        # Separate and fused Metal matmuls round differently; the CPU test
        # above verifies the objective algebra to a tighter tolerance.
        for (_, left), (_, right) in zip(tree_flatten(grads), tree_flatten(reference)):
            self.assertLess(mx.max(mx.abs(left - right)).item(), 3e-4)

    def test_epoch_plan_covers_remainder_and_is_reproducible(self):
        plan = training_plan(5, 2, 2, 42)
        self.assertEqual(plan, training_plan(5, 2, 2, 42))
        self.assertEqual(len(plan), 6)
        for epoch in (1, 2):
            used = [i for row in plan if row['epoch'] == epoch for i in row['indices']]
            self.assertEqual(sorted(used), list(range(5)))
        self.assertNotEqual(plan, training_plan(5, 2, 2, 43))

    def test_schedule_warmup_and_final_rate(self):
        rates = [learning_rate_at(i, 10, 2, 1e-4, .1) for i in range(10)]
        self.assertAlmostEqual(rates[0], 5e-5)
        self.assertAlmostEqual(rates[1], 1e-4)
        self.assertAlmostEqual(rates[-1], 1e-5)
        self.assertTrue(all(0 < rate <= 1e-4 for rate in rates))

    def test_encoding_rejects_truncation_and_template_mismatch(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2] if len(messages) == 1 else [1, 2, 3, 4]
        item = encode_completion(Tokenizer(), 'question', 'answer', 4)
        self.assertEqual(item['mask'], [0, 1, 1])
        with self.assertRaises(ValueError):
            encode_completion(Tokenizer(), 'question', 'answer', 3)
        class BrokenTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2] if len(messages) == 1 else [1, 9, 3, 4]
        with self.assertRaises(ValueError):
            encode_completion(BrokenTokenizer(), 'question', 'answer', 4)


if __name__ == '__main__':
    unittest.main()
