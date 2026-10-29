import copy
import math
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from codealign.evaluation import fingerprint
from codealign.posttraining import (accumulate_objective, bind_reference, chosen_loss, fixed_pair_plan,
                                    initial_alignment, objective_usage, pair_metrics, preference_loss,
                                    reference_entries, sequence_logp, validate_pairs, validate_reference_cache,
                                    verify_lora_initialization)
from codealign.sft import completion_loss, restore_training_state, save_training_state


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 8)
        self.linear.freeze()
        self.lora_a = mx.random.normal((4, 2)) * .1
        self.lora_b = mx.random.normal((2, 8)) * .1

    def __call__(self, hidden):
        return self.linear(hidden) + hidden @ self.lora_a @ self.lora_b


class TinyLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.embedding.freeze()
        self.block = TinyBlock()

    def __call__(self, tokens):
        return self.block(self.embedding(tokens))


class PosttrainingTests(unittest.TestCase):
    def setUp(self):
        self.device = mx.default_device()
        mx.set_default_device(mx.cpu)
        mx.random.seed(9)

    def tearDown(self):
        mx.set_default_device(self.device)

    def pairs(self):
        return [{'pair_id': 'p1', 'example_id': 'e1',
                 'chosen': {'tokens': [0, 1, 2, 7], 'mask': [0, 1, 1]},
                 'rejected': {'tokens': [0, 1, 3, 7], 'mask': [0, 1, 1]}},
                {'pair_id': 'p2', 'example_id': 'e2',
                 'chosen': {'tokens': [4, 3, 2, 1, 7], 'mask': [0, 1, 1, 1]},
                 'rejected': {'tokens': [4, 3, 5, 7], 'mask': [0, 1, 1]}}]

    def test_sum_logps_mask_prompt_and_include_last_eos_token(self):
        model = TinyLoRA()
        example = self.pairs()[0]['chosen']
        logits = model(mx.array(example['tokens'][:-1])[None, :]).astype(mx.float32)
        probs = mx.softmax(logits, axis=-1)
        expected = math.log(probs[0, 1, 2].item()) + math.log(probs[0, 2, 7].item())
        self.assertAlmostEqual(sequence_logp(model, example).item(), expected, places=6)
        no_eos = {**example, 'mask': [0, 1, 0]}
        self.assertAlmostEqual(sequence_logp(model, no_eos).item(), math.log(probs[0, 1, 2].item()), places=6)
        self.assertGreater(abs(sequence_logp(model, no_eos).item() - expected), .1)

    def test_reference_equals_starting_policy_and_dpo_is_log_two(self):
        model = TinyLoRA()
        pairs = self.pairs()
        entries = reference_entries(model, pairs)
        proof = initial_alignment(reference_entries(model, pairs), entries)
        self.assertEqual(proof['maximum_absolute_delta'], 0)
        for pair in bind_reference(pairs, entries):
            self.assertAlmostEqual(preference_loss(model, pair).item(), math.log(2), places=6)

    def test_dpo_is_sequence_sum_pair_mean_not_token_normalized(self):
        model = TinyLoRA()
        pairs = bind_reference(self.pairs(), reference_entries(model, self.pairs()))
        pairs[0]['reference_chosen_logp'] += 2.
        pairs[1]['reference_rejected_logp'] += 1.
        loss, grads, denominator = accumulate_objective(model, pairs, nn.value_and_grad(model, preference_loss), 'dpo')
        expected = (math.log1p(math.exp(.2)) + math.log1p(math.exp(-.1))) / 2
        self.assertEqual(denominator, 2)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        fn = lambda current: (preference_loss(current, pairs[0]) + preference_loss(current, pairs[1])) / 2
        _, direct = nn.value_and_grad(model, fn)(model)
        for (name, value), (other, target) in zip(tree_flatten(grads), tree_flatten(direct)):
            self.assertEqual(name, other)
            self.assertLess(mx.max(mx.abs(value - target)).item(), 1e-6)

    def test_chosen_sft_accumulates_supervised_tokens_and_ignores_rejected_gradient(self):
        model = TinyLoRA()
        pairs = self.pairs()
        loss, grads, denominator = accumulate_objective(model, pairs, nn.value_and_grad(model, chosen_loss), 'sft')
        self.assertEqual(denominator, 5)
        expected = lambda current: (2 * completion_loss(current, pairs[0]['chosen'])
                                    + 3 * completion_loss(current, pairs[1]['chosen'])) / 5
        direct_loss, direct = nn.value_and_grad(model, expected)(model)
        self.assertAlmostEqual(loss.item(), direct_loss.item(), places=6)
        for (_, value), (_, target) in zip(tree_flatten(grads), tree_flatten(direct)):
            self.assertLess(mx.max(mx.abs(value - target)).item(), 1e-6)
        changed = copy.deepcopy(pairs)
        changed[0]['rejected'] = {'tokens': [1, 2, 3, 4, 5, 7], 'mask': [1, 1, 1, 1, 1]}
        alternate, alternate_grads, _ = accumulate_objective(model, changed, nn.value_and_grad(model, chosen_loss), 'sft')
        self.assertEqual(loss.item(), alternate.item())
        for (_, value), (_, target) in zip(tree_flatten(grads), tree_flatten(alternate_grads)):
            self.assertTrue(mx.all(value == target).item())

    def test_fixed_plan_preserves_odd_epoch_tail_and_exact_response_budget(self):
        dpo = fixed_pair_plan(3, 80, 2, 42, 120)
        sft = fixed_pair_plan(3, 160, 2, 42, 240)
        self.assertEqual(sum(len(row['indices']) * 2 for row in dpo), 480)
        self.assertEqual(sum(len(row['indices']) for row in sft), 480)
        self.assertEqual(len(dpo[1]['indices']), 2)
        self.assertEqual(dpo[1]['example_epochs'], [1, 2])
        first_epoch = [index for row in dpo[:2] for index, epoch in zip(row['indices'], row['example_epochs']) if epoch == 1]
        self.assertEqual(sorted(first_epoch), [0, 1, 2])
        self.assertEqual(dpo, fixed_pair_plan(3, 80, 2, 42, 120))
        self.assertNotEqual(dpo, fixed_pair_plan(3, 80, 2, 7, 120))
        with self.assertRaises(ValueError):
            fixed_pair_plan(3, 1, 2, 42, 2)

    def test_lora_initialization_rejects_random_weights_and_trainable_base(self):
        model = TinyLoRA()
        expected = {name: mx.array(value) for name, value in tree_flatten(model.trainable_parameters())}
        self.assertEqual(verify_lora_initialization(model, expected)['maximum_absolute_error'], 0)
        mx.random.seed(7)
        random_model = TinyLoRA()
        with self.assertRaises(ValueError):
            verify_lora_initialization(random_model, expected)
        random_model.load_weights(list(expected.items()), strict=False)
        self.assertEqual(verify_lora_initialization(random_model, expected)['maximum_absolute_error'], 0)
        random_model.embedding.unfreeze()
        with self.assertRaises(ValueError):
            verify_lora_initialization(random_model, dict(tree_flatten(random_model.trainable_parameters())))

    def test_all_new_seeds_load_identical_retained_lora_and_frozen_base(self):
        source = TinyLoRA()
        all_weights = {name: mx.array(value) for name, value in tree_flatten(source.parameters())}
        retained = {name: mx.array(value) for name, value in tree_flatten(source.trainable_parameters())}
        expected = reference_entries(source, self.pairs())
        for seed in (42, 7, 2026):
            mx.random.seed(seed)
            current = TinyLoRA()
            current.load_weights(list(all_weights.items()))
            verify_lora_initialization(current, retained)
            self.assertEqual(reference_entries(current, self.pairs()), expected)

    def test_reference_cache_stays_immutable_after_policy_update(self):
        model = TinyLoRA()
        pairs = self.pairs()
        entries = reference_entries(model, pairs)
        before = fingerprint(entries)
        bound = bind_reference(pairs, entries)
        _, grads, _ = accumulate_objective(model, bound, nn.value_and_grad(model, preference_loss), 'dpo')
        optimizer = optim.SGD(learning_rate=.5)
        optimizer.update(model, grads)
        mx.eval(model.parameters())
        self.assertEqual(fingerprint(entries), before)
        with self.assertRaises(ValueError):
            initial_alignment(reference_entries(model, pairs), entries)

    def test_cache_fingerprint_order_lengths_cost_and_coherent_false_reference(self):
        model = TinyLoRA()
        pairs = self.pairs()
        entries = reference_entries(model, pairs)
        key = {'source_sha': 'fixed', 'tokens_sha': fingerprint(pairs)}
        usage = objective_usage(pairs, 'dpo')
        cache = {'schema_version': 1, 'key': key, 'key_sha256': fingerprint(key), 'entries': entries,
                 'entries_sha256': fingerprint(entries),
                 'creation_cost': {name: usage[name] for name in ('response_forwards', 'completion_tokens', 'input_tokens')}}
        cache['creation_cost']['seconds'] = .2
        self.assertEqual(validate_reference_cache(cache, key, pairs), entries)
        for mutation in ('score', 'order', 'source', 'cost'):
            changed = copy.deepcopy(cache)
            if mutation == 'score': changed['entries'][0]['chosen_logp'] += 1
            if mutation == 'order': changed['entries'].reverse()
            if mutation == 'source': changed['key']['source_sha'] = 'different'
            if mutation == 'cost': changed['creation_cost']['response_forwards'] = 0
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_reference_cache(changed, key, pairs)
        coherent = copy.deepcopy(cache)
        coherent['entries'][0]['chosen_logp'] += .1
        coherent['entries_sha256'] = fingerprint(coherent['entries'])
        validate_reference_cache(coherent, key, pairs)
        with self.assertRaises(ValueError):
            initial_alignment(entries, coherent['entries'])

    def test_optimizer_rng_and_fixed_plan_resume_reproduce_next_dpo_update(self):
        model = TinyLoRA()
        full_parameters = {name: mx.array(value) for name, value in tree_flatten(model.parameters())}
        pairs = bind_reference(self.pairs(), reference_entries(model, self.pairs()))
        plan = fixed_pair_plan(2, 2, 2, 42, 2)
        optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=0)
        grad_fn = nn.value_and_grad(model, preference_loss)
        _, grads, _ = accumulate_objective(model, [pairs[i] for i in plan[0]['indices']], grad_fn, 'dpo')
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
        checkpoint = {name: mx.array(value) for name, value in tree_flatten(model.trainable_parameters())}
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / 'state.npz'
            save_training_state(state_path, optimizer)
            expected_random = mx.random.uniform(shape=(4,))
            mx.eval(expected_random)
            _, grads, _ = accumulate_objective(model, [pairs[i] for i in plan[1]['indices']], grad_fn, 'dpo')
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            expected = dict(tree_flatten(model.trainable_parameters()))
            restored = TinyLoRA()
            restored.load_weights(list(full_parameters.items()))
            restored.load_weights(list(checkpoint.items()), strict=False)
            restored_optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=0)
            restore_training_state(state_path, restored_optimizer)
            self.assertTrue(mx.all(mx.random.uniform(shape=(4,)) == expected_random).item())
            _, grads, _ = accumulate_objective(restored, [pairs[i] for i in plan[1]['indices']],
                                                nn.value_and_grad(restored, preference_loss), 'dpo')
            restored_optimizer.update(restored, grads)
            mx.eval(restored.parameters(), restored_optimizer.state)
            self.assertEqual(restored_optimizer.step.item(), 2)
            for name, value in tree_flatten(restored.trainable_parameters()):
                self.assertLess(mx.max(mx.abs(value - expected[name])).item(), 1e-7)

    def test_pair_membership_and_source_hash_are_training_only(self):
        source = [{'task_id': 'train/1', 'group_id': 'g1', 'record_hash': 's1'}]
        row = {'task_id': 'train/1', 'group_id': 'g1', 'source_record_hash': 's1', 'example_id': 'e1',
               'pair_id': 'p1', 'prompt': 'repair f', 'chosen': '```python\ndef f(x): return x + 1\n```',
               'rejected': '```python\ndef f(x): return x - 1\n```'}
        validate_pairs([row], source)
        for change in ({'task_id': 'test/1'}, {'group_id': 'heldout'}, {'source_record_hash': 'other'},
                       {'chosen': 'def f(x): return x'}, {'chosen': row['rejected']}):
            with self.subTest(change=change), self.assertRaises((ValueError, SyntaxError)):
                validate_pairs([{**row, **change}], source)
        with self.assertRaises(ValueError):
            validate_pairs([row, dict(row)], source)


if __name__ == '__main__':
    unittest.main()
