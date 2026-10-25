import unittest

from codealign.data import group_and_split, normalize_record


SOURCE = {'upstream_config': 'full', 'upstream_split': 'train'}


def record(task_id, text=None, code=None):
    return normalize_record({
        'task_id': task_id, 'text': text or f'task {task_id}',
        'code': code or f'def solve_{task_id}(x):\n    return x + {task_id}',
        'test_list': ['assert solve(1) == 2'], 'test_setup_code': '',
        'challenge_test_list': [],
    }, SOURCE)


class DataTests(unittest.TestCase):
    def test_invalid_schema_and_syntax_are_rejected(self):
        for task_id, code in [(True, 'x = 1'), (1, 'def broken(')]:
            with self.assertRaises(ValueError):
                normalize_record({'task_id': task_id, 'text': 'task', 'code': code,
                                  'test_list': ['assert True']}, SOURCE)
        with self.assertRaises(ValueError):
            normalize_record({'task_id': 1, 'text': 'task', 'code': 'x=1', 'test_list': []}, SOURCE)

    def test_source_code_is_not_executed(self):
        item = record(1, code="raise RuntimeError('must never execute')")
        self.assertEqual(item['execution_status'], 'not_run')
        self.assertEqual(item['stage'], 'source_only')

    def test_duplicate_ids_rejected_before_split(self):
        with self.assertRaises(ValueError):
            group_and_split([record(1), record(1)])

    def test_splits_are_independent_of_input_order(self):
        rows = [record(i) for i in range(1, 15)]
        first, _ = group_and_split(rows)
        second, _ = group_and_split(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertEqual(sum(map(len, first.values())), len(rows))
        self.assertFalse({x['task_id'] for x in first['train']} & {x['task_id'] for x in first['dev']})

    def test_duplicate_chains_cannot_cross_splits(self):
        one = record(1, text='Same question', code='def f(x):\n return x + 1')
        two = record(2, text='same   QUESTION', code='def g(x):\n return x * 2')
        three = record(3, text='Other wording', code='def g(x):\n return x * 2')
        splits, _ = group_and_split([one, two, three, record(4, code='def q():\n return 938')])
        matches = [item for items in splits.values() for item in items if item['upstream_task_id'] in (1, 2, 3)]
        self.assertEqual(len({item['split'] for item in matches}), 1)
        self.assertEqual(len({item['group_id'] for item in matches}), 1)

    def test_renamed_similar_code_stays_in_one_group(self):
        rows = [record(1, code='def f(x):\n return sum(x) / len(x)'),
                record(2, code='def average(values):\n return sum(values)/len(values)'),
                record(3, code='def constant():\n return 914')]
        splits, _ = group_and_split(rows)
        matches = [item for items in splits.values() for item in items if item['upstream_task_id'] in (1, 2)]
        self.assertEqual(len({item['group_id'] for item in matches}), 1)


if __name__ == '__main__':
    unittest.main()
