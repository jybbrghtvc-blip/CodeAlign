import unittest

from codealign.repair_focus import edit_spans, focus_mask
from codealign.training_data import encode_completion


class CharacterTokenizer:
    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        prefix = 'U:' + messages[0]['content'] + '\nA:'
        text = prefix if len(messages) == 1 else prefix + messages[1]['content'] + '<eos>'
        return [ord(c) for c in text] if tokenize else text

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text], 'offset_mapping': [(i, i + 1) for i in range(len(text))]}


class RepairFocusTests(unittest.TestCase):
    def changed_text(self, correct, buggy):
        return [correct[start:end] for start, end in edit_spans(correct, buggy)]

    def test_operator_location_ignores_formatting(self):
        self.assertEqual(self.changed_text('def f(x):\n  return (x + 1)', 'def f(x):\n    return x - 1'), ['+'])
        self.assertEqual(self.changed_text('def f(x):\n return x >= 2', 'def f(x):\n return x > 2'), ['>='])

    def test_integer_and_unicode_byte_offsets(self):
        self.assertEqual(self.changed_text('def f():\n s="中文"; return 1', 'def f():\n s="中文"; return 2'), ['1'])
        self.assertEqual(self.changed_text('def f():\n s="中文"; return 1 + 2', 'def f():\n s="中文"; return 1 - 2'), ['+'])

    def test_nested_and_chained_operators(self):
        self.assertEqual(self.changed_text('def f(a,b): return (a+1) * b', 'def f(a,b): return (a+1) + b'), ['*'])
        self.assertEqual(self.changed_text('def f(a,b,c): return a < b <= c', 'def f(a,b,c): return a < b < c'), ['<='])

    def test_unsupported_or_multiple_edits_are_rejected(self):
        for correct, buggy in [('x=1', 'x=1'), ('x=1+2', 'x=2-2'), ('def f(): return 1', 'def g(): return 1')]:
            with self.assertRaises(ValueError):
                edit_spans(correct, buggy)

    def test_raw_and_fenced_masks_exclude_prompt_wrapper_and_eos(self):
        tokenizer = CharacterTokenizer()
        correct, buggy = 'def f(x):\n return x >= 2', 'def f(x):\n return x > 2'
        for prefix, suffix in [('', ''), ('```python\n', '\n```')]:
            encoded = encode_completion(tokenizer, 'prompt >= 2', prefix + correct + suffix, 1024)
            mask = focus_mask(tokenizer, 'prompt >= 2', correct, buggy, encoded, prefix, suffix)
            selected = ''.join(chr(t) for t, on in zip(encoded['tokens'][1:], mask) if on)
            self.assertEqual(selected, '>=')
            self.assertEqual(len(mask), len(encoded['mask']))
            self.assertTrue(all(not on or encoded['mask'][i] for i, on in enumerate(mask)))

    def test_offset_ids_must_match_real_training_tokens(self):
        tokenizer = CharacterTokenizer()
        correct, buggy = 'x = 1', 'x = 2'
        encoded = encode_completion(tokenizer, 'question', correct, 1024)
        encoded['tokens'][-1] = 999
        with self.assertRaises(ValueError):
            focus_mask(tokenizer, 'question', correct, buggy, encoded)


if __name__ == '__main__':
    unittest.main()
