import unittest
from codealign.source_leakage import reference_leaks


class SourceLeakageTests(unittest.TestCase):
    ref='def trailing_zeros(n):\n count=0\n while n>=5:\n  n//=5\n  count+=n\n return count'
    def test_complete_implementation_in_question_is_rejected(self):
        self.assertTrue(reference_leaks('Write a function.\n```python\n'+self.ref+'\n```',self.ref))
    def test_documentation_and_annotations_do_not_hide_copied_body(self):
        q='Here is an implementation:\n```python\ndef trailing_zeros(n: int)->int:\n """Answer."""\n count=0\n while n>=5:\n  n//=5\n  count+=n\n return count\n```'
        self.assertTrue(reference_leaks(q,self.ref))
    def test_stub_and_example_calls_are_not_answers(self):
        q='```python\ndef trailing_zeros(n):\n pass\n```\nExample: trailing_zeros(10)==2'
        self.assertEqual(reference_leaks(q,self.ref),[])
    def test_unfenced_function_copy_is_detected(self):
        self.assertTrue(reference_leaks('Implement this.\n'+self.ref+'\nEnd of example.',self.ref))
    def test_unrelated_implementation_is_not_a_copy(self):
        self.assertEqual(reference_leaks('```python\ndef f(n):\n return n+1\n```',self.ref),[])

if __name__=='__main__':unittest.main()
