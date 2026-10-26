import tempfile
import unittest
from pathlib import Path

from codealign.import_audit import import_bindings, missing_import_candidates, used_import_bindings


class ImportAuditTests(unittest.TestCase):
    def test_aliases_and_dotted_modules(self):
        source = 'import math as m\nimport os.path\nfrom itertools import combinations as comb\nx=m.pi'
        self.assertEqual(import_bindings(source), {'m': 'math', 'os': 'os.path', 'comb': 'itertools.combinations'})
        self.assertEqual(used_import_bindings(source), ['m'])

    def test_only_loaded_unbound_source_imports_are_flagged(self):
        source = 'import math\nimport sys\ndef f(): return math.pi'
        self.assertEqual(missing_import_candidates(source, 'def f(): return math.pi'), ['math'])
        self.assertEqual(missing_import_candidates(source, 'def f(): return 3.14'), [])
        self.assertEqual(missing_import_candidates(source, 'import math\ndef f(): return math.pi'), [])

    def test_alternative_definitions_and_parameters_are_respected(self):
        source = 'from itertools import groupby\ndef f(xs): return groupby(xs)'
        self.assertEqual(missing_import_candidates(source, 'def f(groupby, xs): return groupby(xs)'), [])
        self.assertEqual(missing_import_candidates(source, 'def groupby(xs): return xs\ndef f(xs): return groupby(xs)'), [])

    def test_static_analysis_never_executes_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'must_not_exist'
            source = f"import math\nopen({str(path)!r}, 'w').write('bad')"
            self.assertEqual(import_bindings(source), {'math': 'math'})
            self.assertEqual(missing_import_candidates('import math', source), [])
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
