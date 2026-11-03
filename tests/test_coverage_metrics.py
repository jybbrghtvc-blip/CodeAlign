import unittest
from codealign.coverage_metrics import task_score,paired_comparison


class CoverageMetricsTests(unittest.TestCase):
    def test_exposed_answer_rows_are_not_in_primary_denominator(self):
        rows={'clean1':{'status':'pass'},'clean2':{'status':'runtime_error'},'leaking':{'status':'pass'}}
        self.assertEqual(task_score(rows,['clean1','clean2'])['success_rate'],.5)
        self.assertEqual(task_score(rows)['passed'],2)
        with self.assertRaises(ValueError):task_score(rows,['clean1','missing'])
        with self.assertRaises(ValueError):task_score(rows,['clean1','clean1'])
    def test_pairing_uses_same_tasks_and_counts_wins_losses(self):
        a={str(i):{'status':'pass' if i<2 else 'test_failure'} for i in range(4)}
        b={str(i):{'status':'pass' if i in [1,2,3] else 'test_failure'} for i in range(4)}
        r=paired_comparison(a,b,a,replicates=1000)
        self.assertEqual((r['wins'],r['losses'],r['gain_percentage_points']),(2,1,25.))
        self.assertEqual(r,paired_comparison(a,b,a,replicates=1000))
        with self.assertRaises(ValueError):paired_comparison(a,b,['0','absent'])
    def test_repeated_seed_is_not_an_independent_task(self):
        a={'one':{'status':'pass'}}
        with self.assertRaises(ValueError):paired_comparison(a,a,['one','one'])

if __name__=='__main__':unittest.main()
