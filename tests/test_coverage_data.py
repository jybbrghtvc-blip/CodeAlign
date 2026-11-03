import ast
import unittest
from codealign.coverage_data import public_checks, group_records, static_record
from codealign.data import code_shingles
from codealign.evaluation import fingerprint


class CoverageDataTests(unittest.TestCase):
    def test_public_test_does_not_leak_hidden_helper_or_fixture(self):
        text='from solution import f\nimport pytest\nSECRET=7\ndef helper(): return 3\ndef test_ok():\n assert f(2)==3\ndef test_hidden():\n assert f(SECRET)==helper()\ndef test_fixture(tmp_path):\n assert f(tmp_path)==0\n@pytest.mark.parametrize("x",[1,2])\ndef test_parameter(x):\n assert f(x)==2\n'
        found=public_checks(text)
        self.assertEqual([r['node_id'] for r in found],['test_solution.py::test_ok'])
        self.assertNotIn('SECRET',found[0]['check'])
        self.assertNotIn('def helper',found[0]['check'])

    def test_prefix_join_matches_full_jaccard_scan(self):
        records=[]
        for i in range(90):
            code=f'def f(x):\n total={i%7}\n for n in x:\n  if n>{i%9}: total += n*{i%3+1}\n return total+{i%4}\n'
            records.append(dict(task_id=str(i),reference_code=code,seed_keys=[],prompt_fingerprint=fingerprint(str(i)),code_fingerprint=fingerprint(ast.dump(ast.parse(code)))))
        sets=[code_shingles(r['reference_code']) for r in records]
        expected=sum(bool(a|b) and len(a&b)/len(a|b)>=.85 for i,a in enumerate(sets) for b in sets[:i])
        result=group_records(records)
        self.assertEqual(result['near_clone_edges'],expected)
        for i,a in enumerate(sets):
            for j,b in enumerate(sets[:i]):
                if a|b and len(a&b)/len(a|b)>=.85:
                    self.assertEqual(records[i]['group_id'],records[j]['group_id'])
                    self.assertEqual(records[i]['partition_role'],records[j]['partition_role'])

    def test_excluded_source_must_still_connect_lineage(self):
        def raw(name,code,seeds):
            return {'question_id':name,'question':name,'solution':code,'test':'from solution import f\ndef test_f():\n assert f(1)==2','metadata':{'seed_ids':repr(seeds)},'subset':'origin','gpt_difficulty':'easy'}
        a=raw('a','def f(x): return x+1',['1'])
        bridge=raw('bridge','import unavailable_dependency\ndef h(): return 0',['1','2'])
        c=raw('c','def g(xs):\n for v in xs: yield str(v).upper()',['2'])
        with self.assertRaises(ValueError):static_record(bridge,{})
        full=[static_record(r,{},apply_profile=False) for r in [a,bridge,c]]
        group_records(full)
        self.assertEqual(full[0]['group_id'],full[2]['group_id'])
        self.assertEqual(full[0]['partition_role'],full[2]['partition_role'])
        projected=[r for r in full if r['task_id'].split('/')[-1]!='bridge']
        self.assertEqual(len({r['group_id'] for r in projected}),1)

    def test_shared_seed_never_crosses_roles(self):
        a={'task_id':'a','reference_code':'def a(x): return x+4','seed_keys':['source:1'],'prompt_fingerprint':'a','code_fingerprint':'a'}
        b={'task_id':'b','reference_code':'def b(x):\n yield from reversed(x)','seed_keys':['source:1'],'prompt_fingerprint':'b','code_fingerprint':'b'}
        group_records([a,b])
        self.assertEqual(a['group_id'],b['group_id'])
        self.assertEqual(a['partition_role'],b['partition_role'])


if __name__=='__main__':unittest.main()
