import copy
import unittest
from codealign.evaluation import fingerprint,text_sha256
from scripts.evaluate_coverage_v3 import verify_generation,verify_journal


class CoverageEvaluationTests(unittest.TestCase):
    def sample(self):
        response='```python\ndef f(x):\n    return x+1\n```'
        g={'protocol_sha256':'p','prompt_tokens_sha256':fingerprint([1,2]),'prompt_tokens':2,'response':response,'response_sha256':text_sha256(response),'generation_tokens':20,'generation_seconds':.2,'finish_reason':'stop','peak_mlx_memory_bytes':100}
        g['generation_sha256']=fingerprint(g)
        row={'task_id':'task','group_id':'group','mutation':{'code':'def f(x):\n return x-1'},'reference_node_ids':['test_solution.py::test_f'],'public_node_id':'test_solution.py::test_f'}
        execution={'schema_version':1,'backend':'pytest','pytest_version':'9.0.3','exit_code':0,'scope':'all','status':'pass','collected_node_ids':row['reference_node_ids'],'selected_node_ids':row['reference_node_ids'],'missing_node_ids':[],'nodes':[{'node_id':row['public_node_id'],'status':'pass','passed':True,'phases':[{'phase':p,'outcome':'passed'} for p in ['setup','call','teardown']]}],'collection_errors':[],'collection_skips':[],'requested_all_passed':True,'all_collected_passed':True}
        code='def f(x):\n    return x+1'
        result={**g,'task_id':'task','group_id':'group','status':'pass','public_passed':True,'code':code,'code_sha256':text_sha256(code),'execution':execution}
        return row,g,result

    def test_consistent_cache_and_real_pytest_credit(self):
        row,g,result=self.sample();verify_generation(g,[1,2],'p');verify_journal(result,row,g,{'max_nodes':64})

    def test_modified_response_or_prompt_is_rejected(self):
        row,g,result=self.sample();g['response']+='x'
        with self.assertRaises(ValueError):verify_generation(g,[1,2],'p')
        row,g,result=self.sample()
        with self.assertRaises(ValueError):verify_generation(g,[1,3],'p')

    def test_skipped_or_missing_phase_cannot_be_relabelled_pass(self):
        for change in ['skipped','missing']:
            row,g,result=self.sample()
            phases=result['execution']['nodes'][0]['phases']
            if change=='skipped':phases[1]['outcome']='skipped'
            else:phases.pop()
            with self.subTest(change=change),self.assertRaises(ValueError):verify_journal(result,row,g,{'max_nodes':64})

    def test_journal_cannot_replace_raw_response_or_grade(self):
        row,g,result=self.sample();result['response']='def f(x): return 0'
        with self.assertRaises(ValueError):verify_journal(result,row,g,{'max_nodes':64})
        row,g,result=self.sample();result['status']='test_failure'
        with self.assertRaises(ValueError):verify_journal(result,row,g,{'max_nodes':64})


if __name__=='__main__':unittest.main()
