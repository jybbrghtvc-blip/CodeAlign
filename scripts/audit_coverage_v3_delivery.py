"""CPU-only independent reconstruction and ZIP acceptance for frozen coverage-v3.

Run only after the coordinator freezes final outputs. Never imports a model,
trainer, evaluator, or supplied program. Dataset/candidate code is parsed as AST.
This validates persisted execution evidence; it does not replay the sandbox.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile
import numpy as np
from audit_coverage_v3_training import Inputs, fingerprint, require, sha256

ABORTED = {'timeout','resource_limit','output_limit','invalid_output','process_error'}


def signature(code):
    declarations=[]
    def arguments(a):
        return (tuple(x.arg for x in a.posonlyargs),tuple(x.arg for x in a.args),
                a.vararg.arg if a.vararg else None,tuple(x.arg for x in a.kwonlyargs),a.kwarg.arg if a.kwarg else None)
    def visit(node,scope):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            declarations.append((scope+(node.name,),type(node).__name__,arguments(node.args)))
            return
        if isinstance(node,ast.ClassDef):
            scope=scope+(node.name,);declarations.append((scope,'ClassDef',()))
            for child in node.body:visit(child,scope)
            return
        for child in ast.iter_child_nodes(node):visit(child,scope)
    visit(ast.parse(code),())
    return tuple(sorted(declarations,key=repr))


def extract(response):
    code=response.strip()
    if not code:return 'empty_output',''
    if '```' in code:
        match=re.fullmatch(r'```(?:python|py)?[ \t]*\n(.*?)\n```',code,re.DOTALL)
        if not match or '```' in match.group(1):return 'format_error',''
        code=match.group(1).strip()
    if not code:return 'empty_output',''
    try:ast.parse(code)
    except (SyntaxError,ValueError):return 'syntax_error',code
    return 'parsed',code


def phase_status(phases):
    require(all(x.get('phase') in ('setup','call','teardown') and x.get('outcome') in ('passed','failed','skipped') and
                x.get('error_kind') in (None,'test_failure','runtime_error') for x in phases),'Invalid pytest phase')
    if not phases or len({x['phase'] for x in phases})!=len(phases):return 'incomplete_execution'
    if any(x.get('wasxfail') and x['outcome']=='skipped' for x in phases):return 'xfail'
    if any(x.get('wasxfail') and x['outcome']=='passed' for x in phases) or any(x.get('strict_xpass') for x in phases):return 'xpass'
    if any(x['outcome']=='failed' and x.get('error_kind')=='runtime_error' for x in phases):return 'runtime_error'
    if any(x['outcome']=='failed' for x in phases):return 'test_failure'
    if any(x['outcome']=='skipped' for x in phases):return 'skipped'
    return 'pass' if [x['phase'] for x in phases]==['setup','call','teardown'] and all(x['outcome']=='passed' for x in phases) else 'incomplete_execution'


def pytest_grade(execution,source):
    if execution['status'] in ABORTED:
        require(execution.get('nodes')==[] and execution.get('all_collected_passed') is False and
                execution.get('requested_all_passed') is False,'Aborted worker has pass credit')
        return execution['status'],False
    nodes=execution['nodes'];ids=[x['node_id'] for x in nodes]
    require(execution['schema_version']==1 and execution['backend']=='pytest' and execution['pytest_version']=='9.0.3' and
            len(ids)==len(set(ids)) and execution['collected_node_ids']==ids and execution['selected_node_ids']==ids and
            execution['missing_node_ids']==[] and execution['scope']=='all','Incomplete pytest collection/selection')
    grades=[phase_status(x['phases']) for x in nodes]
    require(all(x['status']==status and x['passed'] is (status=='pass') for x,status in zip(nodes,grades)),'Pytest node grade differs from phase evidence')
    if execution['collection_errors'] or execution['collection_skips']:status='collection_error'
    elif not ids:status='no_tests'
    elif 'runtime_error' in grades:status='runtime_error'
    elif 'test_failure' in grades:status='test_failure'
    elif all(x=='pass' for x in grades) and execution['exit_code']==0:status='pass'
    else:status='not_passed'
    require(execution['status']==status and execution['requested_all_passed'] is (status=='pass') and
            execution['all_collected_passed'] is (bool(nodes) and status=='pass' and all(x=='pass' for x in grades)),
            'Pytest aggregate differs from actual phases')
    if ids!=source['reference_node_ids']:status='collection_changed'
    return status,any(x['node_id']==source['public_node_id'] and grade=='pass' for x,grade in zip(nodes,grades))


def mbpp_grade(execution,total):
    tests=execution['tests'];status=execution['status']
    if status in ABORTED:
        require(tests==[],'Aborted assertion worker has test credit')
        return status,{}
    require(execution['schema_version']==1,'Unexpected assertion worker schema')
    if len(tests)==1 and tests[0]['index'] is None:
        require(status==tests[0]['status'] and status in ('runtime_error','unsupported_dependency'),'Invalid module/setup failure')
        return status,{}
    require([x['index'] for x in tests]==list(range(total)) and total>0 and
            all(x['status'] in ('pass','test_failure','runtime_error') for x in tests),'Missing/duplicate assertion results')
    grades=[x['status'] for x in tests]
    derived='runtime_error' if 'runtime_error' in grades else ('test_failure' if 'test_failure' in grades else 'pass')
    require(derived==status,'Assertion worker aggregate differs from checks')
    return derived,{x['index']:x['status'] for x in tests}


def evaluation(inputs,folder):
    folder=Path(folder);report=inputs.json(folder/'report.json');protocol=report['protocol'];digest=fingerprint(protocol)
    require(digest==report['protocol_sha256'] and inputs.json(folder/'protocol.json')=={'sha256':digest,'protocol':protocol},'Evaluation protocol envelope differs')
    config=protocol['config'];is_pytest='dataset_file' in config
    data=Path(config['dataset_file']) if is_pytest else Path(config['dataset_dir'])/'valid.jsonl'
    manifest_path=data.with_name(data.stem+'_manifest.json') if is_pytest else data.with_name('manifest.json')
    manifest=inputs.json(manifest_path,protocol['data_manifest_sha256'] if is_pytest else protocol['dataset_manifest_sha256'])
    source=inputs.rows(data,manifest['file_sha256'] if is_pytest else protocol['dataset_sha256'])
    rows=inputs.rows(folder/'results.jsonl',report['results_sha256'])
    require(config['temperature']==0 and config['attempts_per_task']==1 and config['max_tokens']==512 and config['max_prompt_tokens']==2048,
            'Unexpected final decoding population')
    require(len(rows)==len(source)==len(report['per_task']) and [x['task_id'] for x in rows]==[x['task_id'] for x in source] and
            len({x['task_id'] for x in rows})==len(rows),'Evaluation incomplete/repeated/row order changed')
    for row,original,short in zip(rows,source,report['per_task']):
        require(row['protocol_sha256']==digest and all(row.get(k)==v for k,v in short.items()),'Per-task report differs from journal')
        cache_name=fingerprint(row['task_id']) if is_pytest else row['task_id'].replace('/','_')
        cache=inputs.json(folder/'generations'/(cache_name+'.json'))
        require(all(row.get(k)==v for k,v in cache.items()) and cache['protocol_sha256']==digest and
                1<=cache['generation_tokens']<=512,'Raw candidate cache differs from journal')
        if is_pytest:
            require(cache['generation_sha256']==fingerprint({k:v for k,v in cache.items() if k!='generation_sha256'}),'Raw pytest candidate envelope differs')
        require(row['response_sha256']==hashlib.sha256(row['response'].encode()).hexdigest() and
                row['code_sha256']==hashlib.sha256(row['code'].encode()).hexdigest(),'Candidate response/code hash differs')
        status,code=extract(row['response'])
        if status=='parsed' and (len(original['mutation']['code'])>100000 or len(code)>100000 or signature(original['mutation']['code'])!=signature(code)):
            status='interface_error'
            if not is_pytest:code=''
        if row['finish_reason']=='generation_timeout':status='generation_timeout'
        execution=row['execution']
        if status=='parsed':
            require(execution is not None,'Parsed candidate missing execution')
            if is_pytest:
                status,public=pytest_grade(execution,original);flags={'public_passed':public}
            else:
                n=len(original['source_tests']);extra=len(original['extra_tests'])
                status,checks=mbpp_grade(execution,n+extra)
                flags={'public_passed':checks.get(original['public_test_index'])=='pass',
                       'source_passed':all(checks.get(i)=='pass' for i in range(n)),
                       'extra_passed':all(checks.get(i)=='pass' for i in range(n,n+extra))}
        else:
            require(execution is None,'Non-executable candidate has execution')
            flags={'public_passed':False} if is_pytest else {'public_passed':False,'source_passed':False,'extra_passed':not original['extra_tests']}
        require(row['status']==status and row['code']==code and all(row[k] is v for k,v in flags.items()),'Rebuilt candidate grade/code differs from journal')
        if not is_pytest:
            require(row['failed_checks']==([] if execution is None else [x for x in execution['tests'] if x['status']!='pass']),'Failed assertion list differs')
    summary=report['summary'];passed=sum(x['status']=='pass' for x in rows)
    require(summary['complete'] is True and summary['planned_tasks']==summary['evaluated_tasks']==len(rows) and
            summary['all_checks_passed']==passed and summary['single_attempt_success_rate']==passed/len(rows) and
            summary['status_counts']==dict(Counter(x['status'] for x in rows)),'Summary differs from actual candidate grades')
    return {x['task_id']:x['status']=='pass' for x in rows},protocol


def score(vector,ids):
    require(len(ids)==len(set(ids)) and set(ids)<=vector.keys(),'Primary mask missing/repeated')
    return sum(vector[x] for x in ids)


def paired(reference,candidate,ids):
    difference=np.array([int(candidate[x])-int(reference[x]) for x in ids],dtype=np.int8)
    rng=np.random.default_rng(20261030)
    draws=rng.integers(0,len(ids),size=(10000,len(ids)))
    means=np.sum(difference[draws],axis=1)/len(ids)
    interval=np.quantile(means,[.025,.975])*100
    return {'count':len(ids),'reference_passed':score(reference,ids),'candidate_passed':score(candidate,ids),
            'wins':int((difference==1).sum()),'losses':int((difference==-1).sum()),'unchanged':int((difference==0).sum()),
            'gain_percentage_points':float(difference.mean()*100),'paired_bootstrap_95_percentile_pp':[float(x) for x in interval]}


def audit(root,zip_path=None):
    inputs=Inputs(root);saved=inputs.json('reports/coverage_v3/final_registry.json');registry=saved['registry']
    require(fingerprint(registry)==saved['sha256'],'Registry fingerprint differs')
    result=inputs.json('reports/coverage_v3/results.json')
    require(result['registry_sha256']==saved['sha256'],'Results are not for frozen registry')
    quality=inputs.json('configs/coverage_v3/quality_filter.json',registry['quality_filter_sha256'])
    inputs.bind('configs/coverage_v3/experiment_plan_reviewed.json',registry['plan_sha256'])
    ids=quality['cohorts']['final']['primary_task_ids'];require(len(ids)==192,'Primary final denominator changed')
    require(len(quality['cohorts']['dev']['primary_task_ids'])==96,'Primary development denominator changed')
    selected=registry['selected_models']
    require(len(selected)==len(set(selected))==3 and {registry['models'][x]['seed'] for x in selected}=={42,7,2026},'Selected seed set changed')
    require(registry['models'][selected[0]]['seed']==42,'Default selected pointer is not predeclared seed42')
    vectors={};evidence=[]
    for name,model in registry['models'].items():
        if model['adapter_path'] is not None:inputs.bind(Path(model['adapter_path'])/'adapters.safetensors',model['adapter_sha256'])
        if not model.get('evaluate_final'):continue
        vectors[name]={}
        for cohort in ('pytest_final','mbpp_final'):
            folder=Path(model['output_root'])/cohort
            rows,protocol=evaluation(inputs,folder)
            require((None if protocol['adapter_files_sha256'] is None else protocol['adapter_files_sha256']['adapters.safetensors'])==model['adapter_sha256'],'Final candidate weight identity differs')
            population=ids if cohort=='pytest_final' else list(rows)
            require(len(rows)==(200 if cohort=='pytest_final' else 92) and len(population)==(192 if cohort=='pytest_final' else 92),'Final cohort denominator differs')
            dataset=Path(protocol['config']['dataset_file']) if cohort=='pytest_final' else Path(protocol['config']['dataset_dir'])/'valid.jsonl'
            inputs.bind(dataset,registry['final_dataset_sha256']['pytest200' if cohort=='pytest_final' else 'mbpp92'])
            for label,pop in [('primary',population),('inclusive',list(rows))]:
                actual=result['models'][name][cohort][label]
                require(actual['passed']==score(rows,pop) and actual['count']==len(pop) and actual['success_rate']==score(rows,pop)/len(pop),'Published final score differs from recomputation')
            vectors[name][cohort]=rows;evidence.append({'model':name,'cohort':cohort,'count':len(population),'passed':score(rows,population)})
    comparisons={}
    for name,by_cohort in vectors.items():
        if name=='retained':continue
        comparisons[name]={}
        for cohort,rows in by_cohort.items():
            population=ids if cohort=='pytest_final' else list(vectors['retained'][cohort])
            actual=paired(vectors['retained'][cohort],rows,population)
            published=result['comparisons_to_retained'][name][cohort]
            require(all(published[k]==v for k,v in actual.items()) and published['bootstrap_seed']==20261030 and published['bootstrap_replicates']==10000,
                    'Published paired task bootstrap differs')
            comparisons[name][cohort]=actual
    tests={name:{'primary192_improves':comparisons[name]['pytest_final']['candidate_passed']>comparisons[name]['pytest_final']['reference_passed'],
                 'primary192_ci_lower_positive':comparisons[name]['pytest_final']['paired_bootstrap_95_percentile_pp'][0]>0,
                 'mbpp_final_guard':comparisons[name]['mbpp_final']['candidate_passed']>=comparisons[name]['mbpp_final']['reference_passed']-1} for name in selected}
    require(result['promotion']['per_model_conditions']==tests,'Promotion per-model guards differ')
    gate=result['gate'];require(gate['count']==41 and gate['retained_passed']==22 and len(gate['selected_passed'])==3,'Gate denominator/baseline changed')
    gate_passes=[];dev_totals=[];legacy_passes=[]
    fixed_data={'mbpp_gate':('data/coverage_v3_mbpp_gate/valid.jsonl','d078de55f07a178f9a6a913894d7e673c42abcd297f199564c5ca1bf07e707f4',41),
                'pytest_dev':('data/coverage_v3_prepared_v2/dev.jsonl','733d62f1a26d736d40c100866f3cfadb223b2e7a5ad6cae7c5aa847922f9866a',100),
                'legacy_dev':('data/coverage_v3_legacy_dev/valid.jsonl','4fb42f1fa913fa690446a1fdae0e57b03cade6fa2ac0e240053073b711e9d97e',119)}
    for name in selected:
        controls={}
        for cohort,(path,expected,count) in fixed_data.items():
            controls[cohort],protocol=evaluation(inputs,Path(registry['models'][name]['output_root'])/cohort)
            require(len(controls[cohort])==count and protocol['adapter_files_sha256']['adapters.safetensors']==registry['models'][name]['adapter_sha256'],'Gate/development population or model differs')
            actual_path=Path(protocol['config']['dataset_file']) if cohort=='pytest_dev' else Path(protocol['config']['dataset_dir'])/'valid.jsonl'
            require(str(actual_path)==path,'Different gate/development source population')
            inputs.bind(path,expected)
        gate_passes.append(score(controls['mbpp_gate'],list(controls['mbpp_gate'])))
        old=score(controls['legacy_dev'],list(controls['legacy_dev']));legacy_passes.append(old)
        dev_totals.append(score(controls['pytest_dev'],quality['cohorts']['dev']['primary_task_ids'])+old)
    require(gate['selected_passed']==gate_passes and gate['selected_development_primary_totals']==dev_totals,'Gate/development result differs from independent candidate reconstruction')
    actual_gate=sum(x>22 for x in gate_passes)>=2 and min(gate_passes)>=21 and min(dev_totals)>120 and min(legacy_passes)>=71
    require(gate['passed']==actual_gate,'Gate boolean differs')
    promote=actual_gate and all(all(x.values()) for x in tests.values())
    require(result['promotion']['passed']==promote and result['promotion']['default_model']==(selected[0] if promote else 'retained'),'Default/promotion decision differs')
    default=result['promotion']['default_model']
    if zip_path is None:
        inputs.unchanged()
        return {'schema_version':1,'status':'pass','scope':'Mandatory pre-export independent reconstruction of complete phases/assertions, fixed populations, paired statistics and promotion','registry_sha256':saved['sha256'],'audit_script_sha256':sha256(__file__),'models':evidence,'default_model':default,'inputs_sha256':dict(sorted(inputs.files.items()))}
    root_pointer=inputs.json('DEFAULT_MODEL.json')
    require(root_pointer['model']==default and root_pointer['adapter_path']==registry['models'][default]['adapter_path'] and
            root_pointer['adapter_sha256']==registry['models'][default]['adapter_sha256'] and root_pointer['promotion_passed']==promote and
            root_pointer['source_registry_sha256']==saved['sha256'],'Root default pointer differs')
    package=inputs.bind(zip_path);receipt=inputs.json('reports/coverage_v3/release_package.json')
    require(receipt['complete'] is True and receipt['sha256']==sha256(package) and receipt['bytes']==package.stat().st_size and
            receipt['default_model']==default and receipt['registry_sha256']==saved['sha256'],'ZIP receipt differs')
    with zipfile.ZipFile(package) as archive:
        members=archive.namelist();require(len(members)==len(set(members)) and archive.testzip() is None,'Duplicate/corrupt ZIP member')
        require(all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in members),'Unsafe ZIP path')
        envelope=json.loads(archive.read('release_manifest.json'));manifest=envelope['manifest']
        require(fingerprint(manifest)==envelope['sha256'] and manifest['registry_sha256']==saved['sha256'] and manifest['default_model']==default and
                set(members)==set(manifest['files_sha256'])|{'release_manifest.json'} and receipt['members']==len(members),'ZIP manifest identity differs')
        for name,expected in manifest['files_sha256'].items():require(hashlib.sha256(archive.read(name)).hexdigest()==expected,'ZIP member hash differs: '+name)
        require(set(manifest['model_labels'])=={name for name,m in registry['models'].items() if m['adapter_path'] is not None},'ZIP model-label set differs')
        require(manifest['base_weights_included'] is False and manifest['raw_datasets_included'] is False and manifest['optimizer_included'] is False and
                not any(x.endswith('.npz') or x.startswith('data/') or Path(x).name=='model.safetensors' for x in members),'Unexpected raw/base/optimizer payload')
        pointer=json.loads(archive.read('default_model.json'))
        require(pointer=={'model':default,'adapter_path':'models/'+default,'adapter_sha256':registry['models'][default]['adapter_sha256'],'promotion_passed':promote},'ZIP default pointer differs')
        for name,model in registry['models'].items():
            if model['adapter_path'] is None:continue
            for filename in ('adapters.safetensors','adapter_config.json','protocol.json','report.json'):
                expected_path=inputs.bind(Path(model['adapter_path'])/filename)
                require(archive.read('models/'+name+'/'+filename)==expected_path.read_bytes(),'ZIP model/provenance differs from source')
        for filename in ('results.json','development_results.json','final_registry.json','training_artifact_audit.json','data_pipeline_review.json','data_pipeline_review.md','training_clearance.json','published_training_source.json'):
            require(archive.read('reports/'+filename)==inputs.bind(Path('reports/coverage_v3')/filename).read_bytes(),'ZIP report differs from source')
        for name,model in registry['models'].items():
            if not model.get('evaluate_final'):continue
            for cohort in ('pytest_final','mbpp_final'):
                for filename in ('report.json','protocol.json','results.jsonl'):
                    require(archive.read('evaluations/'+name+'/'+cohort+'/'+filename)==inputs.bind(Path(model['output_root'])/cohort/filename).read_bytes(),'ZIP evaluation differs from root')
    inputs.unchanged()
    return {'schema_version':1,'status':'pass','scope':'Independent CPU-only saved execution-grade/statistics/package reconstruction; no model or sandbox execution',
            'registry_sha256':saved['sha256'],'audit_script_sha256':sha256(__file__),'models':evidence,'default_model':default,
            'zip_sha256':receipt['sha256'],'inputs_sha256':dict(sorted(inputs.files.items())),
            'limitations':['No new performance tuning or source semantic review.','Persisted phase/check records are validated, not executed again.','Three seeds share the same192/92 task populations.']}



def self_test():
    import copy
    import unittest
    class DeliveryTests(unittest.TestCase):
        def test_assertion_coverage_and_aggregate(self):
            passed={'schema_version':1,'status':'pass','tests':[{'index':i,'status':'pass'} for i in range(6)]}
            self.assertEqual(mbpp_grade(passed,6),('pass',{i:'pass' for i in range(6)}))
            with self.assertRaises(ValueError):mbpp_grade(passed,7)
            bad=copy.deepcopy(passed);bad['tests'][3]['status']='test_failure'
            with self.assertRaises(ValueError):mbpp_grade(bad,6)
        def test_pytest_requires_real_complete_phases(self):
            phases=[{'phase':p,'outcome':'passed','error_kind':None} for p in ['setup','call','teardown']]
            node={'node_id':'test_solution.py::test_one','status':'pass','passed':True,'phases':phases}
            execution={'schema_version':1,'backend':'pytest','pytest_version':'9.0.3','nodes':[node],
                       'collected_node_ids':[node['node_id']],'selected_node_ids':[node['node_id']],
                       'missing_node_ids':[],'scope':'all','collection_errors':[],'collection_skips':[],
                       'exit_code':0,'status':'pass','requested_all_passed':True,'all_collected_passed':True}
            source={'reference_node_ids':[node['node_id']],'public_node_id':node['node_id']}
            self.assertEqual(pytest_grade(execution,source),('pass',True))
            for replacement in ([],phases[:2],phases+[phases[-1]],phases[:1]+[{'phase':'call','outcome':'skipped','error_kind':None}]+phases[-1:]):
                bad=copy.deepcopy(execution);bad['nodes'][0]['phases']=replacement
                with self.assertRaises(ValueError):pytest_grade(bad,source)
            empty=copy.deepcopy(execution);empty.update(nodes=[],collected_node_ids=[],selected_node_ids=[])
            with self.assertRaises(ValueError):pytest_grade(empty,source)
        def test_extraction_and_interface_are_static(self):
            self.assertEqual(extract('```python\ndef f(): return 1\n```'),('parsed','def f(): return 1'))
            self.assertEqual(extract('prefix\n```python\nx=1\n```'),('format_error',''))
            self.assertEqual(signature('def f(x): return 1'),signature('def f(x): return 2'))
            self.assertNotEqual(signature('def f(x): return 1'),signature('def f(y): return 1'))
        def test_pairing_denominator_and_reproducibility(self):
            before={str(i):i<3 for i in range(8)};after={str(i):i in [1,2,3,4,5] for i in range(8)}
            row=paired(before,after,list(before))
            self.assertEqual((row['count'],row['wins'],row['losses'],row['gain_percentage_points']),(8,3,1,25.))
            self.assertEqual(row,paired(before,after,list(before)))
            self.assertEqual(row['paired_bootstrap_95_percentile_pp'],[-25.,75.])
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DeliveryTests))
    require(result.wasSuccessful(),'Independent delivery CPU fixtures failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--zip',type=Path,default=Path('outputs/coverage_v3_release.zip'))
    parser.add_argument('--report',type=Path);args=parser.parse_args()
    if args.self_test:
        self_test()
        if args.root is None:return
    require(args.root is not None and args.report is not None,'Actual acceptance requires --root and --report')
    result=audit(args.root,args.zip)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'default_model':result['default_model'],'zip_sha256':result['zip_sha256']}))


if __name__=='__main__':main()
