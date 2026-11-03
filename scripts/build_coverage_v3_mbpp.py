"""Qualify all statically accepted nonclone MBPP reserves, without model outputs."""
import argparse
import ast
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.confirmation import make_example
from codealign.coverage_data import rank
from codealign.data import code_shingles
from codealign.evaluation import file_sha256,fingerprint,text_sha256
from codealign.mutations import generate_mutations
from codealign.diverse_mutations import generate_diverse_mutations
from codealign.runner import load_execution_config,run_code


def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def dump(p,v):
    text=json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n';p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_text()!=text:raise ValueError('Frozen artifact changed: '+str(p))
    tmp=p.with_name(p.name+'.pending');tmp.write_text(text);tmp.replace(p)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--role',choices=['gate','final'],required=True);args=parser.parse_args()
    role=args.role;root=Path('data/coverage_v3_mbpp_reserves');path=root/(role+'_source.jsonl')
    ledger_path=Path('configs/coverage_v3/mbpp_'+role+'_review.json');ledger=json.loads(ledger_path.read_text())
    if (file_sha256(path)!=ledger['source_records_sha256'] or file_sha256(root/'manifest.json')!=ledger['source_manifest_sha256'] or file_sha256(root/'selection.json')!=ledger['source_selection_sha256']):raise ValueError('Reviewed reserve source changed')
    rows=read(path);reviews=ledger['records'];expected=80 if role=='gate' else 200
    if len(rows)!=expected or [r['task_id'] for r in rows]!=[r['task_id'] for r in reviews]:raise ValueError('Incomplete source review')
    comparison_paths=['data/mbpp_source/train.jsonl','data/mbpp_source/dev.jsonl','data/mbpp_validation_source/records.jsonl','data/dpo_test_source/records.jsonl']
    if role=='final':comparison_paths.append(str(root/'gate_source.jsonl'))
    prior=[r for p in comparison_paths for r in read(p)];seen=list(prior)
    seen_sets=[code_shingles(r['reference_code']) for r in seen];flags={}
    for row,review in zip(rows,reviews):
        if row['record_hash']!=ledger['source_record_hashes'][row['task_id']]:raise ValueError('Review source identity mismatch')
        if review['decision'] not in ('accept','exclude'):raise ValueError('Unknown source decision')
        if review['decision']=='accept':
            if len(review['extra_tests'])<3:raise ValueError('Need>=3 independent assertions')
            for t in review['extra_tests']:
                tree=ast.parse(t)
                if len(tree.body)!=1 or not isinstance(tree.body[0],ast.Assert):raise ValueError('Extra check must be one assert')
        target=code_shingles(row['reference_code'])
        matches=[old['task_id'] for old,s in zip(seen,seen_sets) if old['prompt_fingerprint']==row['prompt_fingerprint'] or old['code_fingerprint']==row['code_fingerprint'] or (target and s and min(len(target),len(s))/max(len(target),len(s))>=.85 and len(target&s)/len(target|s)>=.85)]
        flags[row['task_id']]=matches;seen.append(row);seen_sets.append(target)
    output=Path('data/coverage_v3_mbpp_'+role);output.mkdir(exist_ok=True);execution=load_execution_config()
    protocol={'role':role,'source_sha256':file_sha256(path),'review_sha256':file_sha256(ledger_path),'selection_sha256':file_sha256(root/'selection.json'),'execution':execution,'comparison_sha256':{p:file_sha256(p) for p in comparison_paths},'clone_threshold':.85,'clone_policy':'Exclude exact prompt/AST or identifier-normalized token-trigram Jaccard>=.85 to all previously seen source records, and earlier source rows in this reserved role; final also excludes every gate source.','mutation_limit_per_family':24,'family_priority':'Coverage-v3 family:task_id hash parity, fallback only if no qualifying first-family mutant.','eligibility':'All accepted nonclone sources whose reference passes source+independent checks, and first mutant has assertion failure and no runtime failure; no model-based replacement.','implementation_sha256':{p:file_sha256(p) for p in ['scripts/build_coverage_v3_mbpp.py','codealign/mutations.py','codealign/diverse_mutations.py','codealign/confirmation.py','codealign/runner.py','codealign/coverage_data.py']}}
    sha=fingerprint(protocol);dump(output/'protocol.json',{'sha256':sha,'protocol':protocol});cache=output/'execution_cache';cache.mkdir(exist_ok=True)
    def execute(row,code,tests):
        request={'code_sha256':text_sha256(code),'tests':tests,'setup':row['test_setup_code'],'execution':execution,'runner_sha256':protocol['implementation_sha256']['codealign/runner.py']};key=fingerprint(request);p=cache/(key+'.json')
        if p.exists():
            saved=json.loads(p.read_text())
            if saved['request_sha256']!=key or saved['result_sha256']!=fingerprint(saved['result']):raise ValueError('Execution cache mismatch')
            return saved['result']
        result=run_code(code,tests,row['test_setup_code'],execution);dump(p,{'request_sha256':key,'result_sha256':fingerprint(result),'result':result});return result
    def qualify(pair):
        row,review=pair;result={'task_id':row['task_id'],'source_record_hash':row['record_hash'],'review_decision':review['decision'],'clone_matches':flags[row['task_id']],'example':None,'mutation_trials':[]}
        if flags[row['task_id']]:result['outcome']='prior_or_reserved_near_clone'
        elif review['decision']=='exclude':result['outcome']='static_review_excluded'
        else:
            checks=row['tests']+review['extra_tests'];reference=execute(row,row['reference_code'],checks);result['reference']=reference
            result['outcome']='reference_failed_independent_checks'
            if reference['status']=='pass':
                result['outcome']='no_qualifying_mutation';families=[('legacy',generate_mutations),('diverse',generate_diverse_mutations)]
                if int(rank('family:'+row['task_id']),16)%2:families.reverse()
                for family,generator in families:
                    for mutation in generator(row['reference_code'],limit=24):
                        source=execute(row,mutation['code'],row['tests']);event={'family':family,'mutation_id':mutation['mutation_id'],'source':source};result['mutation_trials'].append(event)
                        if source['status']!='test_failure':continue
                        combined=execute(row,mutation['code'],checks);event['combined']=combined
                        if combined['status']!='test_failure':continue
                        example=make_example(row,review['extra_tests'],mutation,source,row['group_id']);example['defect_family']=family;result['example']=example;result['outcome']='eligible';break
                    if result['example'] is not None:break
        print(role,row['task_id'],result['outcome'],flush=True);return result
    with ThreadPoolExecutor(max_workers=2) as pool:audits=list(pool.map(qualify,zip(rows,reviews)))
    examples=[r['example'] for r in audits if r['example'] is not None]
    if not examples:raise ValueError('No eligible reserve tasks')
    for name,rs in [('valid.jsonl',examples),('source_audits.jsonl',audits)]:
        content=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rs);p=output/name
        if p.exists() and p.read_text()!=content:raise ValueError('Frozen cohort changed')
        p.write_text(content)
    manifest={'schema_version':1,'purpose':'Coverage-v3 '+role+' MBPP-derived repair cohort; not an official benchmark score','source_training_sha256':file_sha256('data/mbpp_source/train.jsonl'),'task_count':len(examples),'candidate_count':expected,'group_count':len({r['group_id'] for r in examples}),'task_ids':[r['task_id'] for r in examples],'protocol_sha256':sha,'outcome_counts':dict(collections.Counter(r['outcome'] for r in audits)),'file_sha256':{name:file_sha256(output/name) for name in ['valid.jsonl','source_audits.jsonl']},'model_outputs_used_for_selection':False,'limitations':['Static review by an independent agent and finite assertions do not establish universal correctness.','Namespace grouping/clone heuristics do not prove semantic independence or pretraining decontamination.','All eligible reserved sources count; no model-score replacement.']}
    dump(output/'manifest.json',manifest);dump(Path('reports/coverage_v3')/('mbpp_'+role+'_eligibility.json'),manifest)
    print(json.dumps({'role':role,'tasks':len(examples),'outcomes':manifest['outcome_counts']}),flush=True)

if __name__=='__main__':main()
