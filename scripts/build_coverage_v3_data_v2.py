"""Execution-qualify broader repair supervision and untouched pytest cohorts.

No dataset/candidate code executes on this host. Eligibility uses only static
source information and constrained Docker pytest, never model outputs.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.coverage_data import canonical,make_prompt,public_checks,rank
from codealign.evaluation import file_sha256,fingerprint,text_sha256
from codealign.mutations import generate_mutations
from codealign.diverse_mutations import generate_diverse_mutations
from codealign.pytest_runner import load_pytest_config,run_pytest


def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def dump(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if p.exists() and p.read_text()!=text:raise ValueError('Frozen output changed: '+str(p))
    pending=p.with_name(p.name+'.pending');pending.write_text(text);pending.replace(p)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4,choices=range(1,5))
    parser.add_argument('--max-new-groups',type=int)
    args=parser.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('models/qwen2.5-coder-1.5b-instruct-4bit',local_files_only=True,trust_remote_code=False)
    execution=load_pytest_config()
    source=Path('data/coverage_v3_source_v2')
    manifest=json.loads((source/'manifest.json').read_text())
    for name,sha in manifest['file_sha256'].items():
        if file_sha256(source/name)!=sha:raise ValueError('Static source checksum mismatch')
    if file_sha256('codealign/coverage_data.py')!=manifest['helper_sha256']:raise ValueError('Static helper changed')
    records=read(source/'records.jsonl')
    output=Path('data/coverage_v3_prepared_v2');output.mkdir(exist_ok=True)
    targets={'final':200,'dev':100,'preference_reserve':300,'sft':1000}
    protocol={'source_manifest_sha256':file_sha256(source/'manifest.json'),'execution':execution,'target_unique_groups':targets,'lineage_policy':'Full10000 raw-source seed/clone groups precede filtering; exclude full MBPP-overlapping groups; prior-model-scored dev components quarantined todev.', 'execution_cache_reuse':'Exact code/test/trial/runner/image request hashes; old source eligibility/selection decisions never reused.', 'max_sequence_length':1536,'max_completion_tokens':512,'reference_minimum_pytest_nodes':3,'reference_full_runs':2,'mutation_limit_per_family':6,'family_priority':'SHA256 coverage-v3 family:task_id parity, then fallback family','public_check':'First failing self-contained zero-argument undecorated pytest function in source order; its imports and function only. Confirm reference and mutant against this standalone public module as well as full source suite.','selection':'Group hash roles fixed before execution. Each role scans source hash order; choose at most one qualified task per semantic group. Keep first target eligible groups. No model outputs or scores.','implementation_sha256':{p:file_sha256(p) for p in ['scripts/build_coverage_v3_data_v2.py','codealign/coverage_data.py','codealign/pytest_runner.py','codealign/mutations.py','codealign/diverse_mutations.py']},'tokenizer_sha256':{p.name:file_sha256(p) for p in Path('models/qwen2.5-coder-1.5b-instruct-4bit').glob('tokenizer*')}}
    protocol_sha=fingerprint(protocol);dump(output/'protocol.json',{'sha256':protocol_sha,'protocol':protocol})
    cache=output/'execution_cache';cache.mkdir(exist_ok=True)
    audits=output/'source_audits';audits.mkdir(exist_ok=True)
    def execute(code,test,trial=0):
        request={'code_sha256':text_sha256(code),'test_sha256':text_sha256(test),'trial':trial,'execution':execution,'runner_sha256':protocol['implementation_sha256']['codealign/pytest_runner.py']}
        key=fingerprint(request);p=cache/(key+'.json')
        if p.exists():
            saved=json.loads(p.read_text())
            if saved['request']!=request or saved['result_sha256']!=fingerprint(saved['result']):raise ValueError('Execution cache mismatch')
            return saved['result']
        result=run_pytest(code,test,config=execution)
        dump(p,{'request':request,'result_sha256':fingerprint(result),'result':result})
        return result
    def bounded(prompt,completion):
        pt=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,return_dict=False,add_generation_prompt=True)
        all_tokens=tok.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':completion}],tokenize=True,return_dict=False)
        return len(all_tokens)<=1536 and len(all_tokens)-len(pt)<=512, len(pt), len(all_tokens)-len(pt)
    def qualify(record):
        key=rank('audit:'+record['task_id']);p=audits/(key+'.json')
        if p.exists():
            result=json.loads(p.read_text())
            if result['protocol_sha256']!=protocol_sha or result['source_record_hash']!=record['record_hash']:raise ValueError('Source audit protocol mismatch')
            return result
        result={'task_id':record['task_id'],'group_id':record['group_id'],'partition_role':record['partition_role'],'source_record_hash':record['record_hash'],'protocol_sha256':protocol_sha,'outcome':'no_qualifying_mutation','example':None,'mutation_trials':[]}
        code=canonical(record['reference_code']);completion='```python\n'+code+'\n```'
        publics=public_checks(record['test_code'])
        if all(not bounded(make_prompt(record,{'code':code},public),completion)[0] for public in publics):
            result['outcome']='token_budget_exceeded';dump(p,result);return result
        reference=execute(code,record['test_code']);result['reference']=reference
        if not reference.get('all_collected_passed') or len(reference.get('nodes',[]))<3:
            result['outcome']='reference_not_full_pass_or_too_few_tests';dump(p,result);return result
        families=[('legacy',generate_mutations),('diverse',generate_diverse_mutations)]
        if int(rank('family:'+record['task_id']),16)%2:families.reverse()
        result['priority_family']=families[0][0]
        for family,generator in families:
            for mutation in generator(code,limit=6):
                checked=execute(mutation['code'],record['test_code'])
                result['mutation_trials'].append({'family':family,'mutation_id':mutation['mutation_id'],'result':checked})
                # Runtime/collection/skip/xfail never qualifies as a logic defect.
                if (checked['status']!='test_failure' or checked.get('collected_node_ids')!=reference['collected_node_ids'] or any(n['status'] not in ('pass','test_failure') for n in checked.get('nodes',[]))):
                    continue
                failed={n['node_id'] for n in checked['nodes'] if n['status']=='test_failure'}
                for public in publics:
                    if public['node_id'] not in failed:continue
                    prompt=make_prompt(record,mutation,public)
                    okay,prompt_tokens,completion_tokens=bounded(prompt,completion)
                    if not okay:continue
                    public_reference=execute(code,public['check'])
                    public_mutant=execute(mutation['code'],public['check'])
                    if not public_reference.get('all_collected_passed') or public_mutant['status']!='test_failure':continue
                    repeated=execute(code,record['test_code'],trial=1)
                    result['reference_repeat']=repeated
                    if not repeated.get('all_collected_passed') or repeated.get('collected_node_ids')!=reference.get('collected_node_ids'):
                        result['outcome']='reference_repeat_failed';dump(p,result);return result
                    result['outcome']='eligible'
                    result['example']={'example_id':record['task_id']+'/'+mutation['mutation_id'],'task_id':record['task_id'],'group_id':record['group_id'],'source_record_hash':record['record_hash'],'prompt':prompt,'completion':completion,'reference_code':record['reference_code'],'test_code':record['test_code'],'public_test_code':public['check'],'public_node_id':public['node_id'],'mutation':mutation,'defect_family':family,'reference_node_ids':reference['collected_node_ids'],'prompt_tokens':prompt_tokens,'completion_tokens':completion_tokens,'partition_role':record['partition_role'],'subset':record['subset'],'source_audit_sha256':None}
                    dump(p,result);return result
        dump(p,result);return result
    byrole={role:collections.OrderedDict() for role in targets}
    for record in records:byrole[record['partition_role']].setdefault(record['group_id'],[]).append(record)
    new_groups=0; selected_by_role={};all_audits=[]
    for role,target in targets.items():
        selected=[];outcomes=collections.Counter();groups=list(byrole[role].values())
        for start in range(0,len(groups),args.workers):
            if len(selected)>=target:break
            if args.max_new_groups is not None and new_groups>=args.max_new_groups:
                print('Stopped at requested data-build group budget; resume identical command without that limit.',flush=True);return
            batch=groups[start:start+args.workers]
            def qualify_group(members):
                attempted=[]
                for record in members:
                    result=qualify(record);attempted.append(result)
                    if result['outcome']=='eligible':break
                return attempted
            with ThreadPoolExecutor(max_workers=args.workers) as pool:returned=list(pool.map(qualify_group,batch))
            new_groups+=len(batch)
            for attempted in returned:
                for audit in attempted:outcomes[audit['outcome']]+=1;all_audits.append(audit)
                winner=next((a for a in attempted if a['outcome']=='eligible'),None)
                if winner is not None and len(selected)<target:
                    example=dict(winner['example']);example['source_audit_sha256']=file_sha256(audits/(rank('audit:'+winner['task_id'])+'.json'));selected.append(example)
            if start%40==0:print(role,len(selected),'/',target,'source outcomes',dict(outcomes),flush=True)
        if len(selected)!=target:raise RuntimeError(f'Insufficient eligible {role} groups: {len(selected)}/{target}; report exclusions, never silently lower target')
        content=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in selected)
        p=output/(role+'.jsonl')
        if p.exists() and p.read_text()!=content:raise ValueError('Frozen selection changed')
        p.write_text(content);selected_by_role[role]=selected
        dump(output/(role+'_manifest.json'),{'role':role,'task_count':len(selected),'group_count':len({r['group_id'] for r in selected}),'task_ids':[r['task_id'] for r in selected],'file_sha256':file_sha256(p),'protocol_sha256':protocol_sha,'source_outcome_counts':dict(outcomes),'source_audit_count':sum(outcomes.values()),'model_outputs_used':False})
    seen=set()
    for role,selected in selected_by_role.items():
        groups={r['group_id'] for r in selected}
        if groups&seen:raise ValueError('Cross-role source-group leakage')
        seen|=groups
    source_by_id={r['task_id']:r for r in records}
    oldsource=read('data/mbpp_source/train.jsonl');old_by_id={r['task_id']:r for r in oldsource}
    train=[]
    for row in read('data/coverage_sft_v1/C/train.jsonl'):
        source_row=old_by_id[row['task_id']]
        train.append({**{k:row[k] for k in ('example_id','task_id','group_id','source_record_hash','prompt')},'completion':'```python\n'+canonical(source_row['reference_code'])+'\n```','partition':'anchor'})
    anchor_ids=[r['example_id'] for r in train]
    for row in selected_by_role['sft']:
        train.append({**{k:row[k] for k in ('example_id','task_id','group_id','source_record_hash','prompt','completion')},'partition':'expanded'})
    target=Path('data/coverage_v3_train_v2');target.mkdir(exist_ok=True)
    for name,rows in [('train.jsonl',train),('source_records.jsonl',oldsource+[source_by_id[r['task_id']] for r in selected_by_role['sft']])]:
        p=target/name;content=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
        if p.exists() and p.read_text()!=content:raise ValueError('Training data changed')
        p.write_text(content)
    sources=read(target/'source_records.jsonl')
    data_manifest={'schema_version':1,'file_sha256':{'train.jsonl':file_sha256(target/'train.jsonl')},'source_records_file':str(target/'source_records.jsonl'),'source_records_sha256':file_sha256(target/'source_records.jsonl'),'source_record_map':{r['task_id']:{'record_hash':r['record_hash'],'group_id':r['group_id']} for r in sources},'source_record_count':len(sources),'source_group_count':len({r['group_id'] for r in sources}),'example_count':len(train),'task_count':len({r['task_id'] for r in train}),'group_count':len({r['group_id'] for r in train}),'partition_counts':dict(collections.Counter(r['partition'] for r in train)),'anchor_example_ids':anchor_ids,'builder_protocol_sha256':protocol_sha,'limitations':['Only provided finite pytest suites validate synthetic references; no proof of specification correctness.','CC-BY-NC4.0 KodCode data is for this educational noncommercial project; downstream uses must respect source terms.']}
    dump(target/'manifest.json',data_manifest)
    dump(output/'manifest.json',{'schema_version':1,'protocol_sha256':protocol_sha,'counts':targets,'file_sha256':{role+'.jsonl':file_sha256(output/(role+'.jsonl')) for role in targets},'training_manifest_sha256':file_sha256(target/'manifest.json'),'all_selected_group_ids_disjoint':True,'model_outputs_used':False})
    print(json.dumps({'complete':True,'counts':targets,'train_sha256':data_manifest['file_sha256']['train.jsonl']}),flush=True)

if __name__=='__main__':main()
