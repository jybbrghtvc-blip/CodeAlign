"""Apply pretraining source-quality exclusions without replacing any questions."""
import collections
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256


def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def freeze(p,text):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_text()!=text:raise ValueError('Frozen quality overlay changed: '+str(p))
    p.write_text(text)
def dump(p,value):freeze(p,json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')


def main():
    source=Path('data/coverage_v3_prepared_v2');training=Path('data/coverage_v3_train_v2')
    scan_path=Path('configs/coverage_v3/instruction_leakage_exclusions.json');scan=json.loads(scan_path.read_text())
    byid={r['task_id']:r for r in read('data/coverage_v3_source_v2/records.jsonl')}
    semantic=[('kodcode/light-rl-10k/Apps_16289_I','Standard poker includes Ace-low straights; source omits them without declaring a restricted domain.'),('kodcode/light-rl-10k/Docs: Python310_29778_I','Question exposes target; quiet=2 contract conflicts with unconditional status printing.'),('kodcode/light-rl-10k/Apps_2658_I','Question exposes complete correct target implementation.')]
    blocked=set(scan['excluded_group_ids'])|{byid[task]['group_id'] for task,_ in semantic}
    cohorts={}
    for role in ['sft','preference_reserve','dev','final']:
        rows=read(source/(role+'.jsonl'))
        removed=[r['task_id'] for r in rows if r['group_id'] in blocked]
        primary=[r['task_id'] for r in rows if r['group_id'] not in blocked]
        cohorts[role]={'original_file':str(source/(role+'.jsonl')),'original_file_sha256':file_sha256(source/(role+'.jsonl')),'original_count':len(rows),'excluded_task_ids':removed,'excluded_count':len(removed),'primary_task_ids':primary,'primary_count':len(primary)}
    expected={'sft':942,'preference_reserve':294,'dev':96,'final':192}
    if {r:d['primary_count'] for r,d in cohorts.items()}!=expected:raise ValueError('Independently reviewed expected quality denominators changed')
    policy={'schema_version':1,'date':'2026-11-02','scope':'Pretraining data-only amendment, applied before all expanded-data optimizer updates. No model scores used in exclusions.','source_prepared_manifest_sha256':file_sha256(source/'manifest.json'),'copy_scan_sha256':file_sha256(scan_path),'copy_detection_source_sha256':scan['source_sha256'],'semantic_exclusions':[{'task_id':task,'group_id':byid[task]['group_id'],'source_record_hash':byid[task]['record_hash'],'reason':reason} for task,reason in semantic],'blocked_full_group_ids':sorted(blocked),'cohorts':cohorts,'training_rule':'Remove flagged full groups from original1000 SFT candidates; do not backfill; keep originalC107 anchors.','evaluation_rule':'Retain original frozen dev100/final200 files and model journals. All models use the same full100/200 prompts. Primary quality score uses the fixed96/192 IDs above; inclusive100/200 is labelled sensitivity only. Existing baselines are subset-analysed with unchanged raw provenance, never rewritten as new generations.','limitations':['The copying detector is conservative and syntactic; undetected equivalent answers and other reference errors may remain.','The25-task static blind review is an agent audit, not an expert-human certificate or proof of all942 targets.']}
    policy_path=Path('configs/coverage_v3/quality_filter.json');dump(policy_path,policy)
    rows=read(training/'train.jsonl');keep=[r for r in rows if r['partition']=='anchor' or r['group_id'] not in blocked]
    ids={r['task_id'] for r in keep if r['partition']=='expanded'}
    sources=[r for r in read(training/'source_records.jsonl') if r['task_id'].startswith('mbpp/') or r['task_id'] in ids]
    out=Path('data/coverage_v3_train_reviewed');out.mkdir(exist_ok=True)
    for name,records in [('train.jsonl',keep),('source_records.jsonl',sources)]:freeze(out/name,''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in records))
    manifest={'schema_version':1,'file_sha256':{'train.jsonl':file_sha256(out/'train.jsonl')},'source_records_file':str(out/'source_records.jsonl'),'source_records_sha256':file_sha256(out/'source_records.jsonl'),'source_record_map':{r['task_id']:{'record_hash':r['record_hash'],'group_id':r['group_id']} for r in sources},'source_record_count':len(sources),'source_group_count':len({r['group_id'] for r in sources}),'example_count':len(keep),'task_count':len({r['task_id'] for r in keep}),'group_count':len({r['group_id'] for r in keep}),'partition_counts':dict(collections.Counter(r['partition'] for r in keep)),'anchor_example_ids':[r['example_id'] for r in keep if r['partition']=='anchor'],'original_train_manifest_sha256':file_sha256(training/'manifest.json'),'quality_filter_sha256':file_sha256(policy_path),'limitations':policy['limitations']}
    dump(out/'manifest.json',manifest)
    for name in ['low','standard']:
        c=json.loads(Path('configs/coverage_v3/train_'+name+'_v2_42.json').read_text());c.update(data_dir=str(out),purpose='Coverage-v3:942 reviewed independent expanded tasks plus25% retained-data replay')
        dump(Path('configs/coverage_v3/train_'+name+'_reviewed_42.json'),c)
    plan=json.loads(Path('configs/coverage_v3/experiment_plan_v2.json').read_text());plan['fixed_common_recipe'].update(data_dir=str(out),purpose='Coverage-v3:942 reviewed independent expanded tasks plus25% retained-data replay')
    plan['quality_filter_sha256']=file_sha256(policy_path);plan['primary_development']='Fixed96 quality-filtered KodCode development repairs +119 previously seen MBPP repairs; maximize passed/215, legacy119>=71. Full100 remains inclusive sensitivity.'
    plan['selection_rule']='Among pilotseed42 candidates with legacy119>=71, choose largest primary(dev96+legacy119) total/215; ties prefer lower LR. No intermediate-checkpoint choice. If neither improves retained primary baseline120/215, diagnose and preregister a new development intervention without touching final outputs.'
    plan['final_protocol']='After all candidate weights/recipe hashes freeze, original base, retainedC42 and all3 selected expanded seeds each run original frozen KodCode final200 and newly reserved MBPP final once. Primary KodCode score/bootstrap uses the fixed192 quality-filtered IDs; inclusive200 sensitivity is separately labelled. No score-based question replacement.'
    plan['promotion_rule']='Gate rule unchanged; all3 seeds improve primaryKodCode192 and each paired95% lower bound>0 vsC42, while each MBPPfinal count>=C42-1. Otherwise retainC42. Final primary filter never changes after optimizer starts.'
    plan['actual_expanded_source_tasks']=942;plan['actual_train_examples']=len(keep);plan['quality_amendment']='57 full SFT source groups flagged by all-raw reference-copy scan plus1 poker-error group removed, no replacement. Supersedes exact1000 source target before any new-data optimization; optimization budgets unchanged.'
    dump(Path('configs/coverage_v3/experiment_plan_reviewed.json'),plan)
    print(json.dumps({'training_examples':len(keep),'expanded_tasks':len(ids),'source_records':len(sources),'primary_dev':96,'primary_final':192,'train_sha256':manifest['file_sha256']['train.jsonl'],'manifest_sha256':file_sha256(out/'manifest.json')}),flush=True)

if __name__=='__main__':main()
