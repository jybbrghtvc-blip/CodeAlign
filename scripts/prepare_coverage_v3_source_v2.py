"""Normalize/decontaminate/group KodCode before any model outputs; no code execution."""
import collections
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.coverage_data import static_record,group_records,rank
from codealign.data import code_shingles
from codealign.evaluation import file_sha256,fingerprint


def read(path):return [json.loads(x) for x in Path(path).read_text().splitlines()]
def write(path,value):
    text=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    if path.exists() and path.read_text()!=text:raise ValueError('Frozen source changed: '+str(path))
    path.write_text(text)


def main():
    import pyarrow.parquet as pq
    source=json.loads(Path('configs/coverage_v3/kodcode_source.json').read_text())
    p=Path('data/kodcode_source/train.parquet')
    if p.stat().st_size!=source['byte_size'] or file_sha256(p)!=source['sha256']:raise ValueError('Source checksum mismatch')
    raw=pq.read_table(p,columns=source['read_columns']).to_pylist()
    if len(raw)!=10000 or len({r['question_id'] for r in raw})!=10000:raise ValueError('Expected10000 unique source tasks')
    comparison_paths=['data/mbpp_source/train.jsonl','data/mbpp_source/dev.jsonl','data/mbpp_validation_source/records.jsonl','data/dpo_test_source/records.jsonl','data/coverage_v3_mbpp_reserves/gate_source.jsonl','data/coverage_v3_mbpp_reserves/final_source.jsonl']
    prior=[r for p in comparison_paths for r in read(p)]
    if len(prior)!=894:raise ValueError('Expected894 previously seen and reserved MBPP sources')
    oldsets=[code_shingles(r['reference_code']) for r in prior]
    prompts={r['prompt_fingerprint'] for r in prior}
    asts={r['code_fingerprint'] for r in prior}
    # Build lineage BEFORE ANY eligibility/decontamination deletion. An excluded
    # source can bridge two otherwise disconnected eligible seed/clone groups.
    full=[static_record(r,source,apply_profile=False) for r in raw]
    grouped=group_records(full)
    full_by_id={r['task_id']:r for r in full}
    previously_scored={r['task_id'] for r in read('data/coverage_v3_prepared/dev.jsonl')}
    quarantine_groups={r['group_id'] for r in full if r['task_id'] in previously_scored}
    for r in full:
        if r['group_id'] in quarantine_groups:r['partition_role']='dev'
    contaminated=set()
    direct_matches={}
    for record in full:
        shingles=code_shingles(record['reference_code'])
        matches=[prior[j]['task_id'] for j,s in enumerate(oldsets) if s and shingles and min(len(s),len(shingles))/max(len(s),len(shingles))>=.85 and len(s&shingles)/len(s|shingles)>=.85]
        if matches or record['prompt_fingerprint'] in prompts or record['code_fingerprint'] in asts:
            contaminated.add(record['group_id']);direct_matches[record['task_id']]=matches
    records=[];excluded=[]
    for n,r in enumerate(raw):
        try:
            record=static_record(r,source)
            original=full_by_id[record['task_id']]
            record.update(group_id=original['group_id'],partition_role=original['partition_role'])
            if record['group_id'] in contaminated:
                excluded.append({'task_id':record['task_id'],'reason':'full_lineage_component_contains_MBPP_clone','matched_ids':direct_matches.get(record['task_id'],[])});continue
            records.append(record)
        except (ValueError,SyntaxError,TypeError,KeyError,RecursionError) as exc:
            excluded.append({'task_id':'kodcode/light-rl-10k/'+r['question_id'],'reason':str(exc)[:150]})
        if (n+1)%1000==0:print('static',n+1,'eligible',len(records),flush=True)
    records.sort(key=lambda r:rank('qualify:'+r['task_id']))
    out=Path('data/coverage_v3_source_v2');out.mkdir(exist_ok=True)
    text=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in records)
    target=out/'records.jsonl'
    if target.exists() and target.read_text()!=text:raise ValueError('Frozen source records changed')
    target.write_text(text)
    write(out/'exclusions.json',excluded)
    selection=[{k:r[k] for k in ('task_id','group_id','partition_role','record_hash','subset','upstream_difficulty')} for r in records]
    write(out/'selection.json',selection)
    write(out/'full_group_assignment.json',[{k:r[k] for k in ('task_id','group_id','partition_role')} for r in full])
    write(out/'lineage_policy.json',{'group_before_any_deletion':True,'raw_group_count':grouped['group_count'],'raw_source_count':len(full),'MBPP_contaminated_full_groups_excluded':len(contaminated),'previously_model_scored_task_ids':sorted(previously_scored),'quarantined_full_group_ids':sorted(quarantine_groups),'quarantine_rule':'Every full raw component touching an already model-scored prior-dev source is dev-only. None can enter new SFT/preference/final.'})
    manifest={'schema_version':1,'source':source,'raw_count':len(raw),'static_count':len(records),'excluded_count':len(excluded),'partition_counts':dict(collections.Counter(r['partition_role'] for r in records)),'groups':grouped,'comparison_source_count':len(prior),'comparison_sha256':{p:file_sha256(p) for p in comparison_paths},'file_sha256':{name:file_sha256(out/name) for name in ('records.jsonl','selection.json','exclusions.json','full_group_assignment.json','lineage_policy.json')},'helper_sha256':file_sha256('codealign/coverage_data.py'),'model_outputs_used':False,'reference_execution':'not_run','limitations':['Static grouping is a similarity heuristic and does not prove semantic independence or absence of pretraining contamination.','Actual pytest reference qualification, failing-mutation qualification and token budget filtering still required.','Dataset is synthetic and CC-BY-NC4.0; do not describe these as human-written gold solutions.']}
    write(out/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('raw_count','static_count','excluded_count','partition_counts','groups')}),flush=True)

if __name__=='__main__':main()
