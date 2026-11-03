"""Analyse fixed development or once-only final coverage experiments."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.coverage_metrics import development_score,load_evaluation,paired_comparison,task_score
from codealign.evaluation import file_sha256,fingerprint


LEGACY_RETAINED=['outputs/edit_coverage_C_pilot_42/report.json','outputs/edit_coverage_C_confirmation_42/report.json','outputs/dpo_v1/retained_C42/final/report.json']

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def development():
    conditions={
      'base':('outputs/coverage_v3_v2/base/pytest_dev/report.json',['outputs/coverage_v3/base/legacy_dev/report.json']),
      'retained':('outputs/coverage_v3_v2/retained/pytest_dev/report.json',LEGACY_RETAINED),
      'low_42':('outputs/coverage_v3_low_reviewed_42/pytest_dev/report.json',['outputs/coverage_v3_low_reviewed_42/legacy_dev/report.json']),
      'standard_42':('outputs/coverage_v3_standard_reviewed_42/pytest_dev/report.json',['outputs/coverage_v3_standard_reviewed_42/legacy_dev/report.json'])}
    scores={name:development_score(new,old) for name,(new,old) in conditions.items()}
    candidates=[name for name in ('low_42','standard_42') if scores[name]['legacy_guard_passed'] and scores[name]['primary_total']['passed']>scores['retained']['primary_total']['passed']]
    selected=max(candidates,key=lambda name:(scores[name]['primary_total']['passed'],name=='low_42')) if candidates else None
    return {'schema_version':1,'phase':'development','plan_sha256':file_sha256('configs/coverage_v3/experiment_plan_reviewed.json'),'quality_filter_sha256':file_sha256('configs/coverage_v3/quality_filter.json'),'models':scores,'selected_pilot':selected,'selection_rule':'Maximize fixed primary215; legacy119>=71; strict improvement over retained; tie lowerLR. No checkpoint or seed search.','limitations':['Development-selected results are not a held-out claim.','Changing data breadth, total updates and learning strength together does not isolate a causal effect of dataset size.']}

def final(registry_path):
    saved=json.loads(registry_path.read_text());registry=saved['registry']
    if fingerprint(registry)!=saved['sha256']:raise ValueError('Frozen final registry checksum differs')
    for name,expected in registry['implementation_sha256'].items():
        if file_sha256(name)!=expected:raise ValueError('Final frozen implementation changed: '+name)
    qpath=Path('configs/coverage_v3/quality_filter.json');quality=json.loads(qpath.read_text())
    if file_sha256(qpath)!=registry['quality_filter_sha256']:raise ValueError('Primary quality population changed after freeze')
    vectors={};sources={};results={}
    final_ids=quality['cohorts']['final']['primary_task_ids']
    for name,model in registry['models'].items():
        if name=='base':
            if model['adapter_path'] is not None:raise ValueError('Base control unexpectedly has an adapter')
        elif file_sha256(Path(model['adapter_path'])/'adapters.safetensors')!=model['adapter_sha256']:raise ValueError('Frozen final weights changed')
        if not model.get('evaluate_final'):continue
        vectors[name]={};sources[name]={};results[name]={}
        for cohort in ['pytest_final','mbpp_final']:
            rows,info=load_evaluation(Path(model['output_root'])/cohort/'report.json')
            if info['adapter_sha256']!=model['adapter_sha256']:raise ValueError('Evaluation adapter differs from frozen registry')
            if info['dataset_sha256']!=registry['final_dataset_sha256']['pytest200' if cohort=='pytest_final' else 'mbpp92']:raise ValueError('Final evaluation data differs from registry')
            vectors[name][cohort]=rows;sources[name][cohort]=info
            primary=final_ids if cohort=='pytest_final' else list(rows)
            results[name][cohort]={'primary':task_score(rows,primary),'inclusive':task_score(rows)}
    base=vectors['retained'];comparisons={}
    for name,values in vectors.items():
        if name=='retained':continue
        comparisons[name]={cohort:paired_comparison(base[cohort],rows,final_ids if cohort=='pytest_final' else list(base[cohort])) for cohort,rows in values.items()}
    selected=registry['selected_models'];gate=[];dev=[]
    if len(selected)!=3 or len(set(selected))!=3 or {registry['models'][name]['seed'] for name in selected}!={42,7,2026}:raise ValueError('All3 predeclared training seeds must be reported')
    if len({registry['models'][name]['adapter_sha256'] for name in selected})!=3:raise ValueError('Training-seed models are duplicate weights')
    for name in selected:
        model=registry['models'][name]
        rows,info=load_evaluation(Path(model['output_root'])/'mbpp_gate'/'report.json')
        if info['adapter_sha256']!=model['adapter_sha256']:raise ValueError('Gate model differs from registry')
        gate.append(task_score(rows)['passed'])
        dev.append(development_score(Path(model['output_root'])/'pytest_dev'/'report.json',[str(Path(model['output_root'])/'legacy_dev'/'report.json')])['primary_total']['passed'])
    gate_passed=sum(n>22 for n in gate)>=2 and min(gate)>=21 and min(dev)>120
    tests={name:{'primary192_improves':comparisons[name]['pytest_final']['candidate_passed']>comparisons[name]['pytest_final']['reference_passed'],'primary192_ci_lower_positive':comparisons[name]['pytest_final']['paired_bootstrap_95_percentile_pp'][0]>0,'mbpp_final_guard':comparisons[name]['mbpp_final']['candidate_passed']>=comparisons[name]['mbpp_final']['reference_passed']-1} for name in selected}
    promote=gate_passed and all(all(r.values()) for r in tests.values())
    return {'schema_version':1,'phase':'final','registry_sha256':saved['sha256'],'quality_filter_sha256':file_sha256(qpath),'models':results,'comparisons_to_retained':comparisons,'selected_models':selected,'gate':{'retained_passed':22,'count':41,'selected_passed':gate,'selected_development_primary_totals':dev,'passed':gate_passed},'promotion':{'passed':promote,'per_model_conditions':tests,'default_model':selected[0] if promote else 'retained','rule':'Frozen reviewed-plan criteria; all3seeds reported, no evaluation-seed selection.'},'source_evaluations':sources,'limitations':['Synthetic finite-test derived repairs, not official benchmark scores or general-purpose coding claims.','Primary192 excludes answer-exposed source groups by a rule frozen before training. Inclusive200 is sensitivity only.','Different training seeds do not multiply the independent192/MBPP task populations.','The pilot comparison isolates peakLR within one expanded dataset/budget; it does not isolate dataset breadth from all other training changes.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['development','final'],required=True);p.add_argument('--registry',type=Path,default=Path('reports/coverage_v3/final_registry.json'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=development() if a.phase=='development' else final(a.registry)
    r['implementation_sha256']={s:file_sha256(s) for s in ['scripts/analyze_coverage_v3.py','codealign/coverage_metrics.py']}
    write(a.output,r);print(json.dumps({'phase':r['phase'],'selected_pilot':r.get('selected_pilot'),'promotion':r.get('promotion')},ensure_ascii=False))

if __name__=='__main__':main()
