"""Run the predeclared remaining local experiments serially, with strict resume.

No API calls, paid compute, publication, or new hyperparameter search. Finish
both pilots first. Selection, two seed replications, gate and once-only finals
follow experiment_plan_reviewed.json and the frozen quality mask.
"""
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from codealign.coverage_metrics import load_evaluation
from codealign.evaluation import file_sha256,fingerprint
from codealign.sft_artifacts import verify_adapter


def read(path):return json.loads(Path(path).read_text())
def freeze(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    if path.exists() and path.read_text()!=text:raise ValueError('Frozen driver file changed: '+str(path))
    path.write_text(text)

def main():
    import os
    os.chdir(ROOT)
    driver=Path('outputs/coverage_v3_driver');driver.mkdir(exist_ok=True)
    def event(kind,**value):
        row={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'event':kind,**value}
        with (driver/'events.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=False),flush=True)
    def run(label,arguments):
        event('start',job=label)
        log=driver/(label+'.log')
        with log.open('a') as out:
            subprocess.run([str(ROOT/'.venv/bin/python'),*arguments],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        event('complete',job=label)
    plan=read('configs/coverage_v3/experiment_plan_reviewed.json')
    quality=read('configs/coverage_v3/quality_filter.json')
    if file_sha256('configs/coverage_v3/quality_filter.json')!=plan['quality_filter_sha256']:raise ValueError('Primary quality population changed')
    if len(quality['cohorts']['dev']['primary_task_ids'])!=96 or len(quality['cohorts']['final']['primary_task_ids'])!=192:raise ValueError('Primary denominators changed')
    run('select_development',['scripts/analyze_coverage_v3.py','--phase','development','--output','reports/coverage_v3/development_results.json'])
    selected=read('reports/coverage_v3/development_results.json')['selected_pilot']
    if selected is None:raise RuntimeError('Neither pilot clears the fixed development rule; no replications/final outputs allowed')
    recipe=selected.removesuffix('_42')
    source=read('configs/model_smoke.json')
    def descriptor(method,seed):
        adapter=f'adapters/coverage_v3_{method}_reviewed_{seed}'
        _,report=verify_adapter(adapter,source)
        return {'adapter_path':adapter,'adapter_sha256':report['adapter_sha256'],'seed':seed,'output_root':f'outputs/coverage_v3_{method}_reviewed_{seed}','evaluate_final':method==recipe,'training_protocol_sha256':report['protocol_sha256']}
    def evaluate(name,model,cohort):
        is_pytest=cohort in ['pytest_dev','pytest_final']
        template='configs/coverage_v3/eval_pytest_dev_retained_v2.json' if is_pytest else 'configs/coverage_v3/eval_legacy_retained.json'
        config=read(template);config['adapter_path']=model['adapter_path']
        config['purpose']='Fixed reviewed coverage '+cohort+' single-greedy evaluation'
        if is_pytest:
            config['adapter_sha256']=model['adapter_sha256']
            config['dataset_file']='data/coverage_v3_prepared_v2/'+('final' if cohort=='pytest_final' else 'dev')+'.jsonl'
            config['dataset_role']='final' if cohort=='pytest_final' else 'dev'
        else:
            config['dataset_dir']={'legacy_dev':'data/coverage_v3_legacy_dev','mbpp_gate':'data/coverage_v3_mbpp_gate','mbpp_final':'data/coverage_v3_mbpp_final'}[cohort]
        path=Path('configs/coverage_v3/driver_eval_'+cohort+'_'+name+'.json');freeze(path,config)
        output=Path(model['output_root'])/cohort
        report=output/'report.json'
        if report.exists() and read(report)['summary']['complete']:
            if read(report)['protocol']['config']!=config:raise ValueError('Completed evaluation decoding/data config changed')
            _,proof=load_evaluation(report)
            if proof['adapter_sha256']!=model['adapter_sha256']:raise ValueError('Completed evaluation adapter mismatch')
            event('reused_complete',job=name+'_'+cohort);return
        args=['scripts/evaluate_coverage_v3.py' if is_pytest else 'scripts/evaluate_edit_repairs.py','--config',str(path),'--output',str(output)]
        if (output/'protocol.json').exists():args.append('--resume')
        run(name+'_'+cohort,args)
    models={}
    for method in ['low','standard']:models[method+'_42']=descriptor(method,42)
    chosen_config=read('configs/coverage_v3/train_'+recipe+'_reviewed_42.json')
    for seed in [7,2026]:
        config={**chosen_config,'seed':seed};path=Path(f'configs/coverage_v3/train_{recipe}_reviewed_{seed}.json');freeze(path,config)
        adapter=Path(f'adapters/coverage_v3_{recipe}_reviewed_{seed}')
        args=['scripts/train_coverage_v3.py','--config',str(path),'--output',str(adapter),'--report',f'reports/coverage_v3/{recipe}_reviewed_{seed}_training.json']
        if (adapter/'protocol.json').exists():args.append('--resume')
        run(f'train_{recipe}_{seed}',args)
        name=f'{recipe}_{seed}';models[name]=descriptor(recipe,seed)
        evaluate(name,models[name],'pytest_dev');evaluate(name,models[name],'legacy_dev')
    selected_names=[f'{recipe}_{seed}' for seed in [42,7,2026]]
    models['base']={'adapter_path':None,'adapter_sha256':None,'seed':None,'output_root':'outputs/coverage_v3_final/base','evaluate_final':True}
    models['retained']={'adapter_path':'adapters/edit_sft_coverage_C_42','adapter_sha256':'1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474','seed':42,'output_root':'outputs/coverage_v3_final/retained','evaluate_final':True}
    args=['scripts/audit_coverage_v3_training.py','--root','.']
    for name,model in models.items():
        if name not in ['base','retained']:args+=['--adapter',model['adapter_path']]
    run('audit_all_training',args+['--report','reports/coverage_v3/training_artifact_audit.json'])
    implementations={p:file_sha256(p) for p in ['scripts/run_coverage_v3_completion.py','scripts/analyze_coverage_v3.py','codealign/coverage_metrics.py','scripts/evaluate_coverage_v3.py','scripts/evaluate_edit_repairs.py','codealign/pytest_runner.py','codealign/runner.py','scripts/train_coverage_v3.py']}
    registry={'schema_version':1,'selected_recipe':recipe,'selected_models':selected_names,'models':models,'quality_filter_sha256':file_sha256('configs/coverage_v3/quality_filter.json'),'plan_sha256':file_sha256('configs/coverage_v3/experiment_plan_reviewed.json'),'development_results_sha256':file_sha256('reports/coverage_v3/development_results.json'),'training_audit_sha256':file_sha256('reports/coverage_v3/training_artifact_audit.json'),'final_dataset_sha256':{'pytest200':file_sha256('data/coverage_v3_prepared_v2/final.jsonl'),'mbpp92':file_sha256('data/coverage_v3_mbpp_final/valid.jsonl')},'implementation_sha256':implementations,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'policy':'Weights/recipe/primary IDs freeze before gate and any final outputs. All3seeds reported. Failed promotion criteria retainC42; never retune from final outputs.'}
    registry_path=Path('reports/coverage_v3/final_registry.json')
    if registry_path.exists():registry['code_commit']=read(registry_path)['registry']['code_commit']
    freeze(registry_path,{'sha256':fingerprint(registry),'registry':registry})
    event('final_registry_frozen',sha256=fingerprint(registry),selected_recipe=recipe)
    for name in selected_names:evaluate(name,models[name],'mbpp_gate')
    for name in ['base','retained',*selected_names]:
        evaluate(name,models[name],'pytest_final');evaluate(name,models[name],'mbpp_final')
    run('analyse_final',['scripts/analyze_coverage_v3.py','--phase','final','--registry',str(registry_path),'--output','reports/coverage_v3/results.json'])
    event('all_local_experiments_complete',results='reports/coverage_v3/results.json')

if __name__=='__main__':main()
