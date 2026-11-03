"""Quality-filtered, task-paired coverage metrics from immutable run journals."""
import collections
import json
from pathlib import Path
from codealign.evaluation import file_sha256,fingerprint,text_sha256


def load_evaluation(report_path):
    report_path=Path(report_path);report=json.loads(report_path.read_text())
    journal=report_path.with_name('results.jsonl')
    rows=[json.loads(x) for x in journal.read_text().splitlines()]
    if file_sha256(journal)!=report['results_sha256'] or not report['summary']['complete']:
        raise ValueError('Evaluation is incomplete or journal checksum differs')
    protocol=report['protocol'];sha=fingerprint(protocol)
    if sha!=report['protocol_sha256'] or any(r['protocol_sha256']!=sha for r in rows):raise ValueError('Evaluation protocol identity mismatch')
    ids=[r['task_id'] for r in rows]
    if len(set(ids))!=len(ids) or len(rows)!=report['summary']['planned_tasks']:raise ValueError('Evaluation denominator/IDs changed')
    config=protocol['config']
    data=Path(config['dataset_file']) if 'dataset_file' in config else Path(config['dataset_dir'])/'valid.jsonl'
    if 'dataset_file' in config:
        manifest_path=data.with_name(data.stem+'_manifest.json')
        if file_sha256(manifest_path)!=protocol['data_manifest_sha256']:raise ValueError('Frozen dataset manifest changed')
        expected_data=json.loads(manifest_path.read_text())['file_sha256']
    else:expected_data=protocol['dataset_sha256']
    if file_sha256(data)!=expected_data:raise ValueError('Frozen evaluation prompts/checks changed')
    data_rows=[json.loads(x) for x in data.read_text().splitlines()]
    if ids!=[r['task_id'] for r in data_rows]:raise ValueError('Evaluation row order differs from frozen data')
    if report['summary']['all_checks_passed']!=sum(r['status']=='pass' for r in rows):raise ValueError('Summary pass count differs from journal')
    for r,short in zip(rows,report['per_task']):
        if r['response_sha256']!=text_sha256(r['response']) or r['code_sha256']!=text_sha256(r['code']):raise ValueError('Response/code checksum differs')
        if any(short[k]!=r[k] for k in ['task_id','status','response_sha256','code_sha256']):raise ValueError('Per-task report differs from journal')
        if r['status']=='pass' and (r.get('execution') is None or r['execution']['status']!='pass'):raise ValueError('Pass lacks execution evidence')
    return {r['task_id']:r for r in rows},{'path':str(report_path),'sha256':file_sha256(report_path),'results_sha256':file_sha256(journal),'protocol_sha256':sha,'dataset_sha256':file_sha256(data),'adapter_sha256':None if protocol.get('adapter_files_sha256') is None else protocol['adapter_files_sha256']['adapters.safetensors']}


def merge_evaluations(paths):
    combined={};evidence=[]
    for path in paths:
        rows,info=load_evaluation(path)
        if combined.keys()&rows.keys():raise ValueError('Duplicate tasks across evaluation components')
        combined.update(rows);evidence.append(info)
    return combined,evidence


def task_score(rows,ids=None):
    ids=list(rows) if ids is None else list(ids)
    if not ids or len(ids)!=len(set(ids)) or not set(ids)<=rows.keys():raise ValueError('Empty, repeated or missing primary task IDs')
    selected=[rows[t] for t in ids];passed=sum(r['status']=='pass' for r in selected)
    return {'passed':passed,'count':len(ids),'success_rate':passed/len(ids),'status_counts':dict(collections.Counter(r['status'] for r in selected))}


def development_score(pytest_report,legacy_reports,quality_file='configs/coverage_v3/quality_filter.json'):
    quality=json.loads(Path(quality_file).read_text())
    new,new_evidence=load_evaluation(pytest_report);old,old_evidence=merge_evaluations(legacy_reports)
    if len(new)!=100 or len(old)!=119 or new.keys()&old.keys():raise ValueError('Unexpected development cohorts')
    primary=task_score(new,quality['cohorts']['dev']['primary_task_ids']);legacy=task_score(old)
    total=primary['passed']+legacy['passed'];count=primary['count']+legacy['count']
    return {'primary_new':primary,'inclusive_new':task_score(new),'legacy':legacy,'primary_total':{'passed':total,'count':count,'success_rate':total/count},'legacy_guard_passed':legacy['passed']>=71,'quality_filter_sha256':file_sha256(quality_file),'source_evaluations':[new_evidence]+old_evidence}


def paired_comparison(reference,candidate,ids,seed=20261030,replicates=10000):
    import numpy as np
    ids=list(ids)
    if not ids or len(set(ids))!=len(ids) or not set(ids)<=reference.keys() or not set(ids)<=candidate.keys():raise ValueError('Paired populations differ or contain duplicate tasks')
    before=np.array([reference[t]['status']=='pass' for t in ids],dtype=np.int8)
    after=np.array([candidate[t]['status']=='pass' for t in ids],dtype=np.int8)
    difference=after-before
    rng=np.random.default_rng(seed)
    samples=difference[rng.integers(0,len(ids),size=(replicates,len(ids)))].mean(axis=1)
    interval=np.quantile(samples,[.025,.975])*100
    return {'count':len(ids),'reference_passed':int(before.sum()),'candidate_passed':int(after.sum()),'gain_percentage_points':float(difference.mean()*100),'wins':int((difference==1).sum()),'losses':int((difference==-1).sum()),'unchanged':int((difference==0).sum()),'paired_bootstrap_95_percentile_pp':[float(x) for x in interval],'bootstrap_seed':seed,'bootstrap_replicates':replicates,'resampling_unit':'One task, not training seeds or individual pytest nodes','numpy_version':np.__version__}
