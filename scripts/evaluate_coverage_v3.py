"""Single greedy full-module repairs, graded by all real source pytest nodes."""
import argparse
import collections
import contextlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import assert_disjoint,extract_candidate,file_sha256,fingerprint,text_sha256
from codealign.exact_edit import validate_interface
from codealign.pytest_runner import load_pytest_config,run_pytest,validate_result


def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def write(p,value):
    pending=p.with_name(p.name+'.pending');pending.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');pending.replace(p)


def verify_generation(generated,tokens,protocol_sha):
    body={k:v for k,v in generated.items() if k!='generation_sha256'}
    if (generated.get('generation_sha256')!=fingerprint(body)
            or generated.get('protocol_sha256')!=protocol_sha
            or generated.get('prompt_tokens_sha256')!=fingerprint(tokens)
            or generated.get('prompt_tokens')!=len(tokens)
            or not isinstance(generated.get('response'),str)
            or generated.get('response_sha256')!=text_sha256(generated['response'])
            or type(generated.get('generation_tokens')) is not int
            or not 1<=generated['generation_tokens']<=512
            or type(generated.get('generation_seconds')) not in (int,float)
            or not math.isfinite(generated['generation_seconds']) or generated['generation_seconds']<0):
        raise ValueError('Generation content/envelope differs from frozen cache')


def result_status(row,generated,execution,config):
    extracted=extract_candidate(generated['response']);status=extracted['status']
    if status=='parsed':
        try:validate_interface(row['mutation']['code'],extracted['code'])
        except ValueError:status='interface_error'
    if generated['finish_reason']=='generation_timeout':status='generation_timeout'
    if status!='parsed':
        if execution is not None:raise ValueError('Non-executable response has an execution result')
        return status,False,extracted['code']
    if execution is None:raise ValueError('Parsed candidate lacks execution evidence')
    failures={'timeout','resource_limit','output_limit','invalid_output','process_error'}
    if execution['status'] in failures:
        if execution.get('nodes')!=[] or execution.get('requested_all_passed') is not False or execution.get('all_collected_passed') is not False:
            raise ValueError('Killed/invalid worker received pass credit')
        return execution['status'],False,extracted['code']
    validate_result(execution,None,config['max_nodes'])
    status=execution['status']
    if status=='pass' and not execution['all_collected_passed']:status='incomplete_execution'
    if execution['collected_node_ids']!=row['reference_node_ids']:status='collection_changed'
    public=any(n['node_id']==row['public_node_id'] and n['status']=='pass' for n in execution['nodes'])
    return status,public,extracted['code']


def verify_journal(result,row,generated,execution):
    if any(result.get(k)!=v for k,v in generated.items()):raise ValueError('Journal differs from raw generation cache')
    status,public,code=result_status(row,generated,result.get('execution'),execution)
    if (result.get('task_id')!=row['task_id'] or result.get('group_id')!=row['group_id']
            or result.get('status')!=status or result.get('public_passed') is not public
            or result.get('code')!=code or result.get('code_sha256')!=text_sha256(code)):
        raise ValueError('Journal repair grade/code identity differs from execution evidence')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--max-new-tasks',type=int)
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    if config['temperature']!=0 or config['attempts_per_task']!=1 or config['max_tokens']!=512 or config['max_prompt_tokens']!=2048:raise ValueError('Only the fixed single-greedy512 protocol is supported')
    data=Path(config['dataset_file']);manifest_path=data.with_name(data.stem+'_manifest.json')
    manifest=json.loads(manifest_path.read_text())
    if file_sha256(data)!=manifest['file_sha256'] or manifest['role']!=config['dataset_role']:raise ValueError('Evaluation data identity mismatch')
    rows=read(data);identity=Path(config['training_identity_file'])
    if file_sha256(identity)!=config['training_identity_sha256']:raise ValueError('Frozen training-group allocation changed')
    training=read(identity);assert_disjoint(rows,training)
    if [r['task_id'] for r in rows]!=manifest['task_ids']:raise ValueError('Evaluation IDs/order changed')
    source=json.loads(Path('configs/model_smoke.json').read_text());model_path=Path(source['local_dir'])
    if file_sha256(model_path/source['weight_file'])!=source['weight_sha256']:raise ValueError('Base model checksum mismatch')
    adapter=None if config['adapter_path'] is None else Path(config['adapter_path'])
    hashes=None if adapter is None else {name:file_sha256(adapter/name) for name in ['adapter_config.json','adapters.safetensors']}
    if config['adapter_sha256']!=(None if hashes is None else hashes['adapters.safetensors']):raise ValueError('Selected adapter changed')
    model_json_hashes={p.name:file_sha256(p) for p in model_path.glob('*.json')}
    execution=load_pytest_config()
    protocol={'config':config,'data_manifest_sha256':file_sha256(manifest_path),'source_model':source,'model_json_sha256':model_json_hashes,'adapter_files_sha256':hashes,'training_identity_file':str(identity),'training_identity_sha256':file_sha256(identity),'training_identity_scope':'Superset: original MBPP300 plus every statically allocated KodCode SFT source; selected training is a strict subset.','execution':execution,'implementation_sha256':{p:file_sha256(p) for p in ['scripts/evaluate_coverage_v3.py','codealign/pytest_runner.py','codealign/exact_edit.py','codealign/evaluation.py']},'versions':{n:importlib.metadata.version(n) for n in ['mlx','mlx-lm','transformers']}}
    protocol_sha=fingerprint(protocol);saved_protocol={'sha256':protocol_sha,'protocol':protocol}
    if args.resume:
        if json.loads((args.output/'protocol.json').read_text())!=saved_protocol:raise ValueError('Resume protocol differs')
    else:
        if args.output.exists() and any(args.output.iterdir()):raise ValueError('Output nonempty; use matching --resume')
        args.output.mkdir(parents=True,exist_ok=True);write(args.output/'protocol.json',saved_protocol)
    journal=args.output/'results.jsonl';results=read(journal) if journal.exists() else []
    if [r['task_id'] for r in results]!=manifest['task_ids'][:len(results)] or any(r['protocol_sha256']!=protocol_sha for r in results):raise ValueError('Journal identity mismatch')
    cache=args.output/'generations';cache.mkdir(exist_ok=True)
    # Validate every cached response and pytest credit before resume or completion.
    from transformers import AutoTokenizer
    audit_tok=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    for row,result in zip(rows,results):
        tokens=audit_tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,return_dict=False,add_generation_prompt=True)
        generated=json.loads((cache/(fingerprint(row['task_id'])+'.json')).read_text())
        verify_generation(generated,tokens,protocol_sha);verify_journal(result,row,generated,execution)
    report_path=args.output/'report.json'
    def build_report():
        passed=sum(r['status']=='pass' for r in results)
        report={'schema_version':1,'protocol_sha256':protocol_sha,'protocol':protocol,'summary':{'planned_tasks':len(rows),'evaluated_tasks':len(results),'complete':len(results)==len(rows),'all_checks_passed':passed,'single_attempt_success_rate':passed/len(results),'status_counts':dict(collections.Counter(r['status'] for r in results)),'denominator_policy':'All attempted tasks, including format/interface/runtime errors and timeouts.'},'results_sha256':file_sha256(journal),'per_task':[{k:r[k] for k in ['task_id','group_id','status','public_passed','generation_tokens','finish_reason','response_sha256','code_sha256']} for r in results],'limitations':['Derived synthetic repairs graded only against finite provided pytest suites; no official benchmark/pass@k claim.','One public failing function is visible; remaining tests stay outside the generation input.','Generation wall timeout is checked between yielded tokens.','Data is CC-BY-NC4.0; this is a noncommercial educational experiment.']}
        return report
    def save():write(report_path,build_report())
    if len(results)==len(rows):
        report=json.loads(report_path.read_text())
        if report!=build_report():raise ValueError('Completed report corrupted')
        print('Already complete; no files or generations changed.',flush=True);return
    if not run_pytest('def f():\n return 1','from solution import f\ndef test_ok():\n assert f()==1',config=execution).get('all_collected_passed'):raise RuntimeError('Pytest execution preflight failed')
    import mlx.core as mx
    from mlx_lm import load,stream_generate
    from mlx_lm.sample_utils import make_sampler
    if not mx.metal.is_available():raise RuntimeError('Metal unavailable')
    mx.set_memory_limit(8*1024**3);mx.set_cache_limit(256*1024**2);mx.random.seed(42)
    os.environ['HF_HUB_OFFLINE']='1'
    model,tok=load(str(model_path),adapter_path=None if adapter is None else str(adapter),tokenizer_config={'trust_remote_code':False,'local_files_only':True})
    tok.add_eos_token('<|im_end|>');model.eval()
    new_count=0
    for row in rows[len(results):]:
        # ONLY the frozen public prompt reaches the model. Never reference/test_code.
        tokens=tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,return_dict=False,add_generation_prompt=True)
        if len(tokens)>2048:raise ValueError('Prompt exceeds frozen budget')
        path=cache/(fingerprint(row['task_id'])+'.json')
        if path.exists():
            generated=json.loads(path.read_text())
            verify_generation(generated,tokens,protocol_sha)
        else:
            started=time.monotonic();segments=[];last=None;finish=None
            with contextlib.closing(stream_generate(model,tok,tokens,max_tokens=512,sampler=make_sampler(temp=0),prefill_step_size=512)) as stream:
                for event in stream:
                    segments.append(event.text);last=event
                    if time.monotonic()-started>60:finish='generation_timeout';break
            if last is None:raise RuntimeError('No generation events')
            generated={'protocol_sha256':protocol_sha,'prompt_tokens_sha256':fingerprint(tokens),'response':''.join(segments),'prompt_tokens':len(tokens),'generation_tokens':last.generation_tokens,'finish_reason':finish or last.finish_reason,'generation_seconds':round(time.monotonic()-started,3),'peak_mlx_memory_bytes':mx.get_peak_memory()}
            generated['response_sha256']=text_sha256(generated['response'])
            generated['generation_sha256']=fingerprint(generated)
            verify_generation(generated,tokens,protocol_sha);write(path,generated)
        extracted=extract_candidate(generated['response']);status=extracted['status'];checked=None
        if status=='parsed':
            try:validate_interface(row['mutation']['code'],extracted['code'])
            except ValueError as exc:status='interface_error';extracted['message']=str(exc)[:300]
        if generated['finish_reason']=='generation_timeout':status='generation_timeout'
        elif status=='parsed':
            checked=run_pytest(extracted['code'],row['test_code'],config=execution)
            status='pass' if checked.get('all_collected_passed') and checked.get('collected_node_ids')==row['reference_node_ids'] else checked['status']
            if status=='pass' and not checked.get('all_collected_passed'):status='incomplete_execution'
            if checked.get('collected_node_ids') is not None and checked['collected_node_ids']!=row['reference_node_ids']:status='collection_changed'
        public=False if checked is None else any(n['node_id']==row['public_node_id'] and n['status']=='pass' for n in checked.get('nodes',[]))
        result={**generated,'task_id':row['task_id'],'group_id':row['group_id'],'status':status,'public_passed':public,'code':extracted['code'],'response_sha256':text_sha256(generated['response']),'code_sha256':text_sha256(extracted['code']),'execution':checked,'parse_message':extracted.get('message')}
        verify_journal(result,row,generated,execution)
        with journal.open('a') as f:f.write(json.dumps(result,ensure_ascii=False,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        results.append(result);save();new_count+=1;mx.clear_cache()
        print(f"{len(results)}/{len(rows)} {row['task_id']}: {status}",flush=True)
        if args.max_new_tasks and new_count>=args.max_new_tasks:break

if __name__=='__main__':main()
