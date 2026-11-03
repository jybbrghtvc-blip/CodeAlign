"""Freeze source-question reference-copy exclusions before any SFT updates."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256,fingerprint
from codealign.source_leakage import reference_leaks


def main():
    import pyarrow.parquet as pq
    source=json.loads(Path('configs/coverage_v3/kodcode_source.json').read_text())
    path=Path('data/kodcode_source/train.parquet')
    if file_sha256(path)!=source['sha256']:raise ValueError('Source bytes changed')
    assignment=Path('data/coverage_v3_source_v2/full_group_assignment.json')
    groups={r['task_id']:r['group_id'] for r in json.loads(assignment.read_text())}
    found=[]
    for raw in pq.read_table(path,columns=source['read_columns']).to_pylist():
        evidence=reference_leaks(raw['question'],raw['solution'])
        if evidence:
            task='kodcode/light-rl-10k/'+raw['question_id']
            found.append({'task_id':task,'group_id':groups[task],'source_record_hash':fingerprint(raw),'evidence':evidence})
    ids={r['task_id'] for r in found}
    if not {'kodcode/light-rl-10k/Docs: Python310_29778_I','kodcode/light-rl-10k/Apps_2658_I'}<=ids:raise ValueError('Independent audit reference-copy regression cases were not detected')
    report={'schema_version':1,'date':'2026-11-02','source_sha256':source['sha256'],'raw_source_count':10000,'full_group_assignment_sha256':file_sha256(assignment),'detector_sha256':file_sha256('codealign/source_leakage.py'),'policy':'Exclude entire original raw lineage component if a question contains a complete reference-module AST or a same-named nontrivial reference-function body AST. No answer removal/rewriting; no model scores.','copy_source_count':len(found),'excluded_full_group_count':len({r['group_id'] for r in found}),'excluded_group_ids':sorted({r['group_id'] for r in found}),'records':found,'limitations':['Exact AST/body matching after docstring removal does not detect paraphrased or semantically equivalent answers.','Conservative group exclusion can discard otherwise useful nonleaking neighbours.']}
    out=Path('configs/coverage_v3/instruction_leakage_exclusions.json');text=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    if out.exists() and out.read_text()!=text:raise ValueError('Frozen reference-copy scan changed')
    out.write_text(text)
    selected={json.loads(x)['task_id'] for x in Path('data/coverage_v3_source_v2/records.jsonl').read_text().splitlines()}
    print(json.dumps({'raw_copies':len(found),'copy_full_groups':report['excluded_full_group_count'],'direct_copies_in_prior_eligible6882':len(ids&selected)},ensure_ascii=False))

if __name__=='__main__':main()
