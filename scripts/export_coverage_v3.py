"""Export verified local coverage adapters and evidence as a deterministic ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codealign.evaluation import file_sha256,fingerprint
from codealign.sft_artifacts import verify_adapter


def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('outputs/coverage_v3_release.zip'));a=p.parse_args()
    result= json.loads(Path('reports/coverage_v3/results.json').read_text())
    saved=json.loads(Path('reports/coverage_v3/final_registry.json').read_text());reg=saved['registry']
    if fingerprint(reg)!=saved['sha256'] or result['registry_sha256']!=saved['sha256']:raise ValueError('Final results/registry identity differs')
    if file_sha256('configs/coverage_v3/quality_filter.json')!=reg['quality_filter_sha256']:raise ValueError('Quality population changed')
    source=json.loads(Path('configs/model_smoke.json').read_text())
    from scripts.audit_coverage_v3_delivery import audit
    preexport=audit(Path.cwd(),None)
    dump(Path('reports/coverage_v3/preexport_acceptance.json'),preexport)
    default=result['promotion']['default_model'];names=['base','retained',*reg['selected_models']]
    labels={'base':'原始模型','retained':'保留 SFT'}
    table=['| 模型 | KodCode 主集（192） | MBPP 派生确认（92） |','|---|---:|---:|']
    comparisons=[]
    for name in names:
        row=result['models'][name];label=labels.get(name,'扩容 SFT seed '+str(reg['models'][name]['seed']))
        table.append(f"| {label} | {row['pytest_final']['primary']['passed']}/192 | {row['mbpp_final']['primary']['passed']}/92 |")
        if name in reg['selected_models']:
            c=result['comparisons_to_retained'][name]['pytest_final'];lo,hi=c['paired_bootstrap_95_percentile_pp']
            comparisons.append(f"- seed {reg['models'][name]['seed']}：较保留 SFT 提高 {c['gain_percentage_points']:.2f} 个百分点，配对 bootstrap 95% 区间 [{lo:.2f}, {hi:.2f}]。")
    status='通过预注册晋升条件，默认采用选定设置的 seed42。' if result['promotion']['passed'] else '未同时通过全部预注册晋升条件；默认仍为保留 C42，扩容模型作为实验候选。'
    text='# CodeAlign 扩容 SFT 实验\n\n'+status+'\n\n'+'\n'.join(table)+'\n\n'+'\n'.join(comparisons)+'\n\n'
    text+='从同一个保留 SFT 出发，使用 942 道不同源组的新训练题并回放原 C107；每轮固定 1000 次更新、2000 次样本前向、25% anchor 曝光。先比较 1e-5 与 5e-5 两档学习率，按固定开发主集选设置，再以 seed7、2026独立复跑；不挑中途checkpoint或最优评测种子。\n\n'
    text+='训练前修正了“先删题再分组”造成的同源桥接问题；对全部10000道源题先做分组，并执行题干答案复制扫描与25题静态盲审。原1000个合格训练组剔除58个已知质量问题组，实际保留942。执行测试通过不等于需求语义正确。\n\n'
    text+='原冻结KodCode开发100/最终200仍全部单次贪心生成；主要分数统一使用事先固定的96/192个未标记组，全量只作为敏感性结果。MBPP最终92题来自另行保留的200道源题，经静态审查、去重、参考与独立边界断言资格验证；全部合格题计分。它们是派生修复任务，不能称为官方MBPP成绩。最终结果从未用于调参。\n\n'
    text+='完整结果与模型权重哈希见 `reports/coverage_v3/results.json` 和 `final_registry.json`。三次训练共享同一评测题集，不能把题数乘以三个种子。数据规模、更新预算等共同变化，因此本轮不能把全部增益单独归因为题数。\n\n'
    text+='## 运行与复现\n\n```sh\n.venv/bin/python scripts/run_coverage_v3_completion.py\n.venv/bin/python scripts/export_coverage_v3.py\n```\n\n'
    text+='本地模型包为 `outputs/coverage_v3_release.zip`，不包含原始基础模型、数据集、优化器、私有文件或运行环境。解压后按 `default_model.json` 选择模型目录；使用固定版本 mlx-lm0.31.3、MLX0.32.4、Transformers5.20.2及固定Qwen2.5-Coder1.5B4bit基础权重加载。代码与源数据下载锁在GitHub仓库，执行证据和完整训练报告随包提供。\n\n'
    text+='```sh\npython -m mlx_lm.generate --model /path/to/pinned/base --adapter-path /path/to/package/models/'+default+' --max-tokens 512 --temp 0 --prompt "Task: ..."\n```\n\n'
    text+='## 来源与范围\n\n[KodCode Light RL10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K)为CC BY-NC4.0来源，本包按非商业学习研究用途提供；[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)来源为CC BY4.0。代码许可证不替代数据来源条款。保留源revision、SHA与署名，不上传原始数据。\n\n'
    text+='使用Arbor skill组织冻结假设与独立检查，方法来源已记录于实验计划，引用 [Kassis et al., Scientific Agent Skills, 2026](https://doi.org/10.48550/arXiv.2609.00065)。相似度分组、有限测试与代理静态审查不证明语义独立、普遍正确或无预训练污染。这些是小模型的合成单处错误修复结果，不能外推到真实仓库修复或通用编程能力。\n'
    Path('COVERAGE_V3_README.md').write_text(text)
    card='# Coverage SFT model card\n\n'+status+'\n\n'+f"Default model: `{default}`. Base: `{source['repo_id']}` revision `{source['revision']}`.\n\n"
    card+='Last4 transformer layers, LoRA rank8/scale16/dropout0;1,318,912 trainable parameters. Exact retained-C42 initialization is independently verified. Full selected-seed quality, fixed criteria and limitations appear in README and results.json.\n\n'
    card+='942 expanded source groups +107 anchor inputs; supervised targets are canonical source-reference modules that passed finite pytest qualification, not certified human gold. KodCode CC BY-NC4.0 and MBPP CC BY4.0 attribution and limits accompany this educational noncommercial release.\n\n'
    card+='All selected seeds are included; the losing pilot is included as an experimental artifact. No training/evaluation seed is chosen after final scores. Default promotion follows only the frozen criteria. Base weights and raw datasets are excluded.\n'
    Path('COVERAGE_V3_MODEL_CARD.md').write_text(card)
    files={}
    def add(target,path):
        path=Path(path)
        if path.is_symlink() or not path.is_file() or target.startswith('/') or '..' in Path(target).parts:raise ValueError('Unsafe release entry')
        files[target]=path.read_bytes()
    add('README.md','COVERAGE_V3_README.md');add('MODEL_CARD.md','COVERAGE_V3_MODEL_CARD.md')
    add('configs/model_smoke.json','configs/model_smoke.json');add('configs/quality_filter.json','configs/coverage_v3/quality_filter.json')
    add('configs/experiment_plan.json','configs/coverage_v3/experiment_plan_reviewed.json')
    if Path('DATA_NOTICES.md').is_file():add('DATA_NOTICES.md','DATA_NOTICES.md')
    for name,m in reg['models'].items():
        if m['adapter_path'] is None:continue
        path=Path(m['adapter_path']);verify_adapter(path,source)
        if file_sha256(path/'adapters.safetensors')!=m['adapter_sha256']:raise ValueError('Packaged weights differ from frozen registry')
        for filename in ['adapters.safetensors','adapter_config.json','protocol.json','report.json','finalization.json']:
            if (path/filename).is_file():add('models/'+name+'/'+filename,path/filename)
    for filename in ['results.json','development_results.json','final_registry.json','training_artifact_audit.json','data_pipeline_review.json','data_pipeline_review.md','training_clearance.json','published_training_source.json','preexport_acceptance.json']:
        add('reports/'+filename,Path('reports/coverage_v3')/filename)
    for name,m in reg['models'].items():
        if not m.get('evaluate_final'):continue
        for cohort in ['pytest_final','mbpp_final']:
            for filename in ['report.json','protocol.json','results.jsonl']:add('evaluations/'+name+'/'+cohort+'/'+filename,Path(m['output_root'])/cohort/filename)
    default_info={'model':default,'adapter_path':'models/'+default,'adapter_sha256':reg['models'][default]['adapter_sha256'],'promotion_passed':result['promotion']['passed']}
    dump(Path('DEFAULT_MODEL.json'),{'model':default,'adapter_path':reg['models'][default]['adapter_path'],'adapter_sha256':reg['models'][default]['adapter_sha256'],'promotion_passed':result['promotion']['passed'],'source_registry_sha256':saved['sha256']})
    files['default_model.json']=(json.dumps(default_info,indent=2)+'\n').encode()
    manifest={'schema_version':1,'registry_sha256':saved['sha256'],'files_sha256':{name:hashlib.sha256(data).hexdigest() for name,data in sorted(files.items())},'model_labels':[name for name,m in reg['models'].items() if m['adapter_path'] is not None],'default_model':default,'base_weights_included':False,'raw_datasets_included':False,'optimizer_included':False}
    files['release_manifest.json']=(json.dumps({'sha256':fingerprint(manifest),'manifest':manifest},indent=2)+'\n').encode()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;z.writestr(info,data)
    with zipfile.ZipFile(a.output) as z:
        if z.testzip() is not None or set(z.namelist())!=set(files):raise ValueError('Export archive integrity mismatch')
        for name,expected in manifest['files_sha256'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('Export member checksum mismatch')
    receipt={'schema_version':1,'path':str(a.output),'bytes':a.output.stat().st_size,'sha256':file_sha256(a.output),'members':len(files),'models':manifest['model_labels'],'default_model':default,'registry_sha256':saved['sha256'],'complete':True}
    dump(Path('reports/coverage_v3/release_package.json'),receipt);print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
