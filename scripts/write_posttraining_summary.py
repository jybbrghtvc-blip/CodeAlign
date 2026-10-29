"""Render the complete frozen comparison, including all negative results."""

import json
from pathlib import Path


LABELS = {'strong_dpo': '增强标签DPO', 'weak_dpo': '弱标签DPO', 'chosen_sft': 'chosen-only继续SFT'}


def main():
    result = json.loads(Path('reports/dpo/results.json').read_text())
    experiment = json.loads(Path('reports/dpo/experiment_protocol.json').read_text())['protocol']
    if not result['complete'] or not result['all_declared_runs_reported'] or len(result['runs']) != 9:
        raise ValueError('Documentation requires every declared model and seed')
    baseline = result['primary_baseline']
    rows = [f"| 保留SFT C42 | {baseline['development_passed']}/40 | {baseline['final_passed']}/79 | — |"]
    for name, values in result['conditions'].items():
        dev = ' / '.join(str(x) for x in values['development_passed'])
        scores = ' / '.join(str(x) for x in values['final_passed'])
        rows.append(f"| {LABELS[name]} | {dev} | {scores} | {values['mean_pass_rate'] * 100:.2f}% |")
    table = '\n'.join(['| 模型 | 开发40题通过数 | 新79题通过数 | 新题三种子均值 |',
                       '|---|---:|---:|---:|', *rows])
    intervals = []
    for name, values in result['conditions'].items():
        change = values['versus_retained_sft']
        lo, hi = change['paired_problem_bootstrap95_percentage_points']
        intervals.append(f"- {LABELS[name]}：相对C42均值变化{change['mean_delta_percentage_points']:+.2f}个百分点，逐题配对bootstrap95%区间[{lo:+.2f}, {hi:+.2f}]。")
    promoted = result['strong_dpo_promoted']
    decision = ('增强DPO达到事先固定的全部晋级条件，按预定seed42作为新代表。' if promoted else
                '增强DPO未达到事先固定的全部晋级条件，继续保留C42 SFT作为默认模型。本轮完整训练产物和负结果均保留。')
    check_labels = {'each_seed_at_least_retained_sft': '每个种子不低于C42',
                    'mean_strictly_above_retained_sft': '均分高于C42',
                    'paired_interval_lower_above_zero': '对C42的配对区间下界大于0',
                    'mean_strictly_above_chosen_sft': '均分高于继续SFT'}
    unmet = [check_labels[key] for key, value in result['promotion_checks'].items() if not value]
    weights = ['| 模型 | seed | 权重SHA256 |', '|---|---:|---|',
               f"| 保留SFT | 42 | `{baseline['adapter_sha256']}` |"]
    for run in result['runs']:
        weights.append(f"| {LABELS[run['condition']]} | {run['seed']} | `{run['training']['adapter_sha256']}` |")
    regressions = ['| seed42回归 | 旧validation27 | QuixBugs40 |', '|---|---:|---:|',
                   f"| 保留SFT | {baseline['regression_passed']['mbpp_regression']} | {baseline['regression_passed']['quixbugs_regression']} |"]
    for run in result['runs']:
        if run['seed'] == 42:
            regressions.append(f"| {LABELS[run['condition']]} | {run['comparisons']['mbpp_regression']['candidate_passed']} | {run['comparisons']['quixbugs_regression']['candidate_passed']} |")
    card = f'''# CodeAlign：SFT起点的DPO受控比较

2026-10-29完成。{decision}

未满足的晋级条件：{'；'.join(unmet) if unmet else '无'}。

## 全部结果

三种子按42、7、2026排列，均从同一保留C42开始；所有最终权重在首次79题模型输出前冻结。只比较预定最终检查点，seed42预定为代表，不挑最好种子。

{table}

![最终修复率与配对区间](reports/figures/dpo_v1.svg)

{chr(10).join(intervals)}

三个种子复用同一79道题，不能当成237道独立问题。区间先在每题内平均三个种子，再对原题重采样10,000次；只描述这个派生题集，不覆盖任务选择、剩余语义家族相关性或优化种子总体不确定性。它不是官方MBPP pass@1，也不是通用代码能力结论。

{chr(10).join(regressions)}

旧40/27/Quix40均已用于开发或回归，没有与新79题合并成更大的未见样本。QuixBugs没有独立额外断言，空额外检查的通过率不提供质量证据。

## 数据与训练

唯一候选来源、策略起点与参考策略为C42 SFT。两轮184输入各采样1,472次，AST去重后只有17对/15原题，未达门槛；在源训练300内再固定预选60道新题，审核后25题可构造合格缺陷，新增200候选。最终从3,144个位置得到27对/25道原题。

25题中12道与SFT的60道源题重叠，对应14个偏好输入；27个实际偏好输入的example_id、提示和缺陷代码均未作为原SFT训练输入。候选由模型生成并保留原始指纹，参考代码不充作模型候选。独立弱/增强检查分别执行，仅断言失败者充当逻辑负例。

弱与增强仅1个chosen文本不同。冻结后审计通过数为弱26/27、增强27/27，rejected均0/27。该942案例的any/all错误已能被其余源检查识别，不能单独归功于新增边界测试。盲写的审计断言与标签断言存在部分重合：新池配对10题的33条审计断言中10条AST与额外标签相同。独立作者不等于断言完全不重合，有限测试也不证明语义正确。原始错误弱标签完整保留，审计未用于删对、改标或换答案。

基座为固定revision的Qwen2.5-Coder-1.5B-Instruct 4-bit MLX模型；最后4层LoRA，rank8、scale16、dropout0，共1,318,912个可训练参数。DPO beta0.1、120更新；chosen-SFT240更新；累积2，学习率1e-6、5步warmup后余弦衰减。各run均480次训练策略响应前向，token、优化器步数、参考缓存和诊断成本不同，不宣称总FLOP相同。

参考completion含EOS的序列log概率在更新前缓存，不做长度平均，更新后不重算为新的参考。全部起点差为0、DPO初始loss=log2。训练目标改善仅说明训练偏好被优化，修复率仍按上表判断。

## 可靠性与产物

172项工程测试通过。真实九组共1,440更新、4,320次训练策略响应前向；独立CPU审核33个检查点和3,795个优化器/RNG数组。真实完整续跑后245个模型、缓存、原SFT文件的字节均不变。旧SFT v2包保持原SHA256 `3ad0e34a654505e8275b0986c26ad60554d9283c2c3cfe0c20cb8dd3931a76fe`。

源实现、分词器、训练对、容器执行配置、解码和全部评测产物均有指纹。新79题从固定MBPP官方test500按ID预选150题，再完成参考/断言审核、与先前464题近克隆筛除和首合格缺陷选择，不按模型分数补题。不能保证预训练去污染或完全语义独立。

默认适配器：`{result['recommended_adapter']}`。本地完整实验包为 `outputs/dpo_experiment_v1.zip`，含保留SFT与全部九个后训练适配器、实际偏好对和审计摘要；基座、原始候选全集和优化器检查点不入包，也不提交Git。

```python
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
model, tokenizer = load(
    "models/qwen2.5-coder-1.5b-instruct-4bit",
    adapter_path="{result['recommended_adapter']}",
)
tokenizer.add_eos_token("<|im_end|>")
prompt = tokenizer.apply_chat_template(
    [{{"role": "user", "content": "题意、缺陷模块及公开失败断言"}}],
    tokenize=False, add_generation_prompt=True,
)
print(generate(model, tokenizer, prompt, max_tokens=512, sampler=make_sampler(temp=0)))
```

上例用于加载与交互，正式评分请使用已冻结的评测脚本和配置。包内模型位于`models/retained_sft`及`models/条件_seed种子`，可将adapter_path替换为解压后的对应目录；仍需固定基座。

{chr(10).join(weights)}

复验入口：[DPO_README](DPO_README.md)；完整逐题结果：[results.json](reports/dpo/results.json)；[终审记录](reports/dpo/final_experiment_audit.json)；冻结前置记录：[final_freeze.json](reports/dpo/final_freeze.json)；公开/本地等价源提交：[published_source_commit.json](reports/dpo/published_source_commit.json)。来源与方法见[DPO流程](DPO_README.md)及[许可说明](DATA_NOTICES.md)。
'''
    Path('DPO_MODEL_CARD.md').write_text(card)
    readme = Path('README.md').read_text()
    old_body = readme[readme.index('## 本地环境'):]
    intro = f'''# CodeAlign

执行反馈驱动的小模型代码修复后训练实验，包含SFT、偏好数据生成与审计、MLX DPO及受控评测。

**首轮DPO比较已完成全部九组训练及新79题确认。** {decision}

{table}

![DPO最终对照](reports/figures/dpo_v1.svg)

当前入口：[完整结果与模型说明](DPO_MODEL_CARD.md)、[流程与复验](DPO_README.md)、[逐题审计结果](reports/dpo/results.json)、[简历据实描述](docs/resume-project.md)。本地全部模型包为`outputs/dpo_experiment_v1.zip`，二进制权重不进入Git。

SFT v2历史阶段：源训练60题/107输入，三个种子各480更新；当时新validation派生27题原模型13/27、SFT16/27、17/27、16/27，QuixBugs仅小幅变化。详见[SFT阶段说明](SFT_README.md)与[SFT v2交付快照](MODEL_CARD.md)。这些27/40题在DPO阶段只作已见回归。

以下保留历史阶段的操作记录，其中“下一步”等表述记录当时状态；当前结果以上述DPO入口为准。

'''
    Path('README.md').write_text(intro + old_body)
    path = Path('DPO_README.md')
    source = path.read_text()
    begin, end = '<!-- DPO_RESULTS_START -->', '<!-- DPO_RESULTS_END -->'
    if begin in source:
        source = source[:source.index(begin)] + source[source.index(end) + len(end):]
    head, body = source.split('\n', 1)
    source = head + '\n\n' + begin + '\n\n本阶段已完成。' + decision + '\n\n' + table + '\n\n[完整模型卡与限制](DPO_MODEL_CARD.md)。\n\n' + end + '\n' + body.lstrip('\n')
    path.write_text(source)
    resume = Path('docs/resume-project.md')
    old = resume.read_text()
    marker = '<!-- DPO_COMPLETED_RECORD -->'
    if marker in old:
        old = old[:old.index(marker)]
    old += f'''\n{marker}
## 2026-10-29：已完成的偏好后训练工作

- 在Apple silicon上实现4-bit Qwen2.5-Coder-1.5B的MLX LoRA/DPO训练，完成completion-only掩码、冻结参考缓存、梯度累积及优化器/RNG恢复验证。
- 从3,144个模型采样位置经AST去重与受限Docker执行得到27对/25题，构造弱/增强标签与盲写审计；发现并保留1例any/all公开测试漏检，披露审计断言部分重合。
- 完成弱DPO、增强DPO、chosen-only继续SFT各3个种子的九组实验，在新79题上按固定协议逐题对照，并报告配对不确定性及全部回归。

最终结果：{decision} {('可写受控实验范围内的具体提升，并注明题集和比较范围。' if promoted else '可以写完整实现、实验设计及题集限定的实际分数；需注明未达晋级门槛，不能表述为显著提升或通用能力超过SFT。')}

面试复习重点：DPO参考项、序列log概率与mask、为何训练loss下降不保证greedy修复率上升，以及为什么三个种子不等于三倍独立测试题。按实际掌握的内容组织回答。
'''
    resume.write_text(old)
    print(json.dumps({'model_card': 'DPO_MODEL_CARD.md', 'recommended_adapter': result['recommended_adapter'], 'promoted': promoted}, ensure_ascii=False))


if __name__ == '__main__':
    main()
