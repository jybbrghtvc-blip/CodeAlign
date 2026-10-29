# CodeAlign：SFT起点的DPO受控比较

2026-10-29完成。增强DPO未达到事先固定的全部晋级条件，继续保留C42 SFT作为默认模型。本轮完整训练产物和负结果均保留。

未满足的晋级条件：对C42的配对区间下界大于0。

## 全部结果

三种子按42、7、2026排列，均从同一保留C42开始；所有最终权重在首次79题模型输出前冻结。只比较预定最终检查点，seed42预定为代表，不挑最好种子。

| 模型 | 开发40题通过数 | 新79题通过数 | 新题三种子均值 |
|---|---:|---:|---:|
| 保留SFT C42 | 30/40 | 43/79 | — |
| 增强标签DPO | 29 / 29 / 29 | 45 / 45 / 45 | 56.96% |
| 弱标签DPO | 29 / 29 / 29 | 45 / 45 / 45 | 56.96% |
| chosen-only继续SFT | 28 / 28 / 28 | 44 / 44 / 44 | 55.70% |

![最终修复率与配对区间](reports/figures/dpo_v1.svg)

- 增强标签DPO：相对C42均值变化+2.53个百分点，逐题配对bootstrap95%区间[+0.00, +6.33]。
- 弱标签DPO：相对C42均值变化+2.53个百分点，逐题配对bootstrap95%区间[+0.00, +6.33]。
- chosen-only继续SFT：相对C42均值变化+1.27个百分点，逐题配对bootstrap95%区间[+0.00, +3.80]。

三个种子复用同一79道题，不能当成237道独立问题。区间先在每题内平均三个种子，再对原题重采样10,000次；只描述这个派生题集，不覆盖任务选择、剩余语义家族相关性或优化种子总体不确定性。它不是官方MBPP pass@1，也不是通用代码能力结论。

| seed42回归 | 旧validation27 | QuixBugs40 |
|---|---:|---:|
| 保留SFT | 16 | 8 |
| 增强标签DPO | 15 | 8 |
| 弱标签DPO | 15 | 8 |
| chosen-only继续SFT | 16 | 9 |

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

默认适配器：`adapters/edit_sft_coverage_C_42`。本地完整实验包为 `outputs/dpo_experiment_v1.zip`，含保留SFT与全部九个后训练适配器、实际偏好对和审计摘要；基座、原始候选全集和优化器检查点不入包，也不提交Git。

```python
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
model, tokenizer = load(
    "models/qwen2.5-coder-1.5b-instruct-4bit",
    adapter_path="adapters/edit_sft_coverage_C_42",
)
tokenizer.add_eos_token("<|im_end|>")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "题意、缺陷模块及公开失败断言"}],
    tokenize=False, add_generation_prompt=True,
)
print(generate(model, tokenizer, prompt, max_tokens=512, sampler=make_sampler(temp=0)))
```

上例用于加载与交互，正式评分请使用已冻结的评测脚本和配置。包内模型位于`models/retained_sft`及`models/条件_seed种子`，可将adapter_path替换为解压后的对应目录；仍需固定基座。

| 模型 | seed | 权重SHA256 |
|---|---:|---|
| 保留SFT | 42 | `1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474` |
| 增强标签DPO | 42 | `02f058b079625c4bbcbb194053b49ce13a390ae5d1b61ec84d97c281d51dc7c0` |
| 增强标签DPO | 7 | `59131b31d7a6d9f08cd2d8b7ebcf8d0709028b8e05e0d12dc69f5ae7991f4aef` |
| 增强标签DPO | 2026 | `2dbba936c7636007f7a742c934d9fb7c553c9b16357d187f2aef5c0f5aed7057` |
| 弱标签DPO | 42 | `12b7212523df6ff6fb4518d31b72dd858c2172b7f62b711d82d4ae04cbbe3a40` |
| 弱标签DPO | 7 | `40e6b3f1d6482874a29efc19d06caed38950dc7e92f10fccc53133ab964fcbea` |
| 弱标签DPO | 2026 | `8d70f1f0c5595840ad0f3bc5820d8bea5dee25045d278eee2df167fb2bb0a69e` |
| chosen-only继续SFT | 42 | `5d61e3e52cb94efa9c8332fedbeff8ecd4e0574bff9bdb0c7bb7998dc4731991` |
| chosen-only继续SFT | 7 | `633074d1daedafc5ff53bdb55d95e61895f786e66f73c3a32742c16abab38adb` |
| chosen-only继续SFT | 2026 | `f3845d5d1a71a0513ce3a2f9ee4ad1dfabb63f665bbb19017e307d5e91d7c557` |

复验入口：[DPO_README](DPO_README.md)；完整逐题结果：[results.json](reports/dpo/results.json)；[终审记录](reports/dpo/final_experiment_audit.json)；冻结前置记录：[final_freeze.json](reports/dpo/final_freeze.json)；公开/本地等价源提交：[published_source_commit.json](reports/dpo/published_source_commit.json)。来源与方法见[DPO流程](DPO_README.md)及[许可说明](DATA_NOTICES.md)。
