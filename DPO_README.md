# 从保留SFT到执行偏好后训练

<!-- DPO_RESULTS_START -->

本阶段已完成。增强DPO未达到事先固定的全部晋级条件，继续保留C42 SFT作为默认模型。本轮完整训练产物和负结果均保留。

| 模型 | 开发40题通过数 | 新79题通过数 | 新题三种子均值 |
|---|---:|---:|---:|
| 保留SFT C42 | 30/40 | 43/79 | — |
| 增强标签DPO | 29 / 29 / 29 | 45 / 45 / 45 | 56.96% |
| 弱标签DPO | 29 / 29 / 29 | 45 / 45 / 45 | 56.96% |
| chosen-only继续SFT | 28 / 28 / 28 | 44 / 44 / 44 | 55.70% |

[完整模型卡与限制](DPO_MODEL_CARD.md)。

<!-- DPO_RESULTS_END -->
这一阶段把模型自己生成的修复答案组成偏好对，比较DPO与继续SFT。SFT v2的历史结果和便携包继续保留在 [SFT_README](SFT_README.md)；该文件及原SFT模型卡记录的是SFT阶段交付时的状态。新的官方test派生79题只用于本阶段最后一次统一确认。

## 模型在学什么

每个输入都是同一道题的需求、一份有缺陷的Python模块和一条公开失败断言。候选全部由保留的C42 SFT生成。通过标签检查的答案作为chosen，触发断言失败的不同答案作为rejected；没有合格正负答案的输入不生成训练对。参考答案用于检查测试有效性和构造缺陷，不能冒充模型候选。

继续SFT只提高chosen答案的条件概率。DPO同时比较chosen与rejected，学习相对偏好；训练时还需要冻结的参考策略。本实验的策略初始权重、参考分数来源、所有训练种子的起点，都是同一个C42 SFT。参考分数在第一次更新前缓存，之后保持不变。

令完整completion含EOS的对数概率之和为`logπ`，DPO优化：

```text
margin = (logπ(chosen) - logπ(rejected))
       - (logπ_reference(chosen) - logπ_reference(rejected))
loss = -log(sigmoid(0.1 × margin))
```

初始策略等于参考策略时，margin为0、loss约0.693。损失下降说明模型在训练答案对上更偏向chosen，仍须通过新题修复率检验泛化。

## 经过的流程

```mermaid
flowchart LR
    A[保留C42 SFT] --> B[固定候选采样]
    B --> C[AST去重与容器标签执行]
    C --> D[冻结弱/增强匹配偏好对]
    D --> E[独立审计 只作诊断]
    D --> F[DPO 三个优化种子]
    D --> G[chosen-only继续SFT 三个优化种子]
    F --> H[开发与旧集回归]
    G --> H
    H --> I[冻结全部权重和协议]
    I --> J[新79题一次性统一确认]
```

弱标签只执行公开断言，增强标签执行全部预先写好的标签断言；两者分别在容器中运行。独立审计断言在选对冻结后才检查候选，不能据此删对、改标签或替换答案。每次生成和执行都有来源指纹，代码只在限制资源、无网络、无宿主挂载的既有Docker执行器内运行。

先对已审核的81道训练题、184个输入分别采样两轮，各1,472个位置。两轮的14/16个匹配对合并去重后只有17对/15原题，未达到20输入门槛，负结果完整保留。随后在源训练300内按ID固定预选60道未参加当前SFT的新题；独立审核后排除21道问题参考，14道没有合格缺陷，25道进入第三池，共200个采样位置。全部分支均在新最终模型输出前固定，不补题、不用参考代码凑偏好对。

## 训练与复验入口

所有命令从仓库根目录运行，需要已准备好的固定模型、保留C42适配器及Docker。原数据下载与SFT训练见SFT_README。

```sh
# 三个独立候选池；已有完整产物不应覆盖，续跑需显式 --resume
.venv/bin/python scripts/sample_sft_preferences.py --phase all
.venv/bin/python scripts/sample_sft_preferences.py --config configs/dpo_sampling_temperature1.json --output outputs/dpo_preferences_temperature1 --phase all
.venv/bin/python scripts/combine_sft_preferences.py
.venv/bin/python scripts/prepare_dpo_novel_source.py
.venv/bin/python scripts/build_dpo_novel_training.py
.venv/bin/python scripts/sample_sft_preferences_novel.py --phase all
.venv/bin/python scripts/validate_novel_preferences.py
.venv/bin/python scripts/concatenate_dpo_pairsets.py

# 提交已冻结实现和计划后，按固定顺序执行；prepare不允许绕过20输入/15原题门槛
.venv/bin/python scripts/run_posttraining_experiment.py --phase prepare --pairs outputs/dpo_preferences_training/pairs
.venv/bin/python scripts/run_posttraining_experiment.py --phase train
.venv/bin/python scripts/run_posttraining_experiment.py --phase dev
.venv/bin/python scripts/run_posttraining_experiment.py --phase regression
.venv/bin/python scripts/run_posttraining_experiment.py --phase freeze-final
.venv/bin/python scripts/run_posttraining_experiment.py --phase final
.venv/bin/python scripts/analyze_posttraining.py
```

训练种子42、7、2026改变数据顺序，均从同一个C42开始。DPO120次更新与继续SFT240次更新各有480次训练策略响应前向；实际token、参考缓存、诊断和优化器更新消耗另报，不称总FLOP相同。每次更新累积2项，保留完整优化器/RNG/数据进度，不按最终题挑检查点或最佳种子。若弱/增强所选文本相同，弱DPO是增强DPO的别名，只实际训练一次。

最终79题来自固定版本MBPP官方test500的ID预选150题，经过静态审核、先前464题近克隆排除和缺陷资格审核，不是官方MBPP pass@1。三个种子复用同一79道题，不能当成237道独立问题。统计与晋级规则在 [分析预声明](docs/experiments/dpo-analysis-plan.md) 中固定。

## 方法与来源

- Rafailov et al. [Direct Preference Optimization](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract.html), NeurIPS2023。这里复现目标函数并实现MLX训练，不宣称复现论文性能。
- 实验分支使用Arbor记录假设和负结果；过程参考Kassis, Agarwal, He, Patel & Brueckner (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)，已核对当前文献记录。代理审核是工程复核，不等于独立人工专家评审。
- 数据与模型许可、来源及本地包范围见 [DATA_NOTICES](DATA_NOTICES.md)。
