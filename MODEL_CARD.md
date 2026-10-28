# CodeAlign SFT v2 模型说明

基于固定版本 `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit` 的本地 LoRA 修复实验。输入为题意、缺陷 Python 模块和一条公开失败断言，输出完整修复模块；只生成一次 greedy 候选，最多512 token。DPO尚未训练。

## 结果及适用范围

| 模型 | 反复使用的开发40题 | 新同分布确认27题 | QuixBugs迁移40题 |
|---|---:|---:|---:|
| 原模型 | 24 | 13 | 7 |
| SFT seed42（固定代表） | 30 | 16 | 8 |
| SFT seed7 | 30 | 17 | 9 |
| SFT seed2026 | 29 | 16 | 7 |

新同分布确认的原模型通过率为48.1%，三个预定种子的均值为60.5%，增加12.35个百分点。三个种子均有改善，但代表seed42也有两道回归题；完整逐题清单见 [汇总](reports/sft_improvement_summary.json)。这些配对差异不足以宣称统计显著。

QuixBugs均值仅20.0%（原模型17.5%），对自然算法缺陷的迁移仍弱。不能称为通用代码能力超过原模型，也不宜用于无人工复核的实际代码变更。

## 训练配方

- 固定基座revision：`b3252a2f97102b1fb1571fec2c9b27219a8536be`；模型与分词器逐文件SHA校验。
- MBPP原始训练部分按问题簇划分300/74；最终监督只来自源训练300中的60题、107个已验证缺陷输入。
- 最后4层LoRA，rank8、scale16、dropout0，共1,318,912个可训练参数；基座冻结。
- 每种子480次AdamW更新，微批1、累积2、学习率5e-5及固定余弦衰减、completion-only均匀损失，每种子952次样本曝光。
- 参考模块经AST等价格式统一并包裹Python围栏；不截断超预算样本。
- seed42在看确认结果前固定为代表。权重SHA256：`1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474`。

额外深度对照与16个检查点搜索未达到预定晋级线，因此保留原C配方，没有根据新确认成绩更换模型。

## 评测边界

新确认源于此前未读的MBPP官方validation90：32题静态审核排除、7题训练近重复排除、24题没有合格可检测缺陷，全部27题进入评测。包含81条原断言和110条额外边界断言。模型只接收第一条失败的原断言；其他断言在生成后执行。它是衍生修复任务，**不是官方MBPP pass@1**。官方test500保持未读。

QuixBugs使用固定提交 `4257f44b0ff1181dedaedee6a447e133219fcebf` 的40个Python算法，按上游默认策略跳过两个慢用例，保留276个检查。它没有独立额外测试套件，空额外测试指标不提供质量证据。转换器曾遗漏Hanoi的元组预处理，在任何模型输出前修正并保留失败审计。

格式、接口、运行、资源和超时失败全部计入分母。额外测试、有限样本、代码近重复过滤不能证明语义正确性或预训练去污染。三次训练复用同一27/40道题，不构成81/120个独立样本。

## 可靠性与交付

132项测试通过，包含真实Docker和Metal检查；完成候选容器回放、提示token指纹重算、五种缓存篡改拒绝及无操作续跑。维护版训练器验证了最后检查点后的零更新导出恢复与四步数值一致性。所有生成代码只在固定、无网络、非root、无宿主挂载的受限Docker中执行。

本地适配器包：`outputs/sft_release_v2.zip`，不含基座或原始数据。命令见 [使用与复验](SFT_README.md)。旧v1包保留，旧说明见 [历史模型卡](docs/archive/MODEL_CARD_v1.md)。

来源：[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)，CC-BY-4.0，保留Google Research MBPP归属；[QuixBugs](https://github.com/jkoppel/QuixBugs)，MIT，Copyright2017–2019 James Koppel，许可副本见 [第三方声明](docs/third-party/QuixBugs-LICENSE.txt)。实验流程使用Arbor假设树及 [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)，Kassis等，2026；未复现其论文性能声明。
