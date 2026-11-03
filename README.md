# CodeAlign

执行反馈驱动的小模型代码修复后训练实验，包含SFT、偏好数据生成与审计、MLX DPO及受控评测。

## 当前版本：扩容 SFT（2026-11-03）

使用942道通过质量筛选的新训练题，加原C107输入的25%回放；比较两档学习率后固定设置，以三个预定种子复跑。五个模型在同一封存题集上单次贪心确认，三种子均通过事先规定的晋升条件，默认模型现为扩容SFT seed42。

| 模型 | 新KodCode主确认192题 | 独立MBPP派生确认92题 |
|---|---:|---:|
| 原始未微调模型 | 63/192 | 45/92 |
| 保留SFT C42 | 97/192 | 50/92 |
| 扩容SFT seed42 | **170/192** | **65/92** |
| 扩容SFT seed7 | 170/192 | 63/92 |
| 扩容SFT seed2026 | 166/192 | 60/92 |

seed42较C42分别提高38.02和16.30个百分点，配对任务bootstrap95%区间为[30.73,45.31]与[6.52,26.09]个百分点。所有种子均报告；三个种子不增加独立题数。这些是有限测试验证的派生修复任务，不能外推到真实仓库或通用编程能力。

入口：[扩容结果与复现](COVERAGE_V3_README.md)、[模型卡](COVERAGE_V3_MODEL_CARD.md)、[完整数值](reports/coverage_v3/results.json)、[独立验收](reports/coverage_v3/delivery_acceptance.json)、[简历据实描述](docs/resume-project.md)。本地便携模型包为`outputs/coverage_v3_release.zip`，含五份适配器和原始执行证据；二进制权重和原始数据不进入Git。

先修复全来源分组的桥接问题，再剔除题干暴露答案及已知错误参考。主评测ID在训练前冻结：KodCode192题为原200题的固定质量过滤子集，全200题仅作敏感性结果。旧79题现在只属于已见开发，不与这次新确认题混用。

## 历史DPO v1（2026-10-29）

**首轮DPO比较已完成全部九组训练及新79题确认。** 该历史轮次增强DPO未达到事先固定的全部晋级条件，当时继续保留C42 SFT。本轮完整训练产物和负结果均保留。

| 模型 | 开发40题通过数 | 新79题通过数 | 新题三种子均值 |
|---|---:|---:|---:|
| 保留SFT C42 | 30/40 | 43/79 | — |
| 增强标签DPO | 29 / 29 / 29 | 45 / 45 / 45 | 56.96% |
| 弱标签DPO | 29 / 29 / 29 | 45 / 45 / 45 | 56.96% |
| chosen-only继续SFT | 28 / 28 / 28 | 44 / 44 / 44 | 55.70% |

![DPO最终对照](reports/figures/dpo_v1.svg)

DPO历史入口：[完整结果与模型说明](DPO_MODEL_CARD.md)、[流程与复验](DPO_README.md)、[逐题审计结果](reports/dpo/results.json)、[简历据实描述](docs/resume-project.md)。本地全部模型包为`outputs/dpo_experiment_v1.zip`，二进制权重不进入Git。

SFT v2历史阶段：源训练60题/107输入，三个种子各480更新；当时新validation派生27题原模型13/27、SFT16/27、17/27、16/27，QuixBugs仅小幅变化。详见[SFT阶段说明](SFT_README.md)与[SFT v2交付快照](MODEL_CARD.md)。这些27/40题在DPO阶段只作已见回归。

以下保留历史阶段的操作记录，其中“下一步”等表述记录当时状态；当前结果以上述扩容SFT入口为准。

## 本地环境

Apple silicon，Python 3.13。项目使用独立虚拟环境；单步训练及本次推理的实测资源记录分别见训练报告和基线报告。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python scripts/check_mlx.py
.venv/bin/python -m unittest discover -s tests -v
```

Metal 检查需要在能访问 GPU 的本地进程运行。完整依赖冻结记录见 requirements-lock.txt。

## 第一步 数据阅读与检查

```sh
.venv/bin/python scripts/prepare_mbpp.py
.venv/bin/python -m unittest discover -s tests -p test_data.py -v
```

脚本只下载固定版本的 MBPP 原始训练部分，不执行其中的代码。样本在 `data/mbpp_source/review_samples.md`，检查说明见 [数据阅读](docs/lessons/01-data.md)。当前原问题池为 300 条 train、74 条 dev；相似簇保持在同一划分，尚不是可直接训练的修复数据。

## 第二步 执行验证与首次训练

Docker Desktop 启动后，按 [首次训练说明](docs/lessons/02-first-training-step.md) 准备固定镜像和模型。核心命令为：

```sh
.venv/bin/python scripts/build_repair_data.py
.venv/bin/python scripts/download_smoke_model.py
.venv/bin/python scripts/train_sft_smoke.py --output adapters/sft_smoke_repeat
```

执行器使用无网络、只读根文件系统、非 root 身份、资源与超时限制，不挂载宿主目录。源码/变异仅在容器内执行。训练继续使用本机 MLX；不会在容器内训练 Mac GPU 模型。

本次只有一条样本参加一次优化器更新，训练样本 loss 由 0.770911 降至 0.717218；这个变化不代表泛化性能改善。训练报告在 `reports/sft_smoke.json`。模型、原始数据和适配器留在本地，不进入 Git。

整体检查（需 Metal 和 Docker 引擎可用）：

```sh
CODEALIGN_RUN_CONTAINER_TESTS=1 .venv/bin/python -m unittest discover -s tests -v
```

## 第三步 原模型开发集基线

```sh
.venv/bin/python scripts/build_dev_pilot.py
.venv/bin/python scripts/evaluate_repairs.py
```

数据构建拒绝覆盖已有开发集；评测输出默认位于 `outputs/base_dev_pilot_v1/`。中断后使用 `--resume`，模型、数据、解码或评测代码指纹变化时会拒绝续跑。重新评测请指定新的 `--output`。

模型每题只看需求、缺陷代码和一条公开失败检查，贪心生成一次，最多 512 token。评价使用原有 3 条检查及事先编写的 3 条边界检查，所有生成代码仅在 Docker 内执行。20 个问题及相似簇均未进入本项目的训练划分。

结果为 14 题通过、5 题断言失败、1 题运行错误。33 项数学、数据、解析与 Docker 检查通过，续跑及协议变更拒绝检查也已通过。配置、逐题摘要和失败分析见 [基线说明](docs/lessons/03-baseline.md) 与 `reports/base_dev_pilot.json`；完整输出留在本地。旧的 8/2 冒烟数据只用于工程验证，不用于本次成绩。

## 第四步 完整 SFT 与逐题对照

```sh
.venv/bin/python scripts/build_sft_data.py
.venv/bin/python scripts/train_sft.py --report reports/sft_v1_training.json
.venv/bin/python scripts/evaluate_repairs.py --config configs/eval_sft_v1.json --output outputs/sft_v1_dev_pilot
.venv/bin/python scripts/compare_repairs.py
```

训练输出默认在 `adapters/sft_v1/`。`--resume` 恢复 LoRA、AdamW 状态、随机状态与数据进度；`--max-new-steps` 可用于分段运行。训练开始前固定选择最后一个检查点；本轮没有按生成成绩挑选训练步数。

复现新一轮时，先重新建立第三步的基线，并将其 `outputs/base_dev_pilot_v1/report.json` 复制到 `reports/base_dev_pilot.json`，再训练与比较。执行日志包含耗时，重建清单的指纹可能变化，严格对照应使用同一轮冻结数据下的两份评测报告。历史报告保留在 Git 提交中；已有非空输出目录不会被覆盖。

本轮 41 项检查通过，并验证过从第 4 步真实恢复训练、最终适配器重载和训练/评测权重哈希一致。详见 [SFT 结果与损失解读](docs/lessons/04-sft-v1.md)。

![首轮 SFT 的训练损失、开发损失与修复成功率](reports/figures/sft_v1.svg)

图表使用独立可选环境，不改变训练依赖：

```sh
python3 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r requirements-plot-lock.txt
.venv-plot/bin/python scripts/plot_sft.py
```

## 第五步 检查点与导入遗漏诊断

已评测现有第 15、30 步权重，未新增训练。固定开发题通过数依次为：原模型 14/20，第 15 步 12/20，第 30 步 13/20，第 60 步 13/20。三处导入相关 NameError 在第 15 步就已出现。

全部 60 条训练答案都保留完整源参考模块，6 条带导入。原模型输出均带代码块包装，而训练目标及这三个 SFT 阶段的输出均为裸代码。该变化尚未被证明是原因，下一轮将只改变目标包装格式做对照。

详见 [检查点诊断](docs/lessons/05-checkpoint-diagnosis.md)、`reports/sft_v1_checkpoint_diagnosis.json` 和 [下一轮预定计划](docs/experiments/sft-v2-format-plan.md)。这次属于事后开发诊断，原 SFT v1 最终成绩继续保留为 13/20。

## 第六步 目标格式对照

已执行此前的计划：仅给同一训练模块增加 Python 代码块包装，从同一基础模型重新完成 60 次更新。固定开发题上，SFT v2 为 12/20（60%）；v1 为 13/20（65%），原模型为 14/20（70%）。v2 的导入相关 NameError 由 3 题降为 0 题，仍有 8 道逻辑失败，未取得总体成功率收益。

```sh
.venv/bin/python scripts/train_sft.py --config configs/sft_v2_format.json --output adapters/sft_v2_format --report reports/sft_v2_format_training.json
.venv/bin/python scripts/evaluate_repairs.py --config configs/eval_sft_v2_format.json --output outputs/sft_v2_format_dev_pilot
.venv/bin/python scripts/analyze_format_control.py
```

原路径另做 4 步工程核验，损失、参数、优化器和随机状态均与历史值一致。v2 实验本身从基础模型新起 60 步，包装使答案 token 增加 546 个（约 7.92%），更新数和样本数一致，token 数不完全一致。48 项检查通过。

详见 [格式对照结果](docs/lessons/06-format-control.md) 与 `reports/sft_v2_format_control.json`。原计划及旧报告保留原样；此后训练器默认只写本地输出报告，`--report` 用于显式保存报告副本。跨实现版本的精确续训仍需匹配原协议。

v2 保留为格式消融，不替换原 SFT 主线。

## 第七步 偏好数据可用性审计

已用固定 SFT v1 在 12 道训练题上各生成 8 个候选，共 96 个；同题 AST 去重后为 34 个实现。只有 3 道题同时具备通过和逻辑失败答案，弱标签及增强标签各得到 3 对，使用相同的 3 个 Prompt。5 道题没有通过候选，4 道题没有所需负例。

```sh
.venv/bin/python scripts/sample_preferences.py
.venv/bin/python scripts/analyze_preference_pilot.py
```

完整候选及答案对位于本地 `outputs/preference_pilot_v1/`；续跑使用 `--resume`，更改采样、模型、数据或程序会拒绝混用。标签用一条公开检查或 6 条增强检查；额外 3 条审计检查在训练对冻结后执行，不回流修改标签。所选正例均通过审计，本批未发现弱检查通过但增强检查失败的正例，不能据此声称标签噪声或 DPO 收益。

本轮无参数更新，53 项检查通过。详见 [偏好数据说明与真实答案对](docs/lessons/07-preference-pilot.md)、`reports/preference_pilot.json` 和 [扩容计划](docs/experiments/preference-expansion-plan.md)。该扩容计划现已暂缓，先改进 SFT。

## 第八步 优先改进 SFT

全部 60 条训练输入上，原模型通过 29/60，v1 通过 46/60，说明已经学到部分修复，但未充分拟合。关键修复 token 的 CE 仍为 0.572，远高于其余位置的 0.077。

已完成仅提高关键 token 权重的 v3 对照：关键位置教师强制 top-1 从 47/60 提至 55/60，但训练输入和开发题通过数仍分别为 46/60、13/20。局部 loss 改善没有变成完整修复收益。

详见 [完整训练集诊断](docs/lessons/08-sft-training-diagnosis.md) 与 [v3 事前计划](docs/experiments/sft-v3-repair-weight-plan.md)。后续四格对照和拟合检查已完成，结果见第九步；继续暂缓 DPO。

## 第九步 区分训练拟合与泛化

代码块与关键权重组合 v4 在训练输入通过 51/60，开发仍为 13/20。固定将训练延长至 8 遍、240 次更新的 v5，训练输入通过 60/60，开发仍为 13/20。不能把训练集满分写成模型效果提升。

```sh
.venv/bin/python scripts/train_sft.py --config configs/sft_v5_fit_budget.json --output adapters/sft_v5_fit_budget_new
.venv/bin/python scripts/prepare_sft_expansion_review.py
```

另 40 道候选只使用原训练划分、按稳定哈希选取，16 道含导入。它们已通过原有检查，仍需需求核对及独立边界测试，尚未进入训练。

详见 [本轮结果与下一步](docs/lessons/09-sft-fit-and-generalization.md)、`reports/sft_controls_summary.json` 和 `reports/sft_controls_verification.json`。普通 SFT 路径另外重放前 4 步，损失、LoRA、优化器和随机状态精确复现；62 项检查通过。

![训练拟合与开发成绩](reports/figures/sft_controls.svg)

## 第十步 审核并扩充训练数据

40 道候选最终有 29 道参考解通过独立边界检查、11 道排除；15 道新增题可构造有效缺陷，得到 27 条新修复输入。相同 240 次更新下，扩充后的 v6 训练通过 87/87，开发为 12/20。零运行错误仍不代表逻辑修复收益。

详见 [审核、真实反例与训练结果](docs/lessons/10-reviewed-data-expansion.md) 和 `reports/sft_v6_expansion_summary.json`。原样本、划分、评测和逐步学习率均经过核验；实际样本暴露和 token 不完全相同，已披露。随后已按 [排版对照计划](docs/experiments/sft-v7-source-layout-plan.md) 完成第十一步。

## 第十一步 统一目标正文排版

v7 只对正确目标正文执行 AST 保真的统一排版，再使用相同代码块包装。相同数据、样本顺序、学习率与 240 步下，开发通过 15/20，v6 为 12/20、原模型为 14/20；训练通过 87/87。相对原模型修好 4 题、退步 3 题，净多一道，尚不能宣称稳定提升。

详见 [排版对照与逐题结果](docs/lessons/11-source-layout-control.md)。旧路径另重放前 60 步，损失、梯度、参数、优化器和随机状态均精确一致。随后已按 [确认计划](docs/experiments/sft-confirmation-plan.md) 及 [完整验收协议](docs/experiments/sft-closure-plan.md) 完成第十二步。

![排版对照的开发成绩](reports/figures/sft_source_layout.svg)

## 第十二步 完成 SFT 复训、确认、自审和交付

三个种子的训练输入均通过 87/87，旧开发集均为 15/20。确认候选在任何确认输出前审核冻结，最终保留原 6 道与补充 14 道；分别报告结果，合并确认题的原模型为 10/20、三个 SFT 为 13/20、11/20、13/20。覆盖 19 个语义族，不把三个种子当成三倍独立题目，不作广泛或显著性提升宣称。

```sh
.venv/bin/python scripts/run_sft_acceptance.py --stage all --report-dir reports
.venv/bin/python scripts/analyze_sft_acceptance.py
.venv/bin/python scripts/audit_sft_acceptance.py
.venv/bin/python scripts/repair_with_sft.py --request examples/sft_repair_request.json --adapter outputs/sft_release_v1 --output outputs/my_repair.json --verify
```

83 项检查通过。便携包的解压、CRC、所有 SHA256、重复导出、错误配置和被篡改缓存均经过验证；包内适配器已真实加载并生成通过 6 项检查的已见示例。自审与失败详情见 [阶段完成报告](docs/lessons/12-sft-completion.md)，使用说明见 [SFT_README.md](SFT_README.md)。

![完整确认结果，保留原子集的回退](reports/figures/sft_acceptance.svg)

## 项目路线

1. 固定公开数据版本，先按原始问题划分，再构造代码缺陷和修复样本。
2. 以基础模型和 LoRA-SFT 建立可比较基线。
3. 在隔离执行环境中验证候选修复，构造带证据的偏好对。
4. 参考原始 DPO 实现，完成 MLX 训练适配并验证梯度、mask 与参考策略。
5. 比较弱测试标签与增强测试标签对 DPO 的影响，使用独立测试评估。

详细范围、阶段交付和实验协议见 [项目工作流](PROJECT_WORKFLOW.md)。

## 开源来源

- [MLX-LM](https://github.com/ml-explore/mlx-lm)：本地推理与 LoRA-SFT 框架。
- [DPO 原始实现](https://github.com/eric-mitchell/direct-preference-optimization)：算法复现参考；MLX 适配不等于原论文结果复现。
- [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)：候选公开数据来源；使用时保留其独立许可与来源记录。
- [EvalPlus](https://github.com/evalplus/evalplus)：代码生成评测的候选工具；自建修复任务结果不能称作官方生成任务分数。
