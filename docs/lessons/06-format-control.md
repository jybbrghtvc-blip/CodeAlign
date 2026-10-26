# 格式对照：导入错误减少，修复成功率未提高

按此前保存的计划，本轮仅将 SFT 训练目标从裸代码改为用一段 Python 代码块包裹的同一模块。模块正文、Prompt、训练问题、数据顺序、模型、随机种子和其余训练配置保持相同。SFT v2 从原基础模型重新开始，使用预先选定的最终第 60 步。

固定 20 道开发题上，SFT v2 通过 12/20（60%），SFT v1 为 13/20（65%），原模型为 14/20（70%）。导入相关 NameError 从 v1 的 3 题降到 0 题，但逻辑错误仍然存在，且有新的退步。本轮没有取得这批开发题上的总体成功率收益。

![格式对照的执行结果与学习曲线](../../reports/figures/sft_v2_format_control.svg)

## 先核验旧路径没有改变

本次给通用训练器增加了可配置的目标包装方式与独立报告路径。为检查这些改动没有意外改变原训练计算，另用原来的裸代码配置复现了前 4 步：

- 初始训练、开发 loss 与历史值完全一致。
- 前 4 步的数据顺序、loss、梯度范数与学习率完全一致。
- 第 4 步 LoRA 参数最大差值为 0，适配器文件 SHA256 一致。
- 优化器与随机状态中的数组值全部一致。

这 4 次更新是独立工程核验，不作为 v2 的起点。v2 实验另从同一基础模型开始，仍为 60 次更新。核验记录在 `reports/sft_v2_raw_path_validation.json`，可用 `scripts/validate_raw_training_path.py` 复核。

## 控制了什么，实际预算有哪些变化

| 项目 | SFT v1 | SFT v2 |
|---|---|---|
| 训练原问题／修复样本 | 34／60 | 34／60 |
| 训练轮数／参数更新数 | 2／60 | 2／60 |
| 可训练 LoRA 参数 | 1,318,912 | 1,318,912 |
| 目标正文 | 完整参考模块 | 逐字相同的完整模块 |
| 目标包装 | 裸代码 | 一段 Python 代码块 |
| 数据顺序与学习率计划 | 相同 | 相同 |
| 实际看到的样本次数 | 120 | 120 |
| 监督答案 token 数 | 6,892 | 7,438 |
| 最长完整序列 | 379 token | 384 token |
| 更新计时之和 | 15.4815 秒 | 16.319 秒 |
| MLX 分配峰值 | 2,344,252,300 bytes | 2,358,058,652 bytes |

新增包装使答案 token 多了 546 个，约 7.92%。两轮匹配了更新数和样本数，不能称作答案 token 预算完全相同。计时只累计参数更新部分，不包含数据检查、加载、全数据前向、检查点保存和评测；单轮本机时间不作为速度提升或下降的普遍结论。

v1、v2 训练配置的唯一差异键为 `completion_format`。模块正文保留、数据哈希、权重哈希、顺序计划、每一步示例 ID、学习率及评测协议都已校验。旧报告和原实验计划保持原样。

## 实际生成与执行结果

| 模型 | 全部检查通过 | 导入相关 NameError | 所有运行错误 | 输出形式 |
|---|---:|---:|---:|---|
| 原模型 | 14/20，70% | 0 | 1，函数改名 | 20/20 带代码块 |
| SFT v1 | 13/20，65% | 3 | 3 | 20/20 裸代码 |
| SFT v2 | 12/20，60% | 0 | 0 | 20/20 带代码块 |

v2 的 8 道失败均为断言失败，未出现语法、格式、执行超时或输出截断。候选解析与 Docker 执行规则没有变化，也没有替模型补 import。

相对于 v1，逐题变化为：

| 问题 | v1 | v2 | 观察 |
|---|---|---|---|
| 606 | math 未定义 | 通过 | 导入与角度换算均正确 |
| 691 | groupby 未定义 | 断言失败 | 导入保留，但分组键与取值被改错 |
| 780 | combinations 未定义 | 断言失败 | 导入保留，原有减法错误仍未修复 |
| 645 | 通过 | 断言失败 | 应返回数值，却改成元组 |
| 707 | 通过 | 断言失败 | 计数算法被错误改写 |

因此，导入恢复不等于整题通过：仅 606 新增通过，645、707 新增失败，净少通过一道。其余为 11 道共同通过、6 道共同失败。与原模型比较，v2 修好 2 题、退步 4 题。

在这个固定种子和开发子集上，结果支持目标包装会影响输出形式与导入保留这一观察，但未显示完整修复成功率的收益。20 道已用于开发的人工选题不足以建立普遍性能或统计显著性结论，三道题未发生导入错误也不保证未知程序同样完整。

## 怎样理解本轮 loss

v2 的带包装目标训练 loss 从 0.420305 降到 0.070246。它与 v1 的裸代码训练 loss 使用不同的目标 token 分布，不直接据数值大小评价哪轮修复能力更好。

开发集 loss 仍沿用原先的裸代码参考答案，未改成带包装目标。v2 的该项 loss 为 0.739111，v1 为 0.318422；它可能受到输出格式偏好的影响，不能单凭这项值判断代码逻辑。主指标仍是同协议的自行生成与执行成功率。

## 检查、保存与复现

48 项数学、数据、格式、训练、状态恢复、候选解析与 Docker 检查通过。v2 最终适配器重新加载后的探针 loss 误差为 0，用于评测的权重与最终第 60 步校验值一致。已完成的 v2 续跑不会重复更新，将目标格式改回裸代码后会拒绝混用原目录续跑。

以下命令用于已有同轮冻结数据、基线及 v1 对照的工作区，首次启动 v2：

```sh
.venv/bin/python scripts/train_sft.py --config configs/sft_v2_format.json --output adapters/sft_v2_format --report reports/sft_v2_format_training.json
.venv/bin/python scripts/evaluate_repairs.py --config configs/eval_sft_v2_format.json --output outputs/sft_v2_format_dev_pilot
.venv/bin/python scripts/compare_repairs.py --trained outputs/sft_v2_format_dev_pilot/report.json --output reports/sft_v2_format_vs_original.json
.venv/bin/python scripts/compare_repairs.py --base reports/sft_v1_dev_pilot.json --trained outputs/sft_v2_format_dev_pilot/report.json --output reports/sft_v2_format_vs_v1.json
.venv/bin/python scripts/analyze_format_control.py
```

复核原路径的 4 步核验需先有历史 `adapters/sft_v1/checkpoints/step-00004/`：

```sh
.venv/bin/python scripts/train_sft.py --config configs/sft_v1.json --output adapters/sft_v2_raw_validation --max-new-steps 4
.venv/bin/python scripts/validate_raw_training_path.py
```

已有非空输出拒绝覆盖。新版本训练器始终写入输出目录内的 `report.json`；`--report` 显式指定另一份报告副本，避免默认覆盖历史实验。旧检查点的精确续训需要匹配其记录的实现版本，跨版本协议检查会拒绝续跑；旧适配器仍可用于推理。

新环境重建的执行耗时和清单指纹可能不同，应在同一轮重新建立对应基线、原路径核验及对照记录，不能混用历史日志指纹。原 SFT v1 实现保存在 Git 提交 `0df7935`，本轮计划在 `099ae42` 已保存。

主要记录：

- `reports/sft_v2_format_preflight.json`：训练前的唯一改动、计划与目标哈希。
- `reports/sft_v2_format_training.json`：完整训练曲线、预算与重载检查。
- `reports/sft_v2_format_dev_pilot.json`：固定开发集逐题结果。
- `reports/sft_v2_format_control.json`：控制条件、逐题差异、导入错误与实际 token 预算。
- `reports/sft_v2_format_verification.json`：本轮验收记录。

图表使用独立绘图环境运行 `scripts/plot_format_control.py`，不改变冻结的训练环境。

## 主线下一步

原模型仍是这批开发题上通过数最多的对照。SFT v1 保留为已固定的主线 SFT 参考，v2 作为输出格式消融记录。下一阶段先在训练问题上采样候选修复、隔离执行并审计偏好数据是否可用，再确定 DPO 训练协议；开发题继续留在开发部分。
