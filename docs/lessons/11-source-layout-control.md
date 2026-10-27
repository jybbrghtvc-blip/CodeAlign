# SFT 首次出现小幅开发收益：统一目标正文排版

本轮 v7 在固定的 20 道开发题上通过 **15/20（75%）**，原模型为 14/20（70%），上一轮扩充数据的 v6 为 12/20（60%）。训练输入通过 87/87，没有运行错误。

这是一次初步开发收益：比原模型净多一道题。题目少、只有一个种子，这批开发题也已反复用于诊断，尚不能称稳定泛化提升，DPO 继续暂缓。

## 这次到底改了什么

我们此前输入的缺陷代码都由 `ast.unparse` 产生，正确答案正文却保留原始数据里的缩进、制表符、分号、冗余括号和不同引号形式。v7 只让正确答案正文也经过 `ast.unparse`，再加上与 v6 相同的 Python 代码块。

每条目标都验证规范化前后的 AST 完全相同；原数据文件、函数接口、导入和常量值都保留。关键修复位置从新排版的正确 AST 中定位，再按实际模板 token 偏移计算权重。模型推理输入和开发输出均未被修改或补救。

相同条件包括：49 道原问题、87 条修复输入，seed 42、末 4 层 rank 8 LoRA、关键 token 权重 20、240 次更新、475 次样本暴露、样本顺序和每一步学习率。最终第 240 步在训练前固定，未按中间生成成绩选择。

字符和 BPE 切分发生变化，实际 completion token 由 v6 的 31,713 减为 30,898，监督权重和由 40,738 减为 39,923；不能称严格 token 等预算。事前计划见 [v7 协议](../experiments/sft-v7-source-layout-plan.md)。

## 实测结果

| 模型 | 训练问题 / 修复输入 | 更新数 | 开发题通过 |
|---|---:|---:|---:|
| 原模型 | 无本项目训练 | 0 | 14/20 |
| v5，原始目标排版 | 34 / 60 | 240 | 13/20 |
| v6，扩充数据、原始排版 | 49 / 87 | 240 | 12/20 |
| v7，同一扩充数据、统一排版 | 49 / 87 | 240 | **15/20** |

![同一批开发题的排版对照](../../reports/figures/sft_source_layout.svg)

相对 v6，v7 新通过 621、707、772，没有新增退步。相对原模型，新通过 706、707、741、760；691、711、782 退步，净增加一道。仍失败的是 644、691、711、780、782，均为逻辑检查失败，没有格式、导入或其他运行错误。

这次结果支持继续检验目标排版因素，但不能据此推广到所有模型和任务。所有失败和回退仍保留，没有只报告提升题目。

## 为什么这里不能只比较 loss

以下是同一批训练输入、同一正确模块在不同正文前缀排版下的普通教师强制 CE，不是整题执行通过率：

| 权重 | 原始正文 | 统一排版正文 | 实际生成 |
|---|---:|---:|---:|
| v6 | 0.004002 | 0.223389 | 87/87 |
| v7 | 0.703234 | 0.000274 | 87/87 |

v6 的实际训练目标用原始正文，v7 用统一正文。换一种正确代码写法会改变模型的 token 概率，因此不能拿不同排版下的 loss 直接判断谁更会修程序。这里的主结论依据独立生成和相同 Docker 检查。

本地 `data/sft_curated_v2/normalized_targets_preview.md` 展示第 602、731 题的实际输入、原始参考和真正用于训练的 assistant 目标。它可以帮助对上这次格式处理发生在哪一层。

## 如何确认训练器没有意外改变旧路径

新增可选排版处理后，另从基础模型真实重放旧 v6 条件的前 60 步。初始损失、目标指纹、样本计划、每步损失、梯度范数和学习率完全相同，LoRA 参数、AdamW 和随机状态的所有数组也相同。

这 60 步是工程兼容性检查，不是 v7 的起点或候选检查点；v7 本身从基础模型新起完整 240 步。记录在 `reports/sft_v7_verbatim_path_validation.json`。最终 v7 适配器重载误差为 0，训练和开发评测使用的权重哈希一致。70 项检查通过。

## 接下来怎样验证

先保持方案不变，补做 seed 7、2026 的复训，与已有 seed 42 一起报告，不挑最好种子。另按固定哈希顺序选出 12 道未用于当前调参的源开发题，先审核参考解并写好独立检查，再用原模型与固定 v7 做同协议确认。

当前只冻结了配置和任务 ID，没有运行这些复训或确认生成。它们仍不是官方最终测试。详细约束和清单见 [SFT 确认计划](../experiments/sft-confirmation-plan.md)。在更换新题和重复种子前，不将本次 5 个百分点写成稳定提升。

## 复现与证据

```sh
.venv/bin/python scripts/train_sft.py --config configs/sft_v7_source_layout.json --output adapters/sft_v7_source_layout_new
.venv/bin/python scripts/evaluate_repairs.py --config configs/eval_sft_v7_source_layout.json --output outputs/sft_v7_source_layout_dev_new
.venv/bin/python scripts/diagnose_sft_training.py --adapter adapters/sft_v7_source_layout --data-dir data/sft_curated_v2 --completion-format python_fence --output outputs/sft_train_diagnosis_v7_new
.venv/bin/python scripts/analyze_sft_layout_control.py
```

自定义训练输出目录时，评测配置副本的 `adapter_path` 也应指向新目录。非空目录不会被覆盖；更改协议拒绝续跑。

结果汇总在 `reports/sft_v7_layout_control.json`，逐题开发记录在 `reports/sft_v7_source_layout_dev_pilot.json`，实际训练配置及曲线在 `reports/sft_v7_source_layout_training.json`。原始响应、Docker 证据和适配器留在本地。内存只统计 MLX 分配，训练耗时只统计 optimizer step，不等同端到端时间。官方 validation/test 继续保留。
