# 先把 SFT 做好：检查模型是否学会完整修复

当前暂停 DPO 扩容。训练 loss 很低，不等于程序能独立修好；接下来优先验证完整 SFT 链路。

## 全部 60 条训练输入给出的结果

| 模型 | 训练输入通过 | 原样保留缺陷 AST | 运行错误 | 开发题通过 |
|---|---:|---:|---:|---:|
| 原模型 | 29/60 | 24 | 1 | 14/20 |
| SFT v1，普通监督 | 46/60 | 7 | 6 | 13/20 |
| SFT v3，关键位置权重 20 | 46/60 | 4 | 8 | 13/20 |

这里的 60 条是模型已经见过的训练输入，只衡量拟合；20 道开发题与本项目训练问题及相似簇分开，但已经用于诊断，不是独立最终测试。此前 12 条偏好试验输入只通过 6 条，是局部观察，不能代表完整训练集。

模型没有完全没学会：相对原模型，v1 的训练通过数提高了 17 条。问题在于训练拟合还不充分，且没有转化为开发集净收益。

## 为什么平均 loss 会误导

60 个单一 AST 缺陷正好映射到 60 个关键答案 token；所有 completion 一共 3446 token。普通 SFT 中，这些关键位置只占约 1.74%。v1 的普通平均 CE 是 0.085139，关键位置 CE 却是 0.572406，其余位置是 0.076504。

例如，应该输出 `-` 却更倾向输出 `+`，只错这一处就可能让整题失败；其余大量 token 预测正确，会让平均 loss 看起来很低。

这些位置通过 AST 对比定位，再映射到真实聊天模板的 token 字符偏移。定位过程只解析代码；实际执行始终在 Docker。检查包括运算符、整数、中文字符偏移、比较链、拒绝多个未知改动。

## 本次做了什么改动

按 [事先固定的 v3 计划](../experiments/sft-v3-repair-weight-plan.md)，只把关键 token 权重设为 20，其余 completion 为 1，prompt 为 0；按权重和归一化并累积梯度。仍从原模型训练 60 步，不接着 v1 训练，不改答案、学习率或开发评测。

关键位置的教师强制 top-1 从 47/60 提至 55/60，CE 从 0.572406 降到 0.241622；但训练通过仍为 46/60，开发通过仍为 13/20。v3 的局部预测更好，完整程序没有净收益，运行错误反而从 6 条增至 8 条。

教师强制指“每一步都给模型正确的前文，再检查下一个 token”；独立生成则使用模型自己已经生成的前文。前者变好不能保证后者正确。统一 AST 排版后的教师强制指标也单独记录，v1 关键位置正确 43/60、v3 为 54/60；这仍不是生成通过率。

## 阅读顺序与复现

先看本文的结果表，再看 `reports/sft_training_diagnosis_summary.json`。完整逐样本教师强制摘要在 `reports/sft_train_diagnosis_{base,v1,v3}.json`；模型响应和 Docker 证据留在本地对应 `outputs/sft_train_diagnosis_*`。

```sh
.venv/bin/python scripts/diagnose_sft_training.py --output outputs/sft_train_diagnosis_base_new
.venv/bin/python scripts/diagnose_sft_training.py --adapter adapters/sft_v1 --output outputs/sft_train_diagnosis_v1_new
.venv/bin/python scripts/train_sft.py --config configs/sft_v3_repair_weight.json --output adapters/sft_v3_new
```

原普通训练路径保留，带权梯度与直接合并的带权 CE 对照检查通过。更换实现后历史协议指纹不同，精确重放需使用相应 Git 版本；不覆盖已有输出。

下一项实验补齐“目标包装 × 关键位置权重”的对照，检查导入完整性与关键修复能否同时保留。仍不进入 DPO，不把开发集变化当作最终泛化结论。
