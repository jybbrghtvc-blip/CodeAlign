# CodeAlign SFT v7 — seed 42

本地 Python 代码修复研究适配器。代表权重固定为 seed 42，选择发生在额外种子和确认成绩产生前，没有挑最好种子。

## 模型与训练

| 项目 | 固定设置 |
|---|---|
| 基座 | mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit |
| 基座 revision | b3252a2f97102b1fb1571fec2c9b27219a8536be |
| 基座权重 SHA256 | daeab4764fb420d161721791cf2e509e2de81a7af4223646e7bed2bf82c57b58 |
| 代表适配器 SHA256 | dfab08839cd8383ae7be24c71e79f2f63887b0ea20360dc3af0a13086a449ddf |
| 输入 / 输出 | 需求、缺陷模块、一条公开失败检查 → 完整修复模块 |
| 训练数据 | 49 道原问题，87 条单处 AST 缺陷修复输入 |
| 目标格式 | AST 保真的统一正文排版，外加 Python 代码块 |
| SFT 目标 | completion-only CE；已知合成缺陷对应 token 权重 20，其余答案 token 为 1 |
| LoRA | 末 4 层，rank 8，scale 16，dropout 0；1,318,912 个训练参数 |
| 优化 | AdamW，240 次更新，microbatch 1、累积 2，梯度裁剪 1 |
| 学习率 | 5 步 warmup，峰值 5e-5，余弦下降到 5e-6 |
| 代表训练暴露 | 475 条样本暴露、30,898 个实际 completion token |
| 环境 | Apple silicon Metal；Python 3.13、MLX 0.32.4、MLX-LM 0.31.3 |

各轮从同一固定基座新起。训练代码、数据、模板、顺序、优化器及适配器校验值均记录在训练报告和协议中。没有把确认题或其模型输出来回填训练。

## 验证结果

每题贪心生成一次，最多 512 token，必须通过全部 3 条源检查和 3 条事前独立检查；所有代码执行在固定 Docker 镜像中。

| 数据 | 原模型 | seed 42 | seed 7 | seed 2026 |
|---|---:|---:|---:|---:|
| 已反复调参的开发集 | 14/20 | 15/20 | 15/20 | 15/20 |
| 原冻结 12 题中通过审核的确认题 | 5/6 | 4/6 | 3/6 | 4/6 |
| 全部剩余未用簇中通过审核的补充题 | 5/14 | 9/14 | 8/14 | 9/14 |
| 无重叠合并确认题 | 10/20 | 13/20 | 11/20 | 13/20 |
| 已见训练输入 | 未作此轮拟合验收 | 87/87 | 87/87 | 87/87 |

确认集从 53 个新候选簇中事前审核：29 道参考解通过，24 道保守排除；其中 9 道没有可识别 AST 变异，最终 20 道确认题覆盖 19 个语义族。原 12 题与补充覆盖在模型输出前分别冻结，没有因模型失败换题。

三个种子在同一 20 道确认题上的平均通过率为 61.7%，范围 55%–65%，原模型为 50%。它们不是 60 道独立题目。按语义族等权统计，代表权重为 63.2%，原模型为 47.4%；这只是描述性汇总，不作显著性宣称。

合并确认题上观察到改善，原 6 道确认题却在所有 SFT 种子上回退。数据很少且有相关性，不能推广为广泛、稳定或官方基准性能提升。这些题来自 MBPP 原训练部分的内部划分，官方 validation/test 未用于本阶段，预训练污染也无法排除。

## 已观察到的限制

- seed 7 将原接口 `mutiple_tuple` 改成 `multiple_tuple`，导致 NameError。
- 堆修复漏掉一支递归，出现逻辑错误和边界 IndexError。
- seed 7 的螺旋矩阵循环边界错误触发既定资源限制，该失败仍计入成绩。
- 缺陷类型限于合成的算术、比较和小整数改动。自然缺陷、多文件仓库、长上下文及通用代码能力没有得到本阶段验证。
- 有限检查通过不证明语义完全正确。推理工具仅按原样提取代码，不自动改接口、补 import 或修补答案。

## 本地使用

基座权重不包含在适配器交付包中。仓库内已有固定下载脚本与配置，使用同一 revision 和校验值。解压交付包到 `outputs/sft_release_v1/` 后：

```sh
.venv/bin/python scripts/repair_with_sft.py --request examples/sft_repair_request.json --adapter outputs/sft_release_v1 --output outputs/my_repair.json --verify
```

输入 JSON 包含 `instruction`、`buggy_code`、`public_test`。可选 `checks` 和 `test_setup_code` 只用于生成之后的 Docker 验证，不传给模型。示例来自已见训练题 602，只验证调用链，不计入泛化成绩。执行结果与原始模型响应保存在指定 JSON 中。

完整复验、数据重建及报告入口见 `SFT_README.md`。证据包括 `reports/sft_acceptance_summary.json`、`reports/sft_self_audit.json` 和各模型逐题报告。交付包记录每个文件的 SHA256，并拒绝加载不匹配的基座、分词器或适配器。

## 来源与许可记录

基础模型的[上游模型页](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)标注 Apache-2.0；固定 MLX 转换版本的本地 README 也保留这一标注和来源。训练与确认数据来自 [Google Research MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)，固定 revision 为 `4bb6404fdc6cacfda99d4ac4205087b89d32030c`，来源清单记录 CC-BY-4.0。模型、数据、框架及本项目实现的贡献分别记录，不将本实验称为上游论文指标复现。
