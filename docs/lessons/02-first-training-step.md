# 第一次真实 SFT 更新

本轮已经用一个公开代码模型和一条修复样本完成真实的参数更新、适配器保存与重载。目标是验证工程链路，尚未评价模型能力。

## 实际使用的样本

来源为 MBPP `full/train` 第 602 题，版本、许可和原题划分见 `reports/repairs_smoke.json`。原题要求返回字符串中首先被再次遇到的字符，没有重复时返回字符串 `"None"`。

输入 prompt 包含需求、有缺陷的代码以及一个失败检查。缺陷来自对参考代码的一处 AST 变异：

```python
if str1[:index + 1].count(c) >= 1:
```

这会把第一次出现的字符也当作重复字符。模型应生成完整修复模块；其中目标条件为：

```python
if str1[:index + 1].count(c) > 1:
```

实际输入中的失败检查是：

```python
assert first_repeated_char("abc") == "None"
```

我们在 Docker 内验证过：参考实现通过原有三个检查，变异版本会触发断言失败。另两条检查未放入 prompt，但已经参与样本筛选，因此不能称作独立最终测试。通过这些检查也不代表已证明所有输入上的正确性。

完整样本在本地 `data/repairs_smoke/sample_preview.md`，数据文件不上传 Git。

## 文本怎样进入训练

分词器把本条完整样本转换为 168 个 token，其中 prompt 124 个、completion 44 个。训练输入使用 tokens[:-1]，对应目标为 tokens[1:]。

完整序列第 124 个位置（从 0 计数）是答案的首个 token `def`，它对应第 123 个预测位置。此前的 prompt 目标位置被 mask 屏蔽，从 `def` 开始的答案 token 和结束标记参与 loss。实际边界表在本地 `data/repairs_smoke/token_mask_preview.md`。

这是 completion-only SFT：模型读取 prompt，但损失只监督答案部分。Mask 屏蔽的是损失计算，prompt 仍参与上下文计算。

## 参数怎样变化

使用固定版本的 `mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit`；基础权重 SHA256 已校验。冻结基础权重后，在末尾两个模型层加入 rank=4 的 LoRA，得到 329728 个可训练参数。

本次仅执行一次 Adam 更新，学习率为 0.0001，随机种子为 42：

| 观测 | 实测值 | 含义 |
|---|---|---|
| 更新前 loss | 0.770911 | 此训练样本上答案 token 的平均交叉熵 |
| 更新后 loss | 0.717218 | 同一训练样本上的交叉熵下降 |
| 梯度 L2 范数 | 1.393149 | 本次梯度有限且非零 |
| 参数最大变化 | 0.0003162274 | 可训练参数确实发生变化 |
| 重载后末位置 logits 最大误差 | 0.0 | 本样本的保存与重载检查一致 |
| 适配器文件大小 | 1321867 bytes | 保存了 LoRA 参数 |
| MLX 内存分配峰值 | 1450495008 bytes | 约 1.35 GiB，仅为 MLX 分配统计 |
| 训练脚本检查耗时 | 4.086 秒 | 包括加载、更新与重载；不含下载和前置校验 |

Loss 不是正确率，0.770911 不表示 77.0911% 的正确率。一次更新后同题 loss 降低，也不等于未见问题的修复成功率提高。这里没有学习曲线、正式 benchmark 分数或 DPO 训练结果。

## 保存了什么

本地 `adapters/sft_smoke/` 包含：

- `adapters.safetensors`：LoRA 参数。
- `adapter_config.json`：恢复适配器结构所需配置。
- `smoke_report.json`：本次配置和实测结果。

适配器需要与匹配的基础模型一起加载。本次只保存适配器参数，没有保存可精确恢复 Adam 训练过程的完整优化器状态；后续正式训练会另做续训方案。

结果摘要保存在 `reports/sft_smoke.json`，权重版本与文件校验值见 `reports/model_smoke_snapshot.json`。

## 如何复现

Docker Desktop 引擎需保持启动。首次准备环境时拉取固定镜像：

```sh
docker pull python@sha256:d98cc29d3266e535dd9da1099688d9cb3ca4753813571e071763d17725460962
```

在项目目录运行：

```sh
.venv/bin/python scripts/prepare_mbpp.py
.venv/bin/python scripts/build_repair_data.py
.venv/bin/python scripts/download_smoke_model.py
.venv/bin/python scripts/train_sft_smoke.py --output adapters/sft_smoke_repeat
```

已有模型文件会校验后复用，已完成的下载分段会复用。训练脚本拒绝覆盖非空输出目录，重复实验请换新的 `--output`。正式可复现结果仍需相同依赖、模型与数据版本，不能承诺跨硬件逐位一致。

## 下一阶段

建立未见问题上的起始模型基线，扩展并复核修复数据，再运行完整预算的 SFT。之后才构造模型候选的偏好对、训练 DPO，并比较普通测试和增强测试标签的差异。
