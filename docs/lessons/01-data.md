# 第一步 读懂和检查训练数据

目标：能区分题目、参考实现、单元测试和后续需要构造的缺陷代码，发现不可靠的监督标签。

## 运行数据准备

```sh
cd /Users/jybbrightvc/workplace/intern
.venv/bin/python scripts/prepare_mbpp.py
```

首次从 Hugging Face 下载固定版本的 MBPP 原始训练部分；后续可加 `--local-only` 完全使用本地缓存。数据文件保存在 `data/mbpp_source/`，不提交到 Git。命令只读 Parquet 和解析 Python 语法，不执行题目代码。

来源：[Google Research MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)，版本 `4bb6404fdc6cacfda99d4ac4205087b89d32030c`，许可 CC BY 4.0。当前仅使用 `full/train`；未读取官方 validation 或 test。

## 看懂输出文件

| 文件 | 用途 |
|---|---|
| train.jsonl | 开发训练数据的原问题池，不是已验证的 SFT 数据 |
| dev.jsonl | 用于开发过程中选择参数与检查效果的原问题池 |
| rejected.jsonl | 字段或语法检查未通过的记录 |
| manifest.json | 来源、原文件校验值、分组规则、划分数量和生成文件校验值 |
| review_samples.md | 三个原训练题的静态阅读练习 |

JSONL 的每一行是一条完整 JSON 记录。当前记录含 instruction、reference_code、tests、source、task_id、group_id 等字段；`execution_status` 均为 `not_run`，`stage` 为 `source_only`。此时既没有缺陷代码，也没有经过执行验证的正确修复标签。

按原问题和相似代码簇划分，再构造变异，可以避免同一道题的不同改写同时进入训练和验证。相似度检测是启发式，不能证明不存在语义重复或基础模型预训练污染；所有问题仍保留，没有把分组数当作删除后的样本数。

## 今天的练习

打开本地 `data/mbpp_source/review_samples.md`，先看第 605 题的素数判断。

1. 列出函数输入、期望输出和已有测试。
2. 按数学定义，输入 4 和 9 应分别返回什么？
3. 手动追踪参考代码，比较它实际会返回什么。注意 `range` 的右端不包含、循环内 `return` 的位置以及没有执行到 `return` 的情况。
4. 为发现的问题写出至少一条补充断言，只做静态记录。

将你的判断发回来，我们一起复核，再进入执行隔离与数据标签验证。通过三个上游测试不能直接证明参考实现正确。

## 下一阶段

配置隔离执行环境，验证参考实现并记录失败原因；再构造能被测试发现的代码缺陷。随后导出 SFT 样本并建立基础模型基线。当前数据准备结果不属于模型训练成果。
