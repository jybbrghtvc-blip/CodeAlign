# CodeAlign后训练实验来源与包范围

本仓库及本地实验包使用固定公开模型和数据；项目实现、实验设计及结果不代表上游作者的背书。

## 模型

上游为 [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)，使用 [mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit) 的固定revision `b3252a2f97102b1fb1571fec2c9b27219a8536be`。模型来源及Apache-2.0许可以固定版本模型卡和配置为准。实验包只包含本地LoRA适配器，不包含基座权重；加载仍需固定基座及其分词器。

## 训练与最终派生题

MBPP来源为 [Google Research MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)，固定revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`，数据集标示为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。引用原作者Austin et al., *Program Synthesis with Large Language Models* (2021)。来源记录及原始文件校验见各source manifest。

CodeAlign对原题做了静态审核、按源题划分、人工编写断言、AST变异和修复提示构造，并收集模型生成的候选及偏好标签。这些派生修复成绩不是官方MBPP pass@1，也不能保证公开题未出现于基座预训练。

## 回归题

[QuixBugs](https://github.com/jkoppel/QuixBugs) 固定提交 `4257f44b0ff1181dedaedee6a447e133219fcebf`，来源及上游MIT许可见仓库。其40道自然算法缺陷仅作为本阶段已见回归，原始源码和完整检查不包含在本地后训练实验包中。

## 本地包

本地DPO实验包包含保留SFT与全部预声明后训练适配器、实际匹配偏好对、冻结配置、结果和审计摘要。偏好对包含公开题目的派生提示与模型候选代码，并非原始数据全集。包不包含基座权重、完整原始候选日志、参考缓存、优化器检查点、个人简历或账号凭证。每个被包含文件都由包内清单记录SHA256；二进制适配器与ZIP不提交Git。

## Coverage SFT: KodCode Light RL10K

This round uses [KodCode Light RL10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K), revision `dcf78a8bbba9a613b596ce993c4921a38687dfcc`, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), attributed to the KodCode authors and dataset contributors. Dataset commit, byte size and SHA256 are pinned in `configs/coverage_v3/kodcode_source.json`. The project code license does not replace dataset terms. This educational, noncommercial model package preserves source notices and excludes original dataset files.

Targets are synthetic source-reference modules, qualified by finite source pytest suites. Before optimization, complete raw-source lineage grouping, copied-reference exclusion and a 25-task agent static audit removed known quality defects. The final training population is 942 expanded source groups plus the retained107 anchor inputs; the old1000-qualified pool is not represented as fully correct gold. New primary development/final masks were frozen before optimization; inclusive cohorts are separately labelled sensitivity analyses. Three new training seeds share the same evaluation questions.
