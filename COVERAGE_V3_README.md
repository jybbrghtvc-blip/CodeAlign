# CodeAlign 扩容 SFT 实验

通过预注册晋升条件，默认采用选定设置的 seed42。

| 模型 | KodCode 主集（192） | MBPP 派生确认（92） |
|---|---:|---:|
| 原始模型 | 63/192 | 45/92 |
| 保留 SFT | 97/192 | 50/92 |
| 扩容 SFT seed 42 | 170/192 | 65/92 |
| 扩容 SFT seed 7 | 170/192 | 63/92 |
| 扩容 SFT seed 2026 | 166/192 | 60/92 |

- seed 42：较保留 SFT 提高 38.02 个百分点，配对 bootstrap 95% 区间 [30.73, 45.31]。
- seed 7：较保留 SFT 提高 38.02 个百分点，配对 bootstrap 95% 区间 [30.73, 45.31]。
- seed 2026：较保留 SFT 提高 35.94 个百分点，配对 bootstrap 95% 区间 [28.65, 43.23]。

从同一个保留 SFT 出发，使用 942 道不同源组的新训练题并回放原 C107；每轮固定 1000 次更新、2000 次样本前向、25% anchor 曝光。先比较 1e-5 与 5e-5 两档学习率，按固定开发主集选设置，再以 seed7、2026独立复跑；不挑中途checkpoint或最优评测种子。

训练前修正了“先删题再分组”造成的同源桥接问题；对全部10000道源题先做分组，并执行题干答案复制扫描与25题静态盲审。原1000个合格训练组剔除58个已知质量问题组，实际保留942。执行测试通过不等于需求语义正确。

原冻结KodCode开发100/最终200仍全部单次贪心生成；主要分数统一使用事先固定的96/192个未标记组，全量只作为敏感性结果。MBPP最终92题来自另行保留的200道源题，经静态审查、去重、参考与独立边界断言资格验证；全部合格题计分。它们是派生修复任务，不能称为官方MBPP成绩。最终结果从未用于调参。

完整结果与模型权重哈希见 `reports/coverage_v3/results.json` 和 `final_registry.json`。三次训练共享同一评测题集，不能把题数乘以三个种子。数据规模、更新预算等共同变化，因此本轮不能把全部增益单独归因为题数。

## 运行与复现

```sh
.venv/bin/python scripts/run_coverage_v3_completion.py
.venv/bin/python scripts/export_coverage_v3.py
```

本地模型包为 `outputs/coverage_v3_release.zip`，不包含原始基础模型、数据集、优化器、私有文件或运行环境。解压后按 `default_model.json` 选择模型目录；使用固定版本 mlx-lm0.31.3、MLX0.32.4、Transformers5.20.2及固定Qwen2.5-Coder1.5B4bit基础权重加载。代码与源数据下载锁在GitHub仓库，执行证据和完整训练报告随包提供。

```sh
python -m mlx_lm.generate --model /path/to/pinned/base --adapter-path /path/to/package/models/standard_42 --max-tokens 512 --temp 0 --prompt "Task: ..."
```

## 来源与范围

[KodCode Light RL10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K)为CC BY-NC4.0来源，本包按非商业学习研究用途提供；[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)来源为CC BY4.0。代码许可证不替代数据来源条款。保留源revision、SHA与署名，不上传原始数据。

使用Arbor skill组织冻结假设与独立检查，方法来源已记录于实验计划，引用 [Kassis et al., Scientific Agent Skills, 2026](https://doi.org/10.48550/arXiv.2609.00065)。相似度分组、有限测试与代理静态审查不证明语义独立、普遍正确或无预训练污染。这些是小模型的合成单处错误修复结果，不能外推到真实仓库修复或通用编程能力。
