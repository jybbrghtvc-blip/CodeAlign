# SFT v2 使用与复验

当前保留C配方：60题、107样本、3种子各480更新。独立同分布确认中，原模型13/27，SFT为16/27、17/27、16/27；QuixBugs分别7/40与8/40、9/40、7/40。前者有可重复改善，后者迁移仍弱。边界见 [模型说明](MODEL_CARD.md)、[机器汇总](reports/sft_improvement_summary.json)。

## 使用已导出的适配器

在仓库根目录，确认固定基座、`.venv`、Docker可用后运行：

```sh
.venv/bin/python scripts/repair_with_sft.py \
  --request examples/sft_repair_request.json \
  --adapter outputs/sft_release_v2 \
  --output outputs/my_repair.json --verify
```

示例属于训练题，只验证便携包、推理及隔离检查能运行，不是泛化证据。修改请求时指定新的输出文件；不同请求、权重或协议不能复用已有缓存。`--verify`在生成后检查，不把额外断言放入提示。

```sh
.venv/bin/python scripts/export_sft_improvement_release.py
.venv/bin/python scripts/audit_sft_improvement_delivery.py
```

包为 `outputs/sft_release_v2.zip`，固定代表seed42，不含原始数据或基座；权重与全部元数据有指纹，重复导出须逐字节相同。旧包 `outputs/sft_release_v1.zip` 和历史记录保留。

## 在当前工作区复验

```sh
CODEALIGN_RUN_CONTAINER_TESTS=1 .venv/bin/python -m unittest discover -s tests -q
.venv/bin/python scripts/summarize_sft_project.py
.venv/bin/python scripts/audit_sft_improvement.py \
  --evaluation outputs/mbpp_validation_base \
  --evaluation outputs/mbpp_validation_seed42 \
  --evaluation outputs/mbpp_validation_seed7 \
  --evaluation outputs/mbpp_validation_seed2026 \
  --report reports/depth_sft/validation_self_audit.json
```

审核会验证基座、权重、检查点、数据来源和缓存，离线重算提示指纹，容器回放既有候选，并确认完成后续跑没有新生成或优化更新。不能用单独的“Already complete”输出代替自审。

## 从干净副本重建

使用Python3.13和固定的 `requirements-train.txt` / `requirements-lock.txt`，确认Metal与Docker可访问。原始300/74源分区、旧开发40题和49题/87样本的基础构造见 [历史SFT入口](https://github.com/jybbrghtvc-blip/CodeAlign/blob/cd6a52e6f35b2b0f405ee3c04dd5215d0fe56201/SFT_README.md)。新阶段依次运行：

```sh
.venv/bin/python scripts/prepare_edit_expansion_candidates.py
.venv/bin/python scripts/build_edit_data.py
.venv/bin/python scripts/build_coverage_data.py
.venv/bin/python scripts/correct_coverage_selection.py
.venv/bin/python scripts/evaluate_edit_repairs.py \
  --config configs/edit_eval_pilot_module_base.json --output outputs/edit_v1_pilot_module_base
.venv/bin/python scripts/train_edit_sft_v2.py \
  --config configs/edit_sft_coverage_C_42.json --output adapters/reproduced_C_42
```

同样使用 `configs/edit_sft_selected_7.json`、`configs/edit_sft_selected_2026.json` 重训，输出到各自新目录。维护版v2已通过旧版四步数值一致性及中断恢复检查；原实验的无操作续跑仍由审核器使用其冻结的旧训练器，不能跨实现复用训练协议。

独立源数据与资格准备：

```sh
.venv/bin/python scripts/fetch_quixbugs.py
.venv/bin/python scripts/build_quixbugs_eval.py \
  --output data/quixbugs_eval_v2 --report reports/quixbugs_eligibility_v2.json --workers 4
.venv/bin/python scripts/prepare_mbpp_validation_source.py
.venv/bin/python scripts/build_mbpp_validation_confirmation.py
```

评测配置为 `configs/edit_eval_quixbugs_*.json`、`configs/eval_mbpp_validation_*.json`，重建模型时将 `adapter_path`明确指向对应新目录，再使用新的输出目录。保留旧报告，不覆盖旧结果。下载只访问固定源版本；官方test500不在本流程中。

## 实验记录

- [本轮逐步说明](docs/lessons/13-sft-improvement.md)：公平输出对照、四组数据覆盖及跨种子验证。
- [外部分布计划](docs/experiments/frozen-sft-external-plan.md)：两种分布分开报告。
- [深度计划](docs/experiments/sft-depth-plan.md)：全28层首层NaN定位、27层与4层负结果。
- [检查点计划](docs/experiments/sft-checkpoint-selection-plan.md)：固定16候选搜索，未达晋级线。
- [最终自审](reports/depth_sft/validation_self_audit.json)、[恢复验证](reports/edit_sft/finalization_validation.json)、[全部结果](reports/sft_improvement_summary.json)。

这些是小样本实验结果，不能宣称统计显著或通用代码能力全面提高。DPO尚未训练，后续若开展须重新保留未用于开发的最终评测数据。
