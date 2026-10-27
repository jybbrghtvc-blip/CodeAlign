# SFT 阶段入口

本阶段交付的是可复验的小模型代码修复实验。先看 `MODEL_CARD.md` 的结果与限制，完整验收结论见 `docs/lessons/12-sft-completion.md`。DPO 没有启动。

## 使用已完成的本地模型

```sh
.venv/bin/python scripts/repair_with_sft.py --request examples/sft_repair_request.json --adapter outputs/sft_release_v1 --output outputs/my_repair.json --verify
```

基座在 `models/qwen2.5-coder-1.5b-instruct-4bit/`，代表适配器在 `outputs/sft_release_v1/`，便携压缩包为 `outputs/sft_release_v1.zip`。压缩包只含 LoRA、配置、模型说明和验收证据，不含基座或原始数据。

示例为已见训练题，目的是验证加载、生成与隔离执行链路。换题时修改 JSON 的需求、缺陷代码与公开失败检查；`checks` 是生成后的验证器输入。结果文件保存响应、提取代码、协议指纹和验证结果。已有输出只有在内容与协议匹配时才复用，否则需要新文件名。

## 本机完整复验

```sh
.venv/bin/python scripts/run_sft_acceptance.py --stage all --report-dir reports
.venv/bin/python scripts/analyze_sft_acceptance.py
.venv/bin/python scripts/audit_sft_acceptance.py
.venv/bin/python scripts/export_sft_release.py
```

已完成的训练、生成和审查自动续跑，不重复更新模型或更换候选答案；任何模型、数据、解码或实现协议改变都拒绝混用旧输出。入口分为 `data`、`train`、`evaluate`、`fit` 四个阶段，也可只运行其中一个。默认报告目录是 `outputs/sft_acceptance_reports`；上面的显式 `reports` 用于本阶段已冻结记录的复验。

代表权重始终使用事先指定的 seed 42。seed 7、2026 用于复训检查，不能用新题结果挑最好种子。全部种子各 240 次更新、475 条样本暴露；实际 token 数因顺序不同略有差别。

## 在干净环境重建

在新的仓库副本中使用 Python 3.13 与 `requirements-train.txt` / `requirements-lock.txt`，确认 Metal 和 Docker 可用。基础模型与数据下载都固定 revision；需要联网下载时运行既有下载脚本。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python scripts/prepare_mbpp.py
.venv/bin/python scripts/download_smoke_model.py
.venv/bin/python scripts/build_dev_pilot.py
.venv/bin/python scripts/build_sft_data.py --config configs/train_curated_v1.json
.venv/bin/python scripts/prepare_sft_expansion_review.py
mkdir -p outputs
.venv/bin/python scripts/audit_sft_expansion.py --report outputs/reference_audit_replay.json
.venv/bin/python scripts/build_sft_data.py --config configs/train_curated_v2.json
.venv/bin/python scripts/run_sft_acceptance.py --stage all --report-dir reports
.venv/bin/python scripts/analyze_sft_acceptance.py
```

不要覆盖 Git 中冻结的 `reports/sft_expansion_review.json`：v2 数据配置用其 SHA256 固定审核清单。重跑审核的执行报告另存到 `outputs`，数据构建器仍会实际重验每条参考解和变异。

冻结数据目录不会被覆盖。重新执行容器检查会产生不同耗时，清单和协议指纹可能随之改变；应比较同一轮重建数据下的原模型与三个 SFT 权重。历史报告保留在 Git，不把新指纹与旧缓存混用。`run_sft_acceptance.py` 会将当前轮训练和评测报告写入所指定目录；固定路径的汇总脚本使用 `reports` 下同一轮记录。

## 自审与文件

- `reports/sft_acceptance_summary.json`：三种子、原确认题、补充题、合并题和语义族汇总。
- `reports/sft_self_audit.json`：测试、权重/协议完整性、续跑、错误配置拒绝和发布范围检查。
- `reports/sft_release_verification.json`：本地交付包文件与压缩包校验。
- `reports/sft_delivery_smoke.json`：从交付包实际加载生成及 Docker 检查。
- `configs/sft_confirmation_review.json`：53 道候选的输入契约、纳入/排除理由和独立检查。
- `data/sft_confirmation_*`：完整本地候选、参考实现、检查与原始执行记录；Git 报告只保留审查结果和指纹。

本阶段的确认数据只用于确认，不因失败而回填本轮训练。后续若研究 DPO，应重新冻结相应参考策略、偏好数据和独立评测安排。
