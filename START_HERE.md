# 当前进度

当前主线为 CodeAlign：执行反馈驱动的代码修复小模型后训练。见 [完整工作流](PROJECT_WORKFLOW.md)。

已完成独立虚拟环境，安装 MLX-LM 0.31.3 和 MLX 0.32.4。Metal 可用性为 true，三元素张量平方和为 14.0。完整依赖见 requirements-lock.txt。

已实现 completion log probability、SFT 和 DPO 损失原语。8 项数学/梯度检查通过：手算概率、prompt/padding 梯度屏蔽、SFT token 权重、初始 DPO loss 为 log(2)、偏好梯度方向、参考策略冻结、极端 margin 数值稳定、非法形状/参数拒绝。

已完成 MBPP 固定版本原问题的下载与静态检查：374 条原问题，按相似簇划分为 300 条 train、74 条 dev。语法和字段通过不代表参考答案正确；已选子集后来完成 Docker 执行检查，未逐题验证全部 374 条。

已新增 6 项数据检查，覆盖输入字段、语法、只解析不执行、重复 ID、顺序无关的确定性划分、重复/相似簇不跨划分。

Docker 执行隔离已通过 7 项集成检查，加入评测、训练和对照检查后整体 41 项检查通过。已在容器内生成 8 条训练、2 条开发修复冒烟样本，参考实现通过现有测试，变异版本会触发断言失败；这不构成完整语义正确性证明。

固定模型权重已下载并通过 SHA256 校验。已完成一次真实 LoRA-SFT 更新：第 602 题共 168 个 token，其中 44 个 completion token 参与 loss；329728 个 LoRA 参数可训练，loss 由 0.770911 变为 0.717218。适配器重载检查通过。

阅读 [第一次训练说明](docs/lessons/02-first-training-step.md)，对应实测报告 `reports/sft_smoke.json`。本地实际输入、答案和 mask 分别在 `data/repairs_smoke/sample_preview.md` 与 `token_mask_preview.md`。

第 605 题已完成容器内复核，原参考实现的边界问题被确认；本次样本构建已自动排除此题。

已完成原模型的第一轮开发基线：固定 20 道派生修复题，每题贪心生成一次，14/20 通过全部 6 条检查，成功率 70%。其余为 5 道断言失败、1 道运行错误；无输出截断。题目和相似簇均不与本项目的源训练划分重叠。

阅读 [基线说明与失败案例](docs/lessons/03-baseline.md)。结果摘要在 `reports/base_dev_pilot.json`，完整生成和执行记录在本地 `outputs/base_dev_pilot_v1/`。本批额外检查事先编写，但属于开发流程，不能称为独立最终测试；也不能排除公开题在预训练中出现过。

首轮完整预算的 SFT 已完成：34 道原问题、60 条修复样本，每份参考代码通过 3 条源检查和 3 条新增检查。固定 2 个 epoch、60 次 AdamW 更新，更新末尾 4 层的 1,318,912 个 LoRA 参数。

训练集平均 loss 从 0.572024 降到 0.085139，开发集目标答案 loss 从 0.613362 降到 0.318422。但自行生成修复的通过率由 14/20（70%）变成 13/20（65%）：修好 3 题、退步 4 题。新增退步包含两道漏写 import 的运行错误。本轮在这批开发题上净少通过 1 题，不能写成训练收益。

阅读 [首轮 SFT 说明与曲线](docs/lessons/04-sft-v1.md)。训练、开发评测及逐题对照分别在 `reports/sft_v1_training.json`、`reports/sft_v1_dev_pilot.json`、`reports/sft_v1_comparison.json`。41 项检查通过，已从第 4 步恢复真实训练，最终适配器重载误差为 0。

已完成检查点诊断，未新增训练：第 15 步通过 12/20，第 30 步通过 13/20，与最终第 60 步的 13/20 对照，均未超过原模型的 14/20。三处导入遗漏在第 15 步已出现。

60 条训练目标全部保留完整源模块，其中 6 条带导入。原模型开发输出 20/20 带代码块包装；SFT 目标及第 15、30、60 步输出均为裸代码。阅读 [检查点诊断](docs/lessons/05-checkpoint-diagnosis.md) 与 `reports/sft_v1_checkpoint_diagnosis.json`。本轮新增 4 项静态导入审计检查通过；这次为事后诊断，原最终成绩保持 13/20。

下一阶段按 [格式对照计划](docs/experiments/sft-v2-format-plan.md)，仅改变目标代码块包装，保持模块正文及其余训练配置，检验输出格式因素。该因素目前只是待验证假设。开发题保持在开发部分；DPO 和独立最终测试尚未开展。

目标仓库现名为 jybbrghtvc-blip/CodeAlign（由 intern 改名，GitHub 仓库 ID 未变），已确认写权限。提交继续使用已授权的 GitHub 连接；本机 HTTPS Git 尚无可用凭据。浏览器登录、GitHub 连接与本机 Git 登录分别管理。
