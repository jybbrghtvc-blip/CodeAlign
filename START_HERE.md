# 当前进度

当前状态：**SFT 阶段全部完成并自行验收，DPO 尚未开展**。三种子训练均通过 87/87，旧开发集均为 15/20；新 20 道内部确认题原模型为 10/20，SFT 为 13/20、11/20、13/20。83 项测试和便携包实际使用检查通过，原确认子集的回退与模型限制均保留。

先读 [SFT 使用入口](SFT_README.md)、[完整验收结论](docs/lessons/12-sft-completion.md) 与 [模型说明](MODEL_CARD.md)。交付包在本地 `outputs/sft_release_v1.zip`。

以下保留各阶段的实验记录。

当前主线为 CodeAlign：执行反馈驱动的代码修复小模型后训练。见 [完整工作流](PROJECT_WORKFLOW.md)。

已完成独立虚拟环境，安装 MLX-LM 0.31.3 和 MLX 0.32.4。Metal 可用性为 true，三元素张量平方和为 14.0。完整依赖见 requirements-lock.txt。

已实现 completion log probability、SFT 和 DPO 损失原语。8 项数学/梯度检查通过：手算概率、prompt/padding 梯度屏蔽、SFT token 权重、初始 DPO loss 为 log(2)、偏好梯度方向、参考策略冻结、极端 margin 数值稳定、非法形状/参数拒绝。

已完成 MBPP 固定版本原问题的下载与静态检查：374 条原问题，按相似簇划分为 300 条 train、74 条 dev。语法和字段通过不代表参考答案正确；已选子集后来完成 Docker 执行检查，未逐题验证全部 374 条。

已新增 6 项数据检查，覆盖输入字段、语法、只解析不执行、重复 ID、顺序无关的确定性划分、重复/相似簇不跨划分。

Docker 执行隔离已通过 7 项集成检查，加入评测、训练、导入、格式及偏好选择检查后，当前整体 53 项检查通过。已在容器内生成 8 条训练、2 条开发修复冒烟样本，参考实现通过现有测试，变异版本会触发断言失败；这不构成完整语义正确性证明。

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

已按此前的 [格式对照计划](docs/experiments/sft-v2-format-plan.md) 完成 SFT v2：仅包装同一目标模块，正文及其余训练配置保持相同。开发题通过 12/20（60%），导入相关 NameError 从 v1 的 3 题降至 0 题，仍有 8 道逻辑失败。相对 v1 新增通过 606，645、707 退步，净少通过一道。

阅读 [格式对照结果](docs/lessons/06-format-control.md)。原训练路径另做 4 步兼容性核验，损失、参数、优化器与随机状态完全一致；v2 本身从基础模型新起 60 步。答案 token 由 6,892 增为 7,438，已披露预算差异。48 项检查通过，v2 最终重载误差为 0。

这批开发题当前通过数最多的仍是原模型 14/20。SFT v1 保留为已固定的主线参考，v2 作为格式消融。

第一批偏好数据审计已完成：12 道训练题、96 个候选，同题 AST 去重后为 34 个实现。3 道题形成弱/增强匹配偏好对，5 道题没有通过候选，4 道题没有所需逻辑负例。所选正例均通过冻结训练对后运行的额外审计；本批未观察到弱检查通过但增强检查失败的正例。

阅读 [偏好数据说明与真实样本](docs/lessons/07-preference-pilot.md)，记录在 `reports/preference_pilot.json` 和 `reports/preference_pilot_analysis.json`。完整候选与冻结对保存在本地 `outputs/preference_pilot_v1/`，本轮无参数更新，53 项检查通过。

此前计划（当前暂缓）按 [扩容计划](docs/experiments/preference-expansion-plan.md)，扩大到 60 个修复输入并加入原模型候选，提高正负样本覆盖。两套标签仍使用同一候选池，DPO 参考策略保持 SFT v1；开发题与独立最终测试继续分开。

目标仓库现名为 jybbrghtvc-blip/CodeAlign（由 intern 改名，GitHub 仓库 ID 未变），已确认写权限。提交继续使用已授权的 GitHub 连接；本机 HTTPS Git 尚无可用凭据。浏览器登录、GitHub 连接与本机 Git 登录分别管理。

v3 阶段的完整训练集诊断见 [第八步](docs/lessons/08-sft-training-diagnosis.md)；后续 v4/v5 及 40 道候选筛选见 [第九步](docs/lessons/09-sft-fit-and-generalization.md)。
