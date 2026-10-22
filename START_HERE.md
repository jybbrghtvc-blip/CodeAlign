# 当前进度

当前主线为 CodeAlign：执行反馈驱动的代码修复小模型后训练。见 [完整工作流](PROJECT_WORKFLOW.md)。

已完成独立虚拟环境，安装 MLX-LM 0.31.3 和 MLX 0.32.4。Metal 可用性为 true，三元素张量平方和为 14.0。完整依赖见 requirements-lock.txt。

已实现 completion log probability、SFT 和 DPO 损失原语。8 项数学/梯度检查通过：手算概率、prompt/padding 梯度屏蔽、SFT token 权重、初始 DPO loss 为 log(2)、偏好梯度方向、参考策略冻结、极端 margin 数值稳定、非法形状/参数拒绝。

下一阶段：数据 schema、原问题级划分、执行隔离和小批次数据验证；随后做一个真实训练 step。

尚未下载模型、训练、生成 benchmark 分数或执行 git push。当前损失原语不构成完整训练器。

目标仓库为 jybbrghtvc-blip/intern，GitHub 连接已切换到目标账号并确认写权限。首版使用该连接提交；本机 HTTPS Git 仍需配置认证。浏览器登录、GitHub 连接与本机 Git 登录分别管理。
