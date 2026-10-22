# CodeAlign

执行反馈驱动的小模型代码修复后训练实验。研究单元测试的质量如何影响偏好标签，以及 SFT + DPO 是否能提高未见问题上的修复成功率。

当前为训练准备阶段：已实现 MLX 的 completion log probability、SFT 和 DPO 损失原语，尚未完成数据管线、模型训练或 benchmark 复现。损失函数通过检查也不代表模型训练已跑通。

## 本地环境

Apple silicon，Python 3.13。项目使用独立虚拟环境；实际模型峰值内存和速度仍需训练冒烟实验确认。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python scripts/check_mlx.py
.venv/bin/python -m unittest discover -s tests -v
```

Metal 检查需要在能访问 GPU 的本地进程运行。完整依赖冻结记录见 requirements-lock.txt。

## 项目路线

1. 固定公开数据版本，先按原始问题划分，再构造代码缺陷和修复样本。
2. 以基础模型和 LoRA-SFT 建立可比较基线。
3. 在隔离执行环境中验证候选修复，构造带证据的偏好对。
4. 参考原始 DPO 实现，完成 MLX 训练适配并验证梯度、mask 与参考策略。
5. 比较弱测试标签与增强测试标签对 DPO 的影响，使用独立测试评估。

详细范围、阶段交付和实验协议见 [项目工作流](PROJECT_WORKFLOW.md)。

## 开源来源

- [MLX-LM](https://github.com/ml-explore/mlx-lm)：本地推理与 LoRA-SFT 框架。
- [DPO 原始实现](https://github.com/eric-mitchell/direct-preference-optimization)：算法复现参考；MLX 适配不等于原论文结果复现。
- [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)：候选公开数据来源；使用时保留其独立许可与来源记录。
- [EvalPlus](https://github.com/evalplus/evalplus)：代码生成评测的候选工具；自建修复任务结果不能称作官方生成任务分数。
