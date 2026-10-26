# MBPP 第 605 题参考实现审核

状态：已在 Docker 内执行复核。原参考实现通过三个上游测试，但补充边界测试失败；自写修复通过两组合并检查。`configs/execution.json` 已将该题列入参考实现排除名单，本次训练样本不包含此题。

来源：[Google Research MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)，revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`，`full/train`，task_id `605`。数据许可 CC BY 4.0，归属 MBPP / Google Research contributors。

## 预期与静态推演

| 输入 | 按素数定义应返回 | 原参考实现静态推演返回 | 原因 |
|---|---|---|---|
| 4 | False | None | range(2, 2) 为空，函数未执行 return |
| 9 | False | True | 首次检查因子 2 后，在循环内部提前 return True |
| 2 | True | None | range(2, 1) 为空 |
| 1 | False | None | 进入 num >= 1 分支，但循环为空 |

问题一：未完整检查候选因子就返回 True，可能把奇合数误判为素数。

问题二：循环为空时缺少返回值，函数默认返回 None；边界条件没有明确覆盖 num < 2。

## 建议补充断言

```python
assert prime_num(4) is False
assert prime_num(9) is False
assert prime_num(2) is True
assert prime_num(1) is False
assert prime_num(-3) is False
assert prime_num(25) is False
assert prime_num(13) is True
```

这里用 is 检查布尔返回值，避免把 None 或其他值当成合格结果。`assert prime_num(9) == True` 会接受当前错误实现，不能作为暴露缺陷的正确断言。

## 对训练数据的影响

三个上游测试未覆盖这些缺陷。若直接把参考实现作为正确答案做 SFT，或仅据这些测试生成 DPO 偏好标签，可能引入错误监督。本题当前只用于审核练习，后续应修正参考实现、补充测试、隔离执行验证，再决定是否纳入训练。

执行证据和自写修复见 `reports/mbpp_605_execution.json`；可运行 `scripts/audit_prime_reference.py` 重现。修复没有自动进入训练集，后续仍需统一数据审核与标签治理。
