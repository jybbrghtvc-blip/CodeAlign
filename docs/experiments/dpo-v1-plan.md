# 从保留SFT出发的执行偏好后训练

起点Git：`ce47e66a4cc8dd34e758834032084099ac0c4b3d`。唯一策略起点、参考策略与首轮候选来源均为保留C42 SFT，权重SHA256 `1b6a48450ce6e49865d419180a65d474f0c11da392da4b6cd9959e5700a08474`。不得改用旧SFT v1或挑选更好的SFT随机种子。

## 数据与标签

使用源训练300内已验证的D修正版81题/184个修复输入，文件SHA256 `6ccda2e1b37dc53f98ace744d64c51edfc521e3d0af112bfeccabd16b5070eac`。其中107输入/60题参加过当前SFT；其余77输入包含新的变异类型和21道未参加当前SFT的源训练题。这是训练数据扩展，不是独立泛化成绩。

每输入固定8个候选：1次greedy，7次temperature0.8、top_p0.95，512输出token。总计1472采样位置，不因某题已找到正确答案提前停止。生成前验证既有完整标签检查，候选原始输出和种子持久化；解析、接口、长度资格按冻结规则执行，不修补答案。执行前将可用模块AST等价格式统一，并使用与SFT一致的Python围栏作为训练completion。

弱标签单独执行提示里的公开断言；增强标签执行该题预先存在的全部6–8条检查。两套规则共用同一候选池、同题AST去重、固定候选顺序，选第一个通过者和第一个断言失败者；运行错误不充当增强逻辑负例。保留双方都能成对的相同输入，分别报告修复输入数、原题数和标签内容差异，不能把两套标签当成两倍独立问题。

独立审计员只读取训练参考及既有标签断言，另写至少3条审计断言。采样与审计分开：候选输出不对审计员开放，审计账本在首次选对前冻结。审计只在训练对冻结后运行，不能依据审计结果删除、替换或重标已冻结训练对。若审计参考不通过，先盲审测试有效性，不参考候选答案改期望值。

初步工程门槛：增强与弱标签匹配至少20个输入、覆盖至少15道原题。这不是统计充分性保证。若未达到，先完整报告瓶颈，可从同一保留SFT对全部184输入另固定一轮temperature1.0的8候选池；两轮原始输出独立保存、合并时显式命名空间和来源，不用参考代码冒充候选。若标签completion完全相同，不训练重复条件，也不声称已证明标签质量差异。

## 训练对照

所有后训练随机种子42、7、2026都从同一个C42适配器开始。四组为冻结SFT、增强chosen-only继续SFT、弱标签DPO、增强标签DPO。若两套偏好内容相同，DPO只训练一次并声明条件不可区分。

首轮固定beta0.1、学习率1e-6、5步warmup后余弦到0.1倍、clip1、最后4层rank8/scale16/dropout0、completion-only、1024序列预算不截断。DPO每组120更新、每更新2对；chosen-only SFT240更新、每更新2条chosen。训练策略的响应前向次数均为480；实际token、秒数及参考缓存/诊断前向另报，不能称FLOP完全相等。数据流跨epoch携带尾部，保持每更新2项。

参考分数在更新前按冻结C42预计算，使用完整completion含EOS的对数概率之和；不得长度平均，不优化参考策略。起始策略对参考差必须近零，DPO起始损失约log(2)。完整保存优化器、RNG、数据进度和最终导出收据；初始权重、缓存和旧SFT在训练后再次验指纹。只用预定最终检查点，不按最终确认分数挑模型。

## 评测与结论

旧40道内部开发题用于检查实施与选择；已看过的官方validation27与QuixBugs40只作回归，不再声称是新DPO的未见最终检验。

首次读取固定版本MBPP官方test500，并先仅按ID的SHA256排序选定150题，再读取这150题内容和审核。近重复比较覆盖先前300训练、74内部开发与90官方validation源题；标记 exact prompt/AST 或标识符归一化token三元组Jaccard≥0.85，在模型输出前排除。全部150题按固定顺序审核，错误或歧义参考排除，不改参考、不按分数补题。

每题只取一个合格缺陷。由任务ID哈希预定原算术变异器/扩展API变异器的优先级；每族最多24候选，优先族无可检测缺陷才回退另一族。参考通过源及额外断言，缺陷触发源断言失败且组合无运行错误；公开首个失败源断言。资格、任务、测试、指纹和全部权重均在首次最终模型输出前冻结。报告真实合格题数、原题/组数及类型分层，不把150源题当成最终分母，也不称官方MBPP pass@1。

各方法与种子使用相同单次greedy/512token/Docker协议。先完成全部预定开发与重复实验再一次性确认，不依据新最终题调参。报告所有回退和负结果；只有独立结果支持才晋级，DPO不预设必然优于继续SFT。若预算或实现失败，保留完整数据与失败证据。

方法：[DPO原论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract.html)，Rafailov等，NeurIPS2023。实验记录沿用Arbor及[Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)，Kassis等，2026；不宣称复现其论文性能。

## 2026-10-28 availability branch activation (before second-pool outputs)

The initial 1,472 candidates yielded only 14 matched repair inputs /13 source problems; weak and enhanced selected texts were identical. This fails the predeclared 20-input/15-problem engineering threshold. Activate the permitted second pool: same entire 184 inputs, 1 greedy +7 temperature1.0/top_p .95 samples, seed20261029, same C42 and budgets. Preserve the first pool and its negatives. Combine in fixed order: first all pool1 slots, then all pool2 slots; namespace candidate IDs by sampling protocol SHA, deduplicate AST within each repair input, then apply unchanged first-pass/first-assertion-failure rules and common-prompt matching. Re-audit selected pairs only after the new files are frozen. Independent audit never filters/relabels pairs. Any text-identical weak/enhanced training conditions will be aliases, not distinct evidence. Final79 remains sealed.
