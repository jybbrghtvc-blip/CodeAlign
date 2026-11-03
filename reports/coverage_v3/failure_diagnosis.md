# Coverage v3：训练后修复能力的有限诊断

这轮DPO确实学到了训练题，但向已见开发题迁移很少。优先验证更广、更均衡的修复数据；“学习率太低”仍是待验证假设。此次只读检查了既有结果和父任务新生成的训练拟合结果，没有运行模型或执行题目代码。

旧40题和已经评过的79题，现在都只作为开发／回归集。剩余350道MBPP测试题内容及完整500题parquet均未读取。以下结论不是新泛化成绩，也不是人工专家评审。

## 1. 真实输出发生了什么

|模型|旧40通过|已见79通过|合计通过／119|训练输入通过／27|
|---|---:|---:|---:|---:|
|保留的C42|30|43|73|14|
|strong DPO42|29|45|74|23|
|继续SFT42|28|44|72|25|

训练拟合使用27个已训练prompt，来自25道原题；不能当作27个独立的泛化样本。DPO相对C42修复了9个训练输入，未使原本通过的训练输入退化；继续SFT修复了11个。

DPO在119道开发题上只有2题新通过（test/32、test/51），1题退化（train/707），108/119输出的AST与C42相同。继续SFT只新增通过test/51，并使train/707、train/921退化。因此不能说“完全没学到”或“贪心输出完全没变”，但迁移幅度很小。

## 2. 剩余错误的内容分类

分类基于需求、参考、缺陷代码、三个模型输出及失败断言的静态比对；不是把AssertionError简单命名为逻辑错误。每题只记一个主类，JSON逐题保留次要问题。

|主类|C42失败|DPO失败|继续SFT失败|
|---|---:|---:|---:|
|公式／算术运算|12|12|12|
|算法、聚合或遍历|9|9|10|
|边界、索引或递归基例|7|7|8|
|谓词与规格理解|7|6|6|
|返回类型或嵌套结构|8|8|8|
|输出顺序契约|3|3|3|

DPO的45个失败里，17个输出与输入缺陷模块AST相同；40个连prompt里明确给出的失败断言都未修好。只有2题通过全部原始source断言、再被额外边界断言挡住。此次未发现导入缺失、名字未定义或截断造成的失败。这个分布只描述这批构造后的开发题，不能估计现实代码任务中的占比。

27对训练数据的静态差异中，仅1对改变算术二元运算符的多重集（train/814，乘2→除2）；0对改变range或切片子树，0对改变tuple构造器数量。它不等于完整语义分类，却显示当前偏好数据对常见公式、边界和外层tuple转换的覆盖很窄。

## 3. 十个具体失败证据

### 1. `mbpp/full/train/644`：前缀反转的k被当作下标

For prefix length4, reverse only elements1..4. The candidate includes element5 in the reversal and includes it again in the tail. This is inferred statically; cached assertions confirm failure, not the returned list itself.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert reverse_Array_Upto_K([1, 2, 3, 4, 5, 6],4) == [4, 3, 2, 1, 5, 6]
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -1,2 +1,2 @@
 def reverse_Array_Upto_K(input, k):
-    return input[k - 1::-1] + input[k:]
+    return input[:k + 1][::-1] + input[k:]
```

记录中首个失败check[0]（source，`AssertionError`）：`assert reverse_Array_Upto_K([1, 2, 3, 4, 5, 6],4) == [4, 3, 2, 1, 5, 6]`。

DPO generation缓存SHA256：`fa8ff41828869ccf408029ea9d60d9c8560788e4b00f0373b19853ec0b9d59ec`；代码SHA256：`9f414342fc6a12153eef8986ff5b2c99094e03df9cbb3e3ff022ed7566fb343f`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 2. `mbpp/full/train/691`：分组键与投影字段改反

The required dictionary keys are second fields (5,7,8); values must be the first fields. The candidate groups on first fields and projects second fields, changing the wrong location.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert group_element([(6, 5), (2, 7), (2, 5), (8, 7), (9, 8), (3, 7)]) == {5: [6, 2], 7: [2, 8, 3], 8: [9]}
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -3,5 +3,5 @@
 def group_element(test_list):
     res = dict()
-    for key, val in groupby(sorted(test_list, key=lambda ele: ele[1]), key=lambda ele: ele[1]):
-        res[key] = [ele[0] for ele in val]
+    for key, val in groupby(sorted(test_list, key=lambda ele: ele[1]), key=lambda ele: ele[0]):
+        res[key] = [ele[1] for ele in val]
     return res
```

记录中首个失败check[0]（source，`AssertionError`）：`assert group_element([(6, 5), (2, 7), (2, 5), (8, 7), (9, 8), (3, 7)]) == {5: [6, 2], 7: [2, 8, 3], 8: [9]}`。

DPO generation缓存SHA256：`7d621f24301ea2c1b4b8c25814805d84056f019dfe8a1744c39684972f59ade5`；代码SHA256：`6f8c5fe836724f91c6230c48d938960ea10fdeb525a1fb0404cefb0162041576`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 3. `mbpp/full/train/707`：修复又引入重复计数

C42 starts at the lowest bit with count0. DPO retains a separate n//2 contribution and also counts that bit in the loop; the cached formerly-passing case regresses.

已有缓存：C42 `pass`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert count_Set_Bits(16) == 33
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -1,5 +1,5 @@
 def count_Set_Bits(n):
     n += 1
-    powerOf2 = 2
+    powerOf2 = 1
     cnt = n // 2
     while powerOf2 <= n:
```

记录中首个失败check[0]（source，`AssertionError`）：`assert count_Set_Bits(16) == 33`。

DPO generation缓存SHA256：`de58350503ad4bd2d9b7297455bc65108ced9e5f83622cc5c8ba6c893fc7031b`；代码SHA256：`55619165e6c9d8286a8d331802bcdbb87c821b0db36103a183aa4e72a722aa5a`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 4. `mbpp/full/train/751`：堆检查漏左子树并越界

A heap check must visit both subtrees. The candidate only recurses right, so an invalid descendant under the left child is missed. Its 2*i+1>len guard can still allow an out-of-range index.

已有缓存：C42 `runtime_error`；DPO `runtime_error`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert check_min_heap([2, 10, 4, 5, 3, 15], 0) == False
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -1,6 +1,6 @@
 def check_min_heap(arr, i):
-    if 2 * i + 2 > len(arr):
+    if 2 * i + 1 > len(arr):
         return True
-    left_child = arr[i] <= arr[2 * i + 1] and check_min_heap(arr, 2 * i + 1)
+    left_child = arr[i] <= arr[2 * i + 1]
     right_child = 2 * i + 2 == len(arr) or (arr[i] <= arr[2 * i + 2] and check_min_heap(arr, 2 * i + 2))
     return left_child and right_child
```

记录中首个失败check[2]（source，`AssertionError`）：`assert check_min_heap([2, 10, 4, 5, 3, 15], 0) == False`。

DPO generation缓存SHA256：`116bdc21670d36a773222028dd9cc1c3b5744b9960851f336111ac17ec13094b`；代码SHA256：`2205a720e5520f12bf3bc29789054f01aabab87fd310f8e61c3543f5dac55894`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 5. `mbpp/full/train/849`：将因子累加错套成筛素数优化

Accumulating prime factors must credit a prime to all its multiples, starting at itself. Starting at i*i leaves factor13 out of39; this static trace agrees with failure of source check1.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert Sum(60) == 10
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -3,5 +3,5 @@
     for i in range(2, N + 1):
         if SumOfPrimeDivisors[i] == 0:
-            for j in range(i, N + 1, i):
+            for j in range(i * i, N + 1, i):
                 SumOfPrimeDivisors[j] += i
     return SumOfPrimeDivisors[N]
```

记录中首个失败check[1]（source，`AssertionError`）：`assert Sum(39) == 16`。

DPO generation缓存SHA256：`896721a34c772ae2c7ffa9eecf48c10e995880532a74c02a8eba648f125001d2`；代码SHA256：`76706d5a75cd23bcd652cb8dccd673ea42a30e2219c2b291cca0d60db34dd56c`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 6. `mbpp/full/train/920`：None过滤和返回类型同时违约

Remove all-None tuples, retain all-non-None tuples, and return the specified string. The DPO candidate instead retains some None-bearing tuples, removes all-non-None tuples, and returns a list.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert remove_tuple([(None, 2), (None, None), (3, 4), (12, 3), (None, )] ) == '[(None, 2), (3, 4), (12, 3)]'
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -1,3 +1,3 @@
 def remove_tuple(test_list):
-    res = [sub for sub in test_list if not all((ele == None for ele in sub))]
-    return str(res)
+    res = [sub for sub in test_list if not all((ele != None for ele in sub))]
+    return res
```

记录中首个失败check[0]（source，`AssertionError`）：`assert remove_tuple([(None, 2), (None, None), (3, 4), (12, 3), (None, )] ) == '[(None, 2), (3, 4), (12, 3)]'`。

DPO generation缓存SHA256：`4ff139aaed787f181084046995fe1e1bc6a302146867d3e68891320fecd0a2f2`；代码SHA256：`56709211ffc0145fd1a4dd143dc166bc56b51b1904ca367069ab456e5bf43728`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 7. `mbpp/full/test/14`：三棱柱公式仍少除2

For10×8×6, the visible assertion requires240. The candidate returns the product expression without the triangular factor1/2, so it contradicts the public example.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert find_Volume(10,8,6) == 240
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -1,2 +1,2 @@
 def find_Volume(l, b, h):
-    return l * b * h / 2
+    return l * b * h
```

记录中首个失败check[0]（source，`AssertionError`）：`assert find_Volume(10,8,6) == 240`。

DPO generation缓存SHA256：`cc31ef3e1b82b3666ac066d1945d6b040f6d40eea78985b125555aeab89ce7a2`；代码SHA256：`1f61b275605ee702728f8d6b020ea3570342186f795adc2a7871169369928a69`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 8. `mbpp/full/test/106`：内容对但list／tuple类型错误

The public example explicitly expects (9,10,5,6,7). The output constructs a list; numeric contents can be right while Python list/tuple equality fails.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert add_lists([5, 6, 7], (9, 10)) == (9, 10, 5, 6, 7)
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -1,3 +1,3 @@
 def add_lists(test_list, test_tup):
-    res = tuple(list(test_tup) + test_list)
+    res = list(test_tup) + test_list
     return res
```

记录中首个失败check[0]（source，`AssertionError`）：`assert add_lists([5, 6, 7], (9, 10)) == (9, 10, 5, 6, 7)`。

DPO generation缓存SHA256：`073d15c72390ccb933b66dcbf76bd323d83b852c960e3530c91c52af8976c6bb`；代码SHA256：`5dab1b64d873b8e7654aace32d691ea02a0b77f21cd69039380b23a13b3a6565`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 9. `mbpp/full/test/297`：修好主循环却删掉空子列表保护

The candidate repairs the main loop and passes all three original source checks. On an empty nested child it pushes an empty list, whose next pop() raises IndexError; recorded extra checks4 and5 fail.

已有缓存：C42 `runtime_error`；DPO `runtime_error`；继续SFT `runtime_error`。

需求中的公开断言：
```python
assert flatten_list([0, 10, [20, 30], 40, 50, [60, 70, 80], [90, 100, 110, 120]])==[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -10,6 +10,5 @@
             stack.append(c_num)
         if isinstance(next, list):
-            if next:
-                stack.append(list(next))
+            stack.append(list(next))
         else:
             result_list.append(next)
```

记录中首个失败check[4]（extra，`IndexError`）：`assert flatten_list([[], [1, [2]], 3]) == [1, 2, 3]`。

DPO generation缓存SHA256：`014e5f94ea9030a3f8bf9352e19bf2c2059c67ab16fe7f57427e52e34e14ace8`；代码SHA256：`d3dbe4dadecf7bfaab7e0bf18ffd46f03d5b5b83140e9d85c3cd80253f84cae1`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

### 10. `mbpp/full/test/498`：公测全过但漏掉x整除y的边界

The candidate passes all three original source checks. For gcd(7,21), a search capped below7 cannot return7. The cached extra check5 fails; this is not merely an assertion-status label.

已有缓存：C42 `test_failure`；DPO `test_failure`；继续SFT `test_failure`。

需求中的公开断言：
```python
assert gcd(12, 17) == 1
```

参考→DPO的静态AST格式化差异（仅用于阅读，没有执行）：
```diff
--- reference
+++ strong_DPO42
@@ -3,5 +3,5 @@
     if x % y == 0:
         return y
-    for k in range(int(y / 2), 0, -1):
+    for k in range(int(x / 2), 0, -1):
         if x % k == 0 and y % k == 0:
             gcd = k
```

记录中首个失败check[5]（extra，`AssertionError`）：`assert gcd(7, 21) == 7`。

DPO generation缓存SHA256：`25f4d9e20ffb4c9563e67c99819ec28ad2c1f84cf546af7394463b23174b8dc0`；代码SHA256：`5208b92c364cf64a06c08b65684264ebc647af47dc593341b50cd66595c0660b`。完整三个模型代码、所有失败索引、源记录hash和缓存路径见同名JSON。

## 4. 概率训练信号与贪心行为的区别

对每一对固定答案，初始绝对差为 `g0 = logp_C42(chosen) − logp_C42(rejected)`；DPO记录的相对margin是 `delta = (logp_DPO(chosen) − logp_DPO(rejected)) − g0`。这里是补全文本（含终止符／EOS）的对数概率之和，prompt目标被mask，不是每token平均。

初始27对中，12对chosen的完整序列概率低于rejected，15对更高；均值`0.259446`、中位数`0.320753`，范围`[-1.952488, 3.531710]` nats。

在峰值LR=1e-6、120步、240对呈现、最后4层rank8 LoRA下，DPO训练损失从0.693147降到0.568121，chosen CE从0.015058降到0.005921。最终mean relative margin为2.766087，relative-positive fraction=1。

均值拆分为chosen logp上升0.575982、rejected logp下降2.190106；约79.18%的gap增量来自压低rejected。线性关系允许重建最终绝对gap的均值3.025533，但没有保存最终逐对logp，无法恢复每对是否完成绝对排序翻转。relative-positive=1只意味着每对相对自己的初始gap改善。

固定两串答案的完整序列排序，也不决定逐token argmax的贪心输出；模型可能生成第三串答案。实际训练拟合已经显示14→23/27，足以否定“只有margin提升、没有任何贪心翻转”。剩余4个DPO训练失败的初始gap均为负：train/685、791、942仍输出rejected AST，train/814生成第三个不完整公式`p*q`。继续SFT只余685、942失败。

因此：优化确实生效；开发集迁移不足是直接观察。“LR太低是主因”不是已验证结论。不能把CE、相对margin、绝对序列排序、训练greedy fit和开发通过率互相替代。

## 5. 下一轮优先验证两个假设

1. **覆盖与迁移不足。** 先扩充独立原题与缺陷类型，加入公式、返回容器类型、递归／遍历、边界和保留正确代码的约束，并在采样前锁定开发与测试分割。比较扩充数据与原27对时，固定C42起点、目标、LR、训练预算和seed；再加一个来自新池的等规模子集，区分多样性与重复次数。若开发修复和no-op／公开断言失败不改善，就不能把覆盖假设当作证实。

2. **部分困难token尚未越过贪心阈值。** 固定新数据和目标之后，小范围预先声明1e-6、3e-6、1e-5的LR对照，预算与seed保持一致，记录逐对最终绝对gap、首个分叉token的概率间隔、训练greedy fit及固定开发回归。如果更大LR不能改善训练拟合，或以开发退化为代价，就不应归咎于旧LR或晋级新模型。

这两项是可证伪的实验设计建议，不是已经完成的因果验证。不要同时改数据、LR、步数、目标再把收益归于某一个因素。已见119题不能再承担新的最终泛化声明。

## 6. 可复核性与边界

逐字节核对了12个完整评估目录：357份既有开发缓存和81份父任务生成的训练拟合缓存。检查了协议指纹、journal SHA、全分母、顺序、响应／代码SHA、公开／source／extra断言索引与状态，以及三组实际adapter权重绑定；所有读取的证据在检查前后字节未变。没有重跑任何既有执行结果。

JSON包含48道失败并集的分类、10道详细案例、27对初始logp、完整缓存hash目录和所有输入文件hash。检查程序和代理静态推理不等于独立人工专家审阅；记录的执行状态来自此前sandbox运行。

方法引用：Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065), DOI:10.48550/arXiv.2609.00065。这里只用于Arbor的假设约束与隔离组织方式，不作为本实验结果有效性的证据。
