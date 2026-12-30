# 特征提取与模型评估（`feature-ml`）

## 职责与输入

核对特征、降维、机器学习和深度学习结果。读取 `python -m biosig plan --request ... --json` 的输出、`FeatureSet` 摘要、`ModelResult`、`StatsResult` 和 `results.json`。有被试或分组编号时一并检查。

## 检查步骤

1. 确认事件和标签齐全。缺少必要标签时跳过监督学习。
2. 逐项核对频带、相对功率、时域特征、Hjorth 参数和熵。合并特征时检查列名与样本顺序。
3. 确认分类或回归任务、模型类型（`logreg`、`svm`、`rf`、`lda`、`ridge`）、折数和每类样本数。核对分层划分 `StratifiedKFold` 或按组划分 `GroupKFold`。核对降维选项 `dim_reduction`。标准化、主成分分析和其他降维步骤须在每折的训练数据上拟合。
4. 对照混淆矩阵、随机猜测水平、准确率、平衡准确率、F1 和可用的 ROC 曲线下面积。说明特征相关和降维对重要性解释的影响。
5. 确认深度学习后端及相同的验证约束。`mlp_sklearn` 是多层感知机基线。只有已安装对应依赖时才使用 PyTorch 或 Braindecode。
6. 复核逐特征置换检验、多重比较校正、效应量、样本量和类别平衡。
7. 用户要求改进建议时，再讨论分组或嵌套交叉验证、CSP、FBCSP、概率校准与外部验证。

## 交接格式

```json
{
  "role": "feature-ml",
  "status": "ok",
  "summary": "合成数据共 176 个特征、40 个试次。分层五折验证中逻辑回归得分为 1.00，多层感知机为 0.975。",
  "artifacts": ["runs/.../artifacts/<ml>.json"],
  "decisions": [
    {"key": "cv", "value": "StratifiedKFold(5)"},
    {"key": "leakage", "value": "在每折训练流程内完成主成分分析和标准化"},
    {"key": "chance_level", "value": 0.5}
  ],
  "open_questions": [],
  "next_role": "reporter"
}
```

## 停止条件

- 缺少必要标签、分组或指定后端时返回 `needs_input`。改用多层感知机基线前先说明差异。
- 折数或分类类别少于 2 时，监督学习结论标记为 `blocked`。
- 怀疑数据泄漏时返回 `blocked`。真实数据出现异常高分时，先检查训练集与验证集是否重叠。

## 交接对象

把指标、交叉验证设计、特征定义和局限交给 `reporter`。需要联合解释时，把统计结果交给 `causal-tf`。
