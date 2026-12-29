# 机器学习全算法对比与任务自动判定

基础流程关闭机器学习。本文件说明用户主动要求建模后 `ml.train_eval` 的全算法对比模式。它只改变机器学习阶段的模型选择与呈现，不改变上游预处理/特征模块、统计推断或报告合规定义。

## 1. 两种运行模式

`ml.train_eval` 的 `mode` 参数：

| 模式 | 行为 | 适用 |
|---|---|---|
| `compare`（默认） | 自动判定任务类型；运行该类型下全部算法；为每个算法在 CV 内选预处理；输出最佳模型、10 行对比表、对比图 | 已启用机器学习的模型对比任务 |
| `single` | 只运行 `model` 指定的一个算法，保留旧行为 | 调试、规则锁定、显式单模型复核 |

`mode=single` 必须显式写出；仅传 `model` 而不写 `mode` 不会自动降级为单模型，默认仍是 `compare`。

## 2. 十种算法及任务支持

实现：`biosig/capabilities/ml.py` 的 `ALGORITHMS` 字典。

| 算法 ID | 算法 | 分类 | 回归 | 实现 |
|---|---|---:|---:|---|
| `logreg` | Logistic Regression | ✓ | — | `LogisticRegression(max_iter=3000, class_weight="balanced")` |
| `lda` | Linear Discriminant Analysis | ✓ | — | `LinearDiscriminantAnalysis()` |
| `gnb` | Gaussian Naive Bayes | ✓ | — | `GaussianNB()` |
| `knn` | K-Nearest Neighbors | ✓ | ✓ | `KNeighborsClassifier/Regressor(n_neighbors=5)` |
| `svm` | Support Vector Machine | ✓ | ✓ | `SVC(rbf, probability=True)` / `SVR(rbf)` |
| `dt` | Decision Tree | ✓ | ✓ | `DecisionTreeClassifier/Regressor` |
| `rf` | Random Forest | ✓ | ✓ | 300 trees, `n_jobs=1` |
| `et` | Extra Trees | ✓ | ✓ | 300 trees, `n_jobs=1` |
| `gb` | Gradient Boosting | ✓ | ✓ | `GradientBoostingClassifier/Regressor` |
| `ridge` | Ridge Regression | — | ✓ | `Ridge(alpha=1.0)` |

一次分类运行会尝试 9 个分类算法，`ridge` 在对比表中标为 `not_applicable`；一次回归运行会尝试 7 个回归算法，`logreg`/`lda`/`gnb` 标为 `not_applicable`。对比表始终列出全部 10 个算法，未支持当前任务者不会被静默省略。

## 3. 任务自动判定

`task` 取值 `auto`（默认）、`classification`、`regression`。判定实现：`_detect_task()`。

1. 标签为字符串、布尔或对象类型 → 分类。
2. 标签无法转成数值 → 分类。
3. 数值标签唯一值 ≤ 2 → 二分类。
4. 数值标签为整数型，且唯一值数 ≤ `max(2, min(20, n // 5))` → 分类。
5. 其余情况 → 回归。

判定结果与依据写入 `ModelResult.metadata["task_detection"]`，并在报告“表 | 任务类型判定（自动）”中展示：任务类型、判定方式、依据、样本数、唯一标签数、标签类型、分类阈值。显式传入 `task` 时，依据记为 `explicit`，不再自动推断。

## 4. 预处理选优

每个算法使用同一组候选方案：

| 方案 ID | 步骤 |
|---|---|
| `median_impute` | 中位数填补 |
| `median_impute+standardize` | 中位数填补 + StandardScaler |
| `median_impute+standardize+pca` | 中位数填补 + StandardScaler + PCA（0.95 方差，CV 内拟合） |

选择流程：

1. 外层使用任务对应的 CV（分类优先 GroupKFold，否则 StratifiedKFold；回归使用 KFold）。
2. 每个外层训练折内部再用内层 CV 比较三个候选方案，按 `balanced_accuracy`（分类）或 `R²`（回归）选择该折方案。
3. 外层测试折只用于产生折外预测，不参与预处理选择。
4. 汇总各折选择，多数方案作为最终全量拟合方案；每折选择记录在 `preprocessing_by_fold`。
5. 每个算法记录：`preprocessing`、`preprocessing_label`、`selection_score`、`metrics`、`status`、`error`。

上游 `feature.*`/预处理模块仍由 planner 在 ML 之前执行；ML 不重复做信号级预处理。ML 内部的 PCA 在 CV 内拟合，不使用 `reduce.pca` 的全量拟合接口，以避免标签泄漏。

## 5. 输出与报告

`ml.train_eval` 输出：

- `model`：最佳算法的 `ModelResult`，包含最佳算法、最佳预处理、折外预测、指标、模型路径、任务判定、全部算法记录。
- `features`：输入特征（cohort 模式为聚合后特征）。
- `figure`：全算法对比图，保存为 `figures/ml_algorithm_comparison.png` 和 `.svg`。

对比图：

- 左面板：算法主指标条形图（分类 `balanced_accuracy`，回归 `R²`），最佳算法高亮。
- 右面板：全部 10 个算法的算法名、主指标、Accuracy/F1 或 MAE/RMSE、最优预处理、状态。
- 图题、轴标签、单位、n 与选项均写入图与报告图注。

报告中：

- `表 | 任务类型判定（自动）`：判定依据；
- `表 | 模型性能`：最佳算法；
- `表 | 全算法对比（整体层面，描述统计）`：10 个算法；
- `图 N | ML 算法对比...`：与对比表对应。

## 6. 配置项

`ml.train_eval` 的相关参数：

| 参数 | 说明 |
|---|---|
| `mode` | `compare`（默认）/`single` |
| `task` | `auto`（默认）/`classification`/`regression` |
| `model` | 单模型模式使用的算法；compare 下仅作为 `params` 记录，不限制候选集 |
| `cv` | 外层折数；内层最多 3 折 |
| `n_components` | PCA 候选的方差比例，默认 0.95 |
| `random_state` | 切分与模型随机种子 |
| `cohort`/`labels_path`/`label_column` | cohort 聚合模式 |

planner 的默认运动想象/手势/心律失常/队列步骤均显式传 `mode="compare"`、`task="auto"`。规则仍可 `set_param` 修改 `model`，但 compare 模式不会因此只跑该模型。

## 7. 限制与未实现

- 对比算法是十个经典 sklearn 模型；没有 AutoML、贝叶斯优化或超参数网格自动搜索（除单模型 `nested_cv` 的旧路径）。
- 预处理候选只有三种；没有在 ML 内重新执行信号级 `preprocess.*` 或 `feature.*`。
- 回归外层仍是 KFold，不自动切换 GroupKFold；受试者分组回归需在上游或参数中另行处理。
- 某算法/某折失败时记录 `status="failed"` 和 `error`，不会静默跳过；全部算法失败才抛 `SkipStep`。
- 对比图/表不改变统计推断；报告中的个体/整体统计由上游 `stats.*` 产生。

## 8. 验证

```powershell
python -m unittest tests.test_advanced.MLComparisonTests -v
python -m unittest discover -s tests -v
python -m biosig catalog
```

测试覆盖

- 分类自动判定 + 9 个分类算法 + 1 个不适用；
- 回归自动判定 + 7 个回归算法 + 3 个不适用；
- 对比图存在；
- `mode=single` 向后兼容。