# bsstats 统计方法与待验收清单

本文据 `src/bsstats/catalog.py` 和各方法的 `SPECS`、`validate`、`compute` 整理。示例只展示参数结构，待验收项尚未执行。样本数下限属于程序的可计算条件，实际研究仍需针对效应量、功效与研究设计规划样本。

## 如何使用

每行示例都是一个 `params` 对象，列名指向数据源合并与汇总后的表。示例之间的设计和数据布局可以不同。下例展示如何把两个独立样本方法放入同一次请求，实际请求还需提供 `sources`。

```json
{
  "design": {"subject": "id", "paired": false, "missing": "error", "alpha": 0.05, "seed": 42},
  "methods": [
    {"method": "describe", "params": {"columns": ["score"], "group": "arm"}},
    {"method": "welch_t", "params": {"value": "score", "group": "arm", "levels": ["B", "A"]}}
  ]
}
```

- 手动选择时，`methods` 是非空数组。如果改用方法名字符串，该项会读取请求中的 `variables`。省略 `methods` 时走推荐流程。预览中的方法、参数、来源和分析单位都需要复核，调用 `run` 时必须传入当前预览的确认标识。
- 以下默认独立样本每位被试一行，建议用 `design.subject` 声明被试列。重复测量需保留被试编号。试次、通道、访视和窗口可能来自同一名被试。依研究问题明确汇总或用重复测量模型。方法的 `subject`、`paired` 不得与全局声明冲突。
- 比较通常用长表，`value` 为测量列，`group` 为组别或条件列。两水平的差值按 `levels` 第一项减第二项。若需确定方向，请显式指定顺序。配对按被试和条件对齐，同人在同一条件的多行应先汇总。
- 缺失默认 `error`，显式指定 `design.missing = "drop"` 后按各方法剔除。整行、成对或完整被试剔除的分母不同。不得借此删除非法类别、无穷值或损坏的被试编号。
- `design.alpha`、`design.seed` 默认分别为 0.05 和 42。可选依赖由方法目录单独列出。下文的验收参考是后续需要核对的量、边界和参考实现，均无实测结论。

## 1. 描述统计与前提检查 · assumptions

配对差值的正态性检查可使用 `{"columns":["score"],"target":"difference","group":"condition","levels":["post","pre"],"subject":"id"}`。仅按完整被试配对，差值方向为第一项减第二项。检查已有残差列时用 `{"columns":["resid"],"target":"residuals"}`，不会自动拟合回归。另可用 `group` 按水平检查原始观测。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `describe` | `{"columns":["score","age"],"group":"arm"}` | 按列、可选按组统计。核对缺失数、均值、样本标准差、四分位数及均值 t 区间。组内重复观测时应省略独立样本标准误和区间 |
| `shapiro` | `{"columns":["change"]}` | 独立观测、配对差值或适当残差，至少 3 个非常数值。对照 SciPy shapiro，超过 5000 条时检查提示，多列或多组为原始 p 值 |
| `levene`、`brown_forsythe` | `{"value":"score","group":"arm","levels":["A","B","C"]}` | 独立组。分别对照 SciPy levene 的 mean、median 中心，检查所有组绝对离差均无变异时的失败提示 |

## 2. 相关与互相关 · correlation

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `pearson`、`spearman`、`kendall` | `{"x":"x1","y":"y1"}` | 至少 3 对完整独立观测，变量非常数。依次核对 SciPy pearsonr、spearmanr、kendalltau 的 τ-b，包含并列秩与反向关系 |
| `partial` | `{"x":"x1","y":"y1","covariates":["age","baseline"]}` | 数值协变量满秩且有剩余自由度。核对带截距回归残差的 Pearson 相关和扣减协变量数后的自由度 |
| `rmcorr` | `{"x":"x1","y":"y1","subject":"id"}` | 至少 2 人，每人至少 2 对完整观测且组内有可估变异。核对按人中心化后的共同线性关联与剩余自由度 |
| `cross_correlation` | `{"x":"emg","y":"force","time":"sec","max_lag":8}` | 单序列，时间列可选，指定时须为等间隔递增秒数。最大滞后按样本数计，至少留 3 行。核对正滞后配对 x(t) 与 y(t+lag)，删除缺失时保留原始间隔 |
| `correlation_matrix` | `{"columns":["x1","x2","x3"],"coefficient":"spearman","correction":"holm"}` | 系数可选上述三种，默认 pearson。校正支持 fdr_bh、holm、bonferroni、none，默认 fdr_bh。核对各变量对有效数、无效对掩码和不重复的校正范围 |

## 3. 参数检验 · parametric

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `student_t`、`welch_t` | `{"value":"score","group":"arm","levels":["B","A"]}` | 独立双侧比较。分别对照等方差与不等方差 t 检验，核对 Welch 自由度。两者随附的 d 都基于合并标准差 |
| `paired_t` | `{"value":"score","group":"visit","subject":"id","levels":["post","pre"]}` | 两条件完整配对，差值有变异。打乱行序后核对差值单样本 t 检验、区间及 dz |
| `anova` | `{"value":"score","group":"arm"}` | 单因素独立组。对照 SciPy f_oneway 及 η²，检查所有组内均无变异的拒绝路径 |
| `factorial_anova` | `{"value":"score","factors":["arm","site"]}` | 至少两个分类因素，需完整组合与残差自由度。对照 statsmodels 完整交互模型的 II 型平方和、偏 η² 及原始 p 值 |
| `rm_anova` | `{"value":"score","within":"visit","subject":"id"}` | 一个被试内因素，至少两个完整被试。核对组内误差项、原始 p 值及多于两个水平时的 Greenhouse–Geisser 校正 |
| `mixed_anova` | `{"value":"score","within":"visit","between":"arm","subject":"id"}` | 每人只属一组，每组至少两名完整被试。核对组间、组内、交互及各自的误差项，另查不平衡样本 |

## 4. 秩检验 · rank

这些方法均可指定 `levels`，若传 `paired` 须符合方法设计。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `mann_whitney` | `{"value":"score","group":"arm","levels":["A","B"]}` | 两独立组。核对双侧 U 和秩二列相关方向。无并列秩、较小组至多 8 且总数至多 200 时走精确分支 |
| `wilcoxon` | `{"value":"score","group":"visit","levels":["post","pre"],"subject":"id"}` | 去除零差值后至少两对，核对正负秩和及有效对数。至多 50 对用中秩精确符号翻转，更多时用正态近似 |
| `kruskal` | `{"value":"score","group":"arm"}` | 独立组。对照 SciPy kruskal，检查并列秩、小组样本不足 5 的近似提示 |
| `friedman` | `{"value":"score","group":"visit","subject":"id"}` | 至少三个条件、两名完整被试。对照 SciPy friedmanchisquare 和 Kendall W，核对全体被试条件内无差异时的拒绝路径 |

## 5. 置换与趋势 · permutation

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `permutation` | `{"value":"score","group":"visit","paired":true,"subject":"id","levels":["post","pre"],"n_permutations":9999,"seed":42}` | 两水平均值差，配对按差值符号翻转，独立组按标签置换。核对小样本全枚举与固定种子的抽样分支 |
| `trend` | `{"value":"mdf","time":"sec","n_permutations":9999}` | 单条序列，至少 3 个不同的数值时间点。核对线性斜率及双侧置换 p 值。自相关或重叠窗口会破坏可交换性 |

两者的置换预算为 1 至 1000000，默认 9999。可全枚举时使用尾部计数占比，否则采用抽样计数分子、分母各加一的估计。

## 6. 列联表、估计与多重比较 · inference

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `chi_square`、`fisher` | `{"x":"arm","y":"response"}` | 每人一条分类观测。前者核对不做连续性校正的 Pearson 卡方、期望频数及 Cramér V。后者限 2×2，核对双侧精确 p 值、类别顺序与零格的比值比处理 |
| `effect_size` | `{"value":"score","group":"arm","levels":["B","A"]}` | 两水平，独立组按合并标准差计算 d，配对需指定被试和配对关系，按差值标准差计算 dz。核对非中心 t 反演区间 |
| `bootstrap` | `{"value":"score","group":"visit","subject":"id","paired":true,"n_resamples":5000,"seed":42}` | 两水平均值差百分位区间。配对整对重采样，独立组分别重采样。次数 100 至 1000000，核对固定种子和区间端点 |
| `tukey`、`games_howell` | `{"value":"score","group":"arm","levels":["A","B","C"]}` | 独立组两两比较。分别核对 Tukey–Kramer 合并方差和 Games–Howell 逐对自由度、学生化极差校正 p 值及同时区间。后者要求各组有变异 |
| `dunn` | `{"value":"score","group":"arm","correction":"holm"}` | 独立组秩事后比较。核对合并排名、并列秩修正、比较对数和校正 p 值，默认 Holm |
| `p_adjust` | `{"value":"p_raw","correction":"fdr_bh"}` | 一列完整的 0 至 1 原始 p 值为一个校正族。默认 fdr_bh，可选下行三个编号，Dunn 也支持这三种校正 |
| `bonferroni`、`holm`、`fdr_bh` | `{"value":"p_raw"}` | 各自固定校正法。对照 statsmodels multipletests，核对排序恢复、相同 p 值、0 和 1 的处理 |

## 7. 回归与协方差分析 · regression

本组依赖 statsmodels。前三种方法均可在 `categorical` 中列出分类预测变量，在 `references` 中指定其参照水平。核对截距、编码、完整观测数及设计矩阵的秩。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `linear_regression` | `{"value":"score","predictors":["age","arm"],"categorical":["arm"],"references":{"arm":"A"}}` | 独立样本线性模型。对照 OLS 系数、标准误、R² 和残差自由度，检查共线性 |
| `logistic_regression` | `{"value":"response","predictors":["age","dose"],"positive":"yes"}` | 两分类，非 0/1 编码需明确正类。对照 Logit 系数与指数化的比值比及区间，核查完全或准完全分离 |
| `mixed_model` | `{"value":"score","predictors":["day"],"subject":"id","reml":true}` | 至少三名被试且有重复观测，限随机截距。核对 REML 或 ML 估计、随机截距方差、残差方差和固定效应 Wald 近似 |
| `ancova` | `{"value":"score","group":"arm","covariates":["baseline"],"references":{"arm":"A"}}` | 单一组间因素加连续协变量，假设共同斜率。核对组别联合检验及在完整样本协变量均值处的调整均值 |

## 8. 广义线性与聚类模型 · generalized

本组依赖 statsmodels。预测变量均需事先编码为数值。高斯、二项和 Poisson 分别用恒等、logit 和对数链接。二项响应限定 0/1，Poisson 响应必须为非负整数。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `glm` | `{"value":"score","predictors":["age","dose"],"family":"gaussian"}` | 独立样本，支持 gaussian、binomial、poisson。核对高斯情形与 OLS 点估计的一致性，检查分离和不收敛处理 |
| `gee` | `{"value":"count","predictors":["dose"],"subject":"id","family":"poisson","correlation":"exchangeable","time":"day"}` | 同样支持三族。需重复观测且独立聚类数大于含截距的模型列数。可选 independence，时间列在被试内不可重复。核对稳健标准误与工作相关结构 |
| `glmm` | `{"value":"hit","predictors":["dose"],"subject":"id","family":"binomial"}` | 仅 binomial 或 poisson，被试随机截距。核对均值场变分贝叶斯的固定效应、后验标准差及近似可信区间，不能将其解读为 Wald 检验 |

## 9. 测量与一致性 · measurement

本组使用每人一行的宽表，至少两条完整观测。重复测量及 Bland–Altman 需要可比量纲，声明单位时各列须一致。ICC、SEM 和 MDC 的 `unit` 指单次测量或多次平均，与 `design.unit` 的观测层级分开填写。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `icc` | `{"columns":["r1","r2"],"model":"two_way_random","definition":"absolute","unit":"single"}` | 还可选 two_way_mixed 或 one_way，单因素仅支持 absolute。双因素可选 consistency。核对方差分解、单次与 average 以及负 ICC 提示 |
| `sem` | `{"columns":["r1","r2"],"reliability":0.85}` | 这里指测量标准误。可按 ICC 模型估计，或给定 0 至 1 的外部信度。后者不能再传 model 或 definition。核对参照标准差乘以 √(1−信度)，single 取首列，average 取行均值 |
| `mdc` | `{"columns":["r1","r2"],"confidence":0.95}` | 同 SEM 的来源选择。核对双侧正态分位数乘以 √2 和 SEM，假设两次误差相互独立且同方差 |
| `cronbach_alpha` | `{"columns":["q1","q2","q3"]}` | 原始题项需预先完成反向计分。核对题项方差、总分方差及总分恒定时的处理 |
| `kappa` | `{"x":"r1","y":"r2","weights":"quadratic","levels":[0,1,2]}` | 两名评定者，默认 none。linear 或 quadratic 需给出覆盖所有类别的有序水平。核对原始一致率与机会校正 |
| `bland_altman` | `{"x":"device1","y":"device2","coverage":0.95}` | 核对 x−y 的偏倚及正态近似一致性界限，查看差值是否随幅度变化。界限反映个体差值范围 |
| `roc` | `{"label":"truth","score":"prob","positive":1,"threshold":0.5}` | 两个实际类别，分数达到阈值判为阳性。核对并列分数整体入列、梯形 AUC、灵敏度和特异度。省略阈值仍可获得完整曲线 |

## 10. 功效与样本量 · design

本组可省略数据源，依赖 statsmodels。效应量应预先给定正幅度。t 检验可选 `two-sided`、`larger` 或 `smaller`，方向由 `alternative` 指定。单因素 ANOVA 使用上尾 F 检验。结果未含脱落调整。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `power` | `{"test":"two_sample_t","effect_size":0.5,"n":40,"ratio":1.5}` | 核对独立等方差 t 的第一组人数 n，第二组按 n×ratio 向上取整。两组均须至少两人 |
| `sample_size` | `{"test":"paired_t","effect_size":0.4,"power":0.8,"alpha":0.05}` | 目标功效高于 alpha 且低于 1。核对完整配对数、回代功效及前一可行人数能否达到目标 |

两种方法都支持 `one_sample_t`、`paired_t`、`two_sample_t`、`anova`，效应量依次对应 d、dz、d、f。ANOVA 需另传 `groups`，按等人数规划，给定总样本数时需能均分且每组至少两人。可对照 TTestPower、TTestIndPower 和 FTestAnovaPower。

## 11. 生存、潜变量与多变量模型 · advanced

本组按独立观测估计。除分组列与被试编号外，分析列应为实数。检查有效样本数、排除数、估计可识别性和收敛状态。

| 方法 | params 示例 | 适用边界与待验收参考 |
| --- | --- | --- |
| `kaplan_meier` | `{"duration":"days","event":"event","group":"arm"}` | lifelines，时间非负，1 表示事件、0 表示右删失，分组可选。核对风险集、同一时点删失与事件、未达到中位生存时间时的空值 |
| `cox` | `{"duration":"days","event":"event","predictors":["age","dose"]}` | lifelines，事件数须大于预测变量数。核对系数、风险比及区间，单独检查比例风险假设和共线性 |
| `efa` | `{"columns":["q1","q2","q3","q4","q5","q6"],"factors":2}` | scikit-learn，至少三个指标，因子数需满足协方差参数可识别条件。标准化后多因子用 varimax。对齐因子顺序和符号后核对载荷及独特方差 |
| `cfa` | `{"factors":{"motor":["q1","q2","q3","q4"]}}` | semopy，每个潜变量至少三个专属指标。核对固定载荷、自由参数、自由度及信息矩阵。恰好识别模型不能依据整体拟合检验判断结构 |
| `mediation` | `{"x":"dose","y":"score","mediator":"change","covariates":["age"],"n_bootstrap":2000,"seed":42}` | 线性路径模型，重采样 100 至 100000 次，至少 95% 有效。核对间接效应 a×b、总效应与直接效应之差及百分位区间。因果解释另需研究设计支持 |
| `moderation` | `{"x":"dose","y":"score","moderator":"age","covariates":["baseline"]}` | 线性调节，核对均值中心化后的两个主效应、交互项及标准误，主效应以另一变量的样本均值为参照 |
| `manova` | `{"outcomes":["y1","y2"],"group":"arm"}` | statsmodels，单因素，至少两个结局、两组且每组至少两条独立观测。核对组间多元统计量和自由度，检查组内协方差及残差秩 |
| `cca` | `{"x_columns":["x1","x2"],"y_columns":["y1","y2"],"components":1}` | 样本数大于两侧总列数，两侧合并后需满秩。成分数不超过较少一侧的列数。核对标准化后 QR/SVD 典型相关和权重，只报告样本内结果 |

## 后续验收记录

每次验收应记录方法编号、输入列及单位、被试与行数、比较方向、预览参数、软件版本、参考实现、数值容差和实测差异。固定种子仅用于同一实现的复现。对重采样方法，跨实现核对应统一重采样索引或明确随机误差范围。对包含多项方法的请求，分别检查每项状态、警告与错误，确认总体状态区分 `complete`、`partial` 和 `failed`。
