# 显式网络、因果和专用统计分析

以下是 BioSignal 的信号路由。只有明确选择方法后，规划器才会添加所需的分段、带通或特征步骤。参数示例为传入单个方法的 JSON 对象。支持 EEG、EMG 和 ECG，通道名按原始顺序区分大小写。所有有向矩阵均以行为目标、列为来源。

| 方法 | 终端能力和输出 | 参数示例 | 适用范围及限制 |
| --- | --- | --- | --- |
| `trial_correlation` | `stats.correlation.stats` | `{"method":"spearman","x":"C3_rms","y":"C4_rms","independent_trials":true}` | 逐记录从不重叠事件窗提取时域特征。仅在试次独立假设成立时选择，至少三个完整试次。可选择皮尔逊相关（`pearson`）或斯皮尔曼秩相关（`spearman`）。跨人、跨运行或已提取特征用独立统计包。 |
| `psi` | `feature.directed_connectivity.causal` | `{"channels":["C3","C4"],"freq_band":[8,20],"window_s":4}` | 相邻互谱乘积虚部之和，未做相干归一化。Welch 频段至少覆盖三个频点。 |
| `pdc` | `feature.directed_connectivity.causal` | `{"maxlag":3}` | VAR 频域系数矩阵模的均值，未按列归一化。 |
| `dtf` | `feature.directed_connectivity.causal` | `{"maxlag":5}` | VAR 传递矩阵模的均值，未按行归一化。 |
| `spectral_granger` | `feature.directed_connectivity.causal` | `{"maxlag":4,"window_s":6}` | VAR 传递矩阵模平方的均值，作为探索性方向指标，未计算频域格兰杰因果的对数比。 |
| `transfer_entropy` | `causal.transfer_entropy.causal` | `{"bins":6,"history":1,"channels":["C3","C4"]}` | 分箱估计，逐窗平均，历史末点与预测点相隔两采样点。短序列和过多分箱可能偏差很大。 |
| `pcmci` | `causal.discovery.causal` | `{"maxlag":3,"alpha":0.05}` | 简化偏相关筛选，选最大绝对偏相关后使用未经多重校正的近似 p 值。 |
| `dynotears` | `causal.discovery.causal` | `{"maxlag":2}` | 滞后岭回归和行归一化，未进行无环约束优化。近似 p 值仅供探索。 |
| `imag_coherence` | `feature.connectivity.connectivity` | `{"band":[8,13]}` | 带通后按窗求解析信号交叉项虚部绝对值与交叉项模之比的均值，为时域代理量。 |
| `graph_metrics` | `feature.graph_metrics.features` | `{"method":"wpli","band":[8,13],"density":0.3,"n_random":20}` | 至少三通道。逐窗连接矩阵平均后按阈值 `threshold` 或密度 `density` 二值化，二者互斥。默认按边权中位数。并列边权可改变实际密度。 |
| `connectivity_test` | `stats.connectivity_test.connectivity` | `{"method":"plv","band":[8,13],"n_permutations":999,"seed":42}` | 用 `feature.surrogate_observed` 和底层相位随机化过程共用同一估计函数，跨全部分段汇总。逐边 p 值未校正。 |
| `cluster_permutation` | `stats.cluster_permutation.stats` | `{"metric":"rms","tmin":0,"tmax":0.5,"threshold":1.5,"adjacency":[[0,1],[1,2]],"n_permutations":999,"seed":42}` | `epoch.events` 后由 `feature.event_channel_summary` 提取每试次每通道同一指标（默认均方根 `rms`，可选均值 `mean`）。两组各至少两个可交换试次。 |

## 公共限制

- 除簇置换和试次相关外，使用 `epoch.fixed` 连续、不重叠的完整窗，默认 `window_s=2` 秒，舍弃不完整尾窗。PCMCI 和 DYNOTEARS 按顺序拼接完整窗。仅有向分析可给出 `channels` 子集，默认全部，至少两通道。PDC、DTF 和频域格兰杰因果在固定归一化频率网格上计算，不接受频段选项。方向量不能证明因果关系。
- 连接检验、图指标默认用 wPLI，支持 `method` 取 `wpli`、`plv` 或 `coherence`，图指标另支持 `imag_coherence`。相位类方法先按指定 `band` 带通。相干性采用 Welch 估计，图指标要求每窗至少 768 点，连接检验要求所有完整窗合计至少 384 点。默认连接频段为 EEG/ECG 8–13 Hz、EMG 20–45 Hz，需处于上游预处理通带内。图指标返回二值图的平均度、聚类系数、路径长度、全局效率、小世界系数和边数。极端阈值、断连图及极少节点可能使部分指标无意义。
- 簇置换按组均值差的绝对值成簇，簇质量为绝对差之和。邻接表为从零开始的无向通道索引对，省略时按通道排列形成一维链，请优先按真实布置指定。阈值与指标同单位，默认取观察组差的标准差，仅供探索。正式推断请预先指定阈值。试次须独立且在零假设下标签可交换，不能将同一被试的试次当作独立被试。可选 `label_map`、`baseline` 和 `reject_uv` 透传给事件分段，使用幅度剔除阈值时原始单位须为 uV。
