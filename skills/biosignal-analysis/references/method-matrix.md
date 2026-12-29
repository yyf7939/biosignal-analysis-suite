# 方法矩阵

本文档为快速参考；权威实现以 `biosig/intents.py`、`biosig/planner.py` 与 `biosig/capabilities/` 为准。

**选择规则**

1. 普通请求按模态执行第 1 节的基础分析。只有明确点名的专项才加入计划。任务名、文件名、实验标签和规则建议不能自行开启专项。
2. “分析肌肉疲劳”包含 EMG 基础分析和疲劳专项。“只做肌肉疲劳”保留专项及必要的质控与预处理。执行参数取自实际计划。
3. 每次执行前先展示清单。首次分析需要用户确认。复用时仅增删或替换方法需要重新确认。只调参数或增加记录时，告知差异且预检通过后直接执行。继续执行原有标签核对和模型信任检查。
4. 表中的“显式选用”包含可按需编排的能力。部分方法需要配置参数和合适输入。对照 `biosig plan --json` 检查是否已进入执行清单，不能仅凭能力目录宣称已启用。

---

## 1. 模态默认参数

连续波 fNIRS 采用独立的 `fnirs.basic` 光学流程，见 [方法与执行边界](../../../docs/12-fnirs-methods.md)。任务、去噪、空间、连接、比较、同步和预测的独立编号及参数见 [进阶目录](../../../docs/12-fnirs-methods.md#专项选择)。下表仅适用于电信号。

| 项目 | EEG | EMG | ECG |
|---|---|---|---|
| 典型采样率 | 250–1000 Hz | 1000–2000 Hz | 250–1000 Hz |
| 带通滤波 | 0.5–45 Hz | 20–450 Hz | 0.5–40 Hz |
| 工频陷波 | 50/60 Hz | 50/60 Hz | 50/60 Hz |
| 参考方式 | 平均参考 | 采用实际采集配置 | 采用实际采集导联 |
| 伪迹处理 | 至少 6 通道且规则允许时使用 ICA，否则回归或保守处理 | 带通与适用的陷波 | 过滤漂移、适用的陷波、RR 校正 |
| 基础项目 | 时域特征、Welch 功率谱、五频段绝对功率与相对功率，有足够电极坐标时绘制地形图 | 包络、RMS、MAV、iEMG、功率谱、MDF、MNF | R 峰、RR、心率、时域和频域 HRV |

这些是预览时的候选设置。滤波上限受实际采样率限制。记录过短、缺少有效数据或不满足通道要求时，保留可以计算的项目，在报告中说明受影响的指标。未点名的专项不展示空章节。

---

## 2. 意图 → 方法与可用性分级

| 意图 | 选用方法 | 默认参数 | 假设条件 | 可用性分级 |
|---|---|---|---|---|
| `eeg.basic` | 时域幅值、功率谱、五频段功率与适用的地形图 | 见第 1 节 | 已核对单位与电极位置 | **默认** |
| `emg.basic` | 包络、全段幅值与频率指标 | 见第 1 节 | 信号单位和采样率可用 | **默认** |
| `ecg.basic` | 心率、RR、时域和频域 HRV | 见第 1 节 | 有足够可用心搏 | **默认** |
| `eeg.resting_power` | Welch PSD + 频带功率 + 地形图 | 0.5–45 Hz；5 个频段（含 alpha `[8, 13)` Hz） | 窗内平稳 | **默认** |
| `eeg.motor_imagery` | 分段与特征提取，分类、置换检验和深度学习依明确目标选择 | 按事件时长与 `metadata.epoch` 确定 | 已有事件和标签，切分协议可行 | **显式选用** |
| `eeg.erp` | 事件锁时平均 + 差异波 | 按事件时长与 `metadata.epoch` 确定，基线 −0.2–0 s | 存在锁时诱发响应 | **显式选用** |
| `eeg.connectivity` | wPLI 等连接指标 | 2 s 时间窗 | 已核查参考方式和共同伪迹 | **显式选用** |
| `eeg.causal` | Granger VAR F 检验 | C3/C4，`maxlag=5` | 线性、平稳假设，仅解释预测关系 | **显式选用** |
| `eeg.time_frequency` | Morlet ERSP | 4–30 Hz，基线 dB 归一化 | 基线期有效 | **显式选用** |
| `emg.fatigue` | 滑窗 RMS、中值频率、线性斜率 | 1 s 窗，50% 重叠 | 持续收缩阶段 | **显式选用** |
| `emg.activation` | 激活起点检测 | 核对基线及阈值 | 爆发式激活模式 | **显式选用** |
| `emg.gesture` | 手势分类 | 核对交叉验证方案 | 具备标注手势类别 | **显式选用** |
| `ecg.hrv` | R 峰检测、RR 间期校正、时域和频域 HRV | 4 Hz 重采样插值，LF/HF | 有效 RR 序列足够长 | **基础项目** |
| `generic.explore` | 采用相应模态的基础清单 | 见第 1 节 | 不做监督学习或分类声称 | **默认** |
| `ecg.arrhythmia` | 节律与形态分别提取，分类优先用节律特征 | 5 折 | 需有标注；仅限研究基线 | **实验性 / 仅研究** |
| `ecg.morphology` | 逐搏 R/QRS/ST/T 特征提取 | −0.2–0.4 s | 仅限研究代理特征，非诊断指标 | **实验性 / 仅研究** |
| `eeg.sleep` | QC / PSD 脚手架（扩展入口） | — | 需外部睡眠分期标签与模型验证 | **实验性 / 脚手架** |
| `eeg.seizure` | QC / PSD 脚手架（扩展入口） | — | 需临床发作标注与外部验证 | **实验性 / 脚手架** |

---

## 3. 特征提取

| 特征模块 | 输入端口 | 输出内容 | 说明与分级 |
|---|---|---|---|
| `feature.eeg_basic` | 连续 EEG | 均值、标准差、RMS、峰峰值 | **默认**，逐通道统计全段幅度 |
| `tf.welch` | EEG 信号 | 静态功率谱与频带功率 | **默认**，可显式选用 `metadata.eeg_optional.multitaper` 替换 |
| `spectral` | `Epochs` | 频带功率、相对功率、中值频率、谱熵 | 按专项需要提取分段特征 |
| `time_domain` | `Epochs` | 均值、标准差、RMS、偏度、峰度、峰峰值等 | 按计划项目选择，对输入单位敏感 |
| `connectivity` | `Epochs` | wPLI、PLV、相干与虚部相干矩阵 | **显式选用**，核对实际滤波频带 |
| `hrv` | ECG 信号 | MeanNN、SDNN、RMSSD、pNN50、LF、HF、LF/HF | **默认**，含 RR 间期校正 |
| `feature.emg_basic` | EMG 信号 | RMS、MAV、iEMG、中值频率 MDF、平均频率 MNF | **默认**，按通道统计整段有效样本 |
| `emg_fatigue` | EMG 信号 | 逐窗 RMS、MDF、MNF 和疲劳斜率 | **显式选用**，核对收缩区间 |
| `ecg_morphology` | `ECG Signal` | R 波幅值 / QRS 宽度 / ST / T / RR | **实验性**：研究特征，不作临床诊断依据 |
| `erp` | `Epochs` | 差异波 + 时间窗均值 | **显式选用**，要求二分类对比条件 |
| `merge` | 两个 `FeatureSet` | 拼接特征矩阵 `X` | 按需使用，两侧样本标签必须一致 |

---

**肌电幅值口径**　MAV 为预处理后各通道样本绝对值的平均值。iEMG 为绝对值之和除以采样率，单位为幅度单位乘秒。比较不同记录时应同时核对时长。不得把重叠窗积分相加作为全段 iEMG。

## 4. 降维

| 能力 ID | 作用位置 | 用途与泄露防护 | 可用性分级 |
|---|---|---|---|
| `reduce.pca` | 独立 DAG 节点 | **仅无监督可视化**，禁止在 CV 前用于监督特征筛选 | **显式选用（仅可视化）** |
| 监督 PCA | `ml.train_eval` / `dl.train_eval` 内部 | 在交叉验证折内拟合，防止数据泄露 | **建模任务按需选用** |
| `reduce.lda` | 独立 DAG 节点 | 有监督降维，存在高泄露风险；默认永不启用 | **显式选用（高风险）** |

---

## 5. 统计检验与多重比较校正

常规请求不做统计推断或条件比较。以下参数仅在专项启用后生效。

| 方法 / 能力 | 说明 | 可用性分级 |
|---|---|---|
| `stats.permutation_test` | 逐特征组间差异检验：500 次置换、**Benjamini-Hochberg（BH）FDR** 校正、Cohen's d / $\eta^2$ | **显式选用** |
| `stats.trend` | 线性斜率 + 置换检验 p 值；用于 EMG 疲劳趋势检验 | **显式选用** |
| `stats.describe` | 均值 / 标准差（SD）/ 标准误（SEM）/ 95% 置信区间 | **按需使用** |
| `stats.correlation` | Pearson / Spearman 相关系数 | **显式选用** |
| `stats.max_t` | 显式配对符号翻转 max-T 检验（需通过 `metadata.eeg_optional.max_t` 配置） | **显式选用** |
| `stats.cluster_permutation` | 时空聚类置换检验 | **显式选用 / 按需编排** |
| `stats.connectivity_test` | 连接矩阵显著性检验 | **显式选用 / 按需编排** |
| **Bonferroni 校正** | **独立 Bonferroni 多重比较校正** | **未实现 / 不可用** |

> **关于 Bonferroni 的明确说明**：当前代码库与统计能力模块**尚未提供独立的 Bonferroni 多重比较校正实现**（不可用）。组间逐特征检验默认使用 Benjamini-Hochberg FDR（`stats.permutation_test`），配对多频带/对比校正可显式选用 `stats.max_t`。请勿在请求、规则或二次脚本中假设存在内置 Bonferroni 校正接口。

---

## 6. 显式可选 EEG 能力（仅限 `metadata.eeg_optional`）

新请求可识别明确点名的方法。使用 `metadata.eeg_optional` 传入各项参数，ITPC、DFA 和 max-T 缺少必填参数时规划失败。DPSS 可使用默认参数。配置有效但数据不足时检查交付状态。详见 [eeg-optional.md](eeg-optional.md)。

| 键名 | 方法 | 必需字段 | 输出端口 | 说明 |
|---|---|---|---|---|
| `multitaper` | 等权重 DPSS 多锥度 PSD，**按需替换静态 Welch** | 可选 `nw`、`k`、`nperseg` | `spectral` | 沿用同一 QC/报告端口；配对频谱共享坐标轴 |
| `itpc` | Morlet ITPC + ERP + 无基线功率 | `freqs_hz` | 打包报告 | 需事件标签；单条件仅作描述性统计；多条件需平衡样本；**不输出 p 值** |
| `dfa` | 带通滤波 → Hilbert 包络 → DFA1 | `band_hz`、`scales_s` | 打包报告 | 按通道输出标度指数 $\alpha$ 与 $R^2$；**不输出 p 值** |
| `max_t` | 配对符号翻转 max-T 检验 | `contrast`、`bands`、`n_permutations` | `stats` | 输出实际 $t$ 值、原始 $p$、校正后 $p$、效应量与配对明细 |

---

## 7. 按需分析能力

以下能力以纯 `numpy/scipy/sklearn` 参考实现或适配器接口提供，按意图或工作流按需编排（默认环境不强制安装 `mne` / `torch` / `braindecode`）：

- **真实数据读写（M0）**：`read_edf` / `write_edf`、`read_bdf` / `write_bdf`、`read_wfdb` / `write_wfdb`、`read_bids` / `write_bids`（WFDB `.atr` 采用尽力解析）。
- **源空间与空间预处理（显式/按需）**：`source.locate`（模板头模型源成像）、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd`。
- **伪迹、非周期频谱与微状态（显式/按需）**：`artifact.asr`、`artifact.iclabel`（ICLabel 风格分类）、`feature.fooof`、`feature.microstates`。
- **网络与因果发现（显式/按需）**：`feature.directed_connectivity`（PSI/PDC/DTF）、`feature.graph_metrics`、`causal.discovery`（PCMCI/DYNOTEARS-lite 参考实现）。
- **空间解码与深度学习（显式/按需）**：`ml.spatial_eval`（CSP、FBCSP 和黎曼方法）、`dl.cnn`（纯 numpy 1D CNN）、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised`。
- **EMG / ECG 扩展（按需/研究用途）**：`feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval`（**注意：当前仅提供评价接口，发布基线不包含 AAMI 标准数据库基准评测结果**）。
- **多模态融合、解释与合规（按需/默认报告导出）**：`fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance`（随 `report.export` 自动生成 COBIDAS/TRIPOD 合规清单）。
- **临床应用脚手架（实验性）**：`sleep.stage`（规则基线睡眠分期）、`seizure.detect`（发作候选检测）。

---

## 8. 明确要求建模后的候选模型

| 任务 | 默认模型 | 选型理由 |
|---|---|---|
| 运动想象分类（MI） | 逻辑回归 + CV 内置 PCA | 小样本线性稳健基线 |
| 手势识别 | SVM-RBF | 中等样本量非线性分类 |
| 心律失常分类 | 随机森林 | 混合节律与形态学特征（仅研究用途） |
| 回归 | Ridge | 稳定线性基线 |
| 深度学习基线（DL） | sklearn MLP（64×32） | 无需 GPU；可通过 `deep` 可选依赖替换为 `torch` / `braindecode` |

---

## 9. 规则选择示例

- EEG 工频线噪声 $\ge 5\%$ → 强制要求陷波滤波。
- EEG 通道数 $\le 5$ → 规避 ICA，优先使用回归法去伪迹。
- EMG 疲劳分析 → 强制要求 `feature.emg_fatigue` 并固定 1 s 时间窗。
- ECG HRV 分析 → 强制要求 `feature.hrv` 并开启异位搏动剔除。
- ECG 任意流程 → 强制要求 QC 与“非临床诊断”免责声明。
- “不要做因果分析”即使产生 `eeg.causal` 路由提示，也不能启动因果分析。
- 32 通道及以上 MI → 设置 `ml.train_eval.model=svm`（示例规则）。

---

## 10. 禁忌清单

- 禁止在没有标签或事件标注的情况下运行有监督学习。
- 禁止在交叉验证划分之前，在全量带标签数据上拟合 PCA、LDA 或特征选择。
- 禁止在仅有 2 个通道时把 ICA 当作可靠伪迹分离手段。
- 禁止将 Granger 因果或 PCMCI/DYNOTEARS-lite 输出直接解释为真实物理/生理因果机制。
- 禁止将训练集准确率当作模型泛化性能报告。
- 禁止基于本工具的 ECG/EEG 输出进行临床诊断或替代执业医师判读。
- 禁止隐瞒被跳过或失败的流水线步骤。
