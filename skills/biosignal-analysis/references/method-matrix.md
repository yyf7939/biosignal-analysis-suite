# 方法矩阵（Method Matrix）

本文档为快速参考；权威实现以 `biosig/intents.py`、`biosig/planner.py` 与 `biosig/capabilities/` 为准。

> **状态分级说明**：本文档严格区分 **默认（Default）**、**显式选用（Explicit / Optional）**、**实验性/脚手架（Experimental / Scaffolding）** 与 **未实现/不可用（Unavailable）**，避免将研究基线或脚手架能力误解为默认全自动流程或临床可用工具。

---

## 1. 模态默认参数（Modality Defaults）

| 项目 | EEG | EMG | ECG |
|---|---|---|---|
| 典型采样率 | 250–1000 Hz | 1000–2000 Hz | 250–1000 Hz |
| 带通滤波 | 0.5–45 Hz | 20–450 Hz | 0.5–40 Hz |
| 工频陷波 | 50/60 Hz | 50/60 Hz | 50/60 Hz |
| 参考电极 | average / mastoid | bipolar / average | N/A |
| 伪迹处理 | ICA（FastICA）/ 回归 | 高通 + 陷波 | 基线校正 + 陷波 |
| 核心特征 | 频带功率、Hjorth、熵、wPLI、Granger | RMS、中值频率（MF）、疲劳斜率 | HRV、QRS 形态学 |
| 常用统计 | 置换检验、BH FDR、聚类置换 | 趋势检验 + 置换检验 | 描述统计、趋势检验 |

---

## 2. 意图 → 方法与可用性分级（Intent → Method）

| 意图（Intent） | 选用方法 | 默认参数 | 假设条件 | 可用性分级 |
|---|---|---|---|---|
| `eeg.resting_power` | Welch PSD + 频带功率 + 地形图（topomap） | 0.5–45 Hz；5 个频段（含 alpha `[8, 13)` Hz） | 窗内平稳 | **默认** |
| `eeg.motor_imagery` | 频带/时域特征 + LogReg/MLP 交叉验证 | −0.5–1.5 s；5-fold | 具备标签与事件；试次独立同分布（i.i.d.） | **默认** |
| `eeg.erp` | 事件锁时平均 + 差异波 | −0.5–1.5 s；基线 −0.2–0 s | 存在锁时诱发响应 | **默认** |
| `eeg.connectivity` | wPLI（8–13 Hz） | 2 s 时间窗 | 已缓解容积传导影响 | **默认** |
| `eeg.causal` | Granger VAR F 检验 | C3/C4；`maxlag=5` | 线性、平稳假设（不可解释为物理因果） | **默认** |
| `eeg.time_frequency` | Morlet ERSP | 4–30 Hz；基线 dB 归一化 | 基线期有效 | **默认** |
| `emg.fatigue` | 滑窗 RMS + 中值频率（MF）+ 线性斜率 | 1 s 窗，50% 重叠 | 持续收缩阶段 | **默认** |
| `emg.activation` | Hilbert 包络 | 50 ms 平滑 | 爆发式激活模式 | **默认** |
| `emg.gesture` | 频带/时域特征 + SVM 交叉验证 | 5-fold | 具备标注手势类别 | **默认** |
| `ecg.hrv` | R 峰检测 + RR 间期校正 + 时域/频域 HRV | 4 Hz 重采样插值；LF/HF | 节律相对稳定；已剔除异常搏动 | **默认** |
| `generic.explore` | QC + 波形 + Welch PSD | — | 不做监督学习或分类声称 | **默认** |
| `ecg.arrhythmia` | HRV + 形态学 + RandomForest 交叉验证 | 5-fold | 需有标注；仅限研究基线 | **实验性 / 仅研究** |
| `ecg.morphology` | 逐搏 R/QRS/ST/T 特征提取 | −0.2–0.4 s | 仅限研究代理特征，非诊断指标 | **实验性 / 仅研究** |
| `eeg.sleep` | QC / PSD 脚手架（扩展入口） | — | 需外部睡眠分期标签与模型验证 | **实验性 / 脚手架** |
| `eeg.seizure` | QC / PSD 脚手架（扩展入口） | — | 需临床发作标注与外部验证 | **实验性 / 脚手架** |

---

## 3. 特征提取（Feature Extraction）

| 特征模块 | 输入端口 | 输出内容 | 说明与分级 |
|---|---|---|---|
| `spectral` | `Epochs` | 频带功率 / 相对功率 / 中值频率 / 谱熵 | **默认**：按 epoch 与通道计算 Welch PSD；可通过 `metadata.eeg_optional.multitaper` 显式替换为等权重 DPSS |
| `time_domain` | `Epochs` | 均值/标准差/RMS/偏度/峰度/峰峰值/ZCR/线长度/Hjorth/排列熵 | **默认**：对信号幅值尺度敏感 |
| `connectivity` | `Epochs` | wPLI / PLV / coherence / imag coherence 矩阵 | **默认**：基于窄带 Hilbert 变换 |
| `hrv` | `ECG Signal` | SDNN / RMSSD / pNN50 / LF / HF / LF-HF 比值 | **默认**：含 RR 间期校正 |
| `emg_fatigue` | `EMG Signal` | 逐窗 RMS / MF / MGF + 疲劳斜率 | **默认**：时间窗需完整覆盖肌肉收缩段 |
| `ecg_morphology` | `ECG Signal` | R 波幅值 / QRS 宽度 / ST / T / RR | **实验性**：研究特征，不作临床诊断依据 |
| `erp` | `Epochs` | 差异波 + 时间窗均值 | **默认**：要求二分类对比条件 |
| `merge` | 两个 `FeatureSet` | 拼接特征矩阵 `X` | **默认工具**：两侧样本标签必须一致 |

---

## 4. 降维（Dimensionality Reduction）

| 能力 ID | 作用位置 | 用途与泄露防护 | 可用性分级 |
|---|---|---|---|
| `reduce.pca` | 独立 DAG 节点 | **仅无监督可视化**，禁止在 CV 前用于监督特征筛选 | **默认（仅可视化）** |
| 监督 PCA | `ml.train_eval` / `dl.train_eval` 内部 | 在交叉验证折内拟合，防止数据泄露 | **默认（CV 内置）** |
| `reduce.lda` | 独立 DAG 节点 | 有监督降维，存在高泄露风险；默认永不启用 | **显式选用（高风险）** |

---

## 5. 统计检验与多重比较校正（Statistics & Multiple Comparisons）

| 方法 / 能力 | 说明 | 可用性分级 |
|---|---|---|
| `stats.permutation_test` | 逐特征组间差异检验：500 次置换、**Benjamini-Hochberg（BH）FDR** 校正、Cohen's d / $\eta^2$ | **默认** |
| `stats.trend` | 线性斜率 + 置换检验 p 值；用于 EMG 疲劳趋势检验 | **默认（EMG 疲劳）** |
| `stats.describe` | 均值 / 标准差（SD）/ 标准误（SEM）/ 95% 置信区间 | **默认** |
| `stats.correlation` | Pearson / Spearman 相关系数 | **默认** |
| `stats.max_t` | 显式配对符号翻转 max-T 检验（需通过 `metadata.eeg_optional.max_t` 配置） | **显式选用** |
| `stats.cluster_permutation` | v0.2 新增时空聚类置换检验 | **显式选用 / 按需编排** |
| `stats.connectivity_test` | v0.2 新增连接矩阵显著性检验 | **显式选用 / 按需编排** |
| **Bonferroni 校正** | **独立 Bonferroni 多重比较校正** | **未实现 / 不可用** |

> **关于 Bonferroni 的明确说明**：当前代码库与统计能力模块**尚未提供独立的 Bonferroni 多重比较校正实现**（不可用）。组间逐特征检验默认使用 Benjamini-Hochberg FDR（`stats.permutation_test`），配对多频带/对比校正可显式选用 `stats.max_t`。请勿在请求、规则或二次脚本中假设存在内置 Bonferroni 校正接口。

---

## 6. 显式可选 EEG 能力（仅限 `metadata.eeg_optional`）

以下 4 项能力**永不从自然语言目标单独自动触发**，必须在请求 `metadata.eeg_optional` 中显式声明。若缺失必需输入，将生成明确欠交付报告并以严格模式退出码 `2` 终止；配置格式畸形将在规划阶段直接报错。详见 [eeg-optional.md](eeg-optional.md)。

| 键名（Key） | 方法 | 必需字段 | 输出端口 | 说明 |
|---|---|---|---|---|
| `multitaper` | 等权重 DPSS 多锥度 PSD，**按需替换静态 Welch** | 可选 `nw`、`k`、`nperseg` | `spectral` | 沿用同一 QC/报告端口；配对频谱共享坐标轴 |
| `itpc` | Morlet ITPC + ERP + 无基线功率 | `freqs_hz` | 打包报告（bundle report） | 需事件标签；单条件仅作描述性统计；多条件需平衡样本；**不输出 p 值** |
| `dfa` | 带通滤波 → Hilbert 包络 → DFA1 | `band_hz`、`scales_s` | 打包报告（bundle report） | 按通道输出标度指数 $\alpha$ 与 $R^2$；**不输出 p 值** |
| `max_t` | 配对符号翻转 max-T 检验 | `contrast`、`bands`、`n_permutations` | `stats` | 输出实际 $t$ 值、原始 $p$、校正后 $p$、效应量与配对明细 |

---

## 7. v0.2 扩展与按需能力清单

以下能力在 `0.2.0` 中按纯 `numpy/scipy/sklearn` 参考实现或适配器接口提供，按意图或工作流按需编排（默认环境不强制安装 `mne` / `torch` / `braindecode`）：

- **真实数据读写（M0）**：`read_edf` / `write_edf`、`read_bdf` / `write_bdf`、`read_wfdb` / `write_wfdb`、`read_bids` / `write_bids`（WFDB `.atr` 为 best-effort 解析）。
- **源空间与空间预处理（显式/按需）**：`source.locate`（模板头模型源成像）、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd`。
- **伪迹、非周期频谱与微状态（显式/按需）**：`artifact.asr`、`artifact.iclabel`（ICLabel 风格分类）、`feature.fooof`、`feature.microstates`。
- **网络与因果发现（显式/按需）**：`feature.directed_connectivity`（PSI/PDC/DTF）、`feature.graph_metrics`、`causal.discovery`（PCMCI/DYNOTEARS-lite 参考实现）。
- **空间解码与深度学习（显式/按需）**：`ml.spatial_eval`（CSP/FBCSP/Riemannian）、`dl.cnn`（纯 numpy 1D CNN）、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised`。
- **EMG / ECG 扩展（按需/研究用途）**：`feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval`（**注意：当前仅提供评价接口，发布基线不包含 AAMI 标准数据库基准评测结果**）。
- **多模态融合、解释与合规（按需/默认报告导出）**：`fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance`（随 `report.export` 自动生成 COBIDAS/TRIPOD 合规清单）。
- **临床应用脚手架（实验性）**：`sleep.stage`（规则基线睡眠分期）、`seizure.detect`（发作候选检测）。

---

## 8. 模型默认选型（Model Defaults）

| 任务 | 默认模型 | 选型理由 |
|---|---|---|
| 运动想象分类（MI） | LogReg + CV 内置 PCA | 小样本线性稳健基线 |
| 手势识别（gesture） | SVM-RBF | 中等样本量非线性分类 |
| 心律失常分类（arrhythmia） | RandomForest | 混合节律与形态学特征（仅研究用途） |
| 回归（regression） | Ridge | 稳定线性基线 |
| 深度学习基线（DL） | sklearn MLP（64×32） | 无需 GPU；可通过 `deep` 可选依赖替换为 `torch` / `braindecode` |

---

## 9. 规则选择示例（Selection Rules）

- EEG 工频线噪声 $\ge 5\%$ → 强制要求陷波滤波。
- EEG 通道数 $\le 5$ → 规避 ICA，优先使用回归法去伪迹。
- EMG 疲劳分析 → 强制要求 `feature.emg_fatigue` 并固定 1 s 时间窗。
- ECG HRV 分析 → 强制要求 `feature.hrv` 并开启异位搏动剔除。
- ECG 任意流程 → 强制要求 QC 与“非临床诊断”免责声明。
- 分析目标包含“因果” → 提供 `eeg.causal` 路由提示（最终计划仍由 `MethodSelector` 决定）。
- 32 通道及以上 MI → 设置 `ml.train_eval.model=svm`（示例规则）。

---

## 10. 禁忌清单（What Not To Do）

- 禁止在没有标签或事件标注的情况下运行有监督学习。
- 禁止在交叉验证划分之前，在全量带标签数据上拟合 PCA、LDA 或特征选择。
- 禁止在仅有 2 个通道时把 ICA 当作可靠伪迹分离手段。
- 禁止将 Granger 因果或 PCMCI/DYNOTEARS-lite 输出直接解释为真实物理/生理因果机制。
- 禁止将训练集准确率（training accuracy）当作模型泛化性能报告。
- 禁止基于本工具的 ECG/EEG 输出进行临床诊断或替代执业医师判读。
- 禁止隐瞒被跳过或失败的流水线步骤。
