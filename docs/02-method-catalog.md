# 方法目录与选择矩阵

本文回答两个问题：**为什么选这个方法**，以及**默认参数和假设是什么**。  
实现入口：`biosig/intents.py`（意图）、`biosig/planner.py`（模板）、`biosig/capabilities/`（算法）。

---

## 1. 模态识别打分

对每条流：

```text
raw[EEG] = 0.45*name_eeg + 0.18*sfreq_prior(EEG)
         + 0.22*min(1, alpha_ratio/0.25)
         + 0.10*(1-min(1, high_freq_ratio/0.6))
         + 0.05*(1-min(1, qrs_score/0.8))

raw[EMG] = 0.42*name_emg + 0.15*sfreq_prior(EMG)
         + 0.25*min(1, high_freq_ratio/0.5)
         + 0.12*min(1, burstiness/1.5)
         + 0.06*min(1, spectral_flatness/0.5)

raw[ECG] = 0.50*name_ecg + 0.18*sfreq_prior(ECG)
         + 0.27*qrs_score
         + 0.05*(1-min(1, high_freq_ratio/0.5))
```

- `name_*`：通道名正则命中比例；
- `sfreq_prior`：对数采样率的高斯先验（EEG 250、EMG 1000、ECG 500）；
- `alpha_ratio`：8–13 Hz / 0.5–100 Hz；
- `high_freq_ratio`：20–0.45·fs / 0.5–100 Hz；
- `qrs_score`：5–15 Hz 峰规律性 × 心率合理性；
- `burstiness`：Hilbert 包络变异系数；
- `spectral_flatness`：谱平坦度。

softmax 温度 3.0。用户 hint 加 0.18。  
置信度 `<0.62` 或 margin `<0.12` → `needs_confirmation=true`。

**为什么不是简单规则**：单一特征容易误判（例如高工频 EEG 的 high_freq_ratio 很高，像 EMG）；组合证据 + 置信度暴露更稳。

---

## 2. 意图 → 模板矩阵

新请求默认执行[对应模态的基础清单](../skills/biosignal-analysis/references/method-matrix.md)。用户点名的专项在基础分析上追加。明确要求“只做”时保留必要质控与专项依赖。首次运行或增删方法需先确认。下面的表用于查找可选模板，模板内部的参数默认值不代表自动启用该模板。

| 意图 | 模板 | 预处理 | 分段 | 核心方法 | 统计/输出 |
|---|---|---|---|---|---|
| `eeg.basic` | `eeg_basic` | 带通、陷波、重参考与适用的 ICA | 连续 | 时域幅度、Welch 频谱与频带功率 | 波形、频谱和适用的地形图 |
| `emg.basic` | `emg_basic` | 带通与陷波 | 连续 | 包络、RMS、MAV、iEMG、MDF、MNF | 波形与功率谱 |
| `ecg.basic` | `ecg_basic` | 带通与陷波 | 逐搏 | R 峰、RR、心率、时域和频域 HRV | 波形与 HRV |
| `eeg.resting_power` | `eeg_resting_power` | 0.5–45 Hz、陷波、平均参考、ICA | 无（连续） | Welch PSD、频段功率、地形图 | PSD/地形图 |
| `eeg.motor_imagery` | `eeg_motor_imagery` | 同上 | 事件锁时 −0.5–1.5 s | 时域及频域特征，按需建模 | 依明确要求选择分类、降维、置换检验等 |
| `eeg.connectivity` | `eeg_connectivity` | 同上 | 固定 2 s | wPLI（8–13 Hz） | 连接矩阵/图 |
| `eeg.causal` | `eeg_causal` | 同上 | 固定 2 s | Granger（C3/C4，5 阶） | 因果矩阵/图 |
| `eeg.erp` | `eeg_erp` | 同上 | 事件锁时 −0.5–1.5 s | 标签平均、差异波、窗口均值 | ERP 图，置换检验需明确要求 |
| `eeg.time_frequency` | `eeg_time_frequency` | 同上 | 事件锁时 | Morlet ERSP、基线 dB | 时频图 |
| `eeg.qc` / `generic` | `eeg_qc` / `generic_explore` | 同上 | 无 | 波形、Welch PSD | 质量/PSD |
| `emg.fatigue` | `emg_fatigue` | 20–450 Hz、陷波 | 1 s 窗、50% 重叠 | RMS、中值频率、均值频率、斜率 | 疲劳图，趋势检验需明确要求 |
| `emg.activation` | `emg_activation` | 20–450 Hz、陷波 | 无 | Hilbert 包络 | 包络图 |
| `emg.gesture` | `emg_gesture` | 20–450 Hz、陷波 | 事件锁时 | 频段功率+时域特征、SVM CV | 混淆矩阵 |
| `ecg.hrv` | `ecg_hrv` | 0.5–40 Hz、陷波 | 无 | R 峰、RR 校正、时域/频域 HRV | 描述统计、RR/PSD 图 |
| `ecg.arrhythmia` | `ecg_arrhythmia` | 0.5–40 Hz、陷波 | 逐搏 | HRV + 形态特征、RF CV | 混淆矩阵 |
| `ecg.morphology` | `ecg_morphology` | 0.5–40 Hz、陷波 | 逐搏 | R 幅值、QRS 宽度、ST 代理、T 波 | 波形/特征 |
| `generic.explore` | `generic_explore` | 模态默认 | 依模态 | 见基础清单 | 波形、质控与基础指标 |

---

## 3. 模态默认参数

### 3.1 EEG

| 项 | 默认 | 理由 |
|---|---|---|
| 带通 | 0.5–45 Hz（按 Nyquist 截断） | 保留 delta–gamma 主频段，抑制漂移/高频 |
| 陷波 | 50 Hz，Q=30 | 中国工频；可按规则改为 60 |
| 参考 | 平均参考 | 减少参考电极公共成分；需与实验设计一致 |
| ICA | 通道数 ≥6；成分数 ≤ 有效秩；峰度阈值 5；最多剔除 2 个 | 眼电/肌电通常高峭度；限制剔除数防止过度清理 |
| 分段 | 事件 −0.5–1.5 s；基线 −0.2–0 s；拒绝 150 µV | 运动想象/ERP 常用窗口 |
| 频段 | delta 0.5–4，theta 4–8，alpha 8–13，beta 13–30，gamma 30–45 | 标准临床/认知频段 |
| 连接 | wPLI，8–13 Hz，2 s 窗 | 对容积传导/相位滞后更稳健 |
| 因果 | Granger，C3/C4，maxlag=5 | 250 Hz 下 20 ms 历史 |

### 3.2 EMG

| 项 | 默认 | 理由 |
|---|---|---|
| 带通 | 20–450 Hz（按 Nyquist 截断） | 保留肌电主能量，抑制运动伪迹/漂移 |
| 陷波 | 50 Hz | 工频 |
| 疲劳窗 | 1 s，50% 重叠 | 常用 RMS/中值频率窗 |
| 特征 | RMS、中值频率、均值频率 | 疲劳时中值频率下降、RMS 上升 |
| 趋势 | 线性斜率 + 置换检验 | 比“首末差值”稳健 |

### 3.3 ECG

| 项 | 默认 | 理由 |
|---|---|---|
| 带通 | 0.5–40 Hz | 保留 QRS/T 形态，抑制漂移/高频 |
| 陷波 | 50 Hz | 工频 |
| R 峰 | 5–15 Hz 带通 + `find_peaks`，距离 0.28 s | QRS 主能量 |
| RR 校正 | 剔除 <0.3× 或 >2× 中位 RR | 异位搏动会夸大 RMSSD/pNN50 |
| HRV 频段 | LF 0.04–0.15，HF 0.15–0.4 | 标准短时 HRV |
| 插值 | 4 Hz | 均匀 RR 序列，满足 Welch |
| 形态 | R 幅值、QRS 宽度、ST 代理、T 波、相邻 RR | 研究用形态代理 |

---

## 4. 方法卡片

### 4.1 预处理

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| 重采样 | 多模态对齐/降算力 | 抗混叠；升采样不增加信息 |
| 平均参考 | EEG 常规 | 参考选择影响连接/因果；需与实验一致 |
| 指定通道参考 | 有乳突/鼻尖参考 | 参考通道质量差会污染全部通道 |
| 去趋势 | 漂移明显 | 可能移除慢波成分 |
| 单位换算 | 设备单位不一致 | 只做显式换算，不隐式改单位 |

### 4.2 滤波

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| Butterworth 带通 | 常规 | 零相位 `sosfiltfilt`；短信号边缘效应 |
| IIR 陷波 | 工频 | Q 越高陷波越窄；频率接近 Nyquist 拒绝 |
| 带阻 | 已知噪声带 | 同带通 |

### 4.3 伪迹

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| FastICA | EEG ≥6 通道 | 伪迹独立、非高斯；秩亏/低通道不稳定 |
| 参考回归 | 有 EOG/ECG 参考或低通道 | 只去线性相关成分 |
| （扩展）ASR | 大幅瞬态 | 需额外依赖/参数 |
| （扩展）ICLabel | 自动成分分类 | 需预训练模型 |

### 4.4 分段

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| 固定窗 | 连接/时频/无事件 | 可能截断事件；窗长影响低频分辨率 |
| 事件锁时 | ERP/分类 | 需要事件；越界事件丢弃 |
| 基线校正 | 事件相关 | 基线窗必须在 epoch 内 |
| 峰峰值拒绝 | 去伪迹 | 阈值过严会丢 Trial |

### 4.5 特征

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| 频段功率 | EEG/EMG | 窗长/频段选择影响结果 |
| 相对功率 | 跨通道可比 | 分母频段需固定 |
| 中值/均值频率 | EMG 疲劳 | 需要持续收缩段 |
| Hjorth | 时域复杂度 | 对幅值敏感（已标准化时） |
| 排列熵 | 复杂度 | 参数 order 影响值 |
| wPLI | 功能连接 | 对容积传导稳健；参考影响 |
| PLV | 相位同步 | 易受容积传导影响 |
| coherence | 频域连接 | 受窗长/重叠影响 |
| HRV 时域/频域 | 自主神经 | 需要足够长/稳定节律 |
| ECG 形态 | 研究 | 不是临床诊断指标 |

### 4.6 降维

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| PCA（DAG 中） | 无监督可视化 | 不用于监督评估 |
| PCA（CV Pipeline 内） | 监督模型降维 | 每折拟合，防泄漏 |
| LDA | 显式探索 | 用了标签，全量拟合会泄漏；默认不用 |

### 4.7 时频

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| Welch | 静息 PSD | 时间平均，非平稳信号需 TFR |
| STFT | 瞬态/频带变化 | 时频分辨率折中 |
| Morlet CWT | 低频/瞬态 | 计算量较大；频率越高窗越短 |
| ERSP | 事件相关 | 基线窗必须有效 |
| Hilbert | 包络/相位 | 窄带假设 |

### 4.8 因果

| 方法 | 何时用 | 假设/限制 |
|---|---|---|
| Granger | 线性、平稳、预测性因果 | 不是物理因果；VAR 阶数敏感 |
| 转移熵 | 非线性有向依赖 | 分箱/样本量敏感 |

### 4.9 ML

| 模型 | 何时用 | 备注 |
|---|---|---|
| LogReg | 小样本、线性基线 | L2 + balanced |
| SVM-RBF | 非线性、中小样本 | `probability=True` 用于 AUC |
| RandomForest | 非线性、特征多 | 可给重要性 |
| LDA | 线性判别/降维 | 与 CV 一起用 |
| Ridge | 回归 | 连续目标 |

统一策略：

```text
SimpleImputer(median) → StandardScaler → [PCA] → classifier
cross_val_predict(cv=StratifiedKFold/GroupKFold)
metrics: accuracy, balanced_accuracy, f1_macro, roc_auc
```

### 4.10 DL

| 后端 | 何时用 | 备注 |
|---|---|---|
| `mlp_sklearn` | 轻量基线/无 GPU | 参考实现默认 |
| `torch` | EEGNet/DeepConvNet/自定义 | 需实现同一端口，保持 CV 契约 |
| braindecode | 原始波形端到端 | 需额外依赖 |

### 4.11 统计

| 方法 | 何时用 | 备注 |
|---|---|---|
| 置换检验 | 组间差异 | 不依赖正态；多重比较 BH |
| 趋势检验 | EMG 疲劳 | 斜率 + 置换 p |
| 描述统计 | HRV/质量 | 均值/SD/SEM/CI |
| 相关 | 两特征关系 | Pearson/Spearman |
| （扩展）cluster permutation | EEG 时空 | 需空间邻接/时间聚类 |
| （扩展）混合效应 | 重复测量/多受试者 | 需 statsmodels |

---

## 5. 规则如何影响方法选择

示例：

```yaml
# 工频高 → 强制陷波
when:
  modality: EEG
  quality.line_noise_ratio_gte: 0.05
then:
  - effect: require_step
    capability: filter.notch
  - effect: set_param
    capability: filter.notch
    params: {freq: 50.0, q: 30.0}
```

```yaml
# 低通道 → 回避 ICA
when:
  modality: EEG
  n_channels_lte: 5
then:
  - effect: avoid_capability
    capability: artifact.ica
  - effect: prefer_capability
    stage: artifact
    capability: artifact.regression
```

```yaml
# 32 通道运动想象 → SVM
when:
  modality: EEG
  intent: eeg.motor_imagery
  n_channels_gte: 32
  sfreq_gte: 200
then:
  - effect: set_param
    capability: ml.train_eval
    params: {model: svm}
```

规则只影响选择上下文；模板、端口、QC、DAG 校验仍由 selector 负责。

---

## 6. 泄漏与偏差政策

| 风险 | 政策 |
|---|---|
| 监督降维泄漏 | PCA/LDA/特征选择必须在 CV Pipeline 内；DAG 中的 `reduce.pca` 仅无监督可视化 |
| 受试者泄漏 | `FeatureSet.groups` 存在时用 `GroupKFold`；报告注明 |
| 类别不平衡 | `class_weight="balanced"`；报告 balanced accuracy/F1 |
| 多重比较 | 默认 BH FDR；报告原始 p 与校正 p |
| 选择偏差 | 报告所有尝试的模型/参数；不隐藏失败分支 |
| 数据泄漏 | 预处理参数（滤波/参考）可在全量数据上估计；任何使用标签的变换必须在 CV 内 |
| 过拟合 | 小样本优先线性模型；DL 仅作基线；报告 CV 而非训练集指标 |

---

## 7. 选择解释与拒绝替代

每个步骤的 `reason` 字段写入计划，最终进入报告“方法与流程”表。  
规则 trace 记录：

- 哪些规则被应用/跳过/冲突；
- 规则影响的 capability 和参数；
- 是否需要人工复核。

被拒绝的替代方案应在设计/报告中说明，例如：

- 不用 ICA：通道数不足/规则回避；
- 不用 CSP：样本不足/标签不足，改用频段功率+时域特征；
- 不用 DL：样本不足/torch 未安装；
- 不用 Granger：通道不足/序列过短/非平稳。

---

## 8. 按任务选用的分析方法

| 方法组 | 能力 ID | 关键参数/假设 | 适用 |
|---|---|---|---|
| 源成像 | `source.locate` | `method=minnorm/sloreta`, `n_sources`, `regularization` | 模板头模型；非临床定位 |
| 睡眠分期 | `sleep.stage` | `epoch_s=30` | Wake/N1/N2/N3/REM 规则基线 |
| 发作检测 | `seizure.detect` | `window_s/step_s/threshold_z/min_duration_s` | 连续 EEG 事件候选 |
| CSP/FBCSP/Riemannian | `ml.spatial_eval` | `method`, `n_components`, `cv` | MI/二分类，CV 内拟合 |
| 原始波形 CNN | `dl.cnn` | `n_times/n_filters/kernel/epochs/cv` | 小样本基线 |
| ASR/ICLabel | `artifact.asr` `.iclabel` | `cutoff/calibration_s`；`threshold/max_remove` | 连续 EEG 伪迹 |
| 坏道/REST/CSD | `preprocess.bad_channels` `.rest` `.csd` | `method/neighbors/n_sources` | 空间预处理 |
| FOOOF | `feature.fooof` | `freq_range/peak_threshold` | 频谱 1/f 与峰值 |
| 微状态 | `feature.microstates` | `n_states/n_init` | 静息态 |
| Cluster permutation | `stats.cluster_permutation` | `adjacency/threshold/n_permutations` | 时空/连接统计 |
| 有向连接 | `feature.directed_connectivity` | `psi/pdc/dtf/spectral_granger` | 方向性 |
| 图指标 | `feature.graph_metrics` | `threshold/density/n_random` | 网络拓扑 |
| PCMCI/DYNOTEARS | `causal.discovery` | `method/maxlag/alpha` | 非线性/高维 |
| EMG onset/MVC/HD | `feature.emg_onset` `.emg_mvc` `.hd_emg` | 阈值/MVC/ICA | sEMG/HD-EMG |
| ECG delineation | `feature.ecg_delineation` | `qrs_half_window_s/p_window/t_window` | P/QRS/T |
| AAMI | `ecg.aami_eval` | `match_window_ms` | MIT-BIH/AAMI |
| 多模态融合 | `fusion.multimodal` | `mode=features/late` | 跨模态 |
| DL 鲁棒性 | `dl.augment` `.domain_adapt` `.self_supervised` | 增强/CORAL/掩码 | 小样本/域漂移 |
| ERP 成分 | `feature.erp_components` | `components/woody` | N1/P300 |
| 外部验证 | `ml.external_validate` | `model_path` | 跨数据集 |
| 归因/校准 | `explain.attribution` `.viz.calibration` | permutation/Brier/ECE | 解释 |
| 合规 | `report.compliance` | `framework=cobidas/tripod` | 报告 |

### 8.1 标准/规范

- BIDS-EEG/EDF/BDF/WFDB：M0，见 `docs/05-real-data-and-compliance.md`；
- COBIDAS MEEG：M17，10 项检查表；
- TRIPOD+AI：M17，13 项检查表；
- AAMI EC57/MIT-BIH：`ecg.aami_eval`，150 ms 匹配窗口；
- 可解释性：`explain.attribution` + `viz.calibration` + 报告第 6 节。

## 9. 后续方法扩展（未实现）

1. braindecode EEGNet/DeepConvNet/Conformer；
2. 完整 PCMCI+ / DYNOTEARS / 条件 Granger；
3. ICLabel 官方模型 / ASR 生产参数；
4. 个体 MRI 源成像/beamforming；
5. BIDS/EDF+ 注释写入、WFDB 完整 `.atr` 兼容；
6. TRIPOD/COBIDAS 的亚组/公平性与外部验证自动化。