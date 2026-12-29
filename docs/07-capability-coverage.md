# 能力覆盖清单

## 1. 口径与范围

下表保留编制时 `biosig/capabilities/*.py` 的 81 项登记口径。当前开发版还通过 `biosig/method_routes/`、`biosig/stats_bridge/routes/` 注册输入适配器，并动态注册 fNIRS 专项。当前能力及导出限制以 `biosig catalog --routes` 为准，见[信号专项入口](19-method-routes.md)。独立统计方法另见[统计方法表](../packages/bsstats/METHODS.md)。

| 项目 | 数量/结果 |
|---|---|
| 注册能力 | 81 |
| 清单能力条目 | 81 |
| 能力实现文件（含至少一个能力） | 25 |
| 支持文件（不注册能力） | 2 |
| 能力文件总数 | 27 |
| 无对应文件的能力 | 0 |
| 文件路径不存在的能力 | 0 |
| 未被能力清单覆盖的能力文件 | 0 |

## 2. 文件职责索引

每一行是一个实现文件；“能力数”是该文件注册的能力数量，合计应为 81。

| 实现文件 | 能力数 | 该文件承担的能力说明 |
|---|---:|---|
| `biosig/capabilities/advanced_artifact.py` | 2 | ASR 与 ICLabel 风格伪迹子空间/成分处理 |
| `biosig/capabilities/artifact.py` | 2 | ICA 与参考回归伪迹去除 |
| `biosig/capabilities/causal.py` | 2 | Granger 因果与转移熵 |
| `biosig/capabilities/causal_advanced.py` | 1 | PCMCI/DYNOTEARS-lite 因果发现 |
| `biosig/capabilities/clinical.py` | 2 | 睡眠分期与发作检测规则基线 |
| `biosig/capabilities/compliance.py` | 1 | COBIDAS/TRIPOD 合规清单 |
| `biosig/capabilities/dl.py` | 1 | MLP 训练与评估 |
| `biosig/capabilities/emg_ecg_advanced.py` | 5 | EMG onset/MVC/HD-EMG 与 ECG 边界/AAMI 评价 |
| `biosig/capabilities/epoching.py` | 4 | 事件/固定分段、基线校正与拒绝 |
| `biosig/capabilities/explain_ml.py` | 3 | 置换归因、外部验证与校准图 |
| `biosig/capabilities/features.py` | 8 | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 |
| `biosig/capabilities/features_extra.py` | 1 | ERP 成分检测与 Woody 对齐 |
| `biosig/capabilities/filtering.py` | 3 | 带通、带阻与工频陷波 |
| `biosig/capabilities/fusion_dl.py` | 5 | 多模态融合、数据增强、域适应、自监督与 1D CNN |
| `biosig/capabilities/ml.py` | 1 | 交叉验证分类/回归与 cohort 聚合建模 |
| `biosig/capabilities/network_advanced.py` | 4 | 有向连接、图指标、cluster permutation 与连接显著性 |
| `biosig/capabilities/preprocess.py` | 4 | 去趋势、重参考、重采样与单位换算 |
| `biosig/capabilities/qc.py` | 1 | 信号质量评估（强制首步） |
| `biosig/capabilities/reduction.py` | 2 | PCA/LDA 降维 |
| `biosig/capabilities/report.py` | 2 | 结果汇总与 Markdown/HTML 报告导出 |
| `biosig/capabilities/spatial_advanced.py` | 5 | 坏道插值、REST、CSD、源成像与 CSP/FBCSP/Riemannian |
| `biosig/capabilities/spectral_advanced.py` | 2 | 频谱参数化（FOOOF）与微状态 |
| `biosig/capabilities/stats.py` | 4 | 相关、描述统计、置换检验与趋势检验 |
| `biosig/capabilities/timefreq.py` | 5 | Welch/STFT/CWT/ERSP/Hilbert |
| `biosig/capabilities/viz.py` | 11 | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 |
| **合计** | **81** | 25 个能力文件 |

## 3. 能力 → 实现文件映射

每一行是一个唯一能力；“文件职责”与表 2 一致，可直接回查。

| # | 能力 ID | 能力说明 | 实现文件 | 文件职责 | 实现类 |
|---:|---|---|---|---|---|
| 1 | `artifact.asr` | 基于校准协方差的子空间重建，抑制瞬态/大幅伪迹；适合连续 EEG。 | `biosig/capabilities/advanced_artifact.py` | ASR 与 ICLabel 风格伪迹子空间/成分处理 | `ASR` |
| 2 | `artifact.ica` | FastICA 分解，按峰度与参考导联相关筛选伪迹成分并重构。 | `biosig/capabilities/artifact.py` | ICA 与参考回归伪迹去除 | `ICAArtifactRemoval` |
| 3 | `artifact.iclabel` | FastICA 后按频谱/峭度/参考相关给出 brain/eye/muscle/heart/noise 概率并剔除高置信伪迹。 | `biosig/capabilities/advanced_artifact.py` | ASR 与 ICLabel 风格伪迹子空间/成分处理 | `ICLabelHeuristic` |
| 4 | `artifact.regression` | 用 EOG/ECG 等参考导联回归并扣除伪迹成分；无参考时保守地仅去均值。 | `biosig/capabilities/artifact.py` | ICA 与参考回归伪迹去除 | `ReferenceRegression` |
| 5 | `bundle.collect` | 把多个终端结果端口收集为一个 bundle，供报告导出使用。 | `biosig/capabilities/report.py` | 结果汇总与 Markdown/HTML 报告导出 | `CollectBundle` |
| 6 | `causal.discovery` | 滞后变量上的条件独立性/线性结构学习；PCMCI 用偏相关 PC 简化，DYNOTEARS 用滞后线性结构近似。 | `biosig/capabilities/causal_advanced.py` | PCMCI/DYNOTEARS-lite 因果发现 | `CausalDiscovery` |
| 7 | `causal.granger` | 双变量 VAR 的 F 检验；矩阵方向为 target x source，并给出解析 p 值。 | `biosig/capabilities/causal.py` | Granger 因果与转移熵 | `GrangerCausality` |
| 8 | `causal.transfer_entropy` | 基于分箱的转移熵，捕捉非线性有向依赖；矩阵方向为 target x source。 | `biosig/capabilities/causal.py` | Granger 因果与转移熵 | `TransferEntropy` |
| 9 | `dl.augment` | 时间平移、幅值缩放、高斯噪声、通道 dropout，用于小样本训练。 | `biosig/capabilities/fusion_dl.py` | 多模态融合、数据增强、域适应、自监督与 1D CNN | `DLAugment` |
| 10 | `dl.cnn` | 纯 numpy 一维卷积 + 全局平均池化 + 线性分类，逐折训练原始 epoch。 | `biosig/capabilities/fusion_dl.py` | 多模态融合、数据增强、域适应、自监督与 1D CNN | `NumpyCNN` |
| 11 | `dl.domain_adapt` | 对源/目标特征做 CORAL 协方差对齐，减小跨受试者/设备分布漂移。 | `biosig/capabilities/fusion_dl.py` | 多模态融合、数据增强、域适应、自监督与 1D CNN | `DomainAdaptation` |
| 12 | `dl.self_supervised` | 随机遮挡时间点后做 PCA/线性重建，输出无标签表征；轻量 SSL 基线。 | `biosig/capabilities/fusion_dl.py` | 多模态融合、数据增强、域适应、自监督与 1D CNN | `SelfSupervised` |
| 13 | `dl.train_eval` | MLP 基线（sklearn 后端）；同一端口可替换为 torch/braindecode 适配器。 | `biosig/capabilities/dl.py` | MLP 训练与评估 | `DLTrainEvaluate` |
| 14 | `ecg.aami_eval` | MIT-BIH 符号映射到 AAMI N/S/V/F/Q 类，按 150 ms 匹配窗口计算 Se/PPV/FPR 与事件级指标。 | `biosig/capabilities/emg_ecg_advanced.py` | EMG onset/MVC/HD-EMG 与 ECG 边界/AAMI 评价 | `AAMIEvaluation` |
| 15 | `epoch.baseline` | 用指定时间窗的均值做逐通道基线校正。 | `biosig/capabilities/epoching.py` | 事件/固定分段、基线校正与拒绝 | `Baseline` |
| 16 | `epoch.events` | 按事件 onset 切分，支持基线校正、标签映射与峰峰值拒绝。 | `biosig/capabilities/epoching.py` | 事件/固定分段、基线校正与拒绝 | `EventEpochs` |
| 17 | `epoch.fixed` | 按固定时长/重叠滑动切分连续信号；适用于连接、时频与无事件数据。 | `biosig/capabilities/epoching.py` | 事件/固定分段、基线校正与拒绝 | `FixedEpochs` |
| 18 | `epoch.reject` | 按峰峰值阈值拒绝伪迹污染的分段。 | `biosig/capabilities/epoching.py` | 事件/固定分段、基线校正与拒绝 | `RejectEpochs` |
| 19 | `explain.attribution` | 对已保存模型做逐特征置换重要性，重复多次给出均值/标准差；用于报告解释。 | `biosig/capabilities/explain_ml.py` | 置换归因、外部验证与校准图 | `Attribution` |
| 20 | `feature.connectivity` | 在指定频段计算 wPLI / PLV / coherence / imaginary coherence 连接矩阵。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `Connectivity` |
| 21 | `feature.directed_connectivity` | PSI、PDC、DTF 或 spectral Granger；矩阵方向 target x source。 | `biosig/capabilities/network_advanced.py` | 有向连接、图指标、cluster permutation 与连接显著性 | `DirectedConnectivity` |
| 22 | `feature.ecg_delineation` | R 峰 + 导数/幅值阈值定位 QRS onset/offset、P/T 波边界，输出逐搏间期。 | `biosig/capabilities/emg_ecg_advanced.py` | EMG onset/MVC/HD-EMG 与 ECG 边界/AAMI 评价 | `ECGDelineation` |
| 23 | `feature.ecg_morphology` | 逐心搏提取 R 幅值、QRS 宽度、ST 代理、T 波幅值与相邻 RR。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `ECGMorphology` |
| 24 | `feature.emg_fatigue` | 滑窗 RMS、中值频率、均值频率与疲劳斜率；中值频率下降是疲劳的核心指标。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `EMGFatigue` |
| 25 | `feature.emg_mvc` | 按最大随意收缩（MVC）幅值归一化为 %MVC，使跨受试者/会话可比。 | `biosig/capabilities/emg_ecg_advanced.py` | EMG onset/MVC/HD-EMG 与 ECG 边界/AAMI 评价 | `EMGMVC` |
| 26 | `feature.emg_onset` | Hilbert 包络 + 基线阈值/持续条件检测每个通道的 onset 时间。 | `biosig/capabilities/emg_ecg_advanced.py` | EMG onset/MVC/HD-EMG 与 ECG 边界/AAMI 评价 | `EMGOnset` |
| 27 | `feature.erp` | 按标签平均得到 ERP、差异波与窗口均值特征。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `ERP` |
| 28 | `feature.erp_components` | 在 N1/P300 等窗口提取峰值/潜伏期/平均幅值；可选 Woody 迭代对齐。 | `biosig/capabilities/features_extra.py` | ERP 成分检测与 Woody 对齐 | `ERPComponents` |
| 29 | `feature.fooof` | 拟合 log PSD 的非周期成分（exponent/offset）与显著峰值，分离 1/f 与振荡。 | `biosig/capabilities/spectral_advanced.py` | 频谱参数化（FOOOF）与微状态 | `SpectralParameterization` |
| 30 | `feature.graph_metrics` | 阈值化连接矩阵，输出强度、聚类系数、特征路径长度、全局效率、小世界 sigma。 | `biosig/capabilities/network_advanced.py` | 有向连接、图指标、cluster permutation 与连接显著性 | `GraphMetrics` |
| 31 | `feature.hd_emg` | FastICA 分解 + 尖峰检测，估计运动单位数量与放电率；不是完整卷积核补偿。 | `biosig/capabilities/emg_ecg_advanced.py` | EMG onset/MVC/HD-EMG 与 ECG 边界/AAMI 评价 | `HDEMGDecomposition` |
| 32 | `feature.hrv` | R 峰检测、RR 校正、时域/频域 HRV 指标与非线性指标。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `HRVFeatures` |
| 33 | `feature.merge` | 按样本对齐拼接两个 FeatureSet，保留列名；标签不一致时拒绝。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `MergeFeatures` |
| 34 | `feature.microstates` | 对分段地形做归一化 KMeans，输出状态覆盖率、平均持续时间、转换率与模板。 | `biosig/capabilities/spectral_advanced.py` | 频谱参数化（FOOOF）与微状态 | `Microstates` |
| 35 | `feature.spectral` | 逐 epoch/通道计算频段绝对/相对功率、中值频率、均值频率和谱熵。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `SpectralFeatures` |
| 36 | `feature.time_domain` | 均值、标准差、RMS、偏度、峰度、峰峰值、过零率、线长、Hjorth 参数与排列熵。 | `biosig/capabilities/features.py` | 频谱/时域/连接/ERP/HRV/EMG 疲劳/ECG 形态/特征拼接 | `TimeDomainFeatures` |
| 37 | `filter.bandpass` | 零相位 Butterworth 带通；截止频率自动限制在 Nyquist 以下。 | `biosig/capabilities/filtering.py` | 带通、带阻与工频陷波 | `Bandpass` |
| 38 | `filter.bandstop` | 零相位 Butterworth 带阻，用于工频频带或已知噪声频段。 | `biosig/capabilities/filtering.py` | 带通、带阻与工频陷波 | `Bandstop` |
| 39 | `filter.notch` | IIR 陷波抑制 50/60 Hz 工频；频率接近 Nyquist 时拒绝执行。 | `biosig/capabilities/filtering.py` | 带通、带阻与工频陷波 | `Notch` |
| 40 | `fusion.multimodal` | 特征级拼接或决策级概率平均；按 sample_id 对齐，缺失则拒绝。 | `biosig/capabilities/fusion_dl.py` | 多模态融合、数据增强、域适应、自监督与 1D CNN | `MultimodalFusion` |
| 41 | `ml.external_validate` | 加载已训练模型，在独立 FeatureSet 上评估性能与校准；要求 model_path。 | `biosig/capabilities/explain_ml.py` | 置换归因、外部验证与校准图 | `ExternalValidation` |
| 42 | `ml.spatial_eval` | 在每折训练集内拟合空间滤波，评估 CSP、FBCSP 或 Riemannian 切空间分类。 | `biosig/capabilities/spatial_advanced.py` | 坏道插值、REST、CSD、源成像与 CSP/FBCSP/Riemannian | `SpatialFilterEvaluation` |
| 43 | `ml.train_eval` | 交叉验证训练分类/回归模型；标准化与 PCA 在 CV 内拟合，输出指标、混淆矩阵与特征重要性。 | `biosig/capabilities/ml.py` | 交叉验证分类/回归与 cohort 聚合建模 | `TrainEvaluate` |
| 44 | `preprocess.bad_channels` | 检测/接收坏道，用 RBF 球面样条近似或最近邻插值；保留 QC 标记。 | `biosig/capabilities/spatial_advanced.py` | 坏道插值、REST、CSD、源成像与 CSP/FBCSP/Riemannian | `BadChannelInterpolation` |
| 45 | `preprocess.csd` | 基于标准电极邻域的局部 Laplacian，提高空间分辨率并减弱参考影响。 | `biosig/capabilities/spatial_advanced.py` | 坏道插值、REST、CSD、源成像与 CSP/FBCSP/Riemannian | `CurrentSourceDensity` |
| 46 | `preprocess.detrend` | 逐通道去除线性或常数趋势。 | `biosig/capabilities/preprocess.py` | 去趋势、重参考、重采样与单位换算 | `Detrend` |
| 47 | `preprocess.reference` | 平均参考或指定通道参考；参考电极选择应与实验设计一致。 | `biosig/capabilities/preprocess.py` | 去趋势、重参考、重采样与单位换算 | `Reference` |
| 48 | `preprocess.resample` | 使用多相滤波重采样到目标采样率，自动抗混叠。 | `biosig/capabilities/preprocess.py` | 去趋势、重参考、重采样与单位换算 | `Resample` |
| 49 | `preprocess.rest` | 平均参考 + 模板 lead-field 投影，近似参考电极标准化；不是完整 REST 工具箱。 | `biosig/capabilities/spatial_advanced.py` | 坏道插值、REST、CSD、源成像与 CSP/FBCSP/Riemannian | `RESTReference` |
| 50 | `preprocess.scale` | 在 uV / mV / V 之间换算，显式记录目标单位。 | `biosig/capabilities/preprocess.py` | 去趋势、重参考、重采样与单位换算 | `Scale` |
| 51 | `qc.signal_quality` | 计算平线、饱和、工频、漂移、坏道等质量指标；是每条流的强制首步。 | `biosig/capabilities/qc.py` | 信号质量评估（强制首步） | `SignalQuality` |
| 52 | `reduce.lda` | 线性判别分析；仅在明确允许的探索模式下使用，不得在评估前对全量带标签数据拟合。 | `biosig/capabilities/reduction.py` | PCA/LDA 降维 | `LDA` |
| 53 | `reduce.pca` | 标准化后 PCA；输出变换特征与二维嵌入。仅为无监督用途，监督评估须在 CV 内拟合。 | `biosig/capabilities/reduction.py` | PCA/LDA 降维 | `PCA` |
| 54 | `report.compliance` | 从计划与结果 bundle 生成 COBIDAS MEEG 与 TRIPOD+AI 条目，缺失项显式列出。 | `biosig/capabilities/compliance.py` | COBIDAS/TRIPOD 合规清单 | `ComplianceCheck` |
| 55 | `report.export` | 生成含方法、质量、结果、统计、符号表与溯源的 Markdown + HTML 报告。 | `biosig/capabilities/report.py` | 结果汇总与 Markdown/HTML 报告导出 | `ExportReport` |
| 56 | `seizure.detect` | 滑窗线长/RMS/方差/3–15 Hz 功率相对基线 z-score，阈值+合并输出事件。 | `biosig/capabilities/clinical.py` | 睡眠分期与发作检测规则基线 | `SeizureDetection` |
| 57 | `sleep.stage` | 30 s epoch 的 delta/theta/alpha/sigma/beta、EMG RMS、EOG 活动规则打分，输出 Wake/N1/N2/N3/REM。 | `biosig/capabilities/clinical.py` | 睡眠分期与发作检测规则基线 | `SleepStaging` |
| 58 | `source.locate` | 10-20 模板 + 单球径向偶极子 lead field；最小范数或 sLORETA 逆解。 | `biosig/capabilities/spatial_advanced.py` | 坏道插值、REST、CSD、源成像与 CSP/FBCSP/Riemannian | `SourceLocalization` |
| 59 | `stats.cluster_permutation` | 对特征/时空点做阈值聚类、cluster mass 置换检验，控制多重比较。 | `biosig/capabilities/network_advanced.py` | 有向连接、图指标、cluster permutation 与连接显著性 | `ClusterPermutation` |
| 60 | `stats.connectivity_test` | 相位随机化 surrogate 检验，为连接矩阵每个 pair 输出 p 值。 | `biosig/capabilities/network_advanced.py` | 有向连接、图指标、cluster permutation 与连接显著性 | `ConnectivityTest` |
| 61 | `stats.correlation` | 两个特征列之间的 Pearson/Spearman 相关及 p 值。 | `biosig/capabilities/stats.py` | 相关、描述统计、置换检验与趋势检验 | `Correlation` |
| 62 | `stats.describe` | 对指定特征计算均值、标准差、标准误与 95% 置信区间。 | `biosig/capabilities/stats.py` | 相关、描述统计、置换检验与趋势检验 | `Describe` |
| 63 | `stats.permutation_test` | 逐特征比较组间差异，置换分布求 p 值，Benjamini-Hochberg 校正，并报告效应量。 | `biosig/capabilities/stats.py` | 相关、描述统计、置换检验与趋势检验 | `PermutationTest` |
| 64 | `stats.trend` | 对单个特征随时间的线性斜率做置换检验；用于 EMG 疲劳等单调趋势。 | `biosig/capabilities/stats.py` | 相关、描述统计、置换检验与趋势检验 | `Trend` |
| 65 | `tf.cwt` | 逐通道 Morlet 小波功率；适合瞬态与低频节律。 | `biosig/capabilities/timefreq.py` | Welch/STFT/CWT/ERSP/Hilbert | `CWT` |
| 66 | `tf.ersp` | 对分段做 Morlet 时频分析，基线归一化为 dB；跨 epoch 平均。 | `biosig/capabilities/timefreq.py` | Welch/STFT/CWT/ERSP/Hilbert | `ERSP` |
| 67 | `tf.hilbert` | 解析信号包络与瞬时相位，用于 EMG 激活起始、振幅调制分析。 | `biosig/capabilities/timefreq.py` | Welch/STFT/CWT/ERSP/Hilbert | `HilbertEnvelope` |
| 68 | `tf.stft` | 逐通道 STFT 功率谱图。 | `biosig/capabilities/timefreq.py` | Welch/STFT/CWT/ERSP/Hilbert | `STFT` |
| 69 | `tf.welch` | 连续信号逐通道 PSD 与频段功率；适用于静息态与 QC。 | `biosig/capabilities/timefreq.py` | Welch/STFT/CWT/ERSP/Hilbert | `WelchPSD` |
| 70 | `viz.calibration` | 可靠性曲线 + 预测概率直方图；需要 ModelResult.metadata.y_true。 | `biosig/capabilities/explain_ml.py` | 置换归因、外部验证与校准图 | `CalibrationPlot` |
| 71 | `viz.causal` | target x source 的因果强度热图。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `CausalPlot` |
| 72 | `viz.confusion` | 分类模型的混淆矩阵热图。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `ConfusionPlot` |
| 73 | `viz.connectivity` | 通道 x 通道连接矩阵热图。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `ConnectivityPlot` |
| 74 | `viz.fatigue` | RMS 与中值频率随时间变化。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `FatiguePlot` |
| 75 | `viz.feature_importance` | 模型特征重要性条形图。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `FeatureImportancePlot` |
| 76 | `viz.feature_scatter` | 二维特征空间散点，按标签着色。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `FeatureScatter` |
| 77 | `viz.hrv` | RR 间期序列与 HRV 功率谱。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `HRVPlot` |
| 78 | `viz.psd` | 逐通道 PSD 曲线。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `PSDPlot` |
| 79 | `viz.tfr` | 单通道时频功率热图。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `TFRPlot` |
| 80 | `viz.timeseries` | 多通道波形（带偏移）或包络/ERP 差异波。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `TimeSeriesPlot` |
| 81 | `viz.topomap` | 标准 10-20 通道的频段功率地形插值；通道位置缺失时跳过。 | `biosig/capabilities/viz.py` | PSD、时域、时频、连接、因果、疲劳、HRV、地形、混淆矩阵等图 | `Topomap` |

## 4. 支持文件（不注册能力，非 missing）

| 文件 | 能力数 | 说明 |
|---|---:|---|
| `biosig/capabilities/__init__.py` | 0 | 模块导入与能力注册聚合；不注册能力 |
| `biosig/capabilities/util.py` | 0 | BaseCapability、端口类型、有限值/标签等通用校验；不注册能力 |

说明：支持文件是注册表/基类/校验工具，不提供可调度能力，因此不进入能力映射；它们不是“无对应文件的能力”，也不是“未被清单覆盖的能力文件”。

## 5. 核对结果

| 检查 | 结果 |
|---|---|
| 能力条数 vs 清单条目数 | **81 vs 81，一致** |
| 能力名重复 | **0**（注册表以 name 唯一注册） |
| 能力无对应实现文件 | **0** |
| 实现文件路径不存在 | **0** |
| 25 个能力文件均至少覆盖 1 个能力 | **是** |
| 未被清单覆盖的能力文件 | **0** |
| 未覆盖文件（支持文件） | `__init__.py`、`util.py`，已显式列为“不注册能力” |
| missing 标注 | **无**（没有能力缺失文件；支持文件不是能力） |

## 6. 复核命令

```powershell
python -m biosig catalog
python -c "from biosig.registry import get_registry; print(len(get_registry().names()))"
```

> 本文件生成时校验：能力 81 个，能力文件 25 个，支持文件 2 个，missing 路径 0 个。
