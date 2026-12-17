# 生理信号分析 skill/agent 体系：架构设计与接口规范

版本：v0.2.0  
日期：2026-12-14  
目标运行平台：DeepSeek Harness（DSH）skill/agent  
对应实现：`biosignal-analysis-suite/`（Python 3.11+，DSH skill 入口在 `skills/biosignal-analysis/`）  
能力数量：81（原始 50 + 本轮新增/升级 31）  
测试：54（原始 12 + 新增 42）  
适用范围：EEG、EMG、ECG 的科研/工程分析；不用于临床诊断。

---

## 0. 目标、边界与设计原则

### 0.1 目标

用户只需要提供：

1. 一个或多个信号文件（`.npz/.npy/.csv`，可扩展 EDF/BDF/CNT/WFDB 适配器）；
2. 一句分析目的（中文或英文，例如“EEG 做左右手运动想象分类并检验 C3/C4 因果连接；EMG 评估疲劳；ECG 做 HRV”）；

系统就应自动完成：

```
读取 → 识别模态 → 解析意图 → 选择方法 → 编排 DAG → 执行 → 统计 → 可视化 → 报告
```

并且满足：

- 每个模块职责单一、接口明确、可单独替换；
- 每次运行可追溯到规则集版本、参数、环境、随机种子和产物；
- 自更新模块写入的规则不能绕过方法选择器，也不能无记录地改动既有流程。

### 0.2 非目标

- 不做疾病诊断，不输出治疗建议；
- 不替代人工读图/临床判读；
- 不在本版本内实现全部设备厂商格式、全部深度学习架构、全部因果发现算法；
- 不允许规则携带可执行代码或直接修改 Python 模块。

### 0.3 五条硬不变量（Hard Invariants）

| 编号 | 不变量 | 实现位置 |
|---|---|---|
| I1 | 任何计划必须包含 `qc.signal_quality`，且为每条流的首步 | `PlanBuilder._validate_protected` |
| I2 | 只有 `MethodSelector` 能构造 `AnalysisPlan`；规则只产出 `RuleEffectSet` | `planner.py` / `rules/engine.py` |
| I3 | 规则不能使用白名单外 effect，不能删除受保护能力 | `rules/models.py::validate_effect` |
| I4 | 运行必须 pin `ruleset_version + ruleset_hash`；hash 不匹配拒绝启动 | `orchestrator.py` / `rules/store.py` |
| I5 | 监督学习的缩放/降维/特征选择必须在 CV 内拟合 | `capabilities/ml.py` / `dl.py` |

### 0.4 设计原则

1. **契约先行**：跨模块只交换 `biosig/contracts.py` 中的 dataclass 或 JSON 兼容值。
2. **注册表解耦**：能力通过 `@register("stage.name")` 注册，编排器只认名字和端口。
3. **计划是数据**：`AnalysisPlan` 是可序列化 DAG，可审阅、可 diff、可重放。
4. **规则是声明式数据**：规则只描述“在什么上下文下偏好/参数/必需步骤是什么”，不描述代码。
5. **失败显式化**：`SkipStep`、`optional`、`on_failure`、`warnings`、`notes` 都必须进入 manifest。
6. **质量优先**：QC 先于一切；坏道/工频/饱和先暴露，再决定伪迹策略。
7. **泄漏防护**：监督变换在 CV 内；独立降维只用于无监督可视化。
8. **安全边界**：ECG 结论只做研究指标；报告中强制免责声明。

---

## 1. 模块清单

### 1.1 核心模块

| ID | 模块 | 职责一句话 | 实现文件 | 主要接口 |
|---|---|---|---|---|
| M0 | 接入与数据契约 | 读取 npz/npy/csv + BIDS/EDF/EDF+/BDF/WFDB + EMG/dynamometry `.xlsx`，校验并建模 `Signal` | `biosig/ingest.py` / `formats.py` | `load_request()` / `read_bids()` / `read_emg_workbook()` |
| M1 | 信号识别 | 判断每条流是 EEG/EMG/ECG，给出置信度、证据、通道分组、质量特征 | `biosig/identification.py` | `identify()` |
| M2 | 意图解析 | 把自然语言目的映射为意图集合（可多意图） | `biosig/intents.py` | `resolve_intents()` |
| M3 | 方法选择 | 结合模态、意图、规则上下文选择模板并生成 DAG | `biosig/planner.py` | `MethodSelector.select()` |
| M4 | 调用与组合 | 解析端口、拓扑执行、失败降级、登记产物、写 manifest | `biosig/orchestrator.py` | `Orchestrator.run()` |
| M5 | 预处理 | 重采样、重参考、去趋势、单位换算、坏道插值、REST/CSD | `capabilities/preprocess.py` / `spatial_advanced.py` | `preprocess.*` |
| M6 | 滤波 | 带通、陷波、带阻 | `capabilities/filtering.py` | `filter.*` |
| M7 | 伪迹去除 ★ | ICA、参考回归、ASR、ICLabel 风格成分分类 | `capabilities/artifact.py` / `advanced_artifact.py` | `artifact.*` |
| M8 | 分段 ★ | 固定窗、事件锁时、基线、拒绝 | `capabilities/epoching.py` | `epoch.*` |
| M9 | 特征提取 ★ | 频域、时域/复杂度、连接、HRV、EMG 疲劳/onset/MVC/HD、ECG 形态/边界、ERP/成分、FOOOF、微状态、图指标、有向连接 | `capabilities/features*.py` / `spectral_advanced.py` / `network_advanced.py` / `emg_ecg_advanced.py` | `feature.*` |
| M10 | 特征降维 | PCA（无监督可视化）、LDA（显式高风险） | `capabilities/reduction.py` | `reduce.*` |
| M11 | 时频分析 | Welch、STFT、Morlet CWT、ERSP、Hilbert 包络 | `capabilities/timefreq.py` | `tf.*` |
| M12 | 因果分析 | Granger、转移熵、PSI/PDC/DTF、PCMCI/DYNOTEARS-lite | `capabilities/causal.py` / `causal_advanced.py` | `causal.*` |
| M13 | 机器学习 | 交叉验证分类/回归、CSP/FBCSP/Riemannian、嵌套 CV、校准、外部验证 | `capabilities/ml.py` / `spatial_advanced.py` | `ml.*` |
| M14 | 深度学习 | MLP、原始波形 CNN、增强/域适应/自监督 | `capabilities/dl.py` / `fusion_dl.py` | `dl.*` |
| M15 | 统计检验 ★ | 置换检验、趋势、描述、相关、FDR、cluster permutation、连接显著性 | `capabilities/stats.py` / `network_advanced.py` | `stats.*` |
| M16 | 可视化 ★ | 波形、PSD、地形图、连接、因果、混淆、疲劳、HRV、时频、校准 | `capabilities/viz.py` / `explain_ml.py` | `viz.*` |
| M17 | 报告 ★ | 方法/质量/结果/统计/COBIDAS/TRIPOD/可解释性/AAMI/溯源/免责声明 | `capabilities/report.py` / `compliance.py` | `report.export` |
| M18 | 自更新 | 规则提案、校验、评估、审批、灰度、回滚、审计 | `biosig/rules/*.py` | `RuleService` |
| M19 | 横切能力 | 注册表、产物存储、事件日志、环境信息 | `registry.py` / `artifacts.py` | `CapabilityRegistry` / `ArtifactStore` |

★ 表示原需求之外补充的环节。补充理由与插入位置见第 5 节。

### 1.2 能力模块清单（81 个）

| stage | 能力 |
|---|---|
| qc | `qc.signal_quality` |
| preprocess | `preprocess.resample` `.reference` `.detrend` `.scale` |
| filter | `filter.bandpass` `.notch` `.bandstop` |
| artifact | `artifact.ica` `.regression` |
| epoch | `epoch.fixed` `.events` `.baseline` `.reject` |
| feature | `feature.spectral` `.time_domain` `.connectivity` `.hrv` `.emg_fatigue` `.ecg_morphology` `.erp` `.merge` |
| reduce | `reduce.pca` `.lda` |
| timefreq | `tf.welch` `.stft` `.cwt` `.ersp` `.hilbert` |
| causal | `causal.granger` `.transfer_entropy` |
| ml | `ml.train_eval` |
| dl | `dl.train_eval` |
| stats | `stats.permutation_test` `.trend` `.describe` `.correlation` |
| viz | `viz.timeseries` `.psd` `.topomap` `.connectivity` `.causal` `.confusion` `.feature_importance` `.feature_scatter` `.fatigue` `.hrv` `.tfr` |
| report | `bundle.collect` `report.export` `report.compliance` |
| v0.2 新增 | `source.locate`；`sleep.stage`；`seizure.detect`；`artifact.asr` `.iclabel`；`preprocess.bad_channels` `.rest` `.csd`；`feature.fooof` `.microstates` `.directed_connectivity` `.graph_metrics` `.emg_onset` `.emg_mvc` `.hd_emg` `.ecg_delineation` `.erp_components`；`stats.cluster_permutation` `.connectivity_test`；`causal.discovery`；`ecg.aami_eval`；`ml.spatial_eval` `.external_validate`；`dl.cnn` `.augment` `.domain_adapt` `.self_supervised`；`fusion.multimodal`；`explain.attribution`；`viz.calibration` |

> 查看运行时目录：`python -m biosig catalog`。

### 1.3 v0.2 新增/升级能力（31 个）

| 组 | 能力 | 所属模块 | 插入位置 |
|---|---|---|---|
| 真实格式 | `read_edf/write_edf`、`read_wfdb/write_wfdb`、`read_bids/write_bids`（M0 函数） | M0 | 接入层 |
| 源/空间 | `source.locate`、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd` | M9/M11/M5 | 预处理后/参考阶段 |
| 临床 | `sleep.stage`、`seizure.detect` | M9/M13 | 分段/连续特征后 |
| 解码/DL | `ml.spatial_eval`、`dl.cnn`、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised` | M13/M14 | epoch → CV/训练 |
| 伪迹/频谱 | `artifact.asr`、`artifact.iclabel`、`feature.fooof`、`feature.microstates` | M7/M9/M10 | 滤波/ICA/PSD 后 |
| 网络/因果 | `stats.cluster_permutation`、`feature.directed_connectivity`、`feature.graph_metrics`、`stats.connectivity_test`、`causal.discovery` | M15/M9/M12 | 连接/因果/统计 |
| EMG/ECG | `feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval` | M9 | EMG/ECG 特征 |
| 融合/解释/合规 | `fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance` | M4/M9/M13/M14/M16/M17 | 模型后/报告前 |
| 升级 | `feature.hrv`（Kubios 风格 RR 校正）、`ml.train_eval`（nested CV、Brier/ECE） | M9/M13 | 原位置 |

依赖取舍见 `docs/05-real-data-and-compliance.md`：本轮**不新增强制第三方依赖**，全部为
numpy/scipy/sklearn 实现；MNE/torch/braindecode/wfdb/fooof 保持可替换适配器。

---

## 2. 整体流程图

### 2.1 缩进树（主路径）

```
用户请求（文件 + 目的 + 约束）
└─ M0 接入 ingest
   ├─ 读取 npz/npy/csv，校验 2D 维度、sfreq、通道名、事件
   ├─ 构造 Signal（channels × samples，单位显式）
   └─ 若通道名提示混合模态 → 按 EEG/EMG/ECG 通道组拆流
      └─ M1 识别 identify
         ├─ 通道名匹配 + 采样率先验 + 频谱形状 + QRS 分数 + EMG burstiness
         ├─ softmax → primary / confidence / margin / evidence
         ├─ channel_groups + quality 特征（工频、高频、平线、饱和、NaN）
         └─ 低置信度 → needs_confirmation（默认继续，可配置中止）
            └─ M2 意图 resolve_intents
               ├─ 关键词/提示词匹配：静息功率、ERP、运动想象、连接、因果、时频、
               │  睡眠、癫痫、EMG 疲劳、激活、手势、HRV、心律失常、形态...
               ├─ 每个模态至少一个 generic 兜底
               └─ 多意图允许并存（分类 + 连接 + 因果）
                  └─ M18 规则引擎 RuleEngine
                     ├─ 按 scope/when 过滤 active 规则
                     ├─ 产出：prefer/avoid、params、require/forbid、route_hint、
                     │       qc_checks、thresholds、notes、trace、conflicts
                     ├─ route_hint 做一次反馈，解锁按意图限定的规则
                     └─ 冲突：同优先级矛盾 → 两者都不生效 + 写冲突记录
                        └─ M3 方法选择 MethodSelector
                           ├─ 意图 → 模板（见 5.3）
                           ├─ 模板实例化：按信号/意图插入能力步骤
                           ├─ 共享预处理去重（dedupe_key）
                           ├─ 应用规则参数/偏好/必需步骤
                           ├─ 自动加 bundle.collect + report.export
                           ├─ DAG 校验：端口存在、无环、QC 首步、引用可解析
                           └─ 输出 AnalysisPlan（pin 规则集版本）
                              └─ M4 编排 Orchestrator
                                 ├─ 逐 step 解析输入：source:<id> 或 <step>.<port>
                                 ├─ Capability.validate → run
                                 ├─ SkipStep：
                                 │   ├─ 单 signal→signal 步骤 → 透传并记 skipped
                                 │   ├─ optional → 跳过并记 notes
                                 │   └─ required 且无法降级 → failed
                                 ├─ 产物写入 ArtifactStore + artifacts/*.json
                                 └─ 写 results.json / manifest.json / events.jsonl
                                    └─ M17 报告 report.export
                                       ├─ 质量、方法、结果、统计、图表、溯源、免责声明
                                       └─ report.md + report.html
```

### 2.2 DAG 运行视图（一次多模态运行）

```mermaid
flowchart LR
  S1[eeg01] --> QC1[qc.signal_quality]
  QC1 --> BP1[filter.bandpass]
  BP1 --> N1[filter.notch]
  N1 --> R1[preprocess.reference]
  R1 --> ICA[artifact.ica]
  ICA --> EF[epoch.fixed]
  ICA --> EE[epoch.events]
  ICA --> WF[tf.welch]
  EF --> CG[causal.granger]
  EF --> FC[feature.connectivity]
  EE --> FS[feature.spectral]
  EE --> FT[feature.time_domain]
  FS --> FM[feature.merge]
  FT --> FM
  FM --> ML[ml.train_eval]
  FM --> DL[dl.train_eval]
  FM --> ST[stats.permutation_test]
  S2[emg01] --> QC2[qc.signal_quality] --> BP2[filter.bandpass] --> N2[filter.notch] --> FE[feature.emg_fatigue] --> TR[stats.trend]
  S3[ecg01] --> QC3[qc.signal_quality] --> BP3[filter.bandpass] --> N3[filter.notch] --> HRV[feature.hrv] --> DS[stats.describe]
  CG --> B[bundle.collect]
  FC --> B
  WF --> B
  ML --> B
  DL --> B
  ST --> B
  FE --> B
  TR --> B
  HRV --> B
  DS --> B
  B --> REP[report.export]
```

### 2.3 三条反馈回路

| 回路 | 触发 | 处理 | 记录 |
|---|---|---|---|
| 质量反馈 | QC 发现工频/坏道/饱和 | 规则要求陷波、ICA 降级为回归、可视化提示 | `QualityReport.flags`、step warnings |
| 失败反馈 | ICA 不收敛、无事件、标签不足 | `SkipStep` + 透传/跳过/失败；不静默吞掉 | `StepRecord.status/error`、manifest notes |
| 规则反馈 | 新证据/误判/新方法 | 提案 → 校验 → 评估 → 审批 → 灰度 → 监控 → 回滚 | 规则库版本、audit、冲突记录 |

---

## 3. 数据与接口契约

### 3.1 核心数据结构

所有类型定义在 `biosig/contracts.py`。

| 类型 | 关键字段 | 语义 |
|---|---|---|
| `SignalRecord` | `signal_id, path, modality_hint, ch_names, sfreq, units, events, metadata` | 用户请求中的“待加载信号” |
| `AnalysisRequest` | `request_id, goal, signals, intent_hints, constraints, outputs, seed, user_role` | 一次分析的完整输入 |
| `Signal` | `data(C×T), sfreq, ch_names, units, modality, signal_id, events, metadata` | 连续多通道信号；单位不隐式改变 |
| `Event` | `onset, label, duration, value, metadata` | 事件/刺激/标签 |
| `Epochs` | `data(N×C×T), times, sfreq, ch_names, labels, sample_ids, metadata` | 分段数据 |
| `FeatureSet` | `X(N×F), feature_names, y, groups, sample_ids, metadata` | 特征矩阵；`groups` 用于受试者分组 CV |
| `QualityReport` | `metrics, bad_channels, flags, segments` | 质量报告 |
| `SpectralResult` | `freqs, psd(C×F), band_power, method` | PSD/频段功率 |
| `TimeFrequencyResult` | `power(C×F×T), freqs, times, method` | 时频功率 |
| `ConnectivityResult` | `matrix(C×C), method, band, pvalues` | 功能连接 |
| `CausalResult` | `matrix(C×C), method, pvalues, lag, matrix_orientation` | 因果矩阵 |
| `StatsResult` | `test, statistic, pvalue, corrected_pvalue, effect_size, per_feature` | 统计结果 |
| `ModelResult` | `task, model_name, backend, metrics, cv_folds, predictions, probabilities, confusion_matrix, feature_importance` | 模型评估 |
| `Figure` | `path, caption, kind` | 图表产物 |
| `ReportResult` | `markdown_path, html_path, title, sections` | 报告产物 |

### 3.2 Capability 协议

```python
class Capability(Protocol):
    spec: CapabilitySpec

    def validate(self, inputs: Mapping[str, Any], params: Mapping[str, Any]) -> ValidationReport: ...

    def run(self, ctx: RunContext, inputs: Mapping[str, Any], params: Mapping[str, Any]) -> ModuleResult: ...
```

`CapabilitySpec` 的字段：

```python
name: str                 # 稳定 ID，例如 "filter.bandpass"
version: str
title: str
description: str
stage: str                # qc/preprocess/filter/artifact/epoch/feature/reduce/timefreq/causal/ml/dl/stats/viz/report
modalities: tuple[str]    # EEG/EMG/ECG/ANY
input_ports: dict[str, PortSpec]
output_ports: dict[str, PortSpec]
params_schema: dict       # JSON Schema 子集
deterministic: bool
cost: str                 # low/medium/high
variadic_inputs: bool     # 仅 bundle.collect 使用
limitations: list[str]
```

`PortSpec.kind` 允许值：

`signal | epochs | features | quality | spectral | tfr | connectivity | causal | model | stats | figure | report | bundle | any`

端口是替换边界：只要新实现声明同样的 `name + ports + params_schema`，编排器无需改动。

### 3.3 计划与步骤

```python
StepSpec:
  step_id: str                 # 全局唯一，如 eeg01_filter_bandpass_02
  capability: str              # 注册表中的能力名
  inputs: dict[port, ref]      # ref = "source:<signal_id>" 或 "<step_id>.<port>"
  params: dict
  reason: str                  # 为什么选它（进入报告）
  optional: bool
  on_failure: "fail"|"skip"|"warn"
  dedupe_key: str|None          # 共享预处理去重
  rule_ids: list[str]           # 哪些规则影响了该步骤

AnalysisPlan:
  plan_id, request_id
  identification: IdentificationResult
  intents: IntentResolution
  steps: list[StepSpec]         # 已拓扑排序
  outputs: dict[name, ref]
  ruleset_version, ruleset_hash
  rule_trace: list[RuleTraceEntry]
  rationale, warnings
```

引用解析规则（`orchestrator._resolve_inputs`）：

- `source:<signal_id>` → 从已加载信号表取 `Signal`；
- `<step_id>.<port>` → 从 `ArtifactStore` 取该步骤输出。

### 3.4 运行清单与产物

每次运行写：

| 文件 | 内容 |
|---|---|
| `manifest.json` | request、plan、每个 step 的状态/耗时/错误/warnings/metrics、规则集 hash、环境 |
| `results.json` | 步骤指标、产物摘要、notes（适合程序读取） |
| `events.jsonl` | 运行/步骤开始结束事件（适合日志系统） |
| `artifacts/<step>.<port>.json` | 端口摘要（类型、形状、关键指标） |
| `report.md` / `report.html` | 人类可读报告 |
| `figures/*.png` | 图表 |

`RunManifest.status` 只有 `success` / `failed`；可选步骤跳过记为 `skipped`，不影响整体成功。

---

## 4. 模块逐项说明

> 每个模块统一按：**职责 / 输入 / 输出 / 依赖 / 调用关系 / 替换点 / 失败模式** 描述。

### M0 接入与数据契约（`ingest.py`）

- **职责**：把用户文件变为合法 `Signal`；校验维度、通道数、采样率、事件；记录来源路径。
- **输入**：`AnalysisRequest.signals[*]`（`SignalRecord`）。
- **输出**：`LoadedDataset(signals: list[Signal], warnings, metadata)`。
- **依赖**：`contracts.Signal/Event`；numpy；可选厂商 reader 适配器。
- **调用关系**：被 `Orchestrator.plan_only()` 首先调用；输出交给 M1。
- **替换点**：新增 `.edf/.bdf/.cnt/.wfdb` reader，只要返回同样的 `Signal`。
- **失败模式**：文件不存在、维度不匹配、无 `sfreq`、事件越界；抛 `IngestError`，不进入计划。

支持格式：

| 格式 | 规则 |
|---|---|
| `.npz` | `data`、`sfreq`、可选 `ch_names/units/events/event_onsets/event_labels` |
| `.npy` | 需要同名 `.json` sidecar 或请求中给 `sfreq/ch_names` |
| `.csv/.tsv` | 首行表头；可含 `time` 列；无 time 列时必须给 `sfreq` |

### M1 信号识别（`identification.py`）

- **职责**：判断每条流的主模态；输出置信度、证据、通道分组、质量特征；暴露冲突。
- **输入**：`list[Signal]` + 可选 `hints: dict[signal_id, modality]`。
- **输出**：`IdentificationResult(streams: list[StreamDecision], recording_primary, notes)`。
- **依赖**：numpy/scipy；无监督，不依赖规则。
- **调用关系**：M0 → M1 → M2；M1 的质量特征同时供 M18 规则条件使用。
- **替换点**：可替换为训练好的模态分类器；输出结构不变。
- **失败模式**：置信度低 → `needs_confirmation=True`；请求设置 `abort_on_ambiguous=true` 时抛 `AmbiguousModalityError`；混合通道 → 拆流。

识别特征与打分（详见 `docs/02-method-catalog.md`）：

| 证据 | EEG | EMG | ECG |
|---|---|---|---|
| 通道名 | 10-20/10-10 模式 | EMG/MUSCLE/CHIN… | ECG/EKG/II/V1-6 |
| 采样率先验 | ~250 Hz | ~1000 Hz | ~500 Hz |
| 频谱 | alpha 8–13 占比 | >20 Hz 占比、谱平坦度 | 5–15 Hz QRS 规律性 |
| 时域 | 低 burstiness | 包络变异大 | R 峰规则、RR 变异 |
| 质量 | 工频、平线、饱和、NaN | 同左 | 同左 |

输出示例：

```json
{
  "signal_id": "eeg01",
  "primary": "EEG",
  "confidence": 0.746,
  "scores": {"EEG": 0.746, "EMG": 0.163, "ECG": 0.091},
  "channel_groups": {"EEG": [0,1,2,3,4,5,6,7]},
  "needs_confirmation": false,
  "quality": {"line_noise_ratio": 0.64, "flatline_ratio": 0.0, "clipping_ratio": 0.0}
}
```

> 注意：`quality.line_noise_ratio` 高不一定代表数据不可用，可能只是工频强；计划会用陷波处理并记录。

### M2 意图解析（`intents.py`）

- **职责**：把自然语言目的映射为意图；支持多意图、每模态兜底、提示词增强。
- **输入**：`goal: str`、检测到的模态集合、`intent_hints`。
- **输出**：`IntentResolution(matches: list[IntentMatch], unmatched_goal, notes)`。
- **依赖**：`contracts.Intent`；无状态。
- **调用关系**：M1 → M2 → M18（规则可加 `route_hint`）→ M3。
- **替换点**：可接入 LLM/embedding 分类器；只要输出 `IntentMatch(intent_id, modality, score, source)`。
- **失败模式**：无命中 → 每模态 `generic.explore`；不会中断。

意图目录（节选）：

| intent_id | 模态 | 触发词（节选） | 模板 |
|---|---|---|---|
| `eeg.resting_power` | EEG | 静息、resting、alpha、功率、PSD | `eeg_resting_power` |
| `eeg.motor_imagery` | EEG | 运动想象、motor imagery、MI、BCI | `eeg_motor_imagery` |
| `eeg.connectivity` | EEG | 连接、coherence、wPLI、网络 | `eeg_connectivity` |
| `eeg.causal` | EEG | 因果、Granger、有效连接 | `eeg_causal` |
| `eeg.erp` | EEG | ERP、事件相关、诱发电位 | `eeg_erp` |
| `eeg.time_frequency` | EEG | 时频、ERSP、小波 | `eeg_time_frequency` |
| `emg.fatigue` | EMG | 疲劳、fatigue、中值频率 | `emg_fatigue` |
| `emg.activation` | EMG | 激活、onset、包络 | `emg_activation` |
| `emg.gesture` | EMG | 手势、gesture、假肢 | `emg_gesture` |
| `ecg.hrv` | ECG | HRV、心率变异、LF/HF | `ecg_hrv` |
| `ecg.arrhythmia` | ECG | 心律失常、房颤、早搏 | `ecg_arrhythmia` |
| `ecg.morphology` | ECG | 形态、QRS、ST | `ecg_morphology` |
| `generic.explore` | ANY | 兜底 | `generic_explore` |

### M3 方法选择（`planner.py::MethodSelector`）

- **职责**：把“模态 + 意图 + 规则上下文”编译为 `AnalysisPlan`；负责模板、去重、参数合并、报告 sink、DAG 校验。
- **输入**：`AnalysisRequest`、`IdentificationResult`、`IntentResolution`、`signals_by_id`、`effects_by_signal`、`RulesetSnapshot`。
- **输出**：`AnalysisPlan`。
- **依赖**：M1/M2、`CapabilityRegistry`、`RuleEffectSet`；不直接执行任何算法。
- **调用关系**：M18 规则 → M3 → M4；M3 是唯一 `AnalysisPlan` 构造者。
- **替换点**：新增意图模板/新模态分支；保持 `AnalysisPlan` 结构即可。
- **失败模式**：未注册能力、端口缺失、DAG 成环、QC 缺失 → `PlanError`，运行前失败。

规划顺序：

1. 规则 `route_hint` 扩展意图候选（不直接改模板）；
2. 按信号/意图选择模板；
3. 共享预处理按 `dedupe_key` 去重；
4. 合并规则参数（per-signal `current_effects`，避免 ECG 参数污染 EEG）；
5. `_ensure_required` 检查必需步骤；
6. 自动收集终端结果 → `bundle.collect` → `report.export`；
7. `_validate_refs` / `_validate_protected` / `_topological`。

### M4 调用与组合（`orchestrator.py`）

- **职责**：把计划变成运行；解析输入、调用能力、处理失败、记录产物与状态。
- **输入**：`AnalysisRequest`、`workdir`、`run_id`、`fail_fast`。
- **输出**：`RunResult(manifest, store, plan, workdir, warnings)`。
- **依赖**：M0-M3、M18 规则库、`ArtifactStore`、`EventLogger`。
- **调用关系**：CLI / DSH skill → M4 → 能力模块。
- **替换点**：可替换为 Argo/Airflow/Prefect 执行器；计划格式不变。
- **失败模式**：
  - 参数校验失败 → 该 step failed；
  - `SkipStep` + 单 `signal→signal` → 透传并记 skipped；
  - optional → skipped；
  - required 且不可降级 → failed，整体 `status=failed`；
  - `fail_fast=true` 立即停止，否则继续执行可执行分支。

执行伪代码：

```python
plan, dataset, effects = self.plan_only(request, run_id)
ctx = RunContext(..., ruleset_version=snapshot.version, ruleset_hash=snapshot.hash)
for step in plan.steps:
    inputs = resolve_inputs(step.inputs, signals_by_id, store)
    validate(inputs, step.params)
    try:
        result = capability.run(ctx, inputs, step.params)
        store.put(f"{step.step_id}.{port}", value, ...)
    except SkipStep:
        passthrough_or_skip_or_fail(...)
write(manifest, results, events)
```

### M5 预处理（`capabilities/preprocess.py`）

- **职责**：重采样、重参考、去趋势、单位换算。
- **输入**：`Signal`；参数见下。
- **输出**：`Signal`（同通道语义；`metadata` 记录变换）。
- **依赖**：scipy；不做质量判断（M18 负责）。
- **调用关系**：M3 模板把 `qc.signal_quality.signal` 串到 `filter.bandpass`，再到 `preprocess.reference`。
- **替换点**：MNE `set_eeg_reference`/`resample` 适配器。
- **失败模式**：非法参考通道、单位不支持、目标采样率非法 → `ValueError`。

| 能力 | 关键参数 | 默认 | 说明 |
|---|---|---|---|
| `preprocess.resample` | `target_sfreq` | 必填 | 多相滤波，抗混叠 |
| `preprocess.reference` | `method`, `reference_channel` | `average` | 平均/指定通道/不处理 |
| `preprocess.detrend` | `type` | `linear` | 逐通道去趋势 |
| `preprocess.scale` | `to_unit` | 必填 | uV/mV/V 显式换算 |

### M6 滤波（`capabilities/filtering.py`）

- **职责**：零相位 Butterworth 带通/带阻；IIR 陷波。
- **输入**：`Signal`。
- **输出**：`Signal`（`metadata` 记录 band/notch）。
- **依赖**：scipy.signal。
- **调用关系**：QC 之后、参考/ICA 之前；EEG 0.5–45 Hz，EMG 20–450 Hz，ECG 0.5–40 Hz（均按 Nyquist 截断）。
- **替换点**：FIR/多相滤波、MNE filter 适配器。
- **失败模式**：截止频率越界、短信号边缘效应（warning）。

### M7 伪迹去除（`artifact.py`）★

- **职责**：ICA 去眼电/肌电/心电伪迹；无参考时按峰度筛选；低通道数退化为回归。
- **输入**：`Signal`；参数 `n_components/max_iter/remove_kurtosis/max_remove/reference_channels`。
- **输出**：`signal`（重构后）、`components`（剔除索引、峰度、分数）。
- **依赖**：sklearn FastICA；numpy。
- **调用关系**：EEG 预处理链中 `preprocess.reference → artifact.ica → epoch/tf`。
- **替换点**：ASR、ICLabel、EEGLAB ICA、wavelet regression。
- **失败模式**：通道数 <3、FastICA 不收敛、平均参考导致秩亏 → `SkipStep`；计划可透传原始信号并记录。
- **重要实现细节**：`n_components` 被限制在有效秩内，避免平均参考后重构塌缩。

### M8 分段（`epoching.py`）★

- **职责**：固定窗/事件锁时分段、基线校正、峰峰值拒绝。
- **输入**：`Signal`（事件锁时需 `events`）。
- **输出**：`Epochs(N×C×T)`，含 `labels/sample_ids/metadata`。
- **依赖**：numpy。
- **调用关系**：
  - 事件相关/分类：`epoch.events`；
  - 连接/因果/时频：`epoch.fixed`。
- **替换点**：MNE Epochs、FieldTrip trialfun 适配器。
- **失败模式**：无事件、所有 epoch 被拒绝、窗口越界 → `SkipStep` 或 `ValueError`。

### M9 特征提取（`features.py`）★

- **职责**：把 `Epochs/Signal` 转为 `FeatureSet` 或专用结果。
- **输入/输出**：

| 能力 | 输入 | 输出 | 关键参数 |
|---|---|---|---|
| `feature.spectral` | `Epochs` | `FeatureSet`（频段功率/相对功率/中值频率/谱熵） | `bands, relative, include_median_freq` |
| `feature.time_domain` | `Epochs` | `FeatureSet`（均值/标准差/RMS/偏度/峰度/峰峰值/过零率/线长/Hjorth/排列熵） | `include_hjorth, include_entropy` |
| `feature.connectivity` | `Epochs` | `ConnectivityResult` | `method(wpli/plv/coherence/imag_coherence), band` |
| `feature.hrv` | `Signal` | `FeatureSet`（单样本，metadata 含 RR/PSD） | `fs_interp, lf, hf, remove_ectopic` |
| `feature.emg_fatigue` | `Signal` | `FeatureSet`（逐窗 RMS/中值频率/均值频率 + 斜率） | `window_s, overlap, band` |
| `feature.ecg_morphology` | `Signal` | `FeatureSet`（R 幅值/QRS 宽度/ST 代理/T 波/相邻 RR） | `window` |
| `feature.erp` | `Epochs` | `erp: Signal` + `features: FeatureSet` | `window, contrast` |
| `feature.merge` | 两个 `FeatureSet` | `FeatureSet` | `prefix` |

- **依赖**：numpy/scipy；`feature.emg_fatigue`/`hrv` 内部做 R 峰/中值频率。
- **调用关系**：分段之后；ML/DL/统计/可视化之前。
- **替换点**：CSP、FBCSP、 Riemannian、catch22、HRV 非线性特征。
- **失败模式**：标签不足、样本太少、频段越界 → `SkipStep`/`ValueError`。

### M10 特征降维（`reduction.py`）

- **职责**：PCA 无监督降维/可视化；LDA 有监督降维（显式高风险）。
- **输入**：`FeatureSet`。
- **输出**：`features`（变换后）、`embedding`（PCA 前两维）、`model`（解释方差）。
- **依赖**：sklearn。
- **调用关系**：
  - 计划中的 `reduce.pca` 只用于可视化；
  - **监督评估的 PCA 在 `ml.train_eval`/`dl.train_eval` 的 Pipeline 内**，不在 DAG 中预先拟合。
- **替换点**：UMAP、t-SNE、因子分析、稀疏 PCA。
- **失败模式**：样本/特征不足、LDA 类别不足 → `SkipStep`。
- **泄漏政策**：`reduce.lda` 标记 `fit_scope=supervised_full_dataset_exploratory_only`，默认模板不使用。

### M11 时频分析（`timefreq.py`）

- **职责**：连续信号 PSD、STFT、Morlet CWT、ERSP、Hilbert 包络。
- **输入/输出**：

| 能力 | 输入 | 输出 | 参数 |
|---|---|---|---|
| `tf.welch` | `Signal` | `SpectralResult` | `nperseg, window` |
| `tf.stft` | `Signal` | `TimeFrequencyResult` | `nperseg, noverlap` |
| `tf.cwt` | `Signal` | `TimeFrequencyResult` | `freqs, n_cycles` |
| `tf.ersp` | `Epochs` | `TimeFrequencyResult` | `freqs, baseline, n_cycles` |
| `tf.hilbert` | `Signal` | `Signal`（包络） | `smooth_s, normalize` |

- **依赖**：scipy.signal；Morlet 用 FFT 卷积。
- **调用关系**：静息 PSD、EMG 包络、ERP 时频、报告图。
- **替换点**：MNE time_frequency、FieldTrip、superlet。
- **失败模式**：信号过短、基线窗不重叠、频率超过 Nyquist。

### M12 因果分析（`causal.py`）

- **职责**：双变量 Granger（VAR F 检验）、转移熵（分箱）。
- **输入**：`Epochs`；`channels`、`maxlag`、`bins/history`。
- **输出**：`CausalResult(matrix, pvalues, ch_names, method, lag, matrix_orientation="target_x_source")`。
- **依赖**：numpy/scipy。
- **调用关系**：`epoch.fixed → causal.granger → viz.causal`。
- **替换点**：PCMCI、DYNOTEARS、条件 Granger、PDC。
- **失败模式**：通道不足、序列过短、VAR 病态 → `SkipStep`。
- **解释边界**：Granger 是预测性因果，不是物理因果；报告必须写明假设。

### M13 机器学习（`ml.py`）

- **职责**：交叉验证分类/回归；指标、混淆矩阵、特征重要性；保存最终模型。
- **输入**：`FeatureSet`（必须含 `y`；可选 `groups`）。
- **输出**：`ModelResult`。
- **依赖**：sklearn。
- **调用关系**：`feature.merge → ml.train_eval → viz.confusion/feature_importance`。
- **替换点**：XGBoost/LightGBM、校准、嵌套 CV、受试者分组 CV。
- **失败模式**：标签不足、每类样本过少、CV 失败 → `SkipStep`。
- **泄漏防护**：`SimpleImputer → StandardScaler → PCA → classifier` 全部在 Pipeline 内，`cross_val_predict` 只产出折外预测。
- **默认模型**：`logreg`（运动想象）、`svm`（手势）、`rf`（心律失常）。

### M14 深度学习（`dl.py`）

- **职责**：神经网络基线；提供 torch/braindecode 适配器契约。
- **输入**：`FeatureSet`（当前参考实现）；`hidden_layer_sizes/cv/max_iter`。
- **输出**：`ModelResult(backend="mlp_sklearn")`。
- **依赖**：sklearn MLP；可选 torch/braindecode。
- **调用关系**：与 M13 并行，用同一 CV 契约复核线性模型。
- **替换点**：`backend="torch"` 时实现 `TorchMLP`/`EEGNet`/`DeepConvNet` 适配器；保持 `ModelResult` 字段。
- **失败模式**：torch 未安装 → `SkipStep` 并提示安装；样本不足 → `SkipStep`。
- **诚实标注**：`mlp_sklearn` 是轻量基线，不是完整深度学习流水线；报告中必须显示 backend。

### M15 统计检验（`stats.py`）★

- **职责**：置换检验、趋势检验、描述统计、相关、FDR 校正。
- **输入/输出**：

| 能力 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `stats.permutation_test` | `FeatureSet`（含 y） | `StatsResult` | 逐特征组间差异，500 次置换，BH 校正，Cohen's d/η² |
| `stats.trend` | `FeatureSet`（逐窗） | `StatsResult` | 线性斜率 + 置换 p，用于 EMG 疲劳 |
| `stats.describe` | `FeatureSet` | `StatsResult` | 均值/SD/SEM/95% CI |
| `stats.correlation` | `FeatureSet` | `StatsResult` | Pearson/Spearman |

- **依赖**：numpy/scipy。
- **调用关系**：特征/模型之后、报告之前。
- **替换点**：混合效应模型、cluster-based permutation、贝叶斯因子。
- **失败模式**：每类样本不足、无有限值、指标不存在 → `SkipStep`。
- **多重比较**：默认 `fdr_bh`；报告同时给原始 p 与校正 p。

### M16 可视化（`viz.py`）★

- **职责**：把中间/终端结果转为 PNG，并附 caption。
- **输入/输出**：各 `viz.*` 接收 `Signal`/`SpectralResult`/`ConnectivityResult`/`CausalResult`/`ModelResult`/`FeatureSet`/`TimeFrequencyResult`，输出 `Figure(path, caption, kind)`。
- **依赖**：matplotlib（Agg 后端）；可选 CJK 字体。
- **调用关系**：各分析分支末端；`bundle.collect` 汇总；`report.export` 嵌入。
- **替换点**：Plotly/Altair/交互式 HTML；只要输出 `Figure`。
- **失败模式**：无标准 10-20 位置 → topomap `SkipStep`；模型无混淆矩阵 → `SkipStep`。

### M17 报告（`report.py`）★

- **职责**：把 bundle 中的质量、模型、统计、连接、因果、图表、方法计划、规则版本、免责声明汇总为 MD+HTML。
- **输入**：`bundle`（`bundle.collect` 的动态端口字典）。
- **输出**：`ReportResult(markdown_path, html_path, title, sections)`。
- **依赖**：标准库 + matplotlib 已生成的图；不重新计算。
- **调用关系**：计划的最后一个 `report.export`。
- **替换点**：Quarto/LaTeX/PDF、机构模板。
- **失败模式**：无终端结果 → 仍生成最小报告；图表路径失效 → 报告保留文字。

### M18 自更新（`rules/`）

- **职责**：规则的声明式存储、版本管理、校验、评估、审批、灰度、回滚、审计。
- **输入**：`RuleProposal`（规则 + 证据 + 提案人）；`rules/benchmarks/cases.json`；审批人。
- **输出**：新 `RulesetSnapshot`；`RuleEffectSet` 供 M3 使用；冲突/审计记录。
- **依赖**：M19 注册表（校验能力存在）、M3（评估选择影响）、文件锁/原子写。
- **调用关系**：M18 只向 M3 提供 `RuleEffectSet`；M3 始终是计划构造者。
- **替换点**：SQLite/Postgres 规则库、OPA/Rego 策略引擎、实验平台。
- **失败模式**：校验失败 → proposal rejected；评估不通过 → rejected；并发激活 → CAS 失败；hash 不匹配 → 拒绝启动。

详见第 6 节与 `docs/01-rule-governance.md`。

### M19 横切能力（`registry.py` / `artifacts.py`）

- **职责**：能力注册/发现；产物摘要持久化；事件日志；环境快照。
- **输入/输出**：
  - `CapabilityRegistry.register(capability)` / `get(name)` / `catalog()`；
  - `ArtifactStore.put(key, value, step_id, port)` / `get(key)` / `refs()`；
  - `EventLogger.log(event, **fields)`。
- **依赖**：标准库、numpy。
- **调用关系**：M3 校验能力；M4 执行/存储；M17 读取。
- **替换点**：对象存储（S3）、MLflow、OpenTelemetry。
- **失败模式**：重复注册、未知能力、产物缺失 → 明确异常。

---

## 5. 信号识别与方法选择细则

### 5.1 识别算法

对每条流计算：

```text
name_score[modality]   # 通道名正则命中比例
sfreq_prior[modality]  # 对数采样率高斯先验
alpha_ratio            # 8–13 Hz / 0.5–100 Hz
high_freq_ratio        # 20–0.45*fs / 0.5–100 Hz
qrs_score              # 5–15 Hz 峰规律性 × 心率合理性
burstiness             # Hilbert 包络变异系数
spectral_flatness
line_noise_ratio
```

组合成三模态原始分，softmax 温度 3.0；用户 hint 加 0.18。  
`confidence = max(p)`，`margin = p1 - p2`；`confidence < 0.62` 或 `margin < 0.12` → `needs_confirmation`。

**为什么不直接取最大分**：低置信度/证据冲突必须暴露给用户或上层 agent，不能“猜一个”继续跑。

### 5.2 方法选择优先级

当多个规则/模板同时作用时，按以下顺序决策：

1. **硬不变量**（QC、无环、端口合法）；
2. **用户显式约束**（`request.constraints`，如 `abort_on_ambiguous`）；
3. **规则优先级**：`evidence_level` > `specificity` > `priority` > `created_at`（见 6.6）；
4. **模板默认值**；
5. **兜底**（generic explore）。

规则只能“建议/要求/禁止/改参数”，不能“替换整个计划”。

### 5.3 模板矩阵

| 意图 | 模板 | 主要步骤 |
|---|---|---|
| `eeg.resting_power` | `eeg_resting_power` | QC → 带通 → 陷波 → 参考 → ICA → Welch → PSD/地形图 |
| `eeg.motor_imagery` | `eeg_motor_imagery` | 预处理 → Welch/PSD → 事件分段 → 频域+时域特征 → PCA 可视化 → LogReg CV → MLP CV → 置换检验 → 混淆/重要性 |
| `eeg.connectivity` | `eeg_connectivity` | 预处理 → 固定窗 → wPLI → 连接图 |
| `eeg.causal` | `eeg_causal` | 预处理 → 固定窗 → Granger → 因果图 |
| `eeg.erp` | `eeg_erp` | 预处理 → 事件分段 → ERP 差异波 → 置换检验 |
| `eeg.time_frequency` | `eeg_time_frequency` | 预处理 → 事件分段 → ERSP → 时频图 |
| `emg.fatigue` | `emg_fatigue` | QC → 带通 → 陷波 → 逐窗 RMS/中值频率 → 趋势检验 → 疲劳图 |
| `emg.activation` | `emg_activation` | QC → 带通 → 陷波 → Hilbert 包络 → 波形 |
| `emg.gesture` | `emg_gesture` | 预处理 → 事件分段 → 特征 → SVM CV → 混淆矩阵 |
| `ecg.hrv` | `ecg_hrv` | QC → 带通 → 陷波 → R 峰/RR → HRV → 描述统计 → HRV 图 |
| `ecg.arrhythmia` | `ecg_arrhythmia` | 预处理 → HRV + 形态 → 合并 → RF CV |
| `ecg.morphology` | `ecg_morphology` | 预处理 → 逐搏形态 → 波形 |
| `generic.explore` | `generic_explore` | QC → 基础滤波 → PSD/波形 |

### 5.4 补充环节：理由与插入位置

| 补充环节 | 为什么必须有 | 插入位置 |
|---|---|---|
| 数据接入/校验 | 没有统一 `Signal` 就无法做模态识别；维度/单位错误会污染全部下游 | 最前，M0 |
| 质量评估 QC | 工频/平线/饱和/坏道决定滤波与伪迹策略；也是规则条件来源 | 预处理之前，第一条流的第一步 |
| 伪迹去除 | EEG 眼电/肌电、EMG 心电、ECG 运动伪迹会主导特征与因果 | 滤波/参考之后，分段之前 |
| 分段 epoch | 事件相关、连接、时频、监督学习都需要样本维度 | 伪迹之后，特征/时频/因果之前 |
| 特征提取 | 把波形转为可统计/可学习表示；也是可解释性来源 | 分段之后 |
| 统计检验 | 只报分类精度/连接值不足以支持结论；必须给 p、效应量、多重比较 | 模型/连接/因果/疲劳之后，报告之前 |
| 可视化 | 审阅波形、PSD、地形、连接、混淆矩阵是发现错误的最快方式 | 各分支末端，报告之前 |
| 报告/溯源 | 方法、参数、规则版本、环境必须随结果保存，否则不可复现 | 最后 |
| 产物/事件日志 | 失败定位、缓存、审计、复现 | 横切 |
| 安全/免责声明 | ECG/EEG 自动结果可能被误读为诊断 | 报告与 skill 边界 |

### 5.5 v0.2 真实数据/合规扩展

在原有 5.3 模板基础上，本轮新增/升级 31 个能力，并把它们接入 M0/M5/M7/M9/M12/M13/M14/M15/M16/M17：

- **M0**：BIDS/EDF/EDF+/BDF/WFDB 读写；通道类型/单位/采样率/事件映射到 `SignalRecord`/`LoadedDataset`；
- **M5**：坏道插值、REST、CSD；
- **M7**：ASR、ICLabel 风格成分分类；
- **M9/M10**：FOOOF、微状态、有向连接、图指标、EMG onset/MVC/HD-EMG、ECG P/QRS/T 边界、ERP 成分；
- **M12**：PCMCI/DYNOTEARS-lite；
- **M13**：CSP/FBCSP/Riemannian、嵌套 CV、Brier/ECE 校准、外部验证；
- **M14**：原始波形 1D CNN、数据增强、CORAL 域适应、掩码自监督；
- **M15**：cluster permutation、连接矩阵显著性；
- **M16**：校准曲线；
- **M17**：COBIDAS/TRIPOD 清单、可解释性/校准/AAMI 章节。

模板接入：`eeg.sleep → sleep.stage`、`eeg.seizure → seizure.detect`、`eeg.source → source.locate`、
`eeg.microstates → feature.microstates`、`eeg.spectral_parameterization → feature.fooof`、
`emg.activation → feature.emg_onset`、`ecg.morphology → feature.ecg_delineation`。
未进入 demo 的能力仍可通过 `biosig catalog` 查看并作为独立步骤调用。详见
`docs/05-real-data-and-compliance.md`。

---

## 6. 自更新机制

### 6.1 规则存储格式

规则库根目录默认 `rules/`，可用 `BIOSIG_RULES_DIR` 覆盖。

```
rules/
  active.json                 # 指针 + 激活阶段 + hash
  seed_rules.yaml             # 初始种子（只读）
  versions/
    <version>/
      rules.yaml              # 不可变规则快照（YAML，人类可读）
      manifest.json           # hash、父版本、作者、规则数、状态统计
  proposals/
    <proposal_id>.json        # 提案、审批、评估详情
  conflicts/
    <conflict_id>.json        # 同优先级冲突
  audit/
    audit.jsonl               # 哈希链审计
  benchmarks/
    cases.json                # 规则级回归用例
```

`active.json` 示例：

```json
{
  "ruleset_version": "2026.12.14.2",
  "path": "versions/2026.12.14.2",
  "rules_hash": "sha256:...",
  "activation": {"stage": "active", "percent": 100, "salt": "biosig"},
  "previous": "2026.12.14.1",
  "approved_by": "reviewer-a",
  "activated_at": "2026-12-14T14:07:53+00:00",
  "note": "activate prop_..."
}
```

单条规则字段（`schemas/rule.schema.json`）：

```yaml
rule_id: R-EEG-MI-SVM-001
version: "2026.12.14.2"
title: 高密度 EEG 运动想象优先 RBF-SVM
description: ...
status: active                 # draft/validated/evaluated/approved/shadow/canary/active/retired/rejected/rolled_back
scope:
  modalities: [EEG]
  intents: [eeg.motor_imagery]
  stages: [ml]
  dataset_tags: []
when:
  modality: EEG
  intent: eeg.motor_imagery
  n_channels_gte: 32
  sfreq_gte: 200
then:
  - effect: set_param
    capability: ml.train_eval
    params: {model: svm, cv: 5}
priority: 65
evidence_level: B              # A/B/C/D
evidence:
  source: "内部基准：..."
  metric: "balanced_accuracy +0.031"
  sample_size: 24
provenance:
  author: rule-curator
  source: benchmark-2026-12
supersedes: null
effective_from: null
expires_at: null
risk: medium                   # low/medium/high
checksum: sha256:...
created_at: "2026-12-14T00:00:00+00:00"
```

### 6.2 允许的 effect 白名单

| effect | 语义 | 示例 |
|---|---|---|
| `prefer_capability` | 在某个 stage 优先某能力 | 低通道 EEG 优先 `artifact.regression` |
| `avoid_capability` | 回避某能力 | 低通道 EEG 回避 `artifact.ica` |
| `set_param` | 修改某能力参数 | HRV `remove_ectopic=true` |
| `require_step` | 要求计划包含某能力 | EEG 高工频要求 `filter.notch` |
| `forbid_step` | 禁止某能力（受保护能力除外） | 自定义数据禁止某滤波 |
| `route_hint` | 追加意图候选 | 目标含“因果”时补充 `eeg.causal` |
| `add_qc_check` | 追加工单式 QC 检查项 | ECG 节律复核 |
| `set_threshold` | 设置统计/QC 阈值 | 显著性阈值 |
| `note` | 只记录说明，不改流程 | 安全声明 |

**禁止**：`replace_pipeline`、`skip_selector`、`disable_qc`、`set_code`、`direct_plan`、`override_safety`、`write_file`。

### 6.3 状态机

```
draft
  └─ validate() → validated
       └─ evaluate() → evaluated (pass) / rejected (fail)
            └─ approve() → approved (risk=high 需 2 名审批人)
                 └─ activate(stage=shadow) → 规则进入影子评估（不影响计划）
                      └─ promote(canary, percent=10) → 部分 run 生效
                           └─ promote(active, percent=100) → 全部生效
                                ├─ monitor → 发现问题 → rollback(previous)
                                └─ retire (到期/替代)
```

### 6.4 校验（validate）

校验项：

1. `rule_id` 格式、状态、风险、证据等级合法；
2. `scope.modalities` 非空；`when`/`then` 非空；
3. 条件 DSL 合法（键、类型、正则）；
4. effect 在白名单；受保护能力不能被 `avoid/forbid`；
5. 引用的 capability 必须已注册；
6. `route_hint` 的 intent 必须存在；
7. `supersedes` 目标存在且同 `rule_id`；
8. 非 draft 规则 checksum 必须匹配；
9. 同一 `rule_id` 已存在时，必须显式 `supersedes`。

任何失败 → `proposal.status=rejected`，写审计，不创建版本。

### 6.5 评估（evaluate）

规则级回归用例（`rules/benchmarks/cases.json`）：

```json
{
  "case_id": "eeg_mi_high_channel_candidate",
  "context": {
    "run_id": "bench_eeg_mi_candidate",
    "signal_id": "eeg04",
    "modality": "EEG",
    "sfreq": 250.0,
    "n_channels": 32,
    "ch_names": ["Fp1", "..."],
    "goal": "EEG 运动想象分类",
    "intent_ids": ["eeg.motor_imagery"],
    "labels_present": true,
    "quality": {"line_noise_ratio": 0.03},
    "dataset_tags": ["demo"],
    "user_constraints": {}
  },
  "expected": [
    {"effect": "set_param", "target": "ml.train_eval", "params": {"model": "svm"}}
  ]
}
```

评估过程：

1. 对每个 case 分别用 active ruleset 与 candidate ruleset 跑 `RuleEngine.evaluate`；
2. 检查 expected effects 是否出现；
3. 统计 `routing_accuracy`、`baseline_accuracy`、`unexpected_effects`、`safety_violations`；
4. 通过条件：`safety_violations == 0`，`accuracy >= baseline`，`accuracy >= 0.8`；
5. 结果写入 proposal.evaluation，并可在报告中审阅。

> 这是“规则级”评估，不等同于完整管线指标评估。生产环境还应增加端到端 benchmark（同数据同 CV 比较新旧规则集的模型指标、统计功效、运行时间）。

### 6.6 冲突处理

冲突定义（同一 `(effect_kind, target)`）：

- `prefer A` vs `avoid A`；
- `require A` vs `forbid A`；
- `set_param target.key = v1` vs `v2`；
- `route_hint I1` vs `I2`；
- `set_threshold name = v1` vs `v2`。

优先级（从高到低）：

1. **硬安全约束**（不可被规则覆盖）；
2. **用户显式约束**；
3. `evidence_level`（A > B > C > D）；
4. `specificity`（条件叶子数越多越具体）；
5. `priority`（0–100）；
6. `created_at`（新版本优先）。

处理规则：

| 情况 | 处理 | 记录 |
|---|---|---|
| 高优先级 vs 低优先级矛盾 | 应用高优先级，低优先级记 `skipped: superseded` | trace |
| 同优先级矛盾 | **两者都不应用**，该 key 加入 blocked，保留基础行为 | `conflicts/*.json` + trace |
| 兼容重复（同值/不同 key） | 合并 | trace |
| 冲突导致计划可能不完整 | `needs_review=True`，报告/日志显式提示 | plan warnings |

关键点：**不会“最后写入者赢”**。同优先级冲突必须人工裁决，避免规则库静默漂移。

### 6.7 激活、灰度与回滚

- **shadow**：规则被评估并记录 `shadow_trace`，但不影响计划；用于观察“如果生效会怎样”。
- **canary**：按 `sha256(run_id + salt) % 100 < percent` 决定该 run 是否应用；默认 10%。
- **active**：全部 run 应用；`percent=100`。
- **rollback**：把 `active.json` 指针指回历史版本，不删除新版本；审计记录。
- **CAS**：`activate_version(expected_current=...)` 使用 `active.json` 当前版本做 compare-and-swap；并发写者会失败，不会覆盖。
- **原子写**：临时文件 + `os.replace`；文件锁 `.lock`；版本目录不可变。
- **hash 校验**：`load_active()` 重新计算规则 hash；与 `active.json` 不一致则拒绝启动。

### 6.8 审计

`audit/audit.jsonl` 每行：

```json
{
  "seq": 12,
  "at": "2026-12-14T14:07:53+00:00",
  "event": "rule.activate",
  "payload": {"proposal_id": "prop_...", "ruleset_version": "2026.12.14.2", "stage": "active"},
  "prev_hash": "...",
  "hash": "..."
}
```

`verify-audit` 重算整条链；任何一行被改/删/插入都会失败。

### 6.9 为什么规则不能绕过方法选择器

| 攻击/误用 | 拦截点 |
|---|---|
| 规则直接给出完整 pipeline | effect 白名单没有 `replace_pipeline`/`direct_plan` |
| 规则要求跳过选择器 | 没有 `skip_selector` effect；`AnalysisPlan` 只在 `MethodSelector.select` 构造 |
| 规则删除 QC | `qc.signal_quality` 受保护；`PlanBuilder` 再次校验 |
| 规则写 Python/文件 | `set_code`/`write_file` 被拒绝；规则只存 YAML/JSON |
| 规则静默改已有流程 | 任何规则变更都走 proposal → version；运行 pin hash；审计 |
| 规则同优先级覆盖 | 同优先级冲突两者都不生效 + 冲突记录 |
| 规则绕过审批 | `activate` 要求 `approved`（低风险自动激活需显式策略开启） |
| 规则污染其他模态 | 规则按 per-signal `SelectionContext` 评估；参数合并用 `current_effects` |

### 6.10 自更新示例（本仓库实际执行过）

```powershell
# 1) 提案
python -m biosig rules propose --file examples/rule_proposal.yaml `
  --proposer rule-curator --rationale "32通道运动想象基准显示RBF-SVM优于逻辑回归"

# 2) 校验
python -m biosig rules validate --id prop_3b524d5e99f3

# 3) 规则级评估（6 个 case，候选 1.0 vs 基线 0.8333，0 安全违规）
python -m biosig rules evaluate --id prop_3b524d5e99f3

# 4) 审批 + 影子
python -m biosig rules approve --id prop_3b524d5e99f3 --approver reviewer-a
python -m biosig rules activate --id prop_3b524d5e99f3 --approver reviewer-a --stage shadow

# 5) 灰度 10% → 全量
python -m biosig rules promote --stage canary --approver reviewer-a --percent 10
python -m biosig rules promote --stage active --approver reviewer-a

# 6) 审计链
python -m biosig rules verify-audit
```

结果：规则库当前 `active.json` 指向 `2026.12.14.2`，包含 `R-EEG-MI-SVM-001`；演示数据只有 8 通道，因此该规则不影响 8 通道 demo，但 32 通道测试用例会选中 `svm`。

---

## 7. 端到端示例调用链

### 7.1 请求

`examples/e2e_request.json`（由 `biosig demo` 生成）：

```json
{
  "request_id": "demo_multimodal_001",
  "goal": "请分析这组多模态生理信号：EEG 做左右手运动想象分类，并检验 C3/C4 的 Granger 因果连接；EMG 评估肌肉疲劳（中值频率是否随时间下降）；ECG 做心率变异性分析。输出图表、统计检验和可复现报告。",
  "signals": [
    {"signal_id": "eeg01", "path": "data/eeg_motor_imagery.npz"},
    {"signal_id": "emg01", "path": "data/emg_fatigue.npz"},
    {"signal_id": "ecg01", "path": "data/ecg_hrv.npz"}
  ],
  "seed": 42,
  "constraints": {"abort_on_ambiguous": false}
}
```

数据是用 `biosig.demo.generate_demo_dataset()` 生成的合成数据：

- EEG：8 通道，250 Hz，120 s，40 个 left/right 事件，含 alpha/mu、对侧 ERD、眼眨、50 Hz 工频；
- EMG：2 通道，1000 Hz，60 s，中值频率 120→60 Hz、RMS 上升；
- ECG：1 通道，500 Hz，120 s，RR 受 0.10 Hz 与 0.25 Hz 调制，133 个心搏。

### 7.2 实际调用链（函数级）

```
biosig.cli.main(["demo", ...])
└─ _cmd_demo
   ├─ generate_demo_dataset("examples/data")
   ├─ write_demo_request("examples/e2e_request.json", dataset)
   └─ Orchestrator().run(request, workdir="runs/demo")
      ├─ Orchestrator.plan_only(request, run_id)
      │  ├─ ingest.load_request(request)
      │  │  ├─ load_record(eeg01) -> Signal(8×30000, 250 Hz)
      │  │  ├─ load_record(emg01) -> Signal(2×60000, 1000 Hz)
      │  │  └─ load_record(ecg01) -> Signal(1×60000, 500 Hz)
      │  ├─ identification.identify(signals)
      │  │  ├─ identify_signal(eeg01) -> EEG 0.746
      │  │  ├─ identify_signal(emg01) -> EMG 0.820
      │  │  └─ identify_signal(ecg01) -> ECG 0.768
      │  ├─ intents.resolve_intents(goal, modalities, hints)
      │  │  └─ matches: eeg.motor_imagery, eeg.connectivity, eeg.causal,
      │  │               emg.fatigue, ecg.hrv
      │  ├─ RuleStore.load_active() -> 2026.12.14.2 / sha256:...
      │  ├─ for each signal:
      │  │  ├─ RuleEngine.evaluate(SelectionContext)
      │  │  └─ RuleEffectSet(require/params/route/prefer...)
      │  ├─ MethodSelector.select(request, identification, intents, signals)
      │  │  ├─ PlanBuilder.add(qc.signal_quality)
      │  │  ├─ add_eeg_preprocess -> bandpass/notch/reference/ICA
      │  │  ├─ build_eeg_motor_imagery -> welch/fooof/events/features/PCA/ML/attribution/calibration/CSP/CNN/stats
      │  │  ├─ build_eeg_causal -> epoch.fixed/granger/viz
      │  │  ├─ build_eeg_connectivity -> feature.connectivity/viz
      │  │  ├─ add_emg_preprocess -> bandpass/notch/emg_fatigue/trend/viz
      │  │  ├─ add_ecg_preprocess -> bandpass/notch/hrv/describe/viz
      │  │  ├─ _add_report_sink -> bundle.collect/report.export
      │  │  └─ finalize: refs / QC / protected / topological
      │  └─ AnalysisPlan (42 steps, ruleset pinned)
      ├─ ArtifactStore(workdir)
      ├─ for step in plan.steps:
      │  ├─ _resolve_inputs(step.inputs)
      │  ├─ capability.validate(inputs, params)
      │  ├─ capability.run(ctx, inputs, params)
      │  └─ store.put(f"{step.step_id}.{port}", value)
      ├─ store.write_json("results.json", ...)
      ├─ store.write_json("manifest.json", ...)
      └─ EventLogger.log("run.end")
```

### 7.3 计划片段

| step_id | capability | 输入 | 关键参数 | 为什么 |
|---|---|---|---|---|
| `..._qc_signal_quality_01` | `qc.signal_quality` | `source:eeg01` | `line_freq=50` | 所有模态先做质量评估 |
| `..._filter_bandpass_02` | `filter.bandpass` | `01.signal` | `0.5–45 Hz` | 保留脑电主频段 |
| `..._filter_notch_03` | `filter.notch` | `02.signal` | `50 Hz, Q=30` | 工频抑制 |
| `..._preprocess_reference_04` | `preprocess.reference` | `03.signal` | `average` | 减少参考公共成分 |
| `..._artifact_ica_05` | `artifact.ica` | `04.signal` | `n_components=7` | 去眼电/肌电伪迹 |
| `..._causal_granger_07` | `causal.granger` | `06.epochs` | `C3/C4, maxlag=5` | 因果方向 |
| `..._tf_welch_09` | `tf.welch` | `05.signal` | `nperseg=1024` | PSD 概览 |
| `..._feature_fooof_11` | `feature.fooof` | `09.spectral` | `1–45 Hz` | 1/f 与峰值分离 |
| `..._epoch_events_12` | `epoch.events` | `05.signal` | `-0.5–1.5 s` | 事件锁时分段 |
| `..._feature_spectral_13` | `feature.spectral` | `12.epochs` | 5 频段 | 频域特征 |
| `..._feature_time_domain_14` | `feature.time_domain` | `12.epochs` | Hjorth+熵 | 时域/复杂度 |
| `..._feature_merge_15` | `feature.merge` | `13/14.features` | — | 合并 176 维 |
| `..._ml_train_eval_18` | `ml.train_eval` | `15.features` | `logreg, cv=5, PCA in CV` | 分类评估 + Brier/ECE |
| `..._explain_attribution_21` | `explain.attribution` | `15.features`, `18.model` | permutation | 归因/稳定性 |
| `..._viz_calibration_22` | `viz.calibration` | `18.model` | 8 bins | 校准曲线 |
| `..._ml_spatial_eval_23` | `ml.spatial_eval` | `12.epochs` | CSP, cv=5 | 空间滤波基线 |
| `..._dl_cnn_24` | `dl.cnn` | `12.epochs` | 1D CNN | 原始波形基线 |
| `..._stats_permutation_test_26` | `stats.permutation_test` | `15.features` | `500 perm, FDR` | 逐特征检验 |
| `..._feature_connectivity_27` | `feature.connectivity` | `06.epochs` | `wPLI 8–13 Hz` | 功能连接 |
| `..._feature_emg_fatigue_32` | `feature.emg_fatigue` | EMG 滤波信号 | `1 s, 50% overlap` | 疲劳斜率 |
| `..._stats_trend_33` | `stats.trend` | `32.features` | `EMG1 MF` | 趋势检验 |
| `..._feature_hrv_38` | `feature.hrv` | ECG 滤波信号 | `4 Hz 插值` | HRV 指标 |
| `..._bundle_collect_41` | `bundle.collect` | 24 个终端结果 | — | 汇总 |
| `..._report_export_42` | `report.export` | `41.bundle` | MD+HTML | 报告 + 合规/解释章节 |

> 完整 42 步列表见 `runs/demo/manifest.json`。

### 7.4 实际结果（2026-12-14 运行）

| 指标 | 值 |
|---|---|
| 识别 | EEG / EMG / ECG 全部正确 |
| 计划步骤 | 42 |
| 运行状态 | success |
| 识别置信度 | EEG 0.746 / EMG 0.820 / ECG 0.768 |
| EEG 分段 | 40 epochs（0 dropped） |
| EEG 特征 | 176 维（80 频域 + 96 时域） |
| 分类 LogReg | accuracy = 1.00（合成数据，仅验证链路） |
| CSP | accuracy = 0.95（每折内拟合） |
| 原始波形 1D CNN | accuracy = 0.65（小样本基线） |
| 神经网络 MLP | accuracy = 0.975 |
| FOOOF | exponent ≈ 1.02；5 个峰值 |
| 概率校准 | Brier = 0.007；ECE = 0.045 |
| 置换检验 | 176 个特征，最小 p=0.002，最小 FDR q=0.016 |
| wPLI 平均强度 | 0.176 |
| Granger | max F=8.00，min p=0.0011（C3/C4，2 s 窗，5 阶） |
| EMG 中值频率斜率 | −0.999 Hz/s（R²=0.999） |
| EMG 趋势检验 | p=0.002 |
| ECG 心搏 | 133，平均心率 66.8 bpm |
| 合规 | COBIDAS/TRIPOD 章节；缺失项显式列出 |
| 产物 | `report.md`、`report.html`、`results.json`、`manifest.json`、9 张图 |

> 合成数据的分类 100% 不代表真实数据性能；它只证明“模态识别 → 计划 → 执行 → 指标 → 报告”链路闭合。

### 7.5 失败/降级示例

- **ICA 不收敛**：`artifact.ica` 抛 `SkipStep`；由于它是 `signal→signal` 单端口，编排器把输入信号透传为该步输出，`StepRecord.status="skipped"`，下游继续；manifest notes 记录原因。
- **无事件但意图要求分类**：`epoch.events` 抛 `SkipStep`；下游 `feature.*` / `ml` 依赖缺失 → 对应步骤 failed 或 skipped；计划仍保留 `qc`/`psd` 分支；报告说明“监督分支未执行”。
- **规则同优先级冲突**：`RuleEngine` 两都不应用，`needs_review=True`，写 `rules/conflicts/*.json`；计划仍由基础模板生成。
- **规则 hash 被篡改**：`RuleStore.load_active()` 抛 `RuleStoreError`，拒绝用被改规则运行。

---

## 8. 扩展与替换指南

### 8.1 新增一个能力

```python
from biosig.capabilities.util import BaseCapability
from biosig.contracts import CapabilitySpec, PortSpec
from biosig.registry import register

@register("feature.my_feature")
class MyFeature(BaseCapability):
    spec = CapabilitySpec(
        name="feature.my_feature",
        version="1.0.0",
        title="我的特征",
        description="...",
        stage="feature",
        modalities=("EEG",),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段")},
        output_ports={"features": PortSpec("features", "features", True, "特征")},
        params_schema={"type": "object", "properties": {}, "additionalProperties": False},
    )

    def run(self, ctx, inputs, params):
        ...
        return ModuleResult(outputs={"features": fs})
```

然后在模板中 `builder.add("feature.my_feature", ...)` 或在规则中用 `require_step`。不需要改编排器。

### 8.2 替换已有能力

保持 `name` 和新实现的端口/参数兼容，替换注册项即可；或在模板中改用新名字并保留旧实现。

### 8.3 新增模态

1. `contracts.MODALITIES` 增加；
2. `identification.py` 增加通道名/特征评分；
3. `intents.py` 增加意图；
4. `planner.py` 增加模板；
5. 新增能力实现。

### 8.4 接入真实设备格式

在 `ingest.py` 增加 reader，返回 `Signal`：

```python
def _load_edf(path, record):
    raw = mne.io.read_raw_edf(path, preload=True)
    return Signal(raw.get_data(), raw.info["sfreq"], raw.ch_names, "uV", "EEG", record.signal_id)
```

### 8.5 替换为分布式执行

`AnalysisPlan` 是纯数据；可以用 Argo/Prefect 把每个 `StepSpec` 映射为任务，`inputs` 作为依赖；产物存对象存储。保持 `manifest` 结构即可。

---

## 9. 验收对照

| 验收要求 | 交付物 | 证据 |
|---|---|---|
| 覆盖全部指定模块 | M1-M4、M5-M14、M18 | 第 1 节表；`biosig/capabilities` 81 个能力（50 原始 + 31 新增/升级） |
| 覆盖补充项 | QC、伪迹、分段、特征、统计、可视化、报告、接入 | 第 1/5 节；`qc/artifact/epoch/feature/stats/viz/report` |
| 每个模块输入输出无歧义 | 第 3/4 节 + JSON Schema + 代码 dataclass | `schemas/*.json`、`contracts.py` |
| 一次示例看出完整调用路径 | 第 7 节 + `runs/demo/manifest.json` | 42 步实际运行、指标、图、报告 |
| 自更新规则写入/生效清楚 | 第 6 节 + `docs/01-rule-governance.md` | 提案/校验/评估/审批/影子/灰度/回滚/审计 |
| 规则不能绕过选择器 | 6.9 + 测试 | `test_bypass_effect_is_rejected` 等 |
| 规则不能无记录改流程 | 版本目录不可变 + audit + pin hash | `test_version_activation_rollback_and_audit` |
| 可单独替换模块 | 注册表 + 端口契约 | 第 8 节；`registry.py` |
| 可运行 | `python -m biosig demo` | 54/54 测试通过 |

---

## 10. 风险、限制与后续工作

1. **真实数据性能**：合成数据的高准确率不能外推；真实 EEG 需要受试者分组 CV、伪迹标签、跨设备校准。
2. **因果假设**：Granger 依赖平稳/线性 VAR；转移熵对分箱敏感；不能把预测性因果当物理因果。
3. **HRV 边界**：房颤/频发早搏时 RR 校正可能失效；需要节律审查与医生复核。
4. **ICA 边界**：低通道、秩亏、非平稳伪迹效果有限；生产可换 ICLabel/ASR。
5. **DL 参考实现**：sklearn MLP 只是基线；torch/braindecode 适配器需按同一端口实现，并保持 CV 契约。
6. **规则评估**：当前 benchmark 是规则级，不是完整管线统计功效评估；上线前应增加端到端 A/B。
7. **安全**：报告强制免责声明；ECG 不输出诊断结论；涉及患者数据时需伦理/隐私审查。
8. **可扩展格式**：EDF/BDF/CNT/WFDB 通过 reader 适配器接入；当前只内置 npz/npy/csv。

---

## 附录 A：关键文件索引

| 文件 | 作用 |
|---|---|
| `biosig/contracts.py` | 所有跨模块数据类型 |
| `biosig/registry.py` | 能力注册表 |
| `biosig/ingest.py` | 数据加载与格式分派 |
| `biosig/formats.py` | BIDS/EDF/BDF/WFDB 读写 |
| `biosig/identification.py` | 模态识别 |
| `biosig/intents.py` | 意图目录/解析 |
| `biosig/planner.py` | 模板/选择器/DAG 校验 |
| `biosig/orchestrator.py` | 执行/失败处理/manifest |
| `biosig/rules/store.py` | 版本化规则库/锁/审计 |
| `biosig/rules/engine.py` | 规则评估/冲突/灰度 |
| `biosig/rules/governance.py` | 提案/校验/评估/审批/激活 |
| `biosig/capabilities/*.py` | 81 个能力（含 v0.2 新增/升级） |
| `rules/benchmarks/cases.json` | 规则回归用例 |
| `schemas/*.json` | 外部契约 |
| `skills/biosignal-analysis/SKILL.md` | DSH 技能入口 |
| `docs/01-rule-governance.md` | 规则治理细节 |
| `docs/02-method-catalog.md` | 方法矩阵与默认参数 |
| `docs/03-end-to-end.md` | 复现步骤与运行记录 |
| `docs/05-real-data-and-compliance.md` | BIDS/EDF/BDF/WFDB、COBIDAS、TRIPOD、AAMI、可解释性 |
