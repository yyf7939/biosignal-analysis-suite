# 真实设备数据、标准与合规能力（v0.2）

本文记录从“合成数据链路验证”推进到“可读取真实设备数据、可按行业规范出具报告”的实现边界。
对应代码：`biosig/formats.py`、`biosig/capabilities/{advanced_artifact,spatial_advanced,clinical,
spectral_advanced,network_advanced,causal_advanced,emg_ecg_advanced,fusion_dl,explain_ml,compliance}.py`。

---

## 1. 依赖取舍（已冻结）

**没有新增任何强制第三方依赖。**

| 需求 | 选择 | 理由 |
|---|---|---|
| BIDS/EDF/BDF/WFDB | 纯 Python `struct/json/csv` + numpy | 避免 MNE/wfdb 安装；可测试、可移植 |
| 源成像 | 模板 10-20 + 单球径向偶极子 lead field + 最小范数/sLORETA | 不依赖个体 MRI；保持可解释的近似 |
| CSP/FBCSP/Riemannian | numpy/scipy 广义特征值 + sklearn | 无需 MNE |
| 原始波形 CNN | 纯 numpy 1D 卷积 + Adam | 无 torch 也能跑；保持可替换 |
| FOOOF/微状态 | numpy + sklearn KMeans | 无需 fooof |
| PCMCI/DYNOTEARS | numpy/scipy 简化实现 | 无因果发现库依赖 |
| 图指标 | 纯 numpy | 无需 networkx |
| AAMI | 纯 Python 事件匹配 + WFDB 读取 | 可离线评测 |

可选替换：MNE、torch/braindecode、wfdb、fooof、networkx。它们不是默认依赖；生产部署可替换实现，
只要保持 `CapabilitySpec` 端口与 `contracts.py` 类型。

---

## 2. M0：BIDS / EDF / BDF / WFDB

### 2.1 自动分派

`ingest.load_record()` / `load_records()`：

| 路径 | 行为 |
|---|---|
| `.edf` / `.bdf` | `formats.read_edf()`（BDF 24-bit 自动识别） |
| `.hea` | `formats.read_wfdb()`（`.dat` format 16/212/80） |
| 目录 | `formats.read_bids()`（`sub-*/**/*_eeg.edf|bdf|npz`） |
| `*_eeg.edf` | 同时读取 `_eeg.json`、`_channels.tsv`、`_events.tsv`、`participants.tsv` |
| `.npz/.npy/.csv` | 原有 loader |

### 2.2 BIDS 映射

- `channels.tsv`：`name/type/units/status` → `Signal.ch_names/units`；type 保留在 metadata；
- `events.tsv`：`onset/duration/trial_type/value` → `Event(onset,duration,label,value)`；
- `participants.tsv`：`participant_id/age/sex/group/handedness` → `Signal.metadata`；
- `*_eeg.json`：`SamplingFrequency/PowerLineFrequency/EEGReference` → metadata；
- `write_bids()`：写 `dataset_description.json`、`participants.tsv`、`sub-*/eeg/*_eeg.edf`、
  `_eeg.json`、`_channels.tsv`、`_events.tsv`。

### 2.3 EDF/EDF+/BDF

- 解析 256-byte 主头 + 256-byte/信号头；16-bit EDF、24-bit BDF；
- 物理量换算：`(digital - dmin) * (pmax-pmin)/(dmax-dmin) + pmin`；
- EDF+ `EDF Annotations` TAL 解析（onset/duration/label）；
- 事件 sidecar：`<file>.events.json`（写入/读取均支持）；
- 限制：未写 EDF+ 注释通道（写标准 EDF + sidecar）；厂商私有 header 字段只保留不解释。

### 2.4 WFDB

- `.hea` 记录行 + 信号行；`format 16/212/80`；
- `gain(baseline)/unit` 解析；
- `.atr` 采用 **best-effort** MIT-BIH 注释解析（常见符号映射）；若格式不识别则返回空事件，
  由 BIDS/TSV 或 `SignalRecord.events` 补充；
- `write_wfdb()` 写 format 16 `.hea/.dat`。

### 2.5 EMG/dynamometry Excel（本附件实际格式）

`read_emg_workbook()` 读取 `ID n.xlsx`：

- sheet `EMG_VL/BF/TA/LG` → 每个任务一个 `Signal`，4 通道 `VL/BF/TA/LG`；
- 采样率默认 2000 Hz（数据集 README），无 header，列顺序固定；
- 单位未在数据中给出：EMG 以 `uV`、DNM 以 `kgf` 推断，写入 `units_source`；
- 任务事件：`Event(onset=0, label="isometric_VL", duration=10s)`；
- `DNM` 读取为 metadata（mean/peak/min），不参与 EMG 特征；
- `Demographics.xlsx` 按 `ID n` 的第 n 行附加 `Age/Weight/Height/BBS Score`；
- 兼容 `EMB_TA` typo、5 s 短记录（ID 5/6）并记录 warnings。

队列 BBS 回归：`ml.train_eval` 的 `cohort=true` 模式接收多个 `FeatureSet`，
在 CV 内聚合成受试者级特征并附加 BBS；不新增能力 ID。

### 2.6 验收

`tests/test_advanced.py::FormatTests` 覆盖 EDF/BDF/WFDB/BIDS 往返；
真实附件 `ID 1.xlsx` 通过 `runs/real-data/sub-01` 手工验收。

---

## 3. 新增能力与插入位置（31 个）

| 能力 ID | 模块 | 插入位置 | 说明 |
|---|---|---|---|
| `source.locate` | M9/M11 | 预处理/伪迹后 | 模板头模型源成像 |
| `sleep.stage` | M9/M13 | 30 s 分段后 | Wake/N1/N2/N3/REM 规则基线 |
| `seizure.detect` | M9/M13 | 连续特征后 | 滑窗 z-score 事件检测 |
| `ml.spatial_eval` | M13 | epochs → CV | CSP/FBCSP/Riemannian |
| `dl.cnn` | M14 | epochs → CV | 纯 numpy 1D CNN |
| `artifact.asr` | M7 | 滤波后、ICA/分段前 | 子空间重建 |
| `artifact.iclabel` | M7 | ICA 后 | 启发式成分分类 |
| `preprocess.bad_channels` | M5 | QC 后、参考前 | RBF/最近邻插值 |
| `preprocess.rest` | M5 | 参考阶段 | REST 近似 |
| `preprocess.csd` | M5 | 参考后 | 局部 Laplacian |
| `feature.fooof` | M9/M11 | PSD 后 | exponent/offset/peaks |
| `feature.microstates` | M9/M10 | 固定窗后 | KMeans 微状态 |
| `stats.cluster_permutation` | M15 | 特征/时频/连接后 | cluster mass |
| `feature.directed_connectivity` | M9/M12 | epochs/PSD 后 | PSI/PDC/DTF/spectral Granger |
| `feature.graph_metrics` | M9 | 连接矩阵后 | 强度/聚类/路径/效率/sigma |
| `causal.discovery` | M12 | epochs 后 | PCMCI/DYNOTEARS-lite |
| `feature.emg_onset` | M9 | 预处理后 | 包络阈值 onset |
| `feature.emg_mvc` | M9 | 预处理后 | %MVC 归一化 |
| `feature.hd_emg` | M9 | 预处理后 | ICA+尖峰，MU 估计 |
| `feature.ecg_delineation` | M9 | ECG 滤波后 | P/QRS/T 边界 |
| `ecg.aami_eval` | M9/M13 | ECG 检测/分类后 | AAMI 事件匹配 |
| `fusion.multimodal` | M4/M17 | 各模态后 | 特征/晚融合 |
| `dl.augment` | M14 | 训练前 | 平移/噪声/缩放/dropout |
| `dl.domain_adapt` | M14 | 训练/外部验证前 | CORAL |
| `dl.self_supervised` | M14 | CNN 训练前 | 掩码线性自编码 |
| `feature.erp_components` | M9 | epochs 后 | N1/P300 + Woody |
| `ml.external_validate` | M13 | 模型后 | 外部数据评估 |
| `explain.attribution` | M13/M14/M17 | 模型后 | 置换/单变量归因 |
| `viz.calibration` | M16 | 模型后 | 可靠性曲线 |
| `report.compliance` | M17 | 报告终段 | COBIDAS/TRIPOD |
| `feature.hrv`（升级） | M9 | R 峰后 | Kubios 风格 RR 校正 |
| `ml.train_eval`（升级） | M13 | 模型评估 | nested CV、Brier/ECE |

> 共 31 个新增/升级能力；`biosig catalog` 当前列出 81 个能力（50 原始 + 31 新增/升级）。

---

## 4. COBIDAS MEEG 报告

`report.export` 自动调用 `compliance.build_cobidas()`，生成 10 个条目：

C01 研究设计/样本量/排除标准；C02 采集；C03 预处理；C04 分段；C05 特征/模型；
C06 统计/多重比较；C07 软件/版本；C08 数据/代码可获取性；C09 盲法/随机化；C10 局限性。

每个条目状态：

- `present`：计划/结果中有证据；
- `partial`：部分满足；
- `missing`：**显式列出**，不会静默省略。

本次 demo 的缺失项：C01、C08、C09（报告第 5 节列出）。

---

## 5. TRIPOD+AI 报告

`report.export` 自动调用 `compliance.build_tripod()`，生成 13 个条目：

T01 数据来源；T02 结局/标签；T03 预测因子；T04 样本量/事件数；T05 缺失值；
T06 数据划分/CV；T07 模型开发/超参数；T08 性能；T09 校准；T10 亚组/公平性；
T11 外部验证；T12 可解释性；T13 局限性/临床适用性。

- 校准：`ml.train_eval` 计算 Brier/ECE + 可靠性曲线；`viz.calibration` 出图；
- 可解释性：`explain.attribution` 输出归因/稳定性；`report.export` 渲染；
- 外部验证：`ml.external_validate` 入口；未执行时 T11 显式 `missing`；
- 亚组/公平性：当前数据没有年龄/性别/站点分层，T10 显式 `missing`。

---

## 6. AAMI EC57 / MIT-BIH 评价

`ecg.aami_eval`：

- MIT-BIH 符号 → AAMI 类别：
  - N：`N,L,R,e,j`
  - S：`A,a,J,S`
  - V：`V,E`
  - F：`F`
  - Q：`/,f,Q,?`
- 匹配窗口：默认 150 ms（可配 20–500 ms）；
- 输出每个类别的 TP/FP/FN、Se、PPV、FPR，以及总体 Se/PPV/FPR；
- 输入要求：`FeatureSet.metadata` 含 `reference_labels/predicted_labels/r_peaks_s`；
- MIT-BIH 信号读取：`read_wfdb()`；`.atr` 为 best-effort，无法识别时显式返回空事件并提示
  使用 BIDS/TSV 标注。

本次 demo 没有逐搏参考标注，报告第 7 节显式写“未计算”，不伪造指标。

---

## 7. 可解释性与校准

- `explain.attribution`：加载 `ModelResult.metadata.model_path`，做逐特征置换；
  若所有置换为 0（高冗余特征常见），回退到 **明确标注的** `univariate_f_score_fallback`，
  不把零值表伪装成模型归因；
- `viz.calibration`：二分类可靠性曲线；
- `ml.train_eval`：`nested_cv` 参数支持外层评估 + 内层 `GridSearchCV`；
- 报告第 6 节列归因/稳定性/校准，缺失时显式写 missing。

---

## 8. 架构约束保持

- M3 `MethodSelector` 仍是唯一 `AnalysisPlan` 构造者；
- 新能力全部通过 `@register` 注册，实现 `validate/run`，走 `PlanBuilder` 端口/DAG/QC 校验；
- 规则库不因本轮新增能力改变治理逻辑；`rules/active.json` 仍为 `2026.12.14.2`；
- `qc.signal_quality` 仍是硬性首步；
- 新能力默认 `optional` 或显式模板槽位，不会绕过 selector。

---

## 9. 验收命令

```powershell
python -m unittest discover -s tests -v       # 54/54
python -m biosig catalog                      # 81 capabilities
python -m biosig demo --regenerate            # 42 steps, report with compliance sections
python -m biosig rules verify-audit           # ok
```

---

## 10. 限制与后续

- EDF+ 写入为“标准 EDF + events sidecar”，未写 TAL 注释通道；
- WFDB `.atr` 为 best-effort；生产建议用 wfdb 库或 BIDS events 作为标注源；
- 源成像为模板头模型，不能替代个体 MRI/临床定位；
- 睡眠/癫痫为规则基线，需临床标注与外部验证；
- PCMCI/DYNOTEARS 为简化实现，不应作为最终因果结论；
- AAMI 评价需要逐搏参考标注；demo 数据没有，报告显式 missing；
- TRIPOD/COBIDAS 的 `missing` 项不是“已满足”，上线前需补齐研究设计与数据治理材料。

---

## 11. 真实附件验收（2026-12-15）

附件实际格式：`ID 1.xlsx` … `ID 30.xlsx` + `Demographics.xlsx`，不是 EDF/BDF/WFDB/BIDS。

- 每个 workbook：`DNM` + `EMG_VL/BF/TA/LG`；20001 行 × 4 列；2000 Hz（README）；
- ID 5/6 的 VL/BF 仅 10001 行（5 s）；ID 6 的 TA sheet 名为 `EMB_TA`（已兼容）；
- EMG 单位未在数据中给出，推断 `uV`；DNM 推断 `kgf`；
- 无事件/起始标记，按 sheet 任务生成 `onset=0, duration≈10 s` 的事件；
- BBS 30 人，32–56（均值 50.87，SD 5.94）；无逐 trial 标签。

运行结果：

| 运行 | 数据 | 规模 | 结果 |
|---|---|---|---|
| `runs/real-data/sub-01` | 受试者 1，4 个任务 | 4 signals，26 steps | success；4 张疲劳图；QC/趋势/合规；无 ECG/标签，ML/AAMI 显式 missing |
| `runs/real-data/cohort-bbs` | 30 受试者，EMG_TA | 30 signals，185 steps | success；BBS 回归 R²=-0.811，MAE=6.26，RMSE=7.86；归因 16 特征 |

报告：
- `runs/real-data/sub-01/report.html`
- `runs/real-data/cohort-bbs/report.html`

真实数据触发的最小修复：

- `biosig/formats.py`：新增 `read_emg_workbook()`，映射 sheet/通道/采样率/单位和 DNM 元数据；兼容 `EMB_TA`/短记录；
- `biosig/ingest.py`：`.xlsx` 分派；一个 workbook → 多个 `Signal`；
- `biosig/orchestrator.py`：无 metadata hint 时使用 M0 模态作为识别 hint；
- `biosig/intents.py`：有专用意图时不再附加 `generic.explore`；新增 `emg.cohort_risk`；
- `biosig/planner.py`：EMG 趋势选任务主动肌；cohort 模型由 M3 追加 `ml.train_eval` 多输入聚合（不新增能力 ID）；
- `biosig/capabilities/ml.py`：`cohort=true` 受试者级聚合 + 回归；回归模型 path/y_true；变参输入；
- `biosig/capabilities/features.py`：EMG 特征附带 subject/task/signal_id；
- `biosig/capabilities/timefreq.py`：2D Hilbert 平滑逐行卷积；
- `biosig/capabilities/viz.py`：图名 sanitize，避免 `::` 在 Windows 非法及多信号覆盖；
- `biosig/capabilities/explain_ml.py`：回归归因用 R²；
- `biosig/capabilities/report.py`：质量表补采样率/单位/事件数；合规 C05/T03 识别 EMG 特征。

未引入新依赖；`openpyxl` 为环境已有，用于 `.xlsx`。