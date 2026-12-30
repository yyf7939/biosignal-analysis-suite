# 功能实施与验收清单

状态分为未开始（`pending`）、实施中（`in_progress`）、已完成（`done`）和暂缓（`deferred`）。已完成表示已实现并通过对应测试，暂缓项需注明原因和替代方案。

## A. 能力条目

| # | 条目 | 能力 ID | 模块 | 插入位置 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| A1 | EEG 源成像 | `source.locate` | M9/M11 | 预处理/伪迹后，源空间特征/连接前 | NumPy/SciPy；模板 10-20 坐标 | 已完成 |
| A2 | 睡眠分期 | `sleep.stage` | M9/M13 | 30 s 分段后、报告前 | 现有特征/规则，无训练数据 | 已完成 |
| A3 | 癫痫检测 | `seizure.detect` | M9/M13 | 连续特征后、报告前 | NumPy/SciPy | 已完成 |
| A4 | CSP/FBCSP/黎曼几何 | `ml.spatial_eval` | M13 | 分段 → CV 内空间滤波 → 分类 | NumPy、SciPy 和 scikit-learn | 已完成 |
| A5 | 原始波形 CNN | `dl.cnn` | M14 | 分段 → 原始波形训练/评估 | 纯 NumPy 实现 | 已完成 |
| A6 | ASR | `artifact.asr` | M7 | 滤波后、ICA/分段前 | NumPy/SciPy | 已完成 |
| A7 | 坏道插值 | `preprocess.bad_channels` | M5 | QC 后、参考/ICA 前 | NumPy/SciPy | 已完成 |
| A8 | REST 参考 | `preprocess.rest` | M5 | 参考阶段 | 模板导联场 | 已完成 |
| A9 | CSD/拉普拉斯 | `preprocess.csd` | M5 | 参考后、特征前 | NumPy/SciPy | 已完成 |
| A10 | FOOOF/specparam | `feature.fooof` | M9/M11 | PSD 后、统计前 | NumPy | 已完成 |
| A11 | EEG 微状态 | `feature.microstates` | M9/M10 | 固定窗分段后 | scikit-learn K 均值聚类 | 已完成 |
| A12 | 簇置换检验 | `stats.cluster_permutation` | M15 | 特征/时频/连接后 | NumPy | 已完成 |
| A13 | 有向/频域连接 | `feature.directed_connectivity` | M9/M12 | 分段/PSD 后 | NumPy/SciPy | 已完成 |
| A14 | 图论网络指标 | `feature.graph_metrics` | M9 | 连接矩阵后 | NumPy | 已完成 |
| A15 | PCMCI/DYNOTEARS | `causal.discovery` | M12 | 分段后 | NumPy/SciPy | 已完成 |
| A16 | 肌电激活起点 | `feature.emg_onset` | M9 | 预处理后 | NumPy | 已完成 |
| A17 | EMG MVC 归一化 | `feature.emg_mvc` | M9 | 预处理后、特征前 | NumPy | 已完成 |
| A18 | HD-EMG 分解 | `feature.hd_emg` | M9 | 预处理后 | scikit-learn FastICA | 已完成 |
| A19 | ECG P/QRS/T 边界定位 | `feature.ecg_delineation` | M9 | ECG 滤波后 | NumPy/SciPy | 已完成 |
| A20 | 多模态融合 | `fusion.multimodal` | M4/M17 | 各模态特征/模型后 | NumPy/scikit-learn | 已完成 |
| A21 | DL 数据增强 | `dl.augment` | M14 | CNN/MLP 训练前 | NumPy | 已完成 |
| A22 | DL 域适应 | `dl.domain_adapt` | M14 | 训练/外部验证前 | NumPy | 已完成 |
| A23 | DL 自监督预训练 | `dl.self_supervised` | M14 | CNN 训练前 | 纯 NumPy 自编码器 | 已完成 |

## B. 改进

| # | 条目 | 能力 ID/模块 | 模块 | 插入位置 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| B1 | ICLabel 自动成分分类 | `artifact.iclabel` | M7 | ICA 后 | 启发式特征分类 | 已完成 |
| B2 | HRV 异位搏动/伪迹校正 | `feature.hrv`（升级） | M9 | R 峰后 | 工作组指标 | 已完成 |
| B3 | ECG AAMI/MIT-BIH 评价 | `ecg.aami_eval` | M9/M13 | ECG 检测/分类后 | WFDB + 标注 | 已完成 |
| B4 | 连接矩阵显著性 | `stats.connectivity_test` | M9/M15 | 连接矩阵后 | 置换/替代数据 | 已完成 |
| B5 | ERP 成分检测/对齐 | `feature.erp_components` | M9 | 分段后 | Woody/窗口搜索 | 已完成 |
| B6 | 嵌套交叉验证 | `ml.train_eval`（升级） | M13 | 模型评估 | scikit-learn `GridSearchCV` | 已完成 |
| B7 | 概率校准/不确定性 | `ml.train_eval` + `viz.calibration` | M13/M16 | 模型评估后 | Brier/ECE/温度缩放 | 已完成 |
| B8 | 可解释性归因 | `explain.attribution` | M13/M14/M17 | 模型后、报告前 | 置换与遮挡 | 已完成 |
| B9 | 外部/跨数据集验证 | `ml.external_validate` | M13 | 训练模型后 | `joblib` 模型 | 已完成 |

## C. 标准与合规

| # | 要求 | 能力/入口 | 模块 | 插入位置 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| C1 | BIDS-EEG / EDF/EDF+ / BDF / WFDB 读写 | `ingest.formats` + `load_record` | M0 | 接入层 | 纯 Python 解析器 | 已完成 |
| C2 | COBIDAS MEEG 报告 | `report.compliance` / `report.export` | M17 | 报告终段 | 计划/清单/缺失项 | 已完成 |
| C3 | AAMI EC57 / MIT-BIH 评价 | `ecg.aami_eval` | M9/M13 | ECG 检测/分类后 | 事件匹配/类别映射 | 已完成 |
| C4 | TRIPOD+AI 报告 | `report.compliance` / `report.export` | M13/M17 | 报告终段 | 模型/校准/亚组元数据 | 已完成 |
| C5 | 可解释性报告 | `explain.attribution` + `report.export` | M13/M14/M17 | 报告终段 | 归因/校准/稳定性 | 已完成 |

## D. 依赖取舍（实施前冻结）

- **运行依赖**：`numpy/scipy/scikit-learn/matplotlib/PyYAML`。
- **纯 Python 替代**：
  - EDF/BDF/WFDB/BIDS：`struct` + `json` + `csv` + `numpy`，不引入 MNE/wfdb；
  - 源成像：单球/均匀介质导联场 + 最小范数/sLORETA，不引入 MNE；
  - 睡眠/癫痫：可解释规则/阈值 + 现有特征，不引入预训练模型；
  - CSP/FBCSP/黎曼几何：NumPy/SciPy 广义特征值 + scikit-learn；
  - 原始波形 CNN：纯 NumPy 卷积/池化/Adam；
  - FOOOF：NumPy 稳健拟合；
  - 微状态：scikit-learn K 均值聚类；
  - PCMCI/DYNOTEARS：NumPy/SciPy 简化实现；
  - AAMI：纯 Python 事件匹配 + WFDB 读取；
  - COBIDAS/TRIPOD：JSON/YAML 清单 + 报告渲染；
  - 解释性：置换与遮挡 + `joblib` 模型。
- **明确不引入**：MNE、PyTorch、Braindecode、wfdb、fooof、networkx、mne-icalabel。若后续需要生产级精度，再以适配器替换；当前接口保持可替换。

## E. 验收命令

```powershell
python -m unittest discover -s tests -v
python -m biosig catalog
python -m biosig demo --out runs/demo --regenerate
python -m biosig rules verify-audit
```

## F. 实施结果

- 能力：31 个；`catalog` 81 个；
- 测试入口：`python -m unittest discover -s tests -v`；
- 演示流程：42/42 成功；报告含 COBIDAS/TRIPOD/可解释性/AAMI 章节；
- 规则库：`2026.12.14.2`；`verify-audit` 通过；
- 可选分析依赖见 `pyproject.toml`。

以下功能采用简化实现，使用时需留意适用范围。

- WFDB 的 `.atr` 文件只支持部分注释格式，无法识别时需核对 TSV 或 BIDS 事件。
- WFDB `.atr` 仅支持部分注释格式；不可识别时显式回退到 TSV/BIDS；
- 源成像为模板头模型，不是个体 MRI 定位；
- 睡眠/癫痫为规则基线，不是临床分类器；
- PCMCI/DYNOTEARS-lite、HD-EMG 分解为简化实现；
- AAMI 需要逐搏标注；演示流程无标注时明确标出缺失项；
- COBIDAS/TRIPOD 的缺失项需研究设计与数据治理材料补齐。

## G. 真实数据验收

| 项 | 状态 | 证据 |
|---|---|---|
| M0 `.xlsx` 真实数据接入 | 已完成 | `read_emg_workbook()`；`runs/real-data/sub-01` 4 条信号 |
| 受试者 1 全 4 任务 DAG | 已完成 | 26 个步骤均成功；`runs/real-data/sub-01/report.html` |
| 30 受试者 BBS 回归 | 已完成 | 185 个步骤均成功；R²=-0.811；`runs/real-data/cohort-bbs/report.html` |
| COBIDAS/TRIPOD/可解释性/AAMI 章节 | 已完成 | 两份报告第 5/6/7 节；已标明缺失项 |
| 回归测试 | 已完成 | 54/54 |
| 能力目录 | 已完成 | 81 |

实际数据暴露的问题包括 Excel 读取与分派、模态提示、通用任务误触发、肌电主动肌趋势识别，以及
队列模型（`ml.train_eval` 变参/聚合，不新增能力）、清理图名中的非法字符、2D 希尔伯特平滑、
回归归因、报告质量表/警告、合规 EMG 特征。详见 `docs/05-real-data-and-compliance.md` 第 11 节。
