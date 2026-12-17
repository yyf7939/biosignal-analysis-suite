# 实施清单：从合成链路到真实数据可用交付

状态图例：`pending` = 未开始；`in_progress` = 实施中；`done` = 已实现并通过测试；`deferred` = 无法完成并附原因/替代方案。

## A. 上一轮缺口清单（全部实现）

| # | 条目 | 能力 ID | 模块 | 插入位置 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| A1 | EEG 源成像 | `source.locate` | M9/M11 | 预处理/伪迹后，源空间特征/连接前 | numpy/scipy；模板 10-20 坐标 | done |
| A2 | 睡眠分期 | `sleep.stage` | M9/M13 | 30 s 分段后、报告前 | 现有特征/规则，无训练数据 | done |
| A3 | 癫痫检测 | `seizure.detect` | M9/M13 | 连续特征后、报告前 | numpy/scipy | done |
| A4 | CSP/FBCSP/Riemannian | `ml.spatial_eval` | M13 | epochs → CV 内空间滤波 → 分类 | numpy/scipy/sklearn | done |
| A5 | 原始波形 CNN | `dl.cnn` | M14 | epochs → 原始波形训练/评估 | 纯 numpy 实现 | done |
| A6 | ASR | `artifact.asr` | M7 | 滤波后、ICA/分段前 | numpy/scipy | done |
| A7 | 坏道插值 | `preprocess.bad_channels` | M5 | QC 后、参考/ICA 前 | numpy/scipy | done |
| A8 | REST 参考 | `preprocess.rest` | M5 | 参考阶段 | 模板 lead field | done |
| A9 | CSD/Laplacian | `preprocess.csd` | M5 | 参考后、特征前 | numpy/scipy | done |
| A10 | FOOOF/specparam | `feature.fooof` | M9/M11 | PSD 后、统计前 | numpy | done |
| A11 | EEG 微状态 | `feature.microstates` | M9/M10 | 固定窗分段后 | sklearn KMeans | done |
| A12 | Cluster-based permutation | `stats.cluster_permutation` | M15 | 特征/时频/连接后 | numpy | done |
| A13 | 有向/频域连接 | `feature.directed_connectivity` | M9/M12 | epochs/PSD 后 | numpy/scipy | done |
| A14 | 图论网络指标 | `feature.graph_metrics` | M9 | 连接矩阵后 | numpy | done |
| A15 | PCMCI/DYNOTEARS | `causal.discovery` | M12 | epochs 后 | numpy/scipy | done |
| A16 | EMG onset | `feature.emg_onset` | M9 | 预处理后 | numpy | done |
| A17 | EMG MVC 归一化 | `feature.emg_mvc` | M9 | 预处理后、特征前 | numpy | done |
| A18 | HD-EMG 分解 | `feature.hd_emg` | M9 | 预处理后 | sklearn FastICA | done |
| A19 | ECG P/QRS/T delineation | `feature.ecg_delineation` | M9 | ECG 滤波后 | numpy/scipy | done |
| A20 | 多模态融合 | `fusion.multimodal` | M4/M17 | 各模态特征/模型后 | numpy/sklearn | done |
| A21 | DL 数据增强 | `dl.augment` | M14 | CNN/MLP 训练前 | numpy | done |
| A22 | DL 域适应 | `dl.domain_adapt` | M14 | 训练/外部验证前 | numpy | done |
| A23 | DL 自监督预训练 | `dl.self_supervised` | M14 | CNN 训练前 | 纯 numpy 自编码器 | done |

## B. 上一轮“部分覆盖/可改进”（升级现有能力）

| # | 条目 | 能力 ID/模块 | 模块 | 插入位置 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| B1 | ICLabel 自动成分分类 | `artifact.iclabel` | M7 | ICA 后 | 启发式特征分类 | done |
| B2 | HRV 异位搏动/伪迹校正 | `feature.hrv`（升级） | M9 | R 峰后 | Task Force 指标 | done |
| B3 | ECG AAMI/MIT-BIH 评价 | `ecg.aami_eval` | M9/M13 | ECG 检测/分类后 | WFDB + 标注 | done |
| B4 | 连接矩阵显著性 | `stats.connectivity_test` | M9/M15 | 连接矩阵后 | 置换/替代数据 | done |
| B5 | ERP 成分检测/对齐 | `feature.erp_components` | M9 | epochs 后 | Woody/窗口搜索 | done |
| B6 | 嵌套交叉验证 | `ml.train_eval`（升级） | M13 | 模型评估 | sklearn GridSearchCV | done |
| B7 | 概率校准/不确定性 | `ml.train_eval` + `viz.calibration` | M13/M16 | 模型评估后 | Brier/ECE/温度缩放 | done |
| B8 | 可解释性归因 | `explain.attribution` | M13/M14/M17 | 模型后、报告前 | permutation/occlusion | done |
| B9 | 外部/跨数据集验证 | `ml.external_validate` | M13 | 训练模型后 | joblib 模型 | done |

## C. 标准与合规（本轮补入五项）

| # | 要求 | 能力/入口 | 模块 | 插入位置 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| C1 | BIDS-EEG / EDF/EDF+ / BDF / WFDB 读写 | `ingest.formats` + `load_record` | M0 | 接入层 | 纯 Python 解析器 | done |
| C2 | COBIDAS MEEG 报告 | `report.compliance` / `report.export` | M17 | 报告终段 | 计划/清单/缺失项 | done |
| C3 | AAMI EC57 / MIT-BIH 评价 | `ecg.aami_eval` | M9/M13 | ECG 检测/分类后 | 事件匹配/类别映射 | done |
| C4 | TRIPOD+AI 报告 | `report.compliance` / `report.export` | M13/M17 | 报告终段 | 模型/校准/亚组元数据 | done |
| C5 | 可解释性报告 | `explain.attribution` + `report.export` | M13/M14/M17 | 报告终段 | 归因/校准/稳定性 | done |

## D. 依赖取舍（实施前冻结）

- **必须引入**：无新增强制依赖。继续使用 `numpy/scipy/scikit-learn/matplotlib/PyYAML`。
- **纯 Python 替代**：
  - EDF/BDF/WFDB/BIDS：`struct` + `json` + `csv` + `numpy`，不引入 MNE/wfdb；
  - 源成像：单球/均匀介质 lead field + 最小范数/sLORETA，不引入 MNE；
  - 睡眠/癫痫：可解释规则/阈值 + 现有特征，不引入预训练模型；
  - CSP/FBCSP/Riemannian：numpy/scipy 广义特征值 + sklearn；
  - 原始波形 CNN：纯 numpy 卷积/池化/Adam；
  - FOOOF：numpy 稳健拟合；
  - 微状态：sklearn KMeans；
  - PCMCI/DYNOTEARS：numpy/scipy 简化实现；
  - AAMI：纯 Python 事件匹配 + WFDB 读取；
  - COBIDAS/TRIPOD：JSON/YAML 清单 + 报告渲染；
  - 解释性：permutation/occlusion + joblib 模型。
- **明确不引入**：MNE、torch、braindecode、wfdb、fooof、networkx、mne-icalabel。若后续需要生产级精度，再以适配器替换；当前接口保持可替换。

## E. 验收命令

```powershell
python -m unittest discover -s tests -v
python -m biosig catalog
python -m biosig demo --out runs/demo --regenerate
python -m biosig rules verify-audit
```

## F. 实施结果（本轮结束）

- 新增/升级能力：31 个；`catalog` 81 个；
- 测试：54/54（原始 12 不回归 + 新增 42）；
- demo：42/42 success；报告含 COBIDAS/TRIPOD/可解释性/AAMI 章节；
- 规则库：`2026.12.14.2`；`verify-audit` 通过；
- 无新增强制第三方依赖。

已知限制（不是 deferred，能力已实现但为简化/近似）：

- EDF+ 写入为“标准 EDF + events sidecar”，未写 TAL 注释通道；
- WFDB `.atr` 解析为 best-effort；不可识别时显式回退到 TSV/BIDS；
- 源成像为模板头模型，不是个体 MRI 定位；
- 睡眠/癫痫为规则基线，不是临床分类器；
- PCMCI/DYNOTEARS-lite、HD-EMG 分解为简化实现；
- AAMI 需要逐搏标注；demo 无标注时显式 missing；
- COBIDAS/TRIPOD 的 missing 项需研究设计与数据治理材料补齐。

## G. 真实数据验收（2026-12-15）

| 项 | 状态 | 证据 |
|---|---|---|
| M0 `.xlsx` 真实数据接入 | done | `read_emg_workbook()`；`runs/real-data/sub-01` 4 signals |
| 受试者 1 全 4 任务 DAG | done | 26 steps success；`runs/real-data/sub-01/report.html` |
| 30 受试者 BBS 回归 | done | 185 steps success；R²=-0.811；`runs/real-data/cohort-bbs/report.html` |
| COBIDAS/TRIPOD/可解释性/AAMI 章节 | done | 两份报告第 5/6/7 节；missing 显式 |
| 回归测试 | done | 54/54 |
| 能力目录 | done | 81 |

真实数据触发的修复：xlsx reader、xlsx 分派、识别 hint、generic 抑制、EMG 主动肌趋势、
cohort 模型（`ml.train_eval` 变参/聚合，不新增能力）、图名 sanitize、2D Hilbert 平滑、
回归归因、报告质量表/警告、合规 EMG 特征。详见 `docs/05-real-data-and-compliance.md` 第 11 节。