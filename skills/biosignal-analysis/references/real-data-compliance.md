# 真实数据与合规速查

## 数据格式（M0）

```python
from biosig.formats import read_edf, read_wfdb, read_bids
from biosig.formats import write_edf, write_bdf, write_wfdb, write_bids
```

- EDF/BDF。`read_edf(path, record)` 自动识别 BDF 的 24 位格式，事件从 EDF+ TAL 标注或侧车文件读取。
- WFDB。`read_wfdb("rec.hea", record)` 支持 16、212、80 格式，对 `.atr` 标注采用尽力解析。
- BIDS。`read_bids(directory)` 读取 `participants.tsv`、`channels.tsv`、`events.tsv` 和 `*_eeg.json`。

## 分析能力

- 源空间与空间预处理包括 `source.locate` 和 `preprocess.bad_channels/rest/csd`。
- 临床研究相关能力包括 `sleep.stage` 和 `seizure.detect`，仅作研究参考。
- 解码包括 `ml.spatial_eval`（CSP、FBCSP 和黎曼方法）及 `dl.cnn`。
- 伪迹与频谱包括 `artifact.asr/iclabel` 和 `feature.fooof/microstates`。
- 连接及因果分析包括 `stats.cluster_permutation`、`feature.directed_connectivity/graph_metrics`、`stats.connectivity_test` 和 `causal.discovery`。
- EMG 和 ECG 能力包括 `feature.emg_onset/mvc/hd_emg`、`feature.ecg_delineation` 和 `ecg.aami_eval`。
- 融合、解释与报告能力包括 `fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration` 和 `report.compliance`。

## 报告规则

- COBIDAS 与 TRIPOD 条目标记为 `present`、`partial` 或 `missing`，并列出所有缺失条目。
- 仅在点名 AAMI 时检查 `reference_labels`、`predicted_labels` 和 `r_peaks_s`。缺少必要输入时在交付原因中注明“未计算”。未点名时不展示 AAMI 栏目。
- 置换重要性全为零时，归因模块回退到 `univariate_f_score_fallback`。说明实际使用的方法，避免把回退指标解释为因果关系。
- 二分类模型提供预测概率时，报告 Brier 分数、ECE 和可靠性曲线。
- 只有实际运行 `ml.external_validate` 后才报告外部验证结果，否则将 TRIPOD T11 标记为缺失。
- 报告用于科研和工程分析，不作临床诊断或监管合规声明。

## 可选依赖

MNE、PyTorch、Braindecode、wfdb、fooof 和 networkx 为可选适配器。完整说明和适用边界见仓库中的 `docs/05-real-data-and-compliance.md`。
