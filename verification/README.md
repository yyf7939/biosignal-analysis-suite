# P1.5 独立科学验收集

本目录只做验证，不参与 `biosig` 运行时，也不修改应用代码、根 README 或 CI。
验证对象是已经保存的运行证据（`runs/` 下的产物）和四类公开/授权数据；原始受试者数据
不会被复制进本目录。

## 1. 目标与边界

- **独立**：L1/L2 不导入 `biosig`；EEGMAT 聚合、Eye State 清洗/滤波/ICA、
  HRV 公式、EMG 滤波与中值频率均由本目录的独立实现重算。L3 只调用一个应用契约
  （`biosig.paired.paired_spectral`）做小型代表例。
- **不重跑全量 EEGMAT**：完整 36 对直接读取 `eegmat_paired_final/` 的已保存谱产物，
  只重算聚合和配对统计。
- **不复用原始数据做版本管理**：`verification/` 不提交 `.edf/.dat/.atr/.arff/.xlsx/.npz`
  或大于 5 MB 的文件；只保存来源、SHA-256、期望值、容差和结果摘要。
- **缺证据显式标记**：必要证据缺失记为 `missing`，总状态为 `incomplete` 且退出码非零；
  外部 EMG 工作簿缺失记为 `skip`，仍检查已保存产物并明确写出原因。

## 2. 数据版本、来源与边界

| 域 | 版本/来源 | 许可 | 本验证使用的证据 |
|---|---|---|---|
| EEGMAT | PhysioNet *EEG During Mental Arithmetic Tasks* 1.0.0，<https://physionet.org/content/eegmat/1.0.0/> | ODC-By-1.0 | 72 个 EDF 的 `SHA256SUMS.txt`；`runs/new-real-data/eegmat_paired_final/` 的 36 对谱产物 |
| Eye State | UCI *EEG Eye State*，Oliver Roesler (2013)，<https://doi.org/10.24432/C57G7J> | CC-BY-4.0 | 原始 `EEG_Eye_State.arff`（SHA-256 `e6eccba0…`）、清洗 `eeg_eye_clean.npz`、58 窗 CSV/摘要、应用 Welch/ICA 产物 |
| ECG HRV | PhysioNet *MIT-BIH Arrhythmia Database* 1.0.0，record 100，<https://physionet.org/content/mitdb/1.0.0/> | ODC-By-1.0 | `100.hea/.dat/.atr`、`ecg_final2` 的 HRV 特征与统计产物 |
| EMG 真实 | Silva et al. (2024), *Biomedical Signal Processing and Control* 88:105635，<https://doi.org/10.1016/j.bspc.2023.105635> | CC0-1.0 | 外部 `ID 1.xlsx`（路径来自保存的 run manifest 或 `--emg-source`）及 `runs/real-data/sub-01/` 的 4 任务产物 |
| EMG 合成 | 本项目 `examples/data/emg_fatigue.npz` / `runs/demo` | 项目内合成数据 | 仅作“设计下降趋势可检出”的阳性对照，不是生理证据 |

数据来源和声明路径集中在 `datasets.json`，所有固定值在 `expected/`；期望值由本目录
生成时从保存产物和专家标注冻结，之后只读。

### 真实/合成边界

- 真实 EMG 只有 subject 1 的 4 个等长任务，每个任务 19 个 1 s 窗（50% 重叠，20–450 Hz，
  50 Hz 陷波）。验证只证明“窗口、滤波链、斜率符号和记录值可追溯”，**不**证明该受试者
  一定疲劳，也不把 4 个任务合并成疲劳结论。
- 合成 demo 的中值频率按设计从约 119 Hz 降到约 61 Hz；它只用于阳性对照。
- Eye State 的单位是未知的 `a.u.`，不是 `uV`；所有比较保留这一限制。

## 3. 三个验证层级

### L1 — 证据与来源

- 四个数据域的 `title/source/version/license/url` 完整；
- EEGMAT `SHA256SUMS.txt` 75 行（72 EDF + 3 元数据）逐文件校验；
- Eye State 原始 ARFF、清洗 NPZ 的固定 SHA-256；
- MIT-BIH `100.hea/.dat/.atr` 固定 SHA-256；
- 关键证据文件 32 个固定 SHA-256（`expected/evidence_sha256.json`）；
- manifest/status/步骤数/覆盖数：EEGMAT 578 步、72 signals、36 对；Eye State 12 步；
  HRV 8 步；EMG 4 个任务、19 窗/任务；
- 扫描 `verification/`，拒绝原始后缀或大于 5 MB 的文件。

### L2 — 独立数值复核

| 域 | 独立重算 | 主要容差 |
|---|---|---|
| EEGMAT | 从 72 个 spectral artifact 重新做去除 `A1-A2/A2-A1` 的通道均值；逐对差值；36 对的均值/SD（ddof=1）；与保存 `paired_spectral.json` 和 `expected/eegmat.json` 比较 | 绝对/相对 `1e-9`；360 个信号值、180 个差值、35 个组统计 |
| Eye State | 独立 ARFF 解析、4 个 spike 的线性插值、58 个 256 点窗、直接 DFT alpha、0.5–45 Hz/50 Hz notch/CAR/FastICA 13 成分/Welch 频带功率 | alpha `rtol=1e-11, atol=1e-6`；清洗 `atol=1e-12`；频带 `atol=1e-9` |
| ECG HRV | 独立 WFDB 16-bit 注释解析（2273 注释/2272 搏动/2271 RR）；独立时域/频域 HRV；Kubios 局部中值校正；与专家标注参考逐项比较 | 公式 `1e-9`；注释 F1 门槛 0.90；参考指标 `rtol=0.05` 且 `abs=5` |
| EMG | 从 CC0 工作簿重做 20–450 Hz + 50 Hz notch，1 s/50% 窗，Welch 中值频率与斜率；核对 4 个任务的 19 个窗和趋势方向；合成 NPZ 用同一独立实现复算 | 原始斜率 `rtol=1e-10, atol=1e-9`；窗时间 `1e-12`；斜率基线 `1e-9` |

### L3 — 小型代表例

只跑确定性小数据，纳入常规测试：

- 2 受试者配对谱契约，已知差值 `+2.0/+1.0`，期望组均值 `1.5`；
- 5 个 RR 的手算时域 HRV；
- 4 s 设计下降频率的 EMG，7 个窗，斜率应为负；
- 2×256 点 Eye State 窗，1 个 spike 应被检出且第 1 窗标记为 anomaly。

## 4. 命令

在仓库根目录运行：

```powershell
cd "<repo>"

# 常规测试：新增的 11 个 P1.5 小型代表例/政策测试不读 runs/
python -m unittest discover -s tests -v

# 全量验证（L1+L2+L3）
python -m verification --level all --evidence-root . --out verification/results

# 分层运行
python -m verification --level 1 --evidence-root . --out verification/results
python -m verification --level 2 --evidence-root . --out verification/results
python -m verification --level 3 --evidence-root . --out verification/results

# 外部 EMG 工作簿不在默认位置时
python -m verification --level all --evidence-root . --out verification/results `
  --emg-source "<data-dir>/ID 1.xlsx"

# 严格模式：把 warn 也当作失败
python -m verification --level all --evidence-root . --out verification/results --strict
```

输出：

- `verification/results/latest.json`：逐项检查、实际值、预期值、容差、发现；
- `verification/results/latest.md`：人读摘要；
- `verification/results/hrv_metric_diffs.csv`：12 项 HRV 的应用值、专家标注参考、差值；
- `verification/results/emg_task_directions.csv`：真实 4 任务斜率/方向；
- `verification/results/eegmat_group.csv`：5 个频带的 36 对组统计。

退出码：`0` = pass / pass_with_findings / pass_with_skips；`1` = fail 或 incomplete；
`2` = catalog/expected 文件无法加载。`--strict` 让 warn/skip 也返回非零。

**P1.5 时的环境记录**：完整 `unittest discover` 当时会运行一个既有测试
`test_figure_rules.FigureTests.test_output_contract_and_duplicates`，它把 PNG 写到系统
临时目录；在本次 DSH `workspace-write` 沙箱下该写入被拒绝，表现为 `PermissionError`
而非断言失败。新增的 11 项 P1.5 测试单独运行全绿；全量运行其余 109 项通过。该失败不是
本工单新增测试造成的，也没有修改应用代码或测试来绕过沙箱。该测试在后续并发修订后
已能通过；当前全量错误见下条。

P1.6 新增 24 项分组/时间与特征转发测试后，全量发现为 192 项（190 通过、1 skip、1 个并发新增
`test_schema_contracts` 的 `jsonschema` 缺失导入错误）；详见
[audits/P1.6-group-time-cv-evidence.md](audits/P1.6-group-time-cv-evidence.md)。

## 5. 当前固定结果（2026-12-17）

全量运行：**42 pass / 3 warn / 0 fail / 0 skip / 0 missing**，总状态
`pass_with_findings`，退出码 0。

### 科学验收状态

| 域 | 状态 | 说明 |
|---|---|---|
| EEGMAT 36 对 | 通过 | 36/36 对、72 信号、360 个频带值、180 个差值、35 个组统计精确复现 |
| Eye State 时序/预处理 | 通过 | 4 个异常样本、58 窗、41 个非混合窗、ICA `[1,6]`、70 个频带值 |
| EMG 真实窗口/方向 | 通过 | 4 任务 × 19 窗；CC0 工作簿重算 `max_abs_error=0`；合成数据另列 |
| ECG HRV | **未通过** | 保存 R 峰与专家标注不匹配；公式复算通过不构成 HRV 背书 |

HRV 复核细节见 [audits/P1.5-HRV-annotation-review.md](audits/P1.5-HRV-annotation-review.md)：
360 Hz 时间单位、样本 0 时间原点、搏动类型过滤、AUX 填充和 50 ms 匹配均已核对；
50 ms F1 为 `0.1345`，即使放宽到 250 ms 也只有 `0.612`。本次复核保留历史报告文件不变。

### 高严重度发现：HRV 的 R 峰来源与专家标注不一致

- 保存的 R 峰 2250 个，专家标注搏动 2272 个；
- 以 50 ms 最近邻匹配，保存峰覆盖率 `0.1351`、标注覆盖率 `0.1338`、F1 `0.1345`；
- 因而“用保存 RR 重算公式”可以通过（公式本身一致），但“用专家标注重算的 HRV”与保存
  指标相差很大。完整逐项差值见 `hrv_metric_diffs.csv`；摘要：

| 指标 | 应用保存值 | 专家标注参考 | 差值 |
|---|---:|---:|---:|
| mean_nn_ms | 772.68 | 796.80 | -24.12 |
| mean_hr_bpm | 77.65 | 75.30 | +2.35 |
| sdnn_ms | 182.24 | 38.45 | +143.79 |
| rmssd_ms | 77.13 | 31.95 | +45.18 |
| pnn50 | 39.90 | 7.49 | +32.41 |
| lf_hf_ratio | 5.96 | 0.25 | +5.71 |

`超容差` 的代码判据为：绝对差 `>5` 或相对差 `>5%`。`mean_hr_bpm` 为 `+2.35 bpm / 3.1%`，
未触发该判据，但仍列在差值表中供逐项审查。

**解释**：这是未通过独立专家参考的 HRV 结果，不能作为科学结论直接使用；需要先修正
R 峰检测/注释对齐，再重跑 HRV。本工单按要求没有修改应用代码。

### 中严重度发现：`ectopic_removed` 语义

保存元数据 `ectopic_removed=1762`，但 `rr_original_ms` 与 `rr_ms` 长度同为 2249，
没有 RR 间期被删除；1762 实际是 Kubios 局部中值**替换次数**。字段名有误导性，未改代码。

### 通过项

- EEGMAT：36/36 对、72/72 信号、360 个信号频带值、180 个差值、35 个组统计全部精确复现；
- Eye State：4 个异常样本、58 窗、41 个非混合窗 alpha（最大相对误差 `2.4e-15`）、
  清洗 NPZ 逐元素一致、ICA `[1,6]` 与 70 个频带功率精确复现；
- EMG：真实 4 任务 19 窗、斜率与趋势统计一致、CC0 工作簿原始重算 `max_abs_error=0`；
  合成阳性对照斜率为 `-0.999/-0.998 Hz/s`；
- L3：4 个代表例全部通过。

## 6. 文件说明

```text
verification/
  README.md                  # 本文件
  datasets.json              # 数据来源/版本/许可/路径/声明覆盖
  common.py                  # SHA-256、JSON、数组解码、容差
  checks.py                  # 检查记录与 pass/warn/fail/skip/missing 汇总
  evidence.py                # L1
  eegmat.py                  # L2 EEGMAT 36 对
  eye_state.py               # L2 Eye State 时序/清洗/预处理
  hrv.py                     # L2 MIT-BIH 注释解析与 HRV
  emg.py                     # L2 EMG 窗/趋势/真实-合成边界
  representative.py          # L3 小型代表例
  cli.py / __main__.py       # python -m verification
  expected/                  # 固定期望值、容差、证据 SHA-256
  .gitignore                 # 忽略 results*/ 与所有原始数据后缀
  results/                   # 运行后生成，不纳入版本管理
```

## 7. 已知限制

- EEGMAT 的 36 对是**已保存产物**的复核，不是从头重跑 EDF→PSD；若要验证分析实现本身，
  需另做小规模重跑或逐阶段对照。
- Eye State 的 alpha 是 0-start、256 点固定网格的描述性结果，对窗起点敏感；本验证不把
  它升级为推断统计。
- HRV 的高严重度发现意味着当前 HRV 数值不应直接用于论文/临床结论；本工单只报告，不修复。
- 真实 EMG 只覆盖 subject 1；4 个任务的方向不能外推为“该数据集普遍疲劳”。
- 许可证和版本来自数据集 README/请求元数据；若上游重新发布，需要更新 `datasets.json`
  与 `expected/evidence_sha256.json`，而不是放宽容差。
