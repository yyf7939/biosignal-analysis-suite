# 更新日志（CHANGELOG）

本文档记录 BioSignal Analysis Suite 的版本演进与发布基线状态。版本号与 [`pyproject.toml`](pyproject.toml) 保持一致。

---

## [0.4.0] - 2026-12-29

- 新增可独立安装的 [bsstats](packages/bsstats/README.md) 和 `biosig stats`，支持历史结果只读提取、表格与内存特征组合、分层合并、推荐与手动指定、确认后执行和分方法交付状态。原有配对置换须核对逐行配对编号。
- 新增[显式信号专项](docs/19-method-routes.md)和 `biosig catalog --routes`。补充 ICLabel 和 HD-EMG 的 FastICA 未收敛处理，限制合规清单为明确调用，核对跨模态样本及外部验证的类别和特征顺序。
- 补充 EEG 通道高度相关提示，修复 BIDS 工频、事件解析、微伏阈值换算和 ERP 对比标签处理。拒绝截断的 EDF/BDF 记录。
- 更新安装与使用文档，加入 OpenNeuro ds003190 的预处理、功率谱和 ERP 差异波图。

- 新增[固定流程独立打包](docs/17-fixed-export.md)的查看、预览和构建命令。可从成功运行中组合基础指标与进阶方法，按需附带本地 wheel、图表和报告。独立包提供 Python 与命令行入口。
- 新增 [23 项按需启用的 fNIRS 方法](docs/12-fnirs-methods.md#专项选择)，涵盖任务、去噪、空间、连接、跨记录比较、同步及预测。GLM 与比较的推断需额外指定。
- 预览、报告和种子复用记录所选方法。复核事件映射、采集条件和跨记录输入，标明未交付项及依赖受阻原因。

## [0.3.0] - 桌面本地版本

- 新增 CW-fNIRS 读取、光学质控、条件换算、逐通道统计、图表及分析前预览。新增 h5py 依赖。
- 同名光学 JSON 纳入输入校验，复用与追加校验光学采集条件。修复源码目录误用其他已安装包版本的问题。
- [基础分析](docs/12-fnirs-methods.md#基础分析)介绍各处理步骤的输入条件与输出。

## [0.2.0] - 首个公开版本

### 分析能力与格式支持

- **多格式真实生理信号读写（M0）**：`biosig.formats` 提供 `read_edf` / `write_edf`、`read_bdf` / `write_bdf`、`read_wfdb` / `write_wfdb`、`read_bids` / `write_bids`，支持 BIDS 目录及侧车文件、EDF/EDF+、BDF 与 WFDB `.hea/.dat`（`.atr` 标注为 best-effort 解析）。
- **分析与合规能力**：
  - 源空间与空间预处理：`source.locate`、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd`
  - 临床研究脚手架：`sleep.stage`、`seizure.detect`（仅限规则基线/候选检测脚手架）
  - 解码与深度学习：`ml.spatial_eval`（CSP/FBCSP/Riemannian）、`dl.cnn`（纯 numpy 1D CNN）、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised`
  - 伪迹与频谱微状态：`artifact.asr`、`artifact.iclabel`、`feature.fooof`、`feature.microstates`
  - 网络与因果发现：`stats.cluster_permutation`、`feature.directed_connectivity`（PSI/PDC/DTF）、`feature.graph_metrics`、`stats.connectivity_test`、`causal.discovery`（PCMCI/DYNOTEARS-lite）
  - EMG / ECG 专用特征与评价接口：`feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval`（评价模块接口，当前未附带 AAMI 标准基准验证结果）
  - 融合、解释与合规：`fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance`（COBIDAS/TRIPOD 清单）
- **显式可选 EEG 模式（`metadata.eeg_optional`）**：
  - 仅通过请求 `metadata.eeg_optional` 显式启用的 4 项方法：`itpc`（Morlet ITPC）、`dfa`（DFA1）、`multitaper`（等权重 DPSS PSD，按需替换静态 Welch）及 `max_t`（`stats.max_t` 配对符号翻转 max-T 检验）。
  - 缺失必需输入时生成明确欠交付报告并按严格模式返回退出码 `2`；畸形配置在规划阶段失败。

### 编排、断点恢复与运行级溯源（Provenance）

- **运行级溯源（`biosig/provenance.py`）**：接入 `Orchestrator.run()`，在 `manifest.json` 与 `results.json` 中记录 `provenance`（`provenance/1`）及 `provenance_sha256`，覆盖代码来源（Git commit/dirty 或 wheel 内容摘要 `wheel:<digest>`）、运行环境、规则集版本与哈希、随机种子、输入文件流式 SHA-256 及 `Signal.events` 规范化哈希；不包含绝对路径或主机身份。
- **原子断点与安全恢复**：引入 `run_state.json`、`run.lock`、`checkpoints/*.json` 与内容寻址 `blobs/*.npy`（无 pickle），支持 `--resume ... --require-complete` 与显式 `--trust-model` 哈希复核。
- **配对运行与 QC 图件索引**：引入 `qc_record_index.json`、`qc_figure_index.json` 及离线导出子命令 `python -m biosig qc-figures`，默认仅对存在 QC 旗标或配对异常的记录生成 `qc_figures/` 附图。

### 打包、示例与发布文档

- **Wheel 封装与规则目录解析**：将 `biosig/resources/rules/`、`biosig/resources/schemas/`、`biosig/report_assets/` 与 `py.typed` 打包进 wheel；支持 `RuleStore(root=...)`、`BIOSIG_RULES_DIR`、源码 `rules/` 及平台用户数据目录的优先级解析。
- **三模态合成示例与公开预览**：[`examples/three_modality_examples.py`](examples/three_modality_examples.py)，提供 `prepare` / `preview` / `check` 子命令，并在 [`docs/previews/three-modality/index.html`](docs/previews/three-modality/index.html) 提供合成 EEG、EMG、ECG 桌面报告的脱敏缩略图预览与 `sources.json` 图源索引。
- **CI 与工程检查工具**：提供 `.github/workflows/ci.yml`（Windows/Linux × Python 3.11/3.13 矩阵配置）、`tools/ci_wheel_smoke.py`（源码树外 wheel 安装与冒烟）及 `tools/check_repo_policy.py`（隐私路径、密钥、未审定原始信号与大文件检查）。[查看 CI 结果](https://github.com/yyf7939/biosignal-analysis-suite/actions)。
- **发布级文档与声明**：完善 [`README.md`](README.md)、[`LICENSE`](LICENSE)（MIT，Copyright (c) 2026 yyf7939）、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)、[`skills/biosignal-analysis/references/method-matrix.md`](skills/biosignal-analysis/references/method-matrix.md) 与 [`docs/scientific-validation.md`](docs/scientific-validation.md)。

### 已知边界与未实现项

- **Bonferroni 校正不可用**：当前统计能力模块未提供独立的 Bonferroni 多重比较校正实现；默认组间检验采用 Benjamini-Hochberg FDR，配对可选采用 `stats.max_t`。
- **无临床或外部基准认证**：当前版本面向桌面研究与工程分析，未开展 AAMI 标准数据库基准评测、多中心外部队列验证或临床诊断有效性验证。
