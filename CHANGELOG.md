# 更新日志（CHANGELOG）

本文档记录 BioSignal Analysis Suite 的版本演进与发布基线状态。版本号与 [`pyproject.toml`](pyproject.toml) 保持一致。

---

## [0.2.0] - 发布基线（当前阶段）

### 新增能力与格式支持

- **多格式真实生理信号读写（M0）**：新增 `biosig.formats` 下的 `read_edf` / `write_edf`、`read_bdf` / `write_bdf`、`read_wfdb` / `write_wfdb`、`read_bids` / `write_bids`，支持 BIDS 目录及侧车文件、EDF/EDF+、BDF 与 WFDB `.hea/.dat`（`.atr` 标注为 best-effort 解析）；不新增强制第三方依赖。
- **31 项 v0.2 新增分析与合规能力**：
  - 源空间与空间预处理：`source.locate`、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd`
  - 临床研究脚手架：`sleep.stage`、`seizure.detect`（仅限规则基线/候选检测脚手架）
  - 解码与深度学习：`ml.spatial_eval`（CSP/FBCSP/Riemannian）、`dl.cnn`（纯 numpy 1D CNN）、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised`
  - 伪迹与频谱微状态：`artifact.asr`、`artifact.iclabel`、`feature.fooof`、`feature.microstates`
  - 网络与因果发现：`stats.cluster_permutation`、`feature.directed_connectivity`（PSI/PDC/DTF）、`feature.graph_metrics`、`stats.connectivity_test`、`causal.discovery`（PCMCI/DYNOTEARS-lite）
  - EMG / ECG 专用特征与评价接口：`feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval`（评价模块接口，当前未附带 AAMI 标准基准验证结果）
  - 融合、解释与合规：`fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance`（COBIDAS/TRIPOD 清单）
- **显式可选 EEG 模式（`metadata.eeg_optional`）**：
  - 新增仅通过请求 `metadata.eeg_optional` 显式启用的 4 项方法：`itpc`（Morlet ITPC）、`dfa`（DFA1）、`multitaper`（等权重 DPSS PSD，按需替换静态 Welch）及 `max_t`（`stats.max_t` 配对符号翻转 max-T 检验）。
  - 缺失必需输入时生成明确欠交付报告并按严格模式返回退出码 `2`；畸形配置在规划阶段失败。

### 编排、断点恢复与运行级溯源（Provenance）

- **运行级溯源（`biosig/provenance.py`）**：接入 `Orchestrator.run()`，在 `manifest.json` 与 `results.json` 中记录 `provenance`（`provenance/1`）及 `provenance_sha256`，覆盖代码来源（Git commit/dirty 或 wheel 内容摘要 `wheel:<digest>`）、运行环境、规则集版本与哈希、随机种子、输入文件流式 SHA-256 及 `Signal.events` 规范化哈希；不包含绝对路径或主机身份。
- **原子断点与安全恢复**：引入 `run_state.json`、`run.lock`、`checkpoints/*.json` 与内容寻址 `blobs/*.npy`（无 pickle），支持 `--resume ... --require-complete` 与显式 `--trust-model` 哈希复核。
- **配对运行与 QC 图件索引**：引入 `qc_record_index.json`、`qc_figure_index.json` 及离线导出子命令 `python -m biosig qc-figures`，默认仅对存在 QC 旗标或配对异常的记录生成 `qc_figures/` 附图。

### 打包、示例与发布文档

- **Wheel 封装与规则目录解析**：将 `biosig/resources/rules/`、`biosig/resources/schemas/`、`biosig/report_assets/` 与 `py.typed` 打包进 wheel；支持 `RuleStore(root=...)`、`BIOSIG_RULES_DIR`、源码 `rules/` 及平台用户数据目录的优先级解析。
- **三模态合成示例与公开预览**：新增 [`examples/three_modality_examples.py`](examples/three_modality_examples.py)，提供 `prepare` / `preview` / `check` 子命令，并在 [`docs/previews/three-modality/index.html`](docs/previews/three-modality/index.html) 提供合成 EEG、EMG、ECG 桌面报告的脱敏缩略图预览与 `sources.json` 图源索引。
- **CI 修复与工程检查工具**：提供 `.github/workflows/ci.yml`（Windows/Linux × Python 3.11/3.13 矩阵配置）、`tools/ci_wheel_smoke.py`（源码树外 wheel 安装与冒烟）及 `tools/check_repo_policy.py`（隐私路径、密钥、未审定原始信号与大文件检查）。**说明**：CI 修复已落地本地工作树，当前仓库不设远程且未推送，远程 CI 尚未运行。
- **发布级文档与声明**：完善 [`README.md`](README.md)、[`LICENSE`](LICENSE)（MIT，Copyright (c) 2026 yyf7939）、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)、[`skills/biosignal-analysis/references/method-matrix.md`](skills/biosignal-analysis/references/method-matrix.md) 与 [`docs/scientific-validation.md`](docs/scientific-validation.md)。

### 已知边界与未实现项

- **Bonferroni 校正不可用**：当前统计能力模块未提供独立的 Bonferroni 多重比较校正实现；默认组间检验采用 Benjamini-Hochberg FDR，配对可选采用 `stats.max_t`。
- **无临床或外部基准认证**：当前版本面向桌面研究与工程分析，未开展 AAMI 标准数据库基准评测、多中心外部队列验证或临床诊断有效性验证。
