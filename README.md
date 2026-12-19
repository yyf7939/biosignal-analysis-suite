# BioSignal Analysis Suite

面向 EEG / EMG / ECG 的模块化桌面生理信号分析 skill/agent 体系（版本 `0.2.0`，[MIT License](LICENSE)）：用户给出信号文件与分析目的，系统自动完成
**模态识别 → 意图解析 → 方法选择 → 流程编排 → 执行 → 统计 → 报告**，并把每次运行固定到可审计的规则集版本与运行级溯源（provenance）摘要。

- **定位与用途**：本地桌面研究与工程可复现分析工具；**不构成医疗器械，不用于临床诊断，ECG/EEG 自动分析结果不能替代合格医师判读**。
- **目标运行平台**：**DeepSeek Harness（DSH）** skill/agent；执行后端为 Python 3.11+（支持 Windows 与 Linux/macOS）。
- **skill 入口**：[`skills/biosignal-analysis/SKILL.md`](skills/biosignal-analysis/SKILL.md)。
- **路径约定**：文档与命令统一使用跨平台正斜杠（`/`）与仓库相对路径；

> 相关发布文档：[`CHANGELOG.md`](CHANGELOG.md) | [`LICENSE`](LICENSE) | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | [方法矩阵](skills/biosignal-analysis/references/method-matrix.md) | [科学验证状态与局限性](docs/scientific-validation.md)

---

## 1. 安装、资源与快速开始

运行环境要求 **Python 3.11+**，核心运行依赖为 `numpy>=1.26`、`scipy>=1.11`、`scikit-learn>=1.4`、`matplotlib>=3.8`、`PyYAML>=6.0`（见 [`pyproject.toml`](pyproject.toml)）。

- 读取 `.xlsx` 工作簿需要可选依赖 `openpyxl>=3.1`（`excel` extra），基础分析与报告导出不依赖它。
- 运行 Schema 契约校验需要 `jsonschema>=4.0`（`dev` extra）。
- 可选生态适配器：`mne>=1.6`（`mne` extra）、`torch>=2.2` 与 `braindecode>=0.8`（`deep` extra）；三模态预览缩略图导出另需 `Pillow`。

### 1.1 从源码环境安装（Windows / Linux）

```bash
# 1. 创建并激活虚拟环境
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/Activate.ps1
# Linux / macOS bash:
# source .venv/bin/activate

# 2. 安装运行与校验依赖
python -m pip install --upgrade pip
python -m pip install -r requirements.txt jsonschema
```

### 1.2 从 Wheel 构建安装、包内资源与可选依赖

```bash
# 构建本地 wheel 并安装（Windows / Linux 均适用）
python -m pip install build
python -m build --wheel --outdir dist
python -m pip install dist/biosignal_analysis_suite-0.2.0-py3-none-any.whl

# 如需读取 Excel，安装本地 wheel 的 excel 扩展
python -m pip install "dist/biosignal_analysis_suite-0.2.0-py3-none-any.whl[excel]"
```

wheel 包内包含以下只读资源：

- `biosig/resources/rules/`：不可变基础规则 `2026.12.14.1`、`2026.12.14.2`、active、seed、benchmarks；
- `biosig/resources/schemas/`：request / plan / rule / module / run-manifest 五个 JSON Schema；
- `biosig/report_assets/`：报告 CSS 与 SVG 静态资产；
- `py.typed` 与完整 `biosig` 包。

规则根目录解析优先级：

1. `RuleStore(root=...)` 显式参数；
2. 环境变量 `BIOSIG_RULES_DIR`；
3. 源码 checkout 中已有的 `rules/`（保留历史版本、audit、proposals）；
4. 平台用户数据目录：Windows `%LOCALAPPDATA%/biosig/rules`、macOS `~/Library/Application Support/biosig/rules`、Linux `$XDG_DATA_HOME/biosig/rules`。

空目录首次使用会从 wheel 基线初始化；已有 `active.json`、旧 seed 规则库或有内容但缺 `active.json` 的目录不会被覆盖。源码历史规则库可用 `BIOSIG_RULES_DIR=<repo>/rules` 直接复用，布局与哈希算法兼容。

### 1.3 三模态合成示例与首份报告（EEG / EMG / ECG）

[`examples/three_modality_examples.py`](examples/three_modality_examples.py) 使用确定性合成数据，演示从准备输入到生成首份桌面报告与脱敏预览。首次执行时，`runs/three-modality-examples/` 应为空或尚未创建。`prepare --force` 只重建输入和请求，重复分析时请为 `--out` 指定新的空目录。

```bash
# 1. 生成三模态合成数据与请求文件（首次生成目标目录必须为空）
python examples/three_modality_examples.py prepare

# 2. 分别运行 EEG / EMG / ECG 并校验严格完整交付（输出到新的空目录）
python -m biosig run --request runs/three-modality-examples/requests/eeg.json --out runs/three-modality-examples/eeg --require-complete
python -m biosig run --request runs/three-modality-examples/requests/emg.json --out runs/three-modality-examples/emg --require-complete
python -m biosig run --request runs/three-modality-examples/requests/ecg.json --out runs/three-modality-examples/ecg --require-complete

# 3. 导出精简公开预览并检查链接与隐私路径合规性
python examples/three_modality_examples.py preview
python examples/three_modality_examples.py check
```

各模态合成示例说明（详见 [科学验证状态](docs/scientific-validation.md)）：

- **EEG（`eeg01`）**：静息态默认 **Welch PSD** 分析与 **alpha 频段 `[8, 13)` Hz** 功率及空间地形图分布（公开预览：[eeg.html](docs/previews/three-modality/eeg.html)）。
- **EMG（`emg01`）**：肌肉疲劳评估，采用滑窗 RMS 与中值频率（MF）随时间下降趋势检验（公开预览：[emg.html](docs/previews/three-modality/emg.html)）。
- **ECG（`ecg01`）**：心率变异性（HRV）时域/频域指标分析（`mean_nn_ms`、`sdnn_ms`、`rmssd_ms`、`pnn50`、`lf_hf_ratio`）；**无 AAMI 基准验证**，仅用于合成数据链路示范（公开预览：[ecg.html](docs/previews/three-modality/ecg.html)）。
- **三模态预览总览页**：[`docs/previews/three-modality/index.html`](docs/previews/three-modality/index.html)（仅含合成数据默认图件缩略图与 `sources.json` 图源步骤索引；完整桌面报告位于各自运行目录的 `report.html`）。

### 1.4 通用 CLI 快速开始与运行产物

`examples/data/` 是可由 `demo` 重新生成的合成数据，不纳入 Git。首次运行通用多模态示例请先生成：

```bash
# 生成合成 EEG/EMG/ECG 数据，跑通完整多模态示例
python -m biosig demo --data examples/data --request examples/e2e_request.json --regenerate

# 只做模态识别，不执行分析
python -m biosig identify --file examples/data/eeg_motor_imagery.npz

# 只解析并打印计划（DAG），便于审阅
python -m biosig plan --request examples/e2e_request.json

# 运行已有请求（默认创建唯一 runs/<run_id>；显式 --out 只接受新/空目录）
python -m biosig run --request examples/e2e_request.json --runs-dir runs

# 查看全部可用能力目录
python -m biosig catalog
```

真实本地数据（如 EMG/dynamometry Excel）须由用户自行提供并有权处理；`runs/real-data/` 不在版本库中：

```bash
python -m biosig run --request runs/real-data/request_sub01.json --out runs/real-data/sub-01
python -m biosig run --request runs/real-data/request_cohort_bbs.json --out runs/real-data/cohort-bbs
```

一次成功运行会在输出目录生成：

```text
runs/<run_id>/
  report.md / report.html      # 方法、质量、结果、统计、COBIDAS/TRIPOD、可解释性、AAMI 接口、溯源、免责声明
  results.json                 # 所有步骤的指标与产物摘要
  manifest.json                # 计划、步骤状态、规则集版本、环境、耗时与 provenance
  events.jsonl                 # 结构化运行日志
  run_state.json               # 原子 step 断点（request/plan/hash/RNG/状态）
  run.lock                     # OS 文件锁元数据；进程退出后锁自动释放
  checkpoints/*.json           # 每个成功 step 的强类型 checkpoint
  blobs/*.npy                  # 大数组（内容寻址、无 pickle）
  artifacts/*.json             # 每个端口的摘要
  qc_record_index.json         # 全记录 Welch/PSD/频带功率/QC/配对/来源
  qc_figure_index.json         # 异常或全量 QC 图件索引（默认仅异常）
  qc_figures/*.png|svg         # 默认仅需复核记录；正文图仍只有 7 张配对图
  figures/*.png                # 可视化（含校准曲线）
  models/*.joblib              # 交叉验证后的最终模型（可选）
```

断点恢复、模型信任与配对逐记录出图：

- 中断后在同一目录恢复：`python -m biosig run --resume runs/<run_id> --require-complete`。恢复会拒绝被其他进程占用、request/plan/规则/输入/环境不匹配或 checkpoint/blob 损坏的目录；已完成运行直接返回。旧版无 `run_state.json` 的目录仍可用 `render --run` 读取，但不会被猜测式 resume。
- 若原运行用 `--trust-model` 显式信任了外部 `.joblib`，resume 必须再次为该固定路径传 `--trust-model`，并核对保存的内容 SHA-256；无参数不会从 `run_state.json` 自授权。历史内部 model registry 也不会在 resume 时自动成为本次可信模型，会从最早的模型训练 step 起重做并重新登记；已完成运行只读返回，不加载模型。
- 配对运行（包括多记录配对）默认不为每条记录无条件出 PSD/topomap：正文仍由配对模板选出的 7 张图组成，`qc_record_index.json` 保存全记录完整数值；只有已有 QC 旗标或配对异常触发时，才在 `qc_figures/` 生成异常附图，并在 `qc_figure_index.json` 写记录 ID、触发原因、图型和链接。需要完整逐记录图时显式离线导出：

```bash
python -m biosig qc-figures --from-run runs/<run_id> --out runs/<run_id>-qc-all --mode all
python -m biosig qc-figures --from-run runs/<run_id> --out runs/<run_id>-qc-one --mode all --signal-id <id>
python -m biosig qc-figures --from-run runs/<run_id> --out runs/<run_id>-qc-subject --mode all --subject <subject>
```

离线导出只读取已校验的 `qc_record_index.json` 和 `blobs/*.npy`，不重算信号、不打开原始输入；旧存档没有该索引时会明确报错。未使用配对模板的多记录请求仍保持原有正文选图逻辑。

真实设备格式与合规能力（v0.2）：

```bash
# BIDS/EDF/BDF/WFDB 读取通过 M0 自动分派；目录/文件均可
python -m biosig identify --file examples/data/eeg_motor_imagery.npz

# 真实格式读写 API：
# biosig.formats.read_edf / read_wfdb / read_bids /
# write_edf / write_bdf / write_wfdb / write_bids

# 合规清单（COBIDAS/TRIPOD）随 report.export 自动生成；可用 PowerShell Select-String 或 grep 过滤目录
python -m biosig catalog
```

---

## 2. 体系结构（一屏版）

```text
接入层 ingest
  └─ 识别层 identify：EEG / EMG / ECG + 置信度 + 质量特征 + 通道分组
      └─ 意图层 resolve_intents：静息功率 / 运动想象 / 连接 / 因果 / 疲劳 / HRV ...
          └─ 规则层 RuleEngine：偏好、参数、必需步骤、路由提示（只产出选择上下文）
              └─ 选择器 MethodSelector：模板实例化 + 去重 + DAG 校验 + 强制 QC
                  └─ 编排器 Orchestrator：拓扑执行、端口解析、失败降级、产物登记
                      └─ 能力模块：预处理/滤波/伪迹/分段/特征/降维/时频/因果/ML/DL/统计/可视化
                          └─ 报告 report.export + manifest/results/audit
```

核心设计约束：

1. **选择器是唯一能生成 `AnalysisPlan` 的组件**；规则只能影响选择上下文，不能直接产出计划。
2. **能力模块只依赖 `contracts.py`**，通过注册表按名字解析；替换实现不需要改编排器。
3. **每次运行 pin 住 `ruleset_version + ruleset_hash`**；规则集文件被篡改时拒绝启动。
4. **QC 是硬性首步**；ICA 等可失败步骤允许“带透传的跳过”，不会静默丢数据。
5. **监督变换在 CV 内拟合**；独立 `reduce.pca` 只用于无监督可视化，避免选择性泄漏。

---

## 3. 模块清单与方法状态分级

| 层 | 模块 | 代码 | 关键接口 |
|---|---|---|---|
| 接入 | 数据加载与校验 | `biosig/ingest.py` | `load_request() -> LoadedDataset` |
| 识别/选法 | 模态识别 | `biosig/identification.py` | `identify() -> IdentificationResult` |
| 识别/选法 | 意图解析 | `biosig/intents.py` | `resolve_intents() -> IntentResolution` |
| 识别/选法 | 方法选择与计划 | `biosig/planner.py` | `MethodSelector.select() -> AnalysisPlan` |
| 编排 | 执行与产物 | `biosig/orchestrator.py` | `Orchestrator.run() -> RunResult` |
| 能力 | 预处理/滤波/伪迹/分段 | `biosig/capabilities/*.py` | `Capability.run(ctx, inputs, params)` |
| 能力 | 特征/降维/时频/因果/ML/DL/统计/可视化 | 同上 | 端口 `features/spectral/tfr/causal/model/stats/figure` |
| 自更新 | 规则库/引擎/治理 | `biosig/rules/*.py` | `RuleStore` / `RuleEngine` / `RuleService` |
| 报告 | 汇总与导出 | `biosig/capabilities/report.py` | `report.export` |

完整职责、输入、输出、依赖与调用关系见 **[docs/00-architecture.md](docs/00-architecture.md)**；规则治理细节见 **[docs/01-rule-governance.md](docs/01-rule-governance.md)**；方法目录见 **[docs/02-method-catalog.md](docs/02-method-catalog.md)**；端到端示例见 **[docs/03-end-to-end.md](docs/03-end-to-end.md)**；DSH 集成与角色协议见 **[docs/04-dsh-integration.md](docs/04-dsh-integration.md)**；真实格式/合规细节见 **[docs/05-real-data-and-compliance.md](docs/05-real-data-and-compliance.md)**；十种 ML 算法对比见 **[docs/08-ml-algorithm-comparison.md](docs/08-ml-algorithm-comparison.md)**。

### 3.1 默认、显式选用、实验性与未实现方法区分

完整分级详见 **[skills/biosignal-analysis/references/method-matrix.md](skills/biosignal-analysis/references/method-matrix.md)**：

- **默认（Default）**：EEG 静息与通用谱特征默认使用 **Welch PSD**；组间差异检验默认使用 `stats.permutation_test`（500 次置换 + **Benjamini-Hochberg FDR**）；EMG 疲劳默认 1 s / 50% 重叠滑窗 RMS + 中值频率 + `stats.trend`；ECG HRV 默认 R 峰检测 + RR 校正 + 时频 HRV。
- **显式选用（Explicit / Optional）**：`metadata.eeg_optional` 下的 `multitaper`（等权重 **DPSS** PSD，按需替换静态 Welch）、`itpc`（Morlet ITPC，无 p 值）、`dfa`（DFA1，无 p 值）与 `max_t`（`stats.max_t` 配对符号翻转 max-T 检验），绝不从自然语言自动触发，缺输入显式报错并严格退出码 `2`。`reduce.lda` 为高泄露风险显式选项，默认不启用。
- **实验性 / 脚手架（Experimental / Scaffolding）**：`eeg.sleep` / `sleep.stage`、`eeg.seizure` / `seizure.detect`、`ecg.arrhythmia`、`ecg.morphology` 与 `feature.ecg_delineation` 仅为研究基线或脚手架。
- **未实现 / 不可用（Unavailable）**：**Bonferroni 多重比较校正当前不可用**（仓库统计层未实现独立 Bonferroni 校正接口）；**未附带 AAMI 标准数据库基准评测或临床验证结果**。

### 3.2 v0.2 新增能力（31 个）

| 组 | 能力 ID | 说明 |
|---|---|---|
| 真实数据 | M0 `read/write_edf`、`read/write_bdf`、`read/write_wfdb`、`read/write_bids` | BIDS 目录/侧车、EDF/EDF+、BDF、WFDB `.hea/.dat` |
| 源空间/空间 | `source.locate`、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd` | 模板头模型源成像、坏道插值、REST/CSD |
| 临床应用脚手架 | `sleep.stage`、`seizure.detect` | 规则基线睡眠分期、发作候选检测（非临床诊断） |
| 解码/深度学习 | `ml.spatial_eval`、`dl.cnn`、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised` | CSP/FBCSP/Riemannian、原始波形 1D CNN、增强/域适应/自监督 |
| 伪迹/频谱 | `artifact.asr`、`artifact.iclabel`、`feature.fooof`、`feature.microstates` | ASR、ICLabel 风格分类、FOOOF、微状态 |
| 网络/因果 | `stats.cluster_permutation`、`feature.directed_connectivity`、`feature.graph_metrics`、`stats.connectivity_test`、`causal.discovery` | 时空聚类、PSI/PDC/DTF、图指标、连接显著性、PCMCI/DYNOTEARS-lite |
| EMG/ECG | `feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval` | onset/MVC/HD-EMG、P/QRS/T 边界、AAMI 评价接口 |
| 融合/解释/合规 | `fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance` | 多模态融合、ERP 成分、外部验证接口、归因、校准、COBIDAS/TRIPOD |

依赖取舍：**未新增强制第三方依赖**。EDF/BDF/WFDB/BIDS、源成像、CSP、FOOOF、微状态、PCMCI/DYNOTEARS、AAMI 接口均为 `numpy/scipy/sklearn` 纯 Python 实现；`mne`、`torch`/`braindecode`、`openpyxl` 等保持可选适配器，不在默认环境强制安装。

---

## 4. DSH skill / agent

`skills/biosignal-analysis/` 是可安装到 DSH 的技能包：

```text
skills/biosignal-analysis/
  SKILL.md                 # 触发条件、工作流、命令、边界
  references/              # 渐进披露：工作流/方法/契约/规则/安全
  agents/                  # 6 个角色提示词 + registry.yaml
```

安装到当前 DSH profile：

- Windows PowerShell：
  ```powershell
  Copy-Item -Recurse "skills/biosignal-analysis" "$env:USERPROFILE/.dsh/skills/biosignal-analysis"
  ```
- Linux / macOS：
  ```bash
  mkdir -p ~/.dsh/skills
  cp -r skills/biosignal-analysis ~/.dsh/skills/biosignal-analysis
  ```

之后在 DSH 中提到 EEG/EMG/ECG 分析、生理信号预处理、HRV、肌电疲劳、运动想象等任务时，技能会被加载。角色提示词用于把任务分派给 subagent；即使不分派，单个 agent 也能按 [`skills/biosignal-analysis/SKILL.md`](skills/biosignal-analysis/SKILL.md) 完成全流程。

---

## 5. 自更新规则库

规则库位于 `rules/`（可用 `BIOSIG_RULES_DIR` 覆盖）：

```text
rules/
  active.json              # 指针：版本、hash、activation stage/percent
  seed_rules.yaml          # 初始种子规则
  versions/<version>/      # 不可变快照：rules.yaml + manifest.json
  proposals/*.json         # 提案与审批记录
  conflicts/*.json         # 同优先级冲突记录
  audit/audit.jsonl        # 哈希链审计日志
  benchmarks/cases.json    # 规则级回归用例
```

典型生命周期：

```bash
python -m biosig rules propose --file examples/rule_proposal.yaml --proposer rule-curator --rationale "..."
python -m biosig rules validate --id prop_xxx
python -m biosig rules evaluate --id prop_xxx
python -m biosig rules approve  --id prop_xxx --approver reviewer-a
python -m biosig rules activate --id prop_xxx --approver reviewer-a --stage shadow
python -m biosig rules promote  --stage canary --approver reviewer-a --percent 10
python -m biosig rules promote  --stage active --approver reviewer-a
python -m biosig rules verify-audit
```

规则只能使用白名单 effect（`prefer_capability / avoid_capability / set_param / require_step / forbid_step / route_hint / add_qc_check / set_threshold / note`）。`replace_pipeline`、`skip_selector`、`disable_qc` 等会被拒绝；`qc.signal_quality` 是受保护能力，不能被规则删除。

---

## 6. 测试、Schema 校验与 CI

本地等效命令（Windows PowerShell / Linux bash 均可）：

```bash
# 全部单元测试
python -m unittest discover -s tests -v

# 明确执行 Schema 契约（同时被单元测试发现）
python -m unittest tests.test_schema_contracts -v

# 构建 wheel，并在源码树外安装、跑 plan + 小样例报告、校验资源与 Schema
python -m pip install build
python -m build --wheel --outdir dist
python tools/ci_wheel_smoke.py --workdir <outside-source-dir>

# 隐私/大文件/原始数据策略检查（提交前）
python tools/check_repo_policy.py --mode candidate
```

`tools/ci_wheel_smoke.py` 会创建独立 venv，安装 wheel、`jsonschema` 和运行依赖，从源码树外调用 `python -m biosig plan` 与 `run --require-complete`，检查规则库幂等、audit、资源、报告 CSS/SVG、Schema、provenance（含 `wheel:<digest>` release ID）和 Excel optional 状态。

CI 配置在 `.github/workflows/ci.yml`（Windows/Linux × Python 3.11/3.13，执行仓库安全策略、单测、Schema 校验、wheel 构建和源码树外安装冒烟）。**说明**：CI 修复已落地本地工作树，但当前仓库不设远程、也不推送，**远程 CI 尚未运行**。

测试临时目录默认写到仓库内 `.tmp-tests/`（已被忽略），可用 `BIOSIG_TEST_TMPDIR=<outside-dir>` 覆盖，适用于受限桌面或沙箱环境。

---

## 7. 目录结构

```text
biosignal-analysis-suite/
  biosig/                    # Python 参考实现（81 个能力）
    resources/               # 版本化规则、Schema（wheel 内只读）
    report_assets/           # 报告 CSS/SVG
  docs/                      # 架构、规则治理、方法目录、科学验证、预览、端到端与合规文档
    previews/three-modality/ # 三模态合成示例的脱敏公开预览 HTML 与 sources.json
  schemas/                   # 请求/计划/规则/模块/运行清单 JSON Schema
  rules/                     # 版本化规则库（含一次自更新演示状态）
  skills/biosignal-analysis/ # DSH skill + agent 角色 + 方法矩阵参考
  examples/                  # 请求、规则提案与 three_modality_examples.py；data/ 由脚本重新生成
  tests/                     # 单元/契约/端到端测试；fixtures/eeg/ 为已审定公开夹具
  tools/                     # CI 策略检查与 wheel 冒烟
  .github/workflows/ci.yml   # Windows/Linux CI 工作流定义
```

---

## 8. 科学验证状态、边界与局限

关于 **链路跑通**、**参考值一致** 与 **外部/临床验证缺口** 的完整分层说明，请阅读 **[docs/scientific-validation.md](docs/scientific-validation.md)**。核心边界如下：

- **非医疗诊断**：报告中的统计与图形仅用于科研与工程分析；ECG 与临床脚手架（`sleep.stage`、`seizure.detect`、`ecg.arrhythmia`、`ecg.morphology`）不可替代合格医师判读。
- **真实数据验收**：EEGMAT 36 对、Eye State 预处理和真实 EMG 窗口与趋势通过独立复核。当前三模态示例使用合成数据。详见 [独立科学验收](verification/README.md)。
- **方法缺口**：当前统计模块**未实现 Bonferroni 多重比较校正**（默认使用 BH FDR，配对可选 `stats.max_t`）。
- **参考实现边界**：ICA 为 `FastICA`；DL 基线为 `sklearn` MLP 与纯 `numpy` 1D CNN；因果发现为双变量 Granger/转移熵与 PCMCI/DYNOTEARS-lite；WFDB `.atr` 为 best-effort 解析。生产或特定临床研究场景可在保持端口契约的前提下替换为 MNE / EEGLAB / FieldTrip / `torch` / `braindecode` 等实现。

---

## 9. 数据边界、第三方归属与运行 Provenance

- **本地基线，不设远程、不推送**：在负责人明确确认前，不执行提交或推送操作。
- **默认不纳入版本库**：`runs/`、原始受试者记录、未经审定夹具、私密绝对路径、凭据、模型/归档文件、大于 5 MiB 的文件、生成报告与验证结果。
- **已审定公开夹具唯一例外**：`tests/fixtures/eeg/` 收录来自 **PhysioNet EEGMMIDB 1.0.0**（**ODC-By 1.0**）的去标识记录与格式转换夹具，逐文件 SHA-256 与归属见 [`tests/fixtures/eeg/ATTRIBUTION.md`](tests/fixtures/eeg/ATTRIBUTION.md) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。新增任何受试者数据前必须完成许可、去标识、校验和与评审。
- **合规策略检查**：`tools/check_repo_policy.py` 对拟跟踪/已跟踪文件执行路径、隐私、密钥、模型、原始数据和文件大小检查；CI 在每次 checkout 后运行 `--mode tracked`。
- **运行级 Provenance**：已接入 `Orchestrator.run()`，`manifest.json` / `results.json` 记录 `provenance` 与 `provenance_sha256`，涵盖代码版本或 wheel 发布摘要、依赖版本、规则集哈希、随机种子、输入文件及标注哈希，不含本机绝对路径；同一输入重复运行得到相同审核哈希。详见 [`docs/09-provenance-and-release.md`](docs/09-provenance-and-release.md)。
