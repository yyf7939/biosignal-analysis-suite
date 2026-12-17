# BioSignal Analysis Suite

面向 EEG / EMG / ECG 的模块化分析 skill/agent 体系：用户给出信号文件与分析目的，系统自动完成
**模态识别 → 意图解析 → 方法选择 → 流程编排 → 执行 → 统计 → 报告**，并把每次运行固定到可审计的规则集版本。

- 目标运行平台：**DeepSeek Harness（DSH）** skill/agent；执行后端为 Python 3.11+。
- skill 入口：`skills/biosignal-analysis/SKILL.md`。
- 仓库内命令均使用相对路径；不要把机器绝对路径写入请求、报告或文档。

> 研究/工程用途，不构成临床诊断。ECG 自动分析不能替代医生判读。

## 1. 安装、资源与快速开始

环境：Python 3.11+，运行依赖 `numpy scipy scikit-learn matplotlib PyYAML`。
`.xlsx` 读取需要可选的 `openpyxl`；安装 `excel` extra 即可，基础分析与报告不依赖它。

### 1.1 源码环境

```powershell
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt jsonschema
```

### 1.2 wheel、包内资源与 Excel

```powershell
python -m pip install build
python -m build --wheel --outdir dist
python -m pip install dist\biosignal_analysis_suite-0.2.0-py3-none-any.whl

# 从包索引安装 Excel 可选依赖
python -m pip install "biosignal-analysis-suite[excel]"
# 本地 wheel 等价于：python -m pip install openpyxl
```

wheel 内含：

- `biosig/resources/rules/`：不可变基础规则 `2026.12.14.1`、`2026.12.14.2`、active、seed、benchmarks；
- `biosig/resources/schemas/`：request/plan/rule/module/run-manifest 五个 Schema；
- `biosig/report_assets/`：报告 CSS 与 SVG；
- `py.typed` 与完整 `biosig` 包。

规则根目录解析优先级：

1. `RuleStore(root=...)` 显式参数；
2. `BIOSIG_RULES_DIR`；
3. 源码 checkout 中已有 `rules/`（保留历史版本、audit、proposals）；
4. 用户数据目录：Windows `%LOCALAPPDATA%\biosig\rules`，macOS
   `~/Library/Application Support/biosig/rules`，Linux `$XDG_DATA_HOME/biosig/rules`。

空目录首次使用会从 wheel 基线初始化；已有 `active.json`、旧 seed 规则库或有内容但
缺 `active.json` 的目录不会被覆盖。源码历史规则库可用
`BIOSIG_RULES_DIR=<repo>/rules` 直接复用，布局与 hash 算法兼容。

### 1.3 快速开始

`examples/data/` 是可由 demo 重新生成的合成数据，不纳入 Git。首次运行请先生成：

```powershell
# 生成合成 EEG/EMG/ECG 数据，跑通完整多模态示例
python -m biosig demo --out runs/demo --data examples/data --request examples/e2e_request.json --regenerate

# 只做识别，不执行分析
python -m biosig identify --file examples/data/eeg_motor_imagery.npz

# 只解析并打印计划（DAG），便于审阅
python -m biosig plan --request examples/e2e_request.json

# 运行已有请求
python -m biosig run --request examples/e2e_request.json --out runs/custom

# 能力目录
python -m biosig catalog
```

真实附件（EMG/dynamometry Excel）需使用你有权处理的本地数据；`runs/real-data/`
不在版本库中：

```powershell
python -m biosig run --request runs/real-data/request_sub01.json --out runs/real-data/sub-01
python -m biosig run --request runs/real-data/request_cohort_bbs.json --out runs/real-data/cohort-bbs
```

一次成功运行会生成：

```
runs/demo/
  report.md / report.html      # 方法、质量、结果、统计、COBIDAS/TRIPOD、可解释性、AAMI、溯源、免责声明
  results.json                 # 所有步骤的指标与产物摘要
  manifest.json                # 计划、步骤状态、规则集版本、环境、耗时
  events.jsonl                  # 结构化运行日志
  artifacts/*.json             # 每个端口的摘要
  figures/*.png                # 可视化（含校准曲线）
  models/*.joblib              # 交叉验证后的最终模型（可选）
```

真实设备格式与合规能力（v0.2）：

```powershell
# BIDS/EDF/BDF/WFDB 读取通过 M0 自动分派；目录/文件均可
python -m biosig identify --file examples/data/eeg_motor_imagery.npz

# 真实格式读写 API：biosig.formats.read_edf / read_wfdb / read_bids /
# write_edf / write_bdf / write_wfdb / write_bids

# 合规清单（COBIDAS/TRIPOD）随 report.export 自动生成
python -m biosig catalog | Select-String "source.locate|sleep.stage|seizure.detect|ecg.aami|report.compliance"
```

## 2. 体系结构（一屏版）

```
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

## 3. 模块清单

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

完整职责、输入、输出、依赖与调用关系见 **[docs/00-architecture.md](docs/00-architecture.md)**。
规则治理细节见 **[docs/01-rule-governance.md](docs/01-rule-governance.md)**；
方法矩阵见 **[docs/02-method-catalog.md](docs/02-method-catalog.md)**；
端到端示例见 **[docs/03-end-to-end.md](docs/03-end-to-end.md)**；
DSH 集成与角色协议见 **[docs/04-dsh-integration.md](docs/04-dsh-integration.md)**；
真实格式/合规细节见 **[docs/05-real-data-and-compliance.md](docs/05-real-data-and-compliance.md)**；
十种 ML 算法对比见 **[docs/08-ml-algorithm-comparison.md](docs/08-ml-algorithm-comparison.md)**。

## 3.1 v0.2 新增能力（31 个）

| 组 | 能力 ID | 说明 |
|---|---|---|
| 真实数据 | M0 `read/write_edf`、`read/write_bdf`、`read/write_wfdb`、`read/write_bids` | BIDS 目录/侧车、EDF/EDF+、BDF、WFDB `.hea/.dat` |
| 源空间/空间 | `source.locate`、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd` | 模板头模型源成像、坏道插值、REST/CSD |
| 临床/应用 | `sleep.stage`、`seizure.detect` | 规则基线睡眠分期、发作候选检测 |
| 解码/深度学习 | `ml.spatial_eval`、`dl.cnn`、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised` | CSP/FBCSP/Riemannian、原始波形 1D CNN、增强/域适应/自监督 |
| 伪迹/频谱 | `artifact.asr`、`artifact.iclabel`、`feature.fooof`、`feature.microstates` | ASR、ICLabel 风格分类、FOOOF、微状态 |
| 网络/因果 | `stats.cluster_permutation`、`feature.directed_connectivity`、`feature.graph_metrics`、`stats.connectivity_test`、`causal.discovery` | 时空聚类、PSI/PDC/DTF、图指标、连接显著性、PCMCI/DYNOTEARS |
| EMG/ECG | `feature.emg_onset`、`feature.emg_mvc`、`feature.hd_emg`、`feature.ecg_delineation`、`ecg.aami_eval` | onset/MVC/HD-EMG、P/QRS/T 边界、AAMI 评价 |
| 融合/解释/合规 | `fusion.multimodal`、`feature.erp_components`、`ml.external_validate`、`explain.attribution`、`viz.calibration`、`report.compliance` | 多模态融合、ERP 成分、外部验证、归因、校准、COBIDAS/TRIPOD |

依赖取舍：**未新增强制第三方依赖**。EDF/BDF/WFDB/BIDS、源成像、CSP、FOOOF、微状态、PCMCI/DYNOTEARS、AAMI 均为 numpy/scipy/sklearn 纯 Python 实现；MNE/torch/braindecode/wfdb/fooof/networkx 保持可替换适配器，不在默认环境强制安装。

## 4. DSH skill / agent

`skills/biosignal-analysis/` 是可安装到 DSH 的技能包：

```
skills/biosignal-analysis/
  SKILL.md                 # 触发条件、工作流、命令、边界
  references/              # 渐进披露：工作流/方法/契约/规则/安全
  agents/                  # 6 个角色提示词 + registry.yaml
```

安装（复制到当前 DSH profile）：

```powershell
Copy-Item -Recurse ".\skills\biosignal-analysis" "$env:USERPROFILE\.dsh\skills\biosignal-analysis"
```

之后在 DSH 中提到 EEG/EMG/ECG 分析、生理信号预处理、HRV、肌电疲劳、运动想象等问题时，技能会被加载。
角色提示词用于把任务分派给 subagent；即使不分派，单个 agent 也能按 `SKILL.md` 完成全流程。

## 5. 自更新规则库

规则库位于 `rules/`（可用 `BIOSIG_RULES_DIR` 覆盖）：

```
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

```powershell
python -m biosig rules propose --file examples/rule_proposal.yaml --proposer rule-curator --rationale "..."
python -m biosig rules validate --id prop_xxx
python -m biosig rules evaluate --id prop_xxx
python -m biosig rules approve  --id prop_xxx --approver reviewer-a
python -m biosig rules activate --id prop_xxx --approver reviewer-a --stage shadow
python -m biosig rules promote  --stage canary --approver reviewer-a --percent 10
python -m biosig rules promote  --stage active --approver reviewer-a
python -m biosig rules verify-audit
```

规则只能使用白名单 effect（`prefer_capability / avoid_capability / set_param / require_step /
forbid_step / route_hint / add_qc_check / set_threshold / note`）。`replace_pipeline`、
`skip_selector`、`disable_qc` 等会被拒绝；`qc.signal_quality` 是受保护能力，不能被规则删除。

## 6. 测试、Schema 校验与 CI

本地等效命令（Windows PowerShell / Linux bash 均可）：

```powershell
# 全部单元测试
python -m unittest discover -s tests -v

# 明确执行 Schema 契约（同时被单元测试发现）
python -m unittest tests.test_schema_contracts -v

# 构建 wheel，并在源码树外安装、跑 plan + 小样例报告、校验资源与 Schema
python -m pip install build
python -m build --wheel --outdir dist
python tools/ci_wheel_smoke.py --workdir <outside-source-dir>

# Git 候选文件的隐私/大文件/原始数据策略检查（提交前）
python tools/check_repo_policy.py --mode candidate
```

`tools/ci_wheel_smoke.py` 会创建独立 venv，安装 wheel、`jsonschema` 和运行依赖，
从源码树外调用 `python -m biosig plan` 与 `run --require-complete`，检查规则库幂等、
audit、资源、报告 CSS/SVG、Schema、provenance（含 wheel release ID）和
Excel optional 状态。

CI 配置在 `.github/workflows/ci.yml`：Windows/Linux × Python 3.11/3.13，执行
仓库安全策略、单测、Schema 校验、wheel 构建和源码树外安装冒烟。当前仓库不设远程，
也不推送；因此不会触发远程 CI。

测试临时目录默认写到仓库内 `.tmp-tests/`（已被忽略），可用
`BIOSIG_TEST_TMPDIR=<outside-dir>` 覆盖。这样不依赖 `tempfile.TemporaryDirectory`
的 Windows ACL，适用于受限桌面/沙箱环境。

## 7. 目录

```
biosignal-analysis-suite/
  biosig/                  # Python 参考实现（81 个能力）
    resources/              # 版本化规则、Schema（wheel 内只读）
    report_assets/          # 报告 CSS/SVG
  docs/                    # 架构、规则治理、方法矩阵、端到端、DSH 集成、真实数据/合规
  schemas/                 # 请求/计划/规则/模块/运行清单 JSON Schema
  rules/                   # 版本化规则库（含一次自更新演示状态）
  skills/biosignal-analysis # DSH skill + agent 角色
  examples/                # 请求、规则提案；data/ 由 demo 重新生成
  tests/                   # 单元/契约/端到端测试；fixtures/eeg 为已审定公开夹具
  tools/                   # CI 策略检查与 wheel 冒烟
  .github/workflows/ci.yml # Windows/Linux CI
```

## 8. 边界与后续扩展

- 当前为参考实现：ICA 用 FastICA，DL 基线用 sklearn MLP + 纯 numpy 1D CNN，因果用双变量 Granger/转移熵 + PCMCI/DYNOTEARS-lite；
  生产环境可替换为 MNE/EEGLAB/FieldTrip、braindecode/torch、完整 PCMCI/DYNOTEARS，只要保持端口契约。
- 真实临床数据仍需：设备特异性伪迹模型、多中心校准、外部验证与监管/伦理审查；WFDB `.atr` 目前为 best-effort 解析。
- 报告中的统计与图形用于研究，不构成诊断；ECG 结果必须由合格人员复核。

## 9. Git 安全基线、数据边界与 provenance

- **本地基线，不设远程、不推送**。在并行开发的 CLI/orchestrator/验证/模型文件稳定并
  经负责人明确确认前，不执行 `git add`/`git commit`；禁止提交未审查快照。
- 默认不纳入：`runs/`、原始受试者记录、未经审定夹具、私密绝对路径、凭据、
  模型/归档文件、大于 5 MiB 的文件、生成报告与验证结果。
- 已审定的公开小型夹具是唯一例外：`tests/fixtures/eeg/` 为 PhysioNet EEGMMIDB
  1.0.0（ODC-By 1.0、去标识、逐文件 SHA-256、单文件 <5 MiB）。新增任何受试者
  数据前必须先完成许可、去标识、校验和与评审。
- `tools/check_repo_policy.py` 对拟跟踪/已跟踪文件执行路径、隐私、密钥、模型、原始
  数据和大小检查；CI 在每次 checkout 后运行 `--mode tracked`。
- 运行 provenance 已接入 `Orchestrator.run()`：`manifest.json`/`results.json` 记录
  `provenance` 与 `provenance_sha256`，含代码版本/无 Git wheel 的发布摘要、依赖、
  规则集 hash、随机种子、输入及标注 hash。字段不含绝对路径；同一输入重复运行得到
  相同审核 hash，改输入或标注则变化。详见 `docs/09-provenance-and-release.md`。
