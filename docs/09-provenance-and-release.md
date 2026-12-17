# Git 安全基线、运行溯源与发布方案

状态：P1.4 的工程基线**已实现运行级 provenance**。仓库仍未 add/commit，也没有 remote；
provenance 已接入编排器，但不修改 CLI 的严格交付状态、模型信任逻辑或输入文件。

## 1. 目标与边界

目标：

1. 在本地建立可审查的 Git 基线，不设远程、不推送；
2. 默认拒绝原始受试者数据、未经审定夹具、私密路径、模型/大文件和生成结果；
3. 用 CI 在 Windows/Linux 上验证单测、Schema 契约、wheel 构建及源码树外安装冒烟；
4. 在每次运行中记录可复现的代码版本、依赖、规则、种子、输入与标注摘要。

非目标：

- 不把 `runs/`、真实受试者数据或模型权重纳入版本库；
- 不在并行开发期间提交未审查的 CLI/验证/模型快照；本任务对 orchestrator 的修改已审查；
- 不替换现有 `manifest.json`/`results.json` 语义；
- 不在本阶段引入 Git LFS、远程仓库或发布流水线。

## 2. 拟跟踪范围

| 类别 | 决策 | 说明 |
|---|---|---|
| `biosig/` Python 源码、`skills/`、`schemas/`、`rules/`、`docs/` | 跟踪 | 需要与代码和规则版本一起审查 |
| `tests/` 测试代码 | 跟踪 | 含 P0.1/P0.2/P1.4 等契约测试 |
| `tests/fixtures/eeg/` | 例外跟踪 | 公开、去标识、ODC-By 1.0、逐文件 SHA-256、单文件 <5 MiB；见该目录 `ATTRIBUTION.md` |
| `examples/*.json`、`*.yaml` | 跟踪 | 请求与规则提案；不包含真实数据 |
| `examples/data/` | 不跟踪 | 由 `biosig demo --regenerate` 生成 |
| `runs/`、报告、图表、artifact | 不跟踪 | 运行输出和证据留在本地/外部证据目录 |
| `verification/results/` | 不跟踪 | 生成结果；来源和期望值可跟踪 |
| 原始 EDF/BDF/WFDB/ARFF/XLSX/NPZ/NPY 等 | 默认不跟踪 | 仅 `tests/fixtures/eeg/` 的已审定公开夹具例外 |
| `*.joblib`/`*.pt`/`*.onnx`/`*.pkl` 等 | 不跟踪 | 模型、权重和不可审查二进制 |
| `.env`、密钥、证书、私密配置 | 不跟踪 | 见 `.gitignore` |
| 单文件 >5 MiB | 不跟踪 | 需要单独评审的授权与存储方案 |
| `.github/workflows/ci.yml`、`tools/` | 跟踪 | CI 和本地等效检查 |

并行开发中的 `biosig/cli.py`、验证和模型相关文件，以及 P0.3/P1.6 的新测试，当前只
出现在候选名单中；等文件稳定、diff 审查通过后再纳入基线。`biosig/orchestrator.py`
与 `contracts.py`/manifest schema 的 provenance 改动已完成聚焦审查，但仍未 staged。

## 3. 私密输入与敏感内容

提交前执行：

```powershell
python tools/check_repo_policy.py --mode candidate
python tools/check_repo_policy.py --mode candidate --list
```

检查项包括：

- `runs/`、`verification/results/`、模型/归档文件、超过 5 MiB 的文件；
- 未列入 `tests/fixtures/eeg/` 的原始信号扩展名；
- `.env`、`.key`、`.pem`、`.p12`、`.pfx`、`.netrc`；
- Windows 用户目录、Unix home、`file:///` 本机路径；
- AWS/GitHub/API key 和私钥块模式。

policy 的文本规则是有意保守的：文档中不要写本机绝对路径，使用 `<repo>`、
`<outside-source-dir>` 等占位符。`tests/fixtures/eeg/ATTRIBUTION.md` 的公开夹具
例外只适用于 `.edf`/`.bdf`，且仍受大小、许可与逐文件 checksum 约束。

## 4. Git 本地安全基线流程

1. 初始化本地仓库（`git init`），不配置 remote；
2. 用 `.gitignore`/`.gitattributes` 固定忽略和文本/二进制规则；
3. 运行候选名单和 policy 检查；
4. 等并行文件稳定，由负责人确认；
5. 只对明确列出的路径执行 `git add`，检查 `git diff --cached`；
6. 审查通过后提交；不 push、不设 upstream。

当前状态以仓库实际 `.git/config` 为准：**无 remote，未 add/commit**。在收到明确继续
指令前，不创建基线提交。

## 5. 运行级 Provenance（已实现）

实现位置：`biosig/provenance.py`；`Orchestrator.run()` 在输入加载、计划生成和规则集
pin 之后、能力执行之前构建。记录写入 `manifest.json` 的 `provenance` 字段和
`provenance_sha256`，并同步到 `results.json`。

```json
{
  "schema_version": "provenance/1",
  "code": {
    "source_kind": "git|source|wheel|unknown",
    "package_version": "0.2.0",
    "release_id": "git:<sha>[+dirty]|wheel:<digest>|null",
    "release_id_available": true,
    "reproducible": true,
    "git": {
      "available": true,
      "commit": "40-hex or null",
      "commit_available": true,
      "dirty": false,
      "reason": ""
    },
    "wheel": {"file_count": 0, "reason": ""}
  },
  "runtime": {
    "python": "3.13.x",
    "platform": "Windows 11",
    "packages": {
      "numpy": "x.y.z",
      "scipy": "x.y.z",
      "scikit-learn": "x.y.z",
      "matplotlib": "x.y.z",
      "PyYAML": "x.y.z"
    }
  },
  "rules": {"version": "2026.12.14.2", "hash": "sha256:..."},
  "random_seed": 42,
  "inputs": [
    {
      "signal_id": "pseudonymous-id",
      "modality": "EEG",
      "format": "bids_edf",
      "source_available": true,
      "files": [
        {"role": "signal", "sha256": "sha256:...", "bytes": 12345, "available": true},
        {"role": "eeg_sidecar", "sha256": "sha256:...", "bytes": 500, "available": true},
        {"role": "events_tsv", "sha256": "sha256:...", "bytes": 300, "available": true}
      ],
      "input_sha256": "sha256:...",
      "annotations": {
        "sources": ["bids_events_tsv"],
        "count": 30,
        "events_sha256": "sha256:...",
        "files_sha256": "sha256:..."
      },
      "bundle_sha256": "sha256:..."
    }
  ],
  "inputs_sha256": "sha256:...",
  "annotations_sha256": "sha256:..."
}
```

约束：

- **确定性**：不包含 `run_id`、wall-clock、绝对路径、主机名或受试者身份；相同代码/
  依赖/规则/种子/输入/标注得到相同 `provenance_sha256`。
- **代码身份**：有 Git 时记录 commit 和 dirty；无 Git 的 wheel 使用安装文件集合的
  SHA-256（`wheel:<digest>`），并在无法读取 distribution/Git 时显式写
  `release_id_available=false` 与原因。
- **输入**：逐文件流式 SHA-256，不把整个数据集或无关文件读入内存。
  - EDF/BDF：信号文件 + `.events.json` sidecar；
  - WFDB：`.hea` + header 引用的 `.dat` + `.atr`（若存在）；
  - BIDS：实际加载的 `*_eeg.edf/.bdf/.npz` + `*_eeg.json`、`*_channels.tsv`、
    `*_events.tsv` + 最近的 `participants.tsv`/`dataset_description.json`；
    不扫描整个数据集；
  - NPZ/NPY/CSV/XLSX：源文件；NPY 的 `.json` sidecar、
    EMG 工作簿同目录的 `Demographics.xlsx`（若被读取）也纳入；
  - 没有可用源文件时写 `source_available=false`，不伪造 hash。
- **标注**：对实际送入流水线的 `Signal.events` 做 canonical JSON hash，并单独记录
  标注文件 hash（sidecar/ATR/TSV）；改输入或改标注都会改变 `input_sha256`、
  `annotations_sha256` 或 `provenance_sha256`。
- **规则/种子**：规则集版本和 hash 继续由现有 `RuleStore` 提供；种子来自
  `AnalysisRequest.seed`。
- **产物**：provenance 在运行开始时固定输入摘要，不把运行后产物算入输入 hash；
  `manifest.json`/`results.json` 保留既有交付字段，新增字段可向后兼容读取。

落点：

1. `biosig/provenance.py` 收集和计算；
2. `RunManifest.provenance` + `RunManifest.provenance_sha256`；
3. `run-manifest.schema.json`（源码与 wheel 副本）约束必需字段；
4. `tests/test_provenance.py` 覆盖确定性、输入/标注变更、EDF sidecar、WFDB、BIDS；
5. `tools/ci_wheel_smoke.py` 在 wheel 环境验证 wheel release ID、无 Git 标记、
   树外运行两次的 provenance hash 一致性。

## 6. CI 与本地等效

CI 矩阵：Ubuntu/Windows × Python 3.11/3.13。

```powershell
python tools/check_repo_policy.py --mode tracked
python -m unittest discover -s tests -v
python -m unittest tests.test_schema_contracts -v
python -m build --wheel --outdir dist
python tools/ci_wheel_smoke.py --workdir <outside-source-dir>
```

`tools/ci_wheel_smoke.py` 不导入源码：它在源码树外创建 venv，安装 wheel，运行
`biosig plan` 和 `biosig run --require-complete`，验证资源、Schema、规则库幂等、
audit、报告 CSS/SVG、wheel provenance（含 release ID 和两次同输入运行 hash 一致）
和 Excel optional 状态。CI 不连接远程、不推送；本地命令与 workflow 一致。

## 7. 验收清单

- [ ] 候选名单无 `runs/`、原始数据（审定夹具除外）、模型、大文件、私密路径；
- [ ] `tests/fixtures/eeg/ATTRIBUTION.md` 的许可、来源与 checksum 可核对；
- [x] provenance：代码版本/依赖/规则/种子/输入/标注/审核 hash 写入 manifest；
- [x] EDF sidecar、WFDB、BIDS 侧车与输入/标注变更测试通过；
- [x] 单测通过；Schema 契约通过；
- [x] 源码树外 wheel plan + 报告冒烟通过，且 wheel release ID 可用；
- [ ] 并行 CLI/orchestrator/验证/模型文件已稳定且 diff 已审查；
- [ ] 负责人明确同意后再 `git add`/`git commit`；
- [ ] 不配置 remote、不 push。
