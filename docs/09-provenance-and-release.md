# Git 安全基线、运行溯源与发布方案

每次运行记录输入、参数、规则版本和执行环境，便于追踪结果来源。
编排器在执行时生成溯源信息。交付状态和模型信任仍由各自的检查逻辑决定。

## 1. 目标与边界

目标：

1. 在本地建立可审查的 Git 基线，不设远程、不推送；
2. 默认拒绝原始受试者数据、未经审定夹具、私密路径、模型/大文件和生成结果；
3. 用 CI 在 Windows/Linux 上验证单测、数据结构约束、wheel 包构建及源码树外的安装验证；
4. 在每次运行中记录可复现的代码版本、依赖、规则、种子、输入与标注摘要。

非目标：

- 不把 `runs/`、真实受试者数据或模型权重纳入版本库；
- 提交前审查命令行、验证与模型相关文件的差异。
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
| `runs/`、报告、图表、产物 | 不跟踪 | 运行输出和证据留在本地/外部证据目录 |
| `verification/results/` | 不跟踪 | 生成结果；来源和期望值可跟踪 |
| 原始 EDF/BDF/WFDB/ARFF/XLSX/NPZ/NPY 等 | 默认不跟踪 | 仅 `tests/fixtures/eeg/` 的已审定公开夹具例外 |
| `*.joblib`/`*.pt`/`*.onnx`/`*.pkl` 等 | 不跟踪 | 模型、权重和不可审查二进制 |
| `.env`、密钥、证书、私密配置 | 不跟踪 | 见 `.gitignore` |
| 单文件 >5 MiB | 不跟踪 | 需要单独评审的授权与存储方案 |
| `.github/workflows/ci.yml`、`tools/` | 跟踪 | CI 和本地等效检查 |
并行开发期间，命令行、编排器、验证、模型和相关测试可能同时变化。提交前逐项核对
候选文件，尤其是 `biosig/cli.py`、`biosig/orchestrator.py` 与 `contracts.py` 之间的数据结构、溯源字段及调用方式。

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
- Windows 用户目录、Unix 用户主目录、`file:///` 本机路径；
- AWS/GitHub/API 密钥和私钥块模式。

策略的文本规则是有意保守的：文档中不要写本机绝对路径，使用 `<repo>`、
`<outside-source-dir>` 等占位符。`tests/fixtures/eeg/ATTRIBUTION.md` 的公开夹具
例外只适用于 `.edf`/`.bdf`，且仍受大小、许可与逐文件校验和约束。

## 4. Git 本地安全基线流程

1. 初始化本地仓库（`git init`），不配置远程仓库；
2. 用 `.gitignore`/`.gitattributes` 固定忽略和文本/二进制规则；
3. 运行候选名单和策略检查；
4. 等并行文件稳定，由负责人确认；
5. 只对明确列出的路径执行 `git add`，检查 `git diff --cached`；
6. 审查通过后提交；不推送、不设上游分支。

本节说明建立本地基线的步骤。远程仓库和提交状态以当前工作副本的 `.git/config` 与提交记录为准。


## 5. 运行溯源

实现位置：`biosig/provenance.py`；`Orchestrator.run()` 在输入加载、计划生成和规则集
固定之后、能力执行之前构建。记录写入 `manifest.json` 的 `provenance` 字段和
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

- **确定性**：不包含 `run_id`、实际运行时间、绝对路径、主机名或受试者身份；相同代码/
  依赖/规则/种子/输入/标注得到相同 `provenance_sha256`。
- **代码身份**：可访问 Git 时记录提交编号和工作区修改状态；无 Git 的 wheel 包使用安装文件集合的
  SHA-256（`wheel:<digest>`），并在无法读取发行包/Git 时显式写
  `release_id_available=false` 与原因。
- **输入**：逐文件流式 SHA-256，不把整个数据集或无关文件读入内存。
  - EDF/BDF：信号文件 + `.events.json` 配套文件；
  - WFDB：`.hea` + 头信息引用的 `.dat` + `.atr`（若存在）；
  - BIDS：实际加载的 `*_eeg.edf/.bdf/.npz` + `*_eeg.json`、`*_channels.tsv`、
    `*_events.tsv` + 最近的 `participants.tsv`/`dataset_description.json`；
    不扫描整个数据集；
  - NPZ/NPY/CSV/XLSX：源文件；NPY 的 `.json` 配套文件、
    EMG 工作簿同目录的 `Demographics.xlsx`（若被读取）也纳入；
  - 没有可用源文件时写 `source_available=false`，不伪造哈希值。
- **标注**：对实际送入流水线的 `Signal.events` 做规范化 JSON 哈希值，并单独记录
  标注文件哈希值（配套文件/ATR/TSV）；改输入或改标注都会改变 `input_sha256`、
  `annotations_sha256` 或 `provenance_sha256`。
- **规则/种子**：规则集版本和哈希值继续由现有 `RuleStore` 提供；种子来自
  `AnalysisRequest.seed`。
- **产物**：溯源信息在运行开始时固定输入摘要，不把运行后产物算入输入哈希值；
  `manifest.json`/`results.json` 保留既有交付字段，新增字段可向后兼容读取。

落点：

1. `biosig/provenance.py` 收集和计算；
2. `RunManifest.provenance` + `RunManifest.provenance_sha256`；
3. `run-manifest.schema.json`（源码与 wheel 包副本）约束必需字段；
4. `tests/test_provenance.py` 覆盖确定性、输入/标注变更、EDF 配套文件、WFDB、BIDS；
5. `tools/ci_wheel_smoke.py` 在安装 wheel 包后验证发行标识、无 Git 标记、
   树外运行两次的溯源信息哈希值一致性。

## 6. CI 与本地等效

CI 矩阵：Ubuntu/Windows × Python 3.11/3.13。

```powershell
python tools/check_repo_policy.py --mode tracked
python -m unittest discover -s tests -v
python -m unittest tests.test_schema_contracts -v
python -m build --wheel --outdir dist
python tools/ci_wheel_smoke.py --workdir <outside-source-dir>
```

`tools/ci_wheel_smoke.py` 不导入源码：它在源码树外创建虚拟环境，安装 wheel 包，运行
`biosig plan` 和 `biosig run --require-complete`，验证资源、结构校验、规则库幂等、
审计记录、报告 CSS/SVG、wheel 包溯源信息（含发行标识和两次同输入运行哈希值一致）
和 Excel 可选状态。CI 不连接远程、不推送；本地命令与工作流一致。

## 7. 验收清单

- [ ] 候选名单无 `runs/`、原始数据（审定夹具除外）、模型、大文件、私密路径；
- [ ] `tests/fixtures/eeg/ATTRIBUTION.md` 的许可、来源与校验和可核对；
- [x] 溯源信息：代码版本/依赖/规则/种子/输入/标注/审核哈希值写入运行清单；
- [x] EDF 配套文件、WFDB、BIDS 侧车与输入/标注变更测试通过；
- [x] 单测通过；数据结构约束通过；
- [x] 已在源码树外安装 wheel 包，核对分析计划、报告生成和发行标识。
- [ ] 并行 CLI/编排器/验证/模型文件已稳定且差异已审查；
- [ ] 负责人明确同意后再 `git add`/`git commit`；
- [ ] 不配置远程仓库、不推送。
