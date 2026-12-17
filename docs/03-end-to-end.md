# 端到端复现：从原始信号到报告

本文给出可直接复制运行的命令，以及每一步应看到的结果。  
对应实现：`biosig`（Python 3.11+），示例数据为合成数据。

---

## 1. 环境

```powershell
cd <repo>
python --version                 # 3.11+
python -c "import numpy, scipy, sklearn, matplotlib, yaml; print('deps ok')"
```

依赖：`numpy scipy scikit-learn matplotlib PyYAML`。  
可选：`torch`/`braindecode`（DL 后端）、`mne`（真实设备格式）。

---

## 2. 一条命令跑通

```powershell
python -m biosig demo `
  --out runs/demo `
  --data examples/data `
  --request examples/e2e_request.json `
  --regenerate
```

预期输出（数值会因随机种子/依赖版本略有差异）：

```
generated synthetic data: examples\data
run: run_20261214_232142_9307
status: success
workdir: runs\demo
report: demo_multimodal_001_report_export_42.report
steps: {'success': 42}
```

> `report:` 后面是“步骤 ID.端口”，不是文件路径；实际文件是 `runs/demo/report.md` 和 `runs/demo/report.html`。

---

## 3. 分步观察

### 3.1 识别

```powershell
python -m biosig identify --file examples/data/eeg_motor_imagery.npz
python -m biosig identify --file examples/data/emg_fatigue.npz
python -m biosig identify --file examples/data/ecg_hrv.npz
```

预期（EEG 因 50 Hz 工频，置信度约 0.75）：

```
eeg01: EEG confidence=0.746
scores: {'EEG': 0.7459, 'EMG': 0.1632, 'ECG': 0.0909}
...
emg01: EMG confidence=0.820
ecg01: ECG confidence=0.768
```

关键点：识别结果带 `evidence`、`quality`、`needs_confirmation`；低置信度不会被静默“取最大”。

### 3.2 计划（不执行）

```powershell
python -m biosig plan --request examples/e2e_request.json
```

预期：

```
plan: plan_demo_multimodal_001
ruleset: 2026.12.14.2 (sha256:...)
- eeg01: EEG p=0.746 needs_confirmation=False
- emg01: EMG p=0.820 needs_confirmation=False
- ecg01: ECG p=0.768 needs_confirmation=False
steps: 42
  demo_multimodal_001_qc_signal_quality_01 qc.signal_quality ...
  ...
```

完整 JSON：

```powershell
python -m biosig plan --request examples/e2e_request.json --json > runs/plan.json
```

### 3.3 运行

```powershell
python -m biosig run --request examples/e2e_request.json --out runs/manual
```

### 3.4 结果

```powershell
Get-ChildItem runs/demo -Recurse | Select-Object FullName,Length
```

关键文件：

| 文件 | 看什么 |
|---|---|
| `runs/demo/report.md` / `.html` | 方法、质量、结果、统计、COBIDAS/TRIPOD、可解释性/校准、AAMI、图、溯源、免责声明 |
| `runs/demo/manifest.json` | plan、42 个 step 的状态/耗时/错误、规则集 hash |
| `runs/demo/results.json` | 每步指标、产物摘要 |
| `runs/demo/events.jsonl` | 运行/步骤事件 |
| `runs/demo/figures/*.png` | 9 张图 |
| `runs/demo/artifacts/*.json` | 端口摘要 |

### 3.5 真实格式快速检查

```powershell
# BIDS/EDF/BDF/WFDB 由 M0 自动识别；也可直接调用 formats
python -c "from biosig.formats import write_bids, read_bids; print('formats ok')"

# 测试内含 EDF/BDF/WFDB/BIDS 往返
python -m unittest tests.test_advanced.FormatTests -v
```

报告会自动包含：

- `## 5. 规范与合规`：COBIDAS MEEG 10 项 + TRIPOD+AI 13 项，`missing` 显式列出；
- `## 6. 可解释性、校准与稳定性`：归因/稳定性、Brier/ECE；
- `## 7. ECG AAMI EC57 / MIT-BIH 评价`：有逐搏标注时输出 Se/PPV/FPR；没有时显式写 missing。

程序化读取：

```powershell
python -c "import json; d=json.load(open('runs/demo/results.json',encoding='utf-8')); print(d['status']); [print(s['step_id'], s['metrics']) for s in d['steps'] if s['metrics']]"
```

本次实际指标（2026-12-14）：

| 指标 | 值 |
|---|---|
| 识别 | EEG 0.746 / EMG 0.820 / ECG 0.768 |
| 计划/执行 | 42 / 42 success |
| EEG epochs | 40（0 dropped） |
| EEG 特征 | 176（80 频域 + 96 时域） |
| LogReg CV | accuracy 1.000 |
| CSP | accuracy 0.95 |
| 原始波形 1D CNN | accuracy 0.65 |
| MLP CV | accuracy 0.975 |
| FOOOF | exponent ≈ 1.02；5 peaks |
| 概率校准 | Brier 0.007；ECE 0.045 |
| 置换检验 | 176 特征；min p=0.002；min FDR q=0.016 |
| wPLI | 0.176 |
| Granger | max F=8.00；min p=0.0011 |
| EMG 中值频率斜率 | −0.999 Hz/s（R²=0.999） |
| EMG 趋势 p | 0.002 |
| ECG | 133 beats；66.8 bpm |
| 合规 | COBIDAS 缺失 C01/C08/C09；TRIPOD 缺失 T10/T11；AAMI 缺标注显式 missing |

> 合成数据分类 100% 只证明链路正确，不代表真实数据性能。

### 3.6 真实附件（EMG/dynamometry Excel）

本附件实际是 30 个 `ID n.xlsx` + `Demographics.xlsx`，由新增的 M0 `.xlsx` reader 接入：

```powershell
# 单个受试者：4 个等长收缩任务 → QC/滤波/EMG 疲劳/趋势/报告
python -m biosig run --request runs/real-data/request_sub01.json --out runs/real-data/sub-01

# 30 受试者队列：EMG_TA 任务 → 受试者级特征 + BBS 回归（ml.train_eval cohort 模式）
python -m biosig run --request runs/real-data/request_cohort_bbs.json --out runs/real-data/cohort-bbs
```

真实数据报告：
- `runs/real-data/sub-01/report.html`（26 步，4 任务；无 ECG/标签，AAMI/ML 显式 missing）
- `runs/real-data/cohort-bbs/report.html`（185 步，30 受试者；BBS 回归 R² 为负，报告如实给出）

---

## 4. 调用链（对照代码）

```
python -m biosig demo
→ biosig.cli.main
→ _cmd_demo
→ generate_demo_dataset / write_demo_request
→ Orchestrator.run
  → plan_only
    → ingest.load_request
    → identification.identify
    → intents.resolve_intents
    → rules.store.RuleStore.load_active
    → rules.engine.RuleEngine.evaluate   (每条流)
    → planner.MethodSelector.select
       → PlanBuilder.add / templates / _add_report_sink / finalize
  → 逐 step:
    → orchestrator._resolve_inputs
    → Capability.validate
    → Capability.run
    → ArtifactStore.put
  → results.json / manifest.json / events.jsonl
```

更细的函数级树见 `docs/00-architecture.md` 第 7.2 节。

---

## 5. 一次规则自更新（实际执行过）

### 5.1 提案

```powershell
python -m biosig rules propose `
  --file examples/rule_proposal.yaml `
  --proposer rule-curator `
  --rationale "32通道运动想象基准显示RBF-SVM优于逻辑回归"
```

得到 `proposal_id`（示例：`prop_3b524d5e99f3`）。

### 5.2 校验

```powershell
python -m biosig rules validate --id prop_3b524d5e99f3
```

预期 `status: validated`；若 effect 是 `replace_pipeline` 或删除 `qc.signal_quality`，会报错并拒绝。

### 5.3 评估

```powershell
python -m biosig rules evaluate --id prop_3b524d5e99f3
```

预期：

```json
{
  "cases": 6,
  "routing_accuracy": 1.0,
  "baseline_accuracy": 0.8333,
  "unexpected_effects": 0,
  "safety_violations": 0,
  "passed": true
}
```

### 5.4 审批 + 影子

```powershell
python -m biosig rules approve --id prop_3b524d5e99f3 --approver reviewer-a
python -m biosig rules activate --id prop_3b524d5e99f3 --approver reviewer-a --stage shadow
```

shadow 阶段：规则被评估，但 `RuleEngine` 只写 `shadow_trace`，计划不变。

### 5.5 灰度 + 全量

```powershell
python -m biosig rules promote --stage canary --approver reviewer-a --percent 10
python -m biosig rules promote --stage active --approver reviewer-a
```

### 5.6 审计

```powershell
python -m biosig rules verify-audit
# {"ok": true, "message": "ok"}
python -m biosig rules diff --from 2026.12.14.1 --to 2026.12.14.2
python -m biosig rules list
```

### 5.7 回滚

```powershell
python -m biosig rules rollback --to 2026.12.14.1 --approver reviewer-a --note "regression"
```

回滚只改 `active.json` 指针；新版本目录保留。

---

## 6. 失败路径演示

### 6.1 ICA 跳过/透传

如果 ICA 不收敛（例如数据秩亏/通道太少）：

- `artifact.ica` 抛 `SkipStep`；
- 编排器检测到该步骤是单 `signal→signal`，把输入信号透传为输出；
- `StepRecord.status="skipped"`，`error` 记录原因；
- 下游继续，报告 methods 表显示该步 skipped。

查看：

```powershell
python -c "import json; d=json.load(open('runs/demo/manifest.json',encoding='utf-8')); [print(s['step_id'], s['status'], s['error']) for s in d['steps'] if s['status']=='skipped']"
```

### 6.2 规则冲突

构造两条同优先级、不同 `ml.train_eval.model` 的规则（测试中有）：

- 两者都不生效；
- `rules/conflicts/*.json` 写记录；
- 计划 `rule_trace` 标 `conflicted`，`needs_review=true`。

### 6.3 规则集被篡改

直接改 `rules/versions/<v>/rules.yaml` 后运行：

```
RuleStoreError: active ruleset checksum mismatch; refusing to route with a modified rule file
```

---

## 7. 测试

```powershell
python -m unittest discover -s tests -v
```

预期：

```
Ran 31 tests in ~12s
OK
```

覆盖：识别、计划契约、规则绕过拒绝、受保护能力、冲突、版本/回滚/审计、规则生效、端到端报告与指标。

---

## 8. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `no events` / 监督分支 skipped | 文件无 events | 用 `epoch.fixed` 的无监督分支；或补事件 |
| `modality confidence low` | 通道名/采样率/频谱证据不足 | 设置 `modality_hint`；或人工确认 |
| `ICA requires at least 3 channels` | 通道太少 | 规则会回避 ICA，退化为回归/透传 |
| `R-peak detection found only N peaks` | ECG 质量差/导联不对 | 检查导联/极性/滤波；必要时人工标注 |
| 报告中文乱码 | 控制台编码，不是文件编码 | 文件为 UTF-8；用浏览器/VS Code 打开 HTML |
| `torch backend is not installed` | 未安装 torch | 使用 `mlp_sklearn` 或安装 torch/braindecode |
| 规则冲突 | 两条同优先级规则相反 | `rules conflicts` 查看；修订/退休一条 |
