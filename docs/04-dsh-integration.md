# DSH 集成：skill、agent 角色与调用协议

本仓库同时交付两层：

1. **确定性执行层**：`biosig` Python 包，负责识别、选法、编排、执行、报告；
2. **DSH 交互层**：`skills/biosignal-analysis/`，负责触发、澄清、任务分派、结果解释与规则治理。

两层边界：**agent 不直接改算法/流程；agent 通过 CLI 调用 `biosig`，通过规则服务修改规则库。**

---

## 1. 安装 skill

把技能目录复制到当前 DSH profile：

```powershell
$src = "<repo>\skills\biosignal-analysis"
$dst = "$env:USERPROFILE\.dsh\skills\biosignal-analysis"
Copy-Item -Recurse -Force $src $dst
```

DSH 会在后续会话中把该技能加入技能目录；提到 EEG/EMG/ECG、HRV、肌电疲劳、运动想象、
ERP、连接/因果分析等任务时会触发。

> 如果只想在项目内使用，也可以把 `skills/biosignal-analysis` 放在工作区，并让 agent 直接读取
> `SKILL.md`；复制到 profile 只是让 DSH 自动发现。

---

## 2. 触发条件

适合加载：

- 用户给出 `.npz/.npy/.csv`（或未来 EDF/BDF）生理信号文件，要求分析；
- 用户问“这组 EEG 能做什么”“EMG 是否疲劳”“ECG HRV 怎么算”；
- 用户要“从预处理到统计/报告”的完整流程；
- 用户要新增/修改分析规则，且需要可审计；
- 用户要检查某次运行的计划、指标、报告或规则版本。

不适合：

- 纯临床诊断/治疗建议；
- 没有数据、只要泛泛的“EEG 文献综述”；
- 要求绕过 QC、隐藏失败步骤、直接改 active 规则文件；
- 需要实时闭环刺激/临床监护（当前是离线分析）。

---

## 3. Agent 角色

技能附带 6 个角色提示词（`skills/biosignal-analysis/agents/`）：

| 角色 | 负责 | 主要产物 |
|---|---|---|
| `router` | 识别模态/意图，决定是否需要澄清 | `RoutingBrief` |
| `qc-preprocess` | 审阅质量、滤波/参考/伪迹策略 | `PreprocessBrief` |
| `feature-ml` | 特征、降维、ML/DL、CV 与泄漏审查 | `ModelBrief` |
| `causal-tf` | 时频、连接、因果、统计解释 | `CausalBrief` |
| `reporter` | 汇总结果、写报告、限制性声明 | `ReportBrief` |
| `rule-curator` | 规则提案、评估、审批、灰度、回滚 | `RuleChangeBrief` |

角色是**提示词**，不是独立服务。调用方式：

- 单 agent：直接按 `SKILL.md` 执行；
- 多 agent：lead 用 `subagent` 工具启动角色，传入角色文件 + 输入 JSON；角色返回结构化 brief；
- 所有角色最终都调用同一个 `biosig` CLI / Python API，避免“每个 agent 一套算法”。

### 3.1 角色 handoff 约定

每个角色输出 JSON：

```json
{
  "role": "router",
  "status": "ok",
  "summary": "...",
  "artifacts": ["runs/xxx/manifest.json"],
  "decisions": [{"key": "modality", "value": "EEG", "confidence": 0.746}],
  "open_questions": [],
  "next_role": "qc-preprocess"
}
```

`status`：`ok | needs_input | blocked | failed`。  
`blocked` 必须给出具体原因与建议；不能只说“无法完成”。

---

## 4. 单 agent 工作流

```
1. 读取用户请求与文件
2. 运行 python -m biosig identify（每个文件）
3. 若置信度低/证据冲突/缺事件/缺标签：
   - 向用户提一个具体问题，或设置 modality_hint / intent_hints
4. 运行 python -m biosig plan --json，审阅 DAG
5. 运行 python -m biosig run --require-complete（严格交付模式）
6. 读取 results.json / manifest.json / report.html
7. 用 3–6 条要点解释：识别、方法、主要指标、限制
8. 若用户要改规则：走 rules propose → validate → evaluate → approve → activate
```

### 4.1 为什么先 `plan` 再 `run`

- 计划是纯数据，可在不跑算法的情况下检查：模态、意图、步骤、参数、规则 trace；
- 提前发现“没有事件却选了监督分支”“通道不足却选了 ICA”等问题；
- 便于用户/审阅者批准方法，而不是跑完才看到。

### 4.2 结果解释模板

```
识别：EEG 0.75 / EMG 0.82 / ECG 0.77；低置信度项：无
方法：EEG 0.5–45 Hz + 50 Hz 陷波 + 平均参考 + ICA；EMG 20–450 Hz；ECG 0.5–40 Hz
主要结果：
- 运动想象 LogReg CV accuracy 1.00（合成数据），MLP 0.975
- 置换检验 176 特征，min FDR q=0.016
- wPLI 0.176；Granger max F=8.00, min p=0.0011
- EMG 中值频率斜率 −0.999 Hz/s（p=0.002）
- HRV 133 beats, 66.8 bpm
限制：合成数据；真实数据需受试者分组 CV；Granger 是预测性因果；ECG 非诊断
产物：report.html / manifest.json / results.json
```

### 4.3 交付退出码（严格模式）

DSH 的分析调用统一使用严格模式：

```powershell
python -m biosig run --request <request.json> --out runs/<name> --require-complete
```

| 退出码 | 含义 | agent 动作 |
|---|---|---|
| `0` | 执行成功且 `delivery_status=complete`；manifest、`results.json`、`report.md` 一致，报告文件存在 | 正常汇报 |
| `1` | 执行失败（`status=failed`） | 读 `steps[*].error`／`notes`，说明失败原因，不重跑掩盖 |
| `2` | 部分交付、目标未完成，或产物无法核验（`partial`／`incomplete`） | 读 `delivery_reasons`，明确说明缺失结果，不得补写指标 |

不加 `--require-complete` 时保留旧语义：`status=success` 即返回 `0`，
所以 `degraded` 或目标未完成的运行也可能返回 `0`；不能用它判断交付。
`--json` 会额外输出 `delivery_status`、`delivery_reasons`、`exit_code` 与
`strict_problems`。

典型目标未完成：用户明确要求 AAMI EC57 评价，但数据没有逐搏参考标注。
此时报告不给出 AAMI 表，`delivery_status=incomplete`，严格模式退出码为 `2`。

---

### 4.4 v0.2 真实数据/合规能力

Agent 应知道以下新入口：

- `biosig.formats`：`read_edf/read_wfdb/read_bids`、`write_edf/write_bdf/write_wfdb/write_bids`；M0 自动分派；
- `call` 新能力：`source.locate`、`sleep.stage`、`seizure.detect`、`ml.spatial_eval`、`dl.cnn`、
  `artifact.asr`/`iclabel`、`feature.fooof`/`microstates`、`stats.cluster_permutation`、
  `feature.directed_connectivity`/`graph_metrics`、`causal.discovery`、`feature.emg_*`、
  `feature.ecg_delineation`、`ecg.aami_eval`、`fusion.multimodal`、`explain.attribution`、
  `viz.calibration`、`report.compliance`；
- 报告自动带 COBIDAS/TRIPOD 清单；`missing` 项必须在答复中说明，不能忽略；
- AAMI 评价必须有逐搏标注；没有标注时报告显式 missing，agent 不得编造 Se/PPV；
- BIDS/EDF/BDF/WFDB 读取后仍按原 M1-M4 流程走；不要绕过 `plan` 直接执行。

---

## 5. 多 agent 编排（可选）

适合：

- 多模态、多意图，需要并行审阅；
- 需要独立复核（特征/ML 与因果/统计分开）；
- 需要规则治理与结果报告分离。

推荐拓扑：

```
lead
├─ router（识别 + 澄清）
├─ qc-preprocess（质量/伪迹策略）
├─ feature-ml（特征/ML/DL/CV）
├─ causal-tf（时频/连接/因果/统计）
├─ reporter（报告）
└─ rule-curator（仅当要改规则）
```

handoff 文件建议放 `runs/<run_id>/briefs/*.json`，便于审计。  
lead 负责最终合并，不能把角色间的冲突静默掉。

---

## 6. 规则变更协议（agent 必须遵守）

**禁止**：

- 直接编辑 `rules/versions/*/rules.yaml` 或 `active.json`；
- 用 Python 脚本绕过 `RuleService` 写版本；
- 在规则里写代码/文件路径/`exec`；
- 用 `replace_pipeline`/`skip_selector`/`disable_qc` 等 effect；
- 未评估/未审批就 activate（低风险自动激活需显式策略）。

**必须**：

1. 先 `rules propose`；
2. `rules validate`；
3. 补/跑 benchmark `rules evaluate`；
4. `rules approve`（high risk 需 2 人）；
5. `shadow → canary → active`；
6. `rules verify-audit`；
7. 在报告中记录规则版本与 trace；
8. 如回归，`rules rollback`。

---

## 7. 安全与合规边界

- 报告必须包含“研究/工程用途，不构成临床诊断”；
- ECG 不输出“房颤/心梗”等诊断结论，只输出 HRV/节律/形态指标与“需人工复核”；
- EEG 不输出“癫痫/抑郁/阿尔茨海默”等诊断；
- 不隐藏失败/跳过步骤；manifest 必须保留；
- 患者数据不得上传到未授权的外部服务；
- 涉及人类受试者时，遵循伦理审批与数据最小化。

---

## 8. 常见交互

### 8.1 用户只给文件，不说目的

先识别，再给 2–3 个候选意图：

```
这组信号更像 EEG（0.75）。可以做：
1) 静息态 alpha 功率与地形图；
2) 事件相关电位/时频；
3) 若你有事件标签，可做分类/连接/因果。
你想先做哪一个？
```

### 8.2 用户说“随便分析”

运行 `generic_explore`（QC + PSD + 波形），报告限制，并给下一步建议；不要擅自做监督学习。

### 8.3 用户要求“去掉伪迹，让分类更高”

先解释 QC/ICA 的取舍；不要为了指标删除失败 trial 或调参到过拟合；所有变更记录在计划/规则。

### 8.4 用户要求“把这条规则加到系统里”

走规则治理协议；先问证据/适用范围/风险，再提案。

---

## 9. 故障排查

| 现象 | 处理 |
|---|---|
| 技能未触发 | 检查 `~/.dsh/skills/biosignal-analysis/SKILL.md` 是否存在；描述是否包含任务关键词 |
| `biosig` 命令找不到 | 在仓库根目录运行，或 `pip install -e .` |
| 计划为空/步骤少 | 检查 `plan --json` 的 warnings；可能是未识别/意图未命中 |
| 运行 failed | 看 `manifest.json` 的 `steps[*].error` 与 `notes` |
| 规则不生效 | 看 `active.json` stage/percent；shadow/canary 可能不应用 |
| 规则冲突 | `rules conflicts`；修订/退休一条 |
| 报告中文乱码 | 文件是 UTF-8；用浏览器/VS Code 打开 HTML |

---

## 10. 相关文件

- `skills/biosignal-analysis/SKILL.md`
- `skills/biosignal-analysis/references/workflow.md`
- `skills/biosignal-analysis/references/method-matrix.md`
- `skills/biosignal-analysis/references/contracts.md`
- `skills/biosignal-analysis/references/rule-governance.md`
- `skills/biosignal-analysis/references/quality-and-safety.md`
- `skills/biosignal-analysis/agents/*.md`
- `docs/00-architecture.md` ~ `docs/03-end-to-end.md`
