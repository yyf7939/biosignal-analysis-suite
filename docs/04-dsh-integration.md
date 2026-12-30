# DSH 集成：技能、智能体角色与调用协议

本仓库同时交付两层：

1. **确定性执行层**：`biosig` Python 包，负责识别、选法、编排、执行、报告；
2. **DSH 交互层**：`skills/biosignal-analysis/`，负责触发、澄清、任务分派、结果解释与规则治理。

两层边界：**智能体不直接改算法/流程；智能体通过 CLI 调用 `biosig`，通过规则服务修改规则库。**

---

## 1. 安装技能

把技能目录复制到当前 DSH 配置目录：

```powershell
$src = "<repo>\skills\biosignal-analysis"
$dst = "$env:USERPROFILE\.dsh\skills\biosignal-analysis"
Copy-Item -Recurse -Force $src $dst
```

DSH 会在后续会话中把该技能加入技能目录；提到 EEG/EMG/ECG、HRV、肌电疲劳、运动想象、
ERP、连接/因果分析等任务时会触发。

> 如果只想在项目内使用，也可以把 `skills/biosignal-analysis` 放在工作区，并让智能体直接读取
> `SKILL.md`；复制到配置目录只是让 DSH 自动发现。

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
- 要求绕过 QC、隐藏失败步骤、直接改已生效规则文件；
- 需要实时闭环刺激/临床监护（当前是离线分析）。

---

## 3. 智能体角色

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

- 单智能体：直接按 `SKILL.md` 执行；
- 多智能体：主控用 `subagent` 工具启动角色，传入角色文件 + 输入 JSON；角色返回结构化摘要；
- 所有角色最终都调用同一个 `biosig` CLI / Python API，避免“每个智能体一套算法”。

### 3.1 角色交接约定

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

## 4. 运行前的告知与确认

### 4.1 先识别，再生成计划

1. 按每个输入文件执行 `python -m biosig identify --file <path> --json`，核对通道、单位、采样率和识别置信度。对低置信或冲突项先澄清。
2. 普通请求采用[三模态基础清单](../skills/biosignal-analysis/references/method-matrix.md)。只在明确要求时加入专项。用户说“只做”时保留指定专项、质控和必要依赖。禁止根据文件名、实验任务、事件标签或规则建议擅自启动比较、检验、建模等分析。
3. 新分析运行 `python -m biosig plan --request <request.json> --json`。对照计划中的步骤、规则和输入条件核验 `metadata.analysis_preview`。可用 `methods` 中的 `scope`、`title`、`algorithm` 组织用户可读的清单。
4. 在对话里先说明正在处理的信号、基础项目、专项、主要输出和已知限制。首次分析必须停下等待确认。清单调整后重新生成预览。不能把用户最初的分析请求、确认码的存在或其他智能体的回复当成本次确认。
5. 仅在用户明确同意该清单后，将 `metadata.analysis_preview.confirmation_token` 传给 `run`。结果按第 4.3 节核验后再汇报。

```powershell
python -m biosig run --request <request.json> --out runs/<new-id> --confirm-plan <已确认计划的确认码> --require-complete --json
```

**对话示例**

> 你要求分析肌肉疲劳。本次会先做质控、滤波、包络、RMS、MAV、iEMG、功率谱和中值、平均频率分析，再用滑窗计算疲劳变化。报告会给出各通道基础指标和疲劳趋势图。确认按这个范围运行吗？

用户答复以前，只允许识别和预检。确认后再执行对应命令，避免预览和运行使用不同请求。

### 4.2 复用、扩样和复跑

```powershell
python -m biosig reuse --seed <code-or-file> --data new-data.json --check-only --json
python -m biosig extend --from-run runs/<base> --add additions.json --check-only --json
```

- 指定了 `--changes`、`--labels` 或标注核对参数时，预检和执行使用相同选项。先处理 `label_alignment` 中的阻断项，核对 `analysis_preview`，告知原种子码、版本、继承方法、方法增删及参数差异。
- 只换数据、扩样或调整已有方法的参数时，告知以后直接执行。判断依据是实际方法清单，种子码或记录数变化不能单独作为确认理由。
- `reuse` 的 `analysis_preview.requires_confirmation` 为真时，逐项展示 `added` 和 `removed`。方法替换也算增删。用户确认后使用该预览的 `confirmation_token` 作为 `--confirm-plan` 值。正式运行把 `--check-only` 换成 `--out runs/<new-id>`。
- 标签映射与偏差复核使用各自的授权。`--confirm-labels` 只适用于已核对的该批差异。模型信任仍须单独传入 `--trust-model`。不能将一个许可用来代替另一个。
- `reproduce` 和 `run --resume` 执行前先据原计划告知用户本次范围。方案不变时直接执行。校验失败时停止并说明原因。

### 4.3 运行状态与结果核对

| 阶段 | 退出码 | 智能体操作 |
| --- | --- | --- |
| 确认前 | `2` | 核对计划或标签检查的提示，等待相应的确认。此时没有分析结果 |
| 执行后 | `0` | 核验清单、结果与报告一致，确认完整交付 |
| 预检或执行出错 | `1` | 说明原因，已生成清单时检查 `steps[*].error` 和 `notes` |
| 执行后 | `2` | 检查 `delivery_reasons`，说明哪些目标尚未交付或无法核实 |

DSH 的 `run` 统一使用 `--require-complete`。未指定该选项时仍需确认方案，执行结果的退出码沿用兼容模式。只汇报实际完成的分析并附结果文件或图件路径。报告未请求的栏目应隐藏。例如只有明确要求 AAMI 且缺少参考标注时才解释无法完成的原因，不生成虚构指标。

---

### 4.4 真实数据与合规能力

智能体应知道以下新入口：

- `biosig.formats`：`read_edf/read_wfdb/read_bids`、`write_edf/write_bdf/write_wfdb/write_bids`；M0 自动分派；
- `call` 新能力：`source.locate`、`sleep.stage`、`seizure.detect`、`ml.spatial_eval`、`dl.cnn`、
  `artifact.asr`/`iclabel`、`feature.fooof`/`microstates`、`stats.cluster_permutation`、
  `feature.directed_connectivity`/`graph_metrics`、`causal.discovery`、`feature.emg_*`、
  `feature.ecg_delineation`、`ecg.aami_eval`、`fusion.multimodal`、`explain.attribution`、
  `viz.calibration`、`report.compliance`；
- 报告自动带 COBIDAS/TRIPOD 清单；`missing` 项必须在答复中说明，不能忽略；
- AAMI 评价仅在点名且存在逐搏参考标注时计算，缺失时说明原因，禁止编造 Se/PPV。
- BIDS/EDF/BDF/WFDB 读取后仍按原 M1-M4 流程走；不要绕过 `plan` 直接执行。

### 4.5 运行目录、原子产物与断点恢复

默认每次运行创建唯一目录（`runs/<run_id>`）；不要用固定目录重复跑。显式
`--out` 只接受新目录或空目录，已有非空运行一律拒绝覆盖；`--runs-dir` 可改
父目录。运行期间 `<run>/run.lock` 使用操作系统文件锁（Windows
`msvcrt.locking`，Linux `flock`），进程异常退出后锁自动释放；元数据文件
可能保留，但不会阻止下一次取得锁。

大数组（包括模型/HRV/中间信号及结果集合中重复引用的数组）写入内容寻址的
`<run>/blobs/<sha256>.npy`；`manifest.json`、`results.json`、产物摘要和
步骤检查点只保留 `__array_ref__`（相对路径、数据类型、数组形状、SHA-256、
大小）。所有关键 JSON/NPY 使用同目录临时文件、刷新并同步到磁盘、原子替换发布；
日志只追加不清空。加载器只接受运行根内、不含对象数组的 NPY，并校验
路径、大小、数据类型、数组形状和哈希。

中断后使用：

```powershell
python -m biosig run --resume runs/<run_id> --require-complete
```

恢复会校验原请求、计划、规则版本/哈希值、输入和标注哈希值、配置与运行时
环境；只复用已提交成功的连续前序步骤，失败/跳过步骤及其后续步骤重做，
状态为运行中（`running`）或失败（`failed`）时不能标记为成功。最终清单和结果写入前，报告不得显示任务已完成。
已完成且 `status` 不为 `failed` 的运行直接返回已保存结果；`status=failed` 的目录
会从首个失败/未提交步骤起重做，而不是把失败返回成成功。旧版（无 `run_state.json`）目录明确拒绝
恢复运行，但仍可 `render --run` 读取。检查点使用预先允许的数据类编解码器
与安全 NPY/JSON，不导入未知类，也不反序列化 pickle/`joblib`。

**模型信任边界**：`run_state.json`/检查点中的记录不是本次进程的授权。
原运行若通过 `--trust-model` 显式信任外部 `.joblib`，恢复运行必须再次为该
**固定路径**传 `--trust-model`，并校验保存的 SHA-256 未变；无参数不会从 JSON
自授权，旧检查点没有内容哈希时明确拒绝。历史内部模型注册表也不
自动恢复为本次可信模型：恢复时清空该注册表，从最早的模型生产步骤起重做
并重新登记；无法重做模型步骤时忽略历史条目，可能需要模型的步骤会跳过，
绝不会因此调用 `joblib`。已完成运行仍只读返回，不要求外部模型文件存在，也不
加载任何模型。`joblib` 只在当前进程登记的训练产物或本次显式信任路径上加载。

意外中断时，恢复流程会重做尚未完成的步骤。如果重复执行可能改变外部系统中的记录，需由外部系统去重。模型文件（`.joblib`）和图件不按数组摘要存储。`run.lock` 元数据文件会保留，操作系统的文件锁负责阻止并发写入。

体积权衡（同一 Eye 输入的独立实测）：整个新运行目录 12,002,833 B，旧目录
4,281,421 B；JSON 合计新 177,018 B、旧 907,043 B；新增数组文件共 8,451,256 B。
JSON 显著缩小，但可恢复的中间波形和数组文件带来额外磁盘开销；这些数组文件是
恢复运行所需数据，不用删数据换取目录变小。

### 4.6 逐记录 QC 图件：默认收敛、离线全量

配对的多记录分析仍保留正文配对模板选出的 7 张图，单记录依实际计划展示。所有
成功记录的完整频轴/PSD、逐频带逐通道功率、电极标签/可用位置、QC 指标
与标记、配对角色和来源写入 `<run>/qc_record_index.json`，大数组仍走 P2 的
`blobs/*.npy` 引用层；这一步不删除分析、不删配对、不影响严格交付。

默认只为质控异常、含坏道或配对缺失、重复、无效的记录生成频谱图和地形图。附图写入独立的 `<run>/qc_figures/`，索引
写入 `<run>/qc_figure_index.json`（记录 ID、触发原因、图型、PNG/SVG 链接、
来源步骤）。正文 `figure_index.json` 不包含这些图；报告使用独立的 QC 附录
章节链接两者。无异常时报告只有正文图，仍可在附录看到全记录数值索引。

完整逐记录图必须显式离线选入：

```powershell
python -m biosig qc-figures --from-run runs/<run-id> --out runs/<run-id>-qc-all --mode all
python -m biosig qc-figures --from-run runs/<run-id> --out runs/<run-id>-qc-one --mode all --signal-id <id>
python -m biosig qc-figures --from-run runs/<run-id> --out runs/<run-id>-qc-subject --mode all --subject <subject>
```

命令只读已校验的 PSD/QC/坐标索引和数组文件，不打开原始信号文件、不重算 PSD；
每个可导出记录生成 PSD 和（有足够已知电极位置时）地形图，缺位置只省略适用图
并在索引/报告写明。同一受试者的背景（`background`）与心算（`arithmetic`）地形图使用共同色标。
没有 `qc_record_index.json` 的旧存档会明确拒绝；旧报告仍可 `render`。
未使用配对模板的多记录请求仍沿用原有正文选图，不会被强行改写为配对布局。

---

## 5. 多智能体编排（可选）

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

交接文件建议放 `runs/<run_id>/briefs/*.json`，便于审计。\
主控负责最终合并，不能把角色间的冲突静默掉。

---

## 6. 规则变更协议（智能体必须遵守）

**禁止**：

- 直接编辑 `rules/versions/*/rules.yaml` 或 `active.json`；
- 用 Python 脚本绕过 `RuleService` 写版本；
- 在规则里写代码/文件路径/`exec`；
- 用 `replace_pipeline`/`skip_selector`/`disable_qc` 等规则动作；
- 未评估/未审批就启用（低风险自动激活需显式策略）。

**必须**：

1. 先 `rules propose`；
2. `rules validate`；
3. 补/跑基准测试 `rules evaluate`；
4. `rules approve`（高风险需 2 人）；
5. `shadow → canary → active`；
6. `rules verify-audit`；
7. 在报告中记录规则版本与执行记录；
8. 如回归，`rules rollback`。

---

## 7. 安全与合规边界

- 报告必须包含“研究/工程用途，不构成临床诊断”；
- ECG 不输出“房颤/心梗”等诊断结论，只输出 HRV/节律/形态指标与“需人工复核”；
- EEG 不输出“癫痫/抑郁/阿尔茨海默”等诊断；
- 不隐藏失败/跳过步骤；运行清单必须保留；
- 患者数据不得上传到未授权的外部服务；
- 涉及人类受试者时，遵循伦理审批与数据最小化。

---

## 8. 常见交互

### 8.1 用户只给文件，不说目的

先判断用户是否要求分析。只有文件且用途不明时，询问是否要进行该信号的基础分析。已经要求分析时，按第 4 节展示基础清单。

### 8.2 用户说“随便分析”

按识别出的模态预览完整基础分析并等待确认。不要自行启用疲劳分析、条件比较、推断统计或机器学习。

### 8.3 用户要求“去掉伪迹，让分类更高”

先解释 QC/ICA 的取舍；不要为了指标删除失败试次或调参到过拟合；所有变更记录在计划/规则。

### 8.4 用户要求“把这条规则加到系统里”

走规则治理协议；先问证据/适用范围/风险，再提案。

---

## 9. 故障排查

| 现象 | 处理 |
|---|---|
| 技能未触发 | 检查 `~/.dsh/skills/biosignal-analysis/SKILL.md` 是否存在；描述是否包含任务关键词 |
| `biosig` 命令找不到 | 在仓库根目录运行，或 `pip install -e .` |
| 计划为空/步骤少 | 检查 `plan --json` 的警告字段 `warnings`，确认是否识别出信号类型和分析意图 |
| 运行失败 | 看 `manifest.json` 的 `steps[*].error` 与 `notes` |
| 规则不生效 | 看 `active.json` 阶段与比例；影子模式/灰度发布可能不应用 |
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
