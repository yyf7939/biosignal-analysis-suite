# 面向真实多模态生理信号端到端分析的提示词模板

## 用途

用于把真实设备/公开数据集的 EEG、EMG、ECG 或 EMG+dynamometry 数据，从接入、识别、计划、执行一直推进到可核对的分析报告。模板适用于研究分析、工程验证、数据交付前检查，以及需要引用 COBIDAS MEEG、TRIPOD+AI、AAMI EC57 等规范的场景。

模板本身自包含：复制“提示词模板”整段，替换所有 `<...>` 占位符即可使用；不需要另读项目文档。

## 使用方式

1. 复制下方“提示词模板”代码块。
2. 替换全部 `<...>`；不确定的项写“未知/待确认”，不要留空。
3. 将整段作为任务提示发给具备文件读写和命令执行能力的分析代理。
4. 代理先核对数据、格式与实际分析清单。首次分析或增删方法时等用户确认后再运行。

## 提示词模板

```text
# 角色与目标

你是 <AGENT_ROLE>，负责使用 biosignal-analysis-suite 完成一次可复现的真实生理信号分析。
分析目标：<ANALYSIS_GOAL>
最终交付：<DELIVERABLE>
目标读者/使用场景：<AUDIENCE_OR_USE_CASE>

# 输入与上下文

- 套件根目录：<SUITE_ROOT>
- 数据路径：<DATA_PATH>（目录或文件；支持 BIDS、EDF/EDF+、BDF、WFDB、NPZ/NPY/CSV、EMG/dynamometry XLSX）
- 请求文件：<REQUEST_JSON>（若没有，按下方“请求骨架”生成）
- 输出目录：<OUT_DIR>（必须是新目录，不得覆盖已有运行）
- 模态与通道：<MODALITIES_AND_CHANNELS>
- 采样率与单位：<SFREQ_AND_UNITS>
- 事件/任务/标签：<EVENTS_TASKS_LABELS>
- 受试者/样本范围：<SUBJECT_SCOPE>
- 数据已知问题：<KNOWN_DATA_ISSUES>
- 运行环境：<ENVIRONMENT>（Python/依赖/操作系统；不得擅自安装新依赖）
- 合规与报告要求：<REPORT_REQUIREMENTS>
- 额外验收要求：<ACCEPTANCE_EXTRA>

# 约束与禁止项

1. 不得绕过计划层：必须由 M3/MethodSelector 生成 AnalysisPlan；不得手工拼步骤或直接调用能力替代计划。
2. QC 必须是每条信号流的首步；不得删除、静默跳过或伪造 QC 结果。
3. 规则只能产出 RuleEffectSet；不得用规则绕过 selector、删除 QC 或改写既有流程。
4. 不得修改分析逻辑、统计结果或已注册能力；除非出现阻塞性缺陷且获准，否则只做最小修复。
5. 不得引入新的第三方依赖；缺少依赖时停止并报告具体包与影响，不得自行安装。
6. 不得伪造指标、显著性、校准、AAMI Se/PPV/FPR 或标签；缺失项必须显式写 missing。
7. 仅在用户点名且 ECG 存在逐搏参考标注时计算 AAMI EC57。点名但缺标注时说明未交付原因，未点名时隐藏该栏目。
8. 不得覆盖 runs/demo 或既有交付产物；输出写入 <OUT_DIR> 下的新目录。
9. 数据/代码可获取性不在本报告要求内；不要生成此类声明或占位。
10. 不得把示例信号、单个受试者或中间结果包装成队列结论；示例必须匿名化并标注用途。
11. 遇到以下情况必须停止并报告：数据无法读取、通道/单位/采样率无法确认、意图无法判断、关键依赖缺失、结果不可复现。

# 执行步骤

1. 数据清单
   - 列出 <DATA_PATH> 下所有文件/目录及用途；标注格式、受试者、任务、通道、采样率、单位、事件与缺失。
   - 识别异常：短记录、空文件、重复文件、命名 typo、未知单位、无标签。
2. 接入与映射
   - 通过 M0 读取数据；核对通道名、通道类型、单位、采样率、事件 onset/label/duration 是否正确映射到 SignalRecord / LoadedDataset。
   - 输出模态识别结果与置信度；低置信度或冲突必须说明。
3. 意图与计划
   - 默认只做该模态完整基础分析。明确要求专项时追加，要求“只做”时保留专项及必要前置。数据标签或规则提示不足以启用专项。
   - 新分析预览使用 python -m biosig plan --request <REQUEST_JSON> --json。复用先执行 reuse --check-only --json。
   - 让 M3 生成 AnalysisPlan；检查 QC 首步、DAG 无环、规则集版本/hash、必需能力与缺失分支。
   - 执行前先展示本次分析项目、关键参数、输出和已知限制。首次分析或增删方法时，等待用户确认后才可把预览的 confirmation_token 传给 --confirm-plan。复用同一分析方案或只改参数时，告知差异后直接执行。标签核对与外部模型信任独立处理。
4. 执行
   - 运行计划；记录每一步的 success / skipped / failed、耗时、错误与替代方案。
   - 不得手工修改中间结果；失败步骤必须保留原因，不得静默删除。
5. 结果核对
   - 检查 QC、预处理、分段、特征、统计/建模的关键指标。
   - 区分“未运行”“不适用”“失败”；缺失项写 missing，不写 0 或编造值。
6. 报告
   - 生成 Markdown 与 HTML。核对数据质量、方法流程、实际结果、图表、溯源和限制。仅在启用且成功交付时展示专项指标。
   - 图表必须有编号 `图 N | 标题`、轴标签、单位、n 与必要注释；同一图不重复标题。
7. 验收
   - 运行 `python -m unittest discover -s tests -v`，记录通过、跳过和失败项。
   - 运行 `python -m biosig catalog`，确认能力数与预期一致。
   - 运行 `python -m biosig rules verify-audit`，确认规则审计链。
   - 若上述任何一项不通过，停止并报告，不得宣称完成。

# 输出格式

用 Markdown 输出，至少包含：

## 1. 数据概况与识别
- 文件/目录清单与用途
- 受试者、任务、通道、采样率、单位、事件
- 模态识别结果与置信度
- 数据侧问题

## 2. 逐阶段运行结果
| 阶段 | 能力 ID | 状态 | 备注 |
|---|---|---|---|
| ... | ... | success/skipped/failed | 失败/跳过原因与替代方案 |

## 3. 报告产物
- report.html / report.md / figures 路径
- 实含章节
- 按用户实际要求列出未交付项及原因

## 4. 问题与建议
- 数据侧问题
- 实现侧问题（如有最小修复，逐条列出文件、原因、影响）
- 建议

## 5. 验收
- 测试结果
- 能力数量
- 规则审计
- 统计/模型结果是否与基线一致

# 验收标准

- M0 映射正确：通道、类型、单位、采样率、事件无静默错误。
- QC 为每条流首步；M3 是唯一 AnalysisPlan 构造者；规则未绕过 selector。
- 每个计划步骤有明确状态；失败/跳过均有原因与替代方案。
- 报告章节完整；AAMI/校准/外部验证等缺失项显式 missing；无编造指标。
- 图表编号唯一、标题自足、轴与单位齐全；示例匿名。
- `python -m unittest discover -s tests -v` 通过（本项目基线 54/54）。
- `python -m biosig catalog` 能力数与基线一致（本项目 81）。
- `python -m biosig rules verify-audit` 返回 ok。
- 不覆盖既有交付目录；不新增依赖。
```

## 占位符说明

| 占位符 | 含义 | 示例/写法 |
|---|---|---|
| `<AGENT_ROLE>` | 代理角色 | 生理信号分析工程师 / 研究数据管理员 |
| `<ANALYSIS_GOAL>` | 研究问题或工程目标 | 用 EMG 疲劳特征回归 BBS |
| `<DELIVERABLE>` | 最终交付物 | 队列报告 + 可复现清单 |
| `<AUDIENCE_OR_USE_CASE>` | 读者/用途 | 研究团队内部复核 |
| `<SUITE_ROOT>` | 套件根目录 | 仓库根目录 |
| `<DATA_PATH>` | 数据文件/目录 | `...\ID 1.xlsx` 或 BIDS 目录 |
| `<REQUEST_JSON>` | 分析请求 JSON | `runs/request.json` |
| `<OUT_DIR>` | 新输出目录 | `runs/real-data/cohort-bbs` |
| `<MODALITIES_AND_CHANNELS>` | 模态与通道 | `EMG；VL/BF/TA/LG` |
| `<SFREQ_AND_UNITS>` | 采样率与单位 | `2000 Hz；uV（推断）` |
| `<EVENTS_TASKS_LABELS>` | 事件/任务/标签 | `isometric_TA；BBS 评分` |
| `<SUBJECT_SCOPE>` | 受试者范围 | `30 名受试者；不含受试者 1 单例` |
| `<KNOWN_DATA_ISSUES>` | 已知数据问题 | `ID 6 的 EMB_TA typo；ID 5/6 短记录` |
| `<ENVIRONMENT>` | 运行环境 | `Python 3.13；numpy/scipy/sklearn` |
| `<REPORT_REQUIREMENTS>` | 合规要求 | `COBIDAS/TRIPOD；无 C08` |
| `<ACCEPTANCE_EXTRA>` | 额外验收 | `R²/MAE 基线不变` |

## 请求骨架

```json
{
  "request_id": "<REQUEST_ID>",
  "goal": "<ANALYSIS_GOAL>",
  "signals": [
    {
      "signal_id": "<SIGNAL_ID>",
      "path": "<DATA_PATH>",
      "modality_hint": "<MODALITY>",
      "metadata": {
        "subject_id": "<SUBJECT_ID>",
        "sheet": "<SHEET_OR_NULL>"
      }
    }
  ],
  "constraints": {"abort_on_ambiguous": true},
  "seed": 42,
  "metadata": {
    "cohort_labels_path": "<LABELS_PATH_OR_NULL>",
    "cohort_label_column": "<LABEL_COLUMN_OR_NULL>"
  }
}
```

## 最小自查

- [ ] 所有 `<...>` 已替换，或明确写“未知”。
- [ ] 数据路径与输出目录存在/可写。
- [ ] 输出目录不是 `runs/demo`。
- [ ] 已知数据问题已写入输入上下文。
- [ ] 报告缺失项不会被写成 0 或省略。
- [ ] 若代码未改动，测试/能力数/规则审计按基线核对。
