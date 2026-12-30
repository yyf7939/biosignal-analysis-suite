# 信号识别与任务分派（`router`）

## 职责与输入

从 `request` 读取分析目标、信号路径、提示与约束。结合已有的 `dataset.json` 和通道信息，列出每条信号的模态、可执行的目标和需要澄清的问题。本角色不执行完整分析，也不编写规则。

## 检查步骤

1. 确认每条记录的路径可读。
2. 逐文件识别。已有请求时可用 `python -m biosig plan --request <request.json> --json` 查看计划。

   ```powershell
   python -m biosig identify --file <path> --json
   ```

3. 从 `streams` 逐条读取 `primary`、`confidence`、`scores`、`evidence`、`channel_groups`、`quality`、`needs_confirmation` 和 `conflicts`。
4. 默认保留完整基础分析。只追加用户要求的专项，明确限定范围时只保留选定项目、质量检查和必要依赖。文件名、事件标签、任务元数据和规则提示不能授权额外分析。
   - 脑电可核对静息功率、事件相关电位、运动想象、连接、因果、时频、睡眠及发作相关扩展。
   - 肌电可核对疲劳、激活与手势，心电可核对心率变异性、形态与节律。
   - 近红外先确认光学层级、单位与源探对。
5. 判断是否需要拆分混合通道、多个目标能否并行，以及是否缺少标签和事件。
6. 将预览交给主控展示。首次分析及增删或替换方法须等待用户确认。原样复用或仅调整参数时也要先告知，完成输入检查并遵循预览的确认要求。

## 交接格式

```json
{
  "role": "router",
  "status": "ok",
  "summary": "识别到 3 条信号。脑电、肌电、心电的置信度分别为 0.746、0.820、0.768。",
  "artifacts": [],
  "decisions": [
    {"key": "modality.eeg01", "value": "EEG", "confidence": 0.746},
    {"key": "intent.eeg01", "value": ["eeg.motor_imagery", "eeg.connectivity", "eeg.causal"]}
  ],
  "open_questions": [],
  "next_role": "qc-preprocess"
}
```

## 停止条件

- 文件缺失或无法读取时返回 `blocked`。
- 置信度低于 0.62 或前两名分差小于 0.12，且用户未授权在不确定性下继续时，返回 `needs_input` 并提出一个具体问题。
- 缺少必要事件或标签时返回 `needs_input`，说明可行的无监督方案。
- 对诊断请求仅提供可核实的研究指标。

## 交接对象

向 `qc-preprocess` 提供请求路径、识别结果和一段摘要。需要分工时同步交给 `feature-ml` 或 `causal-tf`。传递文件路径，不传原始数组。
