# 分析流程检查清单

## 1. 请求模板

```json
{
  "request_id": "analysis_001",
  "goal": "请完成 EEG 基础分析",
  "signals": [
    {
      "signal_id": "eeg01",
      "path": "data/sub-01/eeg.npz",
      "modality_hint": null,
      "ch_names": null,
      "sfreq": null,
      "units": "uV",
      "events": [],
      "metadata": {"subject_id": "sub-01", "session": "01"}
    }
  ],
  "intent_hints": [],
  "constraints": {"abort_on_ambiguous": false},
  "outputs": ["report", "figures", "metrics"],
  "seed": 42,
  "user_role": "researcher"
}
```

填写规则

- 为每条信号指定唯一且稳定的 `signal_id`。
- `path` 可用绝对路径或相对于请求文件的路径。
- 文件本身缺少采样率或通道名时，按需填写 `sfreq` 或 `ch_names`。
- 事件的 `onset` 以秒为单位，`label` 使用字符串。
- 多受试者任务填写 `metadata.subject_id`，供分组交叉验证使用。
- 共享运行结果前，确认 `metadata` 不含凭据或可识别患者身份的信息。

## 2. 输入检查

- [ ] 文件存在且可读取。
- [ ] 格式受支持，例如 `.npz`、`.npy`、`.csv`。EDF/BDF 由对应格式读取器处理。
- [ ] 采样率已知或可推导。
- [ ] 已确认通道名。使用 `CH1` 等通用名称会降低模态识别置信度。
- [ ] 已确认单位（`uV`、`mV`、`V`）。单位错误会影响阈值和报告。
- [ ] 需要分段或监督学习时，已核查所需事件。
- [ ] 分类或 ERP 分析所需的标签齐全。
- [ ] 重复测量或多受试者任务具有受试者或组别标识。

## 3. 模态识别审查

```powershell
python -m biosig identify --file <path> --json
```

| 字段 | 可接受结果 | 异常时的处理 |
|---|---|---|
| `confidence` | ≥ 0.62 | 向用户确认、设置模态提示，或补充通道 |
| `needs_confirmation` | `false` | 告知用户需确认的事项，确认后再继续 |
| `conflicts` | 为空 | 设置模态提示或向用户确认，并记录冲突 |
| `channel_groups` | 单个一致的通道组 | 混合记录按组拆分或选取目标通道 |
| `quality.line_noise_ratio` | < 0.2 | 考虑陷波，确认工频为 50 Hz 还是 60 Hz |
| `quality.flatline_ratio` | 0 | 排除平直通道 |
| `quality.clipping_ratio` | < 0.01 | 标记饱和，避免幅值特征 |
| `quality.nan_ratio` | 0 | 清理、插值或剔除 |

## 4. 计划审查

```powershell
python -m biosig plan --request <request.json> --json
```

- [ ] 每条信号从 `qc.signal_quality` 开始。
- [ ] 普通任务只选该模态的基础分析。点名专项时保留基础并追加专项。明确要求“只做”才精简至必要步骤。
- [ ] 任务标签、文件名、已有事件和规则建议未擅自开启专项。排除的项目没有出现在可执行步骤中。
- [ ] 已将 `metadata.analysis_preview` 中的项目、主要输出和已知限制告知用户。首次分析已等待用户明确确认。
- [ ] 计划意图与用户目标一致，无遗漏或多余分支。
- [ ] 已安排必需步骤，例如工频噪声偏高时的陷波。
- [ ] 去除或禁止某步骤后，下游端口仍有可用输入。
- [ ] 监督学习分支具备所需的标签和事件。
- [ ] `warnings` 没有提示缺失必需步骤。
- [ ] `rule_trace` 没有预期之外的 `conflicted` 状态。
- [ ] 规则集版本和哈希 `ruleset_version/hash` 符合预期。

## 5. 执行与交付状态

```powershell
python -m biosig run --request <request.json> --out runs/<name> --confirm-plan <已确认计划的确认码> --require-complete --json
```

- 首次运行缺少有效计划确认码时返回 `2`，没有开始分析。回到计划审查，将用户确认过的 `metadata.analysis_preview.confirmation_token` 传给 `--confirm-plan`。
- 复用时先预检并告知种子、清单及差异。仅换数据、追加合规记录、按原方案复跑或修改已有参数时直接执行。若 `reuse --check-only --json` 显示增删或替换方法，等待用户确认后使用 `analysis_preview.confirmation_token`。标签确认和外部模型信任另行核对。
- 退出码 `0` 表示执行成功且 `delivery_status=complete`。核对运行清单、`results.json` 和 `report.md`，并确认报告文件存在。
- 退出码 `1` 表示执行失败（`status=failed`）。查看 `manifest.json` 的 `steps[*].error` 和 `notes`。
- 退出码 `2` 表示部分交付、未完整交付或无法确认交付。查看 `delivery_reasons`。即使 `status=success`，也只能报告实际产出的结果。
- 兼容模式省略 `--require-complete` 时，`status=success` 可能返回 `0`，包括部分交付或未完整交付。判断交付是否完整时，请使用严格模式。
- 发现失败时先说明原因，再决定是否修改规则或计划重跑。

## 6. 结果解释

### 分类

- 报告 `accuracy`、`balanced_accuracy`、`f1_macro` 和 `roc_auc`。
- 说明交叉验证策略和折数。
- 报告机会水平，例如平衡二分类为 0.5。
- 合成数据上达到 100% 的分数不能作为生物标志物已获验证的依据。

### 统计检验

- 报告检验名称、统计量、原始 p 值、校正 p 值和效应量。
- 说明实际使用的校正方法，默认采用 BH FDR。
- 区分探索性分析和验证性分析。

### 连接与因果分析

- 报告方法、频带、试次或窗口、滞后和矩阵方向。
- 说明平稳性、线性和容积传导等假设或影响。
- Granger 因果描述预测关系，无法单凭该结果确认物理因果。

### HRV 分析

- 报告记录时长、心搏数量、伪迹校正和 LF/HF。
- 说明剔除异位搏动可能改变指标。结果仅供科研分析。

### EMG 疲劳

- 报告窗长、重叠、斜率、R² 和 p 值。
- 说明分析假定存在持续肌肉收缩。

## 7. 失败处理

| 错误或状态 | 含义 | 处理 |
|---|---|---|
| `IngestError` | 文件、格式或采样率有问题 | 修正请求或补充读取器 |
| `AmbiguousModalityError` | 模态置信度低，且请求启用了中止选项 | 向用户确认或设置模态提示 |
| `PlanError` | 流程图、端口不合法或缺少质控 | 修改模板或规则，由选择器重新生成计划 |
| `SkipStep` | 方法不适用 | 核查能否回退，并记录跳过原因 |
| `RuleValidationError` | 规则无效 | 修正规则后重新校验 |
| `RuleStoreError` | 哈希、锁或版本有问题 | 核查审计和存储，必要时回滚 |
| `KeyError: artifact not found` | 上游步骤失败或被跳过 | 查看运行清单并修复上游步骤 |

## 8. 规则修改检查清单

- [ ] 规则 ID 保持稳定，修订使用 `supersedes`。
- [ ] 作用范围限定到相关模态、意图和数据集。
- [ ] 规则效果在允许列表中。
- [ ] 证据等级和来源已记录。
- [ ] 已补充或更新基准用例。
- [ ] `validate` 通过。
- [ ] `evaluate` 通过，未违反安全约束。
- [ ] 已记录审批，高风险规则需要两名审批人。
- [ ] 按 `shadow`、`canary`、`active` 顺序启用。
- [ ] `verify-audit` 通过。
- [ ] 报告和运行清单显示新的规则集版本。

## 9. 最终回复模板

```
识别：...
方法：...
结果：...
统计：...
限制：...
产物：report.html / manifest.json / results.json / figures/...
规则：ruleset_version + hash
免责声明：研究/工程用途，不构成临床诊断。
```
