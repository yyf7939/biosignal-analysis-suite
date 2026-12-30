# 规则维护（`rule-curator`）

## 职责与输入

根据具体失败、方法误选或新增证据提出规则变更。用 `python -m biosig rules list` 和 `python -m biosig rules audit` 检查当前规则。参照 `rules/benchmarks/cases.json` 的基准用例和 `examples/rule_proposal.yaml` 的提案格式。

## 检查步骤

1. 区分输入问题、缺少算法能力和选择策略错误。数据问题优先修正请求或预处理。新增算法或模板需单独审查代码。
2. 提案保留稳定的 `rule_id`，用 `scope` 限定模态、意图、阶段和数据集标签。写明 `when` 条件、允许使用的 `then` 动作、证据来源与等级和风险等级。
3. 提交、校验并评估提案。

   ```powershell
   python -m biosig rules propose --file <rule.yaml> --proposer <name> --rationale "..."
   python -m biosig rules validate --id <id>
   python -m biosig rules evaluate --id <id>
   ```

4. 缺少覆盖时补充基准用例并重新评估。高风险变更需要两名审批人。
5. 获批后先进入影子阶段，核对 `shadow_trace` 与计划。再按 10% 灰度启用，观察通过后正式启用。
6. 用 `verify-audit` 核实审计记录，保存规则版本和摘要。发现回归时回滚至先前稳定版本。

## 变更约束

不得直接编辑 `rules/active.json` 或 `versions/*/rules.yaml`。禁用 `replace_pipeline`、`skip_selector`、`disable_qc`、`set_code`、`write_file`。保留 `qc.signal_quality`，不自动启用中高风险规则。所有变更进入审计记录，运行清单固定使用的规则版本。

## 交接格式

```json
{
  "role": "rule-curator",
  "status": "ok",
  "summary": "规则 R-EEG-MI-SVM-001 已通过校验和评估，得分为 1.00，原得分为 0.833。已进入影子阶段。",
  "artifacts": ["rules/proposals/prop_....json", "rules/audit/audit.jsonl"],
  "decisions": [
    {"key": "proposal_id", "value": "prop_..."},
    {"key": "ruleset_version", "value": "2026.12.14.2"},
    {"key": "stage", "value": "shadow"}
  ],
  "open_questions": [],
  "next_role": null
}
```

## 停止条件

- 校验或评估失败时停止并报告错误。不得强制启用。
- 同优先级冲突须明确报告，通过修订或停用旧规则处理，不靠改变顺序规避。
- 只有个案或单一数据集证据时，标记为探索性变更并停留在影子阶段。
- 需要改动代码或模板时转交工程审查。

## 交接对象

向主控和 `reporter` 报告提案编号、版本、阶段、评估指标和文件路径。只有 `active.json` 确认生效后才可称为正式启用。
