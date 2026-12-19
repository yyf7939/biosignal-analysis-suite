# 规则治理

完整说明见 `docs/01-rule-governance.md`。

## 规则如何进入执行流程

```
rule -> RuleEffectSet -> MethodSelector -> AnalysisPlan -> Orchestrator
```

规则通过方法选择器影响计划。规则无权直接生成 `AnalysisPlan`、跳过选择器，或移除 `qc.signal_quality`。

## 规则目录

```
rules/
  active.json
  seed_rules.yaml
  versions/<version>/{rules.yaml,manifest.json}
  proposals/<id>.json
  conflicts/<id>.json
  audit/audit.jsonl
  benchmarks/cases.json
```

## 规则必需字段

```yaml
rule_id: R-EEG-MI-SVM-001
version: "1"
title: ...
status: draft
scope: {modalities: [EEG], intents: [eeg.motor_imagery], stages: [ml], dataset_tags: []}
when: {modality: EEG, intent: eeg.motor_imagery, n_channels_gte: 32}
then:
  - effect: set_param
    capability: ml.train_eval
    params: {model: svm}
priority: 65
evidence_level: B
evidence: {source: "...", metric: "..."}
provenance: {author: rule-curator}
risk: medium
```

## 允许的规则效果

`prefer_capability`、`avoid_capability`、`set_param`、`require_step`、`forbid_step`、`route_hint`、`add_qc_check`、`set_threshold`、`note`。

禁止的效果包括 `replace_pipeline`、`skip_selector`、`disable_qc`、`set_code`、`direct_plan`、`override_safety`、`write_file`。

## 规则生命周期

```
draft → validated → evaluated → approved → shadow → canary → active
                                  ↘ rejected
active → rollback(previous)
```

- 校验（`validate`）检查 Schema、规则语法、允许列表、能力、意图、`supersedes` 和校验值。
- 评估（`evaluate`）运行规则级基准用例。不得违反安全约束，准确率须达到基线。
- 审批（`approve`）低风险和中风险由一人审批，高风险由两人审批。自动审批仅在明确的低风险策略下可用。
- 影子阶段（`shadow`）运行评估，规则暂不应用。
- 灰度阶段（`canary`）按 `sha256(run_id:salt) % 100 < percent` 选取运行。
- 正式启用（`active`）应用于所有符合条件的运行，每次运行仍固定规则版本。

## 冲突的判定顺序

1. 安全硬约束。
2. 用户明确设定的约束。
3. 证据等级（A > B > C > D）。
4. 适用条件的具体程度（条件数量）。
5. 优先级。
6. 创建时间 `created_at`。

同级规则互相矛盾时，冲突规则均不应用。将冲突写入 `rules/conflicts/*.json`，并标记 `needs_review`。

## 规则命令

```powershell
python -m biosig rules propose  --file examples/rule_proposal.yaml --proposer rule-curator --rationale "..."
python -m biosig rules validate --id prop_xxx
python -m biosig rules evaluate --id prop_xxx
python -m biosig rules approve  --id prop_xxx --approver reviewer-a
python -m biosig rules activate --id prop_xxx --approver reviewer-a --stage shadow
python -m biosig rules promote  --stage canary --approver reviewer-a --percent 10
python -m biosig rules promote  --stage active --approver reviewer-a
python -m biosig rules rollback --to 2026.12.14.1 --approver reviewer-a --note "..."
python -m biosig rules diff     --from A --to B
python -m biosig rules verify-audit
```

## 禁止的操作

- 直接编辑 `active.json` 或版本目录里的 `rules.yaml`。
- 用自定义脚本写入规则版本。
- 评估失败后强制激活规则。
- 隐藏规则冲突或 `needs_review` 标记。
- 通过规则修改代码或写文件。

## 审计

`audit/audit.jsonl` 使用 `prev_hash` 和 `hash` 将条目串成哈希链。`verify-audit` 重新计算并核对整条链，编辑、删除或插入条目均会导致校验失败。

## 回滚

回滚将 `active.json` 指向较早的版本，保留其他版本供审查。已经开始的运行继续使用其 `manifest.json` 中固定的规则版本。
