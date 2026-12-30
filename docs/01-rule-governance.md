# 规则治理与自更新：存储、版本、冲突与生效

本文是 `docs/00-architecture.md` 第 6 节的展开，面向实现者与规则维护者。  
目标：让规则可以持续演进，同时保证**不改代码、不可绕过选择器、不可无记录改流程**。

---

## 1. 威胁模型

| 风险 | 例子 | 防护 |
|---|---|---|
| 规则携带代码 | YAML 里写 `exec:` 或 Python 表达式 | 仅允许声明式字段和白名单中的动作，不执行规则中的代码 |
| 规则直接替换管线 | `effect: replace_pipeline` | 白名单拒绝；`AnalysisPlan` 仅由选择器构造 |
| 规则删除质量评估 | `forbid_step: qc.signal_quality` | 受保护能力列入 `PROTECTED_CAPABILITIES`，规则校验器和计划构建器 `PlanBuilder` 均会检查 |
| 规则静默覆盖 | 两条已生效规则设置不同模型 | 同优先级冲突两者都不生效 + 冲突文件 |
| 规则绕过审批 | 直接写 `active.json` | 版本目录不可变；CAS + 文件锁；审计记录；CLI 不提供直写命令 |
| 运行用错版本 | 规则被改但运行继续 | 运行固定 `ruleset_hash`；`load_active` 校验哈希值 |
| 规则污染其他模态 | ECG 规则改了 EEG 参数 | 按每条信号的上下文评估规则；参数合并用 `current_effects` |
| 审计被篡改 | 删除一行审计记录 | 哈希链 + `verify-audit` |
| 并发激活覆盖 | 两个维护者同时推进发布 | `expected_current` 比较并交换；失败者报错 |

非目标：防御拥有文件系统写权限的恶意管理员；这需要外部 KMS/签名/独立审计服务。

---

## 2. 目录与文件格式

```
rules/
  .lock                        # 短生命周期文件锁
  active.json                  # 当前指针（唯一可变入口）
  seed_rules.yaml              # 初始种子（bootstrap 用，不被自动改）
  versions/
    2026.12.14.1/
      rules.yaml               # 不可变快照
      manifest.json            # hash/父版本/作者/规则数
    2026.12.14.2/
      ...
  proposals/
    prop_3b524d5e99f3.json     # 提案 + 审批 + 评估
  conflicts/
    conflict_<run>_<n>.json    # 冲突记录
  audit/
    audit.jsonl                # 哈希链
  benchmarks/
    cases.json                 # 规则级回归用例
```

### 2.1 `active.json`

```json
{
  "ruleset_version": "2026.12.14.2",
  "path": "versions/2026.12.14.2",
  "rules_hash": "sha256:...",
  "activation": {
    "stage": "active",
    "percent": 100,
    "salt": "biosig"
  },
  "previous": "2026.12.14.1",
  "approved_by": "reviewer-a",
  "activated_at": "2026-12-14T14:07:53+00:00",
  "note": "activate prop_3b524d5e99f3"
}
```

字段语义：

| 字段 | 语义 |
|---|---|
| `ruleset_version` | 不可变版本目录名 |
| `path` | 相对于 `rules/` 的版本目录 |
| `rules_hash` | 对排序后的规则列表做规范化 JSON 的 SHA-256 |
| `activation.stage` | `shadow/canary/active` |
| `activation.percent` | 灰度发布生效百分比；影子模式为 0，全量生效为 100 |
| `activation.salt` | 灰度发布分桶盐；默认 `biosig` |
| `previous` | 上一个已生效版本，用于快速回滚 |
| `approved_by` | 审批人/自动策略标识 |

### 2.2 `rules.yaml`

```yaml
schema_version: "1.0"
rules:
  - rule_id: R-EEG-MI-SVM-001
    version: "2026.12.14.2"
    ...
```

规则列表按 `rule_id` 排序后计算哈希值；YAML 仅作为人类可读载体，运行时读入后转 `RuleRecord`。

### 2.3 `manifest.json`

```json
{
  "ruleset_version": "2026.12.14.2",
  "rules_hash": "sha256:...",
  "parent": "2026.12.14.1",
  "created_at": "...",
  "author": "reviewer-a",
  "note": "activate prop_...",
  "rule_count": 10,
  "rule_ids": ["R-..."],
  "status_counts": {"active": 10}
}
```

### 2.4 `proposals/<id>.json`

保存完整 `RuleProposal`：

```json
{
  "proposal_id": "prop_...",
  "rule": { "...": "RuleRecord" },
  "proposed_by": "rule-curator",
  "rationale": "...",
  "evidence": {},
  "status": "evaluated",
  "evaluation": {
    "cases": 6,
    "routing_accuracy": 1.0,
    "baseline_accuracy": 0.8333,
    "unexpected_effects": 0,
    "safety_violations": 0,
    "passed": true,
    "details": []
  },
  "approvals": [{"approver": "reviewer-a", "at": "...", "note": "benchmark passed"}],
  "created_at": "...",
  "updated_at": "..."
}
```

### 2.5 `audit/audit.jsonl`

```json
{"seq":1,"at":"...","event":"rule.propose","payload":{...},"prev_hash":"genesis","hash":"..."}
{"seq":2,"at":"...","event":"rule.validate","payload":{...},"prev_hash":"...","hash":"..."}
```

`hash = sha256(canonical(entry without hash))`；`prev_hash` 指向上一条的 `hash`。`verify_audit()` 从头重算。

---

## 3. 规则字段与条件 DSL

### 3.1 字段

| 字段 | 必填 | 说明 |
|---|---|---|
| `rule_id` | 是 | `[A-Z0-9][A-Z0-9_.-]{2,63}`；稳定标识，修订时保持不变 |
| `version` | 是 | 规则自身版本；激活时会重写为规则集版本 |
| `title/description` | 是/否 | 人类可读 |
| `status` | 是 | 见状态机 |
| `scope` | 是 | 信号类型 `modalities`、意图 `intents`、处理阶段 `stages` 和数据集标签 `dataset_tags` |
| `when` | 是 | 条件 DSL |
| `then` | 是 | 规则动作列表 |
| `priority` | 是 | 0–100 |
| `evidence_level` | 是 | A/B/C/D |
| `evidence` | 否 | 来源、指标、样本量 |
| `provenance` | 否 | 作者、来源、提案 ID、审批 |
| `supersedes` | 否 | 修订时填写原规则的 `rule_id` |
| `effective_from/expires_at` | 否 | 时间窗 |
| `risk` | 是 | 低风险 `low`、中风险 `medium`、高风险 `high` |
| `checksum` | 运行时 | 规则内容哈希值 |

### 3.2 条件 DSL

| 键 | 类型 | 示例 |
|---|---|---|
| `modality` | 字符串或列表 | `EEG` / `[EEG, EMG]` |
| `intent` | 字符串或列表 | `eeg.motor_imagery` |
| `goal_contains` | 字符串列表 | `["因果", "causal"]` |
| `sfreq_gte/lte` | 数值 | `200` |
| `n_channels_gte/lte` | 数值 | `32` |
| `labels_present` | 布尔值 | `true` |
| `channel_regex` | 正则表达式 | `"^C[34]$"` |
| `dataset_tag` | 字符串或列表 | `["demo"]` |
| `quality.<metric>_gte/lte` | 数值 | `quality.line_noise_ratio_gte: 0.05` |
| `all` / `any` / `not` | 嵌套条件 | 组合条件 |

质量指标来自 `StreamDecision.quality`：`line_noise_ratio, high_freq_ratio, alpha_ratio, flatline_ratio, clipping_ratio, nan_ratio, qrs_score`。

### 3.3 规则动作语义

| 规则动作 | 必填参数 | 对选择器的作用 |
|---|---|---|
| `prefer_capability` | `capability`, 可选 `stage` | 在候选竞争中优先（模板/模型选择） |
| `avoid_capability` | `capability` | 模板跳过该能力，转回退方案 |
| `set_param` | `capability`/`step` + `params` | 合并到步骤参数 |
| `require_step` | `capability` + 可选 `params` | 要求计划包含指定步骤，缺失时发出警告或补入步骤 |
| `forbid_step` | `capability` | 禁止加入；受保护能力拒绝 |
| `route_hint` | `intent` | 追加意图候选；一次反馈后重新评估 |
| `add_qc_check` | `check` | 追加工单检查项（进入规则动作，报告可读） |
| `set_threshold` | `name`, `value` | 统计/QC 阈值 |
| `note` | `text` | 只记录 |

`require_step` 与 `forbid_step` 对同一能力在同优先级冲突时，两者都不生效；高优先级按 6.6 规则覆盖。

---

## 4. 生命周期与状态机

```
                 propose
                    │
                 ┌──▼──┐
                 │draft│
                 └──┬──┘
             validate│
                 ┌──▼──────┐
                 │validated│
                 └──┬──────┘
              evaluate│
          ┌──────────┴──────────┐
          │pass                 │fail
     ┌────▼────┐           ┌────▼────┐
     │evaluated│           │ rejected│
     └────┬────┘           └─────────┘
      approve│
     ┌────▼────┐   high risk: 2 approvers
     │ approved│
     └────┬────┘
   activate│stage=shadow
     ┌────▼────┐
     │ shadow  │  (规则被评估但不影响计划)
     └────┬────┘
   promote│stage=canary, percent=10
     ┌────▼────┐
     │ canary  │  (按 run_id hash 分桶生效)
     └────┬────┘
   promote│stage=active
     ┌────▼────┐
     │ active  │
     └────┬────┘
   rollback│
     ┌────▼────┐
     │previous │
     └─────────┘
```

补充状态：

- `retired`：到期/被替代，保留在历史版本，不参与评估；
- `rolled_back`：提案人视角的状态；实际运行以 `active.json` 指针为准；
- `rejected`：校验/评估失败；保留证据，可修订后重新提案。

状态转换规则：

| 当前 | 操作 | 目标 | 前置条件 |
|---|---|---|---|
| 草稿 | 校验 `validate` | 已校验 | 所有校验通过 |
| 已校验 | 评估 `evaluate` | 已评估或已拒绝 | 依据基准用例结果判定 |
| 已评估 | 审批 `approve` | 已获批 | `evaluation.passed=true`，高风险需两人审批 |
| 已获批 | 启用 `activate` | 影子模式 `shadow` | 审批完成 |
| 影子模式 | 推进发布 `promote` | 灰度发布 `canary` | 人工确认或策略允许 |
| 灰度发布 | 推进发布 `promote` | 全量生效 `active` | 人工确认或策略允许 |
| 全量生效 | 回滚 `rollback` | 历史版本 | 目标版本存在 |
| 任意状态 | 停用 `retire` | 已停用 | 到期或被替代 |

---

## 5. 校验、评估、审批

### 5.1 校验清单（`RuleService.validate`）

1. `validate_rule()`：ID/状态/风险/证据等级/作用范围/条件/动作/校验和；
2. 条件 DSL：键、类型、正则；
3. 允许的规则动作；受保护能力不能被 `avoid/forbid`；
4. 引用的能力必须已注册；
5. `route_hint` 意图必须存在；
6. `supersedes` 指向的规则必须存在，且 `rule_id` 与当前规则一致；
7. 若 `rule_id` 已存在，须显式填写 `supersedes`；
8. 非草稿规则的校验和必须匹配。

失败：`proposal.status=rejected`，`evaluation.validation_errors` 写入，审计 `rule.validate_failed`。

### 5.2 规则级评估（`RuleService.evaluate`）

对每个基准用例：

```python
context = SelectionContext(**case["context"])
before = RuleEngine(active).evaluate(context)
after = RuleEngine(candidate).evaluate(context)
hit = all(effect_present(after, e) for e in case["expected"])
```

指标：

- `routing_accuracy`：预期动作全部出现的用例比例；
- `baseline_accuracy`：当前已生效规则集的同一指标；
- `unexpected_effects`：候选新增但不在预期结果的规则动作数；
- `safety_violations`：候选出现受保护能力删除/禁止的次数；
- `passed = safety_violations == 0 and accuracy >= baseline and accuracy >= 0.8`。

> 规则级评估只验证“选择上下文”的正确性，不等价于端到端模型指标。生产上线前应再加：
> 固定数据 + 固定 CV 的 A/B、统计功效、运行时间、失败率、亚组公平性。

### 5.3 审批

- `risk=low/medium`：1 名审批人；
- `risk=high`：至少 2 名不同审批人；
- 审批记录写入 `proposal.approvals`；
- `allow_auto_activation=true` 且 `risk=low` 且评估通过时，可跳过人工审批；策略默认关闭，需显式开启；
- 自动激活也写审计记录，`approved_by="auto-policy"`。

---

## 6. 冲突处理

### 6.1 冲突键

```
prefer_avoid:<capability>
require_forbid:<capability>
param:<target>:<key>
route:<intent>
threshold:<name>
```

### 6.2 优先级

```
1. 硬安全约束（代码内，不可被规则覆盖）
2. 用户显式约束（request.constraints）
3. evidence_level: A=4, B=3, C=2, D=1
4. specificity: 条件叶子数
5. priority: 0–100
6. created_at: 越新越优先
```

### 6.3 算法

```python
accepted = {}
blocked = set()
for rule, effect in sorted(candidates, key=precedence, reverse=True):
    key, value = signature(effect)
    if key in blocked:
        trace(rule, "skipped: blocked")
        continue
    if key not in accepted:
        accepted[key] = (rule, effect)
        continue
    prev_rule, prev_effect = accepted[key]
    if not conflict(prev_value, value):
        trace(rule, "merged")
        continue
    if rule.precedence() > prev_rule.precedence():
        accepted[key] = (rule, effect)
        trace(prev_rule, "superseded")
    elif rule.precedence() == prev_rule.precedence():
        accepted.pop(key)
        blocked.add(key)
        write_conflict(prev_rule, rule, key, values)
    else:
        trace(rule, "lower precedence")
```

### 6.4 冲突记录

`rules/conflicts/conflict_<run>_<n>.json`：

```json
{
  "conflict_id": "conflict_...",
  "run_id": "...",
  "signal_id": "eeg01",
  "modality": "EEG",
  "key": "param:ml.train_eval:model",
  "rule_a": "R-A",
  "rule_b": "R-B",
  "value_a": "logreg",
  "value_b": "svm",
  "resolution": "same_precedence_conflict_apply_neither",
  "at": "..."
}
```

计划里 `rule_trace` 标 `conflicted`，`RuleEffectSet.needs_review=true`，报告/日志提示。

### 6.5 冲突的运维处理

1. `python -m biosig rules conflicts` 查看；
2. 判断是“规则过时”还是“应提高证据等级/优先级”；
3. 修订其中一条（保留原 `rule_id`，填写 `supersedes`），或 `retire` 旧规则；
4. 重新提交提案 → 校验 → 评估 → 审批 → 启用；
5. 不要直接编辑已生效版本的 `rules.yaml`（哈希值会拒绝启动）。

---

## 7. 影子模式、灰度发布与全量生效

### 7.1 影子模式

- `active.json.activation.stage="shadow"`；
- `RuleEngine` 会评估规则，但写入 `effects.shadow_trace`，**不应用**；
- 计划 `metadata.effects.shadow_trace` 可查看“如果生效会怎样”；
- 适合新规则上线前观察选择差异。

### 7.2 灰度发布

- `stage="canary"`，`percent=10`；
- 分桶：`bucket = int(sha256(f"{run_id}:{salt}")[:8], 16) % 100`；
- `bucket < percent` 的运行应用规则；其余运行忽略并记录 `shadow_trace`；
- 分桶按运行稳定，不会同一运行中途切换。

### 7.3 全量生效

- `stage="active"`，`percent=100`；
- 所有运行应用；
- 运行仍固定当前 `ruleset_version/hash`；后续激活不会改变已启动运行的计划。

### 7.4 回滚

```powershell
python -m biosig rules rollback --to 2026.12.14.1 --approver reviewer-a --note "canary regression"
```

- 只改 `active.json` 指针；
- 新版本目录保留，便于复盘；
- 将回滚操作写入审计记录。
- 正在执行的任务仍使用启动时固定的版本，复现时可查运行清单。

### 7.5 并发与原子性

- 所有写操作在 `RuleStore.lock()` 内；
- `_atomic_write`：临时文件 + `os.replace`；
- `activate_version(expected_current=...)`：比较 `active.json` 当前版本，不匹配则失败；
- 版本目录创建后不再修改；
- 读取时重新计算哈希值，不信任 `active.json` 的哈希值。

---

## 8. 审计与可复现性

每次运行都会在清单中记录以下信息。

```json
{
  "plan": {"ruleset_version": "2026.12.14.2", "ruleset_hash": "sha256:..."},
  "environment": {"python": "...", "numpy": "...", "scipy": "...", "sklearn": "..."},
  "steps": [{"step_id": "...", "capability": "...", "status": "...", "params": "..."}]
}
```

复现条件：

1. 相同数据文件（SHA-256 可另存）；
2. 相同 `AnalysisRequest`；
3. 相同 `ruleset_version`（`RuleStore.load_version`）；
4. 相同随机种子；
5. 相同依赖版本（见运行清单的 `environment` 字段）。

`python -m biosig rules diff --from A --to B` 查看版本差异。

---

## 9. 运维手册

### 9.1 日常

```powershell
python -m biosig rules list
python -m biosig rules show --id R-EEG-MI-001
python -m biosig rules audit
python -m biosig rules verify-audit
python -m biosig rules conflicts
```

### 9.2 新增规则

1. 复制 `examples/rule_proposal.yaml`，改 `rule_id`、作用范围、条件、动作、证据；
2. `propose`；
3. `validate`；
4. 补基准用例（`rules/benchmarks/cases.json`）；
5. `evaluate`；
6. 审批；
7. 影子模式 → 灰度发布 → 生效；
8. 观察报告/运行清单中的 `rule_trace`；
9. 如回归，回滚。

### 9.3 修订规则

- 保持 `rule_id` 不变；
- 设置 `supersedes: <same rule_id>`；
- 提升 `version`；
- 重新走完整流程；
- 新版本会替换同一 `rule_id` 的当前记录，历史版本仍保留。

### 9.4 备份/迁移

- 整个 `rules/` 目录可打包备份；
- 迁移到新机器：复制 `rules/`，确保 `active.json` 指向的版本存在；
- 更换存储后端（SQLite/S3）时，保持 `RuleRecord`/`RulesetSnapshot` 语义与哈希值算法。

### 9.5 测试

```powershell
python -m unittest discover -s tests -v
```

关键测试：

- `test_bypass_effect_is_rejected`
- `test_protected_capability_cannot_be_forbidden`
- `test_same_precedence_conflict_applies_neither`
- `test_version_activation_rollback_and_audit`
- `test_active_rule_changes_ml_parameter`

---

## 10. 与选择器的边界（再次强调）

```
RuleEngine.evaluate(context) -> RuleEffectSet
                                  │
                                  ▼
MethodSelector.select(request, identification, intents, effects) -> AnalysisPlan
                                  │
                                  ▼
Orchestrator.run(plan)
```

- `RuleEffectSet` 没有 `steps` 字段；
- `AnalysisPlan` 只在 `MethodSelector.select` 内构造；
- 规则参数通过 `PlanBuilder.add` 合并，仍受模板/端口/QC 校验；
- 任何规则变更都产生新版本；运行固定版本；
- 规则不能写文件、不能执行代码、不能删除 QC、不能跳过选择器。

这就是“可自我更新”与“不可绕过治理”之间的边界。

---

## 11. 能力编排与规则兼容性

下表按用途列出规则可引用的能力。肌电特征以 `feature.emg_*` 概括，填写规则时请使用具体的注册名称。

| 用途 | 能力编号 |
|---|---|
| 源定位、睡眠分期与发作检测 | `source.locate`、`sleep.stage`、`seizure.detect` |
| 伪迹与空间处理 | `artifact.asr`、`artifact.iclabel`、`preprocess.bad_channels`、`preprocess.rest`、`preprocess.csd` |
| 频谱、微状态与事件成分 | `feature.fooof`、`feature.microstates`、`feature.erp_components` |
| 肌电与心电 | `feature.emg_*`、`feature.ecg_delineation`、`feature.hrv`、`ecg.aami_eval` |
| 连接、网络与因果分析 | `feature.directed_connectivity`、`feature.graph_metrics`、`causal.discovery` |
| 统计检验 | `stats.cluster_permutation`、`stats.connectivity_test` |
| 模型训练与验证 | `ml.train_eval`、`ml.spatial_eval`、`ml.external_validate`、`dl.cnn` |
| 融合、增强与迁移 | `fusion.multimodal`、`dl.augment`、`dl.domain_adapt`、`dl.self_supervised` |
| 归因、校准与合规报告 | `explain.attribution`、`viz.calibration`、`report.compliance` |

治理规则

- 规则引用的能力必须已在 `CapabilityRegistry` 注册（`RuleService.validate` 检查）；
- 能力只能通过模板/`require_step` 进入计划，不能由规则直接构造步骤；
- `qc.signal_quality` 仍是受保护能力；
- 每次运行固定规则库版本，并保留规则哈希与审计链。
