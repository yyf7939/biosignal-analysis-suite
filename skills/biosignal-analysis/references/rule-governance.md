# Rule governance (skill reference)

Full details: `docs/01-rule-governance.md`.

## Core invariant

```
rule -> RuleEffectSet -> MethodSelector -> AnalysisPlan -> Orchestrator
```

A rule cannot produce an `AnalysisPlan`, cannot skip the selector, and cannot
remove `qc.signal_quality`.

## Layout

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

## Rule fields (minimum)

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

## Allowed effects

`prefer_capability`, `avoid_capability`, `set_param`, `require_step`,
`forbid_step`, `route_hint`, `add_qc_check`, `set_threshold`, `note`.

Forbidden: `replace_pipeline`, `skip_selector`, `disable_qc`, `set_code`,
`direct_plan`, `override_safety`, `write_file`.

## Lifecycle

```
draft → validated → evaluated → approved → shadow → canary → active
                                  ↘ rejected
active → rollback(previous)
```

- validate: schema/DSL/allowlist/capability/intent/supersedes/checksum.
- evaluate: rule-level benchmark cases; no safety violations; accuracy ≥ baseline.
- approve: 1 approver (low/medium), 2 (high); auto only if explicit low-risk policy.
- shadow: evaluated but not applied.
- canary: `sha256(run_id:salt) % 100 < percent`.
- active: all runs; still pinned per run.

## Conflict priority

1. hard safety constraint
2. user explicit constraint
3. evidence level (A>B>C>D)
4. specificity (condition count)
5. priority
6. created_at

Same precedence contradiction → apply **neither**, write
`rules/conflicts/*.json`, set `needs_review`.

## Commands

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

## Forbidden operations for agents

- Editing `active.json` or version `rules.yaml` directly.
- Writing rule versions with a custom script.
- Forcing activation after a failed evaluation.
- Hiding conflicts or `needs_review`.
- Using rules to change code or write files.

## Audit

`audit/audit.jsonl` is hash-chained (`prev_hash` + `hash`). `verify-audit`
recomputes the chain. Any edit/deletion/insertion fails.

## Rollback

Rollback only moves `active.json` to a previous version. New versions remain for
forensics. Runs already started keep their pinned version in `manifest.json`.