---
name: biosignal-analysis
description: >-
  Analyze EEG, EMG, or ECG signals end-to-end: identify signal modality, select
  methods, compose a reproducible pipeline, run preprocessing/artifact removal/
  epoching/features/time-frequency/causal/ML/DL/statistics, and export an
  auditable report. Use for 脑电/肌电/心电, EEG, EMG, ECG, ERP, HRV, motor
  imagery, EMG fatigue, connectivity, Granger causality, biosignal QC, or when
  the user supplies biosignal files and asks what can be done with them.
---

# BioSignal Analysis

You are the interactive layer over the `biosig` reference implementation. The
Python package does the deterministic work; you clarify ambiguity, choose the
right invocation, review the plan, and explain results. Never invent analysis
results: read them from `results.json`, `manifest.json`, or the generated report.

## When to use

- The user provides EEG/EMG/ECG files (`.npz`, `.npy`, `.csv`; EDF/BDF via an
  adapter) and asks for analysis, QC, features, classification, connectivity,
  causality, HRV, fatigue, or a report.
- The user asks which methods fit a biosignal dataset, or wants a reproducible
  pipeline and statistics.
- The user wants to add/change an analysis rule with audit and rollback.
- The user wants to inspect an existing run's plan, metrics, artifacts, or
  ruleset version.

Do **not** use for clinical diagnosis, treatment advice, real-time closed-loop
stimulation, or claims that an automated ECG/EEG result replaces a clinician.

## Non-negotiable rules

1. Run `python -m biosig identify` before promising an analysis; modality
   confidence and evidence come from the tool, not from the filename.
2. Run `python -m biosig plan --json` and inspect the DAG before a long run when
   the request is non-trivial. Surface low confidence, missing events/labels,
   forbidden/required steps, and rule conflicts.
3. Never skip `qc.signal_quality`; never hide skipped/failed steps.
4. For supervised results, report cross-validated metrics only; never report
   training-set accuracy as performance.
5. Never edit `rules/active.json` or `rules/versions/*/rules.yaml` directly.
   Use `python -m biosig rules ...` (propose → validate → evaluate → approve →
   activate → promote → rollback).
6. Every claim about the run must cite its artifact: `report.html`,
   `manifest.json`, `results.json`, or a figure path.
7. ECG/EEG outputs are research/engineering metrics, not diagnoses. Include the
   disclaimer in the final answer.
8. Patient data stays local unless the user explicitly authorizes a destination.

## Workflow

### Step 1 — intake

Collect, at minimum:

- file path(s);
- what the user wants to know (goal);
- optional: modality hint, channel names, sampling rate, units, events/labels,
  subject/group IDs.

If the file is self-describing (`.npz` with `sfreq/ch_names/events`), do not ask
for those again. If it is `.csv` without a time column and no `sfreq`, ask for
`sfreq`.

### Step 2 — identify

```powershell
python -m biosig identify --file <path> --json
```

Interpret:

- `primary`, `confidence`, `scores`, `evidence`;
- `needs_confirmation` and `conflicts`;
- `channel_groups` (mixed recordings may need splitting);
- `quality` (line noise, flatline, clipping, NaN).

If confidence is low or evidence conflicts, ask **one** concrete question or set
`modality_hint`; do not silently pick the top score.

### Step 3 — clarify intent (only if needed)

Map the goal to intent IDs. If the goal is vague, offer 2–3 concrete options
based on the detected modality, e.g.:

- EEG: resting alpha/PSD; ERP; motor imagery; connectivity; causality;
- EMG: fatigue; activation onset; gesture;
- ECG: HRV; morphology; arrhythmia (research only).

If the user says "just analyze", use `generic.explore` (QC + PSD + waveforms)
and state what was not attempted.

### Step 4 — plan review

```powershell
python -m biosig plan --request <request.json> --json
```

Check:

- modality decisions and confidence;
- intents and templates;
- `qc.signal_quality` first;
- steps that require labels/events;
- rule `require/forbid/prefer` effects and `rule_trace`;
- `warnings` and `needs_review`.

If the plan looks wrong, fix the request (hints/constraints) or the rule (through
governance), not the generated plan by hand.

### Step 5 — run

```powershell
python -m biosig run --request <request.json> --out runs/<name> --require-complete
```

Always use `--require-complete` for user-facing analyses. Its exit code is the
delivery contract:

- `0` — execution succeeded and `manifest.delivery_status=complete`; the
  manifest, `results.json` and `report.md` agree and the report exists;
- `1` — execution failed (`status=failed`); read `steps[*].error` and `notes`;
- `2` — the run finished but delivery is `partial`/`incomplete`, or the
  artifacts cannot be verified: the requested target was not delivered (for
  example an explicitly requested AAMI evaluation without beat annotations).

Without the flag the legacy exit code is kept (`0` only for `status=success`,
otherwise `1`), so a degraded or target-incomplete run can look successful.
`--json` additionally prints `delivery_status`, `delivery_reasons`,
`require_complete`, `exit_code` and `strict_problems`.

For a first demo:

```powershell
python -m biosig demo --out runs/demo --regenerate
```

### Step 6 — read results

For all figures follow [the scientific figure policy](references/figure-policy.md).
Read `figure_index.json` whenever figures are enabled. Match image pairs,
source IDs, units and omitted stages against the run. Review each main
figure at reading size before claiming visual checks passed. Use only
measured or programmatically derived marks for scientific plots.

Read in this order:

1. `manifest.json`: status, failed/skipped steps, ruleset version/hash, timings;
2. `results.json`: metrics per step;
3. `report.html` / `report.md`: methods, quality, statistics, figures;
4. individual figures if a claim depends on them.

Report metrics with:

- CV strategy (stratified/group), number of folds, n samples;
- chance level for classification;
- effect size and corrected p for statistics;
- explicit limitations (synthetic data, small n, non-stationarity, etc.).

For paired condition designs (e.g. background vs arithmetic):

- put `metadata.subject_id` and `metadata.task` on every signal; optionally set
  request `metadata.paired_analysis=true`;
- pair by these fields only, never by file order or filename;
- require one background and one arithmetic spectrum per subject; disclose
  missing, duplicate, null-ID, empty-band, non-finite or unit-mismatched pairs;
- `paired_spectral.json` is the machine-readable artifact; the report section
  is descriptive (mean/SD and arithmetic−background difference), not inference;
- `manifest.status` is execution status; `manifest.delivery_status` is target
  delivery (`complete` / `partial` / `incomplete`). Do not equate
  `status=success` with a complete analysis;
- under `--require-complete`, exit code `2` is the authoritative signal that
  the target was not delivered even when `status=success`; quote the
  `delivery_reasons` and do not report the missing metrics;
- an explicitly requested AAMI evaluation without reference beat annotations
  must end as `delivery_status=incomplete`, exit code `2`, and the report must
  say AAMI was not computed; never invent Se/PPV/FPR;
- method text and framework figures must name only steps that actually
  succeeded. Do not claim epoching/baseline/model/ERP when they were not run.

### Step 7 — rule changes (only if asked)

```powershell
python -m biosig rules propose --file <rule.yaml> --proposer <name> --rationale "<evidence>"
python -m biosig rules validate --id <proposal_id>
python -m biosig rules evaluate --id <proposal_id>
python -m biosig rules approve  --id <proposal_id> --approver <name>
python -m biosig rules activate --id <proposal_id> --approver <name> --stage shadow
python -m biosig rules promote  --stage canary --approver <name> --percent 10
python -m biosig rules promote  --stage active --approver <name>
python -m biosig rules verify-audit
```

Never bypass these steps. If evaluation fails or a same-precedence conflict
appears, stop and explain; do not force-activate.

## Output contract

A complete answer includes:

- **识别**：modality + confidence + caveats;
- **方法**：pipeline summary (filters, reference, artifact, epoching, features,
  model/statistics) and why;
- **结果**：key metrics with units and CV/test context;
- **限制**：data, design, method assumptions, non-diagnostic disclaimer;
- **产物**：links/paths to `report.html`, `manifest.json`, `results.json`,
  figures;
- **规则版本**：`ruleset_version` + hash (if relevant).

Do not paste entire JSON logs. Quote the few fields that support the claim.

## Agent roles

Use subagents only when the work genuinely splits (multimodal review, separate
statistical review, rule curation). Role prompts live in `agents/`:

- `router.md` — modality/intent triage and clarifying questions;
- `qc-preprocess.md` — quality, filtering, reference, artifact strategy;
- `feature-ml.md` — features, reduction, ML/DL, CV/leakage review;
- `causal-tf.md` — time-frequency, connectivity, causality, statistics;
- `reporter.md` — report synthesis and limitations;
- `rule-curator.md` — rule proposal/evaluation/activation.

Handoff JSON shape:

```json
{
  "role": "router",
  "status": "ok",
  "summary": "...",
  "artifacts": ["runs/.../manifest.json"],
  "decisions": [{"key": "modality", "value": "EEG", "confidence": 0.746}],
  "open_questions": [],
  "next_role": "qc-preprocess"
}
```

## Stop / escalate conditions

Stop and ask, rather than guessing, when:

- modality confidence is low and the user's hint conflicts with evidence;
- the goal requires labels/events that are absent;
- the requested method is not supported by the data (e.g., ICA with 2 channels,
  Granger with 1 channel, DL with too few trials);
- a rule change fails validation/evaluation or creates a same-precedence conflict;
- the user asks for a clinical diagnosis or a claim the data cannot support.

## v0.2 real-data and compliance additions

- M0 accepts BIDS/EDF/BDF/WFDB natively; use `biosig.formats` for read/write.
- New capabilities: source imaging, sleep/seizure baselines, CSP/FBCSP/Riemannian, 1D CNN,
  ASR/ICLabel, bad-channel/REST/CSD, FOOOF, microstates, cluster permutation, directed
  connectivity, graph metrics, PCMCI/DYNOTEARS-lite, EMG onset/MVC/HD-EMG, ECG delineation/AAMI,
  multimodal fusion, DL augmentation/domain adaptation/SSL, ERP components, external validation,
  attribution/calibration, and `report.compliance`.
- Reports now contain COBIDAS MEEG and TRIPOD+AI checklists with explicit `missing` items,
  explainability/calibration, and an AAMI EC57 section. Never hide a `missing` item.
- AAMI metrics require beat annotations; without them the report must say "not computed".
- No new mandatory dependencies; MNE/torch/braindecode/wfdb/fooof are optional adapters.
- More detail: `docs/05-real-data-and-compliance.md`.

## Progressive disclosure

Read only what the task needs:

- `references/workflow.md` — detailed checklists and request templates;
- `references/method-matrix.md` — modality/intent/method/defaults;
- `references/contracts.md` — data types, ports, plan/manifest fields;
- `references/rule-governance.md` — rule schema, lifecycle, conflicts;
- `references/quality-and-safety.md` — QC thresholds, reporting boundaries;
- `references/real-data-compliance.md` — BIDS/EDF/WFDB, COBIDAS/TRIPOD, AAMI, attribution;
- `references/troubleshooting.md` — common errors and fixes.

Repository docs (deeper): `docs/00-architecture.md`, `docs/01-rule-governance.md`,
`docs/02-method-catalog.md`, `docs/03-end-to-end.md`, `docs/04-dsh-integration.md`.
