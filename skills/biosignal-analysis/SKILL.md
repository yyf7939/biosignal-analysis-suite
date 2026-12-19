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

For EEG plans, also apply the five core review gates below. These are checks
for default EEG analyses and apply even when `metadata.eeg_optional` is absent;
Step 6b does not replace them. Method rationale, formulas and implementation
limits: [EEG method review](references/eeg-method-review.md).

Check:

- modality decisions and confidence;
- intents and templates;
- `qc.signal_quality` first;
- steps that require labels/events;
- rule `require/forbid/prefer` effects and `rule_trace`;
- `warnings` and `needs_review`.

**EEG core review gates:**

1. **Preprocessing/ERP reference, filter edges, baseline**: confirm the planned
   reference and the filter → reference → ICA → epoch order; check
   `l_freq`/`h_freq`/`order`/`padlen`, short-record causal fallback and boundary
   handling. Verify that the ERP/baseline window does not sit on a filter
   transient or unmarked epoch edge; record it as a plan risk instead of
   silently accepting the default.
2. **Frequency spacing vs actual resolution / zero padding**: distinguish the
   `fs/nfft` grid from resolution set by segment length and window. Confirm
   `nperseg`, overlap, window and band-integration units; zero padding may
   refine the grid but does not add resolving power. Flag a plan that reports
   padded `Δf` as resolution.
3. **Time-frequency baseline, event tail and edges**: require an explicit
   baseline window and check it against the 0-point event, wavelet/filter
   support and epoch edges. Confirm `freqs`, `n_cycles`, ERSP baseline
   inclusion and whether edge/COI handling is reported. The default
   `[-0.2, 0]` includes 0, so treat that as a review risk when the event is at
   0; do not assume the default is automatically unsafe either.
4. **Connectivity reference, volume conduction and common artifact**: confirm
   the reference, cleaning order and epoch/window before interpreting phase
   synchronization. Flag PLV/coherence as zero-lag-sensitive;
   wPLI/PLI/imaginary coherence reduce but do not remove common-source,
   reference or artifact effects. Check whether `band` actually band-limited
   the chosen method, and state the pair/test family.
5. **Permutation unit and pseudoreplication**: verify the exchange unit matches
   the design (subject/session for independent groups, within-subject
   exchange/sign-flip for paired designs), not individual trials. Confirm the
   chosen permutation test implements that unit; current `paired=True` remains
   independent-samples only. Record each gate as pass, risk or not-applicable
   with the reason.

If the plan looks wrong, fix the request (hints/constraints) or the rule (through
governance), not the generated plan by hand.

### Step 5 — run

```powershell
python -m biosig run --request <request.json> --require-complete
```

The default output is a uniquely named directory under `runs/`. If naming it
explicitly, `--out` must be a new or empty directory; an existing non-empty run
is never overwritten. Use `--runs-dir <parent>` to choose another runs root.
Large numeric arrays are stored under `<run>/blobs/*.npy`; `manifest.json`,
`results.json`, artifact summaries and step checkpoints keep typed references
(relative path, dtype, shape, SHA-256), not inline array payloads. Do not edit or
reconstruct JSON from a summary; use the saved artifacts and `render`.

For a paired multi-record request, the report body keeps the paired template's
seven figures only. Complete per-record Welch PSD, band power, electrode
positions, QC and pairing values are always saved in
`<run>/qc_record_index.json`. By default, extra PSD/topomap images are generated
only for records already carrying an existing QC flag/bad-channel or explicit
pairing problem, and are indexed separately in
`<run>/qc_figure_index.json`. The report has a separate QC appendix; body and QC
gallery are never merged. Single-record original report behavior is unchanged.

Export the complete per-record QC gallery explicitly, offline:

```powershell
python -m biosig qc-figures --from-run runs/<run-id> --out runs/<run-id>-qc-all --mode all
python -m biosig qc-figures --from-run runs/<run-id> --out runs/<run-id>-qc-one --mode all --signal-id <id>
python -m biosig qc-figures --from-run runs/<run-id> --out runs/<run-id>-qc-subject --mode all --subject <subject>
```

The command reads only the saved `qc_record_index.json` and validated `blobs/*.npy`;
it does not read raw signal files or recompute PSD. `--mode abnormal` is the
default for a run's automatic appendix; `--mode all` is the explicit complete
catalogue. Old archives without the QC index are rejected with a concrete
message.

Multi-record requests that do not use the paired template keep their original
body-figure selection; this policy does not silently apply a paired layout.

If a process is interrupted, resume only its checkpointed directory:

```powershell
python -m biosig run --resume runs/<run-id> --require-complete
```

The resume command verifies the original request identity, plan, ruleset, input
and annotation hashes, configuration, runtime environment, successful step
checkpoints and blob hashes. It refuses an active writer, a mismatched request,
or a missing/corrupt checkpoint with an explicit exit code `1`. A completed run
returns its saved result without re-running analysis. Logs are appended.
If the original run used `--trust-model` for an external `.joblib`, repeat the
same fixed path on resume; the saved SHA-256 is checked and `run_state.json`
never grants trust by itself. Historical internal model registrations are not
trusted on resume: the earliest model-training step is replayed and re-registered
instead. A completed run remains a read-only return and loads no model.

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
`require_complete`, `resumed`, `exit_code` and `strict_problems`.

For a first demo:

```powershell
python -m biosig demo --regenerate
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

### Step 6b — explicit optional EEG analyses

Only enable these when the request explicitly contains
`metadata.eeg_optional`; ordinary wording such as "also look at phase" is not
enough. Read [the optional EEG contract](references/eeg-optional.md) and use
the existing CLI; do not invent a parallel entry point.

Five review checks:

1. **Opt-in**: the four keys are `itpc`, `dfa`, `multitaper`, `max_t`; absent
   keys must leave the default DAG and figures unchanged.
2. **ITPC events/units**: require real event epochs with labels; fixed-window
   epochs are rejected.  Physical units come from `Signal` through `Epochs`;
   one condition is descriptive only, multiple conditions are balanced.
3. **DFA provenance**: verify the actual bandpass + Hilbert chain and the
   reported band/scales/window counts; do not claim a DFA on raw EEG.
4. **DPSS/max-T consistency**: DPSS must replace the static Welch step on the
   same spectral port.  Paired spectra must share sampling rate, effective
   `nperseg` and frequency axis; report actual t, raw p, max-T adjusted p,
   effect, effect size and pairs separately from the descriptive paired
   section.
5. **Under-delivery**: if an explicitly requested result is absent, quote the
   `delivery_reasons`, keep the missing table/figure out, and require
   `--require-complete` exit 2.  Never fill in fabricated values.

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
- `references/eeg-optional.md` — explicit optional EEG add-ons and under-delivery;
- `references/contracts.md` — data types, ports, plan/manifest fields;
- `references/rule-governance.md` — rule schema, lifecycle, conflicts;
- `references/quality-and-safety.md` — QC thresholds, reporting boundaries;
- `references/real-data-compliance.md` — BIDS/EDF/WFDB, COBIDAS/TRIPOD, AAMI, attribution;
- `references/troubleshooting.md` — common errors and fixes.

Repository docs (deeper): `docs/00-architecture.md`, `docs/01-rule-governance.md`,
`docs/02-method-catalog.md`, `docs/03-end-to-end.md`, `docs/04-dsh-integration.md`.
