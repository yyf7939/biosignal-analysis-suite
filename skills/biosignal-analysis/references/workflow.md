# Workflow checklist

## 1. Request template

```json
{
  "request_id": "analysis_001",
  "goal": "EEG 运动想象分类，并检验 C3/C4 因果连接；EMG 疲劳；ECG HRV",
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

Rules:

- `signal_id` unique and stable;
- `path` absolute or relative to the request file;
- only provide `sfreq/ch_names` when the file cannot describe itself;
- events: `onset` seconds, `label` string;
- `metadata.subject_id` is used for future group CV;
- do not put secrets or patient identifiers in `metadata` if the run will be shared.

## 2. Intake checklist

- [ ] Files exist and are readable.
- [ ] Format is supported (`.npz/.npy/.csv`; EDF/BDF needs an adapter).
- [ ] Sampling rate known or derivable.
- [ ] Channel names known or generic (`CH1...`); generic names reduce
      identification confidence.
- [ ] Units known (`uV/mV/V`); wrong units affect thresholds/reporting.
- [ ] Events present if the goal needs epoching/supervised learning.
- [ ] Labels present if the goal needs classification/ERP.
- [ ] Subject/group IDs present if repeated measures/multi-subject.

## 3. Identification review

Run:

```powershell
python -m biosig identify --file <path> --json
```

Look for:

| Field | Good | Action if bad |
|---|---|---|
| `confidence` | ≥ 0.62 | ask user / set hint / collect more channels |
| `needs_confirmation` | false | surface to user; do not silently continue |
| `conflicts` | empty | set hint or ask; log conflict |
| `channel_groups` | one coherent group | mixed recording: split or select channels |
| `quality.line_noise_ratio` | < 0.2 | plan notch; verify line frequency 50/60 |
| `quality.flatline_ratio` | 0 | exclude flat channels |
| `quality.clipping_ratio` | < 0.01 | flag saturation; avoid amplitude features |
| `quality.nan_ratio` | 0 | clean/interpolate or reject |

## 4. Plan review

```powershell
python -m biosig plan --request <request.json> --json
```

Check:

- [ ] `qc.signal_quality` is first for every stream.
- [ ] The intended intents appear (no missing/extra).
- [ ] Required steps (e.g. notch for high line noise) are present.
- [ ] Forbidden/avoided steps do not break downstream ports.
- [ ] Supervised branches only when labels/events exist.
- [ ] No `warnings` about required-but-missing slots.
- [ ] `rule_trace` has no unexpected `conflicted`.
- [ ] `ruleset_version/hash` is what you expect.

## 5. Run and status

```powershell
python -m biosig run --request <request.json> --out runs/<name> --require-complete --json
```

- Exit `0`: execution succeeded and `delivery_status=complete`; manifest,
  `results.json` and `report.md` agree and the report files exist.
- Exit `1`: execution failed (`status=failed`); inspect `manifest.json`
  `steps[*].error` and `notes`.
- Exit `2`: delivery is `partial`/`incomplete` or cannot be verified. Read
  `delivery_reasons`; the requested target was not delivered even if
  `status=success`. Do not present missing metrics as results.
- Legacy mode (no `--require-complete`) returns `0` for any `status=success`,
  including `delivery_status=partial/incomplete`; do not use it for delivery
  claims.
- Never re-run with a modified rule/plan to hide a failure; explain it first.

## 6. Result interpretation

For classification:

- report `accuracy`, `balanced_accuracy`, `f1_macro`, `roc_auc`;
- report CV strategy and folds;
- report chance level (e.g. 0.5 for balanced binary);
- never call 100% on synthetic data a “validated biomarker”.

For statistics:

- report test, statistic, raw p, corrected p, effect size;
- state correction method (BH FDR);
- distinguish exploratory vs confirmatory.

For connectivity/causality:

- report method, band, epoch/window, lag, matrix orientation;
- state assumptions (stationarity, linearity, volume conduction);
- do not equate Granger with physical causation.

For HRV:

- report recording length, beats, artifact correction, LF/HF;
- state that ectopic removal can bias results;
- non-diagnostic.

For EMG fatigue:

- report window, overlap, slope, R², p;
- state that sustained contraction is assumed.

## 7. Failure handling

| Failure | Meaning | Response |
|---|---|---|
| `IngestError` | file/format/sfreq problem | fix request or add reader |
| `AmbiguousModalityError` | low confidence + abort flag | ask user or set hint |
| `PlanError` | bad DAG/ports/QC missing | fix template/rule; never hand-edit plan |
| `SkipStep` | method not applicable | check fallback; record skipped |
| `RuleValidationError` | rule invalid | fix rule; do not force |
| `RuleStoreError` | hash/lock/version problem | inspect audit/store; rollback if needed |
| `KeyError: artifact not found` | upstream step failed/skipped | inspect manifest; fix upstream |

## 8. Rule change checklist

- [ ] Rule ID stable; revision uses `supersedes`.
- [ ] Scope narrow (modality/intent/dataset).
- [ ] Effect in allowlist.
- [ ] Evidence level and source recorded.
- [ ] Benchmark case added/updated.
- [ ] `validate` passes.
- [ ] `evaluate` passes with no safety violations.
- [ ] Approval recorded (2 approvers for high risk).
- [ ] shadow → canary → active.
- [ ] `verify-audit` ok.
- [ ] Report/manifest shows new ruleset version.

## 9. Final answer template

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
