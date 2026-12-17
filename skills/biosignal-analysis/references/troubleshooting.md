# Troubleshooting

## CLI / environment

| Symptom | Cause | Fix |
|---|---|---|
| `No module named biosig` | not in repo root / not installed | `cd biosignal-analysis-suite` or `pip install -e .` |
| `ModuleNotFoundError: scipy/sklearn` | deps missing | install `requirements.txt` |
| `biosig` not found | package not installed | `python -m biosig ...` from repo root |
| PowerShell JSON redirection unreadable | UTF-16 BOM from `>` | use `--json` and read stdout, or `Out-File -Encoding utf8` |
| Chinese mojibake in console | console encoding | files are UTF-8; open HTML in browser/VS Code |

## Ingest

| Symptom | Cause | Fix |
|---|---|---|
| `signal file not found` | relative path resolved from request dir | use absolute or correct relative path |
| `missing sfreq` | `.npy`/`.csv` without sidecar/time column | provide `sfreq` in request |
| `channel count mismatch` | data orientation/header | ensure `data` is channels×samples or provide `ch_names` |
| events not found | `.npz` lacks events / request events empty | add `events` JSON or use `epoch.fixed` |
| only first channel loaded | CSV header parsing | check delimiter/header; use `.npz` for multichannel |

## Identification

| Symptom | Cause | Fix |
|---|---|---|
| `UNKNOWN` / low confidence | generic channel names, short signal | set `modality_hint`; add channels; inspect evidence |
| EEG labeled EMG | high-frequency noise dominates | 50 Hz notch / inspect channel names / hint |
| ECG labeled EEG | poor QRS/noisy lead | check lead/polarity; set hint |
| hint conflict | user hint vs evidence | review `conflicts`; ask user |
| mixed groups | PSG-like recording | split by channel group or select channels |

## Planning

| Symptom | Cause | Fix |
|---|---|---|
| `PlanError: qc.signal_quality must be present` | template/rule removed QC | fix rule; QC is protected |
| `required slot not found` | rule requires a capability template lacks | add template slot or adjust rule |
| no report step | no terminal results | check plan warnings; add viz/stats |
| plan empty | no signals/intents resolved | check request/identification |
| too many steps | multiple intents/genetic fallback | narrow goal or `intent_hints` |
| rule not applied | shadow/canary | `rules list`, `active.json` stage/percent |

## Execution

| Symptom | Cause | Fix |
|---|---|---|
| `artifact not found` | upstream step failed/skipped | inspect manifest `steps[*].error`; fix upstream |
| ICA skipped | <3 channels / rank deficiency / no convergence | expected; regression/passthrough |
| `no events` | supervised branch without events | add events or use unsupervised branch |
| `R-peak detection found only N peaks` | bad ECG/polarity/lead | inspect waveform; adjust lead/filter |
| all epochs rejected | threshold too tight | increase `reject_uv`; inspect artifacts |
| ML skipped | labels missing/one class/too few samples | add labels; reduce CV; use unsupervised |
| DL skipped | torch missing/too few samples | use `mlp_sklearn`; install torch |
| HRV skipped | <5 RR intervals | longer recording/cleaner ECG |
| Granger skipped | <2 channels/too short | select 2+ channels/longer epochs |
| figure skipped | no standard 10-20 positions | provide montage; skip topomap |
| status failed but many success | one required step failed | inspect first failed step; fix and rerun |

## Rules

| Symptom | Cause | Fix |
|---|---|---|
| `RuleValidationError: forbidden effect` | effect not allowlisted | use allowed effect |
| `protected capability cannot be removed` | forbid/avoid QC | remove effect; QC is mandatory |
| `rule_id already exists` | revision without supersedes | set `supersedes: <same id>` |
| `checksum mismatch` | file edited outside store | restore version or create new proposal |
| `rule store is locked` | stale lock/other process | wait; remove stale `.lock` only after verifying no writer |
| evaluation failed | benchmark regression/safety | inspect details; fix rule/cases |
| same-precedence conflict | two contradictory rules | retire/reprioritize one |
| activation CAS failed | concurrent activation | reload active version; retry |
| `verify-audit` fails | audit tampered | restore from backup; investigate |

## Reports

| Symptom | Cause | Fix |
|---|---|---|
| report has no figures | viz steps skipped/failed | inspect manifest; add/fix viz |
| report missing stats | no StatsResult in bundle | add stats step/check inputs |
| durations blank | older QC report | current QC includes duration; rerun |
| HTML images broken | relative path moved | keep `report.html` and `figures/` together |
| Chinese glyph warning | no CJK font | install Microsoft YaHei/Noto Sans CJK; figures still generated |

## Getting more detail

```powershell
python -m biosig plan --request <req> --json
python -c "import json; d=json.load(open('runs/x/manifest.json',encoding='utf-8')); [print(s['step_id'],s['status'],s.get('error','')) for s in d['steps']]"
python -m biosig rules audit
python -m biosig rules conflicts
```