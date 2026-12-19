# Contracts

All cross-module types live in `biosig/contracts.py`. A module may change its
internals freely as long as it keeps its `CapabilitySpec` and returns the same
types/ports.

## Signal

```python
Signal(
  data: np.ndarray,      # channels x samples, float64
  sfreq: float,
  ch_names: list[str],
  units: "uV" | "mV" | "V",
  modality: "EEG" | "EMG" | "ECG" | "UNKNOWN",
  signal_id: str,
  events: list[Event],
  metadata: dict,
)
```

Invariants:

- `data.ndim == 2`;
- `len(ch_names) == data.shape[0]`;
- `sfreq > 0`;
- units are explicit; no implicit conversion.

## Epochs

```python
Epochs(
  data: np.ndarray,      # n_epochs x channels x times
  times: np.ndarray,
  sfreq: float,
  ch_names: list[str],
  labels: np.ndarray | None,
  sample_ids: list[str],
  modality: str,
  metadata: dict,
)
```

## FeatureSet

```python
FeatureSet(
  X: np.ndarray,          # n_samples x n_features
  feature_names: list[str],
  y: np.ndarray | None,
  groups: np.ndarray | None,   # subject/group IDs for GroupKFold
  sample_ids: list[str],
  modality: str,
  metadata: dict,
)
```

## Result types

| Type | Fields |
|---|---|
| `QualityReport` | metrics, bad_channels, flags, segments |
| `SpectralResult` | freqs, psd, ch_names, method, band_power |
| `TimeFrequencyResult` | power, freqs, times, ch_names, method, baseline |
| `ConnectivityResult` | matrix, ch_names, method, band, pvalues |
| `CausalResult` | matrix, ch_names, method, pvalues, lag, metadata.matrix_orientation |
| `StatsResult` | test, statistic, pvalue, corrected_pvalue, effect_size, per_feature |
| `ModelResult` | task, model_name, backend, metrics, cv_folds, predictions, probabilities, confusion_matrix, feature_importance |
| `Figure` | path, caption, kind |
| `ReportResult` | markdown_path, html_path, title, sections |

## Ports

`PortSpec.kind`:

`signal | epochs | features | quality | spectral | tfr | connectivity | causal | model | stats | figure | report | bundle | any`

A capability declares:

```python
CapabilitySpec(
  name="filter.bandpass",
  version="1.0.0",
  title="带通滤波",
  description="...",
  stage="filter",
  modalities=("EEG", "EMG", "ECG", "ANY"),
  input_ports={"signal": PortSpec("signal", "signal", True, "...")},
  output_ports={"signal": PortSpec("signal", "signal", True, "...")},
  params_schema={...},
  deterministic=True,
  cost="low",
  limitations=[...],
)
```

## Plan

```json
{
  "plan_id": "plan_...",
  "request_id": "...",
  "identification": {"streams": [{"signal_id": "eeg01", "primary": "EEG", "confidence": 0.746}]},
  "intents": {"matches": [{"intent_id": "eeg.motor_imagery", "modality": "EEG"}]},
  "steps": [
    {
      "step_id": "demo_qc_signal_quality_01",
      "capability": "qc.signal_quality",
      "inputs": {"signal": "source:eeg01"},
      "params": {"line_freq": 50.0},
      "reason": "所有模态先做质量评估",
      "optional": false,
      "rule_ids": ["R-GOV-QC-001"]
    }
  ],
  "outputs": {"report": "demo_report_export_37.report"},
  "ruleset_version": "2026.12.14.2",
  "ruleset_hash": "sha256:...",
  "rule_trace": [],
  "warnings": []
}
```

Input refs:

- `source:<signal_id>` — original loaded signal;
- `<step_id>.<port>` — output of a previous step.

Only the selector writes this structure. Authors do not hand-edit plans.

## Manifest

`manifest.json` includes:

- request, plan, steps (status/elapsed/error/warnings/metrics/outputs);
- artifacts map;
- `status` (`success`/`failed`);
- `delivery_status` (`complete`/`partial`/`incomplete`) and `delivery_reasons`;
- `outputs` (name → `step.port`);
- environment (python/numpy/scipy/sklearn/matplotlib);
- ruleset version/hash;
- provenance and `provenance_sha256`;
- notes.

Step statuses: `pending | running | success | skipped | failed`.

Large arrays are not embedded in these JSON documents. They live once under
`blobs/<sha256>.npy`; a JSON value with `__array_ref__` carries the relative
path, dtype, shape, size and SHA-256. `run_state.json` records the atomic step
checkpoints and the data needed for `--resume`; it is not a substitute for
`manifest.json`/`results.json` and must not be used to reconstruct outputs from
summaries.

`qc_record_index.json` is the complete per-record QC catalogue for paired/
multi-record runs: full Welch freq/PSD and band-power refs, QC flags/metrics,
electrode positions, pairing and source step IDs. `qc_figure_index.json` is a
separate catalogue of optional per-record PSD/topomap files; the body
`figure_index.json` never contains those QC files. Export it offline with
`biosig qc-figures --from-run ... --out ... --mode all` (or default abnormal
review mode).

## Extending a capability

```python
from biosig.capabilities.util import BaseCapability
from biosig.contracts import CapabilitySpec, PortSpec, ModuleResult
from biosig.registry import register

@register("feature.my_feature")
class MyFeature(BaseCapability):
    spec = CapabilitySpec(...)

    def run(self, ctx, inputs, params):
        ...
        return ModuleResult(outputs={"features": fs})
```

Then add it to a template or require it via a rule. No orchestrator changes.

## Versioning

- `CapabilitySpec.version` is semantic; the manifest records it.
- Planning pins `ruleset_version/hash`; changing a capability implementation is a
  code change, not a rule change, and must be reviewed/re-tested separately.
