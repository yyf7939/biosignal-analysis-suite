# Real data & compliance quick reference

## Formats (M0)

```python
from biosig.formats import read_edf, read_wfdb, read_bids
from biosig.formats import write_edf, write_bdf, write_wfdb, write_bids
```

- EDF/BDF: `read_edf(path, record)` auto-detects BDF 24-bit; events from EDF+ TAL or sidecar.
- WFDB: `read_wfdb("rec.hea", record)` supports format 16/212/80; `.atr` is best-effort.
- BIDS: `read_bids(directory)` reads `participants.tsv`, `channels.tsv`, `events.tsv`, `*_eeg.json`.

## New capability groups

- source/space: `source.locate`, `preprocess.bad_channels/rest/csd`
- clinical: `sleep.stage`, `seizure.detect`
- decoding: `ml.spatial_eval` (CSP/FBCSP/Riemannian), `dl.cnn`
- artifact/spectrum: `artifact.asr/iclabel`, `feature.fooof/microstates`
- network/causal: `stats.cluster_permutation`, `feature.directed_connectivity/graph_metrics`,
  `stats.connectivity_test`, `causal.discovery`
- EMG/ECG: `feature.emg_onset/mvc/hd_emg`, `feature.ecg_delineation`, `ecg.aami_eval`
- fusion/explain/compliance: `fusion.multimodal`, `feature.erp_components`,
  `ml.external_validate`, `explain.attribution`, `viz.calibration`, `report.compliance`

## Reporting rules

- COBIDAS/TRIPOD items: `present | partial | missing`; list every missing item.
- AAMI: requires `reference_labels`, `predicted_labels`, `r_peaks_s`; otherwise say "not computed".
- Attribution: if permutation importance is all zeros, the implementation falls back to
  `univariate_f_score_fallback`; state the method, do not present it as model causality.
- Calibration: report Brier/ECE and reliability curve when a binary model has probabilities.
- External validation: only claim it when `ml.external_validate` ran; otherwise TRIPOD T11 is missing.
- Do not claim clinical diagnosis or regulatory compliance.

## Dependencies

No mandatory new dependencies. MNE/torch/braindecode/wfdb/fooof/networkx are optional adapters.
See `docs/05-real-data-and-compliance.md` in the repository for full details and limitations.