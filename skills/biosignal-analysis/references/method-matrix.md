# Method matrix

Use this as a quick reference; the authoritative implementation is
`biosig/intents.py` + `biosig/planner.py` + `biosig/capabilities/`.

## Modality defaults

| | EEG | EMG | ECG |
|---|---|---|---|
| Typical sfreq | 250–1000 Hz | 1000–2000 Hz | 250–1000 Hz |
| Bandpass | 0.5–45 Hz | 20–450 Hz | 0.5–40 Hz |
| Notch | 50/60 Hz | 50/60 Hz | 50/60 Hz |
| Reference | average / mastoid | bipolar / average | N/A |
| Artifact | ICA / regression | high-pass + notch | baseline + notch |
| Key features | band power, Hjorth, entropy, wPLI, Granger | RMS, median freq, fatigue slope | HRV, QRS morphology |
| Common stats | permutation, FDR, cluster | trend + permutation | descriptive, trend |

## Intent → method

| Intent | Method | Default parameters | Assumptions |
|---|---|---|---|
| `eeg.resting_power` | Welch PSD + band power + topomap | 0.5–45 Hz; 5 bands | stationary within window |
| `eeg.motor_imagery` | band/time features + LogReg/MLP CV | −0.5–1.5 s; 5-fold | labels + events; trials i.i.d. |
| `eeg.erp` | event-locked average + difference wave | −0.5–1.5 s; baseline −0.2–0 s | time-locked response |
| `eeg.connectivity` | wPLI 8–13 Hz | 2 s windows | volume conduction mitigated |
| `eeg.causal` | Granger VAR F-test | C3/C4; maxlag=5 | linear, stationary |
| `eeg.time_frequency` | Morlet ERSP | 4–30 Hz; baseline dB | baseline valid |
| `eeg.sleep` | QC/PSD scaffolding (extension) | — | labels/staging model needed |
| `eeg.seizure` | QC/PSD scaffolding (extension) | — | clinical labels/validation needed |
| `emg.fatigue` | windowed RMS + median frequency + slope | 1 s, 50% overlap | sustained contraction |
| `emg.activation` | Hilbert envelope | 50 ms smoothing | burst-like activation |
| `emg.gesture` | band/time features + SVM CV | 5-fold | labeled gestures |
| `ecg.hrv` | R peaks + RR correction + time/freq HRV | 4 Hz interpolation; LF/HF | stable rhythm; ectopics removed |
| `ecg.arrhythmia` | HRV + morphology + RF CV | 5-fold | labels; research only |
| `ecg.morphology` | per-beat R/QRS/ST/T features | −0.2–0.4 s | research proxy only |
| `generic.explore` | QC + waveform + PSD | — | no supervised claim |

## Feature extraction

| Feature | Input | Output | Notes |
|---|---|---|---|
| spectral | Epochs | band power/relative/median freq/entropy | Welch per epoch/channel |
| time_domain | Epochs | mean/std/RMS/skew/kurtosis/peak-to-peak/ZCR/line length/Hjorth/perm entropy | scale-sensitive |
| connectivity | Epochs | wPLI/PLV/coherence/imag coherence matrix | band-limited Hilbert |
| hrv | ECG Signal | SDNN/RMSSD/pNN50/LF/HF/LF-HF | RR correction |
| emg_fatigue | EMG Signal | RMS/MF/MGF per window + slope | windows must cover contraction |
| ecg_morphology | ECG Signal | R amplitude/QRS width/ST/T/RR | not diagnostic |
| erp | Epochs | difference wave + window means | two classes |
| merge | two FeatureSets | concatenated X | labels must match |

## Dimensionality reduction

- `reduce.pca`: unsupervised; only for visualization in the DAG.
- Supervised PCA: inside `ml.train_eval` / `dl.train_eval` CV pipeline.
- `reduce.lda`: supervised; explicit high leakage risk; not used by default.

## Statistics

- `stats.permutation_test`: per-feature group difference, 500 permutations,
  BH FDR, Cohen's d / eta².
- `stats.trend`: linear slope + permutation p; EMG fatigue.
- `stats.describe`: mean/SD/SEM/95% CI.
- `stats.correlation`: Pearson/Spearman.

## Model defaults

| Task | Model | Why |
|---|---|---|
| MI classification | LogReg + PCA in CV | small n, linear baseline |
| gesture | SVM-RBF | nonlinear, medium n |
| arrhythmia | RandomForest | mixed rhythm/morphology features |
| regression | Ridge | stable baseline |
| DL baseline | sklearn MLP (64×32) | no GPU required; replace with torch |

## Selection rules (examples)

- EEG line noise ≥ 5% → require notch.
- EEG channels ≤ 5 → avoid ICA; prefer regression.
- EMG fatigue → require `feature.emg_fatigue` with 1 s window.
- ECG HRV → require `feature.hrv` with ectopic removal.
- ECG → require QC + non-diagnostic note.
- Goal contains “因果” → route hint `eeg.causal` (selector still decides).
- 32+ channel MI → set `ml.train_eval.model=svm` (example rule).

## What not to do

- Do not run supervised learning without labels/events.
- Do not fit PCA/LDA/feature selection on all labelled data before CV.
- Do not use ICA with 2 channels as if it were reliable.
- Do not interpret Granger as physical causation.
- Do not report training accuracy as performance.
- Do not diagnose from ECG/EEG.
- Do not hide skipped/failed steps.