# Quality and safety

## 1. QC metrics

`qc.signal_quality` computes:

| Metric | Definition | Typical action |
|---|---|---|
| `flatline_ratio` | fraction of channels with std ≈ 0 | exclude/interpolate; flag |
| `nan_ratio` | fraction of non-finite samples | clean/reject; flag |
| `clipping_ratio` | fraction of samples at min/max | flag saturation; avoid amplitude features |
| `line_noise_ratio` | 48–52 + 58–62 Hz / 0.5–100 Hz | notch 50/60 Hz; investigate grounding |
| `high_freq_ratio` | 20–0.45·fs / 0.5–100 Hz | EMG contamination / muscle artifact |
| `low_freq_ratio` | 0–1 Hz / 0.5–100 Hz | drift/sweat; high-pass |
| `spectral_entropy` | normalized PSD entropy | noise-like vs rhythmic |
| `bad_channels` | flat/high-variance/line-heavy | exclude/interpolate/reference |
| `bad_channel_ratio` | bad / total | flag if > 20% |

Thresholds in the reference implementation:

- line noise > 0.2 → flag “工频噪声偏高”;
- line noise ≥ 0.05 → rule requires notch;
- clipping > 0.01 → flag;
- flatline > 0 → flag;
- channel std > 5× median → bad channel;
- per-channel line ratio > 0.35 → bad channel.

These are starting points; real devices need calibration.

## 2. Artifact strategy

| Situation | Strategy | Caveat |
|---|---|---|
| EEG ≥ 6 channels, eyeblinks | ICA, kurtosis/reference-guided removal | manual component review advised |
| EEG < 6 channels | regression/conservative | ICA unstable |
| EOG/ECG reference available | regression | only linear components |
| EMG | high-pass + notch; avoid ICA | ICA not standard for sEMG |
| ECG | baseline/notch; no ICA | preserve QRS morphology |
| Saturation/clipping | reject affected segments | do not “repair” by scaling |

Never claim artifact removal is perfect. The manifest records removed components
and skipped steps.

## 3. Epoching safety

- Event-locked epochs must be fully inside the recording; out-of-range events are
  dropped and counted.
- Baseline window must overlap epoch times.
- Peak-to-peak rejection threshold must be justified; too strict biases results.
- Report the number of rejected epochs and why.

## 4. Statistical safety

- Pre-specify the primary outcome when possible; otherwise label exploratory.
- Correct for multiple comparisons (BH FDR default).
- Report effect sizes, not just p-values.
- Do not p-hack by trying many filters/models without reporting.
- For repeated measures/multi-subject, use group-aware CV or mixed models; the
  reference implementation supports `FeatureSet.groups` for GroupKFold.

## 5. Machine-learning safety

- Report cross-validated metrics only.
- All supervised transforms inside CV.
- Check class balance; use balanced accuracy/F1.
- For small n, prefer simple models; DL is a baseline, not evidence.
- Do not use test data for hyperparameter selection.
- Save the CV strategy and folds in the manifest.

## 6. Causal/connectivity safety

- Volume conduction can create spurious connectivity; use wPLI/imaginary
  coherence and state the reference.
- Granger is predictive, not physical, causality; stationarity/linearity are
  assumptions.
- Transfer entropy is sensitive to binning/sample size.
- Report matrix orientation (`target_x_source`).

## 7. ECG-specific

- HRV requires stable rhythm; ectopic beats can dominate RMSSD/pNN50.
- AF/arrhythmia detection is research-only in this suite; no diagnosis.
- QRS width/ST/T proxies are not clinical measurements.
- Always advise clinician review for clinical decisions.

## 8. EEG-specific

- Reference choice changes connectivity/causality.
- ICA component selection is subjective; log removed indices.
- Alpha/mu rhythms depend on state/eyes-open; report task/state.
- Do not diagnose epilepsy/sleep disorders from automated features.

## 9. Reporting checklist

- [ ] modality + confidence + caveats;
- [ ] preprocessing/filter/reference/artifact parameters;
- [ ] epoching/window/baseline/rejection;
- [ ] features/models/CV;
- [ ] statistics with correction/effect size;
- [ ] limitations (data, design, assumptions);
- [ ] non-diagnostic disclaimer;
- [ ] ruleset version/hash;
- [ ] artifact paths.

## 10. Privacy

- Keep patient data local unless explicitly authorized.
- Do not put names/IDs in shared reports; use pseudonyms.
- Delete intermediate artifacts containing raw data when no longer needed.
- Follow institutional ethics/data-protection rules.