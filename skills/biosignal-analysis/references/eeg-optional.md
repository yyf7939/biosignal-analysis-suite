# Optional EEG analyses

These four analyses are **never enabled by ordinary natural language**.  They
run only when the request explicitly contains
`metadata.eeg_optional.<name>` with the fields below.  If a valid configuration
is requested but its data are unavailable, the run must still produce a report
with an explicit under-delivery section and `--require-complete` must exit 2.
Malformed configuration is a planning/usage error (CLI exit 1), not a
fabricated result; valid configuration with insufficient data produces a
report and strict exit 2.

```json
{
  "metadata": {
    "eeg_optional": {
      "itpc": {
        "freqs_hz": [8, 10, 12],
        "n_cycles": 5,
        "n_resamples": 100,
        "epoch_tmin_s": -0.2,
        "epoch_tmax_s": 0.8
      },
      "dfa": {"band_hz": [8, 13], "scales_s": [0.05, 0.1, 0.2]},
      "multitaper": {"nw": 3, "k": 5, "nperseg": 256},
      "max_t": {
        "contrast": ["background", "arithmetic"],
        "bands": ["alpha", "beta"],
        "n_permutations": 4096
      }
    }
  }
}
```

## `itpc`

- Requires real event-locked epochs with condition labels.  Fixed-window
  epochs (no labels, `window_s` without `tmin/tmax`) are rejected.
- `freqs_hz` is explicit and strictly increasing below Nyquist; `n_cycles`
  defaults to 5 and `n_resamples` to 100.
- `epoch_tmin_s`/`epoch_tmax_s` are optional; without them the planner reuses
  the already-registered `metadata.epoch` configuration or the standard event
  epoching window.
- One condition with at least two valid trials is reported descriptively.
  Multiple conditions are balanced to the smallest valid trial count.  Each
  condition gets an independent RNG stream derived from `ctx.seed`.
- The report shows the selected epoch/frequency range, per-condition total /
  valid / sampled trials, the actual upstream epoch baseline, the
  ITPC/ERP/power references, and the 3-sigma Morlet edge rule.  Only samples
  inside the valid mask are interpreted; the two 3-sigma edge bands are not.
  ERP is the mean of the actual input epochs and retains the upstream epoch
  baseline (no additional correction); Morlet power has no additional
  time-frequency baseline normalization.  There are no p-values or condition
  inference.
- When at least one condition is displayable, the report adds one deterministic
  three-panel view from the persisted arrays: ITPC, ERP and unnormalized
  Morlet power at one channel and one requested-frequency grid point.  The
  channel is Cz when present, otherwise the first channel with displayable
  data; the frequency is the requested median mapped to an actual grid point.
  The choice does not depend on effect size.
- Full arrays are persisted through the normal artifact/blob layer; the report
  contains only compact tables.

## `dfa`

- The planner inserts an explicit `filter.bandpass` with `band_hz`, then
  `tf.hilbert`, then `feature.dfa`; `feature.dfa` never filters or re-derives
  the envelope.
- `scales_s` must be strictly increasing; each scale needs at least two
  non-overlapping windows for a fit.  The report lists the actual band,
  usable scales, per-channel alpha/R², scale samples and window counts.
- No p-values, causality or clinical interpretation.

## `multitaper`

- Explicitly replaces the request's static `tf.welch` steps with
  `tf.multitaper` on the same spectral port.  Existing PSD/QC/report consumers
  reuse that port; the report labels the actual method and never calls DPSS
  "Welch".
- `dpss` is accepted as an alias for the `multitaper` key; do not specify both.
- `nw` default 3, `k` default 5, optional `nperseg`.  The report shows the
  effective nperseg, sampling rate, NW/K, frequency range and units.
- For a paired request the planner uses one sampling rate and one effective
  window length for all spectra.  If the records cannot share a frequency
  axis, it refuses to substitute DPSS rather than comparing inconsistent
  spectra.

## `max_t`

- `stats.max_t` consumes the bundle of actual `SpectralResult` values; it does
  not fabricate spectra.  `contrast`, `bands` and `n_permutations` are
  explicit.
- Each signal must carry `metadata.subject_id` and `metadata.task`; the two
  contrast task labels must identify one independent EEG record per subject
  and task.  At least two complete pairs are required.
- The report shows the contrast, band family, pair table, exact/Monte Carlo
  method, actual t, raw p, max-T adjusted p, effect, effect size and pair
  count.
- Effects and t statistics are displayed as **target − baseline**; the
  contrast row is not printed in the request's `[baseline, target]` order.
- The default `paired_spectral` section remains descriptive (mean/SD and
  **心算−背景** difference) and is explicitly separated from the
  inferential max-T section.

## Verification

```powershell
python -m unittest -v tests.test_eeg_optional_tf tests.test_eeg_optional_stats
python -m unittest -v tests.test_eeg_optional_integration
python -m biosig plan --request examples/eeg_optional_request.json --json
python -m biosig run --request examples/eeg_optional_request.json `
  --out runs/eeg_optional_example --require-complete

# Reproducible paired max-T request (generates its own NPZ inputs)
python examples/eeg_optional_paired_demo.py --out runs/eeg_optional_paired_demo --force
python -m biosig run --request runs/eeg_optional_paired_demo/request.json `
  --out runs/eeg_optional_paired_demo/run --require-complete
```
