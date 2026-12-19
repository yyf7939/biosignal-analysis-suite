"""Tests for the optional DFA1 and paired max-T capabilities."""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from biosig.capabilities.eeg_optional_stats import DFA1, MaxTPaired, _extended_abs_t
from biosig.contracts import AnalysisRequest, RunContext, Signal, SignalRecord, SpectralResult, SkipStep, StatsResult


ROOT = "."


def _ctx(records: list[SignalRecord], seed: int = 7) -> RunContext:
    return RunContext(
        run_id="test_eeg_optional",
        request=AnalysisRequest(request_id="test_eeg_optional", goal="", signals=records),
        workdir=ROOT,
        seed=seed,
        ruleset_version="test",
        ruleset_hash="test",
    )


def _dfa_reference(values: list[float], sfreq: float, scales_s: list[float]) -> tuple[float, float, list[int], list[float], list[int]]:
    """Pure-Python DFA1 reference: integrate/demean, detrend, pooled RMS."""
    mean = sum(values) / len(values)
    profile: list[float] = []
    total = 0.0
    for value in values:
        total += value - mean
        profile.append(total)
    samples: list[int] = []
    fluctuations: list[float] = []
    windows: list[int] = []
    for scale_s in scales_s:
        length = int(round(scale_s * sfreq))
        n_windows = len(values) // length
        if length < 3 or n_windows < 2:
            continue
        x_mean = (length - 1) / 2.0
        x_var = sum((index - x_mean) ** 2 for index in range(length))
        squared = 0.0
        for window in range(n_windows):
            segment = profile[window * length : (window + 1) * length]
            y_mean = sum(segment) / length
            slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(segment)) / x_var
            intercept = y_mean - slope * x_mean
            squared += sum((value - (slope * index + intercept)) ** 2 for index, value in enumerate(segment))
        fluctuation = math.sqrt(squared / (n_windows * length))
        if fluctuation > 0:
            samples.append(length)
            fluctuations.append(fluctuation)
            windows.append(n_windows)
    if len(samples) < 2:
        raise ValueError("reference has fewer than two usable scales")
    xs = [math.log(item) for item in samples]
    ys = [math.log(item) for item in fluctuations]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sum((x - x_mean) ** 2 for x in xs)
    intercept = y_mean - slope * x_mean
    residual = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
    ss_res = sum(item**2 for item in residual)
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2, samples, fluctuations, windows


def _t_reference(values: list[float]) -> float:
    n = len(values)
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    sd = math.sqrt(variance)
    return mean / (sd / math.sqrt(n))


def _exact_reference(differences: list[list[float]]) -> tuple[list[float], list[float], list[float], float]:
    """Enumerate all row-sign patterns; return raw p, adjusted p, observed t, max."""
    n = len(differences)
    p = len(differences[0])
    observed = [_t_reference([row[column] for row in differences]) for column in range(p)]
    null_t: list[list[float]] = []
    for mask in range(1 << n):
        signs = [1.0 if (mask >> index) & 1 else -1.0 for index in range(n)]
        flipped = [[signs[index] * differences[index][column] for index in range(n)] for column in range(p)]
        try:
            null_t.append([_t_reference(column) for column in flipped])
        except ZeroDivisionError:
            continue
    null_max = [max(abs(value) for value in row) for row in null_t]
    raw = [
        sum(1 for row in null_t if abs(row[column]) >= abs(observed[column]) - 1e-12) / len(null_t)
        for column in range(p)
    ]
    adjusted = [
        sum(1 for value in null_max if value >= abs(observed[column]) - 1e-12) / len(null_t)
        for column in range(p)
    ]
    overall = sum(1 for value in null_max if value >= max(abs(item) for item in observed) - 1e-12) / len(null_max)
    return raw, adjusted, observed, overall


def _extended_abs_t_reference(values: list[float]) -> float:
    n = len(values)
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    sd = math.sqrt(variance)
    if sd == 0.0:
        return math.inf if mean != 0.0 else 0.0
    return abs(mean / (sd / math.sqrt(n)))


def _extended_reference(differences: list[list[float]]) -> tuple[list[float], list[float], list[float], float]:
    """Hand-enumerated extended |t| with all sign patterns retained."""
    n = len(differences)
    features = len(differences[0])
    observed = [_extended_abs_t_reference([row[column] for row in differences]) for column in range(features)]
    null_rows: list[list[float]] = []
    for mask in range(1 << n):
        signs = [1.0 if (mask >> index) & 1 else -1.0 for index in range(n)]
        null_rows.append(
            [
                _extended_abs_t_reference([signs[index] * differences[index][column] for index in range(n)])
                for column in range(features)
            ]
        )
    null_max = [max(row) for row in null_rows]
    raw = [sum(1 for row in null_rows if row[column] >= observed[column] - 1e-12) / len(null_rows) for column in range(features)]
    adjusted = [sum(1 for value in null_max if value >= observed[column] - 1e-12) / len(null_rows) for column in range(features)]
    overall = sum(1 for value in null_max if value >= max(observed) - 1e-12) / len(null_rows)
    return raw, adjusted, observed, overall


def _spectral(signal_id: str, values: dict[str, float], units: str = "uV", ch_names: list[str] | None = None) -> SpectralResult:
    channels = ch_names or ["C3"]
    return SpectralResult(
        freqs=np.asarray([8.0, 13.0]),
        psd=np.zeros((len(channels), 2)),
        ch_names=channels,
        method="welch",
        band_power={band: np.asarray([value] * len(channels), dtype=float) for band, value in values.items()},
        metadata={"signal_id": signal_id, "units": units},
    )


def _record(signal_id: str, subject: str, task: str) -> SignalRecord:
    return SignalRecord(
        signal_id=signal_id,
        path=f"{signal_id}.npz",
        modality_hint="EEG",
        metadata={"subject_id": subject, "task": task},
    )


class DFATests(unittest.TestCase):
    def test_contract_kinds(self):
        self.assertEqual(DFA1.spec.output_ports["report"].kind, "bundle")
        self.assertEqual(MaxTPaired.spec.output_ports["stats"].kind, "stats")

    def test_dfa_matches_independent_reference(self):
        rng = np.random.default_rng(101)
        data = np.vstack(
            [
                1.0 + 0.25 * rng.standard_normal(240),
                1.5 + 0.20 * rng.standard_normal(240),
            ]
        )
        data = np.abs(data)
        signal = Signal(
            data=data,
            sfreq=100.0,
            ch_names=["C3", "C4"],
            units="uV",
            modality="EEG",
            signal_id="envelope-1",
        )
        result = DFA1().run(
            _ctx([]),
            {"signal": signal},
            {"scales_s": [0.08, 0.16, 0.32], "band_hz": [8.0, 13.0]},
        ).outputs["report"]
        self.assertIsInstance(result, dict)
        self.assertEqual(result["method"], "dfa1")
        self.assertEqual(result["band_hz"], [8.0, 13.0])
        self.assertEqual(result["n_channels"], 2)
        for index, channel in enumerate(result["channel_results"]):
            self.assertEqual(channel["status"], "ok")
            alpha, r2, samples, fluctuations, windows = _dfa_reference(
                data[index].tolist(), 100.0, [0.08, 0.16, 0.32]
            )
            self.assertAlmostEqual(channel["alpha"], alpha, places=10)
            self.assertAlmostEqual(channel["r2"], r2, places=10)
            self.assertEqual(channel["scale_samples"], samples)
            self.assertEqual(channel["n_windows"], windows)
            for got, expected in zip(channel["fluctuations"], fluctuations):
                self.assertAlmostEqual(got, expected, places=10)
            self.assertEqual(
                channel["scales_s"],
                [sample / 100.0 for sample in samples],
            )
        self.assertEqual(result["channels_ok"], 2)

    def test_dfa_rejects_invalid_scales_band_and_data(self):
        signal = Signal(
            data=np.abs(np.random.default_rng(2).standard_normal((2, 200))),
            sfreq=100.0,
            ch_names=["C3", "C4"],
            units="uV",
            modality="EEG",
        )
        cases = [
            {"scales_s": [0.1, 0.1], "band_hz": [8, 13]},
            {"scales_s": [0.2, 0.1], "band_hz": [8, 13]},
            {"scales_s": [0.1, 0.2], "band_hz": [13, 8]},
            {"scales_s": [0.1], "band_hz": [8, 13]},
        ]
        for params in cases:
            with self.subTest(params=params), self.assertRaises(SkipStep):
                DFA1().run(_ctx([]), {"signal": signal}, params)
        with self.assertRaises(SkipStep):
            DFA1().run(_ctx([]), {"signal": signal}, {"scales_s": [0.1, 0.2]})
        nonfinite = Signal(
            data=signal.data.copy(),
            sfreq=100.0,
            ch_names=["C3", "C4"],
            units="uV",
            modality="EEG",
        )
        nonfinite.data[0, 0] = np.nan
        with self.assertRaises(SkipStep):
            DFA1().run(_ctx([]), {"signal": nonfinite}, {"scales_s": [0.1, 0.2], "band_hz": [8, 13]})

    def test_dfa_short_or_constant_is_skipped_but_partial_channel_is_reported(self):
        short = Signal(
            data=np.ones((1, 20)),
            sfreq=100.0,
            ch_names=["C3"],
            units="uV",
            modality="EEG",
        )
        with self.assertRaises(SkipStep):
            DFA1().run(_ctx([]), {"signal": short}, {"scales_s": [0.1, 0.2], "band_hz": [8, 13]})
        constant = Signal(
            data=np.ones((1, 200)),
            sfreq=100.0,
            ch_names=["C3"],
            units="uV",
            modality="EEG",
        )
        with self.assertRaises(SkipStep):
            DFA1().run(_ctx([]), {"signal": constant}, {"scales_s": [0.08, 0.16, 0.32], "band_hz": [8, 13]})
        mixed = Signal(
            data=np.vstack([np.ones(200), np.abs(np.random.default_rng(3).standard_normal(200)) + 1.0]),
            sfreq=100.0,
            ch_names=["C3", "C4"],
            units="uV",
            modality="EEG",
        )
        result = DFA1().run(_ctx([]), {"signal": mixed}, {"scales_s": [0.08, 0.16, 0.32], "band_hz": [8, 13]})
        self.assertEqual(result.outputs["report"]["channels_ok"], 1)
        self.assertEqual(result.outputs["report"]["channel_results"][0]["status"], "skipped")


class MaxTTests(unittest.TestCase):
    def _exact_bundle(self) -> tuple[RunContext, dict[str, SpectralResult], dict[str, list[float]]]:
        # target - baseline is known exactly per subject and band.
        values = {
            "s1": {"rest": 10.0, "task": 12.0},
            "s2": {"rest": 10.0, "task": 14.0},
            "s3": {"rest": 10.0, "task": 16.0},
        }
        beta = {
            "s1": {"rest": 10.0, "task": 11.0},
            "s2": {"rest": 10.0, "task": 8.0},
            "s3": {"rest": 10.0, "task": 13.0},
        }
        records = []
        bundle: dict[str, SpectralResult] = {}
        diffs: dict[str, list[float]] = {"alpha": [], "beta": []}
        for subject in ("s1", "s2", "s3"):
            for task in ("rest", "task"):
                signal_id = f"{subject}-{task}"
                records.append(_record(signal_id, subject, task))
                bundle[signal_id] = _spectral(
                    signal_id,
                    {"alpha": values[subject][task], "beta": beta[subject][task]},
                )
                if task == "task":
                    diffs["alpha"].append(values[subject][task] - values[subject]["rest"])
                    diffs["beta"].append(beta[subject][task] - beta[subject]["rest"])
        return _ctx(records), bundle, diffs

    def test_exact_enumeration_and_pair_sources(self):
        ctx, bundle, diffs = self._exact_bundle()
        result = MaxTPaired().run(
            ctx,
            {"bundle": bundle},
            {"contrast": ["rest", "task"], "bands": ["alpha", "beta"], "n_permutations": 4096},
        ).outputs["stats"]
        self.assertIsInstance(result, StatsResult)
        self.assertEqual(result.test, "max_t_paired")
        # The reference API is subjects x features.
        reference = _exact_reference([[diffs["alpha"][i], diffs["beta"][i]] for i in range(3)])
        raw, adjusted, observed, overall = reference
        rows = {row["feature"]: row for row in result.per_feature}
        for index, band in enumerate(["alpha", "beta"]):
            self.assertAlmostEqual(abs(rows[band]["t"]), observed[index], places=10)
            self.assertAlmostEqual(rows[band]["p"], raw[index], places=10)
            self.assertAlmostEqual(rows[band]["p_corrected"], adjusted[index], places=10)
        self.assertAlmostEqual(rows["alpha"]["effect"], 4.0)
        self.assertAlmostEqual(rows["beta"]["effect"], 2.0 / 3.0)
        self.assertAlmostEqual(rows["alpha"]["effect_size"], 2.0)
        self.assertAlmostEqual(result.statistic, max(abs(value) for value in observed), places=10)
        self.assertAlmostEqual(result.pvalue, overall, places=10)
        self.assertTrue(result.metadata["exact"])
        self.assertEqual(result.metadata["seed"], 7)
        self.assertEqual(result.metadata["n_pairs"], 3)
        self.assertEqual(len(result.metadata["pairs"]), 3)
        self.assertEqual(result.metadata["pairs"][0]["baseline_signal_id"], "s1-rest")
        self.assertEqual(result.metadata["pairs"][0]["target_signal_id"], "s1-task")
        self.assertEqual(result.metadata["unit"], "uV^2")
        self.assertIn("one sign per subject", result.metadata["sign_flip_assumption"])

    def test_aux_channels_are_excluded_from_band_mean(self):
        ctx, bundle, _ = self._exact_bundle()
        for signal_id, spectral in list(bundle.items()):
            spectral.ch_names = ["C3", "A2-A1"]
            spectral.band_power["alpha"] = np.asarray([spectral.band_power["alpha"][0], 1e9])
            spectral.band_power["beta"] = np.asarray([spectral.band_power["beta"][0], 1e9])
        result = MaxTPaired().run(
            ctx,
            {"bundle": bundle},
            {"contrast": ["rest", "task"], "bands": ["alpha", "beta"]},
        ).outputs["stats"]
        self.assertEqual(result.metadata["aux_channels_excluded"], ["A1-A2", "A2-A1"])

    def test_extended_zero_sd_patterns_keep_complete_exact_denominator(self):
        # Band alpha has the +1,+1,-1 pattern; sign (-1,-1,+1) makes it a
        # non-zero constant, so its extended |t| is +inf, not a dropped row.
        targets = {
            "s1": {"rest": 10.0, "task": {"alpha": 11.0, "beta": 7.0}},
            "s2": {"rest": 10.0, "task": {"alpha": 11.0, "beta": 7.0}},
            "s3": {"rest": 10.0, "task": {"alpha": 9.0, "beta": 8.0}},
        }
        records: list[SignalRecord] = []
        bundle: dict[str, SpectralResult] = {}
        differences: list[list[float]] = []
        for subject, row in targets.items():
            rest_id = f"{subject}-rest"
            task_id = f"{subject}-task"
            records.extend([_record(rest_id, subject, "rest"), _record(task_id, subject, "task")])
            bundle[rest_id] = _spectral(rest_id, {"alpha": 10.0, "beta": 10.0})
            bundle[task_id] = _spectral(task_id, row["task"])
            differences.append([row["task"]["alpha"] - 10.0, row["task"]["beta"] - 10.0])
        result = MaxTPaired().run(
            _ctx(records),
            {"bundle": bundle},
            {"contrast": ["rest", "task"], "bands": ["alpha", "beta"]},
        ).outputs["stats"]
        raw, adjusted, observed, overall = _extended_reference(differences)
        rows = {row["feature"]: row for row in result.per_feature}
        self.assertEqual(result.metadata["n_sign_patterns"], 8)
        self.assertEqual(result.metadata["n_invalid_sign_patterns"], 0)
        self.assertTrue(result.metadata["denominator_complete"])
        self.assertGreater(result.metadata["null_extreme_inf_count"], 0)
        self.assertIn("|t|=+inf", result.metadata["null_extended_rule"])
        for index, band in enumerate(["alpha", "beta"]):
            self.assertAlmostEqual(abs(rows[band]["t"]), observed[index], places=10)
            self.assertAlmostEqual(rows[band]["p"], raw[index], places=10)
            self.assertAlmostEqual(rows[band]["p_corrected"], adjusted[index], places=10)
            self.assertTrue(math.isfinite(rows[band]["p"]))
            self.assertTrue(math.isfinite(rows[band]["p_corrected"]))
        self.assertAlmostEqual(rows["beta"]["p"], 0.25)
        self.assertAlmostEqual(rows["beta"]["p_corrected"], 0.5)
        self.assertTrue(math.isfinite(result.statistic))
        self.assertTrue(math.isfinite(result.effect_size))
        json.dumps(result.summary(), allow_nan=False)

    def test_nonfinite_extended_t_fails_without_dropping_patterns(self):
        zero = _extended_abs_t(np.zeros((2, 2, 2), dtype=np.float64), 2)
        self.assertTrue(np.all(zero == 0.0))
        with self.assertRaises(SkipStep):
            _extended_abs_t(
                np.asarray(
                    [
                        [[1e308, -1e308], [1e308, -1e308]],
                        [[1e308, -1e308], [1e308, -1e308]],
                    ],
                    dtype=np.float64,
                ),
                2,
            )

    def test_monte_carlo_is_seeded_and_add_one(self):
        records = []
        bundle: dict[str, SpectralResult] = {}
        for index in range(13):
            subject = f"s{index:02d}"
            for task, offset in (("rest", 10.0), ("task", 10.0 + 0.5 * index + (index % 3))):
                signal_id = f"{subject}-{task}"
                records.append(_record(signal_id, subject, task))
                bundle[signal_id] = _spectral(signal_id, {"alpha": offset})
        ctx = _ctx(records, seed=123)
        params = {"contrast": ["rest", "task"], "bands": ["alpha"], "n_permutations": 5000}
        first = MaxTPaired().run(ctx, {"bundle": bundle}, params).outputs["stats"]
        second = MaxTPaired().run(ctx, {"bundle": bundle}, params).outputs["stats"]
        self.assertFalse(first.metadata["exact"])
        self.assertEqual(first.metadata["seed"], 123)
        self.assertTrue(first.metadata["add_one_correction"])
        self.assertEqual(first.metadata["n_sign_patterns"], 5000)
        self.assertGreaterEqual(first.pvalue, 0.0)
        self.assertLessEqual(first.pvalue, 1.0)
        self.assertEqual(first.pvalue, second.pvalue)

    def test_rejects_missing_duplicate_unit_nonfinite_and_constant(self):
        ctx, bundle, _ = self._exact_bundle()
        params = {"contrast": ["rest", "task"], "bands": ["alpha", "beta"]}

        missing = dict(bundle)
        missing.pop("s1-task")
        with self.assertRaises(SkipStep):
            MaxTPaired().run(ctx, {"bundle": missing}, params)

        duplicate = dict(bundle)
        duplicate["duplicate"] = _spectral("s1-task", {"alpha": 1.0, "beta": 1.0})
        with self.assertRaises(SkipStep):
            MaxTPaired().run(ctx, {"bundle": duplicate}, params)

        mismatch = dict(bundle)
        mismatch["s1-task"] = _spectral("s1-task", {"alpha": 12.0, "beta": 11.0}, units="mV")
        with self.assertRaises(SkipStep):
            MaxTPaired().run(ctx, {"bundle": mismatch}, params)

        nonfinite = dict(bundle)
        nonfinite["s1-task"] = _spectral("s1-task", {"alpha": float("nan"), "beta": 11.0})
        with self.assertRaises(SkipStep):
            MaxTPaired().run(ctx, {"bundle": nonfinite}, params)

        constant_bundle: dict[str, SpectralResult] = {}
        constant_records = []
        for subject in ("s1", "s2", "s3"):
            for task in ("rest", "task"):
                signal_id = f"{subject}-{task}"
                constant_records.append(_record(signal_id, subject, task))
                constant_bundle[signal_id] = _spectral(signal_id, {"alpha": 10.0, "beta": 10.0})
        with self.assertRaises(SkipStep):
            MaxTPaired().run(
                _ctx(constant_records),
                {"bundle": constant_bundle},
                params,
            )

    def test_channel_or_window_cannot_stand_in_for_a_person(self):
        record = _record("only-signal", "s1", "rest")
        bundle = {"only-signal": _spectral("only-signal", {"alpha": 1.0}, ch_names=["C3", "C4", "P3", "P4"])}
        with self.assertRaises(SkipStep):
            MaxTPaired().run(
                _ctx([record]),
                {"bundle": bundle},
                {"contrast": ["rest", "task"], "bands": ["alpha"]},
            )


if __name__ == "__main__":
    unittest.main()
