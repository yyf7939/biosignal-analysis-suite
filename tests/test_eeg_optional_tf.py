"""Focused tests for optional EEG ITPC and DPSS multitaper capabilities."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import signal as sps
from scipy.signal import periodogram, windows

from biosig.capabilities.eeg_optional_tf import ITPCMorlet, MultitaperDPSS
from biosig.contracts import Epochs, Signal, SkipStep, jsonable
from tests._temp import workspace_temp_dir


def _ctx(seed: int = 1234):
    return SimpleNamespace(seed=seed, run_id="synthetic", metadata={})


def _epochs(
    phases: dict[str, np.ndarray | list[float]],
    *,
    freq: float = 10.0,
    sfreq: float = 200.0,
    seconds: float = 2.0,
    channels: tuple[str, ...] = ("Cz", "Pz"),
    amplitudes: dict[str, np.ndarray | list[float]] | None = None,
    units: str = "uV",
    metadata: dict | None = None,
    labels: bool = True,
) -> Epochs:
    times = np.arange(int(round(seconds * sfreq)), dtype=float) / sfreq
    rows: list[np.ndarray] = []
    trial_labels: list[str] = []
    for condition, condition_phases in phases.items():
        condition_amplitudes = (
            np.asarray(amplitudes[condition], dtype=float)
            if amplitudes and condition in amplitudes
            else np.ones(len(condition_phases), dtype=float)
        )
        if len(condition_amplitudes) != len(condition_phases):
            raise ValueError("amplitude/phase length mismatch")
        for phase, amplitude in zip(condition_phases, condition_amplitudes):
            wave = float(amplitude) * np.cos(2.0 * np.pi * freq * times + float(phase))
            rows.append(np.vstack([wave for _ in channels]))
            trial_labels.append(condition)
    meta = {
        "tmin": 0.0,
        "tmax": float(times[-1]),
        "sfreq": float(sfreq),
        "units": units,
    }
    if metadata:
        meta.update(metadata)
    return Epochs(
        data=np.stack(rows, axis=0),
        times=times,
        sfreq=sfreq,
        ch_names=list(channels),
        labels=np.asarray(trial_labels, dtype=str) if labels else None,
        modality="EEG",
        metadata=meta,
    )


def _itpc(epochs: Epochs, params: dict, seed: int = 1234) -> dict:
    return ITPCMorlet().run(_ctx(seed), {"epochs": epochs}, params).outputs["report"]


def _signal(data: np.ndarray, *, sfreq: float = 128.0, units: str = "uV") -> Signal:
    array = np.asarray(data, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    return Signal(
        data=array,
        sfreq=sfreq,
        ch_names=[f"ch{i}" for i in range(array.shape[0])],
        units=units,
        modality="EEG",
        signal_id="synthetic",
    )


def _multitaper(signal: Signal, params: dict) -> object:
    return MultitaperDPSS().run(_ctx(), {"signal": signal}, params).outputs["spectral"]


class OptionalTfContractTests(unittest.TestCase):
    def test_ports_and_names(self):
        self.assertEqual(ITPCMorlet.spec.name, "tf.itpc")
        self.assertEqual(ITPCMorlet.spec.output_ports["report"].kind, "bundle")
        self.assertEqual(ITPCMorlet.spec.input_ports["epochs"].kind, "epochs")
        self.assertEqual(MultitaperDPSS.spec.name, "tf.multitaper")
        self.assertEqual(MultitaperDPSS.spec.output_ports["spectral"].kind, "spectral")
        self.assertEqual(MultitaperDPSS.spec.input_ports["signal"].kind, "signal")


class ITPCTests(unittest.TestCase):
    def test_locked_phases_reach_unity(self):
        epochs = _epochs({"left": np.zeros(8), "right": np.full(8, 0.7)})
        report = _itpc(epochs, {"freqs_hz": [10.0], "n_resamples": 4})
        self.assertEqual(report["method"], "itpc_morlet")
        self.assertEqual(report["channel_names"], ["Cz", "Pz"])
        self.assertEqual(report["n_conditions"], 2)
        self.assertEqual(report["n_freqs"], 1)
        for condition in ("left", "right"):
            itpc = np.asarray(report["condition_results"][condition]["itpc"])
            self.assertGreater(float(np.nanmedian(itpc)), 0.999)
            self.assertLessEqual(float(np.nanmax(itpc)), 1.0 + 1e-9)

    def test_default_cycles_and_resamples_are_persisted(self):
        epochs = _epochs({"left": np.zeros(4), "right": np.zeros(4)})
        report = _itpc(epochs, {"freqs_hz": [10.0]})
        self.assertEqual(report["n_cycles"], 5.0)
        self.assertEqual(report["n_resamples"], 100)
        self.assertEqual(report["sampling"]["n_resamples"], 100)

    def test_random_phases_are_low(self):
        rng = np.random.default_rng(9)
        phases = {
            "left": rng.uniform(0.0, 2.0 * np.pi, size=80),
            "right": rng.uniform(0.0, 2.0 * np.pi, size=80),
        }
        report = _itpc(
            _epochs(phases),
            {"freqs_hz": [10.0], "n_resamples": 20},
        )
        values = [
            np.asarray(report["condition_results"][name]["itpc"])
            for name in ("left", "right")
        ]
        self.assertLess(float(np.nanmedian(np.concatenate([v.ravel() for v in values]))), 0.3)

    def test_imbalanced_trials_are_balanced_and_reported(self):
        epochs = _epochs({"left": np.zeros(13), "right": np.zeros(7)})
        report = _itpc(
            epochs,
            {"freqs_hz": [10.0], "n_resamples": 5},
        )
        left = report["condition_results"]["left"]
        right = report["condition_results"]["right"]
        self.assertEqual(left["n_trials_total"], 13)
        self.assertEqual(right["n_trials_total"], 7)
        self.assertEqual(left["n_trials_sampled"], 7)
        self.assertEqual(right["n_trials_sampled"], 7)
        self.assertEqual(report["n_trials_sampled"], 7)
        self.assertEqual(report["sampling"]["scheme"], "balanced_subsampling_without_replacement")
        self.assertEqual(report["sampling"]["n_trials_sampled"], 7)
        self.assertTrue(report["sampling"]["independent_condition_streams"])
        self.assertEqual(report["sampling"]["seed"], 1234)

    def test_fixed_window_and_missing_labels_are_rejected(self):
        base = _epochs({"left": np.zeros(4), "right": np.zeros(4)})
        fixed = Epochs(
            data=base.data,
            times=base.times,
            sfreq=base.sfreq,
            ch_names=base.ch_names,
            labels=None,
            metadata={"window_s": 1.0, "sfreq": base.sfreq},
        )
        with self.assertRaises(SkipStep):
            _itpc(fixed, {"freqs_hz": [10.0]})

        mislabelled_fixed = Epochs(
            data=base.data,
            times=base.times,
            sfreq=base.sfreq,
            ch_names=base.ch_names,
            labels=base.labels,
            metadata={"window_s": 1.0, "sfreq": base.sfreq},
        )
        with self.assertRaises(SkipStep):
            _itpc(mislabelled_fixed, {"freqs_hz": [10.0]})

    def test_single_condition_is_descriptive_and_insufficient_trials_are_rejected(self):
        one = _epochs({"left": np.zeros(6)})
        single = _itpc(one, {"freqs_hz": [10.0], "n_resamples": 3})
        self.assertEqual(single["condition_order"], ["left"])
        self.assertEqual(single["n_trials_sampled"], 6)
        self.assertGreater(
            float(np.nanmedian(np.asarray(single["condition_results"]["left"]["itpc"]))),
            0.999,
        )
        self.assertIn("left", single["condition_results"])

        unbalanced = _epochs({"left": np.zeros(6), "right": np.zeros(1)})
        with self.assertRaises(SkipStep):
            _itpc(unbalanced, {"freqs_hz": [10.0]})

    def test_invalid_frequencies_and_parameters(self):
        epochs = _epochs({"left": np.zeros(4), "right": np.zeros(4)})
        invalid = [
            {},
            {"freqs_hz": []},
            {"freqs_hz": [0.0]},
            {"freqs_hz": [-10.0]},
            {"freqs_hz": [np.nan]},
            {"freqs_hz": [10.0, 10.0]},
            {"freqs_hz": [20.0, 10.0]},
            {"freqs_hz": [100.0]},
            {"freqs_hz": [10.0], "n_cycles": 0.0},
            {"freqs_hz": [10.0], "n_cycles": np.nan},
            {"freqs_hz": [10.0], "n_cycles": "five"},
            {"freqs_hz": [10.0], "n_resamples": 0},
            {"freqs_hz": [10.0], "n_resamples": 1.5},
        ]
        for params in invalid:
            with self.subTest(params=params):
                with self.assertRaises(ValueError):
                    _itpc(epochs, params)

    def test_edge_mask_and_full_epoch_erp(self):
        epochs = _epochs({"left": np.zeros(6), "right": np.zeros(6)})
        report = _itpc(
            epochs,
            {"freqs_hz": [10.0, 30.0], "n_resamples": 3},
        )
        edge = np.asarray(report["edge_mask"])
        times = np.asarray(report["times_s"])
        self.assertEqual(edge.shape, (2, times.size))
        self.assertEqual(edge.dtype, np.dtype(bool))
        self.assertTrue(edge.any(axis=1).all())
        self.assertFalse(np.array_equal(edge[0], edge[1]))

        for condition in ("left", "right"):
            result = report["condition_results"][condition]
            itpc = np.asarray(result["itpc"])
            power = np.asarray(result["power"])
            erp = np.asarray(result["erp"])
            self.assertEqual(itpc.shape, (2, 2, times.size))
            self.assertEqual(power.shape, (2, 2, times.size))
            self.assertEqual(erp.shape, (2, times.size))
            self.assertTrue(np.isfinite(erp).all())
            for index in range(2):
                self.assertTrue(np.isnan(itpc[:, index, ~edge[index]]).all())
                self.assertTrue(np.isnan(power[:, index, ~edge[index]]).all())

    def test_low_frequency_without_edge_samples_is_nan_with_warning(self):
        epochs = _epochs({"left": np.zeros(4), "right": np.zeros(4)}, seconds=1.0)
        report = _itpc(
            epochs,
            {"freqs_hz": [0.5, 10.0], "n_resamples": 2},
        )
        edge = np.asarray(report["edge_mask"])
        self.assertFalse(edge[0].any())
        self.assertTrue(edge[1].any())
        for condition in ("left", "right"):
            result = report["condition_results"][condition]
            self.assertTrue(np.isnan(np.asarray(result["itpc"])[:, 0, :]).all())
            self.assertTrue(np.allclose(np.asarray(result["phase_counts"])[:, 0, :], 0.0))
        self.assertTrue(any("no retained time samples" in warning for warning in report["warnings"]))

        only_low = _epochs({"left": np.zeros(4), "right": np.zeros(4)}, seconds=1.0)
        with self.assertRaises(SkipStep):
            _itpc(only_low, {"freqs_hz": [0.5]})

    def test_zero_amplitude_is_excluded_from_phase_denominator(self):
        amplitudes = {"left": [1.0] * 10 + [0.0] * 10, "right": [1.0] * 20}
        epochs = _epochs(
            {"left": np.zeros(20), "right": np.zeros(20)},
            amplitudes=amplitudes,
        )
        report = _itpc(
            epochs,
            {"freqs_hz": [10.0], "n_resamples": 3},
        )
        left = report["condition_results"]["left"]
        right = report["condition_results"]["right"]
        edge = np.asarray(report["edge_mask"])[0]
        self.assertAlmostEqual(left["zero_amplitude_fraction"], 0.5, places=6)
        self.assertAlmostEqual(right["zero_amplitude_fraction"], 0.0, places=6)
        self.assertTrue(
            np.allclose(np.asarray(left["phase_counts"])[:, 0, :][:, edge], 10.0)
        )
        self.assertTrue(
            np.allclose(np.asarray(right["phase_counts"])[:, 0, :][:, edge], 20.0)
        )
        self.assertGreater(float(np.nanmedian(np.asarray(left["itpc"]))), 0.999)

        pure_zero = _epochs(
            {"left": np.zeros(10), "right": np.zeros(10)},
            amplitudes={"left": [0.0] * 10, "right": [1.0] * 10},
        )
        zero_report = _itpc(
            pure_zero,
            {"freqs_hz": [10.0], "n_resamples": 2},
        )
        zero_result = zero_report["condition_results"]["left"]
        self.assertTrue(np.isnan(np.asarray(zero_result["itpc"])).all())
        self.assertTrue(np.allclose(np.asarray(zero_result["phase_counts"]), 0.0))
        zero_edge = np.asarray(zero_report["edge_mask"])[0]
        self.assertTrue(
            np.allclose(np.asarray(zero_result["power"])[:, :, zero_edge], 0.0)
        )
        self.assertAlmostEqual(zero_result["zero_amplitude_fraction"], 1.0, places=6)

    def test_reproducible_seed_and_no_p_values(self):
        rng = np.random.default_rng(3)
        epochs = _epochs(
            {
                "left": rng.uniform(0.0, 2.0 * np.pi, size=9),
                "right": np.zeros(7),
            }
        )
        params = {"freqs_hz": [10.0, 20.0], "n_resamples": 5}
        first = _itpc(epochs, params, seed=77)
        second = _itpc(epochs, params, seed=77)
        for condition in ("left", "right"):
            for key in ("itpc", "erp", "power"):
                np.testing.assert_allclose(
                    np.asarray(first["condition_results"][condition][key]),
                    np.asarray(second["condition_results"][condition][key]),
                    equal_nan=True,
                )

        def keys(payload):
            if isinstance(payload, dict):
                for key, value in payload.items():
                    yield str(key).lower()
                    yield from keys(value)
            elif isinstance(payload, (list, tuple)):
                for value in payload:
                    yield from keys(value)

        self.assertTrue(first["no_p_values"])
        self.assertFalse(
            any(key in {"p", "p_value", "pvalues", "p_values"} for key in keys(first))
        )
        self.assertEqual(first["units"], "uV")
        self.assertEqual(first["units_source"], "epochs.metadata.units")
        self.assertEqual(first["metric_units"]["itpc"], "unitless (0-1)")
        self.assertEqual(first["metric_units"]["power"], "uV^2")
        self.assertEqual(first["thresholds"]["edge_sigma"], 3.0)
        self.assertEqual(first["thresholds"]["phase_min_abs_coefficient"], 0.0)
        self.assertTrue(first["checks"]["event_labels_present"])
        self.assertEqual(first["checks"]["n_trials_sampled"], 7)
        self.assertFalse(first["condition_results"]["left"]["power_is_baseline_corrected"])
        self.assertIn(
            "same sampled trial indices",
            first["condition_results"]["left"]["metric_basis"]["trials"],
        )

    def test_report_is_pure_dict_and_jsonable_in_isolated_directory(self):
        epochs = _epochs({"left": np.zeros(4), "right": np.zeros(4)})
        report = _itpc(
            epochs,
            {"freqs_hz": [10.0], "n_resamples": 2},
        )
        self.assertIsInstance(report, dict)
        self.assertIsInstance(report["condition_results"], dict)
        with workspace_temp_dir("optional-tf-") as folder:
            target = Path(folder) / "itpc.json"
            target.write_text(
                json.dumps(jsonable(report), ensure_ascii=False),
                encoding="utf-8",
            )
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["method"], "itpc_morlet")
            self.assertTrue(payload["no_p_values"])

    def test_metadata_sfreq_mismatch_and_nonmonotonic_times_are_rejected(self):
        epochs = _epochs({"left": np.zeros(4), "right": np.zeros(4)})
        mismatched = Epochs(
            data=epochs.data,
            times=epochs.times,
            sfreq=epochs.sfreq,
            ch_names=epochs.ch_names,
            labels=epochs.labels,
            metadata={**epochs.metadata, "sfreq": epochs.sfreq + 1.0},
        )
        with self.assertRaises(SkipStep):
            _itpc(mismatched, {"freqs_hz": [10.0]})

        bad_times = np.array(epochs.times, copy=True)
        bad_times[1] = bad_times[0]
        nonmonotonic = Epochs(
            data=epochs.data,
            times=bad_times,
            sfreq=epochs.sfreq,
            ch_names=epochs.ch_names,
            labels=epochs.labels,
            metadata=epochs.metadata,
        )
        with self.assertRaises(SkipStep):
            _itpc(nonmonotonic, {"freqs_hz": [10.0]})


class MultitaperTests(unittest.TestCase):
    def test_matches_scipy_periodogram_for_even_and_odd_lengths(self):
        rng = np.random.default_rng(12)
        for length in (256, 257):
            with self.subTest(nperseg=length):
                data = rng.normal(size=(2, length))
                result = _multitaper(
                    _signal(data, sfreq=128.0),
                    {"nw": 3.0, "k": 5, "nperseg": length},
                )
                tapers = windows.dpss(length, 3.0, Kmax=5, sym=False, norm=2)
                expected = np.mean(
                    [
                        periodogram(
                            data,
                            fs=128.0,
                            window=taper,
                            detrend=False,
                            scaling="density",
                            return_onesided=True,
                            axis=1,
                        )[1]
                        for taper in tapers
                    ],
                    axis=0,
                )
                np.testing.assert_allclose(result.psd, expected, rtol=1e-12, atol=1e-15)
                np.testing.assert_allclose(
                    result.freqs,
                    np.fft.rfftfreq(length, d=1.0 / 128.0),
                )

    def test_known_frequency_and_parseval(self):
        sfreq = 128.0
        for length in (256, 257):
            with self.subTest(nperseg=length):
                bin_index = 32
                frequency = bin_index * sfreq / length
                times = np.arange(length) / sfreq
                data = np.cos(2.0 * np.pi * frequency * times)[None, :]
                result = _multitaper(
                    _signal(data, sfreq=sfreq),
                    {"nw": 3.0, "k": 5, "nperseg": length},
                )
                self.assertEqual(float(result.freqs[bin_index]), frequency)
                self.assertEqual(int(np.argmax(result.psd[0])), bin_index)
                tapers = windows.dpss(length, 3.0, Kmax=5, sym=False, norm=2)
                expected = float(
                    np.mean(
                        [
                            np.sum((data[0] * taper) ** 2) / np.sum(taper**2)
                            for taper in tapers
                        ]
                    )
                )
                integrated = float(np.sum(result.psd[0]) * (sfreq / length))
                self.assertAlmostEqual(integrated, expected, places=10)

    def test_integrated_psd_equals_average_tapered_energy_across_segments(self):
        rng = np.random.default_rng(14)
        sfreq = 128.0
        nperseg = 256
        n_samples = 1024
        data = rng.normal(size=(2, n_samples))
        result = _multitaper(
            _signal(data, sfreq=sfreq),
            {"nw": 3.0, "k": 5, "nperseg": nperseg},
        )
        tapers = windows.dpss(nperseg, 3.0, Kmax=5, sym=False, norm=2)
        segments = data.reshape(2, n_samples // nperseg, nperseg)
        energy = np.mean(
            [
                [
                    np.sum((segment * taper) ** 2) / np.sum(taper**2)
                    for segment in channel
                ]
                for channel in segments
                for taper in tapers
            ]
        )
        integrated = float(np.sum(result.psd) * (sfreq / nperseg) / data.shape[0])
        self.assertAlmostEqual(integrated, float(energy), places=10)

    def test_default_nperseg_segments_and_metadata(self):
        rng = np.random.default_rng(0)
        result = _multitaper(
            _signal(rng.normal(size=(1, 3000)), sfreq=100.0, units="uV"),
            {"nw": 3.0, "k": 5},
        )
        self.assertEqual(result.metadata["nperseg"], 1024)
        self.assertEqual(result.metadata["window_length"], 1024)
        self.assertEqual(result.metadata["n_segments"], 2)
        self.assertEqual(result.metadata["n_samples_used"], 2048)
        self.assertEqual(result.metadata["dropped_samples"], 952)
        self.assertEqual(result.metadata["sfreq"], 100.0)
        self.assertEqual(result.metadata["nw"], 3.0)
        self.assertEqual(result.metadata["k"], 5)
        self.assertEqual(result.metadata["units"], "uV")
        self.assertEqual(result.metadata["psd_units"], "uV^2/Hz")
        self.assertEqual(result.metadata["taper_weights"], "equal")
        self.assertEqual(result.metadata["onesided"], True)
        self.assertEqual(result.metadata["onesided_doubling"], "dc_and_nyquist_not_doubled")
        self.assertEqual(result.metadata["detrend"], False)
        self.assertEqual(result.metadata["n_fft"], 1024)
        self.assertEqual(result.metadata["parseval_quantity"], "tapered_mean_square")
        self.assertEqual(result.metadata["freq_range"], [0.0, 50.0])
        self.assertTrue(result.band_power)
        self.assertIn("alpha", result.band_power)

    def test_band_power_matches_psd_integration(self):
        rng = np.random.default_rng(4)
        result = _multitaper(
            _signal(rng.normal(size=(2, 512)), sfreq=128.0),
            {"nw": 3.0, "k": 5, "nperseg": 256},
        )
        freqs = np.asarray(result.freqs)
        psd = np.asarray(result.psd)
        self.assertEqual(set(result.band_power), {"delta", "theta", "alpha", "beta", "gamma"})
        for name, (low, high) in {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 45.0),
        }.items():
            mask = (freqs >= low) & (freqs < high)
            expected = np.trapezoid(psd[:, mask], freqs[mask], axis=-1)
            np.testing.assert_allclose(result.band_power[name], expected, rtol=1e-12)

    def test_short_or_invalid_requests_skip(self):
        rng = np.random.default_rng(1)
        cases = [
            (_signal(rng.normal(size=(1, 20))), {"nw": 3.0, "k": 5, "nperseg": 32}),
            (_signal(rng.normal(size=(1, 20))), {"nw": 3.0, "k": 5, "nperseg": 6}),
            (_signal(rng.normal(size=(1, 32))), {"nw": 0.5, "k": 1}),
            (_signal(rng.normal(size=(1, 32))), {"nw": 3.0, "k": 6}),
            (_signal(rng.normal(size=(1, 32))), {"nw": 3.0, "k": 0}),
            (_signal(rng.normal(size=(1, 32))), {"nw": 3.0, "k": 5, "nperseg": 0}),
            (_signal(rng.normal(size=(1, 32))), {"nw": 3.0, "k": 5, "nperseg": 6.5}),
            (_signal(np.full((1, 32), np.nan)), {"nw": 3.0, "k": 5}),
            (_signal(rng.normal(size=(1, 5))), {"nw": 3.0, "k": 5}),
        ]
        for signal, params in cases:
            with self.subTest(params=params):
                with self.assertRaises(SkipStep):
                    _multitaper(signal, params)

    def test_even_and_odd_nyquist_handling(self):
        rng = np.random.default_rng(5)
        for length in (64, 65):
            with self.subTest(nperseg=length):
                result = _multitaper(
                    _signal(rng.normal(size=(1, length)), sfreq=128.0),
                    {"nw": 3.0, "k": 5, "nperseg": length},
                )
                self.assertAlmostEqual(
                    float(result.freqs[-1]),
                    (length // 2) * 128.0 / length,
                )
                self.assertEqual(result.psd.shape, (1, length // 2 + 1))
                self.assertTrue(np.isfinite(result.psd).all())
                self.assertTrue((result.psd >= 0).all())


if __name__ == "__main__":
    unittest.main()
