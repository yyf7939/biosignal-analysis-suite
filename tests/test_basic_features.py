"""Numeric and report boundaries for standalone, unlabelled baseline analysis."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biosig.capabilities.features import EEGBasic, EMGBasic, HRVFeatures
from biosig.capabilities.report import ExportReport, _results_section
from biosig.capabilities.timefreq import WelchPSD
from biosig.capabilities.viz import HRVPlot, PSDPlot
from biosig.contracts import AnalysisRequest, RunContext, Signal, SignalRecord
from tests._temp import workspace_temp_dir


def context(folder, modality):
    request = AnalysisRequest(request_id="sample", goal="基础分析",
                              signals=[SignalRecord("rec", "unused.npz", modality_hint=modality)])
    return RunContext(run_id="test", request=request, workdir=str(folder), seed=1,
                      ruleset_version="test", ruleset_hash="test", metadata={"plan": {}})


class BasicFeatureTests(unittest.TestCase):
    def test_emg_integral_and_spectrum(self):
        fs = 1024
        t = np.arange(3 * fs) / fs
        x = np.vstack([2 * np.sin(2 * np.pi * 96 * t), 3 * np.sin(2 * np.pi * 170 * t)])
        signal = Signal(x, fs, ["TA", "VL"], modality="EMG", units="mV", signal_id="rec")
        out = EMGBasic().run(None, {"signal": signal}, {}).outputs
        row = out["features"]
        self.assertEqual(row.X.shape, (1, 10))
        self.assertEqual(row.metadata["integral_units"], "mV·s")
        self.assertNotIn("fatigue_slopes", row.metadata)
        for i, (amplitude, freq) in enumerate(((2, 96), (3, 170))):
            rms, mav, iemg, mdf, mnf = row.X.reshape(2, 5)[i]
            self.assertAlmostEqual(rms, amplitude / np.sqrt(2))
            self.assertAlmostEqual(mav, np.abs(x[i]).mean())
            self.assertAlmostEqual(iemg, sum(abs(v) for v in x[i]) / fs)
            self.assertAlmostEqual(iemg, 3 * mav)
            self.assertAlmostEqual(mdf, freq)
            self.assertAlmostEqual(mnf, freq)
        spectral = out["spectral"]
        self.assertEqual(spectral.freqs[np.argmax(spectral.psd[1])], 170.)
        with workspace_temp_dir("emg-basic-") as tmp:
            ctx = context(tmp, "EMG")
            plot = PSDPlot().run(ctx, {"spectral": spectral}, {}).outputs["figure"]
            self.assertGreaterEqual(plot.metadata["display_range_hz"][1], 170.)
            report = ExportReport().run(ctx, {"bundle": out}, {"include_figures": False}).outputs["report"]
            for path in [report.markdown_path, report.html_path]:
                text = Path(path).read_text(encoding="utf8")
                for metric in ("RMS", "MAV", "iEMG", "MDF", "MNF"):
                    self.assertIn(metric, text)
                self.assertNotIn("疲劳", text)

    def test_emg_flatline_has_no_defined_frequency(self):
        signal = Signal(np.zeros((1, 1000)), 1000, ["TA"], modality="EMG")
        result = EMGBasic().run(None, {"signal": signal}, {})
        self.assertTrue(result.warnings)
        self.assertTrue(np.isnan(result.outputs["features"].X[0, -2:]).all())

    def test_mav_alone_does_not_compute_or_display_other_metrics(self):
        signal = Signal(np.array([[2., -4., 3., -1.]]), 1000, ["TA"], modality="EMG")
        with patch("biosig.capabilities.features._welch_rows", side_effect=AssertionError):
            out = EMGBasic().run(None, {"signal": signal}, {"metrics": ["mav"]}).outputs
        self.assertEqual(set(out), {"features"})
        self.assertEqual(out["features"].feature_names, ["TA_mav"])
        self.assertEqual(out["features"].X[0, 0], 2.5)
        text = "\n".join(_results_section(out))
        self.assertIn("MAV", text)
        self.assertNotIn("MNF", text)
        self.assertNotIn("RMS", text)
        self.assertNotIn("iEMG", text)
        with self.assertRaises(ValueError):
            EMGBasic().run(None, {"signal": signal}, {"metrics": ["invalid"]})

    def test_eeg_channel_power_and_relative_percent(self):
        t = np.arange(2048) / 128
        x = np.vstack([2 * np.sin(2 * np.pi * 10 * t), 3 * np.cos(2 * np.pi * 20 * t)])
        signal = Signal(x, 128, ["Fz", "Cz"], modality="EEG", signal_id="rec")
        time = EEGBasic().run(None, {"signal": signal}, {}).outputs["features"]
        np.testing.assert_allclose(time.X[0, :4], [0, np.sqrt(2), np.sqrt(2), 4], atol=1e-12)
        spec = WelchPSD().run(None, {"signal": signal}, {}).outputs["spectral"]
        self.assertAlmostEqual(spec.band_power["alpha"][0], 2.)
        rel = spec.metadata["relative_band_power"]
        self.assertEqual(len(rel), 5)
        np.testing.assert_allclose(sum(rel.values()), [1., 1.])
        np.testing.assert_allclose(rel["alpha"], [1., 0.], atol=1e-12)
        text = "\n".join(_results_section({"time": time, "psd": spec}))
        self.assertIn("主要结果：EEG 基础分析", text)
        self.assertIn("相对功率 (%)", text)
        self.assertIn("峰峰值", text)
        self.assertNotIn("疲劳", text)

    def test_r_peaks_reject_broad_secondary_waves_in_both_polarities(self):
        fs = 500
        t = np.arange(30 * fs) / fs
        beats = np.arange(.5, 29.4, .87)
        x = np.random.default_rng(9).normal(0, .015, len(t))
        for beat in beats:
            x += np.exp(-.5 * ((t - beat) / .009)**2)
            x += .31 * np.exp(-.5 * ((t - beat - .32) / .055)**2)
        for polarity in (-1, 1):
            signal = Signal(polarity*x[None, :], fs, ["II"], modality="ECG", signal_id="rec")
            result = HRVFeatures().run(None, {"signal": signal}, {"basic": True})
            meta = result.outputs["features"].metadata
            np.testing.assert_allclose(meta["r_peaks_s"], beats, atol=.01)
            self.assertEqual(meta["ectopic_removed"], 0)
            self.assertAlmostEqual(result.metrics["mean_hr_bpm"], 60/.87, delta=.1)

    def _hrv(self, intervals):
        peaks = np.cumsum([200] + list(intervals))
        signal = Signal(np.zeros((1, peaks[-1] + 300)), 1000, ["II"], modality="ECG", signal_id="rec")
        with patch("biosig.capabilities.features._detect_r_peaks", return_value=peaks):
            return HRVFeatures().run(None, {"signal": signal}, {"basic": True, "remove_ectopic": False})

    def test_ecg_spectral_and_no_nonlinear(self):
        out = self._hrv([800, 880, 900, 910, 921, 990, 933, 860, 820, 870] * 12)
        features = out.outputs["features"]
        row = dict(zip(features.feature_names, features.X[0]))
        self.assertGreater(row["hf_power_ms2"], 0)
        self.assertAlmostEqual(row["lf_hf_ratio"], row["lf_power_ms2"] / row["hf_power_ms2"])
        self.assertFalse(any(k.startswith(("sd1", "sd2")) for k in row))

    def test_heart_only_skips_variability_and_power(self):
        signal = Signal(np.zeros((1, 6000)), 1000, ["II"], modality="ECG", signal_id="rec")
        with patch("biosig.capabilities.features._detect_r_peaks", return_value=np.arange(500, 6000, 800)), \
             patch("biosig.capabilities.features._hrv_metrics", side_effect=AssertionError):
            out = HRVFeatures().run(None, {"signal": signal}, {"basic": True, "heart_only": True})
        row = out.outputs["features"]
        self.assertEqual(row.feature_names, ["mean_nn_ms", "mean_hr_bpm"])
        np.testing.assert_allclose(row.X, [[800, 75]])
        self.assertNotIn("psd_freqs", row.metadata)
        self.assertNotIn("HRV", "\n".join(_results_section(out.outputs)))

    def test_short_ecg_keeps_time_domain_without_fictitious_spectrum(self):
        rr = np.array([850, 920, 940, 889])
        out = self._hrv(rr)
        features = out.outputs["features"]
        row = dict(zip(features.feature_names, features.X[0]))
        self.assertAlmostEqual(row["mean_hr_bpm"], 60000 / np.mean(rr))
        self.assertAlmostEqual(row["rmssd_ms"], np.sqrt((np.diff(rr)**2).mean()))
        self.assertNotIn("lf_power_ms2", row)
        self.assertNotIn("lf_hf_ratio", row)
        self.assertEqual(features.metadata["psd_freqs"], [])
        text = "\n".join(_results_section(out.outputs))
        self.assertIn("未计算频域 HRV", text)
        self.assertNotIn("表 | ECG 频域", text)
        with workspace_temp_dir("short-hrv-") as tmp:
            ctx = context(tmp, "ECG")
            plot = HRVPlot().run(ctx, out.outputs, {}).outputs["figure"]
            self.assertNotIn("功率谱", plot.caption)
            self.assertNotIn("PSD", Path(plot.metadata["svg"]).read_text(encoding="utf-8"))
