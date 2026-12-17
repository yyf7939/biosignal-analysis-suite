"""Small representative tests for the independent P1.5 verification suite.

These tests deliberately use only synthetic fixtures and pinned summaries.
They never read subject-level files under ``runs/``; the full evidence run is
the separate ``python -m verification`` command.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from verification import representative
from verification.checks import Recorder
from verification.common import ROOT
from verification.eegmat import band_mean, group_stats
from verification.emg import window_slopes
from verification.eye_state import clean_spikes, window_records
from verification.hrv import hrv_metrics, kubios_correct, parse_mit_bih_annotations


class EEGMATReferenceTests(unittest.TestCase):
    def test_channel_mean_excludes_ear_reference(self):
        values = [1.0, 3.0, 999.0]
        self.assertAlmostEqual(band_mean(values, ["Cz", "Pz", "A2-A1"]), 2.0)

    def test_group_statistics_use_sample_sd(self):
        stats = group_stats([1.0, 2.0, 3.0])
        self.assertEqual(stats["n_pairs"], 3)
        self.assertAlmostEqual(stats["mean"], 2.0)
        self.assertAlmostEqual(stats["sd"], 1.0)


class EyeStateReferenceTests(unittest.TestCase):
    def _data(self) -> tuple[np.ndarray, list[str]]:
        rng = np.random.default_rng(3)
        data = rng.normal(scale=2.0, size=(512, 14))
        time = np.arange(512) / 128.0
        data[:, 6] += 4.0 * np.sin(2.0 * np.pi * 10.0 * time)
        data[:, 7] += 4.0 * np.sin(2.0 * np.pi * 10.0 * time)
        names = [f"C{index}" for index in range(14)]
        names[6], names[7] = "O1", "O2"
        return data, names

    def test_spike_is_interpolated_and_windowed(self):
        data, names = self._data()
        data[100, 0] = 5000.0
        cleaned, bad = clean_spikes(data, threshold=1000.0)
        self.assertEqual(bad.tolist(), [100])
        self.assertLess(abs(cleaned[100, 0]), 1000.0)
        records = window_records(cleaned, np.zeros(512, dtype=int), np.isin(np.arange(512), bad), names)
        self.assertEqual(len(records), 2)
        self.assertTrue(records[0]["anomaly"])
        self.assertFalse(records[1]["anomaly"])
        self.assertTrue(np.isfinite(records[0]["alpha_power_au2"]))
        self.assertEqual((records[0]["start_sample"], records[0]["end_sample"]), (0, 255))
        self.assertEqual((records[1]["start_sample"], records[1]["end_sample"]), (256, 511))


class HRVReferenceTests(unittest.TestCase):
    def test_time_domain_metrics_have_expected_values(self):
        rr = np.asarray([800.0, 810.0, 790.0, 805.0, 795.0])
        peaks = np.concatenate([[0.0], np.cumsum(rr) / 1000.0])
        metrics = hrv_metrics(rr, peaks)
        self.assertAlmostEqual(metrics["mean_nn_ms"], 800.0)
        self.assertAlmostEqual(metrics["sdnn_ms"], float(np.std(rr, ddof=1)))
        self.assertAlmostEqual(metrics["rmssd_ms"], float(np.sqrt(np.mean(np.diff(rr) ** 2))))
        self.assertEqual(metrics["pnn50"], 0.0)

    def test_local_median_correction_replaces_without_dropping(self):
        rr = np.asarray([800.0, 810.0, 790.0, 2000.0, 805.0])
        corrected, replaced = kubios_correct(rr, min_rr=300.0, max_rr=2000.0)
        self.assertGreaterEqual(replaced, 1)
        self.assertEqual(len(corrected), len(rr))
        self.assertTrue(np.all(corrected <= 2000.0))

    def test_minimal_annotation_stream(self):
        payload = bytearray()
        for interval in (10, 20):
            word = (1 << 10) | interval
            payload.extend([word & 0xFF, (word >> 8) & 0xFF])
        payload.extend([0, 0])
        annotations = parse_mit_bih_annotations(bytes(payload))
        self.assertEqual(annotations, [(10, 1), (30, 1)])


class EMGReferenceTests(unittest.TestCase):
    def test_declining_frequency_has_negative_slope(self):
        fs = 1000.0
        time = np.arange(4000) / fs
        instantaneous = 120.0 - (70.0 / 4.0) * time
        phase = 2.0 * np.pi * np.cumsum(instantaneous) / fs
        data = np.vstack([np.sin(phase), np.sin(phase)])
        result = window_slopes(data, fs, window_s=1.0, overlap=0.5, band=(20.0, 450.0), ch_names=["A", "B"])
        self.assertEqual(result["n_windows"], 7)
        self.assertTrue(all(item["slope_hz_per_s"] < 0 for item in result["slopes"].values()))


class RepresentativeLevel3Tests(unittest.TestCase):
    def test_all_four_small_cases_pass(self):
        recorder = Recorder()
        representative.run(recorder)
        self.assertEqual([check.status for check in recorder.checks], ["pass", "pass", "pass", "pass"])


class VerificationPolicyTests(unittest.TestCase):
    def test_catalog_has_provenance_for_all_domains(self):
        catalog = json.loads((ROOT / "verification" / "datasets.json").read_text(encoding="utf-8"))
        self.assertEqual(set(catalog["datasets"]), {"eegmat", "eye_state", "mitdb", "emg_real"})
        for name, descriptor in catalog["datasets"].items():
            with self.subTest(dataset=name):
                for field in ("title", "source", "version", "license", "url"):
                    self.assertTrue(descriptor.get(field), field)

    def test_expected_values_have_explicit_tolerances(self):
        for name in ("eegmat", "eye_state", "mitdb", "emg_real"):
            expected = json.loads((ROOT / "verification" / "expected" / f"{name}.json").read_text(encoding="utf-8"))
            with self.subTest(dataset=name):
                self.assertIn("tolerance", expected)
                self.assertTrue(expected["tolerance"])
                for value in expected["tolerance"].values():
                    self.assertGreaterEqual(float(value), 0.0)

    def test_verification_tree_has_no_raw_or_large_files(self):
        forbidden = {".edf", ".bdf", ".dat", ".atr", ".arff", ".xlsx", ".npz", ".npy", ".zip"}
        for path in (ROOT / "verification").rglob("*"):
            if not path.is_file() or "results" in path.parts or "__pycache__" in path.parts:
                continue
            with self.subTest(path=str(path.relative_to(ROOT))):
                self.assertNotIn(path.suffix.lower(), forbidden)
                self.assertLessEqual(path.stat().st_size, 5 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()

