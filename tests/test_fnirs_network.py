"""Deterministic opt-in checks for optical regression and network statistics."""
import json
import unittest

import numpy as np

from biosig.capabilities.fnirs_network import analyze, validate
from biosig.contracts import Signal


def record(rows, short=(), labels=None, fs=5, **extra):
    labels = labels or ["HbO"] * len(rows)
    names = [f"ch{i}" for i in range(len(rows))]
    channels = [{"name": n, "source": f"S{i}", "detector": "D1", "short": i in short,
                 "distance_mm": 8 if i in short else 30, "chromophore": labels[i]}
                for i, n in enumerate(names)]
    return Signal(np.asarray(rows), fs, names, "uM", "FNIRS",
                  metadata={"fnirs": {"kind": "hb", "channels": channels, **extra}})


class OpticalNetwork(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(1200) / 5
        self.x = np.sin(2 * np.pi * 0.05 * self.t)
        self.r = np.cos(2 * np.pi * 0.075 * self.t)

    def run_ok(self, signal, method, **opts):
        data = signal.data.copy()
        result = analyze(signal, method, opts)
        self.assertFalse(result["unmet"], result["unmet"])
        self.assertTrue(result["tables"])
        json.dumps({k: v for k, v in result.items() if k != "signal"}, allow_nan=False)
        np.testing.assert_array_equal(data, signal.data)
        return result

    def test_short_regression_known_coefficients_and_gaps(self):
        sig = record([2 + self.x + 3 * self.r, self.r], short=[1])
        out = self.run_ok(sig, "short", mapping={"ch0": "ch1"})
        np.testing.assert_allclose(out["signal"].data[0], 2 + self.x, atol=1e-12)
        np.testing.assert_equal(out["signal"].data[1], self.r)
        self.assertAlmostEqual(out["corrections"]["ch0"]["coefficients"][0], 3.)
        self.assertNotIn("history", sig.metadata["fnirs"])
        sig.data[1, 40] = np.nan
        y = self.run_ok(sig, "short")["signal"].data
        self.assertTrue(np.isnan(y[:, 40]).all())

    def test_short_refusal_never_uses_global_signal(self):
        for sig in (record([self.x, self.r]), record([self.x, self.r, self.r], [1, 2]),
                    record([self.x, self.r], [1], ["HbO", "HbR"]),
                    record([self.x, np.full_like(self.x, np.nan)], [1])):
            out = analyze(sig, "short", {})
            self.assertTrue(out["unmet"])
            self.assertNotIn("signal", out)
            self.assertFalse(out["plots"])

    def test_physio_checks_clock_rank_and_preserves_sum(self):
        aux = dict(sfreq=5, time_origin_s=2., heart_rate=(60 + self.r).tolist())
        a, b = self.x + self.r, self.x * 0.25 - self.r
        sig = record([a, b, a + b], labels=["HbO", "HbR", "HbT"], time_origin_s=2.)
        for row in sig.metadata["fnirs"]["channels"]:
            row["source"] = "S1"
        sig.metadata["request_metadata"] = {"physio": aux}
        args = {"regressors": ["heart_rate"]}
        y = self.run_ok(sig, "physio", **args)["signal"].data
        np.testing.assert_allclose(y[0], self.x, atol=1e-12)
        np.testing.assert_array_equal(y[2], y[0] + y[1])
        aux["respiration"] = aux["heart_rate"]
        self.assertTrue(analyze(sig, "physio", {"regressors": ["heart_rate", "respiration"]})["unmet"])
        aux["time_origin_s"] = 0.
        self.assertTrue(analyze(sig, "physio", args)["unmet"])
        self.assertTrue(analyze(sig, "physio", {})["unmet"])

    def test_motion_preserves_mask_and_never_connects_segments(self):
        for method in ("wavelet", "tddr", "spline"):
            sig = record([self.x.copy()])
            sig.data[0, 203] += 50
            sig.data[0, 600] = np.nan
            first = self.run_ok(sig, method)
            out = first["signal"].data[0]
            self.assertTrue(np.isnan(out[600]))
            self.assertEqual(first["corrections"]["ch0"]["segments"], 2)
            self.assertLess(abs(out[203]), abs(sig.data[0, 203]))
            sig.data[0, 601:] *= -3
            second = self.run_ok(sig, method)["signal"].data[0]
            np.testing.assert_array_equal(out[:601], second[:601])

    def test_psd_and_alff_peak_frequency(self):
        sig = record([self.x, self.r], short=[1])
        for method in ("psd", "alff"):
            out = self.run_ok(sig, method)
            self.assertEqual(set(out["spectra"]), {"ch0"})
            self.assertNotIn("networks", out)
            spec = out["spectra"]["ch0"]
            i = int(np.argmax(spec["values"]))
            self.assertAlmostEqual(spec["frequency_hz"][i], 0.05, delta=0.011)
            if method == "alff":
                self.assertAlmostEqual(spec["values"][i], 1., places=8)

    def test_signed_correlation_coherence_and_graph_distinct(self):
        sig = record([self.x, -self.x, self.x * 0.4])
        conn = self.run_ok(sig, "connectivity")["networks"][0]
        self.assertAlmostEqual(conn["matrix"][1][0], -1.)
        coh = self.run_ok(sig, "coherence")["networks"][0]
        self.assertAlmostEqual(coh["matrix"][1][0], 1.)
        graph = self.run_ok(sig, "graph", threshold=0.7)["networks"][0]
        self.assertNotIn("matrix", graph)
        self.assertEqual(graph["degree"], [2, 2, 2])
        self.assertEqual(graph["clustering"], [1., 1., 1.])
        self.assertEqual(graph["density"], 1.)

    def test_dynamic_windows_and_interval(self):
        sig = record([self.x, -self.x])
        out = self.run_ok(sig, "dynamic", band=[0.03, 0.2], interval=[20, 160],
                          window_s=60, step_s=20)["networks"][0]
        self.assertEqual(out["center_s"], [50, 70, 90, 110, 130])
        self.assertNotIn("matrix", out)
        self.assertEqual(len(out["matrices"]), 5)
        for matrix in out["matrices"]:
            self.assertAlmostEqual(matrix[1][0], -1.)

    def test_fragmented_or_incompatible_network_is_unavailable(self):
        sig = record([self.x, -self.x])
        sig.data[0, 500] = np.nan
        for opts in ({}, {"band": [0.01, 4.]}, {"interval": [0, 300]}):
            out = analyze(sig, "connectivity", opts)
            self.assertTrue(out["unmet"])
            self.assertFalse(out["tables"])
        ok = self.run_ok(sig, "connectivity", band=[0.02, 0.1])
        self.assertEqual(ok["networks"][0]["interval"], [100.2, 240])
        sig = record([self.x, self.r], labels=["HbO", "HbR"])
        self.assertTrue(analyze(sig, "connectivity", {})["unmet"])

    def test_invalid_config(self):
        for method, opts in (("alff", {"band": [0.0, 0.2]}), ("dynamic", {"step_s": False}),
                             ("wavelet", {"levels": 0}), ("graph", {"threshold": 1.1}),
                             ("short", {"mapping": {"ch0": ["ch1"]}}), ("short", {"regressors": []}),
                             ("physio", {"regressors": ["sex"]}), ("psd", {"channels": ["A", "A"]})):
            with self.assertRaises(ValueError):
                validate(method, opts)
