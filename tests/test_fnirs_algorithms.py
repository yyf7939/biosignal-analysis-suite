"""Independent numerical examples for the CW-fNIRS basic capabilities."""
import json
import unittest

import numpy as np

from biosig.capabilities.fnirs import FnirsBasic
from biosig.capabilities.qc import SignalQuality
from biosig.contracts import Signal


def record(data, kind="od", units="OD", fs=10, channels=None, **meta):
    names = [f"x{i}" for i in range(len(data))]
    if channels is None:
        channels = [dict(source="S1", detector="D1", distance_mm=30, wavelength_nm=w)
                    for w in (760, 850, 810)[:len(names)]]
    return Signal(data, fs, names, units, "FNIRS",
                  metadata={"fnirs": dict(meta, kind=kind, channels=channels)})


def process(signal, **params):
    checked = SignalQuality().run(None, {"signal": signal}, {}).outputs["signal"]
    return FnirsBasic().run(None, {"signal": checked}, params).outputs


def components(n=400):
    t = np.arange(n) / 10
    return np.array([2 * np.sin(0.25 * t), -0.5 * np.cos(0.4 * t)])


def forward(hb):
    # Independent 760/850 nm decadic table, cm^-1 M^-1, 30 mm, DPF 6.
    return np.array([[586., 1548.52], [1058., 691.32]]) @ hb * 18e-6


class TestFnirsAlgorithms(unittest.TestCase):
    def test_optical_mask_before_log_and_stats(self):
        x = np.array([[1., 2., 0., -2., np.inf, np.nan, 5., 3., 4.]])
        signal = record(x.copy(), "intensity", "a.u.", saturation=5)
        out = process(signal, scope="full")
        np.testing.assert_equal(signal.data, x)
        self.assertNotIn("_fnirs_qc", signal.metadata)
        summary = out["summary"]
        q = summary["qc"][0]
        self.assertEqual((q["nonpositive_samples"], q["missing_samples"],
                          q["saturated_samples"], q["invalid_samples"]), (2, 2, 1, 5))
        self.assertEqual(q["reference_intensity"], 2.5)
        od = out["od"].data[0]
        self.assertTrue(np.isnan(od[2:7]).all())
        np.testing.assert_allclose(od[[0, 1, 7, 8]], -np.log10(np.arange(1, 5) / 2.5))
        self.assertEqual(summary["kind"], "od")
        raw, density = summary["stats"]
        self.assertEqual(density["kind"], "od")
        np.testing.assert_allclose([raw[k] for k in ("mean", "std", "median", "iqr",
                                    "peak_to_peak", "valid_seconds", "valid_fraction")],
                                   [2.5, np.sqrt(1.25), 2.5, 1.5, 3, 0.4, 4/9])
        json.dumps(summary, allow_nan=False)

    def test_flatline_motion_and_missing_saturation(self):
        x = np.vstack([np.full(400, 2.), 10 + components()[0]])
        x[1, 200:] += 20
        signal = record(x, "intensity", "a.u.")
        result = SignalQuality().run(None, {"signal": signal}, {}).outputs
        report = result["report"]
        np.testing.assert_equal(result["signal"].data, x)
        self.assertEqual(report.bad_channels, ["x0"])
        self.assertEqual(report.segments["invalid_ranges"]["x0"], [[0, 400]])
        self.assertEqual(report.segments["invalid_ranges"]["x1"], [[194, 206]])
        self.assertEqual(report.metrics["motion_samples"], 12)
        self.assertTrue(any("无量程" in f for f in report.flags))
        self.assertNotIn("line_noise_ratio", report.metrics)
        out = process(signal)
        self.assertTrue(np.isnan(out["od"].data[1, 194:206]).all())
        self.assertIsNone(out["summary"]["stats"][0]["mean"])

    def test_all_bad_and_unknown_input(self):
        bad = process(record([np.ones(40)], "intensity", "a.u."))["summary"]
        self.assertTrue(bad["unmet"])
        for kind, units in [("unknown", "a.u."), ("intensity", "unknown"), ("hb", "uV")]:
            with self.subTest(kind=kind):
                out = process(record(components(), kind, units, channels=[{}, {}]), requested=["hb"])
                self.assertEqual(out["od"], {})
                self.assertEqual(out["summary"]["stats"], [])
                self.assertTrue(out["summary"]["unmet"])

    def test_mbll_reference_values_two_bases_and_mask(self):
        hb = components()
        for base, scale in [("e", np.log(10)), ("10", 1)]:
            with self.subTest(base=base):
                x = scale * forward(hb)
                x[1, 25] = np.nan
                out = process(record(x, log_base=base, dpf=6), requested=["od", "hb", "hbt"])
                self.assertFalse(out["summary"]["unmet"])
                self.assertEqual(out["signal"].units, "uM")
                np.testing.assert_equal(out["od"].data, x)
                expected = np.vstack([hb, hb.sum(axis=0)])
                expected[:, 25] = np.nan
                np.testing.assert_allclose(out["signal"].data, expected, atol=1e-12)
                self.assertEqual(len(out["summary"]["stats"]), 5)
                self.assertEqual(out["summary"]["processing"]["paths"][0]["pathlength_cm"], [18, 18])

    def test_mbll_explicit_dpf_and_equivalent_path(self):
        hb = components()
        sig = record(forward(hb), log_base="10")
        out = process(sig, scope="hb", dpf=6)
        np.testing.assert_allclose(out["signal"].data[:2], hb, atol=1e-12)
        self.assertFalse(out["summary"]["stats"])
        for ch in sig.metadata["fnirs"]["channels"]:
            del ch["distance_mm"]
            ch.update(pathlength_mm=180, short=True)
        out = process(sig)
        np.testing.assert_allclose(out["signal"].data[:2], hb, atol=1e-12)
        self.assertTrue(all(c["short"] for c in out["summary"]["channels"]))
        self.assertTrue(any("短距离" in w for w in out["summary"]["warnings"]))

    def test_no_mbll_when_metadata_insufficient_or_inconsistent(self):
        for change in ({"distance_mm": None}, {"wavelength_nm": 760}, {"wavelength_nm": 760.01},
                       {"wavelength_nm": 955}, {"source": "S2"}, {"short": True},
                       {"distance_mm": 8}, {"reference": "other"}, {"dpf": 0}):
            with self.subTest(change=change):
                sig = record(components(), log_base="10", dpf=6)
                sig.metadata["fnirs"]["channels"][1].update(change)
                out = process(sig, requested=["hbr"])
                self.assertTrue(out["summary"]["unmet"])
                self.assertEqual(out["signal"].units, "OD")
        for meta in [{"log_base": "10"}, {"dpf": 6}]:
            sig = record(components(), **meta)
            self.assertFalse(process(sig)["summary"]["unmet"])
            self.assertTrue(process(sig, scope="hb")["summary"]["unmet"])

    def test_precomputed_hb_requires_verified_pair_and_reference(self):
        channels = [dict(source="s", detector="d", chromophore=h) for h in ("HbR", "HbO")]
        x = components()
        x[0, 5] = np.nan
        for units in ("uM", "uM·mm", "uM·cm"):
            out = process(record(x, "hb", units, channels=channels, reference="pre"))
            self.assertEqual(out["signal"].units, units)
            self.assertEqual(out["od"], {})
            np.testing.assert_equal(out["signal"].data, np.vstack([x, x.sum(axis=0)]))
            self.assertTrue(all(row["sci"] is None for row in out["summary"]["qc"]))
        for change in ({}, {"reference": "other"}, {"detector": "d2", "reference": "pre"}):
            pair = [dict(channels[0], reference="pre"), dict(channels[1], **change)]
            out = process(record(x, "hb", "uM", channels=pair), requested=["hbt"])
            self.assertTrue(out["summary"]["unmet"])
            self.assertEqual(out["signal"].n_channels, 2)
        out = process(record(x[1:], "hb", "uM", channels=channels[1:]), requested=["hbo"])
        self.assertFalse(out["summary"]["unmet"])
        self.assertEqual(out["signal"].n_channels, 1)

    def test_sci_signed_before_filter_and_quality_scope(self):
        t = np.arange(500) / 10
        y = np.sin(2 * np.pi * 1.05 * t)
        signal = record([y, -y], log_base="10", dpf=6)
        out = process(signal, scope="od", bandpass=[0.05, 0.2])
        self.assertAlmostEqual(out["summary"]["qc"][0]["sci"], -1.)
        self.assertEqual(out["summary"]["processing"]["filtered_segments"], 2)
        self.assertLess(np.std(out["signal"].data[0, 150:-150]), 0.05)
        summary = process(signal, scope="quality", requested=["sci"])["summary"]
        self.assertEqual(summary["kind"], "od")
        self.assertFalse(summary["processing"]["paths"])
        self.assertFalse(summary["stats"])
        self.assertFalse(summary["unmet"])
        summary = process(record([y, y, y]), scope="quality")["summary"]
        self.assertEqual(summary["qc"][0]["sci_seconds"], 50)

    def test_sci_insufficient_sampling_or_short_fragments(self):
        x = components(180)
        x[:, 90] = np.nan
        for fs in (3, 10):
            out = process(record(x, fs=fs), requested=["sci"])
            q = out["summary"]["qc"][0]
            self.assertIsNone(q["sci"])
            self.assertTrue(q["sci_reason"])
            self.assertTrue(out["summary"]["unmet"])

    def test_filter_does_not_bridge_gaps_or_repeat_automatically(self):
        x = components(2200)[:1]
        auto = process(record(x))
        self.assertEqual(auto["summary"]["processing"]["filtered_segments"], 1)
        again = process(auto["signal"])
        np.testing.assert_equal(again["signal"].data, auto["signal"].data)
        y = x.copy()
        y[:, 1100] = np.nan
        out1 = process(record(y), detrend=True, bandpass=[0.05, 0.2])
        y[:, 1101:] *= -1
        out2 = process(record(y), detrend=True, bandpass=[0.05, 0.2])
        self.assertEqual(out2["summary"]["processing"]["detrended_segments"], 2)
        self.assertEqual(out2["summary"]["processing"]["filtered_segments"], 2)
        self.assertTrue(np.isnan(out1["signal"].data[0, 1100]))
        np.testing.assert_equal(out1["signal"].data[:, :1100], out2["signal"].data[:, :1100])

    def test_restricted_scopes_and_exclusions(self):
        sig = record(10 + components(), "intensity", "a.u.", dpf=6)
        for scope in ("quality", "stats"):
            result = process(sig, scope=scope)
            self.assertEqual(result["od"], {})
            self.assertEqual(result["summary"]["kind"], "intensity")
            self.assertEqual(len(result["summary"]["stats"]), 2 if scope == "stats" else 0)
        result = process(sig, exclude=["hbt", "stats", "sci"])
        self.assertEqual(result["signal"].n_channels, 2)
        self.assertFalse(result["summary"]["stats"])
        self.assertTrue(all(r["sci"] is None for r in result["summary"]["qc"]))
        self.assertEqual(process(sig, exclude=["hb"])["summary"]["kind"], "od")
        self.assertEqual(process(sig, exclude=["od"])["summary"]["kind"], "intensity")

    def test_parameter_rejection_and_filter_fallback(self):
        sig = record(components(40))
        for params in ({"dpf": 0}, {"bandpass": [0.2, 0.1]}, {"bandpass": ["0.1", 1]},
                       {"requested": ["activation"]}):
            with self.assertRaises(ValueError):
                process(sig, **params)
        for band in ([0.1, 0.2], [0.1, 5.]):
            out = process(sig, bandpass=band)
            np.testing.assert_equal(out["signal"].data, sig.data)
            self.assertEqual(out["summary"]["processing"]["filtered_segments"], 0)
