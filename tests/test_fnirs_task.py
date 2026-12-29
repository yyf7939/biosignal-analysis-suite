"""Independent synthetic checks of opt-in fNIRS event and GLM outputs."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats

from biosig.capabilities.fnirs_task import analyze, validate
from biosig.contracts import Event, Signal


def sample(data, events, fs=1, kind="hb", units="uM"):
    x = np.atleast_2d(data)
    return Signal(x.copy(), fs, [f"c{i}" for i in range(len(x))], units, "FNIRS",
                  events=events, metadata={"fnirs": {"kind": kind}})


def fixture(noise=False):
    """Convolve independently via Poisson tails for the integer-shape gammas."""
    t = np.arange(220.)
    events = [Event(t0, label, 2.75) for t0, label in
              [(5.5, "A"), (40.2, "B"), (78.4, "A"), (123., "B"), (165., "A")]]
    x = np.column_stack((np.zeros((len(t), 2)), np.ones_like(t), t))

    def kernel(s):
        u = np.clip(s, 0, 32)
        return stats.poisson.sf(5, u) - stats.poisson.sf(15, u) / 6

    for event in events:
        u = t - event.onset
        x[:, int(event.label == "B")] += (kernel(u) - kernel(u - event.duration)) / kernel(32)
    y = x @ [2., -0.75, 5., 0.01]
    if noise:
        y += np.random.default_rng(81).normal(0, 1, y.size)
    y[58:68] = np.nan
    return sample(y, events), x


class TaskResponseTests(unittest.TestCase):
    def test_block_measures_and_channel_specific_masks(self):
        trace = [10, 12, 10, 8, 12, 15, 17, 13, 11, 15, 18]
        signal = sample([trace, trace], [Event(2, "A"), Event(7, "A")])
        signal.data[1, 0] = np.nan
        before = signal.data.copy()
        result = analyze(signal, "block", {"response": [0, 3]})
        json.dumps(result, allow_nan=False)
        rows = result["tables"][0]["rows"]
        self.assertEqual(rows[0][:6], ["A", "c0", 2, 2, 0, "分块平均"])
        self.assertEqual(rows[1][:6], ["A", "c1", 2, 1, 1, "单次描述"])
        np.testing.assert_allclose(rows[0][6:], [-2, -4, 1, -5])
        self.assertEqual(result["plots"][0]["series"]["c0"], [-2, -4, 0])
        self.assertEqual(result["plots"][0]["x"], [0, 1, 2])
        self.assertFalse(result["unmet"])
        np.testing.assert_equal(signal.data, before)

    def test_short_or_overlapping_epochs_and_absent_channels(self):
        sig = sample(np.arange(20.), [Event(0, "A"), Event(5, "A"), Event(6, "B"), Event(18, "C")])
        result = analyze(sig, "block", {"conditions": ["A", "C", "D"], "response": [0, 4],
                                         "channels": ["c0", "other"]})
        self.assertEqual(result["tables"][0]["rows"][0][2:6], [2, 1, 1, "单次描述"])
        self.assertEqual(len(result["plots"]), 1)
        self.assertTrue(any("混叠" in w for w in result["warnings"]))
        self.assertEqual(len(result["unmet"]), 3)
        no_points = analyze(sig, "block", {"response": [0, .2]})
        self.assertTrue(no_points["unmet"])
        self.assertEqual(no_points["plots"], [])

    def test_no_usable_event_or_optical_layer(self):
        for method in ("block", "glm"):
            for sig in (sample(np.arange(35.), [Event(-1., "A"), Event(2, ""), Event(32., "A", 4)]),
                        sample(np.arange(35.), [Event(5, "A")], kind="intensity", units="a.u.")):
                out = analyze(sig, method, {})
                self.assertTrue(out["unmet"])
                self.assertFalse(out["tables"])

    def test_invalid_requests(self):
        for method, cfg in (("block", {"inference": True}), ("other", {}),
                            ("block", {"baseline": [-2, 1]}), ("block", {"response": [3, 2]}),
                            ("glm", {"hrf_duration": 0}), ("glm", {"contrasts": {"bad": {"A": 0}}}),
                            ("glm", {"hac_lags": 5}), ("glm", {"inference": "false"}),
                            ("glm", {"conditions": ["A", "A"]}), ("block", {"channels": []})):
            with self.subTest(method=method, config=cfg), self.assertRaises(ValueError):
                validate(method, cfg)


class TaskGlmTests(unittest.TestCase):
    def test_known_betas_contrast_and_no_automatic_inference(self):
        signal, _ = fixture()
        with patch("biosig.capabilities.fnirs_task._hac", side_effect=AssertionError):
            result = analyze(signal, "glm", {"contrasts": {"A-B": {"A": 1, "B": -1}}})
        self.assertFalse(result["unmet"])
        self.assertFalse(result["plots"])
        self.assertEqual(len(result["tables"]), 2)
        rows = result["tables"][0]["rows"]
        np.testing.assert_allclose([r[-1] for r in rows], [2, -.75, 2.75], atol=1e-10)
        diagnostic = result["tables"][1]["rows"][0]
        self.assertEqual(diagnostic[1:3], [210, 4])
        self.assertAlmostEqual(diagnostic[4], 1.)
        self.assertIsNone(diagnostic[-1])
        json.dumps(result, allow_nan=False)

    def test_selected_label_only_and_unknown_contrast(self):
        signal, _ = fixture()
        one = analyze(signal, "glm", {"conditions": ["A"]})
        rows = one["tables"][0]["rows"]
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][-1], 2.)
        bad = analyze(signal, "glm", {"contrasts": {"A-C": {"A": 1, "C": -1}}})
        self.assertIn("A-C", bad["unmet"][0])
        self.assertEqual(len(bad["tables"][0]["rows"]), 2)

    def test_hac_inference_uses_native_clock_and_bh(self):
        sig, design = fixture(noise=True)
        result = analyze(sig, "glm", {"inference": True, "hac_lags": 12})
        self.assertFalse(result["unmet"])
        idx = np.flatnonzero(np.isfinite(sig.data[0]))
        x, y = design[idx], sig.data[0, idx]
        inv = np.linalg.inv(x.T @ x)
        b = inv @ x.T @ y
        scores = x * (y - x @ b)[:, None]
        weights = np.maximum(0., 1 - np.abs(idx[:, None] - idx[None, :]) / 13.)
        cov = inv @ (scores.T @ weights @ scores) @ inv * len(x) / (len(x) - 4)
        rows = result["tables"][2]["rows"]
        expected = np.sqrt(np.diag(cov)[:2])
        np.testing.assert_allclose([r[3] for r in rows], expected, atol=1e-10)
        p = 2 * stats.norm.sf(abs(b[:2] / expected))
        np.testing.assert_allclose([r[-2] for r in rows], p)
        np.testing.assert_allclose([r[-1] for r in rows], np.minimum(2*p, p.max()))
        json.dumps(result, allow_nan=False)

    def test_rank_deficiency_and_unestimable_inference(self):
        sig, _ = fixture()
        sig.events = [Event(10, "A"), Event(10, "B")]
        result = analyze(sig, "glm", {})
        self.assertIn("秩", result["unmet"][0])
        self.assertFalse(result["tables"])
        sig, _ = fixture()
        result = analyze(sig, "glm", {"inference": True})
        self.assertIn("HAC", result["unmet"][0])
        self.assertEqual(len(result["tables"]), 2)
