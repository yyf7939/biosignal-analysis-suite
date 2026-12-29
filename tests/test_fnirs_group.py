"""Independent, synthetic tests for record-level fNIRS specialties."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

from biosig.capabilities.fnirs_group import analyze
from biosig.contracts import Signal


def signal(subject, level=None, value=1., *, x=None, fs=5., modality="FNIRS", **meta):
    if x is None:
        x = value + np.tile([-0.5, 0.5], 50)
    fields = dict(subject_id=subject, group=level, **meta)
    table = [dict(source="S1", detector="D1", chromophore="HbO")]
    fnirs = dict(kind="hb", channels=table, reference="baseline")
    return Signal(np.asarray(x)[None, :], fs, ["A"], "uM" if modality == "FNIRS" else "uV",
                  modality, metadata=dict(request_metadata=fields, fnirs=fnirs))


def paired(subject, data, *, pair="p", clock="sync", start=0., **kwargs):
    return signal(subject, x=data, alignment=dict(pair_id=pair, clock_id=clock, start_s=start), **kwargs)


class TestOpticalGroup(unittest.TestCase):
    def test_description_per_subject_and_no_implicit_inference(self):
        rows = [signal(1, "A", 1), signal(1, "A", 3), signal(2, "A", 6), signal(3, "B", 1)]
        with patch("biosig.capabilities.fnirs_group._test", side_effect=AssertionError):
            data = analyze(rows, "compare", {})
        self.assertEqual(data["tables"][0]["rows"], [["A", 2, 1, 4., 1., 3.]])
        self.assertEqual(len(data["tables"]), 1)
        self.assertFalse(data["unmet"])
        self.assertTrue(analyze(rows, "compare", {"inference": True})["unmet"])

    def test_paired_subject_order_and_repeated_visits(self):
        a, b = [1., 2., 5.], [2., 6., 7.]
        rows = [signal(i, visit="before", value=v) for i, v in enumerate(a)]
        rows += [signal(i, visit="after", value=v) for i, v in reversed(list(enumerate(b)))]
        cfg = {"field": "visit", "levels": ["before", "after"], "inference": True}
        out = analyze(rows, "compare", cfg)
        self.assertFalse(out["unmet"])
        test = out["tables"][1]["rows"][0]
        ref = stats.ttest_rel(a, b)
        self.assertAlmostEqual(test[1], ref.statistic)
        self.assertAlmostEqual(test[-1], ref.pvalue)
        self.assertAlmostEqual(test[3], np.mean(np.subtract(a, b))/np.std(np.subtract(a, b), ddof=1))
        self.assertTrue(analyze(rows[:-1], "compare", cfg)["unmet"])
        self.assertTrue(analyze(rows, "compare", {**cfg, "paired": False})["unmet"])

    def test_welch_confidence_interval_and_bh(self):
        a, b = [1., 2., 3., 8.], [-3., -9., 0.]
        rows = [signal("a"+str(i), "A", v) for i, v in enumerate(a)]
        rows += [signal("b"+str(i), "B", v) for i, v in enumerate(b)]
        for s in rows:
            s.ch_names.append("B")
            s.data = np.vstack([s.data, np.square(s.data)])
            s.metadata["fnirs"]["channels"].append(dict(source="S1", detector="D1", chromophore="HbR"))
        out = analyze(rows, "compare", {"inference": True})
        test = out["tables"][1]["rows"]
        ref = stats.ttest_ind(a, b, equal_var=False)
        self.assertAlmostEqual(test[0][1], ref.statistic)
        np.testing.assert_allclose(test[0][4:6], ref.confidence_interval())
        self.assertAlmostEqual(test[0][-2], ref.pvalue)
        low, high = sorted(test, key=lambda r: r[-2])
        self.assertAlmostEqual(low[-1], min(2*low[-2], high[-2]))
        self.assertAlmostEqual(high[-1], high[-2])
        json.dumps(out, allow_nan=False)

    def test_unmatched_channels_labels_and_identity(self):
        other = signal(1, "A")
        other.metadata["fnirs"]["channels"][0]["source"] = "S2"
        for row in (signal(None, "A"), signal(1), signal(2, "A"), other):
            self.assertTrue(analyze([row, signal(2, "B")], "compare", {})["unmet"])
        for cfg in ({"inference": "false"}, {"levels": ["A", "A"]}, {"metric": "label"}, {"extra": True}):
            with self.assertRaises(ValueError):
                analyze([], "compare", cfg)

    def test_dyad_clock_shift_mask_and_lag(self):
        x = np.random.default_rng(17).normal(size=22)
        a = paired("one", np.repeat(x, 5))
        b = paired("two", np.repeat(x[2:], 7), start=3., fs=7.)
        b.data[0, 50] = np.nan
        out = analyze([a, b], "synchrony", {"lag_s": 1})
        self.assertFalse(out["unmet"])
        row = out["tables"][0]["rows"][0]
        self.assertEqual(row[4], 19)
        self.assertAlmostEqual(row[-1], 1.)
        for wrong in (paired("one", x), paired("two", x, clock="free"),
                      paired("two", x, start=100), signal("two"), paired("two", x, pair="other")):
            self.assertTrue(analyze([a, wrong], "synchrony", {})["unmet"])

    def test_joint_eeg_rms_with_optical_mean(self):
        amplitude = np.arange(1., 21.)
        eeg = np.repeat(amplitude, 100)*np.tile([1, -1], 1000)
        hi = paired("same", eeg, fs=100., modality="EEG")
        lo = paired("same", np.repeat(amplitude, 10), fs=10.)
        row = analyze([lo, hi], "multimodal", {})["tables"][0]["rows"][0]
        self.assertEqual(row[4], 20)
        self.assertAlmostEqual(row[-1], 1.)
        self.assertTrue(analyze([lo, hi], "synchrony", {})["unmet"])
        self.assertTrue(analyze([lo, hi], "multimodal", {"eeg_channels": ["missing"]})["unmet"])
        self.assertTrue(analyze([hi, paired("other", lo.data[0])], "multimodal", {})["unmet"])

    def test_held_out_subject_and_train_only_scaling(self):
        rows = [signal("private"+str(i), value=i, label=i//3) for i in range(6)]
        rows.append(signal("private1", value=1.2, label=0))
        train, fit = [], StandardScaler.fit

        def capture(scaler, x, *args, **kwargs):
            train.append(x.copy())
            return fit(scaler, x, *args, **kwargs)

        with patch.object(StandardScaler, "fit", capture):
            result = analyze(rows, "classify", {"metric": "mean"})
        self.assertFalse(result["unmet"])
        self.assertEqual(len(train), 6)
        for fold, arr in enumerate(train):
            np.testing.assert_allclose(arr.ravel(), np.delete([0., 1.1, 2., 3., 4., 5.], fold))
        self.assertNotIn("private", json.dumps(result, allow_nan=False))
        self.assertEqual(result["tables"][0]["rows"][0][:4], [6, 7, 1, 6])
        regress = analyze([signal(i, value=i, label=3*i) for i in range(6)], "regress", {"metric": "mean"})
        summary = regress["tables"][0]["rows"][0]
        self.assertLess(summary[4], summary[-1])
        json.dumps(regress, allow_nan=False)

    def test_no_duplicate_trial_or_conflicting_labels(self):
        rows = [signal(i, value=i, label=i//2) for i in range(4)]
        for bad in (signal(1, value=8., label=1), signal(5, value=1., label=0), signal(6, value=10.)):
            self.assertTrue(analyze([*rows, bad], "classify", {"metric": "mean"})["unmet"])
        self.assertTrue(analyze(rows[:3], "classify", {"metric": "mean"})["unmet"])
        self.assertTrue(analyze(rows, "regress", {"metric": "std"})["unmet"])
