"""FastICA may return unusable sources instead of raising an exception."""

import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from biosig.capabilities.artifact import ICAArtifactRemoval
from biosig.contracts import Signal, SkipStep
from biosig.figure_rules import (
    _ica, _ica_removed_sentence, _ica_wave_figure, _ica_wave_pairs, stage_label,
)
from biosig.render import _flow_spec


class ICAConvergenceTests(unittest.TestCase):
    def setUp(self):
        self.signal = Signal(
            np.random.default_rng(47).normal(size=(4, 100)),
            100, ["C3", "C4", "Cz", "Pz"], signal_id="sample", modality="EEG",
            metadata={"reference": "average"},
        )
        self.ctx = SimpleNamespace(seed=42)

    def run_ica(self):
        return ICAArtifactRemoval().run(self.ctx, {"signal": self.signal}, {"max_iter": 50})

    @patch("sklearn.decomposition.FastICA")
    def test_warning_stops_scoring_and_keeps_exact_input(self, estimator):
        def nonconvergent_fit(x):
            warnings.warn("different sklearn message", ConvergenceWarning)
            return x

        original = self.signal.data.copy()
        estimator.return_value.fit_transform.side_effect = nonconvergent_fit
        with warnings.catch_warnings(), patch("biosig.capabilities.artifact.spstats.kurtosis") as score:
            warnings.simplefilter("ignore", ConvergenceWarning)
            result = self.run_ica()
            score.assert_not_called()
        estimator.return_value.inverse_transform.assert_not_called()
        self.assertIs(result.outputs["signal"], self.signal)
        np.testing.assert_array_equal(self.signal.data, original)
        self.assertEqual(self.signal.metadata, {"reference": "average"})
        self.assertIs(result.metrics["converged"], False)
        self.assertEqual(result.metrics["fallback"], "passthrough")
        self.assertEqual(result.metrics["removed_components"], 0)
        for key in ("removed_components", "kurtosis", "scores"):
            self.assertEqual(result.outputs["components"][key], [])
        self.assertIn("sample", result.warnings[0])
        self.assertIn("FastICA 未收敛", result.warnings[0])
        self.assertIn("50", result.warnings[0])
        entry = {"capability": "artifact.ica", "components": result.outputs["components"]}
        self.assertIn("未收敛", stage_label(entry))
        self.assertIn("保留输入信号", _ica_removed_sentence([entry]))
        good = {"components": {"kurtosis": [7.0], "removed_components": [0]}}
        sources = {"a": {"artifact.ica": good}, "b": {"artifact.ica": entry}}
        self.assertIsNone(_ica(sources, ["a", "b"]))

    def test_paired_fallback_uses_real_input_and_output_windows(self):
        import matplotlib.pyplot as plt

        stages, sources = {}, {}
        for sid, converged in [("s1", False), ("s2", True)]:
            parent = sid + "_ref"
            before = dict(signal_id=sid, channel="Cz", fs=100, units="uV",
                          step=parent, samples=np.arange(25))
            stages[parent] = before
            out = dict(before, step=sid + "_ica", inputs={"signal": parent + ".signal"},
                       samples=before["samples"] - int(converged),
                       components={"converged": converged, "removed_components": [1] if converged else []})
            sources[sid] = {"artifact.ica": out}
        pairs = _ica_wave_pairs(sources, ["s1", "s2"], stages)
        fig = _ica_wave_figure(pairs)
        self.addCleanup(plt.close, fig)
        self.assertIn("未收敛", fig.axes[0].get_title(loc="left"))
        self.assertIn("剔除 1 个成分", fig.axes[1].get_title(loc="left"))
        for ax, pair in zip(fig.axes, pairs):
            for line, entry in zip(ax.lines, pair):
                np.testing.assert_array_equal(line.get_ydata(), entry["samples"])
        stages["s2_ref"]["signal_id"] = "wrong"
        self.assertFalse(_ica_wave_pairs(sources, ["s1", "s2"], stages))

    @patch("sklearn.decomposition.FastICA")
    def test_converged_fit_keeps_scoring_and_unrelated_warnings(self, estimator):
        def fit(x):
            warnings.warn("other warning", UserWarning)
            y = x.copy()
            y[0, 1] = 1000
            return y

        estimator.return_value.fit_transform.side_effect = fit
        estimator.return_value.inverse_transform.side_effect = lambda x: x
        with self.assertWarnsRegex(UserWarning, "other warning"):
            result = self.run_ica()
        self.assertIs(result.metrics["converged"], True)
        self.assertEqual(result.outputs["components"]["removed_components"], [1])
        np.testing.assert_array_equal(result.outputs["signal"].data[1], 0)
        estimator.return_value.inverse_transform.assert_called_once()

    @patch("sklearn.decomposition.FastICA")
    def test_other_fit_errors_are_not_mislabeled(self, estimator):
        estimator.return_value.fit_transform.side_effect = ValueError("invalid input")
        with self.assertRaisesRegex(SkipStep, "ICA fit failed: invalid input"):
            self.run_ica()

    def test_saved_flow_distinguishes_fallback_from_legacy_results(self):
        step = {"step_id": "ica", "capability": "artifact.ica", "inputs": {"signal": "source:s"}}
        record = dict(step, status="success", metrics={"fallback": "passthrough"})
        manifest = {"steps": [record], "plan": {"steps": [step]}}
        signals = [{"signal_id": "s", "modality": "EEG"}]
        flow = str(_flow_spec(manifest, {}, None, signals))
        self.assertIn("ICA未收敛", flow)
        self.assertNotIn("ICA去伪迹", flow)
        record["metrics"] = {}
        self.assertIn("ICA去伪迹", str(_flow_spec(manifest, {}, None, signals)))
