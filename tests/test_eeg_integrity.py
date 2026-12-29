"""Raw EEG input integrity and label preservation through ERP."""
import unittest
from pathlib import Path

import numpy as np

from biosig.capabilities.epoching import _reject
from biosig.capabilities.features import ERP
from biosig.planner import _line_freq, _line_notch_freq
from biosig.capabilities.qc import SignalQuality
from biosig.contracts import AnalysisRequest, Epochs, Signal, SignalRecord, SkipStep
from biosig.orchestrator import Orchestrator
from biosig.formats import FormatError, read_bids, read_edf
from tests._temp import workspace_temp_dir


class EegIntegrityTests(unittest.TestCase):
    def test_high_correlation_warns_without_altering_channels(self):
        x, y = np.random.default_rng(8).normal(size=(2, 1024))
        signal = Signal(np.stack([x, -2 * x, y]), 256., ["Fz", "Pz", "Oz"], modality="EEG")
        result = SignalQuality().run(None, {"signal": signal}, {})
        self.assertIs(result.outputs["signal"], signal)
        report = result.outputs["report"]
        self.assertEqual(report.metrics["high_correlation_pairs"], 1)
        self.assertFalse(report.bad_channels)
        self.assertIn("Fz, Pz", " ".join(report.flags))

    def test_mains_noise_rule_respects_bids_line_frequency(self):
        with workspace_temp_dir("mains-") as folder:
            root = Path(folder)
            eeg = root / "sub-01/eeg"
            eeg.mkdir(parents=True)
            wave = np.sin(2 * np.pi * 60 * np.arange(4096) / 256)
            np.savez(eeg / "sub-01_task-test_eeg.npz", data=np.stack([wave, wave * 2]),
                     sfreq=256., units="uV", ch_names=["Cz", "Pz"])
            (eeg / "sub-01_task-test_eeg.json").write_text('{"PowerLineFrequency":60}', encoding="utf8")
            req = AnalysisRequest("mains", "EEG", [SignalRecord("s", str(root), modality_hint="EEG")])
            plan, _, _ = Orchestrator().plan_only(req)
            steps = {step.capability: step.params for step in plan.steps}
            self.assertEqual(steps["filter.notch"]["freq"], 60)
            self.assertEqual(steps["qc.signal_quality"]["line_freq"], 60)

    def test_truncated_record_never_reaches_signal(self):
        source = Path(__file__).parent / "fixtures/eeg/standard_s001r04.edf"
        with workspace_temp_dir("truncated-") as folder:
            path = Path(folder) / "short.edf"
            path.write_bytes(source.read_bytes()[:-1])
            with self.assertRaisesRegex(FormatError, "truncated"):
                read_edf(path)

    def test_unknown_duration_value_label_and_missing_onset(self):
        with workspace_temp_dir("sidecar-") as folder:
            path = Path(folder) / "sub-01_task-test_eeg.npz"
            np.savez(path, data=np.ones((1, 512)), sfreq=128., units="uV", ch_names=["Cz"])
            events = path.with_name("sub-01_task-test_events.tsv")
            header = "onset\tduration\ttrial_type\tvalue\n"
            events.write_text(header + "1.25\tn/a\tn/a\t5\n", encoding="utf-8-sig")
            signals, _ = read_bids(path)
            event = signals[0].events[0]
            self.assertEqual((event.onset, event.duration, event.label), (1.25, 0, "5"))
            self.assertTrue(event.metadata["duration_unknown"])
            signals[0].metadata["eeg_sidecar"] = {"PowerLineFrequency": 60}
            self.assertEqual(_line_freq(signals[0]), 60.)
            self.assertIsNone(_line_notch_freq(signals[0]))
            signals[0].sfreq = 256.
            self.assertEqual(_line_notch_freq(signals[0]), 60.)
            events.write_text(header + "nan\t0\tgo\t5\n", encoding="utf-8")
            with self.assertRaisesRegex(FormatError, "onset"):
                read_bids(path)

    def test_rejection_threshold_is_in_microvolts(self):
        for unit, multiplier in [("uV", 1.), ("mV", 1e-3), ("V", 1e-6)]:
            epochs = Epochs(data=np.array([[[0., 149.]], [[0., 151.]]]) * multiplier,
                            times=np.arange(2) / 10, sfreq=10., ch_names=["Cz"],
                            sample_ids=["small", "large"], metadata={"units": unit})
            self.assertEqual(_reject(epochs, 150.).sample_ids, ["small"])

    def test_erp_never_substitutes_another_contrast(self):
        epochs = Epochs(data=np.arange(12.).reshape(3, 1, 4), times=np.arange(4) / 10,
                        sfreq=10., ch_names=["Cz"], labels=["hit", "miss", "hit"],
                        sample_ids=["a", "b", "c"], metadata={"units": "mV"})
        params = {"window": [0, .3], "contrast": ["hit", "none"]}
        with self.assertRaisesRegex(SkipStep, "missing"):
            ERP().run(None, {"epochs": epochs}, params)
        epochs.data[2] += 2
        params["contrast"] = ["hit", "miss"]
        signal = ERP().run(None, {"epochs": epochs}, params).outputs["erp"]
        self.assertEqual(signal.units, "mV")
        np.testing.assert_allclose(signal.data, 1)
