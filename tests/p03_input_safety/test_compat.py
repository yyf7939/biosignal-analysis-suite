"""Old demo data, regenerated demo data, and normal NPZ compatibility."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np

from biosig.contracts import SignalRecord
from biosig.demo import generate_demo_dataset
from biosig.ingest import load_record


REPO = Path(__file__).resolve().parents[2]


class DemoCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(__file__).resolve().parent / f".tmp-compat-{uuid4().hex}"
        cls.base.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def test_existing_old_demo_data_loads_without_pickle(self):
        path = REPO / "examples" / "data" / "eeg_motor_imagery.npz"
        if not path.is_file():
            self.skipTest("committed old demo data is not present")
        with np.load(path, allow_pickle=False) as payload:
            self.assertIn("events", payload.files)
            self.assertEqual(payload["events"].dtype.kind, "U")
        signal, _ = load_record(
            SignalRecord("old_demo", str(path), modality_hint="EEG")
        )
        self.assertEqual(signal.n_channels, 8)
        self.assertEqual(len(signal.events), 40)
        self.assertEqual({event.label for event in signal.events}, {"left", "right"})

    def test_regenerated_demo_is_pickle_free_and_loadable(self):
        dataset = generate_demo_dataset(self.base / "demo")
        eeg_path = Path(dataset["files"]["eeg"])
        with np.load(eeg_path, allow_pickle=False) as payload:
            self.assertEqual(payload["ch_names"].dtype.kind, "U")
            self.assertEqual(payload["events"].dtype.kind, "U")
        signal, _ = load_record(
            SignalRecord("new_demo", str(eeg_path), modality_hint="EEG")
        )
        self.assertEqual(signal.ch_names, ["Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"])
        self.assertEqual(len(signal.events), 40)
        self.assertEqual(signal.events[0].label, "left")

        emg, _ = load_record(
            SignalRecord("emg", dataset["files"]["emg"], modality_hint="EMG")
        )
        ecg, _ = load_record(
            SignalRecord("ecg", dataset["files"]["ecg"], modality_hint="ECG")
        )
        self.assertEqual(emg.ch_names, ["EMG1", "EMG2"])
        self.assertEqual(ecg.ch_names, ["ECG"])

    def test_demo_npz_round_trips_events_through_ingest(self):
        dataset = generate_demo_dataset(self.base / "demo_roundtrip")
        signal, _ = load_record(
            SignalRecord("roundtrip", dataset["files"]["eeg"], modality_hint="EEG")
        )
        self.assertEqual([event.label for event in signal.events[:4]], ["left", "right", "left", "right"])
        self.assertTrue(all(event.duration == 1.5 for event in signal.events))


if __name__ == "__main__":
    unittest.main()
