"""Ordinary NPZ ingestion must never unpickle object arrays."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np

from biosig.contracts import SignalRecord
from biosig.ingest import IngestError, load_record


class NpzSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(__file__).resolve().parent / f".tmp-npz-{uuid4().hex}"
        cls.base.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def _record(self, name: str) -> SignalRecord:
        return SignalRecord("sig", str(self.base / name), modality_hint="EEG")

    def test_unicode_names_and_json_events_load(self):
        path = self.base / "safe.npz"
        np.savez_compressed(
            path,
            data=np.zeros((2, 20)),
            sfreq=100.0,
            ch_names=np.asarray(["C3", "C4"], dtype=str),
            units="uV",
            events=json.dumps(
                [
                    {"onset": 0.5, "label": "左", "duration": 0.25},
                    {"onset": 1.5, "label": "right", "duration": 0.0},
                ],
                ensure_ascii=False,
            ),
        )
        signal, warnings = load_record(self._record("safe.npz"))
        self.assertEqual(signal.ch_names, ["C3", "C4"])
        self.assertEqual([event.label for event in signal.events], ["左", "right"])
        self.assertEqual([event.onset for event in signal.events], [0.5, 1.5])
        self.assertEqual(warnings, [])

    def test_numeric_onsets_and_unicode_labels_load(self):
        path = self.base / "numeric.npz"
        np.savez_compressed(
            path,
            data=np.zeros((2, 20)),
            sfreq=100.0,
            ch_names=np.asarray(["C3", "C4"], dtype=str),
            units="uV",
            event_onsets=np.asarray([0.25, 0.75], dtype=float),
            event_labels=np.asarray(["left", "右"], dtype=str),
        )
        signal, _ = load_record(self._record("numeric.npz"))
        self.assertEqual([event.onset for event in signal.events], [0.25, 0.75])
        self.assertEqual([event.label for event in signal.events], ["left", "右"])

    def test_benign_object_events_are_refused_with_migration_hint(self):
        path = self.base / "legacy_events.npz"
        np.savez_compressed(
            path,
            data=np.zeros((2, 20)),
            sfreq=100.0,
            ch_names=np.asarray(["C3", "C4"], dtype=str),
            units="uV",
            # Harmless dicts, but they are stored as a pickle-backed object
            # array; ordinary ingestion must refuse them.
            events=np.asarray([{"onset": 1.0, "label": "left"}], dtype=object),
        )
        with self.assertRaises(IngestError) as caught:
            load_record(self._record("legacy_events.npz"))
        message = str(caught.exception)
        self.assertIn("migrate-npz", message)
        self.assertIn("--trust-local-file", message)

    def test_benign_object_channel_names_are_refused(self):
        path = self.base / "legacy_names.npz"
        np.savez_compressed(
            path,
            data=np.zeros((2, 20)),
            sfreq=100.0,
            ch_names=np.asarray(["C3", "C4"], dtype=object),
            units="uV",
        )
        with self.assertRaises(IngestError):
            load_record(self._record("legacy_names.npz"))

    def test_object_npy_is_refused(self):
        path = self.base / "legacy.npy"
        np.save(path, np.asarray([{"onset": 1.0}], dtype=object))
        (self.base / "legacy.json").write_text(
            json.dumps({"sfreq": 100.0, "ch_names": ["C3"]}), encoding="utf-8"
        )
        with self.assertRaises(IngestError) as caught:
            load_record(self._record("legacy.npy"))
        self.assertIn("refused", str(caught.exception))
        self.assertIn("migrate-npz only", str(caught.exception))

    def test_invalid_event_json_is_rejected(self):
        path = self.base / "bad_events.npz"
        np.savez_compressed(
            path,
            data=np.zeros((2, 20)),
            sfreq=100.0,
            ch_names=np.asarray(["C3", "C4"], dtype=str),
            units="uV",
            events="not json",
        )
        with self.assertRaises(IngestError) as caught:
            load_record(self._record("bad_events.npz"))
        self.assertIn("not valid JSON", str(caught.exception))

    def test_numeric_channel_names_are_rejected(self):
        path = self.base / "numeric_names.npz"
        np.savez_compressed(
            path,
            data=np.zeros((2, 20)),
            sfreq=100.0,
            ch_names=np.asarray([1, 2]),
            units="uV",
        )
        with self.assertRaises(IngestError) as caught:
            load_record(self._record("numeric_names.npz"))
        self.assertIn("Unicode strings", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
