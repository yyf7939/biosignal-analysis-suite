"""Explicit trust migration for legacy pickle-backed NPZ files."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from uuid import uuid4

import numpy as np

from biosig.cli import main as cli_main
from biosig.contracts import SignalRecord
from biosig.ingest import IngestError, NpzMigrationError, load_record, migrate_npz


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NpzMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(__file__).resolve().parent / f".tmp-migrate-{uuid4().hex}"
        cls.base.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def _legacy(self, name: str = "legacy.npz", *, extra: bool = True, bad_key: bool = False) -> Path:
        path = self.base / name
        arrays = dict(
            data=np.arange(60.0).reshape(2, 30),
            sfreq=125.0,
            ch_names=np.asarray(["C3", "C4"], dtype=object),
            units="uV",
            events=np.asarray(
                [
                    {"onset": 1.5, "label": "left", "duration": 0.5, "metadata": {"score": 2}},
                    {"onset": 3.0, "label": "右", "duration": 0.0},
                ],
                dtype=object,
            ),
        )
        if extra:
            arrays["quality_note"] = np.asarray("ok")
        if bad_key:
            arrays["private"] = np.asarray([{"note": "benign object"}], dtype=object)
        np.savez_compressed(path, **arrays)
        return path

    def _run_cli(self, *args: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(["migrate-npz", *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_migrates_to_pickle_free_equivalent(self):
        source = self._legacy()
        target = self.base / "migrated.npz"
        before = _sha256(source)
        summary = migrate_npz(source, target)

        self.assertEqual(summary["events"], 2)
        self.assertTrue(summary["pickle_free"])
        self.assertEqual(_sha256(source), before)

        with np.load(target, allow_pickle=False) as payload:
            self.assertEqual(set(payload.files), {"data", "sfreq", "ch_names", "units", "events", "quality_note"})
            np.testing.assert_array_equal(payload["data"], np.arange(60.0).reshape(2, 30))
            self.assertEqual(float(payload["sfreq"]), 125.0)
            self.assertEqual(payload["ch_names"].tolist(), ["C3", "C4"])
            self.assertEqual(str(payload["units"]), "uV")
            events = json.loads(str(payload["events"]))
        self.assertEqual([e["label"] for e in events], ["left", "右"])
        self.assertEqual([e["onset"] for e in events], [1.5, 3.0])
        self.assertEqual(events[0]["metadata"], {"score": 2})

        signal, _ = load_record(SignalRecord("s", str(target), modality_hint="EEG"))
        self.assertEqual(signal.ch_names, ["C3", "C4"])
        self.assertEqual([event.label for event in signal.events], ["left", "右"])
        self.assertAlmostEqual(signal.events[0].duration, 0.5)

    def test_refuses_overwrite_and_keeps_existing_bytes(self):
        source = self._legacy("no_overwrite.npz")
        target = self.base / "existing.npz"
        target.write_bytes(b"existing output must survive")
        before = _sha256(target)
        with self.assertRaises(NpzMigrationError) as caught:
            migrate_npz(source, target)
        self.assertIn("refusing to overwrite", str(caught.exception))
        self.assertEqual(_sha256(target), before)

    def test_refuses_input_as_output(self):
        source = self._legacy("same_path.npz")
        with self.assertRaises(NpzMigrationError):
            migrate_npz(source, source)

    def test_unknown_object_array_is_refused_without_output(self):
        source = self._legacy("bad_key.npz", bad_key=True)
        target = self.base / "bad_key_out.npz"
        with self.assertRaises(NpzMigrationError) as caught:
            migrate_npz(source, target)
        self.assertIn("private", str(caught.exception))
        self.assertFalse(target.exists())

    def test_numeric_onsets_and_object_labels_are_migrated(self):
        source = self.base / "onsets.npz"
        np.savez_compressed(
            source,
            data=np.zeros((1, 10)),
            sfreq=100.0,
            ch_names=np.asarray(["C3"], dtype=str),
            units="uV",
            event_onsets=np.asarray([0.5, 1.5], dtype=float),
            event_labels=np.asarray(["left", "右"], dtype=object),
        )
        target = self.base / "onsets_out.npz"
        migrate_npz(source, target)
        signal, _ = load_record(SignalRecord("s", str(target), modality_hint="EEG"))
        self.assertEqual([event.onset for event in signal.events], [0.5, 1.5])
        self.assertEqual([event.label for event in signal.events], ["left", "右"])
        with np.load(target, allow_pickle=False) as payload:
            self.assertEqual(payload["event_labels"].dtype.kind, "U")

    def test_cli_requires_explicit_trust_flag(self):
        source = self._legacy("cli_untrusted.npz")
        target = self.base / "cli_untrusted_out.npz"
        code, _, stderr = self._run_cli("--input", str(source), "--out", str(target))
        self.assertEqual(code, 2)
        self.assertIn("--trust-local-file", stderr)
        self.assertFalse(target.exists())

    def test_cli_migrates_then_refuses_second_run(self):
        source = self._legacy("cli.npz")
        target = self.base / "cli_out.npz"
        code, stdout, _ = self._run_cli(
            "--input", str(source), "--out", str(target), "--trust-local-file"
        )
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertTrue(payload["pickle_free"])
        self.assertTrue(target.is_file())
        before = _sha256(target)

        code, _, stderr = self._run_cli(
            "--input", str(source), "--out", str(target), "--trust-local-file"
        )
        self.assertEqual(code, 2)
        self.assertIn("refusing to overwrite", stderr)
        self.assertEqual(_sha256(target), before)

    def test_migration_never_changes_input_file(self):
        source = self._legacy("immutable.npz")
        before = _sha256(source)
        target = self.base / "immutable_out.npz"
        migrate_npz(source, target)
        self.assertEqual(_sha256(source), before)

    def test_ordinary_loader_still_refuses_source_after_migration(self):
        source = self._legacy("still_refused.npz")
        migrate_npz(source, self.base / "still_refused_out.npz")
        with self.assertRaises(IngestError):
            load_record(SignalRecord("s", str(source), modality_hint="EEG"))


if __name__ == "__main__":
    unittest.main()
