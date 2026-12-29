"""End-to-end reproduction checks. No external datasets or saved models needed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch, Mock

from biosig.cli import _load_request
from biosig.identification import identify
from biosig.orchestrator import Orchestrator, ResumeError
from biosig.reproduction import ReproductionError, reproduce
from biosig.rules.store import RuleStore
from tests._temp import workspace_temp_dir
from tests.p18_persistence.test_persistence import _CliFixture


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = workspace_temp_dir("repro-")
        cls.fixture = _CliFixture(Path(temp.__enter__()))
        cls.addClassCleanup(temp.__exit__, None, None, None)
        cls.work = cls.fixture.work
        cls.base = cls.work / "baseline"
        cls.engine = Orchestrator(rule_store=RuleStore(cls.work / "rules"))
        with patch.dict(os.environ, PYTHONHASHSEED="1"):
            run = cls.fixture.cli("run", "--request", "request.json", "--out", "baseline", "--require-complete")
        if run.returncode:
            raise AssertionError(run.stderr)

    def test_recompute_in_new_process_with_original_rules(self):
        state = self.base / "run_state.json"
        before = state.read_bytes()
        active = self.work / "rules" / "active.json"
        original = active.read_bytes()
        try:
            # A new default activation must not leak into an archived run.
            current = json.loads(original)
            current["activation"] = {"stage": "shadow", "percent": 0, "salt": "other"}
            active.write_text(json.dumps(current), encoding="utf-8")
            with patch.dict(os.environ, PYTHONHASHSEED="82"):
                run = self.fixture.cli("reproduce", "--from-run", "baseline", "--out", "repeat", "--json")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads(run.stdout)
            self.assertTrue(report["matched"])
            self.assertEqual(report["reference_sha256"], report["candidate_sha256"])
            self.assertEqual(report["groups"]["reports"]["matched"], 2)
            self.assertGreater(report["groups"]["svg"]["matched"], 0)
            self.assertGreater(report["groups"]["npy"]["matched"], 0)
            self.assertEqual(report["seed"], 23)
            self.assertEqual(state.read_bytes(), before)
            new = json.loads((self.work / "repeat/run_state.json").read_bytes())
            self.assertEqual(new["routing_id"], "baseline")
            self.assertEqual(new["run_id"], "repeat")
            self.assertEqual(new["activation"], json.loads(before)["activation"])
            self.assertEqual(json.loads(active.read_bytes()), current)
        finally:
            active.write_bytes(original)

    def test_changed_file_rejected_before_execution(self):
        original = self.fixture.data.read_bytes()
        try:
            # NPZ remains readable with a trailing byte, but has a different hash.
            self.fixture.data.write_bytes(original + b"x")
            with patch.object(self.engine, "_execute_run", side_effect=AssertionError):
                with self.assertRaisesRegex(ReproductionError, "inputs_sha256"):
                    reproduce(self.engine, self.base, self.work / "changed")
        finally:
            self.fixture.data.write_bytes(original)

    def test_original_damage_and_legacy_runs(self):
        copy = self.work / "damaged"
        shutil.copytree(self.base, copy)
        dest = self.work / "refused"
        blob = next((copy / "blobs").glob("*.npy"))
        raw = blob.read_bytes()
        blob.unlink()
        with self.assertRaisesRegex(ReproductionError, "blobs/"):
            reproduce(self.engine, copy, dest)
        blob.write_bytes(raw)
        state = copy / "run_state.json"
        original = json.loads(state.read_bytes())
        original["request"]["seed"] += 1
        state.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ReproductionError, "request changed"):
            reproduce(self.engine, copy, dest)
        original.pop("reproduction_sha256")
        state.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ReproductionError, "new baseline"):
            reproduce(self.engine, copy, dest)
        self.assertFalse(dest.exists())

    def test_report_drift_has_exit_two(self):
        # Inject a genuine candidate-side change before its inventory is frozen.
        from biosig.reproduction import freeze_run

        def modified(root, state):
            with (root / "report.md").open("a", encoding="utf-8") as report:
                report.write("\nchanged interpretation\n")
            freeze_run(root, state)

        with patch("biosig.orchestrator.freeze_run", modified):
            result = reproduce(self.engine, self.base, self.work / "drift")
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(result["differences"], ["report.md"])
        self.assertFalse(result["matched"])

    def test_external_model_permission_is_not_inherited(self):
        external = self.work / "example.joblib"
        external.write_bytes(b"never deserialized")
        source = self.work / "trusted"
        self.engine.run(_load_request(self.fixture.request), workdir=source, trusted_model_paths=[str(external)])
        with self.assertRaisesRegex(ResumeError, "trust-model"):
            reproduce(self.engine, source, self.work / "untrusted")
        external.write_bytes(b"changed")
        with self.assertRaises(ResumeError):
            reproduce(self.engine, source, self.work / "untrusted", [str(external)])

    def test_no_overwrite_or_nested_output(self):
        for out in (self.base, self.base / "child", self.work):
            with self.subTest(out=out), self.assertRaises((ReproductionError, RuntimeError)):
                reproduce(self.engine, self.base, out)

    def test_tied_modalities_follow_input_order(self):
        for order in (["EEG", "EMG", "ECG"], ["ECG", "EMG", "EEG"]):
            signals = [Mock(signal_id=m) for m in order]
            decisions = [Mock(primary=m, needs_confirmation=False) for m in order]
            with patch("biosig.identification.identify_signal", side_effect=decisions):
                self.assertEqual(identify(signals).recording_primary, order[0])
