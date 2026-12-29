"""Black-box plan approval, seed-diff and first-run gate tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from biosig.cli import main
from examples import eeg_optional_paired_demo as eeg
from tests._temp import workspace_temp_dir


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = workspace_temp_dir("review-")
        root = cls.root = Path(tmp.__enter__())
        cls.addClassCleanup(tmp.__exit__, None, None, None)
        env = patch.dict(os.environ, BIOSIG_SEEDS_DIR=str(root / "store"),
                         BIOSIG_RULES_DIR=str(root / "rules"))
        env.start()
        cls.addClassCleanup(env.stop)
        for i in range(2):
            eeg._write_record(root / f"eeg{i}.npz", f"s{i}", "background", 921 + i, seconds=12)
            row = {"signal_id": f"s{i}", "path": f"eeg{i}.npz", "modality_hint": "EEG"}
            payload = {"signals": [row]}
            if i == 0:
                payload["goal"] = "分析这份脑电"
            (root / f"data{i}.json").write_text(json.dumps(payload), encoding="utf-8")
        cls.request = root / "data0.json"
        cls.data = root / "data1.json"
        first = cls.cli("plan", "--request", cls.request)
        cls.preview = first["metadata"]["analysis_preview"]
        result = cls.cli("run", "--request", cls.request, "--out", root / "base",
                         "--confirm-plan", cls.preview["confirmation_token"], "--require-complete")
        cls.seed = result["analysis_seed"]["code"]

    @staticmethod
    def cli(*args, expected=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([*map(str, args), "--json"])
        if status != expected or not out.getvalue():
            raise AssertionError((args, status, out.getvalue()[:600], err.getvalue()[-600:]))
        return json.loads(out.getvalue())

    def change(self, patch):
        name = self.root / "change.json"
        name.write_text(json.dumps(patch), encoding="utf-8")
        return ["reuse", "--data", self.data, "--seed", self.seed, "--changes", name]

    def test_gate_precedes_output_and_execution(self):
        out = self.root / "reject"
        with patch("biosig.orchestrator.Orchestrator._execute_run", side_effect=AssertionError):
            pending = self.cli("run", "--request", self.request, "--out", out, expected=2)
            self.assertEqual(pending["status"], "needs_confirmation")
            self.assertTrue(pending["analysis_preview"]["requires_confirmation"])
            other = self.cli("run", "--request", self.data, "--out", out,
                             "--confirm-plan", self.preview["confirmation_token"], expected=2)
            self.assertNotEqual(other["analysis_preview"]["confirmation_token"],
                                self.preview["confirmation_token"])
        self.assertFalse(out.exists())

    def test_equal_and_changed_parameters(self):
        same = self.cli("reuse", "--data", self.data, "--seed", self.seed, "--check-only")
        self.assertFalse(same["analysis_preview"]["requires_confirmation"])
        self.assertEqual(same["analysis_seed"]["code"], self.seed)
        args = self.change({"seed": 112, "bandpass": {"EEG": [1, 40]}})
        changed = self.cli(*args, "--check-only")
        review = changed["analysis_preview"]
        self.assertFalse(review["requires_confirmation"])
        self.assertEqual(review["added"] + review["removed"], [])
        self.assertEqual({x["field"] for x in review["parameter_changes"]}, {"seed", "bandpass"})
        result = self.cli(*args, "--out", self.root / "params")
        self.assertEqual(result["analysis_seed"]["parent"]["code"], self.seed)
        self.assertEqual(result["analysis_seed"]["code"], changed["analysis_seed"]["code"])
        new = self.cli("reuse", "--data", self.data, "--seed", result["analysis_seed"]["code"], "--check-only")
        self.assertEqual(new["analysis_seed"], {k: v for k, v in result["analysis_seed"].items() if k != "file"})

    def test_dpss_replaces_welch_after_confirmation(self):
        args = self.change({"eeg_optional": {"multitaper": {"nw": 3, "k": 5}}})
        info = self.cli(*args, "--check-only")["analysis_preview"]
        self.assertTrue(info["requires_confirmation"])
        self.assertTrue(any("tf.multitaper" in x for x in info["added"]))
        self.assertTrue(any("tf.welch" in x for x in info["removed"]))
        out = self.root / "multitaper"
        self.cli(*args, "--out", out, "--confirm-plan", self.preview["confirmation_token"], expected=2)
        self.assertFalse(out.exists())
        result = self.cli(*args, "--out", out, "--confirm-plan", info["confirmation_token"])
        self.assertEqual(result["analysis_seed"]["code"], info["seed"])
        self.assertEqual(result["analysis_seed"]["parent"]["code"], self.seed)
        self.change({"eeg_optional": {"multitaper": None}})
        args[4] = info["seed"]
        back = self.cli(*args, "--check-only")["analysis_preview"]
        self.assertTrue(back["requires_confirmation"])
        self.assertEqual(back["removed"], info["added"])

    def test_add_method_without_implicit_stats(self):
        args = self.change({"add_methods": ["eeg.connectivity"]})
        info = self.cli(*args, "--check-only")["analysis_preview"]
        self.assertTrue(info["requires_confirmation"])
        self.assertTrue(any("feature.connectivity" in x for x in info["added"]))
        self.assertFalse(any("stats." in x for x in info["added"]))

    def test_extension_does_not_count_records_as_changes(self):
        result = self.cli("extend", "--from-run", self.root / "base",
                          "--add", self.data, "--check-only")
        info = result["analysis_preview"]
        self.assertFalse(info["requires_confirmation"])
        self.assertEqual(info["records"], 2)
