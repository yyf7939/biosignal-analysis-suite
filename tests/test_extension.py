"""The same methods on a growing dataset, distinct from a byte-identical replay."""
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from biosig.cli import _load_request
from biosig.extension import extend, ExtensionError
from biosig.orchestrator import Orchestrator
from biosig.rules.store import RuleStore
from examples import eeg_optional_paired_demo as example
from tests._temp import workspace_temp_dir


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = workspace_temp_dir("append-")
        cls.root = Path(tmp.__enter__())
        cls.addClassCleanup(tmp.__exit__, None, None, None)
        cls.data = cls.root / "data"
        example.main(["--out", str(cls.data), "--with-additions"])
        cls.engine = Orchestrator(rule_store=RuleStore(cls.root / "rules"))
        cls.base = cls.root / "base"
        result = cls.engine.run(_load_request(cls.data / "request.json"), workdir=cls.base)
        if result.manifest.delivery_status != "complete":
            raise AssertionError(result.manifest.delivery_reasons)

    def check(self, **payload):
        path = self.data / "proposed.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return extend(self.engine, self.base, path, None)

    def rows(self):
        return read(self.data / "add.json")["signals"]

    def test_shorter_pair_keeps_windows_and_recalculates_population(self):
        state = self.base / "run_state.json"
        before = state.read_bytes()
        with patch.object(self.engine, "_execute_run", side_effect=AssertionError):
            preview = self.check(signals=self.rows())
        self.assertEqual(preview["total_records"], 6)
        self.assertEqual(set(preview["windows"].values()), {192})
        out = self.root / "extended"
        result = extend(self.engine, self.base, self.data / "add.json", out)
        self.assertEqual(state.read_bytes(), before)
        self.assertEqual(read(out / "extension.json"), preview)
        self.assertEqual(read(out / "paired_spectral.json")["valid_pairs"], 3)
        self.assertEqual(result.manifest.delivery_status, "complete")
        steps = result.manifest.steps
        self.assertEqual([s.metrics["nperseg"] for s in steps if s.capability == "tf.multitaper"], [192] * 6)
        self.assertEqual([s.metrics["n_pairs"] for s in steps if s.capability == "stats.max_t"], [3])
        self.assertEqual(sum(s.capability == "tf.itpc" for s in steps), 6)
        self.assertIn("新增 2 条", (out / "report.md").read_text(encoding="utf-8"))

    def test_missing_or_repeated_pair_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(ExtensionError, "配对"):
            self.check(signals=rows[:1])
        rows[1]["metadata"]["task"] = "background"
        with self.assertRaisesRegex(ExtensionError, "配对"):
            self.check(signals=rows)

    def test_no_parameter_injection_or_duplicate_file(self):
        with self.assertRaisesRegex(ExtensionError, "种子"):
            self.check(signals=self.rows(), seed=999)
        rows = self.rows()
        rows[0]["signal_id"] = "s01_background"
        with self.assertRaisesRegex(ExtensionError, "signal_id"):
            self.check(signals=rows)
        rows = self.rows()
        shutil.copyfile(self.data / "s01_background.npz", self.data / "copy.npz")
        rows[0]["path"] = "copy.npz"
        with self.assertRaisesRegex(ExtensionError, "内容"):
            self.check(signals=rows)

    def test_mismatched_sampling_rate_or_units(self):
        for field, value in (("sfreq", 250), ("units", "V")):
            rows = self.rows()
            rows[0][field] = value
            reason = "采样率" if field == "sfreq" else "单位"
            with self.subTest(field=field), self.assertRaisesRegex(ExtensionError, reason):
                self.check(signals=rows)

    def test_baseline_missing_or_changed(self):
        path = self.data / "s01_background.npz"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"x")
            with self.assertRaisesRegex(ExtensionError, "基准数据"):
                self.check(signals=self.rows())
        finally:
            path.write_bytes(original)

    def test_single_ecg_can_grow_without_a_pair(self):
        from tests.p18_persistence.test_persistence import _CliFixture
        import numpy as np

        fixture = _CliFixture(self.root)
        base = self.root / "ecg-base"
        self.engine.run(_load_request(fixture.request), workdir=base)
        with np.load(fixture.data, allow_pickle=False) as data:
            other = dict(data)
        other["data"] = other["data"] * 1.03
        np.savez(fixture.work / "second.npz", **other)
        additions = fixture.work / "add.json"
        additions.write_text(json.dumps({"signals": [
            {"signal_id": "second", "path": "second.npz", "modality_hint": "ECG"}
        ]}), encoding="utf-8")
        result = extend(self.engine, base, additions, self.root / "ecg-expanded")
        self.assertEqual(result.manifest.delivery_status, "complete")
        self.assertEqual(sum(s.capability == "feature.hrv" for s in result.manifest.steps), 2)
        self.assertEqual(len(list((result.workdir / "figures").glob("hrv*.png"))), 2)

    def test_parameter_drift_rejected(self):
        original = self.engine.plan_only

        def altered(*args, **kwargs):
            plan, dataset, effects = original(*args, **kwargs)
            next(s for s in plan.steps if s.capability == "filter.bandpass").params["order"] = 9
            return plan, dataset, effects

        with patch.object(self.engine, "plan_only", altered):
            with self.assertRaisesRegex(ExtensionError, "filter.bandpass"):
                self.check(signals=self.rows())
