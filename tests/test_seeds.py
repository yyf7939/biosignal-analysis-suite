"""Portable protocols must survive losing the run, request, data and registry."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from biosig import seeds
from biosig.cli import _load_request
from biosig.orchestrator import Orchestrator
from biosig.reproduction import reproduce
from biosig.rules.store import RuleStore
from examples import eeg_optional_paired_demo as demo
from tests._temp import workspace_temp_dir


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


class AnalysisSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = workspace_temp_dir("seed-")
        root = cls.root = Path(tmp.__enter__())
        cls.addClassCleanup(tmp.__exit__, None, None, None)
        env = patch.dict(os.environ, BIOSIG_SEEDS_DIR=str(root / "first-store"))
        env.start()
        cls.addClassCleanup(env.stop)
        cls.engine = Orchestrator(rule_store=RuleStore(root / "rules"))
        source = root / "first-data"
        demo.main(["--out", str(source)])
        request = _load_request(source / "request.json")
        request.goal += " private_subject_name"
        request.metadata["patient"] = "private_subject_name"
        baseline = root / "original"
        cls.engine.run(request, workdir=baseline)
        file = next(baseline.glob("BS-*.biosig.json"))
        cls.seed = seeds.read_file(file)
        cls.portable = root / "portable.biosig.json"
        shutil.copyfile(file, cls.portable)
        baseline.rename(root / "offline-run")
        source.rename(root / "offline-inputs")
        rows = []
        for i, subject in enumerate(("fresh03", "fresh04")):
            for j, task in enumerate(demo.EVENT_LABELS):
                name = f"{subject}_{task}"
                demo._write_record(root / (name + ".npz"), subject, task, 5100 + 10*i + j, seconds=10.0)
                rows.append({"signal_id": name, "modality_hint": "EEG", "path": name + ".npz",
                             "metadata": {"task": task, "subject_id": subject}})
        cls.data = write(root / "fresh.json", {"signals": rows})
        cls.changes = write(root / "change.json", {"eeg_optional": {"multitaper": {"nw": 2.5, "k": 4}}})

    def test_portable_seed_and_registry(self):
        text = self.portable.read_text(encoding="utf-8")
        for token in ("private_subject_name", "s01", "s02", ".npz", "subject_id", "first-data", "request_id"):
            self.assertNotIn(token, text)
        with patch.dict(os.environ, BIOSIG_SEEDS_DIR=str(self.root / "other-store")):
            store = seeds.SeedStore()
            self.assertEqual(store.entries(), [])
            seed = store.resolve(self.portable)
            preview = seeds.reuse(self.engine, seed, self.data)
            self.assertEqual(preview, seed)
            self.assertEqual(store.entries(), [])
            result = seeds.reuse(self.engine, seed, self.data, self.root / "independent")
            self.assertEqual(result.manifest.delivery_status, "complete")
            self.assertEqual(store.resolve(seed["code"].lower()), seed)
            self.assertEqual(len(store.entries()), 1)
            self.assertEqual([s.metrics["nperseg"] for s in result.manifest.steps
                              if s.capability == "tf.multitaper"], [192] * 4)
            self.assertEqual({r.signal_id for r in result.manifest.request.signals},
                             {r["signal_id"] for r in json.loads(self.data.read_text())["signals"]})

    def test_child_preserves_parent_and_replays(self):
        store = seeds.SeedStore()
        child_dir = self.root / "child"
        parent = store.resolve(self.seed["code"])
        predicted = seeds.reuse(self.engine, parent, self.data, changes=self.changes)
        with self.assertRaises(ValueError):
            store.resolve(predicted["code"])
        run = seeds.reuse(self.engine, parent, self.data, child_dir, self.changes)
        child = store.resolve(predicted["code"])
        self.assertEqual(child["version"], 2)
        self.assertEqual(child["parent"], seeds.summary(parent))
        self.assertEqual(store.resolve(parent["code"]), parent)
        self.assertEqual(child, seeds.reuse(self.engine, child, self.data))
        self.assertEqual([s.metrics["k"] for s in run.manifest.steps if s.capability == "tf.multitaper"], [4]*4)
        self.assertIn(child["code"], (child_dir / "report.html").read_text(encoding="utf-8"))
        replay = reproduce(self.engine, child_dir, self.root / "replay")
        self.assertTrue(replay["matched"], replay["differences"])

    def test_no_op_and_tampering(self):
        same = write(self.root / "same.json", {"seed": self.seed["protocol"]["config"]["seed"]})
        self.assertEqual(self.seed, seeds.reuse(self.engine, self.seed, self.data, changes=same))
        seed = json.loads(self.portable.read_bytes())
        seed["version"] += 1
        with self.assertRaisesRegex(ValueError, "校验"):
            seeds.SeedStore().register(seed)
        with self.assertRaises(ValueError):
            seeds.reuse(self.engine, self.seed, self.data, changes=write(self.root / "bad.json", {"path": "x"}))

    def test_incompatible_data_and_missing_pair(self):
        doc = json.loads(self.data.read_bytes())
        doc["signals"][0]["units"] = "V"
        with self.assertRaisesRegex(ValueError, "无法唯一匹配"):
            seeds.reuse(self.engine, self.seed, write(self.root / "wrong.json", doc))
        doc["signals"].pop()
        with self.assertRaisesRegex(ValueError, "配对"):
            seeds.reuse(self.engine, self.seed, write(self.root / "missing.json", doc))

    def test_read_only_registry_keeps_portable_copy(self):
        folder = self.root / "readonly"
        folder.mkdir()
        with patch.object(seeds.SeedStore, "register", side_effect=PermissionError("read only")):
            with self.assertWarnsRegex(RuntimeWarning, "登记失败"):
                path = seeds.publish(folder, self.seed)
        self.assertEqual(seeds.read_file(path), self.seed)

    def test_failed_analysis_never_registers(self):
        changes = write(self.root / "reject.json", {"epoch": {"reject_uv": 0.0000001}})
        preview = seeds.reuse(self.engine, self.seed, self.data, changes=changes)
        output = self.root / "incomplete"
        result = seeds.reuse(self.engine, self.seed, self.data, output, changes)
        self.assertNotEqual((result.manifest.status, result.manifest.delivery_status), ("success", "complete"))
        self.assertFalse(list(output.glob("BS-*.biosig.json")))
        with self.assertRaises(ValueError):
            seeds.SeedStore().resolve(preview["code"])
