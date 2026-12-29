"""Label checks must finish before any computation, including study extensions."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from biosig import seeds
from biosig.capabilities.ml import _read_labels
from biosig.cli import main, _load_request
from biosig.contracts import SkipStep
from biosig.extension import extend
from biosig.label_alignment import AlignmentError, align
from biosig.orchestrator import Orchestrator
from biosig.reproduction import reproduce
from biosig.rules.store import RuleStore
from examples import eeg_optional_paired_demo as demo
from tests._temp import workspace_temp_dir


def read(path):
    return json.loads(path.read_bytes())


class LabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = workspace_temp_dir("label-")
        root = cls.root = Path(tmp.__enter__())
        cls.addClassCleanup(tmp.__exit__, None, None, None)
        env = patch.dict(os.environ, BIOSIG_SEEDS_DIR=str(root / "store"),
                         BIOSIG_RULES_DIR=str(root / "rules"))
        env.start()
        cls.addClassCleanup(env.stop)
        cls.engine = Orchestrator(rule_store=RuleStore(root / "rules"))
        cls.source = root / "base"
        demo.main(["--out", str(root / "demo"), "--with-seed-data"])
        req = _load_request(root / "demo/request.json")
        req.metadata["label_contract"] = {"aliases": {"tasks": {"calc": "arithmetic"}}}
        cls.engine.run(req, workdir=cls.source)
        cls.seed = seeds.read_file(next(cls.source.glob("BS-*.biosig.json")))

    def setUp(self):
        self.rows = read(self.root / "demo/new-data.json")["signals"]
        self.first = self.rows[0]
        with np.load(self.root / "demo" / self.first["path"], allow_pickle=False) as z:
            self.events = self.first["events"] = json.loads(str(z["events"]))
        self.report = {}

    def file(self, name, obj):
        path = self.root / "demo" / name
        path.write_text(json.dumps(obj), encoding="utf-8")
        return path

    def data(self):
        return self.file("case.json", {"signals": self.rows})

    def check(self, seed=None, **opts):
        self.report = {}
        return seeds.request_for(seed or self.seed, self.data(), report=self.report, **opts)

    def blocked(self, kind, status="error", **opts):
        with self.assertRaises(AlignmentError):
            self.check(**opts)
        self.assertEqual(self.report["status"], status, self.report)
        self.assertIn(kind, [i["kind"] for i in self.report["issues"]])
        return self.report.get("confirmation_token")

    def test_format_and_storage_order(self):
        self.rows.reverse()
        self.events.reverse()
        self.events[-1]["label"] = " BACKGROUND "
        self.first["metadata"]["task"] = " Background "
        req = self.check()
        self.assertEqual(self.report["status"], "ok")
        self.assertEqual(req.signals[-1].events[0].label, "background")
        self.assertEqual(req.signals[-1].metadata["task"], "background")
        self.assertEqual(len(self.report["normalized"]), 3)

    def test_unapproved_map_and_cli(self):
        self.rows[1]["metadata"]["task"] = "calc"
        self.events[0]["label"] = "rest"
        self.blocked("unknown_task", "needs_mapping", confirm="yes")
        self.assertEqual(self.report["suggestions"],
                         {"tasks": {"calc": "arithmetic"}, "events": {"rest": "background"}})
        out = self.root / "blocked"
        audit = self.root / "rejected.json"
        args = ["reuse", "--seed", self.seed["code"], "--data", str(self.data()), "--out", str(out),
                "--json", "--label-report", str(audit)]
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(args), 2)
        self.assertFalse(out.exists())
        self.assertEqual(json.loads(stdout.getvalue())["label_alignment"], read(audit))
        self.blocked("invalid_input", label_map=self.file("wrong.json", {"seed": "another"}))
        with self.assertRaises(AlignmentError):
            extend(self.engine, self.source, self.data(), out)
        self.assertFalse(out.exists())

    def test_accepted_map_replays(self):
        self.rows[1]["metadata"]["task"] = "math"
        self.events[0]["label"] = "rest"
        aliases = self.file("approved.json", {"events": {"rest": "background"}, "tasks": {"math": "arithmetic"}})
        out = self.root / "normalized"
        path = self.data()
        before = path.read_bytes()
        run = seeds.reuse(self.engine, self.seed, path, out, label_map=aliases)
        self.assertEqual(before, path.read_bytes())
        self.assertEqual(run.manifest.delivery_status, "complete")
        self.assertEqual(run.manifest.request.signals[0].events[0].label, "background")
        self.assertEqual(read(out / "approved_label_map.json")["seed"], self.seed["code"])
        self.assertEqual(read(out / "label_alignment.json")["status"], "ok")
        self.assertEqual(seeds.read_file(next(out.glob("BS-*.biosig.json"))), self.seed)
        for ext in ("html", "md"):
            self.assertIn("标签核对", (out / ("report." + ext)).read_text(encoding="utf-8"))
        result = reproduce(self.engine, out, self.root / "replayed")
        self.assertTrue(result["matched"], result["differences"])

    def test_confirmation_bound_to_batch(self):
        self.events[0]["label"], self.events[1]["label"] = "arithmetic", "background"
        token = self.blocked("order", "needs_confirmation")
        self.check(confirm=token)
        self.assertEqual(self.report["status"], "confirmed")
        self.events[0]["onset"] += .01
        new = self.blocked("order", "needs_confirmation", confirm=token)
        self.assertNotEqual(token, new)
        fixed = copy.deepcopy(self.seed)
        fixed["protocol"]["label_contract"]["order"] = "fixed"
        self.blocked("order", seed=fixed, confirm=new)

    def test_count_policy_and_missing_class(self):
        self.events.pop()
        self.blocked("count", "needs_confirmation")
        seed = copy.deepcopy(self.seed)
        contract = seed["protocol"]["label_contract"]
        contract.update(order="variable", count="fixed")
        self.blocked("count", seed=seed)
        contract["count"] = "variable"
        self.check(seed=seed)
        self.first["events"] = self.events[::2]
        self.blocked("missing_class", seed=seed)

    def test_pairing_and_time(self):
        self.events[0]["onset"] = 80
        self.blocked("out_of_bounds")
        self.events[0]["onset"] = "bad"
        self.blocked("invalid_time")
        self.events[0]["onset"] = .8
        self.first["metadata"]["task"] = "arithmetic"
        self.rows[1]["metadata"]["task"] = "background"
        self.blocked("task_hint", "needs_confirmation")
        self.rows.pop()
        self.blocked("pairing")

    def test_reference(self):
        refs = [{"signal_id": r["signal_id"], **r["metadata"]} for r in self.rows]
        refs[0]["events"] = copy.deepcopy(self.events)
        def reference():
            return self.file("experiment.json", {"signals": refs})
        refs[0]["events"][0]["onset"] += .003
        self.check(reference=reference())
        self.assertIn("reference_sha256", self.report)
        refs[0]["events"][0]["onset"] += .002
        self.blocked("reference_event", reference=reference(), confirm="anything")
        refs[0]["events"][0]["onset"] = .8
        refs[0]["events"][0]["label"] = "arithmetic"
        self.blocked("reference_event", reference=reference())
        refs[1]["task"] = "background"
        self.blocked("reference_task", reference=reference())
        refs.pop()
        self.blocked("invalid_input", reference=reference())

    def test_numeric_codes(self):
        seed = copy.deepcopy(self.seed)
        rule = next(r for r in seed["protocol"]["label_contract"]["event_rules"] if r["task"] == "background")
        rule["codes"] = {"1": "background", "2": "arithmetic"}
        self.blocked("code_missing", seed=seed)
        for e in self.events:
            e["value"] = 2 if e["label"] == "arithmetic" else 7
        # Both background records must have explicit numeric codes.
        self.rows[2]["events"] = copy.deepcopy(self.events)
        self.blocked("code_mismatch", "needs_mapping", seed=seed)
        self.check(seed=seed, label_map=self.file("codes.json", {"codes": {"7": "background"}}))

    def test_legacy_seed(self):
        seed = copy.deepcopy(self.seed)
        del seed["protocol"]["label_contract"]
        self.blocked("legacy_seed", "needs_confirmation", seed=seed)

    def test_cohort_id_integrity(self):
        path = self.root / "labels.csv"
        for rows in ("1,9\nsub-01,11", ",3", "1,nan", "1,"):
            path.write_text("ID,score\n" + rows, encoding="utf-8")
            with self.assertRaises(SkipStep):
                _read_labels(path, "score")
        path.write_text("ID,score\ns03,3\nA03,4", encoding="utf-8")
        self.assertEqual(_read_labels(path, "score")[0], {"s03": 3., "a03": 4.})
        request = self.check()
        request.metadata.update(cohort_labels_path=str(path), cohort_label_column="score")
        with self.assertRaisesRegex(AlignmentError, "s04"):
            align(request, self.seed)
        path.write_text("ID,score\ns04,4\ns03,3\ns05,6", encoding="utf-8")
        self.assertEqual(align(request, self.seed)["cohort"]["unused_labels"], 1)
