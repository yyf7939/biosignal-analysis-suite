"""End-to-end boundaries between optical request, recipe and delivery."""
import json
from pathlib import Path
import unittest

import numpy as np

from biosig import review, seeds
from biosig.contracts import AnalysisRequest, SignalRecord
from biosig.orchestrator import Orchestrator
from biosig.planner import PlanError
from biosig.provenance import collect_run_provenance
from biosig.rules.store import RuleStore
from tests._temp import workspace_temp_dir


class OpticalRoutingTests(unittest.TestCase):
    def setUp(self):
        tmp = workspace_temp_dir("fo-")
        self.base = Path(tmp.__enter__())
        self.addCleanup(tmp.__exit__, None, None, None)
        self.engine = Orchestrator(rule_store=RuleStore(self.base / "rules"))
        self.path = self.base / "rest_GLM.csv"
        self.sidecar = self.path.with_suffix(".json")
        t = np.arange(300) / 10
        np.savetxt(self.path, np.c_[t, 100 + np.sin(t * 7), 200 + np.cos(t * 7)],
                   header="time,C3,ECG", comments="", delimiter=",")
        self.info = dict(kind="intensity", units="a.u.", sfreq=10, dpf=6,
                         events=[dict(onset=1, label="GLM"), dict(onset=2, label="B")],
                         channels=[dict(source="S1", detector="D1", short=True,
                                        distance_mm=8, wavelength_nm=w) for w in (760, 850)])
        self.sidecar.write_text(json.dumps(self.info), encoding="utf-8")

    def request(self, goal, **options):
        return AnalysisRequest("f1", goal, [SignalRecord("s", str(self.path))],
                               metadata={"fnirs": options})

    def preview(self, request, parent=None, changed=False):
        plan, dataset, _ = self.engine.plan_only(request, protocol=parent)
        snap = self.engine.rule_store.load_active()
        prov, _ = collect_run_provenance(request, dataset, snap.version, snap.hash)
        seed = seeds.bind(plan, dataset, request, snap, "f1", seed=parent, changed=changed)
        return seed, review.preview(seed, request, prov, plan, parent=parent), prov

    def test_ordinary_events_and_electrode_names_do_not_trigger_specialties(self):
        plan, dataset, _ = self.engine.plan_only(self.request("分析这份静息态 fNIRS，有两种任务标记"))
        self.assertEqual([s.capability for s in plan.steps],
                         ["qc.signal_quality", "feature.fnirs_basic", "bundle.collect", "report.export"])
        self.assertEqual([m.intent_id for m in plan.intents.matches], ["fnirs.basic"])
        self.assertEqual(plan.steps[1].params, {"scope": "full", "requested": []})
        self.assertEqual(len(plan.steps[2].inputs), 5)
        self.assertEqual(dataset.signals[0].sfreq, 10)
        self.assertEqual(len(dataset.signals[0].events), 2)

    def test_opt_in_and_negation(self):
        for goal, scope in [("只看探头接触质量", "quality"), ("只做 QC", "quality"),
                            ("只做 ΔOD", "od"), ("只做 HbT", "hb"), ("只做统计", "stats"),
                            ("分析任务态 fNIRS，不做 GLM 或功能连接", "full")]:
            with self.subTest(goal=goal):
                plan, *_ = self.engine.plan_only(self.request(goal))
                self.assertEqual(plan.steps[1].params["scope"], scope)
        plan, *_ = self.engine.plan_only(self.request("基础分析，不做 SCI 和 MBLL"))
        self.assertEqual(set(plan.steps[1].params["exclude"]), {"sci", "hb", "hbt"})

    def test_specialties_require_explicit_selection(self):
        for goal, expected in [
            ("分析任务诱发的平均曲线", ["fnirs.block"]),
            ("只做任务 GLM，不做连接", ["fnirs.glm"]),
            ("要求短通道回归", ["fnirs.short"]),
            ("分析功能连接", ["fnirs.connectivity"]),
            ("只做动态功能连接", ["fnirs.dynamic"]),
            ("分析任务态 fNIRS，GLM 是事件标签", []),
            ("分析 fNIRS，是否支持 GLM？", []),
        ]:
            with self.subTest(goal=goal):
                plan, *_ = self.engine.plan_only(self.request(goal))
                self.assertEqual([s.capability for s in plan.steps if s.capability.startswith("fnirs.")],
                                 expected)
        with self.assertRaisesRegex(PlanError, "fNIRS"):
            self.engine.plan_only(self.request("只做不存在的方法"))

    def test_explicit_limits_override_specialty_config(self):
        request = self.request("只做任务 GLM，不做推断")
        request.metadata["fnirs_advanced"] = {"glm": {"inference": True}, "block": {}, "graph": {}}
        request.intent_hints = ["fnirs.alff"]
        plan, *_ = self.engine.plan_only(request)
        self.assertEqual(plan.metadata["fnirs_advanced"], {"glm": {}})
        self.assertEqual(plan.steps[1].params["scope"], "prepare")
        request.goal = "只做基础分析，不要做任何进阶分析"
        plan, *_ = self.engine.plan_only(request)
        self.assertFalse(any(s.capability.startswith("fnirs.") for s in plan.steps))

    def test_bad_parameters_fail_before_execution(self):
        for options in (dict(dpf=True), dict(bandpass=[1, 5]), dict(detrend=1), dict(glm=True)):
            with self.assertRaises(PlanError):
                self.engine.plan_only(self.request("基础分析", **options))

    def test_confirmation_covers_sidecar_even_if_only_whitespace_changes(self):
        r = self.request("分析")
        seed, first, prov = self.preview(r)
        self.assertIn("fnirs_sidecar", {f["role"] for f in prov["inputs"][0]["files"]})
        self.assertIn("MBLL", " ".join(review.render(first)))
        self.sidecar.write_text(json.dumps(self.info, indent=2), encoding="utf-8")
        seed2, second, _ = self.preview(r)
        self.assertEqual(seed["code"], seed2["code"])
        self.assertNotEqual(first["confirmation_token"], second["confirmation_token"])

    def test_reuse_and_method_changes(self):
        seed, first, _ = self.preview(self.request("只做 HbT", dpf=6, bandpass=[]))
        self.assertTrue(first["requires_confirmation"])
        manifest = self.base / "data.json"
        manifest.write_text(json.dumps({"signals": [{"signal_id": "new", "path": str(self.path)}]}))
        r = seeds.request_for(seed, manifest)
        same, preview, _ = self.preview(r, seed)
        self.assertEqual(same["code"], seed["code"])
        self.assertFalse(preview["requires_confirmation"])
        self.assertEqual(same["protocol"]["config"]["selection"]["fnirs"]["scope"], "hb")
        r.metadata["fnirs"]["dpf"] = 5
        _, preview, _ = self.preview(r, seed, changed=True)
        self.assertFalse(preview["requires_confirmation"])
        r.metadata["fnirs"]["bandpass"] = [0.05, 0.2]
        _, preview, _ = self.preview(r, seed, changed=True)
        self.assertTrue(preview["requires_confirmation"])

    def test_optical_profile_cannot_change_under_seed(self):
        r = self.request("基础分析")
        seed, *_ = self.preview(r)
        for patch in (dict(history=["filtered"]), dict(dpf=4), dict(kind="od", units="OD"),
                      dict(channels=[dict(c, distance_mm=30) for c in self.info["channels"]])):
            self.sidecar.write_text(json.dumps({**self.info, **patch}), encoding="utf-8")
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "fNIRS 种子"):
                self.preview(r, seed)
