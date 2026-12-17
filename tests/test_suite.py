"""Acceptance-oriented tests for the BioSignal Analysis Suite.

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import json
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np

from biosig.contracts import AnalysisRequest, Event, SignalRecord
from biosig.demo import build_demo_request, generate_demo_dataset
from biosig.identification import identify
from biosig.ingest import load_request
from biosig.intents import intent_ids
from biosig.orchestrator import Orchestrator
from biosig.registry import get_registry
from biosig.rules.engine import RuleEngine, SelectionContext
from biosig.rules.governance import RuleService
from biosig.rules.models import RuleRecord, RuleScope, RuleValidationError
from biosig.rules.store import RuleStore, RulesetSnapshot

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "rules" / "seed_rules.yaml"
TEST_TMP = ROOT / "runs" / "test-tmp"
TEST_TMP.mkdir(parents=True, exist_ok=True)


def _temp_dir() -> Path:
    path = TEST_TMP / f"case_{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextlib.contextmanager
def _workspace():
    path = _temp_dir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _temp_store(tmp: str) -> RuleStore:
    root = Path(tmp) / "rules"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(SEED, root / "seed_rules.yaml")
    store = RuleStore(root=root)
    return store


class IdentificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = _temp_dir()
        cls.dataset = generate_demo_dataset(cls.tmp / "data")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_three_modalities_are_identified(self):
        request = build_demo_request(self.dataset)
        dataset = load_request(request)
        result = identify(dataset.signals)
        found = {d.signal_id: d for d in result.streams}
        self.assertEqual(found["eeg01"].primary, "EEG")
        self.assertEqual(found["emg01"].primary, "EMG")
        self.assertEqual(found["ecg01"].primary, "ECG")
        for decision in found.values():
            self.assertGreater(decision.confidence, 0.5)

    def test_hint_conflict_is_surfaced(self):
        request = build_demo_request(self.dataset)
        dataset = load_request(request)
        eeg = next(s for s in dataset.signals if s.signal_id == "eeg01")
        decision = identify([eeg], {"eeg01": "ECG"}).streams[0]
        self.assertEqual(decision.primary, "EEG")
        self.assertTrue(any("conflicts" in line for line in decision.conflicts))


class PlanContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = _temp_dir()
        cls.dataset = generate_demo_dataset(cls.tmp / "data")
        cls.plan, _, _ = Orchestrator().plan_only(build_demo_request(cls.dataset))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_required_capabilities_are_present(self):
        caps = {step.capability for step in self.plan.steps}
        expected = {
            "qc.signal_quality",
            "filter.bandpass",
            "filter.notch",
            "artifact.ica",
            "epoch.fixed",
            "epoch.events",
            "feature.spectral",
            "feature.time_domain",
            "feature.connectivity",
            "causal.granger",
            "ml.train_eval",
            "dl.train_eval",
            "stats.permutation_test",
            "stats.trend",
            "feature.hrv",
            "feature.emg_fatigue",
            "viz.psd",
            "viz.hrv",
            "viz.fatigue",
            "report.export",
        }
        self.assertTrue(expected.issubset(caps), expected - caps)

    def test_qc_is_first_and_report_is_last(self):
        self.assertEqual(self.plan.steps[0].capability, "qc.signal_quality")
        self.assertEqual(self.plan.steps[-1].capability, "report.export")

    def test_all_step_references_resolve(self):
        registry = get_registry()
        produced = set()
        for step in self.plan.steps:
            for ref in step.inputs.values():
                if ref.startswith("source:"):
                    continue
                producer, port = ref.split(".", 1)
                self.assertIn(producer, {s.step_id for s in self.plan.steps})
                producer_spec = registry.spec(next(s.capability for s in self.plan.steps if s.step_id == producer))
                self.assertIn(port, producer_spec.output_ports)
            produced.add(step.step_id)

    def test_plan_pins_ruleset(self):
        self.assertTrue(self.plan.ruleset_version)
        self.assertTrue(self.plan.ruleset_hash.startswith("sha256:"))
        self.assertGreater(len(self.plan.rule_trace), 0)


class RuleGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _temp_dir()
        self.store = _temp_store(str(self.tmp))
        self.service = RuleService(
            self.store, get_registry(), intent_ids=intent_ids(), allow_auto_activation=False
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _payload(self, effect):
        return {
            "rule_id": "R-TEST-001",
            "version": "1",
            "title": "test",
            "description": "test",
            "status": "draft",
            "scope": {"modalities": ["EEG"], "intents": [], "stages": ["ml"], "dataset_tags": []},
            "when": {"modality": "EEG"},
            "then": [effect],
            "priority": 50,
            "evidence_level": "C",
            "evidence": {},
            "provenance": {"author": "test"},
            "risk": "low",
        }

    def test_bypass_effect_is_rejected(self):
        proposal = self.service.propose(
            self._payload({"effect": "replace_pipeline", "pipeline": "x"}), "tester", "bypass"
        )
        with self.assertRaises(RuleValidationError):
            self.service.validate(proposal.proposal_id)

    def test_protected_capability_cannot_be_forbidden(self):
        proposal = self.service.propose(
            self._payload({"effect": "forbid_step", "capability": "qc.signal_quality"}),
            "tester",
            "remove qc",
        )
        with self.assertRaises(RuleValidationError):
            self.service.validate(proposal.proposal_id)

    def test_same_precedence_conflict_applies_neither(self):
        rules = []
        for rule_id, model in (("R-CONFLICT-A", "logreg"), ("R-CONFLICT-B", "svm")):
            rules.append(
                RuleRecord(
                    rule_id=rule_id,
                    version="1",
                    title=rule_id,
                    description="",
                    status="active",
                    scope=RuleScope(modalities=["EEG"], intents=["eeg.motor_imagery"]),
                    when={"modality": "EEG", "intent": "eeg.motor_imagery"},
                    then=[{"effect": "set_param", "capability": "ml.train_eval", "params": {"model": model}}],
                    priority=50,
                    evidence_level="C",
                    created_at="2026-12-14T00:00:00+00:00",
                )
            )
        snapshot = RulesetSnapshot(
            version="test",
            hash="test",
            rules=rules,
            activation={"stage": "active", "percent": 100, "salt": "biosig"},
            manifest={},
            path=self.tmp,
        )
        engine = RuleEngine(snapshot)
        effects = engine.evaluate(
            SelectionContext(
                run_id="conflict",
                signal_id="eeg",
                modality="EEG",
                sfreq=250.0,
                n_channels=8,
                ch_names=["C3", "C4"],
                goal="MI",
                intent_ids=["eeg.motor_imagery"],
            )
        )
        self.assertTrue(effects.conflicts)
        self.assertTrue(effects.needs_review)
        self.assertNotIn("ml.train_eval", effects.params)

    def test_version_activation_rollback_and_audit(self):
        initial = self.store.load_active()
        rule = RuleRecord(
            rule_id="R-VERSION-TEST-001",
            version="1",
            title="version test",
            description="",
            status="active",
            scope=RuleScope(modalities=["EEG"]),
            when={"modality": "EEG"},
            then=[{"effect": "note", "text": "version test"}],
            priority=10,
            evidence_level="C",
            created_at="2026-12-14T00:00:00+00:00",
        )
        shadow = self.store.add_rules_as_version(
            [rule], note="shadow test", activate=True, stage="shadow", approved_by="tester"
        )
        self.assertNotEqual(shadow.version, initial.version)
        self.assertEqual(shadow.activation["stage"], "shadow")
        active = self.store.promote("active", approved_by="tester", note="promote")
        self.assertEqual(active.activation["stage"], "active")
        rolled = self.store.rollback(initial.version, approved_by="tester", note="rollback")
        self.assertEqual(rolled.version, initial.version)
        ok, message = self.store.verify_audit()
        self.assertTrue(ok, message)


class RuleEffectOnPlanTests(unittest.TestCase):
    def test_active_rule_changes_ml_parameter(self):
        with _workspace() as tmp:
            store = _temp_store(tmp)
            rule = RuleRecord(
                rule_id="R-EEG-MI-SVM-001",
                version="1",
                title="svm for high-density MI",
                description="",
                status="active",
                scope=RuleScope(modalities=["EEG"], intents=["eeg.motor_imagery"]),
                when={
                    "modality": "EEG",
                    "intent": "eeg.motor_imagery",
                    "n_channels_gte": 32,
                    "sfreq_gte": 200,
                },
                then=[{"effect": "set_param", "capability": "ml.train_eval", "params": {"model": "svm"}}],
                priority=65,
                evidence_level="B",
                created_at="2026-12-14T00:00:00+00:00",
            )
            store.add_rules_as_version([rule], note="test", activate=True, stage="active", approved_by="tester")
            channels = ["Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"] + [
                f"FC{i}" for i in range(1, 13)
            ] + [f"CP{i}" for i in range(1, 13)]
            channels = channels[:32]
            sfreq = 250.0
            n = int(sfreq * 20)
            rng = np.random.default_rng(3)
            data = rng.normal(scale=5.0, size=(len(channels), n))
            data[channels.index("O1")] += 8.0 * np.sin(2 * np.pi * 10 * np.arange(n) / sfreq)
            path = Path(tmp) / "eeg32.npz"
            events = [Event(onset=1.0 + i * 2.0, label=("left" if i % 2 else "right")) for i in range(8)]
            np.savez_compressed(
                path,
                data=data,
                sfreq=sfreq,
                ch_names=np.asarray(channels),
                units="uV",
                events=json.dumps([e.__dict__ for e in events]),
            )
            request = AnalysisRequest(
                request_id="rule_effect_test",
                goal="EEG 运动想象分类",
                signals=[SignalRecord(signal_id="eeg32", path=str(path))],
            )
            plan, _, _ = Orchestrator(rule_store=store).plan_only(request)
            ml_steps = [step for step in plan.steps if step.capability == "ml.train_eval"]
            self.assertTrue(ml_steps)
            self.assertEqual(ml_steps[0].params.get("model"), "svm")
            self.assertTrue(any(entry.rule_id == "R-EEG-MI-SVM-001" for entry in plan.rule_trace))


class EndToEndTests(unittest.TestCase):
    def test_demo_pipeline_produces_report_and_metrics(self):
        with _workspace() as tmp:
            tmp_path = Path(tmp)
            dataset = generate_demo_dataset(tmp_path / "data")
            store = _temp_store(tmp)
            request = build_demo_request(dataset)
            result = Orchestrator(rule_store=store).run(request, workdir=tmp_path / "run")
            self.assertEqual(result.manifest.status, "success", result.manifest.notes)
            report = result.store.get(result.manifest.outputs["report"])
            self.assertTrue(Path(report.markdown_path).exists())
            self.assertTrue(Path(report.html_path).exists())
            results = json.loads((tmp_path / "run" / "results.json").read_text(encoding="utf-8"))
            step_metrics = {s["step_id"]: s for s in results["steps"]}
            model_steps = [s for s in step_metrics.values() if s["capability"] == "ml.train_eval"]
            self.assertTrue(model_steps)
            self.assertGreater(model_steps[0]["metrics"]["accuracy"], 0.5)
            emg_steps = [s for s in step_metrics.values() if s["capability"] == "feature.emg_fatigue"]
            self.assertLess(emg_steps[0]["metrics"]["slopes"]["EMG1"]["slope_hz_per_s"], 0)
            hrv_steps = [s for s in step_metrics.values() if s["capability"] == "feature.hrv"]
            self.assertGreater(hrv_steps[0]["metrics"]["n_beats"], 10)


if __name__ == "__main__":
    unittest.main()