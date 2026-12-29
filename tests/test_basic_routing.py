"""Planning contracts for explicit specialty analysis and basic summaries."""
import unittest
from pathlib import Path

from biosig.contracts import AnalysisRequest, SignalRecord
from biosig.demo import generate_demo_dataset
from biosig.intents import resolve_intents
from biosig.orchestrator import OrchestrationError, Orchestrator
from biosig.paired import is_paired_request
from biosig.planner import PlanError
from biosig.rules.store import RuleStore
from tests._temp import workspace_temp_dir


class BasicRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = workspace_temp_dir("basic-routing-")
        cls.root = Path(temp.__enter__())
        cls.addClassCleanup(temp.__exit__, None, None, None)
        cls.files = generate_demo_dataset(cls.root / "data")["files"]
        cls.engine = Orchestrator(rule_store=RuleStore(cls.root / "rules"))

    def plan(self, modality, goal, *, hints=(), **metadata):
        signal = SignalRecord("s", self.files[modality.lower()], modality_hint=modality,
                              metadata={"task": "motor_imagery" if modality == "EEG" else "fatigue"})
        request = AnalysisRequest("routing", goal, [signal], intent_hints=list(hints), metadata=metadata)
        plan, _, _ = self.engine.plan_only(request)
        self.assertEqual(plan.steps[0].capability, "qc.signal_quality")
        self.assertEqual(plan.steps[-1].capability, "report.export")
        return plan, [s.capability for s in plan.steps]

    def test_only_the_signal_modality_is_needed_for_basic(self):
        for m, expected in {
            "EEG": {"feature.eeg_basic", "tf.welch", "viz.topomap", "artifact.ica"},
            "EMG": {"feature.emg_basic", "tf.hilbert", "viz.psd"},
            "ECG": {"feature.hrv", "viz.hrv"},
        }.items():
            with self.subTest(modality=m):
                plan, caps = self.plan(m, f"帮我分析 {m} 信号", task="erp", bids_task="motor_imagery")
                self.assertFalse(set(caps) & {"feature.emg_fatigue", "feature.emg_onset", "feature.erp",
                                               "feature.ecg_morphology", "epoch.events"})
                self.assertFalse(any(c.startswith(("ml.", "dl.", "stats.")) for c in caps))
                self.assertTrue(expected <= set(caps), expected - set(caps))
                if m == "ECG":
                    self.assertTrue(next(s.params["basic"] for s in plan.steps if s.capability == "feature.hrv"))

    def test_aliases(self):
        for m, alias in (("EEG", "脑电基础"), ("EMG", "emg basic"), ("ECG", "ecg.basic")):
            ids = {i.intent_id for i in resolve_intents("分析", [m], [alias]).matches}
            self.assertIn(m.lower() + ".basic", ids)

    def test_descriptions_negation_and_rules_do_not_authorize_methods(self):
        plan, caps = self.plan("EEG", "运动想象数据的基础分析，不做因果、ERP 和功能连接")
        self.assertNotIn("eeg.motor_imagery", [m.intent_id for m in plan.intents.matches])
        self.assertFalse(set(caps) & {"causal.granger", "feature.connectivity", "ml.train_eval", "feature.erp"})
        _, caps = self.plan("EMG", "肌电包络与中值频率，跳过疲劳分析")
        self.assertFalse({"feature.emg_fatigue", "feature.emg_onset"} & set(caps))

    def test_specialties_add_to_full_without_unrequested_tests(self):
        for m, goal, basic, specialty in [
            ("EEG", "ERP", "feature.eeg_basic", "feature.erp"),
            ("EEG", "运动想象分类", "feature.eeg_basic", "ml.train_eval"),
            ("EMG", "肌肉疲劳", "feature.emg_basic", "feature.emg_fatigue"),
            ("EMG", "激活起始", "feature.emg_basic", "feature.emg_onset"),
            ("ECG", "心电形态", "feature.hrv", "feature.ecg_delineation"),
        ]:
            with self.subTest(goal=goal):
                _, caps = self.plan(m, goal)
                self.assertEqual(caps.count(basic), 1)
                self.assertEqual(caps.count(specialty), 1)
                self.assertFalse(set(caps) & {"dl.train_eval", "dl.cnn", "ml.spatial_eval",
                                               "stats.trend", "stats.permutation_test", "feature.fooof"})
                self.assertEqual(caps.count("qc.signal_quality"), 1)

    def test_only_and_reused_spectral_port(self):
        _, caps = self.plan("EEG", "只做 ERP")
        self.assertIn("feature.erp", caps)
        self.assertFalse(set(caps) & {"feature.eeg_basic", "tf.welch", "viz.topomap"})
        plan, caps = self.plan("EEG", "静息频谱参数化", eeg_optional={"multitaper": {}})
        self.assertEqual(caps.count("tf.multitaper"), 1)
        self.assertNotIn("tf.welch", caps)
        spectrum = next(s for s in plan.steps if s.capability == "tf.multitaper")
        self.assertTrue(all(s.inputs["spectral"] == spectrum.step_id + ".spectral" for s in plan.steps
                            if s.capability in {"viz.psd", "viz.topomap", "feature.fooof"}))

    def test_connection_methods_keep_individual_scope(self):
        for goal, expected in [
            ("只做 PLV，不做相干", ["plv"]),
            ("只做虚部相干和普通相干", ["coherence", "imag_coherence"]),
            ("只做虚部相干，不做普通相干", ["imag_coherence"]),
        ]:
            with self.subTest(goal=goal):
                plan, caps = self.plan("EEG", goal)
                self.assertNotIn("feature.eeg_basic", caps)
                self.assertCountEqual([s.params["method"] for s in plan.steps
                                       if s.capability == "feature.connectivity"], expected)

    def test_specialist_scope_and_conflicts(self):
        for goal, ersp in [("只做 STFT 和 ERSP", True), ("只做 STFT，不做 ERSP", False)]:
            with self.subTest(goal=goal):
                _, caps = self.plan("EEG", goal)
                self.assertEqual(caps.count("tf.stft"), 1)
                self.assertEqual(caps.count("tf.ersp"), int(ersp))
        with self.assertRaisesRegex(PlanError, "冲突"):
            self.plan("EEG", "不做 STFT", signal_methods={"stft": {}})
        with self.assertRaisesRegex(PlanError, "biosig stats"):
            self.plan("EEG", "只做 Spearman 相关")

    def test_mentions_and_explicit_parameters(self):
        _, caps = self.plan("EEG", "支持 STFT 吗？历史做过 DFA，文件名 DPSS.edf，事件标签为 PLV")
        self.assertFalse({"tf.stft", "tf.multitaper", "feature.dfa", "feature.connectivity"} & set(caps))
        for method, field in [("ITPC", "freqs_hz"), ("DFA", "scales_s"), ("max-T", "contrast")]:
            with self.subTest(method=method), self.assertRaisesRegex(PlanError, field):
                self.plan("EEG", "计算 " + method)
        implicit, _ = self.plan("EEG", "静息频谱 DPSS")
        explicit, _ = self.plan("EEG", "静息频谱", eeg_optional={"multitaper": {}})
        self.assertEqual(implicit.metadata["eeg_optional"], explicit.metadata["eeg_optional"])
        self.assertEqual([(s.capability, s.params) for s in implicit.steps],
                         [(s.capability, s.params) for s in explicit.steps])

    def test_training_and_model_authorization_are_separate(self):
        with self.assertRaisesRegex(PlanError, "allow_training"):
            self.plan("EEG", "只做 FBCSP")
        model = self.root / "external.joblib"
        other = self.root / "other.joblib"
        model.touch()
        other.touch()
        request = AnalysisRequest("trust", "只做外部验证",
                                  [SignalRecord("s", self.files["eeg"], modality_hint="EEG")],
                                  metadata={"external_model_path": str(model), "signal_methods": {
                                      "external_validate": {"classes": ["left", "right"],
                                                            "feature_names": ["C3_mean"]}}})
        out = self.root / "must-not-start"
        for paths in ([], [str(other)]):
            with self.subTest(paths=paths), self.assertRaisesRegex(OrchestrationError, "trust-model"):
                self.engine.run(request, workdir=out, trusted_model_paths=paths)
            self.assertFalse(out.exists())

    def test_only_mav(self):
        plan, caps = self.plan("EMG", "只做 MAV")
        self.assertNotIn("tf.hilbert", caps)
        self.assertNotIn("viz.psd", caps)
        step = next(s for s in plan.steps if s.capability == "feature.emg_basic")
        self.assertEqual(step.params["metrics"], ["mav"])
        bundle = next(s for s in plan.steps if s.capability == "bundle.collect")
        self.assertNotIn(step.step_id + ".spectral", bundle.inputs.values())

    def test_labels_alone_do_not_start_pairing(self):
        records = [SignalRecord(t, t + ".npz", modality_hint="EEG", metadata={"task": t, "subject_id": "1"})
                   for t in ("background", "arithmetic")]
        req = AnalysisRequest("test", "EEG", records)
        self.assertFalse(is_paired_request(req))
        req.goal = "配对分析"
        self.assertTrue(is_paired_request(req))
        req.goal = "不做配对"
        self.assertFalse(is_paired_request(req))
