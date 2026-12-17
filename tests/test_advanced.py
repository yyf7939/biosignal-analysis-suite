"""Smoke/acceptance tests for the capabilities added for real-data delivery."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np

from biosig.contracts import (
    AnalysisRequest,
    Event,
    FeatureSet,
    RunContext,
    Signal,
    SignalRecord,
)
from biosig.demo import build_demo_request, generate_demo_dataset
from biosig.formats import read_bids, read_edf, read_wfdb, write_bdf, write_bids, write_edf, write_wfdb
from biosig.identification import identify
from biosig.ingest import load_request
from biosig.orchestrator import TRUSTED_MODEL_INPUTS_KEY
from biosig.registry import get_registry

DATA = Path("runs/test-advanced-data")
REQ = None
DATASET = None
CTX = None
EEG = None
EMG = None
ECG = None
EPOCHS = None


def _ctx(request):
    return RunContext(
        run_id="test_advanced",
        request=request,
        workdir="runs/test-advanced-run",
        seed=42,
        ruleset_version="test",
        ruleset_hash="test",
    )


def _run(cap, inputs, params=None):
    return get_registry().get(cap).run(CTX, inputs, params or {})


def setUpModule():
    global REQ, DATASET, CTX, EEG, EMG, ECG, EPOCHS
    DATASET = generate_demo_dataset(DATA)
    REQ = build_demo_request(DATASET)
    loaded = load_request(REQ)
    CTX = _ctx(REQ)
    decisions = {d.signal_id: d.primary for d in identify(loaded.signals).streams}
    for sig in loaded.signals:
        sig.modality = decisions.get(sig.signal_id, "UNKNOWN")
    EEG = next(s for s in loaded.signals if s.signal_id == "eeg01")
    EMG = next(s for s in loaded.signals if s.signal_id == "emg01")
    ECG = next(s for s in loaded.signals if s.signal_id == "ecg01")
    x = _run("filter.bandpass", {"signal": EEG}, {"l_freq": 0.5, "h_freq": 45.0, "order": 4}).outputs["signal"]
    x = _run("filter.notch", {"signal": x}, {"freq": 50.0, "q": 30.0}).outputs["signal"]
    x = _run("preprocess.reference", {"signal": x}, {"method": "average"}).outputs["signal"]
    EPOCHS = _run(
        "epoch.events",
        {"signal": x},
        {"tmin": -0.5, "tmax": 1.5, "baseline": [-0.2, 0.0], "reject_uv": 150},
    ).outputs["epochs"]


class FormatTests(unittest.TestCase):
    def test_edf_bdf_wfdb_bids_roundtrip(self):
        root = DATA / "formats"
        root.mkdir(parents=True, exist_ok=True)
        signal = Signal(
            data=np.random.default_rng(1).normal(size=(4, 500)) * 10,
            sfreq=250,
            ch_names=["Fp1", "Fp2", "C3", "C4"],
            units="uV",
            modality="EEG",
            signal_id="fmt",
            events=[Event(1.0, "left")],
        )
        write_edf(root / "a.edf", signal)
        read_edf(root / "a.edf", SignalRecord(signal_id="fmt", path=str(root / "a.edf")))
        write_bdf(root / "a.bdf", signal)
        read_edf(root / "a.bdf", SignalRecord(signal_id="fmt", path=str(root / "a.bdf")))
        write_wfdb(root / "w", signal)
        wfdb_signal, _ = read_wfdb(root / "w.hea", SignalRecord(signal_id="fmt", path=str(root / "w.hea")))
        self.assertEqual(wfdb_signal.data.shape, (4, 500))
        write_bids(root / "bids", [signal], subject="01", task="rest")
        bids_signals, _ = read_bids(root / "bids")
        self.assertEqual(len(bids_signals), 1)
        self.assertEqual(bids_signals[0].sfreq, 250)
        self.assertEqual(bids_signals[0].ch_names, ["Fp1", "Fp2", "C3", "C4"])

    def test_load_request_bids(self):
        root = DATA / "bids-load"
        write_bids(root, [EEG], subject="02", task="rest")
        request = AnalysisRequest(
            request_id="bids_load",
            goal="EEG 静息态分析",
            signals=[SignalRecord(signal_id="bids", path=str(root))],
        )
        loaded = load_request(request)
        self.assertEqual(len(loaded.signals), 1)
        self.assertGreater(loaded.signals[0].n_samples, 0)


class ClinicalAndSourceTests(unittest.TestCase):
    def test_sleep_stage(self):
        result = _run("sleep.stage", {"signal": EEG}, {"epoch_s": 30}).outputs["sleep"]
        self.assertGreater(len(result.stages), 0)
        self.assertTrue(set(result.stages).issubset({"Wake", "N1", "N2", "N3", "REM"}))

    def test_seizure_detect(self):
        result = _run("seizure.detect", {"signal": EEG}, {"window_s": 2, "step_s": 0.5, "threshold_z": 3}).outputs["seizure"]
        self.assertGreater(len(result.scores), 0)

    def test_source_localization(self):
        result = _run("source.locate", {"signal": EEG}, {"method": "sloreta", "n_sources": 64}).outputs["source"]
        self.assertEqual(result.data.shape[0], 64)
        self.assertTrue(np.all(np.isfinite(result.data)))

    def test_new_intent_templates(self):
        from biosig.orchestrator import Orchestrator

        for goal, expected in [
            ("EEG 睡眠分期", "sleep.stage"),
            ("EEG 癫痫检测", "seizure.detect"),
            ("EEG 源定位", "source.locate"),
            ("EEG 微状态", "feature.microstates"),
            ("EEG aperiodic 1/f", "feature.fooof"),
        ]:
            request = AnalysisRequest(
                request_id="plan_" + expected.replace(".", "_"),
                goal=goal,
                signals=[SignalRecord(signal_id="eeg01", path=str(DATA / "eeg_motor_imagery.npz"))],
            )
            plan, _, _ = Orchestrator().plan_only(request)
            self.assertIn(expected, {step.capability for step in plan.steps})


class SpatialAndArtifactTests(unittest.TestCase):
    def test_spatial_preprocessing(self):
        _run("preprocess.bad_channels", {"signal": EEG}, {"method": "nearest"})
        _run("preprocess.rest", {"signal": EEG}, {"n_sources": 64})
        _run("preprocess.csd", {"signal": EEG}, {"neighbors": 3})

    def test_asr_and_iclabel(self):
        asr = _run("artifact.asr", {"signal": EEG}, {"calibration_s": 5, "cutoff": 5, "window_s": 0.5})
        self.assertEqual(asr.outputs["signal"].data.shape, EEG.data.shape)
        lab = _run("artifact.iclabel", {"signal": EEG}, {"threshold": 0.6, "max_remove": 2})
        self.assertIn("components", lab.outputs["labels"])

    def test_spatial_eval(self):
        result = _run("ml.spatial_eval", {"epochs": EPOCHS}, {"method": "csp", "n_components": 4, "cv": 5})
        self.assertIn("accuracy", result.outputs["model"].metrics)


class SpectralNetworkTests(unittest.TestCase):
    def test_fooof_and_microstates(self):
        spectral = _run("tf.welch", {"signal": EEG}, {"nperseg": 512}).outputs["spectral"]
        fooof = _run("feature.fooof", {"spectral": spectral}, {})
        self.assertIn("aperiodic_exponent", fooof.outputs["features"].feature_names)
        micro = _run("feature.microstates", {"epochs": EPOCHS}, {"n_states": 4})
        self.assertIn("transition_rate", micro.outputs["features"].feature_names)

    def test_network_and_cluster(self):
        features = _run("feature.spectral", {"epochs": EPOCHS}, {"bands": {"alpha": [8, 13]}, "relative": True}).outputs["features"]
        _run("stats.cluster_permutation", {"features": features}, {"n_permutations": 50})
        conn = _run("feature.connectivity", {"epochs": EPOCHS}, {"method": "wpli", "band": [8, 13]}).outputs["connectivity"]
        _run("feature.graph_metrics", {"connectivity": conn}, {"density": 0.3})
        _run("stats.connectivity_test", {"epochs": EPOCHS, "connectivity": conn}, {"method": "wpli", "band": [8, 13], "n_permutations": 5})
        _run("feature.directed_connectivity", {"epochs": EPOCHS}, {"method": "psi", "channels": ["C3", "C4"], "maxlag": 5})

    def test_causal_discovery(self):
        result = _run("causal.discovery", {"epochs": EPOCHS}, {"method": "pcmci", "maxlag": 3})
        self.assertEqual(result.outputs["causal"].matrix.shape, (8, 8))


class EMGECGTests(unittest.TestCase):
    def test_emg_advanced(self):
        emg = _run("filter.bandpass", {"signal": EMG}, {"l_freq": 20, "h_freq": 450, "order": 4}).outputs["signal"]
        emg = _run("filter.notch", {"signal": emg}, {"freq": 50, "q": 30}).outputs["signal"]
        _run("feature.emg_onset", {"signal": emg}, {"baseline_s": 1, "threshold_sd": 3})
        _run("feature.emg_mvc", {"signal": emg}, {"mvc_uv": 100})
        hd = Signal(
            data=np.random.default_rng(2).normal(size=(4, 2000)) * 5,
            sfreq=1000,
            ch_names=["EMG1", "EMG2", "EMG3", "EMG4"],
            units="uV",
            modality="EMG",
            signal_id="hd",
        )
        result = _run("feature.hd_emg", {"signal": hd}, {"n_components": 2})
        self.assertIn("n_motor_units", result.outputs["features"].feature_names)

    def test_ecg_and_aami(self):
        ecg = _run("filter.bandpass", {"signal": ECG}, {"l_freq": 0.5, "h_freq": 40, "order": 4}).outputs["signal"]
        ecg = _run("filter.notch", {"signal": ecg}, {"freq": 50, "q": 30}).outputs["signal"]
        delin = _run("feature.ecg_delineation", {"signal": ecg}, {}).outputs["delineation"]
        self.assertGreater(len(delin.r_peaks_s), 5)
        features = FeatureSet(
            X=np.zeros((5, 1)),
            feature_names=["x"],
            metadata={
                "reference_labels": ["N", "V", "N", "S", "V"],
                "predicted_labels": ["N", "V", "V", "S", "N"],
                "r_peaks_s": [1, 2, 3, 4, 5],
            },
        )
        aami = _run("ecg.aami_eval", {"features": features}, {}).outputs["aami"]
        self.assertIn("se", aami.overall)


class FusionDLExplainTests(unittest.TestCase):
    def test_fusion_and_dl(self):
        f1 = _run("feature.spectral", {"epochs": EPOCHS}, {"bands": {"alpha": [8, 13]}, "relative": True}).outputs["features"]
        f2 = _run("feature.time_domain", {"epochs": EPOCHS}, {"include_hjorth": True, "include_entropy": True}).outputs["features"]
        fused = _run("fusion.multimodal", {"a": f1, "b": f2}, {"mode": "features"}).outputs["fused"]
        self.assertEqual(fused.X.shape[0], EPOCHS.n_epochs)
        _run("dl.augment", {"epochs": EPOCHS}, {"copies": 2, "shift": 5, "noise": 0.1})
        _run("dl.domain_adapt", {"source": f1, "target": f1}, {})
        _run("dl.self_supervised", {"epochs": EPOCHS}, {"n_components": 4})
        cnn = _run("dl.cnn", {"epochs": EPOCHS}, {"n_times": 96, "n_filters": 4, "kernel": 7, "epochs": 3, "cv": 5})
        self.assertIn("accuracy", cnn.outputs["model"].metrics)

    def test_explain_calibration_external(self):
        features = _run("feature.spectral", {"epochs": EPOCHS}, {"bands": {"alpha": [8, 13]}, "relative": True}).outputs["features"]
        model = _run("ml.train_eval", {"features": features}, {"task": "classification", "mode": "single", "model": "logreg", "cv": 5}).outputs["model"]
        # Direct capability calls bypass the orchestrator, so this trusted test
        # context declares the model path explicitly before explain/external use.
        CTX.metadata[TRUSTED_MODEL_INPUTS_KEY] = [model.metadata["model_path"]]
        attr = _run("explain.attribution", {"features": features, "model": model}, {"n_repeats": 2}).outputs["attribution"]
        self.assertTrue(attr.feature_importance)
        _run("viz.calibration", {"model": model}, {})
        ext = _run("ml.external_validate", {"features": features, "model": model}, {}).outputs["model"]
        self.assertTrue(ext.metrics)

    def test_nested_cv_and_erp_components(self):
        features = _run("feature.spectral", {"epochs": EPOCHS}, {"bands": {"alpha": [8, 13]}, "relative": True}).outputs["features"]
        model = _run(
            "ml.train_eval",
            {"features": features},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 3, "nested_cv": True},
        ).outputs["model"]
        self.assertIn("accuracy", model.metrics)
        erp = _run("feature.erp_components", {"epochs": EPOCHS}, {"components": {"N1": [-0.1, 0.2]}}).outputs["features"]
        self.assertTrue(any("_N1_" in name for name in erp.feature_names))

    def test_compliance(self):
        features = _run("feature.spectral", {"epochs": EPOCHS}, {"bands": {"alpha": [8, 13]}, "relative": True}).outputs["features"]
        model = _run("ml.train_eval", {"features": features}, {"task": "classification", "mode": "single", "model": "logreg", "cv": 5}).outputs["model"]
        result = _run("report.compliance", {"bundle": {"model": model}}, {"framework": "both"}).outputs["compliance"]
        self.assertTrue(result.items)
        self.assertTrue(any(i["framework"] == "COBIDAS" for i in result.items))
        self.assertTrue(any(i["framework"] == "TRIPOD+AI" for i in result.items))

    def test_report_contains_compliance_sections(self):
        features = _run("feature.spectral", {"epochs": EPOCHS}, {"bands": {"alpha": [8, 13]}, "relative": True}).outputs["features"]
        model = _run("ml.train_eval", {"features": features}, {"task": "classification", "mode": "single", "model": "logreg", "cv": 5}).outputs["model"]
        report = _run("report.export", {"bundle": {"model": model}}, {}).outputs["report"]
        text = Path(report.markdown_path).read_text(encoding="utf-8")
        self.assertIn("TRIPOD+AI", text)
        self.assertNotIn("COBIDAS", text)
        self.assertNotIn("AAMI EC57", text)


class MLComparisonTests(unittest.TestCase):
    def test_compare_classification_runs_all_algorithms(self):
        rng = np.random.default_rng(21)
        X = np.vstack([rng.normal(loc=i, scale=0.7, size=(20, 5)) for i in range(3)])
        y = np.repeat(["a", "b", "c"], 20)
        features = FeatureSet(X=X, feature_names=[f"f{i}" for i in range(5)], y=y)
        out = _run("ml.train_eval", {"features": features}, {"mode": "compare", "cv": 3, "random_state": 42})
        model = out.outputs["model"]
        rows = model.metadata["model_comparison"]
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(1 for r in rows if r["status"] == "ok"), 9)
        self.assertEqual(sum(1 for r in rows if r["status"] == "not_applicable"), 1)
        self.assertEqual(model.metadata["task_detection"]["task"], "classification")
        self.assertIn("reason", model.metadata["task_detection"])
        self.assertTrue(Path(out.outputs["figure"].path).exists())

    def test_compare_regression_runs_all_algorithms(self):
        rng = np.random.default_rng(22)
        X = rng.normal(size=(60, 5))
        y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.2, size=60)
        features = FeatureSet(X=X, feature_names=[f"f{i}" for i in range(5)], y=y)
        out = _run("ml.train_eval", {"features": features}, {"mode": "compare", "cv": 3, "random_state": 42})
        model = out.outputs["model"]
        rows = model.metadata["model_comparison"]
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(1 for r in rows if r["status"] == "ok"), 7)
        self.assertEqual(sum(1 for r in rows if r["status"] == "not_applicable"), 3)
        self.assertEqual(model.metadata["task_detection"]["task"], "regression")
        self.assertTrue(Path(out.outputs["figure"].path).exists())

    def test_single_mode_still_available(self):
        rng = np.random.default_rng(23)
        X = np.vstack([rng.normal(loc=i, size=(20, 4)) for i in range(2)])
        y = np.repeat(["a", "b"], 20)
        features = FeatureSet(X=X, feature_names=[f"f{i}" for i in range(4)], y=y)
        out = _run("ml.train_eval", {"features": features}, {"task": "classification", "mode": "single", "model": "logreg", "cv": 3})
        self.assertEqual(out.outputs["model"].task, "classification")
        self.assertNotIn("figure", out.outputs)


if __name__ == "__main__":
    unittest.main()
