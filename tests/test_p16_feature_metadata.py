"""End-to-end tests for metadata forwarding through the regular feature path."""

from __future__ import annotations

import shutil
import unittest
import warnings
from pathlib import Path

import numpy as np

from biosig.capabilities.epoching import EventEpochs, FixedEpochs
from biosig.capabilities.features import MergeFeatures, SpectralFeatures, TimeDomainFeatures
from biosig.capabilities.dl import DLTrainEvaluate
from biosig.capabilities.ml import TrainEvaluate
from biosig.contracts import AnalysisRequest, Epochs, Event, RunContext, Signal, SkipStep

ROOT = Path(__file__).resolve().parents[1]
WORKDIR = ROOT / "verification" / ".tmp" / "p16-feature-tests"
WORKDIR.mkdir(parents=True, exist_ok=True)


def tearDownModule() -> None:
    shutil.rmtree(WORKDIR, ignore_errors=True)


def _ctx() -> RunContext:
    return RunContext(
        run_id="test_p16_features",
        request=AnalysisRequest(request_id="test_p16_features", goal="regular feature path", signals=[]),
        workdir=str(WORKDIR),
        seed=42,
        ruleset_version="test",
        ruleset_hash="test",
    )


def _signal(*, events: list[Event] | None = None, metadata: dict | None = None) -> Signal:
    rng = np.random.default_rng(31)
    return Signal(
        data=rng.normal(size=(4, 30 * 128)),
        sfreq=128.0,
        ch_names=["C3", "C4", "P3", "P4"],
        units="uV",
        modality="EEG",
        signal_id="s1",
        events=events or [],
        metadata=metadata or {},
    )


class EpochForwardingTests(unittest.TestCase):
    def test_fixed_epoch_forwards_identity_and_window(self):
        signal = _signal(metadata={"subject_id": "sub-01", "session_id": "ses-1"})
        epochs = FixedEpochs().run(_ctx(), {"signal": signal}, {"window_s": 1.0, "overlap": 0.5}).outputs["epochs"]
        self.assertEqual(epochs.metadata["subject_id"], "sub-01")
        self.assertEqual(epochs.metadata["session_id"], "ses-1")
        self.assertTrue(epochs.metadata["temporal"])
        self.assertEqual(epochs.metadata["window_s"], 1.0)
        self.assertIn("start_samples", epochs.metadata)
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        self.assertEqual(features.metadata["subject_id"], "sub-01")
        self.assertEqual(features.metadata["session_id"], "ses-1")
        self.assertEqual(features.metadata["window_s"], 1.0)
        self.assertIn("start_samples", features.metadata)
        self.assertEqual(features.metadata["sfreq"], 128.0)
        self.assertIsNotNone(features.groups)
        self.assertEqual(set(np.asarray(features.groups)), {"sub-01"})
        alias = FixedEpochs().run(
            _ctx(),
            {"signal": _signal(metadata={"subject": "sub-02", "session": "ses-2"})},
            {"window_s": 1.0, "overlap": 0.5},
        ).outputs["epochs"]
        self.assertEqual(alias.metadata["subject_id"], "sub-02")
        self.assertEqual(alias.metadata["session_id"], "ses-2")

    def test_event_epoch_forwards_identity_and_event_window(self):
        events = [Event(onset=1.0 + index * 1.0, label="a" if index % 2 == 0 else "b") for index in range(12)]
        signal = _signal(events=events, metadata={"subject_id": "sub-01", "session_id": "ses-1"})
        epochs = EventEpochs().run(_ctx(), {"signal": signal}, {"tmin": -0.5, "tmax": 1.5}).outputs["epochs"]
        self.assertEqual(epochs.metadata["subject_id"], "sub-01")
        self.assertEqual(epochs.metadata["session_id"], "ses-1")
        self.assertEqual((epochs.metadata["tmin"], epochs.metadata["tmax"]), (-0.5, 1.5))
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        self.assertEqual(features.metadata["tmin"], -0.5)
        self.assertEqual(features.metadata["tmax"], 1.5)
        self.assertEqual(features.metadata["subject_id"], "sub-01")
        self.assertEqual(features.metadata["session_id"], "ses-1")

    def test_fixed_overlapping_windows_auto_time_blocks(self):
        signal = _signal(metadata={"subject_id": "sub-01", "session_id": "ses-1"})
        epochs = FixedEpochs().run(_ctx(), {"signal": signal}, {"window_s": 2.0, "overlap": 0.5}).outputs["epochs"]
        epochs.labels = np.resize(np.asarray(["a", "b"]), epochs.n_epochs)
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        model = TrainEvaluate().run(
            _ctx(),
            {"features": features},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 3},
        ).outputs["model"]
        self.assertEqual(model.metadata["split_mode"], "time")
        self.assertEqual(model.metadata["leakage_check"]["time_overlap_s"], 0.0)


class RegularFeatureChainTests(unittest.TestCase):
    def _multi_subject_epochs(self) -> Epochs:
        rng = np.random.default_rng(32)
        subjects = [f"sub-{index:02d}" for index in range(6)]
        subject_ids = np.repeat(subjects, 4)
        n = len(subject_ids)
        return Epochs(
            data=rng.normal(size=(n, 4, 64)),
            times=np.arange(64) / 128.0,
            sfreq=128.0,
            ch_names=["C3", "C4", "P3", "P4"],
            labels=np.tile(np.asarray(["a", "b"]), n // 2),
            sample_ids=[f"{subject}:event@{index * 0.5:.3f}s" for index, subject in enumerate(subject_ids)],
            metadata={
                "subject_ids": subject_ids.tolist(),
                "window_s": 0.5,
                "tmin": 0.0,
                "tmax": 0.5,
                "sfreq": 128.0,
            },
        )

    def test_merge_keeps_subjects_and_regular_ml_isolates_them(self):
        epochs = self._multi_subject_epochs()
        spectral = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        temporal = TimeDomainFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"include_hjorth": True, "include_entropy": True},
        ).outputs["features"]
        merged = MergeFeatures().run(_ctx(), {"left": spectral, "right": temporal}, {"prefix": ""}).outputs["features"]
        self.assertEqual(set(merged.metadata["subject_ids"]), set(epochs.metadata["subject_ids"]))
        self.assertEqual(merged.metadata["window_s"], 0.5)
        self.assertEqual(merged.metadata["tmin"], 0.0)
        self.assertEqual(merged.metadata["tmax"], 0.5)
        self.assertIsNotNone(merged.groups)
        model = TrainEvaluate().run(
            _ctx(),
            {"features": merged},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 3},
        ).outputs["model"]
        self.assertEqual(model.metadata["split_mode"], "group")
        self.assertEqual(model.metadata["leakage_check"]["status"], "verified")
        for fold in model.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))

    def test_single_person_overlapping_event_windows_use_time_blocks(self):
        events = [Event(onset=1.0 + index * 0.5, label="a" if index % 2 == 0 else "b") for index in range(40)]
        signal = _signal(events=events, metadata={"subject_id": "sub-01", "session_id": "ses-1"})
        epochs = EventEpochs().run(_ctx(), {"signal": signal}, {"tmin": -0.5, "tmax": 1.5}).outputs["epochs"]
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        self.assertEqual(features.metadata["tmin"], -0.5)
        self.assertEqual(features.metadata["tmax"], 1.5)
        model = TrainEvaluate().run(
            _ctx(),
            {"features": features},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 4, "split_policy": "time", "embargo_s": 0.1},
        ).outputs["model"]
        self.assertEqual(model.metadata["split_mode"], "time")
        self.assertEqual(model.metadata["leakage_check"]["time_overlap_s"], 0.0)
        self.assertTrue(model.metadata["cv_fold_details"])
        for fold in model.metadata["cv_fold_details"]:
            self.assertIsNotNone(fold["train_time_range"])
            self.assertIsNotNone(fold["test_time_range"])

    def test_dl_regular_feature_path_uses_forwarded_groups(self):
        epochs = self._multi_subject_epochs()
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = DLTrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"hidden_layer_sizes": [8], "max_iter": 50, "cv": 3},
            ).outputs["model"]
        self.assertEqual(model.metadata["split_mode"], "group")
        self.assertEqual(model.metadata["leakage_check"]["status"], "verified")
        for fold in model.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))

    def test_dl_single_person_overlapping_features_time_blocks(self):
        events = [Event(onset=1.0 + index * 0.5, label="a" if index % 2 == 0 else "b") for index in range(40)]
        signal = _signal(events=events, metadata={"subject_id": "sub-01", "session_id": "ses-1"})
        epochs = EventEpochs().run(_ctx(), {"signal": signal}, {"tmin": -0.5, "tmax": 1.5}).outputs["epochs"]
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = DLTrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"hidden_layer_sizes": [8], "max_iter": 50, "cv": 4, "split_policy": "time", "embargo_s": 0.1},
            ).outputs["model"]
        self.assertEqual(model.metadata["split_mode"], "time")
        self.assertEqual(model.metadata["leakage_check"]["time_overlap_s"], 0.0)

    def test_feature_path_without_metadata_remains_unverifiable(self):
        epochs = Epochs(
            data=np.random.default_rng(33).normal(size=(12, 4, 64)),
            times=np.arange(64) / 128.0,
            sfreq=128.0,
            ch_names=["C3", "C4", "P3", "P4"],
            labels=np.tile(np.asarray(["a", "b"]), 6),
            sample_ids=[f"sig:sample{index}" for index in range(12)],
            metadata={},
        )
        features = SpectralFeatures().run(
            _ctx(),
            {"epochs": epochs},
            {"bands": {"alpha": [8.0, 13.0]}, "relative": True},
        ).outputs["features"]
        with self.assertRaises(SkipStep):
            TrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"task": "classification", "mode": "single", "model": "logreg", "cv": 3, "split_policy": "time"},
            )


if __name__ == "__main__":
    unittest.main()
