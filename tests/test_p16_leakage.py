"""Focused tests for P1.6 grouping and temporal leakage prevention."""

from __future__ import annotations

import shutil
import unittest
import warnings
from pathlib import Path

import numpy as np

from biosig.capabilities.dl import DLTrainEvaluate
from biosig.capabilities.fusion_dl import NumpyCNN
from biosig.capabilities.ml import TrainEvaluate
from biosig.capabilities.spatial_advanced import SpatialFilterEvaluation
from biosig.contracts import AnalysisRequest, Epochs, FeatureSet, RunContext, SignalRecord, SkipStep
from biosig.validation import (
    infer_split_spec,
    make_inner_folds,
    make_outer_folds,
)

ROOT = Path(__file__).resolve().parents[1]
WORKDIR = ROOT / "verification" / ".tmp" / "p16-tests"
WORKDIR.mkdir(parents=True, exist_ok=True)


def tearDownModule() -> None:
    shutil.rmtree(WORKDIR, ignore_errors=True)


def _ctx(goal: str = "P1.6 grouped evaluation") -> RunContext:
    return RunContext(
        run_id="test_p16",
        request=AnalysisRequest(request_id="test_p16", goal=goal, signals=[]),
        workdir=str(WORKDIR),
        seed=42,
        ruleset_version="test",
        ruleset_hash="test",
    )


def _group_features() -> FeatureSet:
    rng = np.random.default_rng(11)
    subjects = [f"sub-{index:02d}" for index in range(6)]
    groups = np.repeat(subjects, 3)
    y = np.tile(np.asarray(["a", "b", "a"]), 6)
    return FeatureSet(
        X=rng.normal(size=(len(y), 5)),
        feature_names=[f"f{index}" for index in range(5)],
        y=y,
        groups=groups,
        sample_ids=[f"{group}:sample{index}" for index, group in enumerate(groups)],
    )


def _time_features(n: int = 24) -> FeatureSet:
    rng = np.random.default_rng(12)
    # 1 s windows every 0.5 s deliberately overlap; the planner must purge
    # neighbours across the train/test boundary.
    intervals = np.column_stack([np.arange(n) * 0.5, np.arange(n) * 0.5 + 1.0])
    return FeatureSet(
        X=rng.normal(size=(n, 5)),
        feature_names=[f"f{index}" for index in range(5)],
        y=np.tile(np.asarray(["a", "b"]), n // 2),
        sample_ids=[f"s1:event@{index * 0.5:.3f}s" for index in range(n)],
        metadata={"subject_id": "s1", "temporal": True, "intervals_s": intervals.tolist()},
    )


def _group_epochs() -> Epochs:
    rng = np.random.default_rng(13)
    subjects = [f"sub-{index:02d}" for index in range(6)]
    groups = np.repeat(subjects, 2)
    n = len(groups)
    return Epochs(
        data=rng.normal(size=(n, 4, 32)),
        times=np.arange(32) / 128.0,
        sfreq=128.0,
        ch_names=["C3", "C4", "P3", "P4"],
        labels=np.tile(np.asarray(["a", "b"]), n // 2),
        sample_ids=[f"{group}:event@{index * 2}.000s" for index, group in enumerate(groups)],
        metadata={"subject_ids": groups.tolist(), "tmin": 0.0, "tmax": 0.25},
    )


def _time_epochs(n: int = 20) -> Epochs:
    rng = np.random.default_rng(14)
    intervals = np.column_stack([np.arange(n) * 2.0, np.arange(n) * 2.0 + 0.25])
    return Epochs(
        data=rng.normal(size=(n, 4, 32)),
        times=np.arange(32) / 128.0,
        sfreq=128.0,
        ch_names=["C3", "C4", "P3", "P4"],
        labels=np.tile(np.asarray(["a", "b"]), n // 2),
        sample_ids=[f"s1:event@{index * 2}.000s" for index in range(n)],
        metadata={"subject_id": "s1", "temporal": True, "intervals_s": intervals.tolist()},
    )


class GroupSplitTests(unittest.TestCase):
    def test_ml_outer_and_inner_keep_subjects_disjoint(self):
        features = _group_features()
        params = {
            "task": "classification",
            "mode": "single",
            "model": "logreg",
            "cv": 3,
            "nested_cv": True,
            "param_grid": {"model__C": [0.1, 1.0]},
        }
        result = TrainEvaluate().run(_ctx(), {"features": features}, params).outputs["model"]
        metadata = result.metadata
        self.assertEqual(metadata["split_mode"], "group")
        self.assertEqual(metadata["group_kind"], "subject")
        self.assertEqual(metadata["leakage_check"]["status"], "verified")
        self.assertEqual(metadata["leakage_check"]["group_overlap_folds"], [])
        self.assertTrue(metadata["inner_cv_strategy"].startswith("StratifiedGroupKFold"))
        self.assertEqual(result.cv_folds, 3)
        self.assertIn("accuracy", metadata["simple_baseline"]["metrics"])
        for fold in metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))

        # Check the nested inner folds directly, not just the strategy label.
        spec = infer_split_spec(_ctx(), features, params)
        outer = make_outer_folds(spec, features.y, params, task="classification")
        for fold in outer:
            inner = make_inner_folds(spec, fold.train, features.y, params, task="classification")
            self.assertIsNotNone(inner)
            for inner_train, inner_test in inner.folds:
                train_groups = set(np.asarray(features.groups)[fold.train][inner_train])
                test_groups = set(np.asarray(features.groups)[fold.train][inner_test])
                self.assertFalse(train_groups & test_groups)

    def test_dl_group_split_isolates_subjects(self):
        features = _group_features()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = DLTrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"hidden_layer_sizes": [8], "max_iter": 100, "cv": 3},
            ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "group")
        self.assertEqual(result.metadata["leakage_check"]["status"], "verified")
        for fold in result.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))
        self.assertIn("accuracy", result.metadata["simple_baseline"]["metrics"])

    def test_spatial_group_split_isolates_subjects(self):
        epochs = _group_epochs()
        result = SpatialFilterEvaluation().run(
            _ctx(),
            {"epochs": epochs},
            {"method": "csp", "n_components": 2, "cv": 3},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "group")
        self.assertEqual(result.metadata["leakage_check"]["status"], "verified")
        for fold in result.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))
        self.assertIn("accuracy", result.metadata["simple_baseline"]["metrics"])

    def test_cnn_group_split_isolates_subjects(self):
        epochs = _group_epochs()
        result = NumpyCNN().run(
            _ctx(),
            {"epochs": epochs},
            {"n_times": 32, "n_filters": 2, "kernel": 3, "epochs": 3, "cv": 3},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "group")
        self.assertEqual(result.metadata["leakage_check"]["status"], "verified")
        for fold in result.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))
        self.assertIn("accuracy", result.metadata["simple_baseline"]["metrics"])

    def test_ml_regression_group_split_isolates_subjects(self):
        rng = np.random.default_rng(17)
        groups = np.repeat([f"sub-{index:02d}" for index in range(6)], 3)
        features = FeatureSet(
            X=rng.normal(size=(len(groups), 4)),
            feature_names=[f"f{index}" for index in range(4)],
            y=rng.normal(size=len(groups)),
            groups=groups,
        )
        result = TrainEvaluate().run(
            _ctx(),
            {"features": features},
            {"task": "regression", "mode": "single", "model": "ridge", "cv": 3},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "group")
        self.assertEqual(result.metadata["leakage_check"]["status"], "verified")
        self.assertIn("r2", result.metrics)
        self.assertIn("mae", result.metadata["simple_baseline"]["metrics"])
        for fold in result.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))

    def test_single_subject_sessions_are_grouped(self):
        rng = np.random.default_rng(18)
        session_ids = np.repeat(["ses-1", "ses-2"], 6)
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=[f"f{index}" for index in range(4)],
            y=np.tile(np.asarray(["a", "b"]), 6),
            sample_ids=[f"s1_{session}:sample{index}" for index, session in enumerate(session_ids)],
            metadata={"subject_id": "s1", "session_ids": session_ids.tolist()},
        )
        result = TrainEvaluate().run(
            _ctx(),
            {"features": features},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 2},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "group")
        self.assertEqual(result.metadata["group_kind"], "session")
        self.assertEqual(result.metadata["leakage_check"]["status"], "verified")
        self.assertEqual(len(result.metadata["cv_fold_details"]), 2)
        for fold in result.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))


class TimeSplitTests(unittest.TestCase):
    def test_ml_time_blocks_use_gap_and_disjoint_intervals(self):
        features = _time_features()
        params = {
            "task": "classification",
            "mode": "single",
            "model": "logreg",
            "cv": 4,
            "nested_cv": True,
            "split_policy": "time",
            "embargo_s": 0.5,
        }
        result = TrainEvaluate().run(_ctx(), {"features": features}, params).outputs["model"]
        metadata = result.metadata
        self.assertEqual(metadata["split_mode"], "time")
        self.assertEqual(metadata["leakage_check"]["status"], "verified")
        self.assertEqual(metadata["leakage_check"]["time_overlap_s"], 0.0)
        self.assertIn("TimeBlockCV", metadata["cv_strategy"])
        self.assertTrue(metadata["inner_cv_strategy"].startswith("TimeBlockCV"))
        details = metadata["cv_fold_details"]
        self.assertEqual(len(details), 4)
        for fold in details:
            self.assertIsNotNone(fold["train_time_range"])
            self.assertIsNotNone(fold["test_time_range"])
            self.assertGreater(fold["gap_s"], 0.0)
        self.assertIn("accuracy", metadata["simple_baseline"]["metrics"])

    def test_dl_time_blocks_carry_interval_ranges(self):
        features = _time_features(20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = DLTrainEvaluate().run(
                _ctx(),
                {"features": features},
                {
                    "hidden_layer_sizes": [8],
                    "max_iter": 100,
                    "cv": 3,
                    "split_policy": "time",
                    "embargo_s": 0.5,
                },
            ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "time")
        self.assertEqual(result.metadata["leakage_check"]["time_overlap_s"], 0.0)
        for fold in result.metadata["cv_fold_details"]:
            self.assertIsNotNone(fold["test_time_range"])

    def test_spatial_time_blocks_carry_interval_ranges(self):
        epochs = _time_epochs(20)
        result = SpatialFilterEvaluation().run(
            _ctx(),
            {"epochs": epochs},
            {"method": "csp", "n_components": 2, "cv": 4, "split_policy": "time", "embargo_s": 0.5},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "time")
        self.assertEqual(result.metadata["leakage_check"]["time_overlap_s"], 0.0)
        self.assertTrue(result.metadata["cv_fold_details"])
        self.assertIn("accuracy", result.metadata["simple_baseline"]["metrics"])


class SplitPolicyTests(unittest.TestCase):
    def test_missing_explicit_group_is_skipped_without_cv_scores(self):
        rng = np.random.default_rng(15)
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 6),
            metadata={"subject_id": "s1"},
        )
        with self.assertRaises(SkipStep) as caught:
            TrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"task": "classification", "mode": "single", "model": "logreg", "cv": 3, "split_policy": "group"},
            )
        self.assertIn("fewer than two", str(caught.exception))
        self.assertNotIn("accuracy", str(caught.exception))

    def test_missing_explicit_time_is_skipped_without_cv_scores(self):
        rng = np.random.default_rng(19)
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 6),
            metadata={"subject_id": "s1"},
        )
        with self.assertRaises(SkipStep) as caught:
            TrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"task": "classification", "mode": "single", "model": "logreg", "cv": 3, "split_policy": "time"},
            )
        self.assertIn("intervals were not recoverable", str(caught.exception))

    def test_partial_empty_group_is_skipped(self):
        rng = np.random.default_rng(20)
        groups = np.repeat(["sub-01", "sub-02", ""], 4)
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 6),
            groups=groups,
        )
        with self.assertRaises(SkipStep) as caught:
            TrainEvaluate().run(
                _ctx(),
                {"features": features},
                {"task": "classification", "mode": "single", "model": "logreg", "cv": 3},
            )
        self.assertIn("empty", str(caught.exception))

    def test_dl_and_spatial_unverifiable_paths_do_not_score(self):
        rng = np.random.default_rng(23)
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 6),
            metadata={"subject_id": "s1"},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(SkipStep):
                DLTrainEvaluate().run(
                    _ctx(),
                    {"features": features},
                    {"hidden_layer_sizes": [8], "max_iter": 50, "cv": 3, "split_policy": "group"},
                )
        epochs = Epochs(
            data=rng.normal(size=(10, 4, 32)),
            times=np.arange(32) / 128.0,
            sfreq=128.0,
            ch_names=["C3", "C4", "P3", "P4"],
            labels=np.tile(np.asarray(["a", "b"]), 5),
            sample_ids=[f"s1:event@{index * 2}.000s" for index in range(10)],
            metadata={"subject_id": "s1", "temporal": True},
        )
        with self.assertRaises(SkipStep):
            SpatialFilterEvaluation().run(
                _ctx(),
                {"epochs": epochs},
                {"method": "csp", "n_components": 2, "cv": 3, "split_policy": "time"},
            )

    def test_multi_subject_request_mapping_recovers_groups(self):
        rng = np.random.default_rng(21)
        subjects = [f"sub-{index:02d}" for index in range(6)]
        signals = [
            SignalRecord(f"sig{index}", f"sig{index}.npz", modality_hint="EEG", metadata={"subject_id": subject})
            for index, subject in enumerate(subjects)
        ]
        signals_request = AnalysisRequest(request_id="p16-request-groups", goal="multi-person", signals=signals)
        ctx = RunContext(
            run_id="test_p16_request",
            request=signals_request,
            workdir=str(WORKDIR),
            seed=42,
            ruleset_version="test",
            ruleset_hash="test",
        )
        sample_ids = [f"sig{index}:{sample}" for index in range(6) for sample in range(2)]
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 6),
            sample_ids=sample_ids,
            metadata={"temporal": True},
        )
        result = TrainEvaluate().run(
            ctx,
            {"features": features},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 3},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "group")
        self.assertEqual(result.metadata["leakage_check"]["status"], "verified")
        for fold in result.metadata["cv_fold_details"]:
            self.assertFalse(set(fold["train_groups"]) & set(fold["test_groups"]))

    def test_multi_subject_request_without_mapping_is_unverifiable(self):
        rng = np.random.default_rng(22)
        signals = [
            SignalRecord(f"sig{index}", f"sig{index}.npz", modality_hint="EEG", metadata={"subject_id": f"sub-{index:02d}"})
            for index in range(4)
        ]
        ctx = RunContext(
            run_id="test_p16_no_mapping",
            request=AnalysisRequest(request_id="p16-no-map", goal="multi-person", signals=signals),
            workdir=str(WORKDIR),
            seed=42,
            ruleset_version="test",
            ruleset_hash="test",
        )
        features = FeatureSet(
            X=rng.normal(size=(12, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 6),
            sample_ids=[f"sample{index}" for index in range(12)],
        )
        with self.assertRaises(SkipStep) as caught:
            TrainEvaluate().run(
                ctx,
                {"features": features},
                {"task": "classification", "mode": "single", "model": "logreg", "cv": 3},
            )
        self.assertIn("do not map", str(caught.exception))

    def test_independent_samples_remain_supported(self):
        rng = np.random.default_rng(16)
        features = FeatureSet(
            X=rng.normal(size=(18, 4)),
            feature_names=["a", "b", "c", "d"],
            y=np.tile(np.asarray(["a", "b"]), 9),
        )
        result = TrainEvaluate().run(
            _ctx(),
            {"features": features},
            {"task": "classification", "mode": "single", "model": "logreg", "cv": 3},
        ).outputs["model"]
        self.assertEqual(result.metadata["split_mode"], "independent")
        self.assertEqual(result.metadata["leakage_check"]["status"], "not_applicable")
        self.assertIn("StratifiedKFold", result.metadata["cv_strategy"])
        self.assertIn("accuracy", result.metrics)


if __name__ == "__main__":
    unittest.main()
