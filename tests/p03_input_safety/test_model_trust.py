"""Model trust: orchestrator registration and dedicated operator declaration.

joblib loading is accepted only for (a) a path the orchestrator registered when
it received a built-in training ModelResult, or (b) a path passed through the
dedicated ``trusted_model_paths`` run parameter (CLI ``--trust-model``).
Directory/run-id filename similarity alone never grants trust, and request JSON
metadata cannot whitelist anything.
"""

from __future__ import annotations

import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from biosig.capabilities.explain_ml import Attribution, ExternalValidation
from biosig.cli import main as cli_main
from biosig.contracts import (
    AnalysisRequest,
    FeatureSet,
    ModelResult,
    ModuleResult,
    RunContext,
    SignalRecord,
    SkipStep,
)
from biosig.orchestrator import (
    MODEL_REGISTRY_KEY,
    TRUSTED_MODEL_INPUTS_KEY,
    _normalise_trusted_model_inputs,
    _register_model_outputs,
)


class _DummyEstimator:
    """Harmless stand-in returned by the mocked joblib loader."""

    def predict(self, X):  # noqa: N803 - sklearn-compatible argument name
        return np.asarray(["x", "y", "x", "y"])[: len(X)]


class ModelTrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(__file__).resolve().parent / f".tmp-model-{uuid4().hex}"
        cls.base.mkdir(parents=True)
        cls.run_id = "run_p03_trust"
        cls.workdir = cls.base / cls.run_id
        (cls.workdir / "models").mkdir(parents=True)
        cls.current_model = cls._model_file(cls.workdir / "models" / f"{cls.run_id}_ml.joblib")
        cls.unregistered_model = cls._model_file(
            cls.workdir / "models" / f"{cls.run_id}_unregistered.joblib"
        )
        cls.trusted_model = cls._model_file(cls.base / "declared" / "external.joblib")
        cls.untrusted_model = cls._model_file(cls.base / "external" / "untrusted.joblib")
        cls.signal_path = cls.base / "ordinary_input.npz"
        np.savez_compressed(
            cls.signal_path,
            data=np.zeros((2, 10)),
            sfreq=100.0,
            ch_names=np.asarray(["C3", "C4"], dtype=str),
            units="uV",
        )

    @classmethod
    def _model_file(cls, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"benign placeholder; joblib is mocked")
        return path

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def _ctx(self, *, request_metadata: dict | None = None, trusted_inputs: list[str] | None = None) -> RunContext:
        request = AnalysisRequest(
            request_id="p03-trust",
            goal="attribution",
            signals=[SignalRecord("s", str(self.signal_path), modality_hint="EEG")],
            metadata=request_metadata or {},
        )
        ctx = RunContext(
            run_id=self.run_id,
            request=request,
            workdir=str(self.workdir),
            seed=1,
            ruleset_version="test",
            ruleset_hash="test",
        )
        ctx.metadata[MODEL_REGISTRY_KEY] = []
        ctx.metadata[TRUSTED_MODEL_INPUTS_KEY] = list(trusted_inputs or [])
        return ctx

    def _features(self) -> FeatureSet:
        return FeatureSet(
            X=np.asarray([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [2.0, 0.0]]),
            feature_names=["a", "b"],
            y=np.asarray(["x", "y", "x", "y"]),
            modality="EEG",
        )

    def _model(self, path: Path, **metadata) -> ModelResult:
        return ModelResult(
            task="classification",
            model_name="dummy",
            backend="sklearn",
            metrics={"accuracy": 1.0},
            cv_folds=1,
            feature_importance={"a": 1.0, "b": 0.5},
            classes=["x", "y"],
            metadata={"model_path": str(path), **metadata},
        )

    def _register(self, ctx: RunContext, model: ModelResult, *, capability: str = "ml.train_eval"):
        step = SimpleNamespace(capability=capability, step_id="step_train")
        return _register_model_outputs(ctx, step, ModuleResult(outputs={"model": model}))

    def test_orchestrator_registration_allows_exact_current_run_path(self):
        ctx = self._ctx()
        model = self._model(self.current_model)
        registered, problems = self._register(ctx, model)
        self.assertEqual(problems, [])
        self.assertEqual(len(registered), 1)
        self.assertEqual(registered[0]["path"], str(self.current_model.resolve()))
        self.assertEqual(registered[0]["source"], "orchestrator")
        self.assertEqual(ctx.metadata[MODEL_REGISTRY_KEY], registered)

        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            result = Attribution().run(
                ctx, {"features": self._features(), "model": model}, {"n_repeats": 1}
            )
        loader.assert_called_once_with(self.current_model.resolve())
        metadata = result.outputs["attribution"].metadata
        self.assertEqual(metadata["model_source"], "current_run_registered")
        self.assertEqual(metadata["model_path"], str(self.current_model.resolve()))

    def test_unregistered_same_directory_same_prefix_is_refused(self):
        ctx = self._ctx()
        model = self._model(self.unregistered_model)
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            with self.assertRaises(SkipStep) as caught:
                Attribution().run(
                    ctx, {"features": self._features(), "model": model}, {"n_repeats": 1}
                )
        loader.assert_not_called()
        self.assertIn("not registered", str(caught.exception))

    def test_request_metadata_cannot_grant_model_trust(self):
        ctx = self._ctx(
            request_metadata={"trusted_model_paths": [str(self.untrusted_model)]}
        )
        model = self._model(self.untrusted_model)
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            with self.assertRaises(SkipStep):
                Attribution().run(
                    ctx, {"features": self._features(), "model": model}, {"n_repeats": 1}
                )
        loader.assert_not_called()

    def test_dedicated_trusted_input_parameter_is_accepted(self):
        ctx = self._ctx(trusted_inputs=[str(self.trusted_model)])
        model = self._model(self.trusted_model)
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            result = Attribution().run(
                ctx, {"features": self._features(), "model": model}, {"n_repeats": 1}
            )
        loader.assert_called_once_with(self.trusted_model.resolve())
        self.assertEqual(
            result.outputs["attribution"].metadata["model_source"], "trusted_input"
        )

    def test_registration_rejects_wrong_location_suffix_prefix_and_empty_file(self):
        outside = self.base / "outside.joblib"
        outside.write_bytes(b"benign")
        wrong_suffix = self.workdir / "models" / f"{self.run_id}_ml.pkl"
        wrong_suffix.write_bytes(b"benign")
        foreign = self.workdir / "models" / "run_other_ml.joblib"
        foreign.write_bytes(b"benign")
        empty = self.workdir / "models" / f"{self.run_id}_empty.joblib"
        empty.write_bytes(b"")

        for path in (outside, wrong_suffix, foreign, empty):
            with self.subTest(path=path.name):
                ctx = self._ctx()
                registered, problems = self._register(ctx, self._model(path))
                self.assertEqual(registered, [])
                self.assertTrue(problems)
                self.assertEqual(ctx.metadata[MODEL_REGISTRY_KEY], [])

    def test_registration_rejects_non_training_capability(self):
        ctx = self._ctx()
        registered, problems = self._register(
            ctx, self._model(self.current_model), capability="report.export"
        )
        self.assertEqual(registered, [])
        self.assertEqual(problems, [])

    def test_registration_skips_model_without_path(self):
        ctx = self._ctx()
        model = self._model(self.current_model)
        model.metadata.pop("model_path")
        registered, problems = self._register(ctx, model)
        self.assertEqual(registered, [])
        self.assertEqual(problems, [])

    def test_trust_parameter_validation_rejects_missing_and_wrong_suffix(self):
        with self.assertRaises(Exception) as caught:
            _normalise_trusted_model_inputs([str(self.base / "absent.joblib")])
        self.assertIn("not found", str(caught.exception))

        wrong = self.base / "legacy.pkl"
        wrong.write_bytes(b"benign")
        with self.assertRaises(Exception):
            _normalise_trusted_model_inputs([str(wrong)])

        self.assertEqual(
            _normalise_trusted_model_inputs([str(self.trusted_model)]),
            [str(self.trusted_model.resolve())],
        )

    def test_cli_passes_dedicated_trust_parameter_not_request_metadata(self):
        request_path = self.base / "request_trust.json"
        request_path.write_text(
            json.dumps(
                {
                    "request_id": "p03-cli",
                    "goal": "ECG",
                    "signals": [],
                    "metadata": {"trusted_model_paths": [str(self.untrusted_model)]},
                }
            ),
            encoding="utf-8",
        )
        fake_manifest = SimpleNamespace(
            run_id="run_fake",
            status="success",
            delivery_status="complete",
            outputs={},
            steps=[],
            notes=[],
            delivery_reasons=[],
        )
        fake_result = SimpleNamespace(
            manifest=fake_manifest, workdir=str(self.base / "fake-run")
        )
        with patch("biosig.cli.Orchestrator") as orchestrator_cls:
            orchestrator_cls.return_value.run.return_value = fake_result
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli_main(
                    [
                        "run",
                        "--request",
                        str(request_path),
                        "--trust-model",
                        str(self.trusted_model),
                    ]
                )
        self.assertEqual(code, 0)
        _, kwargs = orchestrator_cls.return_value.run.call_args
        self.assertEqual(kwargs["trusted_model_paths"], [str(self.trusted_model)])
        passed_request = orchestrator_cls.return_value.run.call_args.args[0]
        # The request's own metadata is left untouched but never converted into
        # a trust source; the dedicated parameter is the only channel.
        self.assertEqual(
            passed_request.metadata["trusted_model_paths"], [str(self.untrusted_model)]
        )

    def test_cli_invalid_trusted_path_fails_before_running(self):
        request_path = self.base / "request_missing.json"
        request_path.write_text(
            json.dumps({"request_id": "p03-missing", "goal": "ECG", "signals": []}),
            encoding="utf-8",
        )
        out = self.base / "missing-run"
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(
                [
                    "run",
                    "--request",
                    str(request_path),
                    "--out",
                    str(out),
                    "--trust-model",
                    str(self.base / "absent.joblib"),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("not found", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_external_validation_uses_the_same_registration_boundary(self):
        ctx = self._ctx()
        model = self._model(self.current_model)
        self._register(ctx, model)
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            result = ExternalValidation().run(
                ctx, {"features": self._features(), "model": model}, {}
            )
        loader.assert_called_once_with(self.current_model.resolve())
        self.assertEqual(
            result.outputs["model"].metadata["model_source"], "current_run_registered"
        )

    def test_external_validation_refuses_unregistered_path(self):
        ctx = self._ctx(trusted_inputs=[str(self.trusted_model)])
        model = self._model(self.unregistered_model)
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            with self.assertRaises(SkipStep):
                ExternalValidation().run(
                    ctx, {"features": self._features(), "model": model}, {}
                )
        loader.assert_not_called()

    def test_ordinary_request_input_path_cannot_be_a_model_path(self):
        model = self._model(self.signal_path)
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            with self.assertRaises(SkipStep):
                Attribution().run(
                    self._ctx(), {"features": self._features(), "model": model}, {"n_repeats": 1}
                )
        loader.assert_not_called()

    def test_missing_model_path_is_a_skip(self):
        model = self._model(self.base / "does_not_exist.joblib")
        with patch("joblib.load", return_value=_DummyEstimator()) as loader:
            with self.assertRaises(SkipStep):
                Attribution().run(
                    self._ctx(), {"features": self._features(), "model": model}, {"n_repeats": 1}
                )
        loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
