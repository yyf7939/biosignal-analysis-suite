"""Deep-learning capability adapters.

The reference backend is a small scikit-learn MLP so the full contract can run
without a GPU stack.  A torch/braindecode backend can be dropped in behind the
same ports; it must keep the same out-of-fold evaluation contract.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import CapabilitySpec, ModelResult, ModuleResult, PortSpec, RunContext, SkipStep
from ..registry import register
from ..validation import SplitError, infer_split_spec, make_outer_folds, model_split_metadata
from .util import BaseCapability, as_features, require_labels


@register("dl.train_eval")
class DLTrainEvaluate(BaseCapability):
    spec = CapabilitySpec(
        name="dl.train_eval",
        version="1.0.0",
        title="神经网络训练与评估",
        description="MLP 基线（sklearn 后端）；同一端口可替换为 torch/braindecode 适配器。",
        stage="dl",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "特征矩阵（含标签）")},
        output_ports={"model": PortSpec("model", "model", True, "神经网络评估结果")},
        params_schema={
            "type": "object",
            "properties": {
                "backend": {"type": "string", "enum": ["mlp_sklearn", "torch"]},
                "hidden_layer_sizes": {"type": "array"},
                "cv": {"type": "integer", "minimum": 2, "maximum": 20},
                "max_iter": {"type": "integer", "minimum": 50},
                "random_state": {"type": "integer"},
                "split_policy": {"type": "string", "enum": ["auto", "group", "time", "independent"]},
                "embargo_s": {"type": "number", "minimum": 0},
            },
            "additionalProperties": False,
        },
        deterministic=False,
        cost="medium",
        limitations=[
            "sklearn MLP 是轻量基线，不是完整的深度学习流水线",
            "torch 后端需另装 torch/braindecode；未安装时会明确跳过",
        ],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        y = require_labels(features)
        backend = params.get("backend", "mlp_sklearn")
        if backend == "torch":
            raise SkipStep("torch backend is not installed; implement the adapter behind the same ports")
        return _mlp_backend(ctx, features, y, params)


def _mlp_backend(ctx: RunContext, features, y, params) -> ModuleResult:
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    spec = infer_split_spec(ctx, features, params)
    try:
        folds = make_outer_folds(spec, y, params, task="classification")
    except SplitError as exc:
        raise SkipStep(f"leakage-aware split failed: {exc}") from exc
    n_splits = len(folds)
    hidden = tuple(params.get("hidden_layer_sizes", [64, 32]))
    labels = np.unique(y)
    predictions = np.empty(n, dtype=object)
    probabilities = np.zeros((n, len(labels)), dtype=float)
    probabilities_ok = True
    for train, test in folds:
        pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=hidden,
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=int(params.get("max_iter", 800)),
                        random_state=int(params.get("random_state", ctx.seed)),
                        early_stopping=False,
                    ),
                ),
            ]
        )
        try:
            pipeline.fit(features.X[train], y[train])
        except ValueError as exc:
            raise SkipStep(f"neural-network cross-validation failed: {exc}") from exc
        predictions[test] = pipeline.predict(features.X[test])
        try:
            local = pipeline.predict_proba(features.X[test])
            for column, cls in enumerate(pipeline.classes_):
                target = np.where(labels == cls)[0]
                if target.size:
                    probabilities[test, target[0]] = local[:, column]
        except (ValueError, AttributeError):
            probabilities_ok = False
    if not probabilities_ok:
        probabilities = None
    metrics = {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "f1_macro": float(f1_score(y, predictions, average="macro")),
        "n_samples": float(n),
    }
    if len(labels) == 2 and probabilities is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y, probabilities[:, 1]))
        except ValueError:
            pass
    final_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=hidden,
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    max_iter=int(params.get("max_iter", 800)),
                    random_state=int(params.get("random_state", ctx.seed)),
                    early_stopping=False,
                ),
            ),
        ]
    )
    final_pipeline.fit(features.X, y)
    model = final_pipeline.named_steps["model"]
    result = ModelResult(
        task="classification",
        model_name=f"mlp_{'x'.join(map(str, hidden))}",
        backend="mlp_sklearn",
        metrics=metrics,
        cv_folds=n_splits,
        predictions=np.asarray(predictions),
        probabilities=probabilities,
        confusion_matrix=confusion_matrix(y, predictions, labels=labels),
        classes=[str(c) for c in labels],
        metadata={
            "hidden_layer_sizes": list(hidden),
            "n_iter": int(getattr(model, "n_iter_", 0)),
            "loss": float(getattr(model, "loss_", np.nan)),
            "leakage_policy": "imputation/scaling fitted inside each CV fold; group/time-aware splits",
            "note": "lightweight neural-network baseline; replace with torch/braindecode adapter for deep models",
            "cv_strategy": spec.metadata.get("cv_strategy"),
            "split_mode": spec.mode,
            "split_reason": spec.reason,
        },
    )
    result.metadata.update(model_split_metadata(spec, folds, y, "classification"))
    return ModuleResult(outputs={"model": result}, metrics={"accuracy": metrics["accuracy"]})
