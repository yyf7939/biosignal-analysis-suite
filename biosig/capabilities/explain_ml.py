"""Model attribution, calibration visualization, and external validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..contracts import (
    AttributionResult,
    CapabilitySpec,
    Figure,
    ModelResult,
    ModuleResult,
    PortSpec,
    RunContext,
    SkipStep,
)
from ..registry import register
from .util import BaseCapability, as_features


# Keep these strings in sync with biosig.orchestrator.  They are read from the
# trusted run context only; request JSON metadata is external input and is
# deliberately never consulted for model trust.
_TRUSTED_MODEL_INPUTS_KEY = "__trusted_model_inputs__"
_MODEL_REGISTRY_KEY = "__trusted_model_registry__"
_SAFE_MODEL_SUFFIXES = {".joblib"}


def _registered_models(ctx: RunContext) -> dict[Path, dict]:
    """Return orchestrator-registered model paths for this run, keyed by path."""
    raw = ctx.metadata.get(_MODEL_REGISTRY_KEY) if isinstance(ctx.metadata, dict) else None
    if not isinstance(raw, list):
        return {}
    models: dict[Path, dict] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        if item.get("run_id") != ctx.run_id or item.get("source") != "orchestrator":
            continue
        try:
            path = Path(str(item.get("path", ""))).resolve()
        except OSError:
            continue
        if path not in models:
            models[path] = item
    return models


def _explicit_trusted_inputs(ctx: RunContext) -> set[Path]:
    raw = ctx.metadata.get(_TRUSTED_MODEL_INPUTS_KEY) if isinstance(ctx.metadata, dict) else None
    if not isinstance(raw, list):
        return set()
    paths: set[Path] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        try:
            paths.add(Path(item).expanduser().resolve())
        except OSError:
            continue
    return paths


def _inside_run_models(ctx: RunContext, resolved: Path) -> bool:
    workdir = Path(ctx.workdir).expanduser().resolve()
    models_dir = (workdir / "models").resolve()
    if not models_dir.is_relative_to(workdir):
        return False
    if resolved.parent != models_dir:
        return False
    return resolved.name.startswith(f"{ctx.run_id}_")


def _model_file(ctx: RunContext, model: ModelResult) -> tuple[Path, str]:
    """Return a loadable model path only when its origin is trusted.

    Accepted origins are (a) an exact path the orchestrator registered when it
    received this run's built-in training ``ModelResult``, or (b) a file the
    operator passed through the dedicated ``--trust-model`` run parameter.
    Matching a run directory and ``run_id`` filename prefix is not sufficient.
    Any other path, including ordinary request input paths, is refused before
    joblib is imported or called.
    """
    metadata = model.metadata if isinstance(model.metadata, dict) else {}
    raw = metadata.get("model_path")
    if not raw:
        raise SkipStep("model has no model_path; nothing to load")
    candidate = Path(str(raw)).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise SkipStep(f"model file is unavailable: {candidate}") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise SkipStep(f"model path is not a file: {resolved}")
    if resolved.suffix.lower() not in _SAFE_MODEL_SUFFIXES:
        raise SkipStep(f"model suffix is not allowed: {resolved.suffix}")

    registration = _registered_models(ctx).get(resolved)
    if registration is not None and _inside_run_models(ctx, resolved):
        return resolved, "current_run_registered"
    if resolved in _explicit_trusted_inputs(ctx):
        return resolved, "trusted_input"
    raise SkipStep(
        "refusing to load a model that was not registered by this run and is "
        "not explicitly trusted; if this file is a trusted input, declare it "
        f"with --trust-model {resolved}"
    )


def _declared_model_path(model: ModelResult) -> str | None:
    metadata = model.metadata if isinstance(model.metadata, dict) else {}
    raw = metadata.get("model_path")
    return str(raw) if raw else None


@register("explain.attribution")
class Attribution(BaseCapability):
    spec = CapabilitySpec(
        name="explain.attribution",
        version="1.0.0",
        title="模型归因与稳定性",
        description="对已保存模型做逐特征置换重要性，重复多次给出均值/标准差；用于报告解释。",
        stage="explain",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={
            "features": PortSpec("features", "features", True, "评估特征"),
            "model": PortSpec("model", "model", True, "含 model_path 的模型结果"),
        },
        output_ports={"attribution": PortSpec("attribution", "attribution", True, "归因结果")},
        params_schema={
            "type": "object",
            "properties": {
                "n_repeats": {"type": "integer", "minimum": 1, "maximum": 20},
                "random_state": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["模型未保存 model_path 时退化为已有 feature_importance；置换重要性对相关特征会分摊"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        model: ModelResult = inputs["model"]
        path = _declared_model_path(model)
        model_file: Path | None = None
        model_source = ""
        if path:
            model_file, model_source = _model_file(ctx, model)
            try:
                import joblib

                estimator = joblib.load(model_file)
            except Exception as exc:
                raise SkipStep(f"cannot load model for attribution: {exc}") from exc
            importance, stability = _permutation_importance(
                estimator, features, int(params.get("n_repeats", 5)), int(params.get("random_state", ctx.seed)),
                task=model.task,
            )
            if importance and max(abs(v) for v in importance.values()) < 1e-12 and model.feature_importance:
                importance = dict(model.feature_importance)
                stability = {k: 0.0 for k in importance}
                method = "stored_feature_importance_fallback"
            else:
                method = "permutation_importance"
        else:
            importance = dict(model.feature_importance)
            stability = {k: 0.0 for k in importance}
            method = "stored_feature_importance"
        if not importance:
            raise SkipStep("model has no attribution information")
        if max(abs(v) for v in importance.values()) < 1e-12 and features.y is not None:
            # All permutation/weight attributions are zero (common when features
            # are highly redundant).  Fall back to an explicitly labelled
            # univariate screening score rather than showing a misleading zero table.
            from sklearn.feature_selection import f_classif, f_regression

            try:
                scores, _ = (f_regression if model.task == "regression" else f_classif)(features.X, features.y)
                importance = {name: float(score) for name, score in zip(features.feature_names, np.nan_to_num(scores))}
                stability = {k: 0.0 for k in importance}
                method = "univariate_f_score_fallback"
            except Exception:
                pass
        result = AttributionResult(
            method=method,
            feature_importance={k: float(v) for k, v in importance.items()},
            stability={k: float(v) for k, v in stability.items()},
            metadata={
                "model": model.model_name,
                "backend": model.backend,
                "n_features": len(features.feature_names),
                **(
                    {"model_path": str(model_file), "model_source": model_source}
                    if model_file is not None
                    else {}
                ),
            },
        )
        return ModuleResult(outputs={"attribution": result}, metrics={"n_features": len(importance)})


@register("ml.external_validate")
class ExternalValidation(BaseCapability):
    spec = CapabilitySpec(
        name="ml.external_validate",
        version="1.1.0",
        title="外部/跨数据集验证",
        description="核对分类模型和外部特征声明，在独立 FeatureSet 上计算分类指标与混淆矩阵。",
        stage="ml",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={
            "features": PortSpec("features", "features", True, "外部测试特征"),
            "model": PortSpec("model", "model", True, "训练好的 ModelResult"),
        },
        output_ports={"model": PortSpec("model", "model", True, "外部验证结果")},
        params_schema={"type": "object", "properties": {}, "additionalProperties": False},
        limitations=["外部数据必须与训练特征列顺序一致；域偏移需单独报告"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        model: ModelResult = inputs["model"]
        path = _declared_model_path(model)
        if not path:
            raise SkipStep("external validation requires model.metadata.model_path")
        model_file, model_source = _model_file(ctx, model)
        if features.y is None or np.shape(features.y) != (len(features.X),) or not len(features.X):
            raise SkipStep("external validation requires one label per sample")
        if model.task != "classification" or len(model.classes) < 2:
            raise SkipStep("external validation requires a classifier and its classes")
        declared_names = model.metadata.get("feature_names")
        if declared_names is not None and list(declared_names) != features.feature_names:
            raise SkipStep("external feature names/order do not match the training schema")
        classes = [str(cls) for cls in model.classes]
        y = np.asarray(features.y).astype(str)
        if len(set(classes)) != len(classes) or not set(y).issubset(classes):
            raise SkipStep("external labels do not match the declared classes")
        try:
            import joblib

            estimator = joblib.load(model_file)
        except Exception as exc:
            raise SkipStep(f"cannot load model: {exc}") from exc
        trained_names = getattr(estimator, "feature_names_in_", None)
        if trained_names is not None and list(trained_names) != features.feature_names:
            raise SkipStep("external feature order disagrees with the fitted estimator")
        if getattr(estimator, "n_features_in_", features.X.shape[1]) != features.X.shape[1]:
            raise SkipStep("external feature count disagrees with the fitted estimator")
        trained_classes = getattr(estimator, "classes_", None)
        if trained_classes is not None and [str(c) for c in trained_classes] != classes:
            raise SkipStep("declared classes/order disagree with the fitted classifier")
        pred = np.asarray(estimator.predict(features.X)).astype(str)
        if pred.shape != y.shape or not set(pred).issubset(classes):
            raise SkipStep("classifier predictions contain unknown labels or mismatched rows")
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

        metrics = {
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, average="macro")),
            "n_samples": float(len(y)),
        }
        result = ModelResult(
            task="classification",
            model_name=model.model_name,
            backend=f"{model.backend}_external",
            metrics=metrics,
            cv_folds=0,
            predictions=pred,
            classes=classes,
            confusion_matrix=confusion_matrix(y, pred, labels=classes),
            metadata={
                "external": True,
                "feature_names": list(features.feature_names),
                "estimator_names_verified": trained_names is not None,
                "estimator_classes_verified": trained_classes is not None,
                "train_model": model.model_name,
                "model_path": str(model_file),
                "model_source": model_source,
            },
        )
        return ModuleResult(outputs={"model": result}, metrics=metrics)


@register("viz.calibration")
class CalibrationPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.calibration",
        version="1.0.0",
        title="概率校准图",
        description="可靠性曲线 + 预测概率直方图；需要 ModelResult.metadata.y_true。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"model": PortSpec("model", "model", True, "含概率与 y_true 的模型")},
        output_ports={"figure": PortSpec("figure", "figure", True, "校准图")},
        params_schema={
            "type": "object",
            "properties": {"n_bins": {"type": "integer", "minimum": 3, "maximum": 20}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        model: ModelResult = inputs["model"]
        y = model.metadata.get("y_true") if model.metadata else None
        if y is None or model.probabilities is None or len(model.classes) != 2:
            raise SkipStep("calibration plot needs binary probabilities and metadata.y_true")
        y = np.asarray(y)
        classes = list(model.classes)
        probs = model.probabilities[:, 1]
        y_bin = (np.asarray(y).astype(str) == str(classes[1])).astype(int)
        bins = np.linspace(0, 1, int(params.get("n_bins", 8)) + 1)
        centers, observed = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() > 0:
                centers.append(float(np.mean(probs[mask])))
                observed.append(float(np.mean(y_bin[mask])))
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        ax.plot(centers, observed, "o-", label="model")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title("Calibration")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = ctx.path("figures", f"calibration{ctx.metadata.get('output_suffix', '')}.png")
        from ..figstyle import save_figure
        paths = save_figure(fig, path.removesuffix(".png"))
        fig_obj = Figure(path=path, caption="概率校准可靠性曲线", kind="calibration", metadata={"svg": paths["svg"]})
        return ModuleResult(outputs={"figure": fig_obj}, metrics={"n_bins": len(centers)})


def _permutation_importance(estimator, features, n_repeats: int, seed: int, task: str = "classification") -> tuple[dict[str, float], dict[str, float]]:
    from sklearn.metrics import accuracy_score, r2_score

    if features.y is None:
        raise SkipStep("attribution requires labels")
    y = np.asarray(features.y)

    def score(X):
        pred = estimator.predict(X)
        return r2_score(y, pred) if task == "regression" else accuracy_score(y, pred)

    base = score(features.X)
    rng = np.random.default_rng(seed)
    values = {}
    stds = {}
    for j, name in enumerate(features.feature_names):
        drops = []
        for _ in range(n_repeats):
            X = features.X.copy()
            rng.shuffle(X[:, j])
            drops.append(base - score(X))
        values[name] = float(np.mean(drops))
        stds[name] = float(np.std(drops))
    return values, stds
