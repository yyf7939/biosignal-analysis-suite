"""Classical machine-learning capability.

All preprocessing that learns from data (scaling, PCA) lives inside the
cross-validation pipeline.  The fitted final model is saved for inspection, but
the reported metrics come from out-of-fold predictions only.
"""

from __future__ import annotations

from collections import Counter
import json
import csv
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import CapabilitySpec, FeatureSet, Figure, ModelResult, ModuleResult, PortSpec, RunContext, SkipStep, jsonable
from ..registry import register
from ..validation import (
    SplitError,
    infer_split_spec,
    make_inner_folds,
    make_outer_folds,
    model_split_metadata,
    simple_baseline,
)
from .util import BaseCapability, as_features, require_labels


# Ten classic algorithm families.  The same name selects the classifier or the
# regressor implementation according to the detected task.
ALGORITHMS: dict[str, dict[str, object]] = {
    "logreg": {"label": "Logistic Regression", "short": "Logistic", "tasks": ("classification",)},
    "lda": {"label": "Linear Discriminant Analysis", "short": "LDA", "tasks": ("classification",)},
    "gnb": {"label": "Gaussian Naive Bayes", "short": "Gaussian NB", "tasks": ("classification",)},
    "knn": {"label": "K-Nearest Neighbors", "short": "KNN", "tasks": ("classification", "regression")},
    "svm": {"label": "Support Vector Machine", "short": "SVM", "tasks": ("classification", "regression")},
    "dt": {"label": "Decision Tree", "short": "Decision Tree", "tasks": ("classification", "regression")},
    "rf": {"label": "Random Forest", "short": "Random Forest", "tasks": ("classification", "regression")},
    "et": {"label": "Extra Trees", "short": "Extra Trees", "tasks": ("classification", "regression")},
    "gb": {"label": "Gradient Boosting", "short": "Gradient Boosting", "tasks": ("classification", "regression")},
    "ridge": {"label": "Ridge Regression", "short": "Ridge", "tasks": ("regression",)},
}

PREPROCESSING_SCHEMES = (
    "median_impute",
    "median_impute+standardize",
    "median_impute+standardize+pca",
)
PREPROCESSING_LABELS = {
    "median_impute": "中位数填补",
    "median_impute+standardize": "中位数填补+标准化",
    "median_impute+standardize+pca": "中位数填补+标准化+PCA",
}
TASK_LABELS = {"classification": "分类", "regression": "回归"}


@register("ml.train_eval")
class TrainEvaluate(BaseCapability):
    spec = CapabilitySpec(
        name="ml.train_eval",
        version="1.0.0",
        title="机器学习训练与评估",
        description="交叉验证训练分类/回归模型；标准化与 PCA 在 CV 内拟合，输出指标、混淆矩阵与特征重要性。",
        stage="ml",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", False, "特征矩阵（含标签；cohort 模式可多输入）")},
        output_ports={
            "model": PortSpec("model", "model", True, "最佳算法模型与指标"),
            "features": PortSpec("features", "features", False, "用于模型的（聚合后）特征"),
            "figure": PortSpec("figure", "figure", False, "全算法对比图"),
        },
        variadic_inputs=True,
        params_schema={
            "type": "object",
            "properties": {
                "task": {"type": "string", "enum": ["auto", "classification", "regression"]},
                "mode": {"type": "string", "enum": ["single", "compare"]},
                "model": {"type": "string", "enum": ["logreg", "lda", "gnb", "knn", "svm", "dt", "rf", "et", "gb", "ridge"]},
                "cv": {"type": "integer", "minimum": 2, "maximum": 20},
                "dim_reduction": {"type": "string", "enum": ["none", "pca"]},
                "n_components": {"type": "number", "minimum": 0.5, "maximum": 1.0},
                "scale": {"type": "boolean"},
                "random_state": {"type": "integer"},
                "nested_cv": {"type": "boolean"},
                "param_grid": {"type": "object"},
                "split_policy": {"type": "string", "enum": ["auto", "group", "time", "independent"]},
                "embargo_s": {"type": "number", "minimum": 0},
                "cohort": {"type": "boolean"},
                "labels_path": {"type": "string"},
                "label_column": {"type": "string"},
            },
            "additionalProperties": False,
        },
        limitations=["compare 模式对每个算法做内部预处理选优；选择使用同一外层 CV，属于非嵌套选优；小样本可能导致部分算法失败，失败项会记录"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        feature_sets = [as_features(v) for v in inputs.values() if isinstance(v, FeatureSet)]
        if not feature_sets:
            raise SkipStep("ml.train_eval needs at least one FeatureSet input")
        mode = params.get("mode", "compare")
        if mode not in {"single", "compare"}:
            raise ValueError(f"unknown mode: {mode}")
        if params.get("cohort") or len(feature_sets) > 1:
            features = _cohort_aggregate(ctx, feature_sets, params)
            y = require_labels(features)
            task, detection = _resolve_task(params, y)
            result, comparison, figure = _compare(ctx, features, y, task, detection, params)
            return ModuleResult(
                outputs={"model": result, "features": features, "figure": figure},
                metrics={**result.metrics, "n_algorithms": len(comparison["algorithms"])},
            )
        features = feature_sets[0]
        y = require_labels(features)
        task, detection = _resolve_task(params, y)
        if mode == "compare":
            result, comparison, figure = _compare(ctx, features, y, task, detection, params)
            return ModuleResult(
                outputs={"model": result, "features": features, "figure": figure},
                metrics={**result.metrics, "n_algorithms": len(comparison["algorithms"])},
            )
        if task == "regression":
            result = _regression(ctx, features, y, params)
        else:
            result = _classification(ctx, features, y, params)
        result.outputs["model"].metadata.setdefault("task_detection", detection)
        result.outputs["features"] = features
        return result


def _make_estimator(model: str, task: str, params: dict[str, Any]):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    seed = int(params.get("random_state", 42))
    if task == "classification":
        if model == "logreg":
            return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
        if model == "lda":
            return LinearDiscriminantAnalysis()
        if model == "gnb":
            return GaussianNB()
        if model == "knn":
            return KNeighborsClassifier(n_neighbors=5)
        if model == "svm":
            return SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
        if model == "dt":
            return DecisionTreeClassifier(random_state=seed)
        if model == "rf":
            return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
        if model == "et":
            return ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
        if model == "gb":
            return GradientBoostingClassifier(random_state=seed)
        raise ValueError(f"unknown classification model: {model}")
    if model == "ridge":
        return Ridge(alpha=1.0, random_state=seed)
    if model == "knn":
        return KNeighborsRegressor(n_neighbors=5)
    if model == "svm":
        return SVR(kernel="rbf")
    if model == "dt":
        return DecisionTreeRegressor(random_state=seed)
    if model == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1)
    if model == "et":
        return ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=1)
    if model == "gb":
        return GradientBoostingRegressor(random_state=seed)
    raise ValueError(f"unknown regression model: {model}")


def _pipeline_for_scheme(model: str, task: str, scheme: str, params: dict[str, Any]):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scheme in {"median_impute+standardize", "median_impute+standardize+pca"}:
        steps.append(("scale", StandardScaler()))
    if scheme == "median_impute+standardize+pca":
        steps.append(("pca", PCA(n_components=float(params.get("n_components", 0.95)), svd_solver="full")))
    steps.append(("model", _make_estimator(model, task, params)))
    return Pipeline(steps)


def _build_pipeline(params: dict[str, Any], task: str):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if params.get("scale", True):
        steps.append(("scale", StandardScaler()))
    if params.get("dim_reduction", "none") == "pca":
        steps.append(("pca", PCA(n_components=float(params.get("n_components", 0.95)), svd_solver="full")))
    steps.append(("model", _make_estimator(params.get("model", "logreg" if task == "classification" else "ridge"), task, params)))
    return Pipeline(steps)


def _resolve_task(params: dict[str, Any], y: np.ndarray) -> tuple[str, dict[str, Any]]:
    requested = str(params.get("task", "auto"))
    if requested in {"classification", "regression"}:
        return requested, {
            "task": requested,
            "method": "explicit",
            "reason": f"params.task={requested}，使用显式任务类型",
        }
    return _detect_task(y)


def _detect_task(y: np.ndarray) -> tuple[str, dict[str, Any]]:
    arr = np.asarray(y)
    n = int(len(arr))
    unique = np.unique(arr)
    base = {"n_samples": n, "n_unique": int(len(unique)), "dtype": str(arr.dtype), "method": "auto"}
    if arr.dtype.kind in {"U", "S", "O", "b"}:
        return "classification", {
            **base,
            "task": "classification",
            "reason": "标签为非数值或布尔型 → 分类",
            "integer_like": False,
            "unique_threshold": None,
        }
    try:
        numeric = arr.astype(float)
    except (TypeError, ValueError):
        return "classification", {
            **base,
            "task": "classification",
            "reason": "标签无法转换为数值 → 分类",
            "integer_like": False,
            "unique_threshold": None,
        }
    integer_like = bool(np.allclose(numeric, np.round(numeric)))
    threshold = max(2, min(20, n // 5))
    if len(unique) <= 2:
        task = "classification"
        reason = "数值标签唯一值 ≤2 个 → 二分类"
    elif integer_like and len(unique) <= threshold:
        task = "classification"
        reason = f"整数型标签唯一值 {len(unique)} ≤ 阈值 {threshold} → 分类"
    else:
        task = "regression"
        reason = (
            f"标签为{'整数型' if integer_like else '连续型'}，唯一值 {len(unique)} > 阈值 {threshold} → 回归"
        )
    return task, {
        **base,
        "task": task,
        "reason": reason,
        "integer_like": integer_like,
        "unique_threshold": threshold,
    }


def _score_name(task: str) -> str:
    return "balanced_accuracy" if task == "classification" else "r2"


def _metrics_from_predictions(task: str, y: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    if task == "classification":
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

        return {
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "f1_macro": float(f1_score(y, predictions, average="macro")),
            "n_samples": float(len(y)),
        }
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

    return {
        "r2": float(r2_score(y, predictions)),
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(root_mean_squared_error(y, predictions)),
        "n_samples": float(len(y)),
    }


def _compare_algorithm(
    ctx,
    features,
    y,
    task: str,
    name: str,
    params: dict[str, Any],
    spec,
    folds,
) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import cross_val_score

    label = str(ALGORITHMS[name]["label"])
    record: dict[str, Any] = {
        "algorithm": name,
        "label": label,
        "short": str(ALGORITHMS[name].get("short", label)),
        "supported_tasks": list(ALGORITHMS[name]["tasks"]),
        "status": "failed",
        "preprocessing": None,
        "preprocessing_label": None,
        "preprocessing_by_fold": [],
        "selection_score": None,
        "metrics": {},
        "error": None,
        "inner_cv_strategy": None,
    }
    try:
        if len(folds) < 2:
            raise ValueError("not enough outer folds")
        predictions = np.full(len(y), fill_value=np.nan, dtype=object if task == "classification" else float)
        probabilities = None
        classes = np.unique(y)
        if task == "classification":
            probabilities = np.zeros((len(y), len(classes)), dtype=float)
        selected: list[str] = []
        best_scores: list[float] = []
        inner_strategies: list[str] = []
        for train, test in folds:
            inner_plan = make_inner_folds(spec, train, y, params, task=task)
            inner_folds = inner_plan.folds if inner_plan is not None else None
            if inner_plan is not None:
                inner_strategies.append(inner_plan.strategy)
            candidate_scores: dict[str, float] = {}
            for scheme in PREPROCESSING_SCHEMES:
                try:
                    pipe = _pipeline_for_scheme(name, task, scheme, params)
                    if inner_folds is None:
                        candidate_scores[scheme] = 0.0
                        continue
                    scores = cross_val_score(
                        pipe,
                        features.X[train],
                        y[train],
                        cv=inner_folds,
                        scoring=_score_name(task),
                        error_score=np.nan,
                    )
                    scores = np.asarray(scores, dtype=float)
                    if np.isfinite(scores).any():
                        candidate_scores[scheme] = float(np.nanmean(scores))
                except Exception:
                    continue
            if not candidate_scores:
                raise ValueError("all preprocessing candidates failed")
            scheme = max(candidate_scores, key=candidate_scores.get)
            selected.append(scheme)
            best_scores.append(candidate_scores[scheme])
            pipe = _pipeline_for_scheme(name, task, scheme, params)
            pipe.fit(features.X[train], y[train])
            predictions[test] = pipe.predict(features.X[test])
            if task == "classification":
                try:
                    local = pipe.predict_proba(features.X[test])
                    local_classes = list(pipe.classes_)
                    for i, cls in enumerate(local_classes):
                        probabilities[test, np.where(classes == cls)[0][0]] = local[:, i]
                except Exception:
                    probabilities = None
        if len(selected) != len(folds):
            raise ValueError("not all outer folds completed")
        metrics = _metrics_from_predictions(task, y, predictions)
        preprocessing = Counter(selected).most_common(1)[0][0]
        record.update(
            {
                "status": "ok",
                "preprocessing": preprocessing,
                "preprocessing_label": PREPROCESSING_LABELS[preprocessing],
                "preprocessing_by_fold": selected,
                "selection_score": float(np.mean(best_scores))
                if inner_strategies and np.isfinite(best_scores).any()
                else None,
                "inner_cv_strategy": sorted(set(inner_strategies)) or None,
                "metrics": metrics,
                "predictions": predictions,
                "probabilities": probabilities,
                "classes": [str(c) for c in classes],
                "confusion_matrix": confusion_matrix(y, predictions, labels=classes) if task == "classification" else None,
            }
        )
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def _compare(ctx, features, y, task: str, detection: dict[str, Any], params: dict[str, Any]):
    import numpy as np

    spec = infer_split_spec(ctx, features, params)
    try:
        folds = make_outer_folds(spec, y, params, task=task)
    except SplitError as exc:
        raise SkipStep(f"leakage-aware split failed: {exc}") from exc
    baseline = simple_baseline(y, folds, task)
    records = []
    for name, meta in ALGORITHMS.items():
        if task not in meta["tasks"]:
            records.append(
                {
                    "algorithm": name,
                    "label": str(meta["label"]),
                    "short": str(meta.get("short", meta["label"])),
                    "supported_tasks": list(meta["tasks"]),
                    "status": "not_applicable",
                    "preprocessing": None,
                    "preprocessing_label": None,
                    "preprocessing_by_fold": [],
                    "selection_score": None,
                    "metrics": {},
                    "error": None,
                }
            )
            continue
        records.append(_compare_algorithm(ctx, features, y, task, name, params, spec, folds))
    successes = [r for r in records if r["status"] == "ok"]
    if not successes:
        errors = {r["algorithm"]: r.get("error") for r in records if r["status"] == "failed"}
        raise SkipStep(f"all ML algorithms failed in comparison mode: {errors}")
    primary = "balanced_accuracy" if task == "classification" else "r2"
    best = max(successes, key=lambda r: float(r["metrics"].get(primary, -np.inf)))
    best_scheme = best["preprocessing"]
    final_pipeline = _pipeline_for_scheme(best["algorithm"], task, best_scheme, params)
    final_pipeline.fit(features.X, y)
    model_path = ctx.path("models", f"{ctx.run_id}_ml_{best['algorithm']}{ctx.metadata.get('output_suffix', '')}.joblib")
    try:
        import joblib

        joblib.dump(final_pipeline, model_path)
    except Exception:
        model_path = ""
    metrics = dict(best["metrics"])
    calibration = {}
    if task == "classification" and best.get("probabilities") is not None and len(np.unique(y)) == 2:
        calibration = _calibration_metrics(y, best["probabilities"], np.unique(y))
        metrics.update({k: v for k, v in calibration.items() if isinstance(v, (int, float))})
    result = ModelResult(
        task=task,
        model_name=str(ALGORITHMS[best["algorithm"]]["label"]),
        backend="sklearn",
        metrics=metrics,
        cv_folds=int(len(best["preprocessing_by_fold"])),
        predictions=np.asarray(best["predictions"]),
        probabilities=best.get("probabilities"),
        feature_importance=_importance(final_pipeline, features, y, params),
        confusion_matrix=best.get("confusion_matrix"),
        classes=best.get("classes", []),
        metadata={
            "best_algorithm": best["algorithm"],
            "best_preprocessing": best_scheme,
            "best_preprocessing_label": PREPROCESSING_LABELS[best_scheme],
            "preprocessing_by_fold": best["preprocessing_by_fold"],
            "selection_method": "outer CV; inner CV selects preprocessing per fold; majority scheme for final fit",
            "task_detection": detection,
            "model_comparison": records,
            "n_algorithms_run": int(sum(1 for r in records if r["status"] != "not_applicable")),
            "n_algorithms_failed": int(sum(1 for r in records if r["status"] == "failed")),
            "primary_metric": primary,
            "model_path": model_path,
            "feature_names": list(features.feature_names),
            "y_true": [jsonable(v) for v in y],
            "calibration_metrics": {k: float(v) for k, v in calibration.items() if isinstance(v, (int, float))},
            "cv_strategy": spec.metadata.get("cv_strategy"),
            "split_mode": spec.mode,
            "split_reason": spec.reason,
            "leakage_check": model_split_metadata(spec, folds, y, task)["leakage_check"],
            "cv_fold_details": [fold.detail for fold in folds],
            "simple_baseline": baseline,
            "inner_cv_strategy": sorted({str(r["inner_cv_strategy"]) for r in records if r.get("inner_cv_strategy")}),
        },
    )
    comparison = {
        "task": task,
        "task_detection": detection,
        "algorithms": records,
        "best_algorithm": best["algorithm"],
        "best_label": str(ALGORITHMS[best["algorithm"]]["label"]),
        "best_preprocessing": best_scheme,
            "best_preprocessing_label": PREPROCESSING_LABELS[best_scheme],
        "primary_metric": primary,
        "n_samples": int(len(y)),
        "n_supported": int(sum(1 for r in records if r["status"] != "not_applicable")),
        "n_run": int(sum(1 for r in records if r["status"] != "not_applicable")),
        "n_failed": int(sum(1 for r in records if r["status"] == "failed")),
        "split_mode": spec.mode,
        "cv_strategy": spec.metadata.get("cv_strategy"),
        "leakage_check": model_split_metadata(spec, folds, y, task)["leakage_check"],
        "cv_fold_details": [fold.detail for fold in folds],
        "simple_baseline": baseline,
    }
    figure = _comparison_figure(ctx, comparison)
    return result, comparison, figure


def _comparison_figure(ctx, comparison: dict[str, Any]):
    import matplotlib.pyplot as plt

    from ..figstyle import PALETTE, apply_style, panel_label, save_figure

    apply_style(font_size=8)
    records = comparison["algorithms"]
    ok = [r for r in records if r["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    labels = [str(r.get("short", r["label"])) for r in ok]
    values = [float(r["metrics"].get(comparison["primary_metric"], np.nan)) for r in ok]
    colors = [PALETTE["red"] if r["algorithm"] == comparison["best_algorithm"] else PALETTE["blue_secondary"] for r in ok]
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color=PALETTE["neutral_mid"], lw=1, ls="--")
    ax.set_xlabel("Balanced accuracy" if comparison["primary_metric"] == "balanced_accuracy" else "R²")
    ax.set_title("Primary metric")
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=6.5)
    ax = axes[1]
    ax.axis("off")
    rows = []
    for r in records:
        if r["status"] == "ok":
            secondary = (
                f"Acc {r['metrics'].get('accuracy', float('nan')):.3f}; F1 {r['metrics'].get('f1_macro', float('nan')):.3f}"
                if comparison["task"] == "classification"
                else f"MAE {r['metrics'].get('mae', float('nan')):.2f}; RMSE {r['metrics'].get('rmse', float('nan')):.2f}"
            )
            rows.append([str(r.get("short", r["label"])), f"{r['metrics'].get(comparison['primary_metric'], float('nan')):.3f}", secondary, str(r.get("preprocessing_label") or r["preprocessing"])])
        else:
            status = "不适用" if r["status"] == "not_applicable" else "失败"
            rows.append([str(r.get("short", r["label"])), status, "-", str(r.get("error") or status)[:38]])
    table = ax.table(
        cellText=rows,
        colLabels=["Algorithm", "Balanced acc" if comparison["primary_metric"] == "balanced_accuracy" else "R²", "Also", "Preprocessing/status"],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.2)
    table.scale(1, 1.12)
    table.auto_set_column_width(col=list(range(4)))
    for i, r in enumerate(records):
        if r["algorithm"] == comparison["best_algorithm"]:
            for j in range(4):
                table[(i + 1, j)].set_facecolor("#F4D6D4")
    ax.set_title("All algorithms")
    for label, ax in zip("ab", axes):
        panel_label(ax, label)
    primary_label = "Balanced accuracy" if comparison["primary_metric"] == "balanced_accuracy" else "R²"
    caption = (
        f"ML 算法对比（{TASK_LABELS.get(comparison['task'], comparison['task'])}；n={comparison['n_samples']}；"
        f"主指标={primary_label}；最佳={comparison['best_label']}；"
        f"预处理={comparison.get('best_preprocessing_label', comparison['best_preprocessing'])}）"
    )
    base = Path(ctx.path("figures", f"ml_algorithm_comparison{ctx.metadata.get('output_suffix', '')}.png")).with_suffix("")
    paths = save_figure(fig, base, formats=("png", "svg"), dpi=300)
    return Figure(path=paths["png"], caption=caption, kind="ml_comparison", metadata={"svg": paths["svg"]})


def _classification(ctx: RunContext, features, y, params) -> ModuleResult:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )
    spec = infer_split_spec(ctx, features, params)
    try:
        folds = make_outer_folds(spec, y, params, task="classification")
    except SplitError as exc:
        raise SkipStep(f"leakage-aware split failed: {exc}") from exc
    labels = np.unique(y)
    predictions = np.empty(len(y), dtype=object)
    probabilities = np.zeros((len(y), len(labels)), dtype=float)
    probabilities_ok = True
    inner_strategies: list[str] = []
    for train, test in folds:
        pipeline = _build_pipeline(params, "classification")
        estimator = pipeline
        if params.get("nested_cv", False):
            from sklearn.model_selection import GridSearchCV

            inner_plan = make_inner_folds(spec, train, y, params, task="classification")
            if inner_plan is not None:
                inner_strategies.append(inner_plan.strategy)
                grid = params.get("param_grid") or _default_param_grid(params)
                estimator = GridSearchCV(
                    pipeline,
                    grid,
                    cv=inner_plan.folds,
                    n_jobs=1,
                    scoring="balanced_accuracy",
                    error_score=np.nan,
                )
        try:
            estimator.fit(features.X[train], y[train])
        except ValueError as exc:
            raise SkipStep(f"cross-validation failed: {exc}") from exc
        predictions[test] = estimator.predict(features.X[test])
        try:
            local = estimator.predict_proba(features.X[test])
            local_classes = list(getattr(estimator, "classes_", labels))
            for column, cls in enumerate(local_classes):
                target = np.where(labels == cls)[0]
                if target.size:
                    probabilities[test, target[0]] = local[:, column]
        except (ValueError, AttributeError):
            probabilities_ok = False
    if not probabilities_ok:
        probabilities = None
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "f1_macro": float(f1_score(y, predictions, average="macro")),
        "n_samples": float(len(y)),
        "n_classes": float(len(labels)),
    }
    if probabilities is not None and len(labels) == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y, probabilities[:, 1]))
        except ValueError:
            pass
    calibration = _calibration_metrics(y, probabilities, labels) if probabilities is not None else {}
    metrics.update({k: v for k, v in calibration.items() if isinstance(v, (int, float))})
    cm = confusion_matrix(y, predictions, labels=labels)
    pipeline = _build_pipeline(params, "classification")
    pipeline.fit(features.X, y)
    importance = _importance(pipeline, features, y, params)
    model_path = ctx.path("models", f"{ctx.run_id}_ml{ctx.metadata.get('output_suffix', '')}.joblib")
    try:
        import joblib

        joblib.dump(pipeline, model_path)
    except Exception:
        model_path = ""
    result = ModelResult(
        task="classification",
        model_name=str(params.get("model", "logreg")),
        backend="sklearn",
        metrics=metrics,
        cv_folds=len(folds),
        predictions=np.asarray(predictions),
        probabilities=probabilities,
        feature_importance=importance,
        confusion_matrix=cm,
        classes=[str(c) for c in labels],
        metadata={
            "cv_strategy": spec.metadata.get("cv_strategy"),
            "nested_cv": bool(params.get("nested_cv", False)),
            "inner_cv_strategy": sorted(set(inner_strategies)) or None,
            "split_mode": spec.mode,
            "split_reason": spec.reason,
            "dim_reduction": params.get("dim_reduction", "none"),
            "leakage_policy": "learned transforms fitted inside each fold; group/time-aware outer and inner splits",
            "model_path": model_path,
            "feature_names": list(features.feature_names),
            "class_distribution": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "y_true": [str(v) for v in y],
            "calibration_metrics": {k: float(v) for k, v in calibration.items() if isinstance(v, (int, float))},
            "calibration_curve": calibration.get("curve", []),
        },
    )
    result.metadata.update(
        model_split_metadata(
            spec,
            folds,
            y,
            "classification",
            inner_strategy=sorted(set(inner_strategies))[0] if inner_strategies else None,
        )
    )
    return ModuleResult(
        outputs={"model": result},
        metrics={"accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"]},
    )


def _regression(ctx: RunContext, features, y, params) -> ModuleResult:
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

    spec = infer_split_spec(ctx, features, params)
    try:
        folds = make_outer_folds(spec, y, params, task="regression")
    except SplitError as exc:
        raise SkipStep(f"leakage-aware split failed: {exc}") from exc
    predictions = np.empty(len(y), dtype=float)
    for train, test in folds:
        pipeline = _build_pipeline(params, "regression")
        pipeline.fit(features.X[train], y[train])
        predictions[test] = pipeline.predict(features.X[test])
    try:
        metrics = {
            "r2": float(r2_score(y, predictions)),
            "mae": float(mean_absolute_error(y, predictions)),
            "rmse": float(root_mean_squared_error(y, predictions)),
            "n_samples": float(len(y)),
        }
    except ValueError as exc:
        raise SkipStep(f"cross-validation failed: {exc}") from exc
    pipeline = _build_pipeline(params, "regression")
    pipeline.fit(features.X, y)
    model_path = ctx.path("models", f"{ctx.run_id}_regression{ctx.metadata.get('output_suffix', '')}.joblib")
    try:
        import joblib

        joblib.dump(pipeline, model_path)
    except Exception:
        model_path = ""
    result = ModelResult(
        task="regression",
        model_name=str(params.get("model", "ridge")),
        backend="sklearn",
        metrics=metrics,
        cv_folds=len(folds),
        predictions=np.asarray(predictions),
        feature_importance=_importance(pipeline, features, y, params),
        metadata={
            "cv_strategy": spec.metadata.get("cv_strategy"),
            "split_mode": spec.mode,
            "split_reason": spec.reason,
            "leakage_policy": "learned transforms fitted inside each fold; group/time-aware outer splits",
            "model_path": model_path,
            "y_true": [float(v) for v in y],
            "feature_names": list(features.feature_names),
        },
    )
    result.metadata.update(model_split_metadata(spec, folds, y, "regression"))
    return ModuleResult(outputs={"model": result}, metrics=metrics)


def _default_param_grid(params: dict[str, Any]) -> dict[str, list[Any]]:
    model = params.get("model", "logreg")
    if model == "logreg":
        return {"model__C": [0.01, 0.1, 1.0, 10.0]}
    if model == "svm":
        return {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", 0.01, 0.1]}
    if model == "rf":
        return {"model__n_estimators": [100, 300], "model__max_depth": [None, 5, 10]}
    return {}


def _calibration_metrics(y, probabilities, labels) -> dict[str, Any]:
    """Brier/ECE and a reliability curve for binary classifiers."""
    if probabilities is None or len(labels) != 2:
        return {}
    y_bin = (np.asarray(y).astype(str) == str(labels[1])).astype(int)
    p = np.clip(np.asarray(probabilities[:, 1], dtype=np.float64), 1e-6, 1 - 1e-6)
    brier = float(np.mean((p - y_bin) ** 2))
    edges = np.linspace(0, 1, 11)
    ece = 0.0
    curve = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi)
        if mask.sum() == 0:
            continue
        conf = float(np.mean(p[mask]))
        obs = float(np.mean(y_bin[mask]))
        ece += float(mask.mean()) * abs(conf - obs)
        curve.append(
            {"bin_low": float(lo), "bin_high": float(hi), "confidence": conf, "observed": obs, "n": int(mask.sum())}
        )
    return {"brier": brier, "ece": float(ece), "curve": curve}


def _cohort_aggregate(ctx: RunContext, feature_sets: list[FeatureSet], params: dict[str, Any]) -> FeatureSet:
    labels_path = params.get("labels_path") or ctx.request.metadata.get("cohort_labels_path")
    if not labels_path:
        raise SkipStep("cohort mode requires labels_path")
    labels, label_name = _read_labels(
        Path(labels_path),
        label_column=params.get("label_column") or ctx.request.metadata.get("cohort_label_column", "BBS Score"),
    )
    rows: dict[str, dict[str, list[float]]] = {}
    tasks: set[str] = set()
    for fs in feature_sets:
        subject = _normalize_subject(fs.metadata.get("subject_id"))
        task = str(fs.metadata.get("task") or "task")
        tasks.add(task)
        bucket = rows.setdefault(subject, {})
        for j, name in enumerate(fs.feature_names):
            bucket.setdefault(f"{task}::{name}", []).extend(float(v) for v in fs.X[:, j] if np.isfinite(v))
        for ch, info in (fs.metadata.get("fatigue_slopes") or {}).items():
            if isinstance(info, dict) and "slope_hz_per_s" in info:
                bucket.setdefault(f"{task}::{ch}_slope_hz_per_s", []).append(float(info["slope_hz_per_s"]))
    missing = sorted(rows.keys() - labels.keys())
    if missing:
        raise SkipStep(f"外部标签缺少受试者 {missing}，拒绝静默丢弃记录")
    subjects = sorted(rows, key=_subject_sort_key)
    if len(subjects) < 3:
        raise SkipStep(f"only {len(subjects)} subjects have both features and labels")
    keys = sorted({k for s in subjects for k in rows[s]})
    X = np.full((len(subjects), len(keys)), np.nan, dtype=np.float64)
    for i, subject in enumerate(subjects):
        for j, key in enumerate(keys):
            values = rows[subject].get(key, [])
            if values:
                X[i, j] = float(np.mean(values))
    y = np.asarray([labels[s] for s in subjects], dtype=np.float64)
    return FeatureSet(
        X=X,
        feature_names=keys,
        y=y,
        groups=np.asarray(subjects),
        sample_ids=subjects,
        modality="EMG",
        metadata={
            "cohort": True,
            "label_name": label_name,
            "labels_path": str(labels_path),
            "n_subjects": len(subjects),
            "tasks": sorted(tasks),
            "missing_cells": int(np.isnan(X).sum()),
        },
    )


def _read_labels(path: Path, label_column: str) -> tuple[dict[str, float], str]:
    if not path.exists():
        raise SkipStep(f"labels file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        try:
            import openpyxl
        except ImportError as exc:
            raise SkipStep("reading xlsx labels requires openpyxl") from exc
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        if not rows:
            raise SkipStep(f"empty labels workbook: {path}")
        header = [str(x).strip() if x is not None else "" for x in rows[0]]
        data = [dict(zip(header, row)) for row in rows[1:] if any(v is not None for v in row)]
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        data = payload if isinstance(payload, list) else payload.get("rows", [])
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            data = list(csv.DictReader(fh))
    labels: dict[str, float] = {}
    for idx, row in enumerate(data, start=1):
        ids = {_normalize_subject(row[k]) for k in ("participant_id", "subject_id", "ID")
               if k in row and row[k] is not None and str(row[k]).strip()}
        if len(ids) != 1:
            raise SkipStep(f"标签表第 {idx} 条受试者编号缺失或冲突")
        subject = ids.pop()
        if subject in labels:
            raise SkipStep(f"标签表受试者编号重复: {subject}")
        value = row.get(label_column)
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise SkipStep(f"{subject}: 标签列 {label_column} 缺失或非数值") from None
        if not np.isfinite(number):
            raise SkipStep(f"{subject}: 标签列 {label_column} 不是有限值")
        labels[subject] = number
    return labels, label_column


def _normalize_subject(value: Any) -> str:
    subject = "" if value is None else str(value).strip().casefold()
    if not subject:
        raise SkipStep("记录缺少受试者编号")
    m = re.fullmatch(r"(?:sub[-_]?)?(\d+)(?:\.0+)?", subject)
    return f"sub-{int(m.group(1)):02d}" if m else subject


def _subject_sort_key(subject: str) -> tuple[int, str]:
    m = re.search(r"(\d+)", subject)
    return (int(m.group(1)) if m else 10**9, subject)


def _importance(pipeline, features, y, params) -> dict[str, float]:
    model = pipeline.named_steps.get("model")
    names = list(features.feature_names)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        values = np.abs(np.mean(coef, axis=0)) if coef.ndim > 1 else np.abs(coef)
        if len(values) == len(names):
            return {name: float(value) for name, value in zip(names, values)}
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
        if len(values) == len(names):
            return {name: float(value) for name, value in zip(names, values)}
    # PCA or kernel models: permutation importance on the original features.
    try:
        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            pipeline, features.X, y, n_repeats=3, random_state=int(params.get("random_state", 42)), n_jobs=1
        )
        return {name: float(value) for name, value in zip(names, result.importances_mean)}
    except Exception:
        return {}
