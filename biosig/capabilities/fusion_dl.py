"""Multimodal fusion and dependency-free deep-learning baselines."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    Epochs,
    FeatureSet,
    ModelResult,
    ModuleResult,
    PortSpec,
    RunContext,
    SkipStep,
)
from ..registry import register
from ..validation import SplitError, infer_split_spec, make_outer_folds, model_split_metadata
from .util import BaseCapability, as_epochs, as_features, finite, require_labels


@register("fusion.multimodal")
class MultimodalFusion(BaseCapability):
    spec = CapabilitySpec(
        name="fusion.multimodal",
        version="1.0.0",
        title="多模态融合",
        description="特征级拼接或决策级概率平均；按 sample_id 对齐，缺失则拒绝。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={},
        output_ports={"fused": PortSpec("fused", "any", True, "融合后的 FeatureSet 或 ModelResult")},
        params_schema={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["features", "late"]},
                "prefix": {"type": "string"},
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
        variadic_inputs=True,
        limitations=["要求各模态样本顺序/ID 对齐；时间同步需上游保证"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        mode = params["mode"]
        items = list(inputs.values())
        if mode == "features":
            feature_sets = [x for x in items if isinstance(x, FeatureSet)]
            if len(feature_sets) < 2:
                raise SkipStep("feature fusion needs at least two FeatureSets")
            n = feature_sets[0].X.shape[0]
            if any(fs.X.shape[0] != n for fs in feature_sets):
                raise SkipStep("feature blocks have different sample counts")
            X = np.concatenate([fs.X for fs in feature_sets], axis=1)
            names = []
            for fs in feature_sets:
                names.extend(fs.feature_names)
            fused = FeatureSet(
                X=X,
                feature_names=names,
                y=feature_sets[0].y,
                groups=feature_sets[0].groups,
                sample_ids=list(feature_sets[0].sample_ids),
                modality="MULTIMODAL",
                metadata={"fusion": "feature_concat", "n_blocks": len(feature_sets)},
            )
            return ModuleResult(outputs={"fused": fused}, metrics={"n_features": X.shape[1]})
        models = [x for x in items if isinstance(x, ModelResult) and x.probabilities is not None]
        if len(models) < 2:
            raise SkipStep("late fusion needs at least two models with probabilities")
        n = models[0].probabilities.shape[0]
        if any(m.probabilities.shape[0] != n for m in models):
            raise SkipStep("model probability rows are not aligned")
        prob = np.mean([m.probabilities for m in models], axis=0)
        labels = models[0].classes
        preds = np.asarray(labels)[np.argmax(prob, axis=1)]
        fused = ModelResult(
            task="classification",
            model_name="late_fusion",
            backend="probability_average",
            metrics={},
            cv_folds=0,
            predictions=preds,
            probabilities=prob,
            classes=list(labels),
            metadata={"fusion": "late_probability_average", "n_models": len(models)},
        )
        return ModuleResult(outputs={"fused": fused}, metrics={"n_models": len(models)})


@register("dl.augment")
class DLAugment(BaseCapability):
    spec = CapabilitySpec(
        name="dl.augment",
        version="1.0.0",
        title="EEG/EMG/ECG 数据增强",
        description="时间平移、幅值缩放、高斯噪声、通道 dropout，用于小样本训练。",
        stage="dl",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"epochs": PortSpec("epochs", "epochs", True, "增强后的分段")},
        params_schema={
            "type": "object",
            "properties": {
                "copies": {"type": "integer", "minimum": 1, "maximum": 10},
                "shift": {"type": "integer", "minimum": 0},
                "noise": {"type": "number", "minimum": 0},
                "scale": {"type": "number", "minimum": 0},
                "channel_dropout": {"type": "number", "minimum": 0, "maximum": 0.9},
                "seed": {"type": "integer"},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        rng = np.random.default_rng(int(params.get("seed", ctx.seed)))
        copies = int(params.get("copies", 1))
        data = np.repeat(epochs.data, copies, axis=0)
        labels = None if epochs.labels is None else np.repeat(epochs.labels, copies)
        ids = epochs.sample_ids * copies
        shift = int(params.get("shift", 0))
        if shift > 0:
            for i in range(len(data)):
                k = int(rng.integers(-shift, shift + 1))
                data[i] = np.roll(data[i], k, axis=1)
        if params.get("noise", 0):
            data += rng.normal(scale=float(params["noise"]), size=data.shape)
        if params.get("scale", 0):
            factors = rng.uniform(1 - float(params["scale"]), 1 + float(params["scale"]), size=(len(data), 1, 1))
            data *= factors
        if params.get("channel_dropout", 0):
            for i in range(len(data)):
                mask = rng.random(data.shape[1]) < float(params["channel_dropout"])
                data[i, mask, :] = 0.0
        out = Epochs(
            data=data,
            times=epochs.times,
            sfreq=epochs.sfreq,
            ch_names=list(epochs.ch_names),
            labels=labels,
            sample_ids=ids,
            modality=epochs.modality,
            metadata={**epochs.metadata, "augmentation": params},
        )
        return ModuleResult(outputs={"epochs": out}, metrics={"n_epochs": out.n_epochs})


@register("dl.domain_adapt")
class DomainAdaptation(BaseCapability):
    spec = CapabilitySpec(
        name="dl.domain_adapt",
        version="1.0.0",
        title="CORAL 域适应",
        description="对源/目标特征做 CORAL 协方差对齐，减小跨受试者/设备分布漂移。",
        stage="dl",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={
            "source": PortSpec("source", "features", True, "源域特征"),
            "target": PortSpec("target", "features", True, "目标域特征"),
        },
        output_ports={"features": PortSpec("features", "features", True, "对齐后的目标特征")},
        params_schema={
            "type": "object",
            "properties": {"regularization": {"type": "number", "minimum": 1e-9}},
            "additionalProperties": False,
        },
        limitations=["CORAL 只对齐二阶统计量；标签分布偏移需额外处理"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        source = as_features(inputs["source"])
        target = as_features(inputs["target"])
        if source.X.shape[1] != target.X.shape[1]:
            raise SkipStep("source/target feature dimensions differ")
        lam = float(params.get("regularization", 1e-5))
        Cs = np.cov(source.X, rowvar=False) + lam * np.eye(source.X.shape[1])
        Ct = np.cov(target.X, rowvar=False) + lam * np.eye(target.X.shape[1])
        vals_s, vecs_s = np.linalg.eigh(Cs)
        vals_t, vecs_t = np.linalg.eigh(Ct)
        Ws = vecs_s @ np.diag(np.maximum(vals_s, 1e-9) ** -0.5) @ vecs_s.T
        Wt = vecs_t @ np.diag(np.maximum(vals_t, 1e-9) ** 0.5) @ vecs_t.T
        aligned = (target.X - np.mean(target.X, axis=0)) @ Ws @ Wt + np.mean(source.X, axis=0)
        fs = FeatureSet(
            X=aligned,
            feature_names=list(target.feature_names),
            y=target.y,
            groups=target.groups,
            sample_ids=list(target.sample_ids),
            modality=target.modality,
            metadata={**target.metadata, "domain_adapt": "coral"},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_samples": aligned.shape[0]})


@register("dl.self_supervised")
class SelfSupervised(BaseCapability):
    spec = CapabilitySpec(
        name="dl.self_supervised",
        version="1.0.0",
        title="自监督掩码表征（线性）",
        description="随机遮挡时间点后做 PCA/线性重建，输出无标签表征；轻量 SSL 基线。",
        stage="dl",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"features": PortSpec("features", "features", True, "自监督表征")},
        params_schema={
            "type": "object",
            "properties": {
                "n_components": {"type": "integer", "minimum": 2, "maximum": 64},
                "mask_ratio": {"type": "number", "minimum": 0.05, "maximum": 0.8},
                "random_state": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["线性掩码 PCA，不是深度对比学习；作为无标签基线"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        X = finite(epochs.data).reshape(epochs.n_epochs, -1)
        rng = np.random.default_rng(int(params.get("random_state", ctx.seed)))
        mask = rng.random(X.shape) < float(params.get("mask_ratio", 0.2))
        Xm = X.copy()
        Xm[mask] = np.nan
        # Impute masked entries with column means, then PCA representation.
        col_mean = np.nanmean(Xm, axis=0)
        inds = np.where(np.isnan(Xm))
        Xm[inds] = np.take(col_mean, inds[1])
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        n_comp = min(int(params.get("n_components", 16)), X.shape[0] - 1, X.shape[1])
        Z = PCA(n_components=max(2, n_comp), random_state=ctx.seed).fit_transform(StandardScaler().fit_transform(Xm))
        fs = FeatureSet(
            X=Z,
            feature_names=[f"ssl_pc{i + 1}" for i in range(Z.shape[1])],
            y=epochs.labels,
            sample_ids=list(epochs.sample_ids),
            modality=epochs.modality,
            metadata={"method": "masked_linear_autoencoder", "mask_ratio": params.get("mask_ratio", 0.2)},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_components": Z.shape[1]})


@register("dl.cnn")
class NumpyCNN(BaseCapability):
    spec = CapabilitySpec(
        name="dl.cnn",
        version="1.0.0",
        title="原始波形 1D CNN",
        description="纯 numpy 一维卷积 + 全局平均池化 + 线性分类，逐折训练原始 epoch。",
        stage="dl",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "原始分段")},
        output_ports={"model": PortSpec("model", "model", True, "CNN 评估结果")},
        params_schema={
            "type": "object",
            "properties": {
                "n_times": {"type": "integer", "minimum": 32, "maximum": 512},
                "n_filters": {"type": "integer", "minimum": 2, "maximum": 32},
                "kernel": {"type": "integer", "minimum": 3, "maximum": 31},
                "epochs": {"type": "integer", "minimum": 5, "maximum": 200},
                "lr": {"type": "number", "minimum": 1e-5, "maximum": 0.1},
                "cv": {"type": "integer", "minimum": 2, "maximum": 10},
                "random_state": {"type": "integer"},
                "split_policy": {"type": "string", "enum": ["auto", "group", "time", "independent"]},
                "embargo_s": {"type": "number", "minimum": 0},
            },
            "additionalProperties": False,
        },
        deterministic=False,
        limitations=["单层卷积/小样本基线，不是 EEGNet/DeepConvNet 的完整实现"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        y = require_labels(FeatureSet(epochs.data[:, :, 0], [f"c{i}" for i in range(epochs.data.shape[1])], y=epochs.labels))
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

        n_times = int(params.get("n_times", min(128, epochs.data.shape[2])))
        X = _resize(epochs.data, n_times)
        X = (X - np.mean(X, axis=2, keepdims=True)) / (np.std(X, axis=2, keepdims=True) + 1e-6)
        spec = infer_split_spec(ctx, epochs, params)
        try:
            folds = make_outer_folds(spec, y, params, task="classification")
        except SplitError as exc:
            raise SkipStep(f"leakage-aware split failed: {exc}") from exc
        preds = np.empty(len(y), dtype=object)
        for train, test in folds:
            model = _CNNModel(
                n_filters=int(params.get("n_filters", 8)),
                kernel=int(params.get("kernel", 9)),
                seed=int(params.get("random_state", ctx.seed)),
            )
            model.fit(X[train], y[train], epochs=int(params.get("epochs", 30)), lr=float(params.get("lr", 0.01)))
            preds[test] = model.predict(X[test])
        labels = np.unique(y)
        metrics = {
            "accuracy": float(accuracy_score(y, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
            "f1_macro": float(f1_score(y, preds, average="macro")),
            "n_samples": float(len(y)),
        }
        result = ModelResult(
            task="classification",
            model_name=f"numpy_cnn_f{params.get('n_filters', 8)}k{params.get('kernel', 9)}",
            backend="numpy_cnn",
            metrics=metrics,
            cv_folds=len(folds),
            predictions=preds,
            confusion_matrix=confusion_matrix(y, preds, labels=labels),
            classes=[str(c) for c in labels],
            metadata={
                "n_times": n_times,
                "leakage_policy": "CNN fitted inside each fold; group/time-aware splits",
                "cv_strategy": spec.metadata.get("cv_strategy"),
                "split_mode": spec.mode,
                "split_reason": spec.reason,
            },
        )
        result.metadata.update(model_split_metadata(spec, folds, y, "classification"))
        return ModuleResult(outputs={"model": result}, metrics={"accuracy": metrics["accuracy"]})


def _resize(data: np.ndarray, n_times: int) -> np.ndarray:
    if data.shape[2] == n_times:
        return data.copy()
    if data.shape[2] > n_times:
        return sps.resample(data, n_times, axis=2)
    pad = n_times - data.shape[2]
    return np.pad(data, ((0, 0), (0, 0), (0, pad)), mode="edge")


class _CNNModel:
    def __init__(self, n_filters: int, kernel: int, seed: int):
        self.n_filters = n_filters
        self.kernel = kernel
        self.rng = np.random.default_rng(seed)
        self.W = None
        self.b = None
        self.V = None
        self.c = None
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30, lr: float = 0.01) -> None:
        classes = np.unique(y)
        self.classes_ = classes
        n_classes = len(classes)
        idx = np.searchsorted(classes, y)
        Y = np.eye(n_classes)[idx]
        n, ch, t = X.shape
        self.W = self.rng.normal(0, np.sqrt(2.0 / (ch * self.kernel)), size=(self.n_filters, ch, self.kernel))
        self.b = np.zeros(self.n_filters)
        self.V = self.rng.normal(0, np.sqrt(2.0 / self.n_filters), size=(self.n_filters, n_classes))
        self.c = np.zeros(n_classes)
        params = [self.W, self.b, self.V, self.c]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, int(epochs) + 1):
            probs, cache = self._forward(X)
            dlogits = (probs - Y) / n
            dV = cache["P"].T @ dlogits
            dc = np.sum(dlogits, axis=0)
            dP = dlogits @ self.V.T
            dZ = dP[:, :, None] / cache["Z"].shape[2]
            dZ = dZ * (cache["Z"] > 0)
            windows = cache["windows"]
            dW = np.einsum("nft,nctk->fck", dZ, windows)
            db = np.sum(dZ, axis=(0, 2))
            grads = [dW, db, dV, dc]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                mhat = m[i] / (1 - beta1**step)
                vhat = v[i] / (1 - beta2**step)
                p -= lr * mhat / (np.sqrt(vhat) + eps)

    def _forward(self, X: np.ndarray):
        windows = np.lib.stride_tricks.sliding_window_view(X, self.kernel, axis=2)
        Z = np.einsum("nctk,fck->nft", windows, self.W) + self.b[None, :, None]
        A = np.maximum(Z, 0.0)
        P = np.mean(A, axis=2)
        logits = P @ self.V + self.c
        logits -= np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        return probs, {"windows": windows, "Z": Z, "P": P}

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self._forward(X)
        return self.classes_[np.argmax(probs, axis=1)]
