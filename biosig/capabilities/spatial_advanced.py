"""Spatial preprocessing and source-space capabilities.

Dependency-free approximations:
- bad-channel interpolation: RBF / nearest-neighbour on a 10-20 template;
- REST: average-reference + template lead-field projection (documented approximation);
- CSD: local Laplacian;
- source imaging: single-sphere radial-dipole lead field + minimum-norm/sLORETA;
- CSP/FBCSP/Riemannian evaluation: fitted **inside** each CV fold.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import interpolate as spinterp
from scipy import linalg as splinalg
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    Epochs,
    FeatureSet,
    ModelResult,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
    SourceEstimate,
)
from ..registry import register
from ..validation import SplitError, infer_split_spec, make_outer_folds, model_split_metadata
from .util import BaseCapability, as_epochs, as_signal, finite, require_labels

POSITIONS: dict[str, tuple[float, float]] = {
    "FP1": (-0.95, 0.95), "FP2": (0.95, 0.95), "F7": (-1.0, 0.5), "F3": (-0.5, 0.5),
    "FZ": (0.0, 0.5), "F4": (0.5, 0.5), "F8": (1.0, 0.5), "FC1": (-0.25, 0.25),
    "FC2": (0.25, 0.25), "FC5": (-0.75, 0.25), "FC6": (0.75, 0.25), "T7": (-1.0, 0.0),
    "C3": (-0.5, 0.0), "CZ": (0.0, 0.0), "C4": (0.5, 0.0), "T8": (1.0, 0.0),
    "CP1": (-0.25, -0.25), "CP2": (0.25, -0.25), "CP5": (-0.75, -0.25), "CP6": (0.75, -0.25),
    "P7": (-1.0, -0.5), "P3": (-0.5, -0.5), "PZ": (0.0, -0.5), "P4": (0.5, -0.5),
    "P8": (1.0, -0.5), "O1": (-0.5, -1.0), "OZ": (0.0, -1.0), "O2": (0.5, -1.0),
    "FT9": (-1.0, 0.7), "FT10": (1.0, 0.7), "TP9": (-1.0, -0.7), "TP10": (1.0, -0.7),
}


def _positions_for(ch_names: list[str]) -> tuple[np.ndarray, list[int], list[str]]:
    points, idx, names = [], [], []
    for i, ch in enumerate(ch_names):
        key = ch.upper().replace(" ", "")
        if key in POSITIONS:
            x, y = POSITIONS[key]
            z = math.sqrt(max(0.0, 1.0 - x * x - y * y))
            points.append((x, y, z))
            idx.append(i)
            names.append(ch)
    return np.asarray(points), idx, names


@register("preprocess.bad_channels")
class BadChannelInterpolation(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.bad_channels",
        version="1.0.0",
        title="坏道插值",
        description="检测/接收坏道，用 RBF 球面样条近似或最近邻插值；保留 QC 标记。",
        stage="preprocess",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={
            "signal": PortSpec("signal", "signal", True, "插值后的信号"),
            "report": PortSpec("report", "quality", True, "坏道与插值报告"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "bad_channels": {"type": "array"},
                "method": {"type": "string", "enum": ["rbf", "nearest"]},
                "z_limit": {"type": "number", "minimum": 2},
                "neighbors": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "additionalProperties": False,
        },
        limitations=["插值只适用于头皮电位；非 EEG 通道不做空间插值"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        from ..contracts import QualityReport

        signal = as_signal(inputs["signal"])
        data = finite(signal.data).copy()
        bad = [c for c in params.get("bad_channels", []) if c in signal.ch_names]
        if not bad and signal.modality == "EEG":
            stds = np.std(data, axis=1)
            median = np.median(stds) + 1e-12
            bad = [name for name, std in zip(signal.ch_names, stds) if std / median > float(params.get("z_limit", 5.0))]
        good = [i for i, name in enumerate(signal.ch_names) if name not in bad]
        warnings = []
        if not bad:
            report = QualityReport(signal_id=signal.signal_id, modality=signal.modality, metrics={}, flags=[])
            return ModuleResult(outputs={"signal": signal, "report": report})
        if signal.modality != "EEG" or len(good) < 3:
            warnings.append("not enough good EEG channels for spatial interpolation; bad channels left unchanged")
        else:
            points, idx, names = _positions_for(signal.ch_names)
            if len(idx) < 3:
                warnings.append("fewer than 3 channels have standard positions; interpolation skipped")
            else:
                pos_map = {name: points[k] for k, name in enumerate(names)}
                good_idx = [i for i in idx if signal.ch_names[i] not in bad]
                bad_idx = [i for i in idx if signal.ch_names[i] in bad]
                if len(good_idx) >= 3 and bad_idx:
                    method = params.get("method", "rbf")
                    good_xyz = np.asarray(
                        [
                            (
                                POSITIONS[signal.ch_names[i].upper()][0],
                                POSITIONS[signal.ch_names[i].upper()][1],
                                math.sqrt(
                                    max(
                                        0.0,
                                        1.0
                                        - POSITIONS[signal.ch_names[i].upper()][0] ** 2
                                        - POSITIONS[signal.ch_names[i].upper()][1] ** 2,
                                    )
                                ),
                            )
                            for i in good_idx
                        ]
                    )
                    bad_xyz = np.asarray(
                        [
                            (
                                POSITIONS[signal.ch_names[i].upper()][0],
                                POSITIONS[signal.ch_names[i].upper()][1],
                                math.sqrt(
                                    max(
                                        0.0,
                                        1.0
                                        - POSITIONS[signal.ch_names[i].upper()][0] ** 2
                                        - POSITIONS[signal.ch_names[i].upper()][1] ** 2,
                                    )
                                ),
                            )
                            for i in bad_idx
                        ]
                    )
                    for i in bad_idx:
                        if method == "nearest":
                            dist = np.linalg.norm(good_xyz - bad_xyz[bad_idx.index(i)], axis=1)
                            k = min(int(params.get("neighbors", 3)), len(dist))
                            nn = np.argsort(dist)[:k]
                            data[i] = np.mean(data[[good_idx[j] for j in nn]], axis=0)
                        else:
                            try:
                                rbf = spinterp.RBFInterpolator(
                                    good_xyz, data[good_idx].T, kernel="thin_plate_spline", smoothing=1e-3
                                )
                                data[i] = rbf(bad_xyz[bad_idx.index(i)][None, :])[0]
                            except Exception:
                                dist = np.linalg.norm(good_xyz - bad_xyz[bad_idx.index(i)], axis=1)
                                nn = np.argsort(dist)[: min(3, len(dist))]
                                data[i] = np.mean(data[[good_idx[j] for j in nn]], axis=0)
        out = Signal(
            data=data,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "interpolated_channels": bad},
        )
        report = QualityReport(
            signal_id=signal.signal_id,
            modality=signal.modality,
            metrics={"n_bad_channels": float(len(bad))},
            bad_channels=bad,
            flags=[f"interpolated: {', '.join(bad)}"],
        )
        return ModuleResult(outputs={"signal": out, "report": report}, warnings=warnings)


@register("preprocess.rest")
class RESTReference(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.rest",
        version="1.0.0",
        title="REST 参考标准化（近似）",
        description="平均参考 + 模板 lead-field 投影，近似参考电极标准化；不是完整 REST 工具箱。",
        stage="preprocess",
        modalities=("EEG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入 EEG")},
        output_ports={"signal": PortSpec("signal", "signal", True, "REST 近似参考后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "regularization": {"type": "number", "minimum": 1e-9},
                "n_sources": {"type": "integer", "minimum": 32, "maximum": 2000},
            },
            "additionalProperties": False,
        },
        limitations=["模板 lead field 的近似；无个体 MRI/电极坐标时定位/参考误差需报告"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        points, idx, names = _positions_for(signal.ch_names)
        if len(idx) < 4:
            raise SkipStep("REST needs at least 4 channels with standard positions")
        data = finite(signal.data)
        avg = data - np.mean(data, axis=0, keepdims=True)
        lead = _lead_field(points, n_sources=int(params.get("n_sources", 256)))
        lam = float(params.get("regularization", 1e-6))
        # Approximate infinite-reference projection in template source space.
        j = lead.T @ np.linalg.solve(lead @ lead.T + lam * np.eye(lead.shape[0]), avg)
        corrected = avg - lead @ j
        out = Signal(
            data=corrected,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "reference": "rest_approx", "rest_channels": names},
        )
        return ModuleResult(outputs={"signal": out}, metrics={"n_sources": int(lead.shape[1])})


@register("preprocess.csd")
class CurrentSourceDensity(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.csd",
        version="1.0.0",
        title="表面 Laplacian/CSD",
        description="基于标准电极邻域的局部 Laplacian，提高空间分辨率并减弱参考影响。",
        stage="preprocess",
        modalities=("EEG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入 EEG")},
        output_ports={"signal": PortSpec("signal", "signal", True, "CSD 后的信号")},
        params_schema={
            "type": "object",
            "properties": {"neighbors": {"type": "integer", "minimum": 1, "maximum": 12}},
            "additionalProperties": False,
        },
        limitations=["局部 Laplacian 是近似；边界/未知位置通道可能被跳过"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        points, idx, names = _positions_for(signal.ch_names)
        if len(idx) < 4:
            raise SkipStep("CSD needs at least 4 channels with standard positions")
        data = finite(signal.data)
        out = data.copy()
        k = min(int(params.get("neighbors", 4)), len(idx) - 1)
        for pos, ch_idx in enumerate(idx):
            d = np.linalg.norm(points - points[pos], axis=1)
            nn = np.argsort(d)[1 : k + 1]
            out[ch_idx] = data[ch_idx] - np.mean(data[[idx[j] for j in nn]], axis=0)
        result = Signal(
            data=out,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=f"{signal.units}/m2" if signal.units else "uV/m2",
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "transform": "csd_local_laplacian"},
        )
        return ModuleResult(outputs={"signal": result}, metrics={"n_channels": len(idx)})


@register("source.locate")
class SourceLocalization(BaseCapability):
    spec = CapabilitySpec(
        name="source.locate",
        version="1.0.0",
        title="EEG 源成像（模板头模型）",
        description="10-20 模板 + 单球径向偶极子 lead field；最小范数或 sLORETA 逆解。",
        stage="source",
        modalities=("EEG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "预处理后的 EEG")},
        output_ports={"source": PortSpec("source", "source", True, "源空间估计")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["minnorm", "sloreta"]},
                "n_sources": {"type": "integer", "minimum": 32, "maximum": 2000},
                "regularization": {"type": "number", "minimum": 1e-9},
            },
            "additionalProperties": False,
        },
        limitations=["模板头模型/无个体 MRI；源定位仅研究用，不能做临床定位"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        points, idx, names = _positions_for(signal.ch_names)
        if len(idx) < 4:
            raise SkipStep("source imaging needs at least 4 channels with standard positions")
        data = finite(signal.data[idx])
        lead = _lead_field(points, int(params.get("n_sources", 512)))
        lam = float(params.get("regularization", 1e-5))
        # Minimum-norm inverse.
        j = lead.T @ np.linalg.solve(lead @ lead.T + lam * np.eye(lead.shape[0]), data)
        if params.get("method", "sloreta") == "sloreta":
            resolution = lead.T @ np.linalg.solve(lead @ lead.T + lam * np.eye(lead.shape[0]), lead)
            diag = np.maximum(np.diag(resolution), 1e-12)
            j = j / np.sqrt(diag)[:, None]
        vertices = _source_grid(int(params.get("n_sources", 512)))
        source = SourceEstimate(
            data=j,
            vertices=vertices,
            method=str(params.get("method", "sloreta")),
            ch_names=names,
            times=np.arange(signal.n_samples) / signal.sfreq,
            metadata={"template": "10-20 single-sphere radial dipoles", "regularization": lam},
        )
        return ModuleResult(outputs={"source": source}, metrics={"n_sources": int(j.shape[0])})


@register("ml.spatial_eval")
class SpatialFilterEvaluation(BaseCapability):
    spec = CapabilitySpec(
        name="ml.spatial_eval",
        version="1.0.0",
        title="CSP/FBCSP/Riemannian 评估",
        description="在每折训练集内拟合空间滤波，评估 CSP、FBCSP 或 Riemannian 切空间分类。",
        stage="ml",
        modalities=("EEG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "事件锁时分段")},
        output_ports={"model": PortSpec("model", "model", True, "空间滤波分类结果")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["csp", "fbcsp", "riemannian"]},
                "n_components": {"type": "integer", "minimum": 2, "maximum": 12},
                "cv": {"type": "integer", "minimum": 2, "maximum": 10},
                "classifier": {"type": "string", "enum": ["logreg", "lda"]},
                "random_state": {"type": "integer"},
                "split_policy": {"type": "string", "enum": ["auto", "group", "time", "independent"]},
                "embargo_s": {"type": "number", "minimum": 0},
            },
            "required": ["method"],
            "additionalProperties": False,
        },
        limitations=["CSP 假设两类协方差可分；Riemannian 用切空间近似，未做全测地线分类"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        y = require_labels(FeatureSet(epochs.data[:, :, 0].reshape(epochs.n_epochs, -1), [f"x{i}" for i in range(epochs.data.shape[1])], y=epochs.labels))
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

        spec = infer_split_spec(ctx, epochs, params)
        try:
            folds = make_outer_folds(spec, y, params, task="classification")
        except SplitError as exc:
            raise SkipStep(f"leakage-aware split failed: {exc}") from exc
        preds = np.empty(len(y), dtype=object)
        for train, test in folds:
            features_train, features_test = _spatial_features(
                epochs.data[train], y[train], epochs.data[test], params, ctx.seed, epochs.sfreq
            )
            clf = _classifier(params.get("classifier", "logreg"), ctx.seed)
            clf.fit(features_train, y[train])
            preds[test] = clf.predict(features_test)
        labels = np.unique(y)
        metrics = {
            "accuracy": float(accuracy_score(y, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
            "f1_macro": float(f1_score(y, preds, average="macro")),
            "n_samples": float(len(y)),
        }
        labels = np.unique(y)
        result = ModelResult(
            task="classification",
            model_name=f"{params['method']}+{params.get('classifier', 'logreg')}",
            backend="numpy_spatial",
            metrics=metrics,
            cv_folds=len(folds),
            predictions=preds,
            confusion_matrix=confusion_matrix(y, preds, labels=labels),
            classes=[str(c) for c in labels],
            metadata={
                "method": params["method"],
                "leakage_policy": "spatial filter fitted inside each fold; group/time-aware splits",
                "cv_strategy": spec.metadata.get("cv_strategy"),
                "split_mode": spec.mode,
                "split_reason": spec.reason,
            },
        )
        result.metadata.update(model_split_metadata(spec, folds, y, "classification"))
        return ModuleResult(outputs={"model": result}, metrics={"accuracy": metrics["accuracy"]})


def _classifier(name: str, seed: int):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression

    if name == "lda":
        return LinearDiscriminantAnalysis()
    return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)


def _spatial_features(train: np.ndarray, y_train: np.ndarray, test: np.ndarray, params: dict, seed: int, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    method = params.get("method", "csp")
    n_comp = int(params.get("n_components", 4))
    if method == "fbcsp":
        bands = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
        tr_parts, te_parts = [], []
        for lo, hi in bands:
            if hi >= sfreq / 2:
                continue
            tr = _bandpass_epochs(train, lo, hi, sfreq)
            te = _bandpass_epochs(test, lo, hi, sfreq)
            tr_f, te_f = _csp_features(tr, y_train, te, n_comp)
            tr_parts.append(tr_f)
            te_parts.append(te_f)
        if not tr_parts:
            raise SkipStep("FBCSP bands exceed Nyquist")
        return np.concatenate(tr_parts, axis=1), np.concatenate(te_parts, axis=1)
    if method == "riemannian":
        return _riemannian_features(train, test)
    return _csp_features(train, y_train, test, n_comp)


def _bandpass_epochs(data: np.ndarray, lo: float, hi: float, sfreq: float) -> np.ndarray:
    nyq = sfreq / 2.0
    lo_n, hi_n = max(1e-4, lo / nyq), min(0.99, hi / nyq)
    sos = sps.butter(4, [lo_n, hi_n], btype="bandpass", output="sos")
    return sps.sosfiltfilt(sos, data, axis=2)


def _csp_features(train: np.ndarray, y_train: np.ndarray, test: np.ndarray, n_comp: int) -> tuple[np.ndarray, np.ndarray]:
    classes = np.unique(y_train)
    if len(classes) < 2:
        raise SkipStep("CSP requires two classes")
    covs = []
    for cls in classes[:2]:
        x = train[y_train == cls]
        cov = np.mean([np.cov(trial) for trial in x], axis=0)
        covs.append(cov + 1e-6 * np.eye(cov.shape[0]))
    evals, evecs = splinalg.eigh(covs[1], covs[0] + covs[1])
    order = np.argsort(evals)[::-1]
    n_comp = min(n_comp, len(order) // 2)
    selected = np.r_[order[:n_comp], order[-n_comp:]]
    W = evecs[:, selected]
    return _csp_transform(train, W), _csp_transform(test, W)


def _csp_transform(data: np.ndarray, W: np.ndarray) -> np.ndarray:
    out = []
    for trial in data:
        projected = W.T @ trial
        out.append(np.log(np.var(projected, axis=1) + 1e-12))
    return np.asarray(out)


def _riemannian_features(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def covs(data):
        mats = []
        for trial in data:
            cov = np.cov(trial) + 1e-6 * np.eye(trial.shape[0])
            mats.append(cov)
        return np.asarray(mats)

    c_train = covs(train)
    mean = np.mean(c_train, axis=0)
    vals, vecs = np.linalg.eigh(mean)
    vals = np.maximum(vals, 1e-9)
    whiten = vecs @ np.diag(vals ** -0.5) @ vecs.T

    def tangent(mats):
        rows = []
        for cov in mats:
            white = whiten @ cov @ whiten
            vals, vecs = np.linalg.eigh(white)
            logm = vecs @ np.diag(np.log(np.maximum(vals, 1e-9))) @ vecs.T
            idx = np.triu_indices_from(logm)
            rows.append(logm[idx])
        return np.asarray(rows)

    return tangent(c_train), tangent(covs(test))


def _lead_field(points: np.ndarray, n_sources: int) -> np.ndarray:
    grid = _source_grid(n_sources)
    lead = np.zeros((len(points), len(grid)), dtype=np.float64)
    for j, r in enumerate(grid):
        diff = points - r[None, :]
        dist = np.linalg.norm(diff, axis=1) + 1e-9
        # Radial dipole q=r: V ~ (q . (e-r)) / |e-r|^3
        lead[:, j] = (diff @ r) / dist**3
    lead /= np.linalg.norm(lead, axis=0, keepdims=True) + 1e-12
    return lead


def _source_grid(n: int) -> np.ndarray:
    # Fibonacci sphere, radius 0.75 (inside the unit head).
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    r = 0.75
    return np.column_stack([r * np.sin(phi) * np.cos(theta), r * np.sin(phi) * np.sin(theta), r * np.cos(phi)])
