"""Advanced EMG and ECG capabilities: onset, MVC, HD-EMG, delineation, AAMI evaluation."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from ..contracts import (
    AAMIResult,
    CapabilitySpec,
    DelineationResult,
    FeatureSet,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
)
from ..registry import register
from .util import BaseCapability, as_features, as_signal, finite, require_labels


@register("feature.emg_onset")
class EMGOnset(BaseCapability):
    spec = CapabilitySpec(
        name="feature.emg_onset",
        version="1.0.0",
        title="EMG 激活起始",
        description="Hilbert 包络 + 基线阈值/持续条件检测每个通道的 onset 时间。",
        stage="feature",
        modalities=("EMG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "肌电信号")},
        output_ports={"features": PortSpec("features", "features", True, "onset 特征")},
        params_schema={
            "type": "object",
            "properties": {
                "baseline_s": {"type": "number", "minimum": 0.1},
                "threshold_sd": {"type": "number", "minimum": 0.5},
                "min_duration_s": {"type": "number", "minimum": 0.01},
            },
            "additionalProperties": False,
        },
        limitations=["阈值法对噪声/基线漂移敏感；需要 MVC 或静息基线"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        data = finite(signal.data)
        env = np.abs(sps.hilbert(data, axis=1))
        baseline_n = max(4, int(float(params.get("baseline_s", 1.0)) * signal.sfreq))
        onsets, latencies = [], []
        for i, ch in enumerate(signal.ch_names):
            base = env[i, :baseline_n]
            thr = float(np.mean(base) + float(params.get("threshold_sd", 3.0)) * np.std(base))
            above = env[i] > thr
            min_len = max(1, int(float(params.get("min_duration_s", 0.05)) * signal.sfreq))
            onset = None
            run = 0
            for k, flag in enumerate(above):
                run = run + 1 if flag else 0
                if run >= min_len:
                    onset = (k - min_len + 1) / signal.sfreq
                    break
            onsets.append(onset)
            latencies.append(onset if onset is not None else np.nan)
        names = [f"{ch}_onset_s" for ch in signal.ch_names]
        fs = FeatureSet(
            X=np.asarray([latencies], dtype=np.float64),
            feature_names=names,
            y=None,
            sample_ids=["emg_onset"],
            modality="EMG",
            metadata={"onsets_s": onsets, "threshold_sd": params.get("threshold_sd", 3.0)},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_onsets": sum(o is not None for o in onsets)})


@register("feature.emg_mvc")
class EMGMVC(BaseCapability):
    spec = CapabilitySpec(
        name="feature.emg_mvc",
        version="1.0.0",
        title="EMG MVC 归一化",
        description="按最大随意收缩（MVC）幅值归一化为 %MVC，使跨受试者/会话可比。",
        stage="feature",
        modalities=("EMG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "肌电信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "%MVC 信号")},
        params_schema={
            "type": "object",
            "properties": {
                "mvc_uv": {"type": "number", "minimum": 1e-9},
                "mvc_channel": {"type": "string"},
                "mvc_window_s": {"type": "number", "minimum": 0.1},
            },
            "required": ["mvc_uv"],
            "additionalProperties": False,
        },
        limitations=["MVC 需同姿势/同电极位置采集；否则归一化不可比"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        mvc = float(params["mvc_uv"])
        out = signal.copy()
        out.data = signal.data / mvc * 100.0
        out.units = "%MVC"
        out.metadata["mvc_uv"] = mvc
        return ModuleResult(outputs={"signal": out}, metrics={"mvc_uv": mvc})


@register("feature.hd_emg")
class HDEMGDecomposition(BaseCapability):
    spec = CapabilitySpec(
        name="feature.hd_emg",
        version="1.0.0",
        title="HD-EMG 运动单位分解（简化）",
        description="FastICA 分解 + 尖峰检测，估计运动单位数量与放电率；不是完整卷积核补偿。",
        stage="feature",
        modalities=("EMG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "高密度表面肌电")},
        output_ports={"features": PortSpec("features", "features", True, "运动单位汇总")},
        params_schema={
            "type": "object",
            "properties": {
                "n_components": {"type": "integer", "minimum": 2, "maximum": 30},
                "spike_sd": {"type": "number", "minimum": 1},
                "random_state": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["简化 ICA/尖峰法，不能替代 Holobar 等卷积核补偿分解"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        if signal.n_channels < 3:
            raise SkipStep("HD-EMG decomposition needs at least 3 channels")
        from sklearn.decomposition import FastICA

        data = finite(signal.data)
        n_comp = min(int(params.get("n_components", min(signal.n_channels, 8))), signal.n_channels)
        ica = FastICA(
            n_components=n_comp,
            random_state=int(params.get("random_state", ctx.seed)),
            max_iter=1000,
            tol=1e-3,
        )
        sources = ica.fit_transform(data.T).T
        rates, units = [], 0
        for comp in sources:
            z = (comp - np.mean(comp)) / (np.std(comp) + 1e-12)
            peaks, _ = sps.find_peaks(np.abs(z), height=float(params.get("spike_sd", 3.0)), distance=max(1, int(0.01 * signal.sfreq)))
            if len(peaks) > 2:
                units += 1
                durations = np.diff(peaks) / signal.sfreq
                rates.append(float(1.0 / (np.median(durations) + 1e-12)))
        fs = FeatureSet(
            X=np.asarray([[units, float(np.mean(rates)) if rates else 0.0, float(np.std(rates)) if rates else 0.0]]),
            feature_names=["n_motor_units", "mean_firing_rate_hz", "firing_rate_sd_hz"],
            y=None,
            sample_ids=["hd_emg"],
            modality="EMG",
            metadata={"n_sources": n_comp, "source_rates_hz": rates},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_motor_units": units})


@register("feature.ecg_delineation")
class ECGDelineation(BaseCapability):
    spec = CapabilitySpec(
        name="feature.ecg_delineation",
        version="1.0.0",
        title="ECG P/QRS/T 边界检测",
        description="R 峰 + 导数/幅值阈值定位 QRS onset/offset、P/T 波边界，输出逐搏间期。",
        stage="feature",
        modalities=("ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "滤波后的 ECG")},
        output_ports={"delineation": PortSpec("delineation", "delineation", True, "逐搏边界")},
        params_schema={
            "type": "object",
            "properties": {
                "qrs_half_window_s": {"type": "number", "minimum": 0.04},
                "p_window_s": {"type": "array"},
                "t_window_s": {"type": "array"},
            },
            "additionalProperties": False,
        },
        limitations=["形态/导联依赖；ST/T 边界是研究代理，不是临床测量"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        data = finite(signal.data)
        ecg = _ecg_lead(data, signal.ch_names)
        peaks = _detect_r_peaks(ecg, signal.sfreq)
        if len(peaks) < 3:
            raise SkipStep("too few R peaks for delineation")
        qrs_half = float(params.get("qrs_half_window_s", 0.12))
        p_win = params.get("p_window_s", [-0.28, -0.04])
        t_win = params.get("t_window_s", [0.12, 0.45])
        qrs_on, qrs_off = [], []
        p_on, p_off, t_on, t_off = [], [], [], []
        for r in peaks:
            lo = max(0, r - int(qrs_half * signal.sfreq))
            hi = min(len(ecg), r + int(qrs_half * signal.sfreq))
            seg = ecg[lo:hi]
            if len(seg) < 5:
                continue
            deriv = np.abs(np.gradient(seg))
            thresh = 0.2 * np.max(deriv)
            left = r - lo
            while left > 0 and deriv[left] > thresh:
                left -= 1
            right = r - lo
            while right < len(seg) - 1 and deriv[right] > thresh:
                right += 1
            qrs_on.append((lo + left) / signal.sfreq)
            qrs_off.append((lo + right) / signal.sfreq)
            p_on.append((r + int(p_win[0] * signal.sfreq)) / signal.sfreq)
            p_off.append((r + int(p_win[1] * signal.sfreq)) / signal.sfreq)
            t_on.append((r + int(t_win[0] * signal.sfreq)) / signal.sfreq)
            t_off.append((r + int(t_win[1] * signal.sfreq)) / signal.sfreq)
        if not qrs_on:
            raise SkipStep("no complete beats for delineation")
        rr = np.diff(peaks) / signal.sfreq * 1000.0
        result = DelineationResult(
            r_peaks_s=peaks / signal.sfreq,
            qrs_on_s=np.asarray(qrs_on),
            qrs_off_s=np.asarray(qrs_off),
            p_on_s=np.asarray(p_on),
            p_off_s=np.asarray(p_off),
            t_on_s=np.asarray(t_on),
            t_off_s=np.asarray(t_off),
            rr_ms=rr,
            method="r_peak_derivative_threshold",
            metadata={"lead": signal.ch_names[0] if signal.ch_names else "ECG", "n_beats": len(qrs_on)},
        )
        return ModuleResult(outputs={"delineation": result}, metrics={"n_beats": len(qrs_on)})


@register("ecg.aami_eval")
class AAMIEvaluation(BaseCapability):
    spec = CapabilitySpec(
        name="ecg.aami_eval",
        version="1.0.0",
        title="AAMI EC57 / MIT-BIH 评价",
        description="MIT-BIH 符号映射到 AAMI N/S/V/F/Q 类，按 150 ms 匹配窗口计算 Se/PPV/FPR 与事件级指标。",
        stage="ml",
        modalities=("ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "含参考/预测标签与 R 峰的特征")},
        output_ports={"aami": PortSpec("aami", "aami", True, "AAMI 指标")},
        params_schema={
            "type": "object",
            "properties": {
                "match_window_ms": {"type": "number", "minimum": 20, "maximum": 500},
                "labels_key": {"type": "string"},
                "predictions_key": {"type": "string"},
                "peaks_key": {"type": "string"},
            },
            "additionalProperties": False,
        },
        limitations=["需要逐搏参考标注；未标注数据不能计算 AAMI 指标"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        meta = features.metadata
        labels = meta.get(params.get("labels_key", "reference_labels"))
        preds = meta.get(params.get("predictions_key", "predicted_labels"))
        peaks = meta.get(params.get("peaks_key", "r_peaks_s"))
        if labels is None or preds is None or peaks is None:
            raise SkipStep("AAMI evaluation requires reference_labels, predicted_labels, r_peaks_s")
        labels = [_aami_class(str(x)) for x in labels]
        preds = [_aami_class(str(x)) for x in preds]
        peaks = np.asarray(peaks, dtype=np.float64)
        if len(labels) != len(peaks) or len(preds) != len(peaks):
            raise SkipStep("labels/predictions/peaks lengths do not match")
        window_s = float(params.get("match_window_ms", 150.0)) / 1000.0
        per_class = {}
        matches = []
        classes = ["N", "S", "V", "F", "Q"]
        for cls in classes:
            tp = fp = fn = 0
            used = set()
            for i, (ref, pred) in enumerate(zip(labels, preds)):
                if ref != cls:
                    continue
                candidates = [
                    j
                    for j, p in enumerate(preds)
                    if p == cls and j not in used and abs(peaks[j] - peaks[i]) <= window_s
                ]
                if candidates:
                    j = min(candidates, key=lambda k: abs(peaks[k] - peaks[i]))
                    used.add(j)
                    tp += 1
                    matches.append({"reference": i, "predicted": j, "class": cls, "dt_ms": float((peaks[j] - peaks[i]) * 1000)})
                else:
                    fn += 1
            for j, pred in enumerate(preds):
                if pred == cls and j not in used:
                    fp += 1
            se = tp / (tp + fn) if tp + fn else 0.0
            ppv = tp / (tp + fp) if tp + fp else 0.0
            fpr = fp / max(1, len(preds))
            per_class[cls] = {"tp": tp, "fp": fp, "fn": fn, "se": se, "ppv": ppv, "fpr": fpr}
        total_ref = len(labels)
        total_tp = sum(v["tp"] for v in per_class.values())
        total_fp = sum(v["fp"] for v in per_class.values())
        overall = {
            "se": total_tp / max(1, total_ref),
            "ppv": total_tp / max(1, total_tp + total_fp),
            "fpr": total_fp / max(1, len(preds)),
            "n_reference": total_ref,
            "match_window_ms": window_s * 1000,
        }
        result = AAMIResult(
            per_class=per_class,
            overall=overall,
            labels=labels,
            predictions=preds,
            matches=matches,
            metadata={"match_window_ms": window_s * 1000, "classes": classes},
        )
        return ModuleResult(outputs={"aami": result}, metrics=overall)


def _aami_class(symbol: str) -> str:
    s = symbol.strip()
    if s in {"N", "L", "R", "e", "j"}:
        return "N"
    if s in {"A", "a", "J", "S"}:
        return "S"
    if s in {"V", "E"}:
        return "V"
    if s == "F":
        return "F"
    if s in {"/", "f", "Q", "?"}:
        return "Q"
    return "Q"


def _ecg_lead(data: np.ndarray, names: list[str]) -> np.ndarray:
    for name in ("ECG", "EKG", "II", "I"):
        if name in names:
            return data[names.index(name)]
    return data[int(np.argmax(np.std(data, axis=1)))]


def _detect_r_peaks(x: np.ndarray, sfreq: float) -> np.ndarray:
    nyq = sfreq / 2
    sos = sps.butter(2, [5.0 / nyq, min(15.0, 0.9 * nyq) / nyq], btype="bandpass", output="sos")
    q = sps.sosfiltfilt(sos, x)
    span = np.percentile(q, 99) - np.percentile(q, 1)
    peaks, _ = sps.find_peaks(q, distance=max(1, int(0.28 * sfreq)), prominence=max(1e-9, 0.35 * span))
    refined = []
    for p in peaks:
        lo, hi = max(0, p - int(0.05 * sfreq)), min(len(x), p + int(0.05 * sfreq) + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.asarray(sorted(set(refined)), dtype=int)