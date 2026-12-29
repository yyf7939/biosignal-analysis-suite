"""Advanced EMG and ECG capabilities: onset, MVC, HD-EMG, delineation, AAMI evaluation."""

from __future__ import annotations

import math
import warnings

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
from .util import BaseCapability, as_features, as_signal, finite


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
            metadata={"source": self.spec.name, "signal_id": signal.signal_id, "channels": list(signal.ch_names),
                      "onsets_s": onsets, "threshold_sd": params.get("threshold_sd", 3.0)},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_onsets": sum(o is not None for o in onsets)})


@register("feature.emg_mvc")
class EMGMVC(BaseCapability):
    spec = CapabilitySpec(
        name="feature.emg_mvc",
        version="1.1.0",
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
            },
            "required": ["mvc_uv"],
            "additionalProperties": False,
        },
        limitations=["MVC 需同姿势/同电极位置采集；否则归一化不可比"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        mvc = float(params["mvc_uv"])
        if signal.units not in {"uV", "µV", "μV"}:
            raise ValueError("MVC requires microvolts, use preprocess.scale first")
        if not math.isfinite(mvc) or mvc < 1e-9 or set(params) != {"mvc_uv"}:
            raise ValueError("MVC expects one finite mvc_uv >= 1e-9 for all channels")
        out = signal.copy()
        out.data = signal.data / mvc * 100.0
        out.units = "%MVC"
        out.metadata["mvc_uv"] = mvc
        return ModuleResult(outputs={"signal": out}, metrics={"mvc_uv": mvc})


@register("feature.hd_emg")
class HDEMGDecomposition(BaseCapability):
    spec = CapabilitySpec(
        name="feature.hd_emg",
        version="1.1.0",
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
                "random_state": {"type": "integer", "minimum": 0, "maximum": 4294967295},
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
        from sklearn.exceptions import ConvergenceWarning

        data = signal.data
        if not np.isfinite(data).all() or not math.isfinite(signal.sfreq):
            raise SkipStep("HD-EMG requires finite samples and sampling rate")
        n_comp = int(params.get("n_components", min(signal.n_channels, 8)))
        if not 2 <= n_comp <= min(signal.n_channels, signal.n_samples - 1, 30):
            raise SkipStep("HD-EMG component count exceeds available dimensions or is below 2")
        if not math.isfinite(params.get("spike_sd", 3.0)):
            raise ValueError("HD-EMG spike_sd must be finite")
        if np.linalg.matrix_rank(data - data.mean(axis=1, keepdims=True)) < n_comp:
            raise SkipStep("HD-EMG centered data rank is below n_components")
        ica = FastICA(
            n_components=n_comp,
            random_state=int(params.get("random_state", ctx.seed)),
            max_iter=1000,
            tol=1e-3,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                sources = ica.fit_transform(data.T).T
        except (ConvergenceWarning, np.linalg.LinAlgError) as exc:
            raise SkipStep("HD-EMG FastICA failed to converge, no motor unit estimates") from exc
        if not np.isfinite(sources).all() or np.any(sources.std(axis=1) == 0):
            raise SkipStep("HD-EMG FastICA produced invalid components")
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
            metadata={"source": self.spec.name, "signal_id": signal.signal_id,
                      "n_sources": n_comp, "source_rates_hz": rates,
                      "ica_iterations": int(ica.n_iter_), "converged": True},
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
        version="2.0.0",
        title="AAMI EC57 / MIT-BIH 评价",
        description="已对齐的逐搏标签映射到 N/S/V/F/Q 五类，逐类及微平均计算 Se/PPV/FPR。",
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
        limitations=["只评价已配对心搏的分类，不能评价漏检或额外检出的心搏，未完成 EC57 基准验证"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        meta = features.metadata
        labels = meta.get(params.get("labels_key", "reference_labels"))
        preds = meta.get(params.get("predictions_key", "predicted_labels"))
        peaks = meta.get(params.get("peaks_key", "r_peaks_s"))
        if labels is None or preds is None or peaks is None:
            raise SkipStep("AAMI evaluation requires reference_labels, predicted_labels, r_peaks_s")
        if len({params.get(k, d) for k, d in (
            ("labels_key", "reference_labels"), ("predictions_key", "predicted_labels"),
            ("peaks_key", "r_peaks_s"),
        )}) != 3:
            raise ValueError("AAMI labels, predictions and peaks require distinct fields")
        window = params.get("match_window_ms", 150.0)
        labels, preds, peaks, offsets = aligned_beats(
            labels, preds, peaks, meta.get("predicted_r_peaks_s"), window
        )
        if len(features.X) != len(peaks):
            raise ValueError("AAMI requires one feature row per beat")
        per_class = {}
        # Never rematch a misclassified beat to a neighbouring correct class.
        matches = [{"reference": i, "predicted": i, "class": ref, "dt_ms": float(offsets[i])}
                   for i, (ref, pred) in enumerate(zip(labels, preds)) if ref == pred]
        classes = ["N", "S", "V", "F", "Q"]
        for cls in classes:
            tp = sum(m["class"] == cls for m in matches)
            fp, fn = preds.count(cls) - tp, labels.count(cls) - tp
            tn = len(labels) - tp - fp - fn
            per_class[cls] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "se": tp / (tp + fn) if tp + fn else math.nan,
                "ppv": tp / (tp + fp) if tp + fp else math.nan,
                "fpr": fp / (fp + tn) if fp + tn else math.nan,
            }
        total_ref = len(labels)
        total_tp = sum(v["tp"] for v in per_class.values())
        total_fp = sum(v["fp"] for v in per_class.values())
        overall = {
            "se": total_tp / max(1, total_ref),
            "ppv": total_tp / max(1, total_tp + total_fp),
            "fpr": total_fp / sum(v["fp"] + v["tn"] for v in per_class.values()),
            "n_reference": total_ref,
            "match_window_ms": window,
        }
        result = AAMIResult(
            per_class=per_class,
            overall=overall,
            labels=labels,
            predictions=preds,
            matches=matches,
            metadata={"match_window_ms": window, "classes": classes, "averaging": "micro",
                      "alignment": "paired" if "predicted_r_peaks_s" in meta else "shared_peaks",
                      "scope": "paired_beat_classification", "undefined_rates": "NA"},
        )
        return ModuleResult(outputs={"aami": result}, metrics=overall)


def aligned_beats(labels, predictions, peaks, predicted_peaks=None, window=150.0, duration_s=None):
    """Validate already paired rows without sorting or guessing beat identities."""
    if not math.isfinite(window) or not 20 <= window <= 500:
        raise ValueError("AAMI match_window_ms must be finite and within [20, 500]")

    def sequence(values):
        if not isinstance(values, (list, tuple, np.ndarray)) or (
            isinstance(values, np.ndarray) and values.ndim != 1
        ) or not len(values):
            raise ValueError("AAMI requires non-empty one-dimensional arrays")
        return values

    def times(values):
        if any(isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating))
               for x in sequence(values)):
            raise ValueError("AAMI R peak times must be numeric seconds")
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all() or values[0] < 0 or np.any(np.diff(values) <= 0):
            raise ValueError("AAMI R peak times must be finite, nonnegative and strictly increasing")
        if duration_s is not None and values[-1] >= duration_s:
            raise ValueError("AAMI R peak lies outside the selected recording")
        return values

    peaks = times(peaks)
    predicted = peaks if predicted_peaks is None else times(predicted_peaks)
    if not len(sequence(labels)) == len(sequence(predictions)) == len(peaks) == len(predicted):
        raise ValueError("AAMI requires equal counts of labels, predictions and R peaks")
    offsets = (predicted - peaks) * 1000.0
    if np.any(np.abs(offsets) > window + 1e-9):
        raise ValueError("AAMI paired R peaks exceed match_window_ms")
    return ([_aami_class(x) for x in labels], [_aami_class(x) for x in predictions],
            peaks, offsets)


def _aami_class(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError("AAMI requires string labels")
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
    raise ValueError("Unrecognised AAMI/MIT-BIH beat label")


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
