"""Feature extraction capabilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as sps
from scipy import stats as spstats

from ..contracts import (
    CapabilitySpec,
    ConnectivityResult,
    Epochs,
    FeatureSet,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
    SpectralResult,
)
from ..registry import register
from ..validation import feature_metadata_from_epochs, merge_feature_metadata
from .util import BaseCapability, as_epochs, as_signal, finite, require_labels


def _welch_rows(data: np.ndarray, sfreq: float, nperseg: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = data.shape[-1]
    nperseg = int(min(nperseg or min(1024, n), n))
    if nperseg < 8:
        raise ValueError("signal too short for spectral estimation")
    return sps.welch(data, fs=sfreq, nperseg=nperseg, axis=-1)


def _band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return np.zeros(psd.shape[:-1])
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)


@register("feature.spectral")
class SpectralFeatures(BaseCapability):
    spec = CapabilitySpec(
        name="feature.spectral",
        version="1.0.0",
        title="频域特征",
        description="逐 epoch/通道计算频段绝对/相对功率、中值频率、均值频率和谱熵。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"features": PortSpec("features", "features", True, "频域特征矩阵")},
        params_schema={
            "type": "object",
            "properties": {
                "bands": {"type": "object"},
                "relative": {"type": "boolean"},
                "include_median_freq": {"type": "boolean"},
                "nperseg": {"type": "integer", "minimum": 8},
            },
            "required": ["bands"],
            "additionalProperties": False,
        },
        limitations=["仅适用于分段数据；长程连续信号请用 tf.welch"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        bands = {str(k): (float(v[0]), float(v[1])) for k, v in params["bands"].items()}
        nyq = epochs.sfreq / 2
        bands = {k: (lo, min(hi, 0.98 * nyq)) for k, (lo, hi) in bands.items() if lo < min(hi, 0.98 * nyq)}
        rows = []
        names: list[str] = []
        for ch_idx, ch in enumerate(epochs.ch_names):
            data = finite(epochs.data[:, ch_idx, :])
            freqs, psd = _welch_rows(data, epochs.sfreq, params.get("nperseg"))
            total = _band(freqs, psd, max(0.5, freqs[0]), min(nyq, 100.0)) + 1e-12
            parts = []
            part_names = []
            for band, (lo, hi) in bands.items():
                power = _band(freqs, psd, lo, hi)
                parts.append(power)
                part_names.append(f"{ch}_{band}_power")
                if params.get("relative", True):
                    parts.append(power / total)
                    part_names.append(f"{ch}_{band}_rel")
            if params.get("include_median_freq", False):
                med = _median_frequency_rows(freqs, psd)
                mean = _mean_frequency_rows(freqs, psd)
                ent = _spectral_entropy_rows(psd)
                parts.extend([med, mean, ent])
                part_names.extend(
                    [f"{ch}_median_frequency_hz", f"{ch}_mean_frequency_hz", f"{ch}_spectral_entropy"]
                )
            rows.append(np.column_stack(parts))
            names.extend(part_names)
        X = np.concatenate(rows, axis=1) if rows else np.empty((epochs.n_epochs, 0))
        feature_metadata, groups = feature_metadata_from_epochs(epochs)
        features = FeatureSet(
            X=X,
            feature_names=names,
            y=None if epochs.labels is None else epochs.labels.copy(),
            groups=groups,
            sample_ids=list(epochs.sample_ids),
            modality=epochs.modality,
            metadata={**feature_metadata, "bands": {k: list(v) for k, v in bands.items()}, "source": "feature.spectral"},
        )
        return ModuleResult(outputs={"features": features}, metrics={"n_features": X.shape[1]})


@register("feature.time_domain")
class TimeDomainFeatures(BaseCapability):
    spec = CapabilitySpec(
        name="feature.time_domain",
        version="1.0.0",
        title="时域/复杂度特征",
        description="均值、标准差、RMS、偏度、峰度、峰峰值、过零率、线长、Hjorth 参数与排列熵。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"features": PortSpec("features", "features", True, "时域特征矩阵")},
        params_schema={
            "type": "object",
            "properties": {
                "include_hjorth": {"type": "boolean"},
                "include_entropy": {"type": "boolean"},
                "entropy_order": {"type": "integer", "minimum": 2, "maximum": 6},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        rows = []
        names: list[str] = []
        for ch_idx, ch in enumerate(epochs.ch_names):
            data = finite(epochs.data[:, ch_idx, :])
            parts = [
                np.mean(data, axis=1),
                np.std(data, axis=1),
                np.sqrt(np.mean(data**2, axis=1)),
                spstats.skew(data, axis=1),
                spstats.kurtosis(data, axis=1),
                np.ptp(data, axis=1),
                np.mean(np.abs(np.diff(np.signbit(data).astype(int), axis=1)), axis=1),
                np.mean(np.abs(np.diff(data, axis=1)), axis=1),
            ]
            part_names = [
                "mean",
                "std",
                "rms",
                "skew",
                "kurtosis",
                "peak_to_peak",
                "zero_crossing_rate",
                "line_length",
            ]
            if params.get("include_hjorth", True):
                activity, mobility, complexity = _hjorth(data)
                parts.extend([activity, mobility, complexity])
                part_names.extend(["hjorth_activity", "hjorth_mobility", "hjorth_complexity"])
            if params.get("include_entropy", True):
                order = int(params.get("entropy_order", 3))
                parts.append(np.array([_permutation_entropy(row, order) for row in data]))
                part_names.append("permutation_entropy")
            rows.append(np.column_stack(parts))
            names.extend([f"{ch}_{name}" for name in part_names])
        X = np.concatenate(rows, axis=1) if rows else np.empty((epochs.n_epochs, 0))
        feature_metadata, groups = feature_metadata_from_epochs(epochs)
        features = FeatureSet(
            X=X,
            feature_names=names,
            y=None if epochs.labels is None else epochs.labels.copy(),
            groups=groups,
            sample_ids=list(epochs.sample_ids),
            modality=epochs.modality,
            metadata={**feature_metadata, "source": "feature.time_domain"},
        )
        return ModuleResult(outputs={"features": features}, metrics={"n_features": X.shape[1]})


@register("feature.connectivity")
class Connectivity(BaseCapability):
    spec = CapabilitySpec(
        name="feature.connectivity",
        version="1.0.0",
        title="功能连接",
        description="在指定频段计算 wPLI / PLV / coherence / imaginary coherence 连接矩阵。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"connectivity": PortSpec("connectivity", "connectivity", True, "连接矩阵")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["wpli", "plv", "coherence", "imag_coherence"]},
                "band": {"type": "array"},
                "pairs": {"type": "array"},
            },
            "required": ["method", "band"],
            "additionalProperties": False,
        },
        limitations=["容积传导与参考选择会影响连接值；组间比较需匹配预处理"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        method = params["method"]
        lo, hi = float(params["band"][0]), float(params["band"][1])
        n_ch = len(epochs.ch_names)
        rows = []
        for epoch in epochs.data:
            analytic = sps.hilbert(finite(epoch), axis=1)
            matrix = np.zeros((n_ch, n_ch), dtype=np.float64)
            if method == "coherence":
                for i in range(n_ch):
                    for j in range(i + 1, n_ch):
                        f, cxy = sps.coherence(analytic[i], analytic[j], fs=epochs.sfreq, nperseg=min(512, epoch.shape[1]))
                        mask = (f >= lo) & (f <= hi)
                        value = float(np.mean(cxy[mask])) if mask.any() else 0.0
                        matrix[i, j] = matrix[j, i] = value
            else:
                for i in range(n_ch):
                    for j in range(i + 1, n_ch):
                        cross = analytic[i] * np.conj(analytic[j])
                        if method == "wpli":
                            value = float(np.abs(np.mean(np.imag(cross))) / (np.mean(np.abs(np.imag(cross))) + 1e-12))
                        elif method == "plv":
                            value = float(np.abs(np.mean(np.exp(1j * np.angle(cross)))))
                        else:
                            value = float(np.mean(np.abs(np.imag(cross)) / (np.abs(cross) + 1e-12)))
                        matrix[i, j] = matrix[j, i] = value
            np.fill_diagonal(matrix, 1.0 if method in {"coherence", "plv"} else 0.0)
            rows.append(matrix)
        avg = np.mean(rows, axis=0) if rows else np.zeros((n_ch, n_ch))
        result = ConnectivityResult(
            matrix=avg,
            ch_names=list(epochs.ch_names),
            method=method,
            band=f"{lo:g}-{hi:g}Hz",
            metadata={"n_epochs": epochs.n_epochs, "band_hz": [lo, hi], "matrix_orientation": "channel_x_channel"},
        )
        return ModuleResult(outputs={"connectivity": result}, metrics={"mean_strength": float(np.mean(avg))})


def _continuous_features(signal: Signal, source: str, values: dict[str, np.ndarray]) -> FeatureSet:
    """One row per recording. Preserve channel order and the original amplitude unit."""
    matrix = np.column_stack(list(values.values()))
    return FeatureSet(
        X=matrix.reshape(1, -1),
        feature_names=[f"{ch}_{name}" for ch in signal.ch_names for name in values],
        sample_ids=[signal.signal_id], modality=signal.modality,
        metadata={"source": source, "signal_id": signal.signal_id, "channels": list(signal.ch_names),
                  "duration_s": signal.duration_s, "units": signal.units, "metrics": list(values)},
    )


@register("feature.eeg_basic")
class EEGBasic(BaseCapability):
    spec = CapabilitySpec(
        name="feature.eeg_basic", version="1.0.0", title="脑电时域描述",
        description="逐通道汇总完整预处理记录的均值、标准差、均方根和峰峰值。",
        stage="feature", modalities=("EEG",),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续脑电")},
        output_ports={"features": PortSpec("features", "features", True, "全段时域指标")},
        params_schema={"type": "object", "properties": {}, "additionalProperties": False},
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        x = finite(signal.data)
        features = _continuous_features(signal, self.spec.name, {
            "mean": x.mean(axis=1), "std": x.std(axis=1),
            "rms": np.sqrt(np.mean(x**2, axis=1)), "peak_to_peak": np.ptp(x, axis=1),
        })
        return ModuleResult(outputs={"features": features}, metrics={"duration_s": signal.duration_s})


@register("feature.emg_basic")
class EMGBasic(BaseCapability):
    spec = CapabilitySpec(
        name="feature.emg_basic", version="1.0.0", title="肌电基础指标",
        description="逐通道计算全段 RMS、MAV、iEMG、Welch 功率谱、中值频率和平均频率。",
        stage="feature", modalities=("EMG",),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续肌电")},
        output_ports={"features": PortSpec("features", "features", False, "全段肌电指标"),
                      "spectral": PortSpec("spectral", "spectral", False, "肌电功率谱")},
        params_schema={"type": "object", "properties": {
            "nperseg": {"type": "integer", "minimum": 8}, "band": {"type": "array"},
            "metrics": {"type": "array", "minItems": 1, "uniqueItems": True,
                        "items": {"enum": ["rms", "mav", "iemg", "mdf", "mnf", "psd"]}},
        }, "additionalProperties": False},
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        x = finite(signal.data)
        supported = {"rms", "mav", "iemg", "mdf", "mnf", "psd"}
        selected = set(params.get("metrics", supported))
        if not selected or selected - supported:
            raise ValueError("肌电基础指标必须从 rms、mav、iemg、mdf、mnf、psd 中选取")
        values, outputs, warnings = {}, {}, []
        details = {"duration_s": signal.duration_s}
        if "rms" in selected:
            values["rms"] = np.sqrt(np.mean(x**2, axis=1))
        if selected & {"mav", "iemg"}:
            rectified = np.abs(x)
            if "mav" in selected:
                values["mav"] = rectified.mean(axis=1)
            if "iemg" in selected:
                values["iemg"] = rectified.sum(axis=1) / signal.sfreq
        if selected & {"mdf", "mnf", "psd"}:
            lo, hi = map(float, params.get("band", [20, min(450.0, .45 * signal.sfreq)]))
            if not 0 <= lo < hi <= signal.sfreq / 2:
                raise ValueError("肌电频带应在奈奎斯特频率范围内且下限小于上限")
            width = min(signal.n_samples, int(params.get("nperseg", 1024)))
            freqs, psd = _welch_rows(x, signal.sfreq, width)
            details.update(nperseg=width, band_hz=[lo, hi])
            outputs["spectral"] = SpectralResult(
                freqs=freqs, psd=psd, ch_names=list(signal.ch_names), method="welch",
                metadata={"modality": "EMG", "signal_id": signal.signal_id, "units": signal.units, **details},
            )
            if selected & {"mdf", "mnf"}:
                mask = (freqs >= lo) & (freqs <= hi)
                f, p = freqs[mask], psd[:, mask]
                available = (p.sum(axis=1) > 0) & (f.size >= 2)
                # Flat channels have no spectral centroid. Avoid a fictitious 0 Hz.
                if "mdf" in selected:
                    values["median_frequency_hz"] = np.where(available, _median_frequency_rows(f, p), np.nan)
                if "mnf" in selected:
                    values["mean_frequency_hz"] = np.where(available, _mean_frequency_rows(f, p), np.nan)
                omitted = [name for name, valid in zip(signal.ch_names, available) if not valid]
                if omitted:
                    warnings.append(f"{', '.join(omitted)} 缺少可用频谱，无法估计频率指标。")
        if values:
            features = _continuous_features(signal, self.spec.name, values)
            features.metadata.update(**details, warnings=warnings)
            if "iemg" in selected:
                features.metadata["integral_units"] = f"{signal.units}·s"
            outputs["features"] = features
        return ModuleResult(outputs=outputs, warnings=warnings, metrics=details)


@register("feature.hrv")
class HRVFeatures(BaseCapability):
    spec = CapabilitySpec(
        name="feature.hrv",
        version="1.0.0",
        title="心率变异性",
        description="R 峰检测、RR 校正、时域/频域 HRV 指标与非线性指标。",
        stage="feature",
        modalities=("ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "心电信号")},
        output_ports={"features": PortSpec("features", "features", True, "单样本 HRV 特征（含 RR 序列元数据）")},
        params_schema={
            "type": "object",
            "properties": {
                "basic": {"type": "boolean"},
                "heart_only": {"type": "boolean"},
                "r_detector": {"type": "string", "enum": ["adaptive_qrs", "legacy"]},
                "fs_interp": {"type": "number", "minimum": 1},
                "lf": {"type": "array"},
                "hf": {"type": "array"},
                "remove_ectopic": {"type": "boolean"},
                "correction": {"type": "string", "enum": ["median", "kubios", "none"]},
                "rr_min_ms": {"type": "number", "minimum": 200},
                "rr_max_ms": {"type": "number", "minimum": 500},
            },
            "additionalProperties": False,
        },
        limitations=["房颤/频发早搏时 RR 校正可能失效；应结合节律审查"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        ecg = _ecg_channel(signal)
        heart_only = params.get("heart_only", False)
        basic = heart_only or params.get("basic", False)
        detector = params.get("r_detector", "adaptive_qrs" if basic else "legacy")
        peaks = _detect_r_peaks(ecg, signal.sfreq, min_peaks=2 if basic else 5,
                                adaptive=detector == "adaptive_qrs")
        n_detected = len(peaks)
        rr = np.diff(peaks) / signal.sfreq * 1000.0
        rr_original = rr.copy()
        if params.get("remove_ectopic", True):
            method = params.get("correction", "kubios")
            rr, peaks, removed = _correct_rr(
                rr, peaks, method, float(params.get("rr_min_ms", 300)), float(params.get("rr_max_ms", 2000))
            )
        else:
            removed = 0
        if not len(rr) or (not basic and len(rr) < 5):
            raise SkipStep(f"only {len(rr)} valid RR intervals")
        warnings = []
        if basic and removed > 0.1 * len(rr_original):
            warnings.append("RR 校正次数超过原始间期数的 10%，请复核心搏定位和信号质量。")
        times = (peaks[0] / signal.sfreq) + np.cumsum(rr) / 1000.0
        if heart_only:
            mean_rr = float(np.mean(rr))
            features = FeatureSet(
                X=np.asarray([[mean_rr, 60000. / mean_rr]]),
                feature_names=["mean_nn_ms", "mean_hr_bpm"], sample_ids=[signal.signal_id], modality="ECG",
                metadata={"source": self.spec.name, "signal_id": signal.signal_id, "heart_only": True,
                          "r_detector": detector, "warnings": warnings,
                          "rr_ms": rr.tolist(), "rr_times_s": times.tolist(), "ectopic_removed": int(removed),
                          "rr_original_ms": rr_original.tolist(), "r_peaks_s": (peaks / signal.sfreq).tolist(),
                          "correction": method if params.get("remove_ectopic", True) else "none"},
            )
            return ModuleResult(outputs={"features": features},
                                metrics={"n_beats": n_detected, "mean_hr_bpm": 60000. / mean_rr}, warnings=warnings)
        metrics = _hrv_metrics(rr, nonlinear=not basic)
        fs_interp = float(params.get("fs_interp", 4.0))
        t_uniform = np.arange(times[0], times[-1], 1.0 / fs_interp)
        lf_band = tuple(params.get("lf", [0.04, 0.15]))
        hf_band = tuple(params.get("hf", [0.15, 0.4]))
        width = min(256, len(t_uniform))
        freqs = np.fft.rfftfreq(width, d=1.0 / fs_interp) if width else np.array([])
        # Each trapezoidal band integral requires two in-band frequency bins.
        sparse = any(np.count_nonzero((freqs >= lo) & (freqs < hi)) < 2
                     for lo, hi in (lf_band, hf_band))
        if basic and (len(rr) < 5 or sparse):
            freqs = psd = np.array([])
            warnings.append("记录过短或带内频点不足，未计算频域 HRV。")
        elif width < 8:
            raise SkipStep("RR series is too short for spectral HRV")
        else:
            rr_uniform = np.interp(t_uniform, times, rr)
            freqs, psd = sps.welch(rr_uniform - np.mean(rr_uniform), fs=fs_interp, nperseg=width)
            lf = float(_band(freqs, psd, *lf_band))
            hf = float(_band(freqs, psd, *hf_band))
            metrics.update(lf_power_ms2=lf, hf_power_ms2=hf)
            if not basic:
                metrics["lf_hf_ratio"] = lf / (hf + 1e-12)
                metrics["total_power_ms2"] = float(_band(freqs, psd, 0.003, 0.4))
            elif hf > 0:
                metrics["lf_hf_ratio"] = lf / hf
            else:
                warnings.append("HF 功率为零，LF/HF 无定义。")
        names = list(metrics.keys())
        X = np.asarray([[metrics[name] for name in names]], dtype=np.float64)
        features = FeatureSet(
            X=X,
            feature_names=names,
            y=None,
            sample_ids=[signal.signal_id],
            modality="ECG",
            metadata={
                "rr_ms": rr.tolist(),
                "rr_times_s": times.tolist(),
                "r_peaks_s": (peaks / signal.sfreq).tolist(),
                "psd_freqs": freqs.tolist(),
                "psd_power": psd.tolist(),
                "ectopic_removed": int(removed),
                "rr_original_ms": rr_original.tolist(),
                "correction": method if params.get("remove_ectopic", True) else "none",
                "source": self.spec.name, "basic": basic, "signal_id": signal.signal_id, "r_detector": detector,
                "lf": list(lf_band), "hf": list(hf_band), "warnings": warnings,
            },
        )
        return ModuleResult(
            outputs={"features": features},
            metrics={"n_beats": n_detected, "mean_hr_bpm": metrics["mean_hr_bpm"]},
            warnings=warnings,
        )


@register("feature.emg_fatigue")
class EMGFatigue(BaseCapability):
    spec = CapabilitySpec(
        name="feature.emg_fatigue",
        version="1.0.0",
        title="肌电疲劳特征",
        description="滑窗 RMS、中值频率、均值频率与疲劳斜率；中值频率下降是疲劳的核心指标。",
        stage="feature",
        modalities=("EMG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "肌电信号")},
        output_ports={"features": PortSpec("features", "features", True, "逐窗肌电特征")},
        params_schema={
            "type": "object",
            "properties": {
                "window_s": {"type": "number", "minimum": 0.1},
                "overlap": {"type": "number", "minimum": 0, "maximum": 0.9},
                "band": {"type": "array"},
                "min_windows": {"type": "integer", "minimum": 3},
            },
            "required": ["window_s", "band"],
            "additionalProperties": False,
        },
        limitations=["需要持续收缩段；静息段会稀释疲劳趋势"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        window = float(params["window_s"])
        overlap = float(params.get("overlap", 0.5))
        n_win = int(round(window * signal.sfreq))
        step = max(1, int(round(n_win * (1 - overlap))))
        starts = list(range(0, signal.n_samples - n_win + 1, step))
        if len(starts) < int(params.get("min_windows", 5)):
            raise SkipStep("signal is too short for the requested number of EMG windows")
        lo, hi = float(params["band"][0]), float(params["band"][1])
        names: list[str] = []
        columns: list[np.ndarray] = []
        window_times = np.asarray(starts) / signal.sfreq
        for ch_idx, ch in enumerate(signal.ch_names):
            rms, mf, mgf = [], [], []
            for start in starts:
                segment = finite(signal.data[ch_idx, start : start + n_win])
                rms.append(float(np.sqrt(np.mean(segment**2))))
                freqs, psd = sps.welch(segment, fs=signal.sfreq, nperseg=min(512, n_win))
                mask = (freqs >= lo) & (freqs <= hi)
                mf.append(_median_frequency(freqs[mask], psd[mask]))
                mgf.append(_mean_frequency(freqs[mask], psd[mask]))
            columns.extend([np.asarray(rms), np.asarray(mf), np.asarray(mgf)])
            names.extend([f"{ch}_rms", f"{ch}_median_frequency_hz", f"{ch}_mean_frequency_hz"])
        X = np.column_stack(columns)
        slopes = {}
        for ch in signal.ch_names:
            col = names.index(f"{ch}_median_frequency_hz")
            coeff = np.polyfit(window_times, X[:, col], 1) if len(window_times) >= 2 else np.array([0.0, 0.0])
            predicted = np.polyval(coeff, window_times)
            ss_res = float(np.sum((X[:, col] - predicted) ** 2))
            ss_tot = float(np.sum((X[:, col] - np.mean(X[:, col])) ** 2)) + 1e-12
            slopes[ch] = {
                "slope_hz_per_s": float(coeff[0]),
                "intercept_hz": float(coeff[1]),
                "r2": float(1 - ss_res / ss_tot),
                "first_hz": float(X[0, col]),
                "last_hz": float(X[-1, col]),
            }
        features = FeatureSet(
            X=X,
            feature_names=names,
            y=None,
            sample_ids=[f"{signal.signal_id}:{t:.3f}s" for t in window_times],
            modality="EMG",
            metadata={
                "window_times_s": window_times.tolist(),
                "window_s": window,
                "overlap": overlap,
                "fatigue_slopes": slopes,
                "units": signal.units,
                "band_hz": [lo, hi],
                "subject_id": signal.metadata.get("subject_id") or (signal.metadata.get("request_metadata") or {}).get("subject_id"),
                "task": signal.metadata.get("task") or (signal.metadata.get("request_metadata") or {}).get("task"),
                "signal_id": signal.signal_id,
            },
        )
        return ModuleResult(
            outputs={"features": features},
            metrics={"n_windows": len(starts), "slopes": slopes},
        )


@register("feature.ecg_morphology")
class ECGMorphology(BaseCapability):
    spec = CapabilitySpec(
        name="feature.ecg_morphology",
        version="1.0.0",
        title="心电形态特征",
        description="逐心搏提取 R 幅值、QRS 宽度、ST 代理、T 波幅值与相邻 RR。",
        stage="feature",
        modalities=("ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "心电信号")},
        output_ports={"features": PortSpec("features", "features", True, "逐心搏形态特征")},
        params_schema={
            "type": "object",
            "properties": {
                "align": {"type": "string", "enum": ["r_peak"]},
                "window": {"type": "array"},
            },
            "required": ["window"],
            "additionalProperties": False,
        },
        limitations=["形态指标是研究用代理，不构成临床诊断"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        ecg = _ecg_channel(signal)
        peaks = _detect_r_peaks(ecg, signal.sfreq)
        lo, hi = float(params["window"][0]), float(params["window"][1])
        i0, i1 = int(round(lo * signal.sfreq)), int(round(hi * signal.sfreq))
        rows = []
        beat_times = []
        for k, peak in enumerate(peaks):
            start, end = peak + i0, peak + i1
            if start < 0 or end > len(ecg):
                continue
            beat = ecg[start:end]
            r_amp = float(ecg[peak] - np.median(ecg[start:end]))
            half = 0.5 * abs(r_amp) + 1e-12
            left = peak
            while left > start and abs(ecg[left]) > half:
                left -= 1
            right = peak
            while right < end - 1 and abs(ecg[right]) > half:
                right += 1
            qrs_ms = (right - left) / signal.sfreq * 1000.0
            st_start = peak + int(0.08 * signal.sfreq)
            st_end = peak + int(0.20 * signal.sfreq)
            st_proxy = float(np.mean(ecg[st_start:st_end])) if st_end < len(ecg) else 0.0
            t_start = peak + int(0.20 * signal.sfreq)
            t_end = peak + int(0.40 * signal.sfreq)
            t_amp = float(np.max(ecg[t_start:t_end]) - np.median(ecg[start:end])) if t_end < len(ecg) else 0.0
            rr_prev = float((peak - peaks[k - 1]) / signal.sfreq * 1000.0) if k > 0 else np.nan
            rr_next = float((peaks[k + 1] - peak) / signal.sfreq * 1000.0) if k + 1 < len(peaks) else np.nan
            rows.append([r_amp, qrs_ms, st_proxy, t_amp, rr_prev, rr_next])
            beat_times.append(peak / signal.sfreq)
        if len(rows) < 3:
            raise SkipStep("too few complete beats for morphology features")
        names = [
            "r_amplitude",
            "qrs_width_ms",
            "st_proxy",
            "t_amplitude",
            "rr_prev_ms",
            "rr_next_ms",
        ]
        features = FeatureSet(
            X=np.asarray(rows, dtype=np.float64),
            feature_names=names,
            y=None,
            sample_ids=[f"{signal.signal_id}:beat@{t:.3f}s" for t in beat_times],
            modality="ECG",
            metadata={"n_beats": len(rows), "r_peaks_s": (peaks / signal.sfreq).tolist()},
        )
        return ModuleResult(outputs={"features": features}, metrics={"n_beats": len(rows)})


@register("feature.erp")
class ERP(BaseCapability):
    spec = CapabilitySpec(
        name="feature.erp",
        version="1.0.0",
        title="事件相关电位",
        description="按标签平均得到 ERP、差异波与窗口均值特征。",
        stage="feature",
        modalities=("EEG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "事件锁时分段")},
        output_ports={
            "erp": PortSpec("erp", "signal", True, "差异波（Signal）"),
            "features": PortSpec("features", "features", True, "窗口均值特征"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "window": {"type": "array"},
                "contrast": {"type": "array"},
            },
            "required": ["window"],
            "additionalProperties": False,
        },
        limitations=["需要至少两个标签；差异波方向由 contrast 决定"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        if epochs.labels is None:
            raise SkipStep("ERP requires labels")
        y = np.asarray(epochs.labels)
        classes = list(np.unique(y))
        if len(classes) < 2:
            raise SkipStep("ERP requires two classes")
        contrast = params.get("contrast", [classes[1], classes[0]])
        if len(contrast) != 2 or str(contrast[0]) == str(contrast[1]):
            raise ValueError("ERP contrast must specify two distinct labels")
        c1, c0 = str(contrast[0]), str(contrast[1])
        if not {c1, c0} <= set(map(str, classes)):
            raise SkipStep(f"ERP contrast {c1} - {c0} missing from retained epochs")
        avg1 = np.mean(epochs.data[np.asarray([str(v) for v in y]) == c1], axis=0)
        avg0 = np.mean(epochs.data[np.asarray([str(v) for v in y]) == c0], axis=0)
        diff = avg1 - avg0
        lo, hi = float(params["window"][0]), float(params["window"][1])
        mask = (epochs.times >= lo) & (epochs.times <= hi)
        if not mask.any():
            raise ValueError("ERP window does not overlap epoch times")
        X = np.mean(epochs.data[:, :, mask], axis=2)
        feature_metadata, groups = feature_metadata_from_epochs(epochs)
        features = FeatureSet(
            X=X,
            feature_names=[f"{ch}_mean_{lo:g}_{hi:g}s" for ch in epochs.ch_names],
            y=np.asarray(y),
            groups=groups,
            sample_ids=list(epochs.sample_ids),
            modality=epochs.modality,
            metadata={**feature_metadata, "contrast": [c1, c0], "window": [lo, hi]},
        )
        erp = Signal(
            data=diff,
            sfreq=epochs.sfreq,
            ch_names=list(epochs.ch_names),
            units=epochs.metadata.get("units", "uV"),
            modality=epochs.modality,
            signal_id=f"{epochs.metadata.get('source', 'erp')}_diff",
            metadata={"times": epochs.times.tolist(), "contrast": [c1, c0]},
        )
        return ModuleResult(outputs={"erp": erp, "features": features})


@register("feature.merge")
class MergeFeatures(BaseCapability):
    spec = CapabilitySpec(
        name="feature.merge",
        version="1.0.0",
        title="特征拼接",
        description="按样本对齐拼接两个 FeatureSet，保留列名；标签不一致时拒绝。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={
            "left": PortSpec("left", "features", True, "左特征块"),
            "right": PortSpec("right", "features", True, "右特征块"),
        },
        output_ports={"features": PortSpec("features", "features", True, "拼接后的特征")},
        params_schema={
            "type": "object",
            "properties": {"prefix": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        left = inputs["left"]
        right = inputs["right"]
        if left.X.shape[0] != right.X.shape[0]:
            raise ValueError("feature blocks have different sample counts")
        if left.y is not None and right.y is not None and not np.array_equal(left.y, right.y):
            raise ValueError("feature blocks have different labels")
        prefix = params.get("prefix", "")
        names = [f"{prefix}{n}" for n in left.feature_names] + [f"{prefix}{n}" for n in right.feature_names]
        X = np.concatenate([left.X, right.X], axis=1)
        merged_metadata, groups = merge_feature_metadata(left, right)
        features = FeatureSet(
            X=X,
            feature_names=names,
            y=left.y if left.y is not None else right.y,
            groups=groups,
            sample_ids=list(left.sample_ids),
            modality=left.modality if left.modality != "UNKNOWN" else right.modality,
            metadata=merged_metadata,
        )
        return ModuleResult(outputs={"features": features}, metrics={"n_features": X.shape[1]})


def _ecg_channel(signal: Signal) -> np.ndarray:
    for name in ("ECG", "EKG", "II", "I"):
        if name in signal.ch_names:
            return finite(signal.data[signal.ch_names.index(name)])
    return finite(signal.data[int(np.argmax(np.std(signal.data, axis=1)))])


def _detect_r_peaks(x: np.ndarray, sfreq: float, min_peaks: int = 5, *, adaptive: bool = False) -> np.ndarray:
    nyq = sfreq / 2
    hi = min(15.0, 0.9 * nyq)
    sos = sps.butter(2, [5.0 / nyq, hi / nyq], btype="bandpass", output="sos")
    q = sps.sosfiltfilt(sos, x)
    distance = max(1, int(0.28 * sfreq))
    if adaptive:
        # The QRS band is bipolar. T waves and noise can clear the old fixed
        # prominence floor, especially in long RR intervals. Compare each
        # candidate with strong neighbours, independent of lead polarity.
        envelope = np.abs(q)
        candidates, props = sps.find_peaks(envelope, distance=distance, prominence=1e-9)
        prominence = props["prominences"]
        left = np.searchsorted(candidates, candidates - 5 * sfreq)
        right = np.searchsorted(candidates, candidates + 5 * sfreq, side="right")
        noise = np.median(np.abs(q - np.median(q)))
        thresholds = np.array([max(4 * noise, .35 * np.percentile(prominence[a:b], 85))
                               for a, b in zip(left, right)])
        peaks = candidates[prominence >= thresholds]
    else:
        span = np.percentile(q, 99) - np.percentile(q, 1)
        peaks, _ = sps.find_peaks(q, distance=distance, prominence=max(1e-9, 0.05 * span))
    if len(peaks) < min_peaks:
        raise SkipStep(f"R-peak detection found only {len(peaks)} peaks")
    # Refine on the filtered ECG: take the local maximum of |x| near each peak.
    refined = []
    for p in peaks:
        lo, hi = max(0, p - int(0.05 * sfreq)), min(len(x), p + int(0.05 * sfreq) + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.asarray(sorted(set(refined)), dtype=int)


def _correct_rr(rr: np.ndarray, peaks: np.ndarray, method: str, min_rr: float, max_rr: float) -> tuple[np.ndarray, np.ndarray, int]:
    if method == "none":
        return rr, peaks, 0
    if method == "median":
        return _remove_ectopic(rr, peaks)
    # Kubios-style iterative local-median correction.
    corrected = rr.astype(np.float64).copy()
    replaced = 0
    for _ in range(3):
        changed = 0
        for i in range(len(corrected)):
            lo, hi = max(0, i - 2), min(len(corrected), i + 3)
            local = np.median(np.delete(corrected[lo:hi], i - lo))
            if local <= 0:
                continue
            if corrected[i] < min_rr or corrected[i] > max_rr or abs(corrected[i] - local) > 0.2 * local:
                corrected[i] = local
                changed += 1
        replaced += changed
        if changed == 0:
            break
    keep = (corrected >= min_rr) & (corrected <= max_rr)
    return corrected[keep], peaks, int(replaced)


def _remove_ectopic(rr: np.ndarray, peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    if len(rr) < 3:
        return rr, peaks, 0
    median = np.median(rr)
    keep = (rr > 0.3 * median) & (rr < 2.0 * median)
    removed = int((~keep).sum())
    # Rebuild RR from retained beat intervals is not exact; drop intervals and
    # keep the corresponding peaks for downstream descriptive metrics.
    rr2 = rr[keep]
    peak_idx = np.concatenate([[0], np.where(keep)[0] + 1])
    return rr2, peaks[np.unique(peak_idx)], removed


def _hrv_metrics(rr_ms: np.ndarray, *, nonlinear: bool = True) -> dict[str, float]:
    rr = np.asarray(rr_ms, dtype=np.float64)
    diff = np.diff(rr)
    sdnn = float(np.std(rr, ddof=1)) if len(rr) > 1 else 0.0
    rmssd = float(np.sqrt(np.mean(diff**2))) if len(diff) else 0.0
    pnn50 = float(np.mean(np.abs(diff) > 50.0) * 100.0) if len(diff) else 0.0
    mean_nn = float(np.mean(rr))
    values = {"mean_nn_ms": mean_nn, "mean_hr_bpm": 60000.0 / (mean_nn + 1e-12)}
    if len(diff):
        values.update(sdnn_ms=sdnn, rmssd_ms=rmssd, pnn50=pnn50)
    if nonlinear:
        sd1 = float(np.sqrt(0.5) * np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        sd2 = float(np.sqrt(max(0.0, 2 * sdnn**2 - 0.5 * np.std(diff, ddof=1) ** 2))) if len(diff) > 1 else 0.0
        values.update(sd1_ms=sd1, sd2_ms=sd2, sd1_sd2_ratio=sd1 / (sd2 + 1e-12))
    return values


def _median_frequency(freqs: np.ndarray, psd: np.ndarray) -> float:
    freqs = np.asarray(freqs, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    if freqs.size == 0 or psd.sum() <= 0:
        return 0.0
    cumulative = np.cumsum(psd)
    idx = int(np.searchsorted(cumulative, cumulative[-1] / 2.0))
    return float(freqs[min(idx, len(freqs) - 1)])


def _median_frequency_rows(freqs: np.ndarray, psd: np.ndarray) -> np.ndarray:
    return np.asarray([_median_frequency(freqs, row) for row in psd], dtype=np.float64)


def _mean_frequency_rows(freqs: np.ndarray, psd: np.ndarray) -> np.ndarray:
    return np.asarray([_mean_frequency(freqs, row) for row in psd], dtype=np.float64)


def _spectral_entropy_rows(psd: np.ndarray) -> np.ndarray:
    return np.asarray([_spectral_entropy(row) for row in psd], dtype=np.float64)


def _mean_frequency(freqs: np.ndarray, psd: np.ndarray) -> float:
    freqs = np.asarray(freqs, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    if psd.sum() <= 0:
        return 0.0
    return float(np.sum(freqs * psd) / np.sum(psd))


def _spectral_entropy(psd: np.ndarray) -> float:
    p = np.asarray(psd, dtype=np.float64)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)) / np.log2(len(p)))


def _hjorth(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d1 = np.diff(data, axis=1)
    d2 = np.diff(d1, axis=1)
    activity = np.var(data, axis=1)
    mobility = np.sqrt(np.var(d1, axis=1) / (activity + 1e-12))
    mobility_d = np.sqrt(np.var(d2, axis=1) / (np.var(d1, axis=1) + 1e-12))
    complexity = mobility_d / (mobility + 1e-12)
    return activity, mobility, complexity


def _permutation_entropy(x: np.ndarray, order: int = 3) -> float:
    n = len(x) - order + 1
    if n <= 1:
        return 0.0
    patterns = {}
    for i in range(n):
        key = tuple(np.argsort(x[i : i + order], kind="mergesort"))
        patterns[key] = patterns.get(key, 0) + 1
    counts = np.asarray(list(patterns.values()), dtype=np.float64)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)) / np.log2(math.factorial(order)))
