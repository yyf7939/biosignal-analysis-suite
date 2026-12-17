"""Spectral parameterization and EEG microstates."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    Epochs,
    FeatureSet,
    ModuleResult,
    PortSpec,
    RunContext,
    SkipStep,
    SpectralResult,
    StatsResult,
)
from ..registry import register
from .util import BaseCapability, as_epochs, finite


@register("feature.fooof")
class SpectralParameterization(BaseCapability):
    spec = CapabilitySpec(
        name="feature.fooof",
        version="1.0.0",
        title="FOOOF/specparam 频谱参数化",
        description="拟合 log PSD 的非周期成分（exponent/offset）与显著峰值，分离 1/f 与振荡。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"spectral": PortSpec("spectral", "spectral", True, "Welch PSD")},
        output_ports={
            "features": PortSpec("features", "features", True, "单样本频谱参数"),
            "stats": PortSpec("stats", "stats", False, "参数汇总"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "freq_range": {"type": "array"},
                "peak_threshold": {"type": "number", "minimum": 0.01},
                "max_peaks": {"type": "integer", "minimum": 0, "maximum": 10},
            },
            "additionalProperties": False,
        },
        limitations=["无 knee 参数；强 1/f knee 时指数可能偏差；峰值拟合为单峰高斯近似"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        spectral: SpectralResult = inputs["spectral"]
        if spectral.psd.size == 0:
            raise SkipStep("empty PSD")
        psd = np.mean(spectral.psd, axis=0)
        freqs = np.asarray(spectral.freqs, dtype=np.float64)
        lo, hi = params.get("freq_range", [1.0, min(45.0, freqs[-1])])
        mask = (freqs >= float(lo)) & (freqs <= float(hi)) & (psd > 0)
        # Exclude line-noise bins from the fit.
        line_mask = np.ones_like(mask)
        for line in (50.0, 60.0):
            line_mask &= np.abs(freqs - line) > 2.0
        mask &= line_mask
        if mask.sum() < 8:
            raise SkipStep("not enough PSD bins for parameterization")
        x = np.log10(freqs[mask])
        y = np.log10(psd[mask])
        keep = np.ones_like(y, dtype=bool)
        slope, intercept = np.polyfit(x, y, 1)
        for _ in range(3):
            residual = y - (slope * x + intercept)
            peaks, props = sps.find_peaks(residual, height=float(params.get("peak_threshold", 0.1)))
            if len(peaks) == 0:
                break
            for p in peaks:
                center = x[p]
                keep &= np.abs(x - center) > 0.06
            slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residual = y - (slope * x + intercept)
        peaks, props = sps.find_peaks(residual, height=float(params.get("peak_threshold", 0.1)))
        max_peaks = int(params.get("max_peaks", 5))
        peaks = peaks[np.argsort(props["peak_heights"])[::-1][:max_peaks]] if len(peaks) else peaks
        rows = [float(-slope), float(intercept), float(len(peaks))]
        names = ["aperiodic_exponent", "aperiodic_offset", "n_peaks"]
        peak_info = []
        for k, p in enumerate(peaks):
            center = float(freqs[mask][p])
            amp = float(residual[p])
            # Gaussian width from half-height around the peak.
            half = residual >= amp / 2.0
            width = float(np.sum(half) * (x[1] - x[0]) * 10 ** np.mean(x)) if len(x) > 1 else 1.0
            rows.extend([center, amp, width])
            names.extend([f"peak{k + 1}_center_hz", f"peak{k + 1}_amplitude", f"peak{k + 1}_width_hz"])
            peak_info.append({"center_hz": center, "amplitude": amp, "width_hz": width})
        fs = FeatureSet(
            X=np.asarray([rows], dtype=np.float64),
            feature_names=names,
            y=None,
            sample_ids=[spectral.ch_names[0] if spectral.ch_names else "spectrum"],
            modality="EEG",
            metadata={
                "method": "fooof_lite",
                "aperiodic_exponent": float(-slope),
                "aperiodic_offset": float(intercept),
                "peaks": peak_info,
                "freq_range": [float(lo), float(hi)],
            },
        )
        return ModuleResult(outputs={"features": fs, "stats": StatsResult(
            test="spectral_parameterization",
            statistic=float(-slope),
            pvalue=1.0,
            effect_size=float(-slope),
            per_feature=[{"feature": "aperiodic_exponent", "value": float(-slope)}] + peak_info,
            metadata={"peaks": peak_info},
        )}, metrics={"exponent": float(-slope), "n_peaks": len(peaks)})


@register("feature.microstates")
class Microstates(BaseCapability):
    spec = CapabilitySpec(
        name="feature.microstates",
        version="1.0.0",
        title="EEG 微状态",
        description="对分段地形做归一化 KMeans，输出状态覆盖率、平均持续时间、转换率与模板。",
        stage="feature",
        modalities=("EEG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段 EEG")},
        output_ports={"features": PortSpec("features", "features", True, "微状态汇总特征")},
        params_schema={
            "type": "object",
            "properties": {
                "n_states": {"type": "integer", "minimum": 2, "maximum": 8},
                "n_init": {"type": "integer", "minimum": 1, "maximum": 20},
                "random_state": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["KMeans 微状态对状态数/初始化敏感；需报告敏感性"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        n_states = int(params.get("n_states", 4))
        if epochs.n_epochs < n_states * 2:
            raise SkipStep("not enough epochs for microstate clustering")
        topo = np.mean(epochs.data, axis=2)  # epochs x channels
        topo = topo - np.mean(topo, axis=1, keepdims=True)
        norm = np.linalg.norm(topo, axis=1, keepdims=True) + 1e-12
        topo = topo / norm
        from sklearn.cluster import KMeans

        km = KMeans(
            n_clusters=min(n_states, epochs.n_epochs),
            n_init=int(params.get("n_init", 10)),
            random_state=int(params.get("random_state", ctx.seed)),
        )
        labels = km.fit_predict(topo)
        counts = np.bincount(labels, minlength=km.n_clusters)
        fractions = counts / counts.sum()
        durations = []
        transitions = 0
        for k in range(km.n_clusters):
            runs, current = [], 0
            for label in labels:
                if label == k:
                    current += 1
                elif current:
                    runs.append(current)
                    current = 0
            if current:
                runs.append(current)
            durations.append(float(np.mean(runs)) if runs else 0.0)
        transitions = float(np.mean(labels[1:] != labels[:-1])) if len(labels) > 1 else 0.0
        rows = list(fractions) + durations + [transitions]
        names = [f"state{k + 1}_fraction" for k in range(km.n_clusters)]
        names += [f"state{k + 1}_mean_duration_epochs" for k in range(km.n_clusters)]
        names += ["transition_rate"]
        fs = FeatureSet(
            X=np.asarray([rows], dtype=np.float64),
            feature_names=names,
            y=None,
            sample_ids=["microstates"],
            modality=epochs.modality,
            metadata={
                "method": "kmeans_topography",
                "templates": km.cluster_centers_.tolist(),
                "state_counts": counts.tolist(),
                "assignments": labels.tolist(),
                "ch_names": list(epochs.ch_names),
            },
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_states": km.n_clusters})