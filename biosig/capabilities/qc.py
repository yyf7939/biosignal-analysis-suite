"""Quality control capability."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    ModuleResult,
    PortSpec,
    QualityReport,
    RunContext,
    Signal,
)
from ..registry import register
from .util import BaseCapability, as_signal, finite


@register("qc.signal_quality")
class SignalQuality(BaseCapability):
    spec = CapabilitySpec(
        name="qc.signal_quality",
        version="1.0.0",
        title="信号质量评估",
        description="计算平线、饱和、工频、漂移、坏道等质量指标；是每条流的强制首步。",
        stage="qc",
        modalities=("EEG", "EMG", "ECG", "FNIRS", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "原始或上游信号")},
        output_ports={
            "report": PortSpec("report", "quality", True, "质量报告"),
            "signal": PortSpec("signal", "signal", True, "原样传递的信号（便于链式编排）"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "line_freq": {"type": "number", "minimum": 45, "maximum": 65},
                "bad_channel_z": {"type": "number", "minimum": 2, "maximum": 10},
            },
            "additionalProperties": False,
        },
        deterministic=True,
        cost="low",
        limitations=["不替代人工读图；坏道插值需单独步骤"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        if signal.modality == "FNIRS":
            from .fnirs import optical_quality

            return optical_quality(signal)
        data = finite(signal.data)
        metrics: dict[str, float] = {}
        flags: list[str] = []
        bad_channels: list[str] = []

        stds = np.std(data, axis=1)
        metrics["flatline_ratio"] = float(np.mean(stds < 1e-9))
        metrics["nan_ratio"] = float(np.mean(~np.isfinite(signal.data)))
        metrics["clipping_ratio"] = _clipping_ratio(data)
        if metrics["flatline_ratio"] > 0:
            flags.append("存在平线通道")
        if metrics["nan_ratio"] > 0:
            flags.append("存在非有限值，已按 0 处理用于指标计算")
        if metrics["clipping_ratio"] > 0.01:
            flags.append("存在饱和/削顶样本")

        freqs, psd = _psd(data, signal.sfreq)
        total = _band(freqs, psd, 0.5, min(signal.sfreq / 2, 100.0)) + 1e-12
        line_freq = float(params.get("line_freq", 50.0))
        line_power = _band(freqs, psd, line_freq - 2, line_freq + 2) + _band(
            freqs, psd, line_freq * 2 - 2, min(line_freq * 2 + 2, signal.sfreq / 2)
        )
        metrics["line_noise_ratio"] = float(line_power / total)
        metrics["high_freq_ratio"] = float(
            _band(freqs, psd, 20.0, min(signal.sfreq / 2, 0.45 * signal.sfreq)) / total
        )
        metrics["low_freq_ratio"] = float(_band(freqs, psd, 0.0, 1.0) / total)
        metrics["spectral_entropy"] = _spectral_entropy(psd)
        metrics["line_freq"] = line_freq
        if metrics["line_noise_ratio"] > 0.2:
            flags.append("工频噪声偏高")

        # Bad channels: flat, extreme variance, or disproportionate line noise.
        median_std = float(np.median(stds)) + 1e-12
        z_limit = float(params.get("bad_channel_z", 5.0))
        per_ch_line = _channel_line_ratio(data, signal.sfreq, line_freq)
        for i, name in enumerate(signal.ch_names):
            reason = None
            if stds[i] < 1e-9:
                reason = "flat"
            elif stds[i] / median_std > z_limit:
                reason = "high_variance"
            elif per_ch_line[i] > 0.35:
                reason = "line_noise"
            if reason:
                bad_channels.append(name)
        metrics["bad_channel_ratio"] = len(bad_channels) / max(1, signal.n_channels)
        if bad_channels:
            flags.append(f"坏道：{', '.join(bad_channels)}")

        if signal.modality == "EEG" and signal.n_channels > 1 and signal.n_samples >= 256:
            # Bounded screening only. A shared reference or artifact can also
            # drive correlation, so this must never trigger channel removal.
            sample = data[:, np.linspace(0, signal.n_samples - 1, min(signal.n_samples, 16384), dtype=int)]
            sample -= sample.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(sample, axis=1, keepdims=True)
            sample /= np.where(norm > 0, norm, 1.)
            pairs = np.triu(np.abs(sample @ sample.T) >= .9999, 1)
            metrics["high_correlation_pairs"] = int(pairs.sum())
            if pairs.any():
                indices = np.flatnonzero(pairs.any(axis=0) | pairs.any(axis=1))
                names = ", ".join(signal.ch_names[i] for i in indices[:12])
                if len(indices) > 12:
                    names += " …"
                flags.append(f"原始波形高度相关（抽样绝对相关系数 ≥ 0.9999，{int(pairs.sum())} 对），"
                             f"请复核参考、共同伪迹和通道映射：{names}")

        report = QualityReport(
            signal_id=signal.signal_id,
            modality=signal.modality,
            metrics=metrics,
            bad_channels=bad_channels,
            flags=flags,
            metadata={
            "sfreq": signal.sfreq,
            "n_channels": signal.n_channels,
            "duration_s": round(signal.duration_s, 3),
            "units": signal.units,
            "n_events": len(signal.events),
        },
        )
        return ModuleResult(
            outputs={"report": report, "signal": signal},
            metrics={"line_noise_ratio": metrics["line_noise_ratio"], "bad_channels": len(bad_channels)},
        )


def _psd(data: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.nanmean(data, axis=0)
    if x.size < 16:
        return np.array([0.0]), np.array([0.0])
    nperseg = int(min(2048, max(64, 2 ** int(np.log2(max(64, min(len(x), 2048)))))))
    return sps.welch(x, fs=sfreq, nperseg=min(nperseg, len(x)))


def _band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def _clipping_ratio(data: np.ndarray) -> float:
    if data.size == 0:
        return 0.0
    ratios = []
    for row in data:
        lo, hi = float(np.min(row)), float(np.max(row))
        if hi - lo <= 0:
            ratios.append(1.0)
            continue
        ratios.append(
            float(max(np.mean(np.isclose(row, lo, atol=1e-9)), np.mean(np.isclose(row, hi, atol=1e-9))))
        )
    return float(np.mean(ratios))


def _spectral_entropy(psd: np.ndarray) -> float:
    p = np.asarray(psd, dtype=np.float64)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)) / np.log2(len(p)))


def _channel_line_ratio(data: np.ndarray, sfreq: float, line_freq: float) -> np.ndarray:
    ratios = []
    for row in data:
        freqs, psd = sps.welch(row, fs=sfreq, nperseg=min(1024, max(64, len(row))))
        total = _band(freqs, psd, 0.5, min(sfreq / 2, 100.0)) + 1e-12
        line = _band(freqs, psd, line_freq - 2, line_freq + 2)
        ratios.append(line / total)
    return np.asarray(ratios)
