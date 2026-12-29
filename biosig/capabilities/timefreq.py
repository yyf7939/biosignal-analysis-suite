"""Time-frequency capabilities."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    Epochs,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SpectralResult,
    TimeFrequencyResult,
)
from ..registry import register
from .util import BaseCapability, as_epochs, as_signal, finite


def _bands(modality: str, nyq: float) -> dict[str, tuple[float, float]]:
    if modality == "EMG":
        return {
            "low": (20.0, min(50.0, nyq)),
            "mid": (50.0, min(100.0, nyq)),
            "high": (100.0, min(250.0, nyq)),
        }
    if modality == "ECG":
        return {"low": (0.5, 5.0), "qrs": (5.0, 15.0), "t": (1.0, 10.0)}
    return {
        "delta": (0.5, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "gamma": (30.0, min(45.0, nyq)),
    }


def _band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return np.zeros(psd.shape[:-1])
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)


def _relative_powers(freqs, bands, band_power):
    """Normalize within the available integrated bands, separately per channel."""
    supported = {
        name: value for name, value in band_power.items()
        if np.count_nonzero((freqs >= bands[name][0]) & (freqs < bands[name][1])) >= 2
    }
    if not supported:
        return {}
    total = np.sum(list(supported.values()), axis=0)
    return {name: np.divide(power, total, out=np.full_like(total, np.nan), where=total > 0)
            for name, power in supported.items()}


@register("tf.welch")
class WelchPSD(BaseCapability):
    spec = CapabilitySpec(
        name="tf.welch",
        version="1.0.0",
        title="Welch 功率谱",
        description="连续信号逐通道 PSD 与频段功率；适用于静息态与 QC。",
        stage="timefreq",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号")},
        output_ports={"spectral": PortSpec("spectral", "spectral", True, "PSD 与频段功率")},
        params_schema={
            "type": "object",
            "properties": {
                "nperseg": {"type": "integer", "minimum": 16},
                "window": {"type": "string", "enum": ["hann", "hamming", "boxcar"]},
            },
            "additionalProperties": False,
        },
        limitations=["非平稳信号的 PSD 是时间平均，需与时频方法配合"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        nperseg = int(min(params.get("nperseg", 1024), signal.n_samples))
        if nperseg < 16:
            raise ValueError("signal too short for Welch PSD")
        freqs, psd = sps.welch(
            finite(signal.data),
            fs=signal.sfreq,
            nperseg=nperseg,
            window=params.get("window", "hann"),
            axis=1,
        )
        bands = _bands(signal.modality, signal.sfreq / 2)
        band_power = {name: _band(freqs, psd, lo, hi) for name, (lo, hi) in bands.items() if lo < hi}
        result = SpectralResult(
            freqs=freqs,
            psd=psd,
            ch_names=list(signal.ch_names),
            method="welch",
            band_power=band_power,
            metadata={"nperseg": nperseg, "bands": {k: list(v) for k, v in bands.items()},
                      "signal_id": signal.signal_id, "units": signal.units, "modality": signal.modality},
        )
        if signal.modality == "EEG":
            result.metadata["relative_band_power"] = _relative_powers(freqs, bands, band_power)
        return ModuleResult(outputs={"spectral": result}, metrics={"nperseg": nperseg})


@register("tf.stft")
class STFT(BaseCapability):
    spec = CapabilitySpec(
        name="tf.stft",
        version="1.0.0",
        title="短时傅里叶变换",
        description="逐通道 STFT 功率谱图。",
        stage="timefreq",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号")},
        output_ports={"tfr": PortSpec("tfr", "tfr", True, "时频功率")},
        params_schema={
            "type": "object",
            "properties": {
                "nperseg": {"type": "integer", "minimum": 16},
                "noverlap": {"type": "integer", "minimum": 0},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        nperseg = int(min(params.get("nperseg", 256), signal.n_samples))
        noverlap = int(min(params.get("noverlap", nperseg // 2), nperseg - 1))
        if nperseg < 8:
            raise ValueError("signal too short for STFT")
        freqs, times, Z = sps.stft(
            finite(signal.data),
            fs=signal.sfreq,
            nperseg=nperseg,
            noverlap=noverlap,
            axis=1,
        )
        power = np.abs(Z) ** 2
        result = TimeFrequencyResult(
            power=power,
            freqs=freqs,
            times=times,
            ch_names=list(signal.ch_names),
            method="stft",
            metadata={"nperseg": nperseg, "noverlap": noverlap},
        )
        return ModuleResult(outputs={"tfr": result})


@register("tf.cwt")
class CWT(BaseCapability):
    spec = CapabilitySpec(
        name="tf.cwt",
        version="1.0.0",
        title="Morlet 连续小波",
        description="逐通道 Morlet 小波功率；适合瞬态与低频节律。",
        stage="timefreq",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号")},
        output_ports={"tfr": PortSpec("tfr", "tfr", True, "小波时频功率")},
        params_schema={
            "type": "object",
            "properties": {
                "freqs": {"type": "array"},
                "n_cycles": {"type": "number", "minimum": 2},
            },
            "required": ["freqs"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        freqs = np.asarray(params["freqs"], dtype=np.float64)
        power = np.stack(
            [_morlet_power(finite(row), signal.sfreq, freqs, float(params.get("n_cycles", 5.0))) for row in signal.data],
            axis=0,
        )
        times = np.arange(signal.n_samples) / signal.sfreq
        result = TimeFrequencyResult(
            power=power,
            freqs=freqs,
            times=times,
            ch_names=list(signal.ch_names),
            method="morlet",
            metadata={"n_cycles": params.get("n_cycles", 5.0)},
        )
        return ModuleResult(outputs={"tfr": result})


@register("tf.ersp")
class ERSP(BaseCapability):
    spec = CapabilitySpec(
        name="tf.ersp",
        version="1.0.0",
        title="事件相关谱扰动",
        description="对分段做 Morlet 时频分析，基线归一化为 dB；跨 epoch 平均。",
        stage="timefreq",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "事件锁时分段")},
        output_ports={"tfr": PortSpec("tfr", "tfr", True, "ERSP")},
        params_schema={
            "type": "object",
            "properties": {
                "freqs": {"type": "array"},
                "baseline": {"type": "array"},
                "method": {"type": "string", "enum": ["morlet"]},
                "n_cycles": {"type": "number", "minimum": 2},
            },
            "required": ["freqs"],
            "additionalProperties": False,
        },
        limitations=["基线窗口必须落在 epoch 内；短 epoch 低频分辨率有限"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        freqs = np.asarray(params["freqs"], dtype=np.float64)
        baseline = params.get("baseline", [-0.2, 0.0])
        base_mask = (epochs.times >= float(baseline[0])) & (epochs.times <= float(baseline[1]))
        if not base_mask.any():
            raise ValueError("baseline window does not overlap epoch times")
        n_cycles = float(params.get("n_cycles", 5.0))
        accum = []
        for epoch in epochs.data:
            ch_power = []
            for row in epoch:
                p = _morlet_power(finite(row), epochs.sfreq, freqs, n_cycles)
                base = np.mean(p[:, base_mask], axis=1, keepdims=True) + 1e-12
                ch_power.append(10.0 * np.log10((p + 1e-12) / base))
            accum.append(np.stack(ch_power, axis=0))
        power = np.mean(accum, axis=0)
        result = TimeFrequencyResult(
            power=power,
            freqs=freqs,
            times=epochs.times,
            ch_names=list(epochs.ch_names),
            method="ersp_morlet",
            baseline={"window": list(baseline), "unit": "dB"},
            metadata={"n_epochs": epochs.n_epochs},
        )
        return ModuleResult(outputs={"tfr": result})


@register("tf.hilbert")
class HilbertEnvelope(BaseCapability):
    spec = CapabilitySpec(
        name="tf.hilbert",
        version="1.0.0",
        title="Hilbert 包络",
        description="解析信号包络与瞬时相位，用于 EMG 激活起始、振幅调制分析。",
        stage="timefreq",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号")},
        output_ports={
            "signal": PortSpec("signal", "signal", True, "包络（与输入同形）"),
            "tfr": PortSpec("tfr", "tfr", False, "包络时频表示"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "smooth_s": {"type": "number", "minimum": 0},
                "normalize": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        analytic = sps.hilbert(finite(signal.data), axis=1)
        envelope = np.abs(analytic)
        if params.get("smooth_s", 0.0):
            n = max(1, int(float(params["smooth_s"]) * signal.sfreq))
            kernel = np.ones(n, dtype=np.float64) / n
            envelope = np.vstack([sps.convolve(row, kernel, mode="same") for row in envelope])
        if params.get("normalize", False):
            envelope = envelope / (np.max(envelope, axis=1, keepdims=True) + 1e-12)
        out = Signal(
            data=envelope,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=f"{signal.signal_id}_envelope",
            events=list(signal.events),
            metadata={**signal.metadata, "transform": "hilbert_envelope"},
        )
        return ModuleResult(outputs={"signal": out})


def _morlet_power(x: np.ndarray, sfreq: float, freqs: np.ndarray, n_cycles: float) -> np.ndarray:
    """Return power with shape (n_freqs, n_times)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    power = np.empty((len(freqs), n), dtype=np.float64)
    for i, freq in enumerate(freqs):
        sigma = n_cycles / (2.0 * np.pi * freq)
        half = int(np.ceil(4 * sigma * sfreq))
        t = np.arange(-half, half + 1) / sfreq
        wavelet = np.exp(2j * np.pi * freq * t) * np.exp(-(t**2) / (2 * sigma**2))
        wavelet /= np.sqrt(np.sum(np.abs(wavelet) ** 2)) + 1e-12
        conv = sps.fftconvolve(x, wavelet, mode="same")
        power[i] = np.abs(conv) ** 2
    return power
