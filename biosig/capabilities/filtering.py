"""Filtering capabilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sps

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, RunContext, Signal
from ..registry import register
from .util import BaseCapability, as_signal, finite


def _apply_sos(signal: Signal, sos: np.ndarray, **metadata: Any) -> Signal:
    data = finite(signal.data)
    padlen = min(data.shape[1] - 1, 3 * (2 * len(sos) + 1))
    if padlen <= 0:
        filtered = sps.sosfilt(sos, data, axis=1)
    else:
        filtered = sps.sosfiltfilt(sos, data, axis=1, padlen=padlen)
    return Signal(
        data=filtered,
        sfreq=signal.sfreq,
        ch_names=list(signal.ch_names),
        units=signal.units,
        modality=signal.modality,
        signal_id=signal.signal_id,
        events=list(signal.events),
        metadata={**signal.metadata, **metadata},
    )


@register("filter.bandpass")
class Bandpass(BaseCapability):
    spec = CapabilitySpec(
        name="filter.bandpass",
        version="1.0.0",
        title="带通滤波",
        description="零相位 Butterworth 带通；截止频率自动限制在 Nyquist 以下。",
        stage="filter",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "滤波后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "l_freq": {"type": "number", "minimum": 0},
                "h_freq": {"type": "number", "minimum": 0},
                "order": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["l_freq", "h_freq"],
            "additionalProperties": False,
        },
        limitations=["极短信号会退化为单向滤波并记录警告"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        nyq = signal.sfreq / 2.0
        l_freq = float(params["l_freq"])
        h_freq = min(float(params["h_freq"]), 0.98 * nyq)
        if l_freq <= 0:
            raise ValueError("l_freq must be > 0 for a bandpass; use filter.lowpass semantics explicitly")
        if l_freq >= h_freq:
            raise ValueError(f"invalid band: {l_freq} >= {h_freq}")
        sos = sps.butter(
            int(params.get("order", 4)),
            [l_freq / nyq, h_freq / nyq],
            btype="bandpass",
            output="sos",
        )
        warnings = []
        if signal.n_samples < 50:
            warnings.append("signal is very short; filter edge effects may dominate")
        return ModuleResult(
            outputs={"signal": _apply_sos(signal, sos, band=[l_freq, h_freq])},
            warnings=warnings,
        )


@register("filter.notch")
class Notch(BaseCapability):
    spec = CapabilitySpec(
        name="filter.notch",
        version="1.0.0",
        title="工频陷波",
        description="IIR 陷波抑制 50/60 Hz 工频；频率接近 Nyquist 时拒绝执行。",
        stage="filter",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "陷波后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "freq": {"type": "number", "minimum": 45, "maximum": 65},
                "q": {"type": "number", "minimum": 5, "maximum": 100},
            },
            "required": ["freq"],
            "additionalProperties": False,
        },
        limitations=["只抑制一个工频及其谐波中的一个；谐波需额外步骤"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        freq = float(params["freq"])
        if freq >= 0.95 * signal.sfreq / 2.0:
            raise ValueError(f"notch frequency {freq} is too close to Nyquist")
        b, a = sps.iirnotch(freq, float(params.get("q", 30.0)), fs=signal.sfreq)
        data = finite(signal.data)
        padlen = min(data.shape[1] - 1, 3 * max(len(a), len(b)))
        filtered = sps.filtfilt(b, a, data, axis=1, padlen=max(1, padlen))
        out = Signal(
            data=filtered,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "notch_freq": freq},
        )
        return ModuleResult(outputs={"signal": out})


@register("filter.bandstop")
class Bandstop(BaseCapability):
    spec = CapabilitySpec(
        name="filter.bandstop",
        version="1.0.0",
        title="带阻滤波",
        description="零相位 Butterworth 带阻，用于工频频带或已知噪声频段。",
        stage="filter",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "带阻后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "l_freq": {"type": "number", "minimum": 0},
                "h_freq": {"type": "number", "minimum": 0},
                "order": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["l_freq", "h_freq"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        nyq = signal.sfreq / 2.0
        lo = float(params["l_freq"])
        hi = min(float(params["h_freq"]), 0.98 * nyq)
        if lo >= hi:
            raise ValueError("invalid stop band")
        sos = sps.butter(int(params.get("order", 4)), [lo / nyq, hi / nyq], btype="bandstop", output="sos")
        return ModuleResult(outputs={"signal": _apply_sos(signal, sos, stopband=[lo, hi])})