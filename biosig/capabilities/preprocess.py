"""Preprocessing capabilities: resampling, referencing, detrending, scaling."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, RunContext, Signal
from ..registry import register
from .util import BaseCapability, as_signal


@register("preprocess.resample")
class Resample(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.resample",
        version="1.0.0",
        title="重采样",
        description="使用多相滤波重采样到目标采样率，自动抗混叠。",
        stage="preprocess",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "重采样后的信号")},
        params_schema={
            "type": "object",
            "properties": {"target_sfreq": {"type": "number", "minimum": 1, "maximum": 20000}},
            "required": ["target_sfreq"],
            "additionalProperties": False,
        },
        limitations=["目标采样率必须低于原采样率的两倍以避免混叠；升采样会插值"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        target = float(params["target_sfreq"])
        if math.isclose(target, signal.sfreq):
            return ModuleResult(outputs={"signal": signal})
        gcd = math.gcd(int(round(signal.sfreq)), int(round(target))) or 1
        up = int(round(target)) // gcd
        down = int(round(signal.sfreq)) // gcd
        data = sps.resample_poly(signal.data, up, down, axis=1)
        out = Signal(
            data=data,
            sfreq=target,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "resampled_from": signal.sfreq},
        )
        return ModuleResult(outputs={"signal": out}, metrics={"target_sfreq": target})


@register("preprocess.reference")
class Reference(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.reference",
        version="1.0.0",
        title="重参考",
        description="平均参考或指定通道参考；参考电极选择应与实验设计一致。",
        stage="preprocess",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "重参考后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["average", "channel", "none"]},
                "reference_channel": {"type": "string"},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        method = params.get("method", "average")
        if method == "none":
            return ModuleResult(outputs={"signal": signal})
        data = signal.data.copy()
        if method == "average":
            data = data - np.mean(data, axis=0, keepdims=True)
        elif method == "channel":
            name = params.get("reference_channel")
            if not name or name not in signal.ch_names:
                raise ValueError(f"reference_channel not found: {name}")
            data = data - data[signal.ch_names.index(name)][None, :]
        else:
            raise ValueError(f"unknown reference method: {method}")
        out = Signal(
            data=data,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "reference": method},
        )
        return ModuleResult(outputs={"signal": out})


@register("preprocess.detrend")
class Detrend(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.detrend",
        version="1.0.0",
        title="去趋势",
        description="逐通道去除线性或常数趋势。",
        stage="preprocess",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "去趋势后的信号")},
        params_schema={
            "type": "object",
            "properties": {"type": {"type": "string", "enum": ["linear", "constant"]}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        out = Signal(
            data=sps.detrend(signal.data, axis=1, type=params.get("type", "linear")),
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "detrended": True},
        )
        return ModuleResult(outputs={"signal": out})


@register("preprocess.scale")
class Scale(BaseCapability):
    spec = CapabilitySpec(
        name="preprocess.scale",
        version="1.0.0",
        title="单位换算",
        description="在 uV / mV / V 之间换算，显式记录目标单位。",
        stage="preprocess",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "换算后的信号")},
        params_schema={
            "type": "object",
            "properties": {"to_unit": {"type": "string", "enum": ["uV", "mV", "V"]}},
            "required": ["to_unit"],
            "additionalProperties": False,
        },
    )

    _FACTORS = {("uV", "mV"): 1e-3, ("uV", "V"): 1e-6, ("mV", "uV"): 1e3, ("mV", "V"): 1e-3, ("V", "uV"): 1e6, ("V", "mV"): 1e3}

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        target = params["to_unit"]
        if signal.units == target:
            return ModuleResult(outputs={"signal": signal})
        factor = self._FACTORS.get((signal.units, target))
        if factor is None:
            raise ValueError(f"unsupported unit conversion: {signal.units} -> {target}")
        out = Signal(
            data=signal.data * factor,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=target,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "scaled_from": signal.units},
        )
        return ModuleResult(outputs={"signal": out})