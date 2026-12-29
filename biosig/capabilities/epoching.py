"""Epoching and baseline/rejection capabilities."""

from __future__ import annotations

import numpy as np

from ..contracts import (
    CapabilitySpec,
    Epochs,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
)
from ..formats import microvolt_factor
from ..registry import register
from .util import BaseCapability, as_epochs, as_signal, finite


def _identity_metadata(signal: Signal) -> dict[str, object]:
    """Forward only identity keys already present on the input signal."""
    source = signal.metadata or {}
    forwarded: dict[str, object] = {}
    for key in ("subject_id", "participant_id", "subject", "session_id", "session"):
        if source.get(key) is not None:
            forwarded[key] = source[key]
    if "subject_id" not in forwarded and "participant_id" not in forwarded and "subject" in forwarded:
        forwarded["subject_id"] = forwarded.pop("subject")
    if "session_id" not in forwarded and "session" in forwarded:
        forwarded["session_id"] = forwarded.pop("session")
    return forwarded


def _signal_metadata(signal: Signal) -> dict[str, object]:
    """Carry physical units and stable identity through event/fixed epoching."""
    return {
        **_identity_metadata(signal),
        "signal_id": signal.signal_id,
        "modality": signal.modality,
        "units": signal.units,
    }


@register("epoch.fixed")
class FixedEpochs(BaseCapability):
    spec = CapabilitySpec(
        name="epoch.fixed",
        version="1.0.0",
        title="固定窗分段",
        description="按固定时长/重叠滑动切分连续信号；适用于连接、时频与无事件数据。",
        stage="epoch",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号")},
        output_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        params_schema={
            "type": "object",
            "properties": {
                "window_s": {"type": "number", "minimum": 0.05},
                "overlap": {"type": "number", "minimum": 0, "maximum": 0.95},
                "baseline": {"type": "array"},
                "reject_uv": {"type": "number", "minimum": 0},
            },
            "required": ["window_s"],
            "additionalProperties": False,
        },
        limitations=["固定窗可能截断事件；事件相关分析应使用 epoch.events"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        window = float(params["window_s"])
        overlap = float(params.get("overlap", 0.0))
        n_times = int(round(window * signal.sfreq))
        step = max(1, int(round(n_times * (1.0 - overlap))))
        if n_times < 2:
            raise ValueError("window_s is too short for the sampling rate")
        starts = list(range(0, signal.n_samples - n_times + 1, step))
        if not starts:
            raise SkipStep("signal is shorter than one epoch window")
        data = np.stack([finite(signal.data[:, s : s + n_times]) for s in starts], axis=0)
        times = np.arange(n_times) / signal.sfreq
        epochs = Epochs(
            data=data,
            times=times,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            labels=None,
            sample_ids=[f"{signal.signal_id}:{s / signal.sfreq:.3f}s" for s in starts],
            modality=signal.modality,
            metadata={
                **_signal_metadata(signal),
                "window_s": window,
                "overlap": overlap,
                "start_samples": starts,
                "sfreq": signal.sfreq,
                "temporal": True,
            },
        )
        baseline = params.get("baseline")
        if baseline:
            epochs = _baseline(epochs, baseline)
        reject = params.get("reject_uv")
        if reject:
            epochs = _reject(epochs, float(reject))
        return ModuleResult(outputs={"epochs": epochs}, metrics={"n_epochs": epochs.n_epochs})


@register("epoch.events")
class EventEpochs(BaseCapability):
    spec = CapabilitySpec(
        name="epoch.events",
        version="1.0.0",
        title="事件锁时分段",
        description="按事件 onset 切分，支持基线校正、标签映射与峰峰值拒绝。",
        stage="epoch",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号（须带 events）")},
        output_ports={"epochs": PortSpec("epochs", "epochs", True, "事件锁时分段")},
        params_schema={
            "type": "object",
            "properties": {
                "tmin": {"type": "number"},
                "tmax": {"type": "number"},
                "baseline": {"type": "array"},
                "reject_uv": {"type": "number", "minimum": 0},
                "label_map": {"type": "object"},
            },
            "required": ["tmin", "tmax"],
            "additionalProperties": False,
        },
        limitations=["事件必须落在信号范围内；越界事件会被丢弃并计数"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        if not signal.events:
            raise SkipStep("signal has no events; use epoch.fixed for continuous analyses")
        tmin = float(params["tmin"])
        tmax = float(params["tmax"])
        i0 = int(round(tmin * signal.sfreq))
        i1 = int(round(tmax * signal.sfreq))
        if i1 <= i0:
            raise ValueError("tmax must be greater than tmin")
        label_map = {str(k): str(v) for k, v in params.get("label_map", {}).items()}
        epochs = []
        times = np.arange(i0, i1) / signal.sfreq
        sample_ids = []
        labels = []
        dropped = 0
        for event in signal.events:
            center = int(round(event.onset * signal.sfreq))
            start = center + i0
            end = center + i1
            if start < 0 or end > signal.n_samples:
                dropped += 1
                continue
            epochs.append(finite(signal.data[:, start:end]))
            sample_ids.append(f"{signal.signal_id}:event@{event.onset:.3f}s")
            labels.append(label_map.get(str(event.label), str(event.label)))
        if not epochs:
            raise SkipStep("no event has a complete epoch within the signal")
        data = np.stack(epochs, axis=0)
        out = Epochs(
            data=data,
            times=times,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            labels=np.asarray(labels),
            sample_ids=sample_ids,
            modality=signal.modality,
            metadata={
                **_signal_metadata(signal),
                "tmin": tmin,
                "tmax": tmax,
                "sfreq": signal.sfreq,
                "dropped_events": dropped,
            },
        )
        baseline = params.get("baseline")
        if baseline:
            out = _baseline(out, baseline)
        reject = params.get("reject_uv")
        if reject:
            out = _reject(out, float(reject))
        return ModuleResult(
            outputs={"epochs": out},
            metrics={"n_epochs": out.n_epochs, "dropped_events": dropped},
            warnings=[] if dropped == 0 else [f"{dropped} events were outside the signal"],
        )


@register("epoch.baseline")
class Baseline(BaseCapability):
    spec = CapabilitySpec(
        name="epoch.baseline",
        version="1.0.0",
        title="基线校正",
        description="用指定时间窗的均值做逐通道基线校正。",
        stage="epoch",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"epochs": PortSpec("epochs", "epochs", True, "基线校正后的分段")},
        params_schema={
            "type": "object",
            "properties": {"window": {"type": "array"}},
            "required": ["window"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        return ModuleResult(outputs={"epochs": _baseline(as_epochs(inputs["epochs"]), params["window"])})


@register("epoch.reject")
class RejectEpochs(BaseCapability):
    spec = CapabilitySpec(
        name="epoch.reject",
        version="1.0.0",
        title="分段拒绝",
        description="按峰峰值阈值拒绝伪迹污染的分段。",
        stage="epoch",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"epochs": PortSpec("epochs", "epochs", True, "保留下来的分段")},
        params_schema={
            "type": "object",
            "properties": {"threshold_uv": {"type": "number", "minimum": 0}},
            "required": ["threshold_uv"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        return ModuleResult(outputs={"epochs": _reject(epochs, float(params["threshold_uv"]))})


def _baseline(epochs: Epochs, window: list[float]) -> Epochs:
    lo, hi = float(window[0]), float(window[1])
    mask = (epochs.times >= lo) & (epochs.times <= hi)
    if not mask.any():
        raise ValueError(f"baseline window {window} does not overlap epoch times")
    base = np.mean(epochs.data[:, :, mask], axis=2, keepdims=True)
    return Epochs(
        data=epochs.data - base,
        times=epochs.times,
        sfreq=epochs.sfreq,
        ch_names=list(epochs.ch_names),
        labels=None if epochs.labels is None else epochs.labels.copy(),
        sample_ids=list(epochs.sample_ids),
        modality=epochs.modality,
        metadata={**epochs.metadata, "baseline": list(window)},
    )


def _reject(epochs: Epochs, threshold_uv: float) -> Epochs:
    peak_to_peak = np.ptp(epochs.data, axis=2).max(axis=1)
    keep = peak_to_peak * microvolt_factor(epochs.metadata.get("units", "uV")) <= threshold_uv
    if not keep.any():
        raise SkipStep(f"all epochs exceeded the rejection threshold ({threshold_uv} uV)")
    return Epochs(
        data=epochs.data[keep],
        times=epochs.times,
        sfreq=epochs.sfreq,
        ch_names=list(epochs.ch_names),
        labels=None if epochs.labels is None else epochs.labels[keep],
        sample_ids=[sid for sid, k in zip(epochs.sample_ids, keep) if k],
        modality=epochs.modality,
        metadata={**epochs.metadata, "rejected": int((~keep).sum()), "threshold_uv": threshold_uv},
    )
