"""Clinical-pattern capabilities: rule-based sleep staging and seizure detection.

These are deliberately transparent, feature-based baselines (not clinical
classifiers).  They are useful for QC/triage and for wiring the interfaces; the
report must state that clinical validation is required.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    ModuleResult,
    PortSpec,
    RunContext,
    SeizureEvent,
    SeizureResult,
    Signal,
    SkipStep,
    SleepResult,
)
from ..registry import register
from .util import BaseCapability, as_signal, finite


def _channels(signal: Signal, pattern: str) -> list[int]:
    return [i for i, name in enumerate(signal.ch_names) if re.search(pattern, name, re.I)]


@register("sleep.stage")
class SleepStaging(BaseCapability):
    spec = CapabilitySpec(
        name="sleep.stage",
        version="1.0.0",
        title="睡眠分期（规则基线）",
        description="30 s epoch 的 delta/theta/alpha/sigma/beta、EMG RMS、EOG 活动规则打分，输出 Wake/N1/N2/N3/REM。",
        stage="feature",
        modalities=("EEG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "含 EEG/EOG/EMG 的连续信号")},
        output_ports={"sleep": PortSpec("sleep", "sleep", True, "睡眠分期结果")},
        params_schema={
            "type": "object",
            "properties": {
                "epoch_s": {"type": "number", "minimum": 5, "maximum": 60},
                "eeg_channels": {"type": "array"},
                "eog_channels": {"type": "array"},
                "emg_channels": {"type": "array"},
            },
            "additionalProperties": False,
        },
        limitations=["规则基线，非 AASM 认证评分；需要 PSG 通道与临床验证"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        eeg_idx = [signal.ch_names.index(c) for c in params.get("eeg_channels", []) if c in signal.ch_names]
        if not eeg_idx:
            eeg_idx = _channels(signal, r"^(FP|AF|F|FC|C|CP|P|PO|O|T|TP|FT|M|A|FZ|CZ|PZ|OZ)\d*") or list(range(min(2, signal.n_channels)))
        eog_idx = [signal.ch_names.index(c) for c in params.get("eog_channels", []) if c in signal.ch_names] or _channels(signal, r"EOG|VEOG|HEOG")
        emg_idx = [signal.ch_names.index(c) for c in params.get("emg_channels", []) if c in signal.ch_names] or _channels(signal, r"EMG|CHIN|JAW|MUSCLE")
        epoch_s = float(params.get("epoch_s", 30.0))
        n_epoch = int(round(epoch_s * signal.sfreq))
        if n_epoch < 16 or signal.n_samples < n_epoch:
            raise SkipStep("signal shorter than one sleep epoch")
        stages, probs, times = [], [], []
        for start in range(0, signal.n_samples - n_epoch + 1, n_epoch):
            seg = finite(signal.data[:, start : start + n_epoch])
            eeg = np.mean(seg[eeg_idx], axis=0)
            freqs, psd = sps.welch(eeg, fs=signal.sfreq, nperseg=min(1024, len(eeg)))
            total = _band(freqs, psd, 0.5, min(40, signal.sfreq / 2)) + 1e-12
            delta = _band(freqs, psd, 0.5, 4) / total
            theta = _band(freqs, psd, 4, 8) / total
            alpha = _band(freqs, psd, 8, 13) / total
            sigma = _band(freqs, psd, 11, 16) / total
            beta = _band(freqs, psd, 16, 30) / total
            emg = float(np.sqrt(np.mean(seg[emg_idx] ** 2))) if emg_idx else 0.0
            eog = float(np.std(seg[eog_idx])) if eog_idx else 0.0
            emg_norm = emg / (np.median(np.abs(seg[emg_idx])) + 1e-9) if emg_idx else 0.0
            # Interpretable scores; softmax gives a transparent confidence.
            scores = {
                "Wake": 2.0 * alpha + 1.5 * beta + 0.5 * min(emg_norm, 5.0),
                "N1": 2.0 * theta + 1.0 * (1.0 - alpha) + 0.2 * eog,
                "N2": 2.5 * sigma + 1.5 * (1.0 if 0.2 < delta < 0.5 else 0.0),
                "N3": 4.0 * delta,
                "REM": 2.0 * theta + 0.8 * (1.0 - min(emg_norm, 3.0) / 3.0) + 0.5 * eog,
            }
            stage = max(scores, key=scores.get)
            stages.append(stage)
            probs.append(_softmax(scores))
            times.append(start / signal.sfreq)
        result = SleepResult(
            stages=stages,
            times_s=np.asarray(times),
            probabilities=np.asarray(probs),
            method="rule_based_spectral_emg_eog",
            metadata={
                "epoch_s": epoch_s,
                "eeg_channels": [signal.ch_names[i] for i in eeg_idx],
                "eog_channels": [signal.ch_names[i] for i in eog_idx],
                "emg_channels": [signal.ch_names[i] for i in emg_idx],
                "disclaimer": "research baseline; not AASM-certified scoring",
            },
        )
        return ModuleResult(outputs={"sleep": result}, metrics={"n_epochs": len(stages)})


@register("seizure.detect")
class SeizureDetection(BaseCapability):
    spec = CapabilitySpec(
        name="seizure.detect",
        version="1.0.0",
        title="癫痫/发作检测（阈值基线）",
        description="滑窗线长/RMS/方差/3–15 Hz 功率相对基线 z-score，阈值+合并输出事件。",
        stage="feature",
        modalities=("EEG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续 EEG")},
        output_ports={"seizure": PortSpec("seizure", "seizure", True, "发作事件与逐窗分数")},
        params_schema={
            "type": "object",
            "properties": {
                "window_s": {"type": "number", "minimum": 0.5},
                "step_s": {"type": "number", "minimum": 0.1},
                "threshold_z": {"type": "number", "minimum": 1},
                "min_duration_s": {"type": "number", "minimum": 0.5},
                "baseline_s": {"type": "number", "minimum": 5},
            },
            "additionalProperties": False,
        },
        limitations=["阈值基线对伪迹/状态变化敏感；需 event-level 临床验证"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        data = finite(signal.data)
        if signal.n_samples < int(2 * signal.sfreq):
            raise SkipStep("signal too short for seizure detection")
        idx = _channels(signal, r"^(FP|AF|F|FC|C|CP|P|PO|O|T|TP|FT|M|A|FZ|CZ|PZ|OZ)\d*") or list(range(signal.n_channels))
        x = np.mean(data[idx], axis=0)
        win = max(8, int(float(params.get("window_s", 2.0)) * signal.sfreq))
        step = max(1, int(float(params.get("step_s", 0.5)) * signal.sfreq))
        starts = list(range(0, len(x) - win + 1, step))
        if len(starts) < 4:
            raise SkipStep("not enough windows")
        scores = []
        for start in starts:
            seg = x[start : start + win]
            freqs, psd = sps.welch(seg, fs=signal.sfreq, nperseg=min(512, len(seg)))
            band = _band(freqs, psd, 3, 15)
            scores.append([_line_length(seg), np.sqrt(np.mean(seg**2)), np.var(seg), band])
        scores = np.asarray(scores)
        base_n = max(3, int(float(params.get("baseline_s", 20)) * signal.sfreq / step))
        base = scores[: min(base_n, len(scores))]
        med = np.median(base, axis=0) + 1e-9
        mad = np.median(np.abs(base - med), axis=0) * 1.4826 + 1e-9
        z = (scores - med) / mad
        score = np.max(z, axis=1)
        threshold = float(params.get("threshold_z", 4.0))
        active = score >= threshold
        events: list[SeizureEvent] = []
        min_len = max(1, int(float(params.get("min_duration_s", 2.0)) / float(params.get("step_s", 0.5))))
        i = 0
        while i < len(active):
            if not active[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(active) and active[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                start_s = starts[i] / signal.sfreq
                end_s = (starts[j] + win) / signal.sfreq
                events.append(SeizureEvent(start_s=start_s, end_s=end_s, score=float(np.max(score[i : j + 1]))))
            i = j + 1
        result = SeizureResult(
            events=events,
            scores=score,
            times_s=np.asarray(starts) / signal.sfreq,
            threshold=threshold,
            method="windowed_zscore_line_length_rms_variance_bandpower",
            metadata={"channels": [signal.ch_names[i] for i in idx], "window_s": win / signal.sfreq},
        )
        return ModuleResult(outputs={"seizure": result}, metrics={"n_events": len(events), "threshold": threshold})


def _band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    return float(np.trapezoid(psd[mask], freqs[mask])) if mask.any() else 0.0


def _line_length(x: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(x))))


def _softmax(scores: dict[str, float]) -> np.ndarray:
    vals = np.asarray(list(scores.values()), dtype=np.float64)
    vals -= np.max(vals)
    exp = np.exp(vals)
    return exp / exp.sum()