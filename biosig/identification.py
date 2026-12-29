"""Signal identification.

The identifier produces evidence, not a verdict by fiat: channel names,
sampling rate, spectral shape, QRS-likeness and EMG burstiness are combined into
per-modality scores.  Low confidence is surfaced to the caller instead of being
silently rounded to the most likely label.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Iterable

import numpy as np
from scipy import signal as sps
from scipy import stats as spstats

from .contracts import Event, IdentificationResult, Signal, StreamDecision, jsonable

EEG_CHANNEL_RE = re.compile(
    r"^(FP|AF|F|FC|C|CP|P|PO|O|T|TP|FT|M|A|FZ|CZ|PZ|OZ|FCZ|CPZ)\d*[A-Z]?$", re.IGNORECASE
)
ECG_CHANNEL_RE = re.compile(r"(ECG|EKG|HEART|^II$|^I$|^V[1-6]$|^AVR$|^AVL$|^AVF$)", re.IGNORECASE)
EMG_CHANNEL_RE = re.compile(
    r"(EMG|MUSCLE|MYO|CHIN|JAW|ZYGO|SCM|TIB|GASTRO|SOLEUS|BICEPS|TRICEPS)", re.IGNORECASE
)


def _safe_psd(x: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim > 1:
        x = np.nanmean(x, axis=0)
    if x.size < 16:
        return np.array([0.0]), np.array([0.0])
    nperseg = int(min(2048, max(64, 2 ** int(math.log2(max(64, min(len(x), 2048)))))))
    freqs, psd = sps.welch(x, fs=sfreq, nperseg=min(nperseg, len(x)), detrend="constant")
    return freqs, np.asarray(psd, dtype=np.float64)


def _band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def extract_features(signal: Signal) -> dict[str, float]:
    data = np.nan_to_num(signal.data, nan=0.0, posinf=0.0, neginf=0.0)
    sfreq = float(signal.sfreq)
    freqs, psd = _safe_psd(data, sfreq)
    nyq = sfreq / 2.0
    total = _band(freqs, psd, 0.5, min(nyq, 100.0)) + 1e-12
    line = _band(freqs, psd, 48.0, 52.0) + _band(freqs, psd, 58.0, 62.0)
    high = _band(freqs, psd, 20.0, min(nyq, 0.45 * sfreq))
    alpha = _band(freqs, psd, 8.0, 13.0)
    low = _band(freqs, psd, 0.5, 4.0)
    beta = _band(freqs, psd, 13.0, 30.0)
    flatline = float(np.mean(np.std(data, axis=1) < 1e-9)) if data.size else 1.0
    nan_ratio = float(np.mean(~np.isfinite(signal.data))) if signal.data.size else 1.0
    clipping = _clipping_ratio(data)

    # QRS-likeness: regular, sharp peaks in the 5-15 Hz band.
    qrs_score = 0.0
    if sfreq >= 40 and data.shape[1] > sfreq:
        try:
            sos = sps.butter(2, [5.0 / nyq, min(15.0, 0.9 * nyq) / nyq], btype="bandpass", output="sos")
            q = sps.sosfiltfilt(sos, data - np.mean(data, axis=1, keepdims=True), axis=1)
            lead = q[int(np.argmax(np.std(q, axis=1)))]
            height = np.percentile(lead, 99) - np.percentile(lead, 1)
            peaks, _ = sps.find_peaks(
                lead,
                distance=max(1, int(0.28 * sfreq)),
                prominence=max(1e-12, 0.35 * height),
            )
            if len(peaks) >= 4:
                rr = np.diff(peaks) / sfreq
                rr_cv = float(np.std(rr) / (np.mean(rr) + 1e-12))
                rate = len(peaks) / max(1e-9, data.shape[1] / sfreq)
                rate_ok = math.exp(-0.5 * ((rate - 1.1) / 0.7) ** 2)
                qrs_score = float(max(0.0, min(1.0, (1.0 - min(1.0, rr_cv / 0.5)) * rate_ok)))
        except Exception:
            qrs_score = 0.0

    # EMG burstiness: high-frequency power and envelope variability.
    env = np.abs(sps.hilbert(data - np.mean(data, axis=1, keepdims=True), axis=1))
    burstiness = float(np.mean(np.std(env, axis=1) / (np.mean(env, axis=1) + 1e-12)))
    flatness = 0.0
    if len(psd) > 4:
        p = psd[1:] + 1e-12
        flatness = float(np.exp(np.mean(np.log(p))) / np.mean(p))

    return {
        "sfreq": sfreq,
        "duration_s": signal.duration_s,
        "line_noise_ratio": line / total,
        "high_freq_ratio": high / total,
        "alpha_ratio": alpha / total,
        "low_freq_ratio": low / total,
        "beta_ratio": beta / total,
        "qrs_score": qrs_score,
        "burstiness": burstiness,
        "spectral_flatness": flatness,
        "flatline_ratio": flatline,
        "clipping_ratio": clipping,
        "nan_ratio": nan_ratio,
    }


def _clipping_ratio(data: np.ndarray) -> float:
    if data.size == 0:
        return 0.0
    ratios = []
    for row in data:
        if row.size < 3:
            continue
        lo, hi = np.min(row), np.max(row)
        span = hi - lo
        if span <= 0:
            ratios.append(1.0)
            continue
        at_lo = np.mean(np.isclose(row, lo, atol=1e-9))
        at_hi = np.mean(np.isclose(row, hi, atol=1e-9))
        ratios.append(float(max(at_lo, at_hi)))
    return float(np.mean(ratios)) if ratios else 0.0


def _name_score(ch_names: Iterable[str], pattern: re.Pattern[str]) -> float:
    names = list(ch_names)
    if not names:
        return 0.0
    return float(sum(1 for name in names if pattern.search(name)) / len(names))


def _sfreq_prior(sfreq: float, modality: str) -> float:
    centers = {"EEG": (250.0, 0.9), "EMG": (1000.0, 0.8), "ECG": (500.0, 0.9)}
    center, width = centers[modality]
    return float(math.exp(-0.5 * ((math.log(max(sfreq, 1.0)) - math.log(center)) / width) ** 2))


def _softmax(scores: dict[str, float], temperature: float = 3.0) -> dict[str, float]:
    values = np.array([scores[m] for m in ("EEG", "EMG", "ECG")], dtype=np.float64)
    values = values * temperature
    values -= np.max(values)
    exp = np.exp(values)
    probs = exp / np.sum(exp)
    return {m: float(p) for m, p in zip(("EEG", "EMG", "ECG"), probs)}


def identify_signal(signal: Signal, hint: str | None = None) -> StreamDecision:
    if signal.modality == "FNIRS":
        kind = signal.metadata.get("fnirs", {}).get("kind", "unknown")
        conflicts = []
        if kind == "unknown" or signal.units == "unknown":
            conflicts.append("光学层级或单位不明，仅作结构和质量检查")
        if (hint or "").upper() in {"EEG", "EMG", "ECG"}:
            conflicts.append("指定模态与光学数据冲突")
        return StreamDecision(
            signal_id=signal.signal_id, primary="FNIRS", confidence=1.0,
            scores={"FNIRS": 1.0}, channel_groups={"FNIRS": list(range(signal.n_channels))},
            evidence=[f"fNIRS 光学记录，层级 {kind}，单位 {signal.units}",
                      f"{signal.n_channels} 通道，{signal.sfreq:g} Hz"],
            conflicts=conflicts, needs_confirmation=bool(conflicts),
            quality={"nan_ratio": float((~np.isfinite(signal.data)).mean())},
        )
    f = extract_features(signal)
    eeg_name = _name_score(signal.ch_names, EEG_CHANNEL_RE)
    ecg_name = _name_score(signal.ch_names, ECG_CHANNEL_RE)
    emg_name = _name_score(signal.ch_names, EMG_CHANNEL_RE)
    # A single "II" lead is common in ECG; a single "C3" is EEG.
    if signal.n_channels == 1 and ecg_name == 0 and re.fullmatch(r"(II|I|V[1-6])", signal.ch_names[0], re.I):
        ecg_name = 1.0

    raw = {
        "EEG": 0.45 * eeg_name
        + 0.18 * _sfreq_prior(signal.sfreq, "EEG")
        + 0.22 * min(1.0, f["alpha_ratio"] / 0.25)
        + 0.10 * (1.0 - min(1.0, f["high_freq_ratio"] / 0.6))
        + 0.05 * (1.0 - min(1.0, f["qrs_score"] / 0.8)),
        "EMG": 0.42 * emg_name
        + 0.15 * _sfreq_prior(signal.sfreq, "EMG")
        + 0.25 * min(1.0, f["high_freq_ratio"] / 0.5)
        + 0.12 * min(1.0, f["burstiness"] / 1.5)
        + 0.06 * min(1.0, f["spectral_flatness"] / 0.5),
        "ECG": 0.50 * ecg_name
        + 0.18 * _sfreq_prior(signal.sfreq, "ECG")
        + 0.27 * f["qrs_score"]
        + 0.05 * (1.0 - min(1.0, f["high_freq_ratio"] / 0.5)),
    }
    hint_norm = (hint or "").upper()
    if hint_norm in raw:
        raw[hint_norm] += 0.18
    probs = _softmax(raw)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    primary, confidence = ranked[0]
    margin = ranked[0][1] - ranked[1][1]

    evidence = [
        f"channel-name match: EEG={eeg_name:.2f}, EMG={emg_name:.2f}, ECG={ecg_name:.2f}",
        f"alpha/total={f['alpha_ratio']:.3f}, high/total={f['high_freq_ratio']:.3f}",
        f"line/total={f['line_noise_ratio']:.3f}, QRS={f['qrs_score']:.3f}, burstiness={f['burstiness']:.2f}",
        f"sfreq={signal.sfreq:g} Hz, channels={signal.n_channels}",
    ]
    conflicts: list[str] = []
    if hint_norm in {"EEG", "EMG", "ECG"} and hint_norm != primary:
        conflicts.append(f"user hint {hint_norm} conflicts with evidence ({primary}, p={confidence:.2f})")
    if f["nan_ratio"] > 0.1:
        conflicts.append("more than 10% non-finite samples")
    if f["flatline_ratio"] > 0.5:
        conflicts.append("more than half of channels are flat")

    groups = _channel_groups(signal.ch_names, primary)
    needs_confirmation = confidence < 0.62 or margin < 0.12
    quality = {
        "line_noise_ratio": float(f["line_noise_ratio"]),
        "high_freq_ratio": float(f["high_freq_ratio"]),
        "alpha_ratio": float(f["alpha_ratio"]),
        "flatline_ratio": float(f["flatline_ratio"]),
        "clipping_ratio": float(f["clipping_ratio"]),
        "nan_ratio": float(f["nan_ratio"]),
        "qrs_score": float(f["qrs_score"]),
    }
    return StreamDecision(
        signal_id=signal.signal_id,
        primary=primary,
        confidence=round(confidence, 4),
        scores={k: round(v, 4) for k, v in probs.items()},
        evidence=evidence,
        channel_groups=groups,
        conflicts=conflicts,
        needs_confirmation=needs_confirmation,
        quality=quality,
    )


def _channel_groups(ch_names: list[str], primary: str) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(ch_names):
        if ECG_CHANNEL_RE.search(name):
            groups.setdefault("ECG", []).append(i)
        elif EMG_CHANNEL_RE.search(name):
            groups.setdefault("EMG", []).append(i)
        elif EEG_CHANNEL_RE.search(name):
            groups.setdefault("EEG", []).append(i)
    if not groups:
        groups[primary] = list(range(len(ch_names)))
    # Keep groups only when they are large enough to be meaningful.
    cleaned: dict[str, list[int]] = {}
    for modality, idx in groups.items():
        if modality == "EEG" and len(idx) < 2:
            continue
        if modality in {"EMG", "ECG"} and len(idx) < 1:
            continue
        cleaned[modality] = idx
    if not cleaned:
        cleaned[primary] = list(range(len(ch_names)))
    return cleaned


def identify(
    signals: list[Signal], hints: dict[str, str | None] | None = None
) -> IdentificationResult:
    hints = hints or {}
    decisions = [identify_signal(sig, hints.get(sig.signal_id)) for sig in signals]
    primaries = [d.primary for d in decisions]
    # Counter preserves input order when modalities tie.
    recording = Counter(primaries).most_common(1)[0][0] if primaries else "UNKNOWN"
    notes = []
    if len(set(primaries)) > 1:
        notes.append("输入包含多种模态，按流分别编排并在报告层融合")
    if any(d.needs_confirmation for d in decisions):
        notes.append("至少一个信号流置信度偏低，运行前应人工确认")
    return IdentificationResult(streams=decisions, recording_primary=recording, notes=notes)


def split_signal_by_group(signal: Signal, decision: StreamDecision) -> list[Signal]:
    """Split a mixed recording into per-modality streams when names reveal groups."""
    groups = decision.channel_groups
    if len(groups) <= 1:
        return [signal]
    result: list[Signal] = []
    for modality, indices in groups.items():
        if not indices:
            continue
        child = Signal(
            data=signal.data[indices].copy(),
            sfreq=signal.sfreq,
            ch_names=[signal.ch_names[i] for i in indices],
            units=signal.units,
            modality=modality,
            signal_id=f"{signal.signal_id}::{modality}",
            events=list(signal.events),
            metadata={**signal.metadata, "parent_signal_id": signal.signal_id, "split_group": modality},
        )
        result.append(child)
    return result


def modality_events(signal: Signal) -> list[Event]:
    return list(signal.events)