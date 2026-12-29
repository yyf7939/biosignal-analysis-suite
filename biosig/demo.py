"""Synthetic multimodal demo data and request.

The generator is deterministic and intentionally includes the phenomena the
pipeline is supposed to handle: alpha/mu rhythms, class-dependent ERD,
eyeblinks, line noise, EMG fatigue, and LF/HF-modulated RR intervals.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import AnalysisRequest, Event, SignalRecord


def _safe_events(events: list[Event]) -> str:
    """Serialize events as JSON text (never a pickle-backed object array)."""
    return json.dumps([event.__dict__ for event in events], ensure_ascii=False)


def _safe_npz(path: Path, **arrays: Any) -> None:
    """Write an NPZ that ``np.load(allow_pickle=False)`` can always read.

    Strings are stored as Unicode arrays and events as JSON text so demo data
    never depends on pickle.  This keeps the demo compatible with the strict
    ingestion loader used for external files.
    """
    np.savez_compressed(path, **arrays)


def _pink_noise(n: int, rng: np.random.Generator, sfreq: float) -> np.ndarray:
    white = rng.normal(size=n)
    freqs = np.fft.rfftfreq(n, 1.0 / sfreq)
    spectrum = np.fft.rfft(white)
    spectrum[1:] /= np.sqrt(freqs[1:])
    spectrum[0] = 0.0
    x = np.fft.irfft(spectrum, n)
    return x / (np.std(x) + 1e-12)


def generate_demo_dataset(root: str | Path, seed: int = 7) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sfreq = 250.0
    duration = 120.0
    n = int(sfreq * duration)
    t = np.arange(n) / sfreq
    ch_names = ["Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"]
    data = np.zeros((len(ch_names), n), dtype=np.float64)
    for i in range(len(ch_names)):
        data[i] = 5.0 * _pink_noise(n, rng, sfreq)
    # Alpha (occipital) and mu (sensorimotor) rhythms.
    data[ch_names.index("O1")] += 9.0 * np.sin(2 * np.pi * 10.0 * t + 0.1)
    data[ch_names.index("O2")] += 9.0 * np.sin(2 * np.pi * 10.0 * t + 0.4)
    data[ch_names.index("C3")] += 7.0 * np.sin(2 * np.pi * 12.0 * t + 0.2)
    data[ch_names.index("C4")] += 7.0 * np.sin(2 * np.pi * 12.0 * t + 0.7)
    data[ch_names.index("T7")] += 2.0 * np.sin(2 * np.pi * 20.0 * t)
    data[ch_names.index("T8")] += 2.0 * np.sin(2 * np.pi * 20.0 * t + 0.3)

    events: list[Event] = []
    labels = ["left", "right"]
    for i in range(40):
        onset = 2.0 + i * 2.8
        label = labels[i % 2]
        events.append(Event(onset=onset, label=label, duration=1.5))
        # Contralateral ERD: left hand -> C4, right hand -> C3.
        target = "C4" if label == "left" else "C3"
        idx = ch_names.index(target)
        start = int((onset + 0.3) * sfreq)
        end = int((onset + 2.0) * sfreq)
        data[idx, start:end] *= 0.35
        data[ch_names.index("C3" if target == "C4" else "C4"), start:end] *= 0.85

    # Eyeblinks on frontal channels.
    for onset in [8.4, 23.1, 41.7, 58.2, 77.5, 96.3, 110.4]:
        start = int(onset * sfreq)
        width = int(0.35 * sfreq)
        blink = 90.0 * np.exp(-0.5 * (np.arange(width) / (0.09 * sfreq)) ** 2)
        data[0, start : start + width] += blink
        data[1, start : start + width] += 0.85 * blink
    # Line noise and sensor noise.
    data += 5.0 * np.sin(2 * np.pi * 50.0 * t + 0.3)[None, :]
    data += rng.normal(scale=1.5, size=data.shape)
    _safe_npz(
        root / "eeg_motor_imagery.npz",
        data=data,
        sfreq=sfreq,
        ch_names=np.asarray(ch_names, dtype=str),
        units="uV",
        events=_safe_events(events),
    )

    # EMG: sustained contraction with declining median frequency and rising RMS.
    sfreq_emg = 1000.0
    duration_emg = 60.0
    n_emg = int(sfreq_emg * duration_emg)
    t_emg = np.arange(n_emg) / sfreq_emg
    freq = 120.0 - 60.0 * (t_emg / duration_emg)
    phase = 2 * np.pi * (120.0 * t_emg - 0.5 * (60.0 / duration_emg) * t_emg**2)
    amp = 40.0 + 80.0 * (t_emg / duration_emg)
    burst = 1.0 + 0.25 * np.sin(2 * np.pi * 0.18 * t_emg)
    noise = rng.normal(size=n_emg)
    noise = np.convolve(noise, np.ones(5) / 5, mode="same")
    emg1 = amp * burst * (0.75 * np.sin(phase) + 0.45 * noise) + 5.0 * rng.normal(size=n_emg)
    emg2 = amp * burst * (0.65 * np.sin(phase + 0.4) + 0.50 * noise) + 5.0 * rng.normal(size=n_emg)
    _safe_npz(
        root / "emg_fatigue.npz",
        data=np.vstack([emg1, emg2]),
        sfreq=sfreq_emg,
        ch_names=np.asarray(["EMG1", "EMG2"], dtype=str),
        units="uV",
    )

    # ECG: RR modulated by LF (0.1 Hz) and HF (0.25 Hz) components.
    sfreq_ecg = 500.0
    duration_ecg = 120.0
    n_ecg = int(sfreq_ecg * duration_ecg)
    t_ecg = np.arange(n_ecg) / sfreq_ecg
    beats = [0.6]
    while beats[-1] < duration_ecg - 1.0:
        tt = beats[-1]
        rr = 0.9 + 0.07 * np.sin(2 * np.pi * 0.10 * tt) + 0.025 * np.sin(2 * np.pi * 0.25 * tt)
        beats.append(tt + rr)
    beats = np.asarray(beats)
    ecg = 0.05 * np.sin(2 * np.pi * 0.05 * t_ecg)
    for beat in beats:
        ecg += 0.08 * np.exp(-0.5 * ((t_ecg - (beat - 0.16)) / 0.025) ** 2)
        ecg += -0.18 * np.exp(-0.5 * ((t_ecg - (beat - 0.02)) / 0.012) ** 2)
        ecg += 1.10 * np.exp(-0.5 * ((t_ecg - beat) / 0.008) ** 2)
        ecg += -0.30 * np.exp(-0.5 * ((t_ecg - (beat + 0.025)) / 0.012) ** 2)
        ecg += 0.28 * np.exp(-0.5 * ((t_ecg - (beat + 0.26)) / 0.055) ** 2)
    ecg += rng.normal(scale=0.015, size=n_ecg)
    _safe_npz(
        root / "ecg_hrv.npz",
        data=ecg[None, :],
        sfreq=sfreq_ecg,
        ch_names=np.asarray(["ECG"], dtype=str),
        units="mV",
    )

    dataset = {
        "seed": seed,
        "files": {
            "eeg": str(root / "eeg_motor_imagery.npz"),
            "emg": str(root / "emg_fatigue.npz"),
            "ecg": str(root / "ecg_hrv.npz"),
        },
        "expected": {
            "eeg": {"modality": "EEG", "channels": ch_names, "events": len(events)},
            "emg": {"modality": "EMG", "channels": ["EMG1", "EMG2"]},
            "ecg": {"modality": "ECG", "channels": ["ECG"]},
        },
    }
    (root / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset


def build_demo_request(dataset: dict[str, Any]) -> AnalysisRequest:
    files = dataset["files"]
    return AnalysisRequest(
        request_id="demo_multimodal_001",
        goal=(
            "请分析这组多模态生理信号：EEG 做左右手运动想象分类、深度学习、功能连接与置换检验，并检验 C3/C4 的 Granger 因果连接；"
            "EMG 评估肌肉疲劳（中值频率是否随时间下降）；ECG 做心率变异性分析。"
            "输出图表、疲劳趋势检验、统计检验和可复现报告。"
        ),
        signals=[
            SignalRecord(signal_id="eeg01", path=files["eeg"], metadata={"dataset_tags": ["demo", "motor_imagery"]}),
            SignalRecord(signal_id="emg01", path=files["emg"], metadata={"dataset_tags": ["demo", "fatigue"]}),
            SignalRecord(signal_id="ecg01", path=files["ecg"], metadata={"dataset_tags": ["demo", "hrv"]}),
        ],
        constraints={"abort_on_ambiguous": False, "max_runtime_s": 600},
        outputs=["report", "figures", "metrics"],
        seed=42,
        metadata={"dataset_tags": ["demo"], "dataset_manifest": str(Path(files["eeg"]).parent / "dataset.json")},
    )


def write_demo_request(path: str | Path, dataset: dict[str, Any]) -> AnalysisRequest:
    request = build_demo_request(dataset)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = request.to_dict()
    base = path.parent.resolve()
    for signal_payload, record in zip(payload["signals"], request.signals):
        absolute = Path(record.path).resolve()
        # Store paths relative to the request file so the JSON is portable;
        # the returned request keeps absolute paths for immediate execution.
        signal_payload["path"] = os.path.relpath(absolute, base).replace("\\", "/")
        record.path = str(absolute)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return request
