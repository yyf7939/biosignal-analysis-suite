"""Level 3: small, deterministic representative examples.

Level 3 is deliberately small enough to run in the regular test suite.  It
checks one application contract (paired spectral aggregation) and one known
numeric example for each of the other three domains.  Full evidence remains
the job of levels 1 and 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .checks import Recorder
from .eye_state import clean_spikes, window_records
from .hrv import hrv_metrics
from .emg import window_slopes


def check_paired_contract(rec: Recorder) -> None:
    from biosig.contracts import AnalysisRequest, SignalRecord, SpectralResult
    from biosig.paired import paired_spectral

    def spectral(signal_id: str, value: float) -> SpectralResult:
        return SpectralResult(
            freqs=np.asarray([8.0, 9.0, 10.0]),
            psd=np.ones((2, 3)),
            ch_names=["Cz", "Pz"],
            band_power={"alpha": np.asarray([value, value])},
            metadata={"signal_id": signal_id, "units": "uV"},
        )

    request = AnalysisRequest(
        request_id="verification-representative-paired",
        goal="paired alpha",
        signals=[
            SignalRecord("a_bg", "a_bg.npz", modality_hint="EEG", metadata={"subject_id": "A", "task": "background"}),
            SignalRecord("a_ar", "a_ar.npz", modality_hint="EEG", metadata={"subject_id": "A", "task": "arithmetic"}),
            SignalRecord("b_bg", "b_bg.npz", modality_hint="EEG", metadata={"subject_id": "B", "task": "background"}),
            SignalRecord("b_ar", "b_ar.npz", modality_hint="EEG", metadata={"subject_id": "B", "task": "arithmetic"}),
        ],
    )
    bundle = {
        "a_bg": spectral("a_bg", 10.0),
        "a_ar": spectral("a_ar", 12.0),
        "b_bg": spectral("b_bg", 20.0),
        "b_ar": spectral("b_ar", 21.0),
    }
    paired = paired_spectral(request, bundle)
    expected = {"status": "complete", "valid_pairs": 2, "difference_mean": 1.5, "background_mean": 15.0}
    actual = {
        "status": paired.get("status"),
        "valid_pairs": paired.get("valid_pairs"),
        "difference_mean": paired.get("group", {}).get("alpha", {}).get("difference_mean"),
        "background_mean": paired.get("group", {}).get("alpha", {}).get("background_mean"),
    }
    ok = (
        actual["status"] == expected["status"]
        and actual["valid_pairs"] == expected["valid_pairs"]
        and np.isclose(actual["difference_mean"], expected["difference_mean"], rtol=0.0, atol=1e-12)
        and np.isclose(actual["background_mean"], expected["background_mean"], rtol=0.0, atol=1e-12)
    )
    if ok:
        rec.passed(
            "L3-REP-PAIRED",
            3,
            "representative",
            "Two-subject paired spectral contract returns the known differences",
            expected=expected,
            actual=actual,
            tolerance={"absolute": 1e-12},
        )
    else:
        rec.failed(
            "L3-REP-PAIRED",
            3,
            "representative",
            "Two-subject paired spectral contract returns the known differences",
            expected=expected,
            actual=actual,
        )


def check_hrv_example(rec: Recorder) -> None:
    rr = np.asarray([800.0, 810.0, 790.0, 805.0, 795.0])
    peaks = np.concatenate([[0.0], np.cumsum(rr) / 1000.0])
    actual = hrv_metrics(rr, peaks)
    expected = {
        "mean_nn_ms": 800.0,
        "sdnn_ms": float(np.std(rr, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2))),
        "pnn50": 0.0,
    }
    ok = all(np.isclose(actual[key], expected[key], rtol=0.0, atol=1e-9) for key in expected)
    if ok:
        rec.passed(
            "L3-REP-HRV",
            3,
            "representative",
            "Synthetic RR series has the hand-computed time-domain HRV",
            expected=expected,
            actual={key: actual[key] for key in expected},
            tolerance={"absolute": 1e-9},
        )
    else:
        rec.failed(
            "L3-REP-HRV",
            3,
            "representative",
            "Synthetic RR series has the hand-computed time-domain HRV",
            expected=expected,
            actual={key: actual[key] for key in expected},
        )


def check_emg_example(rec: Recorder) -> None:
    fs = 1000.0
    time = np.arange(int(4 * fs)) / fs
    instantaneous = 120.0 - (70.0 / 4.0) * time
    phase = 2.0 * np.pi * np.cumsum(instantaneous) / fs
    base = np.sin(phase)
    data = np.vstack([base, 0.8 * base])
    result = window_slopes(data, fs, window_s=1.0, overlap=0.5, band=(20.0, 450.0), ch_names=["SYN1", "SYN2"])
    slopes = {key: value["slope_hz_per_s"] for key, value in result["slopes"].items()}
    expected = {"n_windows": 7, "both_negative": True}
    actual = {"n_windows": result["n_windows"], "slopes": slopes}
    ok = actual["n_windows"] == expected["n_windows"] and all(value < 0 for value in slopes.values())
    if ok:
        rec.passed(
            "L3-REP-EMG",
            3,
            "representative",
            "Synthetic declining-frequency EMG yields a negative median-frequency slope",
            expected=expected,
            actual=actual,
            tolerance={"slope_sign": "negative"},
        )
    else:
        rec.failed(
            "L3-REP-EMG",
            3,
            "representative",
            "Synthetic declining-frequency EMG yields a negative median-frequency slope",
            expected=expected,
            actual=actual,
        )


def check_eye_example(rec: Recorder) -> None:
    rng = np.random.default_rng(7)
    data = rng.normal(scale=2.0, size=(512, 14))
    time = np.arange(512) / 128.0
    data[:, 6] += 5.0 * np.sin(2.0 * np.pi * 10.0 * time)
    data[:, 7] += 5.0 * np.sin(2.0 * np.pi * 10.0 * time)
    data[100, 0] = 5000.0
    labels = np.zeros(512, dtype=int)
    cleaned, bad = clean_spikes(data, threshold=1000.0)
    names = [f"C{index}" for index in range(14)]
    names[6], names[7] = "O1", "O2"
    records = window_records(cleaned, labels, np.isin(np.arange(512), bad), names)
    expected = {"bad_index": 100, "n_windows": 2, "first_anomaly": True, "second_anomaly": False}
    actual = {
        "bad_index": int(bad[0]) if bad.size else None,
        "n_windows": len(records),
        "first_anomaly": records[0]["anomaly"] if records else None,
        "second_anomaly": records[1]["anomaly"] if len(records) > 1 else None,
        "first_power_finite": bool(np.isfinite(records[0]["alpha_power_au2"])) if records else False,
    }
    ok = (
        actual["bad_index"] == expected["bad_index"]
        and actual["n_windows"] == expected["n_windows"]
        and actual["first_anomaly"] == expected["first_anomaly"]
        and actual["second_anomaly"] == expected["second_anomaly"]
        and actual["first_power_finite"]
    )
    if ok:
        rec.passed(
            "L3-REP-EYE",
            3,
            "representative",
            "Synthetic Eye State spike and 256-sample window boundaries are detected",
            expected=expected,
            actual=actual,
        )
    else:
        rec.failed(
            "L3-REP-EYE",
            3,
            "representative",
            "Synthetic Eye State spike and 256-sample window boundaries are detected",
            expected=expected,
            actual=actual,
        )


def run(rec: Recorder) -> None:
    for check in (check_paired_contract, check_hrv_example, check_emg_example, check_eye_example):
        try:
            check(rec)
        except Exception as exc:  # one representative failure must not hide the others
            rec.failed(
                f"L3-REP-{check.__name__.upper()}",
                3,
                "representative",
                f"Representative check {check.__name__} runs",
                expected="no exception",
                actual=None,
                message=str(exc),
            )

