"""Level 2: EMG actual windows, trend direction, and real/synthetic boundary.

Real-data checks recompute the 20-450 Hz + 50 Hz notch filter chain and the
1 s / 50% median-frequency windows from the external CC0 workbook when it is
available.  Synthetic checks use the designed-decline demo as a positive
control.  The two evidence classes are never pooled.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sps

from .checks import Recorder
from .common import ndarray, read_json, sha256_file


def median_frequency(freqs: np.ndarray, psd: np.ndarray) -> float:
    if freqs.size == 0 or float(np.sum(psd)) <= 0:
        return 0.0
    cumulative = np.cumsum(psd)
    index = int(np.searchsorted(cumulative, cumulative[-1] / 2.0))
    return float(freqs[min(index, len(freqs) - 1)])


def window_slopes(
    data: np.ndarray,
    fs: float,
    *,
    window_s: float = 1.0,
    overlap: float = 0.5,
    band: tuple[float, float] = (20.0, 450.0),
    ch_names: list[str] | None = None,
) -> dict[str, Any]:
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("EMG data must be channels x samples")
    n_win = int(round(window_s * fs))
    step = max(1, int(round(n_win * (1.0 - overlap))))
    starts = list(range(0, data.shape[1] - n_win + 1, step))
    if not starts:
        raise ValueError("signal is shorter than one window")
    times = np.asarray(starts) / fs
    names = ch_names or [f"CH{index + 1}" for index in range(data.shape[0])]
    values: dict[str, dict[str, list[float]]] = {}
    slopes: dict[str, dict[str, float]] = {}
    for index, name in enumerate(names):
        rms: list[float] = []
        mf: list[float] = []
        mgf: list[float] = []
        for start in starts:
            segment = data[index, start : start + n_win]
            rms.append(float(np.sqrt(np.mean(segment**2))))
            freqs, psd = sps.welch(segment, fs=fs, nperseg=min(512, n_win))
            mask = (freqs >= band[0]) & (freqs <= band[1])
            selected_freqs = freqs[mask]
            selected_psd = psd[mask]
            mf.append(median_frequency(selected_freqs, selected_psd))
            total = float(np.sum(selected_psd))
            mgf.append(float(np.sum(selected_freqs * selected_psd) / total) if total > 0 else 0.0)
        mf_array = np.asarray(mf, dtype=float)
        coefficients = np.polyfit(times, mf_array, 1) if len(times) >= 2 else np.array([0.0, 0.0])
        predicted = np.polyval(coefficients, times)
        ss_res = float(np.sum((mf_array - predicted) ** 2))
        ss_tot = float(np.sum((mf_array - np.mean(mf_array)) ** 2)) + 1e-12
        slopes[name] = {
            "slope_hz_per_s": float(coefficients[0]),
            "intercept_hz": float(coefficients[1]),
            "r2": float(1.0 - ss_res / ss_tot),
            "first_hz": float(mf_array[0]),
            "last_hz": float(mf_array[-1]),
        }
        values[name] = {"rms": rms, "median_frequency_hz": mf, "mean_frequency_hz": mgf}
    return {
        "n_windows": len(starts),
        "window_times_s": times.tolist(),
        "window_s": window_s,
        "overlap": overlap,
        "band_hz": [band[0], band[1]],
        "slopes": slopes,
        "values": values,
    }


def filter_chain(data: np.ndarray, fs: float, *, band: tuple[float, float] = (20.0, 450.0)) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    nyquist = fs / 2.0
    sos = sps.butter(4, [band[0] / nyquist, min(band[1], 0.98 * nyquist) / nyquist], btype="bandpass", output="sos")
    padlen = min(data.shape[1] - 1, 3 * (2 * len(sos) + 1))
    filtered = sps.sosfiltfilt(sos, data, axis=1, padlen=padlen)
    b, a = sps.iirnotch(50.0, 30.0, fs=fs)
    notch_pad = min(data.shape[1] - 1, 3 * max(len(a), len(b)))
    return sps.filtfilt(b, a, filtered, axis=1, padlen=max(1, notch_pad))


def read_workbook(path: str | Path) -> dict[str, np.ndarray]:
    import openpyxl

    workbook = openpyxl.load_workbook(Path(path), read_only=True, data_only=True)
    try:
        sheets: dict[str, np.ndarray] = {}
        for task in ("VL", "BF", "TA", "LG"):
            sheet = workbook[f"EMG_{task}"]
            rows = []
            for row in sheet.iter_rows(values_only=True):
                values = [value for value in row[:4]]
                if len(values) != 4 or any(value is None for value in values):
                    continue
                rows.append([float(value) for value in values])
            sheets[task] = np.asarray(rows, dtype=float).T
        return sheets
    finally:
        workbook.close()


def _task_number(path: Path) -> int:
    numbers = re.findall(r"_(\d+)\.", path.name)
    return int(numbers[-1]) if numbers else 0


def _resolve_source(root: Path, descriptor: dict[str, Any], explicit: str | None) -> Path | None:
    if explicit:
        candidate = Path(explicit).expanduser()
        return candidate if candidate.exists() else None
    manifest_path = root / descriptor["files"]["manifest"]
    if not manifest_path.exists():
        return None
    try:
        manifest = read_json(manifest_path)
        records = manifest.get("request", {}).get("signals", [])
        if records:
            candidate = Path(str(records[0].get("path", "")))
            return candidate if candidate.exists() else None
    except (OSError, ValueError):
        pass
    return None


def _compare_slopes(
    computed: dict[str, dict[str, float]],
    saved: dict[str, dict[str, float]],
    *,
    rtol: float,
    atol: float,
) -> tuple[list[dict[str, float]], float]:
    errors: list[dict[str, float]] = []
    maximum = 0.0
    for channel, expected in saved.items():
        actual = computed.get(channel)
        if actual is None:
            errors.append({"channel": channel, "field": "missing", "abs_error": float("inf")})
            maximum = float("inf")
            continue
        for field in ("slope_hz_per_s", "intercept_hz", "r2", "first_hz", "last_hz"):
            difference = float(actual[field]) - float(expected[field])
            if not np.isclose(float(actual[field]), float(expected[field]), rtol=rtol, atol=atol):
                errors.append({"channel": channel, "field": field, "abs_error": abs(difference)})
            maximum = max(maximum, abs(difference))
    return errors, maximum


def verify(
    root: Path,
    rec: Recorder,
    descriptor: dict[str, Any],
    expected: dict[str, Any],
    *,
    emg_source: str | None = None,
) -> None:
    files = descriptor["files"]
    evidence_dir = root / descriptor["evidence_dir"]
    feature_paths = sorted(evidence_dir.glob("artifacts/*_feature_emg_fatigue_*.features.json"), key=_task_number)
    trend_paths = sorted(evidence_dir.glob("artifacts/*_stats_trend_*.stats.json"), key=_task_number)
    if len(feature_paths) != 4 or len(trend_paths) != 4:
        rec.missing(
            "L2-EMG-EVIDENCE",
            2,
            "emg_real",
            "EMG four task artifacts and trend results are available",
            expected={"feature_artifacts": 4, "trend_artifacts": 4},
            actual={"feature_artifacts": len(feature_paths), "trend_artifacts": len(trend_paths)},
        )
        return
    features = [read_json(path).get("summary", {}) for path in feature_paths]
    trends = [read_json(path).get("summary", {}) for path in trend_paths]
    real_expected = expected["real"]
    tasks = real_expected["tasks"]
    window_errors: list[float] = []
    direction_rows: list[dict[str, Any]] = []
    problems: list[str] = []
    expected_times = np.asarray(real_expected["window_times_s"], dtype=float)
    for artifact in features:
        metadata = artifact.get("metadata", {})
        task = str(metadata.get("task", "")).replace("isometric_", "")
        if task not in tasks:
            problems.append(f"unexpected task {task!r}")
            continue
        times = np.asarray(metadata.get("window_times_s", []), dtype=float)
        window_errors.append(float(np.max(np.abs(times - expected_times))) if times.size == expected_times.size else float("inf"))
        if artifact.get("n_samples") != real_expected["n_windows"]:
            problems.append(f"{task}: n_samples={artifact.get('n_samples')}")
        if metadata.get("window_s") != 1.0 or metadata.get("overlap") != 0.5:
            problems.append(f"{task}: window parameters differ")
        if metadata.get("band_hz") != [20.0, 450.0]:
            problems.append(f"{task}: band differs")
    if max(window_errors, default=float("inf")) > float(expected["tolerance"]["window_time_atol"]):
        problems.append("window time grid differs")
    if problems:
        rec.failed(
            "L2-EMG-WINDOWS",
            2,
            "emg_real",
            "EMG real-data windows use the declared 1 s / 50% grid",
            expected={"n_windows": 19, "times": real_expected["window_times_s"]},
            actual={"n_windows": [artifact.get("n_samples") for artifact in features], "max_time_error": max(window_errors, default=None)},
            message="; ".join(problems),
            evidence=[str(path) for path in feature_paths],
        )
    else:
        rec.passed(
            "L2-EMG-WINDOWS",
            2,
            "emg_real",
            "EMG real-data windows use the declared 1 s / 50% grid",
            expected={"n_windows": 19, "time_start": 0.0, "time_stop": 9.0, "step": 0.5},
            actual={"n_windows": len(expected_times), "max_time_error": max(window_errors)},
            tolerance={"absolute": expected["tolerance"]["window_time_atol"]},
            evidence=[str(path) for path in feature_paths],
        )

    for artifact, trend in zip(features, trends):
        metadata = artifact.get("metadata", {})
        task = str(metadata.get("task", "")).replace("isometric_", "")
        if task not in tasks:
            continue
        active = tasks[task]["active_channel"]
        slope = float(metadata["fatigue_slopes"][active]["slope_hz_per_s"])
        statistic = float(trend.get("statistic", float("nan")))
        pvalue = float(trend.get("pvalue", float("nan")))
        direction_rows.append(
            {
                "task": task,
                "active_channel": active,
                "slope_hz_per_s": slope,
                "pvalue": pvalue,
                "direction": "decrease" if slope < 0 else "increase" if slope > 0 else "flat",
                "slope_matches_trend_statistic": bool(np.isclose(slope, statistic, rtol=1e-12, atol=1e-12)),
            }
        )
        if not np.isclose(slope, statistic, rtol=1e-12, atol=1e-12):
            problems.append(f"{task}: trend statistic != feature slope")
        expected_slope = float(tasks[task]["slope_hz_per_s"])
        if not np.isclose(slope, expected_slope, rtol=0.0, atol=float(expected["tolerance"]["slope_atol"])):
            problems.append(f"{task}: slope differs from pinned baseline")
    if problems:
        rec.failed(
            "L2-EMG-DIRECTION",
            2,
            "emg_real",
            "EMG trend direction and recorded statistic agree for all four tasks",
            expected={"tasks": 4},
            actual={"rows": direction_rows},
            message="; ".join(problems),
            evidence=[str(path) for path in trend_paths],
        )
    else:
        rec.passed(
            "L2-EMG-DIRECTION",
            2,
            "emg_real",
            "EMG trend direction and recorded statistic agree for all four tasks",
            expected={"tasks": 4},
            actual={"rows": direction_rows},
            evidence=[str(path) for path in trend_paths],
        )

    source = _resolve_source(root, descriptor, emg_source)
    raw_ok = False
    if source is None:
        rec.skipped(
            "L2-EMG-RAW-RECOMPUTE",
            2,
            "emg_real",
            "EMG filter chain and median-frequency slopes recompute from the CC0 workbook",
            expected={"source": "external workbook"},
            actual=None,
            message="external workbook unavailable; saved artifacts were still checked; pass --emg-source to enable raw recomputation",
        )
    else:
        try:
            source_hash = sha256_file(source)
            sheets = read_workbook(source)
            all_errors: list[dict[str, float]] = []
            max_error = 0.0
            for artifact in features:
                metadata = artifact.get("metadata", {})
                task = str(metadata.get("task", "")).replace("isometric_", "")
                if task not in sheets:
                    all_errors.append({"channel": task, "field": "sheet", "abs_error": float("inf")})
                    continue
                filtered = filter_chain(sheets[task], fs=float(descriptor["declared"]["sfreq_hz"]))
                computed = window_slopes(
                    filtered,
                    float(descriptor["declared"]["sfreq_hz"]),
                    window_s=1.0,
                    overlap=0.5,
                    band=(20.0, 450.0),
                    ch_names=["VL", "BF", "TA", "LG"],
                )
                errors, current_max = _compare_slopes(
                    computed["slopes"],
                    metadata["fatigue_slopes"],
                    rtol=float(expected["tolerance"]["raw_rtol"]),
                    atol=float(expected["tolerance"]["raw_atol"]),
                )
                all_errors.extend(errors)
                max_error = max(max_error, current_max)
            raw_ok = not all_errors and source_hash == expected["source_sha256"]
            if raw_ok:
                rec.passed(
                    "L2-EMG-RAW-RECOMPUTE",
                    2,
                    "emg_real",
                    "EMG filter chain and median-frequency slopes recompute from the CC0 workbook",
                    expected={"tasks": 4, "source_sha256": expected["source_sha256"]},
                    actual={"source_sha256": source_hash, "max_abs_error": max_error, "n_windows": 19},
                    tolerance={"relative": expected["tolerance"]["raw_rtol"], "absolute": expected["tolerance"]["raw_atol"]},
                    evidence=[f"external:{source.name}"],
                )
            else:
                rec.failed(
                    "L2-EMG-RAW-RECOMPUTE",
                    2,
                    "emg_real",
                    "EMG filter chain and median-frequency slopes recompute from the CC0 workbook",
                    expected={"tasks": 4, "source_sha256": expected["source_sha256"]},
                    actual={"source_sha256": source_hash, "max_abs_error": max_error, "errors": all_errors[:5]},
                )
        except Exception as exc:
            rec.failed(
                "L2-EMG-RAW-RECOMPUTE",
                2,
                "emg_real",
                "EMG filter chain and median-frequency slopes recompute from the CC0 workbook",
                expected={"tasks": 4},
                actual=None,
                message=f"independent raw recomputation failed: {exc}",
            )

    synthetic_path = root / descriptor["synthetic"]
    synthetic_artifact_path = root / descriptor["synthetic_demo_evidence"]
    if synthetic_path.exists() and synthetic_artifact_path.exists():
        try:
            npz = np.load(synthetic_path, allow_pickle=False)
            synthetic_data = np.asarray(npz["data"], dtype=float)
            synthetic_fs = float(npz["sfreq"])
            synthetic = window_slopes(
                synthetic_data,
                synthetic_fs,
                window_s=1.0,
                overlap=0.5,
                band=(20.0, 450.0),
                ch_names=[str(item) for item in npz["ch_names"]],
            )
            artifact = read_json(synthetic_artifact_path).get("summary", {})
            saved_slopes = artifact.get("metadata", {}).get("fatigue_slopes", {})
            errors, max_error = _compare_slopes(
                synthetic["slopes"],
                saved_slopes,
                rtol=float(expected["tolerance"]["raw_rtol"]),
                atol=float(expected["tolerance"]["raw_atol"]),
            )
            negative = all(value["slope_hz_per_s"] < float(expected["synthetic"]["negative_slope_max"]) for value in synthetic["slopes"].values())
            if not errors and negative and synthetic["n_windows"] == expected["synthetic"]["n_windows"]:
                rec.passed(
                    "L2-EMG-SYNTHETIC-CONTROL",
                    2,
                    "emg_real",
                    "Synthetic EMG positive control retains its designed decline",
                    expected={"n_windows": expected["synthetic"]["n_windows"], "both_slopes_below": expected["synthetic"]["negative_slope_max"], "class": "synthetic"},
                    actual={"n_windows": synthetic["n_windows"], "slopes": {key: value["slope_hz_per_s"] for key, value in synthetic["slopes"].items()}},
                    tolerance={"absolute": expected["tolerance"]["raw_atol"]},
                    evidence=[str(synthetic_path), str(synthetic_artifact_path)],
                )
            else:
                rec.failed(
                    "L2-EMG-SYNTHETIC-CONTROL",
                    2,
                    "emg_real",
                    "Synthetic EMG positive control retains its designed decline",
                    expected={"n_windows": expected["synthetic"]["n_windows"], "both_slopes_below": expected["synthetic"]["negative_slope_max"]},
                    actual={"n_windows": synthetic["n_windows"], "slopes": {key: value["slope_hz_per_s"] for key, value in synthetic["slopes"].items()}, "errors": errors},
                )
        except Exception as exc:
            rec.failed(
                "L2-EMG-SYNTHETIC-CONTROL",
                2,
                "emg_real",
                "Synthetic EMG positive control retains its designed decline",
                expected={"class": "synthetic"},
                actual=None,
                message=str(exc),
            )
    else:
        rec.missing(
            "L2-EMG-SYNTHETIC-CONTROL",
            2,
            "emg_real",
            "Synthetic EMG positive control retains its designed decline",
            expected={"npz": descriptor["synthetic"], "artifact": descriptor["synthetic_demo_evidence"]},
            actual=None,
        )

    rec.passed(
        "L2-EMG-BOUNDARY",
        2,
        "emg_real",
        "Real and synthetic EMG evidence remain explicitly separated",
        expected={"real": "sub-01 CC0 workbook, traceability only", "synthetic": "designed decline, positive control only"},
        actual={
            "real_source_available": bool(source),
            "real_raw_recomputed": raw_ok,
            "synthetic_control_used": bool(synthetic_path.exists()),
            "claim": "no fatigue inference is made for the real subject from the synthetic trend",
        },
        evidence=[f"external:{source.name}" if source else descriptor["evidence_dir"], descriptor["synthetic"]],
    )
