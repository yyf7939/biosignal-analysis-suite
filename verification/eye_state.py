"""Level 2: independent Eye State timing, cleaning, and preprocessing checks.

The raw ARFF reader, spike interpolation, direct DFT alpha estimate, filter
chain, ICA, and Welch band integration are implemented here rather than
imported from ``biosig``.  The saved application artifacts are used only as
the objects being checked.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sps
from scipy.stats import kurtosis

from .checks import Recorder
from .common import ndarray, read_json, relative_error, sha256_file


def parse_arff(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    names: list[str] = []
    data_start = None
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        upper = line.upper()
        if upper.startswith("@ATTRIBUTE"):
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"malformed ARFF attribute at line {index + 1}")
            names.append(parts[1].strip("'\""))
        elif upper.startswith("@DATA"):
            data_start = index + 1
            break
    if data_start is None:
        raise ValueError("ARFF has no @DATA section")
    if not names or names[-1].lower() != "eyedetection":
        raise ValueError("last ARFF attribute is not eyeDetection")
    rows: list[list[float]] = []
    for raw_line in lines[data_start:]:
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        rows.append([float(item.strip()) for item in line.split(",")])
    matrix = np.asarray(rows, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError(f"ARFF shape {matrix.shape} does not match {len(names)} attributes")
    return names[:-1], matrix[:, :-1], matrix[:, -1].astype(int)


def clean_spikes(data: np.ndarray, threshold: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(data, dtype=float)
    medians = np.median(data, axis=0)
    bad = np.any(np.abs(data - medians[None, :]) > threshold, axis=1)
    cleaned = data.copy()
    index = np.arange(data.shape[0])
    valid = ~bad
    for channel in range(data.shape[1]):
        cleaned[:, channel] = np.interp(index, index[valid], data[valid, channel])
    return cleaned, np.flatnonzero(bad)


def alpha_power(block: np.ndarray, ch_names: list[str], fs: float = 128.0) -> float:
    n = int(block.shape[0])
    time = np.arange(n)
    taper = (1.0 - np.cos(2.0 * np.pi * time / n)) / 2.0
    # 16..25 bins at 0.5 Hz spacing == 8..12.5 Hz, matching the saved definition.
    frequencies = np.arange(16, 26)
    basis = np.exp(-2j * np.pi * np.outer(frequencies, time) / n) * taper
    indices = [ch_names.index(name) for name in ("O1", "O2")]
    waves = block[:, indices]
    power = np.abs(basis @ (waves - waves.mean(axis=0))) ** 2
    return float(power.sum() / (n * np.dot(taper, taper)))


def window_records(
    data: np.ndarray,
    labels: np.ndarray,
    reject: np.ndarray,
    ch_names: list[str],
    *,
    fs: float = 128.0,
    window_samples: int = 256,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    n = int(window_samples)
    for index, start in enumerate(range(0, len(data) - n + 1, n)):
        stop = start + n
        states = set(int(value) for value in labels[start:stop])
        mixed = len(states) > 1
        outlier = bool(np.any(reject[start:stop]))
        label = None if mixed else int(labels[start])
        records.append(
            {
                "window_index": index,
                "start_sample": start,
                "end_sample": stop - 1,
                "start_s": start / fs,
                "end_s": stop / fs,
                "n_samples": n,
                "label": label,
                "open_count": int(np.sum(labels[start:stop] == 0)),
                "closed_count": int(np.sum(labels[start:stop] == 1)),
                "mixed_label": mixed,
                "anomaly": outlier,
                "included_primary": not mixed and not outlier,
                "included_sensitivity": not mixed,
                "alpha_power_au2": None if mixed else alpha_power(data[start:stop], ch_names, fs=fs),
            }
        )
    return records


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> np.ndarray:
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return np.zeros(psd.shape[:-1], dtype=float)
    return np.trapezoid(psd[..., mask], freqs[mask], axis=-1)


def preprocess_and_bandpower(
    data: np.ndarray,
    fs: float = 128.0,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    data = np.asarray(data, dtype=float)
    nyquist = fs / 2.0
    sos = sps.butter(4, [0.5 / nyquist, min(45.0, 0.98 * nyquist) / nyquist], btype="bandpass", output="sos")
    padlen = min(data.shape[1] - 1, 3 * (2 * len(sos) + 1))
    filtered = sps.sosfiltfilt(sos, data, axis=1, padlen=padlen)
    b, a = sps.iirnotch(50.0, 30.0, fs=fs)
    notch_pad = min(data.shape[1] - 1, 3 * max(len(a), len(b)))
    notched = sps.filtfilt(b, a, filtered, axis=1, padlen=max(1, notch_pad))
    referenced = notched - notched.mean(axis=0, keepdims=True)
    effective_rank = int(np.linalg.matrix_rank(referenced - referenced.mean(axis=1, keepdims=True)))
    n_components = max(2, min(13, data.shape[0], effective_rank))
    from sklearn.decomposition import FastICA

    ica = FastICA(
        n_components=n_components,
        random_state=seed,
        max_iter=1000,
        tol=1e-3,
        whiten="unit-variance",
    )
    sources = ica.fit_transform(referenced.T).T
    kurt = kurtosis(sources, axis=1, fisher=True)
    scores = [max(0.0, (float(value) - 3.0) / 10.0) for value in kurt]
    candidates = [index for index, value in enumerate(kurt) if value > 5.0]
    removed = sorted(candidates, key=lambda index: scores[index], reverse=True)[:2]
    cleaned_sources = sources.copy()
    for index in removed:
        cleaned_sources[index] = 0.0
    reconstructed = ica.inverse_transform(cleaned_sources.T).T
    freqs, psd = sps.welch(reconstructed, fs=fs, nperseg=min(1024, reconstructed.shape[1]), window="hann", axis=1)
    bands = {
        "delta": (0.5, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "gamma": (30.0, 45.0),
    }
    band_power = {name: _band_power(freqs, psd, low, high) for name, (low, high) in bands.items()}
    return {
        "removed_components": removed,
        "kurtosis": [float(value) for value in kurt],
        "n_components": n_components,
        "n_iter": int(ica.n_iter_),
        "band_power": band_power,
        "freqs": freqs,
        "psd": psd,
        "clean_signal": reconstructed,
    }


def _stats(records: list[dict[str, Any]], *, include_anomaly: bool) -> dict[str, Any]:
    baseline: dict[str, Any] = {}
    for label, name in ((0, "open"), (1, "closed")):
        values = [
            float(row["alpha_power_au2"])
            for row in records
            if row["included_sensitivity"]
            and row["label"] == label
            and (include_anomaly or not row["anomaly"])
        ]
        baseline[name] = {
            "n": len(values),
            "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
        }
    for key in ("mean", "median"):
        if baseline["open"][key] is not None and baseline["closed"][key] is not None:
            baseline[f"{key}_delta"] = baseline["closed"][key] - baseline["open"][key]
            baseline[f"{key}_ratio"] = baseline["closed"][key] / baseline["open"][key]
    return baseline


def verify(root: Path, rec: Recorder, descriptor: dict[str, Any], expected: dict[str, Any]) -> None:
    files = descriptor["files"]
    required = [files[key] for key in ("raw", "clean", "window_csv", "summary", "cleaning", "spectral", "ica")]
    missing = [relative for relative in required if not (root / relative).exists()]
    if missing:
        rec.missing(
            "L2-EYE-EVIDENCE",
            2,
            "eye_state",
            "Eye State raw, clean, timing, and preprocessing evidence is available",
            expected=required,
            actual={"missing": missing},
        )
        return
    try:
        names, data, labels = parse_arff(root / files["raw"])
        cleaning = read_json(root / files["cleaning"])
        summary = read_json(root / files["summary"])
        spectral = read_json(root / files["spectral"]).get("summary", {})
        ica_summary = read_json(root / files["ica"]).get("summary", {})
    except (OSError, ValueError, KeyError) as exc:
        rec.failed(
            "L2-EYE-LOAD",
            2,
            "eye_state",
            "Eye State artifacts can be decoded independently",
            expected="ARFF and JSON evidence",
            actual=None,
            message=str(exc),
        )
        return

    declared = descriptor["declared"]
    counts = {str(int(value)): int(np.sum(labels == value)) for value in (0, 1)}
    changes = int(np.sum(labels[1:] != labels[:-1]))
    raw_problems = []
    if data.shape != (declared["samples"], declared["channels"]):
        raw_problems.append(f"shape={data.shape}")
    if names != expected["channels"]:
        raw_problems.append("channel names differ")
    if counts != expected["counts"]:
        raw_problems.append(f"counts={counts}")
    if changes != expected["label_changes"]:
        raw_problems.append(f"label_changes={changes}")
    if sha256_file(root / files["raw"]) != expected["raw_sha256"]:
        raw_problems.append("raw SHA-256 differs")
    if raw_problems:
        rec.failed(
            "L2-EYE-RAW",
            2,
            "eye_state",
            "Eye State raw ARFF structure and labels match the baseline",
            expected={"shape": [declared["samples"], declared["channels"]], "counts": expected["counts"], "changes": expected["label_changes"]},
            actual={"shape": list(data.shape), "counts": counts, "changes": changes},
            message="; ".join(raw_problems),
            evidence=[files["raw"]],
        )
    else:
        rec.passed(
            "L2-EYE-RAW",
            2,
            "eye_state",
            "Eye State raw ARFF structure and labels match the baseline",
            expected={"shape": [declared["samples"], declared["channels"]], "counts": expected["counts"], "changes": expected["label_changes"]},
            actual={"shape": list(data.shape), "counts": counts, "changes": changes},
            evidence=[files["raw"]],
        )

    cleaned, bad_idx = clean_spikes(data, threshold=1000.0)
    bad_ok = bad_idx.tolist() == expected["bad_indices"]
    cleaning_ok = cleaning.get("bad_sample_indices") == expected["bad_indices"]
    npz = np.load(root / files["clean"], allow_pickle=False)
    npz_data = np.asarray(npz["data"], dtype=float)
    npz_ok = npz_data.shape == cleaned.T.shape and np.allclose(npz_data, cleaned.T, rtol=0.0, atol=float(expected["tolerance"]["clean_atol"]))
    clean_hash = sha256_file(root / files["clean"])
    hash_ok = clean_hash == expected["clean_sha256"]
    if bad_ok and cleaning_ok and npz_ok and hash_ok:
        rec.passed(
            "L2-EYE-CLEANING",
            2,
            "eye_state",
            "Eye State spike interpolation reproduces the cleaned signal",
            expected={"bad_indices": expected["bad_indices"], "clean_sha256": expected["clean_sha256"]},
            actual={"bad_indices": bad_idx.tolist(), "clean_sha256": clean_hash, "max_abs_difference": float(np.max(np.abs(npz_data - cleaned.T)))},
            tolerance={"absolute": expected["tolerance"]["clean_atol"]},
            evidence=[files["raw"], files["clean"], files["cleaning"]],
        )
    else:
        rec.failed(
            "L2-EYE-CLEANING",
            2,
            "eye_state",
            "Eye State spike interpolation reproduces the cleaned signal",
            expected={"bad_indices": expected["bad_indices"], "clean_sha256": expected["clean_sha256"]},
            actual={"bad_indices": bad_idx.tolist(), "clean_sha256": clean_hash, "npz_shape": list(npz_data.shape)},
        )

    records = window_records(data, labels, np.isin(np.arange(len(labels)), bad_idx), names)
    with (root / files["window_csv"]).open("r", encoding="utf-8-sig", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    problems: list[str] = []
    max_abs = 0.0
    max_rel = 0.0
    compared_power = 0
    if len(records) != len(csv_rows):
        problems.append(f"windows={len(records)} vs csv={len(csv_rows)}")
    for expected_row, actual_row in zip(records, csv_rows):
        if int(actual_row["window_index"]) != expected_row["window_index"]:
            problems.append(f"window index mismatch at {expected_row['window_index']}")
            break
        if int(actual_row["start_sample"]) != expected_row["start_sample"] or int(actual_row["end_sample"]) != expected_row["end_sample"]:
            problems.append(f"window bounds mismatch at {expected_row['window_index']}")
            break
        if abs(float(actual_row["start_s"]) - expected_row["start_s"]) > 1e-12 or abs(float(actual_row["end_s"]) - expected_row["end_s"]) > 1e-12:
            problems.append(f"window time mismatch at {expected_row['window_index']}")
            break
        if (actual_row["mixed_label"].lower() == "true") != expected_row["mixed_label"]:
            problems.append(f"mixed flag mismatch at {expected_row['window_index']}")
            break
        if (actual_row["anomaly"].lower() == "true") != expected_row["anomaly"]:
            problems.append(f"anomaly flag mismatch at {expected_row['window_index']}")
            break
        if int(actual_row["open_count"]) != expected_row["open_count"] or int(actual_row["closed_count"]) != expected_row["closed_count"]:
            problems.append(f"label counts mismatch at {expected_row['window_index']}")
            break
        if expected_row["label"] is not None and int(actual_row["label"]) != expected_row["label"]:
            problems.append(f"window label mismatch at {expected_row['window_index']}")
            break
        if (actual_row["included_primary"].lower() == "true") != expected_row["included_primary"]:
            problems.append(f"primary inclusion mismatch at {expected_row['window_index']}")
            break
        if (actual_row["included_sensitivity"].lower() == "true") != expected_row["included_sensitivity"]:
            problems.append(f"sensitivity inclusion mismatch at {expected_row['window_index']}")
            break
        if expected_row["alpha_power_au2"] is not None:
            saved = float(actual_row["alpha_power_au2"])
            abs_error = abs(saved - expected_row["alpha_power_au2"])
            rel_error = relative_error(saved, expected_row["alpha_power_au2"])
            max_abs = max(max_abs, abs_error)
            max_rel = max(max_rel, rel_error)
            compared_power += 1
            if not np.isclose(saved, expected_row["alpha_power_au2"], rtol=float(expected["tolerance"]["alpha_rtol"]), atol=float(expected["tolerance"]["alpha_atol"])):
                problems.append(f"alpha power mismatch at {expected_row['window_index']}: abs={abs_error:.3e}")
                break
    if problems:
        rec.failed(
            "L2-EYE-WINDOWS",
            2,
            "eye_state",
            "Eye State window timing, labels, and alpha powers match the saved table",
            expected={"windows": 58, "tail": 132, "compared_power": 41},
            actual={"windows": len(records), "tail": len(data) % 256, "compared_power": compared_power, "max_abs_error": max_abs, "max_rel_error": max_rel},
            message="; ".join(problems[:3]),
            evidence=[files["window_csv"], files["summary"]],
        )
    else:
        rec.passed(
            "L2-EYE-WINDOWS",
            2,
            "eye_state",
            "Eye State window timing, labels, and alpha powers match the saved table",
            expected={"windows": 58, "tail": 132, "compared_power": 41},
            actual={"windows": len(records), "tail": len(data) % 256, "compared_power": compared_power, "max_abs_error": max_abs, "max_rel_error": max_rel},
            tolerance={"alpha_rtol": expected["tolerance"]["alpha_rtol"], "alpha_atol": expected["tolerance"]["alpha_atol"]},
            evidence=[files["window_csv"], files["summary"]],
        )

    primary = _stats(records, include_anomaly=False)
    sensitivity = _stats(records, include_anomaly=True)
    summary_primary = summary.get("primary", {})
    summary_sensitivity = summary.get("sensitivity_include_anomaly", {})
    stat_errors: list[float] = []
    stat_ok = True
    for computed, saved, label in (
        (primary, summary_primary, "primary"),
        (sensitivity, summary_sensitivity, "sensitivity"),
    ):
        for state_name, computed_name in (("0", "open"), ("1", "closed")):
            for key in ("n", "mean", "median"):
                actual_value = float(computed[computed_name][key])
                saved_value = float(saved["by_state"][state_name][key])
                stat_errors.append(abs(actual_value - saved_value))
                stat_ok = stat_ok and bool(np.isclose(actual_value, saved_value, rtol=1e-12, atol=1e-9))
        for key in ("mean_delta", "median_delta", "median_ratio"):
            if key in saved:
                actual_value = float(computed[key])
                saved_value = float(saved[key])
                stat_errors.append(abs(actual_value - saved_value))
                stat_ok = stat_ok and bool(np.isclose(actual_value, saved_value, rtol=1e-12, atol=1e-9))
    if stat_ok:
        rec.passed(
            "L2-EYE-SUMMARY",
            2,
            "eye_state",
            "Eye State primary and sensitivity summaries are reproducible",
            expected={"primary_n": expected["primary"]["n"], "sensitivity_n": expected["sensitivity"]["n"]},
            actual={"primary": primary, "sensitivity": sensitivity, "max_abs_error": max(stat_errors)},
            tolerance={"relative": 1e-12, "absolute": 1e-9},
            evidence=[files["summary"], files["window_csv"]],
        )
    else:
        rec.failed(
            "L2-EYE-SUMMARY",
            2,
            "eye_state",
            "Eye State primary and sensitivity summaries are reproducible",
            expected={"primary_n": expected["primary"]["n"], "sensitivity_n": expected["sensitivity"]["n"]},
            actual={"primary": primary, "sensitivity": sensitivity, "max_abs_error": max(stat_errors)},
        )

    try:
        processed = preprocess_and_bandpower(npz_data, fs=float(declared["sfreq_hz"]), seed=42)
    except Exception as exc:  # sklearn convergence / numerical failures are verification failures
        rec.failed(
            "L2-EYE-PREPROCESS",
            2,
            "eye_state",
            "Eye State filter, ICA, and Welch chain reproduces the saved band powers",
            expected={"removed_components": expected["removed_components"]},
            actual=None,
            message=f"independent preprocessing failed: {exc}",
        )
        return
    removed_ok = processed["removed_components"] == expected["removed_components"]
    kurt_ok = np.allclose(np.round(processed["kurtosis"], 3), np.asarray(expected["kurtosis"], dtype=float), rtol=0.0, atol=1e-9)
    band_errors: list[float] = []
    band_rel_errors: list[float] = []
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        saved = ndarray(spectral["band_power"][band])
        computed = np.asarray(processed["band_power"][band], dtype=float)
        if saved.shape != computed.shape:
            band_errors.append(float("inf"))
            continue
        band_errors.extend(np.abs(saved - computed).tolist())
        band_rel_errors.extend((np.abs(saved - computed) / np.maximum(np.abs(saved), 1e-15)).tolist())
    band_ok = bool(band_errors) and max(band_errors) <= float(expected["tolerance"]["band_atol"])
    if removed_ok and kurt_ok and band_ok:
        rec.passed(
            "L2-EYE-PREPROCESS",
            2,
            "eye_state",
            "Eye State filter, ICA, and Welch chain reproduces the saved band powers",
            expected={"removed_components": expected["removed_components"], "band_values": 70},
            actual={"removed_components": processed["removed_components"], "n_components": processed["n_components"], "n_iter": processed["n_iter"], "max_abs_band_error": max(band_errors), "max_rel_band_error": max(band_rel_errors)},
            tolerance={"absolute": expected["tolerance"]["band_atol"]},
            evidence=[files["clean"], files["spectral"], files["ica"]],
        )
    else:
        rec.failed(
            "L2-EYE-PREPROCESS",
            2,
            "eye_state",
            "Eye State filter, ICA, and Welch chain reproduces the saved band powers",
            expected={"removed_components": expected["removed_components"], "band_values": 70},
            actual={"removed_components": processed["removed_components"], "kurtosis": processed["kurtosis"], "max_abs_band_error": max(band_errors, default=float("inf"))},
            message="removed components or band powers differ",
        )
