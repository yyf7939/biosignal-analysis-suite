"""Level 2: independent 36-pair EEGMAT aggregation from saved artifacts.

The application is not re-run.  The verification reads the 72 saved spectral
artifacts and the paired product, recomputes channel means with the documented
exclusion of the ear-reference channels, and independently recomputes paired
differences and group descriptive statistics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .checks import Recorder
from .common import AUX_CHANNELS, close, ndarray, read_json, relative_error


def band_mean(values: Any, ch_names: list[str]) -> float:
    array = ndarray(values)
    if array.size != len(ch_names):
        raise ValueError(f"band vector length {array.size} != channel count {len(ch_names)}")
    mask = np.asarray([str(name).upper() not in AUX_CHANNELS for name in ch_names], dtype=bool)
    selected = array[mask]
    if selected.size == 0 or not np.all(np.isfinite(selected)):
        raise ValueError("no finite non-auxiliary channel values")
    return float(np.mean(selected))


def group_stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "n_pairs": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
    }


def _load_artifacts(root: Path, descriptor: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    results = read_json(root / descriptor["files"]["results"])
    artifact_dir = (root / descriptor["evidence_dir"]) / "artifacts"
    spectra: dict[str, Any] = {}
    for key, artifact_id in results.get("outputs", {}).items():
        if not key.endswith(".spectral"):
            continue
        signal_id = key[: -len(".spectral")]
        artifact = read_json(artifact_dir / f"{artifact_id}.json")
        spectra[signal_id] = artifact.get("summary", {})
    channels: dict[str, list[str]] = {}
    for path in sorted(artifact_dir.glob("*_qc_signal_quality_*.signal.json")):
        summary = read_json(path).get("summary", {})
        signal_id = summary.get("signal_id")
        ch_names = summary.get("ch_names")
        if signal_id and ch_names:
            channels.setdefault(str(signal_id), [str(item) for item in ch_names])
    return spectra, channels


def verify(root: Path, rec: Recorder, descriptor: dict[str, Any], expected: dict[str, Any]) -> None:
    pairs_path = root / descriptor["files"]["pairs"]
    results_path = root / descriptor["files"]["results"]
    if not pairs_path.exists() or not results_path.exists():
        rec.missing(
            "L2-EEGMAT-EVIDENCE",
            2,
            "eegmat",
            "EEGMAT paired and spectral artifacts are available",
            expected={"pairs": str(pairs_path), "results": str(results_path)},
            actual=None,
        )
        return
    try:
        paired = read_json(pairs_path)
        spectra, channels = _load_artifacts(root, descriptor)
    except (OSError, ValueError, KeyError) as exc:
        rec.failed(
            "L2-EEGMAT-LOAD",
            2,
            "eegmat",
            "EEGMAT saved artifacts can be decoded",
            expected="72 spectral artifacts and paired JSON",
            actual=None,
            message=str(exc),
        )
        return

    declared = descriptor["declared"]
    pair_rows = paired.get("pairs", [])
    pair_ids: list[str] = []
    subject_ids: list[str] = []
    coverage_problems: list[str] = []
    for pair in pair_rows:
        subject = str(pair.get("subject_id", ""))
        background = str(pair.get("background_signal_id", ""))
        arithmetic = str(pair.get("arithmetic_signal_id", ""))
        subject_ids.append(subject)
        pair_ids.extend([background, arithmetic])
        if background not in spectra or arithmetic not in spectra:
            coverage_problems.append(f"{subject}: missing spectral artifact")
        if background not in channels or arithmetic not in channels:
            coverage_problems.append(f"{subject}: missing channel metadata")
    if paired.get("status") != "complete":
        coverage_problems.append(f"paired status={paired.get('status')!r}")
    if paired.get("valid_pairs") != declared["pairs"]:
        coverage_problems.append(f"valid_pairs={paired.get('valid_pairs')!r}")
    if len(pair_rows) != declared["pairs"]:
        coverage_problems.append(f"pairs={len(pair_rows)}")
    if len(set(pair_ids)) != declared["signals"]:
        coverage_problems.append(f"unique signal IDs={len(set(pair_ids))}")
    if len(set(subject_ids)) != declared["subjects"]:
        coverage_problems.append(f"unique subjects={len(set(subject_ids))}")
    if coverage_problems:
        rec.failed(
            "L2-EEGMAT-COVERAGE",
            2,
            "eegmat",
            "EEGMAT 36 pairs and 72 signal artifacts are complete",
            expected={"pairs": 36, "signals": 72, "subjects": 36},
            actual={"pairs": len(pair_rows), "signals": len(set(pair_ids)), "subjects": len(set(subject_ids))},
            message="; ".join(coverage_problems),
            evidence=[descriptor["files"]["pairs"]],
        )
    else:
        rec.passed(
            "L2-EEGMAT-COVERAGE",
            2,
            "eegmat",
            "EEGMAT 36 pairs and 72 signal artifacts are complete",
            expected={"pairs": 36, "signals": 72, "subjects": 36},
            actual={"pairs": len(pair_rows), "signals": len(set(pair_ids)), "subjects": len(set(subject_ids))},
            evidence=[descriptor["files"]["pairs"]],
        )

    rtol = float(expected["tolerance"]["relative"])
    atol = float(expected["tolerance"]["absolute"])
    bands = list(expected["bands"])
    pair_errors: list[float] = []
    pair_rel_errors: list[float] = []
    signal_errors: list[float] = []
    signal_rel_errors: list[float] = []
    signal_close: list[bool] = []
    difference_errors: list[float] = []
    channel_counts: list[int] = []
    for pair in pair_rows:
        subject = str(pair.get("subject_id", ""))
        background_id = str(pair.get("background_signal_id", ""))
        arithmetic_id = str(pair.get("arithmetic_signal_id", ""))
        if background_id not in spectra or arithmetic_id not in spectra:
            continue
        for band in bands:
            try:
                background_value = band_mean(spectra[background_id]["band_power"][band], channels[background_id])
                arithmetic_value = band_mean(spectra[arithmetic_id]["band_power"][band], channels[arithmetic_id])
            except (KeyError, ValueError) as exc:
                pair_errors.append(float("inf"))
                signal_errors.append(float("inf"))
                rec.failed(
                    f"L2-EEGMAT-{subject}-{band}",
                    2,
                    "eegmat",
                    f"EEGMAT {subject} {band} band vector is usable",
                    expected="finite channel vector",
                    actual=None,
                    message=str(exc),
                )
                continue
            channel_counts.extend([len(channels[background_id]), len(channels[arithmetic_id])])
            saved = pair["bands"][band]
            signal_errors.extend([abs(background_value - saved["background"]), abs(arithmetic_value - saved["arithmetic"])])
            signal_close.extend(
                [
                    close(saved["background"], background_value, rtol, atol),
                    close(saved["arithmetic"], arithmetic_value, rtol, atol),
                ]
            )
            signal_rel_errors.extend(
                [
                    relative_error(saved["background"], background_value),
                    relative_error(saved["arithmetic"], arithmetic_value),
                ]
            )
            difference = arithmetic_value - background_value
            difference_errors.append(abs(difference - saved["difference"]))
            pair_errors.append(abs(background_value - saved["background"]))
            pair_errors.append(abs(arithmetic_value - saved["arithmetic"]))
            pair_rel_errors.extend(
                [
                    relative_error(saved["background"], background_value),
                    relative_error(saved["arithmetic"], arithmetic_value),
                ]
            )
    max_signal_error = max(signal_errors, default=float("inf"))
    max_difference_error = max(difference_errors, default=float("inf"))
    signal_ok = bool(signal_close) and all(signal_close)
    difference_ok = bool(difference_errors) and max_difference_error <= atol
    if signal_ok:
        rec.passed(
            "L2-EEGMAT-SIGNAL-AGGREGATE",
            2,
            "eegmat",
            "EEGMAT channel aggregation reproduces every saved band value",
            expected={"comparisons": 360, "tolerance": {"rtol": rtol, "atol": atol}},
            actual={"comparisons": len(signal_errors), "max_abs_error": max_signal_error, "max_rel_error": max(signal_rel_errors, default=0.0)},
            tolerance={"relative": rtol, "absolute": atol},
            evidence=[descriptor["files"]["pairs"], descriptor["files"]["results"]],
        )
    else:
        rec.failed(
            "L2-EEGMAT-SIGNAL-AGGREGATE",
            2,
            "eegmat",
            "EEGMAT channel aggregation reproduces every saved band value",
            expected={"comparisons": 360, "tolerance": {"rtol": rtol, "atol": atol}},
            actual={"comparisons": len(signal_errors), "max_abs_error": max_signal_error, "max_rel_error": max(signal_rel_errors, default=0.0)},
        )
    if difference_ok:
        rec.passed(
            "L2-EEGMAT-PAIR-DIFFERENCE",
            2,
            "eegmat",
            "EEGMAT arithmetic-minus-background differences are internally exact",
            expected={"comparisons": 180, "tolerance": {"absolute": atol}},
            actual={"comparisons": len(difference_errors), "max_abs_error": max_difference_error},
            tolerance={"absolute": atol},
            evidence=[descriptor["files"]["pairs"]],
        )
    else:
        rec.failed(
            "L2-EEGMAT-PAIR-DIFFERENCE",
            2,
            "eegmat",
            "EEGMAT arithmetic-minus-background differences are internally exact",
            expected={"comparisons": 180, "tolerance": {"absolute": atol}},
            actual={"comparisons": len(difference_errors), "max_abs_error": max_difference_error},
        )

    group_actual: dict[str, Any] = {}
    group_errors: list[float] = []
    expected_group = expected["group"]
    for band in bands:
        backgrounds = [float(pair["bands"][band]["background"]) for pair in pair_rows]
        arithmetic = [float(pair["bands"][band]["arithmetic"]) for pair in pair_rows]
        differences = [float(pair["bands"][band]["difference"]) for pair in pair_rows]
        actual = {
            "n_pairs": len(differences),
            "background_mean": float(np.mean(backgrounds)),
            "background_sd": float(np.std(backgrounds, ddof=1)),
            "arithmetic_mean": float(np.mean(arithmetic)),
            "arithmetic_sd": float(np.std(arithmetic, ddof=1)),
            "difference_mean": float(np.mean(differences)),
            "difference_sd": float(np.std(differences, ddof=1)),
        }
        group_actual[band] = actual
        saved_group = paired["group"][band]
        for key, value in actual.items():
            if key == "n_pairs":
                group_errors.append(float(abs(value - saved_group[key])))
                group_errors.append(float(abs(value - expected_group[band][key])))
                continue
            group_errors.append(abs(value - float(saved_group[key])))
            group_errors.append(abs(value - float(expected_group[band][key])))
    max_group_error = max(group_errors, default=float("inf"))
    if max_group_error <= atol:
        rec.passed(
            "L2-EEGMAT-GROUP",
            2,
            "eegmat",
            "EEGMAT group means and SDs reproduce saved and baseline values",
            expected={"bands": 5, "comparisons": 35, "tolerance": {"absolute": atol}},
            actual={"max_abs_error": max_group_error, "group": group_actual},
            tolerance={"absolute": atol},
            evidence=[descriptor["files"]["pairs"]],
        )
    else:
        rec.failed(
            "L2-EEGMAT-GROUP",
            2,
            "eegmat",
            "EEGMAT group means and SDs reproduce saved and baseline values",
            expected={"bands": 5, "comparisons": 35, "tolerance": {"absolute": atol}},
            actual={"max_abs_error": max_group_error, "group": group_actual},
        )

    channels_ok = bool(channel_counts) and min(channel_counts) == expected["channels_per_signal"] and max(channel_counts) == expected["channels_per_signal"]
    units_ok = paired.get("unit") == expected["unit"] and paired.get("unit_status") == "ok"
    if channels_ok and units_ok:
        rec.passed(
            "L2-EEGMAT-UNITS-CHANNELS",
            2,
            "eegmat",
            "EEGMAT units and channel counts are consistent",
            expected={"unit": expected["unit"], "channels": expected["channels_per_signal"]},
            actual={"unit": paired.get("unit"), "unit_status": paired.get("unit_status"), "channels": sorted(set(channel_counts))},
            evidence=[descriptor["files"]["pairs"]],
        )
    else:
        rec.failed(
            "L2-EEGMAT-UNITS-CHANNELS",
            2,
            "eegmat",
            "EEGMAT units and channel counts are consistent",
            expected={"unit": expected["unit"], "channels": expected["channels_per_signal"]},
            actual={"unit": paired.get("unit"), "unit_status": paired.get("unit_status"), "channels": sorted(set(channel_counts))},
        )
