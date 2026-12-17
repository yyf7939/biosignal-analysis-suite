"""Level 2: independent MIT-BIH annotation parsing and HRV recomputation.

The application's HRV output is checked twice:

1. the HRV formulas are recomputed from the saved RR series; and
2. the saved R-peak series is compared with expert beat annotations from
   ``100.atr``, and an annotation-derived RR series is used as an independent
   scientific reference.

The second comparison is intentionally reported as a finding when it fails;
it is not hidden by widening a tolerance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sps

from .checks import Recorder
from .common import read_json, relative_error

BEAT_CODES = set(range(1, 14)) | {25, 30, 34, 35}


def parse_mit_bih_annotations(payload: bytes) -> list[tuple[int, int]]:
    """Parse a WFDB MIT-format annotation stream.

    The parser follows the 16-bit word layout: 6-bit code, 10-bit interval,
    little-endian, with the special SKIP/NUM/SUB/CHN/AUX words.  AUX payloads
    are byte counts and may be padded to an even byte boundary.
    """
    annotations: list[tuple[int, int]] = []
    time = 0
    index = 0
    size = len(payload)
    while index + 1 < size:
        word = payload[index] | (payload[index + 1] << 8)
        index += 2
        code = (word >> 10) & 0x3F
        value = word & 0x03FF
        if code == 0 and value == 0:
            break
        if code == 59:  # SKIP
            if index + 3 >= size:
                raise ValueError("truncated SKIP annotation")
            delta = int.from_bytes(payload[index : index + 4], "little", signed=True)
            index += 4
            time += delta
            continue
        if code in {60, 61, 62}:  # NUM / SUB / CHN
            index += 2
            continue
        if code == 63:  # AUX
            length = value
            index += length
            if length % 2:
                index += 1
            continue
        time += value
        annotations.append((time, code))
    return annotations


def beat_samples(annotations: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([sample for sample, code in annotations if code in BEAT_CODES], dtype=int)


def kubios_correct(
    rr_ms: np.ndarray,
    *,
    min_rr: float = 300.0,
    max_rr: float = 2000.0,
    iterations: int = 3,
) -> tuple[np.ndarray, int]:
    """Independent reimplementation of the application's local-median correction."""
    corrected = np.asarray(rr_ms, dtype=float).copy()
    replaced = 0
    for _ in range(iterations):
        changed = 0
        for index in range(len(corrected)):
            low, high = max(0, index - 2), min(len(corrected), index + 3)
            local = np.median(np.delete(corrected[low:high], index - low))
            if local <= 0:
                continue
            if corrected[index] < min_rr or corrected[index] > max_rr or abs(corrected[index] - local) > 0.2 * local:
                corrected[index] = local
                changed += 1
        replaced += changed
        if changed == 0:
            break
    keep = (corrected >= min_rr) & (corrected <= max_rr)
    return corrected[keep], int(replaced)


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def hrv_metrics(
    rr_ms: np.ndarray,
    peaks_s: np.ndarray,
    *,
    fs_interp: float = 4.0,
    lf: tuple[float, float] = (0.04, 0.15),
    hf: tuple[float, float] = (0.15, 0.40),
) -> dict[str, float]:
    rr = np.asarray(rr_ms, dtype=float)
    diff = np.diff(rr)
    sdnn = float(np.std(rr, ddof=1)) if len(rr) > 1 else 0.0
    rmssd = float(np.sqrt(np.mean(diff**2))) if len(diff) else 0.0
    pnn50 = float(np.mean(np.abs(diff) > 50.0) * 100.0) if len(diff) else 0.0
    mean_nn = float(np.mean(rr))
    sd1 = float(np.sqrt(0.5) * np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    sd2 = float(np.sqrt(max(0.0, 2.0 * sdnn**2 - 0.5 * np.std(diff, ddof=1) ** 2))) if len(diff) > 1 else 0.0
    times = float(peaks_s[0]) + np.cumsum(rr) / 1000.0
    uniform = np.arange(times[0], times[-1], 1.0 / fs_interp)
    rr_uniform = np.interp(uniform, times, rr)
    freqs, psd = sps.welch(rr_uniform - np.mean(rr_uniform), fs=fs_interp, nperseg=min(256, len(rr_uniform)))
    lf_power = _band_power(freqs, psd, *lf)
    hf_power = _band_power(freqs, psd, *hf)
    total = _band_power(freqs, psd, 0.003, 0.4)
    return {
        "mean_nn_ms": mean_nn,
        "mean_hr_bpm": float(60000.0 / (mean_nn + 1e-12)),
        "sdnn_ms": sdnn,
        "rmssd_ms": rmssd,
        "pnn50": pnn50,
        "sd1_ms": sd1,
        "sd2_ms": sd2,
        "sd1_sd2_ratio": float(sd1 / (sd2 + 1e-12)),
        "lf_power_ms2": lf_power,
        "hf_power_ms2": hf_power,
        "lf_hf_ratio": float(lf_power / (hf_power + 1e-12)),
        "total_power_ms2": total,
    }


def _nearest_match(fraction_a: np.ndarray, fraction_b: np.ndarray, tolerance_samples: float) -> tuple[float, float, float]:
    """Return coverage of a, coverage of b, and F1 at a nearest-neighbour tolerance."""
    if len(fraction_a) == 0 or len(fraction_b) == 0:
        return 0.0, 0.0, 0.0
    distances = np.abs(fraction_a[:, None] - fraction_b[None, :])
    matched_a = float(np.mean(np.min(distances, axis=1) <= tolerance_samples))
    matched_b = float(np.mean(np.min(distances, axis=0) <= tolerance_samples))
    if matched_a + matched_b == 0:
        return matched_a, matched_b, 0.0
    precision = matched_a
    recall = matched_b
    f1 = 2.0 * precision * recall / (precision + recall)
    return matched_a, matched_b, f1


def _parameters(manifest: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for step in manifest.get("plan", {}).get("steps", []):
        if step.get("capability") == "feature.hrv":
            params = dict(step.get("params", {}))
    return params


def verify(root: Path, rec: Recorder, descriptor: dict[str, Any], expected: dict[str, Any]) -> None:
    files = descriptor["files"]
    required = [files[key] for key in ("header", "signal", "annotations", "features", "results", "manifest")]
    missing = [relative for relative in required if not (root / relative).exists()]
    if missing:
        rec.missing(
            "L2-HRV-EVIDENCE",
            2,
            "mitdb",
            "MIT-BIH annotations and saved HRV evidence are available",
            expected=required,
            actual={"missing": missing},
        )
        return
    try:
        annotations = parse_mit_bih_annotations((root / files["annotations"]).read_bytes())
        features = read_json(root / files["features"]).get("summary", {})
        results = read_json(root / files["results"])
        manifest = read_json(root / files["manifest"])
    except (OSError, ValueError, KeyError) as exc:
        rec.failed(
            "L2-HRV-LOAD",
            2,
            "mitdb",
            "MIT-BIH annotations and HRV artifacts can be decoded",
            expected="ATR plus HRV features",
            actual=None,
            message=str(exc),
        )
        return

    metadata = features.get("metadata", {})
    rr_saved = np.asarray(metadata.get("rr_ms", []), dtype=float)
    peaks_saved_s = np.asarray(metadata.get("r_peaks_s", []), dtype=float)
    rr_original = np.asarray(metadata.get("rr_original_ms", []), dtype=float)
    if rr_saved.size < 5 or peaks_saved_s.size < 6:
        rec.failed(
            "L2-HRV-SHAPE",
            2,
            "mitdb",
            "MIT-BIH HRV artifact contains a usable RR series",
            expected={"n_rr": 2249, "n_peaks": 2250},
            actual={"n_rr": int(rr_saved.size), "n_peaks": int(peaks_saved_s.size)},
        )
        return

    beats = beat_samples(annotations)
    rr_reference = np.diff(beats) / float(descriptor["declared"]["sfreq_hz"]) * 1000.0
    code_counts: dict[str, int] = {}
    for _, code in annotations:
        code_counts[str(code)] = code_counts.get(str(code), 0) + 1
    annotation_payload = {
        "annotations": len(annotations),
        "beats": int(beats.size),
        "rr": int(rr_reference.size),
        "first_beat_sample": int(beats[0]) if beats.size else None,
        "last_beat_sample": int(beats[-1]) if beats.size else None,
        "code_counts": code_counts,
    }
    annotation_ok = (
        len(annotations) == expected["n_annotations"]
        and beats.size == expected["n_beat_annotations"]
        and rr_reference.size == expected["n_rr"]
        and int(beats[0]) == expected["first_beat_sample"]
        and int(beats[-1]) == expected["last_beat_sample"]
    )
    if annotation_ok:
        rec.passed(
            "L2-HRV-ANNOTATIONS",
            2,
            "mitdb",
            "MIT-BIH annotation stream decodes to the expected beat count",
            expected={
                "annotations": expected["n_annotations"],
                "beats": expected["n_beat_annotations"],
                "rr": expected["n_rr"],
                "first_beat_sample": expected["first_beat_sample"],
                "last_beat_sample": expected["last_beat_sample"],
            },
            actual=annotation_payload,
            evidence=[files["annotations"]],
        )
    else:
        rec.failed(
            "L2-HRV-ANNOTATIONS",
            2,
            "mitdb",
            "MIT-BIH annotation stream decodes to the expected beat count",
            expected={"annotations": expected["n_annotations"], "beats": expected["n_beat_annotations"], "rr": expected["n_rr"]},
            actual=annotation_payload,
            evidence=[files["annotations"]],
        )

    params = _parameters(manifest)
    param_expected = expected["parameters"]
    actual_params = dict(params)
    actual_params["correction"] = metadata.get("correction")
    param_ok = all(actual_params.get(key) == value for key, value in param_expected.items())
    if param_ok:
        rec.passed(
            "L2-HRV-PARAMETERS",
            2,
            "mitdb",
            "HRV parameters are aligned with the reference calculation",
            expected=param_expected,
            actual=actual_params,
            evidence=[files["manifest"]],
        )
    else:
        rec.failed(
            "L2-HRV-PARAMETERS",
            2,
            "mitdb",
            "HRV parameters are aligned with the reference calculation",
            expected=param_expected,
            actual=actual_params,
        )

    saved_metrics = hrv_metrics(rr_saved, peaks_saved_s)
    metric_errors = {
        key: abs(float(saved_metrics[key]) - float(expected["app_metrics"][key]))
        for key in expected["app_metrics"]
    }
    max_metric_error = max(metric_errors.values(), default=float("inf"))
    stats_values: dict[str, float] = {}
    for artifact_path in sorted((root / descriptor["evidence_dir"]).glob("artifacts/*_stats_describe_*.stats.json")):
        stats = read_json(artifact_path).get("summary", {})
        for row in stats.get("per_feature", []):
            stats_values[row["feature"]] = float(row["mean"])
    stats_errors = {
        key: abs(stats_values[key] - saved_metrics[key])
        for key in ("mean_nn_ms", "sdnn_ms", "rmssd_ms", "pnn50", "lf_hf_ratio")
        if key in stats_values
    }
    formula_ok = max_metric_error <= float(expected["tolerance"]["formula_abs"]) and all(
        error <= float(expected["tolerance"]["formula_abs"]) for error in stats_errors.values()
    )
    if formula_ok:
        rec.passed(
            "L2-HRV-FORMULAS",
            2,
            "mitdb",
            "HRV time- and frequency-domain formulas reproduce the saved metrics",
            expected={"metrics": 12, "max_abs_error": 0.0},
            actual={"max_abs_error": max_metric_error, "stats_errors": stats_errors, "metrics": saved_metrics},
            tolerance={"absolute": expected["tolerance"]["formula_abs"]},
            evidence=[files["features"]],
        )
    else:
        rec.failed(
            "L2-HRV-FORMULAS",
            2,
            "mitdb",
            "HRV time- and frequency-domain formulas reproduce the saved metrics",
            expected={"metrics": 12, "max_abs_error": 0.0},
            actual={"max_abs_error": max_metric_error, "stats_errors": stats_errors},
        )

    reference_corrected, reference_replaced = kubios_correct(rr_reference)
    reference_metrics = hrv_metrics(
        reference_corrected,
        beats[: len(reference_corrected) + 1].astype(float) / float(descriptor["declared"]["sfreq_hz"]),
    )
    reference_errors = {
        key: abs(float(reference_metrics[key]) - float(expected["reference_metrics"][key]))
        for key in expected["reference_metrics"]
    }
    reference_ok = max(reference_errors.values(), default=float("inf")) <= float(expected["tolerance"]["reference_formula_abs"])
    if reference_ok:
        rec.passed(
            "L2-HRV-REFERENCE-FORMULAS",
            2,
            "mitdb",
            "Annotation-derived reference HRV values are reproducible",
            expected={"replaced": expected["reference_replaced"], "max_abs_error": 0.0},
            actual={"replaced": reference_replaced, "max_abs_error": max(reference_errors.values()), "metrics": reference_metrics},
            tolerance={"absolute": expected["tolerance"]["reference_formula_abs"]},
            evidence=[files["annotations"]],
        )
    else:
        rec.failed(
            "L2-HRV-REFERENCE-FORMULAS",
            2,
            "mitdb",
            "Annotation-derived reference HRV values are reproducible",
            expected={"replaced": expected["reference_replaced"], "max_abs_error": 0.0},
            actual={"replaced": reference_replaced, "max_abs_error": max(reference_errors.values())},
        )

    tolerance_samples = float(expected["tolerance"]["annotation_tolerance_ms"]) / 1000.0 * float(descriptor["declared"]["sfreq_hz"])
    saved_samples = np.rint(peaks_saved_s * float(descriptor["declared"]["sfreq_hz"])).astype(int)
    matched_saved, matched_reference, f1 = _nearest_match(saved_samples, beats, tolerance_samples)
    source_ok = f1 >= float(expected["tolerance"]["annotation_f1_min"])
    source_payload = {
        "saved_peaks": int(saved_samples.size),
        "reference_beats": int(beats.size),
        "matched_saved_fraction": matched_saved,
        "matched_reference_fraction": matched_reference,
        "f1": f1,
        "tolerance_ms": expected["tolerance"]["annotation_tolerance_ms"],
        "first_saved_samples": saved_samples[:8].tolist(),
        "first_reference_samples": beats[:8].tolist(),
    }
    if source_ok:
        rec.passed(
            "L2-HRV-RR-SOURCE",
            2,
            "mitdb",
            "Saved R peaks reproduce the expert beat annotations",
            expected={"f1_min": expected["tolerance"]["annotation_f1_min"]},
            actual=source_payload,
            evidence=[files["annotations"], files["features"]],
        )
    else:
        rec.warn(
            "L2-HRV-RR-SOURCE",
            2,
            "mitdb",
            "Saved R peaks reproduce the expert beat annotations",
            severity="high",
            expected={"f1_min": expected["tolerance"]["annotation_f1_min"]},
            actual=source_payload,
            message="the downstream HRV metrics are not validated by the expert annotations; inspect the R-peak detector before scientific use",
            evidence=[files["annotations"], files["features"]],
        )

    metric_diffs: dict[str, dict[str, float]] = {}
    out_of_tolerance: list[str] = []
    for key in reference_metrics:
        difference = float(saved_metrics[key]) - float(reference_metrics[key])
        rel = relative_error(reference_metrics[key], saved_metrics[key])
        metric_diffs[key] = {"app": float(saved_metrics[key]), "reference": float(reference_metrics[key]), "difference": difference, "relative": rel}
        if abs(difference) > float(expected["tolerance"]["reference_abs"]) or rel > float(expected["tolerance"]["reference_rtol"]):
            out_of_tolerance.append(key)
    reference_diff_ok = not out_of_tolerance
    payload = {"metrics": metric_diffs, "outside_tolerance": out_of_tolerance, "reference_replaced": reference_replaced}
    if reference_diff_ok:
        rec.passed(
            "L2-HRV-REFERENCE-DIFF",
            2,
            "mitdb",
            "Saved HRV metrics agree with the annotation-derived reference",
            expected={"outside_tolerance": 0},
            actual=payload,
            tolerance={"relative": expected["tolerance"]["reference_rtol"], "absolute": expected["tolerance"]["reference_abs"]},
            evidence=[files["features"], files["annotations"]],
        )
    else:
        rec.warn(
            "L2-HRV-REFERENCE-DIFF",
            2,
            "mitdb",
            "Saved HRV metrics agree with the annotation-derived reference",
            severity="high",
            expected={"outside_tolerance": 0},
            actual=payload,
            tolerance={"relative": expected["tolerance"]["reference_rtol"], "absolute": expected["tolerance"]["reference_abs"]},
            message="saved HRV metrics differ materially from the expert-annotation reference; report the differences, do not treat them as interchangeable",
            evidence=[files["features"], files["annotations"]],
        )

    removed_metadata = int(metadata.get("ectopic_removed", 0))
    metadata_ok = (
        rr_original.size == rr_saved.size
        and removed_metadata == expected["saved_metadata"]["ectopic_removed"]
    )
    if metadata_ok:
        rec.warn(
            "L2-HRV-METADATA",
            2,
            "mitdb",
            "HRV metadata field semantics are clear",
            severity="medium",
            expected={"ectopic_removed": 0, "meaning": "intervals actually dropped"},
            actual={"ectopic_removed": removed_metadata, "rr_original": int(rr_original.size), "rr_corrected": int(rr_saved.size)},
            message="`ectopic_removed` is a local-median replacement count, not a count of dropped intervals; no RR interval was dropped",
            evidence=[files["features"]],
        )
    else:
        rec.passed(
            "L2-HRV-METADATA",
            2,
            "mitdb",
            "HRV metadata field semantics are clear",
            expected={"rr_original": int(rr_original.size), "ectopic_removed": expected["saved_metadata"]["ectopic_removed"]},
            actual={"rr_original": int(rr_original.size), "rr_corrected": int(rr_saved.size), "ectopic_removed": removed_metadata},
            evidence=[files["features"]],
        )
