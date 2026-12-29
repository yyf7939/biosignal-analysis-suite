"""Explicit paired-spectral description for multi-condition EEG requests.

Pairing is driven only by request metadata (``subject_id`` + ``task``), never
by file order or filename.  This module deliberately performs descriptive
aggregation only; inferential tests are out of scope.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .selection import electrical_goal, goal_parts, mentions
from .contracts import AnalysisRequest, SpectralResult

BACKGROUND = "background"
ARITHMETIC = "arithmetic"
AUX_CHANNELS = {"A2-A1", "A1-A2"}


def _request_meta(request: AnalysisRequest) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for record in request.signals:
        meta = record.metadata or {}
        raw_subject = meta.get("subject_id")
        raw_task = meta.get("task")
        subject = "" if raw_subject is None else str(raw_subject).strip()
        task = "" if raw_task is None else str(raw_task).strip().lower()
        modality = str(record.modality_hint or meta.get("modality") or "").strip().upper()
        out[record.signal_id] = {"subject_id": subject, "task": task, "modality": modality}
    return out


def _clean(values: Any) -> np.ndarray:
    return np.nan_to_num(np.asarray(values, dtype=float), nan=np.nan, posinf=np.nan, neginf=np.nan)


def _band_mean(spectral: SpectralResult, band: str) -> tuple[float, list[str]]:
    ch_names = list(spectral.ch_names)
    values = np.asarray(spectral.band_power.get(band, []), dtype=float)
    if values.size == 0:
        return float("nan"), []
    if values.size != len(ch_names):
        return float("nan"), []
    n = len(ch_names)
    ch_names, values = ch_names[:n], values[:n]
    mask = np.asarray([name.upper() not in AUX_CHANNELS for name in ch_names], dtype=bool)
    used = [name for name, keep in zip(ch_names, mask) if keep]
    if not used:
        return float("nan"), []
    selected = values[mask]
    if not np.all(np.isfinite(selected)):
        return float("nan"), used
    return float(np.nanmean(values[mask])), used


def _is_paired_request(request: AnalysisRequest, tasks: set[str]) -> bool:
    """Paired intent is explicit; do not silently infer from an empty task set."""
    target_tasks = {BACKGROUND, ARITHMETIC} & tasks
    has_labeled_eeg = any(
        str((record.modality_hint or (record.metadata or {}).get("modality") or "")).strip().upper() == "EEG"
        and str((record.metadata or {}).get("task", "")).strip().lower() in {BACKGROUND, ARITHMETIC}
        for record in request.signals
    )
    if not target_tasks or not has_labeled_eeg:
        return False
    meta = request.metadata or {}
    goal, excluded = goal_parts(electrical_goal(request.goal))
    if "配对" in excluded or mentions(excluded, "paired"):
        return False
    if "paired_analysis" in meta:
        return bool(meta["paired_analysis"])
    cfg = meta.get("eeg_optional") or {}
    if isinstance(cfg, dict):
        max_t = cfg.get("max_t") or cfg.get("max-t")
        if isinstance(max_t, dict) and max_t.get("contrast"):
            return True
    return "配对" in goal or (mentions(goal, "paired") and len(target_tasks) == 2) or (
        ("心算" in goal and "背景" in goal or "arithmetic" in goal and "background" in goal)
        and any(word in goal for word in ("比较", "对比", "差异", "compare", "contrast", "difference"))
    )


def is_paired_request(request: AnalysisRequest) -> bool:
    """Public, side-effect-free predicate used by planning and reporting."""
    meta = _request_meta(request)
    tasks = {m["task"] for m in meta.values() if m["task"]}
    return _is_paired_request(request, tasks)


def paired_spectral(request: AnalysisRequest, bundle: dict[str, Any]) -> dict[str, Any] | None:
    """Return paired description or ``None`` when the request is not paired."""
    meta = _request_meta(request)
    tasks = {m["task"] for m in meta.values() if m["task"]}
    if not _is_paired_request(request, tasks):
        return None

    spectra: dict[str, SpectralResult] = {}
    for value in bundle.values():
        if not isinstance(value, SpectralResult):
            continue
        raw_signal_id = (value.metadata or {}).get("signal_id")
        signal_id = "" if raw_signal_id is None else str(raw_signal_id).strip()
        if signal_id:
            spectra.setdefault(signal_id, value)

    records: dict[str, dict[str, list[str]]] = {}
    missing: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    invalid: list[dict[str, str]] = []
    expected_subjects: set[str] = set()
    for signal_id, m in sorted(meta.items()):
        subject, task, modality = m["subject_id"], m["task"], m["modality"]
        if task not in {BACKGROUND, ARITHMETIC} or modality != "EEG":
            continue
        if not subject:
            invalid.append({"signal_id": signal_id, "reason": "missing subject_id"})
            continue
        expected_subjects.add(subject)
        bucket = records.setdefault(subject, {BACKGROUND: [], ARITHMETIC: []})
        if signal_id not in spectra:
            missing.append({"signal_id": signal_id, "subject_id": subject, "task": task, "reason": "no spectral artifact"})
            continue
        bucket[task].append(signal_id)
    for subject, buckets in records.items():
        for task in (BACKGROUND, ARITHMETIC):
            ids = buckets.get(task, [])
            if len(ids) == 1:
                continue
            if len(ids) > 1:
                duplicates.append({"subject_id": subject, "task": task, "signal_ids": sorted(ids)})
            else:
                missing.append({"subject_id": subject, "task": task, "reason": "condition absent"})

    bands: list[str] = []
    units: set[str] = set()
    target_spectra: list[SpectralResult] = []
    for signal_id, m in meta.items():
        if m["task"] in {BACKGROUND, ARITHMETIC} and m["modality"] == "EEG" and signal_id in spectra:
            target_spectra.append(spectra[signal_id])
    for sig_id in spectra:
        if sig_id not in {sid for sid, m in meta.items() if m["task"] in {BACKGROUND, ARITHMETIC} and m["modality"] == "EEG"}:
            continue
        units.add(str((spectra[sig_id].metadata or {}).get("units", "")).strip())
        for band in spectra[sig_id].band_power:
            if band not in bands:
                bands.append(band)
    if not bands:
        invalid.append({"reason": "all spectral artifacts have empty band_power"})
    nonempty_units = sorted(u for u in units if u)
    missing_units = any(
        not str((s.metadata or {}).get("units", "")).strip() for s in target_spectra
    )
    unit = f"{nonempty_units[0]}^2" if len(nonempty_units) == 1 and not missing_units else "mixed" if len(nonempty_units) > 1 else "unknown"
    unit_status = "ok" if len(nonempty_units) == 1 and not missing_units else "mixed" if len(nonempty_units) > 1 else "missing"
    if unit_status != "ok":
        invalid.append({"reason": f"unit comparison not possible: {nonempty_units or ['missing']}"})

    rows: list[dict[str, Any]] = []
    valid_pairs = 0
    for subject in sorted(records):
        b_ids = records[subject].get(BACKGROUND, [])
        a_ids = records[subject].get(ARITHMETIC, [])
        if len(b_ids) != 1 or len(a_ids) != 1:
            continue
        b_sig, a_sig = spectra[b_ids[0]], spectra[a_ids[0]]
        b_unit = str((b_sig.metadata or {}).get("units", "")).strip()
        a_unit = str((a_sig.metadata or {}).get("units", "")).strip()
        if b_unit != a_unit:
            invalid.append({"subject_id": subject, "reason": f"unit mismatch: {b_unit!r} vs {a_unit!r}"})
            continue
        if not bands:
            continue
        pair: dict[str, Any] = {
            "subject_id": subject,
            "background_signal_id": b_ids[0],
            "arithmetic_signal_id": a_ids[0],
            "bands": {},
        }
        ok = True
        for band in bands:
            b_val, b_ch = _band_mean(b_sig, band)
            a_val, a_ch = _band_mean(a_sig, band)
            if not np.isfinite(b_val) or not np.isfinite(a_val):
                ok = False
                pair["bands"][band] = {
                    "background": None,
                    "arithmetic": None,
                    "difference": None,
                    "reason": "empty/non-finite band power or invalid channel vector",
                }
                continue
            pair["bands"][band] = {
                "background": float(b_val),
                "arithmetic": float(a_val),
                "difference": float(a_val - b_val),
                "unit": f"{b_unit}^2",
                "background_channels": len(b_ch),
                "arithmetic_channels": len(a_ch),
            }
        if ok:
            valid_pairs += 1
            rows.append(pair)
        else:
            invalid.append({"subject_id": subject, "reason": "non-finite band power"})

    group: dict[str, Any] = {}
    group_status = "ok"
    if unit_status != "ok":
        group_status = "not_computed_mixed_or_missing_units"
    elif rows:
        for band in bands:
            diffs = [r["bands"][band]["difference"] for r in rows if r["bands"][band]["difference"] is not None]
            bvals = [r["bands"][band]["background"] for r in rows if r["bands"][band]["background"] is not None]
            avals = [r["bands"][band]["arithmetic"] for r in rows if r["bands"][band]["arithmetic"] is not None]
            group[band] = {
                "n_pairs": len(diffs),
                "unit": unit,
                "background_mean": float(np.mean(bvals)) if bvals else None,
                "background_sd": float(np.std(bvals, ddof=1)) if len(bvals) > 1 else None,
                "arithmetic_mean": float(np.mean(avals)) if avals else None,
                "arithmetic_sd": float(np.std(avals, ddof=1)) if len(avals) > 1 else None,
                "difference_mean": float(np.mean(diffs)) if diffs else None,
                "difference_sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None,
            }

    expected = len(expected_subjects)
    reasons: list[str] = []
    if missing:
        reasons.append(f"{len(missing)} missing condition/artifact record(s)")
    if duplicates:
        reasons.append(f"{len(duplicates)} duplicate subject/task record(s)")
    if invalid:
        reasons.append(f"{len(invalid)} invalid record(s)")
    if valid_pairs < expected:
        reasons.append(f"valid pairs {valid_pairs}/{expected}")
    if not bands:
        reasons.append("no usable band-power vectors")
    status = (
        "complete"
        if expected > 0 and valid_pairs == expected and bands and unit_status == "ok" and not (missing or duplicates or invalid)
        else "partial"
        if valid_pairs
        else "incomplete"
    )
    return {
        "status": status,
        "reasons": reasons,
        "expected_subjects": expected,
        "valid_pairs": valid_pairs,
        "unit": unit,
        "unit_source": "SpectralResult.metadata['units'] from the actual signal",
        "unit_status": unit_status,
        "group_status": group_status,
        "channel_aggregation": f"mean over EEG channels excluding {sorted(AUX_CHANNELS)}",
        "bands": bands,
        "pairs": rows,
        "group": group,
        "missing": missing,
        "duplicates": duplicates,
        "invalid": invalid,
    }
