"""Expose numerical outputs only. Never serialize a request, model or input metadata."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import json
import math

import numpy as np

from .contracts import FeatureSet, Signal, SpectralResult


_DROP = {
    "metadata", "request", "request_metadata", "subject_id", "sample_ids", "groups", "path",
    "source_path", "history", "model_path", "config", "y", "labels", "predictions",
}
_DETAILS = {
    "units", "duration_s", "window_times_s", "window_s", "overlap", "fatigue_slopes",
    "band_hz", "nperseg", "rr_ms", "rr_times_s", "r_peaks_s", "psd_freqs", "psd_power",
    "rr_original_ms", "ectopic_removed", "matrix_orientation", "times", "bands", "confidence_intervals",
    "integral_units", "channels", "metrics", "n_epochs", "correction", "lf", "hf",
}


def _public(item):
    if is_dataclass(item):
        result = {f.name: _public(getattr(item, f.name)) for f in fields(item)
                  if f.name not in _DROP and not (isinstance(item, Signal) and f.name == "events")}
        meta = getattr(item, "metadata", {})
        if isinstance(meta, dict):
            details = {k: _public(v) for k, v in meta.items() if k in _DETAILS}
            if details:
                result["details"] = details
        return result
    if isinstance(item, dict):
        return {str(k): _public(v) for k, v in item.items() if k not in _DROP}
    if isinstance(item, (list, tuple)):
        return [_public(v) for v in item]
    if isinstance(item, np.ndarray):
        if item.dtype.kind not in "iufbcUS":
            raise ValueError("不可导出对象数组")
        return item
    if isinstance(item, np.generic):
        return item.item()
    if item is None or isinstance(item, (str, bool, int, float, complex)):
        return item
    raise ValueError(f"不支持的结果类型 {type(item).__name__}")


def _feature_unit(name, amplitude, details):
    if name.endswith(("_frequency_hz", "_mdf", "_mnf", "_mf_hz")):
        return "Hz"
    if name.endswith("_iemg"):
        return details.get("integral_units", f"{amplitude}·s" if amplitude else None)
    if name.endswith(("_rms", "_mav", "_mean", "_std", "_ptp", "_peak_to_peak")):
        return amplitude
    for suffix, unit in (("_ms2", "ms²"), ("_ms", "ms"), ("_bpm", "bpm"), ("_ratio", "1"), ("_pct", "%")):
        if name.endswith(suffix):
            return unit
    return None


def extract(spec, item):
    if item is None or (isinstance(item, dict) and not item):
        raise ValueError(f"{spec['id']}: 所选结果为空")
    metric = spec.get("metric")
    info = getattr(item, "metadata", {})
    units = getattr(item, "units", None) or info.get("units")
    if isinstance(item, FeatureSet):
        if metric:
            key = {"mdf": "median_frequency_hz", "mnf": "mean_frequency_hz"}.get(metric, metric)
            if spec["capability"] == "feature.hrv":
                if key not in item.feature_names:
                    raise ValueError(f"{spec['id']}: 新数据不满足该心率指标的计算条件")
                values = item.X[:, [item.feature_names.index(key)]]
                if not np.isfinite(values).any():
                    raise ValueError(f"{spec['id']}: 没有有效的目标指标")
                return {"value": values, "units": _feature_unit(key, units, info)}
            expected = [f"{ch}_{key}" for ch in info["channels"]]
            index = [item.feature_names.index(name) for name in expected]
            values = item.X[:, index]
            if not index or not np.isfinite(values).any():
                raise ValueError(f"{spec['id']}: 没有有效的目标指标")
            return {"value": values, "ch_names": list(info["channels"]),
                    "units": _feature_unit(expected[0], units, info)}
        units = [_feature_unit(name, units, info) for name in item.feature_names]
    elif isinstance(item, SpectralResult):
        units = f"{units}²/Hz" if units else None
    elif isinstance(item, dict):
        units = item.get("units")
    return {"value": _public(item), "units": units}


def write_results(result, folder, pipeline):
    """Preserve array shapes, dtypes and missing points without pickling."""
    arrays = {}

    def encode(obj):
        if isinstance(obj, np.ndarray) or isinstance(obj, complex):
            key = f"array_{len(arrays):05d}"
            arrays[key] = np.asarray(obj)
            return {"npz": key, "shape": list(arrays[key].shape), "dtype": str(arrays[key].dtype)}
        if isinstance(obj, dict):
            return {k: encode(v) for k, v in obj.items()}
        if isinstance(obj, list):
            if len(obj) >= 512:
                try:
                    arr = np.asarray(obj)
                except (TypeError, ValueError):
                    arr = None
                if arr is not None and arr.dtype.kind in "iufbc":
                    return encode(arr)
            return [encode(v) for v in obj]
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        return obj

    doc = encode(result)
    if arrays:
        np.savez_compressed(folder / "arrays.npz", **arrays)
        doc["arrays_file"] = "arrays.npz"
    if pipeline.get("figures") or pipeline.get("report"):
        from .presentation import render
        render(folder, result, pipeline)
    (folder / "results.json").write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2),
                                         encoding="utf-8")
