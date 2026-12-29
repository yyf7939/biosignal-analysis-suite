"""Turn verified numerical outputs into observations without re-running analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd


_IDENTIFIERS = ("subject_id", "participant_id", "visit", "session_id", "task", "condition", "group")
_SLOPES = ("slope_hz_per_s", "intercept_hz", "r2", "first_hz", "last_hz")


def _names(values):
    if (not isinstance(values, list) or not values
            or any(not isinstance(v, str) or not v.strip() for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("历史通道或列名缺失、重复或无效")
    return values


def _column(frame, name, data):
    if name in frame:
        raise ValueError(f"历史数据与标识列重名 {name}")
    frame[name] = data


def _vector(run, values, n):
    if isinstance(values, dict):
        values = run.array(values)
    if (not isinstance(values, (list, np.ndarray)) or np.ndim(values) != 1 or len(values) != n
            or any(isinstance(item, (list, dict)) for item in values)):
        raise ValueError("历史列的长度或维度与观测不符")
    return values


def _features(run, fields, summary):
    names = _names(fields["feature_names"])
    data = run.array(fields["X"])
    if (data.ndim != 2 or not data.size or data.dtype.kind not in "iuf"
            or data.shape != (summary["n_samples"], summary["n_features"])
            or data.shape[1] != len(names) or summary["feature_names"] != names):
        raise ValueError("特征矩阵与历史列清单或样本数不符")
    frame = pd.DataFrame(data, columns=names)
    meta = fields["metadata"]
    units = {}
    amplitude = meta.get("units")
    for name in names:
        if name.endswith("_frequency_hz"):
            units[name] = "Hz"
        elif name.endswith(("_rms", "_mav", "_std", "_mean", "_peak_to_peak")) and amplitude:
            units[name] = amplitude
        elif name.endswith("_iemg") and meta.get("integral_units"):
            units[name] = meta["integral_units"]
        elif name.endswith("_ms"):
            units[name] = "ms"
        elif name.endswith("_bpm"):
            units[name] = "bpm"
    if fields.get("sample_ids"):
        _column(frame, "sample_id", _vector(run, fields["sample_ids"], len(frame)))
    for src, dst in (("window_times_s", "window_time_s"), ("start_times_s", "start_time_s"),
                     ("start_samples", "start_sample"), ("subject_ids", "subject_id"),
                     ("session_ids", "session_id")):
        if meta.get(src) is not None:
            _column(frame, dst, _vector(run, meta[src], len(frame)))
            if dst.endswith("_s"):
                units[dst] = "s"
    for src, dst in (("y", "label"), ("groups", "sample_group")):
        if fields.get(src) is not None:
            _column(frame, dst, _vector(run, fields[src], len(frame)))
    for name in ("window_s", "overlap"):
        if isinstance(meta.get(name), (int, float)):
            _column(frame, name, meta[name])
    if "window_s" in frame:
        units["window_s"] = "s"
    frame.attrs["units"] = units
    return frame


def _slopes(fields):
    meta = fields["metadata"]
    values = meta["fatigue_slopes"]
    rows = []
    for channel, slopes in values.items():
        if not channel or f"{channel}_median_frequency_hz" not in fields["feature_names"]:
            raise ValueError("疲劳斜率缺少对应的频率特征")
        row = {"channel": channel}
        for name in _SLOPES:
            value = slopes[name]
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError("疲劳斜率表含无效值")
            row[name] = value
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.attrs["units"] = {"slope_hz_per_s": "Hz/s", "intercept_hz": "Hz", "first_hz": "Hz",
                            "last_hz": "Hz", "r2": "1"}
    return frame


def _bands(run, fields, summary):
    channels = _names(fields["ch_names"])
    power = fields["band_power"]
    if (not power or set(power) != set(summary["band_power"])
            or len(channels) != summary["n_channels"]):
        raise ValueError("历史频带功率不可用或通道不符")
    frame = pd.DataFrame({"channel": channels})
    units = {}
    amplitude = fields["metadata"].get("units")
    for prefix, mapping in (("", power), ("relative_", fields["metadata"].get("relative_band_power", {}))):
        for band, raw in mapping.items():
            vec = _vector(run, raw, len(frame))
            if np.asarray(vec).dtype.kind not in "fiu":
                raise ValueError("历史频带功率类型无效")
            _column(frame, prefix + band, vec)
            if prefix or amplitude:
                units[prefix + band] = "1" if prefix else f"{amplitude}²"
    frame.attrs["units"] = units
    return frame


def _optical_table(value, index):
    if type(index) is not int or index < 0 or value.get("unmet"):
        raise ValueError("光学表索引无效或结果未完整交付")
    if "tables" in value:
        table = value["tables"][index]
        names = _names(table["columns"])
        rows = table["rows"]
        if any(not isinstance(row, list) or len(row) != len(names) for row in rows):
            raise ValueError("光学表列数不匹配")
        frame = pd.DataFrame(rows, columns=names)
    elif index == 0 and "stats" in value:
        columns = ("name", "kind", "units", "valid_seconds", "valid_fraction",
                   "mean", "std", "median", "iqr", "peak_to_peak")
        frame = pd.DataFrame([{k: item[k] for k in columns} for item in value["stats"]])
        frame = frame.rename(columns={"name": "channel"})
    else:
        raise ValueError("指定的历史光学结果没有可用表格")
    if any(isinstance(item, (list, dict)) for row in frame.itertuples(index=False) for item in row):
        raise ValueError("光学表包含非标量字段")
    return frame


def _identifiers(run, step, frame, meta):
    origins = run.origins[step]
    if len(origins) != 1:
        # Aggregate/cohort rows may not identify any single participant.
        return
    sid = next(iter(origins))
    matches = [s for s in run.state["request"]["signals"] if s["signal_id"] == sid]
    if len(matches) > 1 or (meta.get("signal_id") and meta["signal_id"] != sid):
        raise ValueError("历史信号标识冲突")
    _column(frame, "signal_id", sid)
    original = matches[0].get("metadata", {}) if matches else {}
    for key in _IDENTIFIERS:
        candidates = [m[key] for m in (original, meta)
                      if isinstance(m.get(key), (str, int, float)) and str(m[key]).strip()]
        if not candidates:
            continue
        value = candidates[0]
        if (any(str(c) != str(value) for c in candidates)
                or (key in frame and not frame[key].astype(str).eq(str(value)).all())):
            raise ValueError(f"历史标识 {key} 在不同来源中不一致")
        if key not in frame:
            _column(frame, key, value)


def extract(run, step, port, view, spec):
    value, summary = run.output(step, port)
    kind = value.get("__dataclass__")
    capability = run.steps[step]["capability"]
    if kind == "FeatureSet" and view in {"features", "slopes"}:
        fields = value["fields"]
        frame = _features(run, fields, summary)
        meta = fields["metadata"]
        if view == "slopes":
            if capability != "feature.emg_fatigue" or len(frame) < 2:
                raise ValueError("斜率表需要至少两个时间窗的肌电疲劳结果")
            frame = _slopes(fields)
    elif kind == "SpectralResult" and view == "bands":
        fields = value["fields"]
        meta = fields["metadata"]
        frame = _bands(run, fields, summary)
    elif kind is None and view == "table" and (capability == "feature.fnirs_basic" or capability.startswith("fnirs.")):
        meta = {}
        frame = _optical_table(value, spec.get("table_index", 0))
    else:
        raise ValueError("历史端口与所选视图不匹配，仅支持真实特征、疲劳斜率、频带功率和光学表格")
    if spec.get("channel") is not None:
        if "channel" not in frame or not isinstance(spec["channel"], str):
            raise ValueError("只能按已有 channel 列精确筛选")
        frame = frame.loc[frame["channel"].eq(spec["channel"])].reset_index(drop=True)
    if frame.empty:
        raise ValueError("所选历史结果没有观测")
    _identifiers(run, step, frame, meta)
    return frame
