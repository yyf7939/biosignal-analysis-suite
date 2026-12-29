"""Normalize new inputs to the fixed recording roles, with no planner or discovery."""
from __future__ import annotations

import csv
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from .contracts import Event, Signal, SignalRecord, checksum
from .ingest import _events_from_payload


_FIELDS = {"data", "path", "sfreq", "units", "ch_names", "events", "metadata", "signal_id", "modality"}


def _merge(record, name, value):
    """A manifest cannot silently override information in the input file."""
    original = getattr(record, name)
    if original is not None and original != value:
        raise ValueError(f"{record.signal_id}: {name} 与文件内信息不一致")
    setattr(record, name, value)


def _times(record, times, samples):
    t = np.asarray(times, dtype=float)
    if t.shape != (samples,) or t.size < 2 or not np.isfinite(t).all():
        raise ValueError("时间列必须与样本数一致且包含至少两个有限秒数")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("时间列必须严格递增")
    if record.sfreq is None:
        record.sfreq = 1.0 / float(np.median(dt))
    if not np.allclose(dt * record.sfreq, 1.0, rtol=1e-4, atol=1e-6):
        raise ValueError("时间间隔不均匀或与采样率不一致")


def _table(path, record):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
        names = [v.strip() for v in next(reader, [])]
        rows = []
        for line, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(names):
                raise ValueError(f"第 {line} 行列数与表头不一致")
            rows.append([float(x) if x.strip().lower() not in {"", "na", "n/a"} else np.nan for x in row])
    if not rows:
        raise ValueError("空数据表")
    data = np.asarray(rows).T
    times = [i for i, n in enumerate(names) if n.lower() in ("t", "time", "time_s", "timestamp")]
    if len(times) > 1:
        raise ValueError("存在多个时间列")
    if times:
        _times(record, data[times[0]], len(rows))
        data = np.delete(data, times[0], axis=0)
        names.pop(times[0])
    _merge(record, "ch_names", names)
    return data


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _npz(path, record):
    with np.load(path, allow_pickle=False) as payload:
        if len(set(payload.files)) != len(payload.files) or "data" not in payload.files:
            raise ValueError("NPZ 缺少 data 或成员名称重复")
        data = payload["data"]
        if "sfreq" in payload:
            _merge(record, "sfreq", float(payload["sfreq"].item()))
        if "units" in payload:
            _merge(record, "units", _text(payload["units"].item()))
        if "ch_names" in payload:
            _merge(record, "ch_names", [_text(s) for s in payload["ch_names"].ravel()])
        if "time" in payload:
            _times(record, payload["time"], data.shape[-1])
        if "events" in payload:
            events = _events_from_payload(payload["events"], source=path)
            if events and record.events and record.events != events:
                raise ValueError("事件与清单不一致")
            record.events = events or record.events
        if {"event_onsets", "event_labels", "event_durations"} & set(payload.files):
            if "event_onsets" not in payload:
                raise ValueError("NPZ 缺少 event_onsets")
            events = [Event(float(t), _text(label), float(d)) for t, label, d in zip(
                payload["event_onsets"].ravel(),
                payload["event_labels"].ravel() if "event_labels" in payload else [""] * payload["event_onsets"].size,
                payload["event_durations"].ravel() if "event_durations" in payload else [0.] * payload["event_onsets"].size,
                strict=True)]
            if record.events and record.events != events:
                raise ValueError("事件来源不一致")
            record.events = events
    return data


def _read(record, data):
    optical = record.modality_hint == "FNIRS"
    if record.path:
        path = Path(record.path)
        suffix = path.suffix.lower()
        if optical and suffix != ".npy":
            from .fnirs_io import load_fnirs_npz, load_optical_file

            if suffix == ".npz":
                with np.load(path, allow_pickle=False) as payload:
                    return load_fnirs_npz(payload, path, record)
            loaded = load_optical_file(path, record)
            if loaded is None:
                raise ValueError("不支持该光学文件格式")
            return loaded
        if suffix == ".npy":
            data = np.load(path, allow_pickle=False)
        elif suffix == ".npz":
            data = _npz(path, record)
        elif suffix in {".csv", ".tsv"}:
            data = _table(path, record)
        else:
            raise ValueError(f"不支持输入文件类型 {suffix}")
    data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.dtype.kind not in "iuf" or data.ndim != 2 or not data.size:
        raise ValueError("需要非空的实数信号数组，形状为通道 × 采样点")
    if not record.ch_names or record.sfreq is None or not record.units:
        raise ValueError("需要指定 ch_names、sfreq 和 units")
    signal = Signal(data.copy(), record.sfreq, list(record.ch_names), record.units,
                    record.modality_hint, record.signal_id, list(record.events),
                    {"request_metadata": record.metadata})
    if optical:
        from .fnirs_io import normalize_fnirs_signal

        return normalize_fnirs_signal(signal, record)
    return signal, []


def _check(source, record, signal):
    sid = source["signal_id"]
    if signal.signal_id != sid or signal.modality != source["modality"]:
        raise ValueError(f"{sid}: 输入记录与固定角色不匹配")
    if signal.ch_names != source["ch_names"] or (record.ch_names and record.ch_names != signal.ch_names):
        raise ValueError(f"{sid}: 通道名称或顺序与固定流程不匹配")
    if not math.isclose(signal.sfreq, source["sfreq"], rel_tol=1e-8) or signal.units != source["units"]:
        raise ValueError(f"{sid}: 采样率或单位不匹配")
    if str(record.metadata.get("task") or "").strip().lower() != str(source.get("task") or "").strip().lower():
        raise ValueError(f"{sid}: task 不匹配")
    for name in source.get("metadata_required", ()):
        item = record.metadata
        for field in name.split("."):
            item = item.get(field) if isinstance(item, dict) else None
        if item is None or (isinstance(item, str) and not item.strip()):
            raise ValueError(f"{sid}: 缺少 metadata.{name}")
    if "event_labels_sha256" in source:
        labels = sorted({event.label for event in signal.events})
        if source["event_labels_sha256"] != checksum(labels):
            raise ValueError(f"{sid}: 事件标签与固定流程不匹配")
    for event in signal.events:
        if (not math.isfinite(event.onset) or not math.isfinite(event.duration)
                or event.onset < 0 or event.duration < 0 or event.onset >= signal.duration_s
                or event.onset + event.duration > signal.duration_s + 1e-9):
            raise ValueError(f"{sid}: 事件时序无效或越界")
    if source.get("fnirs"):
        cfg = signal.metadata["fnirs"]
        digest = checksum({k: v for k, v in cfg.items() if k != "time_origin_s"})
        if cfg["kind"] != source["fnirs"]["kind"] or digest != source["fnirs"]["acquisition_sha256"]:
            raise ValueError(f"{sid}: fNIRS 层级、通道信息、光程或处理史不匹配")


def prepare(records, sources, base):
    if not isinstance(records, (tuple, list)) or len(records) != len(sources) or not records:
        raise ValueError(f"需要按流程顺序指定 {len(sources)} 条输入记录")
    signals, request_records, warnings = {}, [], []
    for source, row in zip(sources, records):
        sid, modality = source["signal_id"], source["modality"]
        if not isinstance(row, dict) or row.keys() - _FIELDS or ("path" in row) == ("data" in row):
            raise ValueError(f"{sid}: 每条输入须指定且仅指定 data 或 path，禁止额外配置字段")
        if row.get("signal_id", sid) != sid or row.get("modality", modality) != modality:
            raise ValueError(f"{sid}: signal_id 或 modality 与指定顺序不一致")
        if "path" in row and (not isinstance(row["path"], (str, Path)) or not str(row["path"]).strip()):
            raise ValueError(f"{sid}: path 无效")
        meta = deepcopy(row.get("metadata", {}))
        if not isinstance(meta, dict) or "fnirs_event_labels" in meta:
            raise ValueError(f"{sid}: metadata 必须为对象，不允许覆盖事件标签")
        names, rate, units = (row.get(k) for k in ("ch_names", "sfreq", "units"))
        if names is not None and (not isinstance(names, list) or not all(isinstance(n, str) and n for n in names)):
            raise ValueError(f"{sid}: ch_names 必须是通道名数组")
        if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float))
                                 or not math.isfinite(rate) or rate <= 0):
            raise ValueError(f"{sid}: sfreq 应为有限正数")
        if units is not None and (not isinstance(units, str) or not units.strip()):
            raise ValueError(f"{sid}: units 必须为非空字符串")
        events = row.get("events", [])
        if not isinstance(events, list) or any(isinstance(e, dict) and "onset" not in e for e in events):
            raise ValueError(f"{sid}: events 须为给出 onset 的记录列表")
        record = SignalRecord(sid, str(base / row["path"]) if "path" in row else "", modality,
                              names, rate, units, _events_from_payload(deepcopy(events)), meta)
        signal, notes = _read(record, row.get("data"))
        _check(source, record, signal)
        signals["source:" + sid] = signal
        request_records.append(record)
        warnings.extend(notes)
    return signals, request_records, warnings
