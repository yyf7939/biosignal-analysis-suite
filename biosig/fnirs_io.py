"""Readers for one continuous-wave fNIRS measurement layer per Signal.

Keep the measurement list aligned with the data rows. Never infer optical
units, wavelengths, or pathlengths from a filename or column label.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .contracts import Event, Signal, SignalRecord, checksum
from .ingest import IngestError, _events_from_payload, _scalar_str, _string_list

_HINTS = {"fnirs", "fnir", "功能性近红外", "功能近红外", "功能性近红外光谱"}
_KINDS = {"intensity": "intensity", "raw_intensity": "intensity", "cw": "intensity",
          "od": "od", "dod": "od", "optical_density": "od",
          "hb": "hb", "haemoglobin": "hb", "hemoglobin": "hb", "unknown": "unknown"}
_CHROM = {"hbo": "HbO", "hbo2": "HbO", "hbr": "HbR", "hhb": "HbR", "hbt": "HbT"}
_LENGTH = {"mm": 1., "cm": 10., "m": 1000.}
_TIME = {"s": 1., "sec": 1., "ms": 1e-3, "us": 1e-6}
_UNKNOWN_UNITS = {"", "unknown", "n/a", "na"}
_HB_SCALE = {"M": 1e6, "mol/L": 1e6, "mM": 1e3, "mmol/L": 1e3, "uM": 1.,
             "umol/L": 1., "nM": 1e-3, "nmol/L": 1e-3}


def is_fnirs_record(record: SignalRecord) -> bool:
    return ("fnirs" in record.metadata
            or (record.modality_hint or "").strip().lower() in _HINTS)


def _number(value, key, positive=False):
    if isinstance(value, (bool, np.bool_)):
        raise IngestError(f"fNIRS {key} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IngestError(f"invalid fNIRS {key}") from exc
    if not np.isfinite(number) or (positive and number <= 0):
        raise IngestError(f"fNIRS {key} must be finite" + (" and positive" if positive else ""))
    return number


def _combine(dest, key, value):
    if value is None:
        return
    if key in dest and dest[key] != value:
        if type(value) in (int, float) and type(dest[key]) in (int, float) and np.isclose(
            value, dest[key], rtol=1e-6, atol=1e-9
        ):
            return
        raise IngestError(f"conflicting fNIRS {key}: {dest[key]!r} vs {value!r}")
    dest[key] = value


def _unit(value):
    u = str(value or "").replace("μ", "u").replace("µ", "u").replace(" ", "").strip()
    if u.lower() in _UNKNOWN_UNITS:
        return None
    if u.lower() in {"a.u.", "a.u", "au", "arb", "arbitrary", "arbitraryunits"}:
        return "a.u."
    if u.lower() in {"od", "dod", "δod", "opticaldensity"}:
        return "OD"
    return u.replace("*", "·")


def _channel(raw):
    if not isinstance(raw, dict):
        raise IngestError("fNIRS channels must contain objects")
    result = {}
    for key in ("source", "detector", "reference"):
        value = raw.get(key)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
                raise IngestError(f"invalid fNIRS {key}")
            result[key] = str(value).strip()
    for key in ("wavelength_nm", "distance_mm", "dpf", "pathlength_mm", "saturation"):
        if raw.get(key) is not None:
            result[key] = _number(raw[key], key, True)
    if raw.get("chromophore") is not None:
        name = str(raw["chromophore"]).lower().removeprefix("δ")
        if name not in _CHROM:
            raise IngestError("fNIRS chromophore must be HbO, HbR or HbT")
        result["chromophore"] = _CHROM[name]
    if raw.get("short") is not None:
        if not isinstance(raw["short"], bool):
            raise IngestError("fNIRS short must be a boolean")
        result["short"] = raw["short"]
    for key in ("source_position_mm", "detector_position_mm", "position_mm", "position_2d_mm"):
        if raw.get(key) is None:
            continue
        xyz = raw[key]
        if not isinstance(xyz, (list, tuple, np.ndarray)) or len(xyz) != (2 if key == "position_2d_mm" else 3):
            raise IngestError(f"invalid fNIRS {key}")
        result[key] = [_number(x, key) for x in xyz]
    return result


def _ordered_channels(rows, names):
    if not isinstance(rows, list) or len(rows) != len(names) or not all(isinstance(r, dict) for r in rows):
        raise IngestError("fNIRS channels must have one entry per data column")
    if not any("name" in row for row in rows):
        return rows
    index = {str(row.get("name", "")): row for row in rows}
    if set(index) != set(names):
        raise IngestError("fNIRS channel names do not match the data")
    return [index[n] for n in names]


def _merge_metadata(names, *sources):
    """Merge only compatible declarations from the file, sidecar and request."""
    fields = {}
    channels = [{"name": name} for name in names]
    for raw in sources:
        if not isinstance(raw, dict):
            raise IngestError("fNIRS metadata must be a JSON object")
        if raw.get("kind") is not None:
            kind = _KINDS.get(str(raw["kind"]).lower())
            if kind is None:
                raise IngestError("fNIRS kind must be intensity, od, hb or unknown")
            if kind != "unknown":
                _combine(fields, "kind", kind)
        for key in ("dpf", "saturation", "sfreq"):
            if raw.get(key) is not None:
                _combine(fields, key, _number(raw[key], key, True))
        if raw.get("log_base") is not None:
            base = str(raw["log_base"]).lower()
            if base not in ("10", "e"):
                raise IngestError("fNIRS log_base must be '10' or 'e'")
            _combine(fields, "log_base", base)
        if "history" in raw and not isinstance(raw["history"], list):
            raise IngestError("fNIRS history must be a list")
        for key in ("history", "reference", "time_origin_s"):
            if raw.get(key) is not None:
                _combine(fields, key, raw[key])
        _combine(fields, "units", _unit(raw.get("units")))
        if raw.get("channels") is not None:
            for out, row in zip(channels, _ordered_channels(raw["channels"], names)):
                for key, value in _channel(row).items():
                    _combine(out, key, value)
                _combine(fields, "units", _unit(row.get("units")))
    fields.setdefault("kind", "unknown")
    fields.setdefault("history", [])
    fields["channels"] = channels
    seen, pairs = set(), {}
    for c in channels:
        wave, chrom = c.get("wavelength_nm"), c.get("chromophore")
        if ((wave and chrom) or (wave and fields["kind"] == "hb")
                or (chrom and fields["kind"] in ("od", "intensity"))):
            raise IngestError("fNIRS mixed or conflicting optical measurement layers")
        if "source_position_mm" in c and "detector_position_mm" in c:
            a, b = (np.asarray(c[k]) for k in ("source_position_mm", "detector_position_mm"))
            c.setdefault("position_mm", ((a + b) / 2).tolist())
            distance = float(np.linalg.norm(a - b))
            if distance > 0:
                _combine(c, "distance_mm", distance)
        if c.get("source") and c.get("detector"):
            pair = (c["source"], c["detector"])
            info = pairs.setdefault(pair, {})
            for key in ("distance_mm", "short", "position_mm", "source_position_mm",
                        "detector_position_mm", "position_2d_mm"):
                _combine(info, key, c.get(key))
            if wave or chrom:
                identifier = (pair, wave or chrom)
                if identifier in seen:
                    raise IngestError("duplicate fNIRS source-detector measurement")
                seen.add(identifier)
    for c in channels:
        c.update(pairs.get((c.get("source"), c.get("detector")), {}))
    return fields


def _resolve_events(*sources):
    result = []
    for events in sources:
        if events is None:
            continue
        if isinstance(events, list) and any(isinstance(e, dict) and "onset" not in e for e in events):
            raise IngestError("fNIRS event requires onset in seconds")
        current = []
        for event in _events_from_payload(events):
            duration = _number(event.duration, "event duration")
            if duration < 0:
                raise IngestError("fNIRS event duration must be nonnegative")
            current.append(replace(event, onset=_number(event.onset, "event onset"),
                                   duration=duration, label=str(event.label)))
        if result and current and result != current:
            raise IngestError("conflicting fNIRS event sources")
        if current:
            result = current
    return result


def normalize_fnirs_signal(signal: Signal, record: SignalRecord | None = None) -> tuple[Signal, list[str]]:
    """Validate a file or an in-memory Signal; leave caller-owned data unchanged."""
    if not signal.n_channels or not signal.n_samples or len(set(signal.ch_names)) != signal.n_channels:
        raise IngestError("fNIRS needs nonempty data and unique channel names")
    if any(not isinstance(n, str) or not n.strip() for n in signal.ch_names):
        raise IngestError("fNIRS channel names must be nonempty strings")
    if signal.modality not in {"FNIRS", "UNKNOWN"}:
        raise IngestError("fNIRS metadata conflicts with signal modality")
    if record and (record.modality_hint or "").strip().lower() not in _HINTS | {"", "unknown"}:
        raise IngestError("fNIRS metadata conflicts with requested modality")
    source = signal.metadata.get("fnirs", {})
    supplied = record.metadata.get("fnirs", {}) if record else {}
    # The Signal constructor's default uV is not an optical unit.
    spec = _merge_metadata(
        signal.ch_names, source, supplied,
        {"units": signal.units if signal.units != "uV" else None, "sfreq": signal.sfreq},
        {"units": record.units, "sfreq": record.sfreq} if record else {},
    )
    events = _resolve_events(signal.events, source.get("events"), supplied.get("events"),
                             record.events if record else [])
    mapping = record.metadata.get("fnirs_event_labels") if record else None
    if mapping is not None:
        labels = mapping.get("labels") if isinstance(mapping, dict) else None
        if (not isinstance(labels, list) or len(labels) != len(events)
                or any(not isinstance(v, str) or not v.strip() for v in labels)
                or mapping.get("source") != checksum(events)):
            raise IngestError("fNIRS event mapping does not match this recording")
        events = sorted((replace(e, label=label) for e, label in zip(events, labels)),
                        key=lambda e: e.onset)
    warnings = []
    outside = sum(e.onset < 0 or e.onset >= signal.duration_s or
                  e.onset + e.duration > signal.duration_s + 1e-9 for e in events)
    if outside:
        warnings.append(f"{signal.signal_id}: {outside} fNIRS events outside recording bounds")
    units = spec.pop("units", "unknown")
    spec.pop("sfreq", None)
    kind = spec["kind"]
    scale = 1.
    if units == "unknown" or kind == "unknown":
        warnings.append(f"{signal.signal_id}: unknown fNIRS measurement kind or units; QC only")
    elif kind == "hb":
        if units in _HB_SCALE:
            scale, units = _HB_SCALE[units], "uM"
        elif units not in {"uM·mm", "uM·cm"}:
            raise IngestError(f"invalid fNIRS haemoglobin units {units!r}")
    elif kind == "od":
        if units not in {"OD", "1", "dimensionless"}:
            raise IngestError(f"invalid fNIRS optical density units {units!r}")
        units = "OD"
    elif units in _HB_SCALE or units in {"OD", "uM·mm", "uM·cm", "uV"}:
        raise IngestError(f"invalid fNIRS intensity units {units!r}")
    if scale != 1.:
        spec["history"] = [*spec["history"], {"operation": "unit_conversion", "factor_to_uM": scale}]
        if "saturation" in spec:
            spec["saturation"] *= scale
    meta = dict(signal.metadata, fnirs=spec, modality_hint="FNIRS")
    if record:
        meta.update(source_path=str(record.path), request_metadata=record.metadata)
    result = replace(signal, data=signal.data * scale if scale != 1. else signal.data,
                     units=units, modality="FNIRS", metadata=meta, events=events)
    return result, warnings


def _fnirs_dict(doc):
    if not isinstance(doc, dict):
        raise IngestError("fNIRS metadata must be a JSON object")
    if "fnirs" not in doc:
        return doc
    if not isinstance(doc["fnirs"], dict):
        raise IngestError("fnirs must be a JSON object")
    result = dict(doc["fnirs"])
    for key in ("units", "sfreq", "events", "kind", "channels", "time_unit", "ch_names"):
        _combine(result, key, doc.get(key))
    return result


def _time_axis(times, count, time_unit, *, compact=False):
    factor = _TIME.get(str(time_unit).lower())
    if factor is None:
        raise IngestError("fNIRS time unit must be s, ms or us")
    t = np.asarray(times, dtype=float) * factor
    if t.ndim != 1 or not np.isfinite(t).all() or not len(t):
        raise IngestError("invalid fNIRS time vector")
    if compact and len(t) == 2 and count > 2:
        dt = t[1]
    elif len(t) == count:
        if count == 1:
            return float(t[0]), None
        diff = np.diff(t)
        dt = np.median(diff)
        if not np.allclose(diff, dt, rtol=1e-4, atol=1e-9) or np.any(diff <= 0):
            raise IngestError("fNIRS time must increase uniformly; resample explicitly before loading")
    else:
        raise IngestError("fNIRS time length does not match data")
    return float(t[0]), float(f'{1. / _number(dt, "time spacing", True):.12g}')


def _make_signal(path, record, data, names, spec, *, times=None, events=None, extra=None):
    supplied = record.metadata.get("fnirs", {})
    if not isinstance(supplied, dict):
        raise IngestError("record.metadata.fnirs must be an object")
    metadata = {"format": path.suffix[1:].lower(), "source": str(path), **(extra or {})}
    if times is not None:
        unit = spec.get("time_unit", supplied.get("time_unit", "s"))
        if "time_unit" in supplied and unit != supplied["time_unit"]:
            raise IngestError("conflicting fNIRS time_unit")
        start, freq = _time_axis(times, data.shape[1], unit, compact=path.suffix.lower() == ".snirf")
        _combine(spec, "time_origin_s", start)
        _combine(spec, "sfreq", freq)
    rate = spec.get("sfreq") or supplied.get("sfreq") or record.sfreq
    if rate is None:
        raise IngestError("missing fNIRS time axis or sfreq")
    if not names:
        rows = spec.get("channels") or supplied.get("channels")
        if isinstance(rows, list) and rows and all(isinstance(r, dict) and r.get("name") for r in rows):
            names = [str(r["name"]) for r in rows]
        else:
            names = [f"CH{i + 1}" for i in range(data.shape[0])]
    metadata["fnirs"] = spec
    s = Signal(data=data, ch_names=names, sfreq=_number(rate, "sfreq", True), units="unknown",
               modality="FNIRS", signal_id=record.signal_id, metadata=metadata, events=events or [])
    return normalize_fnirs_signal(s, record)


def _read_table(path, record, info, sidecar):
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        names = [n.strip() for n in next(reader, [])]
        if not names or len(set(names)) != len(names) or not all(names):
            raise IngestError("invalid or duplicate fNIRS CSV/TSV headers")
        rows = []
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(names):
                raise IngestError(f"fNIRS table line {line} has an incorrect column count")
            rows.append([float(x) if x.strip().lower() not in {"", "na", "n/a"} else np.nan for x in row])
    if not rows:
        raise IngestError("empty fNIRS CSV/TSV")
    data = np.asarray(rows).T
    time_cols = [i for i, n in enumerate(names) if n.lower() in ("time", "t", "timestamp", "time_s")]
    if len(time_cols) > 1:
        raise IngestError("multiple fNIRS time columns")
    times = None
    if time_cols:
        times = data[time_cols[0]]
        data = np.delete(data, time_cols[0], axis=0)
        names.pop(time_cols[0])
    if "ch_names" in info and info["ch_names"] != names:
        raise IngestError("fNIRS sidecar ch_names disagree with the table")
    return _make_signal(path, record, data, names, info, times=times,
                        extra={"fnirs_sidecar": str(sidecar.resolve())} if sidecar else {})


def load_fnirs_npz(payload, path, record):
    """Read a pickle-free NPZ; validate duplicate sources before any override."""
    if len(set(payload.files)) != len(payload.files):
        raise IngestError("duplicate fNIRS NPZ members")
    for key in payload.files:
        if payload[key].dtype.hasobject:
            raise IngestError(f"object/pickle NPZ member {key!r} is forbidden")
    info = {}
    if "fnirs_json" in payload.files:
        info = _fnirs_dict(json.loads(_scalar_str(payload["fnirs_json"], field_name="fnirs_json")))
    if "data" not in payload.files or payload["data"].dtype.kind not in "iuf":
        raise IngestError("fNIRS NPZ requires numeric data")
    data = payload["data"]
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2:
        raise IngestError("fNIRS NPZ data must be channels × samples")
    if "sfreq" in payload.files:
        if payload["sfreq"].size != 1:
            raise IngestError("invalid NPZ sfreq")
        _combine(info, "sfreq", _number(payload["sfreq"].item(), "sfreq", True))
    if "units" in payload.files:
        _combine(info, "units", _scalar_str(payload["units"], field_name="units"))
    if "ch_names" in payload.files:
        _combine(info, "ch_names", _string_list(payload["ch_names"], field_name="ch_names"))
    names = info.get("ch_names")
    if names:
        names = _string_list(names, field_name="ch_names")
        if data.shape[0] != len(names) and data.shape[1] == len(names):
            data = data.T
    events = _events_from_payload(payload["events"], source=path) if "events" in payload.files else []
    if "event_onsets" in payload.files:
        onsets = payload["event_onsets"].ravel()
        labels = (_string_list(payload["event_labels"], field_name="event_labels")
                  if "event_labels" in payload.files else [""] * len(onsets))
        durations = (payload["event_durations"].ravel() if "event_durations" in payload.files
                     else np.zeros(len(onsets)))
        if len(onsets) != len(labels) or len(onsets) != len(durations):
            raise IngestError("fNIRS NPZ event arrays have different lengths")
        events = _resolve_events(events, [Event(o, label, d) for o, label, d in zip(onsets, labels, durations)])
    elif any(key in payload.files for key in ("event_labels", "event_durations")):
        raise IngestError("fNIRS event labels/durations require event_onsets")
    times = payload["time"] if "time" in payload.files else None
    return _make_signal(path, record, data, names, info, times=times, events=events)


def load_optical_file(path: Path, record: SignalRecord):
    suffix = path.suffix.lower()
    explicit = is_fnirs_record(record)
    try:
        if suffix == ".snirf":
            return _read_snirf(path, record)
        if suffix == ".npz":
            return None  # The shared safe NPZ loader dispatches after opening.
        if suffix in {".csv", ".tsv"}:
            sidecar = path.with_suffix(".json")
            info = {}
            if sidecar.is_file():
                try:
                    doc = json.loads(sidecar.read_text(encoding="utf-8-sig"))
                except (ValueError, UnicodeError):
                    if not explicit:
                        return None
                    raise
                optical = (isinstance(doc, dict) and
                           ("fnirs" in doc or str(doc.get("kind", "")).lower() in _KINDS.keys() - {"unknown"}
                            or str(doc.get("modality", "")).lower() in _HINTS))
                if not optical and not explicit:
                    return None
                info = _fnirs_dict(doc)
            elif not explicit:
                return None
            return _read_table(path, record, info, sidecar if sidecar.is_file() else None)
        if explicit:
            raise IngestError("fNIRS requires a SNIRF, CSV, TSV or NPZ file")
    except (OSError, KeyError, TypeError, ValueError, IndexError, csv.Error) as exc:
        raise IngestError(f"cannot read fNIRS {path.name}: {exc}") from exc
    return None


def _check_hdf5(root, h5py):
    """Inspect every link before resolving its target; never read external storage."""
    pending, visited = [root], set()
    while pending:
        group = pending.pop()
        address = h5py.h5o.get_info(group.id).addr
        if address in visited:
            continue
        visited.add(address)
        for name in group:
            if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                raise IngestError("SNIRF external or soft links are not supported")
            obj = group[name]
            if isinstance(obj, h5py.Group):
                pending.append(obj)
            elif isinstance(obj, h5py.Dataset):
                if obj.is_virtual or obj.external:
                    raise IngestError("SNIRF virtual datasets or external storage are not supported")


def _numbered(group, base):
    pattern = re.compile(re.escape(base) + r"(\d*)$")
    return sorted((name for name in group if pattern.fullmatch(name)),
                  key=lambda name: int(name[len(base):] or 0))


def _snirf_scalar(value):
    x = np.asarray(value)
    if x.size != 1:
        raise IngestError("expected a scalar SNIRF field")
    item = x.item()
    return item.decode("utf-8").strip("\x00 ") if isinstance(item, bytes) else item


def _snirf_array(group, key):
    a = group[key]
    if a.dtype.kind not in "iuf":
        raise IngestError(f"SNIRF {key} must be numeric")
    return np.asarray(a[()], dtype=np.float64)


def _measurements(block, count):
    keys = ("sourceIndex", "detectorIndex", "dataType", "dataTypeLabel", "dataUnit", "dataTypeUnit",
            "wavelengthIndex", "wavelengthActual")
    names = _numbered(block, "measurementList")
    if "measurementLists" in block:
        if names:
            raise IngestError("conflicting SNIRF measurement list representations")
        columns = block["measurementLists"]
        vectors = {k: np.asarray(columns[k][()]).reshape(-1) for k in keys if k in columns}
        if any(len(v) != count for v in vectors.values()):
            raise IngestError("SNIRF measurementLists count does not match data")
        return [{k: _snirf_scalar(v[i]) for k, v in vectors.items()} for i in range(count)]
    if names != [f"measurementList{i+1}" for i in range(count)]:
        raise IngestError("SNIRF measurementList indices must match data columns")
    return [{k: _snirf_scalar(block[n][k][()]) for k in keys if k in block[n]} for n in names]


def _index(value, field):
    x = _number(value, field, True)
    if not x.is_integer():
        raise IngestError(f"invalid SNIRF {field} index")
    return int(x) - 1


def _geometry(probe, source, detector, scale):
    for dim in (3, 2):
        keys = (f"sourcePos{dim}D", f"detectorPos{dim}D")
        if not all(key in probe for key in keys):
            continue
        coords = []
        for key, index in zip(keys, (source, detector)):
            array = probe[key]
            if array.ndim != 2 or array.shape[1] != dim or index >= array.shape[0]:
                raise IngestError(f"invalid SNIRF {key} or optode index")
            coords.append(np.asarray(array[index], dtype=float))
        if scale is None or not np.all(np.isfinite(coords)):
            return {}
        a, b = np.array(coords) * scale
        if dim == 3:
            return {"source_position_mm": a.tolist(), "detector_position_mm": b.tolist()}
        return {"position_2d_mm": ((a + b) / 2).tolist()}
    return {}


def _snirf_channels(block, probe, count, length_scale):
    waves = _snirf_array(probe, "wavelengths").ravel() if "wavelengths" in probe else []
    names, rows, units = [], [], set()
    spec = {"channels": rows}
    for i, m in enumerate(_measurements(block, count)):
        s, d = _index(m["sourceIndex"], "source"), _index(m["detectorIndex"], "detector")
        row = {"source": f"S{s+1}", "detector": f"D{d+1}", **_geometry(probe, s, d, length_scale)}
        label = str(m.get("dataTypeLabel", "")).lower()
        if m["dataType"] == 1 and label not in _CHROM and label not in {"dod", "od"}:
            kind = "intensity"
        elif m["dataType"] == 99999 and label in {"od", "dod"}:
            kind = "od"
        elif m["dataType"] == 99999 and label in _CHROM:
            kind = "hb"
        else:
            raise IngestError(f"unsupported SNIRF measurement type at column {i+1}")
        _combine(spec, "kind", kind)
        if kind == "hb":
            suffix = row["chromophore"] = _CHROM[label]
        else:
            nominal = None
            if "wavelengthIndex" in m:
                idx = _index(m["wavelengthIndex"], "wavelength")
                if len(waves):
                    if idx >= len(waves):
                        raise IngestError("SNIRF wavelengthIndex outside probe.wavelengths")
                    nominal = float(waves[idx])
            wave = m.get("wavelengthActual") or nominal
            if wave is not None:
                row["wavelength_nm"] = _number(wave, "wavelength", True)
            suffix = f"{wave:g}" if wave is not None else f"column{i+1}"
        declared = {_unit(m.get(k)) for k in ("dataUnit", "dataTypeUnit")} - {None}
        units.update(declared or {None})
        names.append(f"S{s+1}_D{d+1} {suffix}")
        rows.append(row)
    if len(units) > 1:
        raise IngestError("mixed SNIRF dataUnit values; split measurement layers first")
    spec["units"] = next(iter(units), None)
    return names, spec


def _read_snirf(path, record):
    try:
        import h5py
    except ImportError as exc:
        raise IngestError("reading SNIRF requires h5py; install it or use CSV/TSV/NPZ") from exc

    with h5py.File(path, "r") as root:
        _check_hdf5(root, h5py)
        groups = _numbered(root, "nirs")
        if len(groups) != 1:
            raise IngestError("expected one SNIRF nirs group; split multiple recordings first")
        nirs = root[groups[0]]
        blocks = _numbered(nirs, "data")
        if len(blocks) != 1:
            raise IngestError("expected one SNIRF data block; split multiple measurement layers first")
        block = nirs[blocks[0]]
        tags = nirs.get("metaDataTags", {})
        time_unit = _snirf_scalar(tags["TimeUnit"][()]) if "TimeUnit" in tags else "s"
        length_unit = _snirf_scalar(tags["LengthUnit"][()]) if "LengthUnit" in tags else None
        if length_unit is not None and length_unit not in _LENGTH:
            raise IngestError("unsupported SNIRF LengthUnit; expected m, cm or mm")
        data = _snirf_array(block, "dataTimeSeries")
        if data.ndim != 2 or not all(data.shape):
            raise IngestError("SNIRF dataTimeSeries must be samples × channels")
        times = _snirf_array(block, "time").ravel()
        start, _ = _time_axis(times, len(data), time_unit, compact=True)
        names, spec = _snirf_channels(block, nirs.get("probe", {}), data.shape[1], _LENGTH.get(length_unit))
        spec["time_unit"] = time_unit
        events = []
        for k in _numbered(nirs, "stim"):
            group = nirs[k]
            label = str(_snirf_scalar(group["name"][()]))
            stim = _snirf_array(group, "data")
            if stim.ndim != 2 or stim.shape[1] < 3:
                raise IngestError("SNIRF stim.data requires onset, duration and value")
            # SNIRF stim times are seconds, relative to the file time origin.
            for onset, duration, value in stim[:, :3]:
                events.append(Event(float(onset - start), label, float(duration), _number(value, "stim value")))
        events.sort(key=lambda event: event.onset)
        return _make_signal(path, record, data.T, names, spec, times=times, events=events)
