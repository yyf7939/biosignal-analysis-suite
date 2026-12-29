"""Dataset ingestion.

Supports the reference formats used by the demo and by common exports:
``.npz`` (data + sfreq + ch_names + optional events), ``.npy`` with a sidecar
JSON, and ``.csv`` with a time column and channel columns.  Vendor-specific
readers (EDF/BDF/CNT/WFDB) are adapters around this same loader contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import AnalysisRequest, Event, Signal, SignalRecord, jsonable
from .formats import FormatError, read_bids, read_edf, read_emg_workbook, read_wfdb


class IngestError(RuntimeError):
    pass


class NpzMigrationError(IngestError):
    """Raised when an explicit pickle-free NPZ migration cannot be completed.

    Every failure of the migration command is a refusal: no output may be
    written or overwritten, and the caller maps it to a non-zero exit code.
    """


# NumPy dtypes that ``np.load(..., allow_pickle=False)`` can materialize
# without executing pickle: bool, signed/unsigned int, float, unicode, bytes
# and (via ``hasobject`` checks) structured arrays without object fields.
_PICKLE_FREE_KINDS = set("biufUSV")


@dataclass
class LoadedDataset:
    signals: list[Signal]
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _migration_hint(path: Path) -> str:
    return (
        f"{path} contains pickled/object arrays and is refused by default. "
        "Only if this local file is trusted, convert it once with an explicit "
        f'migration: python -m biosig migrate-npz --input "{path}" '
        "--out <new-pickle-free.npz> --trust-local-file"
    )


def _npy_pickle_hint(path: Path) -> str:
    return (
        f"{path} is a pickled/object .npy file and is refused. Convert it to a "
        "numeric .npy or CSV with a separate trusted tool; migrate-npz only "
        "converts .npz archives."
    )


def _is_pickle_refusal(exc: Exception) -> bool:
    message = str(exc).lower()
    return "allow_pickle" in message or "pickle" in message


def load_request(request: AnalysisRequest) -> LoadedDataset:
    signals: list[Signal] = []
    warnings: list[str] = []
    for record in request.signals:
        loaded, record_warnings = load_records(record)
        if record.ch_names:
            selected = []
            for signal in loaded:
                present = [name for name in record.ch_names if name in signal.ch_names]
                before = signal.n_channels
                if signal.modality == "FNIRS":
                    if len(present) != len(record.ch_names) or len(set(present)) != len(present):
                        raise IngestError(f"{record.signal_id}: missing or duplicate fNIRS channel selection")
                    if present != signal.ch_names:
                        signal = signal.select(present)
                elif present and len(present) < before:
                    signal = signal.select(present)
                    record_warnings.append(
                        f"{record.signal_id}: selected {len(present)}/{before} channels"
                    )
                selected.append(signal)
            loaded = selected
        signals.extend(loaded)
        warnings.extend(record_warnings)
    if not signals:
        raise IngestError("request contains no signals")
    return LoadedDataset(signals=signals, warnings=warnings)


def load_record(record: SignalRecord) -> tuple[Signal, list[str]]:
    loaded, warnings = load_records(record)
    if not loaded:
        raise IngestError(f"no signal loaded from {record.path}")
    return loaded[0], warnings


def load_records(record: SignalRecord) -> tuple[list[Signal], list[str]]:
    path = Path(record.path)
    if not path.exists():
        raise IngestError(f"signal file not found: {path}")
    from .fnirs_io import load_optical_file

    optical = load_optical_file(path, record)
    if optical is not None:
        signal, warnings = optical
        return [signal], warnings
    if path.is_dir():
        try:
            return read_bids(path, record)
        except FormatError as exc:
            raise IngestError(str(exc)) from exc
    suffix = path.suffix.lower()
    if suffix in {".edf", ".bdf"}:
        try:
            signal, warnings = read_edf(path, record)
        except FormatError as exc:
            raise IngestError(str(exc)) from exc
        _finalize_record(signal, record)
        return [signal], warnings
    if suffix in {".xlsx", ".xlsm"}:
        try:
            signals, warnings = read_emg_workbook(path, record)
        except FormatError as exc:
            raise IngestError(str(exc)) from exc
        for signal in signals:
            if record.events:
                signal.events = list(record.events)
            if record.units:
                signal.units = record.units
            if record.modality_hint:
                signal.modality = record.modality_hint.upper()
                signal.metadata["modality_hint"] = record.modality_hint
            signal.metadata.setdefault("request_metadata", record.metadata)
        return signals, warnings
    if suffix == ".hea":
        try:
            signal, warnings = read_wfdb(path, record)
        except FormatError as exc:
            raise IngestError(str(exc)) from exc
        _finalize_record(signal, record)
        return [signal], warnings
    if path.name.endswith("_eeg.json") or path.name.endswith("_channels.tsv"):
        # BIDS sidecar alone is not a signal; point users at the EEG file/dir.
        raise IngestError(f"BIDS sidecar cannot be loaded as a signal: {path}")
    if suffix == ".npz":
        signal, warnings = _load_npz(path, record)
        if signal.modality == "FNIRS":
            return [signal], warnings
    elif suffix == ".npy":
        signal, warnings = _load_npy(path, record)
    elif suffix in {".csv", ".txt", ".tsv"}:
        signal, warnings = _load_csv(path, record)
    else:
        raise IngestError(f"unsupported signal format: {suffix}; implement a loader adapter")
    _finalize_record(signal, record)
    return [signal], warnings


def _finalize_record(signal: Signal, record: SignalRecord) -> None:
    if record.events:
        signal.events = list(record.events)
    signal.signal_id = record.signal_id
    signal.metadata.setdefault("source_path", str(Path(record.path)))
    signal.metadata.setdefault("request_metadata", record.metadata)
    if record.modality_hint:
        signal.metadata["modality_hint"] = record.modality_hint
    if record.units:
        signal.units = record.units


def _events_from_payload(
    payload: Any, *, source: Path | None = None, trusted: bool = False
) -> list[Event]:
    """Parse events from JSON text, numeric/Unicode arrays, or dict records.

    Pickle-backed object arrays are never accepted here: the safe NPZ loader
    cannot produce them, and an object array reaching this function from a
    trusted migration is normalized to JSON before it is written back out.
    """
    where = f" in {source}" if source else ""
    if payload is None:
        return []
    if isinstance(payload, np.ndarray):
        if payload.dtype.hasobject and not trusted:
            raise IngestError(
                f"events{where} use an object/pickle array; {_migration_hint(source or Path('<npz>'))}"
            )
        if payload.shape == ():
            payload = payload.item()
        else:
            payload = payload.tolist()
    if isinstance(payload, bytes):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IngestError(f"events{where} are bytes but not valid UTF-8") from exc
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise IngestError(
                f"events{where} are not valid JSON; store them as a JSON string, "
                "numeric onsets/labels, or a TSV/JSON sidecar"
            ) from exc
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, (list, tuple)):
        raise IngestError(
            f"events{where} must be a JSON array, numeric/Unicode arrays, or a list "
            f"of records; got {type(payload).__name__}"
        )

    events: list[Event] = []
    for index, item in enumerate(payload):
        if isinstance(item, Event):
            events.append(item)
            continue
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError as exc:
                raise IngestError(
                    f"event {index}{where} is a string but not a JSON record"
                ) from exc
        if not isinstance(item, dict):
            raise IngestError(
                f"event {index}{where} must be a record/dict; got {type(item).__name__}"
            )
        try:
            onset = float(item.get("onset", 0.0))
            duration = float(item.get("duration", 0.0))
        except (TypeError, ValueError) as exc:
            raise IngestError(f"event {index}{where} has a non-numeric onset/duration") from exc
        value = item.get("value")
        if value is not None:
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise IngestError(f"event {index}{where} has a non-numeric value") from exc
        label = item.get("label", item.get("value", ""))
        if isinstance(label, (dict, list)):
            raise IngestError(f"event {index}{where} has a non-scalar label")
        metadata = item.get("metadata", {}) or {}
        if not isinstance(metadata, dict):
            raise IngestError(f"event {index}{where} metadata must be an object")
        events.append(
            Event(
                onset=onset,
                label="" if label is None else str(label),
                duration=duration,
                value=value,
                metadata=metadata,
            )
        )
    return events


def _string_list(value: Any, *, field_name: str, source: Path | None = None) -> list[str]:
    """Return a list of real strings; object arrays require migration."""
    where = f" in {source}" if source else ""
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise IngestError(
            f"{field_name}{where} uses an object/pickle array; "
            f"{_migration_hint(source or Path('<npz>'))}"
        )
    if array.ndim == 0:
        array = array.reshape(1)
    items = array.ravel().tolist()
    if not all(isinstance(item, str) for item in items):
        raise IngestError(
            f"{field_name}{where} must contain Unicode strings; "
            "store labels as a Unicode array, numeric array, or JSON string"
        )
    return [str(item) for item in items]


def _scalar_float(value: Any, *, field_name: str, source: Path | None = None) -> float:
    where = f" in {source}" if source else ""
    array = np.asarray(value)
    if array.dtype.hasobject or array.size != 1:
        raise IngestError(f"{field_name}{where} must be one numeric scalar")
    try:
        return float(array.reshape(-1)[0])
    except (TypeError, ValueError) as exc:
        raise IngestError(f"{field_name}{where} must be numeric") from exc


def _scalar_str(value: Any, *, field_name: str, source: Path | None = None) -> str:
    where = f" in {source}" if source else ""
    array = np.asarray(value)
    if array.dtype.hasobject or array.size != 1:
        raise IngestError(f"{field_name}{where} must be one string scalar")
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        try:
            return item.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IngestError(f"{field_name}{where} is not valid UTF-8") from exc
    if not isinstance(item, (str, np.str_)):
        raise IngestError(f"{field_name}{where} must be a Unicode string")
    return str(item)


def _as_signal(
    data: np.ndarray,
    sfreq: float,
    ch_names: list[str] | None,
    units: str,
    events: list[Event],
    record: SignalRecord,
    metadata: dict[str, Any] | None = None,
) -> Signal:
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2:
        raise IngestError(f"signal data must be 1-D or 2-D, got shape {data.shape}")
    # Files often store samples x channels; choose the orientation that keeps
    # channel names consistent and does not turn a short recording into many channels.
    if ch_names and data.shape[1] == len(ch_names) and data.shape[0] != len(ch_names):
        data = data.T
    elif not ch_names and data.shape[0] > data.shape[1]:
        data = data.T
    if not ch_names:
        ch_names = [f"CH{i + 1}" for i in range(data.shape[0])]
    ch_names = [str(name) for name in ch_names]
    if len(ch_names) != data.shape[0]:
        raise IngestError(
            f"channel count mismatch: data has {data.shape[0]} rows, names={len(ch_names)}"
        )
    if sfreq <= 0:
        raise IngestError("sfreq must be positive")
    return Signal(
        data=data,
        sfreq=float(sfreq),
        ch_names=list(ch_names),
        units=units,
        modality=(record.modality_hint or "UNKNOWN").upper(),
        signal_id=record.signal_id,
        events=events,
        metadata=dict(metadata or {}),
    )


def _load_npz(path: Path, record: SignalRecord) -> tuple[Signal, list[str]]:
    warnings: list[str] = []
    # Never allow pickle for ordinary ingestion: an NPZ is external input.
    # Legacy trusted files must go through the explicit migrate-npz command.
    try:
        payload = np.load(path, allow_pickle=False)
    except ValueError as exc:
        if _is_pickle_refusal(exc):
            raise IngestError(_migration_hint(path)) from exc
        raise IngestError(f"cannot read {path}: {exc}") from exc
    with payload:
        try:
            from .fnirs_io import is_fnirs_record, load_fnirs_npz

            if "fnirs_json" in payload.files or is_fnirs_record(record):
                return load_fnirs_npz(payload, path, record)
            data, sfreq, ch_names, units, events = _read_npz_payload(payload, path, record)
        except ValueError as exc:
            # NPZ members are loaded lazily, so a pickled member raises here
            # rather than inside np.load().
            if _is_pickle_refusal(exc):
                raise IngestError(_migration_hint(path)) from exc
            raise IngestError(f"cannot read {path}: {exc}") from exc
        metadata = {"format": "npz", "source": str(path)}
    return _as_signal(data, sfreq, ch_names, units, events, record, metadata), warnings


def _read_npz_payload(payload: Any, path: Path, record: SignalRecord):
    if "data" not in payload:
        raise IngestError(f"{path} is missing the 'data' array")
    data = payload["data"]
    sfreq = record.sfreq
    if sfreq is None and "sfreq" in payload:
        sfreq = _scalar_float(payload["sfreq"], field_name="sfreq", source=path)
    if sfreq is None:
        raise IngestError(f"{path} has no sfreq; provide it in the request record")
    ch_names = (
        _string_list(payload["ch_names"], field_name="ch_names", source=path)
        if "ch_names" in payload
        else record.ch_names
    )
    units = (
        _scalar_str(payload["units"], field_name="units", source=path)
        if "units" in payload
        else (record.units or "uV")
    )
    events = _events_from_payload(payload["events"], source=path) if "events" in payload else []
    if "event_onsets" in payload:
        onsets = np.asarray(payload["event_onsets"], dtype=np.float64).ravel()
        labels = (
            np.asarray(
                _string_list(payload["event_labels"], field_name="event_labels", source=path),
                dtype=str,
            ).ravel()
            if "event_labels" in payload
            else np.asarray([""] * len(onsets), dtype=str)
        )
        if len(labels) != len(onsets):
            raise IngestError(f"{path}: event_onsets and event_labels have different lengths")
        events = [Event(float(o), str(l)) for o, l in zip(onsets, labels)]
    return data, sfreq, ch_names, units, events


def _load_npy(path: Path, record: SignalRecord) -> tuple[Signal, list[str]]:
    warnings: list[str] = []
    try:
        data = np.load(path, allow_pickle=False)
    except ValueError as exc:
        if _is_pickle_refusal(exc):
            raise IngestError(_npy_pickle_hint(path)) from exc
        raise IngestError(f"cannot read {path}: {exc}") from exc
    sidecar = path.with_suffix(".json")
    meta: dict[str, Any] = {}
    if sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        warnings.append(f"no sidecar JSON for {path.name}; channel names/sfreq must come from the request")
    sfreq = record.sfreq or meta.get("sfreq")
    if sfreq is None:
        raise IngestError(f"{path} has no sfreq; provide a sidecar or request sfreq")
    ch_names = record.ch_names
    if not ch_names and "ch_names" in meta:
        ch_names = _string_list(meta["ch_names"], field_name="ch_names", source=sidecar)
    events = _events_from_payload(meta.get("events"), source=sidecar)
    units = record.units or meta.get("units", "uV")
    return _as_signal(data, float(sfreq), ch_names, units, events, record, {"format": "npy"}), warnings


def _load_csv(path: Path, record: SignalRecord) -> tuple[Signal, list[str]]:
    warnings: list[str] = []
    header = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    delimiter = "\t" if path.suffix.lower() == ".tsv" or "\t" in header else ","
    raw = np.genfromtxt(path, delimiter=delimiter, names=True, dtype=float, encoding="utf-8")
    if raw.dtype.names is None:
        raise IngestError(f"could not read a header from {path}")
    names = list(raw.dtype.names)
    time_name = next((n for n in names if n.lower() in {"time", "timestamp", "t"}), None)
    if time_name:
        times = np.asarray(raw[time_name], dtype=float)
        if len(times) > 2:
            dt = float(np.median(np.diff(times)))
            sfreq = record.sfreq or (1.0 / dt if dt > 0 else None)
        else:
            sfreq = record.sfreq
        names = [n for n in names if n != time_name]
    else:
        sfreq = record.sfreq
    if sfreq is None:
        raise IngestError("CSV has no time column; provide sfreq in the request")
    data = np.vstack([np.asarray(raw[n], dtype=float) for n in names])
    return (
        _as_signal(data, float(sfreq), names, record.units or "uV", [], record, {"format": "csv"}),
        warnings,
    )


# ---------------------------------------------------------------------------
# Explicit trust migration for legacy pickle-backed NPZ files
# ---------------------------------------------------------------------------


def _event_records(events: list[Event]) -> list[dict[str, Any]]:
    return [
        {
            "onset": float(event.onset),
            "label": str(event.label),
            "duration": float(event.duration),
            "value": None if event.value is None else float(event.value),
            "metadata": jsonable(event.metadata or {}),
        }
        for event in events
    ]


def _trusted_strings(value: Any, *, field_name: str, source: Path) -> list[str]:
    """Normalize a trusted legacy array to Unicode strings, preserving order."""
    array = np.asarray(value)
    if array.ndim == 0:
        items = [array.item()]
    else:
        items = array.ravel().tolist()
    normalised: list[str] = []
    for item in items:
        if isinstance(item, bytes):
            try:
                item = item.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise NpzMigrationError(
                    f"{field_name} in {source} is not valid UTF-8"
                ) from exc
        if isinstance(item, (str, np.str_)):
            normalised.append(str(item))
        else:
            raise NpzMigrationError(
                f"{field_name} in {source} contains non-string entries; "
                "cannot migrate without changing meaning"
            )
    return normalised


def _arrays_equal(left: Any, right: Any) -> bool:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.shape != right_array.shape:
        return False
    if left_array.dtype.kind in "fc" and right_array.dtype.kind in "fc":
        return bool(np.allclose(left_array, right_array, equal_nan=True))
    return bool(np.array_equal(left_array, right_array))


def _trusted_scalar(value: Any, *, field_name: str, source: Path) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise NpzMigrationError(f"{field_name} in {source} must be one scalar")
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        try:
            return item.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise NpzMigrationError(f"{field_name} in {source} is not valid UTF-8") from exc
    return item.item() if isinstance(item, np.generic) else item


def migrate_npz(input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Convert one explicitly trusted legacy NPZ into a pickle-free NPZ.

    This is the only place that loads with ``allow_pickle=True``.  The caller
    (the ``biosig migrate-npz`` command) must require an explicit trust flag
    first.  The operation is deliberately conservative:

    * never overwrites an existing output file;
    * refuses to write the input path itself;
    * rejects any object array that has no safe (numeric/Unicode/JSON)
      representation;
    * re-opens the output with ``allow_pickle=False`` and verifies that data,
      sampling rate, channel names and events are equivalent.
    """
    source = Path(input_path).expanduser()
    target = Path(output_path).expanduser()
    if not source.is_file():
        raise NpzMigrationError(f"legacy NPZ not found: {source}")
    if target.suffix.lower() != ".npz":
        raise NpzMigrationError("migration output must be an .npz file")
    try:
        same_file = source.resolve() == target.resolve()
    except OSError:
        same_file = False
    if same_file:
        raise NpzMigrationError("migration output must differ from the input path")
    if target.exists():
        raise NpzMigrationError(f"refusing to overwrite existing output: {target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise NpzMigrationError(f"cannot create output directory {target.parent}: {exc}") from exc

    try:
        with np.load(source, allow_pickle=True) as payload:
            raw = {key: payload[key] for key in payload.files}
    except Exception as exc:
        raise NpzMigrationError(
            f"cannot read {source} as a trusted NPZ: {type(exc).__name__}: {exc}"
        ) from exc
    if "data" not in raw:
        raise NpzMigrationError(f"{source} is missing the 'data' array")
    if np.asarray(raw["data"]).dtype.hasobject:
        raise NpzMigrationError(f"{source}: 'data' must be a numeric array")

    converted: dict[str, Any] = {}
    try:
        converted["data"] = np.asarray(raw["data"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise NpzMigrationError(f"{source}: 'data' cannot be converted to float64") from exc
    if "sfreq" in raw:
        sfreq = _trusted_scalar(raw["sfreq"], field_name="sfreq", source=source)
        try:
            converted["sfreq"] = np.asarray(float(sfreq))
        except (TypeError, ValueError) as exc:
            raise NpzMigrationError(f"{source}: sfreq must be numeric") from exc
    if "ch_names" in raw:
        names = _trusted_strings(raw["ch_names"], field_name="ch_names", source=source)
        converted["ch_names"] = np.asarray(names, dtype=str)
    if "units" in raw:
        units = _trusted_scalar(raw["units"], field_name="units", source=source)
        if isinstance(units, (int, float, np.integer, np.floating)):
            units = str(units)
        if not isinstance(units, str):
            raise NpzMigrationError(f"{source}: units must be a string")
        converted["units"] = np.asarray(units)

    try:
        events = _events_from_payload(raw.get("events"), source=source, trusted=True)
    except IngestError as exc:
        raise NpzMigrationError(str(exc)) from exc
    if "events" in raw:
        converted["events"] = np.asarray(_json_events(events))
    if "event_onsets" in raw:
        try:
            onsets = np.asarray(raw["event_onsets"], dtype=np.float64).ravel()
        except (TypeError, ValueError) as exc:
            raise NpzMigrationError(
                f"{source}: event_onsets must be a numeric array"
            ) from exc
        if not np.isfinite(onsets).all():
            raise NpzMigrationError(f"{source}: event_onsets contains non-finite values")
        converted["event_onsets"] = onsets
        if "event_labels" in raw:
            labels = _trusted_strings(
                raw["event_labels"], field_name="event_labels", source=source
            )
            if len(labels) != len(onsets):
                raise NpzMigrationError(
                    f"{source}: event_onsets and event_labels have different lengths"
                )
            converted["event_labels"] = np.asarray(labels, dtype=str)

    handled = {"data", "sfreq", "ch_names", "units", "events", "event_onsets", "event_labels"}
    for key in raw:
        if key in handled:
            continue
        try:
            array = np.asarray(raw[key])
        except Exception as exc:
            raise NpzMigrationError(
                f"{source}: array {key!r} cannot be read safely: {type(exc).__name__}: {exc}"
            ) from exc
        if array.dtype.hasobject:
            raise NpzMigrationError(
                f"{source}: array {key!r} has object dtype and no pickle-free "
                "representation; remove it or convert it to JSON manually"
            )
        if array.dtype.kind not in _PICKLE_FREE_KINDS:
            raise NpzMigrationError(
                f"{source}: array {key!r} has unsupported dtype {array.dtype}"
            )
        converted[key] = array

    try:
        with target.open("xb") as handle:
            np.savez_compressed(handle, **converted)
    except FileExistsError as exc:
        raise NpzMigrationError(f"refusing to overwrite existing output: {target}") from exc
    except Exception:
        if target.exists():
            target.unlink()
        raise

    try:
        _verify_migrated_npz(target, converted, events)
    except Exception:
        if target.exists():
            target.unlink()
        raise
    return {
        "input": str(source),
        "output": str(target),
        "keys": sorted(converted),
        "events": len(events),
        "pickle_free": True,
    }


def _json_events(events: list[Event]) -> str:
    return json.dumps(_event_records(events), ensure_ascii=False)


def _canonical_events(events: list[Event]) -> str:
    return json.dumps(_event_records(events), sort_keys=True, ensure_ascii=False)


def _verify_migrated_npz(target: Path, converted: dict[str, Any], events: list[Event]) -> None:
    """Re-read the migration output without pickle and verify every array."""
    try:
        with np.load(target, allow_pickle=False) as payload:
            if set(payload.files) != set(converted):
                raise NpzMigrationError(f"{target}: migrated keys do not match the source")
            for key, expected in converted.items():
                if not _arrays_equal(payload[key], expected):
                    raise NpzMigrationError(
                        f"{target}: migrated array {key!r} differs from the trusted source"
                    )
            if "events" in converted:
                migrated_events = _events_from_payload(payload["events"], source=target)
                if _canonical_events(migrated_events) != _canonical_events(events):
                    raise NpzMigrationError(
                        f"{target}: migrated events differ from the trusted source"
                    )
    except NpzMigrationError:
        raise
    except Exception as exc:
        raise NpzMigrationError(
            f"post-migration verification failed for {target}: {type(exc).__name__}: {exc}"
        ) from exc
