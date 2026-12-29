"""Interoperability readers/writers: BIDS-EEG, EDF/EDF+, BDF, WFDB.

The implementations are dependency-free on purpose (struct/csv/json + numpy),
so the suite can run in environments without MNE/wfdb.  They cover the common
clinical/research subset used by the demo and tests; vendor-specific edge cases
are reported as warnings rather than silently guessed.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .contracts import Event, Signal, SignalRecord

EDF_HEADER_BYTES = 256
EDF_SIGNAL_BYTES = 256


def normalize_channel_name(name: str) -> str:
    """Normalize vendor channel labels to a 10-20-friendly token.

    Examples: ``Fc5.`` -> ``FC5``, ``C3..`` -> ``C3``,
    ``EEG Fp1`` -> ``FP1``.  Annotation channels are left recognizable so the
    EDF reader can still skip them.
    """
    text = str(name).strip().rstrip(". ").strip()
    text = re.sub(r"^(EEG|ECG|EMG)[\s_-]+", "", text, flags=re.IGNORECASE)
    return text


class FormatError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# EDF / EDF+ / BDF
# ---------------------------------------------------------------------------


def read_edf(path: str | Path, record: SignalRecord | None = None) -> tuple[Signal, list[str]]:
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < EDF_HEADER_BYTES:
        raise FormatError(f"EDF/BDF header too short: {path}")
    is_bdf = raw[:8].startswith(b"\xffBIOSEMI") or raw[:1] == b"\xff"
    header = _parse_edf_header(raw, is_bdf)
    data_start = header["header_bytes"]
    n_signals = header["n_signals"]
    n_records = header["n_records"]
    record_duration = header["record_duration"]
    samples_per_record = [s["samples_per_record"] for s in header["signals"]]
    signals = header["signals"]

    if min(samples_per_record) <= 0:
        raise FormatError("invalid samples per record")
    bytes_per_record = sum(samples_per_record) * (3 if is_bdf else 2)
    available, remainder = divmod(len(raw) - data_start, bytes_per_record)
    if n_records == -1 and not remainder:
        header["n_records"] = n_records = available
    if n_records <= 0 or available < n_records:
        raise FormatError("invalid or truncated EDF/BDF data records")

    total_samples = [int(samples_per_record[i] * n_records) for i in range(n_signals)]
    arrays = [np.empty(total, dtype=np.float64) for total in total_samples]
    offset = data_start
    for _rec in range(n_records):
        for sig_idx in range(n_signals):
            n = int(samples_per_record[sig_idx])
            width = 3 if is_bdf else 2
            nbytes = n * width
            chunk = raw[offset : offset + nbytes]
            offset += nbytes
            if is_bdf:
                digital = _decode_bdf24(chunk, n)
            else:
                digital = np.frombuffer(chunk, dtype="<i2", count=n).astype(np.float64)
            arrays[sig_idx][_rec * n : (_rec + 1) * n] = digital
    if offset == data_start:
        raise FormatError(f"no data records found in {path}")

    ch_names: list[str] = []
    units: list[str] = []
    kept = []
    for i, sig in enumerate(signals):
        label = sig["label"].strip()
        if label.lower().startswith(("edf annotations", "bdf annotations")):
            continue
        kept.append(i)
        ch_names.append(normalize_channel_name(label) or f"CH{i + 1}")
        units.append(_normalize_unit(sig["physical_dimension"]))
    if not kept:
        raise FormatError(f"{path}: no signal channels (only annotations)")

    sfreq = float(samples_per_record[kept[0]] / record_duration) if record_duration > 0 else 0.0
    if sfreq <= 0:
        raise FormatError(f"{path}: invalid record duration / sampling rate")
    resampled = []
    for i in kept:
        source_sfreq = float(samples_per_record[i] / record_duration) if record_duration > 0 else sfreq
        arr = arrays[i]
        if abs(source_sfreq - sfreq) > 1e-6:
            arr = _resample_to(arr, source_sfreq, sfreq)
        resampled.append(arr)
    data = np.vstack(resampled)
    for j, i in enumerate(kept):
        sig = signals[i]
        dmin, dmax = sig["digital_min"], sig["digital_max"]
        pmin, pmax = sig["physical_min"], sig["physical_max"]
        if dmax != dmin:
            data[j] = (data[j] - dmin) * (pmax - pmin) / (dmax - dmin) + pmin

    events = _parse_edf_annotations(raw, header, data_start, is_bdf)
    sidecar = path.with_suffix(path.suffix + ".events.json")
    if sidecar.exists():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            events = _events_from_json(payload)
        except (OSError, json.JSONDecodeError):
            pass
    if record and record.events:
        events = list(record.events)
    signal = Signal(
        data=data,
        sfreq=sfreq,
        ch_names=ch_names,
        units=_common_unit(units),
        modality=(record.modality_hint or "UNKNOWN").upper() if record else "UNKNOWN",
        signal_id=record.signal_id if record else path.stem,
        events=events,
        metadata={
            "format": "bdf" if is_bdf else "edf",
            "source_path": str(path),
            "startdate": header["startdate"],
            "starttime": header["starttime"],
            "patient": header["patient"].strip(),
            "recording": header["recording"].strip(),
            "record_duration_s": record_duration,
        },
    )
    warnings = []
    if is_bdf:
        warnings.append("BDF 24-bit samples decoded; verify gain/unit against vendor header")
    if len(raw) - offset > 0 and n_records > 0:
        warnings.append(f"{len(raw) - offset} trailing bytes ignored")
    return signal, warnings


def _parse_edf_header(raw: bytes, is_bdf: bool) -> dict[str, Any]:
    def text(start: int, length: int) -> str:
        return raw[start : start + length].decode("latin-1", errors="replace").strip()

    version = raw[:8]
    patient = text(8, 80)
    recording = text(88, 80)
    startdate = text(168, 8)
    starttime = text(176, 8)
    header_bytes = int(text(184, 8) or EDF_HEADER_BYTES)
    reserved = text(192, 44)
    n_records = int(text(236, 8) or 0)
    record_duration = float(text(244, 8) or 1.0)
    n_signals = int(text(252, 4) or 0)
    if n_signals <= 0:
        raise FormatError("EDF/BDF header declares zero signals")
    expected = EDF_HEADER_BYTES + EDF_SIGNAL_BYTES * n_signals
    if header_bytes < expected or len(raw) < header_bytes:
        raise FormatError(f"invalid EDF header size: {header_bytes}, expected >= {expected}")
    signals = []
    base = EDF_HEADER_BYTES

    def build_standard() -> list[dict[str, Any]]:
        out = []
        for i in range(n_signals):
            b = base + i * EDF_SIGNAL_BYTES
            out.append(
                {
                    "label": text(b, 16),
                    "transducer": text(b + 16, 80),
                    "physical_dimension": text(b + 96, 8),
                    "physical_min": float(text(b + 104, 8) or -1),
                    "physical_max": float(text(b + 112, 8) or 1),
                    "digital_min": int(float(text(b + 120, 8) or -32768)),
                    "digital_max": int(float(text(b + 128, 8) or 32767)),
                    "prefilter": text(b + 136, 80),
                    "samples_per_record": int(text(b + 216, 8) or 1),
                    "reserved": text(b + 224, 32),
                }
            )
        return out

    def build_column_major() -> list[dict[str, Any]]:
        # Some BCI2000/EDF+ exports store all labels, then all transducers,
        # then all numeric fields, instead of one 256-byte block per signal.
        labels_off = base
        trans_off = labels_off + n_signals * 16
        dim_off = trans_off + n_signals * 80
        pmin_off = dim_off + n_signals * 8
        pmax_off = pmin_off + n_signals * 8
        dmin_off = pmax_off + n_signals * 8
        dmax_off = dmin_off + n_signals * 8
        pre_off = dmax_off + n_signals * 8
        spr_off = pre_off + n_signals * 80
        res_off = spr_off + n_signals * 8
        out = []
        for i in range(n_signals):
            out.append(
                {
                    "label": text(labels_off + i * 16, 16),
                    "transducer": text(trans_off + i * 80, 80),
                    "physical_dimension": text(dim_off + i * 8, 8),
                    "physical_min": float(text(pmin_off + i * 8, 8) or -1),
                    "physical_max": float(text(pmax_off + i * 8, 8) or 1),
                    "digital_min": int(float(text(dmin_off + i * 8, 8) or -32768)),
                    "digital_max": int(float(text(dmax_off + i * 8, 8) or 32767)),
                    "prefilter": text(pre_off + i * 80, 80),
                    "samples_per_record": int(text(spr_off + i * 8, 8) or 1),
                    "reserved": text(res_off + i * 32, 32),
                }
            )
        return out

    try:
        signals = build_standard()
    except (ValueError, IndexError):
        signals = build_column_major()
    return {
        "version": version,
        "patient": patient,
        "recording": recording,
        "startdate": startdate,
        "starttime": starttime,
        "header_bytes": header_bytes,
        "reserved": reserved,
        "n_records": n_records,
        "record_duration": record_duration,
        "n_signals": n_signals,
        "signals": signals,
        "is_bdf": is_bdf,
    }


def _decode_bdf24(chunk: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(chunk, dtype=np.uint8)
    if len(b) < 3 * n:
        raise FormatError("BDF 24-bit payload truncated")
    b = b[: 3 * n].reshape(n, 3)
    value = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
    value = value.astype(np.int32)
    value = np.where(value & 0x800000, value - 0x1000000, value)
    return value.astype(np.float64)


def _parse_edf_annotations(raw: bytes, header: dict[str, Any], data_start: int, is_bdf: bool) -> list[Event]:
    """Parse EDF+ TAL annotations if an annotation channel is present."""
    ann_idx = None
    for i, sig in enumerate(header["signals"]):
        if sig["label"].strip().lower().startswith(("edf annotations", "bdf annotations")):
            ann_idx = i
            break
    if ann_idx is None:
        return []
    n_signals = header["n_signals"]
    n_records = max(0, header["n_records"])
    samples = [s["samples_per_record"] for s in header["signals"]]
    width = 3 if is_bdf else 2
    bytes_per_record = sum(samples) * width
    events: list[Event] = []
    for rec in range(n_records):
        rec_start = data_start + rec * bytes_per_record
        sig_start = rec_start + sum(samples[:ann_idx]) * width
        n = samples[ann_idx]
        chunk = raw[sig_start : sig_start + n * width]
        if len(chunk) < n * width:
            break
        # EDF+/BDF+ annotation channels store TAL bytes directly in the record
        # payload; do not apply the signal's physical min/max scaling.
        text = chunk.decode("latin-1", errors="ignore")
        for tal in text.split("\x00"):
            if not tal or tal.startswith("+"):
                # TAL: +onset[\x15duration]\x14label[\x14...]
                parts = tal.split("\x14")
                head = parts[0].split("\x15")
                try:
                    onset = float(head[0].lstrip("+"))
                    duration = float(head[1]) if len(head) > 1 and head[1] else 0.0
                except ValueError:
                    continue
                label = parts[1] if len(parts) > 1 else ""
                if label:
                    events.append(Event(onset=onset, label=label, duration=duration))
    return events


def write_edf(path: str | Path, signal: Signal, annotations: bool = False) -> Path:
    """Write a standard EDF (int16) file. Events are written to a .events.json sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sfreq = float(signal.sfreq)
    n_samples = signal.n_samples
    record_duration = 1.0
    samples_per_record = int(round(sfreq * record_duration))
    n_records = int(math.ceil(n_samples / samples_per_record))
    n_signals = signal.n_channels
    header_bytes = EDF_HEADER_BYTES + EDF_SIGNAL_BYTES * n_signals
    data = np.zeros((n_signals, n_records * samples_per_record), dtype=np.float64)
    data[:, :n_samples] = signal.data

    def field(value: str, width: int) -> bytes:
        return value.encode("latin-1", errors="replace")[:width].ljust(width, b" ")

    pieces = [
        field("0", 8),
        field("", 80),
        field("", 80),
        field("01.01.00", 8),
        field("00.00.00", 8),
        field(str(header_bytes), 8),
        field("", 44),
        field(str(n_records), 8),
        field(f"{record_duration:.1f}", 8),
        field(str(n_signals), 4),
    ]
    for i, name in enumerate(signal.ch_names):
        row = data[i]
        pmin = float(np.min(row)) if row.size else -1.0
        pmax = float(np.max(row)) if row.size else 1.0
        if pmax <= pmin:
            pmax = pmin + 1.0
        pieces += [
            field(name, 16),
            field("", 80),
            field(signal.units or "uV", 8),
            field(f"{pmin:.6f}", 8),
            field(f"{pmax:.6f}", 8),
            field("-32768", 8),
            field("32767", 8),
            field("", 80),
            field(str(samples_per_record), 8),
            field("", 32),
        ]
    header = b"".join(pieces)
    if len(header) != header_bytes:
        raise FormatError(f"EDF header length mismatch: {len(header)} != {header_bytes}")
    # Scale each channel to int16 and interleave by record.
    out = bytearray(header)
    for rec in range(n_records):
        for i in range(n_signals):
            row = data[i, rec * samples_per_record : (rec + 1) * samples_per_record]
            pmin = float(np.min(data[i])) if data[i].size else -1.0
            pmax = float(np.max(data[i])) if data[i].size else 1.0
            if pmax <= pmin:
                pmax = pmin + 1.0
            digital = np.round((row - pmin) / (pmax - pmin) * 65535 - 32768)
            out.extend(np.clip(digital, -32768, 32767).astype("<i2").tobytes())
    path.write_bytes(bytes(out))
    if annotations or signal.events:
        (path.with_suffix(path.suffix + ".events.json")).write_text(
            json.dumps([e.__dict__ for e in signal.events], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return path


def read_bdf(path: str | Path, record: SignalRecord | None = None) -> tuple[Signal, list[str]]:
    """Alias for :func:`read_edf`; BDF is auto-detected by its version marker."""
    return read_edf(path, record)


def write_bdf(path: str | Path, signal: Signal) -> Path:
    """Write a BDF (24-bit) file with the same channel layout as EDF."""
    # Reuse EDF layout with 24-bit payload and BDF version marker.
    path = Path(path)
    tmp_edf = path.with_suffix(".edf.tmp")
    write_edf(tmp_edf, signal, annotations=False)
    tmp_sidecar = Path(str(tmp_edf) + ".events.json")
    if tmp_sidecar.exists():
        tmp_sidecar.unlink(missing_ok=True)
    raw = tmp_edf.read_bytes()
    tmp_edf.unlink(missing_ok=True)
    header_bytes = EDF_HEADER_BYTES + EDF_SIGNAL_BYTES * signal.n_channels
    header = bytearray(raw[:header_bytes])
    header[0:8] = b"\xffBIOSEMI"
    # Rebuild 24-bit payload from the original signal.
    sfreq = float(signal.sfreq)
    spr = int(round(sfreq))
    n_records = int(math.ceil(signal.n_samples / spr))
    data = np.zeros((signal.n_channels, n_records * spr), dtype=np.float64)
    data[:, : signal.n_samples] = signal.data
    payload = bytearray()
    for rec in range(n_records):
        for i in range(signal.n_channels):
            row = data[i, rec * spr : (rec + 1) * spr]
            pmin = float(np.min(data[i]))
            pmax = float(np.max(data[i]))
            if pmax <= pmin:
                pmax = pmin + 1.0
            digital = np.round((row - pmin) / (pmax - pmin) * 16777215 - 8388608).astype(np.int64)
            digital = np.clip(digital, -8388608, 8388607).astype(np.int64) & 0xFFFFFF
            b = np.empty((len(digital), 3), dtype=np.uint8)
            b[:, 0] = digital & 0xFF
            b[:, 1] = (digital >> 8) & 0xFF
            b[:, 2] = (digital >> 16) & 0xFF
            payload.extend(b.tobytes())
    path.write_bytes(bytes(header) + bytes(payload))
    if signal.events:
        (path.with_suffix(path.suffix + ".events.json")).write_text(
            json.dumps([e.__dict__ for e in signal.events], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return path


def _events_from_json(payload: Any) -> list[Event]:
    events = []
    for item in payload:
        if isinstance(item, Event):
            events.append(item)
        elif isinstance(item, dict):
            events.append(
                Event(
                    onset=float(item.get("onset", 0.0)),
                    label=str(item.get("label", item.get("value", ""))),
                    duration=float(item.get("duration", 0.0)),
                    value=item.get("value"),
                    metadata=item.get("metadata", {}),
                )
            )
    return events


def _normalize_unit(unit: str) -> str:
    u = (unit or "uV").strip()
    if u in {"µV", "μV", "uV", "UV", "microV", "microvolt"}:
        return "uV"
    if u in {"mV", "milliV", "millivolt"}:
        return "mV"
    if u in {"V", "volt"}:
        return "V"
    return u or "uV"


def microvolt_factor(unit: str) -> float:
    """Multiplier for comparing voltage amplitudes with microvolt thresholds."""
    scale = {"uV": 1., "mV": 1e3, "V": 1e6, "nV": 1e-3}
    normalized = _normalize_unit(unit)
    if normalized not in scale:
        raise ValueError(f"cannot compare {unit!r} with a microvolt threshold")
    return scale[normalized]


def _common_unit(units: Iterable[str]) -> str:
    vals = list(units)
    return vals[0] if vals and all(u == vals[0] for u in vals) else "uV"


def _resample_to(data: np.ndarray, source_sfreq: float, target_sfreq: float) -> np.ndarray:
    from scipy import signal as sps

    if source_sfreq <= 0 or target_sfreq <= 0 or abs(source_sfreq - target_sfreq) < 1e-9:
        return data
    n_target = int(round(len(data) * target_sfreq / source_sfreq))
    return sps.resample(data, n_target)


# ---------------------------------------------------------------------------
# WFDB (format 16 and 212; MIT-BIH style)
# ---------------------------------------------------------------------------


def read_wfdb(path: str | Path, record: SignalRecord | None = None) -> tuple[Signal, list[str]]:
    path = Path(path)
    hea = path if path.suffix.lower() == ".hea" else path.with_suffix(".hea")
    if not hea.exists():
        raise FormatError(f"WFDB header not found: {hea}")
    lines = [ln.strip() for ln in hea.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        raise FormatError(f"empty WFDB header: {hea}")
    first = lines[0].split()
    if len(first) < 4:
        raise FormatError(f"malformed WFDB record line: {lines[0]}")
    record_name, n_sig, sfreq, n_samples = first[0], int(first[1]), float(first[2]), int(first[3])
    sig_lines = [ln for ln in lines[1:] if not ln.startswith("#")][:n_sig]
    if len(sig_lines) < n_sig:
        raise FormatError("WFDB header has fewer signal lines than declared")
    dat_name = sig_lines[0].split()[0]
    dat_path = hea.parent / dat_name
    if not dat_path.exists():
        dat_path = hea.with_suffix(".dat")
    if not dat_path.exists():
        raise FormatError(f"WFDB data file not found: {dat_path}")
    raw = dat_path.read_bytes()
    signals = []
    for line in sig_lines:
        parts = line.split()
        file_name = parts[0]
        fmt = parts[1] if len(parts) > 1 else "16"
        gain_field = parts[2] if len(parts) > 2 else "200"
        adc_res = int(parts[3]) if len(parts) > 3 else 16
        adc_zero = int(parts[4]) if len(parts) > 4 else 0
        init_value = int(parts[5]) if len(parts) > 5 else 0
        checksum = int(parts[6]) if len(parts) > 6 else 0
        block_size = int(parts[7]) if len(parts) > 7 else 0
        description = " ".join(parts[8:]) if len(parts) > 8 else ""
        gain, baseline, unit = _parse_gain(gain_field)
        signals.append(
            {
                "file": file_name,
                "format": fmt,
                "gain": gain,
                "baseline": baseline,
                "unit": unit,
                "adc_res": adc_res,
                "adc_zero": adc_zero,
                "init": init_value,
                "checksum": checksum,
                "block": block_size,
                "description": description,
            }
        )
    # Group by file (WFDB can split signals across files).
    by_file: dict[str, list[int]] = {}
    for i, sig in enumerate(signals):
        by_file.setdefault(sig["file"], []).append(i)
    arrays: list[np.ndarray] = []
    for file_name, indices in by_file.items():
        file_path = hea.parent / file_name
        if not file_path.exists():
            file_path = dat_path
        payload = file_path.read_bytes()
        decoded = _decode_wfdb_signals(payload, signals, indices, n_samples)
        arrays.extend(decoded)
    arrays = [arrays[i] for i in range(len(signals))]
    ch_names = []
    units = []
    data_rows = []
    for i, sig in enumerate(signals):
        desc = sig["description"].strip()
        ch_names.append(normalize_channel_name(desc) or f"CH{i + 1}")
        units.append(sig["unit"])
        digital = arrays[i].astype(np.float64)
        data_rows.append((digital - sig["baseline"]) / (sig["gain"] or 1.0))
    data = np.vstack(data_rows)
    events = _read_wfdb_annotations(hea, sfreq)
    if record and record.events:
        events = list(record.events)
    signal = Signal(
        data=data,
        sfreq=sfreq,
        ch_names=ch_names,
        units=_common_unit(units),
        modality=(record.modality_hint or "UNKNOWN").upper() if record else "UNKNOWN",
        signal_id=record.signal_id if record else record_name,
        events=events,
        metadata={
            "format": "wfdb",
            "source_path": str(hea),
            "record_name": record_name,
            "n_samples": n_samples,
            "annotations": hea.with_suffix(".atr").exists() or hea.with_suffix(".atr").exists(),
        },
    )
    warnings = []
    if any(sig["format"] not in {"16", "212", "80"} for sig in signals):
        warnings.append("some WFDB formats are not implemented; decoded as 16-bit")
    return signal, warnings


def _parse_gain(field: str) -> tuple[float, float, str]:
    # Examples: 200, 200(0)/mV, 200/mV, 200(0)
    unit = "mV"
    baseline = 0.0
    gain = 200.0
    m = re.match(r"([\d.+-eE]+)(?:\(([\d.-]+)\))?(?:/(\S+))?", field)
    if m:
        gain = float(m.group(1))
        baseline = float(m.group(2)) if m.group(2) else 0.0
        unit = _normalize_unit(m.group(3) or "mV")
    return gain, baseline, unit


def _decode_wfdb_signals(payload: bytes, signals: list[dict[str, Any]], indices: list[int], n_samples: int) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    for idx in indices:
        sig = signals[idx]
        fmt = str(sig["format"])
        if fmt == "212":
            result.append(_decode_212(payload, n_samples))
        elif fmt == "80":
            result.append(np.frombuffer(payload, dtype=np.uint8, count=min(n_samples, len(payload))).astype(np.int32))
        else:
            result.append(np.frombuffer(payload, dtype="<i2", count=min(n_samples, len(payload) // 2)).astype(np.int32))
    return result


def _decode_212(payload: bytes, n_samples: int) -> np.ndarray:
    vals: list[int] = []
    for i in range(0, len(payload) - 2, 3):
        b0, b1, b2 = payload[i], payload[i + 1], payload[i + 2]
        s1 = b0 | ((b1 & 0x0F) << 8)
        s2 = (b1 >> 4) | (b2 << 4)
        if s1 & 0x800:
            s1 -= 0x1000
        if s2 & 0x800:
            s2 -= 0x1000
        vals.extend([s1, s2])
        if len(vals) >= n_samples * 2:
            break
    return np.asarray(vals[:n_samples], dtype=np.int32)


def _read_wfdb_annotations(hea: Path, sfreq: float = 250.0) -> list[Event]:
    """Best-effort MIT-BIH annotation reader.

    Supports the common WFDB format-1 16-bit annotation stream and maps the
    standard MIT-BIH symbols (N/L/R/V/A/F/...).  If the file is absent or uses an
    unsupported annotation format, return [] and let the caller supply events
    from BIDS/TSV; this is explicit in metadata.
    """
    atr = hea.with_suffix(".atr")
    if not atr.exists():
        return []
    payload = atr.read_bytes()
    code_map = {
        1: "N", 2: "L", 3: "R", 4: "a", 5: "V", 6: "F", 7: "J", 8: "A", 9: "S",
        10: "E", 11: "j", 12: "/", 13: "Q", 14: "~", 15: "+", 16: "|", 17: "!",
        18: '"', 19: "f", 20: "x", 21: "(", 22: ")", 23: "r", 24: "e", 25: "n",
        26: "?", 27: " ", 28: " ", 29: " ", 30: " ", 31: " ", 32: " ", 33: " ",
        34: " ", 35: " ", 36: " ", 37: " ", 38: " ", 39: " ", 40: " ", 41: " ",
        42: " ", 43: " ", 44: " ", 45: " ", 46: " ", 47: " ", 48: " ", 49: " ",
    }
    events: list[Event] = []
    t = 0.0
    i = 0
    while i + 1 < len(payload):
        word = payload[i] | (payload[i + 1] << 8)
        i += 2
        code = (word >> 10) & 0x3F
        interval = word & 0x03FF
        t += interval / max(1.0, sfreq)  # MIT-BIH annotations are sample-indexed
        if code == 0:
            # Time-only annotation.
            if interval == 0 and i + 1 < len(payload):
                # Long interval encoding; not common in MIT-BIH, skip one word.
                i += 2
            continue
        if code in {59, 60, 61, 62, 63}:
            # SKIP/NUM/SUB/CHN/AUX: skip auxiliary word where present.
            if code in {59, 60, 61, 62, 63} and i + 1 < len(payload):
                i += 2
            continue
        symbol = code_map.get(code, "?")
        if symbol.strip():
            events.append(Event(onset=t, label=symbol, duration=0.0, metadata={"wfdb_code": code}))
    return events


def write_wfdb(path: str | Path, signal: Signal) -> Path:
    """Write a WFDB format-16 record (.hea + .dat)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    hea = path.with_suffix(".hea")
    dat = path.with_suffix(".dat")
    name = path.stem
    n_sig = signal.n_channels
    lines = [f"{name} {n_sig} {signal.sfreq:g} {signal.n_samples} 0"]
    payload = bytearray()
    for i, ch in enumerate(signal.ch_names):
        row = signal.data[i]
        gain = 200.0
        baseline = 0.0
        digital = np.round(row * gain + baseline).astype(np.int64)
        digital = np.clip(digital, -32768, 32767).astype("<i2")
        payload.extend(digital.tobytes())
        checksum = int(np.sum(digital.astype(np.int64)) % 65536)
        init = int(digital[0]) if len(digital) else 0
        lines.append(f"{name}.dat 16 {gain:g}({baseline:g})/{signal.units} 16 0 {init} {checksum} 0 {ch}")
    hea.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dat.write_bytes(bytes(payload))
    return hea


# ---------------------------------------------------------------------------
# EMG + dynamometry Excel workbooks (the supplied real dataset)
# ---------------------------------------------------------------------------


EMG_TASKS = {
    "EMG_VL": ("VL", "isometric_VL"),
    "EMG_BF": ("BF", "isometric_BF"),
    "EMG_TA": ("TA", "isometric_TA"),
    "EMG_LG": ("LG", "isometric_LG"),
    "EMG_GL": ("LG", "isometric_LG"),
    "EMB_TA": ("TA", "isometric_TA"),  # known typo in the supplied data
}


def read_emg_workbook(path: str | Path, record: SignalRecord | None = None) -> tuple[list[Signal], list[str]]:
    """Read the supplied lower-limb EMG/dynamometry workbook.

    Each EMG sheet is one isometric task with 4 channels (VL, BF, TA, LG),
    sampled at 2000 Hz per the dataset README.  The workbook has no header row
    and no explicit units; units are inferred as uV (EMG) / kgf (dynamometry)
    and recorded as such in metadata.

    A single workbook produces up to four Signals.  ``record.metadata["sheet"]``
    can select one sheet.  Dynamometry is returned as metadata (peak/mean per
    muscle), not as an analysed modality.
    """
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - optional environment
        raise FormatError("reading .xlsx requires openpyxl (already used by the supplied dataset)") from exc
    path = Path(path)
    if not path.exists():
        raise FormatError(f"workbook not found: {path}")
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise FormatError(f"cannot open workbook {path}: {exc}") from exc
    warnings: list[str] = []
    subject = record.signal_id if record else path.stem
    subject_id = str(record.metadata.get("subject_id", path.stem)) if record else path.stem
    sfreq = float(record.sfreq or (record.metadata.get("sfreq") if record else None) or 2000.0)
    selected = (record.metadata.get("sheet") if record else None) or None
    emg_sheets = [name for name in wb.sheetnames if name.upper().startswith(("EMG_", "EMB_"))]
    if selected:
        selected_task = EMG_TASKS.get(str(selected).upper(), (None, str(selected)))[1]
        emg_sheets = [
            name for name in emg_sheets if EMG_TASKS.get(name.upper(), (None, name))[1] == selected_task
        ]
        if not emg_sheets and str(selected) in wb.sheetnames:
            emg_sheets = [str(selected)]
    if not emg_sheets:
        wb.close()
        raise FormatError(f"no EMG_* sheets found in {path}")
    dn = _read_dnm_sheet(wb, warnings)
    demo = _read_demographics_near(path)
    signals: list[Signal] = []
    for sheet in emg_sheets:
        if sheet not in wb.sheetnames:
            warnings.append(f"requested sheet not found: {sheet}")
            continue
        ws = wb[sheet]
        rows = list(ws.iter_rows(values_only=True))
        matrix = np.asarray([[float(v) if v is not None else np.nan for v in row[:4]] for row in rows], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            warnings.append(f"{sheet}: empty sheet")
            continue
        if matrix.shape[0] < 20000:
            warnings.append(f"{sheet}: {matrix.shape[0]} samples (<10 s at 2000 Hz); marked short")
        if sheet.upper() == "EMB_TA":
            warnings.append(f"{path.name}: sheet EMB_TA mapped to TA (dataset typo)")
        task_label = EMG_TASKS.get(sheet.upper(), (sheet.replace("EMG_", ""), sheet))[1]
        muscle_code = EMG_TASKS.get(sheet.upper(), (sheet.replace("EMG_", "").replace("EMB_", ""), sheet))[0]
        canonical_sheet = f"EMG_{muscle_code}"
        ch_names = ["VL", "BF", "TA", "LG"]
        duration = matrix.shape[0] / sfreq
        signals.append(
            Signal(
                data=matrix.T,
                sfreq=sfreq,
                ch_names=ch_names,
                units="uV",
                modality="EMG",
                signal_id=f"{subject_id}::{canonical_sheet}",
                events=[Event(onset=0.0, label=task_label, duration=duration)],
                metadata={
                    "format": "xlsx_emg_workbook",
                    "source_path": str(path),
                    "subject_id": subject_id,
                    "sheet": sheet,
                    "task": task_label,
                    "units_source": "inferred (dataset README does not specify EMG units; 12-bit ADC, 20-500 Hz)",
                    "n_samples": int(matrix.shape[0]),
                    "duration_s": duration,
                    "dynamometry": dn,
                    "demographics": demo,
                    "column_map": {"0": "VL", "1": "BF", "2": "TA", "3": "LG"},
                },
            )
        )
        if matrix.shape[1] != 4:
            warnings.append(f"{sheet}: expected 4 columns, got {matrix.shape[1]}")
    wb.close()
    if not signals:
        raise FormatError(f"no usable EMG sheet in {path}")
    return signals, warnings


def _read_dnm_sheet(wb, warnings: list[str]) -> dict[str, Any]:
    if "DNM" not in wb.sheetnames:
        warnings.append("DNM sheet missing; dynamometry metadata unavailable")
        return {}
    ws = wb["DNM"]
    rows = list(ws.iter_rows(values_only=True))
    matrix = np.asarray([[float(v) if v is not None else np.nan for v in row[:4]] for row in rows], dtype=np.float64)
    if matrix.size == 0:
        return {}
    names = ["VL", "BF", "TA", "LG"]
    return {
        name: {
            "mean": float(np.nanmean(matrix[:, i])),
            "peak": float(np.nanmax(matrix[:, i])),
            "min": float(np.nanmin(matrix[:, i])),
            "unit": "kgf (inferred)",
        }
        for i, name in enumerate(names)
        if i < matrix.shape[1]
    }


def _read_demographics_near(path: Path) -> dict[str, Any]:
    demo = path.parent / "Demographics.xlsx"
    if not demo.exists():
        return {}
    try:
        import openpyxl

        wb = openpyxl.load_workbook(demo, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
    except Exception:
        return {}
    if not rows:
        return {}
    header = [str(x) if x is not None else "" for x in rows[0]]
    # ID n.xlsx corresponds to the n-th data row (1-based) in the supplied table.
    try:
        idx = int(re.search(r"(\d+)", path.stem).group(1)) if re.search(r"(\d+)", path.stem) else 1
    except Exception:
        idx = 1
    if idx < 1 or idx >= len(rows):
        return {}
    row = rows[idx]
    return {header[i]: row[i] for i in range(min(len(header), len(row))) if header[i]}


# ---------------------------------------------------------------------------
# BIDS-EEG
# ---------------------------------------------------------------------------


def read_bids(path: str | Path, record: SignalRecord | None = None) -> tuple[list[Signal], list[str]]:
    """Read a BIDS-EEG directory or a BIDS EEG file plus sidecars.

    Returns one Signal per EEG file (a directory can contain multiple subjects).
    Supports EDF/BDF and .npz data; channel/unit/event sidecars are mapped to the
    Signal contract.
    """
    path = Path(path)
    warnings: list[str] = []
    if path.is_dir():
        files = sorted(
            list(path.glob("sub-*/**/*_eeg.edf"))
            + list(path.glob("sub-*/**/*_eeg.bdf"))
            + list(path.glob("sub-*/**/*_eeg.npz"))
        )
        if not files:
            raise FormatError(f"no BIDS EEG files found under {path}")
        if len(files) > 1:
            warnings.append(f"{len(files)} BIDS EEG files found; loading all as separate streams")
        signals: list[Signal] = []
        for idx, target in enumerate(files):
            child_id = (
                (record.signal_id if record else "bids")
                if len(files) == 1
                else f"{(record.signal_id if record else 'bids')}:{target.stem}"
            )
            child_record = SignalRecord(
                signal_id=child_id,
                path=str(target),
                modality_hint=record.modality_hint if record else None,
                units=record.units if record else None,
                metadata=dict(record.metadata) if record else {},
            )
            child_signals, child_warnings = read_bids(target, child_record)
            signals.extend(child_signals)
            warnings.extend(child_warnings)
        return signals, warnings
    target = path
    if not target.exists():
        raise FormatError(f"BIDS EEG file not found: {target}")
    suffix = target.suffix.lower()
    local_record = record or SignalRecord(signal_id=target.stem, path=str(target))
    if suffix == ".edf":
        signal, w = read_edf(target, local_record)
    elif suffix == ".bdf":
        signal, w = read_edf(target, local_record)
    elif suffix == ".npz":
        from .ingest import _load_npz

        signal, w = _load_npz(target, local_record)
    else:
        raise FormatError(f"unsupported BIDS EEG file: {target}")
    warnings.extend(w)
    sidecar = target.with_name(target.name.replace("_eeg" + target.suffix, "_eeg.json"))
    channels = target.with_name(target.name.replace("_eeg" + target.suffix, "_channels.tsv"))
    events = target.with_name(target.name.replace("_eeg" + target.suffix, "_events.tsv"))
    participants = _find_participants(target)
    meta: dict[str, Any] = {"format": "bids", "bids_path": str(target)}
    if sidecar.exists():
        try:
            meta["eeg_sidecar"] = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            warnings.append(f"invalid sidecar JSON: {sidecar}")
    task_match = re.search(r"task-([^_]+)", target.name)
    task_name = (meta.get("eeg_sidecar") or {}).get("TaskName") or (task_match.group(1) if task_match else "")
    if task_name:
        meta["task"] = str(task_name)
        signal.metadata["task"] = str(task_name)
    if channels.exists():
        ch_meta = _read_tsv(channels)
        by_name = {row.get("name", ""): row for row in ch_meta}
        new_names = []
        units = []
        for name in signal.ch_names:
            row = by_name.get(name, {})
            new_names.append(row.get("name", name))
            if row.get("units"):
                units.append(_normalize_unit(row["units"]))
            else:
                units.append(signal.units)
        signal.ch_names = new_names
        signal.units = _common_unit(units)
        meta["channels"] = ch_meta
    if events.exists():
        rows = _read_tsv(events)
        signal.events = []
        for line, row in enumerate(rows, 2):
            duration_text = (row.get("duration") or "").strip()
            unknown = duration_text.lower() in {"", "n/a"}
            try:
                onset = float(row.get("onset") or "")
                duration = 0.0 if unknown else float(duration_text)
                if not math.isfinite(onset) or not math.isfinite(duration) or duration < 0:
                    raise ValueError
            except ValueError as exc:
                raise FormatError(f"{events.name}:{line}: invalid onset or duration") from exc
            label = (row.get("trial_type") or "").strip()
            if label.lower() in {"", "n/a"}:
                label = (row.get("value") or "").strip()
            signal.events.append(Event(
                onset=onset, duration=duration,
                label="" if label.lower() == "n/a" else label,
                value=row.get("value"),
                metadata={**{k: v for k, v in row.items() if k not in {"onset", "duration", "trial_type", "value"}},
                          **({"duration_unknown": True} if unknown else {})},
            ))
    if participants:
        subject = _subject_from_path(target)
        row = participants.get(subject, {})
        meta["participant"] = row
        signal.metadata["subject_id"] = row.get("participant_id", subject)
        for key in ("age", "sex", "group", "handedness"):
            if key in row:
                signal.metadata[key] = row[key]
    signal.metadata.update(meta)
    return [signal], warnings


def write_bids(
    root: str | Path,
    signals: list[Signal],
    subject: str = "01",
    task: str = "rest",
    dataset_name: str = "BioSignal Demo",
) -> Path:
    """Write a minimal BIDS-EEG dataset (EDF + sidecars + participants)."""
    root = Path(root)
    sub = subject if subject.startswith("sub-") else f"sub-{subject}"
    eeg_dir = root / sub / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": dataset_name,
                "BIDSVersion": "1.8.0",
                "DatasetType": "raw",
                "License": "CC0",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    participants = root / "participants.tsv"
    if not participants.exists():
        participants.write_text(
            "participant_id\tage\tsex\tgroup\n" f"{sub}\t\t\t\n", encoding="utf-8"
        )
    written = []
    for idx, signal in enumerate(signals):
        modality = signal.modality.lower() if signal.modality != "UNKNOWN" else "eeg"
        base = f"{sub}_task-{task}_{modality}"
        if len(signals) > 1:
            base += f"_{idx + 1}"
        edf_path = eeg_dir / f"{base}_eeg.edf"
        write_edf(edf_path, signal, annotations=False)
        sidecar = {
            "TaskName": task,
            "SamplingFrequency": signal.sfreq,
            "PowerLineFrequency": 50,
            "EEGReference": signal.metadata.get("reference", "unknown"),
            "SoftwareFilters": "biosig",
            "RecordingType": "continuous",
        }
        (eeg_dir / f"{base}_eeg.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
        ch_rows = ["name\ttype\tunits\tstatus"]
        for ch in signal.ch_names:
            ch_type = "EEG" if signal.modality == "EEG" else ("EMG" if signal.modality == "EMG" else "ECG")
            ch_rows.append(f"{ch}\t{ch_type}\t{signal.units}\tgood")
        (eeg_dir / f"{base}_channels.tsv").write_text("\n".join(ch_rows) + "\n", encoding="utf-8")
        ev_rows = ["onset\tduration\ttrial_type\tvalue"]
        for e in signal.events:
            ev_rows.append(f"{e.onset:.6f}\t{e.duration:.6f}\t{e.label}\t{e.value if e.value is not None else ''}")
        (eeg_dir / f"{base}_events.tsv").write_text("\n".join(ev_rows) + "\n", encoding="utf-8")
        written.append(edf_path)
    return root


def _find_participants(path: Path) -> dict[str, dict[str, str]]:
    for parent in [path.parent, *path.parents]:
        candidate = parent / "participants.tsv"
        if candidate.exists():
            rows = _read_tsv(candidate)
            return {row.get("participant_id", ""): row for row in rows}
    return {}


def _subject_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    return ""


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))
