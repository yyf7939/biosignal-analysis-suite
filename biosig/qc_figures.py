"""Persisted per-record QC numbers and on-demand QC figure export.

The default analysis report keeps its body figures and stores the complete
Welch/QC record values.  Per-record PSD/topomap images are an optional QC
product, either generated for explicitly flagged records or exported offline
from the saved, checksummed values.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import QualityReport, SpectralResult, utc_now
from .figure_rules import _units, electrode_panel
from .figstyle import PALETTE, apply_style, save_figure
from .paired import AUX_CHANNELS
from .persistence import (
    BlobStore,
    PersistenceError,
    atomic_write_json,
)

QC_RECORD_SCHEMA = "biosig.qc-record-index/1"
QC_FIGURE_SCHEMA = "biosig.qc-figure-index/1"
QC_POLICY_VERSION = "qc-figures/1"


class QcFiguresError(RuntimeError):
    """The saved run cannot supply a trustworthy QC figure product."""


def _safe(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "record"
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{digest}"


def _image_info(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise QcFiguresError(f"not a PNG: {path}")
    width, height = struct.unpack(">II", raw[16:24])
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size_px": [width, height]}


def _arr_ref(blobs: BlobStore, value: Any) -> dict[str, Any]:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise QcFiguresError("object arrays are not allowed in the QC record index")
    return blobs.write_array(array, force_blob=True)


def _positions(ch_names: list[str]) -> tuple[dict[str, list[float]], list[str]]:
    try:
        from .capabilities.viz import POSITIONS
    except Exception:
        POSITIONS = {}
    available: dict[str, list[float]] = {}
    missing: list[str] = []
    for name in ch_names:
        key = str(name).upper().strip()
        if key in POSITIONS:
            available[str(name)] = [float(v) for v in POSITIONS[key]]
        else:
            missing.append(str(name))
    return available, missing


def _review_reasons(
    signal_id: str,
    subject_id: str,
    task: str,
    qc: QualityReport | None,
    spectral: SpectralResult | None,
    paired: dict[str, Any] | None,
) -> list[str]:
    reasons: list[str] = []
    if qc is None:
        reasons.append("缺少 QC 报告（已有产物不含 QualityReport）")
    else:
        reasons.extend(str(flag) for flag in qc.flags if str(flag).strip())
        if qc.bad_channels and not any("坏道" in r for r in reasons):
            reasons.append("QC 标记坏道：" + ", ".join(str(c) for c in qc.bad_channels))
    if spectral is None:
        reasons.append("缺少 Welch 频谱产物")
    if paired is not None:
        for item in paired.get("missing") or []:
            if str(item.get("signal_id", "")) == signal_id:
                reasons.append("配对缺失：" + str(item.get("reason", "missing condition/artifact")))
        for item in paired.get("duplicates") or []:
            ids = {str(x) for x in item.get("signal_ids") or []}
            if signal_id in ids or (
                subject_id
                and str(item.get("subject_id", "")) == subject_id
                and str(item.get("task", "")) == task
            ):
                reasons.append("配对重复：同一受试者/条件有多条记录")
        for item in paired.get("invalid") or []:
            if str(item.get("signal_id", "")) == signal_id or (
                subject_id and str(item.get("subject_id", "")) == subject_id
            ):
                reasons.append("配对无效：" + str(item.get("reason", "invalid record")))
    # Preserve order while removing duplicate words emitted by multiple QC
    # fields; no threshold is invented here.
    return list(dict.fromkeys(reasons))


def _pairing(
    signal_id: str,
    subject_id: str,
    task: str,
    paired: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "subject_id": subject_id,
        "task": task,
        "role": "background" if task == "background" else "arithmetic" if task == "arithmetic" else "",
        "paired_request": paired is not None,
    }
    if paired is None:
        return out
    out["paired_status"] = paired.get("status")
    out["valid_pairs"] = paired.get("valid_pairs")
    match = next(
        (
            pair
            for pair in paired.get("pairs") or []
            if str(pair.get("subject_id", "")) == subject_id
        ),
        None,
    )
    if match is not None:
        out["pair_subject"] = subject_id
        out["pair_role"] = (
            "background"
            if str(match.get("background_signal_id", "")) == signal_id
            else "arithmetic"
            if str(match.get("arithmetic_signal_id", "")) == signal_id
            else ""
        )
        out["pair_valid"] = True
        out["paired_spectral_artifact"] = "paired_spectral.json"
    else:
        out["pair_valid"] = False
    return out


def build_qc_record_index(
    ctx: Any,
    bundle: dict[str, Any],
    paired: dict[str, Any] | None,
) -> dict[str, Any]:
    """Persist full Welch/QC/pairing values for every record.

    The index is written even when no image is requested.  PSD, frequency and
    band-power arrays are content-addressed blobs; the JSON contains only
    references and small metadata.
    """
    run_dir = Path(ctx.workdir).resolve()
    blobs = BlobStore(run_dir)
    spectra: dict[str, SpectralResult] = {}
    qcs: dict[str, QualityReport] = {}
    for value in bundle.values():
        if isinstance(value, SpectralResult):
            sid = str((value.metadata or {}).get("signal_id") or "").strip()
            if sid:
                spectra.setdefault(sid, value)
        elif isinstance(value, QualityReport):
            sid = str(value.signal_id or "").strip()
            if sid:
                qcs.setdefault(sid, value)

    welch_sources = ctx.metadata.get("_welch_sources") or {}
    figure_sources = ctx.metadata.get("_figure_sources") or {}
    records: list[dict[str, Any]] = []
    for index, source in enumerate(ctx.request.signals):
        sid = str(source.signal_id)
        meta = source.metadata or {}
        subject_id = str(meta.get("subject_id") or "").strip()
        task = str(meta.get("task") or "").strip().lower()
        spec = spectra.get(sid)
        qc = qcs.get(sid)
        reasons = _review_reasons(sid, subject_id, task, qc, spec, paired)
        qc_payload: dict[str, Any] = {}
        if qc is not None:
            qc_payload = {
                "metrics": dict(qc.metrics),
                "flags": list(qc.flags),
                "bad_channels": list(qc.bad_channels),
                "metadata": dict(qc.metadata),
            }
        record: dict[str, Any] = {
            "record_id": sid,
            "signal_id": sid,
            "subject_id": subject_id,
            "task": task,
            "modality": str(source.modality_hint or ""),
            "source": {
                "request_index": index,
                "signal_id": sid,
                "spectral_step_id": str(welch_sources.get(sid, "")),
                "qc_step_id": str(
                    ((figure_sources.get(sid) or {}).get("qc.signal_quality") or {}).get(
                        "step", ""
                    )
                ),
            },
            "pairing": _pairing(sid, subject_id, task, paired),
            "qc": qc_payload,
            "review_reasons": reasons,
            "needs_review": bool(reasons),
            "available": False,
        }
        if spec is not None:
            try:
                record.update(
                    {
                        "available": True,
                        "units": str((spec.metadata or {}).get("units", "")),
                        "method": str(spec.method),
                        "ch_names": list(spec.ch_names),
                        "freqs": _arr_ref(blobs, spec.freqs),
                        "psd": _arr_ref(blobs, spec.psd),
                        "band_power": {
                            str(band): _arr_ref(blobs, values)
                            for band, values in spec.band_power.items()
                        },
                    }
                )
                available, missing = _positions(list(spec.ch_names))
                record["positions"] = available
                record["missing_positions"] = missing
            except (PersistenceError, ValueError, TypeError) as exc:
                record["available"] = False
                record["review_reasons"] = list(
                    dict.fromkeys(
                        [*record["review_reasons"], f"频谱产物无法安全持久化：{exc}"]
                    )
                )
                record["needs_review"] = True
        records.append(record)

    payload = {
        "schema_version": QC_RECORD_SCHEMA,
        "policy_version": QC_POLICY_VERSION,
        "run_id": ctx.run_id,
        "created_at": utc_now(),
        "record_count": len(records),
        "available_count": sum(1 for r in records if r["available"]),
        "review_count": sum(1 for r in records if r["needs_review"]),
        "paired": paired is not None,
        "records": records,
    }
    atomic_write_json(run_dir / "qc_record_index.json", payload)
    return payload


def load_qc_record_index(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "qc_record_index.json"
    if not path.is_file():
        raise QcFiguresError(
            f"{path.name} is missing: this is an old/unsupported run archive "
            "without complete per-record Welch/QC values; re-run with the current "
            "storage layout or use render for the old report"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QcFiguresError(f"qc_record_index.json is unreadable: {exc}") from exc
    if payload.get("schema_version") != QC_RECORD_SCHEMA:
        raise QcFiguresError(
            f"unsupported qc_record_index schema: {payload.get('schema_version')!r}"
        )
    records = payload.get("records")
    if not isinstance(records, list):
        raise QcFiguresError("qc_record_index records must be a list")
    return payload


def _load_record(run_dir: Path, blobs: BlobStore, record: dict[str, Any]) -> dict[str, Any]:
    loaded = dict(record)
    try:
        loaded["_freqs"] = blobs.load_array(record["freqs"])
        loaded["_psd"] = blobs.load_array(record["psd"])
        loaded["_band_power"] = {
            str(band): blobs.load_array(ref)
            for band, ref in (record.get("band_power") or {}).items()
        }
    except (PersistenceError, KeyError, TypeError) as exc:
        raise QcFiguresError(
            f"record {record.get('record_id')!r} has a missing/corrupt saved PSD value: {exc}"
        ) from exc
    return loaded


def _psd_figure(record: dict[str, Any]):
    freqs = np.asarray(record["_freqs"])
    psd = np.asarray(record["_psd"])
    ch_names = list(record.get("ch_names") or [])
    if psd.ndim != 2 or psd.shape[1] != freqs.size:
        raise QcFiguresError(
            f"record {record.get('record_id')!r} PSD shape {psd.shape} does not match "
            f"freq axis {freqs.shape}"
        )
    keep = [
        i
        for i, name in enumerate(ch_names[: psd.shape[0]])
        if str(name).upper() not in AUX_CHANNELS
    ]
    if not keep:
        return None, f"record {record.get('record_id')!r} has no non-auxiliary channels"
    y = np.nanmean(psd[keep], axis=0)
    ok = np.isfinite(freqs) & np.isfinite(y) & (freqs >= 0) & (freqs <= 60) & (y > 0)
    if ok.sum() < 2:
        return None, f"record {record.get('record_id')!r} has no positive finite PSD values"
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.semilogy(freqs[ok], y[ok], color=PALETTE["teal"], lw=1.4)
    ax.set_xlim(0, float(np.max(freqs[ok])))
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel(f"PSD ({_units(record.get('units'))}²/Hz)")
    subject = str(record.get("subject_id") or "")
    task = str(record.get("task") or "")
    ax.set_title(
        f"Welch PSD  /  {record.get('signal_id')}  /  {subject} {task}  /  "
        f"{len(keep)} 通道均值",
        loc="left",
    )
    ax.grid(axis="y", color="#dce3e5", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig, ""


def _width(record: dict[str, Any]) -> str:
    names = [str(x) for x in record.get("ch_names") or []]
    if not names:
        return "无通道标签"
    return f"通道范围：{names[0]} … {names[-1]}（{len(names)} 个）"


def _topomap_figure(
    record: dict[str, Any], scale: float
) -> tuple[Any | None, str]:
    from matplotlib import pyplot as plt

    values = record.get("_band_power", {}).get("alpha")
    if values is None:
        return None, "缺少 alpha 频带功率，未生成定位图"
    values = np.asarray(values, dtype=float)
    ch_names = [str(x) for x in record.get("ch_names") or []]
    positions = record.get("positions") or {}
    known = {
        name: float(value)
        for name, value in zip(ch_names, values)
        if name in positions and np.isfinite(value)
    }
    if len(known) < 3:
        return None, "可用电极位置少于 3 个，未生成定位图"
    if scale <= 0:
        return None, "alpha 功率没有正的共用色标范围，未生成定位图"
    fig, ax = plt.subplots(figsize=(5.5, 4.7))
    electrode_panel(
        ax,
        list(known),
        list(known.values()),
        scale,
        {name: positions[name] for name in known},
    )
    missing = [str(x) for x in (record.get("missing_positions") or [])]
    subject = str(record.get("subject_id") or "")
    task = str(record.get("task") or "")
    ax.set_title(
        f"Alpha 频带功率  /  {subject} {task}  /  {len(known)} 个可用电极",
        loc="left",
    )
    cbar = fig.colorbar(ax.collections[0], ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(f"功率 ({_units(record.get('units'))}²)")
    fig.tight_layout()
    return fig, (
        f"{_width(record)}；仅示意已知电极，未作空间插值；"
        f"共用色标范围 0–{scale:.6g}；"
        + (f"缺少位置：{', '.join(missing)}。" if missing else "所有通道均有可用位置。")
    )


def _prepare_output(out_dir: Path, *, replace: bool) -> None:
    if out_dir.exists():
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise QcFiguresError(f"output is not a safe directory: {out_dir}")
        if any(out_dir.iterdir()):
            if not replace:
                raise QcFiguresError(f"output directory already exists: {out_dir}")
            for child in list(out_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)


def generate_qc_figures(
    source_run: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "abnormal",
    signal_ids: list[str] | None = None,
    subjects: list[str] | None = None,
    index_path: str | Path | None = None,
    figures_subdir: str = "figures",
    replace: bool = False,
    require_completed: bool = True,
) -> dict[str, Any]:
    """Export PSD/topomap PNG+SVG from saved values; no raw signals are read."""
    if mode not in {"abnormal", "all"}:
        raise QcFiguresError("mode must be 'abnormal' or 'all'")
    source = Path(source_run).resolve()
    if not source.is_dir():
        raise QcFiguresError(f"source run does not exist: {source}")
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file() and require_completed:
        raise QcFiguresError(f"source run has no manifest.json: {source}")
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise QcFiguresError(f"source manifest is unreadable: {exc}") from exc
        if manifest.get("status") not in {"success", "degraded"}:
            raise QcFiguresError(
                f"source run is not a completed analyzable run (status={manifest.get('status')!r})"
            )
    index = load_qc_record_index(source)
    index_path = Path(index_path) if index_path else Path(out_dir) / "qc_figure_index.json"
    index_path = index_path.resolve()
    out = Path(out_dir).resolve()
    link_root = index_path.parent
    # Offline output puts the index in the output root; the in-run default
    # puts it one level above qc_figures/ so the main report can link to it.
    if link_root not in {out, out.parent}:
        raise QcFiguresError("index path must be in --out or its parent")
    _prepare_output(out, replace=replace)
    figures_dir = out / figures_subdir if figures_subdir else out
    blobs = BlobStore(source)
    wanted_signals = {str(x) for x in (signal_ids or [])}
    wanted_subjects = {str(x) for x in (subjects or [])}
    explicit = bool(wanted_signals or wanted_subjects)
    records = index.get("records") or []
    selected: list[dict[str, Any]] = []
    for record in records:
        if wanted_signals and str(record.get("signal_id")) not in wanted_signals:
            continue
        if wanted_subjects and str(record.get("subject_id")) not in wanted_subjects:
            continue
        if not explicit and mode == "abnormal" and not record.get("needs_review"):
            continue
        selected.append(record)
    if explicit and not selected:
        raise QcFiguresError("no records matched --signal-id/--subject")

    # Semantic scales are computed from all indexed records of a subject, even
    # when only one record is selected for output.
    scales: dict[str, float] = {}
    for record in records:
        subject = str(record.get("subject_id") or "")
        if not subject or not record.get("available"):
            continue
        try:
            loaded = _load_record(source, blobs, record)
        except QcFiguresError:
            continue
        values = loaded.get("_band_power", {}).get("alpha")
        if values is None:
            continue
        vals = np.asarray(values, dtype=float)
        names = [str(x) for x in loaded.get("ch_names") or []]
        positions = loaded.get("positions") or {}
        finite = [
            float(v)
            for name, v in zip(names, vals)
            if name in positions and np.isfinite(v)
        ]
        if len(finite) >= 3:
            scales[subject] = max(scales.get(subject, 0.0), max(finite))

    apply_style(font_size=8)
    generated: list[dict[str, Any]] = []
    omissions: list[dict[str, Any]] = []
    for record in selected:
        sid = str(record.get("record_id"))
        if not record.get("available"):
            raise QcFiguresError(
                f"record {sid!r} has no complete saved Welch/PSD values; "
                "the archive is incomplete or predates the P2 QC index"
            )
        try:
            loaded = _load_record(source, blobs, record)
        except QcFiguresError as exc:
            raise QcFiguresError(f"record {sid!r} cannot be exported: {exc}") from exc
        figures_dir.mkdir(parents=True, exist_ok=True)
        stem = f"qc_psd_{_safe(sid)}"
        try:
            fig, why = _psd_figure(loaded)
            if fig is None:
                omissions.append({"record_id": sid, "kind": "psd", "reason": why})
            else:
                paths = save_figure(fig, figures_dir / stem, formats=("png", "svg"), dpi=300)
                generated.append(
                    {
                        "record_id": sid,
                        "signal_id": sid,
                        "subject_id": record.get("subject_id", ""),
                        "task": record.get("task", ""),
                        "kind": "psd",
                        "reasons": list(record.get("review_reasons") or []),
                        "png": Path(paths["png"]).relative_to(link_root).as_posix(),
                        "svg": Path(paths["svg"]).relative_to(link_root).as_posix(),
                        "caption": "逐记录 Welch PSD；仅由保存的频轴/PSD 数组重绘。",
                        "source": dict(record.get("source") or {}),
                        **_image_info(Path(paths["png"])),
                    }
                )
        except Exception as exc:
            omissions.append({"record_id": sid, "kind": "psd", "reason": f"{type(exc).__name__}: {exc}"})
        try:
            fig, why = _topomap_figure(
                loaded, scales.get(str(record.get("subject_id") or ""), 0.0)
            )
            if fig is None:
                omissions.append({"record_id": sid, "kind": "topomap", "reason": why})
            else:
                paths = save_figure(
                    fig, figures_dir / f"qc_topomap_{_safe(sid)}", formats=("png", "svg"), dpi=300
                )
                generated.append(
                    {
                        "record_id": sid,
                        "signal_id": sid,
                        "subject_id": record.get("subject_id", ""),
                        "task": record.get("task", ""),
                        "kind": "topomap",
                        "reasons": list(record.get("review_reasons") or []),
                        "png": Path(paths["png"]).relative_to(link_root).as_posix(),
                        "svg": Path(paths["svg"]).relative_to(link_root).as_posix(),
                        "caption": "Alpha 频带功率定位；组内共用色标；电极位置仅为示意。",
                        "source": dict(record.get("source") or {}),
                        "color_scale": [0.0, scales.get(str(record.get("subject_id") or ""), 0.0)],
                        **_image_info(Path(paths["png"])),
                    }
                )
        except Exception as exc:
            omissions.append({"record_id": sid, "kind": "topomap", "reason": f"{type(exc).__name__}: {exc}"})

    generated.sort(key=lambda item: (str(item.get("subject_id")), str(item.get("record_id")), item["kind"]))
    payload = {
        "schema_version": QC_FIGURE_SCHEMA,
        "policy_version": QC_POLICY_VERSION,
        "source_run": str(source),
        "source_qc_record_index": str(source / "qc_record_index.json"),
        "source_qc_record_index_sha256": "sha256:"
        + hashlib.sha256((source / "qc_record_index.json").read_bytes()).hexdigest(),
        "mode": mode,
        "selectors": {"signal_ids": sorted(wanted_signals), "subjects": sorted(wanted_subjects)},
        "selected_records": len(selected),
        "figure_count": len(generated),
        "counts_by_kind": {
            kind: sum(1 for item in generated if item["kind"] == kind)
            for kind in ("psd", "topomap")
        },
        "figures": generated,
        "omissions": omissions,
        "notes": [
            "QC figures are separate from the main report figure index.",
            "Only saved PSD/QC/positions were read; raw signal files were not opened.",
        ],
    }
    atomic_write_json(index_path, payload)
    return payload


def default_qc_figures(
    ctx: Any,
    index: dict[str, Any],
    *,
    include_figures: bool,
) -> dict[str, Any] | None:
    """Generate the default abnormal-only product inside the run directory."""
    if not include_figures:
        return None
    out = Path(ctx.path("qc_figures"))
    try:
        return generate_qc_figures(
            ctx.workdir,
            out,
            mode="abnormal",
            index_path=Path(ctx.path("qc_figure_index.json")),
            figures_subdir="",
            replace=True,
            require_completed=False,
        )
    except QcFiguresError:
        # A report must still be readable when a QC illustration is impossible;
        # the omission is recorded by the caller in figure_omissions.
        raise
