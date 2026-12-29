"""Independent re-rendering of a completed run.

This module never loads raw signals, never imports the orchestrator, and never
runs an analysis capability.  It reads the saved ``manifest.json``,
``results.json``, ``report.md``, ``figure_index.json`` and existing figure
assets, then rebuilds:

* a new report Markdown that preserves the saved content and chapter numbers,
* a regenerated flow figure from the recorded plan/step statuses,
* a self-contained HTML report using the current mobile layout, and
* a figure index whose flow entry carries the new hash.

The source run is treated as read-only and is hashed before and after the
render.  Output is written into a staging directory and moved into place only
after all checks pass, so a failed render never leaves a partial report.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from .contracts import utc_now
from .figstyle import save_figure
from .flow_figure import draw_flow
from .flow_steps import build_flow_spec
from .report_layout import render_html


class RenderRefused(RuntimeError):
    """The saved run cannot be re-rendered without violating the input contract."""


@dataclass
class RenderResult:
    source: Path
    output: Path
    flow_header: str
    flow_lanes: int
    flow_sha256: str
    figures: int
    chapters: list[str] = field(default_factory=list)
    aami_present: bool = False
    summary: dict[str, Any] = field(default_factory=dict)


_FLOW_IMAGE = re.compile(r"^!\[[^\]]*kind:flow[^\]]*\]\(([^)]+)\)\s*$", re.MULTILINE)
_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
_CHAPTER = re.compile(r"^##\s+(\d+)\.\s+(.*)$", re.MULTILINE)
_SVG_LINK = re.compile(r"^\[图\s+(\d+)\s+矢量版\]\(([^)]+)\)\s*$", re.MULTILINE)


def render_run(source: str | Path, output: str | Path) -> RenderResult:
    """Re-render one saved run into a new, isolated output directory."""
    source_path = _resolve_input(source, "--run")
    output_path = _resolve_output(source_path, output)
    if output_path.exists():
        raise RenderRefused(f"output already exists: {output_path}")
    if not source_path.is_dir():
        raise RenderRefused(f"run directory does not exist: {source_path}")

    required = {
        "manifest.json": source_path / "manifest.json",
        "results.json": source_path / "results.json",
        "report.md": source_path / "report.md",
        "figure_index.json": source_path / "figure_index.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise RenderRefused("missing required artifacts: " + ", ".join(missing))

    manifest = _read_json(required["manifest.json"], "manifest.json")
    results = _read_json(required["results.json"], "results.json")
    source_md = required["report.md"].read_text(encoding="utf-8")
    source_index = _read_json(required["figure_index.json"], "figure_index.json")
    _validate_manifest(manifest, results)

    before = _snapshot_source(source_path)
    paired = _read_paired(source_path)
    signals = _signals_from_manifest(manifest) or _signals_from_markdown(source_md)
    if not signals:
        raise RenderRefused("cannot reconstruct signal context from manifest or report.md")

    flow_image = _find_flow_image(source_md)
    flow_png_rel = _safe_relative(flow_image, source_path)
    if flow_png_rel.suffix.lower() != ".png":
        raise RenderRefused(f"flow figure must be a PNG reference: {flow_image}")
    flow_svg_link = _find_flow_svg_link(source_md, flow_image)
    flow_svg_rel = (
        _safe_relative(flow_svg_link, source_path)
        if flow_svg_link
        else flow_png_rel.with_suffix(".svg")
    )
    for rel in (flow_png_rel, flow_svg_rel):
        source_asset = source_path / rel
        if not source_asset.is_file():
            raise RenderRefused(f"missing flow figure asset: {rel}")

    staged = output_path.with_name(f".{output_path.name}.partial-{uuid4().hex}")
    try:
        staged.mkdir(parents=True)
        header, lanes = _flow_spec(manifest, results, paired, signals)
        figure = draw_flow(header, lanes)
        flow_base = staged / flow_png_rel.with_suffix("")
        paths = save_figure(figure, flow_base, formats=("png", "svg"), dpi=300)
        generated_png = Path(paths["png"])
        generated_svg = Path(paths["svg"])
        if generated_png != staged / flow_png_rel or generated_svg != staged / flow_svg_rel:
            # Keep the source's relative names even if save_figure normalises
            # them; both files are copied to the expected report paths.
            staged_flow_png = staged / flow_png_rel
            staged_flow_svg = staged / flow_svg_rel
            staged_flow_png.parent.mkdir(parents=True, exist_ok=True)
            staged_flow_svg.parent.mkdir(parents=True, exist_ok=True)
            if generated_png != staged_flow_png:
                generated_png.replace(staged_flow_png)
            if generated_svg != staged_flow_svg:
                generated_svg.replace(staged_flow_svg)
            generated_png, generated_svg = staged_flow_png, staged_flow_svg
        flow_sha = _sha256_file(generated_png)
        flow_size = _png_size(generated_png)

        markdown = _rebuild_markdown(source_md, flow_png_rel, flow_svg_rel)
        (staged / "report.md").write_text(markdown, encoding="utf-8", newline="\n")

        index = _rebuild_figure_index(
            source_path,
            source_index,
            staged,
            flow_png_rel,
            flow_svg_rel,
            flow_sha,
            flow_size,
            header,
            manifest,
        )
        (staged / "figure_index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if paired is not None:
            shutil.copyfile(source_path / "paired_spectral.json", staged / "paired_spectral.json")
        _copy_referenced_assets(
            source_path,
            staged,
            markdown,
            skip={flow_png_rel, flow_svg_rel},
        )

        title = _title_from_markdown(source_md)
        html_text = render_html(title, markdown, paired, flow_spec=(header, lanes))
        (staged / "report.html").write_text(html_text, encoding="utf-8", newline="\n")

        chapters = [f"{number}. {name}" for number, name in _CHAPTER.findall(markdown)]
        source_chapters = [
            f"{number}. {name}" for number, name in _CHAPTER.findall(source_md)
        ]
        _validate_rendered(
            staged,
            markdown,
            source_md,
            chapters,
            source_chapters,
            index,
            flow_png_rel,
            flow_sha,
        )
        after = _snapshot_source(source_path)
        if after != before:
            raise RenderRefused("input run changed while rendering; refusing to publish output")

        info = {
            "renderer": "biosig.render",
            "renderer_version": "1.0",
            "rendered_at": utc_now(),
            "source": str(source_path),
            "output": str(output_path),
            "source_hashes": {
                name: _sha256_file(required[name]) for name in required
            },
            "source_snapshot": _snapshot_digest(before),
            "flow": {
                "header": header,
                "lanes": len(lanes),
                "png": flow_png_rel.as_posix(),
                "svg": flow_svg_rel.as_posix(),
                "sha256": flow_sha,
                "source_sha256": (index.get("render") or {}).get("source_flow_sha256"),
                "size_px": list(flow_size),
            },
            "figures": len(index.get("figures") or []),
            "chapters": chapters,
            "aami_present": "AAMI" in markdown,
            "input_unchanged": True,
        }
        (staged / "render_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staged.replace(output_path)
    except Exception:
        shutil.rmtree(staged, ignore_errors=True)
        raise

    summary = dict(info)
    return RenderResult(
        source=source_path,
        output=output_path,
        flow_header=header,
        flow_lanes=len(lanes),
        flow_sha256=flow_sha,
        figures=len(index.get("figures") or []),
        chapters=chapters,
        aami_present="AAMI" in markdown,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Input and path safety
# ---------------------------------------------------------------------------


def _resolve_input(value: str | Path, label: str) -> Path:
    raw = Path(value).expanduser()
    if ".." in raw.parts:
        raise RenderRefused(f"{label} must not contain '..': {value}")
    try:
        resolved = raw.resolve(strict=True)
    except OSError as exc:
        raise RenderRefused(f"{label} does not exist: {value}") from exc
    if not resolved.is_dir():
        raise RenderRefused(f"{label} must be a directory: {value}")
    return resolved


def _resolve_output(source: Path, value: str | Path) -> Path:
    raw = Path(value).expanduser()
    if ".." in raw.parts:
        raise RenderRefused(f"--out must not contain '..': {value}")
    target = raw.resolve()
    if target == source or target.is_relative_to(source) or source.is_relative_to(target):
        raise RenderRefused("source and output directories must not overlap")
    return target


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RenderRefused(f"cannot read {label}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RenderRefused(f"{label} must contain a JSON object")
    return payload


def _validate_manifest(manifest: dict[str, Any], results: dict[str, Any]) -> None:
    run_id = str(manifest.get("run_id") or "")
    if not run_id:
        raise RenderRefused("manifest.json has no run_id")
    if str(results.get("run_id") or "") != run_id:
        raise RenderRefused("manifest.json and results.json disagree on run_id")
    if not isinstance(manifest.get("plan"), dict):
        raise RenderRefused("manifest.json has no plan object")
    if not isinstance(manifest.get("steps"), list):
        raise RenderRefused("manifest.json has no step records")


def _safe_relative(value: str, source: Path) -> Path:
    text = str(value).strip().replace("\\", "/")
    if not text or text.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", text):
        raise RenderRefused(f"absolute asset path is not allowed: {value}")
    if ".." in Path(text).parts:
        raise RenderRefused(f"path traversal is not allowed: {value}")
    relative = Path(text)
    candidate = (source / relative).resolve()
    if not candidate.is_relative_to(source):
        raise RenderRefused(f"asset escapes the run directory: {value}")
    if candidate.is_symlink():
        raise RenderRefused(f"symbolic links are not accepted as report assets: {value}")
    return relative


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _png_size(path: Path) -> tuple[int, int]:
    raw = path.read_bytes()[:24]
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise RenderRefused(f"not a valid PNG: {path.name}")
    return struct.unpack(">II", raw[16:24])


def _snapshot_source(source: Path) -> dict[str, tuple[int, int, str]]:
    snapshot: dict[str, tuple[int, int, str]] = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise RenderRefused(f"input run contains a symbolic link: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        snapshot[relative] = (
            path.stat().st_size,
            int(path.stat().st_mtime_ns),
            _sha256_file(path),
        )
    return snapshot


def _snapshot_digest(snapshot: dict[str, tuple[int, int, str]]) -> str:
    digest = hashlib.sha256()
    for name in sorted(snapshot):
        size, mtime_ns, sha = snapshot[name]
        digest.update(f"{name}\0{size}\0{mtime_ns}\0{sha}\n".encode("utf-8"))
    return digest.hexdigest()


def _read_paired(source: Path) -> dict[str, Any] | None:
    path = source / "paired_spectral.json"
    if not path.is_file():
        return None
    return _read_json(path, "paired_spectral.json")


# ---------------------------------------------------------------------------
# Flow reconstruction from saved plan and step statuses
# ---------------------------------------------------------------------------


def _signals_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for ref in (manifest.get("artifacts") or {}).values():
        if not isinstance(ref, dict) or ref.get("kind") != "QualityReport":
            continue
        summary = ref.get("summary") if isinstance(ref.get("summary"), dict) else {}
        metadata = summary.get("metadata") if isinstance(summary.get("metadata"), dict) else {}
        signals.append(
            {
                "signal_id": summary.get("signal_id"),
                "modality": summary.get("modality"),
                "channels": metadata.get("n_channels"),
                "sfreq": metadata.get("sfreq"),
                "units": metadata.get("units"),
                "events": metadata.get("n_events"),
            }
        )
    return signals


def _signals_from_markdown(markdown: str) -> list[dict[str, Any]]:
    fields = {
        key: value.strip()
        for key, value in re.findall(
            r"(?m)^\|\s*(模态|通道数|采样率\(Hz\)|单位|事件数)\s*\|\s*([^|\n]+?)\s*\|$",
            markdown,
        )
    }
    if not fields:
        return []
    try:
        channels = int(float(fields.get("通道数", 0)))
        sfreq = float(fields.get("采样率(Hz)", 0))
        events = int(float(fields.get("事件数", 0)))
    except ValueError:
        return []
    return [
        {
            "signal_id": "saved",
            "modality": fields.get("模态", "UNKNOWN"),
            "channels": channels,
            "sfreq": sfreq,
            "units": fields.get("单位", ""),
            "events": events,
        }
    ]


def _flow_spec(
    manifest: dict[str, Any],
    results: dict[str, Any],
    paired: dict[str, Any] | None,
    signals: list[dict[str, Any]],
) -> tuple[str, list[tuple[str, list[tuple[str, str]]]]]:
    modalities = [
        str(signal.get("modality") or "").upper()
        for signal in signals
        if signal.get("modality")
    ]
    known = sorted({value for value in modalities if value and value != "UNKNOWN"})
    modality = "MULTIMODAL" if len(known) > 1 else (known[0] if known else "UNKNOWN")
    channels = max([int(signal.get("channels") or 0) for signal in signals] or [0])
    sfreq = max([float(signal.get("sfreq") or 0.0) for signal in signals] or [0.0])
    units = next((str(signal.get("units")) for signal in signals if signal.get("units")), "")
    events = int(sum(int(signal.get("events") or 0) for signal in signals))
    successful = [
        str(step.get("step_id"))
        for step in (manifest.get("steps") or [])
        if isinstance(step, dict) and step.get("status") == "success" and step.get("step_id")
    ]
    capabilities = [
        str(step.get("capability"))
        for step in (manifest.get("steps") or [])
        if isinstance(step, dict) and step.get("status") == "success" and step.get("capability")
    ]
    metadata: dict[str, Any] = {"signals": signals}
    metadata["passthrough_warnings"] = {
        step["step_id"]: step.get("warnings", [])
        for step in (manifest.get("steps") or [])
        if isinstance(step, dict) and step.get("status") == "success"
        and step.get("step_id") and (step.get("metrics") or {}).get("fallback") == "passthrough"
    }
    if successful:
        metadata["executed_step_ids"] = successful
    context = SimpleNamespace(metadata=metadata)
    rc = SimpleNamespace(
        modality=modality,
        channels=channels,
        sfreq=sfreq,
        units=units,
        events=events,
        plan=manifest.get("plan") or {},
        executed=frozenset(capabilities),
        paired=paired is not None,
        paired_status=str((paired or {}).get("status", "")),
        analysis_type="",
        task="",
    )
    return build_flow_spec(context, rc)


# ---------------------------------------------------------------------------
# Markdown and figure index
# ---------------------------------------------------------------------------


def _find_flow_image(markdown: str) -> str:
    match = _FLOW_IMAGE.search(markdown)
    if not match:
        raise RenderRefused("report.md has no kind:flow figure to rebuild")
    return match.group(1).strip()


def _find_flow_svg_link(markdown: str, flow_image: str) -> str | None:
    match = _FLOW_IMAGE.search(markdown)
    if not match:
        return None
    tail = markdown[match.end() :]
    stop = re.search(r"(?m)^(?:!\[|## )", tail)
    section = tail[: stop.start()] if stop else tail
    svg = _SVG_LINK.search(section)
    return svg.group(2).strip() if svg else None


def _title_from_markdown(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return "生理信号分析报告"


def _rebuild_markdown(
    source_markdown: str,
    flow_png: Path,
    flow_svg: Path,
) -> str:
    match = _FLOW_IMAGE.search(source_markdown)
    if not match:
        raise RenderRefused("report.md has no kind:flow figure to rebuild")
    replacements: list[tuple[int, int, str]] = [
        (match.start(1), match.end(1), flow_png.as_posix())
    ]
    svg_span = _flow_svg_span(source_markdown, match)
    if svg_span is not None:
        replacements.append((svg_span[0], svg_span[1], flow_svg.as_posix()))
    markdown = source_markdown
    for start, end, value in sorted(replacements, reverse=True):
        markdown = markdown[:start] + value + markdown[end:]
    return markdown


def _flow_svg_span(markdown: str, flow_match: re.Match[str]) -> tuple[int, int] | None:
    tail_start = flow_match.end()
    tail = markdown[tail_start:]
    stop = re.search(r"(?m)^(?:!\[|## )", tail)
    section = tail[: stop.start()] if stop else tail
    match = _SVG_LINK.search(section)
    if not match:
        return None
    return tail_start + match.start(2), tail_start + match.end(2)


def _rebuild_figure_index(
    source: Path,
    source_index: dict[str, Any],
    staged: Path,
    flow_png: Path,
    flow_svg: Path,
    flow_sha: str,
    flow_size: tuple[int, int],
    header: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    index = json.loads(json.dumps(source_index))
    figures = index.get("figures")
    if not isinstance(figures, list):
        raise RenderRefused("figure_index.json has no figures array")

    flow_entry = None
    for entry in figures:
        if not isinstance(entry, dict):
            raise RenderRefused("figure_index.json contains a non-object figure entry")
        png = entry.get("png")
        if entry.get("kind") == "fig1_framework" or (
            isinstance(png, str) and _same_asset(png, flow_png)
        ):
            flow_entry = entry
            break
    source_flow_sha = str(flow_entry.get("sha256") or "") if flow_entry else ""

    for entry in figures:
        if entry is flow_entry:
            continue
        _refresh_figure_entry(source, staged, entry)

    if flow_entry is None:
        flow_entry = {}
        figures.insert(0, flow_entry)
    flow_entry["kind"] = "fig1_framework"
    flow_entry["png"] = flow_png.as_posix()
    flow_entry["svg"] = flow_svg.as_posix()
    flow_entry["size_px"] = [int(flow_size[0]), int(flow_size[1])]
    flow_entry["sha256"] = flow_sha
    flow_entry.setdefault("caption", f"实际执行流程（{header}）")
    if not flow_entry.get("signal_ids"):
        flow_entry["signal_ids"] = [
            str(signal.get("signal_id"))
            for signal in _signals_from_manifest(manifest)
            if signal.get("signal_id")
        ]
    if not flow_entry.get("source_steps"):
        flow_entry["source_steps"] = [
            str(step.get("step_id"))
            for step in (manifest.get("steps") or [])
            if isinstance(step, dict) and step.get("status") == "success"
        ]
    index["render"] = {
        "flow_sha256": flow_sha,
        "source_flow_sha256": source_flow_sha,
        "flow_changed": source_flow_sha != flow_sha,
        "flow_size_px": [int(flow_size[0]), int(flow_size[1])],
    }
    return index


def _same_asset(candidate: Any, expected: Path) -> bool:
    try:
        return Path(str(candidate).replace("\\", "/")).as_posix() == expected.as_posix()
    except (TypeError, ValueError):
        return False


def _refresh_figure_entry(source: Path, staged: Path, entry: dict[str, Any]) -> None:
    png = entry.get("png")
    if not isinstance(png, str):
        raise RenderRefused("figure entry has no png path")
    png_rel = _safe_relative(png, source)
    source_png = source / png_rel
    if not source_png.is_file():
        raise RenderRefused(f"missing figure asset: {png}")
    source_sha = _sha256_file(source_png)
    expected = entry.get("sha256")
    if expected and str(expected) != source_sha:
        raise RenderRefused(f"figure hash mismatch in source index: {png}")
    staged_png = staged / png_rel
    staged_png.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_png, staged_png)
    entry["sha256"] = source_sha
    entry["size_px"] = list(_png_size(source_png))

    svg = entry.get("svg")
    if isinstance(svg, str):
        svg_rel = _safe_relative(svg, source)
        source_svg = source / svg_rel
        if not source_svg.is_file():
            raise RenderRefused(f"missing figure asset: {svg}")
        staged_svg = staged / svg_rel
        staged_svg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_svg, staged_svg)


def _copy_referenced_assets(
    source: Path,
    staged: Path,
    markdown: str,
    skip: set[Path],
) -> None:
    figures = source / "figures"
    if figures.is_dir():
        for path in sorted(figures.rglob("*")):
            if path.is_symlink():
                raise RenderRefused(f"symbolic link in figures directory: {path}")
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if relative in skip:
                continue
            _safe_relative(relative.as_posix(), source)
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    referenced: set[Path] = set()
    for regex in (_IMAGE, _LINK):
        for match in regex.finditer(markdown):
            value = match.group(1).strip()
            if not value or value.startswith(("#", "http://", "https://", "mailto:", "data:")):
                continue
            relative = _safe_relative(value, source)
            if relative.name in {"report.md", "report.html", "figure_index.json"}:
                continue
            referenced.add(relative)
    for relative in sorted(referenced):
        if relative in skip:
            continue
        if relative.parts[:1] == ("figures",):
            # Already copied with the figures tree.
            if not (staged / relative).is_file():
                raise RenderRefused(f"missing figure asset: {relative.as_posix()}")
            continue
        asset = source / relative
        if not asset.is_file():
            raise RenderRefused(f"missing report asset: {relative.as_posix()}")
        target = staged / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asset, target)


def _validate_rendered(
    staged: Path,
    markdown: str,
    source_markdown: str,
    chapters: list[str],
    source_chapters: list[str],
    index: dict[str, Any],
    flow_png: Path,
    flow_sha: str,
) -> None:
    if chapters != source_chapters:
        raise RenderRefused("chapter numbering changed during rendering")
    if ("AAMI" in markdown) != ("AAMI" in source_markdown):
        raise RenderRefused("AAMI visibility changed during rendering")
    for name in ("report.md", "report.html", "figure_index.json"):
        if not (staged / name).is_file():
            raise RenderRefused(f"rebuilt report is missing {name}")
    html = (staged / "report.html").read_text(encoding="utf-8")
    for number, _ in _CHAPTER.findall(markdown):
        if f'id="chapter-{number}"' not in html:
            raise RenderRefused(f"HTML is missing the anchor for chapter {number}")
    if "flow-mobile" not in html:
        raise RenderRefused("HTML is missing the mobile flow layout")

    flow_path = staged / flow_png
    if not flow_path.is_file() or _sha256_file(flow_path) != flow_sha:
        raise RenderRefused("rebuilt flow figure hash does not match the figure index")
    entries = index.get("figures")
    if not isinstance(entries, list) or not entries:
        raise RenderRefused("rebuilt figure index is empty")
    indexed = {
        str(entry.get("png", "")).replace("\\", "/")
        for entry in entries
        if isinstance(entry, dict)
    }
    for entry in entries:
        if not isinstance(entry, dict):
            raise RenderRefused("rebuilt figure index contains a non-object entry")
        png = entry.get("png")
        if not isinstance(png, str):
            raise RenderRefused("rebuilt figure index entry has no png")
        png_rel = _safe_relative(png, staged)
        if not (staged / png_rel).is_file():
            raise RenderRefused(f"rebuilt figure is missing: {png}")
        svg = entry.get("svg")
        if isinstance(svg, str):
            svg_rel = _safe_relative(svg, staged)
            if not (staged / svg_rel).is_file():
                raise RenderRefused(f"rebuilt vector figure is missing: {svg}")

    for match in _IMAGE.finditer(markdown):
        value = match.group(1).strip()
        if value.startswith(("#", "http://", "https://", "data:")):
            continue
        relative = _safe_relative(value, staged)
        if not (staged / relative).is_file():
            raise RenderRefused(f"rebuilt report links to a missing image: {value}")
        if relative.as_posix() not in indexed:
            raise RenderRefused(f"report image is missing from the figure index: {value}")
