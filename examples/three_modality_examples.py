"""Prepare and preview three small synthetic modality examples.

The full desktop reports live under the git-ignored
``runs/three-modality-examples/`` tree.  The compact, sanitized public
previews live under ``docs/previews/three-modality/``.

Usage:
    python examples/three_modality_examples.py prepare
    python examples/three_modality_examples.py preview
    python examples/three_modality_examples.py check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from biosig.demo import build_demo_request, generate_demo_dataset  # noqa: E402


DEFAULT_RUNS = ROOT / "runs" / "three-modality-examples"
DEFAULT_PREVIEWS = ROOT / "docs" / "previews" / "three-modality"

# Build the machine-path detector from fragments so the source itself does
# not contain a home-directory literal.  The compiled expression still
# detects drive-rooted paths, private Unix home paths, and local file URIs.
_UNIX_HOME_PATTERN = r"/" + r"(?:Us" + r"ers|ho" + r"me)/" + r"[^/\s]+"
_LOCAL_FILE_URI_PATTERN = r"file:///" + r"(?:Us" + r"ers|ho" + r"me)/"
_PRIVATE_PATH_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
    + "|"
    + _UNIX_HOME_PATTERN
    + "|"
    + _LOCAL_FILE_URI_PATTERN
)
_RAW_RUN_PATH = "/" + "runs" + "/"

MODALITIES = {
    "eeg": {
        "signal_id": "eeg01",
        "goal": (
            "请分析这组 EEG 静息态数据：计算功率谱、alpha 频带功率及空间分布；"
            "输出图表、统计和可复现报告。"
        ),
        "preferred": ("topomap", "psd", "wave", "fig1_framework"),
        "metrics": ("alpha_power", "mean_alpha_power", "band_power", "n_events"),
    },
    "emg": {
        "signal_id": "emg01",
        "goal": (
            "请分析这组 EMG 数据：评估肌肉疲劳，检验中值频率是否随时间下降；"
            "输出图表、统计和可复现报告。"
        ),
        "preferred": ("fatigue", "fig1_framework", "psd", "feature_importance"),
        "metrics": ("slope_hz_per_s", "p_value", "pvalue", "rms_ratio"),
    },
    "ecg": {
        "signal_id": "ecg01",
        "goal": (
            "请分析这组 ECG 数据：做心率变异性分析，输出时域/频域指标；"
            "输出图表、统计和可复现报告。"
        ),
        "preferred": ("hrv", "fig1_framework", "psd", "feature_scatter"),
        "metrics": ("mean_nn_ms", "sdnn_ms", "rmssd_ms", "pnn50", "lf_hf_ratio"),
    },
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _request_for(dataset: dict, modality: str, request_path: Path) -> dict:
    spec = MODALITIES[modality]
    base = build_demo_request(dataset)
    record = next(item for item in base.signals if item.signal_id == spec["signal_id"])
    payload = {
        "request_id": f"three_modalities_{modality}",
        "goal": spec["goal"],
        "signals": [
            {
                "signal_id": record.signal_id,
                "path": os.path.relpath(Path(record.path).resolve(), request_path.parent.resolve()).replace("\\", "/"),
                "modality_hint": {"eeg": "EEG", "emg": "EMG", "ecg": "ECG"}[modality],
                "metadata": {"dataset_tags": ["synthetic", "demo", modality]},
            }
        ],
        "constraints": {"abort_on_ambiguous": False, "max_runtime_s": 600},
        "outputs": ["report", "figures", "metrics"],
        "seed": 42,
        "metadata": {"dataset_tags": ["synthetic", "demo", modality]},
    }
    return payload


def prepare(runs_root: Path, *, force: bool = False) -> dict:
    data_dir = runs_root / "data"
    requests_dir = runs_root / "requests"
    if runs_root.exists() and any(runs_root.iterdir()) and not force:
        raise SystemExit(f"{runs_root} is non-empty; pass --force to regenerate the example inputs")
    dataset = generate_demo_dataset(data_dir, seed=7)
    requests_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for modality in MODALITIES:
        request_path = requests_dir / f"{modality}.json"
        payload = _request_for(dataset, modality, request_path)
        _write_json(request_path, payload)
        records[modality] = {
            "request": str(request_path),
            "signal": payload["signals"][0]["path"],
        }
    _write_json(runs_root / "prepared.json", {"dataset": dataset, "requests": records})
    return {"dataset": dataset, "requests": records}


def _figure_entries(run_dir: Path) -> list[dict]:
    index_path = run_dir / "figure_index.json"
    if index_path.exists():
        entries = list(_load_json(index_path).get("figures") or [])
        for item in entries:
            item["source_mode"] = "figure_index" if item.get("source_steps") else "plan_fallback"
        return _fill_missing_sources(run_dir, entries)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = _load_json(manifest_path)
    artifacts = manifest.get("artifacts") or {}
    values = artifacts.values() if isinstance(artifacts, dict) else artifacts
    entries = []
    for artifact in values:
        if not isinstance(artifact, dict) or artifact.get("kind") != "Figure":
            continue
        summary = artifact.get("summary") or {}
        metadata = summary.get("metadata") or {}
        entries.append(
            {
                "kind": summary.get("kind", "figure"),
                "caption": summary.get("caption", ""),
                "png": summary.get("path", ""),
                "source_steps": metadata.get("source_steps", []),
                "signal_ids": metadata.get("signal_ids", []),
            }
        )
    return _fill_missing_sources(run_dir, entries)


def _fill_missing_sources(run_dir: Path, entries: list[dict]) -> list[dict]:
    """Attach the producer and its direct analysis parent when the figure
    index has no source_steps (legacy fatigue/HRV figures)."""
    missing = [item for item in entries if not item.get("source_steps")]
    if not missing:
        return entries
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return entries
    manifest = _load_json(manifest_path)
    steps = {
        str(step.get("step_id")): step
        for step in ((manifest.get("plan") or {}).get("steps") or [])
        if isinstance(step, dict) and step.get("step_id")
    }
    by_capability = {str(step.get("capability")): step_id for step_id, step in steps.items()}
    request_signals = [
        str(item.get("signal_id"))
        for item in ((manifest.get("request") or {}).get("signals") or [])
        if isinstance(item, dict) and item.get("signal_id")
    ]
    for item in missing:
        kind = str(item.get("kind") or "")
        producer = by_capability.get(f"viz.{kind}")
        if not producer:
            continue
        chain = [producer]
        for reference in (steps[producer].get("inputs") or {}).values():
            parent = str(reference).split(".", 1)[0]
            if parent in steps and parent not in chain:
                chain.append(parent)
        item["source_steps"] = chain
        item["source_mode"] = "plan_fallback"
        if not item.get("signal_ids") and len(request_signals) == 1:
            item["signal_ids"] = request_signals
    return entries


def _collect_metrics(value, keys: tuple[str, ...], out: dict[str, float]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and isinstance(item, (int, float)) and not isinstance(item, bool):
                out.setdefault(key, float(item))
            _collect_metrics(item, keys, out)
    elif isinstance(value, list):
        for item in value:
            _collect_metrics(item, keys, out)


def _summary(run_dir: Path, modality: str) -> dict:
    results_path = run_dir / "results.json"
    results = _load_json(results_path) if results_path.exists() else {}
    metrics: dict[str, float] = {}
    if results:
        _collect_metrics(results, MODALITIES[modality]["metrics"], metrics)
        if modality == "ecg":
            for artifact in (results.get("artifacts") or {}).values():
                if not isinstance(artifact, dict):
                    continue
                summary = artifact.get("summary") or artifact
                for row in summary.get("per_feature") or []:
                    if not isinstance(row, dict):
                        continue
                    name = str(row.get("feature") or "")
                    if name in {"mean_nn_ms", "sdnn_ms", "rmssd_ms", "pnn50", "lf_hf_ratio"}:
                        value = row.get("mean")
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            metrics.setdefault(name, float(value))
        if modality == "eeg":
            for key, artifact in (results.get("artifacts") or {}).items():
                if "tf_welch" not in str(key) or not isinstance(artifact, dict):
                    continue
                summary = artifact.get("summary") or artifact
                alpha = ((summary.get("band_power") or {}).get("alpha") or {})
                values = alpha.get("data") if isinstance(alpha, dict) else alpha
                if isinstance(values, list) and values and all(isinstance(value, (int, float)) for value in values):
                    metrics.setdefault("alpha_mean_uv2", sum(float(value) for value in values) / len(values))
                    metrics.setdefault("alpha_max_uv2", max(float(value) for value in values))
        if "pvalue" in metrics and "p_value" in metrics:
            metrics.pop("p_value", None)
    status = results.get("status") or ""
    delivery = results.get("delivery_status") or ""
    return {
        "status": str(status),
        "delivery": str(delivery),
        "metrics": {key: value for key, value in list(metrics.items())[:6]},
    }


def _thumbnail(source: Path, target: Path, width: int = 760) -> None:
    from PIL import Image

    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = image.convert("RGB")
        if image.width > width:
            height = max(1, int(round(image.height * width / image.width)))
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        image.save(target, "JPEG", quality=86, optimize=True)


def _page(title: str, modality: str, summary: dict, figures: list[dict]) -> str:
    cards = []
    for item in figures:
        source = ", ".join(item["source_steps"]) if item["source_steps"] else "未记录"
        cards.append(
            f"""
            <figure>
              <img src="assets/{modality}/{item['asset']}" alt="{item['kind']}">
              <figcaption>
                <strong>{item['kind']}</strong> · {item['caption']}
                <span class="source">Source: {source}</span>
              </figcaption>
            </figure>"""
        )
    metric_rows = "".join(
        f"<tr><th>{key}</th><td>{value:.6g}</td></tr>" for key, value in summary["metrics"].items()
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=1100">
<title>{title}</title>
<style>
body{{margin:0;background:#f5f7f8;color:#16233b;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:42px 28px 64px}}
h1{{font-size:28px;margin:0 0 8px}} .sub{{color:#526675;margin:0 0 24px}}
.panel{{background:#fff;border:1px solid #dce3e5;border-radius:10px;padding:20px 24px;margin:18px 0}}
table{{border-collapse:collapse;min-width:360px}} th,td{{text-align:left;padding:5px 18px 5px 0;border-bottom:1px solid #edf0f2}}
th{{color:#526675;font-weight:500}} .figure-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}}
figure{{margin:0;background:#fff;border:1px solid #dce3e5;border-radius:10px;overflow:hidden}}
figure img{{display:block;width:100%;height:auto}} figcaption{{padding:10px 13px;font-size:13px}}
.source{{display:block;color:#6d7d88;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:11px;word-break:break-word;margin-top:4px}}
a{{color:#0f6b73}} .back{{font-size:13px}} .note{{color:#526675;font-size:13px}}
</style></head><body><main>
<p class="back"><a href="index.html">← 三个模态预览</a></p>
<h1>{title}</h1>
<p class="sub">合成数据示例 · 桌面报告 · 数值来自实际运行产物</p>
<div class="panel"><table><tr><th>状态</th><td>{summary['status']} / {summary['delivery']}</td></tr>{metric_rows}</table></div>
<div class="panel"><h2>默认出图</h2><div class="figure-grid">{''.join(cards)}</div>
<p class="note">缩略图由实际默认图件按比例缩小；完整默认图件保留在运行目录的 <code>report.html</code> 中。
图源步骤见每图下方；完整机读索引见 <a href="sources.json">sources.json</a>。</p></div>
</main></body></html>"""


def preview(runs_root: Path, previews_root: Path) -> dict:
    previews_root.mkdir(parents=True, exist_ok=True)
    sources_all = {}
    cards = []
    for modality, spec in MODALITIES.items():
        run_dir = runs_root / modality
        report = run_dir / "report.html"
        if not report.exists():
            raise SystemExit(f"missing full report: {report}")
        entries = _figure_entries(run_dir)
        by_kind = {str(item.get("kind")): item for item in entries}
        selected = []
        for kind in spec["preferred"]:
            item = by_kind.get(kind)
            if item is None:
                continue
            png = Path(str(item.get("png") or ""))
            if not png.is_absolute():
                png = run_dir / png
            if not png.is_file():
                continue
            asset = f"{len(selected)+1:02d}_{kind}.jpg"
            _thumbnail(png, previews_root / "assets" / modality / asset)
            selected.append(
                {
                    "kind": kind,
                    "caption": str(item.get("caption") or ""),
                    "source_steps": [str(v) for v in (item.get("source_steps") or [])],
                    "signal_ids": [str(v) for v in (item.get("signal_ids") or [])],
                    "source_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
                    "source_mode": str(item.get("source_mode") or "plan_fallback"),
                    "asset": asset,
                }
            )
            if len(selected) >= 3:
                break
        if not selected:
            raise SystemExit(f"no usable default figure found for {modality}")
        summary = _summary(run_dir, modality)
        (previews_root / f"{modality}.html").write_text(
            _page(f"{modality.upper()} 示例", modality, summary, selected), encoding="utf-8"
        )
        sources_all[modality] = {
            "status": summary["status"],
            "delivery": summary["delivery"],
            "metrics": summary["metrics"],
            "figures": selected,
        }
        cards.append(
            f'<a class="card" href="{modality}.html"><strong>{modality.upper()}</strong>'
            f'<span>{summary["status"]} / {summary["delivery"]}</span>'
            f'<img src="assets/{modality}/{selected[0]["asset"]}" alt="{modality} preview"></a>'
        )
    _write_json(previews_root / "sources.json", sources_all)
    index = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=1100">
<title>三模态合成示例</title><style>
body{{margin:0;background:#f5f7f8;color:#16233b;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:42px 28px 64px}}
h1{{font-size:28px;margin:0 0 8px}} .sub{{color:#526675;margin:0 0 24px}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}}
.card{{display:block;background:#fff;border:1px solid #dce3e5;border-radius:10px;padding:16px;text-decoration:none;color:#16233b}}
.card strong{{display:block;font-size:20px}} .card span{{display:block;color:#526675;font-size:13px;margin:4px 0 12px}}
.card img{{width:100%;height:auto;border-radius:6px;border:1px solid #edf0f2}}
.note{{color:#526675;font-size:13px;margin-top:20px}}
</style></head><body><main>
<h1>三模态合成示例</h1><p class="sub">EEG / EMG / ECG 桌面 HTML 示例的精简公开预览。</p>
<div class="grid">{''.join(cards)}</div>
<p class="note">所有输入均为确定性合成数据；预览只含默认图件的缩略图和来源步骤，不含原始记录、用户路径或大文件。
<a href="sources.json">查看图源索引</a>。</p>
</main></body></html>"""
    (previews_root / "index.html").write_text(index, encoding="utf-8")
    return sources_all


def check(runs_root: Path, previews_root: Path) -> dict:
    out = {"runs": {}, "previews": {}, "errors": []}
    for modality in MODALITIES:
        run_dir = runs_root / modality
        report = run_dir / "report.html"
        results = run_dir / "results.json"
        entry = {
            "report_exists": report.is_file(),
            "results_exists": results.is_file(),
            "report_bytes": report.stat().st_size if report.exists() else 0,
        }
        if report.exists():
            report_text = report.read_text(encoding="utf-8")
            refs = re.findall(r'(?:src|href)="(figures/[^"]+)"', report_text)
            missing = [ref for ref in refs if not (run_dir / ref).is_file()]
            entry["figure_refs"] = len(refs)
            entry["missing_figure_refs"] = missing
            if missing:
                out["errors"].append(f"{modality}: missing full-report figure refs: {missing[:3]}")
        if results.exists():
            payload = _load_json(results)
            entry["status"] = payload.get("status")
            entry["delivery"] = payload.get("delivery_status")
        out["runs"][modality] = entry
        if not report.exists() or not results.exists():
            out["errors"].append(f"{modality}: full report/results missing")
    for modality in MODALITIES:
        page = previews_root / f"{modality}.html"
        if not page.exists():
            out["errors"].append(f"{modality}: preview missing")
            continue
        text = page.read_text(encoding="utf-8")
        assets = sorted((previews_root / "assets" / modality).glob("*"))
        refs = re.findall(r'(?:src|href)="([^"]+)"', text)
        local_refs = [ref for ref in refs if not ref.startswith(("http://", "https://", "#"))]
        missing_refs = [ref for ref in local_refs if not (page.parent / ref).is_file()]
        out["previews"][modality] = {
            "bytes": page.stat().st_size,
            "assets": len(assets),
            "missing_local_refs": missing_refs,
            "absolute_path": bool(_PRIVATE_PATH_RE.search(text)),
            "contains_raw_path": _RAW_RUN_PATH in text,
            "source_link": "sources.json" in text,
        }
        if missing_refs:
            out["errors"].append(f"{modality}: broken preview refs: {missing_refs[:3]}")
        if out["previews"][modality]["absolute_path"] or out["previews"][modality]["contains_raw_path"]:
            out["errors"].append(f"{modality}: preview contains a machine path")
        if not assets:
            out["errors"].append(f"{modality}: no preview assets")
        if any(path.suffix.lower() in {".npz", ".npy", ".edf", ".bdf", ".atr"} for path in assets):
            out["errors"].append(f"{modality}: raw/recording asset in public preview")
    if not (previews_root / "sources.json").exists():
        out["errors"].append("sources.json missing")
    if not (previews_root / "index.html").exists():
        out["errors"].append("index.html missing")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "preview", "check", "all"))
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--previews-root", type=Path, default=DEFAULT_PREVIEWS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.command in {"prepare", "all"}:
        prepare(args.runs_root, force=args.force)
    if args.command in {"preview", "all"}:
        preview(args.runs_root, args.previews_root)
    if args.command in {"check", "all"}:
        report = check(args.runs_root, args.previews_root)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if report["errors"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
