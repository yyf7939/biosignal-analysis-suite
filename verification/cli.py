"""Command-line runner for the independent verification suite."""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from . import eegmat, emg, evidence, eye_state, hrv, representative
from .checks import LEVEL_NAMES, Recorder
from .common import ROOT, fmt, read_json, relpath, write_json


def _load_expected(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    directory = root / "verification" / "expected"
    names = ("eegmat", "eye_state", "mitdb", "emg_real")
    expected = {name: read_json(directory / f"{name}.json") for name in names}
    hashes = read_json(directory / "evidence_sha256.json")
    return expected, hashes


def _environment() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__,
    }


def _find_check(payload: dict[str, Any], check_id: str) -> dict[str, Any] | None:
    return next((check for check in payload["checks"] if check["check_id"] == check_id), None)


def _write_tables(payload: dict[str, Any], out_dir: Path) -> dict[str, str]:
    tables: dict[str, str] = {}
    hrv_check = _find_check(payload, "L2-HRV-REFERENCE-DIFF")
    if hrv_check:
        metrics = hrv_check.get("actual", {}).get("metrics", {})
        path = out_dir / "hrv_metric_diffs.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "app", "expert_annotation_reference", "difference_app_minus_reference", "relative_difference", "outside_tolerance"])
            outside = set(hrv_check.get("actual", {}).get("outside_tolerance", []))
            for key, row in metrics.items():
                writer.writerow([
                    key,
                    f"{float(row['app']):.12g}",
                    f"{float(row['reference']):.12g}",
                    f"{float(row['difference']):.12g}",
                    f"{float(row['relative']):.6g}",
                    "yes" if key in outside else "no",
                ])
        tables["hrv_metric_diffs"] = str(path)
    emg_check = _find_check(payload, "L2-EMG-DIRECTION")
    if emg_check:
        rows = emg_check.get("actual", {}).get("rows", [])
        path = out_dir / "emg_task_directions.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["task", "active_channel", "slope_hz_per_s", "pvalue", "direction", "slope_matches_trend_statistic"])
            for row in rows:
                writer.writerow([
                    row["task"],
                    row["active_channel"],
                    f"{float(row['slope_hz_per_s']):.12g}",
                    f"{float(row['pvalue']):.12g}",
                    row["direction"],
                    str(row["slope_matches_trend_statistic"]).lower(),
                ])
        tables["emg_task_directions"] = str(path)
    eegmat_check = _find_check(payload, "L2-EEGMAT-GROUP")
    if eegmat_check:
        group = eegmat_check.get("actual", {}).get("group", {})
        path = out_dir / "eegmat_group.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["band", "n_pairs", "background_mean", "background_sd", "arithmetic_mean", "arithmetic_sd", "difference_mean", "difference_sd"])
            for band, row in group.items():
                writer.writerow([
                    band,
                    row["n_pairs"],
                    f"{row['background_mean']:.12g}",
                    f"{row['background_sd']:.12g}",
                    f"{row['arithmetic_mean']:.12g}",
                    f"{row['arithmetic_sd']:.12g}",
                    f"{row['difference_mean']:.12g}",
                    f"{row['difference_sd']:.12g}",
                ])
        tables["eegmat_group"] = str(path)
    return tables


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# P1.5 独立科学验证结果",
        "",
        f"- 生成时间（UTC）：`{payload['generated_at']}`",
        f"- 套件版本：`{payload['suite']} {payload['version']}`",
        f"- 证据根目录：`{payload['root']}`",
        f"- 总状态：**{payload['overall']}**",
        f"- 检查计数：`{payload['summary']}`",
        f"- 命令：`{payload.get('reproduce_command', payload['command'])}`",
        "",
        "## 层级",
        "",
        "| 层级 | 名称 | pass | warn | fail | skip | missing |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for level in ("1", "2", "3"):
        counts = payload["by_level"].get(level, {})
        lines.append(
            f"| L{level} | {LEVEL_NAMES[int(level)]} | {counts.get('pass', 0)} | {counts.get('warn', 0)} | "
            f"{counts.get('fail', 0)} | {counts.get('skip', 0)} | {counts.get('missing', 0)} |"
        )
    lines.extend(["", "## 检查明细", "", "| 检查 | 层级 | 数据 | 状态 | 严重度 | 预期 | 实测 | 说明 |", "|---|---:|---|---|---|---|---|---|"])
    for check in payload["checks"]:
        lines.append(
            "| {id} | L{level} | {dataset} | {status} | {severity} | {expected} | {actual} | {message} |".format(
                id=check["check_id"],
                level=check["level"],
                dataset=check["dataset"],
                status=check["status"],
                severity=check["severity"],
                expected=fmt(check.get("expected")).replace("|", "\\|"),
                actual=fmt(check.get("actual")).replace("|", "\\|"),
                message=str(check.get("message", "")).replace("|", "\\|"),
            )
        )
    findings = [check for check in payload["checks"] if check["status"] in {"warn", "fail", "missing"}]
    lines.extend(["", "## 发现与限制", ""])
    if findings:
        for check in findings:
            lines.append(
                f"- **{check['status'].upper()} / {check['severity']}** `{check['check_id']}`：{check.get('message') or check['title']} "
                f"（预期 {fmt(check.get('expected'))}；实测 {fmt(check.get('actual'))}）"
            )
    else:
        lines.append("- 无 warn/fail/missing。")
    hrv_check = _find_check(payload, "L2-HRV-REFERENCE-DIFF")
    if hrv_check:
        metrics = hrv_check.get("actual", {}).get("metrics", {})
        outside = set(hrv_check.get("actual", {}).get("outside_tolerance", []))
        lines.extend(
            [
                "",
                "## HRV 逐项差值（应用保存值 − 专家标注参考）",
                "",
                "| 指标 | 应用值 | 标注参考 | 差值 | 相对差 | 超容差 |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for key, row in metrics.items():
            lines.append(
                f"| {key} | {fmt(row['app'], 8)} | {fmt(row['reference'], 8)} | {fmt(row['difference'], 8)} | "
                f"{fmt(row['relative'], 6)} | {'yes' if key in outside else 'no'} |"
            )
        lines.append("")
        lines.append("CSV：`verification/results/hrv_metric_diffs.csv`")
    emg_check = _find_check(payload, "L2-EMG-DIRECTION")
    if emg_check:
        lines.extend(
            [
                "",
                "## EMG 真实任务趋势方向",
                "",
                "| 任务 | 主动肌 | 中值频率斜率 (Hz/s) | p | 方向 | 与趋势统计一致 |",
                "|---|---|---:|---:|---|---|",
            ]
        )
        for row in emg_check.get("actual", {}).get("rows", []):
            lines.append(
                f"| {row['task']} | {row['active_channel']} | {fmt(row['slope_hz_per_s'], 8)} | {fmt(row['pvalue'], 6)} | "
                f"{row['direction']} | {row['slope_matches_trend_statistic']} |"
            )
        lines.append("")
        lines.append("CSV：`verification/results/emg_task_directions.csv`")
    lines.extend(
        [
            "",
            "## 数据与边界",
            "",
            "- 完整 36 对 EEGMAT 证据直接读取已保存产物，未重跑耗时的全量分析。",
            "- Eye State 的原始 ARFF 只读；清洗和预处理在验证进程中独立重算。",
            "- HRV 使用 MIT-BIH 专家逐搏标注作为独立参考，参数与保存运行对齐。",
            "- EMG 的真实数据来自外部 CC0 工作簿；合成 demo 只作阳性对照，不能替代真实生理结论。",
            "- 原始受试者数据、`.npz`/`.edf`/`.xlsx` 等大文件不写入 `verification/`，只保存校验和、期望值和结果摘要。",
            "",
            "## 复跑",
            "",
            "```powershell",
            "python -m unittest discover -s tests -v",
            "python -m verification --level all --evidence-root . --out verification/results",
            "```",
            "",
            f"机器可读结果：`{payload['results']['json']}`",
            "",
            "配套表："
            + "；".join(f"`{Path(path).name}`" for path in payload.get("tables", {}).values()),
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent scientific verification for the BioSignal Analysis Suite")
    parser.add_argument("--level", choices=["1", "2", "3", "all"], default="all", help="verification level to run")
    parser.add_argument("--evidence-root", default=str(ROOT), help="repository root containing runs/ and verification/")
    parser.add_argument("--out", default=str(ROOT / "verification" / "results"), help="output directory")
    parser.add_argument("--emg-source", default=None, help="path to the external ID 1.xlsx workbook")
    parser.add_argument("--strict", action="store_true", help="treat warnings and skips as failure")
    parser.add_argument("--skip-raw-hash", action="store_true", help="skip hashing raw EDF/ARFF/DAT evidence")
    args = parser.parse_args(argv)

    root = Path(args.evidence_root).resolve()
    out_dir = Path(args.out).resolve()
    started = time.perf_counter()
    rec = Recorder()
    started_at = datetime.now(timezone.utc)
    try:
        catalog = read_json(root / "verification" / "datasets.json")
        expected, expected_hashes = _load_expected(root)
    except (OSError, ValueError) as exc:
        print(f"verification: cannot load catalog/expected files: {exc}", file=sys.stderr)
        return 2

    levels = {1, 2, 3} if args.level == "all" else {int(args.level)}
    if 1 in levels:
        try:
            evidence.verify(
                root,
                rec,
                catalog,
                expected,
                expected_hashes,
                emg_source=args.emg_source,
                skip_raw_hash=args.skip_raw_hash,
            )
        except Exception as exc:  # keep a useful report even if one evidence check crashes
            rec.failed(
                "L1-UNEXPECTED",
                1,
                "all",
                "Level 1 evidence checks complete without an unexpected exception",
                expected="no exception",
                actual=None,
                message=str(exc),
            )
    if 2 in levels:
        checks = (
            ("eegmat", lambda: eegmat.verify(root, rec, catalog["datasets"]["eegmat"], expected["eegmat"])),
            ("eye_state", lambda: eye_state.verify(root, rec, catalog["datasets"]["eye_state"], expected["eye_state"])),
            ("mitdb", lambda: hrv.verify(root, rec, catalog["datasets"]["mitdb"], expected["mitdb"])),
            (
                "emg_real",
                lambda: emg.verify(
                    root,
                    rec,
                    catalog["datasets"]["emg_real"],
                    expected["emg_real"],
                    emg_source=args.emg_source,
                ),
            ),
        )
        for name, function in checks:
            try:
                function()
            except Exception as exc:
                rec.failed(
                    f"L2-{name.upper()}-UNEXPECTED",
                    2,
                    name,
                    f"Level 2 {name} verification completes without an unexpected exception",
                    expected="no exception",
                    actual=None,
                    message=str(exc),
                )
    if 3 in levels:
        representative.run(rec)

    finished_at = datetime.now(timezone.utc)
    elapsed = time.perf_counter() - started
    overall = rec.overall(strict=args.strict)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest.json"
    markdown_path = out_dir / "latest.md"
    reproduce = "python -m verification " + " ".join(
        [
            f"--level {args.level}",
            f'--evidence-root "{root}"',
            f'--out "{out_dir}"',
            *(["--strict"] if args.strict else []),
            *(["--skip-raw-hash"] if args.skip_raw_hash else []),
            *([f'--emg-source "{args.emg_source}"'] if args.emg_source else []),
        ]
    )
    payload = {
        "suite": "biosig-independent-verification",
        "version": __version__,
        "generated_at": finished_at.isoformat(),
        "started_at": started_at.isoformat(),
        "elapsed_s": elapsed,
        "root": str(root),
        "command": reproduce,
        "reproduce_command": reproduce,
        "level_requested": args.level,
        "levels": [LEVEL_NAMES[index] for index in sorted({check.level for check in rec.checks})],
        "summary": rec.counts(),
        "by_level": rec.by_level(),
        "overall": overall,
        "strict": bool(args.strict),
        "skip_raw_hash": bool(args.skip_raw_hash),
        "environment": _environment(),
        "scope": {
            "raw_data_in_version_control": False,
            "application_code_modified": False,
            "evidence_read_only": True,
            "independent_L1_L2": True,
            "L3_uses_application_contract": True,
        },
        "checks": [check.to_dict() for check in rec.checks],
        "results": {"json": str(json_path), "markdown": str(markdown_path)},
    }
    tables = _write_tables(payload, out_dir)
    payload["tables"] = tables
    write_json(json_path, payload)
    markdown_path.write_text(_markdown(payload), encoding="utf-8")
    print(f"overall: {overall}")
    print(f"checks: {rec.counts()}")
    print(f"json: {json_path}")
    print(f"markdown: {markdown_path}")
    for check in rec.checks:
        if check.status in {"warn", "fail", "missing"}:
            print(f"  {check.status.upper():7s} {check.check_id}: {check.message or check.title}")
    return 0 if overall in {"pass", "pass_with_findings", "pass_with_skips"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
