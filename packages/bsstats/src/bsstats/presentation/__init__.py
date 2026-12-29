"""Render completed results without invoking statistical methods or using raw records."""
from __future__ import annotations

import csv
import html
import json
import math
import re
from numbers import Integral, Real
from pathlib import Path


_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_MD = re.compile(r"([\\|\x60\[\]*_!~])")
_INDEX = ("method", "status", "table", "file", "rows", "error", "warnings")


def _value(value):
    """Preserve numeric types. Avoid spreadsheet formulas in all text, including headers."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (dict, tuple, list)):
        value = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
    text = _ILLEGAL.sub("�", str(value))
    probe = text.lstrip().lstrip("\ufeff").lstrip()
    if text.startswith(("\t", "\n", "\r")) or probe.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")):
        return "'" + text
    return text


def _md(value):
    if value is None:
        return "—"
    text = " ".join(str(value).splitlines())
    return _MD.sub(r"\\\1", html.escape(text))


def _markdown_table(columns, rows):
    def line(cells):
        return "| " + " | ".join(_md(v) for v in cells) + " |"

    yield line(columns)
    yield line(["---"] * len(columns))
    for row in rows[:30]:
        yield line([row.get(name) for name in columns])
    if len(rows) > 30:
        yield ""
        yield f"此处显示前 30 行，完整表格共 {len(rows)} 行。"


def _write_table(path, columns, rows, sheet):
    """Keep workbook and CSV representations aligned, including the result index."""
    if sheet is not None and (len(rows) >= 1_048_576 or len(columns) > 16_384):
        raise ValueError("表格超出 Excel 行列限制，请关闭 Excel 输出")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)

        def append(items):
            values = [_value(v) for v in items]
            writer.writerow(values)
            if sheet is not None:
                if any(isinstance(v, str) and len(v) > 32_767 for v in values):
                    raise ValueError("单元格超出 Excel 字符限制，请关闭 Excel 输出")
                sheet.append(values)

        append(columns)
        for row in rows:
            append(row.get(k) for k in columns)


def _heatmap(folder, index, item):
    import numpy as np
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    cells = item.get("tables", {}).get("matrix")
    if not cells:
        return None
    names = list(cells[0])[1:]
    values = np.asarray([[row[col] for col in names] for row in cells], dtype=float)
    labels = [str(name).replace("$", "＄") for name in names]
    span = min(24, max(5, len(labels) * .62 + 2))
    fig = Figure(figsize=(span + .8, span), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    cmap = colormaps["RdBu_r"].with_extremes(bad="#ebeef3")
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-1., vmax=1., interpolation="none")
    fig.colorbar(image, ax=ax, shrink=.76)
    ax.set_xticks(range(len(names)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), labels)
    if len(names) <= 18:
        for (i, j), value in np.ndenumerate(values):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color="white" if abs(value) > .56 else "#131a21", fontsize=9)
    ax.set_title(f"{index:03d}   ·   {item['rows'][0]['coefficient']} correlation")
    ax.set_xlabel("Grey = diagonal or unavailable")
    path = f"figures/{index:03d}.png"
    (folder / "figures").mkdir(exist_ok=True)
    fig.savefig(folder / path, dpi=150)
    return path


def _plot(folder, index, item):
    """Plot only known comparable estimates. No extra inferential statistics."""
    if item["method"] == "correlation_matrix":
        return _heatmap(folder, index, item)
    if item["method"] == "roc":
        points = item.get("tables", {}).get("roc_curve", [])
        if not points:
            return None
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(5, 5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot([0, 1], [0, 1], "--", color="#87949f")
        ax.plot([p["false_positive_rate"] for p in points], [p["sensitivity"] for p in points],
                color="#227c76", lw=2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="Sensitivity",
               title="ROC", aspect="equal")
        name = f"figures/{index:03d}.png"
        (folder / "figures").mkdir(exist_ok=True)
        fig.savefig(folder / name, dpi=150)
        return name
    if item["method"] not in ("spearman", "pearson", "kendall", "rmcorr", "partial"):
        return None
    rows = item.get("rows") or []
    if len(rows) != 1 or rows[0].get("estimate") is None:
        return None
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    row = rows[0]
    rho = row["estimate"]
    fig = Figure(figsize=(6.4, 2.3), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axvline(0, color="#87949f", lw=1, zorder=0)
    ax.hlines(0, 0, rho, color="#227c76", lw=4)
    ax.scatter([rho], [0], color="#144d52", s=70, zorder=2, clip_on=False)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), yticks=[], xlabel=item["method"])
    ax.set_title(f"{index:03d}   ·   estimate = {rho:.4g}   ·   n = {row['n']}")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    name = f"figures/{index:03d}.png"
    (folder / "figures").mkdir(exist_ok=True)
    fig.savefig(folder / name, dpi=150)
    return name


def write_outputs(folder: Path, result: dict, options: dict) -> None:
    """Save in the caller's new staging area. Generate no optional files by default."""
    folder = Path(folder)
    tables = folder / "tables"
    tables.mkdir()
    workbook = None
    if options.get("excel"):
        from openpyxl import Workbook

        workbook = Workbook(write_only=True)
        summary = workbook.create_sheet("index")
    report = options.get("report", False)
    lines = []
    if report:
        lines = ["# 统计结果", "", f"交付状态 **{_md(result['status'])}**", "",
                 "[结果表索引](tables/index.csv) · [完整结构化结果](results.json)", ""]
        lines.extend(f"- {_md(w)}" for w in result.get("warnings", []))
    inventory = []
    for index, item in enumerate(result["results"], 1):
        method = item["method"]
        status = item["status"]
        entry = {
            "method": method, "status": status, "error": item.get("error"),
            "warnings": " / ".join(map(str, item.get("warnings", []))),
        }
        if report:
            lines.extend(["", f"## {index:03d}　{_md(method)} · {_md(status)}", ""])
            if item.get("error"):
                lines.append(_md(item["error"]))
            lines.extend(f"- {_md(w)}" for w in item.get("warnings", []))

        pieces = []
        if status in {"success", "partial"}:
            if item.get("rows"):
                pieces.append(("results", item["rows"]))
            pieces.extend((title, rows) for title, rows in item.get("tables", {}).items() if rows)
        if not pieces:
            inventory.append(dict(entry, rows=0))
            continue
        for number, (title, rows) in enumerate(pieces, 1):
            columns = list(dict.fromkeys(k for row in rows for k in row))
            code = f"{index:03d}_{number:02d}"
            sheet = workbook.create_sheet(code) if workbook is not None else None
            name = f"tables/{code}.csv"
            _write_table(folder / name, columns, rows, sheet)
            inventory.append(dict(entry, table=title, file=name, rows=len(rows)))
            if report:
                lines.extend(["", f"### {_md(title)} · [CSV]({name})", ""])
                lines.extend(_markdown_table(columns, rows))
        if options.get("figures"):
            figure = _plot(folder, index, item)
            if report and figure:
                lines.extend(["", f"![统计结果 {index:03d}]({figure})"])
    _write_table(tables / "index.csv", _INDEX, inventory, summary if workbook is not None else None)
    if workbook is not None:
        with (folder / "tables.xlsx").open("xb") as stream:
            workbook.save(stream)
    if report:
        with (folder / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(lines) + "\n")
