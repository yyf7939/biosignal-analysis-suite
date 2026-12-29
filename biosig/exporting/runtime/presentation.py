"""Optional rendering of selected results only. No algorithm execution here."""
from __future__ import annotations

import html
import numbers

import numpy as np


def _cell(value):
    return html.escape(str(value)).replace("|", "｜").replace("\n", " ").replace("\r", " ")


def _summary(key, data):
    if isinstance(data, np.ndarray):
        snippet = np.array2string(data, threshold=12, edgeitems=3, max_line_width=100)
        yield f"- {_cell(key)} {data.shape} · \`{_cell(snippet)}\`"
    elif isinstance(data, dict):
        if "columns" in data and "rows" in data:
            yield "\n#### " + _cell(data.get("title", key)) + "\n"
            yield "| " + " | ".join(map(_cell, data["columns"])) + " |"
            yield "|" + "---|" * len(data["columns"])
            for row in data["rows"]:
                yield "| " + " | ".join(map(_cell, row)) + " |"
            yield ""
        else:
            for name, value in data.items():
                if name != "plots":
                    yield from _summary(f"{key}.{name}", value)
    elif isinstance(data, list) and data and isinstance(data[0], dict):
        for i, row in enumerate(data):
            yield from _summary(f"{key}[{i}]", row)
    elif isinstance(data, list) and len(data) > 24:
        yield f"- {_cell(key)} · {len(data)} 项，详见结果文件"
    elif data is not None:
        yield f"- {_cell(key)} · {_cell(data)}"


def _series(value):
    """Capture labelled signal, spectrum or feature series before generic summaries."""
    if isinstance(value, dict):
        for plot in value.get("plots", []):
            for label, trace in plot["series"].items():
                yield str(label), plot["x"], trace
        if value.get("plots"):
            return
        if "tables" in value:
            for table in value["tables"]:
                for col, title in enumerate(table["columns"]):
                    series = [row[col] for row in table["rows"]]
                    if series and all(isinstance(x, numbers.Real) for x in series):
                        yield str(title), np.arange(len(series)), series
            return
        for field in ("data", "psd", "X", "matrix", "scores", "power"):
            if field in value:
                data = np.asarray(value[field])
                if not data.size or not data.ndim:
                    return
                x = np.arange(data.shape[-1])
                if field == "psd":
                    x = value["freqs"]
                elif field == "data" and "sfreq" in value:
                    x = x / value["sfreq"]
                for i, row in enumerate(data.reshape(-1, data.shape[-1])):
                    labels = value.get("ch_names", [])
                    yield labels[i] if i < len(labels) else f"{field} {i + 1}", x, row
                return
        for k, v in value.items():
            if isinstance(v, np.ndarray) and v.ndim == 1 and v.size:
                yield k, np.arange(v.size), v
            elif isinstance(v, numbers.Real):
                yield k, [0], [v]
            elif isinstance(v, (dict, list)):
                yield from _series(v)
    elif isinstance(value, np.ndarray) and value.size:
        yield "value", np.arange(value.size), value.ravel()
    elif isinstance(value, list):
        for row in value:
            if isinstance(row, dict):
                yield from _series(row)


def _plot(folder, index, item):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    traces = iter(_series(item["value"]))
    fig = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(fig)
    axis = fig.subplots()
    for _, (label, x, y) in zip(range(6), traces):
        values = np.asarray(y)
        if values.dtype.kind not in "iufb":
            continue
        axis.plot(x, values, ".-" if len(values) < 10 else "-", label=str(label).replace("$", "＄"))
    if not axis.lines:
        return None
    axis.set_title("Selected results · first 6 series")
    if isinstance(item.get("units"), str):
        axis.set_ylabel(item["units"])
    axis.legend(fontsize=8)
    name = f"figure_{index:03d}.png"
    fig.savefig(folder / name, dpi=140)
    return name


def render(folder, result, pipeline):
    lines = ["# 固定流程计算结果", "", "完整数值见 results.json 及其引用的数组文件。", ""]
    for warning in result["warnings"]:
        lines.append(f"- {_cell(warning)}")
    for index, (key, item) in enumerate(result["outputs"].items(), 1):
        figure = _plot(folder, index, item) if pipeline.get("figures") else None
        if pipeline.get("report"):
            lines.extend(["", f"## {_cell(key)}", ""])
            if figure:
                lines.extend([f"![选定结果示例]({figure})", ""])
            lines.extend(_summary("结果", item))
    if pipeline.get("report"):
        (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
