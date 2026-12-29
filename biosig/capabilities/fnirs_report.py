"""Present the optical branch's measured outputs without repeating analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from ..contracts import Figure, QualityReport, RunContext, Signal
from ..figstyle import PALETTE, save_figure

_LAYERS = {"intensity": "光强", "od": "光密度变化 ΔOD", "hb": "血红蛋白变化", "unknown": "层级未明"}
_SCOPES = {"prepare": "专项前质控与必要预处理", "full": "基础分析", "quality": "质量检查", "od": "光密度", "hb": "血红蛋白变化", "stats": "全程描述"}


def summaries(bundle: dict[str, Any]) -> dict[str, dict]:
    return {
        key.removesuffix("_summary"): value for key, value in bundle.items()
        if isinstance(value, dict) and value.get("method") == "fnirs_basic"
    }


def _cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.5g}" if np.isfinite(value) else "—"
    if isinstance(value, (tuple, list)):
        return "、".join(map(_cell, value)) or "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    return " ".join(str(value).replace("|", "｜").split()) or "—"


def _percent(row):
    ratio = row.get("valid_fraction")
    return f"{100 * ratio:.2f}%" if ratio is not None and np.isfinite(ratio) else "—"


def _position(row, key):
    coords = row.get(key)
    if isinstance(coords, (tuple, list, np.ndarray)) and len(coords) >= 2:
        if all(isinstance(x, (float, int, np.number)) and np.isfinite(x) for x in coords):
            return tuple(coords[:2])
    return None


def _locations(qc):
    # Never merge a schematic 2D arrangement with physical probe coordinates.
    for key, label in [("position_mm", "三维坐标的 XY 投影"), ("position_2d_mm", "二维示意坐标")]:
        located = [(r, _position(r, key)) for r in qc if _position(r, key) is not None]
        if located:
            return label, located
    return "", []


def _processing_rows(p):
    labels = {
        "history": "输入处理历史", "motion": "运动污染处理", "reference": "参考",
        "log_base": "对数底", "sci_band_hz": "SCI 心搏频带 (Hz)",
        "sci_min_seconds": "SCI 最短连续窗 (s)", "sci_method": "SCI 计算方法",
        "detrend": "去趋势设置", "detrended_segments": "去趋势片段数",
        "bandpass": "带通范围 (Hz)", "filter": "滤波方法", "filtered_segments": "滤波片段数",
        "skipped_segments": "未完成全部处理的片段数", "mbll": "MBLL 换算",
        "extinction_source": "消光系数来源", "dpf_source": "差分光程因子来源",
    }
    if not p.get("paths"):
        for key in ("mbll", "extinction_source", "dpf_source"):
            del labels[key]
    return [[label, p[key]] for key, label in labels.items() if p.get(key) not in (None, "", [])]


def results(bundle, table) -> list[str]:
    md = []
    for data in summaries(bundle).values():
        sid = _cell(data["signal_id"])
        kind = data["input_kind"]
        qc = data.get("qc") or []
        processing = data.get("processing") or {}

        def add(title, columns, rows):
            if rows:
                md.extend([f"### 表 | {sid} · {title}", ""])
                md.extend(table(columns, [list(map(_cell, row)) for row in rows]))
                md.append("")

        scope = _SCOPES.get(data.get("scope"), "基础分析")
        md += [f"### fNIRS · {sid} · {scope}", "",
               f"输入为{_LAYERS[kind]}（{_cell(data['input_units'])}），"
               f"输出为{_LAYERS[data['kind']]}（{_cell(data['units'])}）。表中 — 表示缺失或不可用。", ""]
        for warning in data.get("warnings") or []:
            md += [f"- {_cell(warning)}"]
        for reason in data.get("unmet") or []:
            md += [f"- 未交付：{_cell(reason)}"]
        md += [""]
        add("输入通道与源探映射", ["通道", "光源", "探测器", "波长 (nm)" if kind != "hb" else "组分",
                             "距离 (mm)", "短通道"],
            [[r["name"], r.get("source"), r.get("detector"),
              r.get("chromophore" if kind == "hb" else "wavelength_nm"), r.get("distance_mm"), r.get("short")]
             for r in qc])
        label, located = _locations(qc)
        if located:
            md += [f"{len(located)}/{len(qc)} 个输入通道有{label}。坐标只用于展示通道位置。", ""]
        else:
            md += ["缺少可靠的通道坐标，仅列通道表。", ""]
        add("逐通道质量", ["通道", "有效时长 (s)", "有效比例", "无效点数", "运动标记点数", "质量标记"],
            [[r["name"], r.get("valid_seconds"), _percent(r), r.get("invalid_samples"), r.get("motion_samples"),
              r.get("flags") or "无"] for r in qc])
        if kind == "intensity":
            add("光强稳定性与参考", ["通道", "变异系数", "非正点数", "饱和阈值", "饱和点数", "参考光强"],
                [[r["name"], r.get("intensity_cv"), r.get("nonpositive_samples"), r.get("saturation"),
                  r.get("saturated_samples") if r.get("saturation") is not None else None,
                  r.get("reference_intensity")] for r in qc])
        if kind in ("od", "intensity") and processing.get("sci_band_hz"):
            add("头皮耦合指数", ["通道", "SCI", "有效窗合计 (s)", "不可用原因"],
                [[r["name"], r.get("sci"), r.get("sci_seconds") if r.get("sci") is not None else None,
                  r.get("sci_reason")] for r in qc])
        add("参考与处理记录", ["项目", "本记录设置或执行结果"], _processing_rows(processing))
        paths = processing.get("paths") or []
        add("修正 Beer–Lambert 定律（MBLL）", ["源探对", "波长 (nm)", "距离 (mm)", "DPF", "有效光程 (cm)", "条件数"],
            [[p.get(k) for k in ("pair", "wavelengths_nm", "distance_mm", "dpf", "pathlength_cm", "condition_number")]
             for p in paths])
        groups = defaultdict(list)
        for row in data.get("stats") or []:
            groups[row["kind"], row["units"], row.get("short")].append(row)
        for (layer, units, short), rows in groups.items():
            distance = {True: "短通道", False: "非短通道", None: "长短未定"}[short]
            add(f"{_LAYERS[layer]}全程描述（{_cell(units)}，{distance}）",
                ["通道", "有效时长 (s)", "有效比例", "均值", "标准差", "中位数", "四分位距", "峰峰值"],
                [[r["name"], r.get("valid_seconds"), _percent(r), r.get("mean"), r.get("std"),
                  r.get("median"), r.get("iqr"), r.get("peak_to_peak")] for r in rows])
        if groups:
            md += ["仅对有效样本做逐通道描述。均值依赖参考和预处理，不能据此判断任务激活。"
                   "浅层血流与全身生理影响仍可能存在。", ""]
    return md


def symbols(bundle):
    records = list(summaries(bundle).values())
    if not records:
        return []
    rows = [["fNIRS", "功能性近红外光谱", "模态"]]
    channels = [row for rec in records for key in ("qc", "channels", "stats") for row in rec.get(key, [])]
    if any(rec["processing"].get("sci_band_hz") for rec in records):
        rows.append(["SCI", "头皮耦合指数", "无量纲"])
    if any(rec["kind"] == "od" or rec["input_kind"] == "od" or rec["processing"].get("paths")
           for rec in records):
        rows.append(["ΔOD", "相对参考的光密度变化", "无量纲"])
    if any(rec["processing"].get("paths") for rec in records):
        rows.extend([["MBLL", "修正 Beer–Lambert 定律", "浓度变化换算"], ["DPF", "差分光程因子", "无量纲"]])
    for key, label in [("HbO", "氧合血红蛋白"), ("HbR", "脱氧血红蛋白"), ("HbT", "总血红蛋白")]:
        if any(r.get("chromophore") == key for r in channels):
            rows.append([key, label + "变化", "按记录标注"])
    return rows


def _waveform(layers):
    """Keep gaps intact. Show a bounded contiguous excerpt without decimation."""
    import matplotlib.pyplot as plt

    traces = []
    for title, signal in layers:
        if not isinstance(signal, Signal):
            continue
        count = min(signal.n_samples, 12000)
        indices = [i for i, row in enumerate(signal.data) if np.isfinite(row[:count]).any()][:4]
        if indices:
            traces.append((title, signal, count, indices))
    if not traces:
        return None
    fig, axes = plt.subplots(len(traces), 1, figsize=(9, 2.35 * len(traces) + .5), squeeze=False)
    colors = [PALETTE[k] for k in ("blue_main", "red", "teal", "violet")]
    for axis, (title, sig, n, indices) in zip(axes[:, 0], traces):
        t = np.arange(n) / sig.sfreq
        for i, color in zip(indices, colors):
            name = _cell(sig.ch_names[i])[:38].replace("$", "＄")
            axis.plot(t, sig.data[i, :n], color=color, label=name, lw=.9, marker="." if n < 50 else None)
        axis.set_title(f"{title} · {len(indices)}/{sig.n_channels} 通道", loc="left")
        axis.set_ylabel(_cell(sig.units).replace("$", "＄"))
        axis.margins(x=.01)
        axis.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    axes[-1, 0].set_xlabel("距记录起点 (s)")
    return fig


def _quality_plot(qc, offset, coordinate_key):
    """Link channel-level percentages to measured positions by row number."""
    import matplotlib.pyplot as plt

    located = defaultdict(list)
    if coordinate_key:
        for i, row in enumerate(qc, offset + 1):
            xy = _position(row, coordinate_key)
            if xy is not None:
                located[xy].append((i, row))
    fig, axes = plt.subplots(1, 2 if located else 1, squeeze=False,
                             figsize=(10 if located else 7.2, max(3.3, .28 * len(qc) + 1.4)))
    axis = axes[0, 0]
    for i, row in enumerate(qc):
        valid = row.get("valid_fraction")
        if valid is None:
            continue
        axis.barh(i, 100 * valid, height=.58, color=PALETTE["teal"])
        axis.text(101, i, _percent(row), va="center", color=PALETTE["red" if valid == 0 else "neutral_dark"])
    axis.set_yticks(range(len(qc)), [f"{i}   {_cell(r['name'])[:25]}".replace("$", "＄")
                                    for i, r in enumerate(qc, offset + 1)])
    axis.set_xlim(0, 124)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.invert_yaxis()
    axis.set_title("输入通道有效比例 (%)", loc="left")
    if located:
        layout = axes[0, 1]
        for xy, entries in located.items():
            row = entries[0][1]
            if coordinate_key == "position_mm":
                source, detector = (_position(row, key) for key in ("source_position_mm", "detector_position_mm"))
                if source and detector:
                    layout.plot(*zip(source, detector), color=PALETTE["neutral_light"], zorder=0)
                    layout.scatter(*source, marker="^", s=28, color=PALETTE["blue_main"])
                    layout.scatter(*detector, marker="s", s=22, color=PALETTE["violet"])
            bad = any(r.get("valid_fraction") == 0 for _, r in entries)
            layout.scatter(*xy, color=PALETTE["red" if bad else "teal"], marker="x" if bad else "o")
            numbers = ",".join(str(i) for i, _ in entries)
            layout.annotate(numbers, xy, xytext=(4, 4), textcoords="offset points")
        layout.set(xlabel="X (mm)", ylabel="Y (mm)")
        layout.set_aspect("equal", adjustable="datalim")
        layout.margins(.18)
        layout.set_title("通道位置 · 编号对应左图", loc="left")
    return fig, bool(located)


def figures(ctx: RunContext, bundle: dict[str, Any]) -> list[Figure]:
    out = []
    for index, (step, rec) in enumerate(summaries(bundle).items(), 1):
        sid = rec["signal_id"]
        prefix = f"fnirs_{index:03d}"
        qc_step = next((key.removesuffix("_report") for key, obj in bundle.items()
                        if isinstance(obj, QualityReport) and obj.modality == "FNIRS"
                        and obj.signal_id == sid and key.endswith("_report")), None)
        steps = [s for s in (qc_step, step) if s]

        def emit(fig, kind, caption, suffix=""):
            paths = save_figure(fig, ctx.path("figures", f"{prefix}_{kind}{suffix}"))
            out.append(Figure(paths["png"], f"{_cell(sid)} · {caption}", f"fnirs_{kind}",
                              {"svg": paths["svg"], "modality": "FNIRS",
                               "signal_ids": [sid], "source_steps": steps}))

        def signal(key):
            value = bundle.get(key)
            if isinstance(value, Signal) and value.signal_id == sid and value.modality == "FNIRS":
                return value
            return None

        raw = signal(f"{qc_step}_signal") if qc_step else None
        final = signal(f"{step}_signal")
        layers = [(f"输入 · {_LAYERS[rec['input_kind']]}", raw)]
        if rec["kind"] == "hb" and rec["input_kind"] != "hb":
            layers.append(("中间层 · 光密度变化 ΔOD", signal(f"{step}_od")))
        layers.append((f"输出 · {_LAYERS[rec['kind']]}", final))
        wave = _waveform(layers)
        if wave is not None:
            emit(wave, "wave", "波形示例。各层取起始最多 12000 点内有数据的前四个通道，缺失点保留断口。")

        qc = rec.get("qc") or []
        label, located = _locations(qc)
        key = None
        if located:
            key = "position_mm" if _position(located[0][0], "position_mm") else "position_2d_mm"
        for start in range(0, len(qc), 20):
            page = qc[start:start + 20]
            fig, layout = _quality_plot(page, start, key)
            caption = f"通道质量（{start + 1}–{start + len(page)}）。"
            if layout:
                caption += f"位置采用{label}，红叉标记含无有效样本通道的位置。"
                if key == "position_mm" and any(_position(r, "source_position_mm") and
                                                _position(r, "detector_position_mm") for r in page):
                    caption += "三角为光源，方块为探测器。"
            emit(fig, "quality", caption, f"_{start + 1:03d}")
    return out



def specialties(bundle):
    return {k.removesuffix("_result"): v for k, v in bundle.items()
            if k.endswith("_result") and isinstance(v, dict)
            and str(v.get("method", "")).startswith("fnirs.")}


def specialty_results(bundle, table):
    from ..fnirs_options import preview_options
    md = []
    for rec in specialties(bundle).values():
        method = rec["method"].split(".")[1]
        md.extend([f"### fNIRS · {_cell(rec['signal_id'])} · {_cell(rec['title'])}", ""])
        md.extend([_cell(preview_options({method: rec["config"]})[0]), ""])
        for issue in rec.get("unmet", []):
            md.extend(["- 未交付　" + _cell(issue), ""])
        for warning in rec.get("warnings", []):
            md.extend(["- " + _cell(warning), ""])
        for t in rec.get("tables", []):
            if t["rows"]:
                md.extend(["### 表 | " + _cell(t["title"]), ""])
                md.extend(table(list(map(_cell, t["columns"])), [list(map(_cell, row)) for row in t["rows"]]))
                md.append("")
    return md


def specialty_figures(ctx, bundle):
    import matplotlib.pyplot as plt
    figures = []
    for step, rec in specialties(bundle).items():
        def emit(fig, caption):
            serial = len(figures) + 1
            paths = save_figure(fig, ctx.path("figures", f"fnirs_extra_{serial:04d}"))
            figures.append(Figure(paths["png"], f"{_cell(rec['signal_id'])} · {_cell(caption)}",
                                  "fnirs_" + rec["method"].split(".")[1],
                                  {"svg": paths["svg"], "modality": "FNIRS",
                                   "signal_ids": rec["signal_ids"], "source_steps": [step]}))

        for p in rec.get("plots", []):
            traces = list(p["series"].items())
            for i in range(0, len(traces), 6):
                fig, axis = plt.subplots(figsize=(8.3, 3.35))
                for name, values in traces[i:i+6]:
                    axis.plot(p["x"], np.asarray(values, dtype=float), lw=1.1,
                              label=_cell(name).replace("$", "＄")[:48])
                axis.set(xlabel=p["xlabel"], ylabel=p["ylabel"])
                axis.set_title(_cell(p["title"]).replace("$", "＄"), loc="left")
                axis.legend(fontsize=7, ncol=2)
                axis.grid(axis="y", alpha=.22)
                emit(fig, p["title"])
        for p in rec.get("maps", []):
            fig, axis = plt.subplots(figsize=(6.5, 4.2))
            names, x, y, z = zip(*p["points"])
            limit = max(map(abs, z)) or 1.0
            dots = axis.scatter(x, y, c=z, s=75, cmap="RdBu_r", vmin=-limit, vmax=limit)
            for name, xx, yy in zip(names, x, y):
                axis.annotate(_cell(name).replace("$", "＄"), (xx, yy), xytext=(4, 5),
                              textcoords="offset points", fontsize=7)
            axis.set(xlabel="X (mm)", ylabel="Y (mm)", aspect="equal")
            axis.margins(.2)
            fig.colorbar(dots, ax=axis)
            emit(fig, p["title"])
        if rec.get("volume"):
            fig = plt.figure(figsize=(7, 4.8))
            ax = fig.add_subplot(projection="3d")
            volume = rec["volume"]
            points = np.asarray(volume["voxels_mm"]).T
            dots = ax.scatter(*points, c=volume["rms"], cmap="viridis")
            ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
            fig.colorbar(dots, ax=ax, label="RMS")
            emit(fig, "三维线性逆解 · 体素 RMS，取决于所给光传播模型")
    return figures
